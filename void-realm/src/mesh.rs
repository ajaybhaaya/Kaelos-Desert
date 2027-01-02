//! Procedural triangle mesh builder & geometry optimizer (normals, bounds, Unity LH conversion,
//! welding/stats, prisms, arches, catenary chain links, displaced rocks, ribbons, tubes).

use crate::math::{clamp, Aabb, Mat3, Vec2, Vec3, PI, TAU};
use crate::types::MaterialId;

#[derive(Copy, Clone, Debug)]
#[repr(C)]
pub struct Vertex {
    pub pos: Vec3,
    pub normal: Vec3,
    pub uv: Vec2,
    /// RGBA: RGB = multiplicative tint / baked AO / mineral variation, A = glow/edge accent mask.
    pub color: [f32; 4],
}

impl Vertex {
    #[inline(always)]
    pub const fn new(pos: Vec3, normal: Vec3, uv: Vec2, color: [f32; 4]) -> Self {
        Self { pos, normal, uv, color }
    }
}

#[derive(Clone, Debug)]
pub struct MeshData {
    pub name: String,
    pub group: String,
    pub material: MaterialId,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn new(group: impl Into<String>, name: impl Into<String>, material: MaterialId) -> Self {
        Self {
            name: name.into(),
            group: group.into(),
            material,
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty() || self.vertices.is_empty()
    }

    pub fn tri_count(&self) -> usize {
        self.indices.len() / 3
    }

    #[inline(always)]
    pub fn push_vert(&mut self, pos: Vec3, normal: Vec3, uv: Vec2, color: [f32; 4]) -> u32 {
        let idx = self.vertices.len() as u32;
        self.vertices.push(Vertex::new(pos, normal, uv, color));
        idx
    }

    #[inline(always)]
    pub fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    /// Push a counter-clockwise quad (a -> b -> c -> d) as two triangles.
    #[inline(always)]
    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    /// Append a triangle with crisp flat face normal.
    pub fn add_flat_tri(&mut self, p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2, col: [f32; 4]) {
        let n = (p1 - p0).cross(p2 - p0).normalize();
        let i0 = self.push_vert(p0, n, uv0, col);
        let i1 = self.push_vert(p1, n, uv1, col);
        let i2 = self.push_vert(p2, n, uv2, col);
        self.push_tri(i0, i1, i2);
    }

    /// Append a flat-shaded CCW quad.
    pub fn add_flat_quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        uv_scale: Vec2,
        col: [f32; 4],
    ) {
        let n = (p1 - p0).cross(p2 - p0).normalize();
        let i0 = self.push_vert(p0, n, Vec2::new(0.0, 0.0), col);
        let i1 = self.push_vert(p1, n, Vec2::new(uv_scale.x, 0.0), col);
        let i2 = self.push_vert(p2, n, Vec2::new(uv_scale.x, uv_scale.y), col);
        let i3 = self.push_vert(p3, n, Vec2::new(0.0, uv_scale.y), col);
        self.push_quad(i0, i1, i2, i3);
    }

    pub fn merge(&mut self, other: &MeshData) {
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&other.vertices);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    pub fn bounds(&self) -> Aabb {
        let mut bb = Aabb::EMPTY;
        for v in &self.vertices {
            bb.include_point(v.pos);
        }
        bb
    }

    /// Recompute area-weighted smooth vertex normals from triangle geometry.
    pub fn recompute_normals_smooth(&mut self) {
        for v in &mut self.vertices {
            v.normal = Vec3::ZERO;
        }
        for tri in self.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let p0 = self.vertices[i0].pos;
            let p1 = self.vertices[i1].pos;
            let p2 = self.vertices[i2].pos;
            let n = (p1 - p0).cross(p2 - p0);
            self.vertices[i0].normal += n;
            self.vertices[i1].normal += n;
            self.vertices[i2].normal += n;
        }
        for v in &mut self.vertices {
            v.normal = if v.normal.length_sq() > 1e-12 {
                v.normal.normalize()
            } else {
                Vec3::Y
            };
        }
    }

    /// Convert right-handed OpenGL/glTF/WebGL coordinates (+Y up, +X right, -Z forward)
    /// into Unity's left-handed coordinate system (+Y up, +X right, +Z forward) by flipping Z
    /// and reversing triangle winding order.
    pub fn clone_for_unity(&self) -> Self {
        let mut out = self.clone();
        for v in &mut out.vertices {
            v.pos.z = -v.pos.z;
            v.normal.z = -v.normal.z;
        }
        for tri in out.indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
        out
    }

    /// Append a box centered at `center` with `half` extents and local orientation `rot`.
    pub fn add_box(&mut self, center: Vec3, half: Vec3, rot: Mat3, uv_tile: f32, col: [f32; 4]) {
        let corners = [
            Vec3::new(-half.x, -half.y, -half.z),
            Vec3::new(half.x, -half.y, -half.z),
            Vec3::new(half.x, half.y, -half.z),
            Vec3::new(-half.x, half.y, -half.z),
            Vec3::new(-half.x, -half.y, half.z),
            Vec3::new(half.x, -half.y, half.z),
            Vec3::new(half.x, half.y, half.z),
            Vec3::new(-half.x, half.y, half.z),
        ];
        let w = |i: usize| center + rot.mul_vec(corners[i]);
        let uvx = half.x * 2.0 * uv_tile;
        let uvy = half.y * 2.0 * uv_tile;
        let uvz = half.z * 2.0 * uv_tile;
        // +Z front, -Z back, +X right, -X left, +Y top, -Y bottom (CCW outward)
        self.add_flat_quad(w(4), w(5), w(6), w(7), Vec2::new(uvx, uvy), col);
        self.add_flat_quad(w(1), w(0), w(3), w(2), Vec2::new(uvx, uvy), col);
        self.add_flat_quad(w(5), w(1), w(2), w(6), Vec2::new(uvz, uvy), col);
        self.add_flat_quad(w(0), w(4), w(7), w(3), Vec2::new(uvz, uvy), col);
        self.add_flat_quad(w(7), w(6), w(2), w(3), Vec2::new(uvx, uvz), col);
        self.add_flat_quad(w(0), w(1), w(5), w(4), Vec2::new(uvx, uvz), col);
    }

    /// Append a tapered prism / frustum / cylinder along local +Y centered at `base` rising by `height`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_frustum(
        &mut self,
        base: Vec3,
        rot: Mat3,
        height: f32,
        r_bottom: f32,
        r_top: f32,
        segments: usize,
        cap_bottom: bool,
        cap_top: bool,
        col: [f32; 4],
    ) {
        let seg = segments.max(3);
        let side_start = self.vertices.len() as u32;
        for i in 0..=seg {
            let t = i as f32 / seg as f32;
            let a = t * TAU;
            let (s, c) = a.sin_cos();
            let pb = base + rot.mul_vec(Vec3::new(c * r_bottom, 0.0, s * r_bottom));
            let pt = base + rot.mul_vec(Vec3::new(c * r_top, height, s * r_top));
            let slope = (r_bottom - r_top) / height.max(1e-4);
            let n = rot.mul_vec(Vec3::new(c, slope, s).normalize());
            self.push_vert(pb, n, Vec2::new(t, 0.0), col);
            self.push_vert(pt, n, Vec2::new(t, 1.0), col);
        }
        for i in 0..seg as u32 {
            let b0 = side_start + i * 2;
            let t0 = b0 + 1;
            let b1 = b0 + 2;
            let t1 = b0 + 3;
            // Outward CCW around +Y
            self.push_quad(b0, t0, t1, b1);
        }
        if cap_bottom && r_bottom > 1e-4 {
            let nb = rot.mul_vec(-Vec3::Y);
            let center_i = self.push_vert(base, nb, Vec2::new(0.5, 0.5), col);
            let ring_start = self.vertices.len() as u32;
            for i in 0..=seg {
                let a = (i as f32 / seg as f32) * TAU;
                let (s, c) = a.sin_cos();
                let p = base + rot.mul_vec(Vec3::new(c * r_bottom, 0.0, s * r_bottom));
                self.push_vert(p, nb, Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s), col);
            }
            for i in 0..seg as u32 {
                self.push_tri(center_i, ring_start + i, ring_start + i + 1);
            }
        }
        if cap_top && r_top > 1e-4 {
            let nt = rot.mul_vec(Vec3::Y);
            let top = base + rot.mul_vec(Vec3::new(0.0, height, 0.0));
            let center_i = self.push_vert(top, nt, Vec2::new(0.5, 0.5), col);
            let ring_start = self.vertices.len() as u32;
            for i in 0..=seg {
                let a = (i as f32 / seg as f32) * TAU;
                let (s, c) = a.sin_cos();
                let p = base + rot.mul_vec(Vec3::new(c * r_top, height, s * r_top));
                self.push_vert(p, nt, Vec2::new(0.5 + 0.5 * c, 0.5 + 0.5 * s), col);
            }
            for i in 0..seg as u32 {
                self.push_tri(center_i, ring_start + i + 1, ring_start + i);
            }
        }
    }

    /// Append a tapered spire/cone from `start` to `end` with radii `r0` -> `r1`.
    pub fn add_tapered_segment(
        &mut self,
        start: Vec3,
        end: Vec3,
        r0: f32,
        r1: f32,
        segments: usize,
        col_base: [f32; 4],
        col_tip: [f32; 4],
        twist: f32,
    ) {
        let dir = end - start;
        let len = dir.length();
        if len < 1e-4 {
            return;
        }
        let y_axis = dir * (1.0 / len);
        let hint = if y_axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let x_axis = hint.cross(y_axis).normalize();
        let z_axis = x_axis.cross(y_axis);
        let seg = segments.max(3);
        let base_idx = self.vertices.len() as u32;
        for i in 0..=seg {
            let t = i as f32 / seg as f32;
            let a0 = t * TAU + twist;
            let (s0, c0) = a0.sin_cos();
            let rad_dir = x_axis * c0 + z_axis * s0;
            let p0 = start + rad_dir * r0;
            let p1 = end + rad_dir * r1;
            let slope = (r0 - r1) / len;
            let n = (rad_dir + y_axis * slope).normalize();
            self.push_vert(p0, n, Vec2::new(t, 0.0), col_base);
            self.push_vert(p1, n, Vec2::new(t, 1.0), col_tip);
        }
        for i in 0..seg as u32 {
            let b0 = base_idx + i * 2;
            self.push_quad(b0, b0 + 1, b0 + 3, b0 + 2);
        }
    }

    /// Append a displaced UV sphere (ideal for floating rocks, crags, crystal bulbs).
    /// `displace` maps unit direction -> (radius_scale, vertex_color).
    pub fn add_displaced_sphere<F>(
        &mut self,
        center: Vec3,
        scale: Vec3,
        lat_segs: usize,
        lon_segs: usize,
        flat_faceted: bool,
        mut displace: F,
    ) where
        F: FnMut(Vec3) -> (f32, [f32; 4]),
    {
        let lat = lat_segs.max(3);
        let lon = lon_segs.max(5);
        let base = self.vertices.len() as u32;
        let stride = (lon + 1) as u32;

        for iy in 0..=lat {
            let v = iy as f32 / lat as f32;
            let theta = v * PI;
            let (st, ct) = theta.sin_cos();
            for ix in 0..=lon {
                let u = ix as f32 / lon as f32;
                let phi = u * TAU;
                let (sp, cp) = phi.sin_cos();
                let dir = Vec3::new(st * cp, ct, st * sp);
                let (disp, col) = displace(dir);
                let p = center + Vec3::new(dir.x * scale.x * disp, dir.y * scale.y * disp, dir.z * scale.z * disp);
                self.push_vert(p, dir, Vec2::new(u, v), col);
            }
        }

        let start_idx = self.indices.len();
        for iy in 0..lat as u32 {
            for ix in 0..lon as u32 {
                let a = base + iy * stride + ix;
                let b = a + stride;
                let c = b + 1;
                let d = a + 1;
                if iy > 0 {
                    self.push_tri(a, d, b);
                }
                if iy < (lat - 1) as u32 {
                    self.push_tri(b, d, c);
                }
            }
        }

        // Accumulate smooth normals over just the newly added vertices
        if flat_faceted {
            // Convert just-added range to flat-shaded triangles for crisp jagged rock facets
            let old_indices = self.indices.split_off(start_idx);
            let verts_snapshot = self.vertices.clone();
            for tri in old_indices.chunks_exact(3) {
                let v0 = verts_snapshot[tri[0] as usize];
                let v1 = verts_snapshot[tri[1] as usize];
                let v2 = verts_snapshot[tri[2] as usize];
                let n = (v1.pos - v0.pos).cross(v2.pos - v0.pos).normalize();
                if n.length_sq() < 1e-10 {
                    continue;
                }
                let i0 = self.push_vert(v0.pos, n, v0.uv, v0.color);
                let i1 = self.push_vert(v1.pos, n, v1.uv, v1.color);
                let i2 = self.push_vert(v2.pos, n, v2.uv, v2.color);
                self.push_tri(i0, i1, i2);
            }
        } else {
            for v in &mut self.vertices[base as usize..] {
                v.normal = Vec3::ZERO;
            }
            for tri in self.indices[start_idx..].chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let n = (self.vertices[i1].pos - self.vertices[i0].pos)
                    .cross(self.vertices[i2].pos - self.vertices[i0].pos);
                self.vertices[i0].normal += n;
                self.vertices[i1].normal += n;
                self.vertices[i2].normal += n;
            }
            for v in &mut self.vertices[base as usize..] {
                v.normal = if v.normal.length_sq() > 1e-12 {
                    v.normal.normalize()
                } else {
                    Vec3::Y
                };
            }
        }
    }

    /// Append a rounded-stadium 3D chain link oriented in local XY plane (long axis X),
    /// transformed into world space by `center` and `rot`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_chain_link(
        &mut self,
        center: Vec3,
        rot: Mat3,
        half_len: f32,
        half_w: f32,
        tube_r: f32,
        ring_segs: usize,
        tube_segs: usize,
        col: [f32; 4],
    ) {
        let rs = ring_segs.max(10);
        let ts = tube_segs.max(5);
        let straight = (half_len * 2.0).max(0.0);
        let arc_len = PI * half_w;
        let total_perim = 2.0 * straight + 2.0 * arc_len;

        let base = self.vertices.len() as u32;
        let stride = (ts + 1) as u32;

        for i in 0..=rs {
            let u = i as f32 / rs as f32;
            let mut s = (u * total_perim) % total_perim;
            let (cp, tang): (Vec2, Vec2) = if s < straight {
                (Vec2::new(-half_len + s, half_w), Vec2::new(1.0, 0.0))
            } else if { s -= straight; s < arc_len } {
                let a = PI * 0.5 - s / half_w.max(1e-4);
                let (sa, ca) = a.sin_cos();
                (Vec2::new(half_len + half_w * ca, half_w * sa), Vec2::new(sa, -ca))
            } else if { s -= arc_len; s < straight } {
                (Vec2::new(half_len - s, -half_w), Vec2::new(-1.0, 0.0))
            } else {
                s -= straight;
                let a = -PI * 0.5 - s / half_w.max(1e-4);
                let (sa, ca) = a.sin_cos();
                (Vec2::new(-half_len + half_w * ca, half_w * sa), Vec2::new(sa, -ca))
            };
            // Outward normal in XY plane and binormal along local Z
            let n_xy = Vec3::new(-tang.y, tang.x, 0.0);
            let b_z = Vec3::Z;
            let c_local = Vec3::new(cp.x, cp.y, 0.0);

            for j in 0..=ts {
                let v = j as f32 / ts as f32;
                let ang = v * TAU;
                let (sa, ca) = ang.sin_cos();
                // Slightly bevelled octagonal-ish feel when ts is 6..8
                let n_local = (n_xy * ca + b_z * sa).normalize();
                let p_local = c_local + n_local * tube_r;
                let p_w = center + rot.mul_vec(p_local);
                let n_w = rot.mul_vec(n_local);
                // Rim-glow hint in vertex color alpha along outer edges
                let outer_edge = clamp((ca + 0.3) * 0.85, 0.0, 1.0);
                let mut vc = col;
                vc[3] = vc[3].max(outer_edge * 0.35);
                self.push_vert(p_w, n_w, Vec2::new(u * 2.0, v), vc);
            }
        }

        for i in 0..rs as u32 {
            for j in 0..ts as u32 {
                let a = base + i * stride + j;
                let b = a + stride;
                let c = b + 1;
                let d = a + 1;
                self.push_quad(a, d, c, b);
            }
        }
    }

    /// Append a ribbon strip following a polyline of points with varying widths and colors.
    pub fn add_ribbon(&mut self, points: &[(Vec3, Vec3, f32, [f32; 4])]) {
        if points.len() < 2 {
            return;
        }
        let base = self.vertices.len() as u32;
        let last = (points.len() - 1) as f32;
        for (i, &(p, side, half_w, col)) in points.iter().enumerate() {
            let v = i as f32 / last;
            let tang = if i + 1 < points.len() {
                (points[i + 1].0 - p).normalize()
            } else {
                (p - points[i - 1].0).normalize()
            };
            let n = side.cross(tang).normalize();
            let s = side.normalize() * half_w;
            self.push_vert(p - s, n, Vec2::new(0.0, v), col);
            self.push_vert(p + s, n, Vec2::new(1.0, v), col);
        }
        for i in 0..(points.len() - 1) as u32 {
            let a = base + i * 2;
            self.push_quad(a, a + 1, a + 3, a + 2);
        }
    }

    /// Append a faceted hexagonal/pentagonal void crystal shard emerging from `base` along `dir`.
    pub fn add_crystal_shard(
        &mut self,
        base: Vec3,
        dir: Vec3,
        length: f32,
        radius: f32,
        sides: usize,
        col_base: [f32; 4],
        col_tip: [f32; 4],
    ) {
        let d = dir.normalize();
        let hint = if d.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let x = hint.cross(d).normalize();
        let z = d.cross(x);
        let n = sides.max(4);
        let shoulder = base + d * (length * 0.68);
        let tip = base + d * length;
        for i in 0..n {
            let a0 = (i as f32 / n as f32) * TAU;
            let a1 = ((i + 1) as f32 / n as f32) * TAU;
            let r0 = x * a0.cos() + z * a0.sin();
            let r1 = x * a1.cos() + z * a1.sin();
            let p0 = base + r0 * (radius * 0.85);
            let p1 = base + r1 * (radius * 0.85);
            let p2 = shoulder + r1 * (radius * 1.05);
            let p3 = shoulder + r0 * (radius * 1.05);
            self.add_flat_quad(p0, p1, p2, p3, Vec2::new(1.0, 1.0), col_base);
            self.add_flat_tri(
                p3,
                p2,
                tip,
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.5, 1.0),
                col_tip,
            );
        }
    }

    /// Append a translucent vertical light-beam cone shell aligned from `top` to `bottom`.
    pub fn add_beam_cone(&mut self, top: Vec3, bottom: Vec3, r_top: f32, r_bot: f32, segments: usize, col: [f32; 4]) {
        let dir = bottom - top;
        let len = dir.length();
        if len < 1e-3 {
            return;
        }
        let y = dir * (1.0 / len);
        let hint = if y.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let x = hint.cross(y).normalize();
        let z = y.cross(x);
        let seg = segments.max(8);
        let base = self.vertices.len() as u32;
        for i in 0..=seg {
            let u = i as f32 / seg as f32;
            let a = u * TAU;
            let rad = x * a.cos() + z * a.sin();
            let mut c_top = col;
            c_top[3] = 0.25;
            let mut c_bot = col;
            c_bot[3] = 0.0;
            self.push_vert(top + rad * r_top, rad, Vec2::new(u, 0.0), c_top);
            self.push_vert(bottom + rad * r_bot, rad, Vec2::new(u, 1.0), c_bot);
        }
        for i in 0..seg as u32 {
            let a = base + i * 2;
            self.push_quad(a, a + 2, a + 3, a + 1);
        }
    }
}

/// Collection of meshes grouped by asset name (`void_blade`, `gothic_castle`, `chain_network`, etc.).
#[derive(Default)]
pub struct SceneMeshes {
    pub meshes: Vec<MeshData>,
}

impl SceneMeshes {
    pub fn push(&mut self, mesh: MeshData) {
        if !mesh.is_empty() {
            self.meshes.push(mesh);
        }
    }

    pub fn merge_by_group_and_material(&mut self) {
        use std::collections::BTreeMap;
        let mut buckets: BTreeMap<(String, u8), MeshData> = BTreeMap::new();
        for m in self.meshes.drain(..) {
            let key = (m.group.clone(), m.material as u8);
            let entry = buckets.entry(key).or_insert_with(|| {
                MeshData::new(
                    m.group.clone(),
                    format!("{}_{}", m.group, m.material.name()),
                    m.material,
                )
            });
            entry.merge(&m);
        }
        self.meshes = buckets.into_values().collect();
    }

    pub fn total_vertices(&self) -> usize {
        self.meshes.iter().map(|m| m.vertices.len()).sum()
    }

    pub fn total_triangles(&self) -> usize {
        self.meshes.iter().map(|m| m.tri_count()).sum()
    }

    pub fn group_summaries(&self) -> Vec<crate::types::GroupBounds> {
        use std::collections::BTreeMap;
        let mut map: BTreeMap<String, (Aabb, usize, usize)> = BTreeMap::new();
        for m in &self.meshes {
            let entry = map
                .entry(m.group.clone())
                .or_insert((Aabb::EMPTY, 0, 0));
            entry.0 = entry.0.union(m.bounds());
            entry.1 += m.vertices.len();
            entry.2 += m.tri_count();
        }
        map.into_iter()
            .map(|(name, (bounds, vertices, triangles))| crate::types::GroupBounds {
                name,
                bounds,
                vertices,
                triangles,
            })
            .collect()
    }
}
