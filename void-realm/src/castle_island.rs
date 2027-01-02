//! Procedural Left-Midground Gothic Dark Fantasy Castle Island (`castle_island` & `gothic_castle`).
//! Features a rugged basalt floating landmass plunging into hanging rock spires, twisted roots,
//! layered dark moss drapes, orbiting rock shards, subtle void crystals, a towering gothic keep
//! with stepped flying buttresses, corbeled machicolations, real crenel battlements, glowing purple
//! lancet windows, asymmetric needle spires, a hollow jaggedly ruined left tower with rubble,
//! vaulted pointed-arch sky-bridges, perimeter curtain walls, gatehouse, and gnarled dead trees.

use crate::math::{clamp, lerp, smoothstep, Mat3, Vec2, Vec3, PI, TAU};
use crate::mesh::{MeshData, SceneMeshes};
use crate::noise::{fbm2, fbm3, ridged3, Rng};
use crate::types::{
    IslandInfo, LightInfo, MaterialId, ParticleEmitterInfo, CASTLE_BASE_Y, CASTLE_ISLAND_CENTER,
    CASTLE_SCALE,
};

// Local 1x reference origin kept for sculpted geometry; scaled uniformly to world in `build()`.
const BASE_CENTER: Vec3 = Vec3::new(-31.5, -5.0, -9.5);
const BASE_Y: f32 = 1.6;
const OLD_ORIGIN: Vec3 = Vec3::new(-31.5, 1.6, -9.5);

#[inline(always)]
fn scale_to_world(p: Vec3) -> Vec3 {
    let new_origin = Vec3::new(CASTLE_ISLAND_CENTER.x, CASTLE_BASE_Y, CASTLE_ISLAND_CENTER.z);
    new_origin + (p - OLD_ORIGIN) * CASTLE_SCALE
}

// ---------------------------------------------------------------------------
// Local coordinate & orientation helpers
// ---------------------------------------------------------------------------

/// Offset from 1x `BASE_CENTER` in XZ with an explicit 1x Y coordinate.
#[inline(always)]
fn wpos(lx: f32, wy: f32, lz: f32) -> Vec3 {
    Vec3::new(BASE_CENTER.x + lx, wy, BASE_CENTER.z + lz)
}

#[inline(always)]
fn tint(base: [f32; 3], scale: f32, alpha: f32) -> [f32; 4] {
    [
        clamp(base[0] * scale, 0.0, 1.4),
        clamp(base[1] * scale, 0.0, 1.4),
        clamp(base[2] * scale, 0.0, 1.4),
        clamp(alpha, 0.0, 1.0),
    ]
}

#[inline(always)]
fn lerp_col(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
        lerp(a[3], b[3], t),
    ]
}

/// Emit a flat-shaded quad guaranteed to face along `outward_hint`.
fn add_oriented_quad(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    outward_hint: Vec3,
    uv_scale: Vec2,
    col: [f32; 4],
) {
    let n = (p1 - p0).cross(p2 - p0);
    if n.length_sq() < 1e-10 {
        return;
    }
    if n.dot(outward_hint) >= 0.0 {
        mesh.add_flat_quad(p0, p1, p2, p3, uv_scale, col);
    } else {
        mesh.add_flat_quad(p0, p3, p2, p1, uv_scale, col);
    }
}

/// Emit a flat-shaded triangle guaranteed to face along `outward_hint`.
fn add_oriented_tri(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    outward_hint: Vec3,
    col: [f32; 4],
) {
    let n = (p1 - p0).cross(p2 - p0);
    if n.length_sq() < 1e-10 {
        return;
    }
    if n.dot(outward_hint) >= 0.0 {
        mesh.add_flat_tri(
            p0,
            p1,
            p2,
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
            col,
        );
    } else {
        mesh.add_flat_tri(
            p0,
            p2,
            p1,
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
            col,
        );
    }
}

/// Emit a flat-shaded quad guaranteed to face along `outward_hint`, with world-space edge-proportioned UVs
/// so masonry/basalt never stretches vertically on tall cliff faces or tower walls.
#[allow(clippy::too_many_arguments)]
fn add_world_uv_quad(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    outward_hint: Vec3,
    tile_m: f32,
    v_offset: f32,
    col: [f32; 4],
) {
    let mut n = (p1 - p0).cross(p2 - p0);
    if n.length_sq() < 1e-10 {
        return;
    }
    let u_len = (((p1 - p0).length() + (p2 - p3).length()) * 0.5) / tile_m.max(0.1);
    let v_len = (((p3 - p0).length() + (p2 - p1).length()) * 0.5) / tile_m.max(0.1);
    if n.dot(outward_hint) < 0.0 {
        n = -n;
        let nn = n.normalize();
        let i0 = mesh.push_vert(p0, nn, Vec2::new(0.0, v_offset), col);
        let i1 = mesh.push_vert(p3, nn, Vec2::new(0.0, v_offset + v_len), col);
        let i2 = mesh.push_vert(p2, nn, Vec2::new(u_len, v_offset + v_len), col);
        let i3 = mesh.push_vert(p1, nn, Vec2::new(u_len, v_offset), col);
        mesh.push_quad(i0, i1, i2, i3);
    } else {
        let nn = n.normalize();
        let i0 = mesh.push_vert(p0, nn, Vec2::new(0.0, v_offset), col);
        let i1 = mesh.push_vert(p1, nn, Vec2::new(u_len, v_offset), col);
        let i2 = mesh.push_vert(p2, nn, Vec2::new(u_len, v_offset + v_len), col);
        let i3 = mesh.push_vert(p3, nn, Vec2::new(0.0, v_offset + v_len), col);
        mesh.push_quad(i0, i1, i2, i3);
    }
}

/// Outward-CCW flat-faceted frustum with world-space proportional UVs (zero vertical wall streaking!).
#[allow(clippy::too_many_arguments)]
fn add_tiled_frustum(
    mesh: &mut MeshData,
    base: Vec3,
    rot: Mat3,
    height: f32,
    r_bottom: f32,
    r_top: f32,
    segments: usize,
    cap_bottom: bool,
    cap_top: bool,
    tile_m: f32,
    col: [f32; 4],
) {
    let seg = segments.max(3);
    let inv_tile = 1.0 / tile_m.max(0.1);
    let v0 = base.y * inv_tile;
    let v1 = (base.y + height) * inv_tile;
    let avg_r = (r_bottom + r_top) * 0.5;
    let chord_u = (2.0 * avg_r * (PI / seg as f32).sin()) * inv_tile;

    for i in 0..seg {
        let a0 = (i as f32 / seg as f32) * TAU;
        let a1 = ((i + 1) as f32 / seg as f32) * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let pb0 = base + rot.mul_vec(Vec3::new(c0 * r_bottom, 0.0, s0 * r_bottom));
        let pt0 = base + rot.mul_vec(Vec3::new(c0 * r_top, height, s0 * r_top));
        let pb1 = base + rot.mul_vec(Vec3::new(c1 * r_bottom, 0.0, s1 * r_bottom));
        let pt1 = base + rot.mul_vec(Vec3::new(c1 * r_top, height, s1 * r_top));
        let mid_a = 0.5 * (a0 + a1);
        let n_local = Vec3::new(mid_a.cos(), (r_bottom - r_top) / height.max(1e-4), mid_a.sin()).normalize();
        let n = rot.mul_vec(n_local);
        let u0 = i as f32 * chord_u;
        let u1 = u0 + chord_u;
        let k0 = mesh.push_vert(pb0, n, Vec2::new(u0, v0), col);
        let k1 = mesh.push_vert(pt0, n, Vec2::new(u0, v1), col);
        let k2 = mesh.push_vert(pt1, n, Vec2::new(u1, v1), col);
        let k3 = mesh.push_vert(pb1, n, Vec2::new(u1, v0), col);
        // Outward CCW around +Y: (pt0 - pb0) x (pt1 - pb0) = +Y x +Z = +X
        mesh.push_quad(k0, k1, k2, k3);
    }

    if cap_bottom && r_bottom > 1e-4 {
        let nb = rot.mul_vec(-Vec3::Y);
        let ci = mesh.push_vert(base, nb, Vec2::new(0.0, 0.0), col);
        let ring_start = mesh.vertices.len() as u32;
        for i in 0..=seg {
            let a = (i as f32 / seg as f32) * TAU;
            let (s, c) = a.sin_cos();
            let p = base + rot.mul_vec(Vec3::new(c * r_bottom, 0.0, s * r_bottom));
            mesh.push_vert(p, nb, Vec2::new(c * r_bottom * inv_tile, s * r_bottom * inv_tile), col);
        }
        for i in 0..seg as u32 {
            mesh.push_tri(ci, ring_start + i, ring_start + i + 1);
        }
    }
    if cap_top && r_top > 1e-4 {
        let nt = rot.mul_vec(Vec3::Y);
        let top = base + rot.mul_vec(Vec3::new(0.0, height, 0.0));
        let ci = mesh.push_vert(top, nt, Vec2::new(0.0, 0.0), col);
        let ring_start = mesh.vertices.len() as u32;
        for i in 0..=seg {
            let a = (i as f32 / seg as f32) * TAU;
            let (s, c) = a.sin_cos();
            let p = base + rot.mul_vec(Vec3::new(c * r_top, height, s * r_top));
            mesh.push_vert(p, nt, Vec2::new(c * r_top * inv_tile, s * r_top * inv_tile), col);
        }
        for i in 0..seg as u32 {
            mesh.push_tri(ci, ring_start + i + 1, ring_start + i);
        }
    }
}

/// Right-handed outward-CCW tapered tube segment from `start` to `end` (replaces inward `add_tapered_segment`).
#[allow(clippy::too_many_arguments)]
fn add_tube_segment(
    mesh: &mut MeshData,
    start: Vec3,
    end: Vec3,
    r0: f32,
    r1: f32,
    sides: usize,
    col0: [f32; 4],
    col1: [f32; 4],
    cap_tip: bool,
) {
    let dir = end - start;
    let len = dir.length();
    if len < 1e-4 {
        return;
    }
    let y_axis = dir * (1.0 / len);
    let hint = if y_axis.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let x_axis = hint.cross(y_axis).normalize();
    // Right-handed basis: x_axis x y_axis = z_axis
    let z_axis = x_axis.cross(y_axis).normalize();
    let n_sides = sides.max(3);
    let base_idx = mesh.vertices.len() as u32;
    let slope = (r0 - r1) / len;
    for i in 0..=n_sides {
        let u = i as f32 / n_sides as f32;
        let a = u * TAU;
        let (sa, ca) = a.sin_cos();
        let rad = x_axis * ca + z_axis * sa;
        let p0 = start + rad * r0;
        let p1 = end + rad * r1;
        let n = (rad + y_axis * slope).normalize();
        mesh.push_vert(p0, n, Vec2::new(u, 0.0), col0);
        mesh.push_vert(p1, n, Vec2::new(u, 1.0), col1);
    }
    for i in 0..n_sides as u32 {
        let b0 = base_idx + i * 2;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        // Check: with y_axis=+Y, x_axis=+Z, z_axis=-X -> b0->t0 is +Y, b0->b1 is -X -> (+Y)x(-X) = +Z (outward).
        mesh.push_quad(b0, t0, t1, b1);
    }
    if cap_tip && r1 > 1e-4 {
        let ci = mesh.push_vert(end, y_axis, Vec2::new(0.5, 0.5), col1);
        for i in 0..n_sides as u32 {
            let t0 = base_idx + i * 2 + 1;
            let t1 = t0 + 2;
            mesh.push_tri(ci, t1, t0);
        }
    }
}

/// Multi-segment sinuous tapered tube following a polyline of `(point, radius, color)`.
fn add_tube_chain(mesh: &mut MeshData, pts: &[(Vec3, f32, [f32; 4])], sides: usize, cap_tip: bool) {
    if pts.len() < 2 {
        return;
    }
    for i in 0..(pts.len() - 1) {
        let (p0, r0, c0) = pts[i];
        let (p1, r1, c1) = pts[i + 1];
        let is_last = i + 2 == pts.len();
        add_tube_segment(mesh, p0, p1, r0, r1, sides, c0, c1, cap_tip && is_last);
    }
}

/// Build an arbitrary box aligned horizontally with `fwd` along local +Z (or +X via `right`).
fn add_oriented_box(
    mesh: &mut MeshData,
    center: Vec3,
    half: Vec3,
    fwd_xz: Vec3,
    uv_tile: f32,
    col: [f32; 4],
) {
    let f = Vec3::new(fwd_xz.x, 0.0, fwd_xz.z).normalize();
    let r = Vec3::Y.cross(f).normalize();
    let rot = Mat3::from_cols(r, Vec3::Y, f);
    mesh.add_box(center, half, rot, uv_tile, col);
}

// ---------------------------------------------------------------------------
// Island silhouette profile (shared so castle foundations, anchors, moss & spires align)
// ---------------------------------------------------------------------------

/// Radial extent of the floating basalt plateau around `CASTLE_ISLAND_CENTER` for angle `theta = atan2(lz, lx)`.
fn island_radius_at(theta: f32, seed: u32) -> f32 {
    let c = theta.cos();
    let s = theta.sin();
    // Base wide elliptical landmass: ~26 X (rx=12.6), ~20 Z (rz=9.6)
    let base_rx = 12.6;
    let base_rz = 9.5;
    let mut r = (base_rx * base_rz) / ((base_rz * c).powi(2) + (base_rx * s).powi(2)).sqrt().max(1e-4);

    // Subtle sculpted spurs matching outer castle bastions & chain cliff face:
    // 1) Right cliff anchor bastion facing Void Blade Island (+X, lz ≈ -3.5..+3.5)
    let right_bulge = smoothstep(0.55, 0.96, c) * (0.9 + 0.55 * (s * 4.2).cos().abs());
    r += right_bulge * 1.1;

    // 2) Outer-left ruined tower pinnacle spur (lx ≈ -9.0, lz ≈ +2.5)
    let left_ang = 2.5_f32.atan2(-9.0);
    let d_left = (theta - left_ang).sin().atan2((theta - left_ang).cos()).abs();
    r += smoothstep(0.62, 0.16, d_left) * 1.6;

    // 3) Rear twin-spire ridge (-Z)
    let rear_bulge = smoothstep(0.35, 0.95, -s);
    r += rear_bulge * 0.65;

    // 4) Shallow sculpted notch under West & East sky-bridges for cliff drama
    let notch_e = (theta - 0.56).sin().atan2((theta - 0.56).cos()).abs();
    r -= smoothstep(0.28, 0.04, notch_e) * 0.85;
    let notch_w = (theta - 2.38).sin().atan2((theta - 2.38).cos()).abs();
    r -= smoothstep(0.26, 0.04, notch_w) * 0.75;

    // Multi-frequency angular basalt fracture noise
    let np = Vec2::new(c * 2.2 + 4.1, s * 2.2 + 7.3);
    let crag = fbm2(np, 3, seed.wrapping_add(17)) - 0.5;
    let ridge = (fbm2(np * 2.1, 2, seed.wrapping_add(53)) - 0.5) * 0.75;
    r += crag * 1.9 + ridge * 0.95;
    r.max(7.2)
}

/// Top plateau height variation (rugged dark basalt courtyard base at `CASTLE_BASE_Y`, craggy stepped rim).
fn plateau_y_at(lx: f32, lz: f32, r_frac: f32, seed: u32) -> f32 {
    let flat_mask = smoothstep(0.60, 0.96, r_frac);
    let edge_noise = (fbm2(Vec2::new(lx * 0.28, lz * 0.28), 3, seed.wrapping_add(91)) - 0.5) * 1.15;
    let crag_ridge = (ridged3(Vec3::new(lx * 0.34, 0.7, lz * 0.34), 2, seed.wrapping_add(149)) - 0.45) * 0.72;
    let courtyard_ripple = (fbm2(Vec2::new(lx * 0.42, lz * 0.42), 2, seed.wrapping_add(197)) - 0.5) * 0.16;
    // Slight stepped rocky ridge lip at outer rim before plunging down basalt cliffs
    let rim_lip = smoothstep(0.74, 0.90, r_frac) * 0.28 - smoothstep(0.91, 1.02, r_frac) * 0.76;
    // Extra rocky bump under ruined tower outer edge
    let tower_dist = Vec2::new(lx + 9.0, lz - 2.5).length();
    let tower_pad = smoothstep(3.8, 1.6, tower_dist) * 0.22;
    BASE_Y + courtyard_ripple + flat_mask * (edge_noise + crag_ridge) + rim_lip + tower_pad * (1.0 - flat_mask * 0.5)
}

// ---------------------------------------------------------------------------
// 1. Floating Island Mass (`castle_island`)
// ---------------------------------------------------------------------------

fn build_island_core(stone: &mut MeshData, seed: u32) {
    let lon = 48usize;
    let profile_levels: &[(f32, f32, f32)] = &[
        // (y_offset_from_base, radius_scale, crag_amp)
        (0.0, 1.00, 0.25),   // 0: Plateau rim
        (-0.85, 1.04, 0.55), // 1: Upper cliff brow overhang
        (-2.3, 0.97, 0.72),  // 2: Steep basalt upper wall
        (-3.9, 1.01, 0.82),  // 3: Stepped rock ledge projecting out
        (-5.8, 0.88, 0.90),  // 4: Deep undercut cliff waist
        (-7.9, 0.74, 0.85),  // 5: Fractured lower stratum
        (-10.2, 0.56, 0.78), // 6: Converging jagged keel
        (-12.8, 0.34, 0.62), // 7: Deep root keel
        (-15.6, 0.16, 0.38), // 8: Lower jagged tail
    ];

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(profile_levels.len());
    for (li, &(dy, r_scale, crag_amp)) in profile_levels.iter().enumerate() {
        let mut ring = Vec::with_capacity(lon);
        for i in 0..lon {
            let theta = (i as f32 / lon as f32) * TAU;
            let (s, c) = theta.sin_cos();
            let base_r = island_radius_at(theta, seed);
            let sample_p = Vec3::new(c * 2.1, li as f32 * 0.75, s * 2.1);
            let n1 = fbm3(sample_p, 3, seed.wrapping_add(211)) - 0.5;
            let n2 = ridged3(sample_p * 1.45, 2, seed.wrapping_add(317)) - 0.45;
            let mut r = base_r * r_scale + (n1 * 1.6 + n2 * 0.95) * crag_amp;
            // Ensure right anchor face stays proud around anchor depths (levels 1..4)
            if li >= 1 && li <= 4 && c > 0.78 {
                let anchor_boost = smoothstep(0.78, 0.96, c) * (1.0 - (li as f32 - 2.5).abs() * 0.22);
                r = r.max(12.25 + anchor_boost * 0.65);
            }
            let y_jitter = if li == 0 {
                plateau_y_at(c * r, s * r, 0.98, seed)
            } else {
                BASE_Y + dy + n1 * (0.55 + li as f32 * 0.14) + n2 * 0.35
            };
            ring.push(wpos(c * r, y_jitter, s * r));
        }
        rings.push(ring);
    }

    // Build top plateau from 3 concentric rocky rings so top catches moody moonlight cleanly
    let top_rings_frac = [0.32_f32, 0.68_f32];
    let center_top = wpos(0.0, BASE_Y + 0.08, 0.0);
    let mut inner_rings: Vec<Vec<Vec3>> = Vec::with_capacity(2);
    for &frac in &top_rings_frac {
        let mut ring = Vec::with_capacity(lon);
        for i in 0..lon {
            let theta = (i as f32 / lon as f32) * TAU;
            let (s, c) = theta.sin_cos();
            let base_r = island_radius_at(theta, seed) * frac;
            let y = plateau_y_at(c * base_r, s * base_r, frac, seed);
            ring.push(wpos(c * base_r, y, s * base_r));
        }
        inner_rings.push(ring);
    }

    // Darker moody obsidian-basalt palette matching Void Blade Island (no pale lilac plateau wash!)
    let top_col_base = [0.54, 0.52, 0.66];
    let cliff_mid = [0.56, 0.52, 0.68];
    let cliff_deep = [0.30, 0.28, 0.42];

    // Top cap fan -> inner_rings[0]
    for i in 0..lon {
        let j = (i + 1) % lon;
        let v_noise = fbm2(Vec2::new(i as f32 * 0.45, 0.5), 2, seed.wrapping_add(13));
        let col = tint(top_col_base, 0.74 + v_noise * 0.28, 0.03);
        add_oriented_tri(stone, center_top, inner_rings[0][j], inner_rings[0][i], Vec3::Y, col);
    }
    // Top rings with proportional world-space basalt tiling
    let all_top = [&inner_rings[0], &inner_rings[1], &rings[0]];
    for r_idx in 0..2 {
        for i in 0..lon {
            let j = (i + 1) % lon;
            let p0 = all_top[r_idx][i];
            let p1 = all_top[r_idx][j];
            let p2 = all_top[r_idx + 1][j];
            let p3 = all_top[r_idx + 1][i];
            let v_noise = fbm2(Vec2::new(i as f32 * 0.42, r_idx as f32 * 1.7), 2, seed.wrapping_add(31));
            let rim_dark = if r_idx == 1 { 0.88 } else { 1.0 };
            let col = tint(top_col_base, (0.72 + v_noise * 0.30) * rim_dark, if r_idx == 1 { 0.06 } else { 0.02 });
            add_world_uv_quad(stone, p0, p1, p2, p3, Vec3::Y, 3.8, r_idx as f32 * 0.9, col);
        }
    }

    // Steep stratified cliff walls down to keel (horizontal world-space UVs!)
    for li in 0..(rings.len() - 1) {
        let t_depth = li as f32 / (rings.len() - 2) as f32;
        let strata_band = if li % 2 == 0 { 1.06 } else { 0.84 };
        for i in 0..lon {
            let j = (i + 1) % lon;
            let p0 = rings[li][i];
            let p1 = rings[li + 1][i];
            let p2 = rings[li + 1][j];
            let p3 = rings[li][j];
            let mid = (p0 + p1 + p2 + p3) * 0.25 - BASE_CENTER;
            let out_dir = Vec3::new(mid.x, -t_depth * 0.9 - 0.15, mid.z).normalize();
            let n = fbm3(mid * 0.26, 2, seed.wrapping_add(409));
            let shade = strata_band * (0.72 + n * 0.40);
            let col_rgb = [
                lerp(cliff_mid[0], cliff_deep[0], t_depth),
                lerp(cliff_mid[1], cliff_deep[1], t_depth),
                lerp(cliff_mid[2], cliff_deep[2], t_depth),
            ];
            let edge_glow = if li <= 1 { 0.06 } else { 0.0 };
            // Pass horizontal edge first (p0->p3) so U runs horizontally and V runs vertically without stretching!
            add_world_uv_quad(
                stone,
                p3,
                p0,
                p1,
                p2,
                out_dir,
                4.2,
                -mid.y / 4.2,
                tint(col_rgb, shade, edge_glow),
            );
        }
    }

    // Close bottom keel into a jagged hanging point around y ≈ -19.2
    let keel_tip = wpos(-0.8, -19.2, -0.4);
    let last_ring = rings.last().unwrap();
    for i in 0..lon {
        let j = (i + 1) % lon;
        let col = tint(cliff_deep, 0.72 + (i % 3) as f32 * 0.08, 0.0);
        add_oriented_tri(stone, last_ring[i], keel_tip, last_ring[j], -Vec3::Y, col);
    }
}

/// Build a sharp, flat-faceted hanging basalt spire plunging downward into the abyss.
#[allow(clippy::too_many_arguments)]
fn add_hanging_spire(
    stone: &mut MeshData,
    base_center: Vec3,
    top_radius: f32,
    length: f32,
    cant: Vec3,
    sides: usize,
    tiers: usize,
    rng: &mut Rng,
    seed: u32,
) {
    let segs = sides.max(5);
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(tiers);
    for t_i in 0..tiers {
        let frac = t_i as f32 / tiers as f32;
        // Slight outward bulge near socket then sharp concave taper
        let rad = top_radius * (1.0 - frac).powf(1.18) * if t_i == 0 { 1.08 } else { 1.0 };
        let cy = base_center.y - frac * length;
        let cx = base_center.x + cant.x * frac * frac;
        let cz = base_center.z + cant.z * frac * frac;
        let twist = frac * rng.range(-0.35, 0.35);
        let mut ring = Vec::with_capacity(segs);
        for s_i in 0..segs {
            let a = (s_i as f32 / segs as f32) * TAU + twist;
            let (sa, ca) = a.sin_cos();
            let np = Vec3::new(ca * 1.4 + base_center.x * 0.2, frac * 2.5, sa * 1.4 + base_center.z * 0.2);
            let disp = 0.72 + ridged3(np, 2, seed.wrapping_add(t_i as u32 * 37)) * 0.52;
            ring.push(Vec3::new(cx + ca * rad * disp, cy + rng.range(-0.22, 0.22) * frac, cz + sa * rad * disp));
        }
        rings.push(ring);
    }
    let tip = Vec3::new(base_center.x + cant.x, base_center.y - length, base_center.z + cant.z);
    for t_i in 0..(tiers - 1) {
        let depth_t = t_i as f32 / tiers as f32;
        for s_i in 0..segs {
            let s_j = (s_i + 1) % segs;
            let p0 = rings[t_i][s_i];
            let p1 = rings[t_i + 1][s_i];
            let p2 = rings[t_i + 1][s_j];
            let p3 = rings[t_i][s_j];
            let mid = (p0 + p1 + p2 + p3) * 0.25;
            let out_h = Vec3::new(mid.x - base_center.x - cant.x * depth_t, -0.22, mid.z - base_center.z - cant.z * depth_t);
            let shade = lerp(0.84, 0.38, depth_t) * rng.range(0.85, 1.15);
            add_world_uv_quad(
                stone,
                p3,
                p0,
                p1,
                p2,
                out_h,
                3.8,
                depth_t * (length / 3.8),
                tint([0.54, 0.50, 0.68], shade, 0.02 * (1.0 - depth_t)),
            );
        }
    }
    // Close top into rock body just in case a spire peeks out from overhang
    for s_i in 0..segs {
        let s_j = (s_i + 1) % segs;
        add_oriented_tri(stone, base_center, rings[0][s_j], rings[0][s_i], Vec3::Y, tint([0.48, 0.45, 0.62], 0.85, 0.0));
    }
    // Jagged tip cone
    let last = rings.last().unwrap();
    for s_i in 0..segs {
        let s_j = (s_i + 1) % segs;
        let out_h = (last[s_i] + last[s_j]) * 0.5 - Vec3::new(tip.x, last[s_i].y, tip.z);
        add_oriented_tri(
            stone,
            last[s_i],
            tip,
            last[s_j],
            out_h + Vec3::new(0.0, -0.5, 0.0),
            tint([0.30, 0.27, 0.42], rng.range(0.75, 1.05), 0.0),
        );
    }
}

fn build_island_spires_and_outcrops(stone: &mut MeshData, rng: &mut Rng, seed: u32) {
    // Hero hanging spires plunging down to y ≈ -24.5
    let hero_spires: &[(f32, f32, f32, f32, f32, f32, f32, usize)] = &[
        // (lx, y_base, lz, radius, length, cant_x, cant_z, sides)
        (-1.2, -5.8, -0.6, 4.1, 18.8, -0.5, 0.3, 7),  // Deepest central spire -> y ≈ -24.6
        (-8.6, -4.4, 2.2, 2.7, 16.8, -1.2, 0.6, 6),   // Under ruined tower -> y ≈ -21.2
        (7.5, -4.2, 1.9, 2.8, 16.5, 0.9, 0.4, 6),     // Under right-front spire -> y ≈ -20.7
        (4.6, -4.8, -5.2, 2.5, 14.8, 0.5, -0.7, 6),   // Under rear-right spire
        (-6.2, -4.6, -4.9, 2.4, 14.4, -0.6, -0.5, 6), // Under rear-left spire
        (-4.4, -6.5, 3.8, 2.1, 13.5, -0.4, 0.6, 6),
        (2.8, -6.2, 4.2, 2.0, 12.8, 0.3, 0.5, 6),
        (0.4, -6.8, -4.2, 2.2, 13.4, 0.1, -0.5, 6),
        (9.8, -3.5, -1.6, 1.8, 11.8, 1.1, -0.3, 5),
        (-10.8, -2.8, -1.2, 1.6, 10.6, -0.9, -0.2, 5),
        (-3.2, -7.2, 1.2, 1.4, 11.2, -0.3, 0.2, 5),
        (5.4, -6.4, 0.4, 1.5, 10.8, 0.6, 0.1, 5),
        (-7.6, -4.8, 5.2, 1.3, 9.5, -0.5, 0.7, 5),
        (1.8, -6.0, 6.2, 1.3, 8.8, 0.2, 0.5, 5),
        (-2.6, -5.6, -6.9, 1.4, 9.8, -0.4, -0.5, 5),
        (8.6, -3.4, 4.1, 1.3, 9.2, 0.7, 0.5, 5),
    ];
    for (idx, &(lx, wy, lz, r, len, cx, cz, sides)) in hero_spires.iter().enumerate() {
        add_hanging_spire(
            stone,
            wpos(lx, wy, lz),
            r,
            len,
            Vec3::new(cx, 0.0, cz),
            sides,
            5,
            rng,
            seed.wrapping_add(500 + idx as u32 * 43),
        );
    }

    // 30 angular basalt cliff shelf outcrops breaking up the silhouette around the perimeter
    // (kept clear of the right parallel chain anchor corridor c > 0.78 && |s| < 0.42)
    for i in 0..30 {
        let theta = (i as f32 / 30.0) * TAU + rng.range(-0.08, 0.08);
        let (s, c) = theta.sin_cos();
        if c > 0.78 && s.abs() < 0.42 {
            continue;
        }
        let rim_r = island_radius_at(theta, seed) * rng.range(0.84, 1.03);
        let wy = rng.range(-5.2, 1.05);
        let sx = rng.range(1.6, 3.4);
        let sy = rng.range(0.95, 2.5);
        let sz = rng.range(1.4, 2.9);
        let center = wpos(c * rim_r, wy, s * rim_r);
        let out_seed = seed.wrapping_add(800 + i as u32 * 29);
        stone.add_displaced_sphere(center, Vec3::new(sx, sy, sz), 5, 7, true, |d| {
            let n = ridged3(d * 2.3, 2, out_seed);
            // Flatten top slightly like stepped sedimentary basalt ledge
            let y_flat = if d.y > 0.32 { 0.80 } else { 1.0 };
            let disp = (0.74 + n * 0.48) * y_flat;
            let shade = lerp(0.46, 0.96, clamp(d.y * 0.5 + 0.5, 0.0, 1.0));
            (disp, tint([0.56, 0.53, 0.69], shade, if d.y > 0.55 { 0.05 } else { 0.0 }))
        });
    }

    // 20 jagged plateau-rim rock ridges & stepped basalt boulders framing the courtyard perimeter
    for i in 0..20 {
        let theta = (i as f32 / 20.0) * TAU + rng.range(-0.09, 0.09);
        let (s, c) = theta.sin_cos();
        if c > 0.74 && s.abs() < 0.44 {
            continue;
        }
        let rim_r = island_radius_at(theta, seed) * rng.range(0.86, 0.99);
        let base_y = plateau_y_at(c * rim_r, s * rim_r, 0.94, seed) + rng.range(-0.35, 0.25);
        let sx = rng.range(1.2, 2.4);
        let sy = rng.range(0.75, 1.55);
        let sz = rng.range(1.1, 2.2);
        let r_seed = seed.wrapping_add(991 + i as u32 * 41);
        stone.add_displaced_sphere(wpos(c * rim_r, base_y, s * rim_r), Vec3::new(sx, sy, sz), 5, 7, true, |d| {
            let n = ridged3(d * 2.6, 2, r_seed);
            let facet_top = if d.y > 0.25 { 0.88 + n * 0.25 } else { 0.92 };
            let disp = (0.72 + n * 0.52) * facet_top;
            let shade = lerp(0.48, 0.92, clamp(d.y * 0.5 + 0.5, 0.0, 1.0));
            (disp, tint([0.52, 0.49, 0.65], shade, if d.y > 0.52 { 0.06 } else { 0.0 }))
        });
    }
}

/// Build heavy hanging twisted roots & tendrils (`DeadWood`) plunging off cliff overhangs.
fn build_hanging_roots(wood: &mut MeshData, rng: &mut Rng, seed: u32) {
    let count = 24usize;
    for i in 0..count {
        let theta = (i as f32 / count as f32) * TAU + rng.range(-0.08, 0.08);
        let (s, c) = theta.sin_cos();
        // Keep right parallel chain corridor completely clear of hanging roots
        if c > 0.80 && s.abs() < 0.44 {
            continue;
        }
        let r_start = island_radius_at(theta, seed) * rng.range(0.76, 0.99);
        let start_y = rng.range(-1.6, 1.35);
        let root_len = rng.range(6.0, 15.5);
        let base_r = rng.range(0.14, 0.30);
        let segs = 10usize;
        let mut pts = Vec::with_capacity(segs + 1);
        let radial = Vec3::new(c, 0.0, s);
        let tangent = Vec3::new(-s, 0.0, c);
        let root_seed = seed.wrapping_add(1200 + i as u32 * 61);
        let mut p = wpos(c * r_start, start_y, s * r_start);
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            let rad = lerp(base_r, 0.028, t.powf(0.82));
            let col = lerp_col([0.92, 0.80, 0.88, 0.0], [0.46, 0.36, 0.48, 0.0], t);
            pts.push((p, rad, col));
            let sway_r = (fbm2(Vec2::new(t * 2.8, i as f32 * 0.7), 2, root_seed) - 0.5) * 1.1;
            let sway_t = (fbm2(Vec2::new(t * 3.1 + 7.2, i as f32 * 0.9), 2, root_seed.wrapping_add(19)) - 0.5) * 1.3;
            // Arch outward briefly off cliff lip, then droop inward beneath island like gnarled tendrils
            let out_bias = if t < 0.25 { 0.42 } else { -0.18 * (t - 0.25) };
            let step = radial * (out_bias + sway_r * 0.45)
                + tangent * (sway_t * 0.52)
                + Vec3::new(0.0, -root_len / segs as f32, 0.0);
            p += step;
        }
        add_tube_chain(wood, &pts, 5, true);

        // Add 1–2 curling forked side tendrils on longer roots
        let fork_count = if root_len > 10.0 { 2 } else { 1 };
        for f_i in 0..fork_count {
            let idx = (3 + f_i * 3).min(pts.len() - 2);
            let (mut fp, fr0, _) = pts[idx];
            let f_dir = (tangent * rng.range(-1.0, 1.0) + radial * rng.range(0.1, 0.9)).normalize();
            let f_len = rng.range(2.2, 5.2);
            let f_segs = 5usize;
            let mut fpts = Vec::with_capacity(f_segs + 1);
            for k in 0..=f_segs {
                let ft = k as f32 / f_segs as f32;
                let fr = lerp(fr0 * 0.72, 0.018, ft);
                let col = lerp_col([0.78, 0.66, 0.76, 0.0], [0.38, 0.30, 0.42, 0.0], ft);
                fpts.push((fp, fr, col));
                fp += f_dir * (0.45 * (1.0 - ft)) + Vec3::new(0.0, -f_len / f_segs as f32, 0.0)
                    + tangent * (rng.range(-0.28, 0.28));
            }
            add_tube_chain(wood, &fpts, 4, true);
        }
    }
}

/// Build layered hanging dark moss curtains & clumps (`DarkMoss`, double-sided) along cliff rims & ledges.
fn build_moss_drapes(moss: &mut MeshData, rng: &mut Rng, seed: u32) {
    let drape_count = 32usize;
    for i in 0..drape_count {
        let theta = (i as f32 / drape_count as f32) * TAU + rng.range(-0.07, 0.07);
        let (s, c) = theta.sin_cos();
        let rad = island_radius_at(theta, seed) * rng.range(0.95, 1.05);
        let top_y = if i % 4 == 0 {
            plateau_y_at(c * rad, s * rad, 0.97, seed) + 0.08
        } else {
            rng.range(-2.6, 1.45)
        };
        let radial = Vec3::new(c, 0.0, s);
        let tang = Vec3::new(-s, 0.0, c);
        let anchor = wpos(c * rad, top_y, s * rad);
        let strips = 3usize;
        let strip_w = rng.range(0.55, 0.98);
        for st in 0..strips {
            let offset = (st as f32 - 1.0) * strip_w * 0.86;
            let len = rng.range(1.6, 4.4) * (1.0 - (st as f32 - 1.0).abs() * 0.22);
            let rows = 4usize;
            let mut prev_l = anchor + tang * (offset - strip_w * 0.5) + radial * 0.14;
            let mut prev_r = anchor + tang * (offset + strip_w * 0.5) + radial * 0.14;
            let mut v0 = 0.0_f32;
            for r_i in 1..=rows {
                let v1 = r_i as f32 / rows as f32;
                let narrow = 1.0 - v1 * 0.34;
                let wave = (fbm2(Vec2::new(i as f32 * 0.8 + st as f32, v1 * 3.0), 2, seed.wrapping_add(1601)) - 0.5) * 0.32;
                let out_push = 0.14 + (v1 * PI).sin() * 0.22 + wave;
                let center = anchor + tang * (offset + wave * 0.5) + radial * out_push - Vec3::Y * (v1 * len);
                let hw = strip_w * 0.52 * narrow * rng.range(0.85, 1.08);
                let next_l = center - tang * hw;
                let next_r = center + tang * hw;
                let col = lerp_col([0.82, 0.96, 0.92, 0.08], [0.46, 0.56, 0.58, 0.0], v1);
                if r_i == rows {
                    // Ragged hanging fringe point
                    let tip = center - Vec3::Y * rng.range(0.35, 0.78) + radial * 0.06;
                    add_oriented_tri(moss, prev_l, prev_r, tip, radial, col);
                } else {
                    add_oriented_quad(moss, prev_l, prev_r, next_r, next_l, radial, Vec2::new(1.0, v1 - v0), col);
                }
                prev_l = next_l;
                prev_r = next_r;
                v0 = v1;
            }
        }
    }
}

/// Build 16 orbiting angular displaced rock fragments around and beneath Castle Island.
fn build_satellite_rocks(stone: &mut MeshData, rng: &mut Rng, seed: u32) {
    let sats: &[(f32, f32, f32, f32)] = &[
        // (lx, wy, lz, approx_radius) — kept clear of the right parallel chain corridor!
        (-16.2, -1.8, 3.8, 1.75),
        (-14.8, -8.5, -2.5, 1.45),
        (-12.5, -13.6, 5.2, 1.15),
        (-17.4, 3.5, -6.4, 1.30),
        (-11.8, 2.2, -12.6, 1.65),
        (-4.8, -16.8, 7.6, 1.50),
        (1.8, -18.5, -6.8, 1.35),
        (7.2, -14.2, 9.8, 1.10),
        (13.8, -10.8, 7.8, 1.55),
        (12.2, -13.4, -9.2, 1.40),
        (5.4, 4.8, -13.8, 1.25),
        (-3.6, -11.5, -12.2, 1.80),
        (-14.5, -5.2, 10.6, 0.95),
        (0.5, -15.2, 12.2, 0.85),
        (-18.2, -11.2, -9.6, 1.05),
        (9.8, -8.4, -12.4, 0.90),
    ];
    for (i, &(lx, wy, lz, r)) in sats.iter().enumerate() {
        let s_seed = seed.wrapping_add(2000 + i as u32 * 53);
        let scale = Vec3::new(
            r * rng.range(0.85, 1.32),
            r * rng.range(0.75, 1.45),
            r * rng.range(0.80, 1.28),
        );
        stone.add_displaced_sphere(wpos(lx, wy, lz), scale, 5, 7, true, |d| {
            let n = ridged3(d * 2.2, 2, s_seed);
            // Slight icicle taper downward like broken floating basalt chunks
            let taper = if d.y < 0.0 { 1.0 + d.y * 0.35 } else { 0.92 };
            let disp = (0.68 + n * 0.54) * taper;
            let shade = lerp(0.42, 0.90, clamp(d.y * 0.5 + 0.5, 0.0, 1.0));
            (disp, tint([0.54, 0.50, 0.68], shade, if d.y > 0.55 { 0.07 } else { 0.0 }))
        });
    }
}

/// Subtle violet crystal shards erupting from lower rock fissures (restrained vs Void Blade Island).
fn build_void_crystal_accents(crystals: &mut MeshData, rng: &mut Rng) {
    let clusters: &[(f32, f32, f32, Vec3, usize)] = &[
        (-8.2, -3.6, 4.6, Vec3::new(-0.6, -0.3, 0.7), 5),
        (6.4, -3.2, 4.8, Vec3::new(0.6, -0.2, 0.75), 5),
        (-2.0, -7.8, 3.8, Vec3::new(-0.2, -0.5, 0.8), 4),
        (9.2, -4.6, -4.2, Vec3::new(0.75, -0.3, -0.5), 4),
        (-9.6, -4.5, -3.8, Vec3::new(-0.7, -0.35, -0.55), 5),
        (2.8, -8.8, -2.8, Vec3::new(0.3, -0.6, -0.6), 4),
        (-4.5, -10.5, -0.8, Vec3::new(-0.4, -0.7, -0.2), 4),
    ];
    for &(lx, wy, lz, dir, count) in clusters {
        let base = wpos(lx, wy, lz);
        let main_d = dir.normalize();
        for k in 0..count {
            let jitter = Vec3::new(rng.range(-0.35, 0.35), rng.range(-0.25, 0.25), rng.range(-0.35, 0.35));
            let d = (main_d + jitter).normalize();
            let len = rng.range(1.1, 2.55) * if k == 0 { 1.25 } else { 0.85 };
            let rad = rng.range(0.16, 0.34);
            let off = Vec3::new(rng.range(-0.45, 0.45), rng.range(-0.35, 0.35), rng.range(-0.45, 0.45));
            crystals.add_crystal_shard(
                base + off,
                d,
                len,
                rad,
                5,
                [0.62, 0.34, 0.94, 0.55],
                [0.95, 0.60, 1.0, 1.0],
            );
        }
    }
}

/// Heavy forged iron-and-stone bastion clamps embedded solidly behind the 2 parallel chain anchors.
fn build_chain_anchor_bastions(stone: &mut MeshData, castle_stone: &mut MeshData, anchors: &[Vec3]) {
    for &a in anchors {
        // Deep cliff rock buttress socket backing the anchor flush into the east cliff face
        stone.add_box(
            a + Vec3::new(-1.55, 0.0, 0.0),
            Vec3::new(1.75, 1.55, 1.55),
            Mat3::IDENTITY,
            0.28,
            tint([0.54, 0.50, 0.66], 0.92, 0.03),
        );
        // Heavy carved masonry mooring pier block projecting around chain bite point
        castle_stone.add_box(
            a + Vec3::new(-0.74, 0.0, 0.0),
            Vec3::new(0.95, 1.05, 1.08),
            Mat3::IDENTITY,
            0.30,
            tint([0.78, 0.74, 0.94], 0.95, 0.10),
        );
        // Forged dark mooring collar frame + upper/lower clamp jaws gripping the chain eye
        castle_stone.add_box(
            a + Vec3::new(-0.18, 0.0, 0.0),
            Vec3::new(0.36, 0.68, 0.72),
            Mat3::IDENTITY,
            0.34,
            tint([0.46, 0.43, 0.58], 1.0, 0.22),
        );
        for sy in [-0.46_f32, 0.46_f32] {
            castle_stone.add_box(
                a + Vec3::new(0.14, sy, 0.0),
                Vec3::new(0.32, 0.16, 0.42),
                Mat3::IDENTITY,
                0.38,
                tint([0.40, 0.38, 0.52], 1.0, 0.25),
            );
        }
        // Heavy mooring lock pin bridging clamp jaws right at anchor coordinate
        castle_stone.add_box(
            a + Vec3::new(0.24, 0.0, 0.0),
            Vec3::new(0.12, 0.58, 0.12),
            Mat3::IDENTITY,
            0.40,
            tint([0.36, 0.34, 0.48], 1.0, 0.28),
        );
        // Diagonal supporting corbel bracket & tension gusset plunging beneath clamp into cliff
        let corb = a + Vec3::new(-0.92, -1.32, 0.0);
        castle_stone.add_box(
            corb,
            Vec3::new(0.78, 0.52, 0.78),
            Mat3::from_euler_yxz(0.0, 0.0, 0.44),
            0.30,
            tint([0.56, 0.52, 0.70], 0.90, 0.04),
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Gothic Architecture Helpers (`gothic_castle`)
// ---------------------------------------------------------------------------

/// Tall glowing purple pointed-arch lancet window mapped cleanly to `castle_window_emission.png` (u,v in [0,1]),
/// framed with projecting 3D stone sill, jamb shafts, pointed hood-molding, and slim tracery mullion.
fn add_lancet_window(
    stone: &mut MeshData,
    window: &mut MeshData,
    base_center: Vec3,
    normal: Vec3,
    width: f32,
    height: f32,
) {
    let n = Vec3::new(normal.x, 0.0, normal.z).normalize();
    let r = Vec3::Y.cross(n).normalize(); // r x Y = n
    let hw = width * 0.5;
    let spring_y = height * 0.58;
    let glow_off = n * 0.075;
    let col_win = [1.0, 0.96, 1.0, 1.0];

    // Lower rectangular glowing pane
    let b_l = base_center - r * hw + glow_off;
    let b_r = base_center + r * hw + glow_off;
    let s_l = b_l + Vec3::Y * spring_y;
    let s_r = b_r + Vec3::Y * spring_y;
    let i0 = window.push_vert(b_l, n, Vec2::new(0.0, 0.0), col_win);
    let i1 = window.push_vert(b_r, n, Vec2::new(1.0, 0.0), col_win);
    let i2 = window.push_vert(s_r, n, Vec2::new(1.0, 0.58), col_win);
    let i3 = window.push_vert(s_l, n, Vec2::new(0.0, 0.58), col_win);
    window.push_quad(i0, i1, i2, i3);

    // Pointed gothic lancet arch above spring line
    let arch_steps = 4usize;
    let mut prev_l = s_l;
    let mut prev_r = s_r;
    let mut prev_u = 0.0_f32;
    let mut prev_v = 0.58_f32;
    for st in 1..=arch_steps {
        let t = st as f32 / arch_steps as f32;
        let w_frac = (1.0 - t).powf(0.72);
        let y_frac = lerp(0.58, 1.0, t.powf(0.88));
        let u_l = 0.5 - 0.5 * w_frac;
        let u_r = 0.5 + 0.5 * w_frac;
        let cur_y = height * y_frac;
        if st == arch_steps {
            let apex = base_center + Vec3::Y * height + glow_off;
            let a0 = window.push_vert(prev_l, n, Vec2::new(prev_u, prev_v), col_win);
            let a1 = window.push_vert(prev_r, n, Vec2::new(1.0 - prev_u, prev_v), col_win);
            let a2 = window.push_vert(apex, n, Vec2::new(0.5, 1.0), col_win);
            window.push_tri(a0, a1, a2);
        } else {
            let cur_l = base_center - r * (hw * w_frac) + Vec3::Y * cur_y + glow_off;
            let cur_r = base_center + r * (hw * w_frac) + Vec3::Y * cur_y + glow_off;
            let a0 = window.push_vert(prev_l, n, Vec2::new(prev_u, prev_v), col_win);
            let a1 = window.push_vert(prev_r, n, Vec2::new(1.0 - prev_u, prev_v), col_win);
            let a2 = window.push_vert(cur_r, n, Vec2::new(u_r, y_frac), col_win);
            let a3 = window.push_vert(cur_l, n, Vec2::new(u_l, y_frac), col_win);
            window.push_quad(a0, a1, a2, a3);
            prev_l = cur_l;
            prev_r = cur_r;
            prev_u = u_l;
            prev_v = y_frac;
        }
    }

    // 3D Stone surround frame (subtle violet bounce glow tint along window reveals!)
    let frame_col = tint([1.06, 0.92, 1.24], 0.96, 0.16);
    let sill_col = tint([0.92, 0.86, 1.08], 0.90, 0.08);
    let rot = Mat3::from_cols(r, Vec3::Y, n);
    // Sill
    stone.add_box(base_center + n * 0.12 - Vec3::Y * 0.07, Vec3::new(hw + 0.18, 0.09, 0.16), rot, 0.5, sill_col);
    // Side jambs
    let jamb_h = spring_y * 0.5 + 0.03;
    stone.add_box(base_center - r * (hw + 0.07) + Vec3::Y * (jamb_h) + n * 0.10, Vec3::new(0.075, jamb_h, 0.12), rot, 0.5, frame_col);
    stone.add_box(base_center + r * (hw + 0.07) + Vec3::Y * (jamb_h) + n * 0.10, Vec3::new(0.075, jamb_h, 0.12), rot, 0.5, frame_col);
    // Sloped hood arch ribs on both sides
    for side in [-1.0_f32, 1.0_f32] {
        let p_mid = base_center + r * (side * hw * 0.56) + Vec3::Y * lerp(spring_y, height, 0.52) + n * 0.12;
        let tilt = side * 0.58;
        let hood_rot = Mat3::from_cols(
            r * tilt.cos() + Vec3::Y * tilt.sin(),
            -r * tilt.sin() + Vec3::Y * tilt.cos(),
            n,
        );
        let rib_len = ((hw * 1.12).powi(2) + (height - spring_y).powi(2)).sqrt() * 0.56;
        stone.add_box(p_mid, Vec3::new(0.085, rib_len, 0.13), hood_rot, 0.5, frame_col);
    }
    // Thin center mullion + transom for crisp gothic stained-glass tracery up close
    if width >= 0.72 {
        stone.add_box(
            base_center + Vec3::Y * (height * 0.44) + n * 0.095,
            Vec3::new(0.032, height * 0.44, 0.035),
            rot,
            0.5,
            tint([0.55, 0.48, 0.68], 0.9, 0.0),
        );
        stone.add_box(
            base_center + Vec3::Y * (spring_y * 0.96) + n * 0.095,
            Vec3::new(hw, 0.032, 0.035),
            rot,
            0.5,
            tint([0.55, 0.48, 0.68], 0.9, 0.0),
        );
    }
}

/// Add a single corbel + crenel battlement run along an axis/direction.
#[allow(clippy::too_many_arguments)]
fn add_battlement_run(
    stone: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    out_normal: Vec3,
    parapet_h: f32,
    thickness: f32,
    corbels: bool,
    step_target: f32,
) {
    let span_v = p1 - p0;
    let span_len = span_v.length();
    if span_len < 0.25 {
        return;
    }
    let n = Vec3::new(out_normal.x, 0.0, out_normal.z).normalize();
    let x_rh = Vec3::Y.cross(n).normalize(); // Guarantees right-handed basis (det = +1)
    let rot = Mat3::from_cols(x_rh, Vec3::Y, n);
    let mid = (p0 + p1) * 0.5;

    // Walkway ledge / overhanging cornice
    let overhang = if corbels { 0.28 } else { 0.06 };
    stone.add_box(
        mid + n * (overhang * 0.5) - Vec3::Y * 0.12,
        Vec3::new(span_len * 0.5 + overhang * 0.5, 0.16, thickness * 0.5 + overhang * 0.55),
        rot,
        0.5,
        tint([0.92, 0.88, 1.06], 0.94, 0.08),
    );
    // Low continuous parapet breastwork
    let breast_h = parapet_h * 0.52;
    stone.add_box(
        mid + n * (overhang * 0.6) + Vec3::Y * (breast_h * 0.5),
        Vec3::new(span_len * 0.5 + overhang * 0.2, breast_h * 0.5, thickness * 0.42),
        rot,
        0.48,
        tint([0.96, 0.92, 1.10], 0.95, 0.10),
    );
    // Real individual merlon blocks + coping caps
    let count = ((span_len / step_target).round() as usize).max(2);
    let cell = span_len / count as f32;
    let merlon_w = cell * 0.56;
    let merlon_h = parapet_h * 0.56;
    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32;
        let mp = p0.lerp(p1, t) + n * (overhang * 0.6) + Vec3::Y * (breast_h + merlon_h * 0.5);
        stone.add_box(mp, Vec3::new(merlon_w * 0.5, merlon_h * 0.5, thickness * 0.44), rot, 0.55, tint([1.02, 0.98, 1.16], 0.96, 0.14));
        stone.add_box(mp + Vec3::Y * (merlon_h * 0.5 + 0.045), Vec3::new(merlon_w * 0.55, 0.055, thickness * 0.50), rot, 0.55, tint([1.08, 1.04, 1.24], 0.98, 0.18));
    }
    // Corbeled machicolation brackets underneath walkway
    if corbels {
        let c_count = ((span_len / 0.85).round() as usize).max(3);
        for i in 0..c_count {
            let t = (i as f32 + 0.5) / c_count as f32;
            let cp = p0.lerp(p1, t) + n * (overhang * 0.65);
            stone.add_box(cp - Vec3::Y * 0.40, Vec3::new(0.11, 0.20, 0.22), rot, 0.6, tint([0.74, 0.70, 0.88], 0.92, 0.04));
            stone.add_box(cp - Vec3::Y * 0.66 - n * 0.09, Vec3::new(0.09, 0.14, 0.14), rot, 0.6, tint([0.62, 0.58, 0.76], 0.88, 0.0));
        }
    }
}

/// Steep ribbed gothic needle spire roof (flared eaves skirt + concave taper + 8 raised ribs + finial).
#[allow(clippy::too_many_arguments)]
fn add_ribbed_spire(
    roof: &mut MeshData,
    stone: &mut MeshData,
    base_center: Vec3,
    r_base: f32,
    height: f32,
    sides: usize,
    with_dormers: bool,
    finial_h: f32,
) {
    let n = sides.max(6);
    let levels: &[(f32, f32)] = &[
        (0.00, 1.14), // Flared eaves skirt
        (0.14, 0.94),
        (0.36, 0.64),
        (0.62, 0.36),
        (0.84, 0.14),
    ];
    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(levels.len());
    for &(yt, rt) in levels {
        let mut ring = Vec::with_capacity(n);
        for i in 0..n {
            let a = (i as f32 / n as f32) * TAU + PI / n as f32;
            ring.push(base_center + Vec3::new(a.cos() * r_base * rt, yt * height, a.sin() * r_base * rt));
        }
        rings.push(ring);
    }
    let tip = base_center + Vec3::Y * height;

    // Eaves soffit underside
    for i in 0..n {
        let j = (i + 1) % n;
        add_oriented_tri(roof, base_center, rings[0][i], rings[0][j], -Vec3::Y, tint([0.65, 0.65, 0.80], 0.85, 0.0));
    }
    // Steep slate faces
    for li in 0..(rings.len() - 1) {
        let t = li as f32 / rings.len() as f32;
        for i in 0..n {
            let j = (i + 1) % n;
            let p0 = rings[li][i];
            let p1 = rings[li + 1][i];
            let p2 = rings[li + 1][j];
            let p3 = rings[li][j];
            let mid = (p0 + p1 + p2 + p3) * 0.25 - base_center;
            let out_h = Vec3::new(mid.x, r_base * 0.25, mid.z).normalize();
            let shade = lerp(0.82, 1.18, t) * if i % 2 == 0 { 0.94 } else { 1.06 };
            add_oriented_quad(
                roof,
                p0,
                p1,
                p2,
                p3,
                out_h,
                Vec2::new(1.0, 1.2),
                tint([0.88, 0.92, 1.18], shade, 0.12 * t),
            );
        }
    }
    let last = rings.last().unwrap();
    for i in 0..n {
        let j = (i + 1) % n;
        let out_h = (last[i] + last[j]) * 0.5 - Vec3::new(tip.x, last[i].y, tip.z) + Vec3::Y * 0.18;
        add_oriented_tri(roof, last[i], tip, last[j], out_h, tint([1.0, 1.04, 1.28], 1.15, 0.22));
    }

    // Crisp raised hip ribs running along every octagonal ridge
    for i in 0..n {
        let a = (i as f32 / n as f32) * TAU + PI / n as f32;
        let rib_pts = vec![
            (base_center + Vec3::new(a.cos() * r_base * 1.15, 0.0, a.sin() * r_base * 1.15), 0.065, tint([1.05, 1.10, 1.32], 1.0, 0.16)),
            (base_center + Vec3::new(a.cos() * r_base * 0.66, height * 0.36, a.sin() * r_base * 0.66), 0.050, tint([1.05, 1.10, 1.32], 1.08, 0.20)),
            (tip, 0.025, tint([1.15, 1.18, 1.36], 1.18, 0.28)),
        ];
        add_tube_chain(roof, &rib_pts, 4, false);
    }

    // Optional mini gothic dormer gables (lucarnes) around lower slope
    if with_dormers && r_base >= 1.35 {
        for k in 0..4 {
            let a = (k as f32 * 0.5) * PI;
            let n_dir = Vec3::new(a.cos(), 0.0, a.sin());
            let pos = base_center + n_dir * (r_base * 0.78) + Vec3::Y * (height * 0.20);
            let rot = Mat3::from_cols(Vec3::Y.cross(n_dir).normalize(), Vec3::Y, n_dir);
            stone.add_box(pos, Vec3::new(0.28, 0.42, 0.34), rot, 0.6, tint([0.92, 0.88, 1.08], 0.95, 0.10));
            // Pointed dormer rooflet
            let d_tip = pos + Vec3::Y * 0.82 + n_dir * 0.28;
            let fl = pos + rot.mul_vec(Vec3::new(-0.34, 0.38, 0.38));
            let fr = pos + rot.mul_vec(Vec3::new(0.34, 0.38, 0.38));
            let bl = pos + rot.mul_vec(Vec3::new(-0.34, 0.38, -0.38));
            let br = pos + rot.mul_vec(Vec3::new(0.34, 0.38, -0.38));
            add_oriented_tri(roof, fl, fr, d_tip, n_dir + Vec3::Y * 0.5, tint([0.94, 0.96, 1.22], 1.0, 0.14));
            add_oriented_tri(roof, bl, fl, d_tip, -rot.c0 + Vec3::Y * 0.6, tint([0.85, 0.88, 1.12], 0.92, 0.08));
            add_oriented_tri(roof, fr, br, d_tip, rot.c0 + Vec3::Y * 0.6, tint([0.85, 0.88, 1.12], 0.92, 0.08));
        }
    }

    // Crisp gothic finial needle + diamond orb / cross at apex
    if finial_h > 0.1 {
        add_tube_segment(
            roof,
            tip - Vec3::Y * 0.12,
            tip + Vec3::Y * finial_h,
            0.065,
            0.018,
            5,
            tint([0.95, 0.98, 1.22], 1.05, 0.22),
            tint([1.15, 1.15, 1.38], 1.25, 0.35),
            true,
        );
        // Finial orb/collar
        roof.add_box(
            tip + Vec3::Y * (finial_h * 0.32),
            Vec3::new(0.11, 0.11, 0.11),
            Mat3::from_euler_yxz(PI * 0.25, PI * 0.25, 0.0),
            1.0,
            tint([1.12, 1.08, 1.32], 1.1, 0.30),
        );
        // Crossbar near upper finial
        if finial_h >= 0.45 {
            roof.add_box(
                tip + Vec3::Y * (finial_h * 0.66),
                Vec3::new(0.22, 0.028, 0.028),
                Mat3::IDENTITY,
                1.0,
                tint([1.15, 1.12, 1.36], 1.2, 0.32),
            );
        }
    }
}

/// Cantilevered corner bartizan watch-turret with tapered corbel cone, crenels & needle roof.
fn add_bartizan(
    stone: &mut MeshData,
    roof: &mut MeshData,
    window: &mut MeshData,
    center: Vec3,
    out_dir: Vec3,
    radius: f32,
    shaft_h: f32,
    roof_h: f32,
) {
    // Tapered stone corbel base cone
    add_tiled_frustum(stone, center - Vec3::Y * 1.45, Mat3::IDENTITY, 1.45, 0.20, radius * 1.04, 8, true, false, 3.2, tint([0.78, 0.74, 0.92], 0.90, 0.04));
    // Molded collar ring
    add_tiled_frustum(stone, center - Vec3::Y * 0.12, Mat3::IDENTITY, 0.22, radius * 1.12, radius * 1.12, 8, true, true, 3.2, tint([0.96, 0.92, 1.12], 0.95, 0.10));
    // Drum shaft
    add_tiled_frustum(stone, center, Mat3::IDENTITY, shaft_h, radius, radius * 0.98, 8, false, true, 3.2, tint([0.98, 0.94, 1.12], 0.96, 0.08));
    // Small glowing slit on outward side
    let od = Vec3::new(out_dir.x, 0.0, out_dir.z).normalize();
    add_lancet_window(stone, window, center + od * (radius * 0.95) + Vec3::Y * 0.45, od, 0.34, 1.15);
    // Mini battlement crown
    let rim_y = center.y + shaft_h;
    add_tiled_frustum(stone, Vec3::new(center.x, rim_y - 0.15, center.z), Mat3::IDENTITY, 0.38, radius * 1.14, radius * 1.16, 8, true, true, 3.2, tint([1.02, 0.98, 1.18], 0.96, 0.14));
    for i in 0..8 {
        let a = (i as f32 / 8.0) * TAU;
        let mp = Vec3::new(center.x + a.cos() * radius * 1.05, rim_y + 0.38, center.z + a.sin() * radius * 1.05);
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        add_oriented_box(stone, mp, Vec3::new(radius * 0.26, 0.18, 0.14), dir, 0.5, tint([1.06, 1.02, 1.22], 0.98, 0.16));
    }
    // Steep needle spire roof
    add_ribbed_spire(roof, stone, Vec3::new(center.x, rim_y + 0.22, center.z), radius * 1.08, roof_h, 8, false, 0.55);
}

/// Crisp 4-sided gothic stone pinnacle with collar base and sharp finial (for buttresses & gables).
fn add_stone_pinnacle(stone: &mut MeshData, base_center: Vec3, radius: f32, height: f32, finial_h: f32) {
    add_tiled_frustum(
        stone,
        base_center,
        Mat3::IDENTITY,
        0.18,
        radius * 1.15,
        radius * 1.05,
        4,
        true,
        true,
        3.2,
        tint([0.98, 0.94, 1.14], 0.96, 0.12),
    );
    let tip = base_center + Vec3::Y * (0.18 + height);
    let corners: [Vec3; 4] = [
        base_center + Vec3::new(radius, 0.18, 0.0),
        base_center + Vec3::new(0.0, 0.18, radius),
        base_center + Vec3::new(-radius, 0.18, 0.0),
        base_center + Vec3::new(0.0, 0.18, -radius),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        let out_h = (corners[i] + corners[j]) * 0.5 - Vec3::new(base_center.x, base_center.y + 0.18, base_center.z) + Vec3::Y * 0.35;
        add_oriented_tri(stone, corners[i], tip, corners[j], out_h, tint([1.02, 0.98, 1.18], 0.96 + (i % 2) as f32 * 0.06, 0.16));
    }
    if finial_h > 0.05 {
        add_tube_segment(
            stone,
            tip - Vec3::Y * 0.06,
            tip + Vec3::Y * finial_h,
            0.045,
            0.015,
            4,
            tint([1.02, 0.98, 1.20], 1.0, 0.18),
            tint([1.14, 1.10, 1.34], 1.18, 0.28),
            true,
        );
    }
}

/// Complete octagonal gothic tower with battered plinth, stringcourses, lancet windows, corbeled battlements & ribbed spire.
#[allow(clippy::too_many_arguments)]
fn build_gothic_tower(
    stone: &mut MeshData,
    roof: &mut MeshData,
    window: &mut MeshData,
    lx: f32,
    lz: f32,
    base_plunge_y: f32,
    deck_y: f32,
    radius: f32,
    roof_h: f32,
    finial_h: f32,
    window_angles: &[f32],
    with_dormers: bool,
) {
    let base_p = wpos(lx, base_plunge_y, lz);
    let shaft_h = deck_y - base_plunge_y;
    // Battered foundation plinth plunging solidly into cliff rock (world-space UVs!)
    add_tiled_frustum(stone, base_p, Mat3::IDENTITY, (BASE_Y + 2.2) - base_plunge_y, radius * 1.22, radius * 1.02, 8, false, true, 3.6, tint([0.70, 0.66, 0.84], 0.88, 0.02));
    // Main octagonal shaft (zero vertical stretching!)
    add_tiled_frustum(stone, base_p + Vec3::Y * ((BASE_Y + 2.0) - base_plunge_y), Mat3::IDENTITY, shaft_h - ((BASE_Y + 2.0) - base_plunge_y), radius, radius * 0.93, 8, false, true, 3.6, tint([0.94, 0.90, 1.10], 0.95, 0.08));

    // Stone stringcourse bands & corner pilaster strips
    let band_y1 = lerp(BASE_Y, deck_y, 0.36);
    let band_y2 = lerp(BASE_Y, deck_y, 0.69);
    for by in [band_y1, band_y2] {
        let rt = lerp(radius, radius * 0.93, (by - base_plunge_y) / shaft_h);
        add_tiled_frustum(stone, wpos(lx, by, lz), Mat3::IDENTITY, 0.24, rt * 1.07, rt * 1.07, 8, true, true, 3.6, tint([1.02, 0.98, 1.18], 0.98, 0.14));
    }
    for i in 0..8 {
        let a = (i as f32 / 8.0) * TAU;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let p_mid = wpos(lx, lerp(BASE_Y, deck_y, 0.5), lz) + dir * (radius * 0.95);
        add_oriented_box(stone, p_mid, Vec3::new(0.14, (deck_y - BASE_Y) * 0.5, 0.14), dir, 0.5, tint([0.88, 0.84, 1.02], 0.94, 0.08));
    }

    // Glowing lancet windows on selected outward flat octagonal faces (angles expected near mid-face: (k + 0.5) * PI/4)
    let apothem_factor = (PI / 8.0).cos();
    for &ang in window_angles {
        let face_idx = (ang / (PI / 4.0) - 0.5).round();
        let snapped = (face_idx + 0.5) * (PI / 4.0);
        let n = Vec3::new(snapped.cos(), 0.0, snapped.sin());
        let rt_upper = lerp(radius, radius * 0.93, (band_y2 - base_plunge_y) / shaft_h) * apothem_factor;
        let rt_mid = lerp(radius, radius * 0.93, (band_y1 - base_plunge_y) / shaft_h) * apothem_factor;
        add_lancet_window(stone, window, wpos(lx, band_y2 + 0.45, lz) + n * rt_upper, n, 0.62, 2.20);
        add_lancet_window(stone, window, wpos(lx, band_y1 + 0.45, lz) + n * rt_mid, n, 0.52, 1.85);
    }

    // Corbeled machicolation gallery + octagonal battlements
    let rim_r = radius * 0.93;
    add_tiled_frustum(stone, wpos(lx, deck_y - 0.52, lz), Mat3::IDENTITY, 0.58, rim_r * 1.13, rim_r * 1.15, 8, true, true, 3.6, tint([1.0, 0.96, 1.16], 0.95, 0.12));
    for i in 0..8 {
        let a = (i as f32 / 8.0) * TAU;
        let n_dir = Vec3::new(a.cos(), 0.0, a.sin());
        let p_c = wpos(lx, deck_y - 0.80, lz) + n_dir * (rim_r * 1.04);
        add_oriented_box(stone, p_c, Vec3::new(0.12, 0.24, 0.20), n_dir, 0.6, tint([0.74, 0.70, 0.88], 0.9, 0.04));
        // Crenel merlon blocks (2 per octagon segment-ish)
        let mp = wpos(lx, deck_y + 0.40, lz) + n_dir * (rim_r * 1.06);
        add_oriented_box(stone, mp, Vec3::new(rim_r * 0.29, 0.36, 0.18), n_dir, 0.5, tint([1.06, 1.02, 1.22], 0.97, 0.15));
        add_oriented_box(stone, mp + Vec3::Y * 0.40, Vec3::new(rim_r * 0.33, 0.06, 0.22), n_dir, 0.5, tint([1.10, 1.06, 1.28], 1.0, 0.18));
    }

    // Steep ribbed spire roof
    add_ribbed_spire(roof, stone, wpos(lx, deck_y - 0.06, lz), rim_r * 1.02, roof_h, 8, with_dormers, finial_h);
}

// ---------------------------------------------------------------------------
// 3. Central Keep (`gothic_castle` hero core)
// ---------------------------------------------------------------------------

fn build_central_keep(stone: &mut MeshData, roof: &mut MeshData, window: &mut MeshData) {
    let kx = -0.4_f32;
    let kz = -0.8_f32;
    let hw = 3.4_f32; // width 6.8 X
    let hd = 3.0_f32; // depth 6.0 Z
    let keep_c = wpos(kx, 0.0, kz);

    // Solid battered foundation plinth anchored deep into plateau rock (y = 0.2 .. 3.4)
    stone.add_box(Vec3::new(keep_c.x, 1.8, keep_c.z), Vec3::new(hw + 0.48, 1.6, hd + 0.48), Mat3::IDENTITY, 0.28, tint([0.66, 0.62, 0.78], 0.88, 0.02));
    stone.add_box(Vec3::new(keep_c.x, 3.55, keep_c.z), Vec3::new(hw + 0.26, 0.22, hd + 0.26), Mat3::IDENTITY, 0.30, tint([0.84, 0.80, 0.98], 0.94, 0.06));

    // Lower grand hall mass (y = 1.6 .. 9.0)
    stone.add_box(Vec3::new(keep_c.x, 5.3, keep_c.z), Vec3::new(hw, 3.7, hd), Mat3::IDENTITY, 0.28, tint([0.94, 0.90, 1.10], 0.95, 0.08));
    // Projecting mid stringcourses
    stone.add_box(Vec3::new(keep_c.x, 5.4, keep_c.z), Vec3::new(hw + 0.16, 0.16, hd + 0.16), Mat3::IDENTITY, 0.32, tint([1.02, 0.98, 1.18], 0.98, 0.12));
    stone.add_box(Vec3::new(keep_c.x, 8.95, keep_c.z), Vec3::new(hw + 0.26, 0.22, hd + 0.26), Mat3::IDENTITY, 0.32, tint([1.04, 1.00, 1.20], 0.98, 0.14));

    // Heavy stepped corner buttress piers on all 4 corners
    for sx in [-1.0_f32, 1.0_f32] {
        for sz in [-1.0_f32, 1.0_f32] {
            let cx = keep_c.x + sx * (hw + 0.22);
            let cz = keep_c.z + sz * (hd + 0.22);
            stone.add_box(Vec3::new(cx, 3.8, cz), Vec3::new(0.56, 3.0, 0.56), Mat3::IDENTITY, 0.46, tint([0.86, 0.82, 1.02], 0.94, 0.06));
            stone.add_box(Vec3::new(cx - sx * 0.08, 7.6, cz - sz * 0.08), Vec3::new(0.46, 2.2, 0.46), Mat3::IDENTITY, 0.48, tint([0.96, 0.92, 1.12], 0.96, 0.10));
        }
    }

    // Upper citadel / belfry tier (y = 8.9 .. 13.8)
    let uhw = 2.8_f32;
    let uhd = 2.5_f32;
    stone.add_box(Vec3::new(keep_c.x, 11.35, keep_c.z), Vec3::new(uhw, 2.45, uhd), Mat3::IDENTITY, 0.29, tint([1.00, 0.96, 1.16], 0.97, 0.10));

    // Lower deck battlements around step-back ledge (y = 9.05)
    let c_fl = Vec3::new(keep_c.x - hw, 9.08, keep_c.z + hd);
    let c_fr = Vec3::new(keep_c.x + hw, 9.08, keep_c.z + hd);
    let c_br = Vec3::new(keep_c.x + hw, 9.08, keep_c.z - hd);
    let c_bl = Vec3::new(keep_c.x - hw, 9.08, keep_c.z - hd);
    add_battlement_run(stone, c_fl, c_fr, Vec3::Z, 0.82, 0.34, true, 1.05);
    add_battlement_run(stone, c_br, c_bl, -Vec3::Z, 0.82, 0.34, true, 1.05);
    add_battlement_run(stone, c_fr, c_br, Vec3::X, 0.82, 0.34, true, 1.05);
    add_battlement_run(stone, c_bl, c_fl, -Vec3::X, 0.82, 0.34, true, 1.05);

    // Upper belfry machicolations + battlements (y = 13.85)
    let u_fl = Vec3::new(keep_c.x - uhw, 13.85, keep_c.z + uhd);
    let u_fr = Vec3::new(keep_c.x + uhw, 13.85, keep_c.z + uhd);
    let u_br = Vec3::new(keep_c.x + uhw, 13.85, keep_c.z - uhd);
    let u_bl = Vec3::new(keep_c.x - uhw, 13.85, keep_c.z - uhd);
    add_battlement_run(stone, u_fl, u_fr, Vec3::Z, 0.92, 0.34, true, 0.95);
    add_battlement_run(stone, u_br, u_bl, -Vec3::Z, 0.92, 0.34, true, 0.95);
    add_battlement_run(stone, u_fr, u_br, Vec3::X, 0.92, 0.34, true, 0.95);
    add_battlement_run(stone, u_bl, u_fl, -Vec3::X, 0.92, 0.34, true, 0.95);

    // Stepped Flying Buttresses on East (+X) and West (-X) outer flank bays (clear of bridges & lancets!)
    for side in [-1.0_f32, 1.0_f32] {
        for lz_off in [-1.85_f32, 1.85_f32] {
            let pier_x = keep_c.x + side * (hw + 1.55);
            let pz = keep_c.z + lz_off;
            let fdir = Vec3::new(side, 0.0, 0.0);
            // Outer masonry pier plunging into rock
            add_oriented_box(stone, Vec3::new(pier_x, 4.9, pz), Vec3::new(0.42, 4.1, 0.48), fdir, 0.5, tint([0.84, 0.80, 1.00], 0.92, 0.06));
            // Upper thinner pier tier
            add_oriented_box(stone, Vec3::new(pier_x - side * 0.08, 9.4, pz), Vec3::new(0.32, 1.35, 0.40), fdir, 0.5, tint([0.96, 0.92, 1.12], 0.96, 0.12));
            // Sharp stone pinnacle spire atop buttress pier
            add_stone_pinnacle(stone, Vec3::new(pier_x - side * 0.08, 10.65, pz), 0.34, 1.60, 0.28);

            // Lower & upper flying arches leaping diagonally into the keep wall
            for (y_outer, y_inner) in [(6.8_f32, 8.3_f32), (9.6_f32, 11.4_f32)] {
                let p_out = Vec3::new(pier_x - side * 0.2, y_outer, pz);
                let p_in = Vec3::new(keep_c.x + side * if y_inner > 10.0 { uhw } else { hw }, y_inner, pz);
                let segs = 5usize;
                for s_i in 0..segs {
                    let t0 = s_i as f32 / segs as f32;
                    let t1 = (s_i + 1) as f32 / segs as f32;
                    let q0 = p_out.lerp(p_in, t0) + Vec3::Y * ((t0 * PI).sin() * 0.38);
                    let q1 = p_out.lerp(p_in, t1) + Vec3::Y * ((t1 * PI).sin() * 0.38);
                    let mid = (q0 + q1) * 0.5;
                    let dv = q1 - q0;
                    let len = dv.length();
                    let tang = dv * (1.0 / len.max(1e-4));
                    let up_l = Vec3::Z.cross(tang).normalize();
                    let up_fix = if up_l.y >= 0.0 { up_l } else { -up_l };
                    let z_rh = tang.cross(up_fix).normalize();
                    let rot = Mat3::from_cols(tang, up_fix, z_rh);
                    stone.add_box(mid, Vec3::new(len * 0.54, 0.19, 0.24), rot, 0.55, tint([0.96, 0.92, 1.12], 0.95, 0.12));
                }
            }
        }
    }

    // 4 cantilevered corner bartizan watch-turrets on the upper keep corners
    for sx in [-1.0_f32, 1.0_f32] {
        for sz in [-1.0_f32, 1.0_f32] {
            let bc = Vec3::new(keep_c.x + sx * (uhw + 0.12), 11.45, keep_c.z + sz * (uhd + 0.12));
            let roof_h = if sx > 0.0 && sz > 0.0 { 2.55 } else { 2.15 };
            add_bartizan(stone, roof, window, bc, Vec3::new(sx, 0.0, sz), 0.62, 2.35, roof_h);
        }
    }

    // Steep Gothic Hipped/Pitched Slate Keep Roof (y = 13.8 .. 17.0)
    let r_y0 = 13.75_f32;
    let r_y1 = 16.95_f32;
    let e_x = uhw + 0.18;
    let e_z = uhd + 0.18;
    let ridge_x = 0.85_f32;
    let bl = Vec3::new(keep_c.x - e_x, r_y0, keep_c.z - e_z);
    let br = Vec3::new(keep_c.x + e_x, r_y0, keep_c.z - e_z);
    let fr = Vec3::new(keep_c.x + e_x, r_y0, keep_c.z + e_z);
    let fl = Vec3::new(keep_c.x - e_x, r_y0, keep_c.z + e_z);
    let rl = Vec3::new(keep_c.x - ridge_x, r_y1, keep_c.z);
    let rr = Vec3::new(keep_c.x + ridge_x, r_y1, keep_c.z);
    add_oriented_quad(roof, fl, fr, rr, rl, Vec3::new(0.0, 0.7, 1.0), Vec2::new(2.0, 1.5), tint([0.88, 0.92, 1.18], 0.96, 0.10));
    add_oriented_quad(roof, br, bl, rl, rr, Vec3::new(0.0, 0.7, -1.0), Vec2::new(2.0, 1.5), tint([0.84, 0.88, 1.14], 0.94, 0.08));
    add_oriented_tri(roof, fr, br, rr, Vec3::new(1.0, 0.65, 0.0), tint([0.92, 0.96, 1.22], 1.0, 0.12));
    add_oriented_tri(roof, bl, fl, rl, Vec3::new(-1.0, 0.65, 0.0), tint([0.86, 0.90, 1.16], 0.95, 0.08));

    // Central Octagonal Belfry Lantern + Tall Slender Ribbed Spire peaking at y ≈ 20.50 (strictly <= 20.6!)
    let lan_base = Vec3::new(keep_c.x, 16.0, keep_c.z);
    add_tiled_frustum(stone, lan_base, Mat3::IDENTITY, 1.75, 1.26, 1.16, 8, false, true, 3.2, tint([1.02, 0.98, 1.20], 0.98, 0.12));
    for k in 0..4 {
        let a = (k as f32 * 0.5) * PI;
        let ln = Vec3::new(a.cos(), 0.0, a.sin());
        add_lancet_window(stone, window, lan_base + ln * 1.12 + Vec3::Y * 0.28, ln, 0.48, 1.22);
        // Tiny corner spirelet pinnacle on belfry
        let pa = a + PI * 0.25;
        let pn = Vec3::new(pa.cos(), 0.0, pa.sin());
        add_ribbed_spire(roof, stone, lan_base + pn * 1.22 + Vec3::Y * 1.45, 0.22, 1.05, 4, false, 0.20);
    }
    add_tiled_frustum(stone, lan_base + Vec3::Y * 1.62, Mat3::IDENTITY, 0.24, 1.30, 1.32, 8, true, true, 3.2, tint([1.08, 1.04, 1.26], 1.0, 0.16));
    // Spire base 17.80 + height 2.10 = 19.90 + finial 0.60 = 20.50!
    add_ribbed_spire(roof, stone, Vec3::new(keep_c.x, 17.80, keep_c.z), 1.18, 2.10, 8, true, 0.60);

    // Tall Glowing Purple Lancet Windows on ALL 4 faces of Central Keep
    // Front (+Z) — Hero camera face! (Great Hall covers lx ∈ [-3.75, +0.95] below y=9.3, so lower bay sits exposed right at xo=+1.95!)
    add_lancet_window(stone, window, Vec3::new(keep_c.x + 1.95, 4.15, keep_c.z + hd), Vec3::Z, 0.86, 3.10);
    for (xo, w, h) in [(-1.45_f32, 0.68, 2.45), (0.0, 0.96, 3.05), (1.45, 0.68, 2.45)] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x + xo, 9.95, keep_c.z + uhd), Vec3::Z, w, h);
    }
    // Back (-Z) — Backlit silhouette glow!
    for xo in [-1.45_f32, 1.45_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x + xo, 4.35, keep_c.z - hd), -Vec3::Z, 0.82, 2.85);
    }
    for xo in [-1.35_f32, 0.0, 1.35_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x + xo, 9.85, keep_c.z - uhd), -Vec3::Z, 0.72, 2.60);
    }
    // East (+X) facing Void Blade Island — clean flanking bays clear of zo=±1.85 buttresses & zo=0 bridge!
    for zo in [-1.06_f32, 1.06_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x + hw, 4.15, keep_c.z + zo), Vec3::X, 0.56, 2.80);
    }
    for zo in [-1.05_f32, 1.05_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x + uhw, 9.80, keep_c.z + zo), Vec3::X, 0.72, 2.65);
    }
    // West (-X) facing Ruined Tower / Castle preset camera!
    for zo in [-1.06_f32, 1.06_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x - hw, 4.15, keep_c.z + zo), -Vec3::X, 0.56, 2.80);
    }
    for zo in [-1.05_f32, 1.05_f32] {
        add_lancet_window(stone, window, Vec3::new(keep_c.x - uhw, 9.80, keep_c.z + zo), -Vec3::X, 0.72, 2.65);
    }
}

/// Attached secondary Gothic Great Hall wing projecting south (+Z) with gable cathedral windows & entry arch.
fn build_great_hall(stone: &mut MeshData, roof: &mut MeshData, window: &mut MeshData) {
    let hx = -1.4_f32;
    let hz = 3.2_f32;
    let hw = 2.35_f32;
    let hd = 1.95_f32;
    let hc = wpos(hx, 0.0, hz);

    // Foundation plunging into courtyard rock
    stone.add_box(Vec3::new(hc.x, 1.9, hc.z), Vec3::new(hw + 0.25, 1.1, hd + 0.25), Mat3::IDENTITY, 0.44, tint([0.74, 0.70, 0.86], 0.90, 0.04));
    // Hall body (y = 2.4 .. 7.3)
    stone.add_box(Vec3::new(hc.x, 4.85, hc.z), Vec3::new(hw, 2.45, hd), Mat3::IDENTITY, 0.45, tint([0.96, 0.92, 1.12], 0.96, 0.08));
    // Side buttresses
    for side in [-1.0_f32, 1.0_f32] {
        for zo in [-0.75_f32, 0.95_f32] {
            let bx = hc.x + side * (hw + 0.28);
            let bz = hc.z + zo;
            stone.add_box(Vec3::new(bx, 4.4, bz), Vec3::new(0.28, 2.8, 0.28), Mat3::IDENTITY, 0.5, tint([0.84, 0.80, 1.0], 0.92, 0.06));
            add_stone_pinnacle(stone, Vec3::new(bx, 7.15, bz), 0.26, 1.08, 0.16);
        }
    }
    // Pitched slate gable roof running along Z (y = 7.2 .. 9.35, keeping upper keep lancets fully unobstructed!)
    let r0 = 7.20_f32;
    let r1 = 9.35_f32;
    let fl = Vec3::new(hc.x - hw - 0.16, r0, hc.z + hd + 0.18);
    let fr = Vec3::new(hc.x + hw + 0.16, r0, hc.z + hd + 0.18);
    let bl = Vec3::new(hc.x - hw - 0.16, r0, hc.z - hd);
    let br = Vec3::new(hc.x + hw + 0.16, r0, hc.z - hd);
    let rf = Vec3::new(hc.x, r1, hc.z + hd + 0.18);
    let rb = Vec3::new(hc.x, r1, hc.z - hd);
    add_oriented_quad(roof, fl, bl, rb, rf, Vec3::new(-1.0, 0.75, 0.0), Vec2::new(1.5, 1.2), tint([0.86, 0.90, 1.16], 0.94, 0.08));
    add_oriented_quad(roof, br, fr, rf, rb, Vec3::new(1.0, 0.75, 0.0), Vec2::new(1.5, 1.2), tint([0.90, 0.94, 1.20], 0.98, 0.10));
    // Stone gable front triangle
    add_oriented_tri(stone, fl, fr, rf, Vec3::Z, tint([1.0, 0.96, 1.16], 0.98, 0.10));
    // Gable parapet cap spirelet
    add_ribbed_spire(roof, stone, rf, 0.24, 1.10, 4, false, 0.30);

    // Cathedral triple-lancet cluster on hero +Z front gable
    add_lancet_window(stone, window, Vec3::new(hc.x - 1.15, 3.65, hc.z + hd), Vec3::Z, 0.56, 2.25);
    add_lancet_window(stone, window, Vec3::new(hc.x, 3.85, hc.z + hd), Vec3::Z, 0.78, 3.10);
    add_lancet_window(stone, window, Vec3::new(hc.x + 1.15, 3.65, hc.z + hd), Vec3::Z, 0.56, 2.25);
    // Side lancets
    for side in [-1.0_f32, 1.0_f32] {
        let n = Vec3::new(side, 0.0, 0.0);
        add_lancet_window(stone, window, Vec3::new(hc.x + side * hw, 3.80, hc.z + 0.10), n, 0.62, 2.20);
    }

    // Pointed gothic entry doorway porch below center window
    stone.add_box(Vec3::new(hc.x - 0.75, 2.45, hc.z + hd + 0.28), Vec3::new(0.24, 0.95, 0.34), Mat3::IDENTITY, 0.5, tint([0.82, 0.78, 0.96], 0.92, 0.06));
    stone.add_box(Vec3::new(hc.x + 0.75, 2.45, hc.z + hd + 0.28), Vec3::new(0.24, 0.95, 0.34), Mat3::IDENTITY, 0.5, tint([0.82, 0.78, 0.96], 0.92, 0.06));
    stone.add_box(Vec3::new(hc.x, 3.45, hc.z + hd + 0.32), Vec3::new(1.04, 0.18, 0.40), Mat3::IDENTITY, 0.5, tint([0.96, 0.92, 1.14], 0.98, 0.12));
    // Dark recessed door backing + glowing arcane threshold slit
    stone.add_box(Vec3::new(hc.x, 2.42, hc.z + hd + 0.08), Vec3::new(0.58, 0.88, 0.12), Mat3::IDENTITY, 0.6, tint([0.32, 0.28, 0.40], 0.85, 0.0));
}

// ---------------------------------------------------------------------------
// 4. Hollow Jaggedly Broken / Ruined Outer-Left Tower + Rubble (`gothic_castle`)
// ---------------------------------------------------------------------------

fn build_ruined_tower(
    stone: &mut MeshData,
    roof: &mut MeshData,
    window: &mut MeshData,
    wood: &mut MeshData,
    rng: &mut Rng,
) {
    let lx = -9.0_f32;
    let lz = 2.5_f32; // world (-40.5, _, -7.0)
    let r_out = 2.05_f32;
    let r_in = 1.60_f32;
    let base_y = -1.6_f32;
    let intact_y = 6.2_f32;
    let segs = 12usize;

    // Solid battered lower pedestal plunging into cliff rock spur (world-space UVs!)
    add_tiled_frustum(stone, wpos(lx, base_y, lz), Mat3::IDENTITY, 3.8, r_out * 1.18, r_out * 1.03, segs, false, true, 3.4, tint([0.64, 0.60, 0.78], 0.86, 0.0));

    // Per-segment jagged snapped wall crown reaching y ∈ [7.0, 9.8]!
    let crown_heights: [f32; 12] = [
        7.3, 8.2, 9.6, 9.8, 8.5, 7.2, 7.6, 8.9, 9.4, 8.1, 7.0, 7.5,
    ];
    let center_base = wpos(lx, intact_y, lz);
    let mut top_out = Vec::with_capacity(segs);
    let mut top_in = Vec::with_capacity(segs);
    let mut bot_out = Vec::with_capacity(segs);
    let mut bot_in = Vec::with_capacity(segs);

    for i in 0..segs {
        let a = (i as f32 / segs as f32) * TAU;
        let (sa, ca) = a.sin_cos();
        let top_y = crown_heights[i];
        bot_out.push(wpos(lx + ca * r_out, 2.0, lz + sa * r_out));
        bot_in.push(wpos(lx + ca * r_in, 6.0, lz + sa * r_in));
        top_out.push(wpos(lx + ca * (r_out * 0.96), top_y, lz + sa * (r_out * 0.96)));
        top_in.push(wpos(lx + ca * (r_in * 0.96), top_y - 0.12, lz + sa * (r_in * 0.96)));
    }

    // Hollow exterior, interior, and jagged snapped top rim (proportional world-space UVs — zero streaks!)
    for i in 0..segs {
        let j = (i + 1) % segs;
        let o0 = bot_out[i];
        let o1 = top_out[i];
        let o2 = top_out[j];
        let o3 = bot_out[j];
        let out_mid = (o0 + o1 + o2 + o3) * 0.25 - center_base;
        let out_dir = Vec3::new(out_mid.x, 0.0, out_mid.z).normalize();
        // Horizontal edge o3->o0 first so U runs horizontally along wall and V runs vertically up!
        add_world_uv_quad(stone, o3, o0, o1, o2, out_dir, 3.4, 0.55, tint([0.86, 0.82, 1.00], 0.92 + (i % 2) as f32 * 0.06, 0.06));

        // Inner weathered wall down to snapped floor slab at y = 6.0
        let i0 = bot_in[i];
        let i1 = top_in[i];
        let i2 = top_in[j];
        let i3 = bot_in[j];
        add_world_uv_quad(stone, i0, i3, i2, i1, -out_dir, 3.4, 1.7, tint([0.50, 0.46, 0.62], 0.84, 0.0));

        // Jagged snapped top masonry thickness cap
        add_world_uv_quad(stone, o1, i1, i2, o2, Vec3::Y, 3.4, 0.0, tint([0.92, 0.88, 1.06], 0.95, 0.12));
    }

    // Broken upper stone floor slab inside hollow tower (y = 6.0)
    add_tiled_frustum(stone, wpos(lx, 5.75, lz), Mat3::IDENTITY, 0.30, r_in + 0.08, r_in + 0.08, segs, false, true, 3.4, tint([0.52, 0.48, 0.64], 0.86, 0.0));
    // Surviving stone stair stub steps spiraling up the inner east wall
    for st in 0..7 {
        let a = st as f32 * 0.42 - 0.5;
        let sp = wpos(lx + a.cos() * (r_in - 0.32), 6.2 + st as f32 * 0.32, lz + a.sin() * (r_in - 0.32));
        add_oriented_box(stone, sp, Vec3::new(0.32, 0.08, 0.22), Vec3::new(-a.sin(), 0.0, a.cos()), 0.6, tint([0.74, 0.70, 0.88], 0.9, 0.04));
    }

    // Snapped jagged wall tooth blocks along the tallest rim edges
    for &i in &[2usize, 3, 7, 8] {
        let p = top_out[i].lerp(top_in[i], 0.5) + Vec3::Y * 0.28;
        let a = (i as f32 / segs as f32) * TAU;
        add_oriented_box(
            stone,
            p,
            Vec3::new(0.32, rng.range(0.28, 0.62), 0.24),
            Vec3::new(a.cos(), 0.0, a.sin()),
            0.55,
            tint([0.98, 0.94, 1.14], 0.96, 0.14),
        );
    }

    // Charred snapped roof rafters (DeadWood) jutting asymmetrically skyward from broken rim!
    let rafter_specs: &[(usize, f32, f32, f32)] = &[
        (2, 2.3, 0.35, -0.35),
        (3, 1.9, -0.25, -0.45),
        (7, 2.1, 0.40, 0.35),
        (8, 1.5, 0.50, 0.10),
    ];
    for &(idx, len, tilt_x, tilt_z) in rafter_specs {
        let start = top_out[idx].lerp(top_in[idx], 0.55) - Vec3::Y * 0.35;
        let end = start + Vec3::new(tilt_x, len, tilt_z);
        add_tube_segment(wood, start, end, 0.12, 0.04, 5, tint([0.82, 0.74, 0.80], 0.85, 0.0), tint([0.45, 0.40, 0.48], 0.75, 0.0), true);
    }

    // Surviving glowing lancets (front-left & front faces!)
    for &ang in &[1.62_f32, 2.48_f32, 0.92_f32] {
        let n = Vec3::new(ang.cos(), 0.0, ang.sin());
        add_lancet_window(stone, window, wpos(lx, 3.65, lz) + n * (r_out * 0.96), n, 0.58, 2.10);
    }

    // Fallen rubble masonry slabs & collapsed roof slate wedge on cliff ledge below!
    for _i in 0..11 {
        let ang = rng.range(0.6, 3.7);
        let dist = rng.range(2.25, 4.1);
        let rx = lx + ang.cos() * dist;
        let rz = lz + ang.sin() * dist;
        let r_frac = clamp(Vec2::new(rx, rz).length() / island_radius_at(rz.atan2(rx), 77), 0.0, 0.95);
        let ry = plateau_y_at(rx, rz, r_frac, 77) + 0.18;
        let rot = Mat3::from_euler_yxz(rng.range(0.0, TAU), rng.range(-0.35, 0.35), rng.range(-0.35, 0.35));
        stone.add_box(
            wpos(rx, ry, rz),
            Vec3::new(rng.range(0.28, 0.72), rng.range(0.18, 0.38), rng.range(0.26, 0.60)),
            rot,
            0.55,
            tint([0.86, 0.82, 1.0], rng.range(0.82, 1.04), 0.05),
        );
    }
    // Collapsed broken slate roof cone leaning against the southwest tower base
    let wreck_c = wpos(lx - 2.35, BASE_Y + 0.72, lz + 1.45);
    let wreck_rot = Mat3::from_euler_yxz(0.6, 0.25, 1.08);
    add_tiled_frustum(roof, wreck_c, wreck_rot, 2.4, 1.35, 0.12, 6, true, false, 3.2, tint([0.84, 0.88, 1.12], 0.90, 0.06));
}

// ---------------------------------------------------------------------------
// 5. Vaulted Pointed-Arch Gothic Stone Bridges (`gothic_castle`)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn add_gothic_bridge(
    stone: &mut MeshData,
    window: &mut MeshData,
    p_start: Vec3,
    p_end: Vec3,
    width: f32,
    arch_drop: f32,
    drop_pier_y: f32,
    with_center_lantern: bool,
) {
    let delta = p_end - p_start;
    let span_len = Vec2::new(delta.x, delta.z).length();
    if span_len < 1.0 {
        return;
    }
    let fwd = Vec3::new(delta.x, 0.0, delta.z).normalize();
    let right = Vec3::Y.cross(fwd).normalize();
    let hw = width * 0.5;
    let segs = 12usize;
    let deck_thick = 0.38_f32;
    let camber = 0.42_f32;

    let deck_y = |u: f32| lerp(p_start.y, p_end.y, u) + (u * PI).sin() * camber;
    // Pointed gothic lancet arch profile (sharp apex at u = 0.5!)
    let arch_y = |u: f32| {
        let apex = lerp(p_start.y, p_end.y, 0.5) + camber - deck_thick - 0.18;
        let t = (u - 0.5).abs() * 2.0;
        apex - arch_drop * t.powf(1.52)
    };

    for i in 0..segs {
        let u0 = i as f32 / segs as f32;
        let u1 = (i + 1) as f32 / segs as f32;
        let c0 = p_start.lerp(p_end, u0);
        let c1 = p_start.lerp(p_end, u1);
        let dy0 = deck_y(u0);
        let dy1 = deck_y(u1);
        let ay0 = arch_y(u0);
        let ay1 = arch_y(u1);

        let tl0 = Vec3::new(c0.x, dy0, c0.z) - right * hw;
        let tr0 = Vec3::new(c0.x, dy0, c0.z) + right * hw;
        let tl1 = Vec3::new(c1.x, dy1, c1.z) - right * hw;
        let tr1 = Vec3::new(c1.x, dy1, c1.z) + right * hw;
        let bl0 = Vec3::new(c0.x, ay0, c0.z) - right * hw;
        let br0 = Vec3::new(c0.x, ay0, c0.z) + right * hw;
        let bl1 = Vec3::new(c1.x, ay1, c1.z) - right * hw;
        let br1 = Vec3::new(c1.x, ay1, c1.z) + right * hw;

        // Top walkway deck (world-space UVs!)
        add_world_uv_quad(stone, tl0, tr0, tr1, tl1, Vec3::Y, 3.4, u0 * 1.2, tint([0.88, 0.84, 1.02], 0.92, 0.06));
        // Pointed-arch vault underside (intrados)
        add_world_uv_quad(stone, bl0, bl1, br1, br0, -Vec3::Y, 3.4, u0 * 1.2, tint([0.58, 0.54, 0.72], 0.86, 0.02));
        // Left & right spandrel walls
        add_world_uv_quad(stone, bl0, bl1, tl1, tl0, -right, 3.4, ay0 / 3.4, tint([0.96, 0.92, 1.12], 0.95, 0.10));
        add_world_uv_quad(stone, br1, br0, tr0, tr1, right, 3.4, ay0 / 3.4, tint([0.96, 0.92, 1.12], 0.95, 0.10));

        // Proud voussoir arch rib along underside outer edge for razor silhouette readability
        let rib_mid = (bl0 + bl1) * 0.5;
        let rib_d = bl1 - bl0;
        let rib_len = rib_d.length();
        if rib_len > 1e-3 {
            let tang = rib_d * (1.0 / rib_len);
            let up_l = right.cross(tang).normalize();
            let up_fix = if up_l.y >= 0.0 { up_l } else { -up_l };
            let x_rh = up_fix.cross(tang).normalize();
            let r_rot = Mat3::from_cols(x_rh, up_fix, tang);
            stone.add_box(rib_mid + Vec3::Y * 0.06, Vec3::new(0.14, 0.15, rib_len * 0.54), r_rot, 0.5, tint([1.08, 1.04, 1.24], 0.98, 0.18));
            stone.add_box((br0 + br1) * 0.5 + Vec3::Y * 0.06, Vec3::new(0.14, 0.15, rib_len * 0.54), r_rot, 0.5, tint([1.08, 1.04, 1.24], 0.98, 0.18));
        }
    }

    // Parapet walls with real crenels along both sides (following deck camber)
    let para_segs = 5usize;
    for i in 0..para_segs {
        let u0 = i as f32 / para_segs as f32;
        let u1 = (i + 1) as f32 / para_segs as f32;
        let um = (u0 + u1) * 0.5;
        let c0 = p_start.lerp(p_end, u0);
        let c1 = p_start.lerp(p_end, u1);
        let y0 = deck_y(u0);
        let y1 = deck_y(u1);
        for side in [-1.0_f32, 1.0_f32] {
            let s0 = Vec3::new(c0.x, y0 + 0.24, c0.z) + right * (side * (hw - 0.10));
            let s1 = Vec3::new(c1.x, y1 + 0.24, c1.z) + right * (side * (hw - 0.10));
            let mid = (s0 + s1) * 0.5;
            let len = (s1 - s0).length();
            add_oriented_box(stone, mid, Vec3::new(0.12, 0.24, len * 0.51), fwd, 0.55, tint([0.96, 0.92, 1.12], 0.96, 0.12));
            // Individual merlon block on parapet
            add_oriented_box(
                stone,
                Vec3::new(mid.x, deck_y(um) + 0.62, mid.z),
                Vec3::new(0.14, 0.20, len * 0.28),
                fwd,
                0.55,
                tint([1.08, 1.04, 1.26], 0.98, 0.18),
            );
        }
    }

    // Slender abutment support piers plunging solidly down to rock ledge / chasm floor
    for end_p in [p_start, p_end] {
        let pier_h = (end_p.y - drop_pier_y).max(1.2);
        add_oriented_box(
            stone,
            Vec3::new(end_p.x, drop_pier_y + pier_h * 0.5 - 0.2, end_p.z),
            Vec3::new(hw * 0.92, pier_h * 0.5, 0.42),
            fwd,
            0.46,
            tint([0.78, 0.74, 0.92], 0.90, 0.04),
        );
    }

    // Tiny glowing violet sconce beacon mid-bridge for dramatic depth read
    if with_center_lantern {
        let mc = p_start.lerp(p_end, 0.5);
        let my = deck_y(0.5) + 0.85;
        for side in [-1.0_f32, 1.0_f32] {
            let lp = Vec3::new(mc.x, my, mc.z) + right * (side * (hw - 0.02));
            stone.add_box(lp - Vec3::Y * 0.22, Vec3::new(0.08, 0.25, 0.08), Mat3::IDENTITY, 0.5, tint([0.70, 0.66, 0.86], 0.92, 0.0));
            window.add_box(lp + Vec3::Y * 0.08, Vec3::new(0.10, 0.18, 0.10), Mat3::IDENTITY, 1.0, [1.0, 0.88, 1.0, 1.0]);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Curtain Walls, Gatehouse & Outer Ramparts (`gothic_castle`)
// ---------------------------------------------------------------------------

fn add_curtain_wall_seg(
    stone: &mut MeshData,
    window: &mut MeshData,
    p0_xz: Vec2,
    p1_xz: Vec2,
    top_y: f32,
    thickness: f32,
    with_slit: bool,
) {
    let p0 = wpos(p0_xz.x, top_y, p0_xz.y);
    let p1 = wpos(p1_xz.x, top_y, p1_xz.y);
    let v = p1 - p0;
    let len = v.length();
    if len < 0.4 {
        return;
    }
    let dir = v * (1.0 / len);
    // Outward normal roughly away from island center
    let mid_xz = (p0_xz + p1_xz) * 0.5;
    let cand_n = Vec3::new(-dir.z, 0.0, dir.x).normalize();
    let out_n = if cand_n.x * mid_xz.x + cand_n.z * mid_xz.y >= 0.0 { cand_n } else { -cand_n };
    let wall_h = top_y - (BASE_Y - 1.2);
    let x_rh = Vec3::Y.cross(out_n).normalize(); // Guarantees right-handed basis (det = +1)
    let rot = Mat3::from_cols(x_rh, Vec3::Y, out_n);
    let mid = (p0 + p1) * 0.5;
    stone.add_box(
        Vec3::new(mid.x, BASE_Y - 1.2 + wall_h * 0.5, mid.z),
        Vec3::new(len * 0.5 + 0.16, wall_h * 0.5, thickness * 0.5),
        rot,
        0.30,
        tint([0.84, 0.80, 0.98], 0.92, 0.06),
    );
    add_battlement_run(stone, p0, p1, out_n, 0.72, thickness, false, 0.98);
    if with_slit && len > 2.2 {
        add_lancet_window(stone, window, Vec3::new(mid.x, top_y - 1.85, mid.z) + out_n * (thickness * 0.5), out_n, 0.28, 1.10);
    }
}

fn build_curtain_walls_and_gatehouse(stone: &mut MeshData, roof: &mut MeshData, window: &mut MeshData) {
    // Perimeter rampart segments hugging plateau contour
    let segs: &[(Vec2, Vec2, f32, bool)] = &[
        // Front-left wall running toward ruined tower
        (Vec2::new(-7.9, 4.1), Vec2::new(-3.2, 6.4), 4.35, true),
        // Front wall left of gatehouse
        (Vec2::new(-3.2, 6.4), Vec2::new(-0.3, 6.6), 4.85, false),
        // Front wall right of gatehouse stepping up toward east cliff bastion
        (Vec2::new(3.6, 6.5), Vec2::new(7.4, 5.2), 4.65, true),
        (Vec2::new(7.4, 5.2), Vec2::new(8.2, 3.2), 4.45, false),
        // East stair-stepped rampart hugging right cliff edge
        (Vec2::new(8.8, 0.7), Vec2::new(10.6, -1.6), 4.05, true),
        (Vec2::new(10.6, -1.6), Vec2::new(8.2, -5.0), 4.25, true),
        // Rear perimeter curtain wall
        (Vec2::new(3.4, -6.2), Vec2::new(-5.2, -6.0), 4.55, true),
        // West rampart connecting rear-left spire toward broken outer tower
        (Vec2::new(-7.8, -4.6), Vec2::new(-9.6, 0.6), 4.20, true),
    ];
    for &(a, b, ty, slit) in segs {
        add_curtain_wall_seg(stone, window, a, b, ty, 0.74, slit);
    }

    // Outer Gatehouse Bastion at front-right courtyard entrance (lx = 1.65, lz = 6.55)
    let gx = 1.65_f32;
    let gz = 6.55_f32;
    for side in [-1.0_f32, 1.0_f32] {
        build_gothic_tower(
            stone,
            roof,
            window,
            gx + side * 1.45,
            gz,
            0.2,
            6.3,
            0.88,
            2.35,
            0.40,
            &[1.18],
            false,
        );
    }
    // Bridge lintel / portcullis arch between twin gatehouse drums
    let gc = wpos(gx, 4.95, gz);
    stone.add_box(gc, Vec3::new(1.35, 1.15, 0.78), Mat3::IDENTITY, 0.48, tint([0.92, 0.88, 1.08], 0.94, 0.08));
    add_battlement_run(stone, gc + Vec3::new(-1.35, 1.15, 0.72), gc + Vec3::new(1.35, 1.15, 0.72), Vec3::Z, 0.65, 0.30, true, 0.82);
    // Recessed dark archway passage + subtle violet slit above
    stone.add_box(wpos(gx, 2.75, gz + 0.12), Vec3::new(0.74, 1.15, 0.58), Mat3::IDENTITY, 0.6, tint([0.24, 0.20, 0.32], 0.85, 0.0));
    add_lancet_window(stone, window, wpos(gx, 4.35, gz + 0.78), Vec3::Z, 0.40, 1.25);

    // Stair-stepped courtyard stone steps leading from gatehouse up to Great Hall
    for st in 0..5 {
        let sy = BASE_Y + 0.12 + st as f32 * 0.22;
        stone.add_box(wpos(0.2, sy, 5.45 - st as f32 * 0.38), Vec3::new(1.25, 0.16, 0.26), Mat3::IDENTITY, 0.5, tint([0.84, 0.80, 0.98], 0.92, 0.04));
    }
}

// ---------------------------------------------------------------------------
// 7. Gnarled Dead Gothic Courtyard Trees (`gothic_castle`, `DeadWood`)
// ---------------------------------------------------------------------------

fn grow_branch(
    wood: &mut MeshData,
    start: Vec3,
    dir: Vec3,
    len: f32,
    r0: f32,
    depth: u32,
    rng: &mut Rng,
) {
    let mid_jitter = Vec3::new(rng.range(-0.22, 0.22), rng.range(0.05, 0.22), rng.range(-0.22, 0.22));
    let mid_dir = (dir + mid_jitter).normalize();
    let mid = start + mid_dir * (len * 0.52);
    let end_dir = (mid_dir + Vec3::new(rng.range(-0.35, 0.35), rng.range(0.08, 0.32), rng.range(-0.35, 0.35))).normalize();
    let end = mid + end_dir * (len * 0.52);
    let rm = r0 * 0.72;
    let r1 = r0 * if depth == 0 { 0.25 } else { 0.52 };
    let sides = if depth >= 2 { 5 } else { 4 };
    let c0 = tint([0.82, 0.70, 0.80], 0.86, 0.0);
    let c1 = tint([0.56, 0.46, 0.58], 0.82, 0.0);
    add_tube_segment(wood, start, mid, r0, rm, sides, c0, lerp_col(c0, c1, 0.5), false);
    add_tube_segment(wood, mid, end, rm, r1, sides, lerp_col(c0, c1, 0.5), c1, depth == 0);
    if depth > 0 {
        let forks = if depth >= 2 { 3 } else { 2 };
        for i in 0..forks {
            let yaw = rng.range(0.0, TAU) + i as f32 * (TAU / forks as f32);
            let spread = rng.range(0.45, 0.88);
            let b_dir = (end_dir * 0.75 + Vec3::new(yaw.cos() * spread, rng.range(0.2, 0.55), yaw.sin() * spread)).normalize();
            grow_branch(wood, end, b_dir, len * rng.range(0.58, 0.74), r1 * 1.05, depth - 1, rng);
        }
    }
}

fn build_dead_trees(wood: &mut MeshData, rng: &mut Rng) {
    let trees: &[(f32, f32, Vec3, f32, f32)] = &[
        (-5.6, 5.5, Vec3::new(-0.18, 1.0, 0.14), 2.15, 0.22),
        (5.4, 5.6, Vec3::new(0.22, 1.0, 0.10), 1.95, 0.20),
        (-11.2, 3.8, Vec3::new(-0.48, 0.88, 0.22), 1.75, 0.18), // Windswept clinging cliff tree
    ];
    for &(lx, lz, dir, len, r0) in trees {
        let r_frac = clamp(Vec2::new(lx, lz).length() / island_radius_at(lz.atan2(lx), 77), 0.0, 0.96);
        let wy = plateau_y_at(lx, lz, r_frac, 77) - 0.12;
        grow_branch(wood, wpos(lx, wy, lz), dir.normalize(), len, r0, 2, rng);
    }
}

/// Outer concentric floating stone ring surrounding Castle Island, linked to the inner
/// circular island by 6 arched stone causeway bridges at specific anchor points (30°, 90°, 150°, 210°, 270°, 330°)
/// so they stay completely clear of the parallel Void Blade chain anchor bastions.
fn build_concentric_outer_ring(
    isl_stone: &mut MeshData,
    c_stone: &mut MeshData,
    c_window: &mut MeshData,
    isl_crystals: &mut MeshData,
    rng: &mut Rng,
) {
    let segs = 60usize;
    let r_in_base = 17.8f32;
    let r_out_base = 21.6f32;
    let top_y = BASE_Y - 0.35;
    let bot_y_base = BASE_Y - 3.6;
    let stone_top_col = tint([0.42, 0.38, 0.50], 0.96, 1.0);
    let stone_side_col = tint([0.28, 0.25, 0.36], 0.92, 1.0);
    let stone_bot_col = tint([0.16, 0.14, 0.22], 0.90, 1.0);
    let parapet_col = tint([0.46, 0.41, 0.56], 0.98, 1.0);
    let glow_col = tint([0.92, 0.56, 1.32], 1.0, 1.0);
    let crystal_col = tint([0.78, 0.42, 1.25], 1.0, 1.0);

    // 1. Concentric floating basalt ring deck + rugged beveled underside
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * TAU;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();

        let n0 = (a0 * 7.0).sin() * 0.42 + (a0 * 13.0 + 0.7).cos() * 0.22;
        let n1 = (a1 * 7.0).sin() * 0.42 + (a1 * 13.0 + 0.7).cos() * 0.22;
        let ri0 = r_in_base - n0 * 0.45;
        let ro0 = r_out_base + n0 * 0.65;
        let ri1 = r_in_base - n1 * 0.45;
        let ro1 = r_out_base + n1 * 0.65;

        let by0 = bot_y_base - ((a0 * 5.0).cos() * 0.5 + 0.5) * 2.1 - (a0 * 11.0).sin().abs() * 0.9;
        let by1 = bot_y_base - ((a1 * 5.0).cos() * 0.5 + 0.5) * 2.1 - (a1 * 11.0).sin().abs() * 0.9;
        let mid_r0 = (ri0 + ro0) * 0.5;
        let mid_r1 = (ri1 + ro1) * 0.5;
        let mid_y0 = by0 - 1.35;
        let mid_y1 = by1 - 1.35;

        let ti0 = wpos(c0 * ri0, top_y, s0 * ri0);
        let to0 = wpos(c0 * ro0, top_y, s0 * ro0);
        let ti1 = wpos(c1 * ri1, top_y, s1 * ri1);
        let to1 = wpos(c1 * ro1, top_y, s1 * ro1);

        let bi0 = wpos(c0 * (ri0 + 0.4), by0, s0 * (ri0 + 0.4));
        let bo0 = wpos(c0 * (ro0 - 0.4), by0, s0 * (ro0 - 0.4));
        let bi1 = wpos(c1 * (ri1 + 0.4), by1, s1 * (ri1 + 0.4));
        let bo1 = wpos(c1 * (ro1 - 0.4), by1, s1 * (ro1 - 0.4));

        let k0 = wpos(c0 * mid_r0, mid_y0, s0 * mid_r0);
        let k1 = wpos(c1 * mid_r1, mid_y1, s1 * mid_r1);

        let mid_a = 0.5 * (a0 + a1);
        let out_dir = Vec3::new(mid_a.cos(), 0.0, mid_a.sin());

        // Top walkway deck
        add_world_uv_quad(isl_stone, ti0, to0, to1, ti1, Vec3::Y, 3.2, 0.0, stone_top_col);
        // Outer cliff wall
        add_world_uv_quad(isl_stone, to0, bo0, bo1, to1, out_dir, 3.2, 0.0, stone_side_col);
        // Inner cliff wall facing the chasm & main Castle Island
        add_world_uv_quad(isl_stone, ti0, ti1, bi1, bi0, -out_dir, 3.2, 0.0, stone_side_col);
        // Faceted underside keel
        add_world_uv_quad(isl_stone, bo0, k0, k1, bo1, Vec3::new(out_dir.x * 0.4, -0.9, out_dir.z * 0.4), 3.4, 0.0, stone_bot_col);
        add_world_uv_quad(isl_stone, k0, bi0, bi1, k1, Vec3::new(-out_dir.x * 0.4, -0.9, -out_dir.z * 0.4), 3.4, 0.0, stone_bot_col);

        // Hanging rock spires beneath select segments
        if i % 5 == 0 {
            let sp_len = rng.range(3.2, 7.8);
            let sp_base = wpos(c0 * mid_r0, mid_y0 + 0.35, s0 * mid_r0);
            let sp_tip = sp_base + Vec3::new(rng.range(-0.6, 0.6), -sp_len, rng.range(-0.6, 0.6));
            add_tube_segment(isl_stone, sp_base, sp_tip, rng.range(0.65, 1.25), 0.08, 6, stone_bot_col, stone_bot_col, true);
        }

        // Low outer rim battlement stones along ring walkway
        if i % 2 == 0 {
            let p_h = 0.62;
            let pr_o = ro0 - 0.15;
            let pr_i = ro0 - 0.65;
            let pb0 = wpos(c0 * pr_i, top_y, s0 * pr_i);
            let pb1 = wpos(c0 * pr_o, top_y, s0 * pr_o);
            let pb2 = wpos(c1 * (ro1 - 0.15), top_y, s1 * (ro1 - 0.15));
            let pb3 = wpos(c1 * (ro1 - 0.65), top_y, s1 * (ro1 - 0.65));
            let pt0 = pb0 + Vec3::Y * p_h;
            let pt1 = pb1 + Vec3::Y * p_h;
            let pt2 = pb2 + Vec3::Y * p_h;
            let pt3 = pb3 + Vec3::Y * p_h;
            add_oriented_quad(c_stone, pt0, pt1, pt2, pt3, Vec3::Y, Vec2::new(1.0, 0.5), parapet_col);
            add_oriented_quad(c_stone, pb1, pb2, pt2, pt1, out_dir, Vec2::new(1.0, 0.5), parapet_col);
            add_oriented_quad(c_stone, pb0, pt0, pt3, pb3, -out_dir, Vec2::new(1.0, 0.5), parapet_col);
        }
    }

    // 2. Six radial arched stone causeway bridges connecting inner Castle Island to outer concentric ring
    let connector_angles_deg: [f32; 6] = [30.0, 90.0, 150.0, 210.0, 270.0, 330.0];
    let inner_anchor_r = 12.6f32;
    let outer_anchor_r = r_in_base + 0.45;
    let bridge_half_w = 1.15f32;

    for &deg in &connector_angles_deg {
        let a = deg.to_radians();
        let (sa, ca) = a.sin_cos();
        let radial = Vec3::new(ca, 0.0, sa);
        let tang = Vec3::new(-sa, 0.0, ca);

        let p_start = wpos(ca * inner_anchor_r, top_y + 0.25, sa * inner_anchor_r);
        let p_end = wpos(ca * outer_anchor_r, top_y, sa * outer_anchor_r);

        // Vaulted causeway deck + underside arch rib
        add_gothic_bridge(c_stone, c_window, p_start, p_end, bridge_half_w, 1.55, top_y - 2.4, true);

        // Outer junction pylon / bastion tower on the concentric ring
        let pylon_c = wpos(ca * (r_in_base + 1.9), top_y - 0.1, sa * (r_in_base + 1.9));
        add_tiled_frustum(c_stone, pylon_c, Mat3::IDENTITY, 2.85, 1.55, 1.32, 8, false, true, 2.4, parapet_col);
        add_tiled_frustum(c_stone, pylon_c + Vec3::Y * 2.85, Mat3::IDENTITY, 1.2, 1.48, 0.18, 8, false, true, 2.4, stone_side_col);

        // Glowing violet junction rune strip / beacon crystal on each anchor point
        let c_base = pylon_c + Vec3::Y * 3.85;
        add_tube_segment(isl_crystals, c_base, c_base + Vec3::Y * 1.15, 0.28, 0.04, 6, crystal_col, glow_col, true);
        // Subtle twin edge pylons framing the radial span near the outer ring
        for side in [-1.0f32, 1.0f32] {
            let post_p = p_end - radial * 0.55 + tang * (side * (bridge_half_w + 0.22));
            add_tiled_frustum(c_stone, post_p, Mat3::IDENTITY, 1.45, 0.34, 0.26, 6, false, true, 2.0, parapet_col);
            add_tube_segment(isl_crystals, post_p + Vec3::Y * 1.45, post_p + Vec3::Y * 1.95, 0.16, 0.03, 5, crystal_col, glow_col, true);
        }
    }
}

// ---------------------------------------------------------------------------
// Public Entrypoint
// ---------------------------------------------------------------------------

pub fn build(
    meshes: &mut SceneMeshes,
    islands: &mut Vec<IslandInfo>,
    lights: &mut Vec<LightInfo>,
    emitters: &mut Vec<ParticleEmitterInfo>,
    seed: u32,
) -> Vec<Vec3> {
    let mut rng = Rng::new(seed.wrapping_add(0xC457_1E01));

    // Exact 1x parallel chain anchors on the right cliff edge facing Void Blade Island
    let local_anchors = vec![
        Vec3::new(-19.5, -1.6, -6.2),
        Vec3::new(-19.5, -3.9, -12.6),
    ];

    // 1. Floating island mass group: "castle_island"
    let mut isl_stone = MeshData::new("castle_island", "castle_island_DarkStone", MaterialId::DarkStone);
    let mut isl_wood = MeshData::new("castle_island", "castle_island_DeadWood", MaterialId::DeadWood);
    let mut isl_moss = MeshData::new("castle_island", "castle_island_DarkMoss", MaterialId::DarkMoss);
    let mut isl_crystals = MeshData::new("castle_island", "castle_island_VoidCrystal", MaterialId::VoidCrystal);

    build_island_core(&mut isl_stone, seed);
    build_island_spires_and_outcrops(&mut isl_stone, &mut rng, seed);
    build_hanging_roots(&mut isl_wood, &mut rng, seed);
    build_moss_drapes(&mut isl_moss, &mut rng, seed);
    build_satellite_rocks(&mut isl_stone, &mut rng, seed);
    build_void_crystal_accents(&mut isl_crystals, &mut rng);

    // 2. Gothic castle architecture group: "gothic_castle"
    let mut c_stone = MeshData::new("gothic_castle", "gothic_castle_CastleStone", MaterialId::CastleStone);
    let mut c_roof = MeshData::new("gothic_castle", "gothic_castle_CastleRoof", MaterialId::CastleRoof);
    let mut c_window = MeshData::new("gothic_castle", "gothic_castle_CastleWindow", MaterialId::CastleWindow);
    let mut c_wood = MeshData::new("gothic_castle", "gothic_castle_DeadWood", MaterialId::DeadWood);

    build_chain_anchor_bastions(&mut isl_stone, &mut c_stone, &local_anchors);
    build_central_keep(&mut c_stone, &mut c_roof, &mut c_window);
    build_great_hall(&mut c_stone, &mut c_roof, &mut c_window);

    // Asymmetric flanking needle spires (finials <= 18.3, clearly shorter than keep 20.5 & Blade 32.8!)
    // Right-front tall needle spire facing Void Blade Island (finial y ≈ 17.9)
    build_gothic_tower(
        &mut c_stone,
        &mut c_roof,
        &mut c_window,
        8.2,
        1.8,
        -1.5,
        12.0,
        1.82,
        5.35,
        0.58,
        &[0.39, 1.18, 1.96, 2.75, -0.39],
        true,
    );
    // Secondary stepping bastion sub-turret clinging to right-front spire
    build_gothic_tower(
        &mut c_stone,
        &mut c_roof,
        &mut c_window,
        9.6,
        0.10,
        -1.0,
        8.6,
        1.12,
        4.10,
        0.44,
        &[0.39, 1.18, -0.39],
        false,
    );
    // Rear-right tall slender spire (finial y ≈ 18.3)
    build_gothic_tower(
        &mut c_stone,
        &mut c_roof,
        &mut c_window,
        4.8,
        -5.6,
        -0.9,
        12.7,
        1.52,
        5.05,
        0.60,
        &[0.39, -0.39, -1.18, -1.96, 1.18],
        true,
    );
    // Rear-left slender spire (finial y ≈ 16.6)
    build_gothic_tower(
        &mut c_stone,
        &mut c_roof,
        &mut c_window,
        -6.6,
        -5.4,
        -0.8,
        11.5,
        1.42,
        4.55,
        0.58,
        &[2.75, -2.75, -1.96, -1.18, 1.96],
        false,
    );

    // Outer-left hollow broken/ruined tower + fallen rubble
    build_ruined_tower(&mut c_stone, &mut c_roof, &mut c_window, &mut c_wood, &mut rng);

    // 4 Vaulted pointed-arch gothic sky-bridges uniting every tower across chasms
    // 1) Hero West Bridge: Keep west central bay (clear of zo=±1.85 buttresses!) -> Broken outer-left tower
    add_gothic_bridge(
        &mut c_stone,
        &mut c_window,
        wpos(-3.7, 7.25, -0.80),
        wpos(-7.35, 6.85, 1.85),
        1.28,
        2.35,
        BASE_Y - 0.8,
        true,
    );
    // 2) Hero East Sky-Bridge: Keep east central bay -> Right-front tall spire
    add_gothic_bridge(
        &mut c_stone,
        &mut c_window,
        wpos(2.9, 8.05, -0.80),
        wpos(6.65, 8.05, 1.35),
        1.30,
        2.55,
        BASE_Y - 0.8,
        true,
    );
    // 3) Northwest Silhouette Bridge: Broken tower -> Rear-left spire along left skyline
    add_gothic_bridge(
        &mut c_stone,
        &mut c_window,
        wpos(-8.35, 6.65, 0.85),
        wpos(-6.85, 6.85, -4.05),
        1.18,
        2.30,
        BASE_Y - 0.8,
        false,
    );
    // 4) Rear East Connector Bridge: Keep rear-right -> Rear-right spire
    add_gothic_bridge(
        &mut c_stone,
        &mut c_window,
        wpos(2.15, 7.75, -3.55),
        wpos(4.10, 7.65, -4.85),
        1.16,
        2.15,
        BASE_Y - 0.6,
        false,
    );

    build_curtain_walls_and_gatehouse(&mut c_stone, &mut c_roof, &mut c_window);
    build_dead_trees(&mut c_wood, &mut rng);
    build_concentric_outer_ring(&mut isl_stone, &mut c_stone, &mut c_window, &mut isl_crystals, &mut rng);

    // Apply uniform 3.0x scale transform around OLD_ORIGIN -> (CASTLE_ISLAND_CENTER.x, CASTLE_BASE_Y, CASTLE_ISLAND_CENTER.z).
    // Uniform positive scale preserves unit normals and CCW outward winding; scale stone/roof UVs 2x for finer colossal detail.
    let apply_scale = |m: &mut MeshData, uv_mult: f32| {
        for v in &mut m.vertices {
            v.pos = scale_to_world(v.pos);
            v.uv.x *= uv_mult;
            v.uv.y *= uv_mult;
        }
    };
    apply_scale(&mut isl_stone, 2.0);
    apply_scale(&mut isl_wood, 1.0);
    apply_scale(&mut isl_moss, 1.0);
    apply_scale(&mut isl_crystals, 1.0);
    apply_scale(&mut c_stone, 2.0);
    apply_scale(&mut c_roof, 2.0);
    apply_scale(&mut c_window, 1.0); // Keep [0,1] gothic lancet emission mapping intact
    apply_scale(&mut c_wood, 1.0);

    let anchors: Vec<Vec3> = local_anchors.into_iter().map(scale_to_world).collect();

    meshes.push(isl_stone);
    meshes.push(isl_wood);
    meshes.push(isl_moss);
    meshes.push(isl_crystals);
    meshes.push(c_stone);
    meshes.push(c_roof);
    meshes.push(c_window);
    meshes.push(c_wood);

    // 3. Manifest metadata (scaled 3.0x)
    islands.push(IslandInfo {
        id: "castle_island".into(),
        label: "Gothic Castle Citadel".into(),
        kind: "castle",
        center: CASTLE_ISLAND_CENTER,
        radius: 13.5 * CASTLE_SCALE,
        height: 25.0 * CASTLE_SCALE,
        prop_summary: "Colossal 3X gothic keep, flying buttresses, 3 needle spires, hollow ruined tower, 4 vaulted pointed-arch bridges, curtain walls, gatehouse, hanging roots & dark moss".into(),
        chain_anchor: (anchors[0] + anchors[1]) * 0.5,
        chain_kind: "parallel",
        bob_phase: 1.7,
        bob_amp: 0.14,
    });

    lights.push(LightInfo {
        name: "CastleKeepWindowGlow".into(),
        kind: "point",
        pos: scale_to_world(wpos(-0.3, 8.8, 3.6)),
        dir: Vec3::ZERO,
        color: [0.78, 0.34, 1.0],
        intensity: 2.6 * 1.65,
        range: 18.0 * CASTLE_SCALE,
    });
    lights.push(LightInfo {
        name: "CastleEastBridgeGlow".into(),
        kind: "point",
        pos: scale_to_world(wpos(4.8, 8.8, 1.4)),
        dir: Vec3::ZERO,
        color: [0.72, 0.30, 0.98],
        intensity: 1.9 * 1.65,
        range: 14.0 * CASTLE_SCALE,
    });
    lights.push(LightInfo {
        name: "CastleRuinedTowerGlow".into(),
        kind: "point",
        pos: scale_to_world(wpos(-7.2, 7.6, 2.2)),
        dir: Vec3::ZERO,
        color: [0.66, 0.28, 0.95],
        intensity: 1.6 * 1.65,
        range: 13.0 * CASTLE_SCALE,
    });
    lights.push(LightInfo {
        name: "CastleRearSpireGlow".into(),
        kind: "point",
        pos: scale_to_world(wpos(0.8, 13.0, -7.2)),
        dir: Vec3::ZERO,
        color: [0.62, 0.42, 1.0],
        intensity: 1.4 * 1.65,
        range: 16.0 * CASTLE_SCALE,
    });

    emitters.push(ParticleEmitterInfo {
        name: "CastleAshEmbers".into(),
        center: scale_to_world(wpos(0.0, 11.2, 0.0)),
        box_extent: Vec3::new(12.5, 11.5, 10.5) * CASTLE_SCALE,
        color: [0.84, 0.38, 1.0],
        count: 110,
        is_ember: true,
    });
    emitters.push(ParticleEmitterInfo {
        name: "CastleCliffMistDust".into(),
        center: scale_to_world(wpos(0.0, -5.0, 0.0)),
        box_extent: Vec3::new(13.0, 9.0, 10.0) * CASTLE_SCALE,
        color: [0.56, 0.46, 0.80],
        count: 65,
        is_ember: false,
    });

    anchors
}
