//! Void Blade Island + Cracked 3-Tier Rune Altar + Colossal Void Blade
//! + Fractured Winged Crossguard + Crowned Gothic Pommel + Rising Energy Streams.

use crate::math::{clamp, lerp, smoothstep, Mat3, Vec2, Vec3, PI, TAU};
use crate::mesh::MeshData;
use crate::mesh::SceneMeshes;
use crate::noise::{fbm2, fbm3, ridged3, Rng};
use crate::types::{
    IslandInfo, LightInfo, MaterialId, ParticleEmitterInfo, ALTAR_CENTER, BLADE_APEX,
    BLADE_ISLAND_CENTER,
};

const GROUP_ISLAND: &str = "void_blade_island";
const GROUP_BLADE: &str = "void_blade";
const GROUP_STREAMS: &str = "energy_streams";

/// Main island horizontal center (matches `BLADE_ISLAND_CENTER.x/z`).
const ISLAND_CX: f32 = BLADE_ISLAND_CENTER.x;
const ISLAND_CZ: f32 = BLADE_ISLAND_CENTER.z;
const PLATEAU_Y: f32 = ALTAR_CENTER.y; // -0.6
const ALTAR_BASE_RADIUS: f32 = 7.45;
const BLADE_BASE_Y: f32 = -1.2;
const CROSSGUARD_Y: f32 = 22.8;
const HILT_TOP_Y: f32 = 30.0;

// ---------------------------------------------------------------------------
// Low-level flat-shaded & outward-winding geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn add_flat_quad_uv(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    uv0: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    uv3: Vec2,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    c3: [f32; 4],
) {
    let n_raw = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
    if n_raw.length_sq() < 1e-10 {
        return;
    }
    let n = n_raw.normalize();
    let i0 = mesh.push_vert(p0, n, uv0, c0);
    let i1 = mesh.push_vert(p1, n, uv1, c1);
    let i2 = mesh.push_vert(p2, n, uv2, c2);
    let i3 = mesh.push_vert(p3, n, uv3, c3);
    mesh.push_quad(i0, i1, i2, i3);
}

#[inline]
fn add_flat_tri_uv(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    uv0: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
) {
    let n_raw = (p1 - p0).cross(p2 - p0);
    if n_raw.length_sq() < 1e-10 {
        return;
    }
    let n = n_raw.normalize();
    let i0 = mesh.push_vert(p0, n, uv0, c0);
    let i1 = mesh.push_vert(p1, n, uv1, c1);
    let i2 = mesh.push_vert(p2, n, uv2, c2);
    mesh.push_tri(i0, i1, i2);
}

/// Push a flat-shaded quad automatically oriented so its normal points away from `inside_ref`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_outward_quad(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    uv0: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    uv3: Vec2,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    c3: [f32; 4],
    inside_ref: Vec3,
) {
    let center = (p0 + p1 + p2 + p3) * 0.25;
    let n_raw = (p1 - p0).cross(p2 - p0) + (p2 - p0).cross(p3 - p0);
    if n_raw.length_sq() < 1e-10 {
        return;
    }
    if n_raw.dot(center - inside_ref) >= 0.0 {
        add_flat_quad_uv(mesh, p0, p1, p2, p3, uv0, uv1, uv2, uv3, c0, c1, c2, c3);
    } else {
        add_flat_quad_uv(mesh, p0, p3, p2, p1, uv0, uv3, uv2, uv1, c0, c3, c2, c1);
    }
}

/// Push a flat-shaded triangle automatically oriented away from `inside_ref`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_outward_tri(
    mesh: &mut MeshData,
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    uv0: Vec2,
    uv1: Vec2,
    uv2: Vec2,
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    inside_ref: Vec3,
) {
    let center = (p0 + p1 + p2) * (1.0 / 3.0);
    let n_raw = (p1 - p0).cross(p2 - p0);
    if n_raw.length_sq() < 1e-10 {
        return;
    }
    if n_raw.dot(center - inside_ref) >= 0.0 {
        add_flat_tri_uv(mesh, p0, p1, p2, uv0, uv1, uv2, c0, c1, c2);
    } else {
        add_flat_tri_uv(mesh, p0, p2, p1, uv0, uv2, uv1, c0, c2, c1);
    }
}

/// Add a closed outward-facing oriented box with custom per-vertex tint (no texture stretch issues).
fn add_beveled_bar(
    mesh: &mut MeshData,
    a: Vec3,
    b: Vec3,
    w_a: f32,
    t_a: f32,
    w_b: f32,
    t_b: f32,
    up_hint: Vec3,
    col_a: [f32; 4],
    col_b: [f32; 4],
) {
    let dir = b - a;
    if dir.length_sq() < 1e-8 {
        return;
    }
    let f = dir.normalize();
    let h = if f.cross(up_hint).length_sq() < 1e-4 {
        Vec3::Z
    } else {
        up_hint
    };
    let r = f.cross(h).normalize();
    let u = r.cross(f).normalize();
    let ring = |c: Vec3, w: f32, t: f32| -> [Vec3; 4] {
        [
            c - r * w - u * t,
            c + r * w - u * t,
            c + r * w + u * t,
            c - r * w + u * t,
        ]
    };
    let ra = ring(a, w_a, t_a);
    let rb = ring(b, w_b, t_b);
    let mid = (a + b) * 0.5;
    for i in 0..4 {
        let j = (i + 1) % 4;
        add_outward_quad(
            mesh,
            ra[i],
            ra[j],
            rb[j],
            rb[i],
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
            col_a,
            col_a,
            col_b,
            col_b,
            mid,
        );
    }
    add_outward_quad(
        mesh,
        ra[0],
        ra[3],
        ra[2],
        ra[1],
        Vec2::new(0.0, 0.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(1.0, 0.0),
        col_a,
        col_a,
        col_a,
        col_a,
        mid,
    );
    add_outward_quad(
        mesh,
        rb[0],
        rb[1],
        rb[2],
        rb[3],
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
        col_b,
        col_b,
        col_b,
        col_b,
        mid,
    );
}

/// Add a sharp faceted diamond-section wing feather-blade sweeping along polyline `stations`.
/// Each station is `(center, chord_dir, normal_dir, half_width, half_thick, col)`.
fn add_wing_feather(mesh: &mut MeshData, stations: &[(Vec3, Vec3, Vec3, f32, f32, [f32; 4])]) {
    if stations.len() < 2 {
        return;
    }
    let profile = |s: &(Vec3, Vec3, Vec3, f32, f32, [f32; 4])| -> ([Vec3; 6], Vec3, [f32; 4]) {
        let (c, chord, norm, hw, ht, col) = *s;
        let ch = chord.normalize();
        let nn = norm.normalize();
        // Hexagonal/sharp-diamond cross section: sharp leading edge, sharp trailing edge, beveled flats
        let pts = [
            c + ch * hw,                               // 0 sharp leading edge
            c + ch * (hw * 0.28) + nn * ht,            // 1 front upper ridge
            c - ch * (hw * 0.45) + nn * (ht * 0.52),   // 2 front lower bevel
            c - ch * hw,                               // 3 sharp trailing edge
            c - ch * (hw * 0.45) - nn * (ht * 0.52),   // 4 back lower bevel
            c + ch * (hw * 0.28) - nn * ht,            // 5 back upper ridge
        ];
        (pts, c, col)
    };
    let mut rings = Vec::with_capacity(stations.len());
    for s in stations {
        rings.push(profile(s));
    }
    let n_prof = 6;
    for k in 0..rings.len() - 1 {
        let (p_a, c_a, col_a) = rings[k];
        let (p_b, c_b, col_b) = rings[k + 1];
        let mid = (c_a + c_b) * 0.5;
        let v0 = k as f32 / (rings.len() - 1) as f32;
        let v1 = (k + 1) as f32 / (rings.len() - 1) as f32;
        for i in 0..n_prof {
            let j = (i + 1) % n_prof;
            let u0 = i as f32 / n_prof as f32;
            let u1 = (i + 1) as f32 / n_prof as f32;
            add_outward_quad(
                mesh,
                p_a[i],
                p_a[j],
                p_b[j],
                p_b[i],
                Vec2::new(u0, v0),
                Vec2::new(u1, v0),
                Vec2::new(u1, v1),
                Vec2::new(u0, v1),
                col_a,
                col_a,
                col_b,
                col_b,
                mid,
            );
        }
    }
    // Cap root
    let (r0, c0, col0) = rings[0];
    let inside0 = rings[1].1;
    for i in 0..n_prof {
        let j = (i + 1) % n_prof;
        add_outward_tri(
            mesh,
            c0,
            r0[i],
            r0[j],
            Vec2::new(0.5, 0.5),
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            col0,
            col0,
            col0,
            inside0,
        );
    }
    // Taper to razor tip point beyond last station
    let last = stations.len() - 1;
    let (rl, cl, coll) = rings[last];
    let tip_dir = (cl - rings[last - 1].1).normalize();
    let tip = cl + tip_dir * (stations[last].3.max(0.18) * 1.45);
    let inside_l = rings[last - 1].1;
    for i in 0..n_prof {
        let j = (i + 1) % n_prof;
        add_outward_tri(
            mesh,
            rl[i],
            rl[j],
            tip,
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
            coll,
            coll,
            coll,
            inside_l,
        );
    }
}

/// Add a jagged, faceted hanging (or oriented) stalactite rock spire from `start` to `end`.
#[allow(clippy::too_many_arguments)]
fn add_jagged_spire(
    mesh: &mut MeshData,
    start: Vec3,
    end: Vec3,
    r_base: f32,
    r_tip: f32,
    sides: usize,
    segs: usize,
    cant: Vec3,
    seed: u32,
    col_root: [f32; 4],
    col_tip: [f32; 4],
) {
    let dir = end - start;
    let len = dir.length();
    if len < 0.2 {
        return;
    }
    let axis = dir * (1.0 / len);
    let hint = if axis.x.abs() < 0.85 { Vec3::X } else { Vec3::Z };
    let z_axis = hint.cross(axis).normalize();
    let x_axis = axis.cross(z_axis).normalize();
    let mut rings: Vec<(Vec<Vec3>, Vec3, [f32; 4], f32)> = Vec::with_capacity(segs + 1);
    let twist_total = (fbm2(Vec2::new(start.x * 0.2, start.z * 0.2), 2, seed) - 0.5) * 1.1;

    for s in 0..=segs {
        let t = s as f32 / segs as f32;
        let curve = (t * (1.0 - t) * 4.0) * 0.55 + t * t * 0.45;
        let center = start.lerp(end, t) + cant * curve;
        // Stepped craggy taper (not a smooth cone!)
        let base_r = lerp(r_base, r_tip, t.powf(0.82));
        let step_ridge = 1.0 + 0.16 * (t * 14.0 + seed as f32 * 0.37).sin() * (1.0 - t * 0.6);
        let twist = twist_total * t;
        let col = [
            lerp(col_root[0], col_tip[0], t),
            lerp(col_root[1], col_tip[1], t),
            lerp(col_root[2], col_tip[2], t),
            lerp(col_root[3], col_tip[3], t),
        ];
        let mut pts = Vec::with_capacity(sides);
        for i in 0..sides {
            let a = (i as f32 / sides as f32) * TAU + twist;
            let (sa, ca) = a.sin_cos();
            let rad_dir = x_axis * ca + z_axis * sa;
            let sample = Vec3::new(ca * 1.6 + t * 2.1, t * 3.4, sa * 1.6 - t * 1.7);
            let n = ridged3(sample, 2, seed.wrapping_add(i as u32 * 19));
            let facet = 0.72 + n * 0.52;
            let r = (base_r * step_ridge * facet).max(0.03);
            pts.push(center + rad_dir * r);
        }
        rings.push((pts, center, col, t));
    }

    for s in 0..segs {
        let (ref ra, ca, col_a, t0) = rings[s];
        let (ref rb, cb, col_b, t1) = rings[s + 1];
        let mid = (ca + cb) * 0.5;
        for i in 0..sides {
            let j = (i + 1) % sides;
            let u0 = i as f32 / sides as f32 * 2.0;
            let u1 = (i + 1) as f32 / sides as f32 * 2.0;
            add_outward_quad(
                mesh,
                ra[i],
                ra[j],
                rb[j],
                rb[i],
                Vec2::new(u0, t0 * 3.0),
                Vec2::new(u1, t0 * 3.0),
                Vec2::new(u1, t1 * 3.0),
                Vec2::new(u0, t1 * 3.0),
                col_a,
                col_a,
                col_b,
                col_b,
                mid,
            );
        }
    }
    // Sharp fractured tip point
    let (ref rl, _cl, col_l, _) = rings[segs];
    let tip = end + axis * (r_tip.max(0.28) * 1.9);
    let inside_ref = rings[segs - 1].1;
    for i in 0..sides {
        let j = (i + 1) % sides;
        add_outward_tri(
            mesh,
            rl[i],
            rl[j],
            tip,
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.5, 1.0),
            col_l,
            col_l,
            col_l,
            inside_ref,
        );
    }
}

/// Parametric outer rim radius of the main Void Blade Island around azimuth `phi`.
/// Deliberately includes rugged promontories, left-side castle-chain bastions, and jagged crags.
fn island_rim_radius(phi: f32, seed: u32) -> f32 {
    let (sp, cp) = phi.sin_cos();
    let rx = 18.4_f32;
    let rz = 14.2_f32;
    let base_ell = 1.0 / ((cp / rx).powi(2) + (sp / rz).powi(2)).sqrt();

    let n1 = fbm2(Vec2::new(cp * 2.0 + 3.1, sp * 2.0 - 1.7), 3, seed.wrapping_add(11));
    let n2 = fbm2(Vec2::new(cp * 4.7 - 2.3, sp * 4.7 + 4.9), 2, seed.wrapping_add(29));
    let ridge = (1.0 - ((n2 * 2.0 - 1.0).abs())).powf(1.4);

    let mut r = base_ell * (0.86 + n1 * 0.24 + (ridge - 0.5) * 0.14);

    // Left cliff promontory anchors near (-6.2, -3.6, -2.5) & (-6.2, -4.8, -8.5)
    // Relative to (9.5, 0.0): (-15.7, -2.5) -> phi ~ -2.984, (-15.7, -8.5) -> phi ~ -2.646
    let ang_diff = |a: f32, b: f32| -> f32 {
        let mut d = (a - b) % TAU;
        if d > PI {
            d -= TAU;
        }
        if d < -PI {
            d += TAU;
        }
        d.abs()
    };
    let d_a0 = ang_diff(phi, (-2.5_f32).atan2(-15.7));
    let d_a1 = ang_diff(phi, (-8.5_f32).atan2(-15.7));
    let b0 = (-d_a0 * d_a0 / 0.06).exp();
    let b1 = (-d_a1 * d_a1 / 0.06).exp();
    r = lerp(r, 16.4, b0 * 0.65);
    r = lerp(r, 18.2, b1 * 0.72);

    // Dramatic right-side and back craggy juts
    let d_r = ang_diff(phi, 0.25);
    let d_br = ang_diff(phi, -0.95);
    let d_bl = ang_diff(phi, -2.05);
    r += 1.9 * (-d_r * d_r / 0.14).exp();
    r += 1.7 * (-d_br * d_br / 0.11).exp();
    r += 1.4 * (-d_bl * d_bl / 0.12).exp();

    // Slightly pull in front-center lip so camera sees the cracked altar & blade base clearly
    let d_front = ang_diff(phi, PI * 0.5);
    r -= 1.2 * (-d_front * d_front / 0.22).exp();

    r.max(11.5)
}

#[inline]
fn island_top_y(x: f32, z: f32, phi: f32, r_frac: f32, seed: u32) -> f32 {
    let dx = x - ALTAR_CENTER.x;
    let dz = z - ALTAR_CENTER.z;
    let dist_altar = (dx * dx + dz * dz).sqrt();
    // Flat recessed cradle right under the 3-tier altar
    if dist_altar < ALTAR_BASE_RADIUS - 0.6 {
        return PLATEAU_Y - 0.35;
    }
    let blend = smoothstep(ALTAR_BASE_RADIUS - 0.6, ALTAR_BASE_RADIUS + 3.2, dist_altar);
    let terrace_n = fbm2(Vec2::new(x * 0.16, z * 0.16), 3, seed.wrapping_add(47));
    let fine_n = fbm2(Vec2::new(x * 0.42 + 4.0, z * 0.42 - 2.0), 2, seed.wrapping_add(61));
    // Quantize subtly into fractured rock terraces
    let step_t = (terrace_n * 3.4).floor() * 0.22 + (terrace_n * 3.4).fract().powf(3.0) * 0.18;

    // Back-side craggy rim ridge rising slightly like a fractured amphitheater
    let back_mask = smoothstep(-1.0, -8.5, dz) * smoothstep(0.45, 0.92, r_frac);
    let front_dip = smoothstep(3.5, 11.5, dz) * smoothstep(0.45, 0.95, r_frac);
    let rim_lip = smoothstep(0.68, 0.96, r_frac) * (0.65 + 0.55 * (phi * 5.0).sin());
    let edge_drop = smoothstep(0.92, 1.0, r_frac) * 0.72;

    let outer_y = PLATEAU_Y - 0.15 + step_t + (fine_n - 0.5) * 0.65 + back_mask * 2.15 + rim_lip * 0.55
        - front_dip * 0.85
        - edge_drop;
    lerp(PLATEAU_Y - 0.35, outer_y, blend)
}

#[inline]
fn altar_uv(world_x: f32, world_z: f32) -> Vec2 {
    let span = ALTAR_BASE_RADIUS * 2.0;
    Vec2::new(
        clamp(0.5 + (world_x - ALTAR_CENTER.x) / span, 0.0, 1.0),
        clamp(0.5 + (world_z - ALTAR_CENTER.z) / span, 0.0, 1.0),
    )
}

// ---------------------------------------------------------------------------
// 1. Main Floating Island Mass, Buttresses, Stalactites, Rubble & Crystals
// ---------------------------------------------------------------------------

fn build_island_body(stone: &mut MeshData, seed: u32) {
    let lon_segs = 80usize;
    let top_rings = 7usize;
    let wall_rings = 9usize;
    let under_rings = 9usize;
    let total_rings = top_rings + wall_rings + under_rings;

    let mut rings: Vec<Vec<(Vec3, Vec2, [f32; 4])>> = Vec::with_capacity(total_rings);

    // Top plateau rings: from r_frac = 0.16 out to 1.0
    for ri in 0..top_rings {
        let f = lerp(0.16, 1.0, ri as f32 / (top_rings - 1) as f32);
        let mut ring = Vec::with_capacity(lon_segs + 1);
        for i in 0..=lon_segs {
            let phi = (i % lon_segs) as f32 / lon_segs as f32 * TAU;
            let (sp, cp) = phi.sin_cos();
            let rim = island_rim_radius(phi, seed);
            let r = rim * f;
            let x = ISLAND_CX + cp * r;
            let z = ISLAND_CZ + sp * r;
            let y = island_top_y(x, z, phi, f, seed);
            let rock_tint = 0.80 + 0.28 * fbm3(Vec3::new(x * 0.18, y * 0.25, z * 0.18), 2, seed + 7);
            let edge_glow = smoothstep(0.75, 1.0, f) * 0.22;
            let col = [rock_tint * 0.92, rock_tint * 0.90, rock_tint * 1.06, edge_glow];
            ring.push((Vec3::new(x, y, z), Vec2::new(x * 0.08, z * 0.08), col));
        }
        rings.push(ring);
    }

    // Stratified basalt cliff wall rings descending from rim down to belly y ≈ -10.8
    for wi in 1..=wall_rings {
        let wt = wi as f32 / wall_rings as f32;
        // Basalt shelf strata oscillations
        let strata_ledge = match wi {
            1 => 1.03,
            2 => 0.96,
            3 => 1.01,
            4 => 0.92,
            5 => 0.95,
            6 => 0.86,
            7 => 0.88,
            8 => 0.77,
            _ => 0.69,
        };
        let y_base = lerp(PLATEAU_Y - 0.55, -10.8, wt.powf(1.06));
        let mut ring = Vec::with_capacity(lon_segs + 1);
        for i in 0..=lon_segs {
            let phi = (i % lon_segs) as f32 / lon_segs as f32 * TAU;
            let (sp, cp) = phi.sin_cos();
            let rim = island_rim_radius(phi, seed);
            let crag = ridged3(Vec3::new(cp * 3.1, wt * 4.5, sp * 3.1), 3, seed.wrapping_add(83));
            let overhang = (fbm2(Vec2::new(cp * 5.2, wt * 2.8 + sp * 5.2), 2, seed + 99) - 0.5) * 0.16;
            let r = rim * (strata_ledge + (crag - 0.48) * 0.22 + overhang);
            let x = ISLAND_CX + cp * r;
            let z = ISLAND_CZ + sp * r;
            let y_jitter = (fbm2(Vec2::new(cp * 6.0 + wt * 2.0, sp * 6.0), 2, seed + 113) - 0.5) * 1.15;
            let y = y_base + y_jitter;
            // Stratified dark slate banding + deeper underside AO
            let band = 0.78 + 0.24 * (y * 1.25).sin();
            let ao = lerp(0.95, 0.56, wt);
            let col = [band * ao * 0.90, band * ao * 0.86, band * ao * 1.12, 0.10 + wt * 0.18];
            let u = (i as f32) / (lon_segs as f32);
            ring.push((Vec3::new(x, y, z), Vec2::new(u * 5.0, wt * 2.4), col));
        }
        rings.push(ring);
    }

    // Underside funnel breaking into jagged root knuckles down to y ≈ -19.8
    for ui in 1..=under_rings {
        let ut = ui as f32 / under_rings as f32;
        let taper = (1.0 - ut).powf(0.86);
        let y_base = lerp(-10.8, -19.8, ut.powf(0.92));
        let mut ring = Vec::with_capacity(lon_segs + 1);
        for i in 0..=lon_segs {
            let phi = (i % lon_segs) as f32 / lon_segs as f32 * TAU;
            let (sp, cp) = phi.sin_cos();
            let rim = island_rim_radius(phi, seed);
            let knuckle = (0.5 + 0.5 * (phi * 5.0 + 0.6).sin()).powf(1.8) * 1.9 * (1.0 - ut * 0.35);
            let crag = ridged3(Vec3::new(cp * 2.8, ut * 5.2, sp * 2.8), 3, seed.wrapping_add(137));
            let r = (rim * 0.69 * taper * (0.76 + crag * 0.44)).max(0.28);
            let x = ISLAND_CX + cp * r;
            let z = ISLAND_CZ + sp * r;
            let y = y_base - knuckle - (crag - 0.4) * 2.4 * (0.4 + 0.6 * ut);
            let ao = lerp(0.56, 0.36, ut);
            let col = [ao * 0.88, ao * 0.80, ao * 1.24, 0.16 + ut * 0.25];
            let u = (i as f32) / (lon_segs as f32);
            ring.push((Vec3::new(x, y, z), Vec2::new(u * 4.0, 2.4 + ut * 2.2), col));
        }
        rings.push(ring);
    }

    // Stitch all rings into crisp flat-shaded CCW outward triangles
    // Verified: inner-top -> outer-rim -> cliff-down -> underside-bottom with phi increasing
    // yields outward normal for quad(prev[i], prev[i+1], next[i+1], next[i]).
    for ri in 0..rings.len() - 1 {
        let r0 = &rings[ri];
        let r1 = &rings[ri + 1];
        for i in 0..lon_segs {
            let (p0, uv0, c0) = r0[i];
            let (p1, uv1, c1) = r0[i + 1];
            let (p2, uv2, c2) = r1[i + 1];
            let (p3, uv3, c3) = r1[i];
            // Alternate diagonal slightly for organic rock triangulation
            if (ri + i) % 2 == 0 {
                add_flat_tri_uv(stone, p0, p1, p2, uv0, uv1, uv2, c0, c1, c2);
                add_flat_tri_uv(stone, p0, p2, p3, uv0, uv2, uv3, c0, c2, c3);
            } else {
                add_flat_tri_uv(stone, p0, p1, p3, uv0, uv1, uv3, c0, c1, c3);
                add_flat_tri_uv(stone, p1, p2, p3, uv1, uv2, uv3, c1, c2, c3);
            }
        }
    }

    // Close top center under altar
    let top_center = Vec3::new(ISLAND_CX, PLATEAU_Y - 0.40, ISLAND_CZ);
    let top_col = [0.72, 0.70, 0.85, 0.0];
    let top_ring = &rings[0];
    for i in 0..lon_segs {
        let (p1, uv1, c1) = top_ring[i];
        let (p2, uv2, c2) = top_ring[i + 1];
        add_flat_tri_uv(stone, top_center, p2, p1, Vec2::new(0.0, 0.0), uv2, uv1, top_col, c2, c1);
    }

    // Close bottom apex converging into the central root spire
    let bot_center = Vec3::new(ISLAND_CX, -21.2, ISLAND_CZ);
    let bot_col = [0.34, 0.28, 0.50, 0.30];
    let bot_ring = &rings[rings.len() - 1];
    for i in 0..lon_segs {
        let (p0, uv0, c0) = bot_ring[i];
        let (p1, uv1, c1) = bot_ring[i + 1];
        add_flat_tri_uv(stone, p0, p1, bot_center, uv0, uv1, Vec2::new(0.5, 4.8), c0, c1, bot_col);
    }
}

fn build_cliff_buttresses_and_columns(stone: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(199));

    // Dedicated heavy basalt anchor buttresses cradling the 2 Castle Island chain sockets
    let castle_sockets = [
        (Vec3::new(-6.2, -3.6, -2.5), Vec3::new(2.8, 3.6, 2.5)),
        (Vec3::new(-6.2, -4.8, -8.5), Vec3::new(2.6, 3.9, 2.4)),
    ];
    for (idx, &(pos, scale)) in castle_sockets.iter().enumerate() {
        let s = seed.wrapping_add(240 + idx as u32 * 31);
        stone.add_displaced_sphere(pos + Vec3::new(0.8, 0.0, 0.0), scale, 6, 8, true, |d| {
            let r = ridged3(d * 2.2, 2, s);
            let strata = (d.y * 5.0).sin() * 0.07;
            let disp = 0.78 + r * 0.34 + strata;
            let shade = 0.65 + 0.32 * (d.y * 0.5 + 0.5);
            (disp, [shade * 0.90, shade * 0.86, shade * 1.10, 0.16])
        });
        // Add jagged basalt tooth below each anchor buttress
        add_jagged_spire(
            stone,
            pos + Vec3::new(0.9, -1.8, 0.0),
            pos + Vec3::new(0.2, -9.2 - idx as f32 * 1.8, 0.3),
            1.65,
            0.14,
            6,
            4,
            Vec3::new(-0.3, 0.0, 0.2),
            s + 7,
            [0.64, 0.58, 0.80, 0.12],
            [0.36, 0.30, 0.54, 0.26],
        );
    }

    // 14 chunky stepped basalt shelf spurs & crag bastions around the rim
    for i in 0..14usize {
        let phi = (i as f32 / 14.0) * TAU + rng.range(-0.12, 0.12);
        // Keep front sightline slightly lower
        let is_front = (phi - PI * 0.5).abs() < 0.45;
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * rng.range(0.84, 0.98);
        let x = ISLAND_CX + cp * rim;
        let z = ISLAND_CZ + sp * rim;
        let top_y = island_top_y(x, z, phi, 0.92, seed) + if is_front { -0.6 } else { rng.range(0.0, 1.45) };
        let h = rng.range(3.6, 8.2);
        let sx = rng.range(2.2, 4.1);
        let sz = rng.range(2.0, 3.8);
        let s = seed.wrapping_add(310 + i as u32 * 17);
        stone.add_displaced_sphere(
            Vec3::new(x, top_y - h * 0.38, z),
            Vec3::new(sx, h * 0.56, sz),
            5,
            8,
            true,
            |d| {
                let n = ridged3(d * 2.4, 2, s);
                let flat_top = if d.y > 0.55 { 0.82 } else { 1.0 };
                let disp = (0.74 + n * 0.40) * flat_top;
                let ao = 0.58 + 0.38 * (d.y * 0.5 + 0.5);
                (disp, [ao * 0.92, ao * 0.88, ao * 1.08, 0.10])
            },
        );
    }

    // 18 hexagonal stratified hanging basalt columns framing upper/mid cliffs
    for i in 0..18usize {
        let phi = (i as f32 / 18.0) * TAU + rng.range(-0.10, 0.10);
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * rng.range(0.76, 0.94);
        let x = ISLAND_CX + cp * rim;
        let z = ISLAND_CZ + sp * rim;
        let y_start = rng.range(-2.2, -5.8);
        let y_end = y_start - rng.range(6.0, 13.5);
        let rad = rng.range(0.9, 1.9);
        add_jagged_spire(
            stone,
            Vec3::new(x, y_start, z),
            Vec3::new(x + cp * 0.45, y_end, z + sp * 0.45),
            rad,
            rad * rng.range(0.10, 0.32),
            6,
            3,
            Vec3::new(rng.range(-0.4, 0.4), 0.0, rng.range(-0.4, 0.4)),
            seed.wrapping_add(440 + i as u32 * 23),
            [0.68, 0.62, 0.84, 0.10],
            [0.36, 0.30, 0.56, 0.22],
        );
    }
}

fn build_stalactite_spires(stone: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(577));

    // Colossal central root spire plunging to y ≈ -31.2 right beneath the Void Blade
    add_jagged_spire(
        stone,
        Vec3::new(ISLAND_CX, -14.5, ISLAND_CZ + 0.3),
        Vec3::new(ISLAND_CX + 0.6, -31.2, ISLAND_CZ - 0.4),
        4.35,
        0.22,
        9,
        6,
        Vec3::new(-0.9, 0.0, 0.7),
        seed.wrapping_add(601),
        [0.54, 0.46, 0.74, 0.18],
        [0.30, 0.22, 0.48, 0.32],
    );
    // Secondary shoulder spurs fusing into the colossal root
    for i in 0..4usize {
        let a = i as f32 * (TAU / 4.0) + 0.4;
        let ox = a.cos() * 2.6;
        let oz = a.sin() * 2.2;
        add_jagged_spire(
            stone,
            Vec3::new(ISLAND_CX + ox, -13.0, ISLAND_CZ + oz),
            Vec3::new(ISLAND_CX + ox * 0.75, -26.5 - rng.range(0.0, 3.2), ISLAND_CZ + oz * 0.75),
            rng.range(1.6, 2.5),
            0.14,
            7,
            5,
            Vec3::new(ox * 0.22, 0.0, oz * 0.22),
            seed.wrapping_add(615 + i as u32 * 19),
            [0.52, 0.46, 0.72, 0.16],
            [0.28, 0.22, 0.46, 0.28],
        );
    }

    // 7 major hanging stalactite spires plunging to y ≈ -23..-29
    let major_angles: [f32; 7] = [0.18, 1.05, 1.88, 2.72, 3.56, 4.48, 5.42];
    for (i, &phi) in major_angles.iter().enumerate() {
        let (sp, cp) = phi.sin_cos();
        let rad_dist = rng.range(4.8, 9.2);
        let sx = ISLAND_CX + cp * rad_dist;
        let sz = ISLAND_CZ + sp * rad_dist * 0.78;
        let end_y = rng.range(-23.0, -29.2);
        let cant = Vec3::new(cp * rng.range(-0.6, 1.1), 0.0, sp * rng.range(-0.6, 0.9));
        add_jagged_spire(
            stone,
            Vec3::new(sx, rng.range(-9.5, -12.8), sz),
            Vec3::new(sx + cp * rng.range(-0.8, 0.9), end_y, sz + sp * rng.range(-0.6, 0.7)),
            rng.range(1.65, 2.65),
            rng.range(0.10, 0.24),
            7,
            5,
            cant,
            seed.wrapping_add(660 + i as u32 * 29),
            [0.58, 0.52, 0.78, 0.14],
            [0.32, 0.24, 0.50, 0.28],
        );
    }

    // 18 secondary varied stalactite fangs around mid-belly and outer underside
    for i in 0..18usize {
        let phi = (i as f32 / 18.0) * TAU + rng.range(-0.14, 0.14);
        let (sp, cp) = phi.sin_cos();
        let rad_dist = rng.range(6.8, 13.8);
        let sx = ISLAND_CX + cp * rad_dist;
        let sz = ISLAND_CZ + sp * rad_dist * 0.78;
        let start_y = lerp(-8.5, -11.8, (1.0 - (rad_dist - 6.8) / 7.0).clamp(0.0, 1.0));
        let end_y = start_y - rng.range(5.8, 12.2);
        add_jagged_spire(
            stone,
            Vec3::new(sx, start_y, sz),
            Vec3::new(sx + cp * rng.range(-0.7, 0.8), end_y, sz + sp * rng.range(-0.7, 0.8)),
            rng.range(0.82, 1.65),
            rng.range(0.08, 0.20),
            6,
            4,
            Vec3::new(rng.range(-0.5, 0.5), 0.0, rng.range(-0.5, 0.5)),
            seed.wrapping_add(730 + i as u32 * 13),
            [0.62, 0.55, 0.80, 0.12],
            [0.34, 0.27, 0.54, 0.24],
        );
    }
}

fn build_floating_rubble(stone: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(907));

    // 34 angular floating rubble chunks — heavier near broken lower spires, lighter drifting flanks
    for i in 0..34usize {
        let lower_cluster = i < 18;
        let phi = (i as f32 * 2.39996) + rng.range(-0.18, 0.18); // golden angle spread
        let (sp, cp) = phi.sin_cos();

        let (dist_x, dist_z, y, size) = if lower_cluster {
            // Denser angular shattered chunks swarming beneath & around lower spires
            let r = rng.range(5.2, 15.8);
            (r, r * 0.82, rng.range(-29.5, -13.5), rng.range(0.85, 2.25))
        } else {
            // Flanking floating rocks framing upper/mid cliff silhouette
            let r = rng.range(16.5, 24.5);
            let mut y_pos = rng.range(-13.5, 3.8);
            // Keep hero front sightline straight into the cracked altar completely open
            let px = ISLAND_CX + cp * r;
            let pz = ISLAND_CZ + sp * r * 0.82;
            if pz > 9.5 && px > 2.5 && px < 16.5 && y_pos > -4.0 {
                y_pos = rng.range(-14.5, -6.8);
            }
            (r, r * 0.82, y_pos, rng.range(0.42, 1.38))
        };

        let mut pos = Vec3::new(ISLAND_CX + cp * dist_x, y, ISLAND_CZ + sp * dist_z);
        // Push away slightly from Castle Island parallel chain corridor
        if pos.x < -3.0 && pos.z > -10.5 && pos.z < -0.5 && pos.y > -7.5 && pos.y < -0.5 {
            pos.y -= 5.5;
        }

        let scale = Vec3::new(
            size * rng.range(0.75, 1.35),
            size * rng.range(0.55, 1.45),
            size * rng.range(0.70, 1.25),
        );
        let rot = Mat3::from_euler_yxz(rng.range(0.0, TAU), rng.range(-0.8, 0.8), rng.range(-0.8, 0.8));
        let s = seed.wrapping_add(1000 + i as u32 * 37);
        let lat = if size > 1.2 { 5 } else { 4 };
        let lon = if size > 1.2 { 8 } else { 6 };

        // Displace in rotated frame via manual vertex transform
        let start_v = stone.vertices.len();
        stone.add_displaced_sphere(Vec3::ZERO, scale, lat, lon, true, |d| {
            let n = ridged3(d * 2.1, 2, s);
            let facet = 0.65 + n * 0.56;
            let shade = if lower_cluster { 0.44 + 0.30 * (d.y * 0.5 + 0.5) } else { 0.58 + 0.34 * (d.y * 0.5 + 0.5) };
            (facet, [shade * 0.90, shade * 0.84, shade * 1.15, 0.16])
        });
        for v in &mut stone.vertices[start_v..] {
            v.pos = pos + rot.mul_vec(v.pos);
            v.normal = rot.mul_vec(v.normal).normalize();
        }
    }
}

fn build_void_crystals(crystal: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(1213));
    let col_base = [0.42, 0.20, 0.72, 0.45];
    let col_tip = [1.0, 0.72, 1.0, 1.0];

    let spawn_cluster = |mesh: &mut MeshData, rng: &mut Rng, origin: Vec3, up: Vec3, count: usize, scale: f32| {
        let u = up.normalize();
        let hint = if u.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
        let t1 = hint.cross(u).normalize();
        let t2 = u.cross(t1);
        for k in 0..count {
            let a = (k as f32 / count as f32) * TAU + rng.range(-0.35, 0.35);
            let splay = if k == 0 { rng.range(0.05, 0.22) } else { rng.range(0.28, 0.78) };
            let dir = (u + (t1 * a.cos() + t2 * a.sin()) * splay).normalize();
            let len = scale * if k == 0 { rng.range(2.4, 3.8) } else { rng.range(1.1, 2.5) };
            let rad = scale * if k == 0 { rng.range(0.32, 0.52) } else { rng.range(0.16, 0.34) };
            let offset = (t1 * a.cos() + t2 * a.sin()) * rng.range(0.0, 0.45 * scale);
            let sides = if k % 2 == 0 { 6 } else { 5 };
            mesh.add_crystal_shard(origin + offset - dir * 0.25, dir, len, rad, sides, col_base, col_tip);
        }
    };

    // 10 dramatic clusters around plateau rims & flanking the altar monoliths
    for i in 0..10usize {
        let phi = (i as f32 / 10.0) * TAU + rng.range(-0.12, 0.12);
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * rng.range(0.66, 0.92);
        let x = ISLAND_CX + cp * rim;
        let z = ISLAND_CZ + sp * rim;
        let y = island_top_y(x, z, phi, 0.80, seed) - 0.15;
        let tilt = Vec3::new(cp * 0.32, 1.0, sp * 0.32);
        let sc = rng.range(0.75, 1.25);
        spawn_cluster(crystal, &mut rng, Vec3::new(x, y, z), tilt, 4 + (i % 2), sc);
    }

    // 8 clusters bursting sideways out of stratified cliff crevices
    for i in 0..8usize {
        let phi = (i as f32 / 8.0) * TAU + 0.35 + rng.range(-0.15, 0.15);
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * rng.range(0.84, 0.95);
        let x = ISLAND_CX + cp * rim;
        let z = ISLAND_CZ + sp * rim;
        let y = rng.range(-8.8, -3.2);
        let out_dir = Vec3::new(cp, rng.range(0.15, 0.55), sp);
        let sc = rng.range(0.85, 1.35);
        spawn_cluster(crystal, &mut rng, Vec3::new(x, y, z), out_dir, 4, sc);
    }

    // 6 luminous underside crystal clusters catching light among hanging stalactites
    for i in 0..6usize {
        let phi = (i as f32 / 6.0) * TAU + 0.2;
        let (sp, cp) = phi.sin_cos();
        let r = rng.range(3.2, 8.2);
        let x = ISLAND_CX + cp * r;
        let z = ISLAND_CZ + sp * r * 0.8;
        let y = rng.range(-15.5, -10.8);
        let dir = Vec3::new(cp * 0.45, -1.0, sp * 0.45);
        let sc = rng.range(0.82, 1.28);
        spawn_cluster(crystal, &mut rng, Vec3::new(x, y, z), dir, 4, sc);
    }
}

// ---------------------------------------------------------------------------
// 2. Cracked 3-Tier Stone Altar, Monolith Runestones & 3D Energy Cracks
// ---------------------------------------------------------------------------

fn build_altar(altar: &mut MeshData, crack: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(1499));
    let ac = ALTAR_CENTER;
    let segs = 16usize;

    // 3 stepped octagonal/16-gon dais tiers cleanly UV-mapped to altar_emission.png
    // Tier 1 extends down to y=-1.65 so it embeds rock-solid into the island plateau cradle.
    let tiers: [(f32, f32, f32, f32); 3] = [
        (7.45, 7.20, -1.65, -0.80),
        (5.35, 5.15, -0.80, -0.40),
        (3.48, 3.32, -0.40, -0.08),
    ];

    for (ti, &(r_bot, r_top, y0, y1)) in tiers.iter().enumerate() {
        let center_bot = Vec3::new(ac.x, y0, ac.z);
        let center_top = Vec3::new(ac.x, y1, ac.z);
        let mut ring_bot = Vec::with_capacity(segs);
        let mut ring_top = Vec::with_capacity(segs);
        let mut ring_inner = Vec::with_capacity(segs);

        for i in 0..segs {
            let phi = (i as f32 / segs as f32) * TAU + (ti as f32) * (PI / segs as f32);
            let (sp, cp) = phi.sin_cos();
            // Slight octagonal silhouette emphasis + battle damage jitter
            let oct = 1.0 + 0.045 * ((phi * 8.0).cos());
            let chip = (fbm2(Vec2::new(cp * 3.0 + ti as f32, sp * 3.0), 2, seed + 1511) - 0.5) * 0.24;
            let rb = r_bot * oct + chip;
            let rt = r_top * oct + chip * 0.9;
            let y_jitter = if ti == 2 {
                // Upheaval tilt near the blade impact hole!
                0.08 * (phi * 3.0).sin()
            } else {
                rng.range(-0.05, 0.05)
            };
            ring_bot.push(Vec3::new(ac.x + cp * rb, y0, ac.z + sp * rb));
            ring_top.push(Vec3::new(ac.x + cp * rt, y1 + y_jitter, ac.z + sp * rt));
            // Inner radius (impact crater hole on Tier 3!)
            let r_in = if ti == 2 { 1.45 } else { tiers[ti + 1].0 * 0.95 };
            ring_inner.push(Vec3::new(ac.x + cp * r_in, y1 + y_jitter * 0.6, ac.z + sp * r_in));
        }

        let side_col = [0.76 - ti as f32 * 0.04, 0.72, 0.92, 0.14 + ti as f32 * 0.06];
        let top_col = [0.92, 0.88, 1.0, 0.22 + ti as f32 * 0.14];
        for i in 0..segs {
            let j = (i + 1) % segs;
            let b0 = ring_bot[i];
            let b1 = ring_bot[j];
            let t0 = ring_top[i];
            let t1 = ring_top[j];
            let n0 = ring_inner[i];
            let n1 = ring_inner[j];
            // Outer riser face
            add_outward_quad(
                altar,
                b0,
                b1,
                t1,
                t0,
                altar_uv(b0.x, b0.z),
                altar_uv(b1.x, b1.z),
                altar_uv(t1.x, t1.z),
                altar_uv(t0.x, t0.z),
                side_col,
                side_col,
                top_col,
                top_col,
                (center_bot + center_top) * 0.5,
            );
            // Horizontal carved top surface cleanly mapped to altar_emission.png!
            add_flat_quad_uv(
                altar,
                n0,
                n1,
                t1,
                t0,
                altar_uv(n0.x, n0.z),
                altar_uv(n1.x, n1.z),
                altar_uv(t1.x, t1.z),
                altar_uv(t0.x, t0.z),
                top_col,
                top_col,
                top_col,
                top_col,
            );
        }

        // Subtle glowing ring seam tucked into each riser base
        let seam_col = [0.96, 0.55, 1.0, 1.0];
        for i in 0..segs {
            if i % 3 == 1 && ti == 0 {
                continue; // natural break gap
            }
            let j = (i + 1) % segs;
            let p0 = ring_bot[i] + (ring_bot[i] - center_bot).normalize() * 0.03 + Vec3::new(0.0, 0.02, 0.0);
            let p1 = ring_bot[j] + (ring_bot[j] - center_bot).normalize() * 0.03 + Vec3::new(0.0, 0.02, 0.0);
            let p2 = p1 + Vec3::new(0.0, 0.09, 0.0);
            let p3 = p0 + Vec3::new(0.0, 0.09, 0.0);
            add_outward_quad(
                crack,
                p0,
                p1,
                p2,
                p3,
                altar_uv(p0.x, p0.z),
                altar_uv(p1.x, p1.z),
                altar_uv(p2.x, p2.z),
                altar_uv(p3.x, p3.z),
                seam_col,
                seam_col,
                seam_col,
                seam_col,
                center_bot,
            );
        }
    }

    // Upheaved fractured stone slabs blasted slightly upward around the blade crater
    for i in 0..10usize {
        let phi = (i as f32 / 10.0) * TAU + rng.range(-0.18, 0.18);
        let (sp, cp) = phi.sin_cos();
        let rad_dir = Vec3::new(cp, 0.0, sp);
        let base_c = Vec3::new(ac.x + cp * rng.range(1.65, 2.35), -0.05, ac.z + sp * rng.range(1.65, 2.35));
        let tilt = rng.range(0.18, 0.42);
        // Build tilted slab with beveled bar angled upward away from the impact center
        let p_in = base_c - rad_dir * 0.65 + Vec3::new(0.0, tilt * 0.72, 0.0);
        let p_out = base_c + rad_dir * 0.78 - Vec3::new(0.0, 0.12, 0.0);
        add_beveled_bar(
            altar,
            p_in,
            p_out,
            rng.range(0.42, 0.68),
            rng.range(0.14, 0.24),
            rng.range(0.55, 0.85),
            0.16,
            Vec3::Y,
            [0.85, 0.78, 1.0, 0.35],
            [0.68, 0.62, 0.86, 0.12],
        );
    }

    // Glowing molten violet impact collar pool right inside the crater around the blade entry
    let pool_segs = 16usize;
    let pool_col_in = [1.0, 0.76, 1.0, 1.0];
    let pool_col_out = [0.85, 0.28, 1.0, 0.90];
    for i in 0..pool_segs {
        let a0 = (i as f32 / pool_segs as f32) * TAU;
        let a1 = ((i + 1) as f32 / pool_segs as f32) * TAU;
        let r_in = 0.55;
        let r_out = 1.95 + 0.35 * (a0 * 5.0).sin();
        let r_out2 = 1.95 + 0.35 * (a1 * 5.0).sin();
        let p0 = Vec3::new(ac.x + a0.cos() * r_in, -0.10, ac.z + a0.sin() * r_in);
        let p1 = Vec3::new(ac.x + a1.cos() * r_in, -0.10, ac.z + a1.sin() * r_in);
        let p2 = Vec3::new(ac.x + a1.cos() * r_out2, -0.06, ac.z + a1.sin() * r_out2);
        let p3 = Vec3::new(ac.x + a0.cos() * r_out, -0.06, ac.z + a0.sin() * r_out);
        // CCW outward upward (+Y): p0(in,a0) -> p1(in,a1) -> p2(out,a1) -> p3(out,a0)
        add_flat_quad_uv(
            crack,
            p0,
            p1,
            p2,
            p3,
            altar_uv(p0.x, p0.z),
            altar_uv(p1.x, p1.z),
            altar_uv(p2.x, p2.z),
            altar_uv(p3.x, p3.z),
            pool_col_in,
            pool_col_in,
            pool_col_out,
            pool_col_out,
        );
    }

    // 10 jagged branching 3D energy crack ribbons radiating from crater across all 3 tiers!
    for i in 0..10usize {
        let base_phi = (i as f32 / 10.0) * TAU + rng.range(-0.18, 0.18);
        let mut phi = base_phi;
        let mut r = 1.05_f32;
        let steps = 11usize;
        let mut prev_pos = Vec3::new(ac.x + phi.cos() * r, -0.02, ac.z + phi.sin() * r);
        let mut prev_w = 0.24_f32;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            r = lerp(1.05, ALTAR_BASE_RADIUS + 0.75, t);
            phi += rng.range(-0.13, 0.13);
            let y = if r < 3.45 {
                -0.02
            } else if r < 5.30 {
                -0.34
            } else if r < 7.35 {
                -0.74
            } else {
                -0.88
            };
            let pos = Vec3::new(ac.x + phi.cos() * r, y, ac.z + phi.sin() * r);
            let side = Vec3::new(-phi.sin(), 0.0, phi.cos());
            let w = lerp(0.24, 0.045, t);
            let col_a = [1.0, lerp(0.75, 0.36, t), 1.0, 1.0];
            let col_b = [0.92, lerp(0.65, 0.28, t), 1.0, 0.95];
            // Vertical drop riser connecting tier steps cleanly
            if (prev_pos.y - pos.y).abs() > 0.12 {
                let drop_p = Vec3::new(lerp(prev_pos.x, pos.x, 0.35), pos.y, lerp(prev_pos.z, pos.z, 0.35));
                add_flat_quad_uv(
                    crack,
                    prev_pos - side * prev_w,
                    prev_pos + side * prev_w,
                    drop_p + side * w,
                    drop_p - side * w,
                    altar_uv(prev_pos.x, prev_pos.z),
                    altar_uv(prev_pos.x, prev_pos.z),
                    altar_uv(drop_p.x, drop_p.z),
                    altar_uv(drop_p.x, drop_p.z),
                    col_a,
                    col_a,
                    col_b,
                    col_b,
                );
                prev_pos = drop_p;
            }
            // Horizontal glowing ribbon wedge
            add_flat_quad_uv(
                crack,
                prev_pos - side * prev_w,
                prev_pos + side * prev_w,
                pos + side * w,
                pos - side * w,
                altar_uv(prev_pos.x, prev_pos.z),
                altar_uv(prev_pos.x, prev_pos.z),
                altar_uv(pos.x, pos.z),
                altar_uv(pos.x, pos.z),
                col_a,
                col_a,
                col_b,
                col_b,
            );
            // Raised central glowing shard ridge (both sides so visible from all 360° angles)
            let ridge_h = lerp(0.20, 0.04, t);
            let r_prev = prev_pos + Vec3::new(0.0, ridge_h, 0.0);
            let r_pos = pos + Vec3::new(0.0, ridge_h * 0.75, 0.0);
            let eps = side * 0.025;
            add_flat_quad_uv(
                crack,
                prev_pos + eps,
                pos + eps,
                r_pos + eps,
                r_prev + eps,
                altar_uv(prev_pos.x, prev_pos.z),
                altar_uv(pos.x, pos.z),
                altar_uv(r_pos.x, r_pos.z),
                altar_uv(r_prev.x, r_prev.z),
                col_a,
                col_b,
                col_b,
                col_a,
            );
            add_flat_quad_uv(
                crack,
                pos - eps,
                prev_pos - eps,
                r_prev - eps,
                r_pos - eps,
                altar_uv(pos.x, pos.z),
                altar_uv(prev_pos.x, prev_pos.z),
                altar_uv(r_prev.x, r_prev.z),
                altar_uv(r_pos.x, r_pos.z),
                col_b,
                col_a,
                col_a,
                col_b,
            );
            prev_pos = pos;
            prev_w = w;
        }
    }

    // 8 broken outer monolith pillars / runestones encircling the altar perimeter
    // Front (+Z = PI/2) intentionally left open with low shattered stumps for hero view!
    let monolith_angles_heights: [(f32, f32, f32); 8] = [
        (0.18, 4.9, 0.14),
        (0.82, 2.3, 0.22), // front-right low broken stump
        (2.30, 2.1, -0.18), // front-left low broken stump
        (2.96, 5.4, -0.12),
        (3.62, 4.1, 0.16),
        (4.24, 5.8, -0.09), // tall rear-left sentinel
        (5.05, 6.2, 0.11),  // tall rear-right sentinel
        (5.72, 3.8, -0.15),
    ];

    for (i, &(phi, height, tilt_out)) in monolith_angles_heights.iter().enumerate() {
        let (sp, cp) = phi.sin_cos();
        let dist = 7.65 + (i % 2) as f32 * 0.55;
        let base = Vec3::new(ac.x + cp * dist, -1.25, ac.z + sp * dist);
        let up = Vec3::new(cp * tilt_out, 1.0, sp * tilt_out).normalize();
        let top = base + up * height;
        let w = 0.72 + (i % 3) as f32 * 0.14;
        let t = 0.44 + (i % 2) as f32 * 0.10;
        let tangent = Vec3::new(-sp, 0.0, cp);
        add_beveled_bar(
            altar,
            base,
            top,
            w,
            t,
            w * 0.72,
            t * 0.76,
            tangent,
            [0.64, 0.58, 0.80, 0.14],
            [0.86, 0.82, 1.0, 0.26],
        );
        // Slanted broken cap tooth on top
        let tooth_dir = (up + tangent * if i % 2 == 0 { 0.28 } else { -0.25 }).normalize();
        add_beveled_bar(
            altar,
            top - up * 0.35,
            top + tooth_dir * 0.95,
            w * 0.62,
            t * 0.58,
            0.14,
            0.16,
            tangent,
            [0.80, 0.76, 0.96, 0.22],
            [0.92, 0.86, 1.0, 0.32],
        );
        // Glowing carved vertical rune strip on the inner face pointing at the Void Blade
        let inward = Vec3::new(-cp, 0.0, -sp);
        let rune_base = base + up * 0.85 + inward * (t + 0.05);
        let rune_top = base + up * (height * 0.78) + inward * (t * 0.80 + 0.06);
        add_beveled_bar(
            crack,
            rune_base,
            rune_top,
            0.09,
            0.04,
            0.07,
            0.04,
            tangent,
            [0.88, 0.36, 1.0, 1.0],
            [1.0, 0.72, 1.0, 1.0],
        );
    }
}

fn build_moss_and_roots(moss: &mut MeshData, wood: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(1733));

    // 6 gnarled void-dead roots gripping rocky plateau edges
    for i in 0..6usize {
        let phi = (i as f32 / 6.0) * TAU + 0.55;
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * 0.88;
        let mut p = Vec3::new(ISLAND_CX + cp * rim, island_top_y(ISLAND_CX + cp * rim, ISLAND_CZ + sp * rim, phi, 0.88, seed), ISLAND_CZ + sp * rim);
        let mut r = 0.24_f32;
        for _s in 0..5usize {
            let next = p
                + Vec3::new(
                    cp * rng.range(0.7, 1.3) + rng.range(-0.4, 0.4),
                    rng.range(-1.35, -0.55),
                    sp * rng.range(0.7, 1.3) + rng.range(-0.4, 0.4),
                );
            let nr = r * 0.68;
            add_beveled_bar(
                wood,
                p,
                next,
                r * 0.9,
                r * 0.75,
                nr * 0.9,
                nr * 0.75,
                Vec3::Y,
                [0.88, 0.82, 0.92, 0.0],
                [0.52, 0.46, 0.62, 0.0],
            );
            p = next;
            r = nr;
        }
    }

    // 18 subtle dark moss drapes tucked along shadowed cliff shelf lips
    for i in 0..18usize {
        let phi = (i as f32 / 18.0) * TAU + rng.range(-0.1, 0.1);
        let (sp, cp) = phi.sin_cos();
        let rim = island_rim_radius(phi, seed) * rng.range(0.92, 1.01);
        let x = ISLAND_CX + cp * rim;
        let z = ISLAND_CZ + sp * rim;
        let y0 = island_top_y(x, z, phi, 0.95, seed) - 0.15;
        let tangent = Vec3::new(-sp, 0.0, cp);
        let out = Vec3::new(cp, 0.0, sp);
        let len = rng.range(1.6, 3.8);
        let w = rng.range(0.32, 0.65);
        let pts = [
            (Vec3::new(x, y0, z) + out * 0.22, tangent, w, [0.75, 0.92, 0.95, 0.0]),
            (Vec3::new(x, y0 - len * 0.45, z) + out * 0.36, tangent, w * 0.72, [0.55, 0.72, 0.78, 0.0]),
            (Vec3::new(x, y0 - len, z) + out * 0.25, tangent, w * 0.15, [0.32, 0.44, 0.54, 0.0]),
        ];
        moss.add_ribbon(&pts);
    }
}

// ---------------------------------------------------------------------------
// 3. Colossal Void Blade, Fractured Winged Crossguard, Hilt & Crowned Pommel
// ---------------------------------------------------------------------------

#[inline]
fn blade_half_width(y: f32) -> f32 {
    let t = clamp((y - BLADE_BASE_Y) / (CROSSGUARD_Y - BLADE_BASE_Y), 0.0, 1.0);
    // Tapers gracefully from ~5.0 wide at crossguard (half=2.50) down to ~3.4 near altar (half=1.70)
    let base = lerp(1.65, 2.48, t.powf(1.12));
    // Subtle regal ricasso flare right below the crossguard
    let ricasso = smoothstep(0.84, 1.0, t) * 0.32;
    base + ricasso
}

#[inline]
fn blade_half_thick(y: f32) -> f32 {
    let t = clamp((y - BLADE_BASE_Y) / (CROSSGUARD_Y - BLADE_BASE_Y), 0.0, 1.0);
    // Thickness ~1.30 at crossguard tapering smoothly to ~0.94 near altar
    lerp(0.47, 0.66, t.powf(1.05))
}

fn build_void_blade(glass: &mut MeshData, metal: &mut MeshData, rune: &mut MeshData, crystal: &mut MeshData) {
    let cx = ALTAR_CENTER.x;
    let cz = ALTAR_CENTER.z;

    // -- Blade body: razor-crisp diamond/hexagonal cross-section with recessed central fuller --
    let slices = 22usize;
    let mut ring_pts: Vec<([Vec3; 14], f32, f32)> = Vec::with_capacity(slices + 1);
    // Subtle authentic edge battle-chips (small localized indentations)
    let chips: [(f32, f32, f32); 3] = [
        (5.6, -1.0, 0.16),
        (11.8, 1.0, 0.14),
        (16.4, -1.0, 0.11),
    ];

    for si in 0..=slices {
        let v = si as f32 / slices as f32;
        let y = lerp(BLADE_BASE_Y, CROSSGUARD_Y, v);
        let mut wl = blade_half_width(y);
        let mut wr = wl;
        for &(cy, side, depth) in &chips {
            let d = (y - cy).abs();
            if d < 0.65 {
                let k = (1.0 - d / 0.65).powi(2) * depth;
                if side < 0.0 {
                    wl -= k;
                } else {
                    wr -= k;
                }
            }
        }
        let w_avg = (wl + wr) * 0.5;
        let th = blade_half_thick(y);
        let b = w_avg * 0.56;
        let fr = w_avg * 0.25;
        let fv = w_avg * 0.135;
        let tf = th * 0.38; // deep dramatic central fuller groove!
        // 14 points CCW around +Y starting at left razor edge (-X, 0)
        // Going +Z front face rightwards to +X, then -Z back face leftwards!
        let pts = [
            Vec3::new(cx - wl, y, cz),                // 0 left razor edge
            Vec3::new(cx - b, y, cz + th * 0.88),     // 1 front left bevel ridge
            Vec3::new(cx - fr, y, cz + th),           // 2 front left fuller rim
            Vec3::new(cx - fv, y, cz + tf),           // 3 front left fuller valley
            Vec3::new(cx + fv, y, cz + tf),           // 4 front right fuller valley
            Vec3::new(cx + fr, y, cz + th),           // 5 front right fuller rim
            Vec3::new(cx + b, y, cz + th * 0.88),     // 6 front right bevel ridge
            Vec3::new(cx + wr, y, cz),                // 7 right razor edge
            Vec3::new(cx + b, y, cz - th * 0.88),     // 8 back right bevel ridge
            Vec3::new(cx + fr, y, cz - th),           // 9 back right fuller rim
            Vec3::new(cx + fv, y, cz - tf),           // 10 back right fuller valley
            Vec3::new(cx - fv, y, cz - tf),           // 11 back left fuller valley
            Vec3::new(cx - fr, y, cz - th),           // 12 back left fuller rim
            Vec3::new(cx - b, y, cz - th * 0.88),     // 13 back left bevel ridge
        ];
        ring_pts.push((pts, w_avg, v));
    }

    // Color mask: razor edges & fuller rims catch icy moonlight + subtle violet sheen
    let vert_col = |pi: usize, v: f32| -> [f32; 4] {
        let is_edge = pi == 0 || pi == 7;
        let is_fuller = pi == 3 || pi == 4 || pi == 10 || pi == 11;
        let is_shoulder = pi == 2 || pi == 5 || pi == 9 || pi == 12;
        if is_edge {
            [0.82, 0.78, 1.0, 0.45 + 0.25 * v]
        } else if is_fuller {
            [0.72, 0.44, 1.0, 0.90]
        } else if is_shoulder {
            [0.58, 0.54, 0.82, 0.36]
        } else {
            [0.42, 0.40, 0.64, 0.18]
        }
    };

    for si in 0..slices {
        let (pa, wa, v0) = ring_pts[si];
        let (pb, wb, v1) = ring_pts[si + 1];
        for i in 0..14 {
            let j = (i + 1) % 14;
            let uv0 = Vec2::new(clamp(0.5 + (pa[i].x - cx) / (2.0 * wa), 0.0, 1.0), v0);
            let uv1 = Vec2::new(clamp(0.5 + (pa[j].x - cx) / (2.0 * wa), 0.0, 1.0), v0);
            let uv2 = Vec2::new(clamp(0.5 + (pb[j].x - cx) / (2.0 * wb), 0.0, 1.0), v1);
            let uv3 = Vec2::new(clamp(0.5 + (pb[i].x - cx) / (2.0 * wb), 0.0, 1.0), v1);
            // Analytical orientation: front (+Z) goes left->right, back (-Z) goes right->left;
            // outward normal check handles the concave recessed fuller cleanly too!
            let is_front = i <= 6;
            let sign_z = if is_front { 1.0 } else { -1.0 };
            let quad_n = (pa[j] - pa[i]).cross(pb[j] - pa[i]);
            let want_out = if i == 2 || i == 9 {
                // Inner fuller wall leans inward toward centerline + front/back Z
                Vec3::new((cx - pa[i].x).signum() * 0.65, 0.0, sign_z * 0.5)
            } else if i == 4 || i == 11 {
                Vec3::new((cx - pa[j].x).signum() * 0.65, 0.0, sign_z * 0.5)
            } else {
                ((pa[i] + pa[j]) * 0.5 - Vec3::new(cx, pa[i].y, cz)).normalize()
            };
            if quad_n.dot(want_out) >= 0.0 {
                add_flat_quad_uv(
                    glass,
                    pa[i],
                    pa[j],
                    pb[j],
                    pb[i],
                    uv0,
                    uv1,
                    uv2,
                    uv3,
                    vert_col(i, v0),
                    vert_col(j, v0),
                    vert_col(j, v1),
                    vert_col(i, v1),
                );
            } else {
                add_flat_quad_uv(
                    glass,
                    pa[i],
                    pb[i],
                    pb[j],
                    pa[j],
                    uv0,
                    uv3,
                    uv2,
                    uv1,
                    vert_col(i, v0),
                    vert_col(i, v1),
                    vert_col(j, v1),
                    vert_col(j, v0),
                );
            }
        }
    }

    // Metallic ricasso armor chevron collars gripping the top of the blade right under the crossguard
    for &side in &[-1.0_f32, 1.0_f32] {
        let th_top = blade_half_thick(CROSSGUARD_Y) + 0.10;
        let z_s = side * th_top;
        // Central downward pointing steel collar chevron
        add_beveled_bar(
            metal,
            Vec3::new(cx - 1.35, 22.75, cz + z_s),
            Vec3::new(cx, 19.65, cz + side * (blade_half_thick(19.65) + 0.16)),
            0.22,
            0.14,
            0.10,
            0.12,
            Vec3::Z * side,
            [0.88, 0.85, 1.0, 0.30],
            [0.70, 0.66, 0.90, 0.25],
        );
        add_beveled_bar(
            metal,
            Vec3::new(cx + 1.35, 22.75, cz + z_s),
            Vec3::new(cx, 19.65, cz + side * (blade_half_thick(19.65) + 0.16)),
            0.22,
            0.14,
            0.10,
            0.12,
            Vec3::Z * side,
            [0.88, 0.85, 1.0, 0.30],
            [0.70, 0.66, 0.90, 0.25],
        );
        // Side ricasso guard flanges hugging blade edges
        for &xs in &[-1.0_f32, 1.0_f32] {
            add_beveled_bar(
                metal,
                Vec3::new(cx + xs * 2.55, 22.8, cz + side * 0.26),
                Vec3::new(cx + xs * 2.22, 20.5, cz + side * 0.12),
                0.24,
                0.18,
                0.12,
                0.08,
                Vec3::X * xs,
                [0.82, 0.78, 0.96, 0.28],
                [0.58, 0.56, 0.78, 0.18],
            );
        }
    }

    // -- Raised Etched 3D Rune Strips & Elder-Void Glyphs in BOTH Front & Back Fullers --
    for &side in &[-1.0_f32, 1.0_f32] {
        let strip_segs = 18usize;
        for si in 0..strip_segs {
            let v0 = si as f32 / strip_segs as f32;
            let v1 = (si + 1) as f32 / strip_segs as f32;
            let y0 = lerp(0.15, 20.9, v0);
            let y1 = lerp(0.15, 20.9, v1);
            let w0 = lerp(0.18, 0.26, v0);
            let w1 = lerp(0.18, 0.26, v1);
            let z0 = cz + side * (blade_half_thick(y0) * 0.42 + 0.05);
            let z1 = cz + side * (blade_half_thick(y1) * 0.42 + 0.05);
            let p0 = Vec3::new(cx - w0, y0, z0);
            let p1 = Vec3::new(cx + w0, y0, z0);
            let p2 = Vec3::new(cx + w1, y1, z1);
            let p3 = Vec3::new(cx - w1, y1, z1);
            let col0 = [0.95, 0.55, 1.0, 1.0];
            let col1 = [1.0, 0.70, 1.0, 1.0];
            if side > 0.0 {
                add_flat_quad_uv(
                    rune,
                    p0,
                    p1,
                    p2,
                    p3,
                    Vec2::new(0.42, v0),
                    Vec2::new(0.58, v0),
                    Vec2::new(0.58, v1),
                    Vec2::new(0.42, v1),
                    col0,
                    col0,
                    col1,
                    col1,
                );
            } else {
                add_flat_quad_uv(
                    rune,
                    p1,
                    p0,
                    p3,
                    p2,
                    Vec2::new(0.42, v0),
                    Vec2::new(0.58, v0),
                    Vec2::new(0.58, v1),
                    Vec2::new(0.42, v1),
                    col0,
                    col0,
                    col1,
                    col1,
                );
            }
        }

        // 9 crisp sculpted 3D void-glyph stations running up the fuller
        let glow_a = [1.0, 0.74, 1.0, 1.0];
        let glow_b = [0.92, 0.36, 1.0, 1.0];
        for g in 0..9usize {
            let gy = lerp(1.5, 18.8, g as f32 / 8.0);
            let gz = cz + side * (blade_half_thick(gy) * 0.44 + 0.11);
            let gw = blade_half_width(gy) * 0.24;
            match g % 3 {
                0 => {
                    // Upward diamond sigil
                    add_beveled_bar(rune, Vec3::new(cx, gy - 0.65, gz), Vec3::new(cx - gw, gy, gz), 0.06, 0.04, 0.05, 0.04, Vec3::Z * side, glow_b, glow_a);
                    add_beveled_bar(rune, Vec3::new(cx, gy - 0.65, gz), Vec3::new(cx + gw, gy, gz), 0.06, 0.04, 0.05, 0.04, Vec3::Z * side, glow_b, glow_a);
                    add_beveled_bar(rune, Vec3::new(cx - gw, gy, gz), Vec3::new(cx, gy + 0.72, gz), 0.05, 0.04, 0.06, 0.04, Vec3::Z * side, glow_a, glow_b);
                    add_beveled_bar(rune, Vec3::new(cx + gw, gy, gz), Vec3::new(cx, gy + 0.72, gz), 0.05, 0.04, 0.06, 0.04, Vec3::Z * side, glow_a, glow_b);
                }
                1 => {
                    // Forked elder chevron rune
                    add_beveled_bar(rune, Vec3::new(cx - gw * 1.15, gy - 0.42, gz), Vec3::new(cx, gy + 0.45, gz), 0.06, 0.04, 0.07, 0.04, Vec3::Z * side, glow_b, glow_a);
                    add_beveled_bar(rune, Vec3::new(cx + gw * 1.15, gy - 0.42, gz), Vec3::new(cx, gy + 0.45, gz), 0.06, 0.04, 0.07, 0.04, Vec3::Z * side, glow_b, glow_a);
                    add_beveled_bar(rune, Vec3::new(cx - gw * 0.75, gy - 0.02, gz), Vec3::new(cx + gw * 0.75, gy - 0.02, gz), 0.045, 0.035, 0.045, 0.035, Vec3::Z * side, glow_a, glow_a);
                }
                _ => {
                    // Crossed void fang rune
                    add_beveled_bar(rune, Vec3::new(cx - gw, gy - 0.55, gz), Vec3::new(cx + gw, gy + 0.55, gz), 0.055, 0.04, 0.055, 0.04, Vec3::Z * side, glow_b, glow_a);
                    add_beveled_bar(rune, Vec3::new(cx + gw, gy - 0.55, gz), Vec3::new(cx - gw, gy + 0.55, gz), 0.055, 0.04, 0.055, 0.04, Vec3::Z * side, glow_b, glow_a);
                }
            }
        }

        // Subtle glowing hairline crack veins radiating across inner blade flats
        let vein_specs = [
            (2.8, 1.0, 1.05, 0.8),
            (7.4, -1.0, 1.25, 0.6),
            (13.2, 1.0, 1.38, -0.5),
            (18.0, -1.0, 1.50, 0.45),
        ];
        for &(vy, xs, xlen, dy) in &vein_specs {
            let wz = blade_half_thick(vy) * 0.90 + 0.05;
            let p0 = Vec3::new(cx + xs * 0.30, vy, cz + side * (blade_half_thick(vy) * 0.45 + 0.08));
            let p1 = Vec3::new(cx + xs * xlen * 0.55, vy + dy * 0.4, cz + side * wz);
            let p2 = Vec3::new(cx + xs * xlen, vy + dy, cz + side * (blade_half_thick(vy) * 0.72 + 0.04));
            add_beveled_bar(rune, p0, p1, 0.045, 0.03, 0.035, 0.025, Vec3::Z * side, glow_a, glow_b);
            add_beveled_bar(rune, p1, p2, 0.035, 0.025, 0.015, 0.018, Vec3::Z * side, glow_b, glow_b);
        }
    }

    // -- Fractured Winged Crossguard (swept broken jagged wings x ∈ [0, 19]) --
    // Central gothic diamond housing
    let hub_c = Vec3::new(cx, 23.0, cz);
    let hub_col = [0.78, 0.76, 0.94, 0.25];
    let hub_dark = [0.46, 0.44, 0.64, 0.16];
    let hub_pts = [
        hub_c + Vec3::new(-2.15, 0.0, 0.0),
        hub_c + Vec3::new(0.0, 2.05, 0.0),
        hub_c + Vec3::new(2.15, 0.0, 0.0),
        hub_c + Vec3::new(0.0, -2.25, 0.0),
    ];
    let apex_f = hub_c + Vec3::new(0.0, 0.0, 1.18);
    let apex_b = hub_c + Vec3::new(0.0, 0.0, -1.18);
    for i in 0..4 {
        let j = (i + 1) % 4;
        add_outward_tri(metal, hub_pts[i], hub_pts[j], apex_f, Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.5, 1.0), hub_dark, hub_dark, hub_col, hub_c);
        add_outward_tri(metal, hub_pts[j], hub_pts[i], apex_b, Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.5, 1.0), hub_dark, hub_dark, hub_col, hub_c);
    }
    // Raised armor cheek frames around diamond hub
    for &xs in &[-1.0_f32, 1.0_f32] {
        add_beveled_bar(metal, hub_c + Vec3::new(xs * 2.15, -0.35, 0.0), hub_c + Vec3::new(xs * 0.45, 1.65, 0.0), 0.36, 0.88, 0.32, 0.72, Vec3::Z, hub_col, hub_col);
        add_beveled_bar(metal, hub_c + Vec3::new(xs * 2.15, 0.25, 0.0), hub_c + Vec3::new(xs * 0.35, -1.75, 0.0), 0.34, 0.82, 0.28, 0.65, Vec3::Z, hub_dark, hub_dark);
    }
    // Glowing violet diamond rune core on BOTH front & back of the crossguard housing
    for &side in &[-1.0_f32, 1.0_f32] {
        let gc = hub_c + Vec3::new(0.0, 0.0, side * 1.15);
        crystal.add_crystal_shard(gc - Vec3::new(0.0, 0.0, side * 0.18), Vec3::new(0.0, 0.42, side * 0.9), 0.62, 0.42, 6, [0.52, 0.24, 0.88, 0.75], [1.0, 0.78, 1.0, 1.0]);
        add_beveled_bar(rune, hub_c + Vec3::new(-0.92, 0.0, side * 0.92), hub_c + Vec3::new(0.0, 1.05, side * 1.06), 0.08, 0.05, 0.08, 0.05, Vec3::Z * side, [0.95, 0.46, 1.0, 1.0], [1.0, 0.78, 1.0, 1.0]);
        add_beveled_bar(rune, hub_c + Vec3::new(0.92, 0.0, side * 0.92), hub_c + Vec3::new(0.0, 1.05, side * 1.06), 0.08, 0.05, 0.08, 0.05, Vec3::Z * side, [0.95, 0.46, 1.0, 1.0], [1.0, 0.78, 1.0, 1.0]);
        add_beveled_bar(rune, hub_c + Vec3::new(-0.92, 0.0, side * 0.92), hub_c + Vec3::new(0.0, -1.12, side * 1.06), 0.08, 0.05, 0.08, 0.05, Vec3::Z * side, [0.95, 0.46, 1.0, 1.0], [1.0, 0.78, 1.0, 1.0]);
        add_beveled_bar(rune, hub_c + Vec3::new(0.92, 0.0, side * 0.92), hub_c + Vec3::new(0.0, -1.12, side * 1.06), 0.08, 0.05, 0.08, 0.05, Vec3::Z * side, [0.95, 0.46, 1.0, 1.0], [1.0, 0.78, 1.0, 1.0]);
    }

    // LEFT WING (-X, intact soaring jagged wing sweeping outward to dx ≈ -9.4, y ≈ 27.6!)
    let left_feathers: &[(f32, f32, f32, f32, f32, f32, f32)] = &[
        // (start_dx, start_y, mid_dx, mid_y, tip_dx, tip_y, z_off)
        (-1.4, 23.3, -5.6, 24.4, -9.45, 27.6, 0.0),   // monumental primary wing spar
        (-1.6, 22.8, -5.2, 23.5, -8.55, 25.9, 0.24),  // second overlapping sweeping blade
        (-1.8, 22.5, -4.6, 22.9, -7.45, 24.4, -0.22), // third jagged vane
        (-1.5, 22.2, -3.9, 22.2, -6.15, 23.2, 0.16),  // fourth mid quill
        (-1.4, 22.0, -3.1, 21.6, -4.85, 22.0, -0.14), // lower fifth spur
        (-1.9, 23.7, -4.0, 25.2, -6.20, 27.1, 0.14),  // upper crest blade
        (-1.1, 22.1, -2.5, 21.3, -3.45, 20.4, 0.0),   // downward talon quillon
    ];
    for (i, &(sx, sy, mx, my, tx, ty, zoff)) in left_feathers.iter().enumerate() {
        let base_w = if i == 0 { 0.88 } else if i == 5 { 0.56 } else { 0.62 - i as f32 * 0.05 };
        let base_t = if i == 0 { 0.42 } else { 0.26 };
        let ch0 = Vec3::new(0.18, 0.98, 0.0);
        let ch1 = Vec3::new(0.32, 0.94, 0.0);
        let ch2 = Vec3::new(0.45, 0.89, 0.0);
        let c0 = [0.56, 0.54, 0.74, 0.22];
        let c1 = [0.76, 0.74, 0.96, 0.30];
        let c2 = [0.92, 0.88, 1.0, 0.42];
        add_wing_feather(
            metal,
            &[
                (Vec3::new(cx + sx, sy, cz + zoff), ch0, Vec3::Z, base_w, base_t, c0),
                (Vec3::new(cx + mx, my, cz + zoff * 0.7), ch1, Vec3::Z, base_w * 0.82, base_t * 0.78, c1),
                (Vec3::new(cx + tx, ty, cz + zoff * 0.4), ch2, Vec3::Z, 0.14, 0.09, c2),
            ],
        );
        // Subtle glowing violet wing seam running through primary upper feathers
        if i < 3 {
            add_beveled_bar(
                rune,
                Vec3::new(cx + sx - 0.3, sy + 0.15, cz + zoff + 0.26),
                Vec3::new(cx + mx - 0.4, my + 0.18, cz + zoff * 0.7 + 0.16),
                0.06,
                0.04,
                0.04,
                0.03,
                Vec3::Z,
                [0.95, 0.48, 1.0, 1.0],
                [0.88, 0.34, 1.0, 0.9],
            );
        }
    }

    // RIGHT WING (+X, shattered asymmetrically at dx ≈ +5.4..+6.4 + 3 floating detached shards!)
    let right_attached: &[(f32, f32, f32, f32, f32, f32, f32)] = &[
        (1.4, 23.3, 4.1, 24.1, 5.95, 25.1, 0.0),    // snapped main spar
        (1.6, 22.8, 3.8, 23.3, 5.35, 24.0, -0.22),  // snapped secondary blade
        (1.7, 22.4, 3.6, 22.6, 4.95, 23.0, 0.20),   // snapped third vane
        (1.9, 23.7, 3.6, 24.9, 5.05, 26.2, 0.12),   // upper jagged stub
        (1.1, 22.1, 2.5, 21.3, 3.45, 20.4, 0.0),    // downward talon quillon
    ];
    for (i, &(sx, sy, mx, my, tx, ty, zoff)) in right_attached.iter().enumerate() {
        let base_w = if i == 0 { 0.88 } else { 0.58 - i as f32 * 0.04 };
        let base_t = if i == 0 { 0.42 } else { 0.26 };
        let ch = Vec3::new(-0.26, 0.96, 0.0);
        add_wing_feather(
            metal,
            &[
                (Vec3::new(cx + sx, sy, cz + zoff), ch, Vec3::Z, base_w, base_t, [0.56, 0.54, 0.74, 0.22]),
                (Vec3::new(cx + mx, my, cz + zoff * 0.7), ch, Vec3::Z, base_w * 0.84, base_t * 0.78, [0.76, 0.74, 0.96, 0.30]),
                (Vec3::new(cx + tx, ty, cz + zoff * 0.4), ch, Vec3::Z, base_w * 0.42, 0.14, [0.90, 0.78, 1.0, 0.45]),
            ],
        );
        if i < 4 {
            // Exposed glowing violet fracture seam capping the snapped break!
            add_beveled_bar(
                rune,
                Vec3::new(cx + tx, ty - 0.34, cz + zoff * 0.4),
                Vec3::new(cx + tx + 0.08, ty + 0.34, cz + zoff * 0.4),
                0.14,
                0.18,
                0.10,
                0.14,
                Vec3::Z,
                [1.0, 0.70, 1.0, 1.0],
                [0.92, 0.36, 1.0, 1.0],
            );
        }
    }

    // 3 detached floating broken wing-shard pieces suspended across the fracture gap!
    // Reaching out to dx ≈ +9.6 (x ≈ 19.1, y ≈ 27.4) matching prompt span x ∈ [0, 19]!
    let shards: &[(Vec3, Vec3, Vec3, f32, f32)] = &[
        // (start, mid, tip, hw, ht)
        (Vec3::new(cx + 6.75, 25.45, cz + 0.18), Vec3::new(cx + 8.15, 26.35, cz + 0.10), Vec3::new(cx + 9.55, 27.55, cz - 0.05), 0.56, 0.24),
        (Vec3::new(cx + 6.15, 24.15, cz - 0.36), Vec3::new(cx + 7.45, 24.75, cz - 0.22), Vec3::new(cx + 8.75, 25.65, cz - 0.08), 0.42, 0.18),
        (Vec3::new(cx + 5.75, 26.65, cz + 0.34), Vec3::new(cx + 6.75, 27.15, cz + 0.26), Vec3::new(cx + 7.65, 27.95, cz + 0.18), 0.32, 0.15),
    ];
    for (i, &(p0, p1, p2, hw, ht)) in shards.iter().enumerate() {
        let ch = Vec3::new(-0.36, 0.93, 0.0);
        add_wing_feather(
            metal,
            &[
                (p0, ch, Vec3::Z, hw * 0.72, ht, [0.80, 0.72, 1.0, 0.38]),
                (p1, ch, Vec3::Z, hw * 0.62, ht * 0.85, [0.88, 0.84, 1.0, 0.42]),
                (p2, ch, Vec3::Z, 0.12, 0.08, [0.96, 0.92, 1.0, 0.50]),
            ],
        );
        // Glowing violet rear fracture face of floating shard
        add_beveled_bar(
            rune,
            p0 - Vec3::new(0.06, hw * 0.36, 0.0),
            p0 + Vec3::new(0.06, hw * 0.36, 0.0),
            0.12,
            ht * 0.92,
            0.09,
            ht * 0.75,
            Vec3::Z,
            [1.0, 0.74, 1.0, 1.0],
            [0.92, 0.38, 1.0, 1.0],
        );
        // Thin crackling energy filament bridging the gap between attached wing & detached shard
        let bridge_from = if i == 0 {
            Vec3::new(cx + 5.95, 25.1, cz)
        } else if i == 1 {
            Vec3::new(cx + 5.35, 24.0, cz - 0.16)
        } else {
            Vec3::new(cx + 5.05, 26.2, cz + 0.12)
        };
        let b_mid = bridge_from.lerp(p0, 0.5) + Vec3::new(0.0, 0.18 * (if i % 2 == 0 { 1.0 } else { -1.0 }), 0.10);
        add_beveled_bar(rune, bridge_from, b_mid, 0.055, 0.04, 0.04, 0.03, Vec3::Z, [1.0, 0.72, 1.0, 1.0], [0.95, 0.42, 1.0, 1.0]);
        add_beveled_bar(rune, b_mid, p0, 0.04, 0.03, 0.055, 0.04, Vec3::Z, [0.95, 0.42, 1.0, 1.0], [1.0, 0.72, 1.0, 1.0]);
    }

    // -- Hilt Grip (y = 23.0 .. 30.0) --
    let grip_base = Vec3::new(cx, 23.8, cz);
    metal.add_frustum(grip_base, Mat3::IDENTITY, 6.0, 0.50, 0.42, 10, true, true, [0.56, 0.54, 0.72, 0.18]);
    // 11 sculpted spiral/ribbed metallic grip rings
    for i in 0..11usize {
        let t = i as f32 / 10.0;
        let ry = lerp(24.75, 29.1, t);
        let rr = lerp(0.56, 0.48, t);
        let rot = Mat3::from_euler_yxz(0.0, 0.14 * if i % 2 == 0 { 1.0 } else { -1.0 }, 0.12);
        metal.add_frustum(Vec3::new(cx, ry, cz), rot, 0.18, rr, rr * 1.04, 10, true, true, [0.76, 0.74, 0.94, 0.28]);
    }
    // 3 flanged gothic collar rings
    for &(cy_r, r_lo, r_hi, h_r) in &[(24.45, 0.88, 0.62, 0.42), (26.85, 0.66, 0.68, 0.34), (29.40, 0.54, 0.92, 0.48)] {
        metal.add_frustum(Vec3::new(cx, cy_r, cz), Mat3::IDENTITY, h_r, r_lo, r_hi, 8, true, true, [0.84, 0.80, 0.98, 0.32]);
    }
    // Thin double-helix glowing violet rune wires winding up the grip
    for strand in 0..2usize {
        let phase = strand as f32 * PI;
        let mut pts = Vec::with_capacity(20);
        for i in 0..20usize {
            let t = i as f32 / 19.0;
            let y = lerp(24.6, 29.3, t);
            let a = phase + t * TAU * 2.5;
            let r = lerp(0.59, 0.51, t);
            let p = Vec3::new(cx + a.cos() * r, y, cz + a.sin() * r);
            let side = Vec3::new(-a.sin(), 0.0, a.cos());
            pts.push((p, side, 0.045, [0.96, 0.50, 1.0, 1.0]));
        }
        rune.add_ribbon(&pts);
    }

    // -- Massive Angular Crowned Gothic Pommel (rising strictly to BLADE_APEX = 32.8!) --
    let apex_y = BLADE_APEX.y; // 32.8
    // Flared octagonal chalice base seated at top of grip
    metal.add_frustum(
        Vec3::new(cx, HILT_TOP_Y - 0.35, cz),
        Mat3::IDENTITY,
        0.92,
        0.62,
        1.18,
        8,
        true,
        true,
        [0.72, 0.68, 0.90, 0.28],
    );
    // 4 tall sweeping gothic crown prongs curving around the levitating core gem
    for i in 0..4usize {
        let phi = i as f32 * (PI * 0.5);
        let (sp, cp) = phi.sin_cos();
        let rad = Vec3::new(cp, 0.0, sp);
        let norm = Vec3::new(-sp, 0.0, cp);
        // Primary left/right/front/back prongs reaching exact BLADE_APEX = 32.8
        let tip_y = if i % 2 == 0 { apex_y } else { apex_y - 0.35 };
        add_wing_feather(
            metal,
            &[
                (Vec3::new(cx, 30.25, cz) + rad * 0.95, rad, norm, 0.38, 0.22, [0.64, 0.62, 0.86, 0.24]),
                (Vec3::new(cx, 31.35, cz) + rad * 1.38, rad, norm, 0.34, 0.18, [0.80, 0.78, 0.98, 0.34]),
                (Vec3::new(cx, 32.15, cz) + rad * 0.92, rad, norm, 0.22, 0.14, [0.92, 0.88, 1.0, 0.45]),
                (Vec3::new(cx, tip_y - 0.26, cz) + rad * 0.22, rad, norm, 0.08, 0.08, [0.96, 0.92, 1.0, 0.52]),
            ],
        );
    }
    // 4 shorter diagonal secondary crown spikes
    for i in 0..4usize {
        let phi = i as f32 * (PI * 0.5) + PI * 0.25;
        let (sp, cp) = phi.sin_cos();
        let rad = Vec3::new(cp, 0.0, sp);
        let norm = Vec3::new(-sp, 0.0, cp);
        add_wing_feather(
            metal,
            &[
                (Vec3::new(cx, 30.25, cz) + rad * 0.98, rad, norm, 0.26, 0.15, [0.62, 0.60, 0.84, 0.22]),
                (Vec3::new(cx, 31.45, cz) + rad * 1.24, rad, norm, 0.18, 0.10, [0.86, 0.84, 1.0, 0.40]),
            ],
        );
    }
    // Levitating faceted glowing violet pommel core gem (bipyramid crystal)
    let gem_c = Vec3::new(cx, 31.45, cz);
    crystal.add_crystal_shard(gem_c, Vec3::Y, 1.18, 0.56, 6, [0.58, 0.26, 0.94, 0.85], [1.0, 0.82, 1.0, 1.0]);
    crystal.add_crystal_shard(gem_c, -Vec3::Y, 1.08, 0.56, 6, [0.58, 0.26, 0.94, 0.85], [0.96, 0.58, 1.0, 1.0]);
    // Thin glowing tilted rune halo ring floating around the pommel core gem
    let halo_segs = 18usize;
    let halo_rot = Mat3::from_euler_yxz(0.4, 0.28, -0.22);
    let mut halo_pts = Vec::with_capacity(halo_segs + 1);
    for i in 0..=halo_segs {
        let a = (i as f32 / halo_segs as f32) * TAU;
        let local = Vec3::new(a.cos() * 0.92, 0.0, a.sin() * 0.92);
        let p = gem_c + halo_rot.mul_vec(local);
        let side = halo_rot.mul_vec(Vec3::Y);
        halo_pts.push((p, side, 0.06, [1.0, 0.72, 1.0, 1.0]));
    }
    rune.add_ribbon(&halo_pts);
}

// ---------------------------------------------------------------------------
// 4. Translucent Rising Violet Energy Streams
// ---------------------------------------------------------------------------

fn build_energy_streams(streams: &mut MeshData, seed: u32) {
    let mut rng = Rng::new(seed.wrapping_add(2027));
    let cx = BLADE_APEX.x;
    let cz = BLADE_APEX.z;

    // 4 tall graceful spiraling ribbons rising from blade apex (y = 32.0 .. 66.0)
    for s in 0..4usize {
        let phase = s as f32 * (TAU / 4.0);
        let segs = 46usize;
        let mut pts = Vec::with_capacity(segs);
        let top_y = 66.0 - (s % 2) as f32 * 4.5;
        for i in 0..segs {
            let t = i as f32 / (segs - 1) as f32;
            let y = lerp(31.8, top_y, t);
            let swirl_r = lerp(0.85, 2.85, t.powf(1.25)) + 0.65 * (t * PI * 3.0 + phase).sin();
            let ang = phase + t * TAU * 3.2;
            let p = Vec3::new(cx + ang.cos() * swirl_r, y, cz + ang.sin() * swirl_r);
            // Twist ribbon side vector progressively so it stays visibly lush from every azimuth
            let side_a = ang + PI * 0.5 + t * 2.4;
            let side = Vec3::new(side_a.cos(), 0.08, side_a.sin());
            let env = (t * PI).sin().max(0.0).powf(0.55);
            let hw = lerp(0.10, 0.52, env) * (1.0 - t * 0.25);
            let col = [
                lerp(0.95, 0.72, t),
                lerp(0.62, 0.26, t),
                1.0,
                lerp(0.85, 0.05, t.powf(1.3)),
            ];
            pts.push((p, side, hw, col));
        }
        streams.add_ribbon(&pts);
    }

    // 2 tight helical glowing core wisps rising directly from crown pommel (y = 28.5 .. 48.0)
    for s in 0..2usize {
        let phase = s as f32 * PI + 0.6;
        let segs = 32usize;
        let mut pts = Vec::with_capacity(segs);
        for i in 0..segs {
            let t = i as f32 / (segs - 1) as f32;
            let y = lerp(28.5, 48.0, t);
            let r = lerp(0.95, 0.35, t) + 0.35 * (t * PI * 4.0).sin();
            let ang = phase + t * TAU * 4.0;
            let p = Vec3::new(cx + ang.cos() * r, y, cz + ang.sin() * r);
            let side = Vec3::new(-ang.sin(), 0.0, ang.cos());
            let env = (t * PI).sin().max(0.0).powf(0.6);
            pts.push((p, side, 0.08 + 0.26 * env, [1.0, 0.76, 1.0, lerp(0.9, 0.08, t)]));
        }
        streams.add_ribbon(&pts);
    }

    // 5 thinner wisps curling upward from the cracked altar fractures
    for s in 0..5usize {
        let base_phi = (s as f32 / 5.0) * TAU + rng.range(-0.2, 0.2);
        let r0 = rng.range(1.6, 4.9);
        let top_y = rng.range(10.5, 19.0);
        let segs = 28usize;
        let mut pts = Vec::with_capacity(segs);
        for i in 0..segs {
            let t = i as f32 / (segs - 1) as f32;
            let y = lerp(-0.1, top_y, t);
            let r = lerp(r0, 1.35, t.powf(0.8)) + 0.45 * (t * PI * 2.5 + s as f32).sin();
            let ang = base_phi + t * 3.1;
            let p = Vec3::new(cx + ang.cos() * r, y, cz + ang.sin() * r);
            let side = Vec3::new((ang + t * 1.8).cos(), 0.1, (ang + t * 1.8).sin());
            let env = (t * PI).sin().max(0.0).powf(0.65);
            pts.push((p, side, 0.04 + 0.20 * env, [0.88, 0.38, 1.0, lerp(0.75, 0.04, t)]));
        }
        streams.add_ribbon(&pts);
    }

    // 4 delicate energy wisps bleeding upward from the broken right-wing fracture gaps
    let gap_origins = [
        Vec3::new(cx + 5.95, 25.0, cz + 0.05),
        Vec3::new(cx + 6.75, 25.5, cz + 0.18),
        Vec3::new(cx + 5.45, 24.0, cz - 0.18),
        Vec3::new(cx + 7.45, 26.8, cz + 0.20),
    ];
    for (s, &orig) in gap_origins.iter().enumerate() {
        let segs = 20usize;
        let mut pts = Vec::with_capacity(segs);
        let rise = rng.range(6.5, 11.5);
        for i in 0..segs {
            let t = i as f32 / (segs - 1) as f32;
            let swirl = (t * TAU * 1.6 + s as f32 * 1.2).sin() * (0.28 + 0.45 * t);
            let p = orig + Vec3::new(swirl + t * 0.65, t * rise, (t * TAU * 1.3 + s as f32).cos() * 0.35);
            let side = Vec3::new(0.25, 0.0, 0.96).rot_y(t * 2.2 + s as f32);
            let env = (t * PI).sin().max(0.0).powf(0.7);
            pts.push((p, side, 0.03 + 0.16 * env, [0.96, 0.56, 1.0, lerp(0.82, 0.04, t)]));
        }
        streams.add_ribbon(&pts);
    }

    // 2 faint upward wisps licking along the mid-blade fuller runes
    for &side in &[-1.0_f32, 1.0_f32] {
        let segs = 22usize;
        let mut pts = Vec::with_capacity(segs);
        for i in 0..segs {
            let t = i as f32 / (segs - 1) as f32;
            let y = lerp(4.0, 22.0, t);
            let x = cx + (t * TAU * 2.0 + side).sin() * (0.55 + 0.35 * t);
            let z = cz + side * (0.95 + 0.55 * t);
            let sv = Vec3::new(1.0, 0.0, 0.25 * side).rot_y(t * 1.4);
            let env = (t * PI).sin().max(0.0).powf(0.7);
            pts.push((Vec3::new(x, y, z), sv, 0.03 + 0.15 * env, [0.92, 0.48, 1.0, lerp(0.65, 0.05, t)]));
        }
        streams.add_ribbon(&pts);
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

/// Build Void Blade Island, Cracked Altar, Colossal Void Blade, Rising Energy Streams,
/// metadata (island info, purple point lights, ember emitters), and 22 perimeter cliff anchors.
pub fn build(
    meshes: &mut SceneMeshes,
    islands: &mut Vec<IslandInfo>,
    lights: &mut Vec<LightInfo>,
    emitters: &mut Vec<ParticleEmitterInfo>,
    seed: u32,
) -> Vec<Vec3> {
    let mut stone = MeshData::new(GROUP_ISLAND, "void_blade_island_DarkStone", MaterialId::DarkStone);
    let mut crystal = MeshData::new(GROUP_ISLAND, "void_blade_island_VoidCrystal", MaterialId::VoidCrystal);
    let mut altar = MeshData::new(GROUP_ISLAND, "void_blade_island_AltarStone", MaterialId::AltarStone);
    let mut crack = MeshData::new(GROUP_ISLAND, "void_blade_island_AltarCrack", MaterialId::AltarCrack);
    let mut moss = MeshData::new(GROUP_ISLAND, "void_blade_island_DarkMoss", MaterialId::DarkMoss);
    let mut wood = MeshData::new(GROUP_ISLAND, "void_blade_island_DeadWood", MaterialId::DeadWood);

    let mut blade_glass = MeshData::new(GROUP_BLADE, "void_blade_BladeGlass", MaterialId::BladeGlass);
    let mut blade_metal = MeshData::new(GROUP_BLADE, "void_blade_BladeMetal", MaterialId::BladeMetal);
    let mut blade_rune = MeshData::new(GROUP_BLADE, "void_blade_BladeRune", MaterialId::BladeRune);
    let mut blade_crystal = MeshData::new(GROUP_BLADE, "void_blade_VoidCrystal", MaterialId::VoidCrystal);

    let mut streams = MeshData::new(GROUP_STREAMS, "energy_streams_EnergyStream", MaterialId::EnergyStream);

    // 1. Landmass, buttresses, hanging spires, rubble & crystals
    build_island_body(&mut stone, seed);
    build_cliff_buttresses_and_columns(&mut stone, seed);
    build_stalactite_spires(&mut stone, seed);
    build_floating_rubble(&mut stone, seed);
    build_void_crystals(&mut crystal, seed);

    // 2. Cracked 3-tier altar + monoliths + 3D crack ribbons + subtle moss/roots
    build_altar(&mut altar, &mut crack, seed);
    build_moss_and_roots(&mut moss, &mut wood, seed);

    // 3. Hero colossal Void Blade + fractured winged crossguard + crowned pommel
    build_void_blade(&mut blade_glass, &mut blade_metal, &mut blade_rune, &mut blade_crystal);

    // 4. Rising translucent violet energy streams
    build_energy_streams(&mut streams, seed);

    meshes.push(stone);
    meshes.push(crystal);
    meshes.push(altar);
    meshes.push(crack);
    meshes.push(moss);
    meshes.push(wood);

    meshes.push(blade_glass);
    meshes.push(blade_metal);
    meshes.push(blade_rune);
    meshes.push(blade_crystal);

    meshes.push(streams);

    // Metadata: hub island info
    islands.push(IslandInfo {
        id: "blade_island".into(),
        label: "Void Blade Altar".into(),
        kind: "blade",
        center: BLADE_ISLAND_CENTER,
        radius: 18.4,
        height: 31.2,
        prop_summary: "Colossal obsidian Void Blade plunged into a cracked 3-tier rune altar, fractured winged crossguard with detached floating shards, stalactite spires, void crystals, and rising energy streams".into(),
        chain_anchor: Vec3::new(-6.2, -3.6, -2.5),
        chain_kind: "hub",
        bob_phase: 0.0,
        bob_amp: 0.22,
    });

    // Metadata: rich violet PointLights (4 tuned hero lights)
    lights.push(LightInfo {
        name: "BladeAltarBleed".into(),
        kind: "point",
        pos: Vec3::new(ALTAR_CENTER.x, 1.55, ALTAR_CENTER.z + 0.9),
        dir: -Vec3::Y,
        color: [0.84, 0.30, 1.0],
        intensity: 6.8,
        range: 30.0,
    });
    lights.push(LightInfo {
        name: "BladeMidFullerGlow".into(),
        kind: "point",
        pos: Vec3::new(ALTAR_CENTER.x, 11.6, ALTAR_CENTER.z + 2.4),
        dir: -Vec3::Z,
        color: [0.88, 0.40, 1.0],
        intensity: 5.2,
        range: 26.0,
    });
    lights.push(LightInfo {
        name: "BladeApexAura".into(),
        kind: "point",
        pos: Vec3::new(BLADE_APEX.x + 0.4, 26.8, BLADE_APEX.z + 2.0),
        dir: Vec3::Y,
        color: [0.90, 0.48, 1.0],
        intensity: 6.0,
        range: 32.0,
    });
    lights.push(LightInfo {
        name: "BladeUndersideCrystal".into(),
        kind: "point",
        pos: Vec3::new(ISLAND_CX, -14.2, ISLAND_CZ + 3.8),
        dir: -Vec3::Y,
        color: [0.64, 0.24, 0.98],
        intensity: 3.8,
        range: 28.0,
    });

    // Metadata: rising violet ember emitters around altar, blade runes, fracture gap & apex
    emitters.push(ParticleEmitterInfo {
        name: "AltarCrackEmbers".into(),
        center: Vec3::new(ALTAR_CENTER.x, 1.4, ALTAR_CENTER.z),
        box_extent: Vec3::new(8.2, 4.6, 7.2),
        color: [0.92, 0.38, 1.0],
        count: 240,
        is_ember: true,
    });
    emitters.push(ParticleEmitterInfo {
        name: "BladeRuneEmbers".into(),
        center: Vec3::new(ALTAR_CENTER.x, 13.0, ALTAR_CENTER.z),
        box_extent: Vec3::new(3.8, 11.5, 2.8),
        color: [0.86, 0.42, 1.0],
        count: 180,
        is_ember: true,
    });
    emitters.push(ParticleEmitterInfo {
        name: "BladeApexStreamEmbers".into(),
        center: Vec3::new(BLADE_APEX.x, 38.5, BLADE_APEX.z),
        box_extent: Vec3::new(4.2, 16.5, 4.2),
        color: [0.95, 0.56, 1.0],
        count: 220,
        is_ember: true,
    });
    emitters.push(ParticleEmitterInfo {
        name: "BladeFractureSparks".into(),
        center: Vec3::new(ALTAR_CENTER.x + 7.1, 25.0, ALTAR_CENTER.z),
        box_extent: Vec3::new(2.6, 3.0, 1.6),
        color: [0.98, 0.46, 1.0],
        count: 90,
        is_ember: true,
    });

    // 22 well-spaced perimeter cliff anchors:
    // Indices 0 & 1 MUST be on the left cliff facing Castle Island for the 2 heavy parallel chains.
    let mut anchors = Vec::with_capacity(22);
    anchors.push(Vec3::new(-6.2, -3.6, -2.5)); // [0] upper left facing Castle Island
    anchors.push(Vec3::new(-6.2, -4.8, -8.5)); // [1] lower-back left facing Castle Island

    // Indices 2..17: 16 perimeter cliff/ledge anchors around front, right, back, upper & lower ledges
    let ring_specs: &[(f32, f32, f32)] = &[
        // (phi_rad, radius_mult, y)
        (2.42, 0.90, -2.8),  // [2] front-left upper
        (1.98, 0.88, -6.2),  // [3] front-left lower
        (1.56, 0.90, -3.4),  // [4] front center upper
        (1.18, 0.86, -7.2),  // [5] front-right lower
        (0.84, 0.92, -3.1),  // [6] front-right upper
        (0.45, 0.94, -5.0),  // [7] right-front mid
        (0.12, 0.94, -2.5),  // [8] far-right upper
        (-0.22, 0.92, -6.8), // [9] right lower
        (-0.60, 0.92, -3.2), // [10] back-right upper
        (-1.02, 0.90, -5.8), // [11] back-right mid
        (-1.45, 0.92, -2.9), // [12] back center upper
        (-1.85, 0.88, -6.4), // [13] back-left lower
        (-2.24, 0.92, -3.0), // [14] back-left upper
        (2.85, 0.86, -7.6),  // [15] left lower flank
        (0.30, 0.82, -9.2),  // [16] right lower ledge
        (-0.90, 0.82, -9.0), // [17] back-right lower ledge
    ];
    for &(phi, r_mult, y) in ring_specs {
        let (sp, cp) = phi.sin_cos();
        let r = island_rim_radius(phi, seed) * r_mult;
        anchors.push(Vec3::new(ISLAND_CX + cp * r, y, ISLAND_CZ + sp * r));
    }

    // Indices 18..21: 4 underside keel/spire anchors for dangling broken chains
    let under_specs: &[(f32, f32, f32)] = &[
        (2.15, 0.44, -14.8),  // [18] underside front-left
        (0.75, 0.46, -15.4),  // [19] underside front-right
        (-0.55, 0.42, -16.2), // [20] underside back-right
        (-2.05, 0.40, -15.0), // [21] underside back-left
    ];
    for &(phi, r_mult, y) in under_specs {
        let (sp, cp) = phi.sin_cos();
        let r = island_rim_radius(phi, seed) * r_mult;
        anchors.push(Vec3::new(ISLAND_CX + cp * r, y, ISLAND_CZ + sp * r));
    }

    anchors
}
