//! Interlocking 3D house-scale forged iron chain network spanning between the Void Blade Island,
//! the Gothic Castle Island, all 15 debris islands, dangling abyssal chains, and distant background arcs.

use crate::math::{clamp, lerp, saturate, Mat3, Vec3, PI};
use crate::mesh::{MeshData, SceneMeshes};
use crate::noise::Rng;
use crate::types::{ChainInfo, DebrisAnchor, LightInfo, BLADE_ISLAND_CENTER};

/// Sample a heavy catenary-like sagging curve between `start` and `end` with gentle lateral sway.
#[inline]
fn eval_chain_point(start: Vec3, end: Vec3, sag: f32, sway: Vec3, t: f32) -> Vec3 {
    let base = start.lerp(end, t);
    let para = 4.0 * t * (1.0 - t);
    let k = 1.38f32;
    let c_end = k.cosh();
    let cosh_sag = (1.0 - (((2.0 * t - 1.0) * k).cosh() / c_end)) / (1.0 - 1.0 / c_end);
    let drop = sag * (0.62 * para + 0.38 * cosh_sag);
    let lateral = sway * (t * PI).sin();
    base - Vec3::Y * drop + lateral
}

/// Exact interlocking pitch between consecutive 90°-twisted links along the chain tangent axis.
#[inline]
fn link_pitch(half_len: f32, half_w: f32, tube_r: f32, clearance: f32) -> f32 {
    (2.0 * (half_len + half_w - tube_r) - clearance).max(tube_r * 2.5)
}

/// Build cumulative arc-length polyline table for uniform physical link spacing regardless of sag steepness.
struct ArcCurve {
    pts: Vec<Vec3>,
    lens: Vec<f32>,
    total: f32,
}

impl ArcCurve {
    fn from_catenary(start: Vec3, end: Vec3, sag: f32, sway: Vec3, samples: usize) -> Self {
        let n = samples.max(16);
        let mut pts = Vec::with_capacity(n + 1);
        let mut lens = Vec::with_capacity(n + 1);
        let mut acc = 0.0f32;
        for i in 0..=n {
            let t = i as f32 / n as f32;
            let p = eval_chain_point(start, end, sag, sway, t);
            if i > 0 {
                acc += (p - pts[i - 1]).length();
            }
            pts.push(p);
            lens.push(acc);
        }
        Self { pts, lens, total: acc }
    }

    fn from_polyline(pts: Vec<Vec3>) -> Self {
        let mut lens = Vec::with_capacity(pts.len());
        let mut acc = 0.0f32;
        for i in 0..pts.len() {
            if i > 0 {
                acc += (pts[i] - pts[i - 1]).length();
            }
            lens.push(acc);
        }
        Self { pts, lens, total: acc }
    }

    /// Return interpolated (position, unit tangent, normalized t) at arc distance `s`.
    fn sample(&self, s: f32) -> (Vec3, Vec3, f32) {
        let s_clamped = clamp(s, 0.0, self.total);
        let idx = match self.lens.binary_search_by(|v| v.partial_cmp(&s_clamped).unwrap_or(std::cmp::Ordering::Equal)) {
            Ok(i) => i.min(self.pts.len() - 2),
            Err(i) => i.saturating_sub(1).min(self.pts.len() - 2),
        };
        let l0 = self.lens[idx];
        let l1 = self.lens[idx + 1];
        let frac = if l1 > l0 + 1e-6 { (s_clamped - l0) / (l1 - l0) } else { 0.0 };
        let p = self.pts[idx].lerp(self.pts[idx + 1], frac);
        let tang = (self.pts[idx + 1] - self.pts[idx]).normalize();
        let t_norm = if self.total > 1e-6 { s_clamped / self.total } else { 0.0 };
        (p, tang, t_norm)
    }
}

/// Emit thin etched glowing purple rune bands hugging both outer straight bars of a forged chain link.
#[inline]
fn add_link_runes(
    runes: &mut MeshData,
    center: Vec3,
    rot: Mat3,
    half_len: f32,
    half_w: f32,
    tube_r: f32,
    glow: f32,
) {
    let off_y = half_w + tube_r * 0.96;
    let strip_len = half_len * 0.62;
    let strip_h = tube_r * 0.16;
    let strip_d = tube_r * 0.34;
    let col = [
        lerp(0.68, 0.92, glow),
        lerp(0.28, 0.48, glow),
        1.0,
        clamp(glow, 0.35, 1.0),
    ];
    for sy in [-1.0f32, 1.0f32] {
        let pos = center + rot.mul_vec(Vec3::new(0.0, sy * off_y, 0.0));
        runes.add_box(pos, Vec3::new(strip_len, strip_h, strip_d), rot, 0.5, col);
    }
}

/// Stamp a heavy forged iron mounting plate, recessed stone-bite collar, and perpendicular eye ring
/// at a rock anchor so link `i == 0` / last link visibly threads straight through the forged shackle.
fn add_anchor_shackle_collar(
    iron: &mut MeshData,
    runes: &mut MeshData,
    pos: Vec3,
    chain_dir: Vec3,
    eye_rot: Mat3,
    scale: f32,
    glow: f32,
) {
    let dir = chain_dir.normalize();
    let plate_rot = eye_rot;
    // Heavy rock-embedded mounting plate + beveled stone-bite collar
    iron.add_box(
        pos - dir * (0.65 * scale),
        Vec3::new(0.24 * scale, 0.88 * scale, 0.88 * scale),
        plate_rot,
        0.5,
        [0.64, 0.62, 0.74, glow * 0.28],
    );
    iron.add_box(
        pos - dir * (0.35 * scale),
        Vec3::new(0.20 * scale, 0.62 * scale, 0.62 * scale),
        plate_rot,
        0.5,
        [0.74, 0.70, 0.84, glow * 0.42],
    );
    // Thick forged eye ring oriented 90° to the first chain link so link 0 hooks cleanly through it
    iron.add_chain_link(
        pos - dir * (0.28 * scale),
        eye_rot,
        0.24 * scale,
        0.40 * scale,
        0.14 * scale,
        10,
        5,
        [0.82, 0.78, 0.94, glow * 0.55],
    );
    if glow >= 0.35 && scale >= 0.85 {
        for sy in [-1.0f32, 1.0f32] {
            let trim_p = pos - dir * (0.35 * scale) + plate_rot.mul_vec(Vec3::new(0.0, sy * 0.65 * scale, 0.0));
            runes.add_box(
                trim_p,
                Vec3::new(0.14 * scale, 0.05 * scale, 0.42 * scale),
                plate_rot,
                0.5,
                [0.82, 0.38, 1.0, clamp(glow, 0.35, 1.0)],
            );
        }
    }
}

/// Stamp interlocking 90°-twisted links along an `ArcCurve` using parallel transport (Bishop frame),
/// optionally anchoring exact tangent-aligned forged shackle collars at the start and/or end rock bites.
#[allow(clippy::too_many_arguments)]
fn emit_chain_links(
    iron: &mut MeshData,
    runes: &mut MeshData,
    curve: &ArcCurve,
    half_len: f32,
    half_w: f32,
    tube_r: f32,
    clearance: f32,
    ring_segs: usize,
    tube_segs: usize,
    glow_start: f32,
    glow_end: f32,
    dual_end_glow: bool,
    end_tip_boost: f32,
    rune_stride: usize,
    parity_offset: usize,
    shackle_start: Option<f32>,
    shackle_end: Option<f32>,
) -> usize {
    if curve.total < tube_r * 3.0 {
        return 0;
    }
    let pitch = link_pitch(half_len, half_w, tube_r, clearance);
    let count = ((curve.total / pitch).ceil() as usize).max(1);
    let actual_step = curve.total / count as f32;

    let (p0, tang0, _) = curve.sample(0.0);
    let hint = if tang0.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let mut n_prev = hint.cross(tang0).normalize();
    n_prev = tang0.cross(n_prev).normalize();

    if let Some(sc) = shackle_start {
        let s_rot = if parity_offset % 2 == 0 {
            Mat3::from_cols(tang0, tang0.cross(n_prev), -n_prev)
        } else {
            Mat3::from_cols(tang0, n_prev, tang0.cross(n_prev))
        };
        add_anchor_shackle_collar(iron, runes, p0, tang0, s_rot, sc, glow_start.max(0.28));
    }

    let mut end_basis: Option<(Vec3, Vec3, Vec3, Vec3)> = None;

    for i in 0..count {
        let s = (i as f32 + 0.5) * actual_step;
        let (p, tang, tn) = curve.sample(s);
        let proj = n_prev - tang * n_prev.dot(tang);
        let n = if proj.length_sq() > 1e-8 {
            proj.normalize()
        } else {
            let alt = if tang.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
            alt.cross(tang).normalize()
        };
        let b = tang.cross(n);
        n_prev = n;

        // Right-handed orthonormal basis rotated 90° around tangent axis on alternating links
        let is_even = (i + parity_offset) % 2 == 0;
        let rot = if is_even {
            Mat3::from_cols(tang, n, b)
        } else {
            Mat3::from_cols(tang, b, -n)
        };

        if i + 1 == count {
            end_basis = Some((tang, n, b, p));
        }

        // Smooth purple glow falloff away from Void Blade cliff (and Castle bastions on parallel chains)
        let mut glow = if dual_end_glow {
            let gs = lerp(0.18, glow_start, (1.0 - tn).powf(1.55));
            let ge = lerp(0.18, glow_end, tn.powf(1.55));
            gs.max(ge)
        } else {
            let glow_t = (1.0 - tn).powf(1.85);
            lerp(glow_end, glow_start, glow_t)
        };
        if end_tip_boost > 0.0 && i + 2 >= count {
            let frac = if i + 1 == count { 1.0 } else { 0.65 };
            glow = glow.max(end_tip_boost * frac);
        }

        let shade = lerp(0.74, 0.96, glow * 0.6 + 0.2);
        let col = [
            shade * (0.86 + glow * 0.14),
            shade * (0.82 + glow * 0.04),
            shade * (0.98 + glow * 0.02),
            clamp(glow * 0.92, 0.0, 0.95),
        ];

        iron.add_chain_link(p, rot, half_len, half_w, tube_r, ring_segs, tube_segs, col);

        if glow > 0.18 && (rune_stride == 1 || i % rune_stride == 0 || (end_tip_boost > 0.0 && i + 1 == count)) {
            add_link_runes(runes, p, rot, half_len, half_w, tube_r, glow);
        }
    }

    if let (Some(sc), Some((tang_e, n_e, b_e, _))) = (shackle_end, end_basis) {
        let (pe, _, _) = curve.sample(curve.total);
        let last_even = (count - 1 + parity_offset) % 2 == 0;
        let out_dir = -tang_e;
        // Build right-handed collar eye rotated 90° relative to the actual final chain link
        let e_rot = if last_even {
            Mat3::from_cols(out_dir, b_e, n_e)
        } else {
            Mat3::from_cols(out_dir, -n_e, b_e)
        };
        add_anchor_shackle_collar(iron, runes, pe, out_dir, e_rot, sc, glow_end.max(0.28));
    }

    count
}

pub fn build(
    meshes: &mut SceneMeshes,
    lights: &mut Vec<LightInfo>,
    blade_anchors: &[Vec3],
    castle_anchors: &[Vec3],
    debris_anchors: &[DebrisAnchor],
    seed: u32,
) -> Vec<ChainInfo> {
    let mut iron = MeshData::new("chain_network", "chains_iron", crate::types::MaterialId::ChainIron);
    let mut runes = MeshData::new("chain_network", "chains_rune_inlays", crate::types::MaterialId::ChainRune);

    let mut out = Vec::with_capacity(2 + debris_anchors.len() + 4 + 4);
    let mut rng = Rng::new(seed.wrapping_add(88_237));

    // Fallbacks if upstream anchor counts are ever smaller than expected
    let blade_fallback_0 = BLADE_ISLAND_CENTER + Vec3::new(-15.7, 4.9, -2.5);
    let blade_fallback_1 = BLADE_ISLAND_CENTER + Vec3::new(-15.7, 3.7, -8.5);
    let b0 = *blade_anchors.first().unwrap_or(&blade_fallback_0);
    let b1 = *blade_anchors.get(1).unwrap_or(&blade_fallback_1);
    let c0 = *castle_anchors.first().unwrap_or(&Vec3::new(-33.0, -4.1, -8.1));
    let c1 = *castle_anchors.get(1).unwrap_or(&Vec3::new(-33.0, -11.0, -27.3));

    // Match front/back parallel anchors cleanly so the twin heavy chains NEVER cross in an X
    let pair_a = if (b0.z - c0.z).abs() + (b1.z - c1.z).abs() <= (b0.z - c1.z).abs() + (b1.z - c0.z).abs() {
        [(b0, c0), (b1, c1)]
    } else {
        [(b1, c0), (b0, c1)]
    };

    // -----------------------------------------------------------------------
    // 1. TWO HEAVY PARALLEL CHAINS (Void Blade Island <-> 3X Gothic Castle Island)
    // -----------------------------------------------------------------------
    // Massive chunky forged links spanning the ~27-unit chasm with tight heavy catenary sag
    // so both chains silhouette cleanly against the dark abyss and glow near both rock cliffs.
    let parallel_sags = [2.4f32, 4.1f32];
    for (pi, &(b_pt, c_pt)) in pair_a.iter().enumerate() {
        let sway = Vec3::new(0.0, 0.0, if pi == 0 { 0.65 } else { -0.58 });
        let curve = ArcCurve::from_catenary(b_pt, c_pt, parallel_sags[pi], sway, 64);
        let links = emit_chain_links(
            &mut iron,
            &mut runes,
            &curve,
            0.78,
            0.56,
            0.23,
            0.06,
            14,
            7,
            0.96,
            0.84,
            true,
            0.0,
            1,
            pi,
            Some(1.42),
            Some(1.42),
        );
        out.push(ChainInfo {
            id: format!("parallel_0{}", pi + 1),
            from_island: "blade_island".to_string(),
            to_island: "castle_island".to_string(),
            start: b_pt,
            end: c_pt,
            sag: parallel_sags[pi],
            link_count: links,
            kind: "parallel",
            broken_at: None,
        });
    }

    // Subtle purple point light where the massive twin chains bite into the Void Blade cliff
    lights.push(LightInfo {
        name: "chain_parallel_anchor_glow".to_string(),
        kind: "point",
        pos: (pair_a[0].0 + pair_a[1].0) * 0.5 + Vec3::new(-0.9, 0.8, 0.4),
        dir: Vec3::Y,
        color: [0.74, 0.30, 1.0],
        intensity: 4.2,
        range: 16.0,
    });

    // -----------------------------------------------------------------------
    // 2. 15 DEBRIS ISLAND CHAINS (one per DebrisAnchor, distinct blade_anchors[2..])
    // -----------------------------------------------------------------------
    let avail_anchors: Vec<Vec3> = if blade_anchors.len() > 2 {
        blade_anchors[2..].to_vec()
    } else {
        Vec::new()
    };
    let mut used = vec![false; avail_anchors.len()];

    // Track two flank anchors for subtle chain-contact point lights
    let mut flank_light_east: Option<Vec3> = None;
    let mut flank_light_front: Option<Vec3> = None;

    for (idx, d) in debris_anchors.iter().enumerate() {
        // Choose closest unused blade anchor facing this debris island so chains don't cut through rock!
        let b_pt = pick_best_anchor(&avail_anchors, &mut used, d.anchor_to_blade, d.island_center, idx);

        if flank_light_east.is_none() && b_pt.x > BLADE_ISLAND_CENTER.x + 8.0 {
            flank_light_east = Some(b_pt);
        }
        if flank_light_front.is_none() && b_pt.z > BLADE_ISLAND_CENTER.z + 6.0 {
            flank_light_front = Some(b_pt);
        }

        let span_vec = d.anchor_to_blade - b_pt;
        let span_len = span_vec.length();
        let side = Vec3::new(-span_vec.z, 0.0, span_vec.x).normalize();
        let sway = side * rng.range(-1.1, 1.1) * (span_len / 42.0).min(1.6);

        // Scale LOD cleanly with chain distance so silhouettes stay chunky & browser tris stay sleek
        let far = span_len > 52.0 || d.island_center.z < -40.0;
        let (r_segs, t_segs) = if far { (8, 5) } else { (10, 6) };

        let half_len = 0.76 * d.link_scale;
        let half_w = 0.54 * d.link_scale;
        let tube_r = 0.20 * d.link_scale;
        let shackle_sc = 1.05 * d.link_scale;

        if d.chain_kind == "broken" {
            let t_break = lerp(0.50, 0.66, ((idx * 37 + 11) % 100) as f32 / 100.0);
            let mut total_links = 0usize;

            // (a) Blade-side drooping severed segment (0 .. t_break) with glowing fractured end link
            let mut blade_pts = Vec::with_capacity(41);
            for k in 0..=40 {
                let u = k as f32 / 40.0;
                let t = u * t_break;
                let mut p = eval_chain_point(b_pt, d.anchor_to_blade, d.sag, sway, t);
                p.y -= u * u * (2.6 + d.sag * 0.42);
                blade_pts.push(p);
            }
            let tip_blade = *blade_pts.last().unwrap();
            let tip_prev = blade_pts[blade_pts.len() - 2];
            let tip_dir = (tip_blade - tip_prev).normalize();
            let blade_curve = ArcCurve::from_polyline(blade_pts);
            total_links += emit_chain_links(
                &mut iron,
                &mut runes,
                &blade_curve,
                half_len,
                half_w,
                tube_r,
                0.08,
                r_segs,
                t_segs,
                0.86,
                0.22,
                false,
                0.78,
                2,
                idx,
                Some(shackle_sc),
                None,
            );

            // (b) 3 tight tumbling loose links clustered right off the severed tip
            let loose_count = 3usize;
            for lk in 0..loose_count {
                let f = (lk + 1) as f32;
                let gap_pos = tip_blade
                    + tip_dir * (f * (half_len * 2.1 + 0.55))
                    + Vec3::new(rng.range(-0.45, 0.45), -f * 0.52 + rng.range(-0.28, 0.28), rng.range(-0.45, 0.45));
                let l_rot = Mat3::from_euler_yxz(
                    rng.range(0.0, PI * 2.0),
                    rng.range(-0.9, 0.9),
                    rng.range(-0.9, 0.9),
                );
                let l_glow = lerp(0.64, 0.28, lk as f32 / loose_count as f32);
                iron.add_chain_link(
                    gap_pos,
                    l_rot,
                    half_len,
                    half_w,
                    tube_r,
                    10,
                    5,
                    [0.82, 0.76, 0.94, l_glow],
                );
                if lk < 2 {
                    add_link_runes(&mut runes, gap_pos, l_rot, half_len, half_w, tube_r, l_glow);
                }
                total_links += 1;
            }

            // (c) Debris-side short hanging stub curving downward under gravity from its forged shackle!
            let stub_len = (7.5 + d.link_scale * 2.8).min(13.0);
            let out_dir = (b_pt - d.anchor_to_blade).normalize();
            let mut stub_pts = Vec::with_capacity(17);
            for k in 0..=16 {
                let u = k as f32 / 16.0;
                let horiz = out_dir * (stub_len * 0.34 * u.sqrt());
                let drop = Vec3::new(0.0, -stub_len * u.powf(1.25), 0.0);
                stub_pts.push(d.anchor_to_blade + horiz + drop);
            }
            let stub_curve = ArcCurve::from_polyline(stub_pts);
            total_links += emit_chain_links(
                &mut iron,
                &mut runes,
                &stub_curve,
                half_len,
                half_w,
                tube_r,
                0.08,
                r_segs,
                t_segs,
                0.24,
                0.42,
                false,
                0.56,
                3,
                idx + 1,
                Some(shackle_sc),
                None,
            );

            out.push(ChainInfo {
                id: format!("debris_chain_{:02}", idx + 1),
                from_island: "blade_island".to_string(),
                to_island: d.id.clone(),
                start: b_pt,
                end: d.anchor_to_blade,
                sag: d.sag,
                link_count: total_links,
                kind: "broken",
                broken_at: Some(t_break),
            });
        } else {
            let curve = ArcCurve::from_catenary(b_pt, d.anchor_to_blade, d.sag, sway, 56);
            let glow_s = if d.chain_kind == "taut" { 0.88 } else { 0.78 };
            let stride = if d.chain_kind == "taut" { 2 } else { 3 };
            let links = emit_chain_links(
                &mut iron,
                &mut runes,
                &curve,
                half_len,
                half_w,
                tube_r,
                0.08,
                r_segs,
                t_segs,
                glow_s,
                0.18,
                false,
                0.0,
                stride,
                idx,
                Some(shackle_sc),
                Some(shackle_sc),
            );
            out.push(ChainInfo {
                id: format!("debris_chain_{:02}", idx + 1),
                from_island: "blade_island".to_string(),
                to_island: d.id.clone(),
                start: b_pt,
                end: d.anchor_to_blade,
                sag: d.sag,
                link_count: links,
                kind: d.chain_kind,
                broken_at: None,
            });
        }
    }

    if let Some(ep) = flank_light_east {
        lights.push(LightInfo {
            name: "chain_east_anchor_glow".to_string(),
            kind: "point",
            pos: ep + Vec3::new(1.1, 0.5, 0.5),
            dir: Vec3::Y,
            color: [0.68, 0.26, 0.96],
            intensity: 3.0,
            range: 13.0,
        });
    }
    if let Some(fp) = flank_light_front {
        lights.push(LightInfo {
            name: "chain_front_anchor_glow".to_string(),
            kind: "point",
            pos: fp + Vec3::new(0.0, 0.4, 1.2),
            dir: Vec3::Y,
            color: [0.64, 0.24, 0.94],
            intensity: 2.8,
            range: 12.5,
        });
    }

    // -----------------------------------------------------------------------
    // 3. FOUR OLD SEVERED DANGLING CHAINS hanging down into the abyss off Blade Island
    // -----------------------------------------------------------------------
    let hanging_fallbacks = [
        BLADE_ISLAND_CENTER + Vec3::new(-9.5, -6.5, 8.2),
        BLADE_ISLAND_CENTER + Vec3::new(6.8, -10.5, 7.6),
        BLADE_ISLAND_CENTER + Vec3::new(14.5, -5.2, -3.5),
        BLADE_ISLAND_CENTER + Vec3::new(-3.2, -13.5, -8.0),
    ];
    let unused_blade: Vec<Vec3> = avail_anchors
        .iter()
        .enumerate()
        .filter(|(i, _)| !used[*i])
        .map(|(_, p)| *p)
        .collect();

    for hi in 0..4usize {
        let start = if hi < unused_blade.len() {
            unused_blade[hi]
        } else {
            hanging_fallbacks[hi]
        };
        let drop_len = rng.range(16.5, 25.0);
        let curl_ang = rng.range(0.0, PI * 2.0);
        let curl_amp = rng.range(1.4, 3.2);
        let mut pts = Vec::with_capacity(21);
        for k in 0..=20 {
            let u = k as f32 / 20.0;
            let wave = (u * PI * 1.4).sin() * curl_amp * u;
            pts.push(start + Vec3::new(curl_ang.cos() * wave, -drop_len * u, curl_ang.sin() * wave));
        }
        let end = *pts.last().unwrap();
        let curve = ArcCurve::from_polyline(pts);
        let links = emit_chain_links(
            &mut iron,
            &mut runes,
            &curve,
            0.60,
            0.44,
            0.165,
            0.06,
            8,
            5,
            0.70,
            0.08,
            false,
            0.35,
            3,
            hi,
            Some(0.92),
            None,
        );
        out.push(ChainInfo {
            id: format!("hanging_0{}", hi + 1),
            from_island: "blade_island".to_string(),
            to_island: "void_abyss".to_string(),
            start,
            end,
            sag: 0.0,
            link_count: links,
            kind: "hanging",
            broken_at: Some(1.0),
        });
    }

    // -----------------------------------------------------------------------
    // 4. FOUR DISTANT SILHOUETTE BACKGROUND CHAINS across far purple haze
    // -----------------------------------------------------------------------
    let bg_specs: &[(Vec3, Vec3, f32, Vec3)] = &[
        (Vec3::new(-78.0, 22.0, -76.0), Vec3::new(-24.0, -10.0, -70.0), 12.0, Vec3::new(0.0, 0.0, -2.0)),
        (Vec3::new(-60.0, -14.0, -64.0), Vec3::new(48.0, -24.0, -78.0), 14.5, Vec3::new(0.0, 0.0, 3.0)),
        (Vec3::new(26.0, 31.0, -82.0), Vec3::new(86.0, 10.0, -70.0), 11.5, Vec3::new(0.0, 0.0, -2.5)),
        (Vec3::new(44.0, 42.0, -86.0), Vec3::new(90.0, -18.0, -66.0), 10.5, Vec3::new(2.0, 0.0, 0.0)),
    ];
    for (bi, &(s, e, sag, sway)) in bg_specs.iter().enumerate() {
        let curve = ArcCurve::from_catenary(s, e, sag, sway, 48);
        let links = emit_chain_links(
            &mut iron,
            &mut runes,
            &curve,
            1.15,
            0.78,
            0.28,
            0.12,
            8,
            4,
            0.16,
            0.06,
            false,
            0.0,
            4,
            bi,
            None,
            None,
        );
        out.push(ChainInfo {
            id: format!("background_0{}", bi + 1),
            from_island: "void_west".to_string(),
            to_island: "void_east".to_string(),
            start: s,
            end: e,
            sag,
            link_count: links,
            kind: "background",
            broken_at: None,
        });
    }

    meshes.push(iron);
    meshes.push(runes);

    out
}

/// Choose the closest unused blade anchor aligned with `island_center` so chains radiate naturally outward.
fn pick_best_anchor(
    anchors: &[Vec3],
    used: &mut [bool],
    debris_anchor: Vec3,
    island_center: Vec3,
    fallback_idx: usize,
) -> Vec3 {
    if anchors.is_empty() {
        // Synthesize perimeter anchor facing the debris island
        let dir = Vec3::new(
            island_center.x - BLADE_ISLAND_CENTER.x,
            0.0,
            island_center.z - BLADE_ISLAND_CENTER.z,
        )
        .normalize();
        return BLADE_ISLAND_CENTER + Vec3::new(dir.x * 15.0, 3.0, dir.z * 11.5);
    }

    let radial = (island_center - BLADE_ISLAND_CENTER).normalize();
    let mut best_i: Option<usize> = None;
    let mut best_score = f32::MAX;

    for (i, &cand) in anchors.iter().enumerate() {
        if used[i] {
            continue;
        }
        let d = (cand - debris_anchor).length();
        let cand_dir = (cand - BLADE_ISLAND_CENTER).normalize();
        let align_pen = (1.0 - saturate(cand_dir.dot(radial))) * 18.0;
        let score = d + align_pen;
        if score < best_score {
            best_score = score;
            best_i = Some(i);
        }
    }

    if let Some(i) = best_i {
        used[i] = true;
        anchors[i]
    } else {
        // More debris islands than unused anchors: reuse closest facing anchor
        let mut fallback = fallback_idx % anchors.len();
        let mut min_d = f32::MAX;
        for (i, &cand) in anchors.iter().enumerate() {
            let d = (cand - debris_anchor).length();
            if d < min_d {
                min_d = d;
                fallback = i;
            }
        }
        anchors[fallback]
    }
}
