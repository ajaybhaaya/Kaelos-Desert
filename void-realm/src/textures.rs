//! Multi-threaded procedural PBR texture, equirectangular Void Realm skybox,
//! and architectural top-down tactical map generator.

use crate::math::{clamp, lerp, saturate, sd_segment_2d, smoothstep, Vec2, Vec3, PI, TAU};
use crate::noise::{fbm3, hash2_i, hash2_v2, hash_u32, ridged3, Rng};
use crate::png_enc::write_rgb_png;
use crate::types::{
    moon_dir, ChainInfo, IslandInfo, SceneManifest, BLADE_ISLAND_CENTER, CASTLE_ISLAND_CENTER,
    MAP_CENTER_X, MAP_CENTER_Z, MAP_HALF_SPAN,
};
use std::path::Path;

/// Generate all Void Realm textures, equirectangular skybox, and top-down tactical map.
pub fn generate_all(
    out_dir: &Path,
    manifest: &SceneManifest,
    sky_width: u32,
    seed: u32,
) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all: {}", e))?;

    let sky_w = sky_width.max(256);
    let sky_h = (sky_w / 2).max(128);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 16);

    // 1. Equirectangular Void Realm skybox (colossal dead cratered moon + nebula + rifts + stars)
    let sky = gen_skybox(sky_w as usize, sky_h as usize, seed, n_threads);
    write_rgb_png(&out_dir.join("void_realm_skybox.png"), sky_w, sky_h, &sky)?;

    // 2. Seamless dark stratified basalt stone albedo + matched tangent-space normal map (upscaled 1024x1024)
    let (stone_alb, stone_nrm) = gen_stone_pbr(1024, seed.wrapping_add(17), n_threads);
    write_rgb_png(&out_dir.join("stone_albedo.png"), 1024, 1024, &stone_alb)?;
    write_rgb_png(&out_dir.join("stone_normal.png"), 1024, 1024, &stone_nrm)?;

    // 3. Vertical Void Blade obsidian fuller & elder-void rune emission mask (upscaled 768x1536)
    let blade_em = gen_blade_rune_emission(768, 1536, seed.wrapping_add(43), n_threads);
    write_rgb_png(&out_dir.join("blade_rune_emission.png"), 768, 1536, &blade_em)?;

    // 4. Circular cracked stone altar emissive rune map (upscaled 1024x1024)
    let altar_em = gen_altar_emission(1024, seed.wrapping_add(71), n_threads);
    write_rgb_png(&out_dir.join("altar_emission.png"), 1024, 1024, &altar_em)?;

    // 5. Forged Damascus hammered chain iron albedo + normal + etched glowing purple rune emission (upscaled 1024x512)
    let (chain_alb, chain_nrm, chain_em) = gen_chain_textures(1024, 512, seed.wrapping_add(99), n_threads);
    write_rgb_png(&out_dir.join("chain_albedo.png"), 1024, 512, &chain_alb)?;
    write_rgb_png(&out_dir.join("chain_normal.png"), 1024, 512, &chain_nrm)?;
    write_rgb_png(&out_dir.join("chain_emission.png"), 1024, 512, &chain_em)?;

    // 6. Gothic pointed lancet arch stained-glass castle window emission (upscaled 512x1024)
    let win_em = gen_castle_window_emission(512, 1024, seed.wrapping_add(133), n_threads);
    write_rgb_png(&out_dir.join("castle_window_emission.png"), 512, 1024, &win_em)?;

    // 7. Architectural top-down tactical archipelago blueprint map from live manifest (upscaled 1536x1536)
    let map_img = gen_topdown_map(1536, manifest, seed.wrapping_add(211));
    write_rgb_png(&out_dir.join("void_realm_map_topdown.png"), 1536, 1536, &map_img)?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Parallel row helper & color helpers
// ---------------------------------------------------------------------------

fn parallel_rgb<F>(width: usize, height: usize, n_threads: usize, f: F) -> Vec<u8>
where
    F: Fn(usize, usize, &mut [u8]) + Sync,
{
    let stride = width * 3;
    let mut buf = vec![0u8; stride * height];
    let rows_per = height.div_ceil(n_threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (band_idx, chunk) in buf.chunks_mut(rows_per * stride).enumerate() {
            let y_start = band_idx * rows_per;
            let f_ref = &f;
            s.spawn(move || {
                for (dy, row) in chunk.chunks_exact_mut(stride).enumerate() {
                    let y = y_start + dy;
                    for x in 0..width {
                        f_ref(x, y, &mut row[x * 3..x * 3 + 3]);
                    }
                }
            });
        }
    });
    buf
}

#[inline(always)]
fn to_u8_linear_to_srgb(v: f32) -> u8 {
    let x = saturate(v);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (clamp(s, 0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline(always)]
fn write_srgb_dither(out: &mut [u8], col: Vec3, x: usize, y: usize, seed: u32) {
    let d = (hash2_i(x as i32, y as i32, seed) - 0.5) * (1.0 / 255.0);
    let r = to_u8_linear_to_srgb(col.x + d);
    let g = to_u8_linear_to_srgb(col.y + d);
    let b = to_u8_linear_to_srgb(col.z + d);
    out[0] = r;
    out[1] = g;
    out[2] = b;
}

#[inline(always)]
fn write_rgb_direct(out: &mut [u8], col: Vec3) {
    out[0] = (saturate(col.x) * 255.0 + 0.5) as u8;
    out[1] = (saturate(col.y) * 255.0 + 0.5) as u8;
    out[2] = (saturate(col.z) * 255.0 + 0.5) as u8;
}

#[inline(always)]
fn soft_shoulder(c: Vec3) -> Vec3 {
    // Gentle highlight compression keeping saturated violet/magenta glow vivid
    let peak = c.max_elem();
    if peak <= 0.85 {
        c
    } else {
        let compressed = 0.85 + (peak - 0.85) / (1.0 + (peak - 0.85) * 2.2);
        c * (compressed / peak)
    }
}

// ---------------------------------------------------------------------------
// Seamless periodic 2D noise helpers (exact tiling in both X and Y)
// ---------------------------------------------------------------------------

#[inline(always)]
fn fade5(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn p_hash(ix: i32, iy: i32, px: i32, py: i32, seed: u32) -> f32 {
    hash2_i(ix.rem_euclid(px), iy.rem_euclid(py), seed)
}

#[inline(always)]
fn p_vnoise(u: f32, v: f32, px: i32, py: i32, seed: u32) -> f32 {
    let x = u * px as f32;
    let y = v * py as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = fade5(x - ix as f32);
    let fy = fade5(y - iy as f32);
    let a = p_hash(ix, iy, px, py, seed);
    let b = p_hash(ix + 1, iy, px, py, seed);
    let c = p_hash(ix, iy + 1, px, py, seed);
    let d = p_hash(ix + 1, iy + 1, px, py, seed);
    lerp(lerp(a, b, fx), lerp(c, d, fx), fy)
}

#[inline(always)]
fn p_fbm(u: f32, v: f32, base_px: i32, base_py: i32, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    let mut px = base_px;
    let mut py = base_py;
    for i in 0..octaves {
        sum += amp * p_vnoise(u, v, px, py, seed.wrapping_add(i as u32 * 101));
        norm += amp;
        px *= 2;
        py *= 2;
        amp *= 0.5;
    }
    sum / norm
}

#[inline(always)]
fn p_voronoi(u: f32, v: f32, px: i32, py: i32, seed: u32) -> (f32, f32, f32) {
    let x = u * px as f32;
    let y = v * py as f32;
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let mut f1 = 1e9_f32;
    let mut f2 = 1e9_f32;
    let mut id1 = 0.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let cx = (ix + dx).rem_euclid(px);
            let cy = (iy + dy).rem_euclid(py);
            let off = hash2_v2(cx, cy, seed);
            let rx = dx as f32 + off.x - fx;
            let ry = dy as f32 + off.y - fy;
            let d2 = rx * rx + ry * ry;
            if d2 < f1 {
                f2 = f1;
                f1 = d2;
                id1 = hash2_i(cx, cy, seed.wrapping_add(57));
            } else if d2 < f2 {
                f2 = d2;
            }
        }
    }
    let d1 = f1.sqrt();
    let d2 = f2.sqrt();
    (d1, d2 - d1, id1)
}

// ---------------------------------------------------------------------------
// 1. Equirectangular Void Realm Skybox
// ---------------------------------------------------------------------------

struct MoonCrater {
    center: Vec3,
    radius: f32,
    depth: f32,
    rim: f32,
    ray_strength: f32,
}

fn build_moon_craters(seed: u32) -> Vec<MoonCrater> {
    let mut rng = Rng::new(seed ^ 0x4D4F_4F4E);
    let mut craters = Vec::with_capacity(64);
    // Hero large basins
    for i in 0..11 {
        let ang = rng.range(0.0, TAU);
        let rad = rng.range(0.08, 0.88).sqrt();
        let x = ang.cos() * rad;
        let y = ang.sin() * rad;
        let z = (1.0 - x * x - y * y).max(0.02).sqrt();
        craters.push(MoonCrater {
            center: Vec3::new(x, y, z).normalize(),
            radius: rng.range(0.14, 0.30),
            depth: rng.range(0.18, 0.34),
            rim: rng.range(0.10, 0.22),
            ray_strength: if i < 2 { rng.range(0.28, 0.45) } else { 0.0 },
        });
    }
    // Medium craters
    for _ in 0..28 {
        let ang = rng.range(0.0, TAU);
        let rad = rng.range(0.01, 0.96).sqrt();
        let x = ang.cos() * rad;
        let y = ang.sin() * rad;
        let z = (1.0 - x * x - y * y).max(0.02).sqrt();
        craters.push(MoonCrater {
            center: Vec3::new(x, y, z).normalize(),
            radius: rng.range(0.055, 0.125),
            depth: rng.range(0.16, 0.30),
            rim: rng.range(0.09, 0.18),
            ray_strength: 0.0,
        });
    }
    // Crisp small craters
    for _ in 0..36 {
        let ang = rng.range(0.0, TAU);
        let rad = rng.range(0.0, 0.98).sqrt();
        let x = ang.cos() * rad;
        let y = ang.sin() * rad;
        let z = (1.0 - x * x - y * y).max(0.02).sqrt();
        craters.push(MoonCrater {
            center: Vec3::new(x, y, z).normalize(),
            radius: rng.range(0.024, 0.055),
            depth: rng.range(0.14, 0.26),
            rim: rng.range(0.08, 0.15),
            ray_strength: 0.0,
        });
    }
    craters
}

#[inline(always)]
fn eval_star_layer(dir: Vec3, res: f32, density: f32, sharpness: f32, seed: u32, allow_spike: bool) -> Vec3 {
    let ax = dir.x.abs();
    let ay = dir.y.abs();
    let az = dir.z.abs();
    let (face, u, v) = if ax >= ay && ax >= az {
        let inv = 1.0 / ax;
        (if dir.x > 0.0 { 0i32 } else { 1 }, dir.y * inv, dir.z * inv)
    } else if ay >= ax && ay >= az {
        let inv = 1.0 / ay;
        (if dir.y > 0.0 { 2i32 } else { 3 }, dir.x * inv, dir.z * inv)
    } else {
        let inv = 1.0 / az;
        (if dir.z > 0.0 { 4i32 } else { 5 }, dir.x * inv, dir.y * inv)
    };

    let gx = (u * 0.5 + 0.5) * res;
    let gy = (v * 0.5 + 0.5) * res;
    let ix = gx.floor() as i32;
    let iy = gy.floor() as i32;
    let fseed = seed.wrapping_add((face as u32).wrapping_mul(0x9E37_79B1));
    let chance = hash2_i(ix, iy, fseed);
    if chance > density {
        return Vec3::ZERO;
    }

    let off = hash2_v2(ix, iy, fseed.wrapping_add(19));
    let dx = (gx - ix as f32) - lerp(0.18, 0.82, off.x);
    let dy = (gy - iy as f32) - lerp(0.18, 0.82, off.y);
    let d2 = dx * dx + dy * dy;
    let core = (-d2 * sharpness).exp();
    if core < 0.01 {
        return Vec3::ZERO;
    }

    // Sharp pinpoint stars; ultra-thin cross-glint only on rarest hero stars
    let mag_h = hash2_i(ix, iy, fseed.wrapping_add(47));
    let brightness = 0.16 + 0.84 * mag_h * mag_h * mag_h;
    let mut twinkle = core * core * brightness;
    if allow_spike && mag_h > 0.88 {
        let spike = ((-dy.abs() * 58.0 - dx.abs() * 14.0).exp()
            + (-dx.abs() * 58.0 - dy.abs() * 14.0).exp())
            * 0.16;
        twinkle += spike * (mag_h - 0.84) * 4.5;
    }

    let tint_h = hash2_i(ix, iy, fseed.wrapping_add(91));
    let col = if tint_h < 0.48 {
        Vec3::new(0.86, 0.90, 1.0) // cool distant white
    } else if tint_h < 0.80 {
        Vec3::new(0.58, 0.76, 1.0) // ice blue
    } else {
        Vec3::new(0.82, 0.62, 1.0) // pale violet
    };
    col * twinkle
}

fn gen_skybox(w: usize, h: usize, seed: u32, n_threads: usize) -> Vec<u8> {
    let m_dir = moon_dir();
    let m_right = Vec3::Y.cross(m_dir).normalize();
    let m_up = m_dir.cross(m_right).normalize();
    let moon_rad = 12.5_f32.to_radians();
    let sin_moon = moon_rad.sin();
    let craters = build_moon_craters(seed);
    let moon_sun = Vec3::new(-0.58, 0.44, 0.68).normalize();

    // Three organic diagonal rift axes framing the moon cleanly
    let rift1_n = Vec3::new(0.62, 0.71, 0.34).normalize();
    let rift2_n = Vec3::new(-0.55, 0.66, -0.51).normalize();
    let rift3_n = Vec3::new(0.24, -0.78, 0.58).normalize();

    parallel_rgb(w, h, n_threads, move |x, y, out| {
        let u = (x as f32 + 0.5) / w as f32;
        let v = (y as f32 + 0.5) / h as f32;
        let lon = (u - 0.5) * TAU;
        let lat = (0.5 - v) * PI;
        let cl = lat.cos();
        // Centered at -Z so hero camera looking along -Z sees u = 0.5 and moon slightly left
        let dir = Vec3::new(lon.sin() * cl, lat.sin(), -lon.cos() * cl);

        // 1. Ominous black-purple void abyss gradient (linear calibrated so sRGB stays ~0.012..0.030+)
        let up = smoothstep(-0.15, 0.72, dir.y);
        let horizon = (-(dir.y + 0.025).abs() * 7.8).exp();
        let back_glow = smoothstep(-0.6, 0.9, -dir.z) * 0.45 + 0.55;
        let mut sky = Vec3::new(0.0022, 0.0012, 0.0068)
            .lerp(Vec3::new(0.0005, 0.0003, 0.0019), up)
            + Vec3::new(0.013, 0.0045, 0.034) * (horizon * back_glow * 0.92);

        // Deep nadir abyss void
        let abyss_fade = smoothstep(0.0, -0.40, dir.y);
        sky = sky.lerp(Vec3::new(0.0011, 0.0006, 0.0032), abyss_fade * 0.78);

        // 2. High-contrast swirling violet / indigo / plum nebula wisps carved by dark dust lanes
        let warp = Vec3::new(
            fbm3(dir * 2.1 + Vec3::new(1.3, 4.7, 2.1), 3, seed),
            fbm3(dir * 2.1 + Vec3::new(6.1, 1.9, 8.3), 3, seed.wrapping_add(19)),
            fbm3(dir * 2.1 + Vec3::new(3.5, 7.2, 5.4), 3, seed.wrapping_add(37)),
        ) - Vec3::splat(0.5);

        let neb_pos = dir * 2.55 + warp * 1.65;
        let n_main = fbm3(neb_pos, 4, seed.wrapping_add(61));
        let n_detail = ridged3(dir * 4.8 + warp * 2.1, 3, seed.wrapping_add(107));
        let dust = fbm3(dir * 3.4 - warp * 1.25 + Vec3::splat(4.0), 3, seed.wrapping_add(151));

        // Sweeping tilted galactic band leaving vast deep-obsidian abyss pockets
        let band_d = (dir.dot(Vec3::new(0.32, 0.89, -0.32).normalize())).abs();
        let band = smoothstep(0.68, 0.04, band_d) * 0.82 + 0.18;
        let cloud_mask = smoothstep(0.47, 0.88, n_main) * band;
        let dust_cut = 1.0 - smoothstep(0.48, 0.76, dust) * 0.76;
        let filament = n_detail.powf(3.2) * band * smoothstep(0.38, 0.80, n_main);

        let indigo = Vec3::new(0.011, 0.005, 0.046);
        let violet = Vec3::new(0.052, 0.012, 0.105);
        let plum = Vec3::new(0.115, 0.018, 0.145);
        let magenta_fil = Vec3::new(0.24, 0.036, 0.28);
        sky += indigo * (cloud_mask * 0.95 * dust_cut);
        sky += violet * (cloud_mask * smoothstep(0.54, 0.90, n_main) * 1.05 * dust_cut);
        sky += plum * (filament * 0.78 * dust_cut);
        sky += magenta_fil * (n_detail.powf(6.2) * smoothstep(0.44, 0.86, n_main) * band * 0.88);

        // 3. Sharp organic electric magenta dimensional cracks / sky rifts
        let d_rift1 = (dir.dot(rift1_n) + (n_main - 0.5) * 0.17 + warp.x * 0.15).abs();
        let d_rift2 = (dir.dot(rift2_n) + (n_detail - 0.5) * 0.14 + warp.y * 0.16).abs();
        let d_rift3 = (dir.dot(rift3_n) + (n_main - 0.5) * 0.18 + warp.z * 0.13).abs();

        let seg1 = smoothstep(-0.15, 0.45, dir.dot(Vec3::new(-0.5, 0.25, -0.8).normalize()))
            * smoothstep(0.06, 0.30, dir.y);
        let seg2 = smoothstep(-0.1, 0.55, dir.dot(Vec3::new(0.75, 0.18, -0.62).normalize()))
            * smoothstep(-0.06, 0.26, dir.y);
        let seg3 = smoothstep(0.2, 0.75, dir.dot(Vec3::new(0.2, 0.1, 0.97).normalize()))
            * smoothstep(-0.18, 0.24, dir.y);

        let jag = ridged3(dir * 16.5 + warp * 2.5, 3, seed.wrapping_add(233));
        let rift_fn = |d: f32, mask: f32| -> (f32, f32) {
            let core = (-(d * 290.0)).exp() * smoothstep(0.42, 0.90, jag) * mask;
            let glow = (-(d * 48.0)).exp() * smoothstep(0.36, 0.86, jag) * mask;
            (core, glow)
        };
        let (c1, g1) = rift_fn(d_rift1, seg1);
        let (c2, g2) = rift_fn(d_rift2, seg2);
        let (c3, g3) = rift_fn(d_rift3, seg3 * 0.72);
        let r_core = (c1 + c2 + c3).min(1.4);
        let r_glow = (g1 + g2 + g3).min(1.0);
        sky += Vec3::new(0.19, 0.018, 0.28) * (r_glow * 0.48);
        sky += Vec3::new(0.88, 0.16, 0.92) * (r_core * 0.95);
        sky += Vec3::new(1.0, 0.58, 1.0) * (r_core * r_core * 0.32);

        // 4. Sparser, smaller, razor-sharp distant pinpoint starfield (no snow blobs)
        let neb_occ = 1.0 - saturate(cloud_mask * 0.55);
        let horizon_fade = smoothstep(-0.06, 0.14, dir.y);
        let mut stars = eval_star_layer(dir, 160.0, 0.24, 16.0, seed.wrapping_add(301), false) * 0.30;
        stars += eval_star_layer(dir, 96.0, 0.14, 34.0, seed.wrapping_add(409), false) * 0.58;
        stars += eval_star_layer(dir, 56.0, 0.055, 68.0, seed.wrapping_add(521), true) * 0.88;
        sky += stars * (0.25 + 0.75 * horizon_fade) * neb_occ;

        // 5. Colossal pale dead cratered moon centered cleanly at moon_dir()
        let cos_m = clamp(dir.dot(m_dir), -1.0, 1.0);
        let ang_m = cos_m.acos();
        if ang_m < 0.56 {
            // Subtle atmospheric halo & tight ice-lavender rim corona (no milky sky wash)
            let outside = (ang_m - moon_rad).max(0.0);
            let wide_halo = (-(outside * 11.5)).exp() * 0.042;
            let tight_corona = (-(outside * 44.0)).exp() * 0.135;
            let halo_col = Vec3::new(0.22, 0.18, 0.44) * wide_halo
                + Vec3::new(0.42, 0.38, 0.68) * tight_corona;
            sky += halo_col * (0.45 + 0.55 * horizon_fade);

            if ang_m <= moon_rad {
                let mx = dir.dot(m_right) / sin_moon;
                let my = dir.dot(m_up) / sin_moon;
                let r2 = mx * mx + my * my;
                if r2 <= 1.0 {
                    let mz = (1.0 - r2).max(0.0).sqrt();
                    let mn = Vec3::new(mx, my, mz).normalize();

                    // Deeper dark basalt mare basins + crisp cool ash-silver highlands
                    let mare_n = fbm3(mn * 2.35 + Vec3::new(1.4, -0.8, 2.2), 4, seed.wrapping_add(701));
                    let fine_n = fbm3(mn * 9.5 + Vec3::splat(3.1), 4, seed.wrapping_add(733));
                    let micro_n = fbm3(mn * 26.0, 3, seed.wrapping_add(769));
                    let mare_mask = smoothstep(0.43, 0.59, mare_n);

                    let mut albedo = Vec3::new(0.50, 0.50, 0.58)
                        .lerp(Vec3::new(0.14, 0.13, 0.21), mare_mask * 0.88);
                    albedo *= 0.78 + 0.30 * fine_n + 0.18 * (micro_n - 0.5);

                    // Multi-scale craters with crisp lit rims, deeper bowls & subtle ray ejecta
                    let mut n_pert = Vec3::ZERO;
                    let mut crater_ao = 1.0f32;
                    let mut ray_glow = 0.0f32;
                    for cr in &craters {
                        let d_vec = mn - cr.center;
                        let d = d_vec.length();
                        let r = cr.radius;
                        if d < r * 1.45 && d > 1e-5 {
                            let t = d / r;
                            let radial = d_vec * (1.0 / d);
                            if t < 1.0 {
                                let slope = (2.0 * t) * cr.depth * 3.1;
                                n_pert -= radial * slope;
                                crater_ao *= 1.0 - (1.0 - t * t) * cr.depth * 0.92;
                            }
                            let dr = t - 1.0;
                            let rim_exp = (-(dr * dr) / (0.015)).exp();
                            let rim_slope = -2.0 * dr / 0.015 * rim_exp * cr.rim * 0.22;
                            n_pert -= radial * rim_slope;
                            albedo *= 1.0 + rim_exp * cr.rim * 0.95;
                        }
                        if cr.ray_strength > 0.0 && d < r * 3.8 && d > r * 0.85 {
                            let t_ray = (d - r * 0.85) / (r * 2.95);
                            let angle_ray = d_vec.y.atan2(d_vec.x);
                            let streaks = ((angle_ray * 13.0).sin() * 0.5 + 0.5).powf(5.0)
                                * (0.4 + 0.6 * ((angle_ray * 7.0 + 1.2).cos() * 0.5 + 0.5));
                            ray_glow += streaks * (1.0 - t_ray) * (1.0 - t_ray) * cr.ray_strength;
                        }
                    }
                    albedo += Vec3::new(0.14, 0.14, 0.20) * ray_glow.min(0.32);

                    let mn_shaded = (mn + n_pert * 0.72).normalize();
                    // Peak linear kept ~0.58-0.63 (~0.78-0.81 sRGB) so craters stay razor-sharp under HDR bloom
                    let ndotl = mn_shaded.dot(moon_sun);
                    let lit = smoothstep(-0.34, 0.80, ndotl);
                    let earthshine = 0.095 + 0.055 * fine_n;
                    let shade = earthshine + lit * 0.76;

                    // Subtle cold ice-lavender limb glow
                    let limb = (1.0 - mz).powf(2.8);
                    let mut moon_col = albedo * (crater_ao * shade)
                        + Vec3::new(0.18, 0.16, 0.36) * (limb * 0.36);
                    moon_col = moon_col.lerp(Vec3::new(0.14, 0.08, 0.24), (1.0 - horizon_fade) * 0.35);

                    let edge_aa = smoothstep(moon_rad, moon_rad * 0.986, ang_m);
                    sky = sky.lerp(moon_col, edge_aa);
                }
            }
        }

        sky = soft_shoulder(sky);
        write_srgb_dither(out, sky, x, y, seed.wrapping_add(991));
    })
}

// ---------------------------------------------------------------------------
// 2. Seamless Dark Stratified Basalt Stone Albedo + Normal Map
// ---------------------------------------------------------------------------

#[inline(always)]
fn stone_height(u: f32, v: f32, seed: u32) -> (f32, f32, f32, f32) {
    // Two-stage heavy periodic domain warp to eliminate cobblestone/grid regularity
    let w1x = (p_fbm(u, v, 3, 3, 4, seed) - 0.5) * 0.28;
    let w1y = (p_fbm(u + 0.43, v + 0.29, 3, 3, 4, seed.wrapping_add(23)) - 0.5) * 0.24;
    let wu1 = u + w1x;
    let wv1 = v + w1y;

    let w2x = (p_fbm(wu1, wv1, 7, 7, 3, seed.wrapping_add(53)) - 0.5) * 0.11;
    let w2y = (p_fbm(wu1 + 0.19, wv1 + 0.61, 7, 7, 3, seed.wrapping_add(71)) - 0.5) * 0.10;
    let wu = wu1 + w2x;
    let wv = wv1 + w2y;

    // Organic horizontal basalt cliff stratification (stepped ledges warped heavily)
    let phase = (v + w1y * 0.55 + w2y * 0.35) * 7.0 * TAU;
    let strata_wave = phase.sin() * 0.5 + 0.5;
    let strata_fine = ((v + w1y * 0.35) * 18.0 * TAU + w1x * 9.0).sin() * 0.5 + 0.5;
    let strata = smoothstep(0.14, 0.86, strata_wave) * 0.68 + strata_fine * 0.32;

    // Multi-scale organic basalt rock & mineral grain
    let macro_n = p_fbm(wu, wv, 5, 5, 4, seed.wrapping_add(41));
    let med_n = p_fbm(u + w2x * 0.8, v + w2y * 0.8, 12, 10, 4, seed.wrapping_add(89));
    let grit = p_fbm(u, v, 32, 32, 3, seed.wrapping_add(113));

    // Irregular fault fissures: ridged noise + heavily warped, broken-continuity Voronoi seams
    let fault_n = 1.0 - (p_fbm(wu * 1.0, wv * 1.0, 6, 8, 4, seed.wrapping_add(197)) * 2.0 - 1.0).abs();
    let fault_line = smoothstep(0.84, 0.985, fault_n);

    let (_f1a, edge_a, cell_id) = p_voronoi(wu + 0.11, wv + 0.07, 4, 5, seed.wrapping_add(131));
    let (_f1b, edge_b, _id_b) = p_voronoi(wu - w2x * 1.2, wv + w2y * 1.1, 11, 13, seed.wrapping_add(173));
    // Mask cell boundaries organically so fissures break and terminate instead of tiling polygons
    let break_a = smoothstep(0.40, 0.74, p_fbm(u + w1x * 0.4, v + w1y * 0.4, 4, 4, 3, seed.wrapping_add(251)));
    let break_b = smoothstep(0.46, 0.80, p_fbm(u + 0.31, v + 0.67, 6, 6, 3, seed.wrapping_add(277)));
    let width_mod = 0.014 + 0.026 * med_n;

    let crack_a = (1.0 - smoothstep(0.0, width_mod, edge_a)) * break_a;
    let crack_b = (1.0 - smoothstep(0.0, width_mod * 0.72, edge_b)) * break_b * 0.62;
    let crack = fault_line.max(crack_a).max(crack_b);

    // Subtle chisel/ridge highlight along strata shelves and fault edges
    let shelf_hi = smoothstep(0.72, 0.92, strata_wave) * (0.4 + 0.6 * med_n);
    let edge_hi = (smoothstep(width_mod * 0.9, width_mod * 2.6, edge_a)
        * (1.0 - smoothstep(width_mod * 2.6, width_mod * 5.2, edge_a))
        * break_a)
        .max(shelf_hi * 0.55);

    let h = strata * 0.30
        + macro_n * 0.34
        + med_n * 0.22
        + grit * 0.14
        + (cell_id - 0.5) * 0.08
        - crack * 0.48
        + edge_hi * 0.08;
    (h, crack, strata, edge_hi)
}

fn gen_stone_pbr(size: usize, seed: u32, n_threads: usize) -> (Vec<u8>, Vec<u8>) {
    let mut heights = vec![0.0f32; size * size];
    let stride = size * 3;
    let mut albedo = vec![0u8; stride * size];
    let rows_per = size.div_ceil(n_threads.max(1)).max(1);

    std::thread::scope(|s| {
        let alb_chunks = albedo.chunks_mut(rows_per * stride);
        let h_chunks = heights.chunks_mut(rows_per * size);
        for (band, (ac, hc)) in alb_chunks.zip(h_chunks).enumerate() {
            let y0 = band * rows_per;
            s.spawn(move || {
                let inv = 1.0 / size as f32;
                for dy in 0..hc.len() / size {
                    let y = y0 + dy;
                    let v = (y as f32 + 0.5) * inv;
                    for x in 0..size {
                        let u = (x as f32 + 0.5) * inv;
                        let (h, crack, strata, edge_hi) = stone_height(u, v, seed);
                        hc[dy * size + x] = h;

                        let tint = p_fbm(u, v, 4, 4, 3, seed.wrapping_add(307));
                        let fleck = p_fbm(u, v, 28, 28, 2, seed.wrapping_add(353));
                        // Deep rich blue-charcoal basalt (linear -> ~0.15..0.29 sRGB)
                        let base = Vec3::new(0.020, 0.021, 0.036)
                            .lerp(Vec3::new(0.052, 0.049, 0.078), strata * 0.58 + tint * 0.42);
                        let grit_mod = 0.72 + 0.46 * saturate(h + 0.12) + 0.16 * (fleck - 0.5);
                        let mut col = base * grit_mod;
                        // Cool slate highlights on chipped strata lips
                        col += Vec3::new(0.028, 0.030, 0.052) * (edge_hi * 0.72);
                        // Deep dark organic fissures with whisper-subtle mineral indigo trace
                        col = col.lerp(Vec3::new(0.004, 0.003, 0.009), crack * 0.90);
                        if crack > 0.76 {
                            col += Vec3::new(0.014, 0.006, 0.032) * ((crack - 0.76) * 3.2 * tint);
                        }
                        write_srgb_dither(&mut ac[dy * stride + x * 3..dy * stride + x * 3 + 3], col, x, y, seed);
                    }
                }
            });
        }
    });

    // Derive exact seamless tangent-space normal map from stored heightfield
    let heights_ref = &heights;
    let normal = parallel_rgb(size, size, n_threads, move |x, y, out| {
        let xm = (x + size - 1) % size;
        let xp = (x + 1) % size;
        let ym = (y + size - 1) % size;
        let yp = (y + 1) % size;
        let strength = 6.8;
        let dx = (heights_ref[y * size + xp] - heights_ref[y * size + xm]) * strength;
        // Image row Y goes downward -> invert dy for standard tangent-space +Y up
        let dy = -(heights_ref[yp * size + x] - heights_ref[ym * size + x]) * strength;
        let n = Vec3::new(-dx, -dy, 1.0).normalize();
        write_rgb_direct(out, n * 0.5 + Vec3::splat(0.5));
    });

    (albedo, normal)
}

// ---------------------------------------------------------------------------
// 3. Void Blade Vertical Obsidian Rune Emission (512x1024)
// ---------------------------------------------------------------------------

#[inline(always)]
fn rune_glyph_dist(p: Vec2, glyph_idx: usize) -> f32 {
    // Symmetric elder-void runes defined inside [-1, 1] x [-1, 1]
    let px = Vec2::new(p.x.abs(), p.y);
    let mut d = sd_segment_2d(px, Vec2::new(0.0, -0.78), Vec2::new(0.0, 0.78));
    match glyph_idx % 6 {
        0 => {
            // Void Diamond Star
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.65), Vec2::new(0.46, 0.0)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.46, 0.0), Vec2::new(0.0, -0.65)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.22, 0.0), Vec2::new(0.58, 0.0)));
        }
        1 => {
            // Twin Ascending Chevrons
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.58), Vec2::new(0.52, 0.14)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.08), Vec2::new(0.48, -0.34)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.48, -0.34), Vec2::new(0.48, -0.62)));
        }
        2 => {
            // Crowned Spear Sigil
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.70), Vec2::new(0.44, 0.30)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.44, 0.30), Vec2::new(0.22, -0.25)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, -0.45), Vec2::new(0.46, -0.18)));
        }
        3 => {
            // Abyssal Hourglass
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.0), Vec2::new(0.50, 0.58)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.58), Vec2::new(0.50, 0.58)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.0), Vec2::new(0.50, -0.58)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, -0.58), Vec2::new(0.50, -0.58)));
        }
        4 => {
            // Winged Rift Cross
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.25), Vec2::new(0.56, 0.45)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.56, 0.45), Vec2::new(0.32, 0.0)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, -0.22), Vec2::new(0.38, -0.58)));
        }
        _ => {
            // Split Eye Rune
            d = d.min(sd_segment_2d(px, Vec2::new(0.0, 0.62), Vec2::new(0.42, 0.16)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.42, 0.16), Vec2::new(0.42, -0.16)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.42, -0.16), Vec2::new(0.0, -0.62)));
            d = d.min(sd_segment_2d(px, Vec2::new(0.18, 0.0), Vec2::new(0.42, 0.0)));
        }
    }
    d
}

fn gen_blade_rune_emission(w: usize, h: usize, seed: u32, n_threads: usize) -> Vec<u8> {
    parallel_rgb(w, h, n_threads, move |x, y, out| {
        let u = (x as f32 + 0.5) / w as f32;
        let v = (y as f32 + 0.5) / h as f32;
        let sx = (u - 0.5) * 2.0; // [-1, 1]
        let ax = sx.abs();

        // Clean obsidian outer border fade
        let blade_mask = smoothstep(0.86, 0.52, ax) * smoothstep(0.01, 0.06, v) * smoothstep(0.99, 0.94, v);
        if blade_mask <= 0.001 {
            out[0] = 0;
            out[1] = 0;
            out[2] = 0;
            return;
        }

        // Deep central fuller channel & twin razor border rails
        let fuller_glow = (-(ax * 5.2) * (ax * 5.2)).exp() * 0.65;
        let rail_d = (ax - 0.215).abs();
        let rail_core = (-(rail_d * 95.0) * (rail_d * 95.0)).exp();
        let rail_halo = (-(rail_d * 24.0)).exp() * 0.35;

        // 9 crisp symmetrical elder-void glyph runes running down the vertical spine
        let mut glyph_core = 0.0f32;
        let mut glyph_halo = 0.0f32;
        let rune_count = 9.0f32;
        let rv = (v - 0.07) / 0.86 * rune_count;
        if rv >= 0.0 && rv < rune_count {
            let idx = rv.floor() as usize;
            let lv = (rv - idx as f32) * 2.0 - 1.0;
            let lp = Vec2::new(sx / 0.17, lv / 0.78);
            if lp.x.abs() < 1.35 && lp.y.abs() < 1.25 {
                let d = rune_glyph_dist(lp, idx + (seed as usize & 3));
                glyph_core = smoothstep(0.11, 0.045, d);
                glyph_halo = (-(d * 6.5)).exp() * 0.75;
            }
        }

        // Symmetric hairline fracture veins radiating outward from central fuller
        let crack_n1 = ridged3(Vec3::new(ax * 6.5, v * 12.0, 1.3), 4, seed);
        let crack_n2 = ridged3(Vec3::new(ax * 13.0, v * 22.0 + crack_n1 * 1.4, 4.7), 3, seed.wrapping_add(41));
        let vein_reach = smoothstep(0.76, 0.14, ax);
        let vein_line = (crack_n1 * 0.55 + crack_n2 * 0.45).powf(8.5) * vein_reach * 2.2;
        let vein_soft = (crack_n1 * crack_n2).powf(3.2) * vein_reach * 0.75;

        // Subtle pulse envelope along blade length
        let env = 0.78 + 0.22 * (1.0 - (v - 0.44).abs() * 1.7).max(0.0);

        let violet = Vec3::new(0.46, 0.10, 0.88);
        let magenta = Vec3::new(0.92, 0.28, 1.0);
        let hot_core = Vec3::new(1.0, 0.86, 1.0);

        let mut col = violet * (fuller_glow * 0.85 + rail_halo + glyph_halo * 0.82 + vein_soft);
        col += magenta * (rail_core * 0.72 + glyph_core * 0.90 + vein_line * 0.95);
        col += hot_core * (glyph_core * 0.75 + (rail_core * 0.35).min(0.4) + (vein_line * 0.45).min(0.55));
        col *= blade_mask * env;

        write_srgb_dither(out, soft_shoulder(col), x, y, seed.wrapping_add(73));
    })
}

// ---------------------------------------------------------------------------
// 4. Cracked Stone Altar Circular Emissive Map (512x512)
// ---------------------------------------------------------------------------

struct AltarCrackRay {
    angle: f32,
    width: f32,
    reach: f32,
    freq: f32,
    phase: f32,
    intensity: f32,
}

fn gen_altar_emission(size: usize, seed: u32, n_threads: usize) -> Vec<u8> {
    let mut rng = Rng::new(seed ^ 0xA17A_8000);
    let mut rays = Vec::with_capacity(28);
    // 12 major jagged fracture cracks
    for i in 0..12 {
        rays.push(AltarCrackRay {
            angle: (i as f32 / 12.0) * TAU + rng.range(-0.14, 0.14),
            width: rng.range(0.011, 0.022),
            reach: rng.range(0.42, 0.49),
            freq: rng.range(10.0, 18.0),
            phase: rng.range(0.0, TAU),
            intensity: rng.range(0.85, 1.2),
        });
    }
    // 16 secondary hairline fractures
    for _ in 0..16 {
        rays.push(AltarCrackRay {
            angle: rng.range(0.0, TAU),
            width: rng.range(0.005, 0.010),
            reach: rng.range(0.24, 0.45),
            freq: rng.range(14.0, 26.0),
            phase: rng.range(0.0, TAU),
            intensity: rng.range(0.45, 0.85),
        });
    }

    parallel_rgb(size, size, n_threads, move |x, y, out| {
        let px = (x as f32 + 0.5) / size as f32 - 0.5;
        let py = (y as f32 + 0.5) / size as f32 - 0.5;
        let r = (px * px + py * py).sqrt();
        if r > 0.495 {
            out[0] = 0;
            out[1] = 0;
            out[2] = 0;
            return;
        }
        let ang = py.atan2(px);
        let dir = Vec2::new(px, py) * (1.0 / r.max(1e-5));
        let outer_fade = smoothstep(0.49, 0.41, r);

        // Central shattered impact core where the Void Blade plunges into stone
        let core_wobble = ridged3(Vec3::new(dir.x * 2.2, dir.y * 2.2, r * 3.0), 3, seed);
        let core_r = r + (core_wobble - 0.5) * 0.04;
        let impact_core = (-(core_r * 13.5) * (core_r * 13.5)).exp() * 1.45;
        let impact_halo = (-(r * 5.2)).exp() * 0.85;

        // Radiating jagged energy fracture cracks
        let mut crack_core = 0.0f32;
        let mut crack_glow = 0.0f32;
        for ray in &rays {
            let ca = ray.angle.cos();
            let sa = ray.angle.sin();
            let along = px * ca + py * sa;
            if along > 0.0 && along < ray.reach {
                let perp = -px * sa + py * ca;
                let wiggle = (along * ray.freq + ray.phase).sin() * 0.016
                    + (along * ray.freq * 2.3 + ray.phase * 1.7).sin() * 0.008;
                let d = (perp - wiggle).abs();
                let t = along / ray.reach;
                let w_loc = ray.width * (1.15 - t * 0.65);
                let fade = (1.0 - t * t) * ray.intensity;
                crack_core = crack_core.max(smoothstep(w_loc, w_loc * 0.25, d) * fade);
                crack_glow += (-(d / (w_loc * 3.2))).exp() * fade * 0.36;
            }
        }

        // Secondary Voronoi fracture web
        let web_n = ridged3(Vec3::new(px * 15.0, py * 15.0, 2.5), 3, seed.wrapping_add(113));
        let web = web_n.powf(7.5) * smoothstep(0.47, 0.14, r) * 0.9;

        // 3 concentric carved elder rune rings
        let chip = p_fbm(px + 0.5, py + 0.5, 10, 10, 3, seed.wrapping_add(211));
        let intact = smoothstep(0.24, 0.42, chip);
        let ring = |rad: f32, half_w: f32| smoothstep(half_w, half_w * 0.28, (r - rad).abs());

        let r1 = ring(0.205, 0.0065) + ring(0.248, 0.0055);
        let r2 = ring(0.332, 0.0060) + ring(0.376, 0.0055);
        let r3 = ring(0.436, 0.0050) + ring(0.458, 0.0040);

        // Crisp repeating geometric glyph ticks inside ring 1 and ring 2
        let mut ring_glyph = 0.0f32;
        if r > 0.208 && r < 0.246 {
            let seg = ((ang + PI) / TAU * 16.0).fract() * 2.0 - 1.0;
            let lr = (r - 0.227) / 0.017;
            let d = rune_glyph_dist(Vec2::new(seg * 1.15, lr * 0.95), ((ang + PI) / TAU * 16.0) as usize);
            ring_glyph = ring_glyph.max(smoothstep(0.22, 0.09, d));
        }
        if r > 0.335 && r < 0.373 {
            let seg = ((ang + PI) / TAU * 24.0).fract() * 2.0 - 1.0;
            let lr = (r - 0.354) / 0.017;
            let d = rune_glyph_dist(Vec2::new(seg * 1.2, lr * 0.95), ((ang + PI) / TAU * 24.0) as usize + 2);
            ring_glyph = ring_glyph.max(smoothstep(0.24, 0.10, d));
        }
        if r > 0.439 && r < 0.455 {
            let tick = ((ang + PI) / TAU * 48.0).fract();
            ring_glyph = ring_glyph.max(smoothstep(0.22, 0.06, (tick - 0.5).abs()) * 0.72);
        }

        let rings = (r1 + r2 + r3 + ring_glyph * 1.1).min(1.5) * (0.45 + 0.55 * intact);

        let violet = Vec3::new(0.44, 0.09, 0.86);
        let magenta = Vec3::new(0.92, 0.26, 1.0);
        let white_vio = Vec3::new(1.0, 0.84, 1.0);

        let mut col = violet * (impact_halo * 0.65 + crack_glow * 0.75 + web * 0.55 + rings * 0.42);
        col += magenta * (crack_core * 0.95 + rings * 0.72 + web * 0.65 + impact_core * 0.75);
        col += white_vio * (impact_core * 0.65 + crack_core * 0.48 + ring_glyph * intact * 0.35);
        col *= outer_fade;

        write_srgb_dither(out, soft_shoulder(col), x, y, seed.wrapping_add(311));
    })
}

// ---------------------------------------------------------------------------
// 5. Forged Damascus Chain Iron Albedo + Normal + Etched Rune Emission (512x256)
// ---------------------------------------------------------------------------

struct ChainSample {
    height: f32,
    damascus: f32,
    peen: f32,
    pit: f32,
    bevel_hi: f32,
    collar: f32,
    seam_groove: f32,
    rivet: f32,
    rune_core: f32,
    rune_halo: f32,
    rail_core: f32,
    rail_halo: f32,
}

#[inline(always)]
fn sample_chain(u: f32, v: f32, seed: u32) -> ChainSample {
    // Periodic hammer-peen dimples & Damascus folded-steel lamellar grain
    let warp_u = (p_fbm(u, v, 6, 3, 3, seed.wrapping_add(11)) - 0.5) * 0.14;
    let warp_v = (p_fbm(u + 0.33, v + 0.17, 6, 3, 3, seed.wrapping_add(29)) - 0.5) * 0.18;
    let dam_phase = (u + warp_u) * 8.0 * TAU + (v + warp_v) * 2.0 * TAU;
    let dam_fine = ((u + warp_u * 0.7) * 22.0 * TAU - (v + warp_v * 0.8) * 4.0 * TAU).sin() * 0.5 + 0.5;
    let damascus = (dam_phase.sin() * 0.5 + 0.5) * 0.65 + dam_fine * 0.35;

    let (f1, edge, _cid) = p_voronoi(u, v, 14, 7, seed);
    let (f1s, _edges, _cids) = p_voronoi(u + 0.13, v + 0.27, 26, 13, seed.wrapping_add(53));
    let peen = smoothstep(0.0, 0.72, f1) * 0.65 + smoothstep(0.0, 0.75, f1s) * 0.35;
    let peen_rim = smoothstep(0.0, 0.14, edge);

    let pit_n = p_fbm(u, v, 24, 12, 3, seed.wrapping_add(79));
    let pit = smoothstep(0.66, 0.88, pit_n);
    let slag_n = p_fbm(u + 0.21, v + 0.41, 10, 5, 3, seed.wrapping_add(109));

    // Riveted seam collar bands at u = 0.0 / 0.5 (periodic wrap across tile edges)
    let du0 = u.min(1.0 - u);
    let du5 = (u - 0.5).abs();
    let du_collar = du0.min(du5);
    let collar = smoothstep(0.058, 0.048, du_collar);
    let collar_bevel = smoothstep(0.044, 0.052, du_collar) * (1.0 - smoothstep(0.052, 0.062, du_collar));
    let seam_groove = 1.0 - smoothstep(0.0, 0.008, du_collar);

    // 4 forged hemispherical rivets evenly spaced around each collar band
    let mut rivet = 0.0f32;
    if du_collar < 0.046 {
        let rv_local = (v * 4.0).fract() - 0.5;
        let rx = (du_collar - 0.026) / 0.015;
        let ry = rv_local / 0.16;
        let rd2 = rx * rx + ry * ry;
        if rd2 < 1.0 {
            rivet = (1.0 - rd2).sqrt();
        }
    }

    // Beveled iron link ridges along outer crown & double flank rails
    let crown = ((v * TAU).cos() * 0.5 + 0.5).powf(2.4);
    let d_rail = (v - 0.12)
        .abs()
        .min((v - 0.38).abs())
        .min((v - 0.62).abs())
        .min((v - 0.88).abs());
    let rail_lip = smoothstep(0.032, 0.014, (d_rail - 0.018).abs()) * (1.0 - collar);
    let rail_groove = (1.0 - smoothstep(0.0, 0.013, d_rail)) * (1.0 - collar);

    // Recessed carved elder-void runes on both outer flanks (3 glyphs per span between collars)
    let d_band1 = (v - 0.25).abs();
    let d_band2 = (v - 0.75).abs();
    let d_band = d_band1.min(d_band2);
    let sv = if d_band1 < d_band2 { (v - 0.25) / 0.088 } else { (v - 0.75) / 0.088 };

    let span_u = if u < 0.5 { u } else { u - 0.5 };
    let mut rune_core = 0.0f32;
    let mut rune_halo = 0.0f32;
    let mut rune_carve = 0.0f32;
    if d_band < 0.125 && span_u > 0.075 && span_u < 0.425 {
        let local_s = (span_u - 0.075) / 0.35 * 3.0;
        let sub_idx = local_s.floor() as usize;
        let half_idx = if u < 0.5 { 0usize } else { 3usize };
        let lu = local_s.fract() * 2.0 - 1.0;
        if lu.abs() < 0.88 {
            let d = rune_glyph_dist(Vec2::new(sv * 0.96, lu * 1.08), half_idx + sub_idx + (seed as usize & 3));
            rune_core = smoothstep(0.115, 0.048, d);
            rune_halo = (-(d * 10.5)).exp() * 0.48;
            rune_carve = smoothstep(0.18, 0.06, d);
        }
    }

    // Crisp hairline glowing rails inlaid inside beveled grooves (broken cleanly by riveted collars)
    let rail_core = (-(d_rail * 115.0) * (d_rail * 115.0)).exp() * (1.0 - collar);
    let rail_halo = (-(d_rail * 34.0)).exp() * 0.42 * (1.0 - collar);

    let bevel_hi = (crown * 0.55 + collar_bevel * 1.1 + rail_lip * 0.65 + rivet * 0.95).min(1.4);
    let height = peen * 0.24 * peen_rim
        + damascus * 0.10
        + slag_n * 0.06
        - pit * 0.24
        + crown * 0.14
        + collar * 0.32
        + collar_bevel * 0.14
        - seam_groove * 0.30
        + rivet * 0.36
        + rail_lip * 0.10
        - rail_groove * 0.26
        - rune_carve * 0.46;

    ChainSample {
        height,
        damascus,
        peen,
        pit,
        bevel_hi,
        collar,
        seam_groove,
        rivet,
        rune_core,
        rune_halo,
        rail_core,
        rail_halo,
    }
}

fn gen_chain_textures(w: usize, h: usize, seed: u32, n_threads: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut heights = vec![0.0f32; w * h];
    let stride = w * 3;
    let mut albedo = vec![0u8; stride * h];
    let mut emission = vec![0u8; stride * h];
    let rows_per = h.div_ceil(n_threads.max(1)).max(1);

    std::thread::scope(|s| {
        let alb_chunks = albedo.chunks_mut(rows_per * stride);
        let em_chunks = emission.chunks_mut(rows_per * stride);
        let h_chunks = heights.chunks_mut(rows_per * w);
        for (band, ((ac, ec), hc)) in alb_chunks.zip(em_chunks).zip(h_chunks).enumerate() {
            let y0 = band * rows_per;
            s.spawn(move || {
                let inv_w = 1.0 / w as f32;
                let inv_h = 1.0 / h as f32;
                for dy in 0..hc.len() / w {
                    let y = y0 + dy;
                    let v = (y as f32 + 0.5) * inv_h;
                    for x in 0..w {
                        let u = (x as f32 + 0.5) * inv_w;
                        let cs = sample_chain(u, v, seed);
                        hc[dy * w + x] = cs.height;

                        // Dark forged black iron with cool Damascus steel shimmer & burnished bevel edges
                        let iron_soot = Vec3::new(0.011, 0.011, 0.018);
                        let iron_dam = Vec3::new(0.036, 0.038, 0.058);
                        let iron_hi = Vec3::new(0.088, 0.094, 0.132);
                        let mut col = iron_soot.lerp(iron_dam, cs.damascus * 0.52 + cs.peen * 0.48);
                        col = col.lerp(iron_hi, saturate(cs.bevel_hi * 0.48 + cs.collar * 0.16 + cs.rivet * 0.35));
                        col = col.lerp(Vec3::new(0.004, 0.003, 0.008), saturate(cs.pit * 0.78 + cs.seam_groove * 0.85));
                        write_srgb_dither(&mut ac[dy * stride + x * 3..dy * stride + x * 3 + 3], col, x, y, seed.wrapping_add(149));

                        // Razor-sharp carved elder-void glowing runes & hairline edge bevel rails
                        let pulse = 0.76 + 0.24 * ((u * 6.0 * TAU).cos() * 0.5 + 0.5);
                        let violet = Vec3::new(0.38, 0.06, 0.80);
                        let magenta = Vec3::new(0.90, 0.24, 1.0);
                        let hot = Vec3::new(1.0, 0.86, 1.0);
                        let em = violet * (cs.rune_halo * 0.85 + cs.rail_halo * pulse)
                            + magenta * (cs.rune_core * 0.96 + cs.rail_core * 0.78 * pulse)
                            + hot * (cs.rune_core * 0.68 + cs.rail_core * 0.32 * pulse);
                        write_srgb_dither(
                            &mut ec[dy * stride + x * 3..dy * stride + x * 3 + 3],
                            soft_shoulder(em),
                            x,
                            y,
                            seed.wrapping_add(223),
                        );
                    }
                }
            });
        }
    });

    // Seamless tangent-space normal map derived from the exact forged iron + rune groove heightfield
    let heights_ref = &heights;
    let normal = parallel_rgb(w, h, n_threads, move |x, y, out| {
        let xm = (x + w - 1) % w;
        let xp = (x + 1) % w;
        let ym = (y + h - 1) % h;
        let yp = (y + 1) % h;
        let strength = 9.0;
        let dx = (heights_ref[y * w + xp] - heights_ref[y * w + xm]) * strength;
        let dy = -(heights_ref[yp * w + x] - heights_ref[ym * w + x]) * strength;
        let n = Vec3::new(-dx, -dy, 1.0).normalize();
        write_rgb_direct(out, n * 0.5 + Vec3::splat(0.5));
    });

    (albedo, normal, emission)
}

// ---------------------------------------------------------------------------
// 6. Gothic Pointed Lancet Arch Stained-Glass Castle Window Emission (256x512)
// ---------------------------------------------------------------------------

#[inline(always)]
fn lancet_arch_sdf(p: Vec2, aspect: f32) -> f32 {
    // p in [-0.5, 0.5] x [0, 1] (top y=0, bottom y=1); aspect = h / w (2.0 for 256x512).
    // Isotropic pointed gothic arch: spring line at y=0.38, half-width W=0.38, sharp apex at y=0.06.
    let ax = p.x.abs();
    let spring_y = 0.38;
    let half_w = 0.38;
    if p.y >= spring_y {
        let dx = ax - half_w;
        let dy = (p.y - 0.93) * aspect;
        dx.max(dy) / aspect
    } else {
        let rise_iso = (spring_y - 0.06) * aspect; // 0.64
        let c = (rise_iso * rise_iso - half_w * half_w) / (2.0 * half_w);
        let r = half_w + c;
        let dy_iso = (p.y - spring_y) * aspect;
        (Vec2::new(ax + c, dy_iso).length() - r) / aspect
    }
}

fn gen_castle_window_emission(w: usize, h: usize, seed: u32, n_threads: usize) -> Vec<u8> {
    let aspect = h as f32 / w as f32;
    parallel_rgb(w, h, n_threads, move |x, y, out| {
        let u = (x as f32 + 0.5) / w as f32;
        let v = (y as f32 + 0.5) / h as f32;
        let p = Vec2::new(u - 0.5, v);
        let d_arch = lancet_arch_sdf(p, aspect);

        if d_arch > 0.02 {
            out[0] = 0;
            out[1] = 0;
            out[2] = 0;
            return;
        }

        // Aspect-corrected coords for round rose trefoil medallion nestled inside arch apex
        let rose_c = Vec2::new(0.0, 0.255);
        let rp = Vec2::new(p.x, (p.y - rose_c.y) * aspect);
        let rr = rp.length();
        let ra = rp.y.atan2(rp.x);

        let outer_frame = smoothstep(-0.008, 0.004, d_arch);
        // Vertical dark stone mullions splitting the lancet window
        let mut tracery = outer_frame;
        if v > 0.36 && v < 0.94 {
            let m_center = smoothstep(0.020, 0.011, p.x.abs());
            let m_side = smoothstep(0.015, 0.008, (p.x.abs() - 0.19).abs()) * smoothstep(0.32, 0.40, v);
            tracery = tracery.max(m_center).max(m_side);
            // Horizontal stone transoms
            let t1 = smoothstep(0.012, 0.006, (v - 0.38).abs());
            let t2 = smoothstep(0.010, 0.005, (v - 0.57).abs());
            let t3 = smoothstep(0.010, 0.005, (v - 0.76).abs());
            tracery = tracery.max(t1).max(t2).max(t3);
        }

        // Sub-arches under the main lancet apex
        if v > 0.27 && v < 0.40 {
            let sub_x = (p.x.abs() - 0.19).abs();
            let sub_d = (Vec2::new(sub_x, (v - 0.38) * aspect).length() - 0.185).abs();
            tracery = tracery.max(smoothstep(0.016, 0.008, sub_d));
        }

        // Ornate rose trefoil / hexafoil tracery at apex
        let rose_ring = smoothstep(0.022, 0.011, (rr - 0.155).abs());
        let rose_inner = smoothstep(0.016, 0.008, (rr - 0.064).abs());
        let spoke_mod = ((ra * 3.0).sin()).abs();
        let rose_spokes = smoothstep(0.18, 0.06, spoke_mod) * smoothstep(0.155, 0.135, rr);
        tracery = tracery.max(rose_ring).max(rose_inner).max(rose_spokes * 0.9);

        // Delicate diamond lead-came lattice in stained glass panes
        let du = (u * 14.0 + v * 28.0).fract() - 0.5;
        let dv = (u * 14.0 - v * 28.0).fract() - 0.5;
        let lead = smoothstep(0.08, 0.02, (du.abs() - 0.48).abs().min((dv.abs() - 0.48).abs()))
            * if rr < 0.16 { 0.0 } else { 0.52 };
        tracery = tracery.max(lead);

        // Subtle stained glass cell variation
        let cell_id = hash2_i((u * 14.0 + v * 28.0).floor() as i32, (u * 14.0 - v * 28.0).floor() as i32, seed);
        let glass_var = 0.78 + 0.36 * cell_id;

        // Warm arcane candle/hearth interior glow brightest in middle lancet and rose apex
        let hearth = (-(Vec2::new(p.x * 1.4, (v - 0.60) * 1.6)).length_sq() * 3.8).exp();
        let rose_bloom = (-(rr * rr) * 32.0).exp() * 1.15;
        let grad = smoothstep(0.95, 0.20, v) * 0.45 + 0.55;
        let edge_ao = smoothstep(0.0, -0.10, d_arch);

        let deep_plum = Vec3::new(0.28, 0.05, 0.48);
        let amethyst = Vec3::new(0.76, 0.22, 0.98);
        let rose_hot = Vec3::new(1.0, 0.74, 1.0);

        let mut glass = deep_plum.lerp(amethyst, clamp(grad * 0.62 + hearth * 0.55, 0.0, 1.0)) * glass_var;
        glass += rose_hot * (hearth * 0.52 + rose_bloom * 0.85);
        glass *= 0.45 + 0.55 * edge_ao;

        let open = 1.0 - saturate(tracery);
        // Whisper-faint stone inner bounce on arch rim
        let bounce = smoothstep(-0.04, 0.0, d_arch) * (1.0 - smoothstep(0.0, 0.02, d_arch)) * 0.14;
        let col = glass * open + amethyst * bounce;
        write_srgb_dither(out, soft_shoulder(col), x, y, seed.wrapping_add(401));
    })
}

// ---------------------------------------------------------------------------
// 7. Architectural Top-Down Tactical Archipelago Blueprint Map (1024x1024)
// ---------------------------------------------------------------------------

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<f32>,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self { w, h, rgb: vec![0.0; w * h * 3] }
    }

    #[inline(always)]
    fn blend_px(&mut self, x: i32, y: i32, col: Vec3, alpha: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || alpha <= 0.001 {
            return;
        }
        let a = saturate(alpha);
        let i = (y as usize * self.w + x as usize) * 3;
        self.rgb[i] = lerp(self.rgb[i], col.x, a);
        self.rgb[i + 1] = lerp(self.rgb[i + 1], col.y, a);
        self.rgb[i + 2] = lerp(self.rgb[i + 2], col.z, a);
    }

    #[inline(always)]
    fn add_px(&mut self, x: i32, y: i32, col: Vec3, alpha: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || alpha <= 0.001 {
            return;
        }
        let i = (y as usize * self.w + x as usize) * 3;
        self.rgb[i] += col.x * alpha;
        self.rgb[i + 1] += col.y * alpha;
        self.rgb[i + 2] += col.z * alpha;
    }

    fn draw_line(&mut self, a: Vec2, b: Vec2, width: f32, col: Vec3, alpha: f32, dash: Option<(f32, f32)>) {
        let pad = width + 2.0;
        let x0 = (a.x.min(b.x) - pad).floor().max(0.0) as i32;
        let x1 = (a.x.max(b.x) + pad).ceil().min((self.w - 1) as f32) as i32;
        let y0 = (a.y.min(b.y) - pad).floor().max(0.0) as i32;
        let y1 = (a.y.max(b.y) + pad).ceil().min((self.h - 1) as f32) as i32;
        let ba = b - a;
        let len2 = ba.length_sq().max(1e-6);
        let len = len2.sqrt();
        let hw = width * 0.5;

        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let pa = p - a;
                let t = saturate(pa.dot(ba) / len2);
                if let Some((on, period)) = dash {
                    if ((t * len) % period) > on {
                        continue;
                    }
                }
                let d = (pa - ba * t).length();
                let cov = smoothstep(hw + 0.9, (hw - 0.5).max(0.0), d);
                if cov > 0.002 {
                    self.blend_px(x, y, col, cov * alpha);
                }
            }
        }
    }

    fn draw_circle_ring(&mut self, c: Vec2, r: f32, width: f32, col: Vec3, alpha: f32, dash_count: usize) {
        let pad = r + width + 2.0;
        let x0 = (c.x - pad).floor().max(0.0) as i32;
        let x1 = (c.x + pad).ceil().min((self.w - 1) as f32) as i32;
        let y0 = (c.y - pad).floor().max(0.0) as i32;
        let y1 = (c.y + pad).ceil().min((self.h - 1) as f32) as i32;
        let hw = width * 0.5;

        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c.x;
                let dy = y as f32 + 0.5 - c.y;
                let d = ((dx * dx + dy * dy).sqrt() - r).abs();
                if d > hw + 1.0 {
                    continue;
                }
                if dash_count > 0 {
                    let ang = dy.atan2(dx) + PI;
                    if ((ang / TAU) * dash_count as f32).fract() > 0.52 {
                        continue;
                    }
                }
                let cov = smoothstep(hw + 0.9, (hw - 0.45).max(0.0), d);
                self.blend_px(x, y, col, cov * alpha);
            }
        }
    }

    fn draw_glow(&mut self, c: Vec2, r: f32, col: Vec3, strength: f32) {
        let x0 = (c.x - r).floor().max(0.0) as i32;
        let x1 = (c.x + r).ceil().min((self.w - 1) as f32) as i32;
        let y0 = (c.y - r).floor().max(0.0) as i32;
        let y1 = (c.y + r).ceil().min((self.h - 1) as f32) as i32;
        let inv_r = 1.0 / r.max(1.0);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = (x as f32 + 0.5 - c.x) * inv_r;
                let dy = (y as f32 + 0.5 - c.y) * inv_r;
                let d2 = dx * dx + dy * dy;
                if d2 < 1.0 {
                    let g = (1.0 - d2).powf(2.4) * strength;
                    self.add_px(x, y, col, g);
                }
            }
        }
    }

    fn draw_filled_disc(&mut self, c: Vec2, r: f32, col: Vec3, alpha: f32) {
        let pad = r + 1.5;
        let x0 = (c.x - pad).floor().max(0.0) as i32;
        let x1 = (c.x + pad).ceil().min((self.w - 1) as f32) as i32;
        let y0 = (c.y - pad).floor().max(0.0) as i32;
        let y1 = (c.y + pad).ceil().min((self.h - 1) as f32) as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c.x;
                let dy = y as f32 + 0.5 - c.y;
                let d = (dx * dx + dy * dy).sqrt();
                let cov = smoothstep(r + 0.9, r - 0.6, d);
                if cov > 0.002 {
                    self.blend_px(x, y, col, cov * alpha);
                }
            }
        }
    }

    fn draw_rock_island(
        &mut self,
        c: Vec2,
        r: f32,
        fill: Vec3,
        rim: Vec3,
        seed: u32,
        is_castle: bool,
    ) {
        let pad = r * 1.48 + 4.0;
        let x0 = (c.x - pad).floor().max(0.0) as i32;
        let x1 = (c.x + pad).ceil().min((self.w - 1) as f32) as i32;
        let y0 = (c.y - pad).floor().max(0.0) as i32;
        let y1 = (c.y + pad).ceil().min((self.h - 1) as f32) as i32;
        let a1 = hash_u32(seed) as f32 / u32::MAX as f32 * TAU;
        let a2 = hash_u32(seed.wrapping_add(17)) as f32 / u32::MAX as f32 * TAU;
        let stretch_x = if is_castle { 1.05 } else { 1.06 };
        let stretch_y = if is_castle { 0.84 } else { 0.92 };
        let jag_amp = if is_castle { 0.55 } else { 1.0 };

        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = (x as f32 + 0.5 - c.x) / stretch_x;
                let dy = (y as f32 + 0.5 - c.y) / stretch_y;
                let dist = (dx * dx + dy * dy).sqrt();
                let ang = dy.atan2(dx);
                let jag = 1.0
                    + (0.14 * (ang * 3.0 + a1).sin()
                        + 0.10 * (ang * 5.0 + a2).cos()
                        + 0.06 * (ang * 9.0 - a1).sin())
                        * jag_amp;
                let rad = r * jag;
                let sdf = dist - rad;
                if sdf > 4.0 {
                    continue;
                }
                if sdf > 0.0 {
                    // Subtle outer drop shadow halo
                    let sh = (1.0 - sdf / 4.0) * 0.25;
                    self.blend_px(x, y, Vec3::new(0.008, 0.004, 0.018), sh);
                } else {
                    // Inside island rocky plateau with subtle bevelled rim & strata shade
                    let inner_cov = smoothstep(0.6, -1.0, sdf);
                    let shelf = smoothstep(-rad * 0.72, -rad * 0.22, sdf);
                    let rock = fill * (0.72 + 0.34 * (1.0 - shelf));
                    self.blend_px(x, y, rock, inner_cov * 0.94);
                    // Crisp edge highlight rim
                    let edge = smoothstep(-3.0, -1.0, sdf) * smoothstep(0.4, -0.8, sdf);
                    self.blend_px(x, y, rim, edge * 0.95);
                }
            }
        }
    }
}

fn draw_chain_styled(canvas: &mut Canvas, ch: &ChainInfo, to_px: impl Fn(Vec3) -> Vec2) {
    let a = to_px(ch.start);
    let b = to_px(ch.end);
    match ch.kind {
        "parallel" => {
            let d = (b - a).normalize();
            let perp = Vec2::new(-d.y, d.x) * 2.4;
            canvas.draw_line(a, b, 6.2, Vec3::new(0.46, 0.24, 0.82), 0.22, None);
            canvas.draw_line(a + perp, b + perp, 2.2, Vec3::new(0.84, 0.78, 1.0), 0.95, None);
            canvas.draw_line(a - perp, b - perp, 2.2, Vec3::new(0.72, 0.56, 0.98), 0.92, None);
            // Cross-rivet link ticks
            let len = (b - a).length();
            let steps = (len / 14.0).max(3.0) as usize;
            for i in 1..steps {
                let p = a + (b - a) * (i as f32 / steps as f32);
                canvas.draw_line(p - perp * 1.1, p + perp * 1.1, 1.1, Vec3::new(0.65, 0.44, 0.94), 0.55, None);
            }
        }
        "taut" => {
            canvas.draw_line(a, b, 2.0, Vec3::new(0.68, 0.46, 0.98), 0.88, None);
        }
        "sag" => {
            canvas.draw_line(a, b, 2.2, Vec3::new(0.50, 0.52, 0.95), 0.78, Some((9.0, 14.0)));
            let mid = (a + b) * 0.5;
            canvas.draw_filled_disc(mid, 2.2, Vec3::new(0.62, 0.62, 1.0), 0.72);
        }
        "broken" => {
            let brk = clamp(ch.broken_at.unwrap_or(0.58), 0.25, 0.82);
            let p_break = a + (b - a) * brk;
            let p_resume = a + (b - a) * (brk + 0.14).min(0.95);
            canvas.draw_line(a, p_break, 2.0, Vec3::new(0.96, 0.36, 0.72), 0.90, None);
            canvas.draw_line(p_break, p_resume, 1.3, Vec3::new(0.92, 0.32, 0.66), 0.45, Some((3.5, 8.0)));
            canvas.draw_line(p_resume, b, 1.8, Vec3::new(0.76, 0.36, 0.68), 0.68, None);
            // Crisp fracture spark X marker
            let s = 4.2;
            canvas.draw_line(
                p_break + Vec2::new(-s, -s),
                p_break + Vec2::new(s, s),
                1.6,
                Vec3::new(1.0, 0.56, 0.88),
                0.95,
                None,
            );
            canvas.draw_line(
                p_break + Vec2::new(-s, s),
                p_break + Vec2::new(s, -s),
                1.6,
                Vec3::new(1.0, 0.56, 0.88),
                0.95,
                None,
            );
        }
        "hanging" => {
            let dir = b - a;
            let tip = if dir.length_sq() > 9.0 { b } else { a + Vec2::new(0.0, 14.0) };
            canvas.draw_line(a, tip, 1.5, Vec3::new(0.58, 0.38, 0.78), 0.60, Some((4.0, 7.5)));
        }
        _ => {
            // background silhouette chains
            canvas.draw_line(a, b, 1.3, Vec3::new(0.36, 0.30, 0.56), 0.45, Some((6.0, 11.0)));
        }
    }
}

fn draw_island_emblem(canvas: &mut Canvas, isl: &IslandInfo, c: Vec2, r_px: f32, seed: u32) {
    match isl.kind {
        "blade" => {
            canvas.draw_rock_island(
                c,
                r_px,
                Vec3::new(0.11, 0.08, 0.20),
                Vec3::new(0.92, 0.42, 1.0),
                seed,
                false,
            );
            canvas.draw_circle_ring(c, r_px * 0.46, 1.6, Vec3::new(0.84, 0.34, 1.0), 0.90, 0);
            canvas.draw_circle_ring(c, r_px * 0.30, 1.1, Vec3::new(0.98, 0.62, 1.0), 0.82, 12);
            // 4-point Void Blade cross-star marker at center
            let st = r_px * 0.26;
            canvas.draw_line(c + Vec2::new(-st, 0.0), c + Vec2::new(st, 0.0), 2.4, Vec3::new(1.0, 0.84, 1.0), 1.0, None);
            canvas.draw_line(c + Vec2::new(0.0, -st * 1.15), c + Vec2::new(0.0, st * 1.15), 2.4, Vec3::new(1.0, 0.84, 1.0), 1.0, None);
            canvas.draw_filled_disc(c, 4.2, Vec3::new(1.0, 0.92, 1.0), 1.0);
        }
        "castle" => {
            canvas.draw_rock_island(
                c,
                r_px,
                Vec3::new(0.12, 0.12, 0.24),
                Vec3::new(0.62, 0.66, 1.0),
                seed,
                true,
            );
            // Architectural gothic keep blueprint rectangle + corner turret rings
            let hw = r_px * 0.34;
            let hh = r_px * 0.28;
            let k_col = Vec3::new(0.76, 0.78, 1.0);
            let tl = c + Vec2::new(-hw, -hh);
            let tr = c + Vec2::new(hw, -hh);
            let br = c + Vec2::new(hw, hh);
            let bl = c + Vec2::new(-hw, hh);
            canvas.draw_line(tl, tr, 1.6, k_col, 0.88, None);
            canvas.draw_line(tr, br, 1.6, k_col, 0.88, None);
            canvas.draw_line(br, bl, 1.6, k_col, 0.88, None);
            canvas.draw_line(bl, tl, 1.6, k_col, 0.88, None);
            // Turret bastions + keep diagonal vault cross
            canvas.draw_line(tl, br, 1.0, k_col, 0.45, None);
            canvas.draw_line(tr, bl, 1.0, k_col, 0.45, None);
            for corner in [tl, tr, br, bl] {
                canvas.draw_filled_disc(corner, 4.0, Vec3::new(0.18, 0.17, 0.34), 1.0);
                canvas.draw_circle_ring(corner, 4.2, 1.3, k_col, 0.92, 0);
            }
            canvas.draw_filled_disc(c, 3.8, Vec3::new(0.86, 0.50, 1.0), 0.95);
        }
        "debris" => {
            let rim = match isl.chain_kind {
                "taut" => Vec3::new(0.74, 0.50, 1.0),
                "sag" => Vec3::new(0.56, 0.58, 0.96),
                "broken" => Vec3::new(0.95, 0.42, 0.74),
                _ => Vec3::new(0.46, 0.44, 0.68),
            };
            canvas.draw_rock_island(c, r_px.max(10.0), Vec3::new(0.10, 0.09, 0.17), rim, seed, false);
            canvas.draw_filled_disc(c, 2.5, rim, 0.88);
        }
        _ => {
            // foreground framing rocks
            canvas.draw_rock_island(
                c,
                r_px.max(8.0),
                Vec3::new(0.06, 0.055, 0.10),
                Vec3::new(0.32, 0.28, 0.46),
                seed,
                false,
            );
        }
    }
}

fn gen_topdown_map(size: usize, manifest: &SceneManifest, seed: u32) -> Vec<u8> {
    let mut canvas = Canvas::new(size, size);

    // Background deep void blueprint gradient
    let s_f = size as f32;
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 + 0.5) / s_f - 0.5;
            let ny = (y as f32 + 0.5) / s_f - 0.5;
            let r = (nx * nx + ny * ny).sqrt();
            let base = Vec3::new(0.044, 0.028, 0.082).lerp(Vec3::new(0.014, 0.009, 0.028), saturate(r * 1.45));
            let i = (y * size + x) * 3;
            canvas.rgb[i] = base.x;
            canvas.rgb[i + 1] = base.y;
            canvas.rgb[i + 2] = base.z;
        }
    }

    // Shared exact world XZ bounds matching scene_manifest.json `mapBounds` and WebGL map_hud.js 1:1
    let cx_w = MAP_CENTER_X;
    let cz_w = MAP_CENTER_Z;
    let span = MAP_HALF_SPAN * 2.0;
    let scale = s_f / span;
    let pad_c = Vec2::new(s_f * 0.5, s_f * 0.5);

    // +X right, -Z up (North = toward moon / background sky)
    let to_px = |p: Vec3| Vec2::new(pad_c.x + (p.x - cx_w) * scale, pad_c.y + (p.z - cz_w) * scale);

    // Subtle blueprint grid lines
    let grid_step = 20.0f32;
    let gx0 = (cx_w - span * 0.65).div_euclid(grid_step) as i32;
    let gx1 = (cx_w + span * 0.65).div_euclid(grid_step) as i32 + 1;
    let gz0 = (cz_w - span * 0.65).div_euclid(grid_step) as i32;
    let gz1 = (cz_w + span * 0.65).div_euclid(grid_step) as i32 + 1;
    for gx in gx0..=gx1 {
        let wx = gx as f32 * grid_step;
        let p0 = to_px(Vec3::new(wx, 0.0, cz_w - span * 0.65));
        let p1 = to_px(Vec3::new(wx, 0.0, cz_w + span * 0.65));
        let is_axis = gx == 0;
        canvas.draw_line(
            p0,
            p1,
            if is_axis { 1.4 } else { 0.8 },
            Vec3::new(0.28, 0.22, 0.44),
            if is_axis { 0.42 } else { 0.18 },
            None,
        );
    }
    for gz in gz0..=gz1 {
        let wz = gz as f32 * grid_step;
        let p0 = to_px(Vec3::new(cx_w - span * 0.65, 0.0, wz));
        let p1 = to_px(Vec3::new(cx_w + span * 0.65, 0.0, wz));
        let is_axis = gz == 0;
        canvas.draw_line(
            p0,
            p1,
            if is_axis { 1.4 } else { 0.8 },
            Vec3::new(0.28, 0.22, 0.44),
            if is_axis { 0.42 } else { 0.18 },
            None,
        );
    }

    // Concentric tactical distance rings centered on Void Blade Island
    let blade_px = to_px(BLADE_ISLAND_CENTER);
    let castle_px = to_px(CASTLE_ISLAND_CENTER);
    for (r_w, dashed) in [(25.0f32, 0), (50.0, 48), (75.0, 0), (100.0, 64)] {
        canvas.draw_circle_ring(blade_px, r_w * scale, 1.0, Vec3::new(0.36, 0.26, 0.56), 0.28, dashed);
    }

    // Ambient island energy halos
    canvas.draw_glow(blade_px, 28.0 * scale, Vec3::new(0.62, 0.16, 0.90), 0.42);
    canvas.draw_glow(castle_px, 22.0 * scale, Vec3::new(0.26, 0.30, 0.78), 0.34);

    // Draw moon azimuth indicator on outer blueprint arc (back-left)
    let md = moon_dir();
    let m_az = Vec2::new(md.x, md.z).normalize();
    let m_pos = pad_c + m_az * (s_f * 0.42);
    canvas.draw_glow(m_pos, 32.0, Vec3::new(0.58, 0.56, 0.92), 0.24);
    canvas.draw_circle_ring(m_pos, 9.0, 1.4, Vec3::new(0.84, 0.84, 1.0), 0.85, 0);
    canvas.draw_filled_disc(m_pos, 5.5, Vec3::new(0.76, 0.78, 0.96), 0.75);

    // Layer 1: background & hanging chains
    for ch in &manifest.chains {
        if matches!(ch.kind, "background" | "hanging") {
            draw_chain_styled(&mut canvas, ch, to_px);
        }
    }
    // Layer 2: main taut / sag / broken / parallel chains
    for ch in &manifest.chains {
        if !matches!(ch.kind, "background" | "hanging") {
            draw_chain_styled(&mut canvas, ch, to_px);
        }
    }

    // Layer 3: islands (foreground -> debris -> castle -> blade hero hub on top)
    for (i, isl) in manifest.islands.iter().enumerate() {
        if isl.kind == "foreground" || isl.kind == "debris" {
            draw_island_emblem(
                &mut canvas,
                isl,
                to_px(isl.center),
                isl.radius * scale,
                seed.wrapping_add(i as u32 * 53),
            );
        }
    }
    for (i, isl) in manifest.islands.iter().enumerate() {
        if isl.kind == "castle" {
            draw_island_emblem(
                &mut canvas,
                isl,
                to_px(isl.center),
                isl.radius * scale,
                seed.wrapping_add(i as u32 * 53 + 17),
            );
        }
    }
    for (i, isl) in manifest.islands.iter().enumerate() {
        if isl.kind == "blade" {
            draw_island_emblem(
                &mut canvas,
                isl,
                to_px(isl.center),
                isl.radius * scale,
                seed.wrapping_add(i as u32 * 53 + 31),
            );
        }
    }

    // Ornate North Compass Rose (top-right, pure crisp geometry — no garbled bitmap font)
    let rose = Vec2::new(s_f - 102.0, 102.0);
    canvas.draw_circle_ring(rose, 44.0, 1.4, Vec3::new(0.68, 0.56, 0.92), 0.72, 0);
    canvas.draw_circle_ring(rose, 34.0, 1.0, Vec3::new(0.48, 0.38, 0.74), 0.55, 16);
    for i in 0..8 {
        let a = (i as f32 / 8.0) * TAU - PI * 0.5;
        let d = Vec2::new(a.cos(), a.sin());
        let len = if i % 2 == 0 { 40.0 } else { 25.0 };
        let is_north = i == 0;
        canvas.draw_line(
            rose,
            rose + d * len,
            if is_north { 3.2 } else { 1.6 },
            if is_north {
                Vec3::new(1.0, 0.72, 1.0)
            } else {
                Vec3::new(0.66, 0.56, 0.88)
            },
            if is_north { 1.0 } else { 0.72 },
            None,
        );
    }
    // Crisp triangular chevron above North pointer
    canvas.draw_line(rose + Vec2::new(-8.0, -48.0), rose + Vec2::new(0.0, -64.0), 2.2, Vec3::new(1.0, 0.82, 1.0), 1.0, None);
    canvas.draw_line(rose + Vec2::new(8.0, -48.0), rose + Vec2::new(0.0, -64.0), 2.2, Vec3::new(1.0, 0.82, 1.0), 1.0, None);
    canvas.draw_filled_disc(rose, 4.5, Vec3::new(0.95, 0.76, 1.0), 1.0);

    // Compact geometric chain-type swatch bar (bottom-left)
    let lx = 44.0;
    let ly = s_f - 102.0;
    canvas.draw_line(Vec2::new(lx, ly), Vec2::new(lx + 46.0, ly), 2.4, Vec3::new(0.84, 0.78, 1.0), 0.95, None);
    canvas.draw_line(Vec2::new(lx, ly + 4.5), Vec2::new(lx + 46.0, ly + 4.5), 2.2, Vec3::new(0.72, 0.56, 0.98), 0.90, None);
    canvas.draw_line(Vec2::new(lx, ly + 22.0), Vec2::new(lx + 46.0, ly + 22.0), 2.0, Vec3::new(0.68, 0.46, 0.98), 0.88, None);
    canvas.draw_line(Vec2::new(lx, ly + 40.0), Vec2::new(lx + 46.0, ly + 40.0), 2.0, Vec3::new(0.50, 0.52, 0.95), 0.82, Some((9.0, 14.0)));
    canvas.draw_line(Vec2::new(lx, ly + 58.0), Vec2::new(lx + 22.0, ly + 58.0), 2.0, Vec3::new(0.96, 0.36, 0.72), 0.92, None);
    canvas.draw_line(Vec2::new(lx + 29.0, ly + 58.0), Vec2::new(lx + 46.0, ly + 58.0), 1.8, Vec3::new(0.76, 0.36, 0.68), 0.72, None);

    // Double-line ornate blueprint border frame
    let m1 = 22.0;
    let m2 = 29.0;
    let f_col = Vec3::new(0.58, 0.42, 0.84);
    for (m, w_l, a) in [(m1, 1.8, 0.78), (m2, 1.0, 0.42)] {
        let tl = Vec2::new(m, m);
        let tr = Vec2::new(s_f - m, m);
        let br = Vec2::new(s_f - m, s_f - m);
        let bl = Vec2::new(m, s_f - m);
        canvas.draw_line(tl, tr, w_l, f_col, a, None);
        canvas.draw_line(tr, br, w_l, f_col, a, None);
        canvas.draw_line(br, bl, w_l, f_col, a, None);
        canvas.draw_line(bl, tl, w_l, f_col, a, None);
    }
    // Corner brackets
    for (cx, cy, sx, sy) in [
        (m1, m1, 1.0f32, 1.0f32),
        (s_f - m1, m1, -1.0, 1.0),
        (s_f - m1, s_f - m1, -1.0, -1.0),
        (m1, s_f - m1, 1.0, -1.0),
    ] {
        let p = Vec2::new(cx, cy);
        canvas.draw_line(p, p + Vec2::new(sx * 28.0, 0.0), 2.8, Vec3::new(0.92, 0.62, 1.0), 0.92, None);
        canvas.draw_line(p, p + Vec2::new(0.0, sy * 28.0), 2.8, Vec3::new(0.92, 0.62, 1.0), 0.92, None);
    }

    // Encode linear canvas -> sRGB PNG buffer with micro-dithering
    let mut out = vec![0u8; size * size * 3];
    for y in 0..size {
        for x in 0..size {
            let i = (y * size + x) * 3;
            let c = soft_shoulder(Vec3::new(canvas.rgb[i], canvas.rgb[i + 1], canvas.rgb[i + 2]));
            write_srgb_dither(&mut out[i..i + 3], c, x, y, seed.wrapping_add(777));
        }
    }
    out
}
