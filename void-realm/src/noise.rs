//! Fast deterministic hashing, value/gradient noise, FBM, ridged noise, and Voronoi.

use crate::math::{lerp, Vec2, Vec3};

#[inline(always)]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
pub fn hash1_u32(x: u32) -> f32 {
    (hash_u32(x) & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
pub fn hash2_i(ix: i32, iy: i32, seed: u32) -> f32 {
    let h = hash_u32((ix as u32).wrapping_mul(374_761_393) ^ (iy as u32).wrapping_mul(668_265_263) ^ seed);
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
pub fn hash3_i(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (ix as u32).wrapping_mul(374_761_393)
            ^ (iy as u32).wrapping_mul(668_265_263)
            ^ (iz as u32).wrapping_mul(2_147_483_647)
            ^ seed,
    );
    (h & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
}

#[inline(always)]
pub fn hash2_v2(ix: i32, iy: i32, seed: u32) -> Vec2 {
    let h1 = hash_u32((ix as u32).wrapping_mul(1_597_334_677) ^ (iy as u32).wrapping_mul(3_812_015_801) ^ seed);
    let h2 = hash_u32(h1.wrapping_mul(0x9e37_79b9));
    Vec2::new(
        (h1 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0),
        (h2 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0),
    )
}

#[inline(always)]
pub fn hash3_v3(ix: i32, iy: i32, iz: i32, seed: u32) -> Vec3 {
    let h1 = hash_u32(
        (ix as u32).wrapping_mul(1_597_334_677)
            ^ (iy as u32).wrapping_mul(3_812_015_801)
            ^ (iz as u32).wrapping_mul(2_798_796_415)
            ^ seed,
    );
    let h2 = hash_u32(h1 ^ 0x517c_c1b7);
    let h3 = hash_u32(h2 ^ 0x9e37_79b9);
    Vec3::new(
        (h1 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0),
        (h2 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0),
        (h3 & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0),
    )
}

#[derive(Clone, Copy)]
pub struct Rng(pub u32);

impl Rng {
    #[inline(always)]
    pub fn new(seed: u32) -> Self {
        Self(hash_u32(seed ^ 0xA5A5_5A5A).max(1))
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
pub fn vnoise2(p: Vec2, seed: u32) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let fx = fade(p.x - ix as f32);
    let fy = fade(p.y - iy as f32);

    let a = hash2_i(ix, iy, seed);
    let b = hash2_i(ix + 1, iy, seed);
    let c = hash2_i(ix, iy + 1, seed);
    let d = hash2_i(ix + 1, iy + 1, seed);
    lerp(lerp(a, b, fx), lerp(c, d, fx), fy)
}

#[inline(always)]
pub fn vnoise3(p: Vec3, seed: u32) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = fade(p.x - ix as f32);
    let fy = fade(p.y - iy as f32);
    let fz = fade(p.z - iz as f32);

    let n000 = hash3_i(ix, iy, iz, seed);
    let n100 = hash3_i(ix + 1, iy, iz, seed);
    let n010 = hash3_i(ix, iy + 1, iz, seed);
    let n110 = hash3_i(ix + 1, iy + 1, iz, seed);
    let n001 = hash3_i(ix, iy, iz + 1, seed);
    let n101 = hash3_i(ix + 1, iy, iz + 1, seed);
    let n011 = hash3_i(ix, iy + 1, iz + 1, seed);
    let n111 = hash3_i(ix + 1, iy + 1, iz + 1, seed);

    let nx00 = lerp(n000, n100, fx);
    let nx10 = lerp(n010, n110, fx);
    let nx01 = lerp(n001, n101, fx);
    let nx11 = lerp(n011, n111, fx);
    let nxy0 = lerp(nx00, nx10, fy);
    let nxy1 = lerp(nx01, nx11, fy);
    lerp(nxy0, nxy1, fz)
}

/// Fast trigonometric-free FBM in 2D returning [0, 1].
#[inline(always)]
pub fn fbm2(mut p: Vec2, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for i in 0..octaves {
        sum += amp * vnoise2(p, seed.wrapping_add(i as u32 * 97));
        norm += amp;
        p = Vec2::new(p.x * 1.61 - p.y * 1.21, p.x * 1.21 + p.y * 1.61) + Vec2::new(13.7, 7.3);
        amp *= 0.5;
    }
    sum / norm
}

/// Fast trigonometric-free FBM in 3D returning [0, 1].
#[inline(always)]
pub fn fbm3(mut p: Vec3, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for i in 0..octaves {
        sum += amp * vnoise3(p, seed.wrapping_add(i as u32 * 131));
        norm += amp;
        // Cheap fixed orthonormal-ish rotation + 2.02x scale to break grid alignment
        let nx = 1.62 * p.x + 1.21 * p.z + 5.7;
        let ny = 1.97 * p.y + 0.35 * p.x - 3.1;
        let nz = -1.21 * p.x + 1.62 * p.z + 9.4;
        p = Vec3::new(nx, ny, nz);
        amp *= 0.5;
    }
    sum / norm
}

/// Ridged multifractal 3D noise returning [0, 1] — great for fractured stone cliffs & energy cracks.
#[inline(always)]
pub fn ridged3(mut p: Vec3, octaves: usize, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    for i in 0..octaves {
        let n = vnoise3(p, seed.wrapping_add(i as u32 * 173));
        let r = 1.0 - (n * 2.0 - 1.0).abs();
        sum += amp * r * r;
        norm += amp;
        let nx = 1.66 * p.x - 1.18 * p.z + 4.1;
        let ny = 2.01 * p.y - 0.25 * p.z + 7.8;
        let nz = 1.18 * p.x + 1.66 * p.z - 2.3;
        p = Vec3::new(nx, ny, nz);
        amp *= 0.5;
    }
    sum / norm
}

/// 2D Voronoi returning (f1, f2, edge = f2 - f1) for cracks, craters, and crystal veins.
#[inline]
pub fn voronoi2(p: Vec2, seed: u32) -> (f32, f32, f32) {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let mut f1 = 1e9_f32;
    let mut f2 = 1e9_f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let off = hash2_v2(ix + dx, iy + dy, seed);
            let rx = dx as f32 + off.x - fx;
            let ry = dy as f32 + off.y - fy;
            let d2 = rx * rx + ry * ry;
            if d2 < f1 {
                f2 = f1;
                f1 = d2;
            } else if d2 < f2 {
                f2 = d2;
            }
        }
    }
    let d1 = f1.sqrt();
    let d2 = f2.sqrt();
    (d1, d2, d2 - d1)
}

/// 3D Voronoi returning (f1, f2 - f1) for crystal facets and stone fractures.
#[inline]
pub fn voronoi3_edge(p: Vec3, seed: u32) -> (f32, f32) {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;
    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let fz = p.z - iz as f32;
    let mut f1 = 1e9_f32;
    let mut f2 = 1e9_f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let off = hash3_v3(ix + dx, iy + dy, iz + dz, seed);
                let rx = dx as f32 + off.x - fx;
                let ry = dy as f32 + off.y - fy;
                let rz = dz as f32 + off.z - fz;
                let d2 = rx * rx + ry * ry + rz * rz;
                if d2 < f1 {
                    f2 = f1;
                    f1 = d2;
                } else if d2 < f2 {
                    f2 = d2;
                }
            }
        }
    }
    let d1 = f1.sqrt();
    (d1, f2.sqrt() - d1)
}

/// Domain-warped 2D FBM used for nebula wisps and magenta energy cracks.
#[inline]
pub fn warped_fbm2(p: Vec2, seed: u32) -> f32 {
    let q = Vec2::new(
        fbm2(p + Vec2::new(1.7, 9.2), 3, seed),
        fbm2(p + Vec2::new(8.3, 2.8), 3, seed.wrapping_add(31)),
    );
    fbm2(p + q * 2.2, 4, seed.wrapping_add(67))
}
