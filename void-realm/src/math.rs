//! Fast, allocation-free 3D vector/matrix math and signed distance primitives.
//! Optimized for LLVM auto-vectorization and zero-overhead inlining.

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

pub const PI: f32 = std::f32::consts::PI;
pub const TAU: f32 = std::f32::consts::TAU;
pub const INF: f32 = 1.0e30;

#[inline(always)]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

#[inline(always)]
pub fn saturate(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}

#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = saturate((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub fn smootherstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = saturate((x - e0) / (e1 - e0));
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
pub fn sign_nz(x: f32) -> f32 {
    if x < 0.0 { -1.0 } else { 1.0 }
}

// ---------------------------------------------------------------------------
// Vec2
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline(always)]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline(always)]
    pub fn splat(v: f32) -> Self {
        Self { x: v, y: v }
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y
    }

    #[inline(always)]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs())
    }

    #[inline(always)]
    pub fn max_elem(self) -> f32 {
        self.x.max(self.y)
    }

    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y))
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-8 { self * (1.0 / len) } else { Self::ZERO }
    }

    #[inline(always)]
    pub fn rot(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }

    #[inline(always)]
    pub fn rot_sc(self, s: f32, c: f32) -> Self {
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }
}

impl Add for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y) }
}
impl Sub for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y) }
}
impl Mul<f32> for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s) }
}
impl Mul for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y) }
}
impl Neg for Vec2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self { Self::new(-self.x, -self.y) }
}

// ---------------------------------------------------------------------------
// Vec3
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline(always)]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline(always)]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let len_sq = self.length_sq();
        if len_sq > 1e-16 {
            self * (1.0 / len_sq.sqrt())
        } else {
            Self::Y
        }
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    #[inline(always)]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    #[inline(always)]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    #[inline(always)]
    pub fn max_elem(self) -> f32 {
        self.x.max(self.y).max(self.z)
    }

    #[inline(always)]
    pub fn min_elem(self) -> f32 {
        self.x.min(self.y).min(self.z)
    }

    #[inline(always)]
    pub fn clamp(self, lo: f32, hi: f32) -> Self {
        Self::new(clamp(self.x, lo, hi), clamp(self.y, lo, hi), clamp(self.z, lo, hi))
    }

    #[inline(always)]
    pub fn saturate(self) -> Self {
        self.clamp(0.0, 1.0)
    }

    #[inline(always)]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            lerp(self.x, o.x, t),
            lerp(self.y, o.y, t),
            lerp(self.z, o.z, t),
        )
    }

    #[inline(always)]
    pub fn reflect(self, n: Self) -> Self {
        self - n * (2.0 * self.dot(n))
    }

    #[inline(always)]
    pub fn powf(self, e: f32) -> Self {
        Self::new(self.x.max(0.0).powf(e), self.y.max(0.0).powf(e), self.z.max(0.0).powf(e))
    }

    #[inline(always)]
    pub fn exp(self) -> Self {
        Self::new(self.x.exp(), self.y.exp(), self.z.exp())
    }

    #[inline(always)]
    pub fn xz(self) -> Vec2 {
        Vec2::new(self.x, self.z)
    }

    #[inline(always)]
    pub fn xy(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    #[inline(always)]
    pub fn yz(self) -> Vec2 {
        Vec2::new(self.y, self.z)
    }

    #[inline(always)]
    pub fn rot_x(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x, self.y * c - self.z * s, self.y * s + self.z * c)
    }

    #[inline(always)]
    pub fn rot_y(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c + self.z * s, self.y, -self.x * s + self.z * c)
    }

    #[inline(always)]
    pub fn rot_z(self, angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::new(self.x * c - self.y * s, self.x * s + self.y * c, self.z)
    }

    #[inline(always)]
    pub fn get(self, axis: usize) -> f32 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    #[inline(always)]
    pub fn lum(self) -> f32 {
        self.x * 0.2126 + self.y * 0.7152 + self.z * 0.0722
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
}
impl AddAssign for Vec3 {
    #[inline(always)]
    fn add_assign(&mut self, o: Self) { self.x += o.x; self.y += o.y; self.z += o.z; }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
}
impl SubAssign for Vec3 {
    #[inline(always)]
    fn sub_assign(&mut self, o: Self) { self.x -= o.x; self.y -= o.y; self.z -= o.z; }
}
impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
}
impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline(always)]
    fn mul(self, v: Vec3) -> Vec3 { v * self }
}
impl MulAssign<f32> for Vec3 {
    #[inline(always)]
    fn mul_assign(&mut self, s: f32) { self.x *= s; self.y *= s; self.z *= s; }
}
impl Mul for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, o: Self) -> Self { Self::new(self.x * o.x, self.y * o.y, self.z * o.z) }
}
impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, s: f32) -> Self {
        let inv = 1.0 / s;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self { Self::new(-self.x, -self.y, -self.z) }
}

// ---------------------------------------------------------------------------
// Mat3 (orthonormal basis / rotation helper)
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub struct Mat3 {
    /// Columns (right, up, forward) for local -> world; transpose transforms world -> local.
    pub c0: Vec3,
    pub c1: Vec3,
    pub c2: Vec3,
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        c0: Vec3::X,
        c1: Vec3::Y,
        c2: Vec3::Z,
    };

    #[inline(always)]
    pub fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self { c0, c1, c2 }
    }

    #[inline(always)]
    pub fn from_forward(forward: Vec3, up_hint: Vec3) -> Self {
        let z = forward.normalize();
        let x = up_hint.cross(z).normalize();
        let y = z.cross(x);
        Self { c0: x, c1: y, c2: z }
    }

    #[inline(always)]
    pub fn from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Self {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let (sr, cr) = roll.sin_cos();
        Self {
            c0: Vec3::new(cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr),
            c1: Vec3::new(-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr),
            c2: Vec3::new(sy * cp, -sp, cy * cp),
        }
    }

    #[inline(always)]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        self.c0 * v.x + self.c1 * v.y + self.c2 * v.z
    }

    #[inline(always)]
    pub fn mul_transpose_vec(self, v: Vec3) -> Vec3 {
        Vec3::new(self.c0.dot(v), self.c1.dot(v), self.c2.dot(v))
    }
}

// ---------------------------------------------------------------------------
// Ray & AABB
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
    pub inv_dir: Vec3,
}

impl Ray {
    #[inline(always)]
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        let d = dir.normalize();
        Self {
            origin,
            dir: d,
            inv_dir: Vec3::new(
                if d.x.abs() > 1e-12 { 1.0 / d.x } else { sign_nz(d.x) * 1e12 },
                if d.y.abs() > 1e-12 { 1.0 / d.y } else { sign_nz(d.y) * 1e12 },
                if d.z.abs() > 1e-12 { 1.0 / d.z } else { sign_nz(d.z) * 1e12 },
            ),
        }
    }

    #[inline(always)]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(INF),
        max: Vec3::splat(-INF),
    };

    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[inline(always)]
    pub fn from_center_half(center: Vec3, half: Vec3) -> Self {
        Self { min: center - half, max: center + half }
    }

    #[inline(always)]
    pub fn expand_scalar(self, r: f32) -> Self {
        Self { min: self.min - Vec3::splat(r), max: self.max + Vec3::splat(r) }
    }

    #[inline(always)]
    pub fn include_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline(always)]
    pub fn union(self, o: Self) -> Self {
        Self { min: self.min.min(o.min), max: self.max.max(o.max) }
    }

    #[inline(always)]
    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline(always)]
    pub fn extent(self) -> Vec3 {
        self.max - self.min
    }

    #[inline(always)]
    pub fn surface_area(self) -> f32 {
        let e = self.extent().max(Vec3::ZERO);
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    #[inline(always)]
    pub fn dist_sq_to_point(self, p: Vec3) -> f32 {
        let cx = clamp(p.x, self.min.x, self.max.x) - p.x;
        let cy = clamp(p.y, self.min.y, self.max.y) - p.y;
        let cz = clamp(p.z, self.min.z, self.max.z) - p.z;
        cx * cx + cy * cy + cz * cz
    }

    /// Branchless slab intersection returning Some((t_enter, t_exit)) if overlapping [t_min, t_max].
    #[inline(always)]
    pub fn intersect(self, ray: &Ray, t_min: f32, t_max: f32) -> Option<(f32, f32)> {
        let t0x = (self.min.x - ray.origin.x) * ray.inv_dir.x;
        let t1x = (self.max.x - ray.origin.x) * ray.inv_dir.x;
        let t0y = (self.min.y - ray.origin.y) * ray.inv_dir.y;
        let t1y = (self.max.y - ray.origin.y) * ray.inv_dir.y;
        let t0z = (self.min.z - ray.origin.z) * ray.inv_dir.z;
        let t1z = (self.max.z - ray.origin.z) * ray.inv_dir.z;

        let tmin = t0x.min(t1x).max(t0y.min(t1y)).max(t0z.min(t1z)).max(t_min);
        let tmax = t0x.max(t1x).min(t0y.max(t1y)).min(t0z.max(t1z)).min(t_max);
        if tmax >= tmin {
            Some((tmin, tmax))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Signed Distance Field primitives & CSG helpers
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline(always)]
pub fn smax(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, -b, k)
}

#[inline(always)]
pub fn ssub(a: f32, b: f32, k: f32) -> f32 {
    smax(a, -b, k)
}

#[inline(always)]
pub fn sd_sphere(p: Vec3, r: f32) -> f32 {
    p.length() - r
}

#[inline(always)]
pub fn sd_box(p: Vec3, b: Vec3) -> f32 {
    let q = p.abs() - b;
    q.max(Vec3::ZERO).length() + q.max_elem().min(0.0)
}

#[inline(always)]
pub fn sd_round_box(p: Vec3, b: Vec3, r: f32) -> f32 {
    sd_box(p, b - Vec3::splat(r)) - r
}

#[inline(always)]
pub fn sd_box_2d(p: Vec2, b: Vec2) -> f32 {
    let d = p.abs() - b;
    d.max(Vec2::ZERO).length() + d.max_elem().min(0.0)
}

#[inline(always)]
pub fn sd_segment_2d(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = saturate(pa.dot(ba) / ba.length_sq().max(1e-10));
    (pa - ba * h).length()
}

#[inline(always)]
pub fn sd_capsule(p: Vec3, a: Vec3, b: Vec3, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = saturate(pa.dot(ba) / ba.length_sq().max(1e-10));
    (pa - ba * h).length() - r
}

#[inline(always)]
pub fn sd_round_cone(p: Vec3, a: Vec3, b: Vec3, r1: f32, r2: f32) -> f32 {
    let ba = b - a;
    let l2 = ba.length_sq();
    if l2 < 1e-10 {
        return (p - a).length() - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x2 = (pa * l2 - ba * y).length_sq();
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = sign_nz(rr) * rr * rr * x2;
    if sign_nz(z) * a2 * z2 > k {
        (x2 + z2).sqrt() * il2 - r2
    } else if sign_nz(y) * a2 * y2 < k {
        (x2 + y2).sqrt() * il2 - r1
    } else {
        ((x2 * a2 * il2).max(0.0).sqrt() + y * rr) * il2 - r1
    }
}

#[inline(always)]
pub fn sd_capped_cylinder_y(p: Vec3, h: f32, r: f32) -> f32 {
    let dx = Vec2::new(p.x, p.z).length() - r;
    let dy = p.y.abs() - h;
    dx.max(dy).min(0.0) + Vec2::new(dx.max(0.0), dy.max(0.0)).length()
}

#[inline(always)]
pub fn sd_capped_cone_y(p: Vec3, h: f32, r1: f32, r2: f32) -> f32 {
    let q = Vec2::new(Vec2::new(p.x, p.z).length(), p.y);
    let k1 = Vec2::new(r2, h);
    let k2 = Vec2::new(r2 - r1, 2.0 * h);
    let ca = Vec2::new(q.x - q.x.min(if q.y < 0.0 { r1 } else { r2 }), q.y.abs() - h);
    let cb = q - k1 + k2 * saturate((k1 - q).dot(k2) / k2.dot(k2).max(1e-10));
    let s = if cb.x < 0.0 && ca.y < 0.0 { -1.0 } else { 1.0 };
    s * ca.dot(ca).min(cb.dot(cb)).sqrt()
}

#[inline(always)]
pub fn sd_octahedron(p: Vec3, s: f32) -> f32 {
    let p = p.abs();
    let m = p.x + p.y + p.z - s;
    let q = if 3.0 * p.x < m {
        p
    } else if 3.0 * p.y < m {
        Vec3::new(p.y, p.z, p.x)
    } else if 3.0 * p.z < m {
        Vec3::new(p.z, p.x, p.y)
    } else {
        return m * 0.57735027;
    };
    let k = clamp(0.5 * (q.z - q.y + s), 0.0, s);
    Vec3::new(q.x, q.y - s + k, q.z - k).length()
}

#[inline(always)]
pub fn sd_ellipsoid_fast(p: Vec3, r: Vec3) -> f32 {
    let px = p.x / r.x;
    let py = p.y / r.y;
    let pz = p.z / r.z;
    let k0 = (px * px + py * py + pz * pz).sqrt();
    let qx = p.x / (r.x * r.x);
    let qy = p.y / (r.y * r.y);
    let qz = p.z / (r.z * r.z);
    let k1 = (qx * qx + qy * qy + qz * qz).sqrt();
    if k1 < 1e-8 { -r.min_elem() } else { k0 * (k0 - 1.0) / k1 }
}

/// Stadium / elongated rounded-rectangle torus link aligned in the XY plane
/// with major half-length `half_len`, half-width `half_w`, and iron rod radius `tube_r`.
#[inline(always)]
pub fn sd_chain_link(p: Vec3, half_len: f32, half_w: f32, tube_r: f32) -> f32 {
    // Elongated ring (stadium curve in XY) swept by circle of radius tube_r.
    let qx = p.x.abs() - half_len.max(0.0);
    let qy = p.y;
    let ring_d = if qx > 0.0 {
        (qx * qx + qy * qy).sqrt() - half_w
    } else {
        qy.abs() - half_w
    };
    (ring_d * ring_d + p.z * p.z).sqrt() - tube_r
}

/// Fast tapered jagged prism/spire oriented along +Y (or -Y if inverted by caller).
#[inline(always)]
pub fn sd_tapered_prism(p: Vec3, height: f32, r_base: f32, r_tip: f32, z_squash: f32) -> f32 {
    let ps = Vec3::new(p.x, p.y, p.z * z_squash);
    sd_capped_cone_y(ps, height * 0.5, r_base, r_tip) / z_squash.max(1.0)
}
