//! Shared scene constants, material definitions, manifest metadata, and world layout
//! shared across Rust mesh generators, Unity exporter, texture generator, and WebGL 2 viewer.

use crate::math::{Aabb, Vec3};

// ---------------------------------------------------------------------------
// World Layout & Cinematic Composition Constants (Right-Handed: +Y up, +X right, +Z toward cam)
// ---------------------------------------------------------------------------

/// Central Void Blade Island center (slightly right of center for rule-of-thirds focus).
pub const BLADE_ISLAND_CENTER: Vec3 = Vec3::new(9.5, -8.5, 0.0);
/// Cracked stone altar plateau surface height.
pub const ALTAR_CENTER: Vec3 = Vec3::new(9.5, -0.6, 0.4);
/// Highest apex of the colossal Void Blade pommel/crown.
pub const BLADE_APEX: Vec3 = Vec3::new(9.5, 32.8, 0.4);

/// Castle Island center (left midground — scaled 3.0x!).
pub const CASTLE_ISLAND_CENTER: Vec3 = Vec3::new(-69.0, -14.3, -18.0);
/// Plateau height where the 3.0x gothic castle base sits.
pub const CASTLE_BASE_Y: f32 = 5.5;

/// Uniform world scale applied to Castle Island + Gothic Castle (all other islands remain 1.0x).
pub const CASTLE_SCALE: f32 = 3.0;

/// Hero pale dead moon direction (normalized, high back-center-left behind the chasm between 3X Castle & Void Blade).
pub fn moon_dir() -> Vec3 {
    Vec3::new(-0.08, 0.165, -0.983).normalize()
}

/// Secondary cool blue-violet top-right sculpting light direction.
pub fn fill_key_dir() -> Vec3 {
    Vec3::new(0.56, 0.68, 0.47).normalize()
}

/// Descending god-ray volumetric light beam direction (pointing toward source).
pub fn beam_dir() -> Vec3 {
    Vec3::new(-0.28, 0.90, -0.33).normalize()
}

/// Hero camera framing (16:9 wide establishing shot showcasing 3X Castle + Void Blade + Chains).
pub const HERO_CAM_POS: Vec3 = Vec3::new(-18.0, 20.0, 152.0);
pub const HERO_CAM_TARGET: Vec3 = Vec3::new(-22.0, 6.0, -10.0);
pub const HERO_CAM_FOV_DEG: f32 = 46.0;

/// Shared square XZ world bounds for the 2D tactical blueprint map (PNG + WebGL overlay match 1:1).
pub const MAP_CENTER_X: f32 = -18.0;
pub const MAP_CENTER_Z: f32 = 0.0;
pub const MAP_HALF_SPAN: f32 = 114.0;

// ---------------------------------------------------------------------------
// Material Table
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MaterialId {
    DarkStone = 0,
    VoidCrystal = 1,
    AltarStone = 2,
    AltarCrack = 3,
    BladeGlass = 4,
    BladeMetal = 5,
    BladeRune = 6,
    ChainIron = 7,
    ChainRune = 8,
    CastleStone = 9,
    CastleRoof = 10,
    CastleWindow = 11,
    DeadWood = 12,
    DarkMoss = 13,
    EnergyStream = 14,
    ForegroundRock = 15,
    LightBeam = 16,
}

impl MaterialId {
    pub const ALL: [MaterialId; 17] = [
        Self::DarkStone,
        Self::VoidCrystal,
        Self::AltarStone,
        Self::AltarCrack,
        Self::BladeGlass,
        Self::BladeMetal,
        Self::BladeRune,
        Self::ChainIron,
        Self::ChainRune,
        Self::CastleStone,
        Self::CastleRoof,
        Self::CastleWindow,
        Self::DeadWood,
        Self::DarkMoss,
        Self::EnergyStream,
        Self::ForegroundRock,
        Self::LightBeam,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::DarkStone => "DarkStone",
            Self::VoidCrystal => "VoidCrystal",
            Self::AltarStone => "AltarStone",
            Self::AltarCrack => "AltarCrack",
            Self::BladeGlass => "BladeGlass",
            Self::BladeMetal => "BladeMetal",
            Self::BladeRune => "BladeRune",
            Self::ChainIron => "ChainIron",
            Self::ChainRune => "ChainRune",
            Self::CastleStone => "CastleStone",
            Self::CastleRoof => "CastleRoof",
            Self::CastleWindow => "CastleWindow",
            Self::DeadWood => "DeadWood",
            Self::DarkMoss => "DarkMoss",
            Self::EnergyStream => "EnergyStream",
            Self::ForegroundRock => "ForegroundRock",
            Self::LightBeam => "LightBeam",
        }
    }

    pub fn spec(self) -> MaterialSpec {
        match self {
            Self::DarkStone => MaterialSpec {
                albedo: [0.16, 0.14, 0.22],
                metallic: 0.08,
                roughness: 0.82,
                emissive: [0.06, 0.03, 0.12],
                emissive_strength: 0.12,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: Some("stone_albedo.png"),
                emissive_tex: None,
                normal_tex: Some("stone_normal.png"),
            },
            Self::VoidCrystal => MaterialSpec {
                albedo: [0.28, 0.16, 0.46],
                metallic: 0.35,
                roughness: 0.18,
                emissive: [0.58, 0.22, 0.98],
                emissive_strength: 1.65,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::AltarStone => MaterialSpec {
                albedo: [0.19, 0.17, 0.26],
                metallic: 0.12,
                roughness: 0.72,
                emissive: [0.12, 0.05, 0.22],
                emissive_strength: 0.2,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: Some("stone_albedo.png"),
                emissive_tex: Some("altar_emission.png"),
                normal_tex: Some("stone_normal.png"),
            },
            Self::AltarCrack => MaterialSpec {
                albedo: [0.75, 0.28, 1.0],
                metallic: 0.0,
                roughness: 0.15,
                emissive: [0.85, 0.30, 1.0],
                emissive_strength: 3.4,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: Some("altar_emission.png"),
                normal_tex: None,
            },
            Self::BladeGlass => MaterialSpec {
                albedo: [0.05, 0.04, 0.09],
                metallic: 0.88,
                roughness: 0.12,
                emissive: [0.20, 0.08, 0.42],
                emissive_strength: 0.42,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: Some("blade_rune_emission.png"),
                normal_tex: None,
            },
            Self::BladeMetal => MaterialSpec {
                albedo: [0.13, 0.12, 0.18],
                metallic: 0.92,
                roughness: 0.28,
                emissive: [0.10, 0.05, 0.20],
                emissive_strength: 0.15,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::BladeRune => MaterialSpec {
                albedo: [0.82, 0.42, 1.0],
                metallic: 0.0,
                roughness: 0.10,
                emissive: [0.92, 0.42, 1.0],
                emissive_strength: 4.5,
                alpha: 1.0,
                transparent: false,
                double_sided: true,
                albedo_tex: None,
                emissive_tex: Some("blade_rune_emission.png"),
                normal_tex: None,
            },
            Self::ChainIron => MaterialSpec {
                albedo: [0.14, 0.13, 0.19],
                metallic: 0.88,
                roughness: 0.34,
                emissive: [0.18, 0.08, 0.34],
                emissive_strength: 0.22,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: Some("chain_albedo.png"),
                emissive_tex: Some("chain_emission.png"),
                normal_tex: Some("chain_normal.png"),
            },
            Self::ChainRune => MaterialSpec {
                albedo: [0.72, 0.32, 1.0],
                metallic: 0.22,
                roughness: 0.18,
                emissive: [0.82, 0.32, 1.0],
                emissive_strength: 2.9,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: Some("chain_emission.png"),
                normal_tex: Some("chain_normal.png"),
            },
            Self::CastleStone => MaterialSpec {
                albedo: [0.20, 0.18, 0.27],
                metallic: 0.08,
                roughness: 0.80,
                emissive: [0.05, 0.03, 0.10],
                emissive_strength: 0.06,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: Some("stone_albedo.png"),
                emissive_tex: None,
                normal_tex: Some("stone_normal.png"),
            },
            Self::CastleRoof => MaterialSpec {
                albedo: [0.10, 0.10, 0.17],
                metallic: 0.30,
                roughness: 0.45,
                emissive: [0.05, 0.04, 0.12],
                emissive_strength: 0.08,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::CastleWindow => MaterialSpec {
                albedo: [0.78, 0.38, 1.0],
                metallic: 0.0,
                roughness: 0.08,
                emissive: [0.85, 0.36, 1.0],
                emissive_strength: 3.1,
                alpha: 1.0,
                transparent: false,
                double_sided: true,
                albedo_tex: None,
                emissive_tex: Some("castle_window_emission.png"),
                normal_tex: None,
            },
            Self::DeadWood => MaterialSpec {
                albedo: [0.14, 0.11, 0.14],
                metallic: 0.02,
                roughness: 0.92,
                emissive: [0.0, 0.0, 0.0],
                emissive_strength: 0.0,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::DarkMoss => MaterialSpec {
                albedo: [0.09, 0.12, 0.12],
                metallic: 0.0,
                roughness: 0.94,
                emissive: [0.02, 0.04, 0.06],
                emissive_strength: 0.04,
                alpha: 1.0,
                transparent: false,
                double_sided: true,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::EnergyStream => MaterialSpec {
                albedo: [0.76, 0.34, 1.0],
                metallic: 0.0,
                roughness: 0.10,
                emissive: [0.82, 0.32, 1.0],
                emissive_strength: 2.8,
                alpha: 0.48,
                transparent: true,
                double_sided: true,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
            Self::ForegroundRock => MaterialSpec {
                albedo: [0.08, 0.07, 0.12],
                metallic: 0.06,
                roughness: 0.88,
                emissive: [0.02, 0.01, 0.05],
                emissive_strength: 0.04,
                alpha: 1.0,
                transparent: false,
                double_sided: false,
                albedo_tex: Some("stone_albedo.png"),
                emissive_tex: None,
                normal_tex: Some("stone_normal.png"),
            },
            Self::LightBeam => MaterialSpec {
                albedo: [0.58, 0.46, 0.92],
                metallic: 0.0,
                roughness: 1.0,
                emissive: [0.56, 0.42, 0.95],
                emissive_strength: 0.72,
                alpha: 0.09,
                transparent: true,
                double_sided: true,
                albedo_tex: None,
                emissive_tex: None,
                normal_tex: None,
            },
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct MaterialSpec {
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub alpha: f32,
    pub transparent: bool,
    pub double_sided: bool,
    pub albedo_tex: Option<&'static str>,
    pub emissive_tex: Option<&'static str>,
    pub normal_tex: Option<&'static str>,
}

// ---------------------------------------------------------------------------
// Manifest & Metadata (shared with Unity Scene Builder + Web View Map)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct IslandInfo {
    pub id: String,
    pub label: String,
    pub kind: &'static str, // "blade", "castle", "debris", "foreground"
    pub center: Vec3,
    pub radius: f32,
    pub height: f32,
    pub prop_summary: String,
    pub chain_anchor: Vec3,
    pub chain_kind: &'static str, // "hub", "parallel", "taut", "sag", "broken", "none"
    pub bob_phase: f32,
    pub bob_amp: f32,
}

#[derive(Clone, Debug)]
pub struct ChainInfo {
    pub id: String,
    pub from_island: String,
    pub to_island: String,
    pub start: Vec3,
    pub end: Vec3,
    pub sag: f32,
    pub link_count: usize,
    pub kind: &'static str, // "parallel", "taut", "sag", "broken", "hanging", "background"
    pub broken_at: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct LightInfo {
    pub name: String,
    pub kind: &'static str, // "directional", "point"
    pub pos: Vec3,
    pub dir: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

#[derive(Clone, Debug)]
pub struct CameraPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub pos: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
}

#[derive(Clone, Debug)]
pub struct ParticleEmitterInfo {
    pub name: String,
    pub center: Vec3,
    pub box_extent: Vec3,
    pub color: [f32; 3],
    pub count: usize,
    pub is_ember: bool,
}

#[derive(Clone, Debug)]
pub struct DebrisAnchor {
    pub id: String,
    pub label: String,
    pub island_center: Vec3,
    pub island_radius: f32,
    pub anchor_to_blade: Vec3,
    pub chain_kind: &'static str, // "taut", "sag", "broken"
    pub sag: f32,
    pub link_scale: f32,
    pub prop_summary: String,
    pub bob_phase: f32,
}

#[derive(Clone, Debug)]
pub struct GroupBounds {
    pub name: String,
    pub bounds: Aabb,
    pub vertices: usize,
    pub triangles: usize,
}

#[derive(Clone, Debug)]
pub struct SceneManifest {
    pub seed: u32,
    pub islands: Vec<IslandInfo>,
    pub chains: Vec<ChainInfo>,
    pub lights: Vec<LightInfo>,
    pub cameras: Vec<CameraPreset>,
    pub emitters: Vec<ParticleEmitterInfo>,
    pub groups: Vec<GroupBounds>,
    pub total_vertices: usize,
    pub total_triangles: usize,
}

impl SceneManifest {
    pub fn default_cameras() -> Vec<CameraPreset> {
        vec![
            CameraPreset {
                id: "hero",
                label: "Hero Shot (16:9)",
                pos: HERO_CAM_POS,
                target: HERO_CAM_TARGET,
                fov_deg: HERO_CAM_FOV_DEG,
            },
            CameraPreset {
                id: "blade",
                label: "Void Blade Altar",
                pos: Vec3::new(22.5, 16.5, 53.0),
                target: Vec3::new(9.5, 15.8, 0.4),
                fov_deg: 46.0,
            },
            CameraPreset {
                id: "castle",
                label: "Gothic Castle",
                pos: Vec3::new(-122.0, 38.0, 96.0),
                target: Vec3::new(-69.0, 18.0, -18.0),
                fov_deg: 48.0,
            },
            CameraPreset {
                id: "chains",
                label: "Chain Web",
                pos: Vec3::new(-18.0, 28.0, 74.0),
                target: Vec3::new(-18.0, -4.0, -12.0),
                fov_deg: 50.0,
            },
            CameraPreset {
                id: "map",
                label: "Top-Down Map",
                pos: Vec3::new(-18.0, 238.0, 34.0),
                target: Vec3::new(-18.0, 0.0, -14.0),
                fov_deg: 50.0,
            },
            CameraPreset {
                id: "abyss",
                label: "Underside Spires",
                pos: Vec3::new(-34.0, -52.0, 128.0),
                target: Vec3::new(-22.0, -14.0, -12.0),
                fov_deg: 52.0,
            },
        ]
    }
}
