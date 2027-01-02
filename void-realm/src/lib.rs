pub mod blade_island;
pub mod castle_island;
pub mod chains;
pub mod debris_islands;
pub mod export_glb;
pub mod export_obj;
pub mod export_unity;
pub mod math;
pub mod mesh;
pub mod noise;
pub mod png_enc;
pub mod server;
pub mod textures;
pub mod types;

use crate::math::Vec3;
use crate::mesh::SceneMeshes;
use crate::types::{beam_dir, fill_key_dir, moon_dir, LightInfo, ParticleEmitterInfo, SceneManifest};
use std::path::Path;
use std::time::Instant;

/// Build the entire procedural Void Realm archipelago geometry + manifest.
pub fn build_world(seed: u32) -> (SceneMeshes, SceneManifest, f64) {
    let t0 = Instant::now();
    let mut meshes = SceneMeshes::default();
    let mut islands = Vec::with_capacity(20);
    let mut lights = Vec::with_capacity(24);
    let mut emitters = Vec::with_capacity(16);

    // Core hero sky & fill lights
    lights.push(LightInfo {
        name: "MoonRimLight".into(),
        kind: "directional",
        pos: moon_dir() * 200.0,
        dir: -moon_dir(),
        color: [0.70, 0.72, 1.0],
        intensity: 2.3,
        range: 0.0,
    });
    lights.push(LightInfo {
        name: "ColdKeyFill".into(),
        kind: "directional",
        pos: fill_key_dir() * 200.0,
        dir: -fill_key_dir(),
        color: [0.38, 0.44, 0.88],
        intensity: 0.95,
        range: 0.0,
    });
    lights.push(LightInfo {
        name: "MagentaRiftFill".into(),
        kind: "directional",
        pos: Vec3::new(0.42, 0.55, -0.72).normalize() * 200.0,
        dir: -Vec3::new(0.42, 0.55, -0.72).normalize(),
        color: [0.82, 0.28, 0.95],
        intensity: 0.75,
        range: 0.0,
    });

    // Build all modular world zones
    let blade_anchors = blade_island::build(&mut meshes, &mut islands, &mut lights, &mut emitters, seed);
    let castle_anchors =
        castle_island::build(&mut meshes, &mut islands, &mut lights, &mut emitters, seed.wrapping_add(101));
    let debris_anchors =
        debris_islands::build(&mut meshes, &mut islands, &mut emitters, seed.wrapping_add(202));
    let chain_infos = chains::build(
        &mut meshes,
        &mut lights,
        &blade_anchors,
        &castle_anchors,
        &debris_anchors,
        seed.wrapping_add(303),
    );

    // Volumetric descending light beams
    let mut beams = crate::mesh::MeshData::new("light_beams", "light_beams_LightBeam", crate::types::MaterialId::LightBeam);
    let bdir = beam_dir();
    let beam_targets = [
        (Vec3::new(11.0, 2.0, 1.0), 3.6, 17.5, 92.0),
        (Vec3::new(-68.0, 16.0, -18.0), 10.5, 36.0, 130.0),
        (Vec3::new(-24.0, 2.0, -20.0), 5.5, 25.0, 118.0),
        (Vec3::new(28.0, 4.0, -16.0), 3.8, 16.0, 96.0),
    ];
    for (target, rt, rb, len) in beam_targets {
        beams.add_beam_cone(target + bdir * len, target - bdir * 32.0, rt, rb, 16, [0.58, 0.44, 0.96, 0.25]);
    }
    meshes.push(beams);

    // Ambient dust & glowing ember emitters spanning the wider 3X Castle + Void Blade realm
    emitters.push(ParticleEmitterInfo {
        name: "VoidAshDust".into(),
        center: Vec3::new(-20.0, 14.0, 12.0),
        box_extent: Vec3::new(150.0, 82.0, 135.0),
        color: [0.68, 0.62, 0.92],
        count: 900,
        is_ember: false,
    });
    emitters.push(ParticleEmitterInfo {
        name: "VoidEmbers".into(),
        center: Vec3::new(-8.0, 12.0, 8.0),
        box_extent: Vec3::new(110.0, 56.0, 72.0),
        color: [0.92, 0.40, 1.0],
        count: 420,
        is_ember: true,
    });

    // Optimize draw calls by coalescing meshes per (group, material)
    meshes.merge_by_group_and_material();
    let groups = meshes.group_summaries();
    let total_vertices = meshes.total_vertices();
    let total_triangles = meshes.total_triangles();
    let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let manifest = SceneManifest {
        seed,
        islands,
        chains: chain_infos,
        lights,
        cameras: SceneManifest::default_cameras(),
        emitters,
        groups,
        total_vertices,
        total_triangles,
    };

    (meshes, manifest, build_ms)
}

/// Export complete assets for BOTH Web View (`web_view/assets/`) and Unity (`unity_export/`).
pub fn export_all(out_root: &Path, seed: u32, sky_width: u32) -> Result<(), String> {
    let t_total = Instant::now();
    let (meshes, manifest, build_ms) = build_world(seed);
    println!(
        "[Rust] World built in {:.1} ms — {} meshes, {} verts, {} tris, {} islands, {} chains",
        build_ms,
        meshes.meshes.len(),
        manifest.total_vertices,
        manifest.total_triangles,
        manifest.islands.len(),
        manifest.chains.len()
    );

    let unity_dir = out_root.join("unity_export").join("Assets").join("VoidRealm");
    let unity_tex_dir = unity_dir.join("Textures");
    let unity_mesh_dir = unity_dir.join("Models");
    let web_assets_dir = out_root.join("web_view").join("assets");

    std::fs::create_dir_all(&unity_tex_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&unity_mesh_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&web_assets_dir).map_err(|e| e.to_string())?;

    let t_tex = Instant::now();
    textures::generate_all(&unity_tex_dir, &manifest, sky_width, seed)?;
    // Copy textures to web_view/assets/ so both Unity and Web View share identical art
    for entry in std::fs::read_dir(&unity_tex_dir).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("png") {
            let dst = web_assets_dir.join(p.file_name().unwrap());
            std::fs::copy(&p, &dst).map_err(|e| e.to_string())?;
        }
    }
    println!("[Rust] Procedural textures + skybox + 2D map generated in {:.1} ms", t_tex.elapsed().as_secs_f64() * 1000.0);

    let t_glb = Instant::now();
    export_glb::write_glb(&web_assets_dir.join("void_realm.glb"), &meshes)?;
    std::fs::copy(
        web_assets_dir.join("void_realm.glb"),
        unity_mesh_dir.join("void_realm.glb"),
    )
    .map_err(|e| e.to_string())?;
    println!("[Rust] Binary glTF 2.0 (void_realm.glb) exported in {:.1} ms", t_glb.elapsed().as_secs_f64() * 1000.0);

    let t_obj = Instant::now();
    export_obj::write_unity_obj_package(&unity_mesh_dir, &meshes)?;
    println!("[Rust] Unity-handed OBJ + MTL models exported in {:.1} ms", t_obj.elapsed().as_secs_f64() * 1000.0);

    let t_unity = Instant::now();
    export_unity::write_manifest_json(&web_assets_dir.join("scene_manifest.json"), &manifest, false)?;
    export_unity::write_manifest_json(&unity_dir.join("Data").join("scene_manifest.json"), &manifest, true)?;
    export_unity::write_unity_package(&unity_dir, &manifest)?;
    println!("[Rust] Unity C# scripts, shaders & scene builder generated in {:.1} ms", t_unity.elapsed().as_secs_f64() * 1000.0);

    println!(
        "[Rust] Total export complete in {:.1} ms → {}",
        t_total.elapsed().as_secs_f64() * 1000.0,
        out_root.display()
    );
    Ok(())
}
