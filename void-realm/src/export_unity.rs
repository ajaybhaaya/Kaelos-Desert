//! Manifest JSON serializer + complete Unity package generator
//! (Editor scene builder, runtime camera controller, atmosphere animator,
//! shaders, and setup README).

use crate::math::Vec3;
use crate::types::{MaterialId, SceneManifest, MAP_CENTER_X, MAP_CENTER_Z, MAP_HALF_SPAN};
use std::fs;
use std::path::Path;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn fmt_f32(v: f32) -> String {
    let c = if v.is_finite() { v } else { 0.0 };
    if c.abs() < 1e-7 {
        return "0.0".to_string();
    }
    let s = format!("{c:.5}");
    let s = s.trim_end_matches('0');
    if let Some(stripped) = s.strip_suffix('.') {
        format!("{stripped}.0")
    } else {
        s.to_string()
    }
}

fn fmt_vec3_obj(v: Vec3, for_unity: bool) -> String {
    let z = if for_unity { -v.z } else { v.z };
    format!(
        "{{\"x\":{},\"y\":{},\"z\":{}}}",
        fmt_f32(v.x),
        fmt_f32(v.y),
        fmt_f32(z)
    )
}

fn fmt_rgb(c: [f32; 3]) -> String {
    format!("[{},{},{}]", fmt_f32(c[0]), fmt_f32(c[1]), fmt_f32(c[2]))
}

fn fmt_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => format!("\"{}\"", json_escape(v)),
        None => "null".to_string(),
    }
}

fn write_text(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, content).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Serialize full `SceneManifest` (plus all 17 `MaterialId` specs) to valid JSON.
/// When `for_unity` is `true`, flips Z on positions/directions/targets and swaps min/max Z on bounds
/// so coordinates match the converted left-handed `.obj` meshes.
pub fn write_manifest_json(path: &Path, manifest: &SceneManifest, for_unity: bool) -> Result<(), String> {
    let mut j = String::with_capacity(24 * 1024);

    j.push_str("{\n");
    j.push_str(&format!("  \"seed\": {},\n", manifest.seed));
    j.push_str(&format!("  \"totalVertices\": {},\n", manifest.total_vertices));
    j.push_str(&format!("  \"totalTriangles\": {},\n", manifest.total_triangles));
    j.push_str("  \"skyboxTex\": \"void_realm_skybox.png\",\n");
    j.push_str("  \"mapTex\": \"void_realm_map_topdown.png\",\n");
    let map_cz = if for_unity { -MAP_CENTER_Z } else { MAP_CENTER_Z };
    j.push_str(&format!(
        "  \"mapBounds\": {{\"centerX\":{},\"centerZ\":{},\"halfSpan\":{}}},\n",
        fmt_f32(MAP_CENTER_X),
        fmt_f32(map_cz),
        fmt_f32(MAP_HALF_SPAN),
    ));

    // Materials
    j.push_str("  \"materials\": [\n");
    for (i, mat_id) in MaterialId::ALL.iter().enumerate() {
        let s = mat_id.spec();
        let comma = if i + 1 < MaterialId::ALL.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"id\":{},\"name\":\"{}\",\"albedo\":{},\"metallic\":{},\"roughness\":{},\"emissive\":{},\"emissiveStrength\":{},\"alpha\":{},\"transparent\":{},\"doubleSided\":{},\"albedoTex\":{},\"emissiveTex\":{},\"normalTex\":{}}}{comma}\n",
            *mat_id as u8,
            json_escape(mat_id.name()),
            fmt_rgb(s.albedo),
            fmt_f32(s.metallic),
            fmt_f32(s.roughness),
            fmt_rgb(s.emissive),
            fmt_f32(s.emissive_strength),
            fmt_f32(s.alpha),
            if s.transparent { "true" } else { "false" },
            if s.double_sided { "true" } else { "false" },
            fmt_opt_str(s.albedo_tex),
            fmt_opt_str(s.emissive_tex),
            fmt_opt_str(s.normal_tex),
        ));
    }
    j.push_str("  ],\n");

    // Islands
    j.push_str("  \"islands\": [\n");
    for (i, isl) in manifest.islands.iter().enumerate() {
        let comma = if i + 1 < manifest.islands.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"id\":\"{}\",\"label\":\"{}\",\"kind\":\"{}\",\"center\":{},\"radius\":{},\"height\":{},\"propSummary\":\"{}\",\"chainAnchor\":{},\"chainKind\":\"{}\",\"bobPhase\":{},\"bobAmp\":{}}}{comma}\n",
            json_escape(&isl.id),
            json_escape(&isl.label),
            json_escape(isl.kind),
            fmt_vec3_obj(isl.center, for_unity),
            fmt_f32(isl.radius),
            fmt_f32(isl.height),
            json_escape(&isl.prop_summary),
            fmt_vec3_obj(isl.chain_anchor, for_unity),
            json_escape(isl.chain_kind),
            fmt_f32(isl.bob_phase),
            fmt_f32(isl.bob_amp),
        ));
    }
    j.push_str("  ],\n");

    // Chains
    j.push_str("  \"chains\": [\n");
    for (i, ch) in manifest.chains.iter().enumerate() {
        let comma = if i + 1 < manifest.chains.len() { "," } else { "" };
        let (is_broken, broken_at) = match ch.broken_at {
            Some(t) => ("true", t),
            None => ("false", -1.0),
        };
        j.push_str(&format!(
            "    {{\"id\":\"{}\",\"fromIsland\":\"{}\",\"toIsland\":\"{}\",\"start\":{},\"end\":{},\"sag\":{},\"linkCount\":{},\"kind\":\"{}\",\"isBroken\":{is_broken},\"brokenAt\":{}}}{comma}\n",
            json_escape(&ch.id),
            json_escape(&ch.from_island),
            json_escape(&ch.to_island),
            fmt_vec3_obj(ch.start, for_unity),
            fmt_vec3_obj(ch.end, for_unity),
            fmt_f32(ch.sag),
            ch.link_count,
            json_escape(ch.kind),
            fmt_f32(broken_at),
        ));
    }
    j.push_str("  ],\n");

    // Lights
    j.push_str("  \"lights\": [\n");
    for (i, lt) in manifest.lights.iter().enumerate() {
        let comma = if i + 1 < manifest.lights.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"name\":\"{}\",\"kind\":\"{}\",\"pos\":{},\"dir\":{},\"color\":{},\"intensity\":{},\"range\":{}}}{comma}\n",
            json_escape(&lt.name),
            json_escape(lt.kind),
            fmt_vec3_obj(lt.pos, for_unity),
            fmt_vec3_obj(lt.dir, for_unity),
            fmt_rgb(lt.color),
            fmt_f32(lt.intensity),
            fmt_f32(lt.range),
        ));
    }
    j.push_str("  ],\n");

    // Cameras
    j.push_str("  \"cameras\": [\n");
    for (i, cam) in manifest.cameras.iter().enumerate() {
        let comma = if i + 1 < manifest.cameras.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"id\":\"{}\",\"label\":\"{}\",\"pos\":{},\"target\":{},\"fovDeg\":{}}}{comma}\n",
            json_escape(cam.id),
            json_escape(cam.label),
            fmt_vec3_obj(cam.pos, for_unity),
            fmt_vec3_obj(cam.target, for_unity),
            fmt_f32(cam.fov_deg),
        ));
    }
    j.push_str("  ],\n");

    // Particle Emitters
    j.push_str("  \"emitters\": [\n");
    for (i, em) in manifest.emitters.iter().enumerate() {
        let comma = if i + 1 < manifest.emitters.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"name\":\"{}\",\"center\":{},\"boxExtent\":{},\"color\":{},\"count\":{},\"isEmber\":{}}}{comma}\n",
            json_escape(&em.name),
            fmt_vec3_obj(em.center, for_unity),
            fmt_vec3_obj(em.box_extent, false),
            fmt_rgb(em.color),
            em.count,
            if em.is_ember { "true" } else { "false" },
        ));
    }
    j.push_str("  ],\n");

    // Group bounds (swap min/max Z when negating Z!)
    j.push_str("  \"groups\": [\n");
    for (i, g) in manifest.groups.iter().enumerate() {
        let comma = if i + 1 < manifest.groups.len() { "," } else { "" };
        let (min_v, max_v) = if for_unity {
            (
                Vec3::new(g.bounds.min.x, g.bounds.min.y, -g.bounds.max.z),
                Vec3::new(g.bounds.max.x, g.bounds.max.y, -g.bounds.min.z),
            )
        } else {
            (g.bounds.min, g.bounds.max)
        };
        j.push_str(&format!(
            "    {{\"name\":\"{}\",\"min\":{},\"max\":{},\"vertices\":{},\"triangles\":{}}}{comma}\n",
            json_escape(&g.name),
            fmt_vec3_obj(min_v, false),
            fmt_vec3_obj(max_v, false),
            g.vertices,
            g.triangles,
        ));
    }
    j.push_str("  ]\n");
    j.push_str("}\n");

    write_text(path, &j)
}

/// Write production-ready Unity Editor builder, runtime scripts, shaders, and README under `unity_dir`.
pub fn write_unity_package(unity_dir: &Path, manifest: &SceneManifest) -> Result<(), String> {
    write_text(
        &unity_dir.join("Editor").join("VoidRealmSceneBuilder.cs"),
        UNITY_SCENE_BUILDER_CS,
    )?;
    write_text(
        &unity_dir.join("Scripts").join("VoidRealmCameraController.cs"),
        UNITY_CAMERA_CONTROLLER_CS,
    )?;
    write_text(
        &unity_dir.join("Scripts").join("VoidRealmAtmosphere.cs"),
        UNITY_ATMOSPHERE_CS,
    )?;
    write_text(
        &unity_dir.join("Shaders").join("VoidRealmEnergyStream.shader"),
        SHADER_ENERGY_STREAM,
    )?;
    write_text(
        &unity_dir.join("Shaders").join("VoidRealmRuneGlow.shader"),
        SHADER_RUNE_GLOW,
    )?;

    let readme = build_readme_unity(manifest);
    write_text(&unity_dir.join("README_UNITY.md"), &readme)?;
    Ok(())
}

fn build_readme_unity(manifest: &SceneManifest) -> String {
    let mut group_table = String::new();
    for g in &manifest.groups {
        group_table.push_str(&format!(
            "| `{}.obj` | {} | {} |\n",
            g.name, g.vertices, g.triangles
        ));
    }

    format!(
        r#"# Void Realm Archipelago — Unity Package

Generated deterministically by the pure-Rust **Void Realm** procedural exporter (seed `{seed}`).

- **Total Vertices:** {verts}
- **Total Triangles:** {tris}
- **Islands:** {islands}
- **Chains:** {chains}
- **Lights:** {lights}
- **Particle Emitters:** {emitters}
- **Compatibility:** Unity 2022.3 LTS & Unity 6 (URP or Built-in Render Pipeline — auto-detected)

## Quick Start (One-Click Scene Build)

1. Copy `unity_export/Assets/VoidRealm/` into your Unity project's `Assets/` folder (`Assets/VoidRealm/`).
2. Wait for Unity to import the `.obj` meshes, PNG textures, shaders, and C# scripts.
3. In the Unity top menu, run:
   **`Void Realm -> Build Archipelago Scene`**
4. The builder automatically:
   - Reads `Assets/VoidRealm/Data/scene_manifest.json` using Unity's built-in `JsonUtility` (zero third-party packages required).
   - Configures texture import settings (sRGB, repeat/clamp, normal map mode for `stone_normal.png`).
   - Creates PBR materials in `Assets/VoidRealm/Materials/` (URP `Universal Render Pipeline/Lit` or Built-in `Standard`, plus HDR emission, transparency, and double-sided flags).
   - Creates and assigns the equirectangular **Skybox** (`VoidRealmSkybox.mat` using `Textures/void_realm_skybox.png`).
   - Instantiates every modular `.obj` under `VoidRealm_Archipelago`, assigns materials per submesh, adds `MeshCollider`s to walkable islands (`void_blade_island`, `castle_island`, `debris_islands`), and disables shadows on `energy_streams` and `light_beams`.
   - Places the directional moon rim light, fill lights, purple point lights, exponential squared void fog, and trilight ambient lighting.
   - Creates `ParticleSystem`s for void ash/dust, embers, and altar rising sparks.
   - Frames `Main Camera` at the exact Hero Shot and attaches `VoidRealmCameraController` and `VoidRealmAtmosphere`.
   - Saves the complete scene to **`Assets/VoidRealm/VoidRealm.unity`**.

## Modular Models

| File (`Assets/VoidRealm/Models/`) | Vertices | Triangles |
| --- | ---: | ---: |
{group_table}
Also included in `Assets/VoidRealm/Models/` is `void_realm.glb` (binary glTF 2.0, right-handed) if you prefer importing via **glTFast**.

> **Orientation Note:** The `.obj` files and `Data/scene_manifest.json` use left-handed Z-flipped coordinates (`z -> -z` with reversed winding). Depending on your Unity version's OBJ importer axis handling, compare the built scene against the Web View Hero Shot; if the archipelago appears mirrored left-to-right, set `VoidRealm_Archipelago` root `localScale` X to `-1` or adjust your OBJ import settings.

## Play Mode Controls (`VoidRealmCameraController`)

- **Keys `1` – `6`:** Smoothly transition between all 6 camera presets (Hero Shot, Void Blade Altar, Gothic Castle, Chain Web, Top-Down Map, Underside Spires).
- **Key `R`** (or menu **`Void Realm -> Reset Camera to Hero Shot`**): Return to Hero Shot.
- **Left Mouse Drag:** Orbit around pivot.
- **Right / Middle Mouse Drag:** Pan camera.
- **Mouse Wheel:** Zoom in/out.
- **WASD + Q/E** (hold **Shift** for boost): Free-fly movement.

> **Unity 6 Input Note:** If your project uses *Input System Package (New)* exclusively, switch **Project Settings -> Player -> Active Input Handling** to **Both** to enable camera controls.

## Customization

- **Bloom & Grading:** Add a Global Volume (URP) or Post-Process Volume (Built-in) with **Bloom** (Threshold `0.9`, Intensity `0.45–0.85`) and **ACES Tonemapping** to make HDR violet runes, altar cracks, and castle windows radiate cleanly.
- **Animated Atmosphere:** Tune pulse speed/amplitude, energy UV scroll speed, and bobbing amplitude directly on `VoidRealmAtmosphere` on the `VoidRealm_Archipelago` root object.
- **Optional Custom Shaders:**
  - `Shaders/VoidRealmEnergyStream.shader` (`VoidRealm/EnergyStream`): Additive dual-layer scrolling violet energy ribbon shader (applied automatically to `EnergyStream` if found).
  - `Shaders/VoidRealmRuneGlow.shader` (`VoidRealm/RuneGlow`): Fresnel + pulsing rune glow shader ready to assign onto `BladeRune`, `AltarCrack`, `ChainRune`, or `CastleWindow` for enhanced edge glow.
"#,
        seed = manifest.seed,
        verts = manifest.total_vertices,
        tris = manifest.total_triangles,
        islands = manifest.islands.len(),
        chains = manifest.chains.len(),
        lights = manifest.lights.len(),
        emitters = manifest.emitters.len(),
        group_table = group_table,
    )
}

const UNITY_SCENE_BUILDER_CS: &str = r#"#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace VoidRealm
{
    [Serializable]
    public class VoidRealmManifest
    {
        public int seed;
        public int totalVertices;
        public int totalTriangles;
        public string skyboxTex;
        public string mapTex;
        public MapBoundsDto mapBounds;
        public List<MaterialDto> materials = new List<MaterialDto>();
        public List<IslandDto> islands = new List<IslandDto>();
        public List<ChainDto> chains = new List<ChainDto>();
        public List<LightDto> lights = new List<LightDto>();
        public List<CameraDto> cameras = new List<CameraDto>();
        public List<EmitterDto> emitters = new List<EmitterDto>();
        public List<GroupDto> groups = new List<GroupDto>();
    }

    [Serializable]
    public class MapBoundsDto
    {
        public float centerX;
        public float centerZ;
        public float halfSpan;
    }

    [Serializable]
    public class MaterialDto
    {
        public int id;
        public string name;
        public float[] albedo;
        public float metallic;
        public float roughness;
        public float[] emissive;
        public float emissiveStrength;
        public float alpha;
        public bool transparent;
        public bool doubleSided;
        public string albedoTex;
        public string emissiveTex;
        public string normalTex;
    }

    [Serializable]
    public class IslandDto
    {
        public string id;
        public string label;
        public string kind;
        public Vector3 center;
        public float radius;
        public float height;
        public string propSummary;
        public Vector3 chainAnchor;
        public string chainKind;
        public float bobPhase;
        public float bobAmp;
    }

    [Serializable]
    public class ChainDto
    {
        public string id;
        public string fromIsland;
        public string toIsland;
        public Vector3 start;
        public Vector3 end;
        public float sag;
        public int linkCount;
        public string kind;
        public bool isBroken;
        public float brokenAt;
    }

    [Serializable]
    public class LightDto
    {
        public string name;
        public string kind;
        public Vector3 pos;
        public Vector3 dir;
        public float[] color;
        public float intensity;
        public float range;
    }

    [Serializable]
    public class CameraDto
    {
        public string id;
        public string label;
        public Vector3 pos;
        public Vector3 target;
        public float fovDeg;
    }

    [Serializable]
    public class EmitterDto
    {
        public string name;
        public Vector3 center;
        public Vector3 boxExtent;
        public float[] color;
        public int count;
        public bool isEmber;
    }

    [Serializable]
    public class GroupDto
    {
        public string name;
        public Vector3 min;
        public Vector3 max;
        public int vertices;
        public int triangles;
    }

    public static class VoidRealmSceneBuilder
    {
        private const string RootAssetDir = "Assets/VoidRealm";
        private const string ManifestPath = RootAssetDir + "/Data/scene_manifest.json";
        private const string TexturesDir = RootAssetDir + "/Textures";
        private const string ModelsDir = RootAssetDir + "/Models";
        private const string MaterialsDir = RootAssetDir + "/Materials";
        private const string ScenePath = RootAssetDir + "/VoidRealm.unity";

        private static readonly HashSet<string> ColliderGroups = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "void_blade_island",
            "castle_island",
            "debris_islands"
        };

        private static readonly HashSet<string> NoShadowGroups = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "energy_streams",
            "light_beams"
        };

        [MenuItem("Void Realm/Build Archipelago Scene")]
        public static void BuildArchipelagoScene()
        {
            VoidRealmManifest manifest = LoadManifest();
            if (manifest == null)
            {
                return;
            }

            Directory.CreateDirectory(MaterialsDir);
            AssetDatabase.Refresh();

            bool isUrp = IsUrpActive();
            Debug.Log($"[VoidRealm] Building archipelago scene (seed={manifest.seed}, tris={manifest.totalTriangles}, pipeline={(isUrp ? "URP" : "Built-in")})");

            ConfigureTextures();
            Dictionary<string, Material> materials = CreateOrUpdateMaterials(manifest, isUrp);
            Material skyboxMat = CreateOrUpdateSkybox(manifest);

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            RenderSettings.skybox = skyboxMat;
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = new Color(0.032f, 0.018f, 0.068f, 1.0f);
            RenderSettings.fogDensity = 0.0046f;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.24f, 0.20f, 0.38f, 1.0f);
            RenderSettings.ambientEquatorColor = new Color(0.18f, 0.11f, 0.28f, 1.0f);
            RenderSettings.ambientGroundColor = new Color(0.06f, 0.04f, 0.11f, 1.0f);

            GameObject root = new GameObject("VoidRealm_Archipelago");
            VoidRealmAtmosphere atmosphere = root.AddComponent<VoidRealmAtmosphere>();

            InstantiateModels(root.transform, materials, atmosphere);
            CreateLights(root.transform, manifest);
            CreateParticles(root.transform, manifest, isUrp);
            CreateMainCamera(manifest);

            RegisterAtmosphereMaterials(atmosphere, materials);

            EditorSceneManager.MarkSceneDirty(scene);
            bool saved = EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            if (saved)
            {
                Debug.Log($"[VoidRealm] Saved complete scene to {ScenePath}");
            }
            else
            {
                Debug.LogError($"[VoidRealm] Failed to save scene to {ScenePath}");
            }
        }

        [MenuItem("Void Realm/Reset Camera to Hero Shot")]
        public static void ResetCameraToHeroShot()
        {
            VoidRealmManifest manifest = LoadManifest();
            if (manifest == null || manifest.cameras == null || manifest.cameras.Count == 0)
            {
                return;
            }

            Camera cam = Camera.main;
            if (cam == null)
            {
                Debug.LogWarning("[VoidRealm] No MainCamera found in the active scene.");
                return;
            }

            CameraDto hero = manifest.cameras[0];
            Undo.RecordObject(cam.transform, "Reset Void Realm Camera");
            cam.transform.position = hero.pos;
            cam.transform.LookAt(hero.target, Vector3.up);
            cam.fieldOfView = hero.fovDeg > 1f ? hero.fovDeg : 44f;

            VoidRealmCameraController ctrl = cam.GetComponent<VoidRealmCameraController>();
            if (ctrl != null)
            {
                ctrl.SnapToPreset(0);
            }
        }

        private static VoidRealmManifest LoadManifest()
        {
            if (!File.Exists(ManifestPath))
            {
                Debug.LogError($"[VoidRealm] Manifest not found at {ManifestPath}. Copy unity_export/Assets/VoidRealm into Assets/.");
                return null;
            }
            string json = File.ReadAllText(ManifestPath);
            VoidRealmManifest manifest = JsonUtility.FromJson<VoidRealmManifest>(json);
            if (manifest == null)
            {
                Debug.LogError("[VoidRealm] Failed to deserialize scene_manifest.json.");
            }
            return manifest;
        }

        private static bool IsUrpActive()
        {
            RenderPipelineAsset rp = GraphicsSettings.currentRenderPipeline;
            if (rp == null) return false;
            return rp.GetType().Name.IndexOf("Universal", StringComparison.OrdinalIgnoreCase) >= 0
                && Shader.Find("Universal Render Pipeline/Lit") != null;
        }

        private static void ConfigureTextures()
        {
            string[] guids = AssetDatabase.FindAssets("t:Texture2D", new[] { TexturesDir });
            foreach (string guid in guids)
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                TextureImporter importer = AssetImporter.GetAtPath(path) as TextureImporter;
                if (importer == null) continue;

                string file = Path.GetFileName(path).ToLowerInvariant();
                bool changed = false;

                if (file.Contains("normal"))
                {
                    if (importer.textureType != TextureImporterType.NormalMap)
                    {
                        importer.textureType = TextureImporterType.NormalMap;
                        changed = true;
                    }
                    if (importer.sRGBTexture)
                    {
                        importer.sRGBTexture = false;
                        changed = true;
                    }
                    if (importer.wrapMode != TextureWrapMode.Repeat)
                    {
                        importer.wrapMode = TextureWrapMode.Repeat;
                        changed = true;
                    }
                }
                else if (file.Contains("skybox"))
                {
                    if (!importer.sRGBTexture) { importer.sRGBTexture = true; changed = true; }
                    if (importer.wrapModeU != TextureWrapMode.Repeat) { importer.wrapModeU = TextureWrapMode.Repeat; changed = true; }
                    if (importer.wrapModeV != TextureWrapMode.Clamp) { importer.wrapModeV = TextureWrapMode.Clamp; changed = true; }
                    if (importer.maxTextureSize < 4096) { importer.maxTextureSize = 4096; changed = true; }
                    if (importer.mipmapEnabled) { importer.mipmapEnabled = false; changed = true; }
                }
                else
                {
                    if (!importer.sRGBTexture) { importer.sRGBTexture = true; changed = true; }
                    TextureWrapMode desiredWrap = file.Contains("altar") || file.Contains("window") || file.Contains("blade_rune") || file.Contains("map")
                        ? TextureWrapMode.Clamp
                        : TextureWrapMode.Repeat;
                    if (importer.wrapMode != desiredWrap)
                    {
                        importer.wrapMode = desiredWrap;
                        changed = true;
                    }
                    if (!importer.mipmapEnabled)
                    {
                        importer.mipmapEnabled = true;
                        changed = true;
                    }
                }

                if (changed)
                {
                    importer.SaveAndReimport();
                }
            }
        }

        private static Texture2D LoadTex(string filename)
        {
            if (string.IsNullOrEmpty(filename)) return null;
            return AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesDir + "/" + filename);
        }

        private static Color ArrToColor(float[] c, float a = 1f)
        {
            if (c == null || c.Length < 3) return new Color(1f, 1f, 1f, a);
            return new Color(c[0], c[1], c[2], a);
        }

        private static Dictionary<string, Material> CreateOrUpdateMaterials(VoidRealmManifest manifest, bool isUrp)
        {
            Dictionary<string, Material> map = new Dictionary<string, Material>(StringComparer.OrdinalIgnoreCase);
            Shader litShader = isUrp
                ? Shader.Find("Universal Render Pipeline/Lit")
                : Shader.Find("Standard");
            if (litShader == null)
            {
                litShader = Shader.Find("Standard");
            }
            Shader energyShader = Shader.Find("VoidRealm/EnergyStream");

            foreach (MaterialDto dto in manifest.materials)
            {
                string matPath = $"{MaterialsDir}/{dto.name}.mat";
                Material mat = AssetDatabase.LoadAssetAtPath<Material>(matPath);
                bool useEnergyShader = dto.name.Equals("EnergyStream", StringComparison.OrdinalIgnoreCase) && energyShader != null;
                Shader targetShader = useEnergyShader ? energyShader : litShader;

                if (mat == null)
                {
                    mat = new Material(targetShader) { name = dto.name };
                    AssetDatabase.CreateAsset(mat, matPath);
                }
                else
                {
                    mat.shader = targetShader;
                }

                Color baseCol = ArrToColor(dto.albedo, dto.alpha);
                Color emCol = ArrToColor(dto.emissive, 1f) * Mathf.Max(0f, dto.emissiveStrength);
                Texture2D albedoTex = LoadTex(dto.albedoTex);
                Texture2D emissiveTex = LoadTex(dto.emissiveTex);
                Texture2D normalTex = LoadTex(dto.normalTex);

                if (useEnergyShader)
                {
                    mat.SetColor("_Color", baseCol);
                    mat.SetColor("_EmissionColor", emCol);
                    mat.SetFloat("_Intensity", Mathf.Max(0.8f, dto.emissiveStrength * 0.75f));
                    mat.renderQueue = (int)RenderQueue.Transparent;
                }
                else
                {
                    if (isUrp)
                    {
                        mat.SetColor("_BaseColor", baseCol);
                        if (albedoTex != null) mat.SetTexture("_BaseMap", albedoTex);
                        mat.SetFloat("_Metallic", dto.metallic);
                        mat.SetFloat("_Smoothness", 1f - dto.roughness);
                        mat.SetFloat("_Cull", dto.doubleSided ? (float)CullMode.Off : (float)CullMode.Back);

                        if (dto.transparent)
                        {
                            mat.SetFloat("_Surface", 1f);
                            mat.SetFloat("_Blend", 0f);
                            mat.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
                            mat.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
                            mat.SetFloat("_ZWrite", 0f);
                            mat.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                            mat.SetOverrideTag("RenderType", "Transparent");
                            mat.renderQueue = (int)RenderQueue.Transparent;
                        }
                        else
                        {
                            mat.SetFloat("_Surface", 0f);
                            mat.SetFloat("_ZWrite", 1f);
                            mat.DisableKeyword("_SURFACE_TYPE_TRANSPARENT");
                            mat.SetOverrideTag("RenderType", "Opaque");
                            mat.renderQueue = -1;
                        }
                    }
                    else
                    {
                        mat.SetColor("_Color", baseCol);
                        if (albedoTex != null) mat.SetTexture("_MainTex", albedoTex);
                        mat.SetFloat("_Metallic", dto.metallic);
                        mat.SetFloat("_Glossiness", 1f - dto.roughness);
                        mat.SetFloat("_Cull", dto.doubleSided ? (float)CullMode.Off : (float)CullMode.Back);

                        if (dto.transparent)
                        {
                            mat.SetFloat("_Mode", 2f); // Fade (SrcAlpha / OneMinusSrcAlpha)
                            mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                            mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                            mat.SetInt("_ZWrite", 0);
                            mat.DisableKeyword("_ALPHATEST_ON");
                            mat.EnableKeyword("_ALPHABLEND_ON");
                            mat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                            mat.SetOverrideTag("RenderType", "Transparent");
                            mat.renderQueue = (int)RenderQueue.Transparent;
                        }
                        else
                        {
                            mat.SetFloat("_Mode", 0f);
                            mat.SetInt("_SrcBlend", (int)BlendMode.One);
                            mat.SetInt("_DstBlend", (int)BlendMode.Zero);
                            mat.SetInt("_ZWrite", 1);
                            mat.DisableKeyword("_ALPHATEST_ON");
                            mat.DisableKeyword("_ALPHABLEND_ON");
                            mat.DisableKeyword("_ALPHAPREMULTIPLY_ON");
                            mat.SetOverrideTag("RenderType", "Opaque");
                            mat.renderQueue = -1;
                        }
                    }

                    if (normalTex != null)
                    {
                        mat.SetTexture("_BumpMap", normalTex);
                        float bumpScale = dto.name.Equals("ChainIron", StringComparison.OrdinalIgnoreCase) ? 1.25f : 1.0f;
                        mat.SetFloat("_BumpScale", bumpScale);
                        mat.EnableKeyword("_NORMALMAP");
                    }

                    if (dto.emissiveStrength > 0.001f || emissiveTex != null)
                    {
                        mat.EnableKeyword("_EMISSION");
                        mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
                        mat.SetColor("_EmissionColor", emCol);
                        if (emissiveTex != null) mat.SetTexture("_EmissionMap", emissiveTex);
                    }
                    else
                    {
                        mat.DisableKeyword("_EMISSION");
                        mat.SetColor("_EmissionColor", Color.black);
                    }
                }

                EditorUtility.SetDirty(mat);
                map[dto.name] = mat;
            }

            return map;
        }

        private static Material CreateOrUpdateSkybox(VoidRealmManifest manifest)
        {
            string skyPath = MaterialsDir + "/VoidRealmSkybox.mat";
            Shader panoShader = Shader.Find("Skybox/Panoramic");
            Material sky = AssetDatabase.LoadAssetAtPath<Material>(skyPath);
            if (sky == null)
            {
                sky = new Material(panoShader != null ? panoShader : Shader.Find("Skybox/Procedural"))
                {
                    name = "VoidRealmSkybox"
                };
                AssetDatabase.CreateAsset(sky, skyPath);
            }
            else if (panoShader != null)
            {
                sky.shader = panoShader;
            }

            string texName = string.IsNullOrEmpty(manifest.skyboxTex) ? "void_realm_skybox.png" : manifest.skyboxTex;
            Texture2D skyTex = LoadTex(texName);
            if (skyTex != null)
            {
                sky.SetTexture("_MainTex", skyTex);
            }
            if (sky.HasProperty("_Mapping")) sky.SetFloat("_Mapping", 1f);
            if (sky.HasProperty("_ImageType")) sky.SetFloat("_ImageType", 0f);
            if (sky.HasProperty("_Exposure")) sky.SetFloat("_Exposure", 1.15f);
            if (sky.HasProperty("_Tint")) sky.SetColor("_Tint", new Color(0.58f, 0.56f, 0.66f, 1f));
            if (sky.HasProperty("_Rotation")) sky.SetFloat("_Rotation", 0f);

            EditorUtility.SetDirty(sky);
            return sky;
        }

        private static Material MatchMaterial(string rawName, Dictionary<string, Material> materials)
        {
            if (string.IsNullOrEmpty(rawName)) return null;
            string cleaned = rawName.Replace(" (Instance)", "").Trim();
            if (materials.TryGetValue(cleaned, out Material exact)) return exact;

            if (cleaned.EndsWith("Mat", StringComparison.OrdinalIgnoreCase))
            {
                string trimmed = cleaned.Substring(0, cleaned.Length - 3);
                if (materials.TryGetValue(trimmed, out Material trimmedMat)) return trimmedMat;
            }

            foreach (KeyValuePair<string, Material> kv in materials)
            {
                if (cleaned.IndexOf(kv.Key, StringComparison.OrdinalIgnoreCase) >= 0)
                {
                    return kv.Value;
                }
            }
            return null;
        }

        private static void InstantiateModels(
            Transform parent,
            Dictionary<string, Material> materials,
            VoidRealmAtmosphere atmosphere)
        {
            if (!Directory.Exists(ModelsDir))
            {
                Debug.LogError($"[VoidRealm] Models directory missing: {ModelsDir}");
                return;
            }

            string[] objPaths = Directory.GetFiles(ModelsDir, "*.obj");
            Array.Sort(objPaths, StringComparer.OrdinalIgnoreCase);

            foreach (string fsPath in objPaths)
            {
                string assetPath = fsPath.Replace("\\", "/");
                GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
                if (prefab == null)
                {
                    Debug.LogWarning($"[VoidRealm] Could not load OBJ prefab: {assetPath}");
                    continue;
                }

                string groupName = Path.GetFileNameWithoutExtension(assetPath);
                GameObject instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, parent);
                if (instance == null)
                {
                    instance = UnityEngine.Object.Instantiate(prefab, parent);
                }
                instance.name = groupName;
                instance.transform.localPosition = Vector3.zero;
                instance.transform.localRotation = Quaternion.identity;
                instance.transform.localScale = Vector3.one;

                bool addColliders = ColliderGroups.Contains(groupName);
                bool disableShadows = NoShadowGroups.Contains(groupName);

                MeshRenderer[] renderers = instance.GetComponentsInChildren<MeshRenderer>(true);
                foreach (MeshRenderer mr in renderers)
                {
                    Material[] slots = mr.sharedMaterials;
                    bool isTransparentGroup = disableShadows;
                    for (int i = 0; i < slots.Length; i++)
                    {
                        Material matched = slots[i] != null ? MatchMaterial(slots[i].name, materials) : null;
                        if (matched == null)
                        {
                            matched = MatchMaterial(mr.gameObject.name, materials);
                        }
                        if (matched != null)
                        {
                            slots[i] = matched;
                            if (matched.name.Equals("EnergyStream", StringComparison.OrdinalIgnoreCase)
                                || matched.name.Equals("LightBeam", StringComparison.OrdinalIgnoreCase))
                            {
                                isTransparentGroup = true;
                            }
                        }
                    }
                    mr.sharedMaterials = slots;

                    if (isTransparentGroup)
                    {
                        mr.shadowCastingMode = ShadowCastingMode.Off;
                        mr.receiveShadows = false;
                    }

                    if (addColliders && !isTransparentGroup)
                    {
                        MeshFilter mf = mr.GetComponent<MeshFilter>();
                        if (mf != null && mf.sharedMesh != null && mr.GetComponent<MeshCollider>() == null)
                        {
                            MeshCollider mc = mr.gameObject.AddComponent<MeshCollider>();
                            mc.sharedMesh = mf.sharedMesh;
                        }
                    }
                }

                if (groupName.Equals("debris_islands", StringComparison.OrdinalIgnoreCase))
                {
                    atmosphere.AddBobTarget(instance.transform, 0.35f, 0.22f, 0.0f);
                }
                else if (groupName.Equals("energy_streams", StringComparison.OrdinalIgnoreCase))
                {
                    atmosphere.AddBobTarget(instance.transform, 0.20f, 0.45f, 1.2f);
                }
            }
        }

        private static void CreateLights(Transform parent, VoidRealmManifest manifest)
        {
            GameObject group = new GameObject("VoidRealm_Lights");
            group.transform.SetParent(parent, false);

            foreach (LightDto dto in manifest.lights)
            {
                GameObject go = new GameObject(dto.name);
                go.transform.SetParent(group.transform, false);
                go.transform.position = dto.pos;

                Light lt = go.AddComponent<Light>();
                lt.color = ArrToColor(dto.color, 1f);
                lt.intensity = Mathf.Max(0.05f, dto.intensity);

                if (string.Equals(dto.kind, "directional", StringComparison.OrdinalIgnoreCase))
                {
                    lt.type = LightType.Directional;
                    Vector3 forward = dto.dir.sqrMagnitude > 1e-6f ? dto.dir.normalized : Vector3.down;
                    go.transform.rotation = Quaternion.LookRotation(forward, Vector3.up);
                    bool isHeroRim = dto.name.IndexOf("Moon", StringComparison.OrdinalIgnoreCase) >= 0;
                    lt.shadows = isHeroRim ? LightShadows.Soft : LightShadows.None;
                }
                else
                {
                    lt.type = LightType.Point;
                    lt.range = dto.range > 0.5f ? dto.range : 28f;
                    lt.shadows = LightShadows.None;
                }
            }
        }

        private static void CreateParticles(Transform parent, VoidRealmManifest manifest, bool isUrp)
        {
            GameObject group = new GameObject("VoidRealm_Particles");
            group.transform.SetParent(parent, false);

            Shader pShader = isUrp
                ? Shader.Find("Universal Render Pipeline/Particles/Unlit")
                : Shader.Find("Particles/Standard Unlit");
            if (pShader == null)
            {
                pShader = Shader.Find("Legacy Shaders/Particles/Additive");
            }

            foreach (EmitterDto dto in manifest.emitters)
            {
                GameObject go = new GameObject(dto.name);
                go.transform.SetParent(group.transform, false);
                go.transform.position = dto.center;

                ParticleSystem ps = go.AddComponent<ParticleSystem>();
                ParticleSystem.MainModule main = ps.main;
                main.loop = true;
                main.prewarm = true;
                main.maxParticles = Mathf.Max(32, dto.count);
                main.simulationSpace = ParticleSystemSimulationSpace.World;
                main.startLifetime = dto.isEmber ? new ParticleSystem.MinMaxCurve(4f, 9f) : new ParticleSystem.MinMaxCurve(8f, 16f);
                main.startSpeed = dto.isEmber ? new ParticleSystem.MinMaxCurve(0.6f, 2.1f) : new ParticleSystem.MinMaxCurve(0.15f, 0.55f);
                main.startSize = dto.isEmber ? new ParticleSystem.MinMaxCurve(0.14f, 0.42f) : new ParticleSystem.MinMaxCurve(0.18f, 0.52f);
                Color pCol = ArrToColor(dto.color, dto.isEmber ? 0.9f : 0.42f);
                main.startColor = pCol;
                main.gravityModifier = dto.isEmber ? -0.025f : -0.004f;

                ParticleSystem.EmissionModule emission = ps.emission;
                emission.rateOverTime = Mathf.Max(8f, dto.count / (dto.isEmber ? 5.5f : 11f));

                ParticleSystem.ShapeModule shape = ps.shape;
                shape.shapeType = ParticleSystemShapeType.Box;
                shape.scale = new Vector3(
                    Mathf.Max(0.5f, dto.boxExtent.x),
                    Mathf.Max(0.5f, dto.boxExtent.y),
                    Mathf.Max(0.5f, dto.boxExtent.z)
                );

                ParticleSystem.VelocityOverLifetimeModule vel = ps.velocityOverLifetime;
                vel.enabled = true;
                vel.y = new ParticleSystem.MinMaxCurve(dto.isEmber ? 0.4f : 0.05f, dto.isEmber ? 1.8f : 0.25f);
                vel.x = new ParticleSystem.MinMaxCurve(-0.35f, 0.35f);
                vel.z = new ParticleSystem.MinMaxCurve(-0.35f, 0.35f);

                ParticleSystem.ColorOverLifetimeModule colLife = ps.colorOverLifetime;
                colLife.enabled = true;
                Gradient grad = new Gradient();
                grad.SetKeys(
                    new[] { new GradientColorKey(pCol, 0f), new GradientColorKey(pCol, 1f) },
                    new[]
                    {
                        new GradientAlphaKey(0f, 0f),
                        new GradientAlphaKey(dto.isEmber ? 0.95f : 0.45f, 0.2f),
                        new GradientAlphaKey(dto.isEmber ? 0.7f : 0.3f, 0.75f),
                        new GradientAlphaKey(0f, 1f)
                    }
                );
                colLife.color = grad;

                ParticleSystemRenderer psr = go.GetComponent<ParticleSystemRenderer>();
                psr.shadowCastingMode = ShadowCastingMode.Off;
                psr.receiveShadows = false;
                if (pShader != null)
                {
                    Material pMat = new Material(pShader) { name = dto.name + "_Mat" };
                    Color matCol = pCol;
                    pMat.SetColor(pMat.HasProperty("_BaseColor") ? "_BaseColor" : "_Color", matCol);
                    Texture2D softDot = AssetDatabase.GetBuiltinExtraResource<Texture2D>("Default-Particle.psd");
                    if (softDot != null)
                    {
                        if (pMat.HasProperty("_BaseMap")) pMat.SetTexture("_BaseMap", softDot);
                        if (pMat.HasProperty("_MainTex")) pMat.SetTexture("_MainTex", softDot);
                    }
                    if (pMat.HasProperty("_Surface")) pMat.SetFloat("_Surface", 1f);
                    if (pMat.HasProperty("_Blend")) pMat.SetFloat("_Blend", 2f);
                    if (pMat.HasProperty("_Mode")) pMat.SetFloat("_Mode", 4f);
                    if (pMat.HasProperty("_SrcBlend")) pMat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                    if (pMat.HasProperty("_DstBlend")) pMat.SetInt("_DstBlend", (int)BlendMode.One);
                    if (pMat.HasProperty("_ZWrite")) pMat.SetInt("_ZWrite", 0);
                    pMat.renderQueue = (int)RenderQueue.Transparent;
                    string pMatPath = $"{MaterialsDir}/{dto.name}_Particle.mat";
                    Material existing = AssetDatabase.LoadAssetAtPath<Material>(pMatPath);
                    if (existing == null)
                    {
                        AssetDatabase.CreateAsset(pMat, pMatPath);
                        psr.sharedMaterial = pMat;
                    }
                    else
                    {
                        psr.sharedMaterial = existing;
                    }
                }
            }
        }

        private static void CreateMainCamera(VoidRealmManifest manifest)
        {
            GameObject camGo = new GameObject("Main Camera");
            camGo.tag = "MainCamera";
            Camera cam = camGo.AddComponent<Camera>();
            cam.nearClipPlane = 0.5f;
            cam.farClipPlane = 1600f;
            cam.allowHDR = true;
            cam.clearFlags = CameraClearFlags.Skybox;
            camGo.AddComponent<AudioListener>();

            VoidRealmCameraController ctrl = camGo.AddComponent<VoidRealmCameraController>();
            List<VoidRealmCameraController.Preset> presets = new List<VoidRealmCameraController.Preset>();
            foreach (CameraDto dto in manifest.cameras)
            {
                presets.Add(new VoidRealmCameraController.Preset
                {
                    id = dto.id,
                    label = dto.label,
                    position = dto.pos,
                    target = dto.target,
                    fov = dto.fovDeg > 1f ? dto.fovDeg : 44f
                });
            }
            ctrl.SetPresets(presets.ToArray());

            if (presets.Count > 0)
            {
                camGo.transform.position = presets[0].position;
                camGo.transform.LookAt(presets[0].target, Vector3.up);
                cam.fieldOfView = presets[0].fov;
                ctrl.SnapToPreset(0);
            }
        }

        private static void RegisterAtmosphereMaterials(
            VoidRealmAtmosphere atmosphere,
            Dictionary<string, Material> materials)
        {
            string[] pulseNames = { "BladeRune", "AltarCrack", "ChainRune", "CastleWindow" };
            List<Material> pulseMats = new List<Material>();
            foreach (string name in pulseNames)
            {
                if (materials.TryGetValue(name, out Material mat))
                {
                    pulseMats.Add(mat);
                }
            }
            atmosphere.pulsingMaterials = pulseMats.ToArray();

            if (materials.TryGetValue("EnergyStream", out Material streamMat))
            {
                atmosphere.energyStreamMaterial = streamMat;
            }
        }
    }
}
#endif
"#;

const UNITY_CAMERA_CONTROLLER_CS: &str = r#"using System;
using UnityEngine;

namespace VoidRealm
{
    /// <summary>
    /// Smooth orbit / pan / zoom / WASD fly camera with keys 1-6 jumping
    /// between Void Realm cinematic presets and R returning to the Hero Shot.
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public class VoidRealmCameraController : MonoBehaviour
    {
        [Serializable]
        public struct Preset
        {
            public string id;
            public string label;
            public Vector3 position;
            public Vector3 target;
            public float fov;
        }

        [Header("Presets (Keys 1-6)")]
        [SerializeField] private Preset[] presets = Array.Empty<Preset>();

        [Header("Motion Tuning")]
        public float transitionSharpness = 5.5f;
        public float orbitSpeed = 0.28f;
        public float panSpeed = 0.08f;
        public float zoomSpeed = 8.0f;
        public float flySpeed = 24.0f;
        public float boostMultiplier = 2.8f;

        private Camera _cam;
        private Vector3 _pivot = Vector3.zero;
        private float _yaw;
        private float _pitch;
        private float _distance = 60f;
        private bool _transitioning;
        private Vector3 _goalPos;
        private Vector3 _goalTarget;
        private float _goalFov = 44f;
        private Vector3 _lastMouse;

        public Preset[] Presets => presets;

        public void SetPresets(Preset[] newPresets)
        {
            presets = newPresets ?? Array.Empty<Preset>();
        }

        private void Awake()
        {
            _cam = GetComponent<Camera>();
            SyncOrbitFromTransform(Vector3.zero);
            if (presets != null && presets.Length > 0)
            {
                SyncOrbitFromTransform(presets[0].target);
            }
        }

        private void SyncOrbitFromTransform(Vector3 pivot)
        {
            _pivot = pivot;
            Vector3 offset = transform.position - _pivot;
            _distance = Mathf.Max(2f, offset.magnitude);
            Vector3 dir = offset / _distance;
            _pitch = Mathf.Asin(Mathf.Clamp(dir.y, -0.985f, 0.985f)) * Mathf.Rad2Deg;
            _yaw = Mathf.Atan2(dir.x, dir.z) * Mathf.Rad2Deg;
        }

        public void GoToPreset(int index)
        {
            if (presets == null || index < 0 || index >= presets.Length) return;
            _goalPos = presets[index].position;
            _goalTarget = presets[index].target;
            _goalFov = presets[index].fov > 1f ? presets[index].fov : 44f;
            _transitioning = true;
        }

        public void SnapToPreset(int index)
        {
            if (presets == null || index < 0 || index >= presets.Length) return;
            if (_cam == null) _cam = GetComponent<Camera>();
            transform.position = presets[index].position;
            transform.LookAt(presets[index].target, Vector3.up);
            _cam.fieldOfView = presets[index].fov > 1f ? presets[index].fov : 44f;
            _transitioning = false;
            SyncOrbitFromTransform(presets[index].target);
        }

        private void Update()
        {
            HandleInput();

            if (_transitioning)
            {
                float t = 1f - Mathf.Exp(-transitionSharpness * Time.unscaledDeltaTime);
                transform.position = Vector3.Lerp(transform.position, _goalPos, t);
                Vector3 currentPivot = Vector3.Lerp(_pivot, _goalTarget, t);
                transform.LookAt(currentPivot, Vector3.up);
                _cam.fieldOfView = Mathf.Lerp(_cam.fieldOfView, _goalFov, t);
                SyncOrbitFromTransform(currentPivot);

                if (Vector3.Distance(transform.position, _goalPos) < 0.08f
                    && Vector3.Distance(_pivot, _goalTarget) < 0.08f)
                {
                    transform.position = _goalPos;
                    transform.LookAt(_goalTarget, Vector3.up);
                    _cam.fieldOfView = _goalFov;
                    SyncOrbitFromTransform(_goalTarget);
                    _transitioning = false;
                }
            }
        }

        private void HandleInput()
        {
#if ENABLE_LEGACY_INPUT_MANAGER || !ENABLE_INPUT_SYSTEM
            if (Input.GetKeyDown(KeyCode.Alpha1)) GoToPreset(0);
            else if (Input.GetKeyDown(KeyCode.Alpha2)) GoToPreset(1);
            else if (Input.GetKeyDown(KeyCode.Alpha3)) GoToPreset(2);
            else if (Input.GetKeyDown(KeyCode.Alpha4)) GoToPreset(3);
            else if (Input.GetKeyDown(KeyCode.Alpha5)) GoToPreset(4);
            else if (Input.GetKeyDown(KeyCode.Alpha6)) GoToPreset(5);
            else if (Input.GetKeyDown(KeyCode.R)) GoToPreset(0);

            Vector3 mouse = Input.mousePosition;
            if (Input.GetMouseButtonDown(0) || Input.GetMouseButtonDown(1) || Input.GetMouseButtonDown(2))
            {
                _lastMouse = mouse;
            }

            Vector3 delta = mouse - _lastMouse;
            bool userMoved = false;

            if (Input.GetMouseButton(0))
            {
                _transitioning = false;
                _yaw += delta.x * orbitSpeed;
                _pitch = Mathf.Clamp(_pitch - delta.y * orbitSpeed, -84f, 84f);
                userMoved = true;
            }
            else if (Input.GetMouseButton(1) || Input.GetMouseButton(2))
            {
                _transitioning = false;
                float scale = panSpeed * Mathf.Max(0.4f, _distance * 0.025f);
                _pivot += (-transform.right * delta.x - transform.up * delta.y) * scale;
                userMoved = true;
            }

            float scroll = Input.mouseScrollDelta.y;
            if (Mathf.Abs(scroll) > 0.001f)
            {
                _transitioning = false;
                _distance = Mathf.Clamp(_distance - scroll * zoomSpeed * (0.25f + _distance * 0.015f), 4f, 280f);
                userMoved = true;
            }

            float speed = flySpeed * (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift) ? boostMultiplier : 1f);
            Vector3 move = Vector3.zero;
            if (Input.GetKey(KeyCode.W)) move += transform.forward;
            if (Input.GetKey(KeyCode.S)) move -= transform.forward;
            if (Input.GetKey(KeyCode.D)) move += transform.right;
            if (Input.GetKey(KeyCode.A)) move -= transform.right;
            if (Input.GetKey(KeyCode.E)) move += Vector3.up;
            if (Input.GetKey(KeyCode.Q)) move -= Vector3.up;

            if (move.sqrMagnitude > 0.001f)
            {
                _transitioning = false;
                _pivot += move.normalized * (speed * Time.unscaledDeltaTime);
                userMoved = true;
            }

            if (userMoved)
            {
                Quaternion rot = Quaternion.Euler(-_pitch, _yaw, 0f);
                Vector3 back = rot * Vector3.forward;
                transform.position = _pivot + back * _distance;
                transform.LookAt(_pivot, Vector3.up);
            }

            _lastMouse = mouse;
#endif
        }
    }
}
"#;

const UNITY_ATMOSPHERE_CS: &str = r#"using System;
using System.Collections.Generic;
using UnityEngine;

namespace VoidRealm
{
    /// <summary>
    /// Animates pulsing HDR emissive runes (BladeRune, AltarCrack, ChainRune, CastleWindow),
    /// scrolls EnergyStream UVs, and applies gentle vertical bobbing to floating accent groups.
    /// Clones materials at runtime so project assets are never dirtied during Play Mode.
    /// </summary>
    public class VoidRealmAtmosphere : MonoBehaviour
    {
        [Serializable]
        public struct BobTarget
        {
            public Transform target;
            public float amplitude;
            public float speed;
            public float phase;
            [HideInInspector] public Vector3 baseLocalPos;
        }

        [Header("Emissive Rune Pulse")]
        public Material[] pulsingMaterials = Array.Empty<Material>();
        public float pulseSpeed = 1.45f;
        [Range(0f, 0.7f)] public float pulseDepth = 0.24f;

        [Header("Energy Stream Scroll")]
        public Material energyStreamMaterial;
        public float streamScrollSpeed = 0.42f;

        [Header("Floating Bobbing")]
        public List<BobTarget> bobTargets = new List<BobTarget>();

        private readonly List<Material> _runtimeClones = new List<Material>();
        private readonly List<Color> _baseEmissions = new List<Color>();
        private Material _runtimeStreamMat;
        private static readonly int EmissionColorId = Shader.PropertyToID("_EmissionColor");
        private static readonly int ScrollSpeedId = Shader.PropertyToID("_ScrollSpeed");
        private static readonly int MainTexId = Shader.PropertyToID("_MainTex");

        public void AddBobTarget(Transform target, float amplitude, float speed, float phase)
        {
            if (target == null) return;
            bobTargets.Add(new BobTarget
            {
                target = target,
                amplitude = amplitude,
                speed = speed,
                phase = phase,
                baseLocalPos = target.localPosition
            });
        }

        private void Start()
        {
            for (int i = 0; i < bobTargets.Count; i++)
            {
                BobTarget b = bobTargets[i];
                if (b.target != null)
                {
                    b.baseLocalPos = b.target.localPosition;
                    bobTargets[i] = b;
                }
            }

            Dictionary<Material, Material> remap = new Dictionary<Material, Material>();

            if (pulsingMaterials != null)
            {
                foreach (Material src in pulsingMaterials)
                {
                    if (src == null || remap.ContainsKey(src)) continue;
                    Material clone = new Material(src) { name = src.name + "_Runtime" };
                    remap[src] = clone;
                    _runtimeClones.Add(clone);
                    _baseEmissions.Add(clone.HasProperty(EmissionColorId) ? clone.GetColor(EmissionColorId) : Color.black);
                }
            }

            if (energyStreamMaterial != null && !remap.ContainsKey(energyStreamMaterial))
            {
                _runtimeStreamMat = new Material(energyStreamMaterial) { name = energyStreamMaterial.name + "_Runtime" };
                remap[energyStreamMaterial] = _runtimeStreamMat;
                if (_runtimeStreamMat.HasProperty(ScrollSpeedId))
                {
                    _runtimeStreamMat.SetFloat(ScrollSpeedId, streamScrollSpeed);
                }
            }

            if (remap.Count > 0)
            {
                MeshRenderer[] renderers = GetComponentsInChildren<MeshRenderer>(true);
                foreach (MeshRenderer mr in renderers)
                {
                    Material[] mats = mr.sharedMaterials;
                    bool modified = false;
                    for (int i = 0; i < mats.Length; i++)
                    {
                        if (mats[i] != null && remap.TryGetValue(mats[i], out Material runtimeMat))
                        {
                            mats[i] = runtimeMat;
                            modified = true;
                        }
                    }
                    if (modified)
                    {
                        mr.sharedMaterials = mats;
                    }
                }
            }
        }

        private void Update()
        {
            float t = Time.time;

            for (int i = 0; i < _runtimeClones.Count; i++)
            {
                Material mat = _runtimeClones[i];
                if (mat == null || !mat.HasProperty(EmissionColorId)) continue;
                float wave = 1.0f + Mathf.Sin(t * pulseSpeed + i * 1.17f) * pulseDepth;
                float shimmer = 1.0f + Mathf.Sin(t * pulseSpeed * 2.31f + i * 0.73f) * (pulseDepth * 0.35f);
                mat.SetColor(EmissionColorId, _baseEmissions[i] * (wave * shimmer));
            }

            if (_runtimeStreamMat != null)
            {
                if (_runtimeStreamMat.HasProperty(MainTexId))
                {
                    _runtimeStreamMat.SetTextureOffset(MainTexId, new Vector2(0f, -t * streamScrollSpeed));
                }
                if (_runtimeStreamMat.HasProperty(ScrollSpeedId))
                {
                    _runtimeStreamMat.SetFloat(ScrollSpeedId, streamScrollSpeed);
                }
            }

            for (int i = 0; i < bobTargets.Count; i++)
            {
                BobTarget b = bobTargets[i];
                if (b.target == null) continue;
                float offsetY = Mathf.Sin(t * b.speed + b.phase) * b.amplitude;
                b.target.localPosition = b.baseLocalPos + new Vector3(0f, offsetY, 0f);
            }
        }

        private void OnDestroy()
        {
            foreach (Material m in _runtimeClones)
            {
                if (m != null) Destroy(m);
            }
            if (_runtimeStreamMat != null) Destroy(_runtimeStreamMat);
        }
    }
}
"#;

const SHADER_ENERGY_STREAM: &str = r#"Shader "VoidRealm/EnergyStream"
{
    Properties
    {
        _Color ("Base Tint", Color) = (0.76, 0.34, 1.0, 0.55)
        _EmissionColor ("HDR Glow Color", Color) = (0.85, 0.36, 1.0, 1.0)
        _Intensity ("Glow Intensity", Range(0.2, 6.0)) = 2.4
        _ScrollSpeed ("Scroll Speed", Float) = 0.42
        _StreakFreq ("Streak Frequency", Float) = 5.0
    }

    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" "IgnoreProjector"="True" }
        Blend SrcAlpha One
        ZWrite Off
        Cull Off
        Lighting Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            fixed4 _Color;
            half4 _EmissionColor;
            half _Intensity;
            float _ScrollSpeed;
            float _StreakFreq;

            struct appdata
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
                UNITY_FOG_COORDS(1)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.uv;
                o.color = v.color;
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float t = _Time.y * _ScrollSpeed;
                float edgeX = sin(saturate(i.uv.x) * 3.14159265);
                edgeX = pow(max(edgeX, 0.0), 1.45);
                float endFade = smoothstep(0.0, 0.14, i.uv.y) * smoothstep(1.0, 0.65, i.uv.y);

                float waveA = 0.5 + 0.5 * sin((i.uv.y * _StreakFreq - t * 2.2) * 6.28318 + sin(i.uv.x * 9.0) * 1.4);
                float waveB = 0.5 + 0.5 * sin((i.uv.y * (_StreakFreq * 1.7) - t * 3.6 + 1.1) * 6.28318 - i.uv.x * 7.0);
                float energy = saturate(0.35 + 0.65 * (waveA * 0.65 + waveB * 0.55));

                float alpha = edgeX * endFade * energy * _Color.a * max(0.25, i.color.a);
                half3 rgb = lerp(_Color.rgb, _EmissionColor.rgb, energy) * _Intensity * alpha;

                fixed4 col = fixed4(rgb, alpha);
                UNITY_APPLY_FOG_COLOR(i.fogCoord, col, fixed4(0, 0, 0, 0));
                return col;
            }
            ENDCG
        }
    }
    FallBack "Sprites/Default"
}
"#;

const SHADER_RUNE_GLOW: &str = r#"Shader "VoidRealm/RuneGlow"
{
    Properties
    {
        _Color ("Base Color", Color) = (0.14, 0.08, 0.22, 1.0)
        _EmissionMap ("Rune Emission Map", 2D) = "white" {}
        _EmissionColor ("HDR Rune Color", Color) = (0.90, 0.38, 1.0, 1.0)
        _RimColor ("Fresnel Rim Color", Color) = (0.72, 0.45, 1.0, 1.0)
        _RimPower ("Fresnel Power", Range(0.5, 8.0)) = 2.6
        _PulseSpeed ("Pulse Speed", Float) = 1.6
        _PulseAmount ("Pulse Amount", Range(0.0, 0.7)) = 0.25
        _Intensity ("Glow Intensity", Range(0.2, 8.0)) = 3.2
    }

    SubShader
    {
        Tags { "Queue"="Geometry" "RenderType"="Opaque" }
        Cull Off

        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #include "UnityCG.cginc"

            fixed4 _Color;
            sampler2D _EmissionMap;
            float4 _EmissionMap_ST;
            half4 _EmissionColor;
            half4 _RimColor;
            half _RimPower;
            float _PulseSpeed;
            half _PulseAmount;
            half _Intensity;

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 worldNormal : TEXCOORD1;
                float3 worldPos : TEXCOORD2;
                fixed4 color : COLOR;
                UNITY_FOG_COORDS(3)
            };

            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = TRANSFORM_TEX(v.uv, _EmissionMap);
                o.worldPos = mul(unity_ObjectToWorld, v.vertex).xyz;
                o.worldNormal = UnityObjectToWorldNormal(v.normal);
                o.color = v.color;
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            fixed4 frag(v2f i) : SV_Target
            {
                float3 n = normalize(i.worldNormal);
                float3 v = normalize(UnityWorldSpaceViewDir(i.worldPos));
                float fresnel = pow(saturate(1.0 - abs(dot(n, v))), _RimPower);

                float pulse = 1.0 + sin(_Time.y * _PulseSpeed + i.worldPos.y * 0.18) * _PulseAmount;
                half3 runeSample = tex2D(_EmissionMap, i.uv).rgb;
                half3 emissive = runeSample * _EmissionColor.rgb * (_Intensity * pulse);
                half3 rim = _RimColor.rgb * (fresnel * 1.45 * pulse);

                half3 rgb = _Color.rgb * i.color.rgb + emissive + rim;
                fixed4 col = fixed4(rgb, 1.0);
                UNITY_APPLY_FOG(i.fogCoord, col);
                return col;
            }
            ENDCG
        }
    }
    FallBack "Unlit/Color"
}
"#;
