# Void Realm Archipelago — Unity Package

Generated deterministically by the pure-Rust **Void Realm** procedural exporter (seed `2027`).

- **Total Vertices:** 207324
- **Total Triangles:** 138044
- **Islands:** 19
- **Chains:** 25
- **Lights:** 14
- **Particle Emitters:** 15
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
| `castle_island.obj` | 23746 | 10232 |
| `chain_network.obj` | 52666 | 68040 |
| `debris_islands.obj` | 39062 | 16551 |
| `energy_streams.obj` | 1024 | 990 |
| `foreground_framing.obj` | 4852 | 2778 |
| `gothic_castle.obj` | 42785 | 22637 |
| `light_beams.obj` | 136 | 128 |
| `void_blade.obj` | 6866 | 3588 |
| `void_blade_island.obj` | 36187 | 13100 |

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
