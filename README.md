# Orbit Breaker — Universe Repository

Two distinct worlds of the **Orbit Breaker** universe housed in a single repository:

## Worlds

### 1. [`planet-kaelos/`](planet-kaelos/) — Planet Kaelos & Kaelos Desert World Map
- Interactive WebGL2 viewer for Planet Kaelos, the Kaelos Desert world map, and the 3D Explorer Hero + Longsword assets.
- Includes `assets/`, `viewer.js`, `hero_loader.js`, `build_web_data.py`, and launcher scripts.

### 2. [`void-realm/`](void-realm/) — Void Realm Archipelago (Rust + Unity + WebGL 2)
- Zero-dependency optimized **Rust** procedural 3D generator (`src/`), exporting:
  - **Unity Package** (`unity_export/Assets/VoidRealm/`): 9 modular `.obj`/`.mtl` meshes, `void_realm.glb`, procedural PBR textures + 2K equirectangular skybox, `scene_manifest.json`, C# one-click scene builder (`VoidRealmSceneBuilder.cs`), camera/atmosphere scripts, and HLSL shaders.
  - **WebGL 2 Interactive Viewer** (`web_view/`): offline zero-CDN viewer with **3× scaled Gothic Castle Island**, Void Blade Altar, forged Damascus rune-chain network, HDR bloom, ACES tonemapping, and 1:1 2D tactical blueprint map.
- **Live Void Realm Viewer (Netlify)**: https://void-realm-archipelago.netlify.app/

## Quick Start (Void Realm)
```powershell
cd void-realm
cargo build --release
.\target\release\void_realm.exe export --out . --seed 2027 --sky-width 2048
.\target\release\void_realm.exe serve  --root . --port 8765
```
