# Kaelos Desert — Interactive WebGL2 Explorer

Lightweight, zero-dependency WebGL2 viewer for **Planet Kaelos & Kaelos Desert World Map**.
Built read-only from the Unity 6 assets (none of the Unity source files were modified).

## Scenes
- **Desert Map:** 3072 m × 3072 m desert world (16 terrain chunks, Red Basin crater, The Scar canyon, 7 layered mesas, 2 sandstone arches, 5 hoodoo spire clusters, 425 boulders, dusk sky panorama, linear peach fog).
- **Planet System:** Ringed planet Kaelos (`r=70`), alpha-blended ringlets with analytic planet shadow, dual Rayleigh blue atmosphere shells, 170-rock debris belt, 2 cratered moons, and deep-space Milky Way sky.

## Controls
- **Mode:** Switch **Free-Fly** / **Orbit** anytime, plus **Full Roam** (`B`) to remove bounds.
- **Free-Fly:** `WASD`/Arrows move, `Space`/`E` up, `Ctrl`/`Q` down, left-drag or double-click mouse look (`Esc` release), right-drag pan, `Shift` ×4 boost, scroll adjusts speed.
- **Orbit:** Left-drag orbit, right-drag pan target, scroll zoom, **Auto-Orbit** toggle.
- **Performance:** Distance-culled boulders, sphere-bound checks, live FPS counter, **Perf / High** resolution toggle (`1×` / `1.5×`).
- **Toggles:** `C` collision · `B` unbounded roam · `R` reset · `H` help · touch drag/pinch supported.

## Run Locally
Double-click `Start_Web_Viewer.bat` or run:
```bash
python launch_viewer.py
```
