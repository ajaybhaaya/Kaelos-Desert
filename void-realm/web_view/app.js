// Void Realm — UI Controller, Presets, Layer Toggles, Floating 3D Labels & Main Loop

import { VoidRealmEngine, LAYER_ORDER } from './gl_engine.js';
import { TacticalMapHUD } from './map_hud.js';
import { CinematicDirector } from './cinematic_hud.js';

const LAYER_LABELS = {
  void_blade_island: 'Blade Island',
  void_blade: 'Void Blade',
  energy_streams: 'Energy Streams',
  castle_island: 'Castle Island',
  gothic_castle: 'Gothic Castle',
  chain_network: 'Chain Network',
  debris_islands: 'Debris Islands',
  foreground_framing: 'Foreground',
  light_beams: 'Light Beams',
};

const KIND_COLORS = {
  blade: '#e879f9',
  castle: '#818cf8',
  debris: '#c4b5fd',
  foreground: '#64748b',
};

const DEFAULT_PRESETS = [
  { id: 'hero', label: 'Hero Shot (16:9)', pos: [-18.0, 20.0, 152.0], target: [-22.0, 6.0, -10.0], fovDeg: 46 },
  { id: 'blade', label: 'Void Blade Altar', pos: [22.0, 16.5, 50.0], target: [9.5, 16.2, 0.4], fovDeg: 46 },
  { id: 'castle', label: 'Gothic Castle', pos: [-112.0, 38.0, 86.0], target: [-69.0, 22.0, -18.0], fovDeg: 46 },
  { id: 'chains', label: 'Chain Web', pos: [-18.0, 42.0, 96.0], target: [-22.0, -4.0, -10.0], fovDeg: 48 },
  { id: 'map', label: 'Top-Down Map', pos: [-18.0, 240.0, 36.0], target: [-18.0, 0.0, -8.0], fovDeg: 48 },
  { id: 'abyss', label: 'Underside Spires', pos: [-38.0, -40.0, 118.0], target: [-18.0, -10.0, -10.0], fovDeg: 50 },
];

const $ = (id) => document.getElementById(id);

function toArr3(v) {
  if (Array.isArray(v)) return [v[0], v[1], v[2]];
  return [v.x, v.y, v.z];
}

let toastTimer = null;
function showToast(msg) {
  const el = $('toast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('visible'), 2400);
}

function showFatalError(msg) {
  const status = $('loader-status');
  const err = $('loader-error');
  if (status) status.textContent = 'Initialization halted';
  if (err) {
    err.style.display = 'block';
    err.innerHTML = msg;
  }
}

async function boot() {
  const statusEl = $('loader-status');
  const overlayEl = $('loading-overlay');

  if (window.location.protocol === 'file:') {
    showFatalError(
      'Cannot load <code>void_realm.glb</code> and textures over <code>file://</code> due to browser security.<br/>' +
      'Run <strong>void_realm serve</strong> in the project directory and open <strong>http://127.0.0.1:8080</strong>.'
    );
    return;
  }

  let engine;
  try {
    engine = new VoidRealmEngine($('gl-canvas'));
  } catch (e) {
    showFatalError(`WebGL 2 initialization failed: ${e.message}`);
    return;
  }

  // Load manifest JSON
  let manifest = null;
  try {
    statusEl.textContent = 'Loading scene_manifest.json…';
    const resp = await fetch('assets/scene_manifest.json?v=20270102b');
    if (resp.ok) manifest = await resp.json();
  } catch (e) {
    console.warn('[VoidRealm] Manifest unavailable, using built-in defaults:', e);
  }

  engine.configureFromManifest(manifest);

  // Build presets map strictly from scene_manifest.json (fallback to DEFAULT_PRESETS)
  const presetList = (manifest?.cameras?.length ? manifest.cameras : DEFAULT_PRESETS).map((c) => ({
    id: c.id,
    label: c.label,
    pos: toArr3(c.pos),
    target: toArr3(c.target),
    fovDeg: c.fovDeg ?? c.fov_deg ?? 46,
  }));
  const presetById = Object.fromEntries(presetList.map((p) => [p.id, p]));

  // Live progressive loading bar helper
  const barEl = $('loader-bar');
  const pctEl = $('loader-pct');
  const setProgress = (pct, msg) => {
    if (msg) statusEl.textContent = msg;
    if (pct >= 0 && barEl) {
      barEl.style.width = `${Math.max(4, Math.min(100, pct))}%`;
    }
    if (pctEl) {
      pctEl.textContent = pct >= 0 ? `${Math.round(pct)}%` : '…';
    }
  };

  // Load textures and GLB in parallel with smooth byte-level progress
  try {
    let texPct = 0;
    let glbPct = 0;
    const syncBar = (msg) => {
      const combined = glbPct >= 0 ? texPct * 0.30 + glbPct * 0.70 : -1;
      setProgress(combined, msg);
    };
    await Promise.all([
      engine.loadTextures((msg) => {
        const m = msg.match(/(\d+)\/(\d+)/);
        if (m) texPct = (parseInt(m[1], 10) / parseInt(m[2], 10)) * 100;
        syncBar(msg);
      }),
      engine.loadGlb('assets/void_realm.glb?v=20270102b', (pct, msg) => {
        glbPct = pct;
        syncBar(msg);
      }),
    ]);
    setProgress(100, 'Igniting Void Realm shaders…');
  } catch (e) {
    showFatalError(`Asset load failed: ${e.message}<br/>Run <strong>void_realm export</strong> first to generate <code>web_view/assets/</code>.`);
    return;
  }

  // Initialize 2D Tactical Archipelago Map (corner minimap + modal)
  const mapHud = new TacticalMapHUD({
    miniCanvas: $('minimap-canvas'),
    fullCanvas: $('fullmap-canvas'),
    tooltipEl: $('map-tooltip'),
    modalEl: $('map-modal'),
    onSelectIsland: (island) => {
      engine.focusIsland(island);
      setActivePreset(null);
      showToast(`Flying to ${island.label || island.id}`);
    },
  });
  mapHud.setData(manifest);

  // Initialize 2D Multi-View Cinematic Camera-Path Director
  const director = new CinematicDirector({
    engine,
    modalEl: $('director-modal'),
    gridEl: $('cine-grid'),
    shotCountEl: $('cine-shot-count'),
    durationEl: $('cine-duration'),
    durationValEl: $('cine-duration-val'),
    targetEl: $('cine-target'),
    audioInputEl: $('cine-audio-input'),
    audioNameEl: $('cine-audio-name'),
    showToast,
    onStateChange: () => {
      $('btn-director')?.classList.toggle('active', director.isOpen || director.isPlaying);
    },
  });
  director.setManifest(manifest);

  // Populate telemetry & Unity export stats
  const totalTris = engine.totalTriangles || manifest?.totalTriangles || 0;
  const totalVerts = engine.totalVertices || manifest?.totalVertices || 0;
  const islandCount = manifest?.islands?.length ?? 0;
  const chainCount = manifest?.chains?.length ?? 0;

  $('tri-readout').textContent = totalTris >= 1000 ? `${(totalTris / 1000).toFixed(1)}k` : String(totalTris);
  $('stat-tris').textContent = totalTris.toLocaleString();
  $('stat-verts').textContent = totalVerts.toLocaleString();
  $('stat-islands').textContent = String(islandCount);
  $('stat-chains').textContent = String(chainCount);
  $('island-count').textContent = `${islandCount} islands`;

  // Populate Layer Toggles
  const layerContainer = $('layer-toggles');
  layerContainer.innerHTML = '';
  for (const key of LAYER_ORDER) {
    const label = document.createElement('label');
    label.className = 'toggle-chip checked';
    label.innerHTML = `<input type="checkbox" data-layer="${key}" checked /><span class="swatch"></span>${LAYER_LABELS[key] || key}`;
    const input = label.querySelector('input');
    input.addEventListener('change', () => {
      engine.layerVisible[key] = input.checked;
      label.classList.toggle('checked', input.checked);
    });
    layerContainer.appendChild(label);
  }

  // Bind Overlay Toggles
  let showLabels = false;
  const bindToggle = (id, onChange) => {
    const input = $(id);
    if (!input) return;
    const chip = input.closest('.toggle-chip');
    input.addEventListener('change', () => {
      chip?.classList.toggle('checked', input.checked);
      onChange(input.checked);
    });
  };
  bindToggle('opt-particles', (v) => { engine.settings.particles = v; });
  bindToggle('opt-wireframe', (v) => { engine.settings.wireframe = v; });
  bindToggle('opt-labels', (v) => {
    showLabels = v;
    $('label-layer').style.display = v ? 'block' : 'none';
  });
  bindToggle('opt-minimap', (v) => {
    mapHud.minimapVisible = v;
    $('minimap-card').classList.toggle('hidden-map', !v);
  });
  bindToggle('opt-animate', (v) => { engine.settings.animate = v; });
  bindToggle('opt-bloom-enable', (v) => { engine.settings.bloomEnabled = v; });
  $('label-layer').style.display = 'none';

  // Bind Atmosphere Sliders
  const bindSlider = (id, valId, fmt, onChange) => {
    const sl = $(id);
    const val = $(valId);
    if (!sl) return;
    sl.addEventListener('input', () => {
      const num = parseFloat(sl.value);
      if (val) val.textContent = fmt(num);
      onChange(num);
    });
  };
  bindSlider('sl-exposure', 'val-exposure', (n) => n.toFixed(2), (n) => { engine.settings.exposure = n; });
  bindSlider('sl-bloom', 'val-bloom', (n) => n.toFixed(2), (n) => { engine.settings.bloomStrength = n; });
  bindSlider('sl-fog', 'val-fog', (n) => n.toFixed(4), (n) => { engine.settings.fogDensity = n; });
  bindSlider('sl-rim', 'val-rim', (n) => n.toFixed(2), (n) => { engine.settings.rimStrength = n; });
  bindSlider('sl-speed', 'val-speed', (n) => n.toFixed(2), (n) => { engine.settings.animSpeed = n; });
  bindSlider('sl-fov', 'val-fov', (n) => `${Math.round(n)}°`, (n) => { engine.settings.fovDeg = n; });

  // Sync initial FOV slider with hero preset
  const heroFov = Math.round(engine.settings.fovDeg);
  $('sl-fov').value = String(heroFov);
  $('val-fov').textContent = `${heroFov}°`;

  // Populate Island Quick-Jump List
  const islandListEl = $('island-list');
  islandListEl.innerHTML = '';
  const islands = manifest?.islands || [];
  for (const isl of islands) {
    if (isl.kind === 'foreground') continue;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'island-item';
    const dotCol = KIND_COLORS[isl.kind] || '#c4b5fd';
    const ck = isl.chainKind ?? isl.chain_kind ?? '';
    btn.innerHTML =
      `<span class="left"><span class="island-dot" style="background:${dotCol};box-shadow:0 0 6px ${dotCol}"></span>` +
      `<span>${isl.label || isl.id}</span></span>` +
      `<span class="meta">${ck}</span>`;
    btn.addEventListener('click', () => {
      engine.focusIsland(isl);
      setActivePreset(null);
      showToast(`Inspecting ${isl.label || isl.id}`);
    });
    islandListEl.appendChild(btn);
  }

  // Build projected 3D world-space badges (islands + parallel chain tag)
  const labelLayer = $('label-layer');
  const worldAnchors = [];
  for (const isl of islands) {
    if (isl.kind === 'foreground') continue;
    const c = toArr3(isl.center);
    const yOff = isl.kind === 'blade' ? 42.5 : isl.kind === 'castle' ? 26.8 : (isl.height || 6) * 0.75 + 2.5;
    const ck = isl.chainKind ?? isl.chain_kind ?? '';
    const el = document.createElement('div');
    el.className = `world-label kind-${isl.kind}`;
    el.innerHTML =
      `<span class="dot" style="color:${KIND_COLORS[isl.kind] || '#c4b5fd'};background:${KIND_COLORS[isl.kind] || '#c4b5fd'}"></span>` +
      `<span>${isl.label || isl.id}</span>` +
      (ck && ck !== 'none' ? `<span class="tag">${ck}</span>` : '');
    labelLayer.appendChild(el);
    worldAnchors.push({ pos: [c[0], c[1] + yOff, c[2]], el });
  }
  // Optional midpoint badge for the twin heavy castle chains
  const parallelChain = (manifest?.chains || []).find((ch) => ch.kind === 'parallel');
  if (parallelChain) {
    const s = toArr3(parallelChain.start);
    const e = toArr3(parallelChain.end);
    const el = document.createElement('div');
    el.className = 'world-label';
    el.innerHTML = `<span class="dot" style="background:#e879f9;color:#e879f9"></span><span>Twin Anchor Chains</span><span class="tag">parallel</span>`;
    labelLayer.appendChild(el);
    worldAnchors.push({ pos: [(s[0] + e[0]) * 0.5, (s[1] + e[1]) * 0.5 + 2.4, (s[2] + e[2]) * 0.5], el });
  }

  // Preset Selection
  const presetBtns = [...document.querySelectorAll('#preset-bar .pill-btn')];
  function setActivePreset(id) {
    for (const b of presetBtns) {
      b.classList.toggle('active', b.dataset.preset === id);
    }
  }
  function goToPreset(id) {
    const p = presetById[id];
    if (!p) return;
    engine.flyTo(p.pos, p.target, p.fovDeg, 1.0);
    setActivePreset(id);
  }
  for (const b of presetBtns) {
    b.addEventListener('click', () => {
      goToPreset(b.dataset.preset);
      b.blur();
    });
  }
  // Prevent sticky mouse-click focus outlines on top bar action buttons
  for (const id of ['btn-director', 'btn-map', 'btn-controls', 'btn-screenshot', 'btn-hud', 'btn-map-blueprint', 'btn-map-vectors']) {
    const el = $(id);
    if (el) el.addEventListener('click', () => el.blur());
  }
  engine.onUserInteract = () => setActivePreset(null);

  // Drawer, Map Modal & Action Buttons
  const drawer = $('inspector-drawer');
  const mapModal = $('map-modal');
  const btnControls = $('btn-controls');
  const btnMap = $('btn-map');

  function toggleDrawer(force) {
    const open = force !== undefined ? force : drawer.classList.contains('collapsed');
    drawer.classList.toggle('collapsed', !open);
    btnControls.classList.toggle('active', open);
  }
  function toggleMapModal(force) {
    const open = force !== undefined ? force : !mapModal.classList.contains('open');
    mapModal.classList.toggle('open', open);
    mapHud.modalOpen = open;
    btnMap.classList.toggle('active', open);
  }
  function toggleHud() {
    const hidden = document.body.classList.toggle('hud-hidden');
    if (hidden) showToast('HUD hidden — Press H to restore');
  }

  $('btn-director')?.addEventListener('click', () => director.toggle());
  $('btn-close-director')?.addEventListener('click', () => director.close());
  $('director-modal')?.addEventListener('click', (e) => {
    if (e.target === $('director-modal')) director.close();
  });
  $('btn-cine-undo')?.addEventListener('click', () => director.clearLast());
  $('btn-cine-clear')?.addEventListener('click', () => director.clearAll());
  $('btn-cine-play')?.addEventListener('click', () => director.play());

  btnControls.addEventListener('click', () => toggleDrawer());
  $('btn-close-drawer').addEventListener('click', () => toggleDrawer(false));
  btnMap.addEventListener('click', () => toggleMapModal());
  $('btn-expand-map').addEventListener('click', () => toggleMapModal(true));
  $('btn-close-map').addEventListener('click', () => toggleMapModal(false));
  mapModal.addEventListener('click', (e) => {
    if (e.target === mapModal) toggleMapModal(false);
  });

  // Blueprint / Vector layer toggles inside full map modal
  $('btn-map-blueprint').addEventListener('click', (e) => {
    mapHud.showBlueprint = !mapHud.showBlueprint;
    e.currentTarget.classList.toggle('active', mapHud.showBlueprint);
  });
  $('btn-map-vectors').addEventListener('click', (e) => {
    mapHud.showVectors = !mapHud.showVectors;
    e.currentTarget.classList.toggle('active', mapHud.showVectors);
  });

  $('btn-hud').addEventListener('click', toggleHud);

  $('btn-screenshot').addEventListener('click', () => {
    try {
      const url = engine.captureScreenshot();
      const a = document.createElement('a');
      a.download = `void_realm_${Date.now()}.png`;
      a.href = url;
      a.click();
      showToast('Screenshot captured!');
    } catch (e) {
      showToast(`Screenshot failed: ${e.message}`);
    }
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    // Instant ANY-KEY stop during cinematic playback (stops camera + audio, restores UI)
    if (director.isPlaying) {
      e.preventDefault();
      director.stop(true);
      return;
    }
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
    if (director.isOpen && e.key === 'Enter') {
      e.preventDefault();
      director.play();
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    switch (e.key) {
      case '1': goToPreset('hero'); break;
      case '2': goToPreset('blade'); break;
      case '3': goToPreset('castle'); break;
      case '4': goToPreset('chains'); break;
      case '5': goToPreset('map'); break;
      case '6': goToPreset('abyss'); break;
      case 'd': case 'D': director.toggle(); break;
      case 'm': case 'M': toggleMapModal(); break;
      case 'c': case 'C': toggleDrawer(); break;
      case 'r': case 'R': goToPreset('hero'); break;
      case 'h': case 'H': toggleHud(); break;
      case 'Escape':
        if (director.isOpen) director.close();
        else if (mapModal.classList.contains('open')) toggleMapModal(false);
        else if (!drawer.classList.contains('collapsed')) toggleDrawer(false);
        break;
    }
  });

  // Render first frame synchronously & dismiss loading screen
  engine.renderFrame();
  mapHud.render(engine.camPos, engine.camTarget, engine.settings.fovDeg);
  overlayEl.classList.add('done');

  if (engine.isEightBitFallback) {
    console.info('[VoidRealm] Using RGBA8 post-process fallback (EXT_color_buffer_float unavailable).');
  }

  // Expose lightweight handle for debugging/inspection
  window.__voidRealm = { engine, mapHud, director, goToPreset, toggleDrawer, toggleMapModal };

  // Main Animation Loop
  let lastTs = performance.now();
  let frameCount = 0;
  let fpsAccum = 0;
  const fpsEl = $('fps-readout');

  function frame(ts) {
    const dt = (ts - lastTs) / 1000;
    lastTs = ts;

    director.update(dt);
    engine.update(dt);
    engine.renderFrame();

    // Update FOV readout smoothly during transitions
    if (engine.camTransition) {
      const f = Math.round(engine.settings.fovDeg);
      $('sl-fov').value = String(f);
      $('val-fov').textContent = `${f}°`;
    }

    // Update 2D Tactical Map HUD
    mapHud.render(engine.camPos, engine.camTarget, engine.settings.fovDeg);

    // Update projected 3D island badges if enabled
    if (showLabels && !document.body.classList.contains('hud-hidden')) {
      for (const item of worldAnchors) {
        const proj = engine.projectToScreen(item.pos);
        if (proj.visible) {
          item.el.style.opacity = '1';
          item.el.style.transform = `translate3d(${proj.x.toFixed(1)}px, ${proj.y.toFixed(1)}px, 0) translate(-50%, -100%)`;
        } else {
          item.el.style.opacity = '0';
        }
      }
    }

    // Smoothed FPS counter (every 300 ms)
    frameCount++;
    fpsAccum += dt;
    if (fpsAccum >= 0.3) {
      fpsEl.textContent = String(Math.round(frameCount / fpsAccum));
      frameCount = 0;
      fpsAccum = 0;
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

boot();
