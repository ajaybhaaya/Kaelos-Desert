// Void Realm — 2D Multi-View Cinematic Camera-Path Director
// Draw sequential camera trajectories across 6 orthographic views (Top, Front, Back, Left, Right, Bottom).
// Hit Play / Enter to hide all HUD, glide smoothly through every drawn shot with optional audio,
// and press ANY key to immediately stop both animation and audio and restore the interface.

const VIEWS = [
  { id: 'top',    label: 'TOP (X / Z)',      u: 'x', v: 'z', uSign:  1, vSign:  1, fixedAxis: 'y', defaultFixed:  28 },
  { id: 'front',  label: 'FRONT (X / Y)',    u: 'x', v: 'y', uSign:  1, vSign: -1, fixedAxis: 'z', defaultFixed:  72 },
  { id: 'back',   label: 'BACK (-X / Y)',    u: 'x', v: 'y', uSign: -1, vSign: -1, fixedAxis: 'z', defaultFixed: -78 },
  { id: 'left',   label: 'LEFT (Z / Y)',     u: 'z', v: 'y', uSign:  1, vSign: -1, fixedAxis: 'x', defaultFixed: -108 },
  { id: 'right',  label: 'RIGHT (-Z / Y)',   u: 'z', v: 'y', uSign: -1, vSign: -1, fixedAxis: 'x', defaultFixed:  72 },
  { id: 'bottom', label: 'BOTTOM (X / -Z)',  u: 'x', v: 'z', uSign:  1, vSign: -1, fixedAxis: 'y', defaultFixed: -34 },
];

const SHOT_COLORS = ['#e879f9', '#60a5fa', '#34d399', '#f59e0b', '#fb7185', '#a78bfa', '#38bdf8', '#f472b6'];

function toArr3(v) {
  if (!v) return [0, 0, 0];
  return Array.isArray(v) ? [v[0], v[1], v[2]] : [v.x ?? 0, v.y ?? 0, v.z ?? 0];
}

function samplePolyline(pts, t) {
  if (!pts || pts.length === 0) return [0, 0, 0];
  if (pts.length === 1) return pts[0];
  const f = Math.max(0, Math.min(1, t)) * (pts.length - 1);
  const i = Math.min(pts.length - 2, Math.floor(f));
  const frac = f - i;
  const a = pts[i];
  const b = pts[i + 1];
  return [
    a[0] + (b[0] - a[0]) * frac,
    a[1] + (b[1] - a[1]) * frac,
    a[2] + (b[2] - a[2]) * frac,
  ];
}

function smoothstep(x) {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
}

export class CinematicDirector {
  constructor({ engine, modalEl, gridEl, shotCountEl, durationEl, durationValEl, targetEl, audioInputEl, audioNameEl, onStateChange, showToast }) {
    this.engine = engine;
    this.modalEl = modalEl;
    this.gridEl = gridEl;
    this.shotCountEl = shotCountEl;
    this.durationEl = durationEl;
    this.durationValEl = durationValEl;
    this.targetEl = targetEl;
    this.audioInputEl = audioInputEl;
    this.audioNameEl = audioNameEl;
    this.onStateChange = onStateChange;
    this.showToast = showToast || (() => {});

    this.isOpen = false;
    this.isPlaying = false;
    this.shots = []; // { viewId, pts3D: [[x,y,z],...], ptsNorm: [[u,v],...], color }
    this.activeShot = null;
    this.playElapsed = 0;
    this.savedCamera = null;
    this.audioEl = new Audio();
    this.audioEl.preload = 'auto';
    this.audioUrl = null;
    this.hasAudio = false;
    this.synthCtx = null;
    this.synthMaster = null;
    this.synthNodes = [];
    this.chimeTimer = null;

    this.center = { x: -18, y: 8, z: -4 };
    this.halfSpan = 128;
    this.islands = [];
    this.chains = [];
    this.viewCanvases = new Map();

    this._buildGrid();
    this._bindEvents();
    this.redrawAll();
  }

  setManifest(manifest) {
    if (!manifest) return;
    if (manifest.mapBounds) {
      const mb = manifest.mapBounds;
      this.center.x = mb.centerX ?? mb.center_x ?? -18;
      this.center.z = mb.centerZ ?? mb.center_z ?? -4;
      this.halfSpan = Math.max(mb.halfSpan ?? mb.half_span ?? 114, 114) * 1.12;
    }
    this.islands = (manifest.islands || []).map((i) => ({
      id: i.id,
      label: i.label || i.id,
      kind: i.kind,
      center: toArr3(i.center),
      radius: i.radius || 8,
    }));
    this.chains = (manifest.chains || []).map((c) => ({
      start: toArr3(c.start),
      end: toArr3(c.end),
      kind: c.kind || 'sag',
    }));
    this.redrawAll();
  }

  _buildGrid() {
    if (!this.gridEl) return;
    this.gridEl.innerHTML = '';
    for (const v of VIEWS) {
      const card = document.createElement('div');
      card.className = 'cine-view-card';
      const hdr = document.createElement('div');
      hdr.className = 'cine-view-label';
      hdr.textContent = v.label;
      const canvas = document.createElement('canvas');
      canvas.width = 360;
      canvas.height = 240;
      canvas.dataset.viewId = v.id;
      card.appendChild(hdr);
      card.appendChild(canvas);
      this.gridEl.appendChild(card);
      this.viewCanvases.set(v.id, canvas);

      const getNorm = (e) => {
        const rect = canvas.getBoundingClientRect();
        return [
          Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1))),
          Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(rect.height, 1))),
        ];
      };

      canvas.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 || this.isPlaying) return;
        canvas.setPointerCapture(e.pointerId);
        const [nu, nv] = getNorm(e);
        const color = SHOT_COLORS[this.shots.length % SHOT_COLORS.length];
        this.activeShot = {
          viewId: v.id,
          color,
          ptsNorm: [[nu, nv]],
          pts3D: [this._normToWorld(v, nu, nv)],
        };
        this.redrawAll();
      });

      canvas.addEventListener('pointermove', (e) => {
        if (!this.activeShot || this.activeShot.viewId !== v.id) return;
        const [nu, nv] = getNorm(e);
        const last = this.activeShot.ptsNorm[this.activeShot.ptsNorm.length - 1];
        if (Math.hypot(nu - last[0], nv - last[1]) < 0.018) return;
        this.activeShot.ptsNorm.push([nu, nv]);
        this.activeShot.pts3D.push(this._normToWorld(v, nu, nv));
        this.redrawAll();
      });

      const finish = () => {
        if (!this.activeShot || this.activeShot.viewId !== v.id) return;
        if (this.activeShot.pts3D.length >= 2) {
          this.shots.push(this.activeShot);
          this._updateShotBadge();
        }
        this.activeShot = null;
        this.redrawAll();
      };
      canvas.addEventListener('pointerup', finish);
      canvas.addEventListener('pointercancel', finish);
    }
  }

  _bindEvents() {
    this.durationEl?.addEventListener('input', () => {
      if (this.durationValEl) this.durationValEl.textContent = `${Number(this.durationEl.value).toFixed(1)}s`;
    });

    this.audioInputEl?.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      if (this.audioUrl) URL.revokeObjectURL(this.audioUrl);
      this.audioUrl = URL.createObjectURL(file);
      this.audioEl.src = this.audioUrl;
      this.hasAudio = true;
      if (this.audioNameEl) this.audioNameEl.textContent = file.name;
      this.showToast(`Loaded audio: ${file.name}`);
    });
  }

  _normToWorld(view, nu, nv) {
    const aspect = 360 / 240;
    const spanU = this.halfSpan * (view.fixedAxis === 'y' ? 1.0 : 1.05);
    const spanV = (view.fixedAxis === 'y' ? this.halfSpan : this.halfSpan * 0.72) / (view.fixedAxis === 'y' ? 1.0 : 1.0);
    const valU = (nu * 2 - 1) * spanU * view.uSign + this.center[view.u];
    const valV = (nv * 2 - 1) * spanV * view.vSign + this.center[view.v];
    const p = { x: this.center.x, y: this.center.y, z: this.center.z };
    p[view.u] = valU;
    p[view.v] = valV;
    p[view.fixedAxis] = view.defaultFixed + (view.fixedAxis === 'y' ? 0 : (1 - nv) * 0);
    // Keep camera nicely clear of dense geometry
    if (view.fixedAxis === 'y' && view.id === 'top') p.y = 48;
    if (view.fixedAxis === 'y' && view.id === 'bottom') p.y = -38;
    void aspect;
    return [p.x, p.y, p.z];
  }

  _worldToCanvas(view, pt, w, h) {
    const spanU = this.halfSpan * (view.fixedAxis === 'y' ? 1.0 : 1.05);
    const spanV = view.fixedAxis === 'y' ? this.halfSpan : this.halfSpan * 0.72;
    const uVal = view.u === 'x' ? pt[0] : view.u === 'y' ? pt[1] : pt[2];
    const vVal = view.v === 'x' ? pt[0] : view.v === 'y' ? pt[1] : pt[2];
    const nu = ((uVal - this.center[view.u]) / (spanU * view.uSign)) * 0.5 + 0.5;
    const nv = ((vVal - this.center[view.v]) / (spanV * view.vSign)) * 0.5 + 0.5;
    return [nu * w, nv * h];
  }

  _updateShotBadge() {
    if (this.shotCountEl) {
      this.shotCountEl.textContent = `${this.shots.length} shot${this.shots.length === 1 ? '' : 's'}`;
    }
  }

  open() {
    if (this.isPlaying) this.stop();
    this.isOpen = true;
    this.modalEl?.classList.add('open');
    this.redrawAll();
    this.onStateChange?.();
  }

  close() {
    this.isOpen = false;
    this.modalEl?.classList.remove('open');
    this.onStateChange?.();
  }

  toggle() {
    if (this.isOpen) this.close();
    else this.open();
  }

  clearLast() {
    this.shots.pop();
    this._updateShotBadge();
    this.redrawAll();
  }

  clearAll() {
    this.shots = [];
    this.activeShot = null;
    this._updateShotBadge();
    this.redrawAll();
  }

  play() {
    if (this.shots.length === 0) {
      this.showToast('Draw at least one path on the 2D views first');
      return;
    }
    this.savedCamera = {
      pos: [...this.engine.camPos],
      target: [...this.engine.camTarget],
      fovDeg: this.engine.settings.fovDeg,
    };
    this.isOpen = false;
    this.modalEl?.classList.remove('open');
    this.isPlaying = true;
    this.playElapsed = 0;
    document.body.classList.add('cinematic-playing');
    if (this.hasAudio) {
      this.audioEl.currentTime = 0;
      this.audioEl.play().catch(() => {});
    } else {
      this._startAbyssSynth();
    }
    this.onStateChange?.();
  }

  _startAbyssSynth() {
    this._stopAbyssSynth();
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const master = ctx.createGain();
      master.gain.setValueAtTime(0.0001, ctx.currentTime);
      master.gain.exponentialRampToValueAtTime(0.32, ctx.currentTime + 1.8);
      master.connect(ctx.destination);

      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(260, ctx.currentTime);
      filter.Q.setValueAtTime(2.4, ctx.currentTime);
      filter.connect(master);

      // Slow filter breath LFO
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      lfo.type = 'sine';
      lfo.frequency.value = 0.08;
      lfoGain.gain.value = 180;
      lfo.connect(lfoGain);
      lfoGain.connect(filter.frequency);
      lfo.start();

      // D-minor / Phrygian dark abyssal drone + shimmering choral fifths
      const voices = [
        { type: 'sawtooth', freq: 36.71, gain: 0.24 }, // D1 sub
        { type: 'triangle', freq: 55.00, gain: 0.16 }, // A1 fifth
        { type: 'sine',     freq: 73.42, gain: 0.22 }, // D2 root
        { type: 'sawtooth', freq: 110.2, gain: 0.07 }, // A2 detuned pad
        { type: 'sawtooth', freq: 116.5, gain: 0.05 }, // Bb2 Phrygian tension
        { type: 'sine',     freq: 146.8, gain: 0.10 }, // D3 choir shimmer
      ];
      const nodes = [lfo];
      for (const v of voices) {
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = v.type;
        osc.frequency.value = v.freq;
        g.gain.value = v.gain;
        osc.connect(g);
        g.connect(filter);
        osc.start();
        nodes.push(osc);
      }

      // Soft void-wind noise bed
      const bufLen = ctx.sampleRate * 2;
      const noiseBuf = ctx.createBuffer(1, bufLen, ctx.sampleRate);
      const data = noiseBuf.getChannelData(0);
      for (let i = 0; i < bufLen; i++) data[i] = (Math.random() * 2 - 1) * 0.4;
      const noise = ctx.createBufferSource();
      noise.buffer = noiseBuf;
      noise.loop = true;
      const nFilter = ctx.createBiquadFilter();
      nFilter.type = 'bandpass';
      nFilter.frequency.value = 340;
      nFilter.Q.value = 1.6;
      const nGain = ctx.createGain();
      nGain.gain.value = 0.06;
      noise.connect(nFilter);
      nFilter.connect(nGain);
      nGain.connect(master);
      noise.start();
      nodes.push(noise);

      // Sparse resonant Void Blade rune chimes
      const chimeFreqs = [293.66, 349.23, 440.0, 466.16, 587.33];
      const triggerChime = () => {
        if (!this.isPlaying || !this.synthCtx) return;
        const cOsc = ctx.createOscillator();
        const cGain = ctx.createGain();
        cOsc.type = 'sine';
        cOsc.frequency.value = chimeFreqs[Math.floor(Math.random() * chimeFreqs.length)];
        const now = ctx.currentTime;
        cGain.gain.setValueAtTime(0.0001, now);
        cGain.gain.exponentialRampToValueAtTime(0.055, now + 0.15);
        cGain.gain.exponentialRampToValueAtTime(0.0001, now + 3.4);
        cOsc.connect(cGain);
        cGain.connect(master);
        cOsc.start(now);
        cOsc.stop(now + 3.5);
      };
      triggerChime();
      this.chimeTimer = setInterval(triggerChime, 3200);

      this.synthCtx = ctx;
      this.synthMaster = master;
      this.synthNodes = nodes;
    } catch {
      // Gracefully skip if browser blocks Web Audio
    }
  }

  _stopAbyssSynth() {
    if (this.chimeTimer) {
      clearInterval(this.chimeTimer);
      this.chimeTimer = null;
    }
    if (this.synthCtx && this.synthMaster) {
      const ctx = this.synthCtx;
      const nodes = this.synthNodes;
      try {
        this.synthMaster.gain.cancelScheduledValues(ctx.currentTime);
        this.synthMaster.gain.setValueAtTime(Math.max(this.synthMaster.gain.value, 0.0001), ctx.currentTime);
        this.synthMaster.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.12);
        setTimeout(() => {
          for (const n of nodes) { try { n.stop(); } catch {} }
          ctx.close().catch(() => {});
        }, 160);
      } catch {
        ctx.close().catch(() => {});
      }
    }
    this.synthCtx = null;
    this.synthMaster = null;
    this.synthNodes = [];
  }

  stop(restoreCamera = true) {
    if (!this.isPlaying) return;
    this.isPlaying = false;
    document.body.classList.remove('cinematic-playing');
    this.audioEl.pause();
    this.audioEl.currentTime = 0;
    this._stopAbyssSynth();
    if (restoreCamera && this.savedCamera) {
      this.engine.camPos = [...this.savedCamera.pos];
      this.engine.camTarget = [...this.savedCamera.target];
      this.engine.settings.fovDeg = this.savedCamera.fovDeg;
    }
    this.showToast('Cinematic playback stopped');
    this.onStateChange?.();
  }

  _getLookTarget(shotPos, nextPos) {
    const mode = this.targetEl?.value || 'blade';
    if (mode === 'blade') return [9.5, 14.0, 0.4];
    if (mode === 'castle') return [-69.0, 18.0, -18.0];
    if (mode === 'center') return [-22.0, 6.0, -8.0];
    // Path forward
    const dx = nextPos[0] - shotPos[0];
    const dy = nextPos[1] - shotPos[1];
    const dz = nextPos[2] - shotPos[2];
    if (Math.hypot(dx, dy, dz) < 0.01) return [9.5, 14.0, 0.4];
    return [shotPos[0] + dx * 6, shotPos[1] + dy * 6, shotPos[2] + dz * 6];
  }

  update(dt) {
    if (!this.isPlaying || this.shots.length === 0) return;
    const perShot = Math.max(1.5, Number(this.durationEl?.value || 5.0));
    const totalDur = perShot * this.shots.length;
    this.playElapsed += dt;
    if (this.playElapsed >= totalDur) {
      this.stop(true);
      return;
    }
    const idx = Math.min(this.shots.length - 1, Math.floor(this.playElapsed / perShot));
    const localT = smoothstep((this.playElapsed - idx * perShot) / perShot);
    const shot = this.shots[idx];
    const pos = samplePolyline(shot.pts3D, localT);
    const ahead = samplePolyline(shot.pts3D, Math.min(1, localT + 0.04));
    const target = this._getLookTarget(pos, ahead);
    this.engine.camPos = pos;
    this.engine.camTarget = target;
  }

  redrawAll() {
    for (const v of VIEWS) {
      const canvas = this.viewCanvases.get(v.id);
      if (!canvas) continue;
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Background + subtle orthographic grid
      ctx.fillStyle = '#090414';
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = 'rgba(167, 139, 250, 0.12)';
      ctx.lineWidth = 1;
      for (let gx = 1; gx < 6; gx++) {
        ctx.beginPath(); ctx.moveTo((gx / 6) * w, 0); ctx.lineTo((gx / 6) * w, h); ctx.stroke();
      }
      for (let gy = 1; gy < 4; gy++) {
        ctx.beginPath(); ctx.moveTo(0, (gy / 4) * h); ctx.lineTo(w, (gy / 4) * h); ctx.stroke();
      }

      // Draw chain lines
      ctx.strokeStyle = 'rgba(129, 140, 248, 0.24)';
      ctx.lineWidth = 1;
      for (const ch of this.chains) {
        const [x0, y0] = this._worldToCanvas(v, ch.start, w, h);
        const [x1, y1] = this._worldToCanvas(v, ch.end, w, h);
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }

      // Draw islands
      for (const isl of this.islands) {
        if (isl.kind === 'foreground') continue;
        const [ix, iy] = this._worldToCanvas(v, isl.center, w, h);
        const radPx = Math.max(2.5, (isl.radius / (this.halfSpan * 2)) * Math.min(w, h));
        ctx.beginPath();
        ctx.arc(ix, iy, radPx, 0, Math.PI * 2);
        ctx.fillStyle = isl.kind === 'blade' ? 'rgba(232,121,249,0.28)'
          : isl.kind === 'castle' ? 'rgba(129,140,248,0.26)'
          : 'rgba(196,181,253,0.18)';
        ctx.fill();
        ctx.strokeStyle = isl.kind === 'blade' ? '#e879f9'
          : isl.kind === 'castle' ? '#818cf8'
          : 'rgba(196,181,253,0.45)';
        ctx.lineWidth = isl.kind === 'debris' ? 0.8 : 1.5;
        ctx.stroke();

        // Outer concentric ring hint around Castle Island
        if (isl.kind === 'castle' && v.fixedAxis === 'y') {
          ctx.beginPath();
          ctx.arc(ix, iy, radPx * 1.48, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(129,140,248,0.55)';
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }

      // Draw committed shots + active stroke
      const list = this.activeShot ? [...this.shots, this.activeShot] : this.shots;
      list.forEach((s, idx) => {
        if (s.pts3D.length < 2) return;
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.viewId === v.id ? 2.6 : 1.5;
        ctx.globalAlpha = s.viewId === v.id ? 1.0 : 0.45;
        ctx.beginPath();
        s.pts3D.forEach((pt, pi) => {
          const [px, py] = this._worldToCanvas(v, pt, w, h);
          if (pi === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();

        // Start marker badge with shot number
        const [sx, sy] = this._worldToCanvas(v, s.pts3D[0], w, h);
        ctx.fillStyle = s.color;
        ctx.beginPath(); ctx.arc(sx, sy, 8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#0b0616';
        ctx.font = 'bold 10px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(idx + 1), sx, sy);

        // End dot
        const last = s.pts3D[s.pts3D.length - 1];
        const [ex, ey] = this._worldToCanvas(v, last, w, h);
        ctx.fillStyle = '#fff';
        ctx.beginPath(); ctx.arc(ex, ey, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = 1.0;
      });
    }
  }
}
