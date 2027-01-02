(() => {
  "use strict";

  // ==================== Minimal LH Math (matching Unity coordinates) ====================
  const DEG = Math.PI / 180;
  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function normalize3(x, y, z) { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; }
  function dot3(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

  function eulerToQuat(xDeg, yDeg, zDeg) {
    const hx = xDeg*DEG*0.5, hy = yDeg*DEG*0.5, hz = zDeg*DEG*0.5;
    const cx = Math.cos(hx), sx = Math.sin(hx);
    const cy = Math.cos(hy), sy = Math.sin(hy);
    const cz = Math.cos(hz), sz = Math.sin(hz);
    return [
      cy*sx*cz + sy*cx*sz,
      sy*cx*cz - cy*sx*sz,
      cy*cx*sz - sy*sx*cz,
      cy*cx*cz + sy*sx*sz,
    ];
  }

  function mat4FromTRS(pos, q, scale) {
    const [x, y, z, w] = q;
    const xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z, wx = w*x, wy = w*y, wz = w*z;
    const sx = scale[0], sy = scale[1], sz = scale[2];
    const m = new Float32Array(16);
    m[0] = (1 - 2*(yy + zz))*sx; m[1] = (2*(xy + wz))*sx;      m[2] = (2*(xz - wy))*sx;
    m[4] = (2*(xy - wz))*sy;     m[5] = (1 - 2*(xx + zz))*sy;  m[6] = (2*(yz + wx))*sy;
    m[8] = (2*(xz + wy))*sz;     m[9] = (2*(yz - wx))*sz;      m[10] = (1 - 2*(xx + yy))*sz;
    m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2]; m[15] = 1;
    return m;
  }

  function mat4Mul(a, b, out) {
    const o = out || new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
      o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return o;
  }

  function mat4PerspectiveLH(fovDeg, aspect, near, far, out) {
    const f = 1 / Math.tan(fovDeg * DEG * 0.5);
    const nf = 1 / (far - near);
    const m = out || new Float32Array(16);
    m.fill(0);
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) * nf;
    m[11] = 1;
    m[14] = -2 * far * near * nf;
    return m;
  }

  function camBasis(yawDeg, pitchDeg) {
    const q = eulerToQuat(pitchDeg, yawDeg, 0);
    const m = mat4FromTRS([0,0,0], q, [1,1,1]);
    return { right: [m[0], m[1], m[2]], up: [m[4], m[5], m[6]], fwd: [m[8], m[9], m[10]] };
  }

  function mat4ViewLH(pos, basis, out) {
    const { right: r, up: u, fwd: f } = basis;
    const m = out || new Float32Array(16);
    m[0] = r[0]; m[1] = u[0]; m[2] = f[0]; m[3] = 0;
    m[4] = r[1]; m[5] = u[1]; m[6] = f[1]; m[7] = 0;
    m[8] = r[2]; m[9] = u[2]; m[10] = f[2]; m[11] = 0;
    m[12] = -dot3(r, pos);
    m[13] = -dot3(u, pos);
    m[14] = -dot3(f, pos);
    m[15] = 1;
    return m;
  }

  function dirFromAzEl(azDeg, elDeg) {
    const az = azDeg * DEG, el = elDeg * DEG, ce = Math.cos(el);
    return [Math.sin(az)*ce, Math.sin(el), Math.cos(az)*ce];
  }

  // ==================== WebGL2 Shaders ====================
  const STD_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNrm;
  layout(location=2) in vec4 aTan;
  layout(location=3) in vec2 aUv;
  uniform mat4 uModel, uViewProj;
  out vec3 vWPos; out vec3 vWNrm; out vec4 vWTan; out vec2 vUv;
  void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWPos = wp.xyz;
    mat3 nm = mat3(uModel);
    vWNrm = normalize(nm * aNrm);
    vWTan = vec4(normalize(nm * aTan.xyz), aTan.w);
    vUv = aUv;
    gl_Position = uViewProj * wp;
  }`;

  const STD_FS = `#version 300 es
  precision highp float;
  in vec3 vWPos; in vec3 vWNrm; in vec4 vWTan; in vec2 vUv;
  uniform sampler2D uAlbedo, uNormal;
  uniform int uHasNormal, uFogOn;
  uniform vec2 uUvScale;
  uniform vec3 uTint, uCamPos, uSunDir, uSunColor, uAmbSky, uAmbEq, uAmbGnd, uFogColor;
  uniform float uBumpScale, uSmoothness, uFogStart, uFogEnd;
  out vec4 fragColor;
  void main() {
    vec2 uv = vUv * uUvScale;
    vec3 alb = texture(uAlbedo, uv).rgb * uTint;
    vec3 n = normalize(vWNrm);
    if (uHasNormal == 1) {
      vec3 t = normalize(vWTan.xyz - n * dot(n, vWTan.xyz));
      vec3 b = cross(n, t) * vWTan.w;
      vec3 tn = texture(uNormal, uv).xyz * 2.0 - 1.0;
      tn.xy *= uBumpScale;
      n = normalize(t * tn.x + b * tn.y + n * tn.z);
    }
    float ndl = max(dot(n, uSunDir), 0.0);
    vec3 v = normalize(uCamPos - vWPos);
    vec3 h = normalize(uSunDir + v);
    float spec = pow(max(dot(n, h), 0.0), mix(8.0, 96.0, uSmoothness)) * uSmoothness * 0.65 * ndl;
    float ny = n.y;
    vec3 amb = uAmbEq * (1.0 - abs(ny)) + uAmbSky * max(ny, 0.0) + uAmbGnd * max(-ny, 0.0);
    vec3 col = alb * (amb * 0.96 + uSunColor * ndl) + uSunColor * spec;
    if (uFogOn == 1) {
      float f = clamp((length(vWPos - uCamPos) - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
      col = mix(col, uFogColor, f);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  const SKY_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=3) in vec2 aUv;
  uniform mat4 uModel, uViewProj;
  out vec2 vUv;
  void main() { vUv = aUv; gl_Position = uViewProj * (uModel * vec4(aPos, 1.0)); }`;

  const SKY_FS = `#version 300 es
  precision highp float;
  in vec2 vUv;
  uniform sampler2D uMainTex;
  out vec4 fragColor;
  void main() { fragColor = vec4(texture(uMainTex, vUv).rgb, 1.0); }`;

  const RING_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=3) in vec2 aUv;
  uniform mat4 uModel, uViewProj;
  out vec2 vUv; out vec3 vWPos;
  void main() { vec4 wp = uModel * vec4(aPos, 1.0); vWPos = wp.xyz; vUv = aUv; gl_Position = uViewProj * wp; }`;

  const RING_FS = `#version 300 es
  precision highp float;
  in vec2 vUv; in vec3 vWPos;
  uniform sampler2D uMainTex;
  uniform vec3 uCamPos, uSunDir, uTint;
  uniform float uPlanetRadius;
  out vec4 fragColor;
  void main() {
    vec4 tex = texture(uMainTex, vUv);
    vec3 oc = vWPos;
    float b = dot(oc, uSunDir);
    float shadow = 1.0;
    if (b < 0.0) {
      float c = dot(oc, oc) - uPlanetRadius * uPlanetRadius;
      float disc = b * b - c;
      if (disc > -180.0) shadow = mix(0.11, 1.0, smoothstep(-3.0, 6.0, disc / max(uPlanetRadius * 2.0, 1.0)));
    }
    vec3 viewDir = normalize(uCamPos - vWPos);
    float scatter = pow(max(dot(-viewDir, uSunDir), 0.0), 4.0) * 0.22 + 1.0;
    vec3 rgb = mix(vec3(0.05, 0.05, 0.11), tex.rgb * uTint * shadow * scatter, shadow * 0.90 + 0.10);
    fragColor = vec4(rgb, clamp(tex.a, 0.0, 1.0));
  }`;

  const ATM_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNrm;
  uniform mat4 uModel, uViewProj;
  out vec3 vWPos; out vec3 vWNrm;
  void main() { vec4 wp = uModel * vec4(aPos, 1.0); vWPos = wp.xyz; vWNrm = normalize(mat3(uModel) * aNrm); gl_Position = uViewProj * wp; }`;

  const ATM_FS = `#version 300 es
  precision highp float;
  in vec3 vWPos; in vec3 vWNrm;
  uniform vec3 uCamPos, uSunDir, uColor;
  uniform float uPower, uIntensity, uWrap, uIsOuter;
  out vec4 fragColor;
  void main() {
    vec3 n = normalize(vWNrm);
    vec3 v = normalize(uCamPos - vWPos);
    float sunDot = dot(n, uSunDir);
    float lit = pow(clamp((sunDot + uWrap) / (1.0 + uWrap), 0.0, 1.0), 1.35);
    float twilight = exp(-pow((sunDot + 0.04) * 3.8, 2.0)) * 0.28;
    vec3 tint = mix(uColor, vec3(0.95, 0.62, 0.42), twilight * 0.65);
    float rim = uIsOuter > 0.5
      ? pow(clamp(dot(-n, v), 0.0, 1.0), uPower) * 2.2
      : pow(1.0 - clamp(dot(n, v), 0.0, 1.0), uPower) * smoothstep(0.0, 0.14, clamp(dot(n, v), 0.0, 1.0));
    fragColor = vec4(tint * (rim * lit * uIntensity), 1.0);
  }`;

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    return sh;
  }

  function makeProg(gl, vs, fs) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  async function loadMesh(gl, name) {
    const [vr, ir] = await Promise.all([
      fetch(`assets/meshes/${name}.vbin`).then(r => r.arrayBuffer()),
      fetch(`assets/meshes/${name}.ibin`).then(r => r.arrayBuffer()),
    ]);
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, vr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 48, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 48, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 48, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 48, 40);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ir, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { vao, count: ir.byteLength / 4 };
  }

  function loadTex(gl, filename, clampWrap) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const t = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        const w = clampWrap ? gl.CLAMP_TO_EDGE : gl.REPEAT;
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, w);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, w);
        resolve(t);
      };
      img.onerror = reject;
      img.src = `assets/textures/${filename}`;
    });
  }

  // ==================== Scene Definitions ====================
  const SCENES = {
    map: {
      title: "KAELOS DESERT MAP",
      defaultNav: "fly",
      pos: [-300, 127.4, -220], yaw: 34, pitch: -8,
      orbitTarget: [0, 35, 220], orbitDist: 980, orbitYaw: 214, orbitPitch: 24,
      fov: 62, near: 0.6, far: 18000,
      speed: 95, minSpeed: 8, maxSpeed: 2000,
      bmin: [-1490, -58, -1490], bmax: [1490, 900, 1490],
      bookmarks: [
        { label: "Start", pos: [-300, 127.4, -220], yaw: 34, pitch: -8 },
        { label: "Red Basin", pos: [390, 165, -510], yaw: 139, pitch: 26 },
        { label: "Canyon Arch", pos: [-616, 86, 930], yaw: 322, pitch: 6 },
        { label: "Overview", pos: [0, 1250, -1750], yaw: 0, pitch: 38 },
        { label: "Mesa Sky", pos: [-40, 210, 420], yaw: 8, pitch: 4 },
      ],
    },
    hero: {
      title: "KAELOS HERO — FPP / TPP",
      defaultNav: "orbit",
      pos: [-275, 40, -185], yaw: 34, pitch: 8,
      orbitTarget: [-275, 40, -185], orbitDist: 4.5, orbitYaw: 214, orbitPitch: 14,
      fov: 58, near: 0.12, far: 18000,
      speed: 8.5, minSpeed: 2, maxSpeed: 120,
      bmin: [-1490, -58, -1490], bmax: [1490, 900, 1490],
      bookmarks: [
        { label: "Hero Dunes", heroPos: [-275, -185], heroYaw: 34 },
        { label: "Canyon Rim", heroPos: [-655, 995], heroYaw: 18 },
        { label: "Red Basin", heroPos: [640, -800], heroYaw: 145 },
      ],
    },
    planet: {
      title: "PLANET KAELOS SYSTEM",
      defaultNav: "orbit",
      pos: [0, 42, 330], yaw: 180, pitch: 7.3,
      orbitTarget: [0, 0, 0], orbitDist: 332.7, orbitYaw: 0, orbitPitch: 7.3,
      fov: 52, near: 0.3, far: 8000,
      speed: 35, minSpeed: 2, maxSpeed: 600,
      bmin: [-266, -168, -196], bmax: [266, 280, 448],
      bookmarks: [
        { label: "Hero", pos: [0, 42, 330], yaw: 180, pitch: 7.3, orbit: [0, 0, 0, 332.7, 0, 7.3] },
        { label: "Rings", pos: [-165, 118, 175], yaw: 136, pitch: 28, orbit: [0, 0, 0, 268, -43, 26] },
        { label: "Night Side", pos: [215, 35, -185], yaw: 310, pitch: 7, orbit: [0, 0, 0, 286, 130, 7] },
        { label: "Moon A", pos: [130, 52, 162], yaw: 40, pitch: 15, orbit: [156.8, 42, 128.8, 44, -140, 13] },
        { label: "Full System", pos: [0, 240, 520], yaw: 180, pitch: 24, orbit: [0, 0, 0, 572, 0, 25] },
      ],
    },
  };

  async function main() {
    const canvas = document.getElementById("gl");
    const gl = canvas.getContext("webgl2", { antialias: true, powerPreference: "high-performance" });
    if (!gl) {
      document.getElementById("loadMsg").textContent = "WebGL2 is required (use Chrome, Edge, or Firefox).";
      return;
    }

    const bar = document.getElementById("barFill");
    const loadMsg = document.getElementById("loadMsg");
    const setProg = (p, m) => { bar.style.width = `${p}%`; loadMsg.textContent = m; };

    setProg(10, "Compiling WebGL2 shaders…");
    const progStd = makeProg(gl, STD_VS, STD_FS);
    const progSky = makeProg(gl, SKY_VS, SKY_FS);
    const progRing = makeProg(gl, RING_VS, RING_FS);
    const progAtm = makeProg(gl, ATM_VS, ATM_FS);
    const manifest = await fetch("assets/manifest.json").then(r => r.json());

    const hgrid = new Float32Array(await fetch("assets/meshes/terrain_height_257.f32").then(r => r.arrayBuffer()));
    function sampleGroundY(x, z) {
      const fx = clamp((x + 1536) / 3072 * 256, 0, 255.999);
      const fz = clamp((z + 1536) / 3072 * 256, 0, 255.999);
      const ix = fx | 0, iz = fz | 0, tx = fx - ix, tz = fz - iz;
      const h00 = hgrid[iz*257 + ix], h10 = hgrid[iz*257 + ix + 1];
      const h01 = hgrid[(iz+1)*257 + ix], h11 = hgrid[(iz+1)*257 + ix + 1];
      return (h00*(1-tx) + h10*tx)*(1-tz) + (h01*(1-tx) + h11*tx)*tz;
    }

    setProg(22, "Loading 3D meshes…");
    const meshes = {};
    await Promise.all(Object.keys(manifest.meshes).map(async n => { meshes[n] = await loadMesh(gl, n); }));

    setProg(56, "Loading high-res textures…");
    const tex = {};
    const texTasks = [
      ["rock_a", "T_Kaelos_Rock_Albedo.jpg", false],
      ["rock_n", "T_Kaelos_Rock_Normal.jpg", false],
      ["sky_map", "T_Sky_KaelosDusk.jpg", true],
      ["sky_space", "T_Sky_Space.jpg", true],
      ["planet_a", "T_Kaelos_Planet_Albedo.jpg", true],
      ["planet_n", "T_Kaelos_Planet_Normal.jpg", true],
      ["ring", "T_Kaelos_Ring.png", true],
      ["moon", "T_Kaelos_Moon_Albedo.jpg", true],
    ];
    for (let i = 0; i < 16; i++) {
      const k = String(i).padStart(2, "0");
      texTasks.push([`t${k}_a`, `T_Terrain_${k}_Albedo.jpg`, true]);
      texTasks.push([`t${k}_n`, `T_Terrain_${k}_Normal.jpg`, true]);
    }
    let done = 0;
    await Promise.all(texTasks.map(async ([k, fn, cl]) => {
      tex[k] = await loadTex(gl, fn, cl);
      done++;
      setProg(56 + Math.round(done / texTasks.length * 36), `Loading textures (${done}/${texTasks.length})…`);
    }));

    setProg(94, "Loading rigged 3D hero (45 bones, 3 animations)…");
    let heroModel = null;
    try {
      heroModel = await window.KaelosHero.loadGLB(gl, "assets/hero/Kaelos_Explorer_Hero.glb");
    } catch (e) {
      console.warn("Hero GLB load failed:", e);
    }
    setProg(100, "Ready!");

    // Split map objects into terrain, hero rocks (always drawn), and boulders (distance-culled for 60 FPS!)
    const terrainDraws = [];
    const heroRockDraws = [];
    const boulderDraws = [];
    for (const o of manifest.map_objects) {
      if (o.mesh === "SkyDome_Map") continue;
      const rec = { ...o, model: mat4FromTRS(o.pos, o.quat, o.scale), x: o.pos[0], y: o.pos[1], z: o.pos[2] };
      if (o.mesh.startsWith("Terrain_Chunk_")) terrainDraws.push({ ...rec, key: o.mesh.slice(-2) });
      else if (o.mesh === "Rock_Boulders_A") boulderDraws.push(rec);
      else heroRockDraws.push(rec);
    }

    const pivMat = mat4FromTRS([0,0,0], eulerToQuat(...manifest.planet_pivot_euler), [1,1,1]);
    const planetDraws = manifest.planet_objects.map(o => {
      const localM = mat4FromTRS(o.pos, o.quat, o.scale);
      const underPivot = (o.name === "Planet_Kaelos" || o.name === "Kaelos_Rings" || o.name === "Kaelos_DebrisBelt");
      return { ...o, model: underPivot ? mat4Mul(pivMat, localM) : localM };
    });

    // State
    let mode = "map";
    let nav = "fly"; // "fly" | "orbit"
    let pos = [...SCENES.map.pos];
    let vel = [0, 0, 0];
    let yaw = SCENES.map.yaw;
    let pitch = SCENES.map.pitch;
    let speed = SCENES.map.speed;
    let orbitTarget = [...SCENES.map.orbitTarget];
    let orbitDist = SCENES.map.orbitDist;
    let orbitYaw = SCENES.map.orbitYaw;
    let orbitPitch = SCENES.map.orbitPitch;
    let autoOrbit = false;
    let collide = true;
    let bounded = true;
    let showHelp = true;
    let perfMode = 1; // 1 = fast laptop 1x, 1.5 = crisp high
    let locked = false;
    let dragBtn = -1;
    let lastX = 0, lastY = 0;
    let pinchDist = 0;
    const keys = new Set();

    // DOM refs
    const btnMap = document.getElementById("btnMap");
    const btnHero = document.getElementById("btnHero");
    const btnPlanet = document.getElementById("btnPlanet");
    const btnNav = document.getElementById("btnNav");
    const btnPerf = document.getElementById("btnPerf");
    const btnCol = document.getElementById("btnCol");
    const btnBounds = document.getElementById("btnBounds");
    const btnSpin = document.getElementById("btnSpin");
    const btnReset = document.getElementById("btnReset");
    const btnHelp = document.getElementById("btnHelp");
    const heroControls = document.getElementById("heroControls");
    const btnCamView = document.getElementById("btnCamView");
    const btnAnimIdle = document.getElementById("btnAnimIdle");
    const btnAnimWalk = document.getElementById("btnAnimWalk");
    const btnAnimSlash = document.getElementById("btnAnimSlash");
    const btnAnimRest = document.getElementById("btnAnimRest");
    const statsEl = document.getElementById("stats");
    const fpsEl = document.getElementById("fps");
    const helpEl = document.getElementById("help");
    const titleEl = document.getElementById("title");
    const bmEl = document.getElementById("bookmarks");

    // Hero live state (standing on Kaelos desert!)
    let heroPos = [-275, sampleGroundY(-275, -185), -185];
    let heroYaw = 34;
    let heroView = "tpp"; // "tpp" | "fpp" | "orbit"
    let heroAnim = "Idle_Ready"; // "Idle_Ready" | "Walk_Cycle" | "Sword_Slash_Test" | "REST"
    let heroAnimT = 0;
    let heroForcedAnim = null;
    const heroModelM = new Float32Array(16);

    function syncUI() {
      btnNav.textContent = nav === "fly" ? "Mode: Free-Fly" : "Mode: Orbit";
      btnCol.textContent = `C Col: ${collide ? "ON" : "OFF"}`;
      btnBounds.textContent = `B Bounds: ${bounded ? "Box" : "Full Roam"}`;
      btnPerf.textContent = perfMode === 1 ? "Perf: 1×" : "Perf: High";
      btnSpin.style.display = nav === "orbit" ? "inline-block" : "none";
      btnSpin.textContent = `Auto-Orbit: ${autoOrbit ? "ON" : "OFF"}`;
      btnSpin.classList.toggle("active", autoOrbit);
      heroControls.style.display = mode === "hero" ? "flex" : "none";
      btnCamView.textContent = `V View: ${heroView.toUpperCase()}`;
      const curA = heroForcedAnim || heroAnim;
      btnAnimIdle.classList.toggle("active", curA === "Idle_Ready");
      btnAnimWalk.classList.toggle("active", curA === "Walk_Cycle");
      btnAnimSlash.classList.toggle("active", curA === "Sword_Slash_Test");
      btnAnimRest.classList.toggle("active", curA === "REST");
    }

    function applyOrbitCamera() {
      const yr = orbitYaw * DEG, pr = orbitPitch * DEG;
      const cp = Math.cos(pr);
      pos[0] = orbitTarget[0] + Math.sin(yr) * cp * orbitDist;
      pos[1] = orbitTarget[1] + Math.sin(pr) * orbitDist;
      pos[2] = orbitTarget[2] + Math.cos(yr) * cp * orbitDist;
      // Look straight at orbitTarget
      const dx = orbitTarget[0] - pos[0], dy = orbitTarget[1] - pos[1], dz = orbitTarget[2] - pos[2];
      yaw = Math.atan2(dx, dz) / DEG;
      pitch = -Math.asin(clamp(dy / (Math.hypot(dx, dy, dz) || 1), -1, 1)) / DEG;
    }

    function switchMode(m) {
      mode = m;
      const sc = SCENES[m];
      nav = sc.defaultNav;
      pos = [...sc.pos]; vel = [0, 0, 0];
      yaw = sc.yaw; pitch = sc.pitch; speed = sc.speed;
      orbitTarget = [...sc.orbitTarget];
      orbitDist = sc.orbitDist; orbitYaw = sc.orbitYaw; orbitPitch = sc.orbitPitch;
      autoOrbit = (m === "planet");
      if (m === "hero") {
        heroPos = [-275, sampleGroundY(-275, -185), -185];
        heroYaw = 34;
        heroView = "tpp";
        heroForcedAnim = null;
        heroAnim = "Idle_Ready";
        orbitTarget = [heroPos[0], heroPos[1] + 1.05, heroPos[2]];
        orbitDist = 4.6;
        orbitYaw = heroYaw + 180;
        orbitPitch = 14;
        applyOrbitCamera();
      } else if (nav === "orbit") {
        applyOrbitCamera();
      }
      titleEl.textContent = sc.title;
      btnMap.classList.toggle("active", m === "map");
      btnHero.classList.toggle("active", m === "hero");
      btnPlanet.classList.toggle("active", m === "planet");
      bmEl.innerHTML = "";
      for (const bm of sc.bookmarks) {
        const b = document.createElement("button");
        b.textContent = bm.label;
        b.onclick = () => {
          vel = [0, 0, 0];
          if (bm.heroPos) {
            heroPos = [bm.heroPos[0], sampleGroundY(bm.heroPos[0], bm.heroPos[1]), bm.heroPos[1]];
            heroYaw = bm.heroYaw || 34;
            orbitTarget = [heroPos[0], heroPos[1] + 1.05, heroPos[2]];
            applyOrbitCamera();
          } else if (bm.orbit && nav === "orbit") {
            orbitTarget = bm.orbit.slice(0, 3);
            orbitDist = bm.orbit[3]; orbitYaw = bm.orbit[4]; orbitPitch = bm.orbit[5];
            applyOrbitCamera();
          } else {
            nav = "fly";
            pos = [...bm.pos]; yaw = bm.yaw; pitch = bm.pitch;
            syncUI();
          }
        };
        bmEl.appendChild(b);
      }
      syncUI();
    }

    // On-screen navpad + attack button
    btnMap.onclick = () => switchMode("map");
    btnHero.onclick = () => switchMode("hero");
    btnPlanet.onclick = () => switchMode("planet");
    btnCamView.onclick = () => {
      heroView = heroView === "tpp" ? "fpp" : (heroView === "fpp" ? "orbit" : "tpp");
      if (heroView === "orbit") { orbitDist = 3.8; orbitPitch = 18; }
      else if (heroView === "tpp") { orbitDist = 4.6; orbitPitch = 14; }
      syncUI();
    };
    btnAnimIdle.onclick = () => { heroForcedAnim = "Idle_Ready"; syncUI(); };
    btnAnimWalk.onclick = () => { heroForcedAnim = "Walk_Cycle"; syncUI(); };
    btnAnimSlash.onclick = () => { heroForcedAnim = "Sword_Slash_Test"; heroAnimT = 0; syncUI(); };
    btnAnimRest.onclick = () => { heroForcedAnim = "REST"; syncUI(); };
    btnNav.onclick = () => {
      if (nav === "fly") {
        // Compute orbit center 180 units ahead (or planet center)
        const b = camBasis(yaw, pitch);
        const dist = mode === "planet" ? Math.max(40, Math.hypot(pos[0], pos[1], pos[2])) : 280;
        orbitTarget = mode === "planet" ? [0, 0, 0] : [pos[0] + b.fwd[0]*dist, pos[1] + b.fwd[1]*dist, pos[2] + b.fwd[2]*dist];
        const dx = pos[0] - orbitTarget[0], dy = pos[1] - orbitTarget[1], dz = pos[2] - orbitTarget[2];
        orbitDist = Math.max(12, Math.hypot(dx, dy, dz));
        orbitYaw = Math.atan2(dx, dz) / DEG;
        orbitPitch = clamp(Math.asin(clamp(dy / orbitDist, -1, 1)) / DEG, -85, 85);
        nav = "orbit";
      } else {
        nav = "fly";
      }
      syncUI();
    };
    btnPerf.onclick = () => { perfMode = perfMode === 1 ? 1.5 : 1; resize(); syncUI(); };
    btnCol.onclick = () => { collide = !collide; syncUI(); };
    btnBounds.onclick = () => { bounded = !bounded; syncUI(); };
    btnSpin.onclick = () => { autoOrbit = !autoOrbit; syncUI(); };
    btnReset.onclick = () => switchMode(mode);
    btnHelp.onclick = () => { showHelp = !showHelp; helpEl.style.display = showHelp ? "block" : "none"; };

    // On-screen navpad for mobile/mouse
    document.querySelectorAll("#navpad button").forEach(btn => {
      const code = btn.dataset.k;
      const dn = e => { e.preventDefault(); keys.add(code); };
      const up = e => { e.preventDefault(); keys.delete(code); };
      btn.addEventListener("pointerdown", dn);
      btn.addEventListener("pointerup", up);
      btn.addEventListener("pointerleave", up);
      btn.addEventListener("pointercancel", up);
    });

    // Mouse / Touch events
    canvas.addEventListener("contextmenu", e => e.preventDefault());
    canvas.addEventListener("mousedown", e => { dragBtn = e.button; lastX = e.clientX; lastY = e.clientY; });
    window.addEventListener("mouseup", () => { dragBtn = -1; });
    canvas.addEventListener("dblclick", () => { if (nav === "fly" && !locked) canvas.requestPointerLock?.(); });
    document.addEventListener("pointerlockchange", () => {
      locked = document.pointerLockElement === canvas;
      canvas.classList.toggle("locked", locked);
    });
    window.addEventListener("mousemove", e => {
      if (locked) {
        yaw += e.movementX * 0.16;
        pitch = clamp(pitch + e.movementY * 0.16, -89, 89);
        return;
      }
      if (dragBtn < 0) return;
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      if (nav === "orbit" && !(mode === "hero" && heroView === "fpp")) {
        autoOrbit = false; btnSpin.textContent = "Auto-Orbit: OFF"; btnSpin.classList.remove("active");
        if (dragBtn === 2 || dragBtn === 1 || e.shiftKey) {
          const b = camBasis(yaw, pitch);
          const pscale = orbitDist * 0.0014;
          orbitTarget[0] -= (b.right[0]*dx - b.up[0]*dy) * pscale;
          orbitTarget[1] -= (b.right[1]*dx - b.up[1]*dy) * pscale;
          orbitTarget[2] -= (b.right[2]*dx - b.up[2]*dy) * pscale;
        } else {
          orbitYaw -= dx * 0.28;
          orbitPitch = clamp(orbitPitch + dy * 0.25, -85, 85);
        }
        applyOrbitCamera();
      } else {
        if (dragBtn === 2 || dragBtn === 1) {
          const b = camBasis(yaw, pitch);
          const pscale = speed * 0.015;
          pos[0] -= (b.right[0]*dx - b.up[0]*dy) * pscale;
          pos[1] -= (b.right[1]*dx - b.up[1]*dy) * pscale;
          pos[2] -= (b.right[2]*dx - b.up[2]*dy) * pscale;
        } else {
          yaw += dx * 0.22;
          pitch = clamp(pitch + dy * 0.22, -89, 89);
        }
      }
    });

    canvas.addEventListener("touchstart", e => {
      if (e.touches.length === 1) { lastX = e.touches[0].clientX; lastY = e.touches[0].clientY; }
      else if (e.touches.length === 2) {
        pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
      }
    }, { passive: true });
    canvas.addEventListener("touchmove", e => {
      if (e.touches.length === 1) {
        const dx = e.touches[0].clientX - lastX, dy = e.touches[0].clientY - lastY;
        lastX = e.touches[0].clientX; lastY = e.touches[0].clientY;
        if (nav === "orbit" && !(mode === "hero" && heroView === "fpp")) {
          autoOrbit = false;
          orbitYaw -= dx * 0.30; orbitPitch = clamp(orbitPitch + dy * 0.26, -85, 85);
          applyOrbitCamera();
        } else {
          yaw += dx * 0.26; pitch = clamp(pitch + dy * 0.26, -89, 89);
        }
      } else if (e.touches.length === 2) {
        const nd = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
        const delta = nd - pinchDist; pinchDist = nd;
        if (nav === "orbit") { orbitDist = clamp(orbitDist * (1 - delta * 0.004), mode === "planet" ? 80 : 30, 3200); applyOrbitCamera(); }
        else { const b = camBasis(yaw, pitch); pos[0] += b.fwd[0]*delta*0.8; pos[1] += b.fwd[1]*delta*0.8; pos[2] += b.fwd[2]*delta*0.8; }
      }
    }, { passive: true });

    canvas.addEventListener("wheel", e => {
      e.preventDefault();
      if (nav === "orbit" && !(mode === "hero" && heroView === "fpp")) {
        orbitDist = clamp(orbitDist * (e.deltaY > 0 ? 1.12 : 1 / 1.12), mode === "hero" ? 2.1 : (mode === "planet" ? 82 : 25), 4200);
        applyOrbitCamera();
      } else {
        const sc = SCENES[mode];
        speed = clamp(speed * (e.deltaY < 0 ? 1.18 : 1 / 1.18), sc.minSpeed, sc.maxSpeed);
      }
    }, { passive: false });

    window.addEventListener("keydown", e => {
      keys.add(e.code);
      if (e.code === "KeyH") btnHelp.click();
      if (e.code === "KeyC") btnCol.click();
      if (e.code === "KeyB") btnBounds.click();
      if (e.code === "KeyR") switchMode(mode);
      if (e.code === "KeyV" && mode === "hero") btnCamView.click();
      if (e.code === "KeyF" && mode === "hero") { heroForcedAnim = "Sword_Slash_Test"; heroAnimT = 0; syncUI(); }
    });
    window.addEventListener("keyup", e => keys.delete(e.code));

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, perfMode);
      canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
      canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
      gl.viewport(0, 0, canvas.width, canvas.height);
    }
    window.addEventListener("resize", resize);
    resize();

    // Uniform caches
    const uStd = {};
    for (const u of ["uModel","uViewProj","uAlbedo","uNormal","uHasNormal","uUvScale","uTint","uBumpScale","uSmoothness","uCamPos","uSunDir","uSunColor","uAmbSky","uAmbEq","uAmbGnd","uFogOn","uFogColor","uFogStart","uFogEnd"])
      uStd[u] = gl.getUniformLocation(progStd, u);
    const uSky = { uModel: gl.getUniformLocation(progSky,"uModel"), uViewProj: gl.getUniformLocation(progSky,"uViewProj"), uMainTex: gl.getUniformLocation(progSky,"uMainTex") };
    const uRing = { uModel: gl.getUniformLocation(progRing,"uModel"), uViewProj: gl.getUniformLocation(progRing,"uViewProj"), uMainTex: gl.getUniformLocation(progRing,"uMainTex"), uCamPos: gl.getUniformLocation(progRing,"uCamPos"), uSunDir: gl.getUniformLocation(progRing,"uSunDir"), uTint: gl.getUniformLocation(progRing,"uTint"), uPlanetRadius: gl.getUniformLocation(progRing,"uPlanetRadius") };
    const uAtm = { uModel: gl.getUniformLocation(progAtm,"uModel"), uViewProj: gl.getUniformLocation(progAtm,"uViewProj"), uCamPos: gl.getUniformLocation(progAtm,"uCamPos"), uSunDir: gl.getUniformLocation(progAtm,"uSunDir"), uColor: gl.getUniformLocation(progAtm,"uColor"), uPower: gl.getUniformLocation(progAtm,"uPower"), uIntensity: gl.getUniformLocation(progAtm,"uIntensity"), uWrap: gl.getUniformLocation(progAtm,"uWrap"), uIsOuter: gl.getUniformLocation(progAtm,"uIsOuter") };

    const mapSun = dirFromAzEl(-68, 7);
    const planetSun = dirFromAzEl(-38, 28);
    const viewM = new Float32Array(16), projM = new Float32Array(16), vpM = new Float32Array(16);
    const skyM = new Float32Array(16);
    const cullDistSq = 1150 * 1150;

    switchMode("map");
    document.getElementById("loading").classList.add("hidden");

    let lastT = performance.now();
    let fpsFrames = 0, fpsAccum = 0, curFps = 0;

    function frame(now) {
      const dt = Math.min(0.05, (now - lastT) * 0.001);
      lastT = now;
      fpsFrames++; fpsAccum += dt;
      if (fpsAccum >= 0.4) { curFps = Math.round(fpsFrames / fpsAccum); fpsEl.textContent = `${curFps} FPS`; fpsFrames = 0; fpsAccum = 0; }

      const sc = SCENES[mode];
      const isDesert = (mode === "map" || mode === "hero");
      if (mode === "hero") {
        // Walk rigged 3D hero smoothly across Kaelos terrain with FPP / TPP / Orbit camera!
        heroAnimT += dt;
        let mf = 0, mr = 0;
        if (keys.has("KeyW") || keys.has("ArrowUp")) mf += 1;
        if (keys.has("KeyS") || keys.has("ArrowDown")) mf -= 1;
        if (keys.has("KeyD") || keys.has("ArrowRight")) mr += 1;
        if (keys.has("KeyA") || keys.has("ArrowLeft")) mr -= 1;
        const moving = (mf !== 0 || mr !== 0);
        if (moving) {
          const lookYaw = heroView === "fpp" ? yaw : (orbitYaw + 180);
          const fwd = [Math.sin(lookYaw * DEG), 0, Math.cos(lookYaw * DEG)];
          const rgt = [Math.cos(lookYaw * DEG), 0, -Math.sin(lookYaw * DEG)];
          const d = normalize3(fwd[0]*mf + rgt[0]*mr, 0, fwd[2]*mf + rgt[2]*mr);
          const mul = (keys.has("ShiftLeft") || keys.has("ShiftRight")) ? 3.2 : 1.0;
          heroPos[0] = clamp(heroPos[0] + d[0] * speed * mul * dt, -1490, 1490);
          heroPos[2] = clamp(heroPos[2] + d[2] * speed * mul * dt, -1490, 1490);
          heroPos[1] = sampleGroundY(heroPos[0], heroPos[2]);
          heroYaw = Math.atan2(d[0], d[2]) / DEG;
          heroAnim = "Walk_Cycle";
          if (heroForcedAnim === "Idle_Ready" || heroForcedAnim === "REST") heroForcedAnim = null;
        } else {
          heroPos[1] = sampleGroundY(heroPos[0], heroPos[2]);
          heroAnim = "Idle_Ready";
        }
        if (heroForcedAnim === "Sword_Slash_Test" && heroAnimT > 1.2) {
          heroForcedAnim = null; syncUI();
        }
        if (heroModel) {
          const activeAnim = heroForcedAnim || heroAnim;
          heroModel.evaluatePose(activeAnim === "REST" ? "__rest__" : activeAnim, heroAnimT);
        }
        if (heroView === "fpp") {
          const yr = yaw * DEG;
          pos[0] = heroPos[0] + Math.sin(yr) * 0.22;
          pos[1] = heroPos[1] + 1.66;
          pos[2] = heroPos[2] + Math.cos(yr) * 0.22;
        } else {
          if (autoOrbit) orbitYaw += dt * 16;
          orbitTarget[0] = heroPos[0];
          orbitTarget[1] = heroPos[1] + (heroView === "orbit" ? 0.98 : 1.22);
          orbitTarget[2] = heroPos[2];
          applyOrbitCamera();
          if (collide) {
            const gy = sampleGroundY(pos[0], pos[2]) + 0.6;
            if (pos[1] < gy) pos[1] = gy;
          }
        }
      } else if (nav === "orbit") {
        if (autoOrbit) orbitYaw += dt * 7.5;
        // Allow WASD panning even inside orbit mode!
        let mf = 0, mr = 0, mu = 0;
        if (keys.has("KeyW") || keys.has("ArrowUp")) mf += 1;
        if (keys.has("KeyS") || keys.has("ArrowDown")) mf -= 1;
        if (keys.has("KeyD") || keys.has("ArrowRight")) mr += 1;
        if (keys.has("KeyA") || keys.has("ArrowLeft")) mr -= 1;
        if (keys.has("Space") || keys.has("KeyE")) mu += 1;
        if (keys.has("ControlLeft") || keys.has("ControlRight") || keys.has("KeyQ")) mu -= 1;
        if (mf || mr || mu) {
          const b = camBasis(yaw, pitch);
          const pspd = (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 4 : 1) * speed * dt;
          orbitTarget[0] += (b.fwd[0]*mf + b.right[0]*mr) * pspd;
          orbitTarget[1] += (b.fwd[1]*mf + b.right[1]*mr + mu) * pspd;
          orbitTarget[2] += (b.fwd[2]*mf + b.right[2]*mr) * pspd;
        }
        applyOrbitCamera();
      } else {
        // Free-fly with smooth inertia
        let mf = 0, mr = 0, mu = 0;
        if (keys.has("KeyW") || keys.has("ArrowUp")) mf += 1;
        if (keys.has("KeyS") || keys.has("ArrowDown")) mf -= 1;
        if (keys.has("KeyD") || keys.has("ArrowRight")) mr += 1;
        if (keys.has("KeyA") || keys.has("ArrowLeft")) mr -= 1;
        if (keys.has("Space") || keys.has("KeyE")) mu += 1;
        if (keys.has("ControlLeft") || keys.has("ControlRight") || keys.has("KeyQ")) mu -= 1;
        let tvx = 0, tvy = 0, tvz = 0;
        if (mf || mr || mu) {
          const b = camBasis(yaw, pitch);
          const d = normalize3(b.fwd[0]*mf + b.right[0]*mr, b.fwd[1]*mf + b.right[1]*mr + mu, b.fwd[2]*mf + b.right[2]*mr);
          const mul = (keys.has("ShiftLeft") || keys.has("ShiftRight")) ? 4 : 1;
          tvx = d[0] * speed * mul; tvy = d[1] * speed * mul; tvz = d[2] * speed * mul;
        }
        const damp = 1 - Math.exp(-10 * dt);
        vel[0] += (tvx - vel[0]) * damp; vel[1] += (tvy - vel[1]) * damp; vel[2] += (tvz - vel[2]) * damp;
        pos[0] += vel[0] * dt; pos[1] += vel[1] * dt; pos[2] += vel[2] * dt;
      }

      if (bounded && mode !== "hero") {
        pos[0] = clamp(pos[0], sc.bmin[0], sc.bmax[0]);
        pos[1] = clamp(pos[1], sc.bmin[1], sc.bmax[1]);
        pos[2] = clamp(pos[2], sc.bmin[2], sc.bmax[2]);
      }
      if (collide && mode !== "hero") {
        if (mode === "map" && pos[0] >= -1536 && pos[0] <= 1536 && pos[2] >= -1536 && pos[2] <= 1536) {
          const gy = sampleGroundY(pos[0], pos[2]) + 1.8;
          if (pos[1] < gy) pos[1] = gy;
        } else if (mode === "planet") {
          const d = Math.hypot(pos[0], pos[1], pos[2]);
          if (d < 72.2) { const s = 72.2 / Math.max(d, 0.01); pos[0] *= s; pos[1] *= s; pos[2] *= s; }
        }
      }

      const basis = camBasis(yaw, pitch);
      mat4ViewLH(pos, basis, viewM);
      mat4PerspectiveLH(sc.fov, canvas.width / canvas.height, sc.near, sc.far, projM);
      mat4Mul(projM, viewM, vpM);

      gl.clearColor(isDesert ? 0.80 : 0.01, isDesert ? 0.57 : 0.012, isDesert ? 0.42 : 0.03, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      let drawCount = 0;

      // 1. SkyDome centered on camera
      skyM.fill(0); skyM[0] = skyM[5] = skyM[10] = skyM[15] = 1;
      skyM[12] = pos[0]; skyM[13] = pos[1]; skyM[14] = pos[2];
      const skyName = isDesert ? "SkyDome_Map" : "SkyDome_Planet";
      gl.useProgram(progSky);
      gl.disable(gl.CULL_FACE);
      gl.depthMask(false);
      gl.uniformMatrix4fv(uSky.uModel, false, skyM);
      gl.uniformMatrix4fv(uSky.uViewProj, false, vpM);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex[isDesert ? "sky_map" : "sky_space"]);
      gl.uniform1i(uSky.uMainTex, 0);
      gl.bindVertexArray(meshes[skyName].vao);
      gl.drawElements(gl.TRIANGLES, meshes[skyName].count, gl.UNSIGNED_INT, 0);
      gl.depthMask(true);
      drawCount++;

      // 2. Opaque geometry
      gl.useProgram(progStd);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.frontFace(gl.CW);
      gl.uniformMatrix4fv(uStd.uViewProj, false, vpM);
      gl.uniform3fv(uStd.uCamPos, pos);
      gl.uniform2f(uStd.uUvScale, 1, 1);
      gl.uniform1i(uStd.uAlbedo, 0);
      gl.uniform1i(uStd.uNormal, 1);

      if (isDesert) {
        gl.uniform3fv(uStd.uSunDir, mapSun);
        gl.uniform3f(uStd.uSunColor, 1.35, 1.134, 0.891);
        gl.uniform3f(uStd.uAmbSky, 0.40, 0.40, 0.52);
        gl.uniform3f(uStd.uAmbEq, 0.46, 0.35, 0.29);
        gl.uniform3f(uStd.uAmbGnd, 0.20, 0.14, 0.11);
        gl.uniform1i(uStd.uFogOn, 1);
        gl.uniform3f(uStd.uFogColor, 0.80, 0.57, 0.42);
        gl.uniform1f(uStd.uFogStart, 700);
        gl.uniform1f(uStd.uFogEnd, 6000);
        gl.uniform1i(uStd.uHasNormal, 1);
        gl.uniform3f(uStd.uTint, 1, 1, 1);
        gl.uniform1f(uStd.uBumpScale, 1.15);
        gl.uniform1f(uStd.uSmoothness, 0.05);

        for (let i = 0; i < terrainDraws.length; i++) {
          const o = terrainDraws[i];
          gl.uniformMatrix4fv(uStd.uModel, false, o.model);
          gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex[`t${o.key}_a`]);
          gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex[`t${o.key}_n`]);
          gl.bindVertexArray(meshes[o.mesh].vao);
          gl.drawElements(gl.TRIANGLES, meshes[o.mesh].count, gl.UNSIGNED_INT, 0);
          drawCount++;
        }

        // Bind rock texture ONCE for all arches, spires, and visible boulders!
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.rock_a);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex.rock_n);
        gl.uniform1f(uStd.uSmoothness, 0.10);

        for (let i = 0; i < heroRockDraws.length; i++) {
          const o = heroRockDraws[i];
          gl.uniformMatrix4fv(uStd.uModel, false, o.model);
          gl.bindVertexArray(meshes[o.mesh].vao);
          gl.drawElements(gl.TRIANGLES, meshes[o.mesh].count, gl.UNSIGNED_INT, 0);
          drawCount++;
        }

        // Distance-culled boulders (massive speedup on laptops!)
        const bMesh = meshes.Rock_Boulders_A;
        gl.bindVertexArray(bMesh.vao);
        const px = pos[0], py = pos[1], pz = pos[2];
        for (let i = 0; i < boulderDraws.length; i++) {
          const o = boulderDraws[i];
          const dx = o.x - px, dy = o.y - py, dz = o.z - pz;
          if (dx*dx + dy*dy + dz*dz > cullDistSq) continue;
          gl.uniformMatrix4fv(uStd.uModel, false, o.model);
          gl.drawElements(gl.TRIANGLES, bMesh.count, gl.UNSIGNED_INT, 0);
          drawCount++;
        }

        // Draw rigged 3D Kaelos Explorer Hero right inside the desert scene (hidden only in FPP so no helmet clipping!)
        if (heroModel && mode === "hero" && heroView !== "fpp") {
          const hq = eulerToQuat(0, heroYaw, 0);
          heroModelM.set(mat4FromTRS(heroPos, hq, [1, 1, 1]));
          heroModel.draw(heroModelM, vpM, {
            camPos: pos,
            sunDir: mapSun,
            sunColor: [1.35, 1.134, 0.891],
            ambSky: [0.40, 0.40, 0.52],
            ambEq: [0.46, 0.35, 0.29],
            ambGnd: [0.20, 0.14, 0.11],
            fogColor: [0.80, 0.57, 0.42],
            fogOn: true,
            fogStart: 700,
            fogEnd: 6000,
          });
          drawCount += 7;
        }
      } else {
        gl.uniform3fv(uStd.uSunDir, planetSun);
        gl.uniform3f(uStd.uSunColor, 1.45, 1.3775, 1.276);
        gl.uniform3f(uStd.uAmbSky, 0.11, 0.13, 0.22);
        gl.uniform3f(uStd.uAmbEq, 0.07, 0.08, 0.14);
        gl.uniform3f(uStd.uAmbGnd, 0.03, 0.03, 0.05);
        gl.uniform1i(uStd.uFogOn, 0);

        for (const o of planetDraws) {
          if (o.mesh === "SkyDome_Planet" || o.mesh === "Kaelos_Rings" || o.mesh.startsWith("Atmosphere_")) continue;
          gl.uniformMatrix4fv(uStd.uModel, false, o.model);
          if (o.mesh === "Planet_Kaelos") {
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.planet_a);
            gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex.planet_n);
            gl.uniform1i(uStd.uHasNormal, 1); gl.uniform3f(uStd.uTint, 1, 1, 1); gl.uniform1f(uStd.uBumpScale, 1.25); gl.uniform1f(uStd.uSmoothness, 0.08);
          } else if (o.mesh === "Kaelos_DebrisBelt") {
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.rock_a);
            gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex.rock_n);
            gl.uniform1i(uStd.uHasNormal, 1); gl.uniform3f(uStd.uTint, 0.68, 0.56, 0.49); gl.uniform1f(uStd.uBumpScale, 1.0); gl.uniform1f(uStd.uSmoothness, 0.08);
          } else {
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.moon);
            gl.uniform1i(uStd.uHasNormal, 0); gl.uniform3f(uStd.uTint, 1, 1, 1); gl.uniform1f(uStd.uSmoothness, 0.04);
          }
          gl.bindVertexArray(meshes[o.mesh].vao);
          gl.drawElements(gl.TRIANGLES, meshes[o.mesh].count, gl.UNSIGNED_INT, 0);
          drawCount++;
        }

        // Atmosphere additive shells
        gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false);
        gl.useProgram(progAtm);
        gl.uniformMatrix4fv(uAtm.uViewProj, false, vpM);
        gl.uniform3fv(uAtm.uCamPos, pos);
        gl.uniform3fv(uAtm.uSunDir, planetSun);
        gl.cullFace(gl.FRONT);
        const ao = planetDraws.find(d => d.mesh === "Atmosphere_Outer");
        gl.uniformMatrix4fv(uAtm.uModel, false, ao.model);
        gl.uniform3f(uAtm.uColor, 0.38, 0.58, 1.0); gl.uniform1f(uAtm.uPower, 3.1); gl.uniform1f(uAtm.uIntensity, 1.15); gl.uniform1f(uAtm.uWrap, 0.24); gl.uniform1f(uAtm.uIsOuter, 1.0);
        gl.bindVertexArray(meshes.Atmosphere_Outer.vao);
        gl.drawElements(gl.TRIANGLES, meshes.Atmosphere_Outer.count, gl.UNSIGNED_INT, 0);
        gl.cullFace(gl.BACK);
        const ai = planetDraws.find(d => d.mesh === "Atmosphere_Inner");
        gl.uniformMatrix4fv(uAtm.uModel, false, ai.model);
        gl.uniform3f(uAtm.uColor, 0.55, 0.76, 1.0); gl.uniform1f(uAtm.uPower, 2.9); gl.uniform1f(uAtm.uIntensity, 1.45); gl.uniform1f(uAtm.uWrap, 0.28); gl.uniform1f(uAtm.uIsOuter, 0.0);
        gl.bindVertexArray(meshes.Atmosphere_Inner.vao);
        gl.drawElements(gl.TRIANGLES, meshes.Atmosphere_Inner.count, gl.UNSIGNED_INT, 0);

        // Rings with analytic planet shadow
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(progRing);
        const rg = planetDraws.find(d => d.mesh === "Kaelos_Rings");
        gl.uniformMatrix4fv(uRing.uModel, false, rg.model);
        gl.uniformMatrix4fv(uRing.uViewProj, false, vpM);
        gl.uniform3fv(uRing.uCamPos, pos);
        gl.uniform3fv(uRing.uSunDir, planetSun);
        gl.uniform3f(uRing.uTint, 1.0, 0.93, 0.84);
        gl.uniform1f(uRing.uPlanetRadius, 70.0);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.ring);
        gl.uniform1i(uRing.uMainTex, 0);
        gl.bindVertexArray(meshes.Kaelos_Rings.vao);
        gl.drawElements(gl.TRIANGLES, meshes.Kaelos_Rings.count, gl.UNSIGNED_INT, 0);
        gl.depthMask(true); gl.disable(gl.BLEND);
        drawCount += 3;
      }

      statsEl.innerHTML = `Speed: ${speed.toFixed(0)} m/s · Alt: ${pos[1].toFixed(1)} m · Draws: ${drawCount}<br>Pos: (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}, ${pos[2].toFixed(1)})`;
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  main().catch(err => {
    console.error(err);
    document.getElementById("loadMsg").textContent = "Error: " + err.message;
  });
})();
