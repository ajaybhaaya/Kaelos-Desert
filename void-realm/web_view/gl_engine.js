// Void Realm — Zero-Dependency WebGL 2 Engine & Custom GLSL ES 3.00 Pipeline
// Binary glTF 2.0 (.glb) parser, PBR dark-fantasy shaders, volumetric beams,
// GPU particles, equirectangular skybox, multi-pass HDR separable Gaussian bloom,
// ACES Filmic tonemapping, wireframe overlay, smooth orbit/fly camera.

const LAYER_ORDER = [
  'void_blade_island',
  'void_blade',
  'energy_streams',
  'castle_island',
  'gothic_castle',
  'chain_network',
  'debris_islands',
  'foreground_framing',
  'light_beams',
];

const MAT_TYPE = {
  Standard: 0,
  BladeRune: 1,
  BladeGlass: 2,
  AltarCrack: 3,
  AltarStone: 4,
  ChainIron: 5,
  ChainRune: 6,
  CastleWindow: 7,
  VoidCrystal: 8,
  BladeMetal: 9,
  CastleRoof: 10,
  ForegroundRock: 11,
};

// -------------------- Minimal Vec3 / Mat4 Math --------------------
const V3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
  lerp: (a, b, t) => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ],
};

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4LookAt(eye, target, up) {
  const z = V3.norm(V3.sub(eye, target));
  const x = V3.norm(V3.cross(up, z));
  const y = V3.cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -V3.dot(x, eye), -V3.dot(y, eye), -V3.dot(z, eye), 1,
  ]);
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

// -------------------- Deterministic PRNG --------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// -------------------- Binary glTF 2.0 (.glb) Parser --------------------
const COMPONENT_SIZE = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const TYPE_COUNT = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

function parseGlb(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (view.byteLength < 20) throw new Error('GLB file truncated');
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) throw new Error('Invalid GLB magic header');
  const version = view.getUint32(4, true);
  if (version !== 2) throw new Error(`Unsupported glTF version: ${version}`);

  let offset = 12;
  let gltf = null;
  let binBuffer = null;

  while (offset + 8 <= view.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    if (chunkType === 0x4e4f534a) {
      const jsonBytes = new Uint8Array(arrayBuffer, dataStart, chunkLen);
      gltf = JSON.parse(new TextDecoder().decode(jsonBytes));
    } else if (chunkType === 0x004e4942) {
      binBuffer = arrayBuffer.slice(dataStart, dataStart + chunkLen);
    }
    offset = dataStart + chunkLen;
  }

  if (!gltf || !binBuffer) throw new Error('GLB missing JSON or BIN chunk');

  const readAccessor = (accIndex) => {
    const acc = gltf.accessors[accIndex];
    const bv = gltf.bufferViews[acc.bufferView];
    const count = acc.count;
    const numComp = TYPE_COUNT[acc.type];
    const compSize = COMPONENT_SIZE[acc.componentType];
    const byteOffset = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = bv.byteStride || numComp * compSize;
    const dv = new DataView(binBuffer, byteOffset, bv.byteLength - (acc.byteOffset || 0));

    // Fast paths for tightly packed buffers (float32, uint32, uint16, uint8) — zero wasted CPU/VRAM!
    if (stride === numComp * compSize) {
      if (acc.componentType === 5126 && (byteOffset & 3) === 0) {
        return { data: new Float32Array(binBuffer, byteOffset, count * numComp), numComp, count, componentType: 5126, normalized: Boolean(acc.normalized) };
      }
      if (acc.componentType === 5125 && (byteOffset & 3) === 0) {
        return { data: new Uint32Array(binBuffer, byteOffset, count * numComp), numComp, count, componentType: 5125, normalized: false };
      }
      if (acc.componentType === 5123 && (byteOffset & 1) === 0) {
        return { data: new Uint16Array(binBuffer, byteOffset, count * numComp), numComp, count, componentType: 5123, normalized: Boolean(acc.normalized) };
      }
      if (acc.componentType === 5121) {
        return { data: new Uint8Array(binBuffer, byteOffset, count * numComp), numComp, count, componentType: 5121, normalized: Boolean(acc.normalized) };
      }
    }

    const total = count * numComp;
    const out = acc.componentType === 5125 ? new Uint32Array(total)
      : acc.componentType === 5123 ? new Uint16Array(total)
      : acc.componentType === 5121 ? new Uint8Array(total)
      : new Float32Array(total);
    for (let i = 0; i < count; i++) {
      const row = i * stride;
      for (let k = 0; k < numComp; k++) {
        const p = row + k * compSize;
        if (acc.componentType === 5126) out[i * numComp + k] = dv.getFloat32(p, true);
        else if (acc.componentType === 5125) out[i * numComp + k] = dv.getUint32(p, true);
        else if (acc.componentType === 5123) out[i * numComp + k] = dv.getUint16(p, true);
        else if (acc.componentType === 5121) out[i * numComp + k] = dv.getUint8(p);
      }
    }
    return { data: out, numComp, count, componentType: acc.componentType, normalized: Boolean(acc.normalized) };
  };

  const primitives = [];
  const materials = gltf.materials || [];
  const nodes = gltf.nodes || [];
  const meshes = gltf.meshes || [];

  const emitNode = (node) => {
    if (node.mesh !== undefined) {
      const mesh = meshes[node.mesh];
      const baseName = node.name || mesh.name || `mesh_${node.mesh}`;
      for (let pi = 0; pi < mesh.primitives.length; pi++) {
        const prim = mesh.primitives[pi];
        const attrs = prim.attributes || {};
        if (attrs.POSITION === undefined) continue;
        const pos = readAccessor(attrs.POSITION);
        const norm = attrs.NORMAL !== undefined ? readAccessor(attrs.NORMAL) : null;
        const uv = attrs.TEXCOORD_0 !== undefined ? readAccessor(attrs.TEXCOORD_0) : null;
        const col = attrs.COLOR_0 !== undefined ? readAccessor(attrs.COLOR_0) : null;
        const idx = prim.indices !== undefined ? readAccessor(prim.indices) : null;
        const mat = prim.material !== undefined ? materials[prim.material] : null;
        primitives.push({
          name: baseName,
          materialIndex: prim.material ?? -1,
          materialName: mat?.name || 'DarkStone',
          gltfMaterial: mat,
          positions: pos.data,
          vertexCount: pos.count,
          normals: norm?.data || null,
          uvs: uv?.data || null,
          colors: col?.data || null,
          colorNumComp: col?.numComp || 4,
          colorComponentType: col?.componentType || 5126,
          colorNormalized: col ? col.normalized || col.componentType !== 5126 : false,
          indices: idx ? idx.data : null,
          indexComponentType: idx?.componentType || 5125,
        });
      }
    }
  };

  if (nodes.length > 0) {
    for (const n of nodes) emitNode(n);
  } else {
    for (let mi = 0; mi < meshes.length; mi++) emitNode({ mesh: mi, name: meshes[mi].name });
  }

  return { gltf, primitives };
}

function inferLayerGroup(name) {
  const lower = (name || '').toLowerCase();
  for (const g of LAYER_ORDER) {
    if (lower.startsWith(g)) return g;
  }
  for (const g of LAYER_ORDER) {
    if (lower.includes(g)) return g;
  }
  if (lower.includes('energy')) return 'energy_streams';
  if (lower.includes('beam')) return 'light_beams';
  if (lower.includes('castle') && lower.includes('island')) return 'castle_island';
  if (lower.includes('castle')) return 'gothic_castle';
  if (lower.includes('blade') && lower.includes('island')) return 'void_blade_island';
  if (lower.includes('blade')) return 'void_blade';
  if (lower.includes('chain')) return 'chain_network';
  if (lower.includes('foreground')) return 'foreground_framing';
  return 'debris_islands';
}

function inferMatType(name) {
  switch (name) {
    case 'BladeRune': return MAT_TYPE.BladeRune;
    case 'BladeGlass': return MAT_TYPE.BladeGlass;
    case 'AltarCrack': return MAT_TYPE.AltarCrack;
    case 'AltarStone': return MAT_TYPE.AltarStone;
    case 'ChainIron': return MAT_TYPE.ChainIron;
    case 'ChainRune': return MAT_TYPE.ChainRune;
    case 'CastleWindow': return MAT_TYPE.CastleWindow;
    case 'VoidCrystal': return MAT_TYPE.VoidCrystal;
    case 'BladeMetal': return MAT_TYPE.BladeMetal;
    case 'CastleRoof': return MAT_TYPE.CastleRoof;
    case 'ForegroundRock': return MAT_TYPE.ForegroundRock;
    default: return MAT_TYPE.Standard;
  }
}

// -------------------- GLSL ES 3.00 Shaders --------------------
const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const SKYBOX_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSkyTex;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamForward;
uniform float uTanHalfFov;
uniform float uAspect;
uniform vec3 uMoonDir;
uniform float uTime;
uniform float uSkyYawOffset;
uniform int uSkyFlipX;

const float PI = 3.14159265359;
const float TAU = 6.28318530718;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 dir = normalize(
    uCamForward
    + uCamRight * (ndc.x * uAspect * uTanHalfFov)
    + uCamUp * (ndc.y * uTanHalfFov)
  );

  // Exact inverse of textures.rs equirectangular panorama:
  // lon = (u - 0.5) * TAU, lat = (0.5 - v) * PI, dir = (sin(lon)*cos(lat), sin(lat), -cos(lon)*cos(lat))
  float lon = atan(dir.x, -dir.z) + uSkyYawOffset;
  if (uSkyFlipX != 0) lon = -lon;
  float u = fract(lon / TAU + 0.5);
  float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;

  vec3 col = texture(uSkyTex, vec2(u, v)).rgb;
  // Convert sRGB texture sample to linear space for HDR pipeline
  col = pow(max(col, vec3(0.0)), vec3(2.2));

  // Subtle animated star twinkle & cosmic violet shimmer
  float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
  float starMask = smoothstep(0.28, 0.85, lum);
  vec2 cell = floor(vec2(u * 260.0, v * 130.0));
  float ph = hash21(cell) * TAU;
  float twinkle = 0.88 + 0.24 * sin(uTime * (1.8 + hash21(cell + 7.1) * 2.2) + ph);
  col *= mix(1.0, twinkle, starMask * 0.65);

  // Subtle drifting nebula breath
  float wave = 0.96 + 0.05 * sin(dir.x * 5.0 + dir.y * 3.0 + uTime * 0.25)
                    * cos(dir.z * 4.0 - uTime * 0.18);
  col *= wave;

  // Atmospheric moon halo & soft cold bloom seed around dead moon (kept crisp so craters pop!)
  float mDot = max(dot(dir, normalize(uMoonDir)), 0.0);
  col += vec3(0.24, 0.22, 0.48) * pow(mDot, 18.0) * 0.14;
  col += vec3(0.46, 0.46, 0.78) * pow(mDot, 110.0) * 0.20;

  // Seamless lower-hemisphere deep black-purple abyss horizon blend
  float abyss = smoothstep(0.06, -0.52, dir.y);
  vec3 abyssCol = vec3(0.010, 0.005, 0.022);
  col = mix(col, abyssCol, abyss * 0.88);

  // Restrained deep indigo-violet rift haze near horizon
  float horizonBand = exp(-abs(dir.y + 0.05) * 6.0);
  col += vec3(0.030, 0.012, 0.056) * horizonBand * 0.45;

  fragColor = vec4(col, 1.0);
}`;

const SURFACE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColor;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vUv;
out vec4 vColor;

void main() {
  vWorldPos = aPos;
  vWorldNormal = aNormal;
  vUv = aUv;
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const SURFACE_FS = `#version 300 es
precision highp float;
precision highp int;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vUv;
in vec4 vColor;

out vec4 fragColor;

uniform vec3 uCamPos;
uniform float uTime;
uniform vec3 uMoonDir;
uniform vec3 uFillDir;
uniform vec3 uRiftDir;
uniform float uFogDensity;
uniform float uRimStrength;

// Material uniforms
uniform vec3 uBaseColor;
uniform float uMetallic;
uniform float uRoughness;
uniform vec3 uEmissive;
uniform float uEmissiveStrength;
uniform int uMatType;

uniform sampler2D uAlbedoTex;
uniform sampler2D uNormalTex;
uniform sampler2D uEmissiveTex;
uniform int uHasAlbedoTex;
uniform int uHasNormalTex;
uniform int uHasEmissiveTex;

// Up to 8 local dynamic purple point lights from scene_manifest.json
uniform int uPointCount;
uniform vec3 uPointPos[8];
uniform vec3 uPointColor[8];
uniform float uPointIntensity[8];
uniform float uPointRange[8];

const float PI = 3.14159265359;

// Derivative-based tangent frame (Schuler cotangent frame) — no tangent attr needed
vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv, float strength) {
  vec3 mapN = texture(uNormalTex, uv).xyz * 2.0 - 1.0;
  mapN.xy *= strength;
  vec3 dp1 = dFdx(worldPos);
  vec3 dp2 = dFdy(worldPos);
  vec2 duv1 = dFdx(uv);
  vec2 duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, N);
  vec3 dp1perp = cross(N, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invmax = inversesqrt(max(max(dot(T, T), dot(B, B)), 1e-8));
  return normalize(T * (mapN.x * invmax) + B * (mapN.y * invmax) + N * mapN.z);
}

// GGX microfacet specular term
vec3 evalLight(vec3 N, vec3 V, vec3 L, vec3 lightCol, vec3 albedo, float metallic, float rough) {
  float ndl = max(dot(N, L), 0.0);
  if (ndl <= 0.0) return vec3(0.0);
  vec3 H = normalize(V + L);
  float ndv = max(dot(N, V), 1e-4);
  float ndh = max(dot(N, H), 0.0);
  float hdv = max(dot(H, V), 0.0);

  float a = max(rough * rough, 0.025);
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / max(PI * denom * denom, 1e-5);

  float k = (rough + 1.0);
  k = (k * k) * 0.125;
  float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));

  vec3 F0 = mix(vec3(0.045), albedo, metallic);
  vec3 F = F0 + (1.0 - F0) * pow(max(1.0 - hdv, 0.0), 5.0);

  vec3 spec = (D * G * F) / max(4.0 * ndv * ndl, 1e-4);
  vec3 kd = (1.0 - F) * (1.0 - metallic);
  return (kd * albedo / PI + spec) * lightCol * ndl;
}

void main() {
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);

  vec3 baseLin = uBaseColor;
  vec3 vertCol = max(vColor.rgb, vec3(0.22));

  // Sample albedo texture (stone/iron tiling) — treat textures as linear detail around mean
  // so dark obsidian/basalt materials preserve their authored linear base values without double-darkening.
  vec3 albedo = baseLin * vertCol;
  if (uHasAlbedoTex != 0) {
    vec3 texA = pow(max(texture(uAlbedoTex, vUv).rgb, vec3(0.0)), vec3(2.2));
    vec3 detail = clamp(texA * 6.8, 0.14, 1.95);
    albedo = baseLin * vertCol * mix(vec3(1.0), detail, 0.84);
  }

  // Normal perturbation for dark stone / altar / foreground rock / forged Damascus iron chains
  float rough = clamp(uRoughness, 0.06, 0.98);
  if (uHasNormalTex != 0) {
    float nStr = (uMatType == 5) ? 0.88
      : (uMatType == 6) ? 0.65
      : (uMatType == 4) ? 0.55
      : (uMatType == 11) ? 0.72
      : 0.62;
    N = perturbNormal(N, vWorldPos, vUv, nStr);
  }

  // Hemispherical ambient bounce (deep moody indigo zenith, dark obsidian-plum nadir)
  float hemi = N.y * 0.5 + 0.5;
  vec3 amb = mix(vec3(0.022, 0.010, 0.042), vec3(0.052, 0.048, 0.118), hemi);
  // Crisp dark obsidian shadow pockets while silhouette edges pop via Fresnel rim
  vec3 color = albedo * amb * (1.05 + 0.25 * vertCol.r);

  // 3 Key Directional Lights: Pale Dead Moon Rim + Cold Fill + Magenta Rift
  vec3 moonL = normalize(uMoonDir);
  vec3 fillL = normalize(uFillDir);
  vec3 riftL = normalize(uRiftDir);
  color += evalLight(N, V, moonL, vec3(1.65, 1.68, 2.50), albedo, uMetallic, rough);
  color += evalLight(N, V, fillL, vec3(0.32, 0.36, 0.84), albedo, uMetallic, rough);
  color += evalLight(N, V, riftL, vec3(0.92, 0.26, 1.15), albedo, uMetallic, rough);

  // Sharp Obsidian/Violet Backlit Silhouette Rim Lighting
  float fres = pow(max(1.0 - max(dot(N, V), 0.0), 0.0), 2.8);
  float moonWrap = smoothstep(-0.25, 0.85, dot(reflect(-V, N), moonL) * 0.5 + 0.5);
  float backMoon = smoothstep(-0.35, 0.8, dot(-V, moonL) * 0.5 + 0.5);
  vec3 rimTint = mix(vec3(0.50, 0.22, 0.96), vec3(0.80, 0.82, 1.32), clamp(moonWrap * 0.6 + N.y * 0.35, 0.0, 1.0));
  float rimAmt = fres * (0.46 + 0.62 * max(backMoon, max(N.y, 0.0))) * uRimStrength;
  if (uMatType == 2 || uMatType == 9) rimAmt *= 1.65; // Blade glass & metal gleam sharply
  if (uMatType == 11) rimAmt *= 0.90; // Foreground rock silhouette crispness
  color += rimTint * rimAmt * (0.30 + 0.44 * uMetallic);

  // Up to 8 local dynamic purple Point Lights
  for (int i = 0; i < 8; i++) {
    if (i >= uPointCount) break;
    vec3 toL = uPointPos[i] - vWorldPos;
    float dist = length(toL);
    float range = max(uPointRange[i], 1.0);
    if (dist < range) {
      vec3 L = toL / max(dist, 1e-4);
      float x = dist / range;
      float att = clamp(1.0 - x * x, 0.0, 1.0);
      att = att * att / (1.0 + dist * dist * 0.055);
      float flicker = 0.92 + 0.10 * sin(uTime * 2.4 + float(i) * 1.9);
      color += evalLight(N, V, L, uPointColor[i] * uPointIntensity[i] * att * flicker * 2.6, albedo, uMetallic, rough);
    }
  }

  // Animated Emissives & Special Void Realm Materials (uEmissive is already linear from types.rs)
  vec3 emBase = uEmissive;
  vec3 em = emBase * (uEmissiveStrength * 0.35);

  if (uHasEmissiveTex != 0) {
    vec3 eTex = pow(max(texture(uEmissiveTex, vUv).rgb, vec3(0.0)), vec3(2.2));

    if (uMatType == 1) {
      // BladeRune: smooth fluid energy flow rising continuously from base (-1.2) to tip/pommel (32.8)
      float bladeH = clamp((vWorldPos.y + 1.2) / 34.0, 0.0, 1.0);
      float flowWarp = sin(vWorldPos.x * 2.6 + bladeH * 9.0 - uTime * 2.2) * 0.12
                     + cos(vWorldPos.z * 3.1 - bladeH * 6.5 - uTime * 1.6) * 0.08;
      float stream1 = 0.5 + 0.5 * sin((bladeH + flowWarp) * 18.0 - uTime * 3.4);
      float stream2 = 0.5 + 0.5 * sin((bladeH - flowWarp * 0.7) * 32.0 - uTime * 5.2 + vUv.x * 4.5);
      float crest = pow(stream1 * 0.65 + stream2 * 0.35, 2.2);
      // Focused rising surge pulse traveling smoothly from hilt base toward apex
      float surgeBand = exp(-pow(fract(bladeH * 0.85 - uTime * 0.28) - 0.5, 2.0) * 18.0);
      float fluidEnergy = 0.68 + 0.52 * crest + 0.75 * surgeBand;
      vec3 runeCol = mix(vec3(0.56, 0.18, 0.98), vec3(1.25, 0.88, 1.65), crest * 0.65 + surgeBand * 0.45);
      em = mix(emBase * 0.85, eTex * runeCol, 0.78) * (uEmissiveStrength * 0.58 * fluidEnergy);
      em += vec3(0.68, 0.28, 1.15) * (0.28 + 0.42 * surgeBand) * (0.65 + 0.35 * bladeH);
    } else if (uMatType == 2) {
      // BladeGlass: razor dark obsidian mirror with liquid violet energy coursing upward inside
      float bladeH = clamp((vWorldPos.y + 1.2) / 34.0, 0.0, 1.0);
      float gleam = pow(max(dot(reflect(-V, N), moonL), 0.0), 42.0);
      color += vec3(0.75, 0.78, 1.35) * gleam * 1.4;
      float warp = sin(vWorldPos.x * 3.2 - uTime * 1.9 + bladeH * 10.0) * 0.15;
      float vein1 = pow(0.5 + 0.5 * sin((bladeH + warp) * 20.0 - uTime * 2.9), 3.0);
      float vein2 = pow(0.5 + 0.5 * sin((bladeH - warp * 0.8) * 13.0 - uTime * 2.1 + vWorldPos.x * 1.8), 2.4);
      float liquidPulse = exp(-pow(fract(bladeH * 0.85 - uTime * 0.28) - 0.5, 2.0) * 14.0);
      float edgeGlow = pow(max(1.0 - max(dot(N, V), 0.0), 0.0), 3.2) * (0.28 + 0.45 * bladeH);
      vec3 glassFlow = vec3(0.46, 0.14, 0.92) * (vein1 * 0.42 + vein2 * 0.24)
                     + vec3(0.88, 0.46, 1.45) * (liquidPulse * 0.36 + edgeGlow * 0.32);
      em = eTex * vec3(1.05, 0.58, 1.45) * (0.85 + 0.55 * vein1 + 0.45 * liquidPulse)
         + glassFlow + emBase * 0.14;
    } else if (uMatType == 3) {
      // AltarCrack: fluid radial energy rippling outward from the embedded Void Blade
      float rad = length(vUv - vec2(0.5));
      float warp = sin(vWorldPos.x * 1.9 + vWorldPos.z * 2.3 - uTime * 2.4) * 0.06;
      float ring = 0.5 + 0.5 * sin((rad + warp) * 24.0 - uTime * 3.6);
      float surge = exp(-pow(fract(rad * 1.4 - uTime * 0.34) - 0.5, 2.0) * 16.0);
      vec3 riftCol = mix(vec3(0.62, 0.16, 1.0), vec3(1.30, 0.78, 1.65), ring * 0.55 + surge * 0.55);
      em = max(eTex * riftCol * 1.35, emBase * 0.55) * (uEmissiveStrength * (0.36 + 0.38 * ring + 0.52 * surge));
    } else if (uMatType == 4) {
      // AltarStone: dark carved stone with flowing bleeding fracture lines synced to blade
      float rad = length(vWorldPos.xz - vec2(9.5, 0.4));
      float wave = exp(-pow(fract(rad * 0.14 - uTime * 0.34) - 0.5, 2.0) * 14.0);
      float pulse = 0.76 + 0.28 * sin(uTime * 2.3 - rad * 0.65) + 0.55 * wave;
      em = eTex * mix(vec3(0.85, 0.32, 1.35), vec3(1.25, 0.76, 1.65), wave * 0.65) * (1.05 * pulse) + emBase * 0.08;
    } else if (uMatType == 5) {
      // ChainIron: fluid violet energy traveling outward from Void Blade along every forged chain
      float bladeDist = length(vWorldPos - vec3(9.5, 0.0, 0.0));
      float nearBlade = smoothstep(52.0, 12.0, bladeDist);
      float surge = exp(-pow(fract(bladeDist * 0.045 - uTime * 0.30) - 0.5, 2.0) * 18.0);
      float flow = 0.70 + 0.35 * sin(bladeDist * 0.42 - uTime * 2.8) + 0.72 * surge;
      vec3 cCol = mix(vec3(0.75, 0.30, 1.35), vec3(1.22, 0.78, 1.65), surge * 0.65);
      em = eTex * cCol * (0.28 + 1.35 * nearBlade) * flow;
    } else if (uMatType == 6) {
      // ChainRune: glowing etched violet chain links synced with flowing energy pulse
      float bladeDist = length(vWorldPos - vec3(9.5, 0.0, 0.0));
      float surge = exp(-pow(fract(bladeDist * 0.045 - uTime * 0.30) - 0.5, 2.0) * 16.0);
      float flow = 0.72 + 0.36 * sin(bladeDist * 0.50 - uTime * 3.1) + 0.68 * surge;
      em = mix(emBase, eTex * vec3(1.25, 0.80, 1.65), 0.65) * (uEmissiveStrength * 0.52 * flow);
    } else if (uMatType == 7) {
      // CastleWindow: glowing stained-glass lancet arches with subtle arcane candle flicker
      float flick = 0.88 + 0.16 * sin(uTime * 3.4 + vWorldPos.x * 1.7 + vWorldPos.z * 2.3)
                         + 0.08 * sin(uTime * 7.9 + vWorldPos.y * 2.1);
      em = max(eTex * 1.55, emBase * 0.32) * (uEmissiveStrength * 0.52 * flick);
    } else {
      em = max(eTex, emBase * 0.25) * uEmissiveStrength * 0.5;
    }
  } else if (uMatType == 8) {
    // VoidCrystal (including concentric ring beacons!): rising liquid subsurface energy wave
    float inner = pow(max(1.0 - abs(dot(N, V)), 0.0), 1.45);
    float warp = sin(vWorldPos.x * 0.9 + vWorldPos.z * 0.9 - uTime * 2.0) * 0.4;
    float wave = 0.5 + 0.5 * sin(vWorldPos.y * 0.85 + warp - uTime * 3.1);
    float surge = exp(-pow(fract(vWorldPos.y * 0.09 - uTime * 0.30) - 0.5, 2.0) * 14.0);
    vec3 cryCol = mix(vec3(0.46, 0.18, 0.98), vec3(0.98, 0.68, 1.55), wave * 0.48 + surge * 0.52);
    em = (emBase * (0.55 + 0.78 * inner) + cryCol * (0.35 + 0.65 * inner)) * (0.78 + 0.46 * wave + 0.45 * surge);
  } else if (uMatType == 9) {
    // BladeMetal (crossguard, hilt, pommel crown): subtle rising molten-violet edge pulse matching blade
    float bladeH = clamp((vWorldPos.y + 1.2) / 34.0, 0.0, 1.0);
    float rim = pow(max(1.0 - abs(dot(N, V)), 0.0), 2.8);
    float surge = exp(-pow(fract(bladeH * 0.85 - uTime * 0.28) - 0.5, 2.0) * 16.0);
    em = emBase * 0.18 + vec3(0.72, 0.32, 1.35) * rim * (0.16 + 0.58 * surge);
  } else if (uMatType == 1) {
    em = emBase * (1.2 + 0.4 * sin(vWorldPos.y * 0.5 - uTime * 3.0));
  } else if (uMatType == 3) {
    em = emBase * (1.45 + 0.35 * sin(uTime * 2.8));
  } else if (uMatType == 6) {
    em = emBase * (1.0 + 0.3 * sin(uTime * 2.5 + vWorldPos.x * 0.2));
  } else if (uMatType == 7) {
    em = emBase * (1.25 + 0.18 * sin(uTime * 3.0 + vWorldPos.x));
  }

  color += em;

  // Exponential squared distance + height void purple haze
  float viewDist = length(vWorldPos - uCamPos);
  float heightFactor = exp(-max(vWorldPos.y + 8.0, 0.0) * 0.018);
  float fogAmt = 1.0 - exp(-pow(viewDist * uFogDensity * (0.85 + 0.42 * heightFactor), 2.0));
  // Subtle extra abyss thickening directly below floating archipelago
  float abyssThick = smoothstep(-2.0, -34.0, vWorldPos.y) * 0.34;
  fogAmt = clamp(fogAmt + abyssThick * (1.0 - exp(-viewDist * 0.014)), 0.0, 0.96);

  vec3 viewDir = normalize(vWorldPos - uCamPos);
  float moonAlign = pow(max(dot(viewDir, moonL), 0.0), 3.6);
  vec3 fogColor = mix(vec3(0.022, 0.011, 0.044), vec3(0.062, 0.032, 0.118), moonAlign * 0.68 + clamp(viewDir.y * 0.24 + 0.12, 0.0, 0.32));
  color = mix(color, fogColor, fogAmt);

  fragColor = vec4(color, 1.0);
}`;

const TRANSLUCENT_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aColor;

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vWorldNormal;
out vec2 vUv;
out vec4 vColor;

void main() {
  vWorldPos = aPos;
  vWorldNormal = aNormal;
  vUv = aUv;
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const TRANSLUCENT_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vUv;
in vec4 vColor;

out vec4 fragColor;

uniform vec3 uCamPos;
uniform float uTime;
uniform int uIsBeam; // 0 = EnergyStream, 1 = LightBeam
uniform float uFogDensity;

void main() {
  vec3 N = normalize(vWorldNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  float viewDist = length(vWorldPos - uCamPos);

  if (uIsBeam == 0) {
    // Fluid spiraling upward violet energy ribbon flowing smoothly from base to tip
    float u = clamp(vUv.x, 0.0, 1.0);
    float edgeFade = pow(max(sin(u * 3.14159265), 0.0), 1.25);
    float endFade = smoothstep(0.0, 0.12, vUv.y) * smoothstep(1.0, 0.68, vUv.y);
    float warp = sin(vUv.y * 14.0 - uTime * 2.6 + u * 6.28318) * 0.12;
    float scroll1 = 0.5 + 0.5 * sin((vUv.y + warp) * 20.0 - uTime * 3.8);
    float scroll2 = 0.5 + 0.5 * sin((vUv.y - warp * 0.6) * 36.0 - uTime * 5.8 + u * 7.0);
    float filament = pow(max(0.0, 1.0 - abs(u - (0.5 + warp * 1.4)) * 2.8), 2.2);
    float core = pow(edgeFade, 2.2) * (0.55 + 0.65 * scroll1) + filament * (0.35 + 0.55 * scroll2);
    float surge = exp(-pow(fract(vUv.y * 0.9 - uTime * 0.32) - 0.5, 2.0) * 14.0);
    float alpha = (edgeFade * (0.28 + 0.42 * scroll1 + 0.24 * scroll2) + filament * 0.26 + surge * 0.18)
                * endFade * max(vColor.a, 0.35);
    vec3 col = mix(vec3(0.48, 0.14, 0.98), vec3(1.22, 0.78, 1.60), clamp(core * 0.75 + surge * 0.45, 0.0, 1.0));
    float fog = exp(-pow(viewDist * uFogDensity * 0.7, 2.0));
    fragColor = vec4(col * alpha * 1.42 * fog, alpha);
  } else {
    // Volumetric soft Fresnel-faded descending god-ray cone
    float ndv = abs(dot(N, V));
    float softEdge = pow(max(ndv, 0.0), 2.3);
    float vFade = smoothstep(0.0, 0.28, vUv.y) * smoothstep(1.0, 0.62, vUv.y);
    float shimmer = 0.85 + 0.15 * sin(vUv.y * 12.0 - uTime * 0.45 + vWorldPos.x * 0.08);
    float alpha = softEdge * vFade * shimmer * 0.075;
    vec3 col = vec3(0.42, 0.30, 0.82) * alpha * 1.9;
    float fog = exp(-pow(viewDist * uFogDensity * 0.45, 2.0));
    fragColor = vec4(col * fog, alpha);
  }
}`;

const PARTICLE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aSeedPos;
layout(location = 1) in vec4 aParams; // x=size, y=speed, z=phase, w=isEmber

uniform mat4 uViewProj;
uniform float uTime;
uniform float uPixelRatio;

out float vEmber;
out float vTwinkle;

void main() {
  float speed = aParams.y;
  float ph = aParams.z;
  float isEmber = aParams.w;

  vec3 p = aSeedPos;
  if (isEmber > 0.85) {
    // Embers rise continuously in gentle helical arcs
    float cycle = 36.0;
    float yOff = mod(uTime * speed * 2.4 + ph * cycle, cycle) - cycle * 0.35;
    p.y += yOff;
    p.x += sin(uTime * speed * 1.1 + ph * 12.56) * 2.1;
    p.z += cos(uTime * speed * 0.9 + ph * 9.42) * 2.1;
    vTwinkle = 0.65 + 0.45 * sin(uTime * 4.5 + ph * 31.4);
  } else if (isEmber > 0.4) {
    // Abyss glowing motes: subtle minimal-range orbital shimmer around islands
    p.x += sin(uTime * speed * 0.55 + ph * 12.56) * 1.45;
    p.y += sin(uTime * speed * 0.72 + ph * 9.42) * 0.95 + cos(uTime * speed * 0.25 + ph * 4.0) * 0.5;
    p.z += cos(uTime * speed * 0.48 + ph * 10.2) * 1.45;
    vTwinkle = 0.55 + 0.42 * sin(uTime * 2.6 + ph * 22.0);
  } else {
    // Void ash & dust drift slowly sideways and upward
    p.x += sin(uTime * speed * 0.25 + ph * 6.283) * 3.8;
    p.y += cos(uTime * speed * 0.19 + ph * 4.1) * 2.6 + mod(uTime * 0.28 * speed + ph * 20.0, 20.0) - 10.0;
    p.z += sin(uTime * speed * 0.21 + ph * 5.0) * 3.2;
    vTwinkle = 0.45 + 0.35 * sin(uTime * 1.6 + ph * 18.0);
  }

  vec4 clip = uViewProj * vec4(p, 1.0);
  gl_Position = clip;
  float dist = max(clip.w, 1.0);
  // Crisp minimal-range motes & glowing abyss sparks (never overly large or distracting)
  gl_PointSize = clamp(
    (aParams.x * (isEmber > 0.85 ? 64.0 : isEmber > 0.4 ? 50.0 : 44.0) * uPixelRatio) / dist,
    1.0,
    isEmber > 0.85 ? 4.8 : isEmber > 0.4 ? 3.8 : 2.8
  );
  vEmber = isEmber;
}
`;

const PARTICLE_FS = `#version 300 es
precision highp float;

in float vEmber;
in float vTwinkle;
out vec4 fragColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float falloff = exp(-r2 * (vEmber > 0.85 ? 6.8 : vEmber > 0.4 ? 6.0 : 5.4));
  vec3 dustCol = vec3(0.32, 0.27, 0.54);
  vec3 abyssCol = mix(vec3(0.28, 0.52, 0.98), vec3(0.84, 0.48, 1.28), exp(-r2 * 12.0));
  vec3 emberCol = mix(vec3(0.92, 0.24, 1.0), vec3(1.55, 1.05, 1.85), exp(-r2 * 18.0));
  vec3 col = vEmber > 0.85 ? emberCol : vEmber > 0.4 ? abyssCol : dustCol;
  float strength = vEmber > 0.85 ? 1.28 : vEmber > 0.4 ? 0.92 : 0.14;
  float alpha = falloff * vTwinkle * (vEmber > 0.85 ? 0.95 : vEmber > 0.4 ? 0.82 : 0.35);
  fragColor = vec4(col * falloff * vTwinkle * strength, alpha);
}`;

// Reactive surface dust trails (lifted & scattered when player walks/sprints)
const DUST_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aMeta; // x=lifeNorm(0..1), y=size
uniform mat4 uViewProj;
uniform float uPixelRatio;
out float vLife;
void main() {
  vLife = clamp(aMeta.x, 0.0, 1.0);
  vec4 clip = uViewProj * vec4(aPos, 1.0);
  gl_Position = clip;
  float dist = max(clip.w, 1.0);
  gl_PointSize = clamp((aMeta.y * 58.0 * uPixelRatio) / dist, 1.0, 4.6);
}`;

const DUST_FS = `#version 300 es
precision highp float;
in float vLife;
out vec4 fragColor;
void main() {
  if (vLife <= 0.01) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float falloff = exp(-r2 * 4.2);
  float fade = sin(vLife * 3.14159265);
  vec3 mudDust = vec3(0.42, 0.34, 0.48);
  fragColor = vec4(mudDust * falloff * fade * 0.42, falloff * fade * 0.42);
}`;

const WIRE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uViewProj;
void main() {
  vec4 p = uViewProj * vec4(aPos, 1.0);
  p.z -= 0.0004 * p.w; // Slight bias toward camera to kill z-fighting
  gl_Position = p;
}`;

const WIRE_FS = `#version 300 es
precision highp float;
out vec4 fragColor;
uniform vec3 uWireColor;
void main() {
  fragColor = vec4(uWireColor, 0.55);
}`;

const BRIGHT_PASS_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uSceneTex;
uniform float uThreshold;
uniform float uIsEightBit;

void main() {
  vec3 c = texture(uSceneTex, vUv).rgb;
  if (uIsEightBit > 0.5) c *= 2.6; // Compensate compressed range on 8-bit fallback
  float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float knee = 0.35;
  float soft = clamp(luma - uThreshold + knee, 0.0, 2.0 * knee);
  soft = soft * soft / (4.0 * knee + 1e-4);
  float contrib = max(soft, luma - uThreshold) / max(luma, 1e-4);
  vec3 outC = c * max(contrib, 0.0);
  // Prevent single firefly pixels from blowing out entire screen
  outC = min(outC, vec3(5.5));
  fragColor = vec4(outC * (uIsEightBit > 0.5 ? 0.35 : 1.0), 1.0);
}`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uDir; // (1/w, 0) or (0, 1/h)

void main() {
  // 9-tap separable Gaussian using bilinear offsets (5 texture fetches)
  vec3 res = texture(uTex, vUv).rgb * 0.227027027;
  vec2 o1 = uDir * 1.3846153846;
  vec2 o2 = uDir * 3.2307692308;
  res += texture(uTex, vUv + o1).rgb * 0.3162162162;
  res += texture(uTex, vUv - o1).rgb * 0.3162162162;
  res += texture(uTex, vUv + o2).rgb * 0.0702702703;
  res += texture(uTex, vUv - o2).rgb * 0.0702702703;
  fragColor = vec4(res, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uSceneTex;
uniform sampler2D uBloomHalf;
uniform sampler2D uBloomQuarter;
uniform float uExposure;
uniform float uBloomStrength;
uniform float uBloomEnabled;
uniform float uIsEightBit;

vec3 acesFilm(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  // Restrained radial chromatic aberration near viewport edges for cinema lens sheen
  vec2 centered = vUv - 0.5;
  float r2 = dot(centered, centered);
  vec2 ca = centered * r2 * 0.0022;

  vec3 hdr;
  hdr.r = texture(uSceneTex, vUv + ca).r;
  hdr.g = texture(uSceneTex, vUv).g;
  hdr.b = texture(uSceneTex, vUv - ca).b;

  if (uIsEightBit > 0.5) hdr *= 1.0;

  if (uBloomEnabled > 0.5) {
    vec3 bHalf = texture(uBloomHalf, vUv).rgb;
    vec3 bQtr = texture(uBloomQuarter, vUv).rgb;
    float mult = uIsEightBit > 0.5 ? 2.4 : 1.0;
    hdr += (bHalf * 0.58 + bQtr * 0.78) * mult * uBloomStrength;
  }

  hdr *= uExposure;

  // ACES Filmic Tonemapping
  vec3 mapped = acesFilm(hdr);

  // Subtle dark-fantasy cool-indigo shadow / radiant violet highlight grade
  mapped = mix(mapped, mapped * vec3(0.96, 0.94, 1.05), 0.25);

  // Moody soft vignette
  float vig = 1.0 - smoothstep(0.26, 0.90, r2 * 2.15);
  mapped *= mix(0.62, 1.0, vig);

  // Linear -> sRGB
  vec3 srgb = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));

  // Triangular film dithering kills dark-purple gradient banding
  float n1 = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float n2 = fract(sin(dot(gl_FragCoord.xy + 19.19, vec2(39.3468, 11.135))) * 24634.6345);
  srgb += (n1 - n2) / 255.0;

  fragColor = vec4(clamp(srgb, 0.0, 1.0), 1.0);
}`;

// -------------------- WebGL Helper Utils --------------------
function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`Shader compile error: ${log}\n${src.slice(0, 260)}`);
  }
  return s;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    gl.deleteProgram(p);
    throw new Error(`Program link error: ${log}`);
  }
  return p;
}

function cacheUniforms(gl, prog, names) {
  const map = {};
  for (const n of names) map[n] = gl.getUniformLocation(prog, n);
  return map;
}

function createSolidTexture(gl, rgba) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return t;
}

// -------------------- Main Engine Class --------------------
export class VoidRealmEngine {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: false, // Post-process HDR pipeline
      alpha: false,
      powerPreference: 'high-performance',
      stencil: false,
    });
    if (!gl) {
      throw new Error('WebGL 2 is not available in this browser.');
    }
    this.gl = gl;

    // Detect HDR float renderbuffer support
    this.extFloat = gl.getExtension('EXT_color_buffer_float');
    this.extFloatLinear = gl.getExtension('OES_texture_float_linear');
    this.extHalfFloat = gl.getExtension('EXT_color_buffer_half_float');
    this.extAniso = gl.getExtension('EXT_texture_filter_anisotropic');
    this.maxAniso = this.extAniso ? Math.min(8, gl.getParameter(this.extAniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 1;
    this.isEightBitFallback = false;

    this.textures = {};
    this.fallbackWhite = createSolidTexture(gl, [255, 255, 255, 255]);
    this.fallbackNormal = createSolidTexture(gl, [128, 128, 255, 255]);
    this.fallbackBlack = createSolidTexture(gl, [0, 0, 0, 255]);

    this.meshesOpaque = [];
    this.meshesTranslucent = [];
    this.layerVisible = {};
    for (const l of LAYER_ORDER) this.layerVisible[l] = true;

    this.settings = {
      exposure: 1.08,
      bloomStrength: 0.58,
      bloomEnabled: true,
      fogDensity: 0.0046,
      rimStrength: 1.15,
      animSpeed: 1.0,
      animate: true,
      particles: true,
      wireframe: false,
      fovDeg: 46.0,
    };

    // Scene lighting defaults (overridden by manifest!)
    this.moonDir = V3.norm([-0.08, 0.165, -0.983]);
    this.fillDir = V3.norm([0.56, 0.68, 0.47]);
    this.riftDir = V3.norm([0.42, 0.55, -0.72]);
    this.skyYawOffset = 0.0; // Exact match with textures.rs (-Z center, u=0.5)
    this.skyFlipX = 0;
    this.pointLights = [];

    // Camera state (3X Castle wider hero default)
    this.camPos = [-18.0, 20.0, 152.0];
    this.camTarget = [-22.0, 6.0, -10.0];
    this.camUp = [0, 1, 0];
    this.camTransition = null;
    this.viewProj = new Float32Array(16);
    this.lastWidth = 0;
    this.lastHeight = 0;
    this.pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    this.simTime = 0;
    this.totalTriangles = 0;
    this.totalVertices = 0;

    // Input state
    this.keys = new Set();
    this.pointerState = { dragging: false, button: 0, lastX: 0, lastY: 0, shift: false, touches: new Map(), lastPinchDist: 0 };
    this.onUserInteract = null;

    this._initPrograms();
    this._initPostBuffers(2, 2);
    this._initInputListeners();
  }

  _initPrograms() {
    const gl = this.gl;
    this.emptyVao = gl.createVertexArray();

    this.progSky = createProgram(gl, FULLSCREEN_VS, SKYBOX_FS);
    this.uSky = cacheUniforms(gl, this.progSky, [
      'uSkyTex', 'uCamRight', 'uCamUp', 'uCamForward',
      'uTanHalfFov', 'uAspect', 'uMoonDir', 'uTime', 'uSkyYawOffset', 'uSkyFlipX',
    ]);

    this.progSurf = createProgram(gl, SURFACE_VS, SURFACE_FS);
    this.uSurf = cacheUniforms(gl, this.progSurf, [
      'uViewProj', 'uCamPos', 'uTime', 'uMoonDir', 'uFillDir', 'uRiftDir',
      'uFogDensity', 'uRimStrength',
      'uBaseColor', 'uMetallic', 'uRoughness', 'uEmissive', 'uEmissiveStrength', 'uMatType',
      'uAlbedoTex', 'uNormalTex', 'uEmissiveTex',
      'uHasAlbedoTex', 'uHasNormalTex', 'uHasEmissiveTex',
      'uPointCount', 'uPointPos', 'uPointColor', 'uPointIntensity', 'uPointRange',
    ]);

    this.progTrans = createProgram(gl, TRANSLUCENT_VS, TRANSLUCENT_FS);
    this.uTrans = cacheUniforms(gl, this.progTrans, [
      'uViewProj', 'uCamPos', 'uTime', 'uIsBeam', 'uFogDensity',
    ]);

    this.progPart = createProgram(gl, PARTICLE_VS, PARTICLE_FS);
    this.uPart = cacheUniforms(gl, this.progPart, [
      'uViewProj', 'uTime', 'uPixelRatio',
    ]);

    this.progDust = createProgram(gl, DUST_VS, DUST_FS);
    this.uDust = cacheUniforms(gl, this.progDust, [
      'uViewProj', 'uPixelRatio',
    ]);
    this._initReactiveDust();

    this.progWire = createProgram(gl, WIRE_VS, WIRE_FS);
    this.uWire = cacheUniforms(gl, this.progWire, ['uViewProj', 'uWireColor']);

    this.progBright = createProgram(gl, FULLSCREEN_VS, BRIGHT_PASS_FS);
    this.uBright = cacheUniforms(gl, this.progBright, ['uSceneTex', 'uThreshold', 'uIsEightBit']);

    this.progBlur = createProgram(gl, FULLSCREEN_VS, BLUR_FS);
    this.uBlur = cacheUniforms(gl, this.progBlur, ['uTex', 'uDir']);

    this.progComp = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);
    this.uComp = cacheUniforms(gl, this.progComp, [
      'uSceneTex', 'uBloomHalf', 'uBloomQuarter',
      'uExposure', 'uBloomStrength', 'uBloomEnabled', 'uIsEightBit',
    ]);
  }

  _makeRenderTarget(w, h, useDepth, wantFloat) {
    const gl = this.gl;
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);

    let internalFmt = gl.RGBA8;
    let type = gl.UNSIGNED_BYTE;
    if (wantFloat && this.extFloat && this.extFloatLinear) {
      internalFmt = gl.RGBA16F;
      type = gl.HALF_FLOAT;
    } else if (wantFloat && this.extHalfFloat) {
      internalFmt = gl.RGBA16F;
      type = gl.HALF_FLOAT;
    }

    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

    let depthRb = null;
    if (useDepth) {
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
    }

    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      if (depthRb) gl.deleteRenderbuffer(depthRb);
      return null;
    }
    return { fbo, tex, depthRb, w, h, isFloat: internalFmt !== gl.RGBA8 };
  }

  _disposeRenderTarget(rt) {
    if (!rt) return;
    const gl = this.gl;
    gl.deleteFramebuffer(rt.fbo);
    gl.deleteTexture(rt.tex);
    if (rt.depthRb) gl.deleteRenderbuffer(rt.depthRb);
  }

  _initPostBuffers(w, h) {
    this._disposeRenderTarget(this.rtScene);
    this._disposeRenderTarget(this.rtHalfA);
    this._disposeRenderTarget(this.rtHalfB);
    this._disposeRenderTarget(this.rtQtrA);
    this._disposeRenderTarget(this.rtQtrB);

    const hw = Math.max(1, Math.floor(w / 2));
    const hh = Math.max(1, Math.floor(h / 2));
    const qw = Math.max(1, Math.floor(w / 4));
    const qh = Math.max(1, Math.floor(h / 4));

    let scene = this._makeRenderTarget(w, h, true, true);
    let isFloat = Boolean(scene);
    if (!scene) {
      scene = this._makeRenderTarget(w, h, true, false);
      isFloat = false;
    }
    this.isEightBitFallback = !isFloat;
    this.rtScene = scene;
    this.rtHalfA = this._makeRenderTarget(hw, hh, false, isFloat) || this._makeRenderTarget(hw, hh, false, false);
    this.rtHalfB = this._makeRenderTarget(hw, hh, false, isFloat) || this._makeRenderTarget(hw, hh, false, false);
    this.rtQtrA = this._makeRenderTarget(qw, qh, false, isFloat) || this._makeRenderTarget(qw, qh, false, false);
    this.rtQtrB = this._makeRenderTarget(qw, qh, false, isFloat) || this._makeRenderTarget(qw, qh, false, false);
  }

  resize() {
    // Cap DPR at 1.5 for crisp Retina sharpness while staying silky on laptop/integrated GPUs
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this.pixelRatio = dpr;
    const cssW = this.canvas.clientWidth || window.innerWidth;
    const cssH = this.canvas.clientHeight || window.innerHeight;
    const w = Math.max(2, Math.floor(cssW * dpr));
    const h = Math.max(2, Math.floor(cssH * dpr));
    if (w !== this.lastWidth || h !== this.lastHeight) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.lastWidth = w;
      this.lastHeight = h;
      this._initPostBuffers(w, h);
    }
  }

  async _loadTexture(filename, { wrapS, wrapT }) {
    const gl = this.gl;
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.generateMipmap(gl.TEXTURE_2D);
        if (this.extAniso) {
          gl.texParameterf(gl.TEXTURE_2D, this.extAniso.TEXTURE_MAX_ANISOTROPY_EXT, this.maxAniso);
        }
        resolve(tex);
      };
      img.onerror = () => {
        console.warn(`[VoidRealm] Texture failed to load: ${filename}`);
        resolve(null);
      };
      img.src = `assets/${filename}?v=20270102b`;
    });
  }

  async loadTextures(onProgress) {
    const gl = this.gl;
    const specs = [
      ['void_realm_skybox.png', gl.REPEAT, gl.CLAMP_TO_EDGE],
      ['stone_albedo.png', gl.REPEAT, gl.REPEAT],
      ['stone_normal.png', gl.REPEAT, gl.REPEAT],
      ['blade_rune_emission.png', gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE],
      ['altar_emission.png', gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE],
      ['chain_albedo.png', gl.REPEAT, gl.REPEAT],
      ['chain_normal.png', gl.REPEAT, gl.REPEAT],
      ['chain_emission.png', gl.REPEAT, gl.REPEAT],
      ['castle_window_emission.png', gl.CLAMP_TO_EDGE, gl.CLAMP_TO_EDGE],
    ];
    let done = 0;
    await Promise.all(specs.map(async ([file, ws, wt]) => {
      const tex = await this._loadTexture(file, { wrapS: ws, wrapT: wt });
      if (tex) this.textures[file] = tex;
      done++;
      onProgress?.(`Loaded texture ${done}/${specs.length} (${file})`);
    }));
  }

  configureFromManifest(manifest) {
    if (!manifest) return;
    this.manifest = manifest;

    // Extract directional & top 8 local point lights
    const points = [];
    for (const l of (manifest.lights || [])) {
      const dir = Array.isArray(l.dir) ? l.dir : [l.dir?.x ?? 0, l.dir?.y ?? -1, l.dir?.z ?? 0];
      const pos = Array.isArray(l.pos) ? l.pos : [l.pos?.x ?? 0, l.pos?.y ?? 0, l.pos?.z ?? 0];
      const col = l.color || [0.7, 0.35, 1.0];
      if (l.kind === 'directional') {
        const toLight = V3.norm([-dir[0], -dir[1], -dir[2]]);
        if (l.name === 'MoonRimLight') this.moonDir = toLight;
        else if (l.name === 'ColdKeyFill') this.fillDir = toLight;
        else if (l.name === 'MagentaRiftFill') this.riftDir = toLight;
      } else if (l.kind === 'point') {
        points.push({
          name: l.name,
          pos,
          color: col,
          intensity: l.intensity ?? 2.0,
          range: l.range ?? 30.0,
        });
      }
    }
    // Sort strongest hero point lights first
    points.sort((a, b) => (b.intensity * b.range) - (a.intensity * a.range));
    this.pointLights = points.slice(0, 8);

    // Apply hero camera preset immediately
    const hero = (manifest.cameras || []).find((c) => c.id === 'hero');
    if (hero) {
      const hp = Array.isArray(hero.pos) ? hero.pos : [hero.pos.x, hero.pos.y, hero.pos.z];
      const ht = Array.isArray(hero.target) ? hero.target : [hero.target.x, hero.target.y, hero.target.z];
      this.camPos = [...hp];
      this.camTarget = [...ht];
      this.settings.fovDeg = hero.fov_deg ?? hero.fovDeg ?? 44.0;
    }

    this._buildParticles(manifest.emitters || []);
  }

  _initReactiveDust() {
    const gl = this.gl;
    this.maxDust = 220;
    this.dustCursor = 0;
    this.dustSpawnAcc = 0;
    this.dustRng = mulberry32(90210);
    // CPU pool: px, py, pz, vx, vy, vz, age, maxLife, size
    this.dustPool = [];
    for (let i = 0; i < this.maxDust; i++) {
      this.dustPool.push({ x: 0, y: -9999, z: 0, vx: 0, vy: 0, vz: 0, age: 1, life: 1, size: 0.4 });
    }
    this.dustGpuData = new Float32Array(this.maxDust * 5);
    this.dustVao = gl.createVertexArray();
    gl.bindVertexArray(this.dustVao);
    this.dustVbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dustVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.dustGpuData, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
    gl.bindVertexArray(null);
  }

  _spawnSurfaceDust(origin, moveDir, intensity) {
    const count = Math.min(8, Math.max(1, Math.round(intensity * 3)));
    for (let k = 0; k < count; k++) {
      const p = this.dustPool[this.dustCursor];
      this.dustCursor = (this.dustCursor + 1) % this.maxDust;
      const r = this.dustRng;
      const spread = 2.8 + intensity * 1.4;
      p.x = origin[0] + (r() * 2 - 1) * spread;
      p.y = origin[1] - 2.6 + (r() * 0.8);
      p.z = origin[2] + (r() * 2 - 1) * spread;
      p.vx = (r() * 2 - 1) * (1.8 + intensity * 1.8) - moveDir[0] * (1.5 + intensity);
      p.vy = 1.6 + r() * (2.6 + intensity * 2.2);
      p.vz = (r() * 2 - 1) * (1.8 + intensity * 1.8) - moveDir[2] * (1.5 + intensity);
      p.age = 0;
      p.life = 0.75 + r() * 0.9;
      p.size = 0.34 + r() * (0.42 + intensity * 0.16);
    }
  }

  _updateReactiveDust(dt, moveVec, isSprinting) {
    if (!this.dustPool) return;
    const moveMag = V3.len(moveVec);
    if (moveMag > 0.01 && this.settings.particles) {
      const dir = V3.scale(moveVec, 1 / moveMag);
      const intensity = isSprinting ? 2.2 : 1.0;
      this.dustSpawnAcc += dt * (isSprinting ? 28.0 : 12.0);
      while (this.dustSpawnAcc >= 1.0) {
        this.dustSpawnAcc -= 1.0;
        const feetOrigin = V3.add(this.camPos, V3.scale(dir, 5.5));
        this._spawnSurfaceDust(feetOrigin, dir, intensity);
      }
    }

    const gpu = this.dustGpuData;
    for (let i = 0; i < this.maxDust; i++) {
      const p = this.dustPool[i];
      const o = i * 5;
      if (p.age < p.life) {
        p.age += dt;
        const drag = Math.exp(-dt * 2.2);
        p.vx *= drag;
        p.vz *= drag;
        p.vy = (p.vy - 1.25 * dt) * Math.exp(-dt * 0.8);
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.z += p.vz * dt;
        const lifeNorm = Math.max(0, 1 - p.age / p.life);
        gpu[o] = p.x; gpu[o + 1] = p.y; gpu[o + 2] = p.z;
        gpu[o + 3] = lifeNorm; gpu[o + 4] = p.size;
      } else {
        gpu[o + 3] = 0;
      }
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dustVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, gpu);
  }

  _buildParticles(emitters) {
    const gl = this.gl;
    const rng = mulberry32(manifestSeed(this.manifest));
    const list = [];

    const pushEmitter = (center, extent, count, kindFlag) => {
      for (let i = 0; i < count; i++) {
        const size = kindFlag > 0.85
          ? (0.34 + rng() * 0.34)
          : kindFlag > 0.4
          ? (0.26 + rng() * 0.28)
          : (0.18 + rng() * 0.22);
        list.push(
          center[0] + (rng() * 2 - 1) * extent[0] * 0.5,
          center[1] + (rng() * 2 - 1) * extent[1] * 0.5,
          center[2] + (rng() * 2 - 1) * extent[2] * 0.5,
          size,
          0.45 + rng() * 0.95,
          rng(),
          kindFlag,
        );
      }
    };

    if (emitters.length > 0) {
      for (const e of emitters) {
        const c = Array.isArray(e.center) ? e.center : [e.center.x, e.center.y, e.center.z];
        const b = e.box_extent || e.boxExtent || [20, 20, 20];
        const ext = Array.isArray(b) ? b : [b.x, b.y, b.z];
        const isEmb = Boolean(e.is_ember ?? e.isEmber);
        // Keep ambient ash sparser and sparks focused tightly on altar/blade/castle
        const cap = isEmb ? (ext[0] > 40 ? 90 : 200) : 300;
        const cnt = Math.min(e.count || 100, cap);
        pushEmitter(c, ext, cnt, isEmb ? 1.0 : 0.0);
      }
    } else {
      pushEmitter([0, 8, 18], [110, 56, 110], 280, 0.0);
      pushEmitter([9.5, 10, 0.4], [20, 32, 20], 180, 1.0);
      pushEmitter([-69.0, 12, -18.0], [42, 34, 42], 90, 1.0);
    }

    // Minimal-range charismatic abyss glowing motes around Castle Island, concentric ring,
    // Sword Island, and every interconnected small debris island.
    const islands = this.manifest?.islands || [];
    for (const isl of islands) {
      const c = Array.isArray(isl.center) ? isl.center : [isl.center.x, isl.center.y, isl.center.z];
      const r = Math.max(isl.radius || 8, 4);
      if (isl.kind === 'castle') {
        // Inner castle + outer concentric ring perimeter halo
        pushEmitter([c[0], c[1] + 22, c[2]], [r * 3.1, 24, r * 3.1], 88, 0.65);
      } else if (isl.kind === 'blade') {
        pushEmitter([c[0], c[1] + 18, c[2]], [r * 2.2, 36, r * 2.2], 72, 0.65);
      } else {
        pushEmitter([c[0], c[1] + 3, c[2]], [r * 2.4, 12, r * 2.4], 14, 0.65);
      }
    }

    const data = new Float32Array(list);
    this.particleCount = data.length / 7;
    this.particleVao = gl.createVertexArray();
    gl.bindVertexArray(this.particleVao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  async loadGlb(url, onProgress) {
    onProgress?.(0, 'Connecting to void_realm.glb…');
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url} (HTTP ${resp.status})`);
    let buf;
    const totalBytes = parseInt(resp.headers.get('content-length') || '0', 10);
    if (resp.body && typeof resp.body.getReader === 'function') {
      const reader = resp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        const mb = (received / 1048576).toFixed(2);
        if (totalBytes > 0) {
          const pct = Math.min(98, Math.round((received / totalBytes) * 100));
          onProgress?.(pct, `Downloading void_realm.glb… ${pct}% (${mb} MB)`);
        } else {
          onProgress?.(-1, `Downloading void_realm.glb… ${mb} MB`);
        }
      }
      const merged = new Uint8Array(received);
      let off = 0;
      for (const c of chunks) {
        merged.set(c, off);
        off += c.byteLength;
      }
      buf = merged.buffer;
    } else {
      buf = await resp.arrayBuffer();
    }
    onProgress?.(99, 'Parsing binary glTF 2.0 geometry…');
    const { primitives } = parseGlb(buf);

    // Build lookup map of manifest materials
    const matSpecs = {};
    for (const m of (this.manifest?.materials || [])) {
      matSpecs[m.name] = m;
    }

    const gl = this.gl;
    this.meshesOpaque = [];
    this.meshesTranslucent = [];
    let tris = 0;
    let verts = 0;

    for (const p of primitives) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);

      // POSITION (0)
      const posBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, p.positions, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      // NORMAL (1)
      const normData = p.normals || new Float32Array(p.vertexCount * 3);
      if (!p.normals) {
        for (let i = 0; i < p.vertexCount; i++) normData[i * 3 + 1] = 1;
      }
      const normBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
      gl.bufferData(gl.ARRAY_BUFFER, normData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

      // TEXCOORD_0 (2)
      const uvData = p.uvs || new Float32Array(p.vertexCount * 2);
      const uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, uvData, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

      // COLOR_0 (3) — upload compact UNSIGNED_BYTE normalized VEC4 straight to GPU (4x less VRAM!)
      const colBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      if (p.colors) {
        gl.bufferData(gl.ARRAY_BUFFER, p.colors, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(3);
        const cType = p.colorComponentType === 5121 ? gl.UNSIGNED_BYTE
          : p.colorComponentType === 5123 ? gl.UNSIGNED_SHORT
          : gl.FLOAT;
        gl.vertexAttribPointer(3, p.colorNumComp, cType, cType !== gl.FLOAT ? true : false, 0, 0);
      } else {
        const white = new Uint8Array(p.vertexCount * 4);
        white.fill(255);
        gl.bufferData(gl.ARRAY_BUFFER, white, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(3);
        gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      }

      // Compute compact bounding sphere for per-mesh frustum culling
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      const posArr = p.positions;
      for (let i = 0; i < p.vertexCount; i++) {
        const x = posArr[i * 3], y = posArr[i * 3 + 1], z = posArr[i * 3 + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
      const bCenter = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
      const bRadius = p.vertexCount > 0 ? Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5 + 0.5 : 0;

      // INDICES (UNSIGNED_SHORT 5123 or UNSIGNED_INT 5125)
      let indexBuf = null;
      let indexCount = p.vertexCount;
      let indexType = gl.UNSIGNED_INT;
      if (p.indices) {
        indexBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, p.indices, gl.STATIC_DRAW);
        indexCount = p.indices.length;
        indexType = p.indexComponentType === 5123 ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
      }
      gl.bindVertexArray(null);

      // Also fallback to glTF material extras when manifest doesn't list textures
      const gExt = p.gltfMaterial?.extras || {};
      const ms = matSpecs[p.materialName];
      const gPbr = p.gltfMaterial?.pbrMetallicRoughness || {};
      const baseFactor = gPbr.baseColorFactor || [1, 1, 1, 1];
      const baseColor = ms?.albedo || baseFactor.slice(0, 3);
      const metallic = ms?.metallic ?? gPbr.metallicFactor ?? 0.1;
      const roughness = ms?.roughness ?? gPbr.roughnessFactor ?? 0.7;
      const emissive = ms?.emissive || p.gltfMaterial?.emissiveFactor || [0, 0, 0];
      const emissiveStrength = ms?.emissiveStrength ?? gExt.emissiveStrength ?? ms?.emissive_strength ?? 1.0;
      const doubleSided = Boolean(ms?.doubleSided ?? ms?.double_sided ?? p.gltfMaterial?.doubleSided);
      const transparent = Boolean(
        ms?.transparent ||
        p.gltfMaterial?.alphaMode === 'BLEND' ||
        p.materialName === 'EnergyStream' ||
        p.materialName === 'LightBeam'
      );

      const group = inferLayerGroup(p.name);
      const entry = {
        name: p.name,
        group,
        materialName: p.materialName,
        matType: inferMatType(p.materialName),
        vao,
        indexBuf,
        indexType,
        rawIndices: p.indices, // Kept for lazy wireframe creation
        wireIbo: null,
        wireCount: 0,
        wireType: gl.UNSIGNED_INT,
        indexCount,
        bCenter,
        bRadius,
        baseColor,
        metallic,
        roughness,
        emissive,
        emissiveStrength,
        doubleSided,
        transparent,
        albedoTex: ms?.albedoTex ?? gExt.albedoTex ?? ms?.albedo_tex ?? defaultTexFor(p.materialName, 'albedo'),
        normalTex: ms?.normalTex ?? gExt.normalTex ?? ms?.normal_tex ?? defaultTexFor(p.materialName, 'normal'),
        emissiveTex: ms?.emissiveTex ?? gExt.emissiveTex ?? ms?.emissive_tex ?? defaultTexFor(p.materialName, 'emissive'),
      };

      if (transparent) this.meshesTranslucent.push(entry);
      else this.meshesOpaque.push(entry);

      tris += Math.floor(indexCount / 3);
      verts += p.vertexCount;
    }

    this.totalTriangles = tris;
    this.totalVertices = verts;
    onProgress?.(100, `Uploaded ${primitives.length} meshes (${tris.toLocaleString()} tris)`);
  }

  _ensureWireIbo(mesh) {
    if (mesh.wireIbo || !mesh.rawIndices) return;
    const gl = this.gl;
    const src = mesh.rawIndices;
    const triCount = Math.floor(src.length / 3);
    const useShort = mesh.indexType === gl.UNSIGNED_SHORT;
    const lines = useShort ? new Uint16Array(triCount * 6) : new Uint32Array(triCount * 6);
    for (let i = 0; i < triCount; i++) {
      const a = src[i * 3], b = src[i * 3 + 1], c = src[i * 3 + 2];
      const o = i * 6;
      lines[o] = a; lines[o + 1] = b;
      lines[o + 2] = b; lines[o + 3] = c;
      lines[o + 4] = c; lines[o + 5] = a;
    }
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, lines, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);
    mesh.wireIbo = ibo;
    mesh.wireCount = lines.length;
    mesh.wireType = useShort ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT;
  }

  _extractFrustumPlanes(m) {
    // Gribb-Hartmann planes from column-major viewProj
    const planes = [
      [m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]], // left
      [m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]], // right
      [m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]], // bottom
      [m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]], // top
      [m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]], // near
      [m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]], // far
    ];
    for (let i = 0; i < 6; i++) {
      const p = planes[i];
      const inv = 1 / (Math.hypot(p[0], p[1], p[2]) || 1);
      p[0] *= inv; p[1] *= inv; p[2] *= inv; p[3] *= inv;
    }
    return planes;
  }

  _inFrustum(planes, c, r) {
    if (r <= 0) return true;
    for (let i = 0; i < 6; i++) {
      const p = planes[i];
      if (p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3] < -r) return false;
    }
    return true;
  }

  // -------------------- Camera Controls --------------------
  flyTo(pos, target, fovDeg = null, duration = 1.05) {
    this.camTransition = {
      startPos: [...this.camPos],
      startTarget: [...this.camTarget],
      startFov: this.settings.fovDeg,
      endPos: [...pos],
      endTarget: [...target],
      endFov: fovDeg ?? this.settings.fovDeg,
      elapsed: 0,
      duration,
    };
  }

  focusIsland(island) {
    const c = Array.isArray(island.center) ? island.center : [island.center.x, island.center.y, island.center.z];
    const r = Math.max(island.radius || 8, 5);
    const isBlade = island.kind === 'blade';
    const isCastle = island.kind === 'castle';
    const dist = isBlade ? 56 : isCastle ? Math.max(96, r * 2.9) : Math.max(20, r * 3.1);
    const target = isBlade ? [c[0], c[1] + 22, c[2]] : isCastle ? [c[0], c[1] + 34, c[2]] : [c[0], c[1] + 2, c[2]];
    const dir = V3.norm(V3.sub(this.camPos, target));
    const offset = isBlade ? [18, 22, 48] : isCastle ? [-44, 42, 92] : [dir[0] * dist, Math.max(dir[1] * dist, dist * 0.35), dir[2] * dist];
    this.flyTo(V3.add(target, offset), target, this.settings.fovDeg, 0.95);
  }

  _cancelTransition() {
    this.camTransition = null;
  }

  _orbit(dx, dy) {
    this._cancelTransition();
    const offset = V3.sub(this.camPos, this.camTarget);
    const r = Math.max(2.0, V3.len(offset));
    let theta = Math.atan2(offset[0], offset[2]);
    let phi = Math.acos(Math.max(-0.995, Math.min(0.995, offset[1] / r)));
    theta -= dx * 0.0055;
    phi = Math.max(0.06, Math.min(Math.PI - 0.06, phi - dy * 0.0055));
    this.camPos = [
      this.camTarget[0] + r * Math.sin(phi) * Math.sin(theta),
      this.camTarget[1] + r * Math.cos(phi),
      this.camTarget[2] + r * Math.sin(phi) * Math.cos(theta),
    ];
  }

  _pan(dx, dy) {
    this._cancelTransition();
    const fwd = V3.norm(V3.sub(this.camTarget, this.camPos));
    const right = V3.norm(V3.cross(fwd, this.camUp));
    const up = V3.cross(right, fwd);
    const dist = Math.max(8, V3.len(V3.sub(this.camTarget, this.camPos)));
    const scale = dist * 0.0014;
    const delta = V3.add(V3.scale(right, -dx * scale), V3.scale(up, dy * scale));
    this.camPos = V3.add(this.camPos, delta);
    this.camTarget = V3.add(this.camTarget, delta);
  }

  _zoom(deltaY) {
    this._cancelTransition();
    const offset = V3.sub(this.camPos, this.camTarget);
    const factor = Math.exp(deltaY * 0.0012);
    const newLen = Math.max(6.0, Math.min(540.0, V3.len(offset) * factor));
    this.camPos = V3.add(this.camTarget, V3.scale(V3.norm(offset), newLen));
  }

  _initInputListeners() {
    const c = this.canvas;
    const ps = this.pointerState;

    c.addEventListener('contextmenu', (e) => e.preventDefault());

    c.addEventListener('pointerdown', (e) => {
      c.setPointerCapture(e.pointerId);
      ps.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (ps.touches.size === 1) {
        ps.dragging = true;
        ps.button = e.button;
        ps.shift = e.shiftKey;
        ps.lastX = e.clientX;
        ps.lastY = e.clientY;
      } else if (ps.touches.size === 2) {
        const pts = [...ps.touches.values()];
        ps.lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
      this.onUserInteract?.();
    });

    c.addEventListener('pointermove', (e) => {
      if (ps.touches.has(e.pointerId)) {
        ps.touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
      if (ps.touches.size === 2) {
        const pts = [...ps.touches.values()];
        const d = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (ps.lastPinchDist > 0) this._zoom((ps.lastPinchDist - d) * 3.0);
        ps.lastPinchDist = d;
        return;
      }
      if (!ps.dragging) return;
      const dx = e.clientX - ps.lastX;
      const dy = e.clientY - ps.lastY;
      ps.lastX = e.clientX;
      ps.lastY = e.clientY;
      if (ps.button === 2 || ps.button === 1 || ps.shift || e.shiftKey) this._pan(dx, dy);
      else this._orbit(dx, dy);
    });

    const endPtr = (e) => {
      ps.touches.delete(e.pointerId);
      if (ps.touches.size === 0) ps.dragging = false;
      if (ps.touches.size < 2) ps.lastPinchDist = 0;
    };
    c.addEventListener('pointerup', endPtr);
    c.addEventListener('pointercancel', endPtr);

    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this._zoom(e.deltaY);
      this.onUserInteract?.();
    }, { passive: false });

    window.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      this.keys.add(e.code);
    });
    window.addEventListener('keyup', (e) => {
      this.keys.delete(e.code);
    });
    window.addEventListener('blur', () => this.keys.clear());
  }

  update(dt) {
    const clampedDt = Math.min(dt, 0.05);
    if (this.settings.animate) {
      this.simTime += clampedDt * this.settings.animSpeed;
    }

    // Smooth eased preset transitions
    if (this.camTransition) {
      const tr = this.camTransition;
      tr.elapsed += clampedDt;
      const t = Math.min(1, tr.elapsed / tr.duration);
      const ease = 1 - Math.pow(1 - t, 3);
      this.camPos = V3.lerp(tr.startPos, tr.endPos, ease);
      this.camTarget = V3.lerp(tr.startTarget, tr.endTarget, ease);
      this.settings.fovDeg = tr.startFov + (tr.endFov - tr.startFov) * ease;
      if (t >= 1) this.camTransition = null;
    }

    // WASD + QE free-fly
    let mx = 0, my = 0, mz = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) mz += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) mz -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) mx += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) mx -= 1;
    if (this.keys.has('KeyE')) my += 1;
    if (this.keys.has('KeyQ')) my -= 1;

    let moveVec = [0, 0, 0];
    const isSprinting = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight');
    if (mx !== 0 || my !== 0 || mz !== 0) {
      this._cancelTransition();
      const boost = isSprinting ? 2.6 : 1.0;
      const speed = 34.0 * boost * clampedDt;
      const fwd = V3.norm(V3.sub(this.camTarget, this.camPos));
      const right = V3.norm(V3.cross(fwd, this.camUp));
      moveVec = V3.add(
        V3.add(V3.scale(fwd, mz * speed), V3.scale(right, mx * speed)),
        [0, my * speed, 0]
      );
      this.camPos = V3.add(this.camPos, moveVec);
      this.camTarget = V3.add(this.camTarget, moveVec);
    }
    this._updateReactiveDust(clampedDt, moveVec, isSprinting);
  }

  getCameraBasis() {
    const fwd = V3.norm(V3.sub(this.camTarget, this.camPos));
    const right = V3.norm(V3.cross(fwd, Math.abs(fwd[1]) > 0.99 ? [0, 0, -1] : this.camUp));
    const up = V3.cross(right, fwd);
    return { fwd, right, up };
  }

  projectToScreen(worldPos) {
    const vp = this.viewProj;
    const x = worldPos[0], y = worldPos[1], z = worldPos[2];
    const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
    const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
    const cz = vp[2] * x + vp[6] * y + vp[10] * z + vp[14];
    const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
    if (cw <= 0.1) return { x: 0, y: 0, z: 2, visible: false };
    const nx = cx / cw, ny = cy / cw, nz = cz / cw;
    const cssW = this.canvas.clientWidth || window.innerWidth;
    const cssH = this.canvas.clientHeight || window.innerHeight;
    return {
      x: (nx * 0.5 + 0.5) * cssW,
      y: (-ny * 0.5 + 0.5) * cssH,
      z: nz,
      visible: nz >= -1 && nz <= 1 && nx >= -1.1 && nx <= 1.1 && ny >= -1.1 && ny <= 1.1,
    };
  }

  // -------------------- Render Pipeline --------------------
  renderFrame() {
    this.resize();
    const gl = this.gl;
    const w = this.lastWidth;
    const h = this.lastHeight;
    const aspect = w / h;
    const fovRad = (this.settings.fovDeg * Math.PI) / 180;
    const tanHalfFov = Math.tan(fovRad * 0.5);

    const { fwd, right, up } = this.getCameraBasis();
    const view = mat4LookAt(this.camPos, this.camTarget, up);
    const proj = mat4Perspective(fovRad, aspect, 0.5, 1200.0);
    this.viewProj = mat4Mul(proj, view);
    const frustum = this._extractFrustumPlanes(this.viewProj);

    // 1. Render 3D Scene to offscreen HDR FBO
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtScene.fbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.03, 0.016, 0.055, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1a. Equirectangular Void Realm Skybox
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.useProgram(this.progSky);
    gl.bindVertexArray(this.emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.textures['void_realm_skybox.png'] || this.fallbackBlack);
    gl.uniform1i(this.uSky.uSkyTex, 0);
    gl.uniform3fv(this.uSky.uCamRight, right);
    gl.uniform3fv(this.uSky.uCamUp, up);
    gl.uniform3fv(this.uSky.uCamForward, fwd);
    gl.uniform1f(this.uSky.uTanHalfFov, tanHalfFov);
    gl.uniform1f(this.uSky.uAspect, aspect);
    gl.uniform3fv(this.uSky.uMoonDir, this.moonDir);
    gl.uniform1f(this.uSky.uTime, this.simTime);
    gl.uniform1f(this.uSky.uSkyYawOffset, this.skyYawOffset);
    gl.uniform1i(this.uSky.uSkyFlipX, this.skyFlipX);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 1b. Opaque PBR Dark-Fantasy Meshes
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.useProgram(this.progSurf);
    gl.uniformMatrix4fv(this.uSurf.uViewProj, false, this.viewProj);
    gl.uniform3fv(this.uSurf.uCamPos, this.camPos);
    gl.uniform1f(this.uSurf.uTime, this.simTime);
    gl.uniform3fv(this.uSurf.uMoonDir, this.moonDir);
    gl.uniform3fv(this.uSurf.uFillDir, this.fillDir);
    gl.uniform3fv(this.uSurf.uRiftDir, this.riftDir);
    gl.uniform1f(this.uSurf.uFogDensity, this.settings.fogDensity);
    gl.uniform1f(this.uSurf.uRimStrength, this.settings.rimStrength);
    gl.uniform1i(this.uSurf.uAlbedoTex, 0);
    gl.uniform1i(this.uSurf.uNormalTex, 1);
    gl.uniform1i(this.uSurf.uEmissiveTex, 2);

    // Upload dynamic point light array
    const pc = this.pointLights.length;
    gl.uniform1i(this.uSurf.uPointCount, pc);
    if (pc > 0) {
      const pPos = new Float32Array(24);
      const pCol = new Float32Array(24);
      const pInt = new Float32Array(8);
      const pRng = new Float32Array(8);
      for (let i = 0; i < pc; i++) {
        const pl = this.pointLights[i];
        pPos[i * 3] = pl.pos[0]; pPos[i * 3 + 1] = pl.pos[1]; pPos[i * 3 + 2] = pl.pos[2];
        pCol[i * 3] = pl.color[0]; pCol[i * 3 + 1] = pl.color[1]; pCol[i * 3 + 2] = pl.color[2];
        pInt[i] = pl.intensity;
        pRng[i] = pl.range;
      }
      gl.uniform3fv(this.uSurf.uPointPos, pPos);
      gl.uniform3fv(this.uSurf.uPointColor, pCol);
      gl.uniform1fv(this.uSurf.uPointIntensity, pInt);
      gl.uniform1fv(this.uSurf.uPointRange, pRng);
    }

    for (const m of this.meshesOpaque) {
      if (!this.layerVisible[m.group]) continue;
      if (!this._inFrustum(frustum, m.bCenter, m.bRadius)) continue;
      if (m.doubleSided) gl.disable(gl.CULL_FACE);
      else { gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }

      gl.uniform3fv(this.uSurf.uBaseColor, m.baseColor);
      gl.uniform1f(this.uSurf.uMetallic, m.metallic);
      gl.uniform1f(this.uSurf.uRoughness, m.roughness);
      gl.uniform3fv(this.uSurf.uEmissive, m.emissive);
      gl.uniform1f(this.uSurf.uEmissiveStrength, m.emissiveStrength);
      gl.uniform1i(this.uSurf.uMatType, m.matType);

      const tA = m.albedoTex ? this.textures[m.albedoTex] : null;
      const tN = m.normalTex ? this.textures[m.normalTex] : null;
      const tE = m.emissiveTex ? this.textures[m.emissiveTex] : null;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tA || this.fallbackWhite);
      gl.uniform1i(this.uSurf.uHasAlbedoTex, tA ? 1 : 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, tN || this.fallbackNormal);
      gl.uniform1i(this.uSurf.uHasNormalTex, tN ? 1 : 0);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, tE || this.fallbackBlack);
      gl.uniform1i(this.uSurf.uHasEmissiveTex, tE ? 1 : 0);

      gl.bindVertexArray(m.vao);
      if (m.indexBuf) gl.drawElements(gl.TRIANGLES, m.indexCount, m.indexType, 0);
      else gl.drawArrays(gl.TRIANGLES, 0, m.indexCount);
    }

    // 1c. Optional Wireframe Overlay
    if (this.settings.wireframe) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.disable(gl.CULL_FACE);
      gl.useProgram(this.progWire);
      gl.uniformMatrix4fv(this.uWire.uViewProj, false, this.viewProj);
      for (const m of this.meshesOpaque) {
        if (!this.layerVisible[m.group] || !m.rawIndices) continue;
        if (!this._inFrustum(frustum, m.bCenter, m.bRadius)) continue;
        this._ensureWireIbo(m);
        const wireCol = m.group === 'void_blade' ? [0.95, 0.45, 1.0]
          : m.group === 'chain_network' ? [0.55, 0.72, 1.0]
          : [0.68, 0.46, 0.96];
        gl.uniform3fv(this.uWire.uWireColor, wireCol);
        gl.bindVertexArray(m.vao);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.wireIbo);
        gl.drawElements(gl.LINES, m.wireCount, m.wireType, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, m.indexBuf);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 1d. Translucent Energy Streams & Volumetric God-Ray Light Beams
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE); // Additive light!
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.progTrans);
    gl.uniformMatrix4fv(this.uTrans.uViewProj, false, this.viewProj);
    gl.uniform3fv(this.uTrans.uCamPos, this.camPos);
    gl.uniform1f(this.uTrans.uTime, this.simTime);
    gl.uniform1f(this.uTrans.uFogDensity, this.settings.fogDensity);

    for (const m of this.meshesTranslucent) {
      if (!this.layerVisible[m.group]) continue;
      if (!this._inFrustum(frustum, m.bCenter, m.bRadius)) continue;
      gl.uniform1i(this.uTrans.uIsBeam, m.materialName === 'LightBeam' ? 1 : 0);
      gl.bindVertexArray(m.vao);
      if (m.indexBuf) gl.drawElements(gl.TRIANGLES, m.indexCount, m.indexType, 0);
      else gl.drawArrays(gl.TRIANGLES, 0, m.indexCount);
    }

    // 1e. GPU Floating Dust / Ash, Rising Embers, Abyss Motes & Reactive Surface Dust Trails
    if (this.settings.particles && this.particleCount > 0) {
      gl.useProgram(this.progPart);
      gl.uniformMatrix4fv(this.uPart.uViewProj, false, this.viewProj);
      gl.uniform1f(this.uPart.uTime, this.simTime);
      gl.uniform1f(this.uPart.uPixelRatio, this.pixelRatio);
      gl.bindVertexArray(this.particleVao);
      gl.drawArrays(gl.POINTS, 0, this.particleCount);
    }
    if (this.settings.particles && this.dustVao) {
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.progDust);
      gl.uniformMatrix4fv(this.uDust.uViewProj, false, this.viewProj);
      gl.uniform1f(this.uDust.uPixelRatio, this.pixelRatio);
      gl.bindVertexArray(this.dustVao);
      gl.drawArrays(gl.POINTS, 0, this.maxDust);
      gl.blendFunc(gl.ONE, gl.ONE);
    }

    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(true);

    // 2. Multi-Pass HDR Separable Gaussian Bloom (Half + Quarter Res)
    if (this.settings.bloomEnabled && this.settings.bloomStrength > 0.001) {
      gl.bindVertexArray(this.emptyVao);

      // Bright-pass -> halfA
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.rtHalfA.fbo);
      gl.viewport(0, 0, this.rtHalfA.w, this.rtHalfA.h);
      gl.useProgram(this.progBright);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.rtScene.tex);
      gl.uniform1i(this.uBright.uSceneTex, 0);
      gl.uniform1f(this.uBright.uThreshold, 1.05);
      gl.uniform1f(this.uBright.uIsEightBit, this.isEightBitFallback ? 1.0 : 0.0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Half-res separable blur ping-pong
      gl.useProgram(this.progBlur);
      gl.uniform1i(this.uBlur.uTex, 0);
      this._blurPass(this.rtHalfA, this.rtHalfB, 1, 0);
      this._blurPass(this.rtHalfB, this.rtHalfA, 0, 1);

      // Quarter-res wider soft bloom halo (2 ping-pong iterations)
      this._blurPass(this.rtHalfA, this.rtQtrA, 1, 0);
      this._blurPass(this.rtQtrA, this.rtQtrB, 0, 1);
      this._blurPass(this.rtQtrB, this.rtQtrA, 1, 0);
      this._blurPass(this.rtQtrA, this.rtQtrB, 0, 1);
    }

    // 3. Final ACES Filmic Composite to Screen
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(this.progComp);
    gl.bindVertexArray(this.emptyVao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.rtScene.tex);
    gl.uniform1i(this.uComp.uSceneTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.rtHalfA.tex);
    gl.uniform1i(this.uComp.uBloomHalf, 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.rtQtrB.tex);
    gl.uniform1i(this.uComp.uBloomQuarter, 2);

    gl.uniform1f(this.uComp.uExposure, this.settings.exposure);
    gl.uniform1f(this.uComp.uBloomStrength, this.settings.bloomStrength);
    gl.uniform1f(this.uComp.uBloomEnabled, this.settings.bloomEnabled ? 1.0 : 0.0);
    gl.uniform1f(this.uComp.uIsEightBit, this.isEightBitFallback ? 1.0 : 0.0);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  _blurPass(src, dst, dx, dy) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.viewport(0, 0, dst.w, dst.h);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, src.tex);
    gl.uniform2f(this.uBlur.uDir, dx / src.w, dy / src.h);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  captureScreenshot() {
    this.renderFrame();
    return this.canvas.toDataURL('image/png');
  }
}

function manifestSeed(m) {
  return (m && typeof m.seed === 'number') ? m.seed : 2027;
}

function defaultTexFor(matName, slot) {
  if (slot === 'albedo') {
    if (matName === 'DarkStone' || matName === 'AltarStone' || matName === 'CastleStone' || matName === 'ForegroundRock') return 'stone_albedo.png';
    if (matName === 'ChainIron') return 'chain_albedo.png';
    return null;
  }
  if (slot === 'normal') {
    if (matName === 'DarkStone' || matName === 'AltarStone' || matName === 'CastleStone' || matName === 'ForegroundRock') return 'stone_normal.png';
    if (matName === 'ChainIron' || matName === 'ChainRune') return 'chain_normal.png';
    return null;
  }
  if (slot === 'emissive') {
    if (matName === 'BladeRune' || matName === 'BladeGlass') return 'blade_rune_emission.png';
    if (matName === 'AltarCrack' || matName === 'AltarStone') return 'altar_emission.png';
    if (matName === 'ChainIron' || matName === 'ChainRune') return 'chain_emission.png';
    if (matName === 'CastleWindow') return 'castle_window_emission.png';
    return null;
  }
  return null;
}

export { LAYER_ORDER };
