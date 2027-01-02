// Pure zero-dependency WebGL2 glTF 2.0 (.glb) Full PBR Skinned Character Loader + Animator
// NOW binds ALL PBR maps: baseColor, normalTexture (screen-space dFdx/dFdy TBN!),
// metallicRoughnessTexture (ORM), emissiveTexture, analytic sky/horizon reflections (visor/gold/blade!),
// warm Kaelos rim light, and ACES filmic tone mapping.

window.KaelosHero = (() => {
  "use strict";

  const SKIN_VS = `#version 300 es
  layout(location=0) in vec3 aPos;
  layout(location=1) in vec3 aNrm;
  layout(location=2) in vec2 aUv;
  layout(location=3) in uvec4 aJnt;
  layout(location=4) in vec4 aWgt;
  uniform mat4 uModel, uViewProj;
  uniform mat4 uJointMats[48];
  out vec3 vWPos; out vec3 vWNrm; out vec2 vUv;
  void main() {
    mat4 skin = aWgt.x * uJointMats[aJnt.x]
              + aWgt.y * uJointMats[aJnt.y]
              + aWgt.z * uJointMats[aJnt.z]
              + aWgt.w * uJointMats[aJnt.w];
    vec4 wp = uModel * (skin * vec4(aPos, 1.0));
    vWPos = wp.xyz;
    vWNrm = normalize(mat3(uModel) * (mat3(skin) * aNrm));
    vUv = aUv;
    gl_Position = uViewProj * wp;
  }`;

  const SKIN_FS = `#version 300 es
  precision highp float;
  in vec3 vWPos; in vec3 vWNrm; in vec2 vUv;
  uniform sampler2D uBaseTex, uNormalTex, uOrmTex, uEmisTex;
  uniform int uHasBase, uHasNormal, uHasOrm, uHasEmis;
  uniform float uNormalScale;
  uniform vec3 uBaseColor, uEmisColor, uCamPos, uSunDir, uSunColor, uAmbSky, uAmbEq, uAmbGnd, uFogColor;
  uniform float uMetallic, uRoughness;
  uniform int uFogOn;
  uniform float uFogStart, uFogEnd;
  out vec4 fragColor;

  // Screen-space derivative TBN normal perturbation (zero extra vertex buffer needed!)
  vec3 perturbNormal(vec3 N, vec3 wp, vec2 uv, float scale) {
    vec3 mapN = texture(uNormalTex, uv).xyz * 2.0 - 1.0;
    mapN.xy *= scale;
    vec3 dp1 = dFdx(wp);
    vec3 dp2 = dFdy(wp);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float invmax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-8);
    return normalize(T * (mapN.x * invmax) + B * (mapN.y * invmax) + N * mapN.z);
  }

  // Analytic Kaelos dusk environment reflection for glossy visor, gold clamps, & titanium blade!
  vec3 sampleEnv(vec3 R, float rough) {
    float up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 sky = mix(vec3(0.78, 0.50, 0.34), vec3(0.14, 0.16, 0.34), smoothstep(0.45, 0.95, up));
    vec3 gnd = vec3(0.32, 0.21, 0.16);
    vec3 env = mix(gnd, sky, smoothstep(0.38, 0.56, up));
    float sunSpec = pow(max(dot(R, uSunDir), 0.0), mix(96.0, 8.0, rough));
    env += vec3(1.0, 0.86, 0.66) * sunSpec * 1.85;
    // Soft overhead studio-blue fill glint (reads beautifully on smoked visor!)
    float fillSpec = pow(max(dot(R, normalize(vec3(0.45, 0.72, 0.52))), 0.0), mix(28.0, 6.0, rough));
    env += vec3(0.38, 0.68, 0.96) * fillSpec * 0.72;
    return env;
  }

  vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  }

  void main() {
    vec3 base = uHasBase == 1 ? texture(uBaseTex, vUv).rgb : uBaseColor;
    float ao = 1.0;
    float rough = uRoughness;
    float metal = uMetallic;
    if (uHasOrm == 1) {
      vec3 orm = texture(uOrmTex, vUv).rgb;
      ao = orm.r;
      rough = clamp(orm.g * uRoughness, 0.06, 0.98);
      metal = clamp(orm.b * uMetallic, 0.0, 1.0);
    }
    vec3 emis = uHasEmis == 1 ? texture(uEmisTex, vUv).rgb * uEmisColor : uEmisColor;

    vec3 N = normalize(vWNrm);
    if (uHasNormal == 1) N = perturbNormal(N, vWPos, vUv, uNormalScale);
    vec3 V = normalize(uCamPos - vWPos);
    vec3 R = reflect(-V, N);

    float ndl = max(dot(N, uSunDir), 0.0);
    float ndv = max(dot(N, V), 0.0);
    vec3 H = normalize(uSunDir + V);
    float ndh = max(dot(N, H), 0.0);

    // Schlick Fresnel + metallic conductor tint
    vec3 f0 = mix(vec3(0.04), base, metal);
    vec3 fres = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - ndv, 5.0);

    // Direct sun diffuse + GGX-like specular lobe
    float specPow = mix(196.0, 12.0, rough);
    float spec = pow(ndh, specPow) * mix(1.4, 0.15, rough) * ndl;
    vec3 diff = base * (1.0 - metal) * (1.0 - fres);

    // Trilight ambient + baked AO + crisp golden dusk rim light
    vec3 amb = (uAmbEq * (1.0 - abs(N.y)) + uAmbSky * max(N.y, 0.0) + uAmbGnd * max(-N.y, 0.0)) * ao;
    float rim = pow(1.0 - ndv, 3.0) * (0.25 + 0.75 * max(dot(-N, uSunDir) * 0.5 + 0.5, 0.0));
    vec3 envRefl = sampleEnv(R, rough) * fres * (1.0 - rough * 0.68);

    vec3 col = diff * (amb * 1.18 + uSunColor * ndl * 0.96)
             + fres * uSunColor * spec
             + envRefl
             + vec3(0.96, 0.76, 0.52) * rim * 0.22 * (1.0 - rough * 0.5)
             + emis * 1.55;

    col = aces(col);
    if (uFogOn == 1) {
      float f = clamp((length(vWPos - uCamPos) - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
      col = mix(col, uFogColor, f);
    }
    fragColor = vec4(col, 1.0);
  }`;

  function qNorm(q) { const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1; return [q[0]/l, q[1]/l, q[2]/l, q[3]/l]; }
  function qSlerp(a, b, t) {
    let dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    let bx = b[0], by = b[1], bz = b[2], bw = b[3];
    if (dot < 0) { dot = -dot; bx = -bx; by = -by; bz = -bz; bw = -bw; }
    if (dot > 0.9995) return qNorm([a[0]+(bx-a[0])*t, a[1]+(by-a[1])*t, a[2]+(bz-a[2])*t, a[3]+(bw-a[3])*t]);
    const th = Math.acos(Math.min(1, dot)), s = Math.sin(th);
    const wa = Math.sin((1-t)*th)/s, wb = Math.sin(t*th)/s;
    return [a[0]*wa + bx*wb, a[1]*wa + by*wb, a[2]*wa + bz*wb, a[3]*wa + bw*wb];
  }
  function mat4FromTQS(t, q, out) {
    const [x,y,z,w] = q;
    const xx=x*x, yy=y*y, zz=z*z, xy=x*y, xz=x*z, yz=y*z, wx=w*x, wy=w*y, wz=w*z;
    out[0]=1-2*(yy+zz); out[1]=2*(xy+wz); out[2]=2*(xz-wy); out[3]=0;
    out[4]=2*(xy-wz); out[5]=1-2*(xx+zz); out[6]=2*(yz+wx); out[7]=0;
    out[8]=2*(xz+wy); out[9]=2*(yz-wx); out[10]=1-2*(xx+yy); out[11]=0;
    out[12]=t[0]; out[13]=t[1]; out[14]=t[2]; out[15]=1;
    return out;
  }
  function mat4Mul(a, b, out) {
    for (let c = 0; c < 4; c++) {
      const b0=b[c*4], b1=b[c*4+1], b2=b[c*4+2], b3=b[c*4+3];
      out[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      out[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      out[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      out[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return out;
  }
  function compShader(gl, type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  async function loadGLB(gl, url) {
    const buf = await fetch(url).then(r => { if (!r.ok) throw new Error(`HTTP ${r.status} ${url}`); return r.arrayBuffer(); });
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== 0x46546C67) throw new Error("Not a valid GLB");
    const jsonLen = dv.getUint32(12, true);
    const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
    const binOff = 20 + jsonLen + 8;
    const bin = new Uint8Array(buf, binOff, dv.getUint32(20 + jsonLen, true));

    function getAccArray(accIdx) {
      const acc = json.accessors[accIdx];
      const bv = json.bufferViews[acc.bufferView];
      const start = binOff + (bv.byteOffset || 0) + (acc.byteOffset || 0);
      const nComp = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[acc.type];
      const len = acc.count * nComp;
      if (acc.componentType === 5126) return new Float32Array(buf.slice(start, start + len * 4));
      if (acc.componentType === 5125) return new Uint32Array(buf.slice(start, start + len * 4));
      if (acc.componentType === 5121) return new Uint8Array(buf.slice(start, start + len));
      throw new Error("Unsupported componentType " + acc.componentType);
    }

    const textures = await Promise.all((json.textures || []).map(async tdef => {
      const imgDef = json.images[tdef.source];
      const bv = json.bufferViews[imgDef.bufferView];
      const bytes = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
      const bmp = await createImageBitmap(new Blob([bytes], { type: imgDef.mimeType || "image/png" }));
      const tx = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tx);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      return tx;
    }));

    const prog = gl.createProgram();
    gl.attachShader(prog, compShader(gl, gl.VERTEX_SHADER, SKIN_VS));
    gl.attachShader(prog, compShader(gl, gl.FRAGMENT_SHADER, SKIN_FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));

    const locs = {};
    for (const u of ["uModel","uViewProj","uBaseTex","uNormalTex","uOrmTex","uEmisTex","uHasBase","uHasNormal","uHasOrm","uHasEmis","uNormalScale","uBaseColor","uEmisColor","uCamPos","uSunDir","uSunColor","uAmbSky","uAmbEq","uAmbGnd","uFogColor","uMetallic","uRoughness","uFogOn","uFogStart","uFogEnd"])
      locs[u] = gl.getUniformLocation(prog, u);
    const jMatLoc = gl.getUniformLocation(prog, "uJointMats[0]");

    const prims = json.meshes[0].primitives.map(p => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const bindAttr = (loc, arr, size, isInt) => {
        const vb = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vb);
        gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(loc);
        if (isInt) gl.vertexAttribIPointer(loc, size, gl.UNSIGNED_BYTE, 0, 0);
        else gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
      };
      bindAttr(0, getAccArray(p.attributes.POSITION), 3, false);
      bindAttr(1, getAccArray(p.attributes.NORMAL), 3, false);
      bindAttr(2, getAccArray(p.attributes.TEXCOORD_0), 2, false);
      bindAttr(3, getAccArray(p.attributes.JOINTS_0), 4, true);
      bindAttr(4, getAccArray(p.attributes.WEIGHTS_0), 4, false);
      const idx = getAccArray(p.indices);
      const ib = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      const mat = json.materials[p.material] || {};
      const pbr = mat.pbrMetallicRoughness || {};
      return {
        vao,
        count: idx.length,
        baseTex: pbr.baseColorTexture ? textures[pbr.baseColorTexture.index] : null,
        normalTex: mat.normalTexture ? textures[mat.normalTexture.index] : null,
        normalScale: mat.normalTexture ? (mat.normalTexture.scale ?? 1.0) : 1.0,
        ormTex: pbr.metallicRoughnessTexture ? textures[pbr.metallicRoughnessTexture.index] : null,
        emisTex: mat.emissiveTexture ? textures[mat.emissiveTexture.index] : null,
        baseColor: pbr.baseColorFactor ? pbr.baseColorFactor.slice(0, 3) : [0.9, 0.9, 0.9],
        emisColor: mat.emissiveFactor || [0, 0, 0],
        metallic: pbr.metallicFactor ?? 0.1,
        roughness: pbr.roughnessFactor ?? 0.5,
      };
    });

    const skin = json.skins[0];
    const joints = skin.joints;
    const ibmsFlat = getAccArray(skin.inverseBindMatrices);
    const parentOf = new Array(joints.length).fill(-1);
    const nodeToJoint = {};
    joints.forEach((nIdx, j) => { nodeToJoint[nIdx] = j; });
    joints.forEach((nIdx, j) => {
      (json.nodes[nIdx].children || []).forEach(c => { if (nodeToJoint[c] !== undefined) parentOf[nodeToJoint[c]] = j; });
    });

    const restT = joints.map(nIdx => json.nodes[nIdx].translation || [0,0,0]);
    const restR = joints.map(nIdx => json.nodes[nIdx].rotation || [0,0,0,1]);
    const ibms = joints.map((_, j) => ibmsFlat.subarray(j*16, j*16+16));

    const anims = {};
    for (const a of (json.animations || [])) {
      let dur = 0;
      const tracks = a.channels.map(ch => {
        const s = a.samplers[ch.sampler];
        const times = getAccArray(s.input);
        const vals = getAccArray(s.output);
        if (times[times.length - 1] > dur) dur = times[times.length - 1];
        return { joint: nodeToJoint[ch.target.node], path: ch.target.path, times, vals };
      });
      anims[a.name] = { name: a.name, duration: dur || 1, tracks };
    }

    const localM = joints.map(() => new Float32Array(16));
    const worldM = joints.map(() => new Float32Array(16));
    const skinMats = new Float32Array(48 * 16);
    const curT = joints.map(() => [0,0,0]);
    const curR = joints.map(() => [0,0,0,1]);

    function evaluatePose(animName, timeSec) {
      for (let j = 0; j < joints.length; j++) { curT[j] = restT[j]; curR[j] = restR[j]; }
      const clip = anims[animName];
      if (clip) {
        const t = ((timeSec % clip.duration) + clip.duration) % clip.duration;
        for (const tr of clip.tracks) {
          if (tr.joint === undefined) continue;
          const ts = tr.times;
          let i = 0;
          while (i < ts.length - 2 && t > ts[i + 1]) i++;
          const f = Math.max(0, Math.min(1, (t - ts[i]) / Math.max(ts[i + 1] - ts[i], 1e-5)));
          if (tr.path === "translation") {
            const a = i*3, b = (i+1)*3;
            curT[tr.joint] = [
              tr.vals[a] + (tr.vals[b]-tr.vals[a])*f,
              tr.vals[a+1] + (tr.vals[b+1]-tr.vals[a+1])*f,
              tr.vals[a+2] + (tr.vals[b+2]-tr.vals[a+2])*f,
            ];
          } else if (tr.path === "rotation") {
            const a = i*4, b = (i+1)*4;
            curR[tr.joint] = qSlerp(
              [tr.vals[a], tr.vals[a+1], tr.vals[a+2], tr.vals[a+3]],
              [tr.vals[b], tr.vals[b+1], tr.vals[b+2], tr.vals[b+3]],
              f
            );
          }
        }
      }
      for (let j = 0; j < joints.length; j++) {
        mat4FromTQS(curT[j], curR[j], localM[j]);
        if (parentOf[j] >= 0) mat4Mul(worldM[parentOf[j]], localM[j], worldM[j]);
        else worldM[j].set(localM[j]);
        mat4Mul(worldM[j], ibms[j], skinMats.subarray(j*16, j*16+16));
      }
    }

    function draw(modelMat, viewProj, env) {
      gl.useProgram(prog);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.frontFace(gl.CW);
      gl.uniformMatrix4fv(locs.uModel, false, modelMat);
      gl.uniformMatrix4fv(locs.uViewProj, false, viewProj);
      gl.uniformMatrix4fv(jMatLoc, false, skinMats);
      gl.uniform3fv(locs.uCamPos, env.camPos);
      gl.uniform3fv(locs.uSunDir, env.sunDir);
      gl.uniform3fv(locs.uSunColor, env.sunColor);
      gl.uniform3fv(locs.uAmbSky, env.ambSky);
      gl.uniform3fv(locs.uAmbEq, env.ambEq);
      gl.uniform3fv(locs.uAmbGnd, env.ambGnd);
      gl.uniform3fv(locs.uFogColor, env.fogColor);
      gl.uniform1i(locs.uFogOn, env.fogOn ? 1 : 0);
      gl.uniform1f(locs.uFogStart, env.fogStart);
      gl.uniform1f(locs.uFogEnd, env.fogEnd);
      gl.uniform1i(locs.uBaseTex, 0);
      gl.uniform1i(locs.uNormalTex, 1);
      gl.uniform1i(locs.uOrmTex, 2);
      gl.uniform1i(locs.uEmisTex, 3);

      for (const p of prims) {
        if (p.baseTex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.baseTex); gl.uniform1i(locs.uHasBase, 1); }
        else { gl.uniform1i(locs.uHasBase, 0); gl.uniform3fv(locs.uBaseColor, p.baseColor); }
        if (p.normalTex) { gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.normalTex); gl.uniform1i(locs.uHasNormal, 1); gl.uniform1f(locs.uNormalScale, p.normalScale); }
        else { gl.uniform1i(locs.uHasNormal, 0); }
        if (p.ormTex) { gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, p.ormTex); gl.uniform1i(locs.uHasOrm, 1); }
        else { gl.uniform1i(locs.uHasOrm, 0); }
        if (p.emisTex) { gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, p.emisTex); gl.uniform1i(locs.uHasEmis, 1); }
        else { gl.uniform1i(locs.uHasEmis, 0); }
        gl.uniform3fv(locs.uEmisColor, p.emisColor);
        gl.uniform1f(locs.uMetallic, p.metallic);
        gl.uniform1f(locs.uRoughness, p.roughness);
        gl.bindVertexArray(p.vao);
        gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
      }
    }

    evaluatePose("Idle_Ready", 0);
    return { evaluatePose, draw, animNames: Object.keys(anims), jointCount: joints.length };
  }

  return { loadGLB };
})();
