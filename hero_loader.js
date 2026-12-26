// Pure zero-dependency WebGL2 glTF 2.0 (.glb) Skinned Character Loader + Animator
// Supports JOINTS_0 (u8), WEIGHTS_0 (f32), inverseBindMatrices, embedded PNG PBR textures,
// and baked skeletal animations (Idle_Ready, Walk_Cycle, Sword_Slash_Test).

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
  uniform sampler2D uBaseTex, uEmisTex;
  uniform int uHasBase, uHasEmis;
  uniform vec3 uBaseColor, uEmisColor, uCamPos, uSunDir, uSunColor, uAmbSky, uAmbEq, uAmbGnd, uFogColor;
  uniform float uMetallic, uRoughness;
  uniform int uFogOn;
  uniform float uFogStart, uFogEnd;
  out vec4 fragColor;
  void main() {
    vec3 base = uHasBase == 1 ? texture(uBaseTex, vUv).rgb : uBaseColor;
    vec3 emis = uHasEmis == 1 ? texture(uEmisTex, vUv).rgb * uEmisColor : uEmisColor;
    vec3 n = normalize(vWNrm);
    vec3 v = normalize(uCamPos - vWPos);
    float ndl = max(dot(n, uSunDir), 0.0);
    vec3 h = normalize(uSunDir + v);
    float ndh = max(dot(n, h), 0.0);
    float specPow = mix(10.0, 128.0, 1.0 - uRoughness);
    float spec = pow(ndh, specPow) * mix(0.08, 0.9, uMetallic) * (0.4 + 0.6 * ndl);
    float fres = pow(1.0 - max(dot(n, v), 0.0), 4.0) * mix(0.04, 0.45, uMetallic);
    vec3 amb = uAmbEq * (1.0 - abs(n.y)) + uAmbSky * max(n.y, 0.0) + uAmbGnd * max(-n.y, 0.0);
    vec3 col = base * (1.0 - uMetallic * 0.45) * (amb * 1.15 + uSunColor * ndl)
             + mix(vec3(1.0), base, uMetallic) * uSunColor * spec
             + uAmbSky * fres + emis * 1.4;
    if (uFogOn == 1) {
      float f = clamp((length(vWPos - uCamPos) - uFogStart) / (uFogEnd - uFogStart), 0.0, 1.0);
      col = mix(col, uFogColor, f);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }`;

  function qNorm(q) {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0]/l, q[1]/l, q[2]/l, q[3]/l];
  }
  function qSlerp(a, b, t) {
    let dot = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    let bx = b[0], by = b[1], bz = b[2], bw = b[3];
    if (dot < 0) { dot = -dot; bx = -bx; by = -by; bz = -bz; bw = -bw; }
    if (dot > 0.9995) {
      return qNorm([a[0]+(bx-a[0])*t, a[1]+(by-a[1])*t, a[2]+(bz-a[2])*t, a[3]+(bw-a[3])*t]);
    }
    const th = Math.acos(Math.min(1, dot));
    const s = Math.sin(th);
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
    const o = out;
    for (let c = 0; c < 4; c++) {
      const b0=b[c*4], b1=b[c*4+1], b2=b[c*4+2], b3=b[c*4+3];
      o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
      o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
      o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
      o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
    }
    return o;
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

    // Load embedded PNG textures
    const textures = await Promise.all((json.textures || []).map(async tdef => {
      const imgDef = json.images[tdef.source];
      const bv = json.bufferViews[imgDef.bufferView];
      const bytes = bin.subarray(bv.byteOffset || 0, (bv.byteOffset || 0) + bv.byteLength);
      const blob = new Blob([bytes], { type: imgDef.mimeType || "image/png" });
      const bmp = await createImageBitmap(blob);
      const tx = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tx);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); // glTF UVs already top-left!
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      return tx;
    }));

    // Build shader program
    const prog = gl.createProgram();
    gl.attachShader(prog, compShader(gl, gl.VERTEX_SHADER, SKIN_VS));
    gl.attachShader(prog, compShader(gl, gl.FRAGMENT_SHADER, SKIN_FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));

    const locs = {};
    for (const u of ["uModel","uViewProj","uBaseTex","uEmisTex","uHasBase","uHasEmis","uBaseColor","uEmisColor","uCamPos","uSunDir","uSunColor","uAmbSky","uAmbEq","uAmbGnd","uFogColor","uMetallic","uRoughness","uFogOn","uFogStart","uFogEnd"])
      locs[u] = gl.getUniformLocation(prog, u);
    const jMatLoc = gl.getUniformLocation(prog, "uJointMats[0]");

    // Build primitive VAOs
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
        emisTex: mat.emissiveTexture ? textures[mat.emissiveTexture.index] : null,
        baseColor: pbr.baseColorFactor ? pbr.baseColorFactor.slice(0, 3) : [0.9, 0.9, 0.9],
        emisColor: mat.emissiveFactor || [0, 0, 0],
        metallic: pbr.metallicFactor ?? 0.1,
        roughness: pbr.roughnessFactor ?? 0.5,
      };
    });

    // Build skeleton hierarchy & IBMs
    const skin = json.skins[0];
    const joints = skin.joints; // node indices
    const ibmsFlat = getAccArray(skin.inverseBindMatrices);
    const parentOf = new Array(joints.length).fill(-1);
    const nodeToJoint = {};
    joints.forEach((nIdx, j) => { nodeToJoint[nIdx] = j; });
    joints.forEach((nIdx, j) => {
      const ch = json.nodes[nIdx].children || [];
      ch.forEach(c => { if (nodeToJoint[c] !== undefined) parentOf[nodeToJoint[c]] = j; });
    });

    const restT = joints.map(nIdx => json.nodes[nIdx].translation || [0,0,0]);
    const restR = joints.map(nIdx => json.nodes[nIdx].rotation || [0,0,0,1]);
    const ibms = joints.map((_, j) => ibmsFlat.subarray(j*16, j*16+16));

    // Parse animation clips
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

    // Working matrix pool (zero per-frame allocs!)
    const localM = joints.map(() => new Float32Array(16));
    const worldM = joints.map(() => new Float32Array(16));
    const skinMats = new Float32Array(48 * 16);
    const curT = joints.map(i => restT[joints.indexOf(i)] || [0,0,0]);
    const curR = joints.map(() => [0,0,0,1]);

    function evaluatePose(animName, timeSec) {
      for (let j = 0; j < joints.length; j++) {
        curT[j] = restT[j];
        curR[j] = restR[j];
      }
      const clip = anims[animName];
      if (clip) {
        const t = ((timeSec % clip.duration) + clip.duration) % clip.duration;
        for (const tr of clip.tracks) {
          if (tr.joint === undefined) continue;
          const ts = tr.times;
          let i = 0;
          while (i < ts.length - 2 && t > ts[i + 1]) i++;
          const span = Math.max(ts[i + 1] - ts[i], 1e-5);
          const f = Math.max(0, Math.min(1, (t - ts[i]) / span));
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
      gl.frontFace(gl.CW); // Matches LH projection where dot(cross(e1,e2),n)>0 renders clockwise on screen!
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
      gl.uniform1i(locs.uEmisTex, 1);

      for (const p of prims) {
        if (p.baseTex) { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.baseTex); gl.uniform1i(locs.uHasBase, 1); }
        else { gl.uniform1i(locs.uHasBase, 0); gl.uniform3fv(locs.uBaseColor, p.baseColor); }
        if (p.emisTex) { gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, p.emisTex); gl.uniform1i(locs.uHasEmis, 1); }
        else { gl.uniform1i(locs.uHasEmis, 0); }
        gl.uniform3fv(locs.uEmisColor, p.emisColor);
        gl.uniform1f(locs.uMetallic, p.metallic);
        gl.uniform1f(locs.uRoughness, p.roughness);
        gl.bindVertexArray(p.vao);
        gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
      }
      gl.frontFace(gl.CW); // restore Unity CW convention for terrain/planet draws!
    }

    evaluatePose("Idle_Ready", 0);
    return { evaluatePose, draw, animNames: Object.keys(anims), jointCount: joints.length };
  }

  return { loadGLB };
})();
