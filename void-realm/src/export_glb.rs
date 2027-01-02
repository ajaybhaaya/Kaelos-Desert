//! Zero-dependency binary glTF 2.0 (`.glb`) exporter.
//! Exports all 17 PBR materials (referencing external PNGs cleanly via extras)
//! and every non-empty `MeshData` as a named mesh + node with POSITION (min/max),
//! NORMAL, TEXCOORD_0, normalized UNSIGNED_BYTE VEC4 COLOR_0, and compact
//! UNSIGNED_SHORT (or UNSIGNED_INT when > 65535 verts) triangle indices.

use crate::mesh::SceneMeshes;
use crate::types::MaterialId;
use std::fs;
use std::io::Write;
use std::path::Path;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_UNSIGNED_BYTE: u32 = 5121;
const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;
const PRIMITIVE_TRIANGLES: u32 = 4;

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

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn fmt_f32(v: f32) -> String {
    let c = clean_f32(v);
    if c.abs() < 1e-7 {
        return "0.0".to_string();
    }
    let s = format!("{c:.6}");
    let s = s.trim_end_matches('0');
    if let Some(stripped) = s.strip_suffix('.') {
        format!("{stripped}.0")
    } else {
        s.to_string()
    }
}

fn fmt_opt_str(s: Option<&str>) -> String {
    match s {
        Some(v) => format!("\"{}\"", json_escape(v)),
        None => "null".to_string(),
    }
}

fn pad_to_4(buf: &mut Vec<u8>, byte: u8) {
    let rem = buf.len() % 4;
    if rem != 0 {
        buf.resize(buf.len() + (4 - rem), byte);
    }
}

fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&clean_f32(v).to_le_bytes());
}

fn push_vec3_bin(buf: &mut Vec<u8>, x: f32, y: f32, z: f32) {
    push_f32(buf, x);
    push_f32(buf, y);
    push_f32(buf, z);
}

fn push_vec2_bin(buf: &mut Vec<u8>, x: f32, y: f32) {
    push_f32(buf, x);
    push_f32(buf, y);
}

fn push_vec4_u8_bin(buf: &mut Vec<u8>, c: [f32; 4]) {
    for ch in c {
        let q = (clean_f32(ch).clamp(0.0, 1.0) * 255.0).round() as u8;
        buf.push(q);
    }
}

struct BufferViewDesc {
    byte_offset: usize,
    byte_length: usize,
    target: u32,
}

struct AccessorDesc {
    buffer_view: usize,
    component_type: u32,
    normalized: bool,
    count: usize,
    acc_type: &'static str,
    min_max: Option<([f32; 3], [f32; 3])>,
}

struct NodeMeshDesc {
    name: String,
    group: String,
    material_idx: usize,
    material_name: &'static str,
    pos_acc: usize,
    norm_acc: usize,
    uv_acc: usize,
    col_acc: usize,
    idx_acc: usize,
}

/// Write all scene meshes and materials to a binary glTF 2.0 (`.glb`) file.
pub fn write_glb(path: &Path, meshes: &SceneMeshes) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }

    let mut bin: Vec<u8> = Vec::with_capacity(
        meshes
            .meshes
            .iter()
            .map(|m| {
                let idx_bytes = if m.vertices.len() <= 65535 { 2 } else { 4 };
                m.vertices.len() * 36 + m.indices.len() * idx_bytes
            })
            .sum(),
    );
    let mut buffer_views: Vec<BufferViewDesc> = Vec::new();
    let mut accessors: Vec<AccessorDesc> = Vec::new();
    let mut entries: Vec<NodeMeshDesc> = Vec::new();

    for m in &meshes.meshes {
        let tri_index_count = (m.indices.len() / 3) * 3;
        if m.vertices.is_empty() || tri_index_count == 0 {
            continue;
        }
        let vert_count = m.vertices.len();

        // 1. POSITION (VEC3 f32) with exact min/max
        pad_to_4(&mut bin, 0);
        let pos_offset = bin.len();
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        for v in &m.vertices {
            let x = clean_f32(v.pos.x);
            let y = clean_f32(v.pos.y);
            let z = clean_f32(v.pos.z);
            pmin[0] = pmin[0].min(x);
            pmin[1] = pmin[1].min(y);
            pmin[2] = pmin[2].min(z);
            pmax[0] = pmax[0].max(x);
            pmax[1] = pmax[1].max(y);
            pmax[2] = pmax[2].max(z);
            push_vec3_bin(&mut bin, x, y, z);
        }
        let pos_bv = buffer_views.len();
        buffer_views.push(BufferViewDesc {
            byte_offset: pos_offset,
            byte_length: bin.len() - pos_offset,
            target: TARGET_ARRAY_BUFFER,
        });
        let pos_acc = accessors.len();
        accessors.push(AccessorDesc {
            buffer_view: pos_bv,
            component_type: COMPONENT_FLOAT,
            normalized: false,
            count: vert_count,
            acc_type: "VEC3",
            min_max: Some((pmin, pmax)),
        });

        // 2. NORMAL (VEC3 f32)
        pad_to_4(&mut bin, 0);
        let norm_offset = bin.len();
        for v in &m.vertices {
            let nx = v.normal.x;
            let ny = v.normal.y;
            let nz = v.normal.z;
            let len_sq = nx * nx + ny * ny + nz * nz;
            if len_sq.is_finite() && len_sq > 1e-12 {
                let inv = len_sq.sqrt().recip();
                push_vec3_bin(&mut bin, nx * inv, ny * inv, nz * inv);
            } else {
                push_vec3_bin(&mut bin, 0.0, 1.0, 0.0);
            }
        }
        let norm_bv = buffer_views.len();
        buffer_views.push(BufferViewDesc {
            byte_offset: norm_offset,
            byte_length: bin.len() - norm_offset,
            target: TARGET_ARRAY_BUFFER,
        });
        let norm_acc = accessors.len();
        accessors.push(AccessorDesc {
            buffer_view: norm_bv,
            component_type: COMPONENT_FLOAT,
            normalized: false,
            count: vert_count,
            acc_type: "VEC3",
            min_max: None,
        });

        // 3. TEXCOORD_0 (VEC2 f32) — top-left UV origin matches PNG directly in glTF
        pad_to_4(&mut bin, 0);
        let uv_offset = bin.len();
        for v in &m.vertices {
            push_vec2_bin(&mut bin, v.uv.x, v.uv.y);
        }
        let uv_bv = buffer_views.len();
        buffer_views.push(BufferViewDesc {
            byte_offset: uv_offset,
            byte_length: bin.len() - uv_offset,
            target: TARGET_ARRAY_BUFFER,
        });
        let uv_acc = accessors.len();
        accessors.push(AccessorDesc {
            buffer_view: uv_bv,
            component_type: COMPONENT_FLOAT,
            normalized: false,
            count: vert_count,
            acc_type: "VEC2",
            min_max: None,
        });

        // 4. COLOR_0 (VEC4 normalized UNSIGNED_BYTE — 4 bytes/vert vs 16 bytes/vert)
        pad_to_4(&mut bin, 0);
        let col_offset = bin.len();
        for v in &m.vertices {
            push_vec4_u8_bin(&mut bin, v.color);
        }
        let col_bv = buffer_views.len();
        buffer_views.push(BufferViewDesc {
            byte_offset: col_offset,
            byte_length: bin.len() - col_offset,
            target: TARGET_ARRAY_BUFFER,
        });
        let col_acc = accessors.len();
        accessors.push(AccessorDesc {
            buffer_view: col_bv,
            component_type: COMPONENT_UNSIGNED_BYTE,
            normalized: true,
            count: vert_count,
            acc_type: "VEC4",
            min_max: None,
        });

        // 5. indices (SCALAR UNSIGNED_SHORT when <= 65535 verts, else UNSIGNED_INT)
        pad_to_4(&mut bin, 0);
        let idx_offset = bin.len();
        let idx_component_type = if vert_count <= 65535 {
            for &idx in &m.indices[..tri_index_count] {
                let safe_idx = if (idx as usize) < vert_count { idx as u16 } else { 0u16 };
                bin.extend_from_slice(&safe_idx.to_le_bytes());
            }
            COMPONENT_UNSIGNED_SHORT
        } else {
            for &idx in &m.indices[..tri_index_count] {
                let safe_idx = if (idx as usize) < vert_count { idx } else { 0u32 };
                bin.extend_from_slice(&safe_idx.to_le_bytes());
            }
            COMPONENT_UNSIGNED_INT
        };
        let idx_bv = buffer_views.len();
        buffer_views.push(BufferViewDesc {
            byte_offset: idx_offset,
            byte_length: bin.len() - idx_offset,
            target: TARGET_ELEMENT_ARRAY_BUFFER,
        });
        let idx_acc = accessors.len();
        accessors.push(AccessorDesc {
            buffer_view: idx_bv,
            component_type: idx_component_type,
            normalized: false,
            count: tri_index_count,
            acc_type: "SCALAR",
            min_max: None,
        });

        let node_name = if m.name.is_empty() {
            format!("{}_{}", m.group, m.material.name())
        } else {
            m.name.clone()
        };

        entries.push(NodeMeshDesc {
            name: node_name,
            group: m.group.clone(),
            material_idx: m.material as usize,
            material_name: m.material.name(),
            pos_acc,
            norm_acc,
            uv_acc,
            col_acc,
            idx_acc,
        });
    }

    pad_to_4(&mut bin, 0);
    let bin_len = bin.len();

    let uses_emissive_ext = MaterialId::ALL
        .iter()
        .any(|m| m.spec().emissive_strength > 1.0);

    // Build glTF 2.0 JSON chunk cleanly with no trailing commas.
    let mut j = String::with_capacity(16384);
    j.push_str("{\"asset\":{\"version\":\"2.0\",\"generator\":\"void_realm pure-Rust glTF exporter\"}");
    if uses_emissive_ext {
        j.push_str(",\"extensionsUsed\":[\"KHR_materials_emissive_strength\"]");
    }

    // Scene & root node list
    j.push_str(",\"scene\":0,\"scenes\":[{\"name\":\"VoidRealm\",\"nodes\":[");
    for i in 0..entries.len() {
        if i > 0 {
            j.push(',');
        }
        j.push_str(&i.to_string());
    }
    j.push_str("]}]");

    // Nodes
    j.push_str(",\"nodes\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        j.push_str(&format!(
            "{{\"name\":\"{}\",\"mesh\":{i},\"extras\":{{\"group\":\"{}\",\"material\":\"{}\"}}}}",
            json_escape(&e.name),
            json_escape(&e.group),
            json_escape(e.material_name),
        ));
    }
    j.push(']');

    // Meshes
    j.push_str(",\"meshes\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        j.push_str(&format!(
            "{{\"name\":\"{}\",\"primitives\":[{{\"attributes\":{{\"POSITION\":{},\"NORMAL\":{},\"TEXCOORD_0\":{},\"COLOR_0\":{}}},\"indices\":{},\"material\":{},\"mode\":{PRIMITIVE_TRIANGLES}}}]}}",
            json_escape(&e.name),
            e.pos_acc,
            e.norm_acc,
            e.uv_acc,
            e.col_acc,
            e.idx_acc,
            e.material_idx,
        ));
    }
    j.push(']');

    // Materials (all 17 in exact MaterialId order; external textures referenced via extras)
    j.push_str(",\"materials\":[");
    for (i, mat_id) in MaterialId::ALL.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        let s = mat_id.spec();
        let em_scale = if s.emissive_strength > 1.0 {
            1.0
        } else {
            s.emissive_strength.max(0.0)
        };
        let ef0 = (s.emissive[0] * em_scale).clamp(0.0, 1.0);
        let ef1 = (s.emissive[1] * em_scale).clamp(0.0, 1.0);
        let ef2 = (s.emissive[2] * em_scale).clamp(0.0, 1.0);

        j.push_str(&format!(
            "{{\"name\":\"{}\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}],\"metallicFactor\":{},\"roughnessFactor\":{}}},\"emissiveFactor\":[{},{},{}],\"doubleSided\":{}",
            json_escape(mat_id.name()),
            fmt_f32(s.albedo[0].clamp(0.0, 1.0)),
            fmt_f32(s.albedo[1].clamp(0.0, 1.0)),
            fmt_f32(s.albedo[2].clamp(0.0, 1.0)),
            fmt_f32(s.alpha.clamp(0.0, 1.0)),
            fmt_f32(s.metallic.clamp(0.0, 1.0)),
            fmt_f32(s.roughness.clamp(0.0, 1.0)),
            fmt_f32(ef0),
            fmt_f32(ef1),
            fmt_f32(ef2),
            if s.double_sided { "true" } else { "false" },
        ));
        if s.transparent {
            j.push_str(",\"alphaMode\":\"BLEND\"");
        }
        if s.emissive_strength > 1.0 {
            j.push_str(&format!(
                ",\"extensions\":{{\"KHR_materials_emissive_strength\":{{\"emissiveStrength\":{}}}}}",
                fmt_f32(s.emissive_strength),
            ));
        }
        j.push_str(&format!(
            ",\"extras\":{{\"emissiveStrength\":{},\"albedoTex\":{},\"emissiveTex\":{},\"normalTex\":{}}}}}",
            fmt_f32(s.emissive_strength),
            fmt_opt_str(s.albedo_tex),
            fmt_opt_str(s.emissive_tex),
            fmt_opt_str(s.normal_tex),
        ));
    }
    j.push(']');

    // Accessors
    j.push_str(",\"accessors\":[");
    for (i, a) in accessors.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        j.push_str(&format!(
            "{{\"bufferView\":{},\"componentType\":{},{}\"count\":{},\"type\":\"{}\"",
            a.buffer_view,
            a.component_type,
            if a.normalized { "\"normalized\":true," } else { "" },
            a.count,
            a.acc_type,
        ));
        if let Some((mn, mx)) = a.min_max {
            j.push_str(&format!(
                ",\"min\":[{},{},{}],\"max\":[{},{},{}]",
                fmt_f32(mn[0]),
                fmt_f32(mn[1]),
                fmt_f32(mn[2]),
                fmt_f32(mx[0]),
                fmt_f32(mx[1]),
                fmt_f32(mx[2]),
            ));
        }
        j.push('}');
    }
    j.push(']');

    // BufferViews
    j.push_str(",\"bufferViews\":[");
    for (i, bv) in buffer_views.iter().enumerate() {
        if i > 0 {
            j.push(',');
        }
        j.push_str(&format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":{}}}",
            bv.byte_offset, bv.byte_length, bv.target,
        ));
    }
    j.push(']');

    // Buffers
    j.push_str(&format!(",\"buffers\":[{{\"byteLength\":{bin_len}}}]}}"));

    let mut json_bytes = j.into_bytes();
    pad_to_4(&mut json_bytes, b' ');

    let total_len_u64 = 12u64 + 8 + json_bytes.len() as u64 + 8 + bin.len() as u64;
    let total_len = u32::try_from(total_len_u64)
        .map_err(|_| format!("GLB exceeds 4 GiB limit ({total_len_u64} bytes)"))?;
    let json_len = u32::try_from(json_bytes.len())
        .map_err(|_| "GLB JSON chunk exceeds 4 GiB limit".to_string())?;
    let bin_chunk_len = u32::try_from(bin.len())
        .map_err(|_| "GLB BIN chunk exceeds 4 GiB limit".to_string())?;

    let file = fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = std::io::BufWriter::with_capacity(64 * 1024, file);
    let write_err = |e: std::io::Error| format!("write {}: {e}", path.display());

    // Header (12 bytes)
    w.write_all(&GLB_MAGIC.to_le_bytes()).map_err(write_err)?;
    w.write_all(&GLB_VERSION.to_le_bytes()).map_err(write_err)?;
    w.write_all(&total_len.to_le_bytes()).map_err(write_err)?;

    // Chunk 0: JSON
    w.write_all(&json_len.to_le_bytes()).map_err(write_err)?;
    w.write_all(&CHUNK_JSON.to_le_bytes()).map_err(write_err)?;
    w.write_all(&json_bytes).map_err(write_err)?;

    // Chunk 1: BIN\0
    w.write_all(&bin_chunk_len.to_le_bytes()).map_err(write_err)?;
    w.write_all(&CHUNK_BIN.to_le_bytes()).map_err(write_err)?;
    w.write_all(&bin).map_err(write_err)?;

    w.flush().map_err(write_err)?;
    Ok(())
}
