//! Unity-ready modular Wavefront `.obj` + shared `.mtl` exporter.
//! Groups meshes by `m.group`, converts every mesh via `clone_for_unity()`
//! (left-handed Z-flip + reversed winding), and flips V (`1.0 - uv.y`) so
//! top-down PNG textures align cleanly in OBJ/Unity bottom-left UV space.

use crate::mesh::{MeshData, SceneMeshes};
use crate::types::MaterialId;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[inline]
fn clean_f32(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn write_mtl(path: &Path) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(16 * 1024, file);
    let we = |e: std::io::Error| format!("write {}: {e}", path.display());

    writeln!(w, "# Void Realm Archipelago shared PBR material library").map_err(we)?;
    writeln!(w, "# Textures are stored in ../Textures/").map_err(we)?;
    writeln!(w).map_err(we)?;

    for mat_id in MaterialId::ALL {
        let s = mat_id.spec();
        let em_scale = s.emissive_strength.clamp(0.0, 1.0);
        let spec_val = (0.04 + s.metallic * 0.86).clamp(0.0, 1.0);
        let shininess = ((1.0 - s.roughness.clamp(0.0, 1.0)).powi(2) * 900.0 + 10.0).clamp(1.0, 1000.0);

        writeln!(w, "newmtl {}", mat_id.name()).map_err(we)?;
        writeln!(
            w,
            "Ka {:.4} {:.4} {:.4}",
            s.albedo[0] * 0.25,
            s.albedo[1] * 0.25,
            s.albedo[2] * 0.25
        )
        .map_err(we)?;
        writeln!(w, "Kd {:.4} {:.4} {:.4}", s.albedo[0], s.albedo[1], s.albedo[2]).map_err(we)?;
        writeln!(
            w,
            "Ks {:.4} {:.4} {:.4}",
            spec_val * (0.6 + 0.4 * s.albedo[0]),
            spec_val * (0.6 + 0.4 * s.albedo[1]),
            spec_val * (0.6 + 0.4 * s.albedo[2])
        )
        .map_err(we)?;
        writeln!(
            w,
            "Ke {:.4} {:.4} {:.4}",
            (s.emissive[0] * em_scale).clamp(0.0, 1.0),
            (s.emissive[1] * em_scale).clamp(0.0, 1.0),
            (s.emissive[2] * em_scale).clamp(0.0, 1.0)
        )
        .map_err(we)?;
        writeln!(w, "Ns {:.2}", shininess).map_err(we)?;
        writeln!(w, "d {:.4}", s.alpha.clamp(0.0, 1.0)).map_err(we)?;
        writeln!(w, "illum {}", if s.transparent { 9 } else { 2 }).map_err(we)?;

        if let Some(tex) = s.albedo_tex {
            writeln!(w, "map_Kd ../Textures/{tex}").map_err(we)?;
        }
        if let Some(tex) = s.emissive_tex {
            writeln!(w, "map_Ke ../Textures/{tex}").map_err(we)?;
        }
        if let Some(tex) = s.normal_tex {
            writeln!(w, "bump ../Textures/{tex}").map_err(we)?;
        }
        writeln!(w).map_err(we)?;
    }

    w.flush().map_err(we)?;
    Ok(())
}

fn write_group_obj(path: &Path, group_name: &str, group_meshes: &[&MeshData]) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);
    let we = |e: std::io::Error| format!("write {}: {e}", path.display());

    writeln!(w, "# Void Realm Archipelago — {group_name} (Unity LH Z-flipped, V flipped)").map_err(we)?;
    writeln!(w, "mtllib void_realm.mtl").map_err(we)?;
    writeln!(w, "o {}", sanitize_name(group_name)).map_err(we)?;
    writeln!(w).map_err(we)?;

    let mut vert_offset: u32 = 1;

    for raw_mesh in group_meshes {
        let tri_index_count = (raw_mesh.indices.len() / 3) * 3;
        if raw_mesh.vertices.is_empty() || tri_index_count == 0 {
            continue;
        }
        let um = raw_mesh.clone_for_unity();
        let sub_name = if um.name.is_empty() {
            format!("{}_{}", um.group, um.material.name())
        } else {
            um.name.clone()
        };

        writeln!(w, "g {}", sanitize_name(&sub_name)).map_err(we)?;
        writeln!(w, "usemtl {}", um.material.name()).map_err(we)?;

        for v in &um.vertices {
            writeln!(
                w,
                "v {:.5} {:.5} {:.5}",
                clean_f32(v.pos.x),
                clean_f32(v.pos.y),
                clean_f32(v.pos.z)
            )
            .map_err(we)?;
        }
        for v in &um.vertices {
            writeln!(
                w,
                "vt {:.5} {:.5}",
                clean_f32(v.uv.x),
                clean_f32(1.0 - v.uv.y)
            )
            .map_err(we)?;
        }
        for v in &um.vertices {
            let nx = v.normal.x;
            let ny = v.normal.y;
            let nz = v.normal.z;
            let len_sq = nx * nx + ny * ny + nz * nz;
            if len_sq.is_finite() && len_sq > 1e-12 {
                let inv = len_sq.sqrt().recip();
                writeln!(w, "vn {:.4} {:.4} {:.4}", nx * inv, ny * inv, nz * inv).map_err(we)?;
            } else {
                writeln!(w, "vn 0.0000 1.0000 0.0000").map_err(we)?;
            }
        }

        let vert_count = um.vertices.len() as u32;
        for tri in um.indices[..tri_index_count].chunks_exact(3) {
            let a = if tri[0] < vert_count { tri[0] } else { 0 } + vert_offset;
            let b = if tri[1] < vert_count { tri[1] } else { 0 } + vert_offset;
            let c = if tri[2] < vert_count { tri[2] } else { 0 } + vert_offset;
            writeln!(w, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}").map_err(we)?;
        }
        writeln!(w).map_err(we)?;

        vert_offset += vert_count;
    }

    w.flush().map_err(we)?;
    Ok(())
}

/// Export all scene meshes as modular Unity-handed `.obj` files grouped by `m.group`,
/// along with a shared `void_realm.mtl` material library.
pub fn write_unity_obj_package(out_dir: &Path, meshes: &SceneMeshes) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;

    write_mtl(&out_dir.join("void_realm.mtl"))?;

    let mut groups: BTreeMap<String, Vec<&MeshData>> = BTreeMap::new();
    for m in &meshes.meshes {
        if !m.is_empty() {
            groups.entry(m.group.clone()).or_default().push(m);
        }
    }

    for (group_name, group_meshes) in groups {
        let filename = format!("{}.obj", sanitize_name(&group_name));
        write_group_obj(&out_dir.join(filename), &group_name, &group_meshes)?;
    }

    Ok(())
}
