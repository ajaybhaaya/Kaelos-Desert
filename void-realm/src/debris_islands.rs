//! Procedural debris islands (15 distinct ruined floating landmasses around the main islands)
//! and foreground framing elements (corner rock mattes and massive broken floating chain links).

use crate::math::{clamp, lerp, saturate, Mat3, Vec2, Vec3, PI, TAU};
use crate::mesh::{MeshData, SceneMeshes};
use crate::noise::{fbm3, ridged3, voronoi3_edge, Rng};
use crate::types::{
    DebrisAnchor, IslandInfo, ParticleEmitterInfo, BLADE_ISLAND_CENTER,
};

struct DebrisSpec {
    id: &'static str,
    label: &'static str,
    center: Vec3,
    radius: f32,
    height: f32,
    chain_kind: &'static str, // "taut", "sag", "broken"
    sag: f32,
    link_scale: f32,
    archetype: u8,
    prop_summary: &'static str,
    bob_phase: f32,
    bob_amp: f32,
}

const DEBRIS_SPECS: [DebrisSpec; 15] = [
    DebrisSpec {
        id: "debris_01",
        label: "High West Colonnade",
        center: Vec3::new(-22.0, 29.0, -24.0),
        radius: 4.9,
        height: 7.4,
        chain_kind: "taut",
        sag: 2.7,
        link_scale: 0.96,
        archetype: 0,
        prop_summary: "Ruined fluted pillars, gnarled dead tree, crystal seam",
        bob_phase: 0.2,
        bob_amp: 0.28,
    },
    DebrisSpec {
        id: "debris_02",
        label: "Weeping Arch Isle",
        center: Vec3::new(-84.0, -12.0, 36.0),
        radius: 5.2,
        height: 8.6,
        chain_kind: "sag",
        sag: 7.8,
        link_scale: 1.04,
        archetype: 1,
        prop_summary: "Shattered statue, crumbling gothic archway, dark moss",
        bob_phase: 1.1,
        bob_amp: 0.34,
    },
    DebrisSpec {
        id: "debris_03",
        label: "Snapped Sentinel Crag",
        center: Vec3::new(-32.0, -26.0, 32.0),
        radius: 4.4,
        height: 7.2,
        chain_kind: "broken",
        sag: 5.4,
        link_scale: 0.92,
        archetype: 2,
        prop_summary: "Snapped fluted columns, ruined wall stub, void crystals",
        bob_phase: 2.0,
        bob_amp: 0.38,
    },
    DebrisSpec {
        id: "debris_04",
        label: "Watchers Drift",
        center: Vec3::new(-7.5, 17.5, -24.0),
        radius: 4.6,
        height: 7.0,
        chain_kind: "sag",
        sag: 6.9,
        link_scale: 0.93,
        archetype: 3,
        prop_summary: "Hooded monolith statue, leaning pillars, dead tree",
        bob_phase: 2.8,
        bob_amp: 0.26,
    },
    DebrisSpec {
        id: "debris_05",
        label: "Chainward Bastion",
        center: Vec3::new(-12.0, -14.5, 28.0),
        radius: 4.1,
        height: 6.6,
        chain_kind: "taut",
        sag: 2.3,
        link_scale: 0.87,
        archetype: 4,
        prop_summary: "Crumbling gothic wall, broken pillar, crystal vein",
        bob_phase: 3.5,
        bob_amp: 0.30,
    },
    DebrisSpec {
        id: "debris_06",
        label: "Abyssal Threshold",
        center: Vec3::new(-3.5, -9.8, 38.0),
        radius: 3.8,
        height: 6.4,
        chain_kind: "broken",
        sag: 4.6,
        link_scale: 0.84,
        archetype: 1,
        prop_summary: "Broken half-arch, void crystal cluster, bare dead tree",
        bob_phase: 4.1,
        bob_amp: 0.32,
    },
    DebrisSpec {
        id: "debris_07",
        label: "East Reliquary",
        center: Vec3::new(37.0, 15.5, 8.0),
        radius: 5.0,
        height: 7.9,
        chain_kind: "taut",
        sag: 3.1,
        link_scale: 1.00,
        archetype: 3,
        prop_summary: "Shattered winged statue, fluted colonnade, crystal fissure",
        bob_phase: 0.7,
        bob_amp: 0.29,
    },
    DebrisSpec {
        id: "debris_08",
        label: "Gallows Span Rock",
        center: Vec3::new(43.0, -4.5, 22.0),
        radius: 4.6,
        height: 7.5,
        chain_kind: "sag",
        sag: 7.4,
        link_scale: 0.96,
        archetype: 4,
        prop_summary: "Ruined gothic wall & arch, gnarled dead tree, hanging moss",
        bob_phase: 1.7,
        bob_amp: 0.35,
    },
    DebrisSpec {
        id: "debris_09",
        label: "Severed Spire Shard",
        center: Vec3::new(36.0, -16.0, -6.0),
        radius: 4.2,
        height: 7.0,
        chain_kind: "broken",
        sag: 5.6,
        link_scale: 0.89,
        archetype: 0,
        prop_summary: "Snapped fluted pillars, void crystal spikes, crumbling stone",
        bob_phase: 2.5,
        bob_amp: 0.36,
    },
    DebrisSpec {
        id: "debris_10",
        label: "High East Sanctum",
        center: Vec3::new(55.0, 26.5, -28.0),
        radius: 5.4,
        height: 8.8,
        chain_kind: "sag",
        sag: 9.0,
        link_scale: 1.08,
        archetype: 3,
        prop_summary: "Towering hooded monolith, twin ruined pillars, dead tree",
        bob_phase: 3.9,
        bob_amp: 0.25,
    },
    DebrisSpec {
        id: "debris_11",
        label: "Sunken Gate Fragment",
        center: Vec3::new(48.0, 2.0, -42.0),
        radius: 5.7,
        height: 9.2,
        chain_kind: "taut",
        sag: 3.8,
        link_scale: 1.06,
        archetype: 4,
        prop_summary: "Ruined gothic archway, jagged parapet walls, crystals",
        bob_phase: 4.8,
        bob_amp: 0.31,
    },
    DebrisSpec {
        id: "debris_12",
        label: "Dusk Pillar Islet",
        center: Vec3::new(40.0, -15.5, -62.0),
        radius: 5.0,
        height: 8.1,
        chain_kind: "sag",
        sag: 8.2,
        link_scale: 0.98,
        archetype: 2,
        prop_summary: "Broken pillar triad, gnarled dead tree, crystal vein",
        bob_phase: 5.3,
        bob_amp: 0.33,
    },
    DebrisSpec {
        id: "debris_13",
        label: "Abyssal Shrine",
        center: Vec3::new(-16.0, -16.5, -58.0),
        radius: 5.5,
        height: 9.0,
        chain_kind: "taut",
        sag: 3.7,
        link_scale: 1.02,
        archetype: 1,
        prop_summary: "Ruined shrine pillars, hooded figure, hanging moss",
        bob_phase: 0.9,
        bob_amp: 0.37,
    },
    DebrisSpec {
        id: "debris_14",
        label: "Far West Bastion",
        center: Vec3::new(-52.0, 32.0, -82.0),
        radius: 6.0,
        height: 9.6,
        chain_kind: "broken",
        sag: 7.0,
        link_scale: 1.12,
        archetype: 4,
        prop_summary: "Broken gothic wall, towering dead tree, void crystals",
        bob_phase: 3.1,
        bob_amp: 0.30,
    },
    DebrisSpec {
        id: "debris_15",
        label: "Outer Rift Crag",
        center: Vec3::new(62.0, 8.5, -70.0),
        radius: 5.6,
        height: 9.2,
        chain_kind: "sag",
        sag: 9.6,
        link_scale: 1.05,
        archetype: 0,
        prop_summary: "Fluted ruin columns, shattered wall, crystal spikes, moss",
        bob_phase: 4.5,
        bob_amp: 0.27,
    },
];

pub fn build(
    meshes: &mut SceneMeshes,
    islands: &mut Vec<IslandInfo>,
    emitters: &mut Vec<ParticleEmitterInfo>,
    seed: u32,
) -> Vec<DebrisAnchor> {
    let mut stone = MeshData::new("debris_islands", "debris_stone", crate::types::MaterialId::DarkStone);
    let mut crystal = MeshData::new("debris_islands", "debris_crystal", crate::types::MaterialId::VoidCrystal);
    let mut castle_stone = MeshData::new("debris_islands", "debris_ruin_masonry", crate::types::MaterialId::CastleStone);
    let mut dead_wood = MeshData::new("debris_islands", "debris_dead_wood", crate::types::MaterialId::DeadWood);
    let mut dark_moss = MeshData::new("debris_islands", "debris_dark_moss", crate::types::MaterialId::DarkMoss);
    let mut anchors_iron = MeshData::new("debris_islands", "debris_anchor_irons", crate::types::MaterialId::ChainIron);

    let mut anchors = Vec::with_capacity(DEBRIS_SPECS.len());

    for (idx, spec) in DEBRIS_SPECS.iter().enumerate() {
        let iseed = seed.wrapping_add((idx as u32 + 1) * 7919);
        let mut rng = Rng::new(iseed);

        let plateau_y = build_single_debris_island(
            spec,
            iseed,
            &mut rng,
            &mut stone,
            &mut crystal,
            &mut castle_stone,
            &mut dead_wood,
            &mut dark_moss,
        );

        // Compute cliff anchor facing Void Blade Island (embedded slightly into rock edge).
        let to_blade = Vec3::new(
            BLADE_ISLAND_CENTER.x - spec.center.x,
            (BLADE_ISLAND_CENTER.y - spec.center.y) * 0.15,
            BLADE_ISLAND_CENTER.z - spec.center.z,
        )
        .normalize();
        let horiz_dir = Vec3::new(to_blade.x, 0.0, to_blade.z).normalize();
        let anchor_pos = Vec3::new(
            spec.center.x + horiz_dir.x * spec.radius * 0.86,
            plateau_y - spec.height * 0.16,
            spec.center.z + horiz_dir.z * spec.radius * 0.86,
        );

        // Embedded stone-bite masonry mounting plate aligned to the island face;
        // chains.rs stamps the exact tangent-aligned forged shackle eye ring here.
        add_cliff_mount_plate(&mut anchors_iron, anchor_pos, horiz_dir, 0.72 * spec.link_scale);

        // Sparse floating purple dust emitters around a few foreground/midground ruins
        if matches!(idx, 0 | 1 | 3 | 5 | 6 | 7 | 12) {
            emitters.push(ParticleEmitterInfo {
                name: format!("{}_motes", spec.id),
                center: Vec3::new(spec.center.x, plateau_y + 2.2, spec.center.z),
                box_extent: Vec3::new(spec.radius * 1.15, 3.6, spec.radius * 1.15),
                color: [0.68, 0.34, 0.96],
                count: 14,
                is_ember: false,
            });
        }

        islands.push(IslandInfo {
            id: spec.id.to_string(),
            label: spec.label.to_string(),
            kind: "debris",
            center: spec.center,
            radius: spec.radius,
            height: spec.height,
            prop_summary: spec.prop_summary.to_string(),
            chain_anchor: anchor_pos,
            chain_kind: spec.chain_kind,
            bob_phase: spec.bob_phase,
            bob_amp: spec.bob_amp,
        });

        anchors.push(DebrisAnchor {
            id: spec.id.to_string(),
            label: spec.label.to_string(),
            island_center: spec.center,
            island_radius: spec.radius,
            anchor_to_blade: anchor_pos,
            chain_kind: spec.chain_kind,
            sag: spec.sag,
            link_scale: spec.link_scale,
            prop_summary: spec.prop_summary.to_string(),
            bob_phase: spec.bob_phase,
        });
    }

    meshes.push(stone);
    meshes.push(crystal);
    meshes.push(castle_stone);
    meshes.push(dead_wood);
    meshes.push(dark_moss);
    meshes.push(anchors_iron);

    build_foreground_framing(meshes, islands, seed.wrapping_add(55_109));

    anchors
}

/// Evaluate exact displaced island rock profile along unit direction `dir`.
fn island_rock_disp(dir: Vec3, radius: f32, height: f32, iseed: u32) -> (f32, f32, [f32; 4]) {
    let p_n = dir * 2.15 + Vec3::new(iseed as f32 * 0.013, 0.0, iseed as f32 * 0.007);
    let n_fbm = fbm3(p_n, 3, iseed);
    let n_ridge = ridged3(dir * 2.8 + Vec3::splat(3.1), 3, iseed.wrapping_add(41));
    let (_, v_edge) = voronoi3_edge(dir * 2.4, iseed.wrapping_add(97));
    let crack = clamp(1.0 - v_edge * 5.2, 0.0, 1.0);

    // Flat-ish terraced plateau top above dir.y > 0.22, jagged tapered keel below.
    let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt();
    let rad_mod = if dir.y > 0.15 {
        let top_t = smooth_band(dir.y, 0.15, 0.85);
        lerp(1.06, 0.90, top_t) + (n_fbm - 0.5) * 0.24 - crack * 0.11
    } else {
        let under_t = clamp(-dir.y, 0.0, 1.0);
        let taper = (1.0 - under_t * 0.82).max(0.14);
        let crag = (n_ridge - 0.35) * 0.36 + (n_fbm - 0.5) * 0.28 - crack * 0.14;
        (taper + crag * (1.0 - under_t * 0.35)).max(0.12)
    };

    // Keep plateau height predictable so props sink cleanly without floating
    let y_scale = if dir.y >= 0.0 {
        let plateau_cap = 0.26 + 0.06 * (n_fbm - 0.5) + 0.04 * smooth_band(horiz, 0.55, 0.95) * (n_ridge - 0.5);
        plateau_cap * height * 0.55
    } else {
        height * (0.92 + 0.28 * n_ridge - 0.10 * crack)
    };

    // Vertex color: darkened underside AO + subtle lavender highlights along upper fractured ledges
    let top_lit = saturate(dir.y * 0.85 + 0.35);
    let ao = lerp(0.56, 0.98, top_lit) * (1.0 - crack * 0.26);
    let rim = saturate(dir.y * 0.6 + 0.2) * (n_ridge * 0.18);
    let r = clamp(ao * (0.86 + rim * 0.8) + crack * 0.10, 0.35, 1.0);
    let g = clamp(ao * (0.84 + rim * 0.5) + crack * 0.03, 0.32, 1.0);
    let b = clamp(ao * (0.96 + rim * 1.1) + crack * 0.20, 0.42, 1.0);
    let glow = clamp(crack * (1.0 - saturate(dir.y * 0.9)) * 0.55, 0.0, 0.65);

    (rad_mod * radius, y_scale, [r, g, b, glow])
}

#[inline(always)]
fn smooth_band(x: f32, e0: f32, e1: f32) -> f32 {
    let t = saturate((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}

#[allow(clippy::too_many_arguments)]
fn build_single_debris_island(
    spec: &DebrisSpec,
    iseed: u32,
    rng: &mut Rng,
    stone: &mut MeshData,
    crystal: &mut MeshData,
    castle_stone: &mut MeshData,
    dead_wood: &mut MeshData,
    dark_moss: &mut MeshData,
) -> f32 {
    let c = spec.center;
    let r = spec.radius;
    let h = spec.height;

    // 1. Main fractured rock landmass (custom lat/lon displaced sphere flattened at plateau top)
    let lat = 9usize;
    let lon = 12usize;
    let mut grid = Vec::with_capacity((lat + 1) * (lon + 1));
    let mut plateau_sum = 0.0f32;
    let mut plateau_cnt = 0.0f32;
    for iy in 0..=lat {
        let theta = (iy as f32 / lat as f32) * PI;
        let (st, ct) = theta.sin_cos();
        for ix in 0..=lon {
            let phi = (ix as f32 / lon as f32) * TAU;
            let (sp, cp) = phi.sin_cos();
            let dir = Vec3::new(st * cp, ct, st * sp);
            let (rad_w, y_sc, col) = island_rock_disp(dir, r, h, iseed);
            let sx = 1.0 + 0.14 * ((iseed % 7) as f32 - 3.0) * 0.25;
            let sz = 1.0 / sx.max(0.75);
            let px = c.x + dir.x * rad_w * sx;
            let pz = c.z + dir.z * rad_w * sz;
            let py = c.y + if dir.y >= 0.0 {
                // Compress top smoothly into a craggy walkable ruin plateau
                dir.y.sqrt() * y_sc
            } else {
                dir.y * y_sc
            };
            if dir.y > 0.72 {
                plateau_sum += py;
                plateau_cnt += 1.0;
            }
            grid.push((Vec3::new(px, py, pz), Vec2::new(ix as f32 / lon as f32 * 2.0, iy as f32 / lat as f32 * 2.0), col));
        }
    }
    let stride = lon + 1;
    for iy in 0..lat {
        for ix in 0..lon {
            let a = grid[iy * stride + ix];
            let b = grid[(iy + 1) * stride + ix];
            let d = grid[iy * stride + ix + 1];
            let e = grid[(iy + 1) * stride + ix + 1];
            if iy > 0 {
                stone.add_flat_tri(a.0, d.0, b.0, a.1, d.1, b.1, a.2);
            }
            if iy < lat - 1 {
                stone.add_flat_tri(b.0, d.0, e.0, b.1, d.1, e.1, b.2);
            }
        }
    }
    let plateau_y = if plateau_cnt > 0.0 { plateau_sum / plateau_cnt } else { c.y + h * 0.14 };

    // 2. Jagged underside hanging stalactite spires (4..6 per island)
    let spire_count = 4 + (rng.next_u32() % 3) as usize;
    for i in 0..spire_count {
        let ang = (i as f32 / spire_count as f32) * TAU + rng.range(-0.4, 0.4);
        let dist = r * rng.range(0.08, 0.48);
        let start = Vec3::new(
            c.x + ang.cos() * dist,
            c.y - h * rng.range(0.24, 0.48),
            c.z + ang.sin() * dist,
        );
        let drop = h * rng.range(0.55, 1.05);
        let drift = Vec3::new(ang.cos() * rng.range(-0.6, 0.8), -drop, ang.sin() * rng.range(-0.6, 0.8));
        let r0 = r * rng.range(0.14, 0.25);
        let r1 = rng.range(0.04, 0.12);
        let twist = rng.range(0.0, TAU);
        stone.add_tapered_segment(
            start,
            start + drift,
            r0,
            r1,
            5,
            [0.64, 0.60, 0.72, 0.0],
            [0.44, 0.40, 0.56, 0.08],
            twist,
        );
    }

    // 3. Glowing crystal vein shards erupting from cliff fissures & plateau cracks
    let crystal_count = 4 + (rng.next_u32() % 4) as usize;
    for i in 0..crystal_count {
        let ang = rng.range(0.0, TAU);
        let on_cliff = i < crystal_count - 1;
        let base = if on_cliff {
            Vec3::new(
                c.x + ang.cos() * r * rng.range(0.55, 0.82),
                c.y + rng.range(-h * 0.42, plateau_y - c.y - 0.5),
                c.z + ang.sin() * r * rng.range(0.55, 0.82),
            )
        } else {
            Vec3::new(
                c.x + ang.cos() * r * rng.range(0.22, 0.52),
                plateau_y - 0.35,
                c.z + ang.sin() * r * rng.range(0.22, 0.52),
            )
        };
        let out_dir = Vec3::new(
            ang.cos() * rng.range(0.5, 1.0),
            rng.range(-0.45, 0.85),
            ang.sin() * rng.range(0.5, 1.0),
        )
        .normalize();
        let len = rng.range(1.15, 2.55) * (r / 4.8);
        let rad = rng.range(0.20, 0.38) * (r / 4.8);
        crystal.add_crystal_shard(
            base,
            out_dir,
            len,
            rad,
            5,
            [0.62, 0.38, 0.90, 0.55],
            [0.98, 0.72, 1.00, 1.0],
        );
        // Companion twin splinter shard
        let twin_dir = (out_dir + Vec3::new(rng.range(-0.4, 0.4), rng.range(0.1, 0.45), rng.range(-0.4, 0.4))).normalize();
        crystal.add_crystal_shard(
            base + Vec3::new(rng.range(-0.18, 0.18), 0.0, rng.range(-0.18, 0.18)),
            twin_dir,
            len * rng.range(0.45, 0.70),
            rad * 0.62,
            4,
            [0.54, 0.30, 0.86, 0.45],
            [0.96, 0.66, 1.00, 1.0],
        );
    }

    // 4. Loose crumbling floating stones drifting around flanks and underside (4..8 stones)
    let loose_count = 4 + (rng.next_u32() % 5) as usize;
    for i in 0..loose_count {
        let ang = (i as f32 / loose_count as f32) * TAU + rng.range(-0.35, 0.35);
        let orbit_r = r * rng.range(1.12, 1.72);
        let oy = rng.range(-h * 0.85, plateau_y - c.y + 1.8);
        let sc = Vec3::new(
            rng.range(0.32, 0.95),
            rng.range(0.28, 0.82),
            rng.range(0.32, 0.88),
        ) * (r / 4.8);
        let pos = Vec3::new(c.x + ang.cos() * orbit_r, c.y + oy, c.z + ang.sin() * orbit_r);
        let s_seed = iseed.wrapping_add(311 + i as u32 * 53);
        stone.add_displaced_sphere(pos, sc, 4, 6, true, |d| {
            let n = fbm3(d * 2.2, 2, s_seed);
            let shade = lerp(0.58, 0.92, saturate(d.y * 0.7 + 0.45));
            (0.75 + n * 0.50, [shade * 0.88, shade * 0.84, shade * 0.98, 0.0])
        });
    }

    // 5. Storytelling ruins seated solidly into plateau_y (-0.45 embed so nothing ever floats!)
    let yaw = rng.range(0.0, TAU);
    let base_y = plateau_y - 0.38;
    let scale = r / 4.8;

    match spec.archetype {
        0 => {
            // Ruined fluted colonnade + gnarled dead tree
            let p1 = Vec3::new(c.x + yaw.cos() * r * 0.34, base_y, c.z + yaw.sin() * r * 0.34);
            let p2 = Vec3::new(c.x + (yaw + 2.2).cos() * r * 0.38, base_y, c.z + (yaw + 2.2).sin() * r * 0.38);
            let p3 = Vec3::new(c.x + (yaw + 4.3).cos() * r * 0.30, base_y, c.z + (yaw + 4.3).sin() * r * 0.30);
            add_fluted_pillar(castle_stone, p1, 4.9 * scale, 0.48 * scale, rng.range(-0.08, 0.08), rng.range(-0.08, 0.08), true, rng);
            add_fluted_pillar(castle_stone, p2, 2.8 * scale, 0.46 * scale, rng.range(-0.18, 0.18), rng.range(-0.16, 0.16), false, rng);
            add_fallen_pillar_drum(castle_stone, p3 + Vec3::new(0.0, 0.42 * scale, 0.0), yaw + 0.9, 2.2 * scale, 0.44 * scale);
            let tree_pos = Vec3::new(c.x - yaw.cos() * r * 0.25, base_y, c.z - yaw.sin() * r * 0.25);
            add_dead_tree(dead_wood, tree_pos, 5.2 * scale, 0.32 * scale, rng);
            add_hanging_moss(dark_moss, c, r, plateau_y, 3, rng);
        }
        1 => {
            // Shattered statue + broken gothic archway + dark moss
            let arch_pos = Vec3::new(c.x + yaw.cos() * r * 0.16, base_y, c.z + yaw.sin() * r * 0.16);
            add_ruined_arch_wall(castle_stone, arch_pos, yaw + 0.5, 4.2 * scale, 4.8 * scale, true, rng);
            let stat_pos = Vec3::new(c.x - yaw.cos() * r * 0.34, base_y, c.z - yaw.sin() * r * 0.30);
            add_shattered_statue(castle_stone, stat_pos, yaw + PI * 0.35, 3.8 * scale, false, rng);
            let tree_pos = Vec3::new(c.x + (yaw + 2.4).cos() * r * 0.42, base_y, c.z + (yaw + 2.4).sin() * r * 0.42);
            add_dead_tree(dead_wood, tree_pos, 4.1 * scale, 0.26 * scale, rng);
            add_hanging_moss(dark_moss, c, r, plateau_y, 5, rng);
        }
        2 => {
            // Snapped fluted pillar triad + crumbling wall + moss
            for k in 0..3 {
                let a = yaw + k as f32 * 2.08 + rng.range(-0.18, 0.18);
                let p = Vec3::new(c.x + a.cos() * r * rng.range(0.28, 0.48), base_y, c.z + a.sin() * r * rng.range(0.28, 0.48));
                let ph = if k == 0 { 5.4 } else if k == 1 { 3.3 } else { 2.0 };
                add_fluted_pillar(castle_stone, p, ph * scale, 0.48 * scale, rng.range(-0.16, 0.16), rng.range(-0.14, 0.14), k == 0, rng);
            }
            let wall_pos = Vec3::new(c.x - yaw.cos() * r * 0.20, base_y, c.z - yaw.sin() * r * 0.20);
            add_ruined_arch_wall(castle_stone, wall_pos, yaw - 0.8, 3.5 * scale, 3.4 * scale, false, rng);
            add_hanging_moss(dark_moss, c, r, plateau_y, 3, rng);
        }
        3 => {
            // Towering hooded monolith/winged statue + flanking pillars + dead tree
            let stat_pos = Vec3::new(c.x + yaw.cos() * r * 0.08, base_y, c.z + yaw.sin() * r * 0.08);
            add_shattered_statue(castle_stone, stat_pos, yaw + 0.2, 5.2 * scale, true, rng);
            let p1 = Vec3::new(c.x + (yaw + 1.5).cos() * r * 0.44, base_y, c.z + (yaw + 1.5).sin() * r * 0.44);
            let p2 = Vec3::new(c.x + (yaw - 1.5).cos() * r * 0.42, base_y, c.z + (yaw - 1.5).sin() * r * 0.42);
            add_fluted_pillar(castle_stone, p1, 4.1 * scale, 0.42 * scale, rng.range(-0.1, 0.1), rng.range(-0.1, 0.1), true, rng);
            add_fluted_pillar(castle_stone, p2, 2.4 * scale, 0.42 * scale, rng.range(-0.14, 0.14), rng.range(-0.1, 0.1), false, rng);
            let tree_pos = Vec3::new(c.x + (yaw + PI).cos() * r * 0.44, base_y, c.z + (yaw + PI).sin() * r * 0.44);
            add_dead_tree(dead_wood, tree_pos, 4.6 * scale, 0.28 * scale, rng);
        }
        _ => {
            // Crumbling gothic wall + half-arch + gnarled dead tree + moss
            let w_pos = Vec3::new(c.x + yaw.cos() * r * 0.18, base_y, c.z + yaw.sin() * r * 0.18);
            add_ruined_arch_wall(castle_stone, w_pos, yaw, 4.8 * scale, 5.0 * scale, true, rng);
            let tree_pos = Vec3::new(c.x - yaw.cos() * r * 0.36, base_y, c.z - yaw.sin() * r * 0.34);
            add_dead_tree(dead_wood, tree_pos, 5.8 * scale, 0.35 * scale, rng);
            let p1 = Vec3::new(c.x + (yaw + 2.0).cos() * r * 0.44, base_y, c.z + (yaw + 2.0).sin() * r * 0.44);
            add_fluted_pillar(castle_stone, p1, 3.0 * scale, 0.44 * scale, rng.range(-0.14, 0.14), rng.range(-0.14, 0.14), false, rng);
            add_hanging_moss(dark_moss, c, r, plateau_y, 5, rng);
        }
    }

    plateau_y
}

fn add_cliff_mount_plate(mesh: &mut MeshData, pos: Vec3, out_dir: Vec3, size: f32) {
    let hint = if out_dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let side = out_dir.cross(hint).normalize();
    let up = side.cross(out_dir).normalize();
    let rot = Mat3::from_cols(out_dir, up, side);
    mesh.add_box(pos - out_dir * (size * 0.28), Vec3::new(size * 0.24, size * 0.72, size * 0.72), rot, 0.5, [0.74, 0.72, 0.84, 0.06]);
}

fn add_cliff_shackle(mesh: &mut MeshData, pos: Vec3, out_dir: Vec3, size: f32) {
    let hint = if out_dir.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let side = out_dir.cross(hint).normalize();
    let up = side.cross(out_dir).normalize();
    let rot = Mat3::from_cols(out_dir, up, side);
    // Embedded iron plate + protruding staple loop
    mesh.add_box(pos - out_dir * (size * 0.25), Vec3::new(size * 0.22, size * 0.65, size * 0.65), rot, 0.5, [0.78, 0.76, 0.88, 0.08]);
    mesh.add_chain_link(
        pos + out_dir * (size * 0.30),
        rot,
        size * 0.38,
        size * 0.34,
        size * 0.13,
        10,
        5,
        [0.82, 0.78, 0.94, 0.16],
    );
}

#[allow(clippy::too_many_arguments)]
fn add_fluted_pillar(
    mesh: &mut MeshData,
    base: Vec3,
    height: f32,
    radius: f32,
    lean_x: f32,
    lean_z: f32,
    with_capital: bool,
    rng: &mut Rng,
) {
    let rot = Mat3::from_euler_yxz(rng.range(0.0, TAU), lean_x, lean_z);
    // Stepped square plinth
    mesh.add_box(
        base + rot.mul_vec(Vec3::new(0.0, radius * 0.42, 0.0)),
        Vec3::new(radius * 1.48, radius * 0.45, radius * 1.48),
        rot,
        0.4,
        [0.72, 0.70, 0.80, 0.0],
    );
    mesh.add_frustum(
        base + rot.mul_vec(Vec3::new(0.0, radius * 0.82, 0.0)),
        rot,
        radius * 0.38,
        radius * 1.24,
        radius * 1.05,
        8,
        false,
        true,
        [0.78, 0.75, 0.86, 0.0],
    );

    // Fluted 12-lobe shaft (alternating ridge/flute radii with jagged snapped top if broken)
    let shaft_base_y = radius * 1.15;
    let shaft_h = (height - shaft_base_y).max(radius * 1.2);
    let flutes = 12usize;
    let start_i = mesh.vertices.len() as u32;
    let slant = if with_capital { 0.0 } else { rng.range(0.28, 0.65) };
    let snap_ang = rng.range(0.0, TAU);
    let (sn_s, sn_c) = snap_ang.sin_cos();

    for i in 0..=flutes {
        let t = i as f32 / flutes as f32;
        let a = t * TAU;
        let (s, c) = a.sin_cos();
        let flute_r = if i % 2 == 0 { 1.0 } else { 0.83 };
        let rb = radius * flute_r;
        let rt = radius * flute_r * 0.90;
        let chip = if with_capital {
            0.0
        } else {
            (c * sn_c + s * sn_s) * slant * radius * 1.2 + rng.range(-0.08, 0.10) * radius
        };
        let pb = base + rot.mul_vec(Vec3::new(c * rb, shaft_base_y, s * rb));
        let pt = base + rot.mul_vec(Vec3::new(c * rt, shaft_base_y + shaft_h + chip, s * rt));
        let shade = if i % 2 == 0 { 0.96 } else { 0.68 };
        let col_b = [shade * 0.82, shade * 0.80, shade * 0.92, 0.0];
        let col_t = [shade * 0.98, shade * 0.95, shade * 1.0, 0.0];
        let n = rot.mul_vec(Vec3::new(c, 0.08, s).normalize());
        mesh.push_vert(pb, n, Vec2::new(t * 2.0, 0.0), col_b);
        mesh.push_vert(pt, n, Vec2::new(t * 2.0, shaft_h * 0.4), col_t);
    }
    for i in 0..flutes as u32 {
        let b0 = start_i + i * 2;
        mesh.push_quad(b0, b0 + 1, b0 + 3, b0 + 2);
    }

    // Cap broken diagonal top face cleanly
    let top_center = base + rot.mul_vec(Vec3::new(0.0, shaft_base_y + shaft_h, 0.0));
    let top_n = rot.mul_vec(Vec3::new(-sn_c * slant * 0.5, 1.0, -sn_s * slant * 0.5).normalize());
    let ci = mesh.push_vert(top_center, top_n, Vec2::new(0.5, 0.5), [0.80, 0.78, 0.88, 0.0]);
    for i in 0..flutes as u32 {
        let p0 = mesh.vertices[(start_i + i * 2 + 1) as usize].pos;
        let p1 = mesh.vertices[(start_i + (i + 1) * 2 + 1) as usize].pos;
        let v0 = mesh.push_vert(p0, top_n, Vec2::new(0.2, 0.2), [0.82, 0.80, 0.90, 0.0]);
        let v1 = mesh.push_vert(p1, top_n, Vec2::new(0.8, 0.8), [0.82, 0.80, 0.90, 0.0]);
        mesh.push_tri(ci, v1, v0);
    }

    if with_capital {
        let cap_base = base + rot.mul_vec(Vec3::new(0.0, shaft_base_y + shaft_h, 0.0));
        mesh.add_frustum(cap_base, rot, radius * 0.55, radius * 0.92, radius * 1.38, 8, false, true, [0.90, 0.88, 0.96, 0.0]);
        mesh.add_box(
            cap_base + rot.mul_vec(Vec3::new(0.0, radius * 0.72, 0.0)),
            Vec3::new(radius * 1.42, radius * 0.24, radius * 1.42),
            rot,
            0.4,
            [0.86, 0.84, 0.94, 0.0],
        );
    }
}

fn add_fallen_pillar_drum(mesh: &mut MeshData, center: Vec3, yaw: f32, len: f32, radius: f32) {
    let rot = Mat3::from_euler_yxz(yaw, PI * 0.5 - 0.08, 0.14);
    mesh.add_frustum(
        center - rot.mul_vec(Vec3::new(0.0, len * 0.5, 0.0)),
        rot,
        len,
        radius,
        radius * 0.94,
        8,
        true,
        true,
        [0.74, 0.72, 0.84, 0.0],
    );
}

fn add_shattered_statue(
    mesh: &mut MeshData,
    base: Vec3,
    yaw: f32,
    height: f32,
    winged: bool,
    rng: &mut Rng,
) {
    let rot = Mat3::from_euler_yxz(yaw, rng.range(-0.07, 0.07), rng.range(-0.07, 0.07));
    let w = height * 0.28;

    // Tiered octagonal pedestal
    mesh.add_frustum(base, rot, height * 0.16, w * 1.62, w * 1.38, 6, false, true, [0.68, 0.66, 0.78, 0.0]);
    mesh.add_frustum(
        base + rot.mul_vec(Vec3::new(0.0, height * 0.16, 0.0)),
        rot,
        height * 0.14,
        w * 1.24,
        w * 1.12,
        6,
        false,
        true,
        [0.76, 0.74, 0.86, 0.0],
    );

    // Tapered weathered hooded robe torso
    let robe_y = height * 0.30;
    mesh.add_frustum(
        base + rot.mul_vec(Vec3::new(0.0, robe_y, 0.0)),
        rot,
        height * 0.44,
        w * 0.96,
        w * 0.68,
        7,
        false,
        true,
        [0.82, 0.80, 0.92, 0.0],
    );

    // Broad angular mantle / shoulder pauldrons
    let sh_y = height * 0.71;
    mesh.add_box(
        base + rot.mul_vec(Vec3::new(0.0, sh_y, 0.0)),
        Vec3::new(w * 1.10, height * 0.08, w * 0.56),
        rot,
        0.5,
        [0.88, 0.85, 0.96, 0.0],
    );

    // Broken arm stub reaching diagonally outward
    let arm_dir = rot.mul_vec(Vec3::new(0.75, 0.35, 0.55)).normalize();
    let arm_start = base + rot.mul_vec(Vec3::new(w * 0.88, sh_y, 0.0));
    mesh.add_tapered_segment(
        arm_start,
        arm_start + arm_dir * (height * 0.24),
        w * 0.28,
        w * 0.16,
        5,
        [0.80, 0.78, 0.90, 0.0],
        [0.92, 0.89, 1.0, 0.0],
        0.2,
    );

    // Hooded cowl head silhouette (pointed gothic hood arching slightly forward)
    let hood_base = base + rot.mul_vec(Vec3::new(0.0, sh_y + height * 0.06, -w * 0.04));
    let hood_rot = Mat3::from_euler_yxz(yaw, 0.18, 0.0);
    mesh.add_frustum(hood_base, hood_rot, height * 0.22, w * 0.52, w * 0.12, 5, false, true, [0.90, 0.88, 0.98, 0.0]);
    // Recessed dark void face plate
    mesh.add_box(
        hood_base + hood_rot.mul_vec(Vec3::new(0.0, height * 0.08, w * 0.30)),
        Vec3::new(w * 0.22, height * 0.075, w * 0.12),
        hood_rot,
        0.4,
        [0.36, 0.34, 0.45, 0.0],
    );

    // Asymmetric shattered stone wings on monolith statues
    if winged {
        for side in [-1.0f32, 1.0f32] {
            let intact = side < 0.0;
            let wing_len = if intact { height * 0.56 } else { height * 0.30 };
            let wing_rot = Mat3::from_euler_yxz(yaw - side * 0.42, 0.12, side * 0.48);
            let w_origin = base + rot.mul_vec(Vec3::new(side * w * 0.58, sh_y + height * 0.02, -w * 0.36));
            mesh.add_box(
                w_origin + wing_rot.mul_vec(Vec3::new(side * wing_len * 0.45, wing_len * 0.28, 0.0)),
                Vec3::new(wing_len * 0.55, height * 0.14, w * 0.10),
                wing_rot,
                0.5,
                [0.84, 0.82, 0.94, 0.0],
            );
            // Jagged upper feather vane
            if intact {
                mesh.add_tapered_segment(
                    w_origin + wing_rot.mul_vec(Vec3::new(side * wing_len * 0.2, height * 0.12, 0.0)),
                    w_origin + wing_rot.mul_vec(Vec3::new(side * wing_len * 1.15, height * 0.42, 0.0)),
                    w * 0.24,
                    0.04,
                    4,
                    [0.80, 0.78, 0.92, 0.0],
                    [0.98, 0.95, 1.0, 0.0],
                    0.3,
                );
            }
        }
    }
}

fn add_ruined_arch_wall(
    mesh: &mut MeshData,
    base: Vec3,
    yaw: f32,
    width: f32,
    height: f32,
    with_arch: bool,
    rng: &mut Rng,
) {
    let rot = Mat3::from_euler_yxz(yaw, rng.range(-0.04, 0.04), rng.range(-0.05, 0.05));
    let thick = (width * 0.18).max(0.45);
    let pier_w = width * 0.22;

    // Left and right buttressed masonry piers
    let left_h = height * rng.range(0.88, 1.08);
    let right_h = height * if with_arch { rng.range(0.55, 0.85) } else { rng.range(0.42, 0.72) };

    mesh.add_box(
        base + rot.mul_vec(Vec3::new(-width * 0.39, left_h * 0.5, 0.0)),
        Vec3::new(pier_w * 0.5, left_h * 0.5, thick * 0.55),
        rot,
        0.5,
        [0.80, 0.78, 0.90, 0.0],
    );
    mesh.add_box(
        base + rot.mul_vec(Vec3::new(width * 0.39, right_h * 0.5, 0.0)),
        Vec3::new(pier_w * 0.5, right_h * 0.5, thick * 0.55),
        rot,
        0.5,
        [0.78, 0.76, 0.88, 0.0],
    );
    // Low jagged connecting plinth wall
    if !with_arch {
        mesh.add_box(
            base + rot.mul_vec(Vec3::new(0.0, height * 0.24, 0.0)),
            Vec3::new(width * 0.36, height * 0.24, thick * 0.45),
            rot,
            0.5,
            [0.74, 0.72, 0.84, 0.0],
        );
    }

    // Broken crenellation teeth on top of left pier
    for k in 0..2 {
        let tx = -width * 0.39 + (k as f32 - 0.5) * pier_w * 0.55;
        let th = height * rng.range(0.08, 0.16);
        mesh.add_box(
            base + rot.mul_vec(Vec3::new(tx, left_h + th * 0.5, 0.0)),
            Vec3::new(pier_w * 0.22, th * 0.5, thick * 0.48),
            rot,
            0.5,
            [0.92, 0.89, 0.98, 0.0],
        );
    }

    // Outer stepped buttress on left flank
    mesh.add_box(
        base + rot.mul_vec(Vec3::new(-width * 0.52, left_h * 0.28, 0.0)),
        Vec3::new(pier_w * 0.28, left_h * 0.28, thick * 0.68),
        rot,
        0.5,
        [0.70, 0.68, 0.80, 0.0],
    );

    if with_arch {
        // Pointed gothic broken half-arch / jagged voussoir span rising from left pier
        let spring_y = height * 0.52;
        let span_r = width * 0.40;
        let segs = 5usize;
        for i in 0..segs {
            let t0 = i as f32 / segs as f32;
            let t1 = (i + 1) as f32 / segs as f32;
            let tm = (t0 + t1) * 0.5;
            // Pointed arch curving inward & upward from left pier past the apex
            if tm > 0.86 {
                break;
            }
            let ang = tm * PI * 0.56;
            let lx = -span_r * ang.cos() + width * 0.02;
            let ly = spring_y + span_r * 1.15 * ang.sin();
            let v_rot = Mat3::from_euler_yxz(yaw, 0.0, -(ang - PI * 0.04));
            let col_s = lerp(0.76, 0.96, tm);
            mesh.add_box(
                base + rot.mul_vec(Vec3::new(lx, ly, 0.0)),
                Vec3::new(thick * 0.42, span_r * 0.22, thick * 0.48),
                v_rot,
                0.5,
                [col_s * 0.86, col_s * 0.84, col_s * 0.96, 0.0],
            );
        }
        // Small intact stub springing from the right pier
        let r_ang = 0.28f32;
        let rx = span_r * r_ang.cos() - width * 0.02;
        let ry = spring_y * 0.88 + span_r * 1.05 * r_ang.sin();
        let r_rot = Mat3::from_euler_yxz(yaw, 0.0, r_ang);
        mesh.add_box(
            base + rot.mul_vec(Vec3::new(rx, ry, 0.0)),
            Vec3::new(thick * 0.40, span_r * 0.20, thick * 0.46),
            r_rot,
            0.5,
            [0.84, 0.82, 0.94, 0.0],
        );
    }

    // Scattered fallen rubble blocks around base
    for k in 0..3 {
        let rx = rng.range(-width * 0.55, width * 0.55);
        let rz = rng.range(-thick * 2.2, thick * 2.2);
        let rr = rng.range(0.22, 0.46);
        let rb_rot = Mat3::from_euler_yxz(rng.range(0.0, TAU), rng.range(-0.3, 0.3), rng.range(-0.3, 0.3));
        mesh.add_box(
            base + rot.mul_vec(Vec3::new(rx, rr * 0.72 + k as f32 * 0.02, rz)),
            Vec3::new(rr * 1.25, rr * 0.75, rr * 0.95),
            rb_rot,
            0.5,
            [0.72, 0.70, 0.82, 0.0],
        );
    }
}

fn add_dead_tree(mesh: &mut MeshData, base: Vec3, height: f32, trunk_r: f32, rng: &mut Rng) {
    let dir0 = Vec3::new(rng.range(-0.18, 0.18), 1.0, rng.range(-0.18, 0.18)).normalize();
    grow_branch(mesh, base, dir0, height * 0.44, trunk_r, 0, rng);
}

fn grow_branch(
    mesh: &mut MeshData,
    start: Vec3,
    dir: Vec3,
    len: f32,
    r0: f32,
    depth: u8,
    rng: &mut Rng,
) {
    let r1 = r0 * if depth == 0 { 0.62 } else { 0.52 };
    let segs = match depth {
        0 => 6,
        1 => 5,
        _ => 4,
    };
    // Subtle twist bend at midpoint for gnarled organic silhouette
    let mid_dir = (dir + Vec3::new(rng.range(-0.22, 0.22), rng.range(0.05, 0.20), rng.range(-0.22, 0.22))).normalize();
    let mid = start + dir * (len * 0.52);
    let end = mid + mid_dir * (len * 0.48);
    let r_mid = lerp(r0, r1, 0.52);
    let col0 = [0.76, 0.72, 0.82, 0.0];
    let col1 = [0.90, 0.86, 0.96, 0.0];
    mesh.add_tapered_segment(start, mid, r0, r_mid, segs, col0, col1, rng.range(0.0, 1.5));
    mesh.add_tapered_segment(mid, end, r_mid, r1, segs, col0, col1, rng.range(0.0, 1.5));

    if depth >= 2 {
        return;
    }

    let kids = if depth == 0 { 3 + (rng.next_u32() % 2) as usize } else { 2 };
    let base_yaw = rng.range(0.0, TAU);
    for k in 0..kids {
        let a = base_yaw + (k as f32 / kids as f32) * TAU + rng.range(-0.42, 0.42);
        let spread = if depth == 0 { rng.range(0.48, 0.86) } else { rng.range(0.42, 0.92) };
        let child_dir = (mid_dir + Vec3::new(a.cos() * spread, rng.range(0.20, 0.55), a.sin() * spread)).normalize();
        let child_start = if depth == 0 && k == 0 { end } else { start.lerp(end, rng.range(0.62, 1.0)) };
        grow_branch(
            mesh,
            child_start,
            child_dir,
            len * rng.range(0.62, 0.82),
            r1 * rng.range(0.76, 0.94),
            depth + 1,
            rng,
        );
    }
}

fn add_hanging_moss(
    mesh: &mut MeshData,
    center: Vec3,
    radius: f32,
    plateau_y: f32,
    count: usize,
    rng: &mut Rng,
) {
    for _ in 0..count {
        let a = rng.range(0.0, TAU);
        let p0 = Vec3::new(
            center.x + a.cos() * radius * rng.range(0.72, 0.94),
            plateau_y - rng.range(0.15, 0.70),
            center.z + a.sin() * radius * rng.range(0.72, 0.94),
        );
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        let drop = rng.range(1.6, 3.8);
        let w = rng.range(0.28, 0.62);
        let p1 = p0 + Vec3::new(a.cos() * 0.25, -drop * 0.48, a.sin() * 0.25);
        let p2 = p1 + Vec3::new(a.cos() * 0.12 + rng.range(-0.18, 0.18), -drop * 0.52, a.sin() * 0.12);
        let strip = [
            (p0, side, w, [0.82, 0.92, 0.90, 0.0]),
            (p1, side, w * 0.72, [0.68, 0.78, 0.78, 0.0]),
            (p2, side, w * 0.22, [0.54, 0.62, 0.66, 0.0]),
        ];
        mesh.add_ribbon(&strip);
    }
}

/// Build lower-left and lower-right dark framing crags plus massive broken floating foreground chain links.
fn build_foreground_framing(meshes: &mut SceneMeshes, islands: &mut Vec<IslandInfo>, seed: u32) {
    let mut fg_rock = MeshData::new("foreground_framing", "foreground_rocks", crate::types::MaterialId::ForegroundRock);
    let mut fg_crystal = MeshData::new("foreground_framing", "foreground_crystals", crate::types::MaterialId::VoidCrystal);
    let mut fg_wood = MeshData::new("foreground_framing", "foreground_dead_roots", crate::types::MaterialId::DeadWood);
    let mut fg_chain = MeshData::new("foreground_framing", "foreground_broken_chains", crate::types::MaterialId::ChainIron);
    let mut fg_rune = MeshData::new("foreground_framing", "foreground_chain_runes", crate::types::MaterialId::ChainRune);

    let mut rng = Rng::new(seed);

    // Lower-left jagged rock cluster framing the bottom-left corner of the z=152 Hero Shot (~1.4x matte scale)
    let left_rocks: &[(Vec3, Vec3)] = &[
        (Vec3::new(-58.0, -8.5, 96.0), Vec3::new(6.7, 6.2, 5.3)),
        (Vec3::new(-51.5, -8.6, 97.5), Vec3::new(5.8, 5.1, 4.4)),
        (Vec3::new(-46.5, -9.8, 99.2), Vec3::new(4.2, 3.5, 3.6)),
        (Vec3::new(-54.5, -12.2, 102.5), Vec3::new(5.0, 3.9, 4.2)),
    ];
    for (i, &(pos, sc)) in left_rocks.iter().enumerate() {
        let rs = seed.wrapping_add(101 + i as u32 * 73);
        fg_rock.add_displaced_sphere(pos, sc, 7, 9, true, |d| {
            let n = ridged3(d * 2.4, 3, rs);
            let f = fbm3(d * 1.9, 2, rs.wrapping_add(17));
            let spire = if d.y > 0.35 { 1.15 + n * 0.25 } else { 0.88 + f * 0.30 };
            let disp = (0.76 + 0.42 * n + 0.22 * (f - 0.5)) * spire;
            let lit = lerp(0.68, 1.0, saturate(d.y * 0.75 + 0.35));
            (disp, [lit * 0.86, lit * 0.82, lit * 0.98, 0.0])
        });
    }
    // Small shard & gnarly silhouette root gripping the left matte rock
    fg_crystal.add_crystal_shard(
        Vec3::new(-52.2, -4.8, 96.6),
        Vec3::new(0.45, 0.88, -0.15).normalize(),
        2.3,
        0.36,
        5,
        [0.48, 0.24, 0.80, 0.45],
        [0.88, 0.58, 1.0, 0.95],
    );
    add_dead_tree(&mut fg_wood, Vec3::new(-56.2, -3.2, 96.2), 6.2, 0.34, &mut rng);

    // Lower-right jagged rock cluster framing the bottom-right corner of the z=152 Hero Shot
    let right_rocks: &[(Vec3, Vec3)] = &[
        (Vec3::new(23.5, -6.8, 94.5), Vec3::new(7.2, 6.7, 5.3)),
        (Vec3::new(16.8, -7.2, 96.5), Vec3::new(5.7, 4.9, 4.4)),
        (Vec3::new(11.8, -8.8, 98.5), Vec3::new(4.2, 3.5, 3.5)),
        (Vec3::new(19.6, -10.8, 100.5), Vec3::new(5.3, 3.9, 3.9)),
    ];
    for (i, &(pos, sc)) in right_rocks.iter().enumerate() {
        let rs = seed.wrapping_add(409 + i as u32 * 89);
        fg_rock.add_displaced_sphere(pos, sc, 7, 9, true, |d| {
            let n = ridged3(d * 2.5, 3, rs);
            let f = fbm3(d * 1.8, 2, rs.wrapping_add(29));
            let peak = if d.y > 0.30 { 1.12 + n * 0.28 } else { 0.86 + f * 0.28 };
            let disp = (0.74 + 0.44 * n + 0.24 * (f - 0.5)) * peak;
            let lit = lerp(0.68, 1.0, saturate(d.y * 0.72 + 0.35));
            (disp, [lit * 0.86, lit * 0.82, lit * 0.98, 0.0])
        });
    }
    fg_crystal.add_crystal_shard(
        Vec3::new(17.2, -3.5, 95.8),
        Vec3::new(-0.42, 0.86, -0.22).normalize(),
        2.15,
        0.34,
        5,
        [0.48, 0.24, 0.80, 0.45],
        [0.88, 0.58, 1.0, 0.95],
    );

    // Lower-left rock-anchored broken chain end — 3 heavy interlocking links resting off the front-upper crag edge
    let bl_start = Vec3::new(-53.8, -3.2, 99.0);
    let bl_end = Vec3::new(-47.8, -4.0, 100.8);
    add_cliff_shackle(&mut fg_chain, bl_start, (bl_end - bl_start).normalize(), 0.78);
    add_foreground_chain_arc(&mut fg_chain, &mut fg_rune, bl_start, bl_end, 0.42, 3, 0.86, 0.62, 0.23, 0.38);

    // Upper-right corner framing broken chain — tucked cleanly into the top-right screen border of the z=152 Hero Shot
    let ur_start = Vec3::new(25.4, 39.2, 92.0);
    let ur_end = Vec3::new(19.6, 34.4, 94.5);
    add_foreground_chain_arc(&mut fg_chain, &mut fg_rune, ur_start, ur_end, 0.48, 4, 0.76, 0.55, 0.21, 0.32);

    meshes.push(fg_rock);
    meshes.push(fg_crystal);
    meshes.push(fg_wood);
    meshes.push(fg_chain);
    meshes.push(fg_rune);

    islands.push(IslandInfo {
        id: "foreground_left".to_string(),
        label: "Foreground Matte (SW)".to_string(),
        kind: "foreground",
        center: Vec3::new(-53.0, -8.5, 97.5),
        radius: 7.2,
        height: 7.6,
        prop_summary: "Framing basalt crags, dead root, rock-anchored severed chain".to_string(),
        chain_anchor: bl_end,
        chain_kind: "none",
        bob_phase: 0.4,
        bob_amp: 0.14,
    });
    islands.push(IslandInfo {
        id: "foreground_right".to_string(),
        label: "Foreground Matte (SE)".to_string(),
        kind: "foreground",
        center: Vec3::new(18.0, -7.8, 96.8),
        radius: 7.4,
        height: 8.0,
        prop_summary: "Framing basalt crags, crystal shard, corner-framed chain".to_string(),
        chain_anchor: ur_end,
        chain_kind: "none",
        bob_phase: 2.1,
        bob_amp: 0.14,
    });
}

#[allow(clippy::too_many_arguments)]
fn add_foreground_chain_arc(
    iron: &mut MeshData,
    runes: &mut MeshData,
    start: Vec3,
    end: Vec3,
    sag: f32,
    count: usize,
    half_len: f32,
    half_w: f32,
    tube_r: f32,
    rune_glow: f32,
) {
    let span = (end - start).normalize();
    let hint = if span.y.abs() > 0.9 { Vec3::X } else { Vec3::Y };
    let mut n_prev = hint.cross(span).normalize();
    n_prev = span.cross(n_prev).normalize();

    for i in 0..count {
        let t = (i as f32 + 0.5) / count as f32;
        let p = start.lerp(end, t) - Vec3::Y * (4.0 * sag * t * (1.0 - t));
        let t_next = t + 0.025;
        let p_next = start.lerp(end, t_next) - Vec3::Y * (4.0 * sag * t_next * (1.0 - t_next));
        let tang = (p_next - p).normalize();
        let n = (n_prev - tang * n_prev.dot(tang)).normalize();
        let b = tang.cross(n);
        n_prev = n;

        let rot = if i % 2 == 0 {
            Mat3::from_cols(tang, n, b)
        } else {
            Mat3::from_cols(tang, b, -n)
        };
        let glow = if i + 1 == count { rune_glow } else { rune_glow * 0.65 };
        iron.add_chain_link(p, rot, half_len, half_w, tube_r, 14, 7, [0.78, 0.74, 0.90, glow]);

        // Subtle etched glowing purple rune bands along outer iron bars
        let off_y = half_w + tube_r * 0.96;
        for sy in [-1.0f32, 1.0f32] {
            let rune_c = p + rot.mul_vec(Vec3::new(0.0, sy * off_y, 0.0));
            runes.add_box(
                rune_c,
                Vec3::new(half_len * 0.62, tube_r * 0.16, tube_r * 0.34),
                rot,
                0.5,
                [0.84, 0.42, 1.0, glow],
            );
        }
    }
}
