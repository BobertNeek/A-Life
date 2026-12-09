//! Spatial chunk-batching for island groundcover (`Grass`, `Fern`, `Flowers`).
//! Merges ~1,531 individual plant placements into ~180-240 cell meshes with
//! root-anchored height weights for GPU vertex wind sway, eliminating per-clump
//! ECS entities and CPU visibility checks while keeping identical grounding.

use std::collections::BTreeMap;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
};

pub(super) const GROUNDCOVER_CELL_SIZE_M: f32 = 32.0;
pub(super) const GROUNDCOVER_BASE_DRAW_DISTANCE_M: f32 = 45.0;
pub(super) const GROUNDCOVER_MAX_DRAW_DISTANCE_M: f32 = 76.0;
const GROUNDCOVER_WIND_HEIGHT_NORM_M: f32 = 0.55;

pub(super) fn is_groundcover_kind(kind: &str) -> bool {
    matches!(kind, "Grass" | "Fern" | "Flowers")
}

#[derive(Clone, Debug)]
pub(super) struct GroundcoverPlacement<'a> {
    pub kind: &'a str,
    pub position: Vec3,
    pub scale: f32,
    pub yaw: f32,
}

pub(super) struct GroundcoverBatchCell {
    pub cell: (i32, i32),
    pub origin: Vec3,
    pub draw_distance: f32,
    pub instance_count: usize,
    pub meshes: [Handle<Mesh>; 3],
}

pub(super) fn cell_coord(position: Vec3) -> (i32, i32) {
    (
        (position.x / GROUNDCOVER_CELL_SIZE_M).floor() as i32,
        (position.z / GROUNDCOVER_CELL_SIZE_M).floor() as i32,
    )
}

fn clump_phase(position: Vec3, yaw: f32) -> f32 {
    (yaw * 0.318_309_87 + position.x * 0.173 + position.z * 0.231).rem_euclid(1.0)
}

fn merge_cell_mesh(
    origin: Vec3,
    instances: &[GroundcoverPlacement<'_>],
    source_handles: &BTreeMap<String, [Handle<Mesh>; 3]>,
    meshes: &Assets<Mesh>,
    lod: usize,
) -> Option<Mesh> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[f32; 4]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut merged_any = false;

    for inst in instances {
        let Some(handles) = source_handles.get(inst.kind) else {
            continue;
        };
        let Some(src) = meshes.get(&handles[lod]) else {
            continue;
        };
        let Some(VertexAttributeValues::Float32x3(src_pos)) =
            src.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            continue;
        };
        let src_norm = match src.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(VertexAttributeValues::Float32x3(n)) if n.len() == src_pos.len() => Some(n),
            _ => None,
        };
        let src_color = match src.attribute(Mesh::ATTRIBUTE_COLOR) {
            Some(VertexAttributeValues::Float32x4(c)) if c.len() == src_pos.len() => Some(c),
            _ => None,
        };

        let base = positions.len() as u32;
        let rot = Quat::from_rotation_y(inst.yaw);
        let offset = inst.position - origin;
        let phase = clump_phase(inst.position, inst.yaw);

        for (i, p) in src_pos.iter().enumerate() {
            let scaled = Vec3::from_array(*p) * inst.scale;
            let world_local = rot * scaled + offset;
            positions.push(world_local.to_array());

            let n = src_norm
                .map(|norms| (rot * Vec3::from_array(norms[i])).normalize_or(Vec3::Y))
                .unwrap_or(Vec3::Y);
            normals.push(n.to_array());

            colors.push(src_color.map_or([1.0, 1.0, 1.0, 1.0], |c| c[i]));

            let height_weight = (scaled.y / GROUNDCOVER_WIND_HEIGHT_NORM_M).clamp(0.0, 1.0);
            uvs.push([height_weight, phase]);
        }

        match src.indices() {
            Some(Indices::U16(list)) => {
                indices.extend(list.iter().map(|&idx| base + u32::from(idx)));
            }
            Some(Indices::U32(list)) => {
                indices.extend(list.iter().map(|&idx| base + idx));
            }
            None => {
                indices.extend(base..base + src_pos.len() as u32);
            }
        }
        merged_any = true;
    }

    if !merged_any || positions.is_empty() {
        return None;
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    Some(mesh)
}

/// Groups groundcover placements into spatial cells and builds batched L0/L1 meshes.
/// Falls back to placeholder mesh handles if source glTF meshes are not resident in
/// `Assets<Mesh>` (e.g., headless CPU unit-test fixtures).
pub(super) fn build_groundcover_batches<'a>(
    placements: impl IntoIterator<Item = GroundcoverPlacement<'a>>,
    source_handles: &BTreeMap<String, [Handle<Mesh>; 3]>,
    meshes: &mut Assets<Mesh>,
) -> Vec<GroundcoverBatchCell> {
    let mut cells: BTreeMap<(i32, i32), Vec<GroundcoverPlacement<'a>>> = BTreeMap::new();
    for placement in placements {
        cells
            .entry(cell_coord(placement.position))
            .or_default()
            .push(placement);
    }

    let mut batches = Vec::with_capacity(cells.len());
    for (cell, instances) in cells {
        let count = instances.len();
        let sum = instances
            .iter()
            .fold(Vec3::ZERO, |acc, item| acc + item.position);
        let origin = sum / count as f32;
        let radius = instances
            .iter()
            .map(|item| (item.position.x - origin.x).hypot(item.position.z - origin.z))
            .fold(0.0_f32, f32::max);
        let draw_distance =
            (GROUNDCOVER_BASE_DRAW_DISTANCE_M + radius).min(GROUNDCOVER_MAX_DRAW_DISTANCE_M);

        let fallback = instances
            .first()
            .and_then(|first| source_handles.get(first.kind))
            .cloned()
            .unwrap_or_else(|| std::array::from_fn(|_| Handle::default()));

        let l0 = merge_cell_mesh(origin, &instances, source_handles, meshes, 0);
        let l1 = merge_cell_mesh(origin, &instances, source_handles, meshes, 1);

        let batch_meshes = match (l0, l1) {
            (Some(m0), Some(m1)) => {
                let h0 = meshes.add(m0);
                let h1 = meshes.add(m1);
                [h0, h1.clone(), h1]
            }
            (Some(m0), None) => {
                let h0 = meshes.add(m0);
                [h0.clone(), h0.clone(), h0]
            }
            _ => fallback,
        };

        batches.push(GroundcoverBatchCell {
            cell,
            origin,
            draw_distance,
            instance_count: count,
            meshes: batch_meshes,
        });
    }
    batches
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blade_mesh(height: f32) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, height, 0.0]],
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_NORMAL,
            vec![[0.0, 1.0, 0.0]; 3],
        );
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_COLOR,
            vec![[0.2, 0.5, 0.1, 1.0]; 3],
        );
        mesh.insert_indices(Indices::U16(vec![0, 1, 2]));
        mesh
    }

    #[test]
    fn merges_groundcover_clumps_per_cell_with_root_anchored_wind_weights() {
        let mut meshes = Assets::<Mesh>::default();
        let grass_l0 = meshes.add(blade_mesh(0.55));
        let grass_l1 = meshes.add(blade_mesh(0.45));
        let fern_l0 = meshes.add(blade_mesh(0.65));
        let fern_l1 = meshes.add(blade_mesh(0.50));

        let mut sources = BTreeMap::new();
        sources.insert(
            "Grass".to_string(),
            [grass_l0, grass_l1.clone(), grass_l1],
        );
        sources.insert(
            "Fern".to_string(),
            [fern_l0, fern_l1.clone(), fern_l1],
        );

        let placements = vec![
            GroundcoverPlacement {
                kind: "Grass",
                position: Vec3::new(4.0, 10.0, 6.0),
                scale: 1.0,
                yaw: 0.0,
            },
            GroundcoverPlacement {
                kind: "Fern",
                position: Vec3::new(10.0, 12.0, 8.0),
                scale: 1.0,
                yaw: 1.2,
            },
            GroundcoverPlacement {
                kind: "Grass",
                position: Vec3::new(68.0, 15.0, 70.0),
                scale: 1.1,
                yaw: 0.5,
            },
        ];

        let batches = build_groundcover_batches(placements, &sources, &mut meshes);
        assert_eq!(batches.len(), 2);
        let first = &batches[0];
        assert_eq!(first.instance_count, 2);
        assert!(first.draw_distance > GROUNDCOVER_BASE_DRAW_DISTANCE_M);

        let merged = meshes.get(&first.meshes[0]).expect("merged L0 mesh");
        assert_eq!(merged.count_vertices(), 6);
        assert_eq!(merged.indices().unwrap().len(), 6);
        let VertexAttributeValues::Float32x2(uvs) = merged.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            panic!("expected wind UV attribute");
        };
        // Roots stay anchored at weight 0.0; tips bend with weight 1.0.
        assert_eq!(uvs[0][0], 0.0);
        assert_eq!(uvs[1][0], 0.0);
        assert!((uvs[2][0] - 1.0).abs() < 1e-5);
        assert_eq!(uvs[3][0], 0.0);
        assert_eq!(uvs[5][0], 1.0);
    }
}
