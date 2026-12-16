//! Conversion between engine-agnostic `BakedMesh` and Bevy `Mesh` assets, plus digest caching.

use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use creature_forge_core::{
    bake_body_mesh, bake_procedural_part_mesh, mirror_baked_mesh_x, CoatAppearance, CreatureBlueprint, MeshConfig,
    PartRole,
};

/// Convert an engine-agnostic `BakedMesh` into a Bevy `Mesh` with linear vertex colors.
pub fn baked_mesh_to_bevy_mesh(baked: &creature_forge_core::BakedMesh) -> Mesh {
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    let linear_colors: Vec<[f32; 4]> = baked
        .colors
        .iter()
        .map(|c| {
            let lin = LinearRgba::from(Color::srgba(c[0], c[1], c[2], c[3]));
            [lin.red, lin.green, lin.blue, lin.alpha]
        })
        .collect();

    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, baked.positions.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, baked.normals.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, baked.uvs.clone());
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, linear_colors);
    mesh.insert_indices(Indices::U32(baked.indices.clone()));
    mesh
}

/// Content-addressed Bevy mesh cache keyed by `(blueprint_digest, resolution)`.
#[derive(Resource, Default)]
pub struct CreatureMeshCache {
    bodies: HashMap<([u8; 32], u32), Handle<Mesh>>,
    parts: HashMap<(String, bool, [u8; 12]), Handle<Mesh>>,
}

impl CreatureMeshCache {
    pub fn get_or_bake_body(
        &mut self,
        blueprint: &CreatureBlueprint,
        config: MeshConfig,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let key = (blueprint.digest(), config.resolution);
        if let Some(handle) = self.bodies.get(&key) {
            return handle.clone();
        }
        // Keep cache bounded so interactive sculpting never accumulates stale meshes in VRAM.
        if self.bodies.len() >= 32 {
            self.bodies.clear();
        }
        let baked = bake_body_mesh(blueprint, config);
        let handle = meshes.add(baked_mesh_to_bevy_mesh(&baked));
        self.bodies.insert(key, handle.clone());
        handle
    }

    pub fn get_or_bake_part(
        &mut self,
        part_id: &str,
        role: PartRole,
        mirrored: bool,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let palette_key = [
            coat.primary_rgb[0],
            coat.primary_rgb[1],
            coat.primary_rgb[2],
            coat.secondary_rgb[0],
            coat.secondary_rgb[1],
            coat.secondary_rgb[2],
            coat.accent_rgb[0],
            coat.accent_rgb[1],
            coat.accent_rgb[2],
            coat.iris_rgb[0],
            coat.iris_rgb[1],
            coat.iris_rgb[2],
        ];
        let key = (part_id.to_owned(), mirrored, palette_key);
        if let Some(handle) = self.parts.get(&key) {
            return handle.clone();
        }
        let mut baked = bake_procedural_part_mesh(part_id, role, coat);
        if mirrored {
            baked = mirror_baked_mesh_x(&baked);
        }
        let handle = meshes.add(baked_mesh_to_bevy_mesh(&baked));
        self.parts.insert(key, handle.clone());
        handle
    }

    pub fn clear(&mut self) {
        self.bodies.clear();
        self.parts.clear();
    }
}
