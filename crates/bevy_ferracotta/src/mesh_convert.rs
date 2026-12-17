//! Conversion between engine-agnostic `BakedMesh` and Bevy `Mesh` assets, plus digest caching.

use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use ferracotta_core::{
    bake_sdf_surface_nets, evaluate_coat_color, mesher::bake_fixed_part, mesher::bake_profiled_limb,
    mirror_baked_mesh_x, BakedMesh, CoatAppearance, CreatureBlueprint, LimbChain, MeshConfig, PartDesign, PartRole,
    SourceMesh, SpineSdf,
};

/// Convert an engine-agnostic `BakedMesh` into a Bevy `Mesh` with linear vertex colors.
pub fn baked_mesh_to_bevy_mesh(baked: &ferracotta_core::BakedMesh) -> Mesh {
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
    // Negative u in the finish channel is radiant intensity. Paint uses
    // non-negative u for wetness, so glow cannot be mistaken for moisture.
    if !baked.emission.is_empty() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, baked.emission.iter().map(|v| [-*v, 0.]).collect::<Vec<_>>());
    }
    mesh.insert_indices(Indices::U32(baked.indices.clone()));
    mesh
}

/// Skinned and rigid assets use different vertex layouts. Supplying joint
/// attributes on a rigid accessory makes Bevy try to find a skin it lacks.
pub fn baked_skin_to_mesh(baked: &BakedMesh) -> Mesh {
    let mut mesh = baked_mesh_to_bevy_mesh(baked);
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_JOINT_INDEX,
        bevy::mesh::VertexAttributeValues::Uint16x4(baked.joint_indices.clone()),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, baked.joint_weights.clone());
    mesh
}

fn painted_skin(field: &BakedMesh, masks: &[ferracotta_core::FinishMask], painted: bool) -> Mesh {
    let mut mesh = baked_skin_to_mesh(field);
    if painted {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, masks.iter().map(|m| [m.wetness, m.angle]).collect::<Vec<_>>());
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            masks.iter().zip(&field.uvs).map(|(m, uv)| [uv[0], m.fur * (1. - m.wetness) - 1.]).collect::<Vec<_>>(),
        );
    }
    mesh
}

type Key = [u8; 32];
type FittedHandles = HashMap<Option<u32>, Handle<Mesh>>;
type FittedMeshes = Vec<(Option<u32>, Mesh)>;
fn fit_model(bp: &CreatureBlueprint) -> FittedMeshes {
    ferracotta_core::bake_regions(bp)
        .unwrap_or_default()
        .into_iter()
        .map(|p| (p.id, painted_skin(&p.mesh, &p.masks, !bp.design.paint.is_empty())))
        .collect()
}
fn install(pieces: FittedMeshes, meshes: &mut Assets<Mesh>) -> FittedHandles {
    pieces.into_iter().map(|(id, mesh)| (id, meshes.add(mesh))).collect()
}

/// Keep topology separate from immutable colored meshes. A shader edit does
/// not visit Surface Nets. Painting one creature never recolors a sibling.
#[derive(Resource, Default)]
pub struct CreatureMeshCache {
    fields: HashMap<Key, BakedMesh>,
    fitted: HashMap<Key, FittedHandles>,
    fitting: HashMap<Key, bevy::tasks::Task<FittedMeshes>>,
    bodies: HashMap<Key, Handle<Mesh>>,
    parts: HashMap<Key, Handle<Mesh>>,
    lids: HashMap<Key, Handle<Mesh>>,
    limbs: HashMap<Key, Handle<Mesh>>,
    jobs: HashMap<Key, bevy::tasks::Task<BakedMesh>>,
    pub field_bakes: u64,
    pub limb_bakes: u64,
}

fn colors(h: &mut blake3::Hasher, c: &CoatAppearance) {
    h.update(&c.primary_rgb);
    h.update(&c.secondary_rgb);
    h.update(&c.accent_rgb);
}

fn part_key(id: &str, coat: &CoatAppearance, mirrored: bool, design: &PartDesign) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(id.as_bytes());
    h.update(&[mirrored as u8, design.flipped as u8]);
    colors(&mut h, coat);
    if id.starts_with("eye-") {
        h.update(&coat.iris_rgb);
    }
    for v in design.morph {
        h.update(&v.to_le_bytes());
    }
    if let Some(src) = &design.source {
        src.hash_geometry(&mut h);
        body_pigment(&mut h, coat);
    }
    h
}

fn body_pigment(h: &mut blake3::Hasher, c: &CoatAppearance) {
    colors(h, c);
    h.update(&[c.pattern as u8]);
    h.update(&c.marking_density.to_le_bytes());
    h.update(&c.belly_patch.to_le_bytes());
}

fn bake_field(sdf: &SpineSdf, source: Option<&SourceMesh>, config: MeshConfig) -> BakedMesh {
    let coat = CoatAppearance::default();
    if let Some(src) = source {
        src.bake(sdf.nodes(), &coat)
    } else {
        let mut mesh = bake_sdf_surface_nets(sdf, &coat, config);
        sdf.bind_collars(&mut mesh);
        mesh
    }
}

fn remember<K: std::hash::Hash + Eq, V>(map: &mut HashMap<K, V>, key: K, value: V, capacity: usize) {
    if map.len() >= capacity {
        map.clear();
    }
    map.insert(key, value);
}

impl CreatureMeshCache {
    pub fn get_or_bake_body(
        &mut self,
        bp: &CreatureBlueprint,
        config: MeshConfig,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        if !bp.design.regions.is_empty() {
            let key = bp.visual_digest();
            if let Some(body) = self.bodies.get(&key) {
                return body.clone();
            }
            let field = ferracotta_core::bake_body_mesh(bp, config);
            let mesh = meshes.add(baked_skin_to_mesh(&field));
            remember(&mut self.bodies, key, mesh.clone(), 64);
            return mesh;
        }
        self.body(bp, &SpineSdf::from_blueprint(bp), config, meshes, false).expect("synchronous body")
    }

    pub(crate) fn fitted(
        &mut self,
        bp: &CreatureBlueprint,
        key: Key,
        meshes: &mut Assets<Mesh>,
        defer: bool,
    ) -> Option<FittedHandles> {
        if let Some(handles) = self.fitted.get(&key) {
            return Some(handles.clone());
        }
        if defer {
            if !self.fitting.contains_key(&key) && self.fitting.len() < 2 {
                let mut snapshot = bp.clone();
                snapshot.variants = None;
                self.fitting
                    .insert(key, bevy::tasks::AsyncComputeTaskPool::get().spawn(async move { fit_model(&snapshot) }));
                self.field_bakes += 1;
            }
            return None;
        }
        self.field_bakes += 1;
        let handles = install(fit_model(bp), meshes);
        remember(&mut self.fitted, key, handles.clone(), 8);
        Some(handles)
    }

    pub(crate) fn finish_jobs(&mut self, meshes: &mut Assets<Mesh>) {
        use bevy::tasks::{block_on, poll_once};
        let fitted = &mut self.fitted;
        self.fitting.retain(|key, task| {
            if let Some(pieces) = block_on(poll_once(task)) {
                remember(fitted, *key, install(pieces, meshes), 8);
                false
            } else {
                true
            }
        });
        let cache = &mut self.fields;
        self.jobs.retain(|key, task| {
            if let Some(field) = block_on(poll_once(task)) {
                remember(cache, *key, field, 24);
                false
            } else {
                true
            }
        });
    }

    pub(crate) fn body(
        &mut self,
        bp: &CreatureBlueprint,
        sdf: &SpineSdf,
        config: MeshConfig,
        meshes: &mut Assets<Mesh>,
        defer: bool,
    ) -> Option<Handle<Mesh>> {
        let mut digest = blake3::Hasher::new();
        digest.update(&sdf.geometry_key(config));
        if let Some(source) = &bp.design.source {
            source.hash_geometry(&mut digest);
        }
        let geo = *digest.finalize().as_bytes();
        body_pigment(&mut digest, &bp.coat);
        let patches = ferracotta_core::mesher::mask_patches(bp, sdf);
        digest.update(&(patches.len() as u32).to_le_bytes());
        for &(p, r) in &patches {
            for n in p.into_iter().chain(r) {
                digest.update(&n.to_le_bytes());
            }
        }
        for brush in &bp.design.paint {
            digest.update(&brush.rgb);
            digest.update(&[brush.bilateral as u8, brush.kind as u8]);
            digest.update(&brush.angle.to_le_bytes());
            for f in brush.center.into_iter().chain([brush.radius, brush.strength]) {
                digest.update(&f.to_le_bytes());
            }
        }
        let key = *digest.finalize().as_bytes();
        if let Some(m) = self.bodies.get(&key) {
            return Some(m.clone());
        }
        if !self.fields.contains_key(&geo) {
            if defer {
                // The current key is re-checked on every poll. A late job
                // populates the cache but can never roll the editor back.
                if !self.jobs.contains_key(&geo) && self.jobs.len() < 2 {
                    let snapshot = sdf.clone();
                    let source = bp.design.source.clone();
                    self.jobs.insert(
                        geo,
                        bevy::tasks::AsyncComputeTaskPool::get()
                            .spawn(async move { bake_field(&snapshot, source.as_deref(), config) }),
                    );
                    self.field_bakes += 1;
                }
                return None;
            }
            self.field_bakes += 1;
            let field = bake_field(sdf, bp.design.source.as_deref(), config);
            remember(&mut self.fields, geo, field, 24);
        }
        let field = self.fields.get_mut(&geo)?;
        if let Some(source) = &bp.design.source {
            source.colorize(field, &bp.coat);
        } else {
            for (i, c) in field.colors.iter_mut().enumerate() {
                *c = evaluate_coat_color(&bp.coat, field.positions[i], field.normals[i], field.uvs[i][1]);
            }
        }
        ferracotta_core::mesher::apply_mask(&patches, &bp.coat, field);
        let masks = bp.design.apply_paint(field);
        let mesh = painted_skin(field, &masks, !bp.design.paint.is_empty());
        let handle = meshes.add(mesh);
        remember(&mut self.bodies, key, handle.clone(), 64);
        Some(handle)
    }

    pub fn get_or_bake_part(
        &mut self,
        id: &str,
        role: PartRole,
        mirrored: bool,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        self.accessory(id, role, mirrored, coat, &PartDesign::default(), meshes)
    }

    pub(crate) fn accessory(
        &mut self,
        id: &str,
        role: PartRole,
        mirrored: bool,
        coat: &CoatAppearance,
        design: &PartDesign,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let mut digest = part_key(id, coat, mirrored, design);
        digest.update(&[role as u8]);
        let key = *digest.finalize().as_bytes();
        if let Some(m) = self.parts.get(&key) {
            return m.clone();
        }
        let mut baked =
            if let Some(src) = &design.source { src.bake(&[], coat) } else { bake_fixed_part(id, role, coat) };
        design.deform(&mut baked);
        if mirrored {
            baked = mirror_baked_mesh_x(&baked);
        }
        let handle = meshes.add(baked_mesh_to_bevy_mesh(&baked));
        remember(&mut self.parts, key, handle.clone(), 192);
        handle
    }

    pub(crate) fn jaw(
        &mut self,
        att: &ferracotta_core::ModularAttachment,
        mirrored: bool,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Option<Handle<Mesh>> {
        let mut h = part_key(&att.part_id, coat, mirrored, &att.design);
        h.update(b"jaw");
        let key = *h.finalize().as_bytes();
        if let Some(m) = self.parts.get(&key) {
            return Some(m.clone());
        }
        let mut baked = ferracotta_core::mesher::bake_jaw(&att.part_id, coat)?;
        att.design.deform(&mut baked);
        if mirrored {
            baked = mirror_baked_mesh_x(&baked);
        }
        let handle = meshes.add(baked_mesh_to_bevy_mesh(&baked));
        remember(&mut self.parts, key, handle.clone(), 192);
        Some(handle)
    }

    pub(crate) fn lid(
        &mut self,
        att: &ferracotta_core::ModularAttachment,
        mirrored: bool,
        coat: &CoatAppearance,
        step: u8,
        meshes: &mut Assets<Mesh>,
    ) -> Option<Handle<Mesh>> {
        let coat = att.coat(coat);
        let mut h = part_key(&att.part_id, &coat, mirrored, &att.design);
        h.update(&[step]);
        let key = *h.finalize().as_bytes();
        if let Some(m) = self.lids.get(&key) {
            return Some(m.clone());
        }
        let mut baked = ferracotta_core::mesher::bake_lidded_eye(&att.part_id, &coat, f32::from(step) / 10.)?;
        att.design.deform(&mut baked);
        if mirrored {
            baked = mirror_baked_mesh_x(&baked);
        }
        let mesh = meshes.add(baked_mesh_to_bevy_mesh(&baked));
        remember(&mut self.lids, key, mesh.clone(), 128);
        Some(mesh)
    }

    pub(crate) fn limb(
        &mut self,
        id: &str,
        chain: &LimbChain,
        joints: &[[f32; 3]],
        scale: f32,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let mut digest = part_key(id, coat, false, &PartDesign::default());
        digest.update(&[chain.end_effector as u8]);
        digest.update(&scale.to_le_bytes());
        for p in joints.iter().flatten() {
            digest.update(&p.to_le_bytes());
        }
        for seg in &chain.segments {
            for v in [seg.length, seg.start_radius, seg.end_radius] {
                digest.update(&v.to_le_bytes());
            }
        }
        let key = *digest.finalize().as_bytes();
        if let Some(m) = self.limbs.get(&key) {
            return m.clone();
        }
        let mut baked = bake_profiled_limb(id, joints, chain, scale, coat);
        ferracotta_core::mesher::bind_grip(&mut baked, joints, chain, scale);
        self.limb_bakes += 1;
        let handle = meshes.add(baked_skin_to_mesh(&baked));
        remember(&mut self.limbs, key, handle.clone(), 384);
        handle
    }

    pub fn clear(&mut self) {
        self.fields.clear();
        self.jobs.clear();
        self.bodies.clear();
        self.parts.clear();
        self.limbs.clear();
        self.lids.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn painting_or_moving_an_eye_cannot_remesh_the_body_or_change_a_sibling() {
        let mut c = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let mut a = CreatureBlueprint::preset_biped();
        let b = a.clone();
        let original = c.get_or_bake_body(&a, MeshConfig::INTERACTIVE, &mut meshes);
        a.name.push('!');
        a.coat.iris_rgb = [110, 51, 21];
        a.attachments[0].scale = [1.2; 3];
        assert_eq!(original, c.get_or_bake_body(&a, MeshConfig::INTERACTIVE, &mut meshes));
        a.coat.primary_rgb = [73, 95, 122];
        assert_ne!(original, c.get_or_bake_body(&a, MeshConfig::INTERACTIVE, &mut meshes));
        assert_eq!(original, c.get_or_bake_body(&b, MeshConfig::INTERACTIVE, &mut meshes));
        assert_eq!(c.field_bakes, 1);
        a.attachments.iter_mut().find_map(|a| a.limb_chain.as_mut()).unwrap().segments[0].start_radius *= 1.2;
        assert_ne!(original, c.get_or_bake_body(&a, MeshConfig::INTERACTIVE, &mut meshes));
        assert_eq!(c.field_bakes, 2);
        assert!(meshes.get(&original).unwrap().contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT));
    }
}
