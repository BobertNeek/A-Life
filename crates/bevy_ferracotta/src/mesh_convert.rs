//! Conversion between engine-agnostic `BakedMesh` and Bevy `Mesh` assets, plus digest caching.

use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use ferracotta_core::{
    bake_sdf_surface_nets, mesher::bake_attached_limb, mesher::bake_fixed_part, mirror_baked_mesh_x, BakedMesh,
    CoatAppearance, CreatureBlueprint, LimbChain, MeshConfig, PartDesign, PartRole, SourceMesh, SpineSdf,
    SurfaceTexture,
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

pub(crate) fn lofted(m: SurfaceTexture) -> bool {
    matches!(m, SurfaceTexture::Fur | SurfaceTexture::Woolly | SurfaceTexture::Feathery)
}

fn painted_skin(field: &BakedMesh, masks: &[ferracotta_core::FinishMask], bp: &CreatureBlueprint) -> Mesh {
    let mut mesh = baked_skin_to_mesh(field);
    let painted = bp.design.stamp_count() > 0 || bp.design.rig.as_ref().is_some_and(|r| !r.surfaces.is_empty());
    if painted {
        mesh = painted_mesh(mesh, field, masks, bp.coat.surface);
    }
    if bp.coat.surface == SurfaceTexture::Scales && bp.coat.belly_patch > 0.01 {
        // Reserve [-2, -1] beneath the fur range for ventral plate coverage.
        // Read the original spine coordinate even when a brush uses the UVs.
        if let Some(bevy::mesh::VertexAttributeValues::Float32x2(uv)) = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
            for (i, slot) in uv.iter_mut().enumerate() {
                if !painted || slot[1] <= -1. {
                    slot[1] = -1.
                        - ferracotta_core::mesher::belly_mask(
                            &bp.coat,
                            field.positions[i],
                            field.normals[i],
                            field.uvs[i][1],
                        );
                }
            }
        }
    }
    mesh
}

fn painted_mesh(
    mut mesh: Mesh,
    field: &BakedMesh,
    masks: &[ferracotta_core::FinishMask],
    surface: SurfaceTexture,
) -> Mesh {
    if !masks.is_empty() {
        // Opaque skin reserves vertex alpha for the local material weight.
        // Premultiply the layer coordinate so soft edges never fade through other textures.
        if let Some(bevy::mesh::VertexAttributeValues::Float32x4(colors)) = mesh.attribute_mut(Mesh::ATTRIBUTE_COLOR) {
            for (color, m) in colors.iter_mut().zip(masks) {
                color[3] = 1. - m.coverage;
            }
        }
        let uv1: Vec<[f32; 2]> = masks
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let e = field.emission.get(i).copied().unwrap_or(0.0);
                if e > 0.0 {
                    [-e, m.angle]
                } else {
                    [m.wetness, m.angle]
                }
            })
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, uv1);
        mesh.insert_attribute(
            Mesh::ATTRIBUTE_UV_0,
            masks
                .iter()
                .zip(&field.uvs)
                .map(|(m, uv)| {
                    let uv_x =
                        if uv[0] < -0.5 { uv[0] } else { m.material.map_or(0., |s| s as u8 as f32 * m.coverage) };
                    let loft = match m.material {
                        Some(mat) if lofted(mat) && !lofted(surface) => m.coverage,
                        Some(mat) if !lofted(mat) && lofted(surface) => 1. - m.coverage,
                        _ if !lofted(surface) => 0.,
                        _ => 1.,
                    };
                    let height = if uv[1] < -1. && loft == 0. { uv[1] } else { m.fur * loft * (1. - m.wetness) - 1. };
                    [uv_x, height]
                })
                .collect::<Vec<_>>(),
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
        .map(|p| (p.id, painted_skin(&p.mesh, &p.masks, bp)))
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

fn part_key(id: &str, role: PartRole, coat: &CoatAppearance, mirrored: bool, design: &PartDesign) -> blake3::Hasher {
    let mut h = blake3::Hasher::new();
    h.update(id.as_bytes());
    h.update(&[mirrored as u8, design.flipped as u8]);
    colors(&mut h, coat);
    // Fallback vision organs take their tint from the iris as well.
    if id.starts_with("eye-")
        || role == PartRole::VisionOrgan
        || matches!(id, "ear-fan" | "fin-sunset" | "tail-tide")
        || design.tip_profile.as_deref() == Some("tail-tide")
    {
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
            let mut field = ferracotta_core::bake_body_mesh(bp, config);
            // `bake_body_mesh` already baked `BrushKind::Color` strokes into `field.colors`;
            // collect finish masks (wetness, comb, grooming) without double-blending colors.
            let painted_colors = field.colors.clone();
            let masks = bp.design.apply_paint(&mut field);
            field.colors = painted_colors;
            let mesh = meshes.add(painted_skin(&field, &masks, bp));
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
            source.hash_shape(&mut digest);
        }
        if bp.design.rig.is_some() {
            digest.update(b"authored_skin");
        }
        let geo = *digest.finalize().as_bytes();
        if let Some(source) = &bp.design.source {
            source.hash_pigment(&mut digest);
        }
        if let Some(rig) = &bp.design.rig {
            rig.hash_skin(&mut digest);
        }
        body_pigment(&mut digest, &bp.coat);
        digest.update(&[(bp.coat.surface == SurfaceTexture::Scales) as u8]);
        let patches = ferracotta_core::mesher::mask_patches(bp, sdf);
        digest.update(&(patches.len() as u32).to_le_bytes());
        for &(p, r) in &patches {
            for n in p.into_iter().chain(r) {
                digest.update(&n.to_le_bytes());
            }
        }
        bp.design.hash_paint(&mut digest);
        if bp.design.stamp_count() > 0 {
            digest.update(&[lofted(bp.coat.surface) as u8]);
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
            source.colorize_styled(field, &bp.coat, &bp.design.style);
        } else {
            for (i, c) in field.colors.iter_mut().enumerate() {
                *c = bp.design.style.color(&bp.coat, field.positions[i], field.normals[i], field.uvs[i][1]);
            }
        }
        ferracotta_core::mesher::apply_mask(&patches, &bp.coat, field);
        let masks = bp.design.apply_paint(field);
        if let Some(rig) = &bp.design.rig {
            rig.bind_mesh(field);
        }
        let mesh = painted_skin(field, &masks, bp);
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
        self.accessory(id, role, mirrored, coat, None, meshes)
    }

    pub(crate) fn accessory(
        &mut self,
        id: &str,
        role: PartRole,
        mirrored: bool,
        coat: &CoatAppearance,
        source: Option<(&ferracotta_core::ModularAttachment, &CreatureBlueprint)>,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let blank = PartDesign::default();
        let design = source.map_or(&blank, |(a, _)| &a.design);
        let mut digest = part_key(id, role, coat, mirrored, design);
        let sculpt = source.filter(|_| design.source.is_some());
        let scaled = design.palette.is_some() && design.surface.is_none() && coat.surface == SurfaceTexture::Scales;
        let painted = sculpt.filter(|(a, bp)| {
            (0..4).any(|i| bp.design.layer(i).iter().any(|s| s.target.is_some_and(|(owner, _)| owner == a.id)))
        });
        if let Some((_, bp)) = sculpt {
            if let Some([base, accent]) = design.palette {
                let style = &bp.design.style;
                digest.update(&base).update(&accent).update(&[
                    style.spacing as u8,
                    style.width as u8,
                    style.direction as u8,
                    design.pigment.is_some() as u8,
                    scaled as u8,
                ]);
            }
        }
        if let Some((a, bp)) = painted {
            digest.update(&a.id.to_le_bytes()).update(&[coat.surface as u8]);
            bp.design.hash_paint(&mut digest);
        }
        digest.update(&[role as u8]);
        let key = *digest.finalize().as_bytes();
        if let Some(m) = self.parts.get(&key) {
            return m.clone();
        }
        let mut baked = if let (Some(src), Some((_, bp))) = (&design.source, sculpt) {
            let mut mesh = design.bake_sculpt(src, coat, &bp.design.style);
            if scaled {
                // Below the grooming range [-1, 0], UV.y selects a smooth
                // substrate. Brush coverage and wetness remain independent.
                for (i, uv) in mesh.uvs.iter_mut().enumerate() {
                    uv[1] = if src.is_accent(i) { -2. } else { -1. };
                }
            }
            mesh
        } else {
            bake_fixed_part(id, role, coat)
        };
        design.deform(&mut baked);
        if mirrored {
            baked = mirror_baked_mesh_x(&baked);
        }
        let mesh = if let Some((a, bp)) = painted {
            let masks = bp.design.paint_target(&mut baked, Some((a.id, mirrored)));
            painted_mesh(baked_mesh_to_bevy_mesh(&baked), &baked, &masks, coat.surface)
        } else {
            baked_mesh_to_bevy_mesh(&baked)
        };
        let handle = meshes.add(mesh);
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
        let mut h = part_key(&att.part_id, att.role, coat, mirrored, &att.design);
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
        let coat = if att.design.source.is_some() { *coat } else { att.coat(coat) };
        let mut h = part_key(&att.part_id, att.role, &coat, mirrored, &att.design);
        // Imported eye sockets can point back into the parent skull.
        // Turn the convex lid toward the outside of that socket.
        let inward = att.design.source.is_some()
            && matches!(
                att.anchor,
                ferracotta_core::AttachmentAnchor::PartSurface { local_offset, local_normal, .. }
                    if ferracotta_core::math::dot(local_offset, local_normal) < 0.
            );
        h.update(&[step, inward as u8]);
        let key = *h.finalize().as_bytes();
        if let Some(m) = self.lids.get(&key) {
            return Some(m.clone());
        }
        let mut baked = if let Some(src) = &att.design.source {
            let mut lid = ferracotta_core::mesher::bake_lidded_eye("eye-round", &coat, 1.)?;
            let mut min = Vec3::from_array(*src.vertices.first()?);
            let mut max = min;
            for &v in &src.vertices {
                let v = Vec3::from_array(v);
                min = min.min(v);
                max = max.max(v);
            }
            let lo = Vec3::from_array(lid.bounds_min);
            let span = Vec3::from_array(lid.bounds_max) - lo;
            let mut scale = (max - min).max(Vec3::splat(0.001)) / span;
            let mut origin = min;
            if inward {
                origin.x = max.x;
                origin.z = max.z;
                scale *= Vec3::new(-1., 1., -1.);
            }
            for (p, n) in lid.positions.iter_mut().zip(&mut lid.normals) {
                *p = (origin + (Vec3::from_array(*p) - lo) * scale).to_array();
                *n = (Vec3::from_array(*n) / scale).normalize_or_zero().to_array();
            }
            lid.bounds_min = min.to_array();
            lid.bounds_max = max.to_array();
            lid
        } else {
            ferracotta_core::mesher::bake_lidded_eye(&att.part_id, &coat, f32::from(step) / 10.)?
        };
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
        part: &ferracotta_core::ModularAttachment,
        chain: &LimbChain,
        joints: &[[f32; 3]],
        mirrored: bool,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Handle<Mesh> {
        let id = &part.part_id;
        let scale = part.scale.iter().sum::<f32>() / 3.;
        let tip = part.design.tip_profile.as_deref().unwrap_or(id);
        // The full design carries tip_profile, which decides iris tinting.
        let mut digest = part_key(id, part.role, coat, false, &part.design);
        digest.update(tip.as_bytes());
        digest.update(&[(coat.surface == SurfaceTexture::SmoothSkin) as u8]);
        digest
            .update(&[(coat.pattern == ferracotta_core::CoatPattern::Mask) as u8, part.design.pigment.is_some() as u8]);
        if let Some(t) = part.design.tip_transform {
            digest.update(&[mirrored as u8]);
            for v in [t.scale, t.pitch, t.yaw] {
                digest.update(&v.to_le_bytes());
            }
        }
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
        let (baked, _) = bake_attached_limb(part, chain, joints, mirrored, scale, coat);
        self.limb_bakes += 1;
        let handle = meshes.add(baked_skin_to_mesh(&baked));
        remember(&mut self.limbs, key, handle.clone(), 384);
        handle
    }

    pub fn clear(&mut self) {
        self.fields.clear();
        self.jobs.clear();
        self.fitted.clear();
        self.fitting.clear();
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
    fn switching_to_scales_adds_belly_plates_without_remeshing() {
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let mut bp = CreatureBlueprint::preset_biped();
        bp.coat.surface = SurfaceTexture::SmoothSkin;
        bp.coat.belly_patch = 1.;
        let plain = cache.get_or_bake_body(&bp, MeshConfig::INTERACTIVE, &mut meshes);
        bp.coat.surface = SurfaceTexture::Scales;
        let scaled = cache.get_or_bake_body(&bp, MeshConfig::INTERACTIVE, &mut meshes);
        assert_ne!(plain, scaled);
        let has_plates = |mesh: &Mesh| {
            matches!(mesh.attribute(Mesh::ATTRIBUTE_UV_0),
                Some(bevy::mesh::VertexAttributeValues::Float32x2(uv)) if uv.iter().any(|p| p[1] < -1.5))
        };
        assert!(has_plates(meshes.get(&scaled).unwrap()));
        bp.coat.belly_patch = 0.;
        let unmarked = cache.get_or_bake_body(&bp, MeshConfig::INTERACTIVE, &mut meshes);
        assert!(!has_plates(meshes.get(&unmarked).unwrap()));
        assert_eq!(cache.field_bakes, 1);
    }

    #[test]
    fn inherited_scales_respect_sculpt_regions_and_explicit_paint() {
        let mut bp = CreatureBlueprint::preset_biped();
        bp.coat.surface = SurfaceTexture::Scales;
        let mut wing = bp.attachments[0].clone();
        wing.role = PartRole::WingOrFin;
        wing.design.palette = Some([[52, 53, 74], [255, 153, 60]]);
        wing.design.source = Some(
            SourceMesh {
                vertices: vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]],
                triangles: vec![[0, 1, 2]],
                colors: vec![[210, 40, 20], [42, 42, 64], [76, 21, 37]],
                rest: vec![],
                contacts: vec![],
            }
            .into(),
        );
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let mut bake = |a: &ferracotta_core::ModularAttachment, bp: &CreatureBlueprint| {
            let h = cache.accessory("mesh", a.role, true, &a.coat(&bp.coat), Some((a, bp)), &mut meshes);
            let mesh = meshes.get(&h).unwrap();
            let Some(bevy::mesh::VertexAttributeValues::Float32x2(uv)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0) else {
                panic!("missing finish coordinates");
            };
            uv.clone()
        };
        let inherited = bake(&wing, &bp);
        assert_eq!(inherited, [[0., -2.], [0., -1.], [0., -2.]]);
        wing.design.surface = Some(SurfaceTexture::Scales);
        assert!(bake(&wing, &bp).iter().all(|uv| uv[1] >= -1.));
        wing.design.surface = None;
        bp.coat.accent_rgb = [20, 120, 240];
        assert_eq!(bake(&wing, &bp), inherited);
        bp.design.paint.push(ferracotta_core::Stamp {
            target: Some((wing.id, true)),
            kind: ferracotta_core::BrushKind::Material(SurfaceTexture::Scales, 80),
            center: [0.; 3],
            radius: 0.2,
            strength: 1.,
            angle: 0.,
            rgb: [255; 3],
            bilateral: false,
        });
        let painted = bake(&wing, &bp);
        assert_eq!(painted[0], [SurfaceTexture::Scales as u8 as f32, -2.]);
        assert_eq!(painted[1..], inherited[1..]);
    }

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

    #[test]
    fn iris_rgb_invalidates_cached_mesh_for_iris_tinted_parts() {
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let mut bp = CreatureBlueprint::preset_ripple();
        let mut coat_a = bp.coat;
        coat_a.iris_rgb = [240, 80, 20];
        let mut coat_b = bp.coat;
        coat_b.iris_rgb = [20, 220, 180];

        for id in ["ear-fan", "fin-sunset"] {
            let att = bp.attachments.iter().find(|a| a.part_id == id).expect("ripple part");
            let ha = cache.get_or_bake_part(&att.part_id, att.role, false, &coat_a, &mut meshes);
            let hb = cache.get_or_bake_part(&att.part_id, att.role, false, &coat_b, &mut meshes);
            assert_ne!(ha, hb, "{id} cached mesh must invalidate when iris_rgb changes");
        }
        let tail = bp.attachments.iter_mut().find(|a| a.part_id == "tail-tide").expect("ripple tail").clone();
        let chain = tail.limb_chain.as_ref().unwrap();
        let joints = vec![[0.0, 0.3, 0.2], [0.0, 0.3, 0.4], [0.0, 0.3, 0.6], [0.0, 0.3, 0.8], [0.0, 0.3, 1.0]];
        let la = cache.limb(&tail, chain, &joints, false, &coat_a, &mut meshes);
        let lb = cache.limb(&tail, chain, &joints, false, &coat_b, &mut meshes);
        assert_ne!(la, lb, "tail-tide cached limb must invalidate when iris_rgb changes");
    }

    #[test]
    fn tide_tip_profile_on_another_tail_invalidates_on_iris_rgb() {
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let bp = CreatureBlueprint::preset_ripple();
        let mut tail = bp.attachments.iter().find(|a| a.part_id == "tail-tide").expect("ripple tail").clone();
        tail.part_id = "tail-taper".into();
        tail.design.tip_profile = Some("tail-tide".into());
        let chain = tail.limb_chain.clone().unwrap();
        let joints = vec![[0.0, 0.3, 0.2], [0.0, 0.3, 0.4], [0.0, 0.3, 0.6], [0.0, 0.3, 0.8], [0.0, 0.3, 1.0]];
        let coat_a = CoatAppearance { iris_rgb: [240, 80, 20], ..bp.coat };
        let coat_b = CoatAppearance { iris_rgb: [20, 220, 180], ..bp.coat };
        let la = cache.limb(&tail, &chain, &joints, false, &coat_a, &mut meshes);
        let lb = cache.limb(&tail, &chain, &joints, false, &coat_b, &mut meshes);
        assert_ne!(la, lb, "a tail-tide tip profile must invalidate when iris_rgb changes");
    }

    #[test]
    fn unknown_vision_organ_invalidates_on_iris_rgb() {
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let base = CoatAppearance::default();
        let coat_a = CoatAppearance { iris_rgb: [240, 80, 20], ..base };
        let coat_b = CoatAppearance { iris_rgb: [20, 220, 180], ..base };
        let ha = cache.get_or_bake_part("orb-unlisted", PartRole::VisionOrgan, false, &coat_a, &mut meshes);
        let hb = cache.get_or_bake_part("orb-unlisted", PartRole::VisionOrgan, false, &coat_b, &mut meshes);
        assert_ne!(ha, hb, "fallback vision organs are iris tinted");
    }

    #[test]
    fn clear_drops_fitted_meshes_and_in_flight_fits() {
        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();
        let bp = CreatureBlueprint::preset_biped();
        let ready = [1; 32];
        assert!(cache.fitted(&bp, ready, &mut meshes, false).is_some());
        assert!(cache.fitted(&bp, [2; 32], &mut meshes, true).is_none());
        assert_eq!((cache.fitted.len(), cache.fitting.len()), (1, 1));
        cache.clear();
        assert!(cache.fitted.is_empty() && cache.fitting.is_empty());
        let bakes = cache.field_bakes;
        cache.fitted(&bp, ready, &mut meshes, false);
        assert_eq!(cache.field_bakes, bakes + 1, "cleared fits must rebake");
    }
}
