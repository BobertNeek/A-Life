//! Conversion between engine-agnostic `BakedMesh` and Bevy `Mesh` assets, plus digest caching.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};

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

const FIELD_CACHE_CAP: usize = 24;
const FITTED_CACHE_CAP: usize = 8;
const BODY_CACHE_CAP: usize = 64;
const PART_CACHE_CAP: usize = 192;
const LIMB_CACHE_CAP: usize = 384;
const LID_CACHE_CAP: usize = 128;
const NO_JAW_CACHE_CAP: usize = 128;

type Key = [u8; 32];
type FittedHandles = HashMap<Option<u32>, Handle<Mesh>>;
type FittedMeshes = Vec<(Option<u32>, Mesh)>;
type MaskPatches = Vec<([f32; 3], [f32; 3])>;
type PrewarmFieldResult = (BakedMesh, Key, Mesh);
type PrewarmBatchResult = Vec<(PrewarmSlot, Option<Mesh>)>;
type BoxedAttachment = Box<ferracotta_core::ModularAttachment>;

/// Outcome of requesting background cache pre-warming for a blueprint and detail config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewarmStatus {
    /// All meshes for this blueprint and config are already present in cache.
    Ready,
    /// Background pre-warm work was scheduled on `AsyncComputeTaskPool`.
    Scheduled,
    /// Another pre-warm task or upload queue is still draining; retry on a later frame.
    Busy,
    /// Pre-warming was skipped (invalid blueprint, no task pool, or cache headroom full).
    Skipped,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PrewarmSlot {
    Body(Key),
    Limb(Key),
    Part(Key),
    Jaw(Key),
    Fitted(Key),
}

enum PrewarmPayload {
    Mesh(Box<Mesh>),
    Fitted(FittedMeshes),
}

enum PrewarmItem {
    Body {
        key: Key,
        field: Box<BakedMesh>,
        bp: Arc<CreatureBlueprint>,
        patches: MaskPatches,
    },
    Limb {
        key: Key,
        part: BoxedAttachment,
        chain: Box<LimbChain>,
        joints: Vec<[f32; 3]>,
        mirrored: bool,
        scale: f32,
        coat: CoatAppearance,
    },
    Part {
        key: Key,
        id: String,
        role: PartRole,
        mirrored: bool,
        coat: CoatAppearance,
        source: Option<(BoxedAttachment, Arc<CreatureBlueprint>)>,
        flags: (bool, bool),
    },
    Jaw {
        key: Key,
        att: BoxedAttachment,
        mirrored: bool,
        coat: CoatAppearance,
    },
}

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
    no_jaw: HashSet<Key>,
    jobs: HashMap<Key, bevy::tasks::Task<BakedMesh>>,
    prewarm_field: Option<(Key, bevy::tasks::Task<PrewarmFieldResult>)>,
    prewarm_fitted: Option<(Key, bevy::tasks::Task<FittedMeshes>)>,
    prewarm_batch: Option<bevy::tasks::Task<PrewarmBatchResult>>,
    prewarm_ready: VecDeque<(PrewarmSlot, PrewarmPayload)>,
    generation: u64,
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

fn remember<K: std::hash::Hash + Eq, V>(map: &mut HashMap<K, V>, key: K, value: V, capacity: usize) -> bool {
    let cleared = map.len() >= capacity;
    if cleared {
        map.clear();
    }
    map.insert(key, value);
    cleared
}

fn body_keys(bp: &CreatureBlueprint, sdf: &SpineSdf, config: MeshConfig) -> (Key, Key, MaskPatches) {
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
    (geo, key, patches)
}

fn finish_body_mesh(field: &mut BakedMesh, bp: &CreatureBlueprint, patches: &[([f32; 3], [f32; 3])]) -> Mesh {
    if let Some(source) = &bp.design.source {
        source.colorize_styled(field, &bp.coat, &bp.design.style);
    } else {
        for (i, c) in field.colors.iter_mut().enumerate() {
            *c = bp.design.style.color(&bp.coat, field.positions[i], field.normals[i], field.uvs[i][1]);
        }
    }
    ferracotta_core::mesher::apply_mask(patches, &bp.coat, field);
    let masks = bp.design.apply_paint(field);
    if let Some(rig) = &bp.design.rig {
        rig.bind_mesh(field);
    }
    painted_skin(field, &masks, bp)
}

fn accessory_key(
    id: &str,
    role: PartRole,
    mirrored: bool,
    coat: &CoatAppearance,
    source: Option<(&ferracotta_core::ModularAttachment, &CreatureBlueprint)>,
) -> (Key, bool, bool) {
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
    (*digest.finalize().as_bytes(), scaled, painted.is_some())
}

fn bake_accessory_mesh(
    id: &str,
    role: PartRole,
    mirrored: bool,
    coat: &CoatAppearance,
    source: Option<(&ferracotta_core::ModularAttachment, &CreatureBlueprint)>,
    (scaled, is_painted): (bool, bool),
) -> Mesh {
    let blank = PartDesign::default();
    let design = source.map_or(&blank, |(a, _)| &a.design);
    let sculpt = source.filter(|_| design.source.is_some());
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
    if let Some((a, bp)) = sculpt.filter(|_| is_painted) {
        let masks = bp.design.paint_target(&mut baked, Some((a.id, mirrored)));
        painted_mesh(baked_mesh_to_bevy_mesh(&baked), &baked, &masks, coat.surface)
    } else {
        baked_mesh_to_bevy_mesh(&baked)
    }
}

fn jaw_key(att: &ferracotta_core::ModularAttachment, mirrored: bool, coat: &CoatAppearance) -> Key {
    let mut h = part_key(&att.part_id, att.role, coat, mirrored, &att.design);
    h.update(b"jaw");
    *h.finalize().as_bytes()
}

fn bake_jaw_mesh(att: &ferracotta_core::ModularAttachment, mirrored: bool, coat: &CoatAppearance) -> Option<Mesh> {
    let mut baked = ferracotta_core::mesher::bake_jaw(&att.part_id, coat)?;
    att.design.deform(&mut baked);
    if mirrored {
        baked = mirror_baked_mesh_x(&baked);
    }
    Some(baked_mesh_to_bevy_mesh(&baked))
}

fn limb_key(
    part: &ferracotta_core::ModularAttachment,
    chain: &LimbChain,
    joints: &[[f32; 3]],
    mirrored: bool,
    coat: &CoatAppearance,
) -> (Key, f32) {
    let id = &part.part_id;
    let scale = part.scale.iter().sum::<f32>() / 3.;
    let tip = part.design.tip_profile.as_deref().unwrap_or(id);
    // The full design carries tip_profile, which decides iris tinting.
    let mut digest = part_key(id, part.role, coat, false, &part.design);
    digest.update(tip.as_bytes());
    digest.update(&[(coat.surface == SurfaceTexture::SmoothSkin) as u8]);
    digest.update(&[(coat.pattern == ferracotta_core::CoatPattern::Mask) as u8, part.design.pigment.is_some() as u8]);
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
    (*digest.finalize().as_bytes(), scale)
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
            if remember(&mut self.bodies, key, mesh.clone(), BODY_CACHE_CAP) {
                self.generation = self.generation.wrapping_add(1);
            }
            return mesh;
        }
        self.body(bp, &SpineSdf::from_blueprint(bp), config, meshes, false).expect("synchronous body")
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn prewarm_busy(&self) -> bool {
        self.prewarm_field.is_some()
            || self.prewarm_fitted.is_some()
            || self.prewarm_batch.is_some()
            || !self.prewarm_ready.is_empty()
    }

    pub fn has_tier_prewarm_headroom(&self) -> bool {
        self.fields.len() + 4 < FIELD_CACHE_CAP && self.bodies.len() + 8 < BODY_CACHE_CAP
    }

    pub fn clear_prewarm(&mut self) {
        self.prewarm_field = None;
        self.prewarm_fitted = None;
        self.prewarm_batch = None;
        self.prewarm_ready.clear();
    }

    pub fn cached_accessory(
        &self,
        att: &ferracotta_core::ModularAttachment,
        bp: &CreatureBlueprint,
        mirrored: bool,
    ) -> Option<Handle<Mesh>> {
        let coat = att.coat(&bp.coat);
        let (key, _, _) = accessory_key(&att.part_id, att.role, mirrored, &coat, Some((att, bp)));
        self.parts.get(&key).cloned()
    }

    fn slot_cached(&self, slot: PrewarmSlot) -> bool {
        match slot {
            PrewarmSlot::Body(key) => self.bodies.contains_key(&key),
            PrewarmSlot::Limb(key) => self.limbs.contains_key(&key),
            PrewarmSlot::Part(key) => self.parts.contains_key(&key),
            PrewarmSlot::Jaw(key) => self.parts.contains_key(&key) || self.no_jaw.contains(&key),
            PrewarmSlot::Fitted(key) => self.fitted.contains_key(&key),
        }
    }

    fn can_cache(&self, slot: PrewarmSlot) -> bool {
        match slot {
            PrewarmSlot::Body(_) => self.bodies.len() + 1 < BODY_CACHE_CAP,
            PrewarmSlot::Limb(_) => self.limbs.len() + 1 < LIMB_CACHE_CAP,
            PrewarmSlot::Part(_) | PrewarmSlot::Jaw(_) => self.parts.len() + 1 < PART_CACHE_CAP,
            PrewarmSlot::Fitted(_) => self.fitted.len() + 1 < FITTED_CACHE_CAP,
        }
    }

    /// Schedule background baking for any uncached meshes of `(bp, config)` without
    /// altering live rigs, contending with Studio editor jobs, or evicting cached entries.
    pub fn prewarm_blueprint(
        &mut self,
        bp: &CreatureBlueprint,
        config: MeshConfig,
        catalog: &ferracotta_core::PartCatalog,
    ) -> PrewarmStatus {
        if self.prewarm_busy() {
            return PrewarmStatus::Busy;
        }
        let Some(pool) = bevy::tasks::AsyncComputeTaskPool::try_get() else {
            return PrewarmStatus::Skipped;
        };
        if bp.validate().is_err() {
            return PrewarmStatus::Skipped;
        }

        let mut scheduled = false;
        let mut waiting = false;
        let mut blocked_by_cap = false;
        let mut items = Vec::new();
        let mut seen = HashSet::new();
        let mut sdf: Option<SpineSdf> = None;
        let mut shared_bp: Option<Arc<CreatureBlueprint>> = None;
        let snapshot_bp = |slot: &mut Option<Arc<CreatureBlueprint>>| -> Arc<CreatureBlueprint> {
            slot.get_or_insert_with(|| {
                let mut cloned = bp.clone();
                cloned.variants = None;
                Arc::new(cloned)
            })
            .clone()
        };

        if !bp.design.regions.is_empty() {
            let key = bp.visual_digest();
            if !self.fitted.contains_key(&key) {
                if self.fitting.contains_key(&key) {
                    waiting = true;
                } else if self.can_cache(PrewarmSlot::Fitted(key)) {
                    let mut snapshot = bp.clone();
                    snapshot.variants = None;
                    self.prewarm_fitted = Some((key, pool.spawn(async move { fit_model(&snapshot) })));
                    scheduled = true;
                } else {
                    blocked_by_cap = true;
                }
            }
        } else {
            let field_sdf = sdf.get_or_insert_with(|| SpineSdf::from_blueprint(bp));
            let (geo, key, patches) = body_keys(bp, field_sdf, config);
            let slot = PrewarmSlot::Body(key);
            if !self.bodies.contains_key(&key) {
                if !self.can_cache(slot) {
                    blocked_by_cap = true;
                } else if let Some(field) = self.fields.get(&geo) {
                    if seen.insert(slot) {
                        items.push(PrewarmItem::Body {
                            key,
                            field: Box::new(field.clone()),
                            bp: snapshot_bp(&mut shared_bp),
                            patches,
                        });
                    }
                } else if self.jobs.contains_key(&geo) {
                    waiting = true;
                } else if self.fields.len() + 1 < FIELD_CACHE_CAP {
                    let snapshot = field_sdf.clone();
                    let source = bp.design.source.clone();
                    let bp_arc = snapshot_bp(&mut shared_bp);
                    self.prewarm_field = Some((
                        geo,
                        pool.spawn(async move {
                            let field = bake_field(&snapshot, source.as_deref(), config);
                            let mut painted = field.clone();
                            let mesh = finish_body_mesh(&mut painted, &bp_arc, &patches);
                            (field, key, mesh)
                        }),
                    ));
                    scheduled = true;
                } else {
                    blocked_by_cap = true;
                }
            }
        }

        if !bp.attachments.is_empty() {
            let field_sdf = sdf.get_or_insert_with(|| SpineSdf::from_blueprint(bp));
            let pose =
                ferracotta_core::solve_creature_pose(bp, ferracotta_core::AnimationActivity::Idle, 0.0, 0.0, 0.0);
            let mut limb_room = (LIMB_CACHE_CAP - 1).saturating_sub(self.limbs.len());
            let mut part_room = (PART_CACHE_CAP - 1).saturating_sub(self.parts.len());

            for att in &bp.attachments {
                if bp.design.region(att).is_some() {
                    continue;
                }
                let coat = att.coat(&bp.coat);
                if let Some(chain) = &att.limb_chain {
                    for limb in pose.limbs.iter().filter(|l| l.attachment_id == att.id) {
                        let (key, scale) = limb_key(att, chain, &limb.joints, limb.mirrored, &coat);
                        let slot = PrewarmSlot::Limb(key);
                        if !self.limbs.contains_key(&key) && seen.insert(slot) {
                            if limb_room > 0 {
                                limb_room -= 1;
                                items.push(PrewarmItem::Limb {
                                    key,
                                    part: Box::new(att.clone()),
                                    chain: Box::new(chain.clone()),
                                    joints: limb.joints.clone(),
                                    mirrored: limb.mirrored,
                                    scale,
                                    coat,
                                });
                            } else {
                                blocked_by_cap = true;
                            }
                        }
                    }
                    continue;
                }
                if catalog.get(&att.part_id).and_then(|d| d.external_asset.as_ref()).is_some() {
                    continue;
                }
                for pt in ferracotta_core::resolve_attachment_points(bp, field_sdf, &pose, att) {
                    let (key, scaled, is_painted) =
                        accessory_key(&att.part_id, att.role, pt.mirrored, &coat, Some((att, bp)));
                    let slot = PrewarmSlot::Part(key);
                    if !self.parts.contains_key(&key) && seen.insert(slot) {
                        if part_room > 0 {
                            part_room -= 1;
                            items.push(PrewarmItem::Part {
                                key,
                                id: att.part_id.clone(),
                                role: att.role,
                                mirrored: pt.mirrored,
                                coat,
                                source: Some((Box::new(att.clone()), snapshot_bp(&mut shared_bp))),
                                flags: (scaled, is_painted),
                            });
                        } else {
                            blocked_by_cap = true;
                        }
                    }
                    if att.role == PartRole::Mouth && att.design.source.is_none() {
                        let jkey = jaw_key(att, pt.mirrored, &coat);
                        let jslot = PrewarmSlot::Jaw(jkey);
                        if !self.parts.contains_key(&jkey) && !self.no_jaw.contains(&jkey) && seen.insert(jslot) {
                            if part_room > 0 {
                                part_room -= 1;
                                items.push(PrewarmItem::Jaw {
                                    key: jkey,
                                    att: Box::new(att.clone()),
                                    mirrored: pt.mirrored,
                                    coat,
                                });
                            } else {
                                blocked_by_cap = true;
                            }
                        }
                    }
                }
            }
        }

        if !items.is_empty() {
            self.prewarm_batch = Some(pool.spawn(async move {
                items
                    .into_iter()
                    .map(|item| match item {
                        PrewarmItem::Body { key, mut field, bp, patches } => {
                            (PrewarmSlot::Body(key), Some(finish_body_mesh(&mut field, &bp, &patches)))
                        }
                        PrewarmItem::Limb { key, part, chain, joints, mirrored, scale, coat } => {
                            let (baked, _) = bake_attached_limb(&part, &chain, &joints, mirrored, scale, &coat);
                            (PrewarmSlot::Limb(key), Some(baked_skin_to_mesh(&baked)))
                        }
                        PrewarmItem::Part { key, id, role, mirrored, coat, source, flags } => {
                            let src = source.as_ref().map(|(a, b)| (a.as_ref(), b.as_ref()));
                            (PrewarmSlot::Part(key), Some(bake_accessory_mesh(&id, role, mirrored, &coat, src, flags)))
                        }
                        PrewarmItem::Jaw { key, att, mirrored, coat } => {
                            (PrewarmSlot::Jaw(key), bake_jaw_mesh(&att, mirrored, &coat))
                        }
                    })
                    .collect()
            }));
            scheduled = true;
        }

        if scheduled {
            PrewarmStatus::Scheduled
        } else if waiting {
            PrewarmStatus::Busy
        } else if blocked_by_cap {
            PrewarmStatus::Skipped
        } else {
            PrewarmStatus::Ready
        }
    }

    /// Poll completed pre-warm tasks and upload at most `max_uploads` meshes into `Assets<Mesh>`.
    /// Never overwrites an existing cache handle and never triggers a cache clear.
    pub fn drain_prewarm(&mut self, meshes: &mut Assets<Mesh>, max_uploads: usize) -> usize {
        use bevy::tasks::{block_on, poll_once};
        if let Some((geo, mut task)) = self.prewarm_field.take() {
            if let Some((field, body_key, body_mesh)) = block_on(poll_once(&mut task)) {
                if !self.fields.contains_key(&geo) && self.fields.len() + 1 < FIELD_CACHE_CAP {
                    self.fields.insert(geo, field);
                    self.field_bakes += 1;
                }
                self.prewarm_ready.push_back((PrewarmSlot::Body(body_key), PrewarmPayload::Mesh(Box::new(body_mesh))));
            } else {
                self.prewarm_field = Some((geo, task));
            }
        }
        if let Some((key, mut task)) = self.prewarm_fitted.take() {
            if let Some(pieces) = block_on(poll_once(&mut task)) {
                self.prewarm_ready.push_back((PrewarmSlot::Fitted(key), PrewarmPayload::Fitted(pieces)));
            } else {
                self.prewarm_fitted = Some((key, task));
            }
        }
        if let Some(mut task) = self.prewarm_batch.take() {
            if let Some(results) = block_on(poll_once(&mut task)) {
                for (slot, maybe_mesh) in results {
                    match (slot, maybe_mesh) {
                        (PrewarmSlot::Jaw(key), None) => {
                            if self.no_jaw.len() >= NO_JAW_CACHE_CAP {
                                self.no_jaw.clear();
                            }
                            self.no_jaw.insert(key);
                        }
                        (slot, Some(mesh)) => {
                            self.prewarm_ready.push_back((slot, PrewarmPayload::Mesh(Box::new(mesh))));
                        }
                        (_, None) => {}
                    }
                }
            } else {
                self.prewarm_batch = Some(task);
            }
        }
        let mut uploaded = 0;
        while uploaded < max_uploads {
            let defer_fitted = uploaded > 0
                && matches!(
                    self.prewarm_ready.front(),
                    Some((_, PrewarmPayload::Fitted(pieces))) if uploaded + pieces.len().max(1) > max_uploads
                );
            if defer_fitted {
                break;
            }
            let Some((slot, payload)) = self.prewarm_ready.pop_front() else {
                break;
            };
            if self.slot_cached(slot) || !self.can_cache(slot) {
                continue;
            }
            match (slot, payload) {
                (PrewarmSlot::Body(key), PrewarmPayload::Mesh(mesh)) => {
                    self.bodies.insert(key, meshes.add(*mesh));
                    uploaded += 1;
                }
                (PrewarmSlot::Limb(key), PrewarmPayload::Mesh(mesh)) => {
                    self.limbs.insert(key, meshes.add(*mesh));
                    self.limb_bakes += 1;
                    uploaded += 1;
                }
                (PrewarmSlot::Part(key) | PrewarmSlot::Jaw(key), PrewarmPayload::Mesh(mesh)) => {
                    self.parts.insert(key, meshes.add(*mesh));
                    uploaded += 1;
                }
                (PrewarmSlot::Fitted(key), PrewarmPayload::Fitted(pieces)) => {
                    let count = pieces.len().max(1);
                    self.fitted.insert(key, install(pieces, meshes));
                    self.field_bakes += 1;
                    uploaded += count;
                }
                _ => {}
            }
        }
        uploaded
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
        if remember(&mut self.fitted, key, handles.clone(), FITTED_CACHE_CAP) {
            self.generation = self.generation.wrapping_add(1);
        }
        Some(handles)
    }

    pub(crate) fn finish_jobs(&mut self, meshes: &mut Assets<Mesh>) {
        use bevy::tasks::{block_on, poll_once};
        let mut cleared = false;
        let fitted = &mut self.fitted;
        self.fitting.retain(|key, task| {
            if let Some(pieces) = block_on(poll_once(task)) {
                cleared |= remember(fitted, *key, install(pieces, meshes), FITTED_CACHE_CAP);
                false
            } else {
                true
            }
        });
        let cache = &mut self.fields;
        self.jobs.retain(|key, task| {
            if let Some(field) = block_on(poll_once(task)) {
                cleared |= remember(cache, *key, field, FIELD_CACHE_CAP);
                false
            } else {
                true
            }
        });
        if cleared {
            self.generation = self.generation.wrapping_add(1);
        }
    }

    pub(crate) fn body(
        &mut self,
        bp: &CreatureBlueprint,
        sdf: &SpineSdf,
        config: MeshConfig,
        meshes: &mut Assets<Mesh>,
        defer: bool,
    ) -> Option<Handle<Mesh>> {
        let (geo, key, patches) = body_keys(bp, sdf, config);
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
            if remember(&mut self.fields, geo, field, FIELD_CACHE_CAP) {
                self.generation = self.generation.wrapping_add(1);
            }
        }
        let field = self.fields.get_mut(&geo)?;
        let mesh = finish_body_mesh(field, bp, &patches);
        let handle = meshes.add(mesh);
        if remember(&mut self.bodies, key, handle.clone(), BODY_CACHE_CAP) {
            self.generation = self.generation.wrapping_add(1);
        }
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
        let (key, scaled, is_painted) = accessory_key(id, role, mirrored, coat, source);
        if let Some(m) = self.parts.get(&key) {
            return m.clone();
        }
        let mesh = bake_accessory_mesh(id, role, mirrored, coat, source, (scaled, is_painted));
        let handle = meshes.add(mesh);
        if remember(&mut self.parts, key, handle.clone(), PART_CACHE_CAP) {
            self.generation = self.generation.wrapping_add(1);
        }
        handle
    }

    pub(crate) fn jaw(
        &mut self,
        att: &ferracotta_core::ModularAttachment,
        mirrored: bool,
        coat: &CoatAppearance,
        meshes: &mut Assets<Mesh>,
    ) -> Option<Handle<Mesh>> {
        let key = jaw_key(att, mirrored, coat);
        if let Some(m) = self.parts.get(&key) {
            return Some(m.clone());
        }
        if self.no_jaw.contains(&key) {
            return None;
        }
        let Some(mesh) = bake_jaw_mesh(att, mirrored, coat) else {
            if self.no_jaw.len() >= NO_JAW_CACHE_CAP {
                self.no_jaw.clear();
            }
            self.no_jaw.insert(key);
            return None;
        };
        let handle = meshes.add(mesh);
        if remember(&mut self.parts, key, handle.clone(), PART_CACHE_CAP) {
            self.generation = self.generation.wrapping_add(1);
        }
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
        let _ = remember(&mut self.lids, key, mesh.clone(), LID_CACHE_CAP);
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
        let (key, scale) = limb_key(part, chain, joints, mirrored, coat);
        if let Some(m) = self.limbs.get(&key) {
            return m.clone();
        }
        let (baked, _) = bake_attached_limb(part, chain, joints, mirrored, scale, coat);
        self.limb_bakes += 1;
        let handle = meshes.add(baked_skin_to_mesh(&baked));
        if remember(&mut self.limbs, key, handle.clone(), LIMB_CACHE_CAP) {
            self.generation = self.generation.wrapping_add(1);
        }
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
        self.no_jaw.clear();
        self.clear_prewarm();
        self.generation = self.generation.wrapping_add(1);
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

    #[test]
    fn prewarm_blueprint_populates_exact_cache_keys_and_guards_races_and_headroom() {
        use std::time::Duration;

        bevy::tasks::AsyncComputeTaskPool::get_or_init(bevy::tasks::TaskPool::default);
        let catalog = ferracotta_core::PartCatalog::starter_library();
        let config = MeshConfig::INTERACTIVE;
        let mut cache = CreatureMeshCache::default();
        let mut meshes = Assets::<Mesh>::default();

        let adult = CreatureBlueprint::preset_biped().generate_form(ferracotta_core::CreatureFormId::AdultMale);
        let mut ready = false;
        let mut max_uploads = 0;
        for _ in 0..400 {
            let uploaded = cache.drain_prewarm(&mut meshes, 2);
            max_uploads = max_uploads.max(uploaded);
            if !cache.prewarm_busy() && cache.prewarm_blueprint(&adult, config, &catalog) == PrewarmStatus::Ready {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ready, "prewarm must converge to Ready");
        assert!(max_uploads <= 2, "drain_prewarm uploaded {max_uploads} meshes in one frame");

        // Synchronous rig lookups must match every prewarmed key with zero new bakes or uploads.
        let meshes_warm = meshes.len();
        let fields_warm = cache.field_bakes;
        let limbs_warm = cache.limb_bakes;
        let sdf = SpineSdf::from_blueprint(&adult);
        let pose =
            ferracotta_core::solve_creature_pose(&adult, ferracotta_core::AnimationActivity::Idle, 0.0, 0.0, 0.0);
        assert!(cache.body(&adult, &sdf, config, &mut meshes, false).is_some());
        for att in &adult.attachments {
            let coat = att.coat(&adult.coat);
            if let Some(chain) = &att.limb_chain {
                for limb in pose.limbs.iter().filter(|l| l.attachment_id == att.id) {
                    let _ = cache.limb(att, chain, &limb.joints, limb.mirrored, &coat, &mut meshes);
                }
            } else {
                for pt in ferracotta_core::resolve_attachment_points(&adult, &sdf, &pose, att) {
                    let _ =
                        cache.accessory(&att.part_id, att.role, pt.mirrored, &coat, Some((att, &adult)), &mut meshes);
                    if att.role == PartRole::Mouth && att.design.source.is_none() {
                        let _ = cache.jaw(att, pt.mirrored, &coat, &mut meshes);
                    }
                }
            }
        }
        assert_eq!(meshes.len(), meshes_warm, "synchronous lookup allocated uncached meshes");
        assert_eq!(cache.field_bakes, fields_warm, "synchronous lookup rebaked SDF field");
        assert_eq!(cache.limb_bakes, limbs_warm, "synchronous lookup rebaked limb");

        // Sync-vs-async race: a synchronous body bake while prewarm is in flight keeps its handle.
        let mut coat_b = adult.clone();
        coat_b.coat.primary_rgb = [40, 120, 200];
        assert_eq!(cache.prewarm_blueprint(&coat_b, config, &catalog), PrewarmStatus::Scheduled);
        let sdf_b = SpineSdf::from_blueprint(&coat_b);
        let sync_body = cache.body(&coat_b, &sdf_b, config, &mut meshes, false).unwrap();
        for _ in 0..200 {
            cache.drain_prewarm(&mut meshes, 2);
            if !cache.prewarm_busy() {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.body(&coat_b, &sdf_b, config, &mut meshes, false), Some(sync_body));

        // Explicit cancellation drops pending prewarm work cleanly.
        let mut coat_c = adult.clone();
        coat_c.coat.primary_rgb = [210, 80, 90];
        assert_eq!(cache.prewarm_blueprint(&coat_c, config, &catalog), PrewarmStatus::Scheduled);
        cache.clear_prewarm();
        assert!(!cache.prewarm_busy());
        assert_eq!(cache.drain_prewarm(&mut meshes, 2), 0);

        // Headroom guard: prewarm never clears or evicts existing body entries when near capacity.
        let dummy = meshes.add(Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default()));
        let mut filler = 1u8;
        while cache.bodies.len() + 1 < BODY_CACHE_CAP {
            let mut key = [0u8; 32];
            key[0] = filler;
            key[1] = 0xAA;
            filler = filler.wrapping_add(1);
            cache.bodies.insert(key, dummy.clone());
        }
        let gen_before = cache.generation();
        let mut coat_d = adult.clone();
        coat_d.coat.primary_rgb = [90, 200, 110];
        let mut status = PrewarmStatus::Busy;
        for _ in 0..200 {
            cache.drain_prewarm(&mut meshes, 2);
            if !cache.prewarm_busy() {
                status = cache.prewarm_blueprint(&coat_d, config, &catalog);
                if matches!(status, PrewarmStatus::Ready | PrewarmStatus::Skipped) {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(status, PrewarmStatus::Skipped);
        assert_eq!(cache.bodies.len(), BODY_CACHE_CAP - 1);
        assert_eq!(cache.generation(), gen_before);
    }
}
