//! The stand follows the rendered silhouette, even while a drag holds the
//! torso still. A wrist joint is not a fingertip. Test the actual surface,
//! rejecting spans wholly above the floor with cached bind-space bounds.
use super::*;
use bevy::mesh::{skinning::SkinnedMesh, Indices, VertexAttributeValues};
use std::collections::HashMap;

const SPAN: usize = 96;
const _: () = assert!(SPAN <= u128::BITS as usize);

struct Span {
    lo: Vec3,
    hi: Vec3,
    bones: Vec<u16>,
    used: u128,
}

type Weights<'a> = (&'a [[u16; 4]], &'a [[f32; 4]]);

impl Span {
    fn build(points: &[[f32; 3]], skin: Option<Weights>, indices: Option<&Indices>) -> Vec<Self> {
        let mut masks = vec![u128::MAX; points.len().div_ceil(SPAN)];
        if let Some(indices) = indices {
            masks.fill(0);
            for i in indices.iter() {
                if let Some(mask) = masks.get_mut(i / SPAN) {
                    *mask |= 1 << (i % SPAN);
                }
            }
        }
        points
            .chunks(SPAN)
            .enumerate()
            .map(|(k, chunk)| {
                let mut span = Self { lo: Vec3::INFINITY, hi: Vec3::NEG_INFINITY, bones: Vec::new(), used: masks[k] };
                for (j, &point) in chunk.iter().enumerate() {
                    if !span.contains(j) {
                        continue;
                    }
                    let p = Vec3::from_array(point);
                    span.lo = span.lo.min(p);
                    span.hi = span.hi.max(p);
                    if let Some((ids, weights)) = skin {
                        let i = k * SPAN + j;
                        for (&id, w) in ids[i].iter().zip(weights[i]) {
                            if w > 0. && !span.bones.contains(&id) {
                                span.bones.push(id);
                            }
                        }
                    }
                }
                span
            })
            .collect()
    }

    fn contains(&self, j: usize) -> bool {
        self.used & (1 << j) != 0
    }

    fn below(&self, row: Vec4, floor: f32) -> bool {
        if self.used == 0 {
            return false;
        }
        let min = Vec3::select(row.truncate().cmplt(Vec3::ZERO), self.hi, self.lo);
        row.dot(min.extend(1.)) < floor
    }
}

// Ferracotta uses identity inverse binds. Reject distant spans using only
// the vertical rows, without copying or modifying a mesh on animation.
fn lowest(spans: &[Span], points: &[[f32; 3]], skin: Option<Weights>, rows: &[Vec4], mut floor: f32) -> f32 {
    for (k, (span, chunk)) in spans.iter().zip(points.chunks(SPAN)).enumerate() {
        if let Some((ids, weights)) = skin {
            // A convex blend of bones above the stand cannot cross it.
            if !span.bones.iter().any(|&id| span.below(rows[id as usize], floor)) {
                continue;
            }
            for (j, &point) in chunk.iter().enumerate() {
                if !span.contains(j) {
                    continue;
                }
                let p = Vec3::from_array(point).extend(1.);
                let i = k * SPAN + j;
                let mut y = 0.;
                for (&id, w) in ids[i].iter().zip(weights[i]) {
                    if w > 0. {
                        y += rows[id as usize].dot(p) * w;
                    }
                }
                floor = floor.min(y);
            }
        } else if span.below(rows[0], floor) {
            for (j, &point) in chunk.iter().enumerate() {
                if span.contains(j) {
                    floor = floor.min(rows[0].dot(Vec3::from_array(point).extend(1.)));
                }
            }
        }
    }
    floor
}

fn footprints(
    patches: &mut Vec<contact::Footprint>,
    spans: &[Span],
    points: &[[f32; 3]],
    (ids, weights): Weights,
    rows: &[Vec4],
    matrices: &[Mat4],
    floor: f32,
) {
    patches.resize_with(matrices.len(), Default::default);
    let cutoff = floor + contact::Footprint::REACH;
    for (k, (span, chunk)) in spans.iter().zip(points.chunks(SPAN)).enumerate() {
        if !span.bones.iter().any(|&id| span.below(rows[id as usize], cutoff)) {
            continue;
        }
        for (j, &point) in chunk.iter().enumerate() {
            if !span.contains(j) {
                continue;
            }
            let p = Vec3::from_array(point);
            let i = k * SPAN + j;
            let mut at = Vec3::ZERO;
            let mut strongest = (0, 0.);
            for (&id, w) in ids[i].iter().zip(weights[i]) {
                if w > 0. {
                    at += matrices[id as usize].transform_point3(p) * w;
                    if w > strongest.1 {
                        strongest = (id as usize, w);
                    }
                }
            }
            if at.y < cutoff && strongest.1 > 0. {
                patches[strongest.0].sample(at, floor);
            }
        }
    }
}

#[derive(Default)]
pub(in crate::editor) struct Bounds(HashMap<AssetId<Mesh>, Vec<Span>>);

type SubjectFilter = (With<StudioCreatureRoot>, Without<Stage>);
type SurfaceFilter = (Or<(With<CreatureBodyMesh>, With<CreatureAttachmentMesh>)>, Without<Stage>);
type Surface<'a> = (Entity, &'a Mesh3d, &'a ChildOf, &'a Transform, Option<&'a SkinnedMesh>);

/// Keep a legless spine lifted at its authored height while sculpting or
/// painting so players can orbit underneath and attach legs cleanly.
pub(in crate::editor) fn sync_spine_lift(
    state: Res<StudioState>,
    mut subject: Query<
        (&CreatureBlueprintComponent, &mut CreatureAnimationDriver, Option<&crate::runtime::PlacementPreview>),
        With<StudioCreatureRoot>,
    >,
) {
    let Ok((bp, mut driver, preview)) = subject.single_mut() else { return };
    let active = preview.map_or(&bp.blueprint, |p| p.0.as_ref());
    let legless = !active.attachments.iter().any(|a| a.role == ferracotta_core::PartRole::LocomotionLimb);
    // A bound mesh can contain all four legs. The old construction spine no
    // longer describes its underside once the pieces have been captured.
    let lift = if state.active_tab != StudioTab::TestDrive && legless && active.design.source.is_none() {
        match &active.core {
            ferracotta_core::BodyCore::SdfSpine { nodes, .. } => nodes
                .iter()
                .map(|n| n.position[1] - n.radius * n.stretch[1])
                .fold(f32::INFINITY, f32::min)
                .clamp(0.0, 2.5),
            _ => 0.0,
        }
    } else {
        0.0
    };
    if lift.is_finite() && (driver.ground_y - lift).abs() > 1e-5 {
        driver.ground_y = lift;
    }
}

pub(in crate::editor) fn seat(
    mut cache: Local<Bounds>,
    subject: Query<
        (&crate::CreatureVisualRig, &Transform, &CreatureAnimationDriver, &CreatureBlueprintComponent),
        SubjectFilter,
    >,
    pieces: Query<Surface, SurfaceFilter>,
    transforms: Query<&Transform, Without<Stage>>,
    meshes: Res<Assets<Mesh>>,
    mut stage: Query<(&Stage, &mut Transform, &Visibility)>,
    mut contacts: Query<&mut contact::Contacts>,
) {
    let Ok((rig, parent, driver, bp)) = subject.single() else { return };
    let mut pool = contacts.single_mut().ok();
    if let Some(pool) = &mut pool {
        pool.skin.clear();
    }
    if stage.iter().all(|(_, _, v)| *v == Visibility::Hidden) {
        return;
    }
    let Ok(root) = transforms.get(rig.root) else { return };
    let model = parent.to_matrix() * root.to_matrix();
    // Settle short hooves as well as long claws. Keep actual jumps, dances
    // and lifted legless spines airborne instead of carrying the plinth up.
    let mut floor = if parent.translation.y > 0. || driver.ground_y > 0.005 { 0. } else { f32::INFINITY };
    let mut rows = Vec::new();
    let mut matrices = Vec::new();
    if cache.0.len() > 128 {
        cache.0.retain(|id, _| meshes.contains(*id));
    }
    'meshes: for (entity, handle, owner, tf, skin) in &pieces {
        if owner.parent() != rig.root {
            continue;
        }
        let Some(mesh) = meshes.get(handle) else { continue };
        let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { continue };
        rows.clear();
        matrices.clear();
        let capture = entity == rig.body_entity && bp.blueprint.design.rig.is_some() && pool.is_some();
        let weights = if let (
            Some(skin),
            Some(VertexAttributeValues::Uint16x4(ids)),
            Some(VertexAttributeValues::Float32x4(weights)),
        ) =
            (skin, mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX), mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT))
        {
            let basis = model * tf.to_matrix();
            for joint in &skin.joints {
                let Ok(bone) = transforms.get(*joint) else { continue 'meshes };
                let matrix = basis * bone.to_matrix();
                rows.push(matrix.row(1));
                if capture {
                    matrices.push(matrix);
                }
            }
            Some((ids.as_slice(), weights.as_slice()))
        } else {
            rows.push((model * tf.to_matrix()).row(1));
            None
        };
        let spans = cache.0.entry(handle.id()).or_insert_with(|| Span::build(points, weights, mesh.indices()));
        floor = lowest(spans, points, weights, &rows, floor);
        if let (true, Some(pool), Some(skin)) = (capture, &mut pool, weights) {
            footprints(&mut pool.skin, spans, points, skin, &rows, &matrices, floor);
        }
    }
    if !floor.is_finite() {
        return;
    }
    for (base, mut tf, _) in &mut stage {
        let y = base.0 + floor;
        if tf.translation.y != y {
            tf.translation.y = y;
        }
    }
}

#[test]
fn rigid_and_weighted_extremities_set_the_stand_height() {
    let mut points = vec![[0., 0.1, 0.]; SPAN + 1];
    points[SPAN] = [0.4, -0.2, 0.];
    let rigid = Span::build(&points, None, None);
    assert!((lowest(&rigid, &points, None, &[Vec4::Y], 0.) + 0.2).abs() < 1e-5);
    let mut ids = vec![[0; 4]; points.len()];
    ids[SPAN] = [1, 0, 0, 0];
    let mut weights = vec![[1., 0., 0., 0.]; points.len()];
    weights[SPAN] = [0.75, 0.25, 0., 0.];
    let skin = Some((ids.as_slice(), weights.as_slice()));
    let spans = Span::build(&points, skin, None);
    let rows = [Vec4::Y, Vec4::new(-1., 0., 0., -0.2)];
    assert!((lowest(&spans, &points, skin, &rows, 0.) + 0.5).abs() < 1e-5);
    assert_eq!(lowest(&spans, &points, skin, &rows, -0.7), -0.7);
    assert_eq!(lowest(&rigid, &points, None, &[Vec4::Y + Vec4::W], 0.), 0.);
    let only_face = Indices::U16(vec![0, 1, 2]);
    for weights in [None, skin] {
        let visible = Span::build(&points, weights, Some(&only_face));
        assert_eq!(lowest(&visible, &points, weights, &rows, 1.), 0.1);
    }
}

#[test]
fn stand_keeps_every_posed_vertex_above_it_during_a_downward_hold_and_release() {
    use bevy::{asset::AssetPlugin, mesh::skinning::SkinnedMeshInverseBindposes};
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<Mesh>()
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<Shader>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .add_plugins(crate::FerracottaRuntimePlugin { mesh_config: ferracotta_core::MeshConfig::INTERACTIVE })
        .add_systems(
            PostUpdate,
            seat.after(crate::FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
        );
    let actor = app
        .world_mut()
        .spawn((
            StudioCreatureRoot,
            CreatureBlueprintComponent::new(CreatureBlueprint::preset_biped()),
            CreatureAnimationDriver { paused: true, ..default() },
            crate::RenderTier::Near,
        ))
        .id();
    let top = app.world_mut().spawn((Stage(0.), Transform::IDENTITY, Visibility::Inherited)).id();
    let rim = app.world_mut().spawn((Stage(-0.048), Transform::from_xyz(0., -0.048, 0.), Visibility::Inherited)).id();
    for y in [0., -0.12, -0.47, -0.2, 0.31, 0.] {
        app.world_mut().get_mut::<Transform>(actor).unwrap().translation.y = y;
        app.update();
        let w = app.world_mut();
        let root = w.get::<crate::CreatureVisualRig>(actor).unwrap().root;
        let mut pieces =
            w.query_filtered::<(&Mesh3d, &ChildOf, &GlobalTransform, Option<&SkinnedMesh>), SurfaceFilter>();
        let mut lowest = f32::INFINITY;
        for (handle, parent, tf, skin) in pieces.iter(w) {
            if parent.parent() != root {
                continue;
            }
            let mesh = w.resource::<Assets<Mesh>>().get(handle).unwrap();
            let Some(VertexAttributeValues::Float32x3(points)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
                panic!()
            };
            if let Some(skin) = skin {
                let Some(VertexAttributeValues::Uint16x4(ids)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_INDEX) else {
                    panic!()
                };
                let Some(VertexAttributeValues::Float32x4(weights)) = mesh.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)
                else {
                    panic!()
                };
                for ((point, ids), weights) in points.iter().zip(ids).zip(weights) {
                    let mut p = Vec3::ZERO;
                    for (&bone, &weight) in ids.iter().zip(weights) {
                        if weight > 0. {
                            let bind = w.get::<GlobalTransform>(skin.joints[bone as usize]).unwrap();
                            p += bind.transform_point(Vec3::from_array(*point)) * weight;
                        }
                    }
                    lowest = lowest.min(p.y);
                }
            } else {
                for &p in points {
                    lowest = lowest.min(tf.transform_point(Vec3::from_array(p)).y);
                }
            }
        }
        let stand = w.get::<Transform>(top).unwrap().translation.y;
        let contact = if y > 0. { lowest.min(0.) } else { lowest };
        assert!((stand - contact).abs() < 1e-5, "Stand {stand}, lowest vertex {lowest}");
        assert!((stand - w.get::<Transform>(rim).unwrap().translation.y - 0.048).abs() < 1e-5);
        if y > 0. {
            assert_eq!(stand, 0.);
        } else if y == 0. {
            assert!(stand > -0.025);
        } else {
            assert!(stand < y + 0.025);
        }
    }
}

#[test]
fn lifting_a_legless_spine_floats_the_torso_above_a_stationary_stand() {
    use bevy::{asset::AssetPlugin, mesh::skinning::SkinnedMeshInverseBindposes};
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<Mesh>()
        .init_asset::<SkinnedMeshInverseBindposes>()
        .init_asset::<Shader>()
        .init_asset::<StandardMaterial>()
        .init_asset::<Image>()
        .insert_resource(StudioState::initial(std::env::temp_dir().join("floor_lift.json")))
        .add_plugins(crate::FerracottaRuntimePlugin { mesh_config: ferracotta_core::MeshConfig::INTERACTIVE })
        .add_systems(
            PostUpdate,
            (
                sync_spine_lift.before(crate::FerracottaPresentation),
                seat.after(crate::FerracottaPresentation).before(bevy::transform::TransformSystems::Propagate),
            ),
        );
    let mut bp = CreatureBlueprint::preset_blank();
    if let ferracotta_core::BodyCore::SdfSpine { nodes, .. } = &mut bp.core {
        for n in nodes {
            n.position[1] += 0.65;
        }
    }
    let actor = app
        .world_mut()
        .spawn((
            StudioCreatureRoot,
            CreatureBlueprintComponent::new(bp.clone()),
            CreatureAnimationDriver { paused: true, ..default() },
            crate::RenderTier::Near,
        ))
        .id();
    let top = app.world_mut().spawn((Stage(0.), Transform::IDENTITY, Visibility::Inherited)).id();
    app.update();
    let w = app.world();
    let driver = w.get::<CreatureAnimationDriver>(actor).unwrap();
    assert!(driver.ground_y > 0.60, "expected lifted legless spine ground_y > 0.60, got {}", driver.ground_y);
    assert_eq!(w.get::<Transform>(top).unwrap().translation.y, 0.0, "stand should stay at y = 0");

    // Switching to Test Drive grounds the legless creature back onto the arena floor.
    let tab = app.world().resource::<StudioState>().active_tab;
    app.world_mut().resource_mut::<StudioState>().active_tab = StudioTab::TestDrive;
    app.update();
    let driver = app.world().get::<CreatureAnimationDriver>(actor).unwrap();
    assert_eq!(driver.ground_y, 0.0);

    // Binding preserves the construction spine, but the actual clay now sets
    // the floor. Return to the original tab to exercise this independently.
    ferracotta_core::rig::apply(&mut bp, &ferracotta_core::rig::Change::Bind { body_only: false }).unwrap();
    assert!(bp.attachments.is_empty());
    app.world_mut().resource_mut::<StudioState>().active_tab = tab;
    app.world_mut().entity_mut(actor).insert(CreatureBlueprintComponent::new(bp));
    app.update();
    let driver = app.world().get::<CreatureAnimationDriver>(actor).unwrap();
    assert_eq!(driver.ground_y, 0.0, "the bound clay should sit on the stand");
}
