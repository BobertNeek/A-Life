//! Rest-space shape key for the mother's existing skinned coat.
use super::*;
use bevy::{
    asset::{AssetId, RenderAssetUsages},
    mesh::{
        morph::{MeshMorphWeights, MorphAttributes, MorphTargetImage},
        skinning::SkinnedMesh,
        VertexAttributeValues,
    },
};

pub(super) fn install(app: &mut App) {
    app.add_systems(PostUpdate, apply.after(bevy::app::AnimationSystems));
    app.add_systems(
        PostUpdate,
        clear_paws.after(bevy::app::AnimationSystems).before(bevy::transform::TransformSystems::Propagate),
    );
}

#[derive(Component)]
pub(super) struct Shoulder {
    root: Entity,
    side: f32,
    previous: Option<(Quat, Quat)>,
}

impl Shoulder {
    pub(super) fn named(root: Entity, name: &str) -> Option<Self> {
        let side = match name {
            "UpperArm.L" => 1.0,
            "UpperArm.R" => -1.0,
            _ => return None,
        };
        Some(Self { root, side, previous: None })
    }
}

fn clear_paws(
    roots: Query<&HearthlingVisual>,
    parents: Query<(&Name, &Transform), Without<Shoulder>>,
    mut arms: Query<(&mut Transform, &ChildOf, &mut Shoulder)>,
) {
    for (mut arm, parent, mut shoulder) in &mut arms {
        let Ok(visual) = roots.get(shoulder.root) else { continue };
        if visual.gestation == 0.0 && shoulder.previous.is_none() {
            continue;
        }
        let sampled = shoulder
            .previous
            .take()
            .filter(|&(_, applied)| applied == arm.rotation)
            .map_or(arm.rotation, |(orig, _)| orig);
        arm.rotation = sampled;
        if visual.gestation == 0.0 || visual.carrying {
            continue;
        }
        let clavicle = match parents.get(parent.parent()) {
            Ok((name, t)) if name.starts_with("Clavicle.") => t.rotation,
            _ => Quat::IDENTITY,
        };
        let dir = clavicle * sampled * Vec3::NEG_Z;
        let hanging = ((dir.z - 0.25) / 0.30).clamp(0., 1.) * ((0.44 - dir.y) / 0.22).clamp(0., 1.);
        if hanging > 0.0 {
            let rot = Quat::from_scaled_axis(Vec3::new(-0.22, 0.16 * shoulder.side, 0.0) * hanging * visual.gestation);
            arm.rotation = clavicle.inverse() * rot * clavicle * sampled;
            shoulder.previous = Some((sampled, arm.rotation));
        }
    }
}

pub(super) fn accepts(name: &str) -> bool {
    fur::role(name).is_some()
}

#[derive(Component)]
pub(super) struct Body {
    root: Entity,
    original: Option<Handle<Mesh>>,
}
impl Body {
    pub(super) fn new(root: Entity) -> Self {
        Self { root, original: None }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply(
    mut commands: Commands,
    roots: Query<&HearthlingVisual>,
    names: Query<&Name>,
    mut bodies: Query<(Entity, &mut Body, &mut Mesh3d, &SkinnedMesh, Option<&mut MeshMorphWeights>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut targets: Local<BTreeMap<AssetId<Mesh>, Handle<Mesh>>>,
) {
    for (entity, mut body, mut mesh, skin, weights) in &mut bodies {
        let Ok(visual) = roots.get(body.root) else { continue };
        let amount = visual.gestation.clamp(0.0, 1.0);
        if body.original.is_some() {
            if amount == 0.0 {
                mesh.0 = body.original.take().unwrap();
                commands.entity(entity).remove::<MeshMorphWeights>();
            } else if let Some(mut w) = weights {
                if w.weights()[0] != amount {
                    w.weights_mut()[0] = amount;
                }
            }
            continue;
        }
        if amount == 0.0 || weights.is_some() {
            continue;
        }
        let target = if let Some(target) = targets.get(&mesh.id()) {
            target.clone()
        } else {
            let Some(source) = meshes.get(&mesh.0) else { continue };
            let torso: Vec<_> = skin
                .joints
                .iter()
                .map(|&j| {
                    names.get(j).is_ok_and(|n| {
                        matches!(n.as_str(), "Pelvis" | "Spine" | "Chest") || n.starts_with("Fur.Chest.")
                    })
                })
                .collect();
            let Some(built) = build(source, &torso, &mut images) else { continue };
            let handle = meshes.add(built);
            targets.insert(mesh.id(), handle.clone());
            handle
        };
        body.original = Some(std::mem::replace(&mut mesh.0, target));
        commands.entity(entity).insert(MeshMorphWeights::new(vec![amount]).expect("one pregnancy shape key"));
    }
}

fn displacement(p: Vec3) -> Vec3 {
    let h = (p.y - 0.299) / 0.192;
    let arch = (1.0 - h * h).max(0.0);
    let rounded = arch * arch * (1.0 + 1.15 * (1.0 - arch));
    let side = (p.x / 0.160).powi(2).min(1.0);
    let taper = (1.0 - side).powi(2) * (1.0 + side);
    let t = ((p.z + 0.040) / 0.195).clamp(0.0, 1.0);
    Vec3::new(0.20 * p.x, 0.18 * (p.y - 0.312), 0.094) * (rounded * taper * t * t * (3.0 - 2.0 * t))
}

fn morph(p: Vec3, normal: Vec3, tangent: Vec3, influence: f32) -> MorphAttributes {
    let offset = displacement(p) * influence;
    if offset == Vec3::ZERO {
        return MorphAttributes::default();
    }
    let axis = |v: Vec3| v + (displacement(p + v * 0.0005) - displacement(p - v * 0.0005)) * (influence / 0.001);
    let j = Mat3::from_cols(axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z));
    MorphAttributes::new(
        offset,
        (j.inverse().transpose() * normal).normalize_or_zero() - normal,
        (j * tangent).normalize_or_zero() - tangent,
    )
}

fn build(source: &Mesh, torso: &[bool], images: &mut Assets<Image>) -> Option<Mesh> {
    if source.try_has_morph_targets().ok()? {
        return None;
    }
    let positions = source.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
    let normals = source.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
    let VertexAttributeValues::Uint16x4(joints) = source.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)? else { return None };
    let VertexAttributeValues::Float32x4(weights) = source.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)? else {
        return None;
    };
    let tangents = match source.attribute(Mesh::ATTRIBUTE_TANGENT) {
        Some(VertexAttributeValues::Float32x4(v)) => Some(v),
        _ => None,
    };
    let offsets = positions.iter().enumerate().map(|(i, &p)| {
        let influence = joints[i].iter().zip(weights[i]).filter(|(j, _)| torso[usize::from(**j)]).map(|(_, w)| w).sum();
        morph(
            p.into(),
            normals[i].into(),
            tangents.map_or(Vec3::ZERO, |t| Vec4::from_array(t[i]).truncate()),
            influence,
        )
    });
    let image =
        MorphTargetImage::new(std::iter::once(offsets), positions.len(), RenderAssetUsages::RENDER_WORLD).ok()?;
    Some(source.clone().with_morph_targets(images.add(image.0)))
}

#[cfg(test)]
#[test]
fn pregnancy_morph_shares_shape_restores_original_and_clears_paws() {
    let mut app = App::new();
    app.init_resource::<Assets<Mesh>>().init_resource::<Assets<Image>>();
    install(&mut app);
    let world = app.world_mut();
    let belly = world.spawn(Name::new("Pelvis")).id();
    let paw = world.spawn(Name::new("Palm.R")).id();
    let skin = SkinnedMesh { joints: vec![belly, paw], ..default() };
    let mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., 0.285, 0.170]; 3])
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3])
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_JOINT_INDEX,
            VertexAttributeValues::Uint16x4(vec![[0; 4], [1; 4], [0; 4]]),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, vec![[1., 0., 0., 0.]; 3]);
    let original = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let [(mother, early), (late_root, late), (_, other)] = [0.25, 1.0, 0.0].map(|amount| {
        let mut visual = HearthlingVisual::new(CreatureAppearanceGenome::default());
        visual.gestation = amount;
        let root = world.spawn(visual).id();
        let child = world.spawn((Body::new(root), Mesh3d(original.clone()), skin.clone())).id();
        (root, child)
    });
    let chest = world.spawn((Name::new("Chest"), Transform::IDENTITY)).id();
    let down = Quat::from_rotation_x(std::f32::consts::PI);
    let arm = world
        .spawn((Shoulder::named(late_root, "UpperArm.L").unwrap(), ChildOf(chest), Transform::from_rotation(down)))
        .id();
    app.update();
    let adjusted = app.world().get::<Transform>(arm).unwrap().rotation;
    assert!((adjusted * Vec3::NEG_Z).x > 0.);
    app.update();
    assert_eq!(app.world().get::<Transform>(arm).unwrap().rotation, adjusted);
    app.world_mut().get_mut::<HearthlingVisual>(late_root).unwrap().carrying = true;
    app.update();
    assert_eq!(app.world().get::<Transform>(arm).unwrap().rotation, down);
    app.world_mut().get_mut::<HearthlingVisual>(late_root).unwrap().carrying = false;
    let reaching = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    app.world_mut().get_mut::<Transform>(arm).unwrap().rotation = reaching;
    app.update();
    assert_eq!(app.world().get::<Transform>(arm).unwrap().rotation, reaching);

    let world = app.world_mut();
    let handle = |e| world.get::<Mesh3d>(e).unwrap().0.clone();
    assert!(handle(early) == handle(late) && handle(early) != original && handle(other) == original);
    assert_eq!(world.get::<MeshMorphWeights>(early).unwrap().weights(), &[0.25]);
    assert_eq!(world.get::<MeshMorphWeights>(late).unwrap().weights(), &[1.0]);
    let target = world.resource::<Assets<Mesh>>().get(&handle(early)).unwrap().morph_targets().unwrap();
    let bytes = world.resource::<Assets<Image>>().get(target).unwrap().data.as_ref().unwrap();
    assert!(f32::from_ne_bytes(bytes[8..12].try_into().unwrap()) > 0.09 && bytes[36..72].iter().all(|&b| b == 0));
    world.get_mut::<HearthlingVisual>(mother).unwrap().gestation = 0.0;
    app.update();
    assert!(
        app.world().get::<Mesh3d>(early).unwrap().0 == original && app.world().get::<MeshMorphWeights>(early).is_none()
    );
    assert_eq!(app.world().get::<MeshMorphWeights>(late).unwrap().weights(), &[1.0]);
}
