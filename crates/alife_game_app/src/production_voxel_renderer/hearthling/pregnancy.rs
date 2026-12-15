//! A rest-space shape key for the mother's existing skinned coat. Each source
//! primitive gets one shared target on first use. Only its weight is per actor.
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
        clear_paws
            .after(bevy::app::AnimationSystems)
            .before(bevy::transform::TransformSystems::Propagate),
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
        Some(Self {
            root,
            side,
            previous: None,
        })
    }
}

fn clear_paws(
    roots: Query<&HearthlingVisual>,
    parents: Query<(&Name, &Transform), Without<Shoulder>>,
    mut arms: Query<(&mut Transform, &ChildOf, &mut Shoulder)>,
) {
    for (mut arm, parent, mut shoulder) in &mut arms {
        let Ok(visual) = roots.get(shoulder.root) else {
            continue;
        };
        if visual.gestation == 0.0 && shoulder.previous.is_none() {
            continue;
        }
        // A paused or newly spawned rig can retain our last output between samples.
        let sampled = shoulder
            .previous
            .take()
            .filter(|&(_, applied)| applied == arm.rotation)
            .map_or(arm.rotation, |(original, _)| original);
        arm.rotation = sampled;
        if visual.gestation == 0.0 || visual.carrying {
            continue;
        }
        // The distance rigs parent the upper arm directly to the chest.
        let clavicle = match parents.get(parent.parent()) {
            Ok((name, t)) if name.starts_with("Clavicle.") => t.rotation,
            _ => Quat::IDENTITY,
        };
        // In chest space +Z is down and +Y is forward. Ease out as an arm
        // reaches up or forwards so eating and picking up retain their grip.
        let direction = clavicle * sampled * Vec3::NEG_Z;
        let hanging = ((direction.z - 0.25) / 0.30).clamp(0., 1.)
            * ((0.44 - direction.y) / 0.22).clamp(0., 1.);
        if hanging > 0.0 {
            let opening = Vec3::new(-0.22, 0.16 * shoulder.side, 0.0);
            let rotation = Quat::from_scaled_axis(opening * hanging * visual.gestation);
            arm.rotation = clavicle.inverse() * rotation * clavicle * sampled;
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
        Self {
            root,
            original: None,
        }
    }
}

fn apply(
    mut commands: Commands,
    roots: Query<&HearthlingVisual>,
    names: Query<&Name>,
    mut bodies: Query<(
        Entity,
        &mut Body,
        &mut Mesh3d,
        &SkinnedMesh,
        Option<&mut MeshMorphWeights>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut targets: Local<BTreeMap<AssetId<Mesh>, Handle<Mesh>>>,
) {
    for (entity, mut body, mut mesh, skin, weights) in &mut bodies {
        let Ok(visual) = roots.get(body.root) else {
            continue;
        };
        let amount = visual.gestation.clamp(0.0, 1.0);
        if body.original.is_some() {
            if amount == 0.0 {
                // Return to the unmodified shared primitive, including its
                // cheaper non-morphing shader, immediately after laying.
                mesh.0 = body.original.take().unwrap();
                commands.entity(entity).remove::<MeshMorphWeights>();
            } else if let Some(mut weights) = weights {
                if weights.weights()[0] != amount {
                    weights.weights_mut()[0] = amount;
                }
            }
            continue;
        }
        // Eyelids share the coat material but have their own two blink keys.
        if amount == 0.0 || weights.is_some() {
            continue;
        }
        let target = if let Some(target) = targets.get(&mesh.id()) {
            target.clone()
        } else {
            let Some(source) = meshes.get(&mesh.0) else {
                continue;
            };
            let torso: Vec<_> = skin
                .joints
                .iter()
                .map(|&joint| {
                    names.get(joint).is_ok_and(|name| {
                        matches!(name.as_str(), "Pelvis" | "Spine" | "Chest")
                            || name.starts_with("Fur.Chest.")
                    })
                })
                .collect();
            let Some(target) = build(source, &torso, &mut images) else {
                continue;
            };
            let target = meshes.add(target);
            targets.insert(mesh.id(), target.clone());
            target
        };
        body.original = Some(std::mem::replace(&mut mesh.0, target));
        commands
            .entity(entity)
            .insert(MeshMorphWeights::new(vec![amount]).expect("one pregnancy shape key"));
    }
}

// Coordinates in the one-metre GLB, +Y up and +Z towards the muzzle. Round
// the lower abdomen between the pelvis and breastbone. The back stays put.
fn displacement(p: Vec3) -> Vec3 {
    let height = (p.y - 0.299) / 0.192;
    let arch = (1.0 - height * height).max(0.0);
    let rounded = arch * arch * (1.0 + 1.15 * (1.0 - arch));
    // Ease to zero above the legs. Even the upper thigh seam has some
    // pelvis weight and would otherwise form points as the stride opens.
    let side = (p.x / 0.160).powi(2).min(1.0);
    let taper = (1.0 - side).powi(2) * (1.0 + side);
    let t = ((p.z + 0.040) / 0.195).clamp(0.0, 1.0);
    let front = t * t * (3.0 - 2.0 * t);
    Vec3::new(0.20 * p.x, 0.18 * (p.y - 0.312), 0.094) * (rounded * taper * front)
}

fn morph(p: Vec3, normal: Vec3, tangent: Vec3, influence: f32) -> MorphAttributes {
    let offset = displacement(p) * influence;
    if offset == Vec3::ZERO {
        return MorphAttributes::default();
    }
    // Transform the existing smooth normal and UV tangent with the local
    // deformation. Rebuilding normals from triangles would expose UV seams
    // and discard the authored outward-facing normals of the fur cards.
    let axis = |v: Vec3| {
        let step = v * 0.0005;
        v + (displacement(p + step) - displacement(p - step)) * (influence / 0.001)
    };
    let jacobian = Mat3::from_cols(axis(Vec3::X), axis(Vec3::Y), axis(Vec3::Z));
    MorphAttributes::new(
        offset,
        (jacobian.inverse().transpose() * normal).normalize_or_zero() - normal,
        (jacobian * tangent).normalize_or_zero() - tangent,
    )
}

fn build(source: &Mesh, torso: &[bool], images: &mut Assets<Image>) -> Option<Mesh> {
    if source.try_has_morph_targets().ok()? {
        return None;
    }
    let positions = source.attribute(Mesh::ATTRIBUTE_POSITION)?.as_float3()?;
    let normals = source.attribute(Mesh::ATTRIBUTE_NORMAL)?.as_float3()?;
    let VertexAttributeValues::Uint16x4(joints) = source.attribute(Mesh::ATTRIBUTE_JOINT_INDEX)?
    else {
        return None;
    };
    let VertexAttributeValues::Float32x4(weights) =
        source.attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT)?
    else {
        return None;
    };
    let tangents = match source.attribute(Mesh::ATTRIBUTE_TANGENT) {
        Some(VertexAttributeValues::Float32x4(values)) => Some(values),
        _ => None, // Distance meshes have no tangent attribute.
    };
    let offsets = positions.iter().enumerate().map(|(i, &p)| {
        // The paws overlap the abdomen in the bind pose. Use skinning
        // weights to separate them, even on the reduced distance rigs.
        let influence = joints[i]
            .iter()
            .zip(weights[i])
            .filter(|(joint, _)| torso[usize::from(**joint)])
            .map(|(_, weight)| weight)
            .sum();
        let tangent = tangents.map_or(Vec3::ZERO, |t| Vec4::from_array(t[i]).truncate());
        morph(p.into(), normals[i].into(), tangent, influence)
    });
    let image = MorphTargetImage::new(
        std::iter::once(offsets),
        positions.len(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .ok()?;
    Some(source.clone().with_morph_targets(images.add(image.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paw_clearance_never_accumulates_or_overrides_a_grip_or_reach() {
        let mut app = App::new();
        app.add_systems(PostUpdate, clear_paws);
        let world = app.world_mut();
        let mut visual = HearthlingVisual::new(CreatureAppearanceGenome::default());
        visual.gestation = 1.0;
        let root = world.spawn(visual).id();
        let chest = world.spawn((Name::new("Chest"), Transform::IDENTITY)).id();
        let down = Quat::from_rotation_x(std::f32::consts::PI);
        let arm = world
            .spawn((
                Shoulder::named(root, "UpperArm.L").unwrap(),
                ChildOf(chest),
                Transform::from_rotation(down),
            ))
            .id();
        app.update();
        let rotation = |app: &App| app.world().get::<Transform>(arm).unwrap().rotation;
        let adjusted = rotation(&app);
        assert!((adjusted * Vec3::NEG_Z).x > 0.);
        app.update();
        assert_eq!(rotation(&app), adjusted);
        app.world_mut()
            .get_mut::<HearthlingVisual>(root)
            .unwrap()
            .carrying = true;
        app.update();
        assert_eq!(rotation(&app), down);
        app.world_mut()
            .get_mut::<HearthlingVisual>(root)
            .unwrap()
            .carrying = false;
        let reaching = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        app.world_mut().get_mut::<Transform>(arm).unwrap().rotation = reaching;
        app.update();
        assert_eq!(rotation(&app), reaching);
    }

    #[test]
    fn mothers_share_a_shape_but_not_its_weight_and_restore_the_original_at_laying() {
        let mut app = App::new();
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>();
        install(&mut app);
        let world = app.world_mut();
        let belly = world.spawn(Name::new("Pelvis")).id();
        let paw = world.spawn(Name::new("Palm.R")).id();
        let skin = SkinnedMesh {
            joints: vec![belly, paw],
            ..default()
        };
        let mesh = Mesh::new(bevy::mesh::PrimitiveTopology::TriangleList, default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., 0.285, 0.170]; 3])
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 0., 1.]; 3])
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_JOINT_INDEX,
                VertexAttributeValues::Uint16x4(vec![[0; 4], [1; 4], [0; 4]]),
            )
            .with_inserted_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, vec![[1., 0., 0., 0.]; 3]);
        let original = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let [(mother, early), (_, late), (_, other)] = [0.25, 1.0, 0.0].map(|amount| {
            let mut visual = HearthlingVisual::new(CreatureAppearanceGenome::default());
            visual.gestation = amount;
            let root = world.spawn(visual).id();
            let child = world
                .spawn((Body::new(root), Mesh3d(original.clone()), skin.clone()))
                .id();
            (root, child)
        });
        app.update();
        let world = app.world_mut();
        let handle = |e| world.get::<Mesh3d>(e).unwrap().0.clone();
        assert_eq!(handle(early), handle(late));
        assert_ne!(handle(early), original);
        assert_eq!(handle(other), original);
        assert_eq!(
            world.get::<MeshMorphWeights>(early).unwrap().weights(),
            &[0.25]
        );
        assert_eq!(
            world.get::<MeshMorphWeights>(late).unwrap().weights(),
            &[1.0]
        );
        let meshes = world.resource::<Assets<Mesh>>();
        assert!(!meshes.get(&original).unwrap().has_morph_targets());
        let target = meshes.get(&handle(early)).unwrap().morph_targets().unwrap();
        let image = world.resource::<Assets<Image>>().get(target).unwrap();
        let bytes = image.data.as_ref().unwrap();
        // Bevy packs position, normal, tangent deltas in nine floats per vertex.
        assert!(f32::from_ne_bytes(bytes[8..12].try_into().unwrap()) > 0.09);
        assert!(bytes[36..72].iter().all(|&b| b == 0));
        world.get_mut::<HearthlingVisual>(mother).unwrap().gestation = 0.0;
        app.update();
        assert_eq!(app.world().get::<Mesh3d>(early).unwrap().0, original);
        assert!(app.world().get::<MeshMorphWeights>(early).is_none());
        assert_eq!(
            app.world().get::<MeshMorphWeights>(late).unwrap().weights(),
            &[1.0]
        );
    }
}
