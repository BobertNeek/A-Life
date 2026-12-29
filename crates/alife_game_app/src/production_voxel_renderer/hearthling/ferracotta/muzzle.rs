//! The bundled muzzle is a single painted sculpt. Bend its lower lip and
//! tongue with a second bone, leaving the nose and upper teeth on the skull.
//! No edits to the saved form, the part library or unrelated imported faces.
use super::*;
use bevy::mesh::{
    skinning::{SkinnedMesh, SkinnedMeshInverseBindposes},
    VertexAttributeValues,
};
use bevy_ferracotta::{
    ferracotta_core::{PartRole, SourceMesh},
    CreatureAttachmentMesh,
};

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct MuzzleSystems;

#[derive(Resource, Default)]
pub(super) struct BoundMuzzles {
    cache: std::collections::HashMap<AssetId<Mesh>, Handle<Mesh>>,
    inverse_bindposes: Option<Handle<SkinnedMeshInverseBindposes>>,
}

impl BoundMuzzles {
    pub(super) fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

#[derive(Component)]
struct Jaw {
    actor: Entity,
    bone: Entity,
    neutral: AssetId<Mesh>,
    bound: Handle<Mesh>,
}

#[derive(Component)]
struct JawLayer;

pub(super) fn install(app: &mut App) {
    app.init_resource::<BoundMuzzles>().add_systems(
        PostUpdate,
        (bind, layers, pose)
            .chain()
            .in_set(MuzzleSystems)
            .after(FerracottaPresentation)
            .before(bevy::transform::TransformSystems::Propagate),
    );
}

fn muzzle(bp: &CreatureBlueprint, id: u32) -> Option<&Arc<SourceMesh>> {
    bp.attachments.iter().find(|a| a.id == id && a.role == PartRole::Mouth)?.design.source.as_ref()
}

fn original() -> &'static Arc<SourceMesh> {
    kilnkin().attachments.iter().find(|a| a.role == PartRole::Mouth).unwrap().design.source.as_ref().unwrap()
}

fn is_original(src: &Arc<SourceMesh>) -> bool {
    let base = original();
    Arc::ptr_eq(src, base) || **src == **base
}

// The local +Z axis points out of the mouth. The back of the sculpt
// stays welded to the cheeks. Feather the hinge across the lip crease.
fn weight([_, y, z]: [f32; 3]) -> f32 {
    let smooth = |v: f32| {
        let v = v.clamp(0., 1.);
        v * v * (3. - 2. * v)
    };
    smooth((-0.022 - y) / 0.052) * smooth((z + 0.11) / 0.12)
}

fn skin_neutral(
    neutral: AssetId<Mesh>,
    src: &SourceMesh,
    cache: &mut std::collections::HashMap<AssetId<Mesh>, Handle<Mesh>>,
    meshes: &mut Assets<Mesh>,
) -> Option<(Handle<Mesh>, bool)> {
    if let Some(bound) = cache.get(&neutral) {
        return Some((bound.clone(), false));
    }
    let mut baked = meshes.get(neutral)?.clone();
    if baked.count_vertices() != src.vertices.len() || baked.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX) {
        return None;
    }
    let weights: Vec<_> = src
        .vertices
        .iter()
        .map(|p| {
            let w = weight(*p);
            [1. - w, w, 0., 0.]
        })
        .collect();
    baked.insert_attribute(
        Mesh::ATTRIBUTE_JOINT_INDEX,
        VertexAttributeValues::Uint16x4(vec![[0, 1, 0, 0]; weights.len()]),
    );
    baked.insert_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT, weights);
    cache.retain(|id, _| meshes.contains(*id));
    let bound = meshes.add(baked);
    cache.insert(neutral, bound.clone());
    Some((bound, true))
}

pub(super) fn prewarm_form(
    bp: &CreatureBlueprint,
    cache: &bevy_ferracotta::CreatureMeshCache,
    bound: &mut BoundMuzzles,
    meshes: &mut Assets<Mesh>,
    max_uploads: usize,
) -> (usize, bool) {
    let mut uploads = 0;
    for att in &bp.attachments {
        if att.role != PartRole::Mouth || bp.design.region(att).is_some() {
            continue;
        }
        let Some(src) = att.design.source.as_ref().filter(|s| is_original(s)) else { continue };
        for mirrored in [false, true] {
            let Some(handle) = cache.cached_accessory(att, bp, mirrored) else { continue };
            if bound.cache.contains_key(&handle.id()) {
                continue;
            }
            if uploads >= max_uploads {
                return (uploads, false);
            }
            if let Some((_, true)) = skin_neutral(handle.id(), src, &mut bound.cache, meshes) {
                uploads += 1;
            }
        }
    }
    (uploads, true)
}

type Part<'a> = (Entity, &'a ChildOf, &'a CreatureAttachmentMesh, &'a Mesh3d, Option<&'a Jaw>);

fn bind(
    mut commands: Commands,
    parts: Query<Part<'_>, Changed<Mesh3d>>,
    roots: Query<&ChildOf>,
    actors: Query<&Skin, With<Dressed>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut poses: ResMut<Assets<SkinnedMeshInverseBindposes>>,
    mut bound_muzzles: ResMut<BoundMuzzles>,
) {
    for (entity, parent, part, mesh, prior) in &parts {
        if let Some(jaw) = prior {
            if mesh.0 == jaw.bound {
                continue;
            }
            commands.entity(jaw.bone).try_despawn();
            commands.entity(entity).remove::<(Jaw, SkinnedMesh)>();
        }
        let Ok(root) = roots.get(parent.parent()) else { continue };
        let actor = root.parent();
        let Ok(skin) = actors.get(actor) else { continue };
        let Some(src) = muzzle(&skin.blueprint, part.attachment_id) else { continue };
        let neutral = mesh.0.id();
        let bound = if let Some(bound) = bound_muzzles.cache.get(&neutral) {
            bound.clone()
        } else {
            if !is_original(src) {
                continue;
            }
            let Some((bound, _)) = skin_neutral(neutral, src, &mut bound_muzzles.cache, &mut meshes) else {
                continue;
            };
            bound
        };
        let bone = commands.spawn((Transform::default(), ChildOf(entity))).id();
        let inverse_bindposes = bound_muzzles
            .inverse_bindposes
            .get_or_insert_with(|| poses.add(SkinnedMeshInverseBindposes::from(vec![Mat4::IDENTITY; 2])))
            .clone();
        commands.entity(entity).insert((
            Mesh3d(bound.clone()),
            SkinnedMesh { inverse_bindposes, joints: vec![entity, bone] },
            Jaw { actor, bone, neutral, bound },
        ));
    }
}

// Coat layers can be replaced independently when the viewing distance changes.
type LayerChange = (Changed<Mesh3d>, Without<CreatureAttachmentMesh>);

fn layers(
    mut commands: Commands,
    jaws: Query<(&Jaw, &SkinnedMesh)>,
    changed: Query<(Entity, &ChildOf, &Mesh3d, Has<JawLayer>), LayerChange>,
) {
    for (entity, parent, mesh, was_bound) in &changed {
        if let Ok((jaw, skin)) = jaws.get(parent.parent()) {
            if mesh.0 == jaw.bound {
                continue;
            }
            if mesh.0.id() == jaw.neutral {
                commands.entity(entity).insert((JawLayer, Mesh3d(jaw.bound.clone()), skin.clone()));
                continue;
            }
        }
        if was_bound {
            commands.entity(entity).remove::<(JawLayer, SkinnedMesh)>();
        }
    }
}

fn pose(jaws: Query<&Jaw>, drivers: Query<&Driver>, mut bones: Query<&mut Transform>) {
    const HINGE: Vec3 = Vec3::new(0., -0.045, -0.090);
    for jaw in &jaws {
        let (Ok(driver), Ok(mut bone)) = (drivers.get(jaw.actor), bones.get_mut(jaw.bone)) else { continue };
        let yawn = if driver.activity != AnimationActivity::Sleeping && driver.yawn.is_finite() {
            driver.yawn.clamp(0., 1.)
        } else {
            0.
        };
        let rotation = Quat::from_rotation_x(0.36 * yawn);
        bone.set_if_neq(Transform::from_rotation(rotation).with_translation(HINGE - rotation * HINGE));
    }
}

#[cfg(test)]
pub(super) fn bound_jaw_count(world: &mut World) -> usize {
    world.query::<&Jaw>().iter(world).count()
}

#[cfg(test)]
pub(super) fn bound_cache_len(world: &World) -> usize {
    world.get_resource::<BoundMuzzles>().map_or(0, |m| m.cache.len())
}

#[cfg(test)]
mod tests;
