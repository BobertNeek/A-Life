//! Native wildlife meshes follow only the persisted world's wildlife records.
use super::*;
use alife_world::{WildlifeKind, WildlifeMode};
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

mod motion;
mod pelage;

#[derive(Component)]
pub(super) struct WildlifeActor {
    id: u16,
    model: &'static str,
    joints: Vec<Entity>,
}

// The otter GLB has its feet on y=0 and muzzle along -X. The world's
// heading is measured from +Z. Only seat the displayed pose; retain the
// saved path and use the bare bed under bridges.
fn otter_pose(
    mut at: Vec3,
    yaw: f32,
    bed: f32,
    normal: Vec3,
    level: f32,
    dive: bool,
    tick: f32,
) -> Transform {
    let immersion = if dive { 0.63 } else { 0.28 };
    let swim = ((level - bed - 0.08) / 0.31).clamp(0., 1.);
    let bob = (tick * 0.25).sin();
    at.y = bed.max(level - immersion + bob * 0.033 * swim);
    let up = normal.lerp(Vec3::Y, swim).normalize();
    let rotation = Quat::from_rotation_arc(Vec3::Y, up)
        * Quat::from_rotation_y(yaw + std::f32::consts::FRAC_PI_2)
        * Quat::from_rotation_x(bob * 0.09 * swim);
    Transform::from_translation(at).with_rotation(rotation)
}

pub(super) fn sync(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut actors: Query<(
        Entity,
        &mut WildlifeActor,
        &mut SceneRoot,
        &mut Transform,
        &mut Visibility,
    )>,
    cameras: Query<
        (&Transform, &Projection),
        (With<Fvr03ProductionVoxelCamera>, Without<WildlifeActor>),
    >,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    water: Option<Res<island::water_surface::BakedWater>>,
    mut motion: motion::Motion,
) {
    let (Some(server), Some(runtime)) = (server, runtime) else {
        return;
    };
    let world = runtime.runtime.world();
    let Some(state) = world.island_dressing_state() else {
        for (entity, ..) in &actors {
            commands.entity(entity).despawn();
        }
        return;
    };
    let camera = cameras.iter().next().map(|(camera, projection)| {
        island::viewing_eye(
            camera,
            projection,
            terrain.as_ref().map(|terrain| terrain.0.surface().as_ref()),
        )
    });
    let tick = world.tick().raw() as f32;
    let visuals = state.wildlife.iter().filter_map(|animal| {
        use WildlifeKind::*;
        let (position, yaw, carried) = if let Some(id) = animal.prey {
            let body = world.entity(id).filter(|body| !body.consumed)?;
            let yaw = world
                .autonomous_critter(id)
                .map_or(0., |state| std::f32::consts::FRAC_PI_2 - state.heading);
            (
                body.position,
                yaw,
                body.carried_by.is_some() || world.player_held_object() == Some(id),
            )
        } else {
            (animal.position, animal.yaw, false)
        };
        let model = if animal.mode == WildlifeMode::Tucked {
            "moss_tortoise_tucked"
        } else {
            animal.kind.asset()
        };
        let mut position = Vec3::new(position.x, position.y, position.z);
        let mut pitch = 0.;
        let mut roll = 0.;
        if !carried {
            match animal.kind {
                MeadowHopper => position.y += (tick * 0.38).sin().max(0.) * 0.16,
                SunButterfly | ReedDragonfly => roll = (tick * 0.57).sin() * 0.26,
                CoastalGull | ForestSongbird => roll = (tick * 0.13).sin() * 0.20,
                BristleBoar if animal.mode == WildlifeMode::Warning => {
                    pitch = 0.16 + (tick * 0.56).sin() * 0.10;
                    position.y += (tick * 0.56).sin().max(0.) * 0.08;
                }
                _ => {}
            }
        }
        // Authored noses point down -X. Crabs sidestep along +Z.
        let heading = match animal.kind {
            TideCrab | WildWaspHive => yaw,
            _ => yaw + std::f32::consts::FRAC_PI_2,
        };
        let mut pose = Transform::from_translation(position).with_rotation(
            Quat::from_rotation_y(heading)
                * Quat::from_rotation_x(roll)
                * Quat::from_rotation_z(pitch),
        );
        let mut swim = 0.;
        if animal.kind == RiverOtter && !carried {
            if let (Some(terrain), Some(water)) = (&terrain, &water) {
                let ground = terrain.0.surface();
                let sample = |x, z| ground.bed_height(x, z);
                let x = position.x;
                let z = position.z;
                if let Some(bed) = sample(x, z) {
                    let normal = Vec3::new(
                        sample(x - 0.29, z).unwrap_or(bed) - sample(x + 0.29, z).unwrap_or(bed),
                        0.58,
                        sample(x, z - 0.29).unwrap_or(bed) - sample(x, z + 0.29).unwrap_or(bed),
                    )
                    .normalize();
                    let level = water.height(position.xz()).max(0.);
                    pose = otter_pose(
                        position,
                        yaw,
                        bed,
                        normal,
                        level,
                        animal.mode == WildlifeMode::Startled,
                        tick,
                    );
                    swim = ((level - bed - 0.08) / 0.31).clamp(0., 1.);
                }
            }
        }
        let visible = camera
            .is_none_or(|camera| camera.distance_squared(pose.translation) < 135.0_f32.powi(2));
        Some((animal.id, (model, pose, visible, animal.kind, swim)))
    });
    let mut pending: BTreeMap<_, _> = visuals.collect();
    let scene = |model| {
        server.load(GltfAssetLabel::Scene(0).from_asset(format!("creatures/wildlife/{model}.glb")))
    };
    for (entity, mut actor, mut root, mut pose, mut visibility) in &mut actors {
        let Some((model, target, visible, kind, swim)) = pending.remove(&actor.id) else {
            commands.entity(entity).despawn();
            continue;
        };
        if actor.model != model {
            actor.model = model;
            actor.joints.clear();
            root.0 = scene(model);
        } else if visible {
            motion.animate(&mut commands, entity, &mut actor, kind, tick, swim);
        }
        pose.set_if_neq(target);
        visibility.set_if_neq(if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (id, (model, pose, visible, ..)) in pending {
        if visible {
            commands.spawn((
                Name::new(model),
                WildlifeActor {
                    id,
                    model,
                    joints: Vec::new(),
                },
                SceneRoot(scene(model)),
                pose,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otter_mesh_faces_along_the_path_and_sits_on_bank_or_water() {
        let at = Vec3::new(9., 14., 127.);
        let slope = Vec3::new(0.4, 1., 0.25).normalize();
        let bank = otter_pose(at, 0., 12., slope, 10., false, 0.);
        assert_eq!(bank.translation, Vec3::new(9., 12., 127.));
        assert!((bank.rotation * Vec3::Y).distance(slope) < 0.001);
        let swim = otter_pose(at, 0., 8., slope, 10., false, 0.);
        assert!((swim.rotation * Vec3::NEG_X).distance(Vec3::Z) < 0.001);
        assert!(swim.translation.y < 10. && swim.translation.y + 0.36 > 10.);
        let dive = otter_pose(at, 0., 9.7, slope, 10., true, 0.);
        assert_eq!(dive.translation.y, 9.7);
    }
}
