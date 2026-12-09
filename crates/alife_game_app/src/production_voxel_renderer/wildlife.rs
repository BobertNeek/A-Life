//! Native wildlife meshes follow only the persisted world's wildlife records.
use super::*;
use alife_world::{WildlifeKind, WildlifeMode};
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

#[derive(Component)]
pub(super) struct WildlifeActor {
    id: u16,
    model: &'static str,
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
                RiverOtter => roll = (tick * 0.25).sin() * 0.12,
                BristleBoar if animal.mode == WildlifeMode::Warning => {
                    pitch = 0.16 + (tick * 0.56).sin() * 0.10;
                    position.y += (tick * 0.56).sin().max(0.) * 0.08;
                }
                _ => {}
            }
        }
        let pose = Transform::from_translation(position).with_rotation(Quat::from_euler(
            EulerRot::YXZ,
            yaw,
            pitch,
            roll,
        ));
        let visible =
            camera.is_none_or(|camera| camera.distance_squared(position) < 135.0_f32.powi(2));
        Some((animal.id, (model, pose, visible)))
    });
    let mut pending: BTreeMap<_, _> = visuals.collect();
    let scene = |model| {
        server.load(GltfAssetLabel::Scene(0).from_asset(format!("creatures/wildlife/{model}.glb")))
    };
    for (entity, mut actor, mut root, mut pose, mut visibility) in &mut actors {
        let Some((model, target, visible)) = pending.remove(&actor.id) else {
            commands.entity(entity).despawn();
            continue;
        };
        if actor.model != model {
            actor.model = model;
            root.0 = scene(model);
        }
        pose.set_if_neq(target);
        visibility.set_if_neq(if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (id, (model, pose, visible)) in pending {
        if visible {
            commands.spawn((
                Name::new(model),
                WildlifeActor { id, model },
                SceneRoot(scene(model)),
                pose,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}
