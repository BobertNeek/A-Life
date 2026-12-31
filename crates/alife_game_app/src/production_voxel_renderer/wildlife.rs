//! Native wildlife meshes follow only the persisted world's wildlife records.
use super::*;
use alife_world::{WildlifeKind, WildlifeMode};
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

mod gait;
mod motion;
mod pelage;
mod wake;

#[derive(Component)]
pub(super) struct WildlifeActor {
    id: u16,
    model: &'static str,
    joints: Vec<Entity>,
    target: gait::Target,
    track: gait::Track,
}

fn dragonfly_height(y: f32, walkable: f32, bed: f32, water: f32) -> f32 {
    bed.max(water) + (y - walkable).max(0.15)
}

fn footing(at: Vec3, radius: f32, height: impl Fn(f32, f32) -> Option<f32>) -> Option<(f32, Vec3)> {
    let center = height(at.x, at.z)?;
    let s = |x, z| height(x, z).unwrap_or(center);
    Some((
        center,
        Vec3::new(
            s(at.x - radius, at.z) - s(at.x + radius, at.z),
            2. * radius,
            s(at.x, at.z - radius) - s(at.x, at.z + radius),
        )
        .normalize(),
    ))
}

fn align_footing(kind: WildlifeKind, pose: &mut Transform, ground: &alife_world::TerrainSurface) {
    let radius = match kind {
        WildlifeKind::BristleBoar => 0.50,
        WildlifeKind::MeadowBunny => 0.27,
        WildlifeKind::MossTortoise => 0.35,
        _ => return,
    };
    if let Some((_, up)) = footing(pose.translation, radius, |x, z| ground.height(x, z)) {
        pose.rotation = Quat::from_rotation_arc(Vec3::Y, up) * pose.rotation;
    }
}

fn otter_pose(mut at: Vec3, yaw: f32, bed: f32, normal: Vec3, level: f32, dive: bool, tick: f32) -> Transform {
    let (swim, bob) = (((level - bed - 0.08) / 0.31).clamp(0., 1.), (tick * 0.25).sin());
    at.y = bed.max(level - if dive { 0.63 } else { 0.28 } + bob * 0.033 * swim);
    Transform::from_translation(at).with_rotation(
        Quat::from_rotation_arc(Vec3::Y, normal.lerp(Vec3::Y, swim).normalize())
            * Quat::from_rotation_y(yaw + std::f32::consts::FRAC_PI_2)
            * Quat::from_rotation_x(bob * 0.09 * swim),
    )
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent system parameters and query filters."
)]
pub(super) fn sync(
    mut commands: Commands,
    server: Option<Res<AssetServer>>,
    runtime: Option<NonSend<BrainRuntime>>,
    mut actors: Query<(Entity, &mut WildlifeActor, &mut WorldAssetRoot, &mut Visibility)>,
    cameras: Query<(&Transform, &Projection), (With<VoxelCamera>, Without<WildlifeActor>)>,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    water: Option<Res<island::water_surface::BakedWater>>,
    mut wakes: wake::Wakes,
    mut last_sync: Local<Option<(u64, Option<WorldEntityId>, Option<Vec3>, usize)>>,
) {
    let (Some(server), Some(runtime)) = (server, runtime) else { return };
    let world = runtime.runtime.world();
    let Some(state) = world.island_dressing_state() else {
        *last_sync = None;
        wakes.clear();
        for (e, ..) in &actors {
            commands.entity(e).despawn();
        }
        return;
    };
    let camera =
        cameras.iter().next().map(|(c, p)| island::viewing_eye(c, p, terrain.as_ref().map(|t| t.0.surface().as_ref())));
    let (world_tick, held) = (world.tick().raw(), world.player_held_object());
    let wildlife_count = state.wildlife.len();
    if let Some((prev_tick, prev_held, prev_cam, prev_count)) = *last_sync {
        let cam_settled = match (prev_cam, camera) {
            (Some(a), Some(b)) => a.distance_squared(b) < 4.0,
            (None, None) => true,
            _ => false,
        };
        if prev_tick == world_tick && prev_held == held && prev_count == wildlife_count && cam_settled {
            return;
        }
    }
    *last_sync = Some((world_tick, held, camera, wildlife_count));
    let mut swimmer = None;
    let tick = world_tick as f32;
    let mut pending: BTreeMap<_, _> = state
        .wildlife
        .iter()
        .filter_map(|animal| {
            use WildlifeKind::*;
            let (pos, yaw, carried) = if let Some(id) = animal.prey {
                let body = world.entity(id).filter(|b| !b.consumed)?;
                (
                    body.position,
                    world.autonomous_critter(id).map_or(0., |s| std::f32::consts::FRAC_PI_2 - s.heading),
                    body.carried_by.is_some() || world.player_held_object() == Some(id),
                )
            } else {
                (animal.position, animal.yaw, false)
            };
            let model = if animal.mode == WildlifeMode::Tucked { "moss_tortoise_tucked" } else { animal.kind.asset() };
            let (mut position, mut pitch, mut roll) = (Vec3::new(pos.x, pos.y, pos.z), 0., 0.);
            if !carried {
                match animal.kind {
                    SunButterfly | ReedDragonfly => roll = (tick * 0.57 + f32::from(animal.id)).sin() * 0.26,
                    CoastalGull | ForestSongbird => roll = (tick * 0.13 + f32::from(animal.id)).sin() * 0.20,
                    BristleBoar if animal.mode == WildlifeMode::Warning => {
                        pitch = 0.16 + (tick * 0.56).sin() * 0.10;
                        position.y += (tick * 0.56).sin().max(0.) * 0.08;
                    }
                    _ => {}
                }
            }
            let heading = match animal.kind {
                TideCrab | WildWaspHive => yaw,
                _ => yaw + std::f32::consts::FRAC_PI_2,
            };
            let mut pose = Transform::from_translation(position).with_rotation(
                Quat::from_rotation_y(heading) * Quat::from_rotation_x(roll) * Quat::from_rotation_z(pitch),
            );
            let mut swim = 0.;
            if let (false, Some(terrain), Some(water)) = (carried, &terrain, &water) {
                let ground = terrain.0.surface();
                if animal.kind == ReedDragonfly {
                    if let Some(bed) = ground.bed_height(position.x, position.z) {
                        pose.translation.y = dragonfly_height(
                            position.y,
                            ground.height(position.x, position.z).unwrap_or(bed),
                            bed,
                            water.height(position.xz()).max(0.),
                        );
                    }
                } else if animal.kind == RiverOtter {
                    if let Some((bed, normal)) = footing(position, 0.29, |x, z| ground.bed_height(x, z)) {
                        let level = water.height(position.xz()).max(0.);
                        pose =
                            otter_pose(position, yaw, bed, normal, level, animal.mode == WildlifeMode::Startled, tick);
                        swim = ((level - bed - 0.08) / 0.31).clamp(0., 1.);
                        if swim > 0. && animal.mode != WildlifeMode::Startled {
                            if let Some(eye) = camera {
                                wake::select(&mut swimmer, animal.id, pose.translation, swim, eye);
                            }
                        }
                    }
                }
            }
            let visible = camera.is_none_or(|c| c.distance_squared(pose.translation) < 135.0_f32.powi(2));
            if visible && !carried {
                if let Some(t) = &terrain {
                    align_footing(animal.kind, &mut pose, t.0.surface());
                }
            }
            let leap = if animal.kind == MeadowBunny || animal.kind == PondFrog && animal.mode == WildlifeMode::Startled
            {
                (tick * 0.05 * 7.).sin().max(0.)
            } else {
                0.
            };
            Some((
                animal.id,
                (model, gait::Target { tick: world_tick, kind: animal.kind, pose, swim, carried, leap }, visible),
            ))
        })
        .collect();

    if let (Some(swimmer), Some(terrain), Some(water)) = (swimmer, &terrain, &water) {
        wakes.update(
            &mut commands,
            swimmer,
            world_tick,
            terrain.0.surface(),
            water,
            world.island_climate().is_some_and(|c| c.weather == alife_world::IslandWeather::Rain),
        );
    } else {
        wakes.clear();
    }
    let scene = |model| server.load(GltfAssetLabel::Scene(0).from_asset(format!("creatures/wildlife/{model}.glb")));
    for (entity, mut actor, mut root, mut vis) in &mut actors {
        let Some((model, target, visible)) = pending.remove(&actor.id) else {
            commands.entity(entity).despawn();
            continue;
        };
        if actor.model != model {
            actor.model = model;
            actor.joints.clear();
            actor.track = gait::Track::new(target);
            root.0 = scene(model);
        }
        actor.target = target;
        vis.set_if_neq(if visible { Visibility::Inherited } else { Visibility::Hidden });
    }
    for (id, (model, target, visible)) in pending {
        if visible {
            commands.spawn((
                Name::new(model),
                WildlifeActor { id, model, joints: Vec::new(), target, track: gait::Track::new(target) },
                WorldAssetRoot(scene(model)),
                target.pose,
                RuntimeSceneRoot,
            ));
        }
    }
}

pub(super) fn present(
    mut commands: Commands,
    mut actors: Query<(Entity, &mut WildlifeActor, &mut Transform, &Visibility)>,
    time: Res<Time>,
    ux: Option<Res<PlayState>>,
    mut clock: Local<super::motion_clock::MotionClock>,
    mut motion: motion::Motion,
) {
    let Some(tick) = actors.iter().next().map(|(_, a, ..)| a.target.tick) else { return };
    let step = clock.advance(tick, time.delta_secs(), ux.as_ref().is_some_and(|u| u.settings.paused));
    for (entity, mut actor, mut pose, vis) in &mut actors {
        let target = actor.target;
        if *vis == Visibility::Hidden || actor.model != target.kind.asset() {
            actor.track = gait::Track::new(target);
            pose.set_if_neq(target.pose);
            continue;
        }
        let sample = actor.track.advance(target, step);
        pose.set_if_neq(sample.pose);
        motion.animate(&mut commands, entity, &mut actor, step.tick, sample);
    }
}
