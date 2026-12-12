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

// The world measures flight above walkable terrain, including the bridge.
// Carry that clearance over the visible water or bank. A freshly seeded
// dragonfly starts at ground level, so leave room for its first wingbeat.
fn dragonfly_height(y: f32, walkable: f32, bed: f32, water: f32) -> f32 {
    bed.max(water) + (y - walkable).max(0.15)
}

// Sample across the stance so a foot crossing a triangle edge cannot snap
// the entire body to the next triangle's normal.
fn footing(at: Vec3, radius: f32, height: impl Fn(f32, f32) -> Option<f32>) -> Option<(f32, Vec3)> {
    let Vec3 { x, z, .. } = at;
    let center = height(x, z)?;
    let sample = |x, z| height(x, z).unwrap_or(center);
    let up = Vec3::new(
        sample(x - radius, z) - sample(x + radius, z),
        2. * radius,
        sample(x, z - radius) - sample(x, z + radius),
    );
    Some((center, up.normalize()))
}

fn align_footing(kind: WildlifeKind, pose: &mut Transform, ground: &alife_world::TerrainSurface) {
    let radius = match kind {
        WildlifeKind::BristleBoar => 0.50,
        WildlifeKind::MeadowBunny => 0.27,
        WildlifeKind::MossTortoise => 0.35,
        _ => return,
    };
    if let Some((_, up)) = footing(pose.translation, radius, |x, z| ground.height(x, z)) {
        // Tilt the existing pose as a whole. Keep the warning pitch and
        // the world's vertical displacement throughout a hop.
        pose.rotation = Quat::from_rotation_arc(Vec3::Y, up) * pose.rotation;
    }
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
    mut actors: Query<(Entity, &mut WildlifeActor, &mut SceneRoot, &mut Visibility)>,
    cameras: Query<
        (&Transform, &Projection),
        (With<Fvr03ProductionVoxelCamera>, Without<WildlifeActor>),
    >,
    terrain: Option<Res<creature_grounding::SelectedTerrain>>,
    water: Option<Res<island::water_surface::BakedWater>>,
    mut wakes: wake::Wakes,
) {
    let (Some(server), Some(runtime)) = (server, runtime) else {
        return;
    };
    let world = runtime.runtime.world();
    let Some(state) = world.island_dressing_state() else {
        wakes.clear();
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
    let world_tick = world.tick().raw();
    let tick = world_tick as f32;
    let mut swimmer = None;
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
                SunButterfly | ReedDragonfly => {
                    roll = (tick * 0.57 + f32::from(animal.id)).sin() * 0.26
                }
                CoastalGull | ForestSongbird => {
                    roll = (tick * 0.13 + f32::from(animal.id)).sin() * 0.20
                }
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
        if let (ReedDragonfly, false, Some(terrain), Some(water)) =
            (animal.kind, carried, &terrain, &water)
        {
            let ground = terrain.0.surface();
            let Vec3 { x, y, z } = position;
            if let Some(bed) = ground.bed_height(x, z) {
                let walkable = ground.height(x, z).unwrap_or(bed);
                let level = water.height(position.xz()).max(0.);
                pose.translation.y = dragonfly_height(y, walkable, bed, level);
            }
        } else if animal.kind == RiverOtter && !carried {
            if let (Some(terrain), Some(water)) = (&terrain, &water) {
                let ground = terrain.0.surface();
                if let Some((bed, normal)) = footing(position, 0.29, |x, z| ground.bed_height(x, z))
                {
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
                    if swim > 0. && animal.mode != WildlifeMode::Startled {
                        if let Some(eye) = camera {
                            wake::select(&mut swimmer, animal.id, pose.translation, swim, eye);
                        }
                    }
                }
            }
        }
        let visible = camera
            .is_none_or(|camera| camera.distance_squared(pose.translation) < 135.0_f32.powi(2));
        if visible && !carried {
            if let Some(terrain) = &terrain {
                align_footing(animal.kind, &mut pose, terrain.0.surface());
            }
        }
        let target = gait::Target {
            tick: world_tick,
            kind: animal.kind,
            pose,
            swim,
            carried,
            // Same half-wave as the world's vertical displacement.
            leap: if animal.kind == MeadowBunny
                || animal.kind == PondFrog && animal.mode == WildlifeMode::Startled
            {
                (tick * 0.05 * 7.).sin().max(0.)
            } else {
                0.
            },
        };
        Some((animal.id, (model, target, visible)))
    });
    let mut pending: BTreeMap<_, _> = visuals.collect();
    if let (Some(swimmer), Some(terrain), Some(water)) = (swimmer, &terrain, &water) {
        let rain = world
            .island_climate()
            .is_some_and(|climate| climate.weather == alife_world::IslandWeather::Rain);
        wakes.update(
            &mut commands,
            swimmer,
            world_tick,
            terrain.0.surface(),
            water,
            rain,
        );
    } else {
        wakes.clear();
    }
    let scene = |model| {
        server.load(GltfAssetLabel::Scene(0).from_asset(format!("creatures/wildlife/{model}.glb")))
    };
    for (entity, mut actor, mut root, mut visibility) in &mut actors {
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
        visibility.set_if_neq(if visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    for (id, (model, target, visible)) in pending {
        if visible {
            commands.spawn((
                Name::new(model),
                WildlifeActor {
                    id,
                    model,
                    joints: Vec::new(),
                    target,
                    track: gait::Track::new(target),
                },
                SceneRoot(scene(model)),
                target.pose,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}

// Update can be skipped while the GPU worker owns the world. Pose the most
// recent observations every render frame, including the asynchronously loaded rigs.
pub(super) fn present(
    mut commands: Commands,
    mut actors: Query<(Entity, &mut WildlifeActor, &mut Transform, &Visibility)>,
    time: Res<Time>,
    ux: Option<Res<Fvr05ProductionUxStateResource>>,
    mut clock: Local<super::motion_clock::MotionClock>,
    mut motion: motion::Motion,
) {
    let Some(tick) = actors.iter().next().map(|(_, actor, ..)| actor.target.tick) else {
        return;
    };
    let step = clock.advance(
        tick,
        time.delta_secs(),
        ux.as_ref().is_some_and(|ux| ux.settings.paused),
    );
    for (entity, mut actor, mut pose, visibility) in &mut actors {
        let target = actor.target;
        if *visibility == Visibility::Hidden || actor.model != target.kind.asset() {
            actor.track = gait::Track::new(target);
            pose.set_if_neq(target.pose);
            continue;
        }
        let sample = actor.track.advance(target, step);
        pose.set_if_neq(sample.pose);
        motion.animate(&mut commands, entity, &mut actor, step.tick, sample);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boar_hooves_meet_the_hillside_across_headings() {
        let terrain = alife_world::island_v2_terrain();
        let ground = terrain.surface();
        // Downhill edge of the boar's range and the GLB's four rest soles.
        let at = Vec3::new(-215., ground.height(-215., -164.).unwrap(), -164.);
        let soles = [
            (-0.453, 0.186),
            (-0.335, -0.186),
            (0.445, 0.186),
            (0.327, -0.186),
        ];
        for heading in [0., std::f32::consts::FRAC_PI_2, std::f32::consts::PI] {
            let mut pose =
                Transform::from_translation(at).with_rotation(Quat::from_rotation_y(heading));
            align_footing(WildlifeKind::BristleBoar, &mut pose, ground);
            for (x, z) in soles {
                let foot = pose.transform_point(Vec3::new(x, 0., z));
                let gap = foot.y - ground.height(foot.x, foot.z).unwrap();
                assert!(gap.abs() < 0.01, "hoof at {foot:?} off ground by {gap} m");
            }
        }
    }

    #[test]
    fn slope_keeps_local_warning_pitch_and_hop_height() {
        let terrain = alife_world::island_v2_terrain();
        let ground = terrain.surface();
        for (kind, x, z, lift, pitch) in [
            (WildlifeKind::BristleBoar, -215., -164., 0.08, 0.21),
            (WildlifeKind::MeadowBunny, -247., -11., 0.26, 0.),
        ] {
            let at = Vec3::new(x, ground.height(x, z).unwrap(), z);
            let mut rest =
                Transform::from_translation(at).with_rotation(Quat::from_rotation_y(0.7));
            let mut active = rest;
            active.translation.y += lift;
            let pitch = Quat::from_rotation_z(pitch);
            active.rotation *= pitch;
            align_footing(kind, &mut rest, ground);
            align_footing(kind, &mut active, ground);
            assert_eq!(active.translation, at + Vec3::Y * lift);
            assert!((rest.rotation * Vec3::Y).distance(Vec3::Y) > 0.05);
            assert!(active.rotation.abs_diff_eq(rest.rotation * pitch, 0.0001));
        }
    }

    #[test]
    fn dragonfly_clears_the_lake_without_jumping_onto_the_bridge() {
        let bank = dragonfly_height(5.25, 4., 4., 0.);
        assert_eq!(bank, 5.25);
        let lake = dragonfly_height(14.25, 13., 13., 18.);
        assert_eq!(lake, 19.25);
        let river = dragonfly_height(11.25, 10., 10., 11.);
        let bridge = dragonfly_height(16.25, 15., 10., 11.);
        assert_eq!(bridge, river);
        assert!(dragonfly_height(13., 13., 13., 18.) > 18.);
    }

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
