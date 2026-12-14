//! Care objects follow canonical physical appearance, placement and carrying.
use super::*;
use alife_world::{island_dressing::IslandCareKind, FoodVariety};
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

mod botany;

#[derive(Component)]
pub(super) struct LiveCareObject(pub(super) WorldEntityId);

#[derive(Component)]
pub(super) struct CareArt {
    asset: &'static str,
}

/// Care-object geometry, picking and hand contact share this presentation center.
/// Terrain-bound world positions already include elevation; unbound positions
/// retain their canonical Y above the rendered surface (or the existing fallback).
pub(super) fn care_object_center(
    object: &alife_world::WorldObject,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Vec3 {
    grounded_object_origin(object.position, terrain_bound, surface)
        + Vec3::Y * keepsake_lift(object)
}

/// Depth beneath the authored origin, in mesh units, times the body's actual
/// visual scale. A grasp owns its own existing optical offset; do not lower it
/// onto a surface a creature is holding it above.
pub(super) fn keepsake_lift(object: &alife_world::WorldObject) -> f32 {
    if object.carried_by.is_some() {
        return 0.30;
    }
    let sole = match object.kind {
        WorldObjectKind::Food => 0.79,
        WorldObjectKind::Ball => 0.8212,
        WorldObjectKind::ActivityToy => 0.69,
        _ => return 0.30,
    };
    sole * keepsake_scale(object).y
}

fn keepsake_scale(object: &alife_world::WorldObject) -> Vec3 {
    Vec3::from_array(object.grounded_physical.shape) * 0.3 + Vec3::splat(0.1)
}

/// Outer fade edges in metres, fitted to the island props' lower silhouettes.
/// The interaction radius would give even a tiny seed pod a metre-wide shadow.
fn food_contact_radius(asset: &str, scale: f32) -> f32 {
    let radius = match asset {
        "honey_melon" => 0.43,
        "sweet_root" | "lotus_bulb" => 0.30,
        "meadow_seed_pod" | "hearth_acorn" => 0.16,
        "golden_chantrelle" | "venom_puff_shroom" | "sunberry_cluster" => 0.19,
        _ => 0.23,
    };
    radius * scale
}

fn food_pose(id: WorldEntityId, asset: &str, lift: f32, scale: f32) -> Transform {
    // A stable golden angle per object keeps neighbouring stems from lining up.
    let yaw = Quat::from_rotation_y((id.raw() % 4096) as f32 * 2.399_963);
    // The root lies on its side from x=-0.56 to its tip at zero. Pivot
    // around the thick part so it stays over the shadow and inside the grip.
    let offset = if asset == "sweet_root" { 0.27 } else { 0.0 };
    // Vary the proportions of orchard fruit without changing volume, bite
    // scale, the ground pivot or the world-owned interaction sphere.
    let proportions = match asset {
        "lantern_pear" | "golden_peach" | "sun_fig" | "honey_melon" | "sunberry_cluster" => {
            let seed = id.raw().wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let width = 0.96 + (seed >> 56) as f32 * (0.08 / 255.);
            Vec3::new(width, 1. / (width * width), width)
        }
        _ => Vec3::ONE,
    };
    Transform::from_translation(yaw * Vec3::X * offset - Vec3::Y * (lift / scale))
        .with_rotation(yaw)
        .with_scale(proportions)
}

/// Ground contact shared by handheld care items and fixed physical scenery.
pub(super) fn grounded_object_origin(
    position: Vec3f,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Vec3 {
    let rendered = world_position_for_render(position, terrain_bound);
    let ground = Vec3::new(rendered.x, 0.0, rendered.z);
    let height = if terrain_bound {
        rendered.y
    } else {
        surface.height(ground).unwrap_or(0.44) + rendered.y
    };
    ground + Vec3::Y * height
}

pub(super) fn sync_care_objects(
    mut commands: Commands,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    server: Option<Res<AssetServer>>,
    harvest: Option<botany::HarvestAssets>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut object_entities: Query<(Entity, &LiveCareObject, &mut Transform, Option<&Children>)>,
    mut art_entities: Query<
        (&mut CareArt, &mut SceneRoot, &mut Transform),
        Without<LiveCareObject>,
    >,
) {
    // Scene assets can finish streaming while the world clock is paused.
    if let (Some(server), Some(mut harvest)) = (server.as_deref(), harvest) {
        harvest.finish_loaded(server, &mut commands);
    }
    let Some(frame) = frame else {
        return;
    };
    if !frame.is_changed() {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let live = runtime.as_ref().map(|runtime| runtime.runtime.world());
    #[cfg(not(feature = "gpu-runtime"))]
    let live: Option<&alife_world::HeadlessWorld> = None;
    let tick = frame.current.authoritative_world_tick.raw();
    let climate = live.and_then(alife_world::HeadlessWorld::island_climate);
    let dressing = live.and_then(alife_world::HeadlessWorld::island_dressing_state);
    let prey: BTreeSet<_> = dressing
        .into_iter()
        .flat_map(|state| {
            state
                .wildlife
                .iter()
                .filter_map(|animal| animal.prey.map(WorldEntityId::raw))
        })
        .collect();
    let care = |id| live.and_then(|world| world.island_care(id));
    let asset = |object: &alife_world::WorldObject| {
        if let Some(care) = care(object.id) {
            return (care.kind.asset(), care.scale);
        }
        match object.kind {
            WorldObjectKind::Ball => ("stitched_ball", 1.0),
            WorldObjectKind::ActivityToy => ("toy_drum", 1.0),
            _ => {
                let food = live.and_then(|world| world.island_food(object.id));
                let (variety, scale) = food.map_or((FoodVariety::LanternPear, 1.), |food| {
                    let scale = if food.variety == FoodVariety::HoneyMelon {
                        // The shadow transform must stay invertible until despawn.
                        (f32::from(food.bites_left.max(1)) / 3.).cbrt()
                    } else {
                        1.
                    };
                    (food.visible_variety(), scale)
                });
                (variety.island_asset(), scale)
            }
        }
    };
    let load = |server: &AssetServer, asset| {
        server.load(
            GltfAssetLabel::Scene(0).from_asset(format!("landscape/island-v2/props/{asset}.glb")),
        )
    };
    let translation = |object: &alife_world::WorldObject| {
        care_object_center(object, highlands.is_some(), &surface)
    };
    let art_pose = |object: &alife_world::WorldObject, asset: &str, scale: f32| {
        if object.kind == WorldObjectKind::Food {
            return food_pose(object.id, asset, keepsake_lift(object), scale);
        }
        let care = care(object.id);
        let egg = dressing.and_then(|state| state.eggs.get(&object.id.raw()));
        let rock = egg
            .filter(|egg| egg.hatch_at.raw().saturating_sub(tick) < 180)
            .map_or(0., |egg| {
                let remaining = egg.hatch_at.raw().saturating_sub(tick) as f32;
                let urgency = 1.0 - (remaining / 180.0).clamp(0.0, 1.0);
                let freq = 0.22 + 0.24 * urgency;
                let amp = 0.11 + 0.12 * urgency;
                (tick as f32 * freq).sin() * amp
            });
        let motion = if let Some(care) = care {
            let age = care
                .struck_at
                .map_or(100, |at| tick.saturating_sub(at.raw())) as f32;
            let angle = (age * 0.23).sin() * (1. - age / 45.).max(0.) * 0.13;
            if matches!(
                care.kind,
                IslandCareKind::Swing | IslandCareKind::WindChimes
            ) {
                angle
            } else {
                rock
            }
        } else {
            rock
        };
        Transform::from_xyz(0., -keepsake_lift(object), 0.)
            .with_rotation(
                Quat::from_rotation_y(care.map_or(0., |care| care.yaw))
                    * Quat::from_rotation_z(motion),
            )
            .with_scale(Vec3::splat(scale))
    };
    let mut objects: BTreeMap<_, _> = frame
        .current
        .objects()
        .filter(|object| {
            !object.consumed
                && !prey.contains(&object.id.raw())
                && (matches!(
                    object.kind,
                    WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy
                ) || care(object.id).is_some())
        })
        .map(|object| (object.id.raw(), object))
        .collect();

    for (entity, marker, mut transform, children) in &mut object_entities {
        let Some(object) = objects.remove(&marker.0.raw()) else {
            commands.entity(entity).despawn();
            continue;
        };
        let next = translation(object);
        let travel = (next - transform.translation).with_y(0.);
        let distance = travel.length();
        if matches!(object.kind, WorldObjectKind::Ball | WorldObjectKind::Food)
            && object.carried_by.is_none()
            && (0.0001..=0.72).contains(&distance)
        {
            transform.rotate(Quat::from_axis_angle(
                Vec3::Y.cross(travel) / distance,
                distance / object.radius.max(0.18),
            ));
        }
        if transform.translation != next {
            transform.translation = next;
        }
        let (next_asset, scale) = asset(object);
        // Groundlight caches the source transform. Put bite scale on the root
        // so a stationary melon also gets a smaller shadow after each bite.
        let food = object.kind == WorldObjectKind::Food;
        let mut resize_contact = food && transform.scale != Vec3::splat(scale);
        if resize_contact {
            transform.scale = Vec3::splat(scale);
        }
        for child in children.into_iter().flatten() {
            if let Ok((mut art, mut scene, mut pose)) = art_entities.get_mut(*child) {
                if art.asset != next_asset {
                    if let Some(server) = server.as_ref() {
                        scene.0 = load(server, next_asset);
                        art.asset = next_asset;
                        resize_contact |= food;
                    }
                }
                pose.set_if_neq(art_pose(object, next_asset, scale));
            }
        }
        if resize_contact {
            let radius = food_contact_radius(next_asset, scale);
            commands
                .entity(entity)
                .insert(groundlight::ContactArea::new(radius));
        }
    }
    let evening = climate.is_some_and(|climate| {
        matches!(
            climate.phase(),
            alife_world::DayPhase::Dusk | alife_world::DayPhase::Night
        )
    });
    for (id, object) in objects {
        let (asset, scale) = asset(object);
        let mut root = Transform::from_translation(translation(object));
        let radius = if object.kind == WorldObjectKind::Food {
            root.scale = Vec3::splat(scale);
            food_contact_radius(asset, scale)
        } else {
            object.radius
        };
        commands
            .spawn((
                Name::new(object.label.clone()),
                LiveCareObject(WorldEntityId(id)),
                groundlight::ContactArea::new(radius),
                Fvr04ProductionRuntimeSceneRoot,
                root,
                Visibility::default(),
            ))
            .with_children(|parent| {
                if let Some(server) = server.as_ref() {
                    let art = parent
                        .spawn((
                            CareArt { asset },
                            SceneRoot(load(server, asset)),
                            art_pose(object, asset, scale),
                        ))
                        .id();
                    if care(object.id).is_some_and(|care| care.kind == IslandCareKind::Lantern) {
                        // AmberGlass is off-centre on the post. Inherit the prop's
                        // rotation, lift and scale from the scene-root transform.
                        parent.commands().spawn((
                            ChildOf(art),
                            LanternLight((id % 1024) as f32 * 2.399_963),
                            PointLight {
                                intensity: if evening { 3450. } else { 0. },
                                range: 10.4,
                                color: Color::srgb(1., 0.65, 0.31),
                                radius: 0.19,
                                shadows_enabled: false,
                                ..default()
                            },
                            Transform::from_xyz(0.18, 0.965, 0.),
                        ));
                    } else if care(object.id).is_some_and(|care| care.kind == IslandCareKind::Egg) {
                        parent.commands().spawn((
                            ChildOf(art),
                            EggLight(WorldEntityId(id)),
                            PointLight {
                                intensity: 0.,
                                range: 3.4,
                                color: Color::srgb(1.0, 0.80, 0.44),
                                radius: 0.12,
                                shadows_enabled: false,
                                ..default()
                            },
                            Transform::from_xyz(0., 0.32, 0.),
                        ));
                    } else if asset == "lantern_pear" {
                        parent.commands().spawn((
                            ChildOf(art),
                            LanternPearLight((id % 1024) as f32 * 1.618_034),
                            PointLight {
                                intensity: if evening { 280. } else { 0. },
                                range: 2.2,
                                color: Color::srgb(1.0, 0.74, 0.34),
                                radius: 0.08,
                                shadows_enabled: false,
                                ..default()
                            },
                            Transform::from_xyz(0., 0.18, 0.),
                        ));
                    }
                }
            });
    }
}

#[derive(Component)]
pub(super) struct LanternLight(f32);

#[derive(Component)]
pub(super) struct EggLight(WorldEntityId);

#[derive(Component)]
pub(super) struct LanternPearLight(f32);

#[cfg(feature = "gpu-runtime")]
pub(super) fn animate_lanterns(
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    time: Res<Time>,
    mut lights: Query<
        (&LanternLight, &mut PointLight),
        (Without<EggLight>, Without<LanternPearLight>),
    >,
    mut egg_lights: Query<
        (&EggLight, &mut PointLight),
        (Without<LanternLight>, Without<LanternPearLight>),
    >,
    mut pear_lights: Query<
        (&LanternPearLight, &mut PointLight),
        (Without<LanternLight>, Without<EggLight>),
    >,
) {
    let world = runtime.as_ref().map(|r| r.runtime.world());
    let climate = world.and_then(|w| w.island_climate());
    let evening = climate.is_some_and(|climate| {
        matches!(
            climate.phase(),
            alife_world::DayPhase::Dusk | alife_world::DayPhase::Night
        )
    });
    let t = time.elapsed_secs();
    for (phase, mut light) in &mut lights {
        light.intensity = if evening {
            3450. * (1. + 0.07 * (t * 10. + phase.0).sin() + 0.03 * (t * 21. - phase.0).sin())
        } else {
            0.
        };
    }
    let tick = world.map_or(0, |w| w.tick().raw());
    let dressing = world.and_then(|w| w.island_dressing_state());
    for (egg_light, mut light) in &mut egg_lights {
        let hatching = dressing
            .and_then(|state| state.eggs.get(&egg_light.0.raw()))
            .filter(|egg| egg.hatch_at.raw().saturating_sub(tick) < 180)
            .map(|egg| {
                1.0 - (egg.hatch_at.raw().saturating_sub(tick) as f32 / 180.0).clamp(0.0, 1.0)
            });
        light.intensity = match hatching {
            Some(urgency) => {
                let pulse = 0.65 + 0.35 * (t * (4.0 + 6.0 * urgency)).sin();
                (850. + 1650. * urgency) * pulse
            }
            None => 0.,
        };
    }
    // Soft golden Lantern Pear glow at Dusk/Night (bounded non-shadowing point lights).
    for (phase, mut light) in &mut pear_lights {
        light.intensity = if evening {
            280. * (0.85 + 0.15 * (t * 2.4 + phase.0).sin())
        } else {
            0.
        };
    }
}

#[cfg(test)]
#[derive(Resource, Default)]
pub(super) struct CarrierOffsetScanCounts {
    builds: usize,
    visits: usize,
}

/// Follow the displayed carrier between world ticks without changing physical placement.
/// Always start from the snapshot, so offsets cannot accumulate or survive release.
pub(super) fn align_carried_care_objects(
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    roots: Query<
        (
            &ProductionCreatureAssemblyRoot,
            &Transform,
            Has<hearthling::HearthlingVisual>,
        ),
        Without<LiveCareObject>,
    >,
    mut objects: Query<(&LiveCareObject, &mut Transform), Without<ProductionCreatureAssemblyRoot>>,
    #[cfg(test)] mut scan_counts: Option<ResMut<CarrierOffsetScanCounts>>,
) {
    let Some(frame) = frame else {
        return;
    };
    // Rebuild from displayed roots only if this invocation needs a carrier.
    let mut carrier_poses: Option<BTreeMap<_, _>> = None;
    for (marker, mut transform) in &mut objects {
        let Some(object) = frame.current.object(marker.0) else {
            continue;
        };
        let position = world_position_for_render(object.position, false);
        let position = object
            .carried_by
            .and_then(|carrier| {
                let poses = carrier_poses.get_or_insert_with(|| {
                    #[cfg(test)]
                    if let Some(counts) = scan_counts.as_deref_mut() {
                        counts.builds += 1;
                    }
                    roots
                        .iter()
                        .filter_map(|(root, transform, rigged)| {
                            #[cfg(test)]
                            if let Some(counts) = scan_counts.as_deref_mut() {
                                counts.visits += 1;
                            }
                            let carrier = frame.current.object(root.stable_id)?;
                            if carrier.kind != WorldObjectKind::Agent
                                || carrier.organism_id != Some(root.organism_id)
                            {
                                return None;
                            }
                            let turn = if rigged {
                                transform.rotation
                                    * hearthling::body_rotation(carrier.body_yaw).inverse()
                            } else {
                                Quat::IDENTITY
                            };
                            Some((
                                root.organism_id.raw(),
                                (
                                    world_position_for_render(carrier.position, false),
                                    transform.translation,
                                    turn,
                                ),
                            ))
                        })
                        .collect()
                });
                poses.get(&carrier.raw()).copied()
            })
            .map_or(position, |(origin, displayed, turn)| {
                // Pivot the world grip around the displayed carrier while it turns.
                // Grounding and the item's own optical lift still own its height.
                displayed + turn * (position - origin).with_y(0.0)
            });
        if transform.translation.x.to_bits() != position.x.to_bits()
            || transform.translation.z.to_bits() != position.z.to_bits()
        {
            transform.translation.x = position.x;
            transform.translation.z = position.z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picking_prefers_the_first_sphere_surface_over_the_nearest_center() {
        for mode in [
            None,
            Some(Fvr03ProductionVoxelCameraMode::OrthographicIsometric),
            Some(Fvr03ProductionVoxelCameraMode::Orbit),
        ] {
            let (ray, grazed_position, front_position) = if let Some(mode) = mode {
                let camera = production_camera_transform(mode, 32.0);
                let direction = camera.forward();
                let center = *direction * (0.30 / direction.y);
                let horizontal = Vec3::new(direction.x, 0.0, direction.z).normalize();
                let right = Vec3::new(-horizontal.z, 0.0, horizontal.x);
                let grazed = center - horizontal * 0.1 + right * 0.4;
                (
                    bevy::math::Ray3d::new(-*direction * camera.translation.length(), direction),
                    Vec3f::new(grazed.x, grazed.z, 0.0),
                    Vec3f::new(center.x, center.z, 0.0),
                )
            } else {
                (
                    bevy::math::Ray3d::new(
                        Vec3::new(0.0, 2.0, -2.0),
                        bevy::math::Dir3::new(Vec3::new(0.0, -1.0, 1.0)).unwrap(),
                    ),
                    Vec3f::new(0.4, -0.3, 0.0),
                    Vec3f::new(0.0, -0.2, 0.0),
                )
            };
            for reverse in [false, true] {
                let mut foods = [("grazed", grazed_position), ("front", front_position)];
                if reverse {
                    foods.reverse();
                }
                let mut builder = alife_world::HeadlessScenarioBuilder::new(4281);
                for (label, position) in foods {
                    builder = builder.food(label, position, 0.25);
                }
                let mut world = builder.build().unwrap();
                world
                    .enable_terrain_for_new_game(
                        alife_world::WorldTerrain::new(
                            alife_world::TerrainData {
                                width: 17,
                                depth: 17,
                                origin_x: -2.0,
                                origin_z: -2.0,
                                spacing: 0.25,
                                heights: vec![0.0; 289],
                                obstacles: vec![],
                                water_level: None,
                            },
                            alife_world::LocomotionLimits::default(),
                        )
                        .unwrap(),
                        Vec3f::ZERO,
                    )
                    .unwrap();
                let front = world.entity_id("front").unwrap();
                assert_eq!(
                    world.entity(front).unwrap().position,
                    Vec3f::new(front_position.x, 0.0, front_position.y)
                );
                let frame = LiveBrainPresentationFrame::try_new(
                    Vec::new(),
                    world.tick(),
                    world.object_snapshots(),
                )
                .unwrap();
                let surface = creature_grounding::RenderedTerrainSurface::from_meshes(
                    std::iter::empty(),
                    1.0,
                );
                let ground = ray.get_point(
                    ray.intersect_plane(Vec3::ZERO, InfinitePlane3d::default())
                        .unwrap(),
                );
                assert_eq!(
                    pick_live_object_body(&frame, true, &surface, &ray, ground)
                        .unwrap()
                        .1,
                    front
                );
                assert_eq!(
                    pick_live_food(&frame, true, &surface, &ray, ground)
                        .unwrap()
                        .1,
                    front
                );
            }
        }
    }
    #[test]
    fn care_feedback_projection_tracks_placement_and_consumption_without_advancing_time() {
        for highlands in [false, true] {
            let position = Vec3f::new(2.5, 4.0, -3.5);
            let world = alife_world::HeadlessScenarioBuilder::new(7)
                .food("apple", position, 0.25)
                .toy("player-plaything", position, true)
                .build()
                .unwrap();
            let mut app = App::new();
            app.insert_resource(
                LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
            )
            .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
                std::iter::empty(),
                1.0,
            ))
            .insert_resource(Assets::<Mesh>::default())
            .insert_resource(Assets::<StandardMaterial>::default())
            .add_systems(Update, sync_care_objects);
            if highlands {
                app.insert_resource(creature_grounding::SelectedTerrain(
                    alife_world::island_terrain(),
                ));
            }
            app.update();
            let mut query = app.world_mut().query::<(&LiveCareObject, &Transform)>();
            assert_eq!(query.iter(app.world()).count(), 2);
            let mut objects = world.object_snapshots();
            let apple = objects
                .iter()
                .find(|o| o.kind == WorldObjectKind::Food)
                .unwrap();
            let (_, fruit) = query
                .iter(app.world())
                .find(|(mark, _)| mark.0 == apple.id)
                .unwrap();
            assert_eq!(fruit.translation.x, 2.5);
            assert_eq!(fruit.translation.z, -3.5);
            assert!(
                (fruit.translation.y - keepsake_lift(apple) - if highlands { 4.0 } else { 4.44 })
                    .abs()
                    < 1e-5
            );
            let toy = objects
                .iter_mut()
                .find(|object| object.kind == WorldObjectKind::Ball)
                .unwrap();
            toy.position.x += 2.0;
            let moved =
                LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objects.clone())
                    .unwrap();
            app.world_mut()
                .resource_mut::<LiveBrainPresentationFrameResource>()
                .current = moved;
            app.update();
            assert!(query
                .iter(app.world())
                .any(|(_, transform)| transform.translation.x == 4.5));
            objects.iter_mut().for_each(|object| object.consumed = true);
            let consumed =
                LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objects).unwrap();
            app.world_mut()
                .resource_mut::<LiveBrainPresentationFrameResource>()
                .current = consumed;
            app.update();
            assert_eq!(query.iter(app.world()).count(), 0);
            assert_eq!(
                app.world()
                    .resource::<LiveBrainPresentationFrameResource>()
                    .current
                    .authoritative_world_tick,
                world.tick()
            );
        }
    }

    fn surface_with_height(height: Option<f32>) -> creature_grounding::RenderedTerrainSurface {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        if let Some(height) = height {
            mesh.insert_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![
                    [0.0, height, 0.0],
                    [0.0, height, 1.0],
                    [1.0, height, 1.0],
                    [1.0, height, 0.0],
                ],
            );
        }
        creature_grounding::RenderedTerrainSurface::from_meshes([&mesh], 1.0)
    }

    #[test]
    fn care_object_render_and_both_pick_paths_share_measured_and_fallback_centers() {
        for terrain_bound in [false, true] {
            for surface_height in [Some(0.9), None] {
                let world = alife_world::HeadlessScenarioBuilder::new(7)
                    .food("apple", Vec3f::new(0.5, 2.0, 0.5), 0.25)
                    .build()
                    .unwrap();
                let original = world.object_snapshots();
                let id = original[0].id;
                let mut app = App::new();
                app.insert_resource(
                    LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap(),
                )
                .insert_resource(surface_with_height(surface_height))
                .insert_resource(Assets::<Mesh>::default())
                .insert_resource(Assets::<StandardMaterial>::default())
                .add_systems(Update, sync_care_objects);
                if terrain_bound {
                    app.insert_resource(creature_grounding::SelectedTerrain(
                        alife_world::island_terrain(),
                    ));
                }
                for y in [2.0, 2.0, 5.0, 5.0, 2.0] {
                    let mut objects = original.clone();
                    objects[0].position.y = y;
                    let frame =
                        LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objects)
                            .unwrap();
                    app.world_mut()
                        .resource_mut::<LiveBrainPresentationFrameResource>()
                        .current = frame;
                    app.update();
                    let mut query = app.world_mut().query::<(&LiveCareObject, &Transform)>();
                    let (marker, transform) = query.single(app.world()).unwrap();
                    assert_eq!(marker.0, id);
                    let center = transform.translation;
                    let frame = &app
                        .world()
                        .resource::<LiveBrainPresentationFrameResource>()
                        .current;
                    let surface = app
                        .world()
                        .resource::<creature_grounding::RenderedTerrainSurface>();
                    assert_eq!(
                        center,
                        care_object_center(frame.object(id).unwrap(), terrain_bound, surface)
                    );
                    let ray = bevy::math::Ray3d::new(center - Vec3::X * 2.0, bevy::math::Dir3::X);
                    let ground_hit = Vec3::new(4.0, 0.0, 0.5);
                    assert_eq!(
                        pick_live_object_body(frame, terrain_bound, surface, &ray, ground_hit)
                            .unwrap()
                            .1,
                        id
                    );
                    assert_eq!(
                        pick_live_food(frame, terrain_bound, surface, &ray, ground_hit)
                            .unwrap()
                            .1,
                        id
                    );
                    if !terrain_bound {
                        // The former primary/contact center was below the visible food.
                        let wrong =
                            Vec3::new(0.5, y + keepsake_lift(frame.object(id).unwrap()), 0.5);
                        let wrong_ray =
                            bevy::math::Ray3d::new(wrong - Vec3::X * 2.0, bevy::math::Dir3::X);
                        assert!(pick_live_object_body(
                            frame,
                            terrain_bound,
                            surface,
                            &wrong_ray,
                            ground_hit
                        )
                        .is_none());
                        assert!(pick_live_food(
                            frame,
                            terrain_bound,
                            surface,
                            &wrong_ray,
                            ground_hit
                        )
                        .is_none());
                    }
                    assert_eq!(frame.authoritative_world_tick, world.tick());
                    assert_eq!(frame.object(id).unwrap().position.y, y);
                }
                assert_eq!(world.object_snapshots(), original);
            }
        }
    }

    #[test]
    fn both_food_pick_paths_reject_carried_and_consumed_objects_and_recover_after_drop() {
        let world = alife_world::HeadlessScenarioBuilder::new(7)
            .food("apple", Vec3f::new(0.5, 2.0, 0.5), 0.25)
            .build()
            .unwrap();
        let original = world.object_snapshots();
        let id = original[0].id;
        for terrain_bound in [false, true] {
            let surface = surface_with_height(Some(0.9));
            let center = care_object_center(&original[0], terrain_bound, &surface);
            let ray = bevy::math::Ray3d::new(center - Vec3::X * 2.0, bevy::math::Dir3::X);
            let ground_hit = Vec3::new(4.0, 0.0, 0.5);
            for (carried_by, consumed) in [
                (None, false),
                (Some(OrganismId(11)), false),
                (Some(OrganismId(11)), false),
                (None, false),
                (None, true),
                (None, false),
            ] {
                let mut objects = original.clone();
                objects[0].carried_by = carried_by;
                objects[0].consumed = consumed;
                let frame =
                    LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objects).unwrap();
                let expected = (carried_by.is_none() && !consumed).then_some(id);
                assert_eq!(
                    pick_live_object_body(&frame, terrain_bound, &surface, &ray, ground_hit)
                        .map(|hit| hit.1),
                    expected
                );
                assert_eq!(
                    pick_live_food(&frame, terrain_bound, &surface, &ray, ground_hit)
                        .map(|hit| hit.1),
                    expected
                );
            }
        }
        assert_eq!(world.object_snapshots(), original);
    }

    #[derive(Resource, Default)]
    struct DisplayedCarrierPositions(BTreeMap<u64, Vec3>);

    fn present_carrier_positions(
        positions: Res<DisplayedCarrierPositions>,
        mut roots: Query<(&ProductionCreatureAssemblyRoot, &mut Transform)>,
    ) {
        for (root, mut transform) in &mut roots {
            if let Some(position) = positions.0.get(&root.organism_id.raw()) {
                transform.translation = *position;
            }
        }
    }

    fn carried_fixture(highlands: bool) -> (App, Vec<alife_world::WorldObject>, [Entity; 2]) {
        let world = alife_world::HeadlessScenarioBuilder::new(7)
            .agent("carrier", OrganismId(11), Vec3f::new(4.0, 2.0, 6.0))
            .agent("other", OrganismId(22), Vec3f::new(-8.0, 2.0, -9.0))
            .food("held", Vec3f::new(4.5, 2.0, 6.0), 0.25)
            .food("loose", Vec3f::new(10.0, 2.0, 10.0), 0.25)
            .build()
            .unwrap();
        let mut objects = world.object_snapshots();
        objects[2].carried_by = Some(OrganismId(11));
        let frame =
            LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objects.clone()).unwrap();
        let mut app = App::new();
        app.insert_resource(LiveBrainPresentationFrameResource {
            previous: frame.clone(),
            current: frame,
        })
        .insert_resource(creature_grounding::RenderedTerrainSurface::from_meshes(
            std::iter::empty(),
            1.0,
        ))
        .insert_resource(Assets::<Mesh>::default())
        .insert_resource(Assets::<StandardMaterial>::default())
        .insert_resource(DisplayedCarrierPositions(BTreeMap::from([
            (11, Vec3::new(3.0, 99.0, 5.0)),
            (22, Vec3::new(90.0, 88.0, 90.0)),
        ])));
        if highlands {
            app.insert_resource(creature_grounding::SelectedTerrain(
                alife_world::island_terrain(),
            ));
        }
        let roots = std::array::from_fn(|index| {
            let object = &objects[index];
            app.world_mut()
                .spawn((
                    ProductionCreatureAssemblyRoot {
                        stable_id: object.id,
                        organism_id: object.organism_id.unwrap(),
                        display_only: true,
                    },
                    Transform::from_translation(Vec3::new(
                        object.position.x,
                        object.position.y,
                        object.position.z,
                    )),
                ))
                .id()
        });
        // Use the production registration and its real ECS systems, with CPU-only
        // displayed root poses supplied in the animation set instead of a GLB.
        configure_production_voxel_presentation_schedule(&mut app);
        app.add_systems(
            Update,
            sync_care_objects.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
        )
        .add_systems(
            Update,
            present_carrier_positions.in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
        );
        (app, objects, roots)
    }

    fn care_entity(app: &mut App, id: WorldEntityId) -> Option<Entity> {
        let mut query = app.world_mut().query::<(Entity, &LiveCareObject)>();
        query
            .iter(app.world())
            .find_map(|(entity, marker)| (marker.0 == id).then_some(entity))
    }

    fn care_position(app: &mut App, id: WorldEntityId) -> Vec3 {
        let entity = care_entity(app, id).unwrap();
        app.world().get::<Transform>(entity).unwrap().translation
    }

    fn replace_objects(app: &mut App, objects: &[alife_world::WorldObject]) {
        let tick = app
            .world()
            .resource::<LiveBrainPresentationFrameResource>()
            .current
            .authoritative_world_tick;
        app.world_mut()
            .resource_mut::<LiveBrainPresentationFrameResource>()
            .current =
            LiveBrainPresentationFrame::try_new(Vec::new(), tick, objects.to_vec()).unwrap();
    }

    #[test]
    fn carried_grip_turns_with_displayed_heading_between_ticks_and_resets_on_drop() {
        let (mut app, mut objects, roots) = carried_fixture(true);
        objects[0].body_yaw = std::f32::consts::PI;
        objects[2].position.x = 3.5;
        replace_objects(&mut app, &objects);
        let id = objects[2].id;
        app.world_mut()
            .entity_mut(roots[0])
            .insert(hearthling::HearthlingVisual::new(Default::default()));
        // The world grip points along -X, the displayed creature still faces +Z.
        app.update();
        assert!(care_position(&mut app, id).abs_diff_eq(Vec3::new(3.0, 2.30, 5.5), 1e-5));

        app.world_mut()
            .get_mut::<Transform>(roots[0])
            .unwrap()
            .rotation = hearthling::body_rotation(0.0);
        for _ in 0..2 {
            app.world_mut().run_schedule(PostUpdate);
            assert!(care_position(&mut app, id).abs_diff_eq(Vec3::new(3.5, 2.30, 5.0), 1e-5));
        }

        objects[2].carried_by = None;
        replace_objects(&mut app, &objects);
        app.update();
        assert_eq!(
            care_position(&mut app, id),
            Vec3::new(3.5, 2.0 + keepsake_lift(&objects[2]), 6.0)
        );
    }

    #[test]
    fn carried_care_objects_fall_back_when_carrier_is_despawned_missing_or_mismatched() {
        let (mut app, mut objects, roots) = carried_fixture(true);
        app.update();
        assert_eq!(
            care_position(&mut app, objects[2].id),
            Vec3::new(3.5, 2.30, 5.0)
        );
        app.world_mut().despawn(roots[0]);
        app.update();
        assert_eq!(
            care_position(&mut app, objects[2].id),
            Vec3::new(4.5, 2.30, 6.0)
        );
        // A stale root with the owner's organism ID and another stable ID must
        // not attach the food to that unrelated entity.
        app.world_mut()
            .get_mut::<ProductionCreatureAssemblyRoot>(roots[1])
            .unwrap()
            .organism_id = OrganismId(11);
        app.update();
        assert_eq!(
            care_position(&mut app, objects[2].id),
            Vec3::new(4.5, 2.30, 6.0)
        );
        objects.remove(0);
        replace_objects(&mut app, &objects);
        app.update();
        assert_eq!(
            care_position(&mut app, objects[1].id),
            Vec3::new(4.5, 2.30, 6.0)
        );
    }

    #[test]
    fn carried_care_objects_keep_consumption_regrowth_and_removal_lifecycle() {
        let (mut app, mut objects, _) = carried_fixture(true);
        app.update();
        let old_entity = care_entity(&mut app, objects[2].id).unwrap();
        objects[2].consumed = true;
        replace_objects(&mut app, &objects);
        app.update();
        assert!(care_entity(&mut app, objects[2].id).is_none());
        assert!(app.world().get_entity(old_entity).is_err());
        objects[2].consumed = false;
        objects[2].carried_by = None;
        objects[2].position = Vec3f::new(12.0, 2.0, 13.0);
        replace_objects(&mut app, &objects);
        app.update();
        assert_ne!(care_entity(&mut app, objects[2].id).unwrap(), old_entity);
        assert_eq!(
            care_position(&mut app, objects[2].id),
            Vec3::new(12.0, 2.0 + keepsake_lift(&objects[2]), 13.0)
        );
        let removed_id = objects.remove(2).id;
        replace_objects(&mut app, &objects);
        app.update();
        assert!(care_entity(&mut app, removed_id).is_none());
    }
}
