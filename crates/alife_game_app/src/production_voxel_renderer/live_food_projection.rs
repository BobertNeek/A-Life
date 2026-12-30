//! Care objects follow canonical physical appearance, placement and carrying.
use super::*;
use alife_world::{island_dressing::IslandCareKind, FoodVariety};
use bevy::gltf::GltfAssetLabel;
use bevy::prelude::*;

mod botany;

#[derive(Component)]
pub(super) struct LiveCareObject(pub(super) WorldEntityId);
#[cfg(feature = "production-voxel-frontend")]
pub(super) const CLAY_OFFSET: f32 = CLAY_RADIUS - 0.30;
#[cfg(feature = "production-voxel-frontend")]
pub(super) const CLAY_RADIUS: f32 = alife_world::island_dressing::CLAY_BALL_RADIUS;
#[derive(Component)]
pub(super) struct CareArt {
    asset: &'static str,
}

// The hand can reframe the model after projection. Keep its unmodified
// local pose available even when the world is paused.
#[derive(Component, PartialEq)]
pub(super) struct FoodArt {
    pub(super) id: WorldEntityId,
    pub(super) local: Transform,
}
#[cfg_attr(
    not(feature = "gpu-runtime"),
    expect(
        dead_code,
        reason = "Lighting always identifies lanterns by this component. Only live animation reads the phase."
    )
)]
#[derive(Component)]
pub(super) struct LanternLight(f32);
#[cfg(feature = "gpu-runtime")]
#[derive(Component)]
pub(super) struct EggLight(WorldEntityId);
#[cfg(feature = "gpu-runtime")]
#[derive(Component)]
pub(super) struct LanternPearLight(f32);

pub(super) fn care_object_center(
    object: &alife_world::WorldObject,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Vec3 {
    grounded_object_origin(object.position, terrain_bound, surface) + Vec3::Y * keepsake_lift(object)
}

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
    sole * (Vec3::from_array(object.grounded_physical.shape) * 0.3 + Vec3::splat(0.1)).y
}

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
    let yaw = Quat::from_rotation_y((id.raw() % 4096) as f32 * 2.399_963);
    let offset = if asset == "sweet_root" { 0.27 } else { 0.0 };
    let props = match asset {
        "lantern_pear" | "golden_peach" | "sun_fig" | "honey_melon" | "sunberry_cluster" => {
            let w = 0.96 + (id.raw().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as f32 * (0.08 / 255.);
            Vec3::new(w, 1. / (w * w), w)
        }
        _ => Vec3::ONE,
    };
    Transform::from_translation(yaw * Vec3::X * offset - Vec3::Y * (lift / scale)).with_rotation(yaw).with_scale(props)
}

pub(super) fn grounded_object_origin(
    position: Vec3f,
    terrain_bound: bool,
    surface: &creature_grounding::RenderedTerrainSurface,
) -> Vec3 {
    let r = world_position_for_render(position, terrain_bound);
    let g = Vec3::new(r.x, 0.0, r.z);
    g + Vec3::Y * if terrain_bound { r.y } else { surface.height(g).unwrap_or(0.44) + r.y }
}

fn care_point_light(intensity: f32, range: f32, color: Color, radius: f32) -> PointLight {
    PointLight { intensity, range, color, radius, shadow_maps_enabled: false, ..default() }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn sync_care_objects(
    mut commands: Commands,
    highlands: Option<Res<creature_grounding::SelectedTerrain>>,
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    surface: Res<creature_grounding::RenderedTerrainSurface>,
    server: Option<Res<AssetServer>>,
    harvest: Option<botany::HarvestAssets>,
    #[cfg(feature = "production-voxel-frontend")] clay: Option<Res<hearthling::ferracotta::birth::Clay>>,
    #[cfg(feature = "gpu-runtime")] runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    mut object_entities: Query<(Entity, &LiveCareObject, &mut Transform, Option<&Children>)>,
    mut art_entities: Query<
        (&mut CareArt, &mut WorldAssetRoot, &mut Transform, Option<&mut FoodArt>),
        Without<LiveCareObject>,
    >,
) {
    if let (Some(server), Some(mut harvest)) = (server.as_deref(), harvest) {
        harvest.finish_loaded(server, &mut commands);
    }
    let Some(frame) = frame else { return };
    if !frame.is_changed() {
        return;
    }
    #[cfg(feature = "gpu-runtime")]
    let live = runtime.as_ref().map(|r| r.runtime.world());
    #[cfg(not(feature = "gpu-runtime"))]
    let live: Option<&alife_world::HeadlessWorld> = None;
    let (tick, climate, dressing) = (
        frame.current.authoritative_world_tick.raw(),
        live.and_then(alife_world::HeadlessWorld::island_climate),
        live.and_then(alife_world::HeadlessWorld::island_dressing_state),
    );
    let prey: BTreeSet<_> =
        dressing.into_iter().flat_map(|s| s.wildlife.iter().filter_map(|a| a.prey.map(WorldEntityId::raw))).collect();
    let care = |id| live.and_then(|w| w.island_care(id));
    let asset = |o: &alife_world::WorldObject| {
        if let Some(c) = care(o.id) {
            return (c.kind.asset(), c.scale);
        }
        match o.kind {
            WorldObjectKind::Ball => ("stitched_ball", 1.0),
            WorldObjectKind::ActivityToy => ("toy_drum", 1.0),
            _ => {
                let (v, s) = live.and_then(|w| w.island_food(o.id)).map_or((FoodVariety::LanternPear, 1.), |f| {
                    (
                        f.visible_variety(),
                        if f.variety == FoodVariety::HoneyMelon {
                            (f32::from(f.bites_left.max(1)) / 3.).cbrt()
                        } else {
                            1.
                        },
                    )
                });
                (v.island_asset(), s)
            }
        }
    };
    let load =
        |s: &AssetServer, a| s.load(GltfAssetLabel::Scene(0).from_asset(format!("landscape/island-v2/props/{a}.glb")));
    let translation = |o: &alife_world::WorldObject| care_object_center(o, highlands.is_some(), &surface);
    let art_pose = |o: &alife_world::WorldObject, a: &str, scale: f32| {
        if o.kind == WorldObjectKind::Food {
            return food_pose(o.id, a, keepsake_lift(o), scale);
        }
        let care = care(o.id);
        let rock = dressing
            .and_then(|s| s.eggs.get(&o.id.raw()))
            .filter(|e| e.hatch_at.raw().saturating_sub(tick) < 180)
            .map_or(0., |e| {
                let u = 1.0 - (e.hatch_at.raw().saturating_sub(tick) as f32 / 180.0).clamp(0.0, 1.0);
                (tick as f32 * (0.22 + 0.24 * u)).sin() * (0.11 + 0.12 * u)
            });
        let motion =
            care.filter(|c| matches!(c.kind, IslandCareKind::Swing | IslandCareKind::WindChimes)).map_or(rock, |c| {
                let age = c.struck_at.map_or(100, |at| tick.saturating_sub(at.raw())) as f32;
                (age * 0.23).sin() * (1. - age / 45.).max(0.) * 0.13
            });
        Transform::from_xyz(0., -keepsake_lift(o), 0.)
            .with_rotation(Quat::from_rotation_y(care.map_or(0., |c| c.yaw)) * Quat::from_rotation_z(motion))
            .with_scale(Vec3::splat(scale))
    };

    let mut objects: BTreeMap<_, _> = frame
        .current
        .objects()
        .filter(|o| {
            !o.consumed
                && !prey.contains(&o.id.raw())
                && (matches!(o.kind, WorldObjectKind::Food | WorldObjectKind::Ball | WorldObjectKind::ActivityToy)
                    || care(o.id).is_some())
        })
        .map(|o| (o.id.raw(), o))
        .collect();

    for (entity, marker, mut tf, children) in &mut object_entities {
        let Some(o) = objects.remove(&marker.0.raw()) else {
            commands.entity(entity).despawn();
            continue;
        };
        let next = translation(o);
        let travel = (next - tf.translation).with_y(0.);
        let dist = travel.length();
        if matches!(o.kind, WorldObjectKind::Ball | WorldObjectKind::Food)
            && o.carried_by.is_none()
            && (0.0001..=0.72).contains(&dist)
        {
            tf.rotate(Quat::from_axis_angle(Vec3::Y.cross(travel) / dist, dist / o.radius.max(0.18)));
        }
        if tf.translation != next {
            tf.translation = next;
        }
        let (next_asset, scale) = asset(o);
        let food = o.kind == WorldObjectKind::Food;
        let mut resize = food && tf.scale != Vec3::splat(scale);
        if resize {
            tf.scale = Vec3::splat(scale);
        }
        for child in children.into_iter().flatten() {
            if let Ok((mut art, mut scene, mut pose, model)) = art_entities.get_mut(*child) {
                if art.asset != next_asset {
                    if let Some(s) = server.as_ref() {
                        scene.0 = load(s, next_asset);
                        art.asset = next_asset;
                        resize |= food;
                    }
                }
                let local = art_pose(o, next_asset, scale);
                if let Some(mut model) = model {
                    model.set_if_neq(FoodArt { id: o.id, local });
                }
                pose.set_if_neq(local);
            }
        }
        if resize {
            commands.entity(entity).insert(groundlight::ContactArea::new(food_contact_radius(next_asset, scale)));
        }
    }

    let evening =
        climate.is_some_and(|c| matches!(c.phase(), alife_world::DayPhase::Dusk | alife_world::DayPhase::Night));
    for (id, o) in objects {
        let (a, scale) = asset(o);
        let mut root = Transform::from_translation(translation(o));
        let radius = if o.kind == WorldObjectKind::Food {
            root.scale = Vec3::splat(scale);
            food_contact_radius(a, scale)
        } else {
            o.radius
        };
        commands
            .spawn((
                Name::new(o.label.clone()),
                LiveCareObject(WorldEntityId(id)),
                groundlight::ContactArea::new(radius),
                Fvr04ProductionRuntimeSceneRoot,
                root,
                Visibility::default(),
            ))
            .with_children(|parent| {
                let Some(server) = server.as_ref() else { return };
                #[cfg(feature = "production-voxel-frontend")]
                if let Some(clay) = clay.as_ref().filter(|_| care(o.id).is_some_and(|c| c.kind == IslandCareKind::Egg))
                {
                    parent
                        .spawn((
                            hearthling::ferracotta::birth::Ball::new(WorldEntityId(id)),
                            Mesh3d(clay.ball.clone()),
                            MeshMaterial3d(clay.surface.clone()),
                            Transform::from_xyz(0., CLAY_OFFSET, 0.),
                        ))
                        .with_child((
                            EggLight(WorldEntityId(id)),
                            care_point_light(0., 2., Color::srgb(1., 0.74, 0.48), 0.12),
                            Transform::default(),
                        ));
                    return;
                }
                let local = art_pose(o, a, scale);
                let mut model = parent.spawn((CareArt { asset: a }, WorldAssetRoot(load(server, a)), local));
                if o.kind == WorldObjectKind::Food {
                    model.insert(FoodArt { id: o.id, local });
                }
                let art = model.id();
                if care(o.id).is_some_and(|c| c.kind == IslandCareKind::Lantern) {
                    parent.commands().spawn((
                        ChildOf(art),
                        LanternLight((id % 1024) as f32 * 2.399_963),
                        care_point_light(if evening { 3450. } else { 0. }, 10.4, Color::srgb(1., 0.65, 0.31), 0.19),
                        Transform::from_xyz(0.18, 0.965, 0.),
                    ));
                } else if care(o.id).is_some_and(|c| c.kind == IslandCareKind::Egg) {
                    parent.commands().spawn((
                        ChildOf(art),
                        #[cfg(feature = "gpu-runtime")]
                        EggLight(WorldEntityId(id)),
                        care_point_light(0., 3.4, Color::srgb(1.0, 0.80, 0.44), 0.12),
                        Transform::from_xyz(0., 0.32, 0.),
                    ));
                } else if a == "lantern_pear" {
                    parent.commands().spawn((
                        ChildOf(art),
                        #[cfg(feature = "gpu-runtime")]
                        LanternPearLight((id % 1024) as f32 * std::f32::consts::GOLDEN_RATIO),
                        care_point_light(if evening { 280. } else { 0. }, 2.2, Color::srgb(1.0, 0.74, 0.34), 0.08),
                        Transform::from_xyz(0., 0.18, 0.),
                    ));
                }
            });
    }
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::type_complexity, reason = "Bevy injects independent system parameters and query filters.")]
pub(super) fn animate_lanterns(
    runtime: Option<NonSend<ProductionGpuBrainRuntimeResource>>,
    time: Res<Time>,
    mut lights: Query<(&LanternLight, &mut PointLight), (Without<EggLight>, Without<LanternPearLight>)>,
    mut egg_lights: Query<(&EggLight, &mut PointLight), (Without<LanternLight>, Without<LanternPearLight>)>,
    mut pear_lights: Query<(&LanternPearLight, &mut PointLight), (Without<LanternLight>, Without<EggLight>)>,
) {
    let world = runtime.as_ref().map(|r| r.runtime.world());
    let evening = world
        .and_then(|w| w.island_climate())
        .is_some_and(|c| matches!(c.phase(), alife_world::DayPhase::Dusk | alife_world::DayPhase::Night));
    let t = time.elapsed_secs();
    for (p, mut l) in &mut lights {
        l.intensity =
            if evening { 3450. * (1. + 0.07 * (t * 10. + p.0).sin() + 0.03 * (t * 21. - p.0).sin()) } else { 0. };
    }
    let (tick, dressing) = (world.map_or(0, |w| w.tick().raw()), world.and_then(|w| w.island_dressing_state()));
    for (el, mut l) in &mut egg_lights {
        l.intensity = dressing
            .and_then(|s| s.eggs.get(&el.0.raw()))
            .filter(|e| e.hatch_at.raw().saturating_sub(tick) < 180)
            .map_or(0., |e| {
                let u = 1.0 - (e.hatch_at.raw().saturating_sub(tick) as f32 / 180.0).clamp(0.0, 1.0);
                (850. + 1650. * u) * (0.65 + 0.35 * (t * (4.0 + 6.0 * u)).sin())
            });
    }
    for (p, mut l) in &mut pear_lights {
        l.intensity = if evening { 280. * (0.85 + 0.15 * (t * 2.4 + p.0).sin()) } else { 0. };
    }
}

pub(super) fn align_carried_care_objects(
    frame: Option<Res<LiveBrainPresentationFrameResource>>,
    roots: Query<
        (&ProductionCreatureAssemblyRoot, &Transform, Has<hearthling::HearthlingVisual>),
        Without<LiveCareObject>,
    >,
    mut objects: Query<(&LiveCareObject, &mut Transform), Without<ProductionCreatureAssemblyRoot>>,
) {
    let Some(frame) = frame else { return };
    let mut carrier_poses: Option<BTreeMap<_, _>> = None;
    for (marker, mut tf) in &mut objects {
        let Some(o) = frame.current.object(marker.0) else { continue };
        let pos = world_position_for_render(o.position, false);
        let pos = o
            .carried_by
            .and_then(|carrier| {
                let poses = carrier_poses.get_or_insert_with(|| {
                    roots
                        .iter()
                        .filter_map(|(root, rtf, rigged)| {
                            let c = frame.current.object(root.stable_id)?;
                            if c.kind != WorldObjectKind::Agent || c.organism_id != Some(root.organism_id) {
                                return None;
                            }
                            let turn = if rigged {
                                rtf.rotation * hearthling::body_rotation(c.body_yaw).inverse()
                            } else {
                                Quat::IDENTITY
                            };
                            Some((
                                root.organism_id.raw(),
                                (world_position_for_render(c.position, false), rtf.translation, turn),
                            ))
                        })
                        .collect()
                });
                poses.get(&carrier.raw()).copied()
            })
            .map_or(pos, |(origin, disp, turn)| disp + turn * (pos - origin).with_y(0.0));
        if tf.translation.x.to_bits() != pos.x.to_bits() || tf.translation.z.to_bits() != pos.z.to_bits() {
            tf.translation.x = pos.x;
            tf.translation.z = pos.z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surface_with_height(h: Option<f32>) -> creature_grounding::RenderedTerrainSurface {
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
        if let Some(h) = h {
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0., h, 0.], [0., h, 1.], [1., h, 1.], [1., h, 0.]]);
        }
        creature_grounding::RenderedTerrainSurface::from_meshes([&mesh], 1.0)
    }

    #[test]
    fn picking_and_care_object_centers_share_surfaces_and_reject_carried_or_consumed() {
        for mode in [
            None,
            Some(Fvr03ProductionVoxelCameraMode::OrthographicIsometric),
            Some(Fvr03ProductionVoxelCameraMode::Orbit),
        ] {
            let (ray, g_pos, f_pos) = if let Some(m) = mode {
                let cam = production_camera_transform(m, 32.0);
                let (dir, center) = (cam.forward(), *cam.forward() * (0.30 / cam.forward().y));
                let hz = Vec3::new(dir.x, 0.0, dir.z).normalize();
                let g = center - hz * 0.1 + Vec3::new(-hz.z, 0.0, hz.x) * 0.4;
                (
                    bevy::shape::Ray3d::new(-*dir * cam.translation.length(), dir),
                    Vec3f::new(g.x, g.z, 0.0),
                    Vec3f::new(center.x, center.z, 0.0),
                )
            } else {
                (
                    bevy::shape::Ray3d::new(
                        Vec3::new(0., 2., -2.),
                        bevy::math::Dir3::new(Vec3::new(0., -1., 1.)).unwrap(),
                    ),
                    Vec3f::new(0.4, -0.3, 0.),
                    Vec3f::new(0., -0.2, 0.),
                )
            };
            for rev in [false, true] {
                let mut foods = [("grazed", g_pos), ("front", f_pos)];
                if rev {
                    foods.reverse();
                }
                let mut b = alife_world::HeadlessScenarioBuilder::new(4281);
                for (l, p) in foods {
                    b = b.food(l, p, 0.25);
                }
                let mut world = b.build().unwrap();
                world
                    .enable_terrain_for_new_game(
                        alife_world::WorldTerrain::new(
                            alife_world::TerrainData {
                                width: 17,
                                depth: 17,
                                origin_x: -2.,
                                origin_z: -2.,
                                spacing: 0.25,
                                heights: vec![0.; 289],
                                obstacles: vec![],
                                water_level: None,
                            },
                            alife_world::LocomotionLimits::default(),
                        )
                        .unwrap(),
                        Vec3f::ZERO,
                    )
                    .unwrap();
                let (front, surface) = (world.entity_id("front").unwrap(), surface_with_height(None));
                let frame =
                    LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), world.object_snapshots()).unwrap();
                let gnd = ray.get_point(ray.intersect_plane(Vec3::ZERO, InfinitePlane3d::default()).unwrap());
                assert!(
                    pick_live_object_body_with_chime(&frame, true, &surface, &ray, gnd, None).unwrap().1 == front
                        && pick_live_food(&frame, true, &surface, &ray, gnd).unwrap().1 == front
                );
            }
        }
        for terrain_bound in [false, true] {
            for surface_height in [Some(0.9), None] {
                let world = alife_world::HeadlessScenarioBuilder::new(7)
                    .food("apple", Vec3f::new(0.5, 2.0, 0.5), 0.25)
                    .toy("player-plaything", Vec3f::new(2.5, 4.0, -3.5), true)
                    .build()
                    .unwrap();
                let orig = world.object_snapshots();
                let fid = orig.iter().find(|o| o.kind == WorldObjectKind::Food).unwrap().id;
                let mut app = App::new();
                app.insert_resource(LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap())
                    .insert_resource(surface_with_height(surface_height))
                    .insert_resource(Assets::<Mesh>::default())
                    .insert_resource(Assets::<StandardMaterial>::default())
                    .add_systems(Update, sync_care_objects);
                if terrain_bound {
                    app.insert_resource(creature_grounding::SelectedTerrain(alife_world::island_terrain()));
                }
                app.update();
                assert_eq!(app.world_mut().query::<(&LiveCareObject, &Transform)>().iter(app.world()).count(), 2);
                let mut objs = orig.clone();
                objs[0].position.y = 5.0;
                app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().current =
                    LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objs).unwrap();
                app.update();
                let center = app
                    .world_mut()
                    .query::<(&LiveCareObject, &Transform)>()
                    .iter(app.world())
                    .find(|(m, _)| m.0 == fid)
                    .unwrap()
                    .1
                    .translation;
                let (surface, frame) = (
                    app.world().resource::<creature_grounding::RenderedTerrainSurface>(),
                    &app.world().resource::<LiveBrainPresentationFrameResource>().current,
                );
                assert_eq!(center, care_object_center(frame.object(fid).unwrap(), terrain_bound, surface));
                let (ray, ghit) =
                    (bevy::shape::Ray3d::new(center - Vec3::X * 2.0, bevy::math::Dir3::X), Vec3::new(4.0, 0.0, 0.5));
                assert!(
                    pick_live_object_body_with_chime(frame, terrain_bound, surface, &ray, ghit, None).unwrap().1 == fid
                        && pick_live_food(frame, terrain_bound, surface, &ray, ghit).unwrap().1 == fid
                );
                for (carried_by, consumed) in [(Some(OrganismId(11)), false), (None, true), (None, false)] {
                    let mut objs = orig.clone();
                    objs[0].carried_by = carried_by;
                    objs[0].consumed = consumed;
                    let f = LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objs).unwrap();
                    let r = bevy::shape::Ray3d::new(
                        care_object_center(&orig[0], terrain_bound, surface) - Vec3::X * 2.0,
                        bevy::math::Dir3::X,
                    );
                    let want = (carried_by.is_none() && !consumed).then_some(fid);
                    assert!(
                        pick_live_object_body_with_chime(&f, terrain_bound, surface, &r, ghit, None).map(|h| h.1)
                            == want
                            && pick_live_food(&f, terrain_bound, surface, &r, ghit).map(|h| h.1) == want
                    );
                }
            }
        }
    }

    #[derive(Resource, Default)]
    struct DisplayedCarrierPositions(BTreeMap<u64, Vec3>);
    fn present_carriers(
        pos: Res<DisplayedCarrierPositions>,
        mut roots: Query<(&ProductionCreatureAssemblyRoot, &mut Transform)>,
    ) {
        for (r, mut tf) in &mut roots {
            if let Some(p) = pos.0.get(&r.organism_id.raw()) {
                tf.translation = *p;
            }
        }
    }

    #[test]
    fn carried_grip_tracks_carrier_heading_drop_fallback_and_lifecycle() {
        let mk = || {
            let world = alife_world::HeadlessScenarioBuilder::new(7)
                .agent("carrier", OrganismId(11), Vec3f::new(4., 2., 6.))
                .agent("other", OrganismId(22), Vec3f::new(-8., 2., -9.))
                .food("held", Vec3f::new(4.5, 2., 6.), 0.25)
                .food("loose", Vec3f::new(10., 2., 10.), 0.25)
                .build()
                .unwrap();
            let mut objs = world.object_snapshots();
            objs[2].carried_by = Some(OrganismId(11));
            let frame = LiveBrainPresentationFrame::try_new(Vec::new(), world.tick(), objs.clone()).unwrap();
            let mut app = App::new();
            app.insert_resource(LiveBrainPresentationFrameResource { previous: frame.clone(), current: frame })
                .insert_resource(surface_with_height(None))
                .insert_resource(Assets::<Mesh>::default())
                .insert_resource(Assets::<StandardMaterial>::default())
                .insert_resource(creature_grounding::SelectedTerrain(alife_world::island_terrain()))
                .insert_resource(DisplayedCarrierPositions(BTreeMap::from([
                    (11, Vec3::new(3., 99., 5.)),
                    (22, Vec3::new(90., 88., 90.)),
                ])));
            let roots: [Entity; 2] = std::array::from_fn(|i| {
                app.world_mut()
                    .spawn((
                        ProductionCreatureAssemblyRoot {
                            stable_id: objs[i].id,
                            organism_id: objs[i].organism_id.unwrap(),
                            display_only: true,
                        },
                        Transform::from_translation(Vec3::new(
                            objs[i].position.x,
                            objs[i].position.y,
                            objs[i].position.z,
                        )),
                    ))
                    .id()
            });
            configure_production_voxel_presentation_schedule(&mut app);
            app.add_systems(
                Update,
                (
                    sync_care_objects.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection),
                    present_carriers.in_set(ProductionVoxelPresentationSet::ProceduralAnimation),
                ),
            );
            (app, objs, roots)
        };
        let care_ent = |app: &mut App, id| {
            app.world_mut()
                .query::<(Entity, &LiveCareObject)>()
                .iter(app.world())
                .find_map(|(e, m)| (m.0 == id).then_some(e))
        };
        let care_pos = |app: &mut App, id| {
            let entity = care_ent(app, id).unwrap();
            app.world().get::<Transform>(entity).unwrap().translation
        };
        let set_objs = |app: &mut App, objs: &[alife_world::WorldObject]| {
            let t = app.world().resource::<LiveBrainPresentationFrameResource>().current.authoritative_world_tick;
            app.world_mut().resource_mut::<LiveBrainPresentationFrameResource>().current =
                LiveBrainPresentationFrame::try_new(Vec::new(), t, objs.to_vec()).unwrap();
        };

        let (mut app, mut objs, roots) = mk();
        objs[0].body_yaw = std::f32::consts::PI;
        objs[2].position.x = 3.5;
        set_objs(&mut app, &objs);
        let id = objs[2].id;
        app.world_mut().entity_mut(roots[0]).insert(hearthling::HearthlingVisual::new(default()));
        app.update();
        assert!(care_pos(&mut app, id).abs_diff_eq(Vec3::new(3.0, 2.30, 5.5), 1e-5));
        app.world_mut().get_mut::<Transform>(roots[0]).unwrap().rotation = hearthling::body_rotation(0.0);
        for _ in 0..2 {
            app.world_mut().run_schedule(PostUpdate);
            assert!(care_pos(&mut app, id).abs_diff_eq(Vec3::new(3.5, 2.30, 5.0), 1e-5));
        }
        objs[2].carried_by = None;
        set_objs(&mut app, &objs);
        app.update();
        assert_eq!(care_pos(&mut app, id), Vec3::new(3.5, 2.0 + keepsake_lift(&objs[2]), 6.0));

        let (mut app, mut objs, roots) = mk();
        app.update();
        assert_eq!(care_pos(&mut app, objs[2].id), Vec3::new(3.5, 2.30, 5.0));
        app.world_mut().despawn(roots[0]);
        app.update();
        assert_eq!(care_pos(&mut app, objs[2].id), Vec3::new(4.5, 2.30, 6.0));
        app.world_mut().get_mut::<ProductionCreatureAssemblyRoot>(roots[1]).unwrap().organism_id = OrganismId(11);
        app.update();
        assert_eq!(care_pos(&mut app, objs[2].id), Vec3::new(4.5, 2.30, 6.0));
        let old = care_ent(&mut app, objs[2].id).unwrap();
        objs[2].consumed = true;
        set_objs(&mut app, &objs);
        app.update();
        assert!(care_ent(&mut app, objs[2].id).is_none() && app.world().get_entity(old).is_err());
        objs[2].consumed = false;
        objs[2].carried_by = None;
        objs[2].position = Vec3f::new(12., 2., 13.);
        set_objs(&mut app, &objs);
        app.update();
        assert!(
            care_ent(&mut app, objs[2].id).unwrap() != old
                && care_pos(&mut app, objs[2].id) == Vec3::new(12., 2. + keepsake_lift(&objs[2]), 13.)
        );
        let removed = objs.remove(2).id;
        set_objs(&mut app, &objs);
        app.update();
        assert!(care_ent(&mut app, removed).is_none());
    }
}
