//! Render the world-owned sanctuary layout using its authored glTF scenes.
use super::*;
mod craft;
mod playthings;
mod roof;
mod roots;
mod shrine;
use alife_world::island_dressing::island_dressing;
use alife_world::sanctuary::{sanctuary_placements, SanctuaryModel};
use bevy::camera::primitives::Aabb;
use bevy::gltf::GltfAssetLabel;
use bevy::math::bounding::{Aabb3d, RayCast3d};
use bevy::{
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

#[derive(Asset, TypePath, AsBindGroup, Clone)]
struct Flame {
    #[uniform(100)]
    radiance: Vec4,
}

impl MaterialExtension for Flame {
    fn fragment_shader() -> ShaderRef {
        "shaders/island_flame.wgsl".into()
    }
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

type Fire = ExtendedMaterial<StandardMaterial, Flame>;

#[derive(Resource)]
struct HearthMaterial(Handle<Fire>);

pub(super) fn install(app: &mut App) {
    app.add_observer(playthings::dress);
    app.add_plugins(MaterialPlugin::<Fire>::default());
    let fire = app.world_mut().resource_mut::<Assets<Fire>>().add(Fire {
        base: StandardMaterial {
            alpha_mode: bevy::render::alpha::AlphaMode::Blend,
            cull_mode: None,
            double_sided: true,
            ..default()
        },
        extension: Flame {
            radiance: Vec4::new(5.2, 1.34, 0.11, 1.),
        },
    });
    app.insert_resource(HearthMaterial(fire));
}

// Local origin of the two intersecting fire planes in the pavilion GLB.
const COALS: Vec3 = Vec3::new(0., 0.21, -2.13);

#[derive(Component)]
struct SanctuaryLod {
    scenes: [Handle<Scene>; 3],
    active: usize,
}

#[derive(Component)]
struct CanopyLeaf(Entity);

#[derive(Component)]
struct DressingRange(bool);

#[derive(Component)]
struct DressingShadow(Entity);

#[derive(Resource)]
struct Dressing {
    active: BTreeMap<usize, (Entity, usize)>,
    models: BTreeMap<String, [Handle<Scene>; 3]>,
    next_update: f32,
}

#[derive(Component)]
struct SmallDressing;

#[derive(Component)]
struct HearthLight {
    emberstone: bool,
}

#[derive(Component)]
pub(super) struct PavilionBounce;

#[derive(Component)]
struct RainPuddle;

#[derive(Component)]
struct EmberMote {
    source: Vec3,
    index: u8,
    emberstone: bool,
}

pub(super) fn start(world: &mut World, terrain: &alife_world::WorldTerrain) {
    let server = world.resource::<AssetServer>().clone();
    let mote_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Sphere::new(0.031).mesh().uv(8, 4));
    let mote_material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.57, 0.16),
            emissive: LinearRgba::rgb(13.0, 4.6, 0.28),
            ..default()
        });
    spawn_puddles(world, terrain);
    #[cfg(feature = "gpu-runtime")]
    let dressed = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .is_some_and(|runtime| runtime.runtime.world().island_dressing_state().is_some());
    #[cfg(not(feature = "gpu-runtime"))]
    let dressed = false;
    if dressed {
        foliage::distant_canopy(world);
        world.insert_resource(Dressing {
            active: BTreeMap::new(),
            models: BTreeMap::new(),
            next_update: 0.,
        });
    } else {
        world.remove_resource::<Dressing>();
    }
    for placement in sanctuary_placements(terrain) {
        let model = placement.model;
        let path = format!("landscape/island-v2/sanctuary/{}.glb", model.asset());
        let load = |lod| server.load::<Scene>(GltfAssetLabel::Scene(lod).from_asset(path.clone()));
        let mut pose = Transform::from_xyz(
            placement.position.x,
            placement.position.y,
            placement.position.z,
        )
        .with_rotation(Quat::from_rotation_y(placement.yaw))
        .with_scale(Vec3::splat(placement.scale));
        if !dressed || model == SanctuaryModel::Emberstone {
            align_landmark(&mut pose, model.asset(), terrain.surface());
            let mut root = world.spawn((
                Name::new(model.asset()),
                SceneRoot(load(0)),
                pose,
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ));
            root.observe(configure_scene);
            if model.has_lod() {
                root.insert(SanctuaryLod {
                    scenes: std::array::from_fn(load),
                    active: 0,
                });
            }
        }
        if matches!(model, SanctuaryModel::Pavilion | SanctuaryModel::Emberstone) {
            let emberstone = model == SanctuaryModel::Emberstone;
            let offset = if emberstone {
                Vec3::new(0., 0.83, 0.)
            } else {
                COALS + Vec3::new(0., 0.49, 0.32)
            };
            let source = pose.transform_point(offset);
            world.spawn((
                Name::new(if emberstone {
                    "Volcanic glow"
                } else {
                    "Pavilion firelight"
                }),
                Transform::from_translation(source),
                HearthLight { emberstone },
                PointLight {
                    intensity: if emberstone { 2800. } else { 19_000. },
                    color: Color::srgb(1., 0.54, 0.18),
                    range: if emberstone { 5.8 } else { 6.0 },
                    radius: if emberstone { 0.24 } else { 0.20 },
                    shadows_enabled: !emberstone,
                    ..default()
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            if !emberstone {
                // Warm light reflected from the thatch reaches faces turned away from the fire.
                let bounce = pose.transform_point(Vec3::new(0., 2.30, 1.35));
                world.spawn((
                    Name::new("Pavilion reflected firelight"),
                    PavilionBounce,
                    Transform::from_translation(bounce).looking_to(Vec3::NEG_Y, Vec3::Z),
                    SpotLight {
                        color: Color::srgb(1., 0.80, 0.58),
                        intensity: 0.,
                        range: 4.2,
                        radius: 0.65,
                        inner_angle: 0.78,
                        outer_angle: 1.22,
                        shadows_enabled: false,
                        ..default()
                    },
                    Visibility::Hidden,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
            let mote_source = pose.transform_point(if emberstone {
                Vec3::new(0., 0.83, 0.)
            } else {
                COALS + Vec3::new(0., 0.18, 0.11)
            });
            for index in 0..10 {
                world.spawn((
                    EmberMote {
                        source: mote_source,
                        index,
                        emberstone,
                    },
                    Mesh3d(mote_mesh.clone()),
                    MeshMaterial3d(mote_material.clone()),
                    Transform::from_translation(mote_source),
                    Visibility::Hidden,
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
    }
    spawn_mist_falls_cliff_rocks(world, terrain, &server);
}

fn align_landmark(pose: &mut Transform, kind: &str, surface: &alife_world::TerrainSurface) {
    if !matches!(
        kind,
        "mossy_boulder_a" | "mossy_boulder_b" | "volcanic_emberstone" | "ancient_mother_tree"
    ) {
        return;
    }
    // IslandPlacement omits ground_normal. Reproduce build_island_dressing.py's
    // centred grade, including where the footprint crosses a triangle edge.
    // The anchor already includes the authored sink. Apply the tilt after yaw.
    const D: f32 = 0.22;
    let Vec3 { x, z, .. } = pose.translation;
    if let [Some(west), Some(east), Some(north), Some(south)] = [
        surface.bed_height(x - D, z),
        surface.bed_height(x + D, z),
        surface.bed_height(x, z - D),
        surface.bed_height(x, z + D),
    ] {
        let up = Vec3::new(west - east, 2. * D, north - south).normalize();
        pose.rotation = Quat::from_rotation_arc(Vec3::Y, up) * pose.rotation;
    }
}

fn spawn_mist_falls_cliff_rocks(
    world: &mut World,
    terrain: &alife_world::WorldTerrain,
    server: &AssetServer,
) {
    // Visual-only rocky crag outcrops dressing Mist Falls' steep heightfield rims
    // without altering authoritative `alife_world` layout or save digests.
    let surface = terrain.surface();
    let boulders = [
        (
            "mossy_boulder_b",
            7.2_f32,
            -156.2_f32,
            1.15_f32,
            1.25_f32,
            0.68_f32,
        ),
        ("mossy_boulder_a", 9.6, -155.6, 0.45, 1.45, 0.72),
        ("mossy_boulder_b", 12.8, -156.2, 1.72, 1.55, 0.78),
        ("mossy_boulder_a", 16.0, -153.4, 2.85, 1.35, 0.62),
        ("mossy_boulder_b", 10.6, -152.6, 0.95, 1.15, 0.58),
        ("mossy_boulder_a", -9.2, -155.8, 2.10, 1.35, 0.68),
        ("mossy_boulder_b", -12.6, -153.6, 0.30, 1.25, 0.58),
    ];
    for (asset, x, z, yaw, scale, sink) in boulders {
        let Some(y) = surface.bed_height(x, z) else {
            continue;
        };
        let path = format!("landscape/island-v2/sanctuary/{asset}.glb");
        let scene: Handle<Scene> = server.load(GltfAssetLabel::Scene(0).from_asset(path));
        let mut root = world.spawn((
            Name::new(format!("Mist Falls cliff {asset}")),
            SceneRoot(scene),
            Transform::from_xyz(x, y - sink, z)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(Vec3::splat(scale)),
            Fvr04ProductionRuntimeSceneRoot,
            bevy::picking::Pickable::IGNORE,
        ));
        root.observe(configure_scene);
    }
}

fn spawn_puddles(world: &mut World, terrain: &alife_world::WorldTerrain) {
    let mesh = world.resource_mut::<Assets<Mesh>>().add(Circle::new(1.));
    let material = world.resource::<materials::IslandMaterials>().puddle();
    for ([x, z], radius) in alife_world::sanctuary::RAIN_PUDDLES {
        if let Some((y, [dx, dz])) = terrain.surface().sample(x, z) {
            let normal = Vec3::new(-dx, 1., -dz).normalize();
            world.spawn((
                RainPuddle,
                Mesh3d(mesh.clone()),
                MeshMaterial3d(material.clone()),
                Transform::from_xyz(x, y + 0.04, z)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, normal))
                    .with_scale(Vec3::splat(radius)),
                Visibility::Hidden,
                NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
}

fn configure_scene(
    ready: On<bevy::scene::SceneInstanceReady>,
    children: Query<&Children>,
    names: Query<&Name>,
    parents: Query<&ChildOf>,
    meshes: Query<(&Mesh3d, Option<&MeshMaterial3d<StandardMaterial>>)>,
    mut shapes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    small: Query<(), With<SmallDressing>>,
    fire: Res<HearthMaterial>,
    mut commands: Commands,
) {
    let pavilion = names
        .get(ready.entity)
        .is_ok_and(|name| name.as_str() == SanctuaryModel::Pavilion.asset());
    let boulder = names.get(ready.entity).is_ok_and(|name| {
        matches!(
            name.as_str(),
            "mossy_boulder_a"
                | "mossy_boulder_b"
                | "Mist Falls cliff mossy_boulder_a"
                | "Mist Falls cliff mossy_boulder_b"
        )
    });
    for child in children.iter_descendants(ready.entity) {
        let mut entity = commands.entity(child);
        entity.insert(bevy::picking::Pickable::IGNORE);
        if meshes.contains(child) {
            entity.insert(PortraitObstacle);
            if boulder {
                entity.insert(portrait::Boulder);
            }
        }
        if pavilion {
            if let Ok((mesh, Some(material))) = meshes.get(child) {
                let part = |prefix: &str| {
                    std::iter::once(child)
                        .chain(parents.get(child).ok().map(ChildOf::parent))
                        .any(|id| names.get(id).is_ok_and(|n| n.as_str().starts_with(prefix)))
                };
                if part("Thatched_roof_Thatch_") {
                    craft::dress(&mut entity, mesh, material, &mut shapes, &mut materials);
                    entity.queue(roof::finish_reeds);
                } else if part("Frame_Timber_") {
                    if let Some(frame) = shapes.get(&mesh.0).and_then(roof::grain) {
                        entity.insert(Mesh3d(shapes.add(frame)));
                    }
                }
            }
        }
        if names
            .get(child)
            .is_ok_and(|name| name.as_str() == "Hearth_firelight_L0")
        {
            // The animated light replaces the embedded glTF preview light.
            entity.remove::<PointLight>();
        }
        if meshes.contains(child)
            && std::iter::once(child)
                .chain(parents.get(child).ok().map(ChildOf::parent))
                .any(|id| {
                    names
                        .get(id)
                        .is_ok_and(|name| name.as_str().starts_with("Hearth_HearthFlame_"))
                })
        {
            entity
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((MeshMaterial3d(fire.0.clone()), NotShadowCaster));
            continue;
        }
        if small.contains(ready.entity) {
            entity.insert(NotShadowCaster);
        } else if meshes.contains(child) {
            entity.insert(DressingShadow(ready.entity));
        }
        if let Ok(name) = names.get(child) {
            if name.as_str().starts_with("Canopy_") {
                entity.insert(CanopyLeaf(ready.entity));
            } else if ["Fruit_", "Ripe_berries_", "Body_Melon_L"]
                .iter()
                .any(|prefix| name.as_str().starts_with(prefix))
            {
                // The `alife_world` food objects supply the fruit a Hearthling can take.
                entity.insert(Visibility::Hidden);
            }
        }
        if meshes.contains(child) {
            let is_foliage = std::iter::once(child)
                .chain(
                    parents
                        .iter_ancestors(child)
                        .take_while(|ancestor| *ancestor != ready.entity),
                )
                .filter_map(|ancestor| names.get(ancestor).ok())
                .any(|name| {
                    let name = name.as_str();
                    [
                        "Canopy_", "Leaves", "Leaf_", "Fern_", "Reed_", "Frond_", "Petal_",
                    ]
                    .iter()
                    .any(|part| name.contains(part))
                });
            if is_foliage {
                entity.insert(foliage::WindSurface::Leaves);
            }
        }
    }
}

pub(in crate::production_voxel_renderer) fn update(world: &mut World) {
    let Some(climate) = atmosphere::world_climate(world) else {
        return;
    };
    let puddles = if climate.weather == alife_world::IslandWeather::Rain {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for mut visibility in world
        .query_filtered::<&mut Visibility, With<RainPuddle>>()
        .iter_mut(world)
    {
        visibility.set_if_neq(puddles);
    }
    let Some(camera) = world
        .query_filtered::<&Transform, With<Fvr03ProductionVoxelCamera>>()
        .iter(world)
        .next()
        .copied()
    else {
        return;
    };
    let focus = world
        .get_resource::<IslandAssets>()
        .map(|terrain| focus_on_surface(&camera, &terrain.surface))
        .unwrap_or(camera.translation);
    update_dressing(world, focus);
    for (pose, mut scene, mut lod) in world
        .query::<(&Transform, &mut SceneRoot, &mut SanctuaryLod)>()
        .iter_mut(world)
    {
        let distance = pose.translation.xz().distance(focus.xz());
        let level = if distance < 50. {
            0
        } else if distance < 150. {
            1
        } else {
            2
        };
        if lod.active != level {
            scene.0 = lod.scenes[level].clone();
            lod.active = level;
        }
    }
    // A wanderer behind a tree (even one outside the frame) used to erase
    // the entire tree. Clear the sightline for the followed creature, or for
    // a creature directly under the focus of the overhead care camera.
    let following = world
        .get_resource::<Fvr04ProductionCreatureFollowResource>()
        .filter(|follow| follow.enabled)
        .and_then(|follow| follow.target_stable_id);
    let overhead = camera.forward().y < -0.5;
    let creatures: Vec<_> = world
        .query::<(&Transform, &ProductionCreatureAssemblyRoot)>()
        .iter(world)
        .filter(|(pose, root)| match following {
            Some(id) => root.stable_id == id,
            None => overhead && pose.translation.xz().distance_squared(focus.xz()) < 2.5 * 2.5,
        })
        .map(|(pose, _)| pose.translation + Vec3::Y * 0.8)
        .collect();
    let mut blocked = std::collections::HashSet::new();
    if !creatures.is_empty() {
        for (pose, bounds, canopy) in world
            .query::<(&GlobalTransform, &Aabb, &CanopyLeaf)>()
            .iter(world)
        {
            let center = pose.transform_point(bounds.center.into());
            if center.distance_squared(focus) < 65.0_f32.powi(2)
                && !blocked.contains(&canopy.0)
                && canopy_blocks_view(pose, bounds, camera.translation, &creatures)
            {
                blocked.insert(canopy.0);
            }
        }
    }
    for (entity, range, mut visibility) in world
        .query::<(Entity, &DressingRange, &mut Visibility)>()
        .iter_mut(world)
    {
        let show = range.0 && !blocked.contains(&entity);
        visibility.set_if_neq(if show {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    let landmarks: Vec<_> = world
        .query_filtered::<Entity, With<SanctuaryLod>>()
        .iter(world)
        .collect();
    for entity in landmarks {
        if let Some(mut visibility) = world.get_mut::<Visibility>(entity) {
            visibility.set_if_neq(if blocked.contains(&entity) {
                Visibility::Hidden
            } else {
                Visibility::Inherited
            });
        }
    }
    let evening = matches!(
        climate.phase(),
        alife_world::DayPhase::Dusk | alife_world::DayPhase::Night
    );
    let elapsed = world.resource::<Time>().elapsed_secs();
    for (hearth, mut light) in world
        .query::<(&HearthLight, &mut PointLight)>()
        .iter_mut(world)
    {
        let base = if hearth.emberstone {
            2800.
        } else if evening {
            9200.
        } else if climate.weather == alife_world::IslandWeather::Rain {
            14_000.
        } else {
            19_000.
        };
        light.intensity =
            base * (1. + (elapsed * 11.3).sin() * 0.085 + (elapsed * 20.7).sin() * 0.055);
    }
    let max_motes: u8 = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map_or(u8::MAX, |g| match g.effects_quality {
            crate::player_settings::QualityLevelWithOff::Off => 0,
            crate::player_settings::QualityLevelWithOff::Low => 3,
            crate::player_settings::QualityLevelWithOff::Medium => 6,
            crate::player_settings::QualityLevelWithOff::High => u8::MAX,
        });
    for (mote, mut pose, mut visibility) in world
        .query::<(&EmberMote, &mut Transform, &mut Visibility)>()
        .iter_mut(world)
    {
        let active = mote.index < max_motes
            && (mote.emberstone || evening || mote.index < 4)
            && focus.distance(mote.source) < 85.;
        if active {
            let index = f32::from(mote.index);
            let cycle = elapsed * (0.56 + index * 0.031) + index * 0.618;
            let t = cycle.fract();
            let angle = 2.399_96 * index + cycle.floor() * 1.73;
            let sway = angle + 5. * t;
            let height = if mote.emberstone {
                1.65
            } else {
                0.74 + 0.17 * angle.sin()
            };
            pose.translation = mote.source
                + Vec3::new(
                    angle.cos() * 0.32 + 0.095 * t * sway.sin(),
                    height * t * (1.4 - 0.4 * t),
                    angle.sin() * 0.12 + 0.045 * t * sway.cos(),
                );
            let size = (t * (1. - t)).sqrt() * (0.50 + 0.14 * angle.cos());
            pose.scale = Vec3::new(0.75, 1.75, 0.75) * size;
            pose.rotation = Quat::from_rotation_z(-0.34 * sway.cos());
        }
        visibility.set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn canopy_blocks_view(
    pose: &GlobalTransform,
    bounds: &Aabb,
    eye: Vec3,
    creatures: &[Vec3],
) -> bool {
    let to_local = pose.affine().inverse();
    let origin = to_local.transform_point3(eye);
    let local_bounds = Aabb3d::new(bounds.center, bounds.half_extents);
    creatures.iter().any(|&creature| {
        let delta = to_local.transform_point3(creature) - origin;
        Dir3::new(delta).is_ok_and(|direction| {
            // Include a camera already inside the canopy and exclude anything behind the creature.
            RayCast3d::new(origin, direction, delta.length() * 0.99)
                .aabb_intersection_at(&local_bounds)
                .is_some()
        })
    })
}

fn update_dressing(world: &mut World, focus: Vec3) {
    let elapsed = world.resource::<Time>().elapsed_secs();
    let Some(dressing) = world.get_resource::<Dressing>() else {
        return;
    };
    if elapsed < dressing.next_update {
        return;
    }
    let server = world.resource::<AssetServer>().clone();
    world.resource_scope(|world, mut dressing: Mut<Dressing>| {
        dressing.next_update = elapsed + 0.22;
        let mut added = 0;
        for (index, row) in island_dressing().iter().enumerate() {
            if row.care().is_some() || row.food().is_some() || row.garden() {
                continue;
            }
            let position = Vec3::from_array(row.position);
            let distance = position.xz().distance(focus.xz());
            let tree = row.asset.contains("/sanctuary/")
                && (row.kind.contains("tree")
                    || matches!(
                        row.kind.as_str(),
                        "hearth_oak"
                            | "autumn_maple"
                            | "silver_birch"
                            | "highland_pine"
                            | "river_willow"
                            | "coastal_cypress"
                    ));
            let small = row.asset.contains("/props/") && row.kind != "celestial_sundial_ring";
            let limit = if small {
                62.
            } else if tree {
                foliage::TREE_RANGE
            } else {
                165.
            };
            // The mother tree has no batched canopy. Keep its own third
            // scene beyond the forest handoff, with the usual shadow cutoff.
            if distance > limit && row.kind != SanctuaryModel::MotherTree.asset() {
                if let Some(&(entity, _)) = dressing.active.get(&index) {
                    // Keep the parent alive while Bevy may still be attaching
                    // asynchronous glTF children. The hidden instance can be reused.
                    if let Some(mut range) = world.get_mut::<DressingRange>(entity) {
                        range.0 = false;
                    }
                }
                continue;
            }
            let has_lods = small || tree || row.kind == "bramble_thicket";
            let lod = if !has_lods || distance < 38. {
                0
            } else if distance < 92. {
                1
            } else {
                2
            };
            if let Some(&(entity, active)) = dressing.active.get(&index) {
                if let Some(mut range) = world.get_mut::<DressingRange>(entity) {
                    range.0 = true;
                }
                if active != lod {
                    let scenes = &dressing.models[&row.asset];
                    world
                        .entity_mut(entity)
                        .insert(SceneRoot(scenes[lod].clone()));
                    dressing.active.insert(index, (entity, lod));
                }
            } else if added < 128 {
                let scenes = dressing.models.entry(row.asset.clone()).or_insert_with(|| {
                    std::array::from_fn(|level| {
                        let level = if has_lods { level } else { 0 };
                        server.load(GltfAssetLabel::Scene(level).from_asset(row.asset.clone()))
                    })
                });
                let mut pose = Transform::from_translation(position)
                    .with_rotation(Quat::from_rotation_y(row.yaw))
                    .with_scale(Vec3::splat(row.scale));
                if let Some(island) = world.get_resource::<IslandAssets>() {
                    align_landmark(&mut pose, &row.kind, &island.surface);
                }
                let mut root = world.spawn((
                    Name::new(row.kind.clone()),
                    SceneRoot(scenes[lod].clone()),
                    pose,
                    Fvr04ProductionRuntimeSceneRoot,
                    DressingRange(true),
                    bevy::picking::Pickable::IGNORE,
                ));
                if small {
                    root.insert(SmallDressing);
                }
                root.observe(configure_scene);
                if tree && row.kind != SanctuaryModel::MotherTree.asset() {
                    root.observe(roots::fit);
                }
                if matches!(row.kind.as_str(), "lineage_shrine" | "stepping_stones") {
                    root.observe(shrine::dress);
                }
                dressing.active.insert(index, (root.id(), lod));
                added += 1;
            }
        }
        let changes: Vec<_> = world
            .query::<(Entity, &DressingShadow, Has<NotShadowCaster>)>()
            .iter(world)
            .filter_map(|(entity, owner, disabled)| {
                let pose = world.get::<Transform>(owner.0)?;
                let hide = pose.translation.xz().distance_squared(focus.xz()) > 55.0 * 55.0;
                (hide != disabled).then_some((entity, hide))
            })
            .collect();
        for (entity, hide) in changes {
            let mut entity = world.entity_mut(entity);
            if hide {
                entity.insert(NotShadowCaster);
            } else {
                entity.remove::<NotShadowCaster>();
            }
        }
    });
}
