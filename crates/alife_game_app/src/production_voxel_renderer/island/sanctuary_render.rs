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

fn outside_shadow_range(position: Vec3, focus: Vec2) -> bool {
    position.xz().distance_squared(focus) > 55.0 * 55.0
}

#[derive(Resource)]
pub(super) struct Dressing {
    active: BTreeMap<usize, (Entity, usize)>,
    models: BTreeMap<String, [Handle<Scene>; 3]>,
    next_update: f32,
    focus: Vec2,
    pending: Vec<DressingRequest>,
    settled_rain: Option<bool>,
}

impl Dressing {
    pub(super) fn initial_scenes_attached(&self) -> bool {
        self.next_update > 0. && self.pending.is_empty()
    }
}

// A scene adds a hierarchy of meshes, materials and observers. Budget
// replacements too, since a change of detail rebuilds the same hierarchy.
const SCENES_PER_FRAME: usize = 12;

struct DressingRequest {
    index: usize,
    lod: usize,
    distance: f32,
    small: bool,
    tree: bool,
    scene: Handle<Scene>,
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
            focus: Vec2::ZERO,
            pending: Vec::new(),
            settled_rain: None,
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
    dressing: Option<Res<Dressing>>,
    roots: Query<&Transform>,
    fire: Res<HearthMaterial>,
    mut commands: Commands,
) {
    // A scene can finish long after the last camera move. Give its new
    // meshes the correct shadow range before the first visibility check.
    let distant = dressing.as_ref().is_some_and(|d| {
        d.next_update > 0.
            && roots
                .get(ready.entity)
                .is_ok_and(|pose| outside_shadow_range(pose.translation, d.focus))
    });
    let pavilion = names
        .get(ready.entity)
        .is_ok_and(|name| name.as_str() == SanctuaryModel::Pavilion.asset());
    let brush = names.get(ready.entity).is_ok_and(|name| {
        matches!(
            name.as_str(),
            "sunberry_bush" | "coastal_shrub" | "bramble_thicket" | "woodland_fern" | "marsh_reeds"
        )
    });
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
        let part = |prefix: &str| {
            std::iter::once(child)
                .chain(parents.get(child).ok().map(ChildOf::parent))
                .any(|id| names.get(id).is_ok_and(|n| n.as_str().starts_with(prefix)))
        };
        if pavilion {
            if let Ok((mesh, Some(material))) = meshes.get(child) {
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
        if meshes.contains(child) && part("Hearth_HearthFlame_") {
            entity
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert((MeshMaterial3d(fire.0.clone()), NotShadowCaster));
            continue;
        }
        if small.contains(ready.entity) {
            entity.insert(NotShadowCaster);
        } else if meshes.contains(child) {
            entity.insert(DressingShadow(ready.entity));
            if distant {
                entity.insert(NotShadowCaster);
            }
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
            // The shrine's climbing vines share a scene with solid stone.
            if brush || part("Carved_gate_hearth_oak_") || part("Carved_gate_Orchard_") {
                // Include the supporting twigs so that they don't hang in
                // mid-air when the lens passes through a spray of leaves.
                entity.insert(foliage::WindSurface::Brush { sway: is_foliage });
            } else if is_foliage {
                entity.insert(foliage::WindSurface::Leaves);
            }
        }
    }
}

pub(super) fn update(world: &mut World, focus: Vec3, camera: Transform, raining: bool) {
    // A wanderer behind a tree (even one outside the frame) used to erase
    // the entire tree. Clear the sightline for the followed creature, or for
    // a creature directly under the focus of the overhead care camera.
    let following = world
        .get_resource::<Fvr04ProductionCreatureFollowResource>()
        .filter(|follow| follow.enabled)
        .and_then(|follow| follow.target_stable_id);
    let overhead = camera.forward().y < -0.5;
    // In a stationary free view there are no moving sight lines to test.
    // Revisit visibility on a weather change, after a move or while loading.
    if let Some(mut dressing) = world.get_resource_mut::<Dressing>() {
        let stable = following.is_none()
            && !overhead
            && dressing.pending.is_empty()
            && dressing.next_update > 0.
            && dressing.focus == focus.xz();
        if stable && dressing.settled_rain == Some(raining) {
            return;
        }
        dressing.settled_rain = stable.then_some(raining);
    }
    let puddles = if raining {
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
    update_dressing(world, focus, camera.translation);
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
}

// The flame shader advances every display frame. Keep its local illumination
// and sparks on that clock even while the worker owns the simulation.
pub(super) fn animate_hearth(
    world: &mut World,
    climate: alife_world::IslandClimate,
    focus: Vec3,
    elapsed: f32,
    effects: crate::player_settings::QualityLevelWithOff,
) {
    use crate::player_settings::QualityLevelWithOff;
    let evening = matches!(
        climate.phase(),
        alife_world::DayPhase::Dusk | alife_world::DayPhase::Night
    );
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
    let max_motes = match effects {
        QualityLevelWithOff::Off => 0,
        QualityLevelWithOff::Low => 3,
        QualityLevelWithOff::Medium => 6,
        QualityLevelWithOff::High => u8::MAX,
    };
    for (mote, mut pose, mut visibility) in world
        .query::<(&EmberMote, &mut Transform, &mut Visibility)>()
        .iter_mut(world)
    {
        let active = mote.index < max_motes
            && (mote.emberstone || evening || mote.index < 4)
            && focus.distance(mote.source) < 85.;
        if active {
            pose.set_if_neq(spark_pose(mote, elapsed));
        }
        visibility.set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

fn spark_pose(mote: &EmberMote, elapsed: f32) -> Transform {
    // Separate the emission clock from the launch point. Correlated rates
    // and angles periodically lined every spark up on the same arc.
    let id = u32::from(mote.index) + 16 * u32::from(mote.emberstone);
    let clock = (id + 1).wrapping_mul(0x9e37_79b9).rotate_left(11);
    let sample = |bits: u32, shift: u32| ((bits >> shift) & 255) as f32 / 255.;
    let cycle = elapsed * (0.59 + 0.42 * sample(clock, 0)) + sample(clock, 16);
    let t = cycle.fract();
    let seed = (cycle as u32).wrapping_mul(32).wrapping_add(id);
    let hash = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((hash >> ((hash >> 28) + 4)) ^ hash).wrapping_mul(277_803_737);
    let launch = (word >> 22) ^ word;
    let x = sample(launch, 0) - 0.5;
    let z = sample(launch, 8) - 0.5;
    let rise = if mote.emberstone { 1.65 } else { 0.83 };
    let height = rise * (0.53 + 0.47 * sample(launch, 16));
    let phase = sample(launch, 24) * std::f32::consts::TAU;
    let sway = phase + 6. * t;
    let drift = 0.078 * t;
    let offset = Vec3::new(
        x * (0.54 - 0.17 * t) + drift * sway.sin(),
        height * t * (1.52 - 0.52 * t),
        z * 0.23 + drift * 0.6 * sway.cos(),
    );
    // Follow the updraft, then cool to a pinprick before respawning.
    // A nonzero scale keeps the normal transform invertible at launch.
    let size = (t * (1. - t)).sqrt().max(0.001) * (0.27 + 0.22 * sample(word, 12));
    let tilt =
        (0.17 * x - 0.078 * sway.sin() - 6. * drift * sway.cos()).atan2(height * (1.52 - 1.04 * t));
    Transform::from_translation(mote.source + offset)
        .with_scale(Vec3::new(0.70, 1.74 - 0.72 * t, 0.70) * size)
        .with_rotation(Quat::from_rotation_z(tilt))
}

#[test]
fn hearth_animates_at_a_fixed_world_tick_and_honours_the_effects_budget() {
    use crate::player_settings::QualityLevelWithOff::{High, Low, Off};
    let mut world = World::new();
    let climate = serde_json::from_value(serde_json::json!({
        "day": 1, "tick_of_day": 8000, "weather": "Clear"
    }))
    .unwrap();
    let spark = world
        .spawn((
            EmberMote {
                source: Vec3::ZERO,
                index: 3,
                emberstone: false,
            },
            Transform::IDENTITY,
            Visibility::Hidden,
        ))
        .id();
    let light = world
        .spawn((HearthLight { emberstone: false }, PointLight::default()))
        .id();
    animate_hearth(&mut world, climate, Vec3::ZERO, 0., High);
    let position = world.get::<Transform>(spark).unwrap().translation;
    let intensity = world.get::<PointLight>(light).unwrap().intensity;
    animate_hearth(&mut world, climate, Vec3::ZERO, 1. / 60., High);
    assert_ne!(position, world.get::<Transform>(spark).unwrap().translation);
    assert_ne!(intensity, world.get::<PointLight>(light).unwrap().intensity);
    assert_eq!(world.get::<Visibility>(spark), Some(&Visibility::Inherited));
    for tier in [Low, Off] {
        animate_hearth(&mut world, climate, Vec3::ZERO, 0.1, tier);
        assert_eq!(world.get::<Visibility>(spark), Some(&Visibility::Hidden));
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

fn update_dressing(world: &mut World, focus: Vec3, eye: Vec3) {
    let elapsed = world.resource::<Time>().elapsed_secs();
    let Some(dressing) = world.get_resource::<Dressing>() else {
        return;
    };
    let refresh = dressing.needs_refresh(elapsed, focus.xz());
    if !refresh && dressing.pending.is_empty() {
        return;
    }
    world.resource_scope(|world, mut dressing: Mut<Dressing>| {
        if refresh {
            dressing.next_update = elapsed + 0.22;
            dressing.refresh(world, focus, eye);
        }
        dressing.attach_ready(world);
    });
}

impl Dressing {
    fn needs_refresh(&self, elapsed: f32, focus: Vec2) -> bool {
        // Only horizontal focus changes affect range and level of detail.
        // Keep draining the queue between moves, but discard it on a jump.
        self.next_update == 0.
            || focus.distance_squared(self.focus) > VIEW_JUMP_SQUARED
            || (elapsed >= self.next_update && focus != self.focus)
    }

    fn refresh(&mut self, world: &mut World, focus: Vec3, eye: Vec3) {
        self.focus = focus.xz();
        self.pending.clear();
        let server = world.resource::<AssetServer>().clone();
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
                if let Some(&(entity, _)) = self.active.get(&index) {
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
            if let Some(&(entity, active)) = self.active.get(&index) {
                if let Some(mut range) = world.get_mut::<DressingRange>(entity) {
                    range.0 = true;
                }
                if active == lod {
                    continue;
                }
            }
            let scenes = self.models.entry(row.asset.clone()).or_insert_with(|| {
                std::array::from_fn(|level| {
                    let level = if has_lods { level } else { 0 };
                    server.load(GltfAssetLabel::Scene(level).from_asset(row.asset.clone()))
                })
            });
            self.pending.push(DressingRequest {
                index,
                lod,
                // A low camera can be close to plants well in front of
                // the ground point under the centre of the screen.
                distance: distance.min(position.distance(eye)),
                small,
                tree,
                scene: scenes[lod].clone(),
            });
        }
        self.pending.sort_unstable_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then(a.index.cmp(&b.index))
        });
        let changes: Vec<_> = world
            .query::<(Entity, &DressingShadow, Has<NotShadowCaster>)>()
            .iter(world)
            .filter_map(|(entity, owner, disabled)| {
                let pose = world.get::<Transform>(owner.0)?;
                let hide = outside_shadow_range(pose.translation, self.focus);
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
    }

    fn attach_ready(&mut self, world: &mut World) {
        let mut remaining = SCENES_PER_FRAME;
        // Never queue a whole grove in Bevy's asynchronous scene spawner.
        // It would instantiate every copy in one frame when the GLB arrives.
        // Keep old detail visible until its replacement is actually available.
        self.pending.retain(|request| {
            if remaining == 0 || !world.resource::<Assets<Scene>>().contains(&request.scene) {
                return true;
            }
            remaining -= 1;
            let index = request.index;
            let scene = SceneRoot(request.scene.clone());
            let entity = if let Some(&(entity, _)) = self.active.get(&index) {
                world.entity_mut(entity).insert(scene);
                entity
            } else {
                let row = &island_dressing()[index];
                let position = Vec3::from_array(row.position);
                let mut pose = Transform::from_translation(position)
                    .with_rotation(Quat::from_rotation_y(row.yaw))
                    .with_scale(Vec3::splat(row.scale));
                if let Some(island) = world.get_resource::<IslandAssets>() {
                    align_landmark(&mut pose, &row.kind, &island.surface);
                }
                let mut root = world.spawn((
                    Name::new(row.kind.clone()),
                    scene,
                    pose,
                    Fvr04ProductionRuntimeSceneRoot,
                    DressingRange(true),
                    bevy::picking::Pickable::IGNORE,
                ));
                if request.small {
                    root.insert(SmallDressing);
                }
                root.observe(configure_scene);
                if request.tree && row.kind != SanctuaryModel::MotherTree.asset() {
                    root.observe(roots::fit);
                }
                if matches!(row.kind.as_str(), "lineage_shrine" | "stepping_stones") {
                    root.observe(shrine::dress);
                }
                root.id()
            };
            self.active.insert(index, (entity, request.lod));
            false
        });
    }
}

#[test]
fn scene_budget_covers_detail_swaps_and_never_blanks_a_waiting_model() {
    let mut world = World::new();
    let mut assets = Assets::<Scene>::default();
    let original = assets.add(Scene::new(World::new()));
    let delayed = assets.reserve_handle();
    let ready = assets.add(Scene::new(World::new()));
    world.insert_resource(assets);

    let mut dressing = Dressing {
        active: BTreeMap::new(),
        models: BTreeMap::new(),
        next_update: 0.,
        focus: Vec2::ZERO,
        pending: Vec::new(),
        settled_rain: None,
    };
    // A missing near asset must not stop ready neighbours. Mix detail
    // changes on existing roots with new scenery on the same frame.
    for index in 0..SCENES_PER_FRAME + 2 {
        if index % 2 == 0 {
            let entity = world.spawn(SceneRoot(original.clone())).id();
            dressing.active.insert(index, (entity, 2));
        }
        dressing.pending.push(DressingRequest {
            index,
            lod: 0,
            distance: index as f32,
            small: false,
            tree: false,
            scene: if index == 0 {
                delayed.clone()
            } else {
                ready.clone()
            },
        });
    }
    let first = dressing.active[&0].0;
    // Two display frames at a fixed simulation tick. Only the outstanding
    // requests should be touched, even if a refresh interval has passed.
    assert!(dressing.needs_refresh(0., Vec2::ZERO));
    dressing.next_update = 0.22;
    assert!(!dressing.needs_refresh(0.1, Vec2::X));
    assert!(dressing.needs_refresh(0.1, Vec2::X * 13.));
    assert!(dressing.needs_refresh(0.3, Vec2::X));
    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_secs(1));
    world.insert_resource(time);
    world.insert_resource(dressing);
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let dressing = world.resource::<Dressing>();
    assert!(!dressing.initial_scenes_attached());
    assert_eq!(dressing.pending.len(), 2);
    assert_eq!(dressing.pending[0].index, 0);
    assert_eq!(dressing.pending[1].index, SCENES_PER_FRAME + 1);
    assert_eq!(world.get::<SceneRoot>(first).unwrap().0, original);
    for index in 1..=SCENES_PER_FRAME {
        let (entity, level) = dressing.active[&index];
        assert_eq!(level, 0);
        assert_eq!(world.get::<SceneRoot>(entity).unwrap().0, ready);
    }
    world
        .resource_mut::<Assets<Scene>>()
        .insert(delayed.id(), Scene::new(World::new()))
        .unwrap();
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let dressing = world.resource::<Dressing>();
    assert!(dressing.initial_scenes_attached());
    assert!(dressing.pending.is_empty());
    assert_eq!(dressing.active[&0], (first, 0));
    assert_eq!(world.get::<SceneRoot>(first).unwrap().0, delayed);
    assert_eq!(
        world.query::<&SceneRoot>().iter(&world).count(),
        SCENES_PER_FRAME + 2
    );
}
