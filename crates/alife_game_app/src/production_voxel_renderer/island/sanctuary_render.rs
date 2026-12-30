//! Render the world-owned sanctuary layout using its authored glTF scenes.
use super::*;
mod craft;
mod playthings;
mod roof;
mod roots;
mod shrine;
use alife_world::island_dressing::island_dressing;
use alife_world::sanctuary::{sanctuary_placements, Building, SanctuaryModel};
use bevy::camera::primitives::Aabb;
use bevy::gltf::GltfAssetLabel;
use bevy::shape::{Aabb3d, RayCast3d};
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
        "shaders/island_flame.wesl".into()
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
    // The desktop hands the live world to the tick worker between Update
    // and PostUpdate. Publish changed sites and cleared scenery while the
    // same committed design is still available to the Shaper.
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(Update, sync_dressing.in_set(ProductionVoxelPresentationSet::AuthoritativeProjection));
    app.add_systems(
        PostUpdate,
        roof::cutaway
            .after(super::constrain_camera)
            .before(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate),
    );
    app.add_plugins(MaterialPlugin::<Fire>::default());
    let fire = app.world_mut().resource_mut::<Assets<Fire>>().add(Fire {
        base: StandardMaterial { alpha_mode: AlphaMode::Blend, cull_mode: None, double_sided: true, ..default() },
        extension: Flame { radiance: Vec4::new(5.2, 1.34, 0.11, 1.) },
    });
    app.insert_resource(HearthMaterial(fire));
}

#[cfg(feature = "production-voxel-frontend")]
pub(in crate::production_voxel_renderer) fn dress_pavilion(world: &mut World, root: Entity) {
    if world.contains_resource::<HearthMaterial>() {
        world.entity_mut(root).observe(configure_scene);
    }
}

const COALS: Vec3 = Vec3::new(0., 0.21, -2.13);
const SCENES_PER_FRAME: usize = 12;
const CLIFF_BOULDERS: [(&str, f32, f32, f32, f32, f32); 7] = [
    ("mossy_boulder_b", 7.2, -156.2, 1.15, 1.25, 0.68),
    ("mossy_boulder_a", 9.6, -155.6, 0.45, 1.45, 0.72),
    ("mossy_boulder_b", 12.8, -156.2, 1.72, 1.55, 0.78),
    ("mossy_boulder_a", 16.0, -153.4, 2.85, 1.35, 0.62),
    ("mossy_boulder_b", 10.6, -152.6, 0.95, 1.15, 0.58),
    ("mossy_boulder_a", -9.2, -155.8, 2.10, 1.35, 0.68),
    ("mossy_boulder_b", -12.6, -153.6, 0.30, 1.25, 0.58),
];

#[derive(Component)]
struct SanctuaryLod {
    scenes: [Handle<WorldAsset>; 3],
    active: usize,
}
#[derive(Component)]
struct CanopyLeaf(Entity);
#[derive(Component)]
struct DressingRange(bool);
#[derive(Component)]
struct DressingShadow(Entity);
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

fn outside_shadow_range(p: Vec3, focus: Vec2) -> bool {
    p.xz().distance_squared(focus) > 3025.
}

#[derive(Resource, Default)]
pub(super) struct Dressing {
    active: BTreeMap<usize, (Entity, usize)>,
    models: BTreeMap<String, [Handle<WorldAsset>; 3]>,
    next_update: f32,
    focus: Vec2,
    pending: Vec<DressingRequest>,
    settled_rain: Option<bool>,
    pub(super) village: Option<std::sync::Arc<alife_world::Village>>,
    buildings: BTreeMap<Building, Vec3f>,
}
impl Dressing {
    pub(super) fn initial_scenes_attached(&self) -> bool {
        self.next_update > 0. && self.pending.is_empty()
    }
}
struct DressingRequest {
    index: usize,
    lod: usize,
    distance: f32,
    small: bool,
    tree: bool,
    scene: Handle<WorldAsset>,
}

pub(super) fn start(world: &mut World, terrain: &alife_world::WorldTerrain) {
    let server = world.resource::<AssetServer>().clone();
    let (mote_mesh, puddle_mesh) = {
        let mut m = world.resource_mut::<Assets<Mesh>>();
        (m.add(Sphere::new(0.031).mesh().uv(8, 4)), m.add(Circle::new(1.)))
    };
    let mote_mat = world.resource_mut::<Assets<StandardMaterial>>().add(StandardMaterial {
        base_color: Color::srgb(1., 0.57, 0.16),
        emissive: LinearRgba::rgb(13., 4.6, 0.28),
        ..default()
    });
    let puddle_mat = world.resource::<materials::IslandMaterials>().puddle();
    for ([x, z], radius) in alife_world::sanctuary::RAIN_PUDDLES {
        if let Some((y, [dx, dz])) = terrain.surface().sample(x, z) {
            world.spawn((
                RainPuddle,
                Mesh3d(puddle_mesh.clone()),
                MeshMaterial3d(puddle_mat.clone()),
                Transform::from_xyz(x, y + 0.04, z)
                    .with_rotation(Quat::from_rotation_arc(Vec3::Z, Vec3::new(-dx, 1., -dz).normalize()))
                    .with_scale(Vec3::splat(radius)),
                Visibility::Hidden,
                NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
    #[cfg(feature = "gpu-runtime")]
    let dressing = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .and_then(|r| r.runtime.world().island_dressing_state())
        // Seed only the village. The first building sync still has to move lights and rain.
        .map(|state| Dressing { village: state.village.clone(), ..default() });
    #[cfg(not(feature = "gpu-runtime"))]
    let dressing: Option<Dressing> = None;
    let dressed = dressing.is_some();
    if let Some(dressing) = dressing {
        world.insert_resource(dressing);
        foliage::distant_canopy(world);
    } else {
        world.remove_resource::<Dressing>();
    }
    for p in sanctuary_placements(terrain) {
        let (model, path) = (p.model, format!("landscape/island-v2/sanctuary/{}.glb", p.model.asset()));
        let load = |lod| server.load::<WorldAsset>(GltfAssetLabel::Scene(lod).from_asset(path.clone()));
        let mut pose = Transform::from_xyz(p.position.x, p.position.y, p.position.z)
            .with_rotation(Quat::from_rotation_y(p.yaw))
            .with_scale(Vec3::splat(p.scale));
        if !dressed || model == SanctuaryModel::Emberstone {
            align_landmark(&mut pose, model.asset(), terrain.surface());
            let mut root = world.spawn((
                Name::new(model.asset()),
                WorldAssetRoot(load(0)),
                pose,
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ));
            root.observe(configure_scene);
            if model.has_lod() {
                root.insert(SanctuaryLod { scenes: std::array::from_fn(load), active: 0 });
            }
        }
        if matches!(model, SanctuaryModel::Pavilion | SanctuaryModel::Emberstone) {
            let emb = model == SanctuaryModel::Emberstone;
            let src =
                pose.transform_point(if emb { Vec3::new(0., 0.83, 0.) } else { COALS + Vec3::new(0., 0.49, 0.32) });
            world.spawn((
                Name::new(if emb { "Volcanic glow" } else { "Pavilion firelight" }),
                Transform::from_translation(src),
                HearthLight { emberstone: emb },
                PointLight {
                    intensity: if emb { 2800. } else { 19_000. },
                    color: Color::srgb(1., 0.54, 0.18),
                    range: if emb { 5.8 } else { 6.0 },
                    radius: if emb { 0.24 } else { 0.20 },
                    shadow_maps_enabled: !emb,
                    ..default()
                },
                Fvr04ProductionRuntimeSceneRoot,
            ));
            if !emb {
                world.spawn((
                    Name::new("Pavilion reflected firelight"),
                    PavilionBounce,
                    Transform::from_translation(pose.transform_point(Vec3::new(0., 2.30, 1.35)))
                        .looking_to(Vec3::NEG_Y, Vec3::Z),
                    SpotLight {
                        color: Color::srgb(1., 0.80, 0.58),
                        intensity: 0.,
                        range: 4.2,
                        radius: 0.65,
                        inner_angle: 0.78,
                        outer_angle: 1.22,
                        shadow_maps_enabled: false,
                        ..default()
                    },
                    Visibility::Hidden,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
            let mote_src =
                pose.transform_point(if emb { Vec3::new(0., 0.83, 0.) } else { COALS + Vec3::new(0., 0.18, 0.11) });
            for index in 0..10 {
                world.spawn((
                    EmberMote { source: mote_src, index, emberstone: emb },
                    Mesh3d(mote_mesh.clone()),
                    MeshMaterial3d(mote_mat.clone()),
                    Transform::from_translation(mote_src),
                    Visibility::Hidden,
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
    }
    let surface = terrain.surface();
    for (asset, x, z, yaw, scale, sink) in CLIFF_BOULDERS {
        let Some(y) = surface.bed_height(x, z) else { continue };
        world
            .spawn((
                Name::new(format!("Mist Falls cliff {asset}")),
                WorldAssetRoot(
                    server.load(
                        GltfAssetLabel::Scene(0).from_asset(format!("landscape/island-v2/sanctuary/{asset}.glb")),
                    ),
                ),
                Transform::from_xyz(x, y - sink, z)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(scale)),
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ))
            .observe(configure_scene);
    }
}

fn offset(s: &alife_world::TerrainSurface, p: Vec3, r: &alife_world::shaping::Relief) -> f32 {
    if r.heights.is_empty() {
        return 0.;
    }
    s.bed_height(p.x, p.z).unwrap_or(0.) - s.base_height(p.x, p.z).unwrap_or(0.)
}

fn align_landmark(pose: &mut Transform, kind: &str, surface: &alife_world::TerrainSurface) {
    if !matches!(kind, "mossy_boulder_a" | "mossy_boulder_b" | "volcanic_emberstone" | "ancient_mother_tree") {
        return;
    }
    let Vec3 { x, z, .. } = pose.translation;
    if let [Some(w), Some(e), Some(n), Some(s)] = [
        surface.bed_height(x - 0.22, z),
        surface.bed_height(x + 0.22, z),
        surface.bed_height(x, z - 0.22),
        surface.bed_height(x, z + 0.22),
    ] {
        pose.rotation = Quat::from_rotation_arc(Vec3::Y, Vec3::new(w - e, 0.44, n - s).normalize()) * pose.rotation;
    }
}

#[allow(clippy::too_many_arguments)]
fn configure_scene(
    ready: On<bevy::world_serialization::WorldInstanceReady>,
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
    let distant = dressing.as_ref().is_some_and(|d| {
        d.next_update > 0. && roots.get(ready.entity).is_ok_and(|p| outside_shadow_range(p.translation, d.focus))
    });
    let rn = names.get(ready.entity).map(Name::as_str).unwrap_or("");
    let (pavilion, brush, boulder) = (
        rn == SanctuaryModel::Pavilion.asset(),
        matches!(rn, "sunberry_bush" | "coastal_shrub" | "bramble_thicket" | "woodland_fern" | "marsh_reeds"),
        matches!(
            rn,
            "mossy_boulder_a"
                | "mossy_boulder_b"
                | "Mist Falls cliff mossy_boulder_a"
                | "Mist Falls cliff mossy_boulder_b"
        ),
    );
    for child in children.iter_descendants(ready.entity) {
        let mut e = commands.entity(child);
        e.insert(bevy::picking::Pickable::IGNORE);
        let has_mesh = meshes.contains(child);
        if has_mesh {
            e.insert(PortraitObstacle);
            if boulder {
                e.insert(portrait::Boulder);
            }
        }
        let part = |pfx: &str| {
            std::iter::once(child)
                .chain(parents.get(child).ok().map(ChildOf::parent))
                .any(|id| names.get(id).is_ok_and(|n| n.as_str().starts_with(pfx)))
        };
        if pavilion {
            if names.get(child).is_ok_and(|n| n.as_str().starts_with("Thatched_roof_")) {
                e.insert(roof::Thatch(ready.entity));
            }
            if let Ok((mesh, Some(mat))) = meshes.get(child) {
                if part("Thatched_roof_Thatch_") {
                    craft::dress(&mut e, mesh, mat, &mut shapes, &mut materials);
                    e.queue(roof::finish_reeds);
                } else if part("Frame_Timber_") {
                    if let Some(mut f) = shapes.get(&mesh.0).and_then(roof::grain) {
                        if let Some(rafters) = roof::split_rafters(&mut f) {
                            e.with_children(|children| {
                                let mut beams = children.spawn((
                                    Name::new("Pavilion rafters and wall plates"),
                                    roof::Rafters(ready.entity),
                                    Mesh3d(shapes.add(rafters)),
                                    mat.clone(),
                                    PortraitObstacle,
                                    DressingShadow(ready.entity),
                                    bevy::picking::Pickable::IGNORE,
                                ));
                                if distant {
                                    beams.insert(NotShadowCaster);
                                }
                            });
                        }
                        e.insert(Mesh3d(shapes.add(f)));
                    }
                }
            }
        }
        if names.get(child).is_ok_and(|n| n.as_str() == "Hearth_firelight_L0") {
            e.remove::<PointLight>();
        }
        if has_mesh && part("Hearth_HearthFlame_") {
            e.remove::<MeshMaterial3d<StandardMaterial>>().insert((MeshMaterial3d(fire.0.clone()), NotShadowCaster));
            continue;
        }
        if small.contains(ready.entity) {
            e.insert(NotShadowCaster);
        } else if has_mesh {
            e.insert(DressingShadow(ready.entity));
            if distant {
                e.insert(NotShadowCaster);
            }
        }
        if let Ok(name) = names.get(child) {
            let s = name.as_str();
            if s.starts_with("Canopy_") {
                e.insert(CanopyLeaf(ready.entity));
            } else if ["Fruit_", "Ripe_berries_", "Body_Melon_L"].iter().any(|p| s.starts_with(p)) {
                e.insert(Visibility::Hidden);
            }
        }
        if has_mesh {
            let is_fol = std::iter::once(child)
                .chain(parents.iter_ancestors(child).take_while(|&a| a != ready.entity))
                .filter_map(|a| names.get(a).ok())
                .any(|n| {
                    ["Canopy_", "Leaves", "Leaf_", "Fern_", "Reed_", "Frond_", "Petal_"]
                        .iter()
                        .any(|p| n.as_str().contains(p))
                });
            if brush || part("Carved_gate_hearth_oak_") || part("Carved_gate_Orchard_") {
                e.insert(foliage::WindSurface::Brush { sway: is_fol });
            } else if is_fol {
                e.insert(foliage::WindSurface::Leaves);
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
fn sync_dressing(world: &mut World) {
    if world.contains_resource::<Dressing>() {
        world.resource_scope(|world, mut d: Mut<Dressing>| d.sync_buildings(world));
    }
}

pub(super) fn update(world: &mut World, focus: Vec3, camera: Transform, raining: bool) {
    let following = world
        .get_resource::<Fvr04ProductionCreatureFollowResource>()
        .filter(|f| f.enabled)
        .and_then(|f| f.target_stable_id);
    let overhead = camera.forward().y < -0.5;
    if let Some(mut d) = world.get_resource_mut::<Dressing>() {
        let stable =
            following.is_none() && !overhead && d.pending.is_empty() && d.next_update > 0. && d.focus == focus.xz();
        if stable && d.settled_rain == Some(raining) {
            return;
        }
        d.settled_rain = stable.then_some(raining);
    }
    let puddles = if raining { Visibility::Inherited } else { Visibility::Hidden };
    for mut vis in world.query_filtered::<&mut Visibility, With<RainPuddle>>().iter_mut(world) {
        vis.set_if_neq(puddles);
    }
    let elapsed = world.resource::<Time>().elapsed_secs();
    if let Some(refresh) = world.get_resource::<Dressing>().and_then(|d| {
        let r = d.needs_refresh(elapsed, focus.xz());
        (r || !d.pending.is_empty()).then_some(r)
    }) {
        world.resource_scope(|world, mut d: Mut<Dressing>| {
            if refresh {
                d.next_update = elapsed + 0.22;
                d.refresh(world, focus, camera.translation);
            }
            d.attach_ready(world);
        });
    }
    for (pose, mut scene, mut lod) in
        world.query::<(&Transform, &mut WorldAssetRoot, &mut SanctuaryLod)>().iter_mut(world)
    {
        let d = pose.translation.xz().distance(focus.xz());
        let lvl = if d < 50. {
            0
        } else if d < 150. {
            1
        } else {
            2
        };
        if lod.active != lvl {
            scene.0 = lod.scenes[lvl].clone();
            lod.active = lvl;
        }
    }
    let mut blocked = std::collections::HashSet::new();
    if following.is_some() || overhead {
        let creatures: Vec<_> = world
            .query::<(&Transform, &ProductionCreatureAssemblyRoot)>()
            .iter(world)
            .filter(|(p, r)| match following {
                Some(id) => r.stable_id == id,
                None => p.translation.xz().distance_squared(focus.xz()) < 6.25,
            })
            .map(|(p, _)| p.translation + Vec3::Y * 0.8)
            .collect();
        if !creatures.is_empty() {
            for (pose, bounds, canopy) in world.query::<(&GlobalTransform, &Aabb, &CanopyLeaf)>().iter(world) {
                if pose.transform_point(bounds.center.into()).distance_squared(focus) < 4225.
                    && !blocked.contains(&canopy.0)
                    && canopy_blocks_view(pose, bounds, camera.translation, &creatures)
                {
                    blocked.insert(canopy.0);
                }
            }
        }
    }
    for (e, range, mut vis) in world.query::<(Entity, &DressingRange, &mut Visibility)>().iter_mut(world) {
        vis.set_if_neq(if range.0 && !blocked.contains(&e) { Visibility::Inherited } else { Visibility::Hidden });
    }
    for (e, mut vis) in world.query_filtered::<(Entity, &mut Visibility), With<SanctuaryLod>>().iter_mut(world) {
        vis.set_if_neq(if blocked.contains(&e) { Visibility::Hidden } else { Visibility::Inherited });
    }
}

pub(super) fn animate_hearth(
    world: &mut World,
    climate: alife_world::IslandClimate,
    focus: Vec3,
    elapsed: f32,
    effects: crate::player_settings::QualityLevelWithOff,
) {
    use crate::player_settings::QualityLevelWithOff as Q;
    let has_hearth = world
        .get_resource::<Dressing>()
        .and_then(|d| d.village.as_ref())
        .is_none_or(|v| v.pieces.iter().any(|(id, p)| p.kind == "hearth_pavilion" && !v.forming.contains_key(id)));
    let evening = matches!(climate.phase(), alife_world::DayPhase::Dusk | alife_world::DayPhase::Night);
    for (h, mut light) in world.query::<(&HearthLight, &mut PointLight)>().iter_mut(world) {
        let base = if !h.emberstone && !has_hearth {
            0.
        } else if h.emberstone {
            2800.
        } else if evening {
            9200.
        } else if climate.weather == alife_world::IslandWeather::Rain {
            14_000.
        } else {
            19_000.
        };
        light.intensity = base * (1. + (elapsed * 11.3).sin() * 0.085 + (elapsed * 20.7).sin() * 0.055);
    }
    let max_motes = match effects {
        Q::Off => 0,
        Q::Low => 3,
        Q::Medium => 6,
        Q::High => u8::MAX,
    };
    for (m, mut pose, mut vis) in world.query::<(&EmberMote, &mut Transform, &mut Visibility)>().iter_mut(world) {
        let active = (has_hearth || m.emberstone)
            && m.index < max_motes
            && (m.emberstone || evening || m.index < 4)
            && focus.distance(m.source) < 85.;
        if active {
            pose.set_if_neq(spark_pose(m, elapsed));
        }
        vis.set_if_neq(if active { Visibility::Inherited } else { Visibility::Hidden });
    }
}

fn spark_pose(m: &EmberMote, elapsed: f32) -> Transform {
    let id = u32::from(m.index) + 16 * u32::from(m.emberstone);
    let clock = (id + 1).wrapping_mul(0x9e37_79b9).rotate_left(11);
    let s = |bits: u32, sh: u32| ((bits >> sh) & 255) as f32 / 255.;
    let cycle = elapsed * (0.59 + 0.42 * s(clock, 0)) + s(clock, 16);
    let t = cycle.fract();
    let hash = (cycle as u32).wrapping_mul(32).wrapping_add(id).wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((hash >> ((hash >> 28) + 4)) ^ hash).wrapping_mul(277_803_737);
    let launch = (word >> 22) ^ word;
    let (x, z, height) = (
        s(launch, 0) - 0.5,
        s(launch, 8) - 0.5,
        if m.emberstone { 1.65 } else { 0.83 } * (0.53 + 0.47 * s(launch, 16)),
    );
    let (sway, drift) = (s(launch, 24) * std::f32::consts::TAU + 6. * t, 0.078 * t);
    let off = Vec3::new(
        x * (0.54 - 0.17 * t) + drift * sway.sin(),
        height * t * (1.52 - 0.52 * t),
        z * 0.23 + drift * 0.6 * sway.cos(),
    );
    let size = (t * (1. - t)).sqrt().max(0.001) * (0.27 + 0.22 * s(word, 12));
    let tilt = (0.17 * x - 0.078 * sway.sin() - 6. * drift * sway.cos()).atan2(height * (1.52 - 1.04 * t));
    Transform::from_translation(m.source + off)
        .with_scale(Vec3::new(0.70, 1.74 - 0.72 * t, 0.70) * size)
        .with_rotation(Quat::from_rotation_z(tilt))
}

fn canopy_blocks_view(pose: &GlobalTransform, bounds: &Aabb, eye: Vec3, creatures: &[Vec3]) -> bool {
    let to_local = pose.affine().inverse();
    let (origin, lb) = (to_local.transform_point3(eye), Aabb3d::new(bounds.center, bounds.half_extents));
    creatures.iter().any(|&c| {
        let d = to_local.transform_point3(c) - origin;
        Dir3::new(d).is_ok_and(|dir| RayCast3d::new(origin, dir, d.length() * 0.99).aabb_intersection_at(&lb).is_some())
    })
}

impl Dressing {
    fn site(buildings: &BTreeMap<Building, Vec3f>, row: &alife_world::island_dressing::IslandPlacement) -> Vec3 {
        buildings
            .iter()
            .find(|(building, _)| building.asset() == row.kind)
            .map_or_else(|| Vec3::from_array(row.position), |(_, p)| Vec3::new(p.x, p.y, p.z))
    }
    #[cfg(feature = "gpu-runtime")]
    fn sync_buildings(&mut self, world: &mut World) {
        let Some(state) = world
            .get_non_send::<ProductionGpuBrainRuntimeResource>()
            .and_then(|r| r.runtime.world().island_dressing_state())
        else {
            return;
        };
        let changed = state.village.as_ref().map(|v| v.revision) != self.village.as_ref().map(|v| v.revision);
        if !changed && state.buildings == self.buildings {
            return;
        }
        let buildings = state.buildings.clone();
        if changed {
            let refresh_trees = state.village.as_ref().map(|v| &v.cleared) != self.village.as_ref().map(|v| &v.cleared);
            self.village = state.village.clone();
            if refresh_trees {
                foliage::refresh_forest(world, self.village.as_deref());
            }
            self.next_update = 0.;
            self.settled_rain = None;
        }
        if buildings == self.buildings {
            return;
        }
        let old = Self::site(&self.buildings, Building::Pavilion.site());
        self.buildings = buildings;
        self.next_update = 0.;
        self.settled_rain = None;
        for (&index, &(e, _)) in &self.active {
            let row = &island_dressing()[index];
            if Building::ALL.iter().any(|b| b.asset() == row.kind) {
                if let Some(mut tf) = world.get_mut::<Transform>(e) {
                    tf.translation = Self::site(&self.buildings, row)
                }
            }
        }
        let now = Self::site(&self.buildings, Building::Pavilion.site());
        let delta = now - old;
        if delta == Vec3::ZERO {
            return;
        }
        for (light, mut tf) in world.query::<(&HearthLight, &mut Transform)>().iter_mut(world) {
            if !light.emberstone {
                tf.translation += delta
            }
        }
        for mut tf in world.query_filtered::<&mut Transform, With<PavilionBounce>>().iter_mut(world) {
            tf.translation += delta
        }
        for mut mote in world.query::<&mut EmberMote>().iter_mut(world) {
            if !mote.emberstone {
                mote.source += delta
            }
        }
        rain::move_pavilion(world, now);
    }

    fn needs_refresh(&self, elapsed: f32, focus: Vec2) -> bool {
        self.next_update == 0.
            || focus.distance_squared(self.focus) > VIEW_JUMP_SQUARED
            || (elapsed >= self.next_update && focus != self.focus)
    }

    fn refresh(&mut self, world: &mut World, focus: Vec3, eye: Vec3) {
        self.focus = focus.xz();
        self.pending.clear();
        let server = world.resource::<AssetServer>().clone();
        for (index, row) in island_dressing().iter().enumerate() {
            if self.village.as_ref().is_some_and(|v| !v.includes_row(index)) {
                if let Some((e, _)) = self.active.remove(&index) {
                    world.despawn(e);
                }
                continue;
            }
            if row.care().is_some() || row.food().is_some() || row.garden() {
                continue;
            }
            let mut pos = Self::site(&self.buildings, row);
            if let Some(v) = &self.village {
                if let Some(a) = world.get_resource::<IslandAssets>() {
                    pos.y += offset(&a.surface, pos, &v.terrain);
                }
                if let Some((e, _)) = self.active.get(&index) {
                    if let Some(mut t) = world.get_mut::<Transform>(*e) {
                        t.translation.y = pos.y;
                    }
                }
            }
            let dist = pos.xz().distance(focus.xz());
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
            if dist > limit && row.kind != SanctuaryModel::MotherTree.asset() {
                if let Some(&(e, _)) = self.active.get(&index) {
                    if let Some(mut r) = world.get_mut::<DressingRange>(e) {
                        r.0 = false;
                    }
                }
                continue;
            }
            let has_lods = small || tree || row.kind == "bramble_thicket";
            let lod = if !has_lods || dist < 38. {
                0
            } else if dist < 92. {
                1
            } else {
                2
            };
            if let Some(&(e, act)) = self.active.get(&index) {
                if let Some(mut r) = world.get_mut::<DressingRange>(e) {
                    r.0 = true;
                }
                if act == lod {
                    continue;
                }
            }
            let scenes = self.models.entry(row.asset.clone()).or_insert_with(|| {
                std::array::from_fn(|l| {
                    server.load(GltfAssetLabel::Scene(if has_lods { l } else { 0 }).from_asset(row.asset.clone()))
                })
            });
            self.pending.push(DressingRequest {
                index,
                lod,
                distance: dist.min(pos.distance(eye)),
                small,
                tree,
                scene: scenes[lod].clone(),
            });
        }
        self.pending.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.index.cmp(&b.index)));
        let changes: Vec<_> = world
            .query::<(Entity, &DressingShadow, Has<NotShadowCaster>)>()
            .iter(world)
            .filter_map(|(e, owner, dis)| {
                let hide = outside_shadow_range(world.get::<Transform>(owner.0)?.translation, self.focus);
                (hide != dis).then_some((e, hide))
            })
            .collect();
        for (e, hide) in changes {
            let mut em = world.entity_mut(e);
            if hide {
                em.insert(NotShadowCaster);
            } else {
                em.remove::<NotShadowCaster>();
            }
        }
    }

    fn attach_ready(&mut self, world: &mut World) {
        // Behind the opaque opening cover while initial scenes are streaming,
        // attach every ready scene immediately so materials enter PipelineCache
        // without trickling across the live camera-panning frame budget.
        let mut remaining = if world.get_resource::<Opening>().is_some_and(Opening::is_streaming) {
            usize::MAX
        } else {
            SCENES_PER_FRAME
        };
        self.pending.retain(|req| {
            if remaining == 0 || !world.resource::<Assets<WorldAsset>>().contains(&req.scene) {
                return true;
            }
            remaining -= 1;
            let scene = WorldAssetRoot(req.scene.clone());
            let entity = if let Some(&(e, _)) = self.active.get(&req.index) {
                world.entity_mut(e).insert(scene);
                e
            } else {
                let row = &island_dressing()[req.index];
                let mut pose = Transform::from_translation(Self::site(&self.buildings, row))
                    .with_rotation(Quat::from_rotation_y(row.yaw))
                    .with_scale(Vec3::splat(row.scale));
                if let Some(island) = world.get_resource::<IslandAssets>() {
                    if let Some(v) = &self.village {
                        pose.translation.y += offset(&island.surface, pose.translation, &v.terrain);
                    }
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
                if req.small {
                    root.insert(SmallDressing);
                }
                root.observe(configure_scene);
                if req.tree && row.kind != SanctuaryModel::MotherTree.asset() {
                    root.observe(roots::fit);
                }
                if matches!(row.kind.as_str(), "lineage_shrine" | "stepping_stones") {
                    root.observe(shrine::dress);
                }
                root.id()
            };
            self.active.insert(req.index, (entity, req.lod));
            false
        });
    }
}

#[test]
fn hearth_animation_and_scene_budget_preserve_waiting_models() {
    use crate::player_settings::QualityLevelWithOff::{High, Low, Off};
    let mut world = World::new();
    let climate =
        serde_json::from_value(serde_json::json!({"day": 1, "tick_of_day": 8000, "weather": "Clear"})).unwrap();
    let spark = world
        .spawn((EmberMote { source: Vec3::ZERO, index: 3, emberstone: false }, Transform::IDENTITY, Visibility::Hidden))
        .id();
    let light = world.spawn((HearthLight { emberstone: false }, PointLight::default())).id();
    animate_hearth(&mut world, climate, Vec3::ZERO, 0., High);
    let (p0, i0) =
        (world.get::<Transform>(spark).unwrap().translation, world.get::<PointLight>(light).unwrap().intensity);
    animate_hearth(&mut world, climate, Vec3::ZERO, 1. / 60., High);
    assert!(
        p0 != world.get::<Transform>(spark).unwrap().translation
            && i0 != world.get::<PointLight>(light).unwrap().intensity
            && world.get::<Visibility>(spark) == Some(&Visibility::Inherited)
    );
    for tier in [Low, Off] {
        animate_hearth(&mut world, climate, Vec3::ZERO, 0.1, tier);
        assert_eq!(world.get::<Visibility>(spark), Some(&Visibility::Hidden));
    }

    let mut world = World::new();
    let mut assets = Assets::<WorldAsset>::default();
    let (orig, delayed, ready) =
        (assets.add(WorldAsset::new(World::new())), assets.reserve_handle(), assets.add(WorldAsset::new(World::new())));
    world.insert_resource(assets);
    let mut d = Dressing {
        active: BTreeMap::new(),
        models: BTreeMap::new(),
        next_update: 0.,
        focus: Vec2::ZERO,
        pending: Vec::new(),
        settled_rain: None,
        village: None,
        buildings: default(),
    };
    for i in 0..SCENES_PER_FRAME + 2 {
        if i % 2 == 0 {
            d.active.insert(i, (world.spawn(WorldAssetRoot(orig.clone())).id(), 2));
        }
        d.pending.push(DressingRequest {
            index: i,
            lod: 0,
            distance: i as f32,
            small: false,
            tree: false,
            scene: if i == 0 { delayed.clone() } else { ready.clone() },
        });
    }
    let first = d.active[&0].0;
    assert!(d.needs_refresh(0., Vec2::ZERO));
    d.next_update = 0.22;
    assert!(!d.needs_refresh(0.1, Vec2::X) && d.needs_refresh(0.1, Vec2::X * 13.) && d.needs_refresh(0.3, Vec2::X));
    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_secs(1));
    world.insert_resource(time);
    world.insert_resource(d);
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let d = world.resource::<Dressing>();
    assert!(
        !d.initial_scenes_attached()
            && d.pending.len() == 2
            && d.pending[0].index == 0
            && d.pending[1].index == SCENES_PER_FRAME + 1
            && world.get::<WorldAssetRoot>(first).unwrap().0 == orig
    );
    for i in 1..=SCENES_PER_FRAME {
        assert_eq!(
            (d.active[&i].1, world.get::<WorldAssetRoot>(d.active[&i].0).unwrap().0.clone()),
            (0, ready.clone())
        );
    }
    world.resource_mut::<Assets<WorldAsset>>().insert(delayed.id(), WorldAsset::new(World::new())).unwrap();
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let d = world.resource::<Dressing>();
    assert!(
        d.initial_scenes_attached()
            && d.pending.is_empty()
            && d.active[&0] == (first, 0)
            && world.get::<WorldAssetRoot>(first).unwrap().0 == delayed
            && world.query::<&WorldAssetRoot>().iter(&world).count() == SCENES_PER_FRAME + 2
    );
}

#[test]
fn opening_streaming_attaches_ready_scenes_and_restores_budget_after_streaming() {
    let mut world = World::new();
    let mut assets = Assets::<WorldAsset>::default();
    let (delayed, ready) = (assets.reserve_handle(), assets.add(WorldAsset::new(World::new())));
    world.insert_resource(assets);
    world.insert_resource(Opening::for_test(true));
    let mut time = Time::<()>::default();
    time.advance_by(std::time::Duration::from_secs(1));
    world.insert_resource(time);
    let total_ready = SCENES_PER_FRAME + 5;
    let mut d = Dressing {
        active: BTreeMap::new(),
        models: BTreeMap::new(),
        next_update: 0.22,
        focus: Vec2::ZERO,
        pending: Vec::new(),
        settled_rain: None,
        village: None,
        buildings: default(),
    };
    d.pending.push(DressingRequest {
        index: 0,
        lod: 0,
        distance: 0.0,
        small: false,
        tree: false,
        scene: delayed.clone(),
    });
    for i in 1..=total_ready {
        d.pending.push(DressingRequest {
            index: i,
            lod: 0,
            distance: i as f32,
            small: false,
            tree: false,
            scene: ready.clone(),
        });
    }
    world.insert_resource(d);
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let d = world.resource::<Dressing>();
    assert_eq!(d.active.len(), total_ready);
    assert_eq!(d.pending.len(), 1);
    assert_eq!(d.pending[0].index, 0);
    assert!(!d.initial_scenes_attached());

    // Once opening leaves STREAMING (e.g. during fade-out), live SCENES_PER_FRAME budget resumes immediately.
    world.insert_resource(Opening::for_test(false));
    {
        let mut d = world.resource_mut::<Dressing>();
        for i in (total_ready + 1)..=(total_ready + SCENES_PER_FRAME + 2) {
            d.pending.push(DressingRequest {
                index: i,
                lod: 0,
                distance: i as f32,
                small: false,
                tree: false,
                scene: ready.clone(),
            });
        }
    }
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let d = world.resource::<Dressing>();
    assert_eq!(d.active.len(), total_ready + SCENES_PER_FRAME);
    assert_eq!(d.pending.len(), 3);

    // Removing Opening keeps the live SCENES_PER_FRAME budget enforced.
    world.remove_resource::<Opening>();
    let base = total_ready + SCENES_PER_FRAME + 2;
    {
        let mut d = world.resource_mut::<Dressing>();
        for i in (base + 1)..=(base + SCENES_PER_FRAME + 1) {
            d.pending.push(DressingRequest {
                index: i,
                lod: 0,
                distance: i as f32,
                small: false,
                tree: false,
                scene: ready.clone(),
            });
        }
    }
    update(&mut world, Vec3::ZERO, Transform::IDENTITY, false);
    let d = world.resource::<Dressing>();
    assert_eq!(d.active.len(), total_ready + 2 * SCENES_PER_FRAME);
    assert_eq!(d.pending.len(), 4);
}

#[test]
fn first_canopy_build_uses_restored_clearings_before_dressing_is_ready() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, bevy::asset::AssetPlugin::default()))
        .init_asset::<Image>()
        .init_asset::<Mesh>()
        .init_asset::<foliage::FoliageMaterial>();
    let world = app.world_mut();
    foliage::start(world, Handle::default(), Vec4::ONE);
    let before = world.resource::<Assets<Mesh>>().len();
    let rows = island_dressing();
    let pine = rows.iter().position(|r| r.kind == "highland_pine").unwrap();
    let mut village = alife_world::Village::default();
    village.cleared.extend((0..rows.len()).filter(|&i| i != pine));
    world.insert_resource(Dressing {
        active: BTreeMap::new(),
        models: BTreeMap::new(),
        next_update: 0.,
        focus: Vec2::ZERO,
        pending: Vec::new(),
        settled_rain: None,
        village: Some(std::sync::Arc::new(village)),
        buildings: default(),
    });

    foliage::distant_canopy(world);
    assert!(!world.resource::<Dressing>().initial_scenes_attached());
    let meshes = world.resource::<Assets<Mesh>>();
    assert_eq!(meshes.len(), before + 1, "only the surviving pine needs a batch");
    let [x, _, z] = rows[pine].position;
    let mut forest = world.query::<(&Name, &Mesh3d)>();
    let (_, handle) =
        forest.iter(world).find(|(name, _)| name.as_str() == "Distant island forest highland-pine").unwrap();
    let mesh = world.resource::<Assets<Mesh>>().get(&handle.0).unwrap();
    let Some(bevy::mesh::VertexAttributeValues::Float32x2(roots)) = mesh.attribute(Mesh::ATTRIBUTE_UV_1) else {
        panic!("missing canopy roots");
    };
    assert!(!roots.is_empty() && roots.iter().all(|root| *root == [x, z]));
}
