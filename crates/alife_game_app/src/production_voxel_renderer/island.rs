//! Island chunk and prop rendering for the playable world.
pub(super) mod atmosphere;
mod falls;
mod foliage;
mod garden_ground;
mod illumination;
pub(super) use garden_ground::RaisedBed;
pub(super) mod materials;
mod nursery;
mod opening;
mod rain;
pub(super) mod sanctuary_render;
mod shoreline;
mod terrain_layers;
pub(super) mod water_surface;
mod waves;
use super::*;
use bevy::{
    gltf::{Gltf, GltfMesh},
    light::NotShadowCaster,
    prelude::*,
};

#[derive(Resource)]
pub(super) struct IslandActive;
fn placements() -> &'static [Prop] {
    static PLACEMENTS: std::sync::OnceLock<Vec<Prop>> = std::sync::OnceLock::new();
    PLACEMENTS.get_or_init(|| {
        serde_json::from_str(include_str!("../../assets/landscape/island/props.json"))
            .expect("validated island prop placements")
    })
}
pub(super) fn has_baked_art(terrain: Option<&alife_world::WorldTerrain>) -> bool {
    terrain.is_some_and(|terrain| {
        terrain.binding() == alife_world::island_terrain().binding() || is_v2(terrain)
    })
}

pub(super) fn is_v2(terrain: &alife_world::WorldTerrain) -> bool {
    terrain.binding() == alife_world::island_v2_terrain().binding()
}

// A cut to another part of the island cannot reuse the previous
// terrain, foliage or shadow distances until the next timed refresh.
const VIEW_JUMP_SQUARED: f32 = 12. * 12.;

#[derive(Resource)]
pub(super) struct IslandAssets {
    terrain: Handle<Gltf>,
    props: BTreeMap<String, Handle<Gltf>>,
    v2: bool,
    surface: std::sync::Arc<alife_world::TerrainSurface>,
    pub(super) spawned: bool,
    bootstrap_ground: Option<Entity>,
    pub(super) follow_focus: Option<Vec3>,
    last_eye: Vec2,
    next_update: f64,
    terrain_roughness: Vec<(Handle<StandardMaterial>, f32)>,
    terrain_textures: Vec<Handle<Image>>,
    wet: bool,
}

impl IslandAssets {
    // At eye height the centre ray can graze a ridge, then hit the far bank
    // a frame later. Keep detail at the displayed creature during follow.
    // Picking, navigation and the map still use the real terrain intersection.
    fn detail_focus(&self, camera: &Transform, projection: &Projection) -> Vec3 {
        self.follow_focus.unwrap_or_else(|| {
            if self.v2 {
                island_detail_focus(camera, projection, &self.surface)
            } else {
                focus_on_surface(camera, &self.surface)
            }
        })
    }

    pub(super) fn uses_field_shadows(&self, projection: &Projection) -> bool {
        self.v2 && matches!(projection, Projection::Perspective(_))
    }
}
#[derive(Component)]
pub(super) struct TerrainLod {
    materials: [Handle<StandardMaterial>; 3],
    meshes: [Handle<Mesh>; 3],
    center: Vec3,
    current: usize,
}
#[derive(Component)]
pub(super) struct PropRange {
    position: Vec3,
    distance: f32,
    meshes: [Handle<Mesh>; 3],
    current: usize,
    tree: bool,
}

// Non-tree prop visibility must remain below the L2 selection cutoffs.
const SOLID_PROP_DRAW_DISTANCE: f32 = 210.0;
#[derive(Component)]
pub(super) struct TerrainSun {
    enabled: bool,
    cascades: usize,
}

impl TerrainSun {
    pub(super) const fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) const fn cascades(&self) -> usize {
        self.cascades
    }

    pub(super) fn set_shadow_config(&mut self, enabled: bool, cascades: usize) {
        self.enabled = enabled;
        self.cascades = cascades.max(1);
    }
}

#[derive(Clone, Copy, PartialEq)]
struct ShadowCascadeInputs {
    count: usize,
    near: f32,
    far: f32,
    field: bool,
}

impl ShadowCascadeInputs {
    fn config(self) -> bevy::light::CascadeShadowConfig {
        // A perspective frustum grows with distance. Keep the near cascades
        // fixed in camera space as the focus crosses slopes and river banks.
        // With three maps, cover the creature, clearing, then distant hills.
        if self.field && self.count == 3 {
            return bevy::light::CascadeShadowConfig {
                minimum_distance: self.near,
                bounds: vec![14., 40., self.far],
                overlap_proportion: 0.12,
            };
        }
        bevy::light::CascadeShadowConfigBuilder {
            num_cascades: self.count,
            minimum_distance: self.near,
            maximum_distance: self.far,
            first_cascade_far_bound: self.near + (self.far - self.near) * 0.55,
            overlap_proportion: 0.18,
        }
        .build()
    }
}

struct CachedShadowConfig {
    inputs: ShadowCascadeInputs,
    config: bevy::light::CascadeShadowConfig,
}

// Cache only the desired configuration. Each actual component is still checked
// every eligible update, including newly spawned or externally edited lights.
#[derive(Default)]
pub(super) struct ShadowConfigCache {
    current: Option<CachedShadowConfig>,
}

impl ShadowConfigCache {
    fn desired(&mut self, inputs: ShadowCascadeInputs) -> &bevy::light::CascadeShadowConfig {
        if self.current.as_ref().is_none_or(|c| c.inputs != inputs) {
            self.current = Some(CachedShadowConfig {
                inputs,
                config: inputs.config(),
            });
        }
        &self
            .current
            .as_ref()
            .expect("desired cascade config")
            .config
    }
}

fn cascade_configs_equal(
    actual: &bevy::light::CascadeShadowConfig,
    desired: &bevy::light::CascadeShadowConfig,
) -> bool {
    actual.minimum_distance == desired.minimum_distance
        && actual.overlap_proportion == desired.overlap_proportion
        && actual.bounds == desired.bounds
}

#[derive(serde::Deserialize)]
struct Prop {
    kind: String,
    position: [f32; 3],
    scale: f32,
    yaw: f32,
}

fn grounded_prop_position(
    kind: &str,
    authored: [f32; 3],
    surface: &alife_world::TerrainSurface,
) -> Vec3 {
    let mut position = Vec3::from_array(authored);
    // Ground-centred plants follow the selected near-mesh triangles. Keep
    // authored placements for trees and solid props with baked collision proxies.
    if matches!(
        kind,
        "Grass" | "Fern" | "Flowers" | "BerryBush" | "CoastalShrub"
    ) {
        if let Some(height) = surface.height(position.x, position.z) {
            position.y = height;
        }
    }
    position
}

fn prop_view_state(
    tree: bool,
    draw_distance: f32,
    distance: f32,
    height: f32,
) -> (Visibility, usize) {
    let range = if tree {
        draw_distance.max(height * 0.9)
    } else {
        draw_distance
    };
    let visibility = if distance < range && (tree || height < 240.0) {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    let lod = if height > 350.0 || distance > 240.0 {
        2
    } else if height > 80.0 || distance > 100.0 {
        1
    } else {
        0
    };
    (visibility, lod)
}

pub(super) fn stop(world: &mut World) {
    if let Some(island) = world.remove_resource::<IslandAssets>() {
        if island.wet {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            for (handle, dry) in island.terrain_roughness {
                if let Some(material) = materials.get_mut(&handle) {
                    material.perceptual_roughness = dry;
                }
            }
        }
    }
    atmosphere::restore_camera(world);
    world.remove_resource::<water_surface::BakedWater>();
    world.remove_resource::<materials::IslandMaterials>();
    world.remove_resource::<foliage::WindMaterials>();
}
pub(super) fn start(world: &mut World) {
    let Some(selected) = world.get_resource::<creature_grounding::SelectedTerrain>() else {
        return;
    };
    if !has_baked_art(Some(&selected.0)) {
        return;
    }
    let v2 = is_v2(&selected.0);
    let sanctuary = v2.then(|| selected.0.clone());
    let surface = selected.0.surface().clone();
    stop(world);
    world.insert_resource(IslandActive);
    let mut lights = world.query_filtered::<(
        Entity,
        &DirectionalLight,
        Option<&bevy::light::CascadeShadowConfig>,
    ), With<Fvr04ProductionRuntimeSceneRoot>>();
    let suns: Vec<_> = lights
        .iter(world)
        .map(|(e, l, c)| {
            (
                e,
                TerrainSun {
                    enabled: l.shadows_enabled,
                    cascades: c.map_or(1, |c| c.bounds.len()),
                },
            )
        })
        .collect();
    for (entity, sun) in suns {
        world.entity_mut(entity).insert(sun);
    }
    let Some(server) = world.get_resource::<AssetServer>() else {
        return;
    };
    let mut handles = BTreeMap::new();
    if !v2 {
        for p in placements() {
            handles
                .entry(p.kind.clone())
                .or_insert_with(|| server.load(format!("landscape/island/{}.glb", p.kind)));
        }
    }
    let terrain = server.load(if v2 {
        "landscape/island-v2/terrain-chunks.glb"
    } else {
        "landscape/island/terrain-chunks.glb"
    });
    let details: Vec<(String, Handle<Scene>)> = if v2 {
        ["inland-water", "surface-detail"]
            .into_iter()
            .map(|name| {
                let scene = server.load(
                    bevy::gltf::GltfAssetLabel::Scene(0)
                        .from_asset(format!("landscape/island-v2/{name}.glb")),
                );
                (name.to_owned(), scene)
            })
            .collect()
    } else {
        Vec::new()
    };
    let size = Vec2::splat(10000.0);
    let center = Vec3::new(
        surface.origin_x + (surface.width - 1) as f32 * surface.spacing * 0.5,
        0.0,
        surface.origin_z + (surface.depth - 1) as f32 * surface.spacing * 0.5,
    );
    let bootstrap_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(bootstrap_surface(&surface));
    let bootstrap_material =
        world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                perceptual_roughness: 1.0,
                ..default()
            });
    let bootstrap_ground = world
        .spawn((
            Name::new("Island while detailed terrain streams"),
            Mesh3d(bootstrap_mesh),
            MeshMaterial3d(bootstrap_material),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ))
        .id();
    world.insert_resource(IslandAssets {
        terrain,
        props: handles,
        v2,
        surface: surface.clone(),
        spawned: false,
        bootstrap_ground: Some(bootstrap_ground),
        follow_focus: None,
        last_eye: Vec2::ZERO,
        next_update: 0.0,
        terrain_roughness: Vec::new(),
        terrain_textures: Vec::new(),
        wet: false,
    });
    if v2 {
        materials::spawn(world, &surface, size, center);
        if let Some(terrain) = sanctuary.as_ref() {
            sanctuary_render::start(world, terrain);
        }
        atmosphere::spawn_particles(world, &surface);
        for (name, scene) in details {
            let is_water = name == "inland-water";
            let mut root = world.spawn((
                Name::new(name),
                SceneRoot(scene),
                Fvr04ProductionRuntimeSceneRoot,
                bevy::picking::Pickable::IGNORE,
            ));
            if is_water {
                root.observe(register_water);
            } else {
                root.observe(light_ground_cover);
            }
        }
        return;
    }
    nursery::plant(world, &surface);
    let (mesh, mut material, images) = terrain_water::island_water(&surface, size, center);
    let [shore, ripple] = images.map(|image| world.resource_mut::<Assets<Image>>().add(image));
    material.base_color_texture = Some(shore);
    material.normal_map_texture = Some(ripple);
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let water = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(material);
    world.spawn((
        Name::new("Approved terrain water"),
        Mesh3d(mesh),
        MeshMaterial3d(water),
        Transform::from_translation(center),
        NotShadowCaster,
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

fn register_water(
    ready: On<bevy::scene::SceneInstanceReady>,
    children: Query<&Children>,
    geometry: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    parents: Query<&ChildOf>,
    names: Query<&Name>,
    transforms: bevy::transform::helper::TransformHelper,
    mut meshes: ResMut<Assets<Mesh>>,
    island: Res<IslandAssets>,
    materials: Res<materials::IslandMaterials>,
    art_materials: Res<Assets<StandardMaterial>>,
    mut waters: ResMut<Assets<materials::Water>>,
    mut images: ResMut<Assets<Image>>,
    mut commands: Commands,
) {
    let mut water = water_surface::BakedWater::new(&island.surface);
    for entity in children.iter_descendants(ready.entity) {
        commands
            .entity(entity)
            .insert((NotShadowCaster, bevy::picking::Pickable::IGNORE));
        if let (Ok((handle, art_material)), Ok(pose)) = (
            geometry.get(entity),
            transforms.compute_global_transform(entity),
        ) {
            let waterfall = names
                .get(entity)
                .is_ok_and(|name| name.contains("Mist_Falls"))
                || parents.get(entity).is_ok_and(|parent| {
                    names
                        .get(parent.parent())
                        .is_ok_and(|name| name.contains("Mist_Falls"))
                });
            let material = materials.freshwater(waterfall);
            if waterfall {
                if let Some(mesh) = meshes.get_mut(&handle.0) {
                    water_surface::smooth_chute_normals(mesh);
                }
            }
            commands
                .entity(entity)
                .remove::<MeshMaterial3d<StandardMaterial>>()
                .insert(MeshMaterial3d(material.clone()));
            if let Some(mesh) = meshes.get(&handle.0) {
                water.mesh(mesh, &pose);
                if let Some(material) = waters.get_mut(&material) {
                    let edge = waterfall
                        .then(|| water_surface::feathered_waterfall_edges(mesh))
                        .flatten()
                        .map(|image| images.add(image));
                    let detail = art_materials
                        .get(art_material)
                        .and_then(|art| art.normal_map_texture.clone());
                    material.bind_surface_detail(edge, detail);
                }
            }
        }
    }
    let wet_cells = water.covered_cells();
    if wet_cells == 0 {
        warn!("Island water scene has no projectable surface");
    } else {
        info!("Island water: {wet_cells} projected cells");
        materials::mark_banks(&mut images, &materials, &water, &island.surface);
        water.bake_contacts(&mut images);
        commands.insert_resource(water);
        commands.queue(shoreline::spawn);
    }
}

fn light_ground_cover(
    ready: On<bevy::scene::SceneInstanceReady>,
    children: Query<&Children>,
    geometry: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let mut adjusted_meshes = std::collections::HashSet::new();
    let mut adjusted_materials = std::collections::HashSet::new();
    for entity in children.iter_descendants(ready.entity) {
        commands
            .entity(entity)
            .insert((NotShadowCaster, bevy::picking::Pickable::IGNORE));
        if let Ok((handle, material)) = geometry.get(entity) {
            commands
                .entity(entity)
                .insert(foliage::WindSurface::AuthoredGroundCover);
            if adjusted_meshes.insert(handle.id()) {
                if let Some(mesh) = meshes.get_mut(&handle.0) {
                    mesh.insert_attribute(
                        Mesh::ATTRIBUTE_NORMAL,
                        vec![[0., 1., 0.]; mesh.count_vertices()],
                    );
                }
            }
            if adjusted_materials.insert(material.id()) {
                if let Some(material) = materials.get_mut(&material.0) {
                    // Both card faces are visible and use the same upward lighting normal.
                    material.cull_mode = None;
                    material.double_sided = false;
                    material.perceptual_roughness = 1.;
                }
            }
        }
    }
}
/// The real island is immediately visible, even while the authored glTF is
/// streaming. The coarse mesh samples the same immutable heightfield and never
/// participates in picking, collision, or the simulation.
fn bootstrap_surface(surface: &alife_world::TerrainSurface) -> Mesh {
    let samples = |count| {
        (0..count - 1)
            .step_by(4)
            .chain(std::iter::once(count - 1))
            .collect::<Vec<usize>>()
    };
    let xs = samples(surface.width);
    let zs = samples(surface.depth);
    let mut positions = Vec::with_capacity(xs.len() * zs.len());
    let mut colors = Vec::with_capacity(positions.capacity());
    let mut indices = Vec::with_capacity((xs.len() - 1) * (zs.len() - 1) * 6);
    for (j, &z) in zs.iter().enumerate() {
        for (i, &x) in xs.iter().enumerate() {
            let wx = surface.origin_x + x as f32 * surface.spacing;
            let wz = surface.origin_z + z as f32 * surface.spacing;
            let h = surface.height(wx, wz).unwrap_or(0.0);
            positions.push([wx, h, wz]);
            let grass = ((h - 1.0) / 2.5).clamp(0., 1.);
            let grain = (wx * 0.23 + wz * 0.41).sin() * 0.014;
            colors.push([
                0.46 - 0.23 * grass + grain,
                0.40 - 0.085 * grass + grain,
                0.26 - 0.12 * grass + grain,
                1.0,
            ]);
            if i + 1 < xs.len() && j + 1 < zs.len() {
                let a = positions.len() as u32 - 1;
                let b = a + xs.len() as u32;
                indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh.compute_smooth_normals();
    mesh
}

pub(super) fn view_height(projection: &Projection) -> f32 {
    match projection {
        Projection::Orthographic(p) => match p.scaling_mode {
            bevy::camera::ScalingMode::FixedVertical { viewport_height } => {
                viewport_height * p.scale
            }
            _ => p.area.height(),
        },
        _ => 30.0,
    }
}

pub(super) const FIELD_FOV: f32 = 1.10;

pub(super) fn field_view(target: Vec3) -> Transform {
    let focus = target + Vec3::Y * 0.70;
    Transform::from_translation(focus + Vec3::new(2.0, 4.65, 23.7)).looking_at(focus, Vec3::Y)
}
pub(super) fn focus_on_surface(camera: &Transform, surface: &alife_world::TerrainSurface) -> Vec3 {
    let d = camera.rotation * Vec3::NEG_Z;
    surface
        .ray_hit(
            Vec3f::new(
                camera.translation.x,
                camera.translation.y,
                camera.translation.z,
            ),
            Vec3f::new(d.x, d.y, d.z),
            10000.0,
        )
        .map(|p| Vec3::new(p.x, p.y, p.z))
        .unwrap_or_else(|| camera.translation + d * (-camera.translation.y / d.y.min(-0.01)))
}

// A level or upward ray can miss the island or cross a distant ridge.
// Keep foreground detail around the viewer in either case. Let the footprint
// grow with altitude for aerial views. Orthographic cameras have an artificial
// setback and must keep their original intersection.
fn island_detail_focus(
    camera: &Transform,
    projection: &Projection,
    surface: &alife_world::TerrainSurface,
) -> Vec3 {
    let hit = focus_on_surface(camera, surface);
    if !matches!(projection, Projection::Perspective(_)) {
        return hit;
    }
    let eye = camera.translation;
    let floor = surface.height(eye.x, eye.z).unwrap_or(0.);
    let reach = (2. * (eye.y - floor)).max(18.);
    let delta = hit.xz() - eye.xz();
    if delta.length_squared() <= reach * reach && camera.forward().y < 0. {
        return hit;
    }
    let at = eye.xz() + camera.forward().xz().normalize_or_zero() * reach;
    Vec3::new(at.x, surface.height(at.x, at.y).unwrap_or(floor), at.y)
}

/// Orthographic eye placement backs far away to keep terrain below its near
/// plane. The viewing footprint, rather than that synthetic origin, controls LOD.
pub(super) fn viewing_eye(
    camera: &Transform,
    projection: &Projection,
    surface: Option<&alife_world::TerrainSurface>,
) -> Vec3 {
    let (Projection::Orthographic(view), Some(surface)) = (projection, surface) else {
        return camera.translation;
    };
    let height = match view.scaling_mode {
        ScalingMode::FixedVertical { viewport_height } => viewport_height * view.scale,
        _ => view.area.height(),
    };
    focus_on_surface(camera, surface) + camera.rotation * Vec3::Z * height
}
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "Bevy injects independent ECS system parameters and disjoint component queries."
)]
pub(super) fn update(
    mut commands: Commands,
    time: Res<Time>,
    assets: Option<ResMut<IslandAssets>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    gltf_meshes: Option<Res<Assets<GltfMesh>>>,
    standard_materials: Option<Res<Assets<StandardMaterial>>>,
    mut images: Option<ResMut<Assets<Image>>>,
    mut chunks: Query<
        (
            &mut Mesh3d,
            Option<&mut MeshMaterial3d<StandardMaterial>>,
            &mut TerrainLod,
            Entity,
            Has<NotShadowCaster>,
        ),
        Without<PropRange>,
    >,
    mut props: Query<(&mut Mesh3d, &mut Visibility, &mut PropRange), Without<TerrainLod>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    creatures: Query<(&Transform, &ProductionCreatureAssemblyRoot)>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    gfx: Option<Res<super::settings_runtime::GraphicsQualityRuntime>>,
    mut suns: Query<(
        &mut DirectionalLight,
        &mut bevy::light::CascadeShadowConfig,
        &TerrainSun,
    )>,
    mut shadow_configs: Local<ShadowConfigCache>,
) {
    let Some(mut assets) = assets else {
        return;
    };
    let (Some(gltfs), Some(gltf_meshes)) = (gltfs, gltf_meshes) else {
        return;
    };
    let Some((camera, projection)) = cameras.iter().next() else {
        return;
    };
    if !assets.spawned {
        let Some(terrain) = gltfs.get(&assets.terrain) else {
            return;
        };
        if assets.props.values().any(|h| gltfs.get(h).is_none()) {
            return;
        }
        let surface = &assets.surface;
        let mut material_handles = BTreeMap::new();
        let nx = (surface.width - 1).div_ceil(32);
        let nz = (surface.depth - 1).div_ceil(32);
        for z in 0..nz {
            for x in 0..nx {
                let mesh_for = |level| {
                    let name = format!("Island_{x}_{z}_L{level}");
                    gltf_meshes
                        .get(&terrain.named_meshes[name.as_str()])
                        .expect("approved chunk")
                };
                let levels =
                    std::array::from_fn(|level| mesh_for(level).primitives[0].mesh.clone());
                let materials = std::array::from_fn(|level| {
                    mesh_for(level).primitives[0]
                        .material
                        .clone()
                        .expect("approved terrain material")
                });
                for handle in &materials {
                    material_handles
                        .entry(handle.id())
                        .or_insert_with(|| handle.clone());
                }
                let cx = surface.origin_x
                    + (x * 32 + 16).min(surface.width - 1) as f32 * surface.spacing;
                let cz = surface.origin_z
                    + (z * 32 + 16).min(surface.depth - 1) as f32 * surface.spacing;
                let center = Vec3::new(cx, surface.height(cx, cz).unwrap_or(0.0), cz);
                commands.spawn((
                    Name::new(format!("Island chunk {x}/{z}")),
                    Mesh3d(levels[0].clone()),
                    MeshMaterial3d(materials[0].clone()),
                    Transform::default(),
                    TerrainLod {
                        meshes: levels,
                        materials,
                        center,
                        current: 0,
                    },
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
        let mut shared_prop_material = None;
        let prop_placements = if assets.v2 { &[] } else { placements() };
        for p in prop_placements {
            let gltf = gltfs.get(&assets.props[&p.kind]).unwrap();
            let position = grounded_prop_position(&p.kind, p.position, surface);
            let tree = matches!(p.kind.as_str(), "Broadleaf" | "Conifer" | "Sapling");
            let small = matches!(p.kind.as_str(), "Grass" | "Fern" | "Flowers");
            let distance = if small {
                45.0
            } else if tree {
                360.0
            } else {
                SOLID_PROP_DRAW_DISTANCE
            };
            let primitive = &gltf_meshes
                .get(&gltf.named_meshes[format!("{}_L0", p.kind).as_str()])
                .unwrap()
                .primitives[0];
            let levels = std::array::from_fn(|level| {
                gltf_meshes
                    .get(&gltf.named_meshes[format!("{}_L{level}", p.kind).as_str()])
                    .unwrap()
                    .primitives[0]
                    .mesh
                    .clone()
            });
            let material = shared_prop_material
                .get_or_insert_with(|| primitive.material.clone().unwrap())
                .clone();
            let mut entity = commands.spawn((
                Name::new(format!("Island {}", p.kind)),
                Mesh3d(levels[0].clone()),
                MeshMaterial3d(material),
                Transform::from_translation(position)
                    .with_scale(Vec3::splat(p.scale))
                    .with_rotation(Quat::from_rotation_y(p.yaw)),
                PropRange {
                    position,
                    distance,
                    meshes: levels,
                    current: 0,
                    tree,
                },
                Visibility::Hidden,
                Fvr04ProductionRuntimeSceneRoot,
            ));
            if small {
                entity.insert(NotShadowCaster);
            }
        }
        info!("Island loaded: {nx}x{nz} terrain chunks, shared prop meshes, 3 LODs");
        if let Some(materials) = standard_materials.as_deref() {
            if assets.v2 {
                let mut textures = BTreeMap::new();
                for material in material_handles
                    .values()
                    .filter_map(|handle| materials.get(handle))
                {
                    for image in [
                        &material.base_color_texture,
                        &material.normal_map_texture,
                        &material.metallic_roughness_texture,
                        &material.occlusion_texture,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        textures.entry(image.id()).or_insert_with(|| image.clone());
                    }
                }
                assets.terrain_textures.extend(textures.into_values());
            }
            assets.terrain_roughness = material_handles
                .into_values()
                .filter_map(|handle| {
                    Some((handle.clone(), materials.get(&handle)?.perceptual_roughness))
                })
                .collect();
        }
        if let Some(ground) = assets.bootstrap_ground.take() {
            commands.entity(ground).despawn();
        }
        assets.spawned = true;
    }
    if let Some(images) = images.as_deref_mut() {
        let aniso = gfx.as_deref().map_or(8, |g| g.anisotropy_clamp);
        if let Some(index) = assets
            .terrain_textures
            .iter()
            .position(|handle| images.contains(handle))
        {
            let handle = assets.terrain_textures.swap_remove(index);
            if let Some(image) = images.get_mut(&handle) {
                materials::filter_terrain_texture_with_anisotropy(image, aniso);
            }
        }
    }
    // Refresh on every rendered frame. Ground cover, props and terrain each
    // have their own slower refresh intervals and must agree on the target.
    let target = follow
        .as_deref()
        .filter(|state| state.enabled && matches!(projection, Projection::Perspective(_)))
        .and_then(|state| state.target_stable_id)
        .and_then(|id| creatures.iter().find(|(_, root)| root.stable_id == id))
        .map(|(pose, _)| pose.translation);
    if assets.follow_focus != target {
        assets.follow_focus = target;
    }
    let eye = camera.translation.xz();
    let jumped = assets.v2 && eye.distance_squared(assets.last_eye) > VIEW_JUMP_SQUARED;
    if !jumped && time.elapsed_secs_f64() < assets.next_update {
        return;
    }
    assets.last_eye = eye;
    assets.next_update = time.elapsed_secs_f64() + 0.2;
    let focus = assets.detail_focus(camera, projection);
    let height = view_height(projection);
    for (mut light, mut cascades, sun) in &mut suns {
        let shadows_enabled = sun.enabled && height < 240.0;
        // The island atmosphere applies the weather and zoom gates together
        // every frame. Legacy maps have no atmosphere system.
        if !assets.v2 && light.shadows_enabled != shadows_enabled {
            light.shadows_enabled = shadows_enabled;
        }
        if shadows_enabled {
            let distance = camera.translation.distance(focus);
            let (near_padding, far_padding) = if assets.v2 {
                (58.0, 58.0)
            } else {
                (90.0, 130.0)
            };
            let near = (distance - height * 0.5 - near_padding).max(0.1);
            let far = distance + height * 0.5 + far_padding;
            let field = sun.cascades == 3 && assets.uses_field_shadows(projection);
            let desired = shadow_configs.desired(ShadowCascadeInputs {
                count: sun.cascades,
                near: if field { 0.1 } else { near },
                far: if field { far.max(104.) } else { far },
                field,
            });
            if !cascade_configs_equal(&cascades, desired) {
                let actual = &mut *cascades;
                actual.bounds.clone_from(&desired.bounds);
                actual.minimum_distance = desired.minimum_distance;
                actual.overlap_proportion = desired.overlap_proportion;
            }
        }
    }
    for (mut mesh, material, mut lod, entity, no_shadow) in &mut chunks {
        let distance = Vec2::new(lod.center.x - focus.x, lod.center.z - focus.z).length();
        if assets.v2 {
            let offset = (lod.center.xz() - focus.xz()).abs();
            let half_chunk = 16. * assets.surface.spacing;
            let outside = (offset - Vec2::splat(half_chunk)).max(Vec2::ZERO);
            let disable = outside.length_squared() > 55. * 55.;
            if disable != no_shadow {
                if disable {
                    commands.entity(entity).insert(NotShadowCaster);
                } else {
                    commands.entity(entity).remove::<NotShadowCaster>();
                }
            }
        }
        let occupied = creatures.iter().any(|(c, _)| {
            (c.translation.x - lod.center.x).abs() < assets.surface.spacing * 16.5
                && (c.translation.z - lod.center.z).abs() < assets.surface.spacing * 16.5
        });
        let target = if occupied || (height < 100.0 && distance < 150.0) {
            0
        } else if height < 500.0 && distance < 350.0 {
            1
        } else {
            2
        };
        if target != lod.current {
            mesh.0 = lod.meshes[target].clone();
            if let Some(mut material) = material {
                if material.0 != lod.materials[target] {
                    material.0 = lod.materials[target].clone();
                }
            }
            lod.current = target;
        }
    }
    let (draw_scale, foliage_ratio) = gfx.as_deref().map_or((1.0, 1.0), |g| {
        (g.draw_distance_scale, g.foliage_density_ratio)
    });
    for (mut mesh, mut visibility, mut prop) in &mut props {
        let is_foliage = !prop.tree && prop.distance <= 50.0;
        if is_foliage && foliage_ratio <= 0.0 {
            visibility.set_if_neq(Visibility::Hidden);
            continue;
        }
        let distance = Vec2::new(prop.position.x - focus.x, prop.position.z - focus.z).length();
        let effective_distance = if is_foliage {
            prop.distance * draw_scale * foliage_ratio.sqrt()
        } else {
            prop.distance * draw_scale
        };
        let (next_visibility, target) =
            prop_view_state(prop.tree, effective_distance, distance, height);
        visibility.set_if_neq(next_visibility);
        if target != prop.current {
            mesh.0 = prop.meshes[target].clone();
            prop.current = target;
        }
    }
}

#[cfg(test)]
#[path = "island_update_tests.rs"]
mod update_tests;
// A hatchling's eyes are well below the old two-metre field-camera floor.
// Keep the lens above land and water, and check the projected near plane
// separately so the lower corners cannot cut into an uphill bank.
fn field_camera_floor(
    pose: &Transform,
    lens: &PerspectiveProjection,
    height: impl Fn(Vec2) -> f32,
) -> f32 {
    let eye = pose.translation.xz();
    let mut floor = height(eye) + 0.42;
    let half_y = lens.near * (0.5 * lens.fov).tan();
    let half_x = half_y * lens.aspect_ratio;
    for x in [-half_x, half_x] {
        for y in [-half_y, half_y] {
            let offset = pose.rotation * Vec3::new(x, y, -lens.near);
            floor = floor.max(height(eye + offset.xz()) - offset.y + 0.06);
        }
    }
    floor
}

pub(super) fn constrain_camera(
    active: Option<Res<creature_grounding::SelectedTerrain>>,
    water: Option<Res<water_surface::BakedWater>>,
    mut cameras: Query<(&mut Transform, &mut Projection), With<Fvr03ProductionVoxelCamera>>,
) {
    let Some(active) = active else {
        return;
    };
    let field_terrain = is_v2(&active.0);
    for (mut camera, mut projection) in &mut cameras {
        if let (true, Projection::Perspective(lens)) = (field_terrain, &*projection) {
            let surface = active.0.surface();
            let sea = active.0.water_level().unwrap_or(0.);
            let floor = field_camera_floor(&camera, lens, |p| {
                let bed = surface.height(p.x, p.y).unwrap_or(sea);
                let river = water.as_ref().map_or(sea, |map| map.height(p));
                bed.max(sea).max(river)
            });
            if camera.translation.y < floor {
                camera.translation.y = floor;
            }
            continue;
        }
        let height = view_height(&projection);
        if matches!(
            &*projection,
            Projection::Orthographic(p) if p.near != 0.1 || p.far != 10000.0
        ) {
            if let Projection::Orthographic(p) = &mut *projection {
                p.near = 0.1;
                p.far = 10000.0;
            }
        }
        let surface = active.0.surface();
        // Keep the original clamp math on a copy, so equal results do not dirty
        // the ECS transform. Bit equality also preserves signed-zero and NaN outputs.
        let mut constrained = *camera;
        constrain_to_surface(&mut constrained, height, surface);
        if constrained.translation.to_array().map(f32::to_bits)
            != camera.translation.to_array().map(f32::to_bits)
        {
            camera.translation = constrained.translation;
        }
    }
}

fn constrain_to_surface(
    camera: &mut Transform,
    height: f32,
    surface: &alife_world::TerrainSurface,
) {
    let focus = focus_on_surface(camera, surface);
    let x = focus.x.clamp(
        surface.origin_x,
        surface.origin_x + (surface.width - 1) as f32 * surface.spacing,
    );
    let z = focus.z.clamp(
        surface.origin_z,
        surface.origin_z + (surface.depth - 1) as f32 * surface.spacing,
    );
    camera.translation.x += x - focus.x;
    camera.translation.z += z - focus.z;
    let forward = camera.rotation * Vec3::NEG_Z;
    let up = camera.rotation * Vec3::Y;
    let safe = surface.height(x, z).unwrap_or(0.0) + 245.0 + up.y.abs() * height * 0.5;
    if camera.translation.y < safe {
        let backoff = (safe - camera.translation.y) / (-forward.y).max(0.05);
        camera.translation -= forward * backoff;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_ground_spans_the_real_island_and_uses_its_elevation() {
        let terrain = alife_world::island_terrain();
        let surface = terrain.surface();
        let mesh = bootstrap_surface(surface);
        let bevy::mesh::VertexAttributeValues::Float32x3(points) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!("positions");
        };
        assert!(points.len() < surface.width * surface.depth / 8);
        assert!(mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_some());
        assert_eq!(points[0][0], surface.origin_x);
        assert_eq!(
            points.last().unwrap()[2],
            surface.origin_z + (surface.depth - 1) as f32 * surface.spacing
        );
        assert!(points
            .iter()
            .all(|&[x, y, z]| (surface.height(x, z).unwrap() - y).abs() < 1e-5));
        assert_eq!(mesh.indices().unwrap().len() % 3, 0);
    }

    #[test]
    fn corrected_island_binding_preserves_old_save_state_with_generic_art_fallback() {
        let current = alife_world::island_terrain();
        let current_state = current.state();
        let restored =
            alife_world::WorldTerrain::restore(Some(current.binding()), Some(&current_state))
                .unwrap()
                .unwrap();
        assert_eq!(restored.state(), current_state);
        assert!(has_baked_art(Some(&restored)));

        for original_main in [false, true] {
            let mut previous_state = current_state.clone();
            for (proxy, lo, hi) in [
                (1316, 0x42826693, 0x4286f3aa),
                (1348, 0x40a93bb5, 0x40ec0376),
                (1489, 0x42abb407, 0x42acf04c),
                (1631, 0x4309422f, 0x430a306d),
            ] {
                previous_state.data.obstacles[proxy][4] = f32::from_bits(lo);
                previous_state.data.obstacles[proxy][5] = f32::from_bits(hi);
            }
            if original_main {
                previous_state.data.obstacles[1310][4] = 155.707_53;
                previous_state.data.obstacles[1310][5] = 156.379_7;
            }
            let previous = alife_world::WorldTerrain::new(
                previous_state.data.clone(),
                previous_state.locomotion,
            )
            .unwrap();
            let restored =
                alife_world::WorldTerrain::restore(Some(previous.binding()), Some(&previous_state))
                    .unwrap()
                    .unwrap();
            assert_eq!(restored.state(), previous_state);
            assert_ne!(restored.binding(), current.binding());
            assert!(!has_baked_art(Some(&restored)));
        }
    }

    fn plant_grounding_surface() -> alife_world::TerrainSurface {
        alife_world::TerrainSurface::from_data(alife_world::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            heights: vec![0.0, 2.0, 4.0, 10.0],
            obstacles: vec![],
            water_level: None,
        })
        .unwrap()
    }

    #[test]
    fn plant_grounding_uses_both_near_mesh_triangles() {
        let surface = plant_grounding_surface();
        for kind in ["Grass", "Fern", "Flowers", "BerryBush", "CoastalShrub"] {
            for (x, z, height) in [(0.75, 0.25, 3.5), (0.25, 0.75, 4.5)] {
                let position = grounded_prop_position(kind, [x, 12.0, z], &surface);
                assert_eq!(position, Vec3::new(x, height, z));
                assert_eq!(Some(position.y), surface.height(x, z));
            }
        }
    }

    #[test]
    fn camera_zoom_keeps_the_ground_focus_and_clearance() {
        let terrain = alife_world::island_terrain();
        let surface = terrain.surface();
        for (x, z) in [(80.0, 250.0), (-200.0, -100.0), (160.0, -170.0)] {
            let focus = Vec3::new(x, surface.height(x, z).unwrap(), z);
            let mut camera = Transform::from_translation(focus + Vec3::new(35.0, 55.0, 45.0))
                .looking_at(focus, Vec3::Y);
            for height in [10.5, 30.0, 400.0, 1600.0, 400.0, 30.0, 10.5] {
                constrain_to_surface(&mut camera, height, surface);
                assert!(focus_on_surface(&camera, surface).distance(focus) < 0.03);
                assert!(camera.translation.y >= focus.y + 244.9);
                assert!(camera.translation.distance(focus) < 10000.0);
            }
        }
    }
}

#[cfg(test)]
#[path = "island_camera_tests.rs"]
mod camera_tests;
