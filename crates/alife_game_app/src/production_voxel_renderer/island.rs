//! Island chunk and prop rendering for the playable world.
pub(super) mod atmosphere;
#[cfg(feature = "production-voxel-frontend")]
pub(super) mod earthworks;
mod falls;
mod foliage;
mod garden_ground;
mod illumination;
#[cfg(feature = "gpu-runtime")]
pub(super) use garden_ground::RaisedBed;
pub(super) mod materials;
mod nursery;
mod opening;
pub(super) use opening::Opening;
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

const VIEW_JUMP_SQUARED: f32 = 12. * 12.;
const SOLID_PROP_DRAW_DISTANCE: f32 = 210.0;
pub(super) const FIELD_FOV: f32 = 1.10;

fn placements() -> &'static [Prop] {
    static PLACEMENTS: std::sync::OnceLock<Vec<Prop>> = std::sync::OnceLock::new();
    PLACEMENTS.get_or_init(|| {
        serde_json::from_str(include_str!("../../assets/landscape/island/props.json"))
            .expect("validated island prop placements")
    })
}

pub(super) fn has_baked_art(t: Option<&alife_world::WorldTerrain>) -> bool {
    t.is_some_and(|t| t.binding() == alife_world::island_terrain().binding() || is_v2(t))
}
pub(super) fn is_v2(t: &alife_world::WorldTerrain) -> bool {
    t.binding() == alife_world::island_v2_terrain().binding()
}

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
    fn detail_focus(&self, cam: &Transform, proj: &Projection) -> Vec3 {
        self.follow_focus.unwrap_or_else(|| {
            if self.v2 {
                island_detail_focus(cam, proj, &self.surface)
            } else {
                focus_on_surface(cam, &self.surface)
            }
        })
    }
    pub(super) fn uses_field_shadows(&self, proj: &Projection) -> bool {
        self.v2 && matches!(proj, Projection::Perspective(_))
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
        (self.enabled, self.cascades) = (enabled, cascades.max(1));
    }
}

#[derive(Clone, Copy, PartialEq)]
struct ShadowCascadeInputs {
    count: usize,
    near: f32,
    far: f32,
    field: bool,
}
#[derive(Default)]
pub(super) struct ShadowConfigCache {
    current: Option<(ShadowCascadeInputs, bevy::light::CascadeShadowConfig)>,
}

impl ShadowConfigCache {
    fn desired(&mut self, i: ShadowCascadeInputs) -> &bevy::light::CascadeShadowConfig {
        if self.current.as_ref().is_none_or(|(old, _)| *old != i) {
            let cfg = if i.field && i.count == 3 {
                bevy::light::CascadeShadowConfig {
                    minimum_distance: i.near,
                    bounds: vec![14., 40., i.far],
                    overlap_proportion: 0.12,
                }
            } else {
                bevy::light::CascadeShadowConfigBuilder {
                    num_cascades: i.count,
                    minimum_distance: i.near,
                    maximum_distance: i.far,
                    first_cascade_far_bound: i.near + (i.far - i.near) * 0.55,
                    overlap_proportion: 0.18,
                }
                .build()
            };
            self.current = Some((i, cfg));
        }
        &self.current.as_ref().unwrap().1
    }
}

#[derive(serde::Deserialize)]
struct Prop {
    kind: String,
    position: [f32; 3],
    scale: f32,
    yaw: f32,
}

fn grounded_prop_position(kind: &str, authored: [f32; 3], surface: &alife_world::TerrainSurface) -> Vec3 {
    let mut p = Vec3::from_array(authored);
    if matches!(kind, "Grass" | "Fern" | "Flowers" | "BerryBush" | "CoastalShrub") {
        if let Some(h) = surface.height(p.x, p.z) {
            p.y = h;
        }
    }
    p
}

fn prop_view_state(tree: bool, draw_distance: f32, distance: f32, height: f32) -> (Visibility, usize) {
    let range = if tree { draw_distance.max(height * 0.9) } else { draw_distance };
    let vis = if distance < range && (tree || height < 240.0) { Visibility::Inherited } else { Visibility::Hidden };
    (
        vis,
        if height > 350.0 || distance > 240.0 {
            2
        } else if height > 80.0 || distance > 100.0 {
            1
        } else {
            0
        },
    )
}

pub(super) fn stop(world: &mut World) {
    if let Some(island) = world.remove_resource::<IslandAssets>() {
        if island.wet {
            let mut mats = world.resource_mut::<Assets<StandardMaterial>>();
            for (h, dry) in island.terrain_roughness {
                if let Some(mut m) = mats.get_mut(&h) {
                    m.perceptual_roughness = dry;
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
    let Some(sel) = world.get_resource::<creature_grounding::SelectedTerrain>() else { return };
    if !has_baked_art(Some(&sel.0)) {
        return;
    }
    let (v2, sanctuary, surface) = (is_v2(&sel.0), is_v2(&sel.0).then(|| sel.0.clone()), sel.0.surface().clone());
    stop(world);
    world.insert_resource(IslandActive);
    let suns: Vec<_> = world.query_filtered::<(Entity, &DirectionalLight, Option<&bevy::light::CascadeShadowConfig>), With<Fvr04ProductionRuntimeSceneRoot>>()
        .iter(world).map(|(e, l, c)| (e, TerrainSun { enabled: l.shadow_maps_enabled, cascades: c.map_or(1, |c| c.bounds.len()) })).collect();
    for (e, sun) in suns {
        world.entity_mut(e).insert(sun);
    }
    let Some(server) = world.get_resource::<AssetServer>() else { return };
    let mut props = BTreeMap::new();
    if !v2 {
        for p in placements() {
            props.entry(p.kind.clone()).or_insert_with(|| server.load(format!("landscape/island/{}.glb", p.kind)));
        }
    }
    let terrain =
        server.load(if v2 { "landscape/island-v2/terrain-chunks.glb" } else { "landscape/island/terrain-chunks.glb" });
    let details: Vec<(String, Handle<WorldAsset>)> = if v2 {
        ["inland-water", "surface-detail"]
            .into_iter()
            .map(|n| {
                (
                    n.to_owned(),
                    server
                        .load(bevy::gltf::GltfAssetLabel::Scene(0).from_asset(format!("landscape/island-v2/{n}.glb"))),
                )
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
    let bmesh = world.resource_mut::<Assets<Mesh>>().add(bootstrap_surface(&surface));
    let bmat = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial { perceptual_roughness: 1.0, ..default() });
    let bootstrap_ground = world
        .spawn((
            Name::new("Island while detailed terrain streams"),
            Mesh3d(bmesh),
            MeshMaterial3d(bmat),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ))
        .id();
    world.insert_resource(IslandAssets {
        terrain,
        props,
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
        if let Some(t) = sanctuary.as_ref() {
            sanctuary_render::start(world, t);
        }
        atmosphere::spawn_particles(world, &surface);
        for (name, scene) in details {
            let is_water = name == "inland-water";
            let mut root = world.spawn((
                Name::new(name),
                WorldAssetRoot(scene),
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
    let [shore, ripple] = images.map(|i| world.resource_mut::<Assets<Image>>().add(i));
    (material.base_color_texture, material.normal_map_texture) = (Some(shore), Some(ripple));
    let (mesh, water) = (
        world.resource_mut::<Assets<Mesh>>().add(mesh),
        world.resource_mut::<Assets<StandardMaterial>>().add(material),
    );
    world.spawn((
        Name::new("Approved terrain water"),
        Mesh3d(mesh),
        MeshMaterial3d(water),
        Transform::from_translation(center),
        NotShadowCaster,
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

#[allow(clippy::too_many_arguments)]
fn register_water(
    ready: On<bevy::world_serialization::WorldInstanceReady>,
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
    for e in children.iter_descendants(ready.entity) {
        commands.entity(e).insert((NotShadowCaster, bevy::picking::Pickable::IGNORE));
        let (Ok((handle, art_mat)), Ok(pose)) = (geometry.get(e), transforms.compute_global_transform(e)) else {
            continue;
        };
        let wf = names.get(e).is_ok_and(|n| n.contains("Mist_Falls"))
            || parents.get(e).is_ok_and(|p| names.get(p.parent()).is_ok_and(|n| n.contains("Mist_Falls")));
        #[cfg(feature = "production-voxel-frontend")]
        if !wf {
            commands.entity(e).insert(earthworks::Overlay(handle.0.clone(), true));
        }
        let mat_h = materials.freshwater(wf);
        if wf {
            if let Some(mut m) = meshes.get_mut(&handle.0) {
                water_surface::smooth_chute_normals(&mut m);
            }
        }
        commands.entity(e).remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(mat_h.clone()));
        if let Some(m) = meshes.get(&handle.0) {
            water.mesh(m, &pose);
            if let Some(mut mat) = waters.get_mut(&mat_h) {
                mat.bind_surface_detail(
                    wf.then(|| water_surface::feathered_waterfall_edges(m)).flatten().map(|i| images.add(i)),
                    art_materials.get(art_mat).and_then(|a| a.normal_map_texture.clone()),
                );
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
    ready: On<bevy::world_serialization::WorldInstanceReady>,
    children: Query<&Children>,
    geometry: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    let (mut sm, mut smat) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for e in children.iter_descendants(ready.entity) {
        commands.entity(e).insert((NotShadowCaster, bevy::picking::Pickable::IGNORE));
        let Ok((h, mat)) = geometry.get(e) else { continue };
        #[cfg(feature = "production-voxel-frontend")]
        commands.entity(e).insert(earthworks::Overlay(h.0.clone(), false));
        commands.entity(e).insert(foliage::WindSurface::AuthoredGroundCover);
        if sm.insert(h.id()) {
            if let Some(mut m) = meshes.get_mut(&h.0) {
                let vertices = m.count_vertices();
                m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0., 1., 0.]; vertices]);
            }
        }
        if smat.insert(mat.id()) {
            if let Some(mut m) = materials.get_mut(&mat.0) {
                (m.cull_mode, m.double_sided, m.perceptual_roughness) = (None, false, 1.);
            }
        }
    }
}

fn bootstrap_surface(surface: &alife_world::TerrainSurface) -> Mesh {
    let samples = |n| (0..n - 1).step_by(4).chain(std::iter::once(n - 1)).collect::<Vec<usize>>();
    let (xs, zs) = (samples(surface.width), samples(surface.depth));
    let (mut pos, mut col, mut idx) = (
        Vec::with_capacity(xs.len() * zs.len()),
        Vec::with_capacity(xs.len() * zs.len()),
        Vec::with_capacity((xs.len() - 1) * (zs.len() - 1) * 6),
    );
    for (j, &z) in zs.iter().enumerate() {
        for (i, &x) in xs.iter().enumerate() {
            let (wx, wz) =
                (surface.origin_x + x as f32 * surface.spacing, surface.origin_z + z as f32 * surface.spacing);
            let h = surface.height(wx, wz).unwrap_or(0.0);
            pos.push([wx, h, wz]);
            let (g, grain) = (((h - 1.0) / 2.5).clamp(0., 1.), (wx * 0.23 + wz * 0.41).sin() * 0.014);
            col.push([0.46 - 0.23 * g + grain, 0.40 - 0.085 * g + grain, 0.26 - 0.12 * g + grain, 1.0]);
            if i + 1 < xs.len() && j + 1 < zs.len() {
                let a = pos.len() as u32 - 1;
                let b = a + xs.len() as u32;
                idx.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }
    let mut m = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_indices(Indices::U32(idx));
    m.compute_smooth_normals();
    m
}

pub(super) fn view_height(proj: &Projection) -> f32 {
    match proj {
        Projection::Orthographic(p) => match p.scaling_mode {
            ScalingMode::FixedVertical { viewport_height } => viewport_height * p.scale,
            _ => p.area.height(),
        },
        _ => 30.0,
    }
}

pub(super) fn field_view(target: Vec3) -> Transform {
    let focus = target + Vec3::Y * 0.70;
    Transform::from_translation(focus + Vec3::new(2.0, 4.65, 23.7)).looking_at(focus, Vec3::Y)
}

pub(super) fn focus_on_surface(cam: &Transform, surface: &alife_world::TerrainSurface) -> Vec3 {
    let (d, c) = (cam.rotation * Vec3::NEG_Z, cam.translation);
    surface
        .ray_hit(Vec3f::new(c.x, c.y, c.z), Vec3f::new(d.x, d.y, d.z), 10000.0)
        .map(|p| Vec3::new(p.x, p.y, p.z))
        .unwrap_or_else(|| c + d * (-c.y / d.y.min(-0.01)))
}

fn island_detail_focus(cam: &Transform, proj: &Projection, surface: &alife_world::TerrainSurface) -> Vec3 {
    let hit = focus_on_surface(cam, surface);
    if !matches!(proj, Projection::Perspective(_)) {
        return hit;
    }
    let eye = cam.translation;
    let floor = surface.height(eye.x, eye.z).unwrap_or(0.);
    let reach = (2. * (eye.y - floor)).max(18.);
    if (hit.xz() - eye.xz()).length_squared() <= reach * reach && cam.forward().y < 0. {
        return hit;
    }
    let at = eye.xz() + cam.forward().xz().normalize_or_zero() * reach;
    Vec3::new(at.x, surface.height(at.x, at.y).unwrap_or(floor), at.y)
}

pub(super) fn viewing_eye(cam: &Transform, proj: &Projection, surface: Option<&alife_world::TerrainSurface>) -> Vec3 {
    match (proj, surface) {
        (Projection::Orthographic(_), Some(s)) => focus_on_surface(cam, s) + cam.rotation * Vec3::Z * view_height(proj),
        _ => cam.translation,
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn update(
    mut commands: Commands,
    time: Res<Time>,
    assets: Option<ResMut<IslandAssets>>,
    gltfs: Option<Res<Assets<Gltf>>>,
    gltf_meshes: Option<Res<Assets<GltfMesh>>>,
    standard_materials: Option<Res<Assets<StandardMaterial>>>,
    mut pbr: GltfMaterials,
    mut images: Option<ResMut<Assets<Image>>>,
    mut chunks: Query<
        (&mut Mesh3d, Option<&mut MeshMaterial3d<StandardMaterial>>, &mut TerrainLod, Entity, Has<NotShadowCaster>),
        Without<PropRange>,
    >,
    mut props: Query<(&mut Mesh3d, &mut Visibility, &mut PropRange), Without<TerrainLod>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    creatures: Query<(&Transform, &ProductionCreatureAssemblyRoot)>,
    follow: Option<Res<Fvr04ProductionCreatureFollowResource>>,
    gfx: Option<Res<super::settings_runtime::GraphicsQualityRuntime>>,
    mut suns: Query<(&mut DirectionalLight, &mut bevy::light::CascadeShadowConfig, &TerrainSun)>,
    mut shadow_configs: Local<ShadowConfigCache>,
) {
    let (Some(mut assets), Some(gltfs), Some(gltf_meshes)) = (assets, gltfs, gltf_meshes) else { return };
    let Some((camera, projection)) = cameras.iter().next() else { return };
    if !assets.spawned {
        let Some(terrain) = gltfs.get(&assets.terrain) else { return };
        if assets.props.values().any(|h| gltfs.get(h).is_none()) {
            return;
        }
        let surface = &assets.surface;
        let (mut mat_handles, nx, nz) =
            (BTreeMap::new(), (surface.width - 1).div_ceil(32), (surface.depth - 1).div_ceil(32));
        for z in 0..nz {
            for x in 0..nx {
                let mf = |l| {
                    gltf_meshes
                        .get(&terrain.named_meshes[format!("Island_{x}_{z}_L{l}").as_str()])
                        .expect("approved chunk")
                };
                let levels = std::array::from_fn(|l| mf(l).primitives[0].mesh.clone());
                let materials = std::array::from_fn(|l| {
                    pbr.standard(mf(l).primitives[0].material.as_ref().expect("approved terrain material")).clone()
                });
                for h in &materials {
                    mat_handles.entry(h.id()).or_insert_with(|| h.clone());
                }
                let (cx, cz) = (
                    surface.origin_x + (x * 32 + 16).min(surface.width - 1) as f32 * surface.spacing,
                    surface.origin_z + (z * 32 + 16).min(surface.depth - 1) as f32 * surface.spacing,
                );
                commands.spawn((
                    Name::new(format!("Island chunk {x}/{z}")),
                    Mesh3d(levels[0].clone()),
                    MeshMaterial3d(materials[0].clone()),
                    Transform::default(),
                    TerrainLod {
                        meshes: levels,
                        materials,
                        center: Vec3::new(cx, surface.height(cx, cz).unwrap_or(0.0), cz),
                        current: 0,
                    },
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
        let mut shared_mat = None;
        for p in if assets.v2 { &[] } else { placements() } {
            let gltf = gltfs.get(&assets.props[&p.kind]).unwrap();
            let (pos, tree, small) = (
                grounded_prop_position(&p.kind, p.position, surface),
                matches!(p.kind.as_str(), "Broadleaf" | "Conifer" | "Sapling"),
                matches!(p.kind.as_str(), "Grass" | "Fern" | "Flowers"),
            );
            let distance = if small {
                45.0
            } else if tree {
                360.0
            } else {
                SOLID_PROP_DRAW_DISTANCE
            };
            let prim0 = &gltf_meshes.get(&gltf.named_meshes[format!("{}_L0", p.kind).as_str()]).unwrap().primitives[0];
            let levels = std::array::from_fn(|l| {
                gltf_meshes.get(&gltf.named_meshes[format!("{}_L{l}", p.kind).as_str()]).unwrap().primitives[0]
                    .mesh
                    .clone()
            });
            let mat = shared_mat.get_or_insert_with(|| pbr.standard(prim0.material.as_ref().unwrap()).clone()).clone();
            let mut e = commands.spawn((
                Name::new(format!("Island {}", p.kind)),
                Mesh3d(levels[0].clone()),
                MeshMaterial3d(mat),
                Transform::from_translation(pos)
                    .with_scale(Vec3::splat(p.scale))
                    .with_rotation(Quat::from_rotation_y(p.yaw)),
                PropRange { position: pos, distance, meshes: levels, current: 0, tree },
                Visibility::Hidden,
                Fvr04ProductionRuntimeSceneRoot,
            ));
            if small {
                e.insert(NotShadowCaster);
            }
        }
        info!("Island loaded: {nx}x{nz} terrain chunks, shared prop meshes, 3 LODs");
        if let Some(mats) = standard_materials.as_deref() {
            if assets.v2 {
                let mut tex = BTreeMap::new();
                for m in mat_handles.values().filter_map(|h| mats.get(h)) {
                    for img in [
                        &m.base_color_texture,
                        &m.normal_map_texture,
                        &m.metallic_roughness_texture,
                        &m.occlusion_texture,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        tex.entry(img.id()).or_insert_with(|| img.clone());
                    }
                }
                assets.terrain_textures.extend(tex.into_values());
            }
            assets.terrain_roughness = mat_handles
                .into_values()
                .filter_map(|h| Some((h.clone(), mats.get(&h)?.perceptual_roughness)))
                .collect();
        }
        if let Some(g) = assets.bootstrap_ground.take() {
            commands.entity(g).despawn();
        }
        assets.spawned = true;
    }
    if let Some(images) = images.as_deref_mut() {
        let aniso = gfx.as_deref().map_or(8, |g| g.anisotropy_clamp);
        if let Some(i) = assets.terrain_textures.iter().position(|h| images.contains(h)) {
            let h = assets.terrain_textures.swap_remove(i);
            if let Some(mut img) = images.get_mut(&h) {
                materials::filter_terrain_texture_with_anisotropy(&mut img, aniso);
            }
        }
    }
    let target = follow
        .as_deref()
        .filter(|s| s.enabled && matches!(projection, Projection::Perspective(_)))
        .and_then(|s| s.target_stable_id)
        .and_then(|id| creatures.iter().find(|(_, r)| r.stable_id == id))
        .map(|(p, _)| p.translation);
    if assets.follow_focus != target {
        assets.follow_focus = target;
    }
    let eye = camera.translation.xz();
    if !(assets.v2 && eye.distance_squared(assets.last_eye) > VIEW_JUMP_SQUARED)
        && time.elapsed_secs_f64() < assets.next_update
    {
        return;
    }
    (assets.last_eye, assets.next_update) = (eye, time.elapsed_secs_f64() + 0.2);
    let (focus, height) = (assets.detail_focus(camera, projection), view_height(projection));
    for (mut light, mut cascades, sun) in &mut suns {
        let on = sun.enabled && height < 240.0;
        if !assets.v2 && light.shadow_maps_enabled != on {
            light.shadow_maps_enabled = on;
        }
        if on {
            let dist = camera.translation.distance(focus);
            let (np, fp) = if assets.v2 { (58.0, 58.0) } else { (90.0, 130.0) };
            let (near, far, field) = (
                (dist - height * 0.5 - np).max(0.1),
                dist + height * 0.5 + fp,
                sun.cascades == 3 && assets.uses_field_shadows(projection),
            );
            let desired = shadow_configs.desired(ShadowCascadeInputs {
                count: sun.cascades,
                near: if field { 0.1 } else { near },
                far: if field { far.max(104.) } else { far },
                field,
            });
            if cascades.minimum_distance != desired.minimum_distance
                || cascades.overlap_proportion != desired.overlap_proportion
                || cascades.bounds != desired.bounds
            {
                cascades.bounds.clone_from(&desired.bounds);
                (cascades.minimum_distance, cascades.overlap_proportion) =
                    (desired.minimum_distance, desired.overlap_proportion);
            }
        }
    }
    let (half_chunk, occ_span) = (16. * assets.surface.spacing, assets.surface.spacing * 16.5);
    for (mut mesh, material, mut lod, entity, no_shadow) in &mut chunks {
        let dist = (lod.center.xz() - focus.xz()).length();
        if assets.v2 {
            let disable =
                ((lod.center.xz() - focus.xz()).abs() - Vec2::splat(half_chunk)).max(Vec2::ZERO).length_squared()
                    > 3025.;
            if disable != no_shadow {
                if disable {
                    commands.entity(entity).insert(NotShadowCaster);
                } else {
                    commands.entity(entity).remove::<NotShadowCaster>();
                }
            }
        }
        let occ = creatures.iter().any(|(c, _)| {
            (c.translation.x - lod.center.x).abs() < occ_span && (c.translation.z - lod.center.z).abs() < occ_span
        });
        let target = if occ || (height < 100.0 && dist < 150.0) {
            0
        } else if height < 500.0 && dist < 350.0 {
            1
        } else {
            2
        };
        if target != lod.current {
            mesh.0 = lod.meshes[target].clone();
            if let Some(mut m) = material {
                if m.0 != lod.materials[target] {
                    m.0 = lod.materials[target].clone();
                }
            }
            lod.current = target;
        }
    }
    let (draw_scale, foliage_ratio) =
        gfx.as_deref().map_or((1.0, 1.0), |g| (g.draw_distance_scale, g.foliage_density_ratio));
    for (mut mesh, mut vis, mut prop) in &mut props {
        let is_foliage = !prop.tree && prop.distance <= 50.0;
        if is_foliage && foliage_ratio <= 0.0 {
            vis.set_if_neq(Visibility::Hidden);
            continue;
        }
        let eff = prop.distance * draw_scale * if is_foliage { foliage_ratio.sqrt() } else { 1.0 };
        let (next_vis, target) = prop_view_state(prop.tree, eff, (prop.position.xz() - focus.xz()).length(), height);
        vis.set_if_neq(next_vis);
        if target != prop.current {
            mesh.0 = prop.meshes[target].clone();
            prop.current = target;
        }
    }
}

fn field_camera_floor(pose: &Transform, lens: &PerspectiveProjection, height: impl Fn(Vec2) -> f32) -> f32 {
    let (eye, hy) = (pose.translation.xz(), lens.near * (0.5 * lens.fov).tan());
    let (mut floor, hx) = (height(eye) + 0.42, hy * lens.aspect_ratio);
    for x in [-hx, hx] {
        for y in [-hy, hy] {
            let off = pose.rotation * Vec3::new(x, y, -lens.near);
            floor = floor.max(height(eye + off.xz()) - off.y + 0.06);
        }
    }
    floor
}

pub(super) fn constrain_camera(
    active: Option<Res<creature_grounding::SelectedTerrain>>,
    water: Option<Res<water_surface::BakedWater>>,
    mut cameras: Query<(&mut Transform, &mut Projection), With<Fvr03ProductionVoxelCamera>>,
) {
    let Some(active) = active else { return };
    let (field_terrain, surface, sea) = (is_v2(&active.0), active.0.surface(), active.0.water_level().unwrap_or(0.));
    for (mut camera, mut projection) in &mut cameras {
        if let (true, Projection::Perspective(lens)) = (field_terrain, &*projection) {
            let floor = field_camera_floor(&camera, lens, |p| {
                surface.height(p.x, p.y).unwrap_or(sea).max(sea).max(water.as_ref().map_or(sea, |m| m.height(p)))
            });
            if camera.translation.y < floor {
                camera.translation.y = floor;
            }
            continue;
        }
        let height = view_height(&projection);
        if matches!(&*projection, Projection::Orthographic(p) if p.near != 0.1 || p.far != 10000.0) {
            if let Projection::Orthographic(p) = &mut *projection {
                (p.near, p.far) = (0.1, 10000.0);
            }
        }
        let mut c = *camera;
        constrain_to_surface(&mut c, height, surface);
        if c.translation.to_array().map(f32::to_bits) != camera.translation.to_array().map(f32::to_bits) {
            camera.translation = c.translation;
        }
    }
}

fn constrain_to_surface(camera: &mut Transform, height: f32, surface: &alife_world::TerrainSurface) {
    let focus = focus_on_surface(camera, surface);
    let x = focus.x.clamp(surface.origin_x, surface.origin_x + (surface.width - 1) as f32 * surface.spacing);
    let z = focus.z.clamp(surface.origin_z, surface.origin_z + (surface.depth - 1) as f32 * surface.spacing);
    (camera.translation.x, camera.translation.z) =
        (camera.translation.x + x - focus.x, camera.translation.z + z - focus.z);
    let (fwd, up) = (camera.rotation * Vec3::NEG_Z, camera.rotation * Vec3::Y);
    let safe = surface.height(x, z).unwrap_or(0.0) + 245.0 + up.y.abs() * height * 0.5;
    if camera.translation.y < safe {
        camera.translation -= fwd * ((safe - camera.translation.y) / (-fwd.y).max(0.05));
    }
}

#[cfg(test)]
#[path = "island_camera_tests.rs"]
mod camera_tests;
#[cfg(test)]
#[path = "island_update_tests.rs"]
mod update_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_ground_plant_grounding_and_camera_zoom_clearance() {
        let terrain = alife_world::island_terrain();
        let surface = terrain.surface();
        let mesh = bootstrap_surface(surface);
        let bevy::mesh::VertexAttributeValues::Float32x3(pts) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap()
        else {
            panic!()
        };
        assert!(
            pts.len() < surface.width * surface.depth / 8
                && mesh.attribute(Mesh::ATTRIBUTE_NORMAL).is_some()
                && pts[0][0] == surface.origin_x
        );
        assert_eq!(pts.last().unwrap()[2], surface.origin_z + (surface.depth - 1) as f32 * surface.spacing);
        assert!(
            pts.iter().all(|&[x, y, z]| (surface.height(x, z).unwrap() - y).abs() < 1e-5)
                && mesh.indices().unwrap().len().is_multiple_of(3)
        );
        let patch = alife_world::TerrainSurface::from_data(alife_world::TerrainData {
            width: 2,
            depth: 2,
            origin_x: 0.0,
            origin_z: 0.0,
            spacing: 1.0,
            heights: vec![0.0, 2.0, 4.0, 10.0],
            obstacles: vec![],
            water_level: None,
        })
        .unwrap();
        for kind in ["Grass", "Fern", "Flowers", "BerryBush", "CoastalShrub"] {
            for (x, z, h) in [(0.75, 0.25, 3.5), (0.25, 0.75, 4.5)] {
                let p = grounded_prop_position(kind, [x, 12.0, z], &patch);
                assert_eq!((p, Some(p.y)), (Vec3::new(x, h, z), patch.height(x, z)));
            }
        }
        for (x, z) in [(80.0, 250.0), (-200.0, -100.0), (160.0, -170.0)] {
            let focus = Vec3::new(x, surface.height(x, z).unwrap(), z);
            let mut cam = Transform::from_translation(focus + Vec3::new(35.0, 55.0, 45.0)).looking_at(focus, Vec3::Y);
            for height in [10.5, 30.0, 400.0, 1600.0, 400.0, 30.0, 10.5] {
                constrain_to_surface(&mut cam, height, surface);
                assert!(
                    focus_on_surface(&cam, surface).distance(focus) < 0.03
                        && cam.translation.y >= focus.y + 244.9
                        && cam.translation.distance(focus) < 10000.0
                );
            }
        }
    }

    #[test]
    fn corrected_island_binding_preserves_old_save_state_with_generic_art_fallback() {
        let current = alife_world::island_terrain();
        let current_state = current.state();
        let restored =
            alife_world::WorldTerrain::restore(Some(current.binding()), Some(&current_state)).unwrap().unwrap();
        assert!(restored.state() == current_state && has_baked_art(Some(&restored)));
        for original_main in [false, true] {
            let mut prev = current_state.clone();
            for (proxy, lo, hi) in [
                (1316, 0x42826693, 0x4286f3aa),
                (1348, 0x40a93bb5, 0x40ec0376),
                (1489, 0x42abb407, 0x42acf04c),
                (1631, 0x4309422f, 0x430a306d),
            ] {
                (prev.data.obstacles[proxy][4], prev.data.obstacles[proxy][5]) =
                    (f32::from_bits(lo), f32::from_bits(hi));
            }
            if original_main {
                (prev.data.obstacles[1310][4], prev.data.obstacles[1310][5]) = (155.707_53, 156.379_7);
            }
            let old = alife_world::WorldTerrain::new(prev.data.clone(), prev.locomotion).unwrap();
            let restored = alife_world::WorldTerrain::restore(Some(old.binding()), Some(&prev)).unwrap().unwrap();
            assert!(
                restored.state() == prev && restored.binding() != current.binding() && !has_baked_art(Some(&restored))
            );
        }
    }
}
