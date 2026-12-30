//! Shared, textured PBR wind materials and instanced ground cover.
mod canopy;
mod meadow;
use super::*;
use alife_world::shaping::{self as grid, Relief};
use bevy::{
    camera::primitives::Aabb,
    math::UVec4,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::{AsBindGroup, ShaderType},
    shader::ShaderRef,
};
use std::sync::Arc;

pub(super) type FoliageMaterial = ExtendedMaterial<StandardMaterial, Wind>;
pub(super) const TREE_RANGE: f32 = 158.0;
const PATCH: f32 = 7.0;
const DRAW_RANGE: f32 = 34.0;
const CONTACT_RADIUS: i32 = 5;
const GRID_RADIUS: i32 = CONTACT_RADIUS + 1;

fn meadow_range(density: f32) -> f32 {
    DRAW_RANGE * density.sqrt() + 10.0 * (2.0 * density - 1.0).max(0.0)
}

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
struct WindUniform {
    bounds: Vec4,
    focus: Vec4,
    settings: Vec4,
    sunlight: Vec4,
    garden: Vec4,
    edits: Vec4,
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub(super) struct Wind {
    #[uniform(100)]
    tuning: WindUniform,
    #[texture(101)]
    #[sampler(102)]
    heights: Handle<Image>,
    #[texture(103)]
    #[sampler(104)]
    pigment: Handle<Image>,
    #[texture(105)]
    #[sampler(106)]
    garden_cover: Handle<Image>,
    #[texture(107)]
    edit_mask: Handle<Image>,
}

impl MaterialExtension for Wind {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_foliage.wesl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_foliage.wesl".into()
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<FoliageMaterial>::default());
    app.add_systems(PostUpdate, apply_wind.after(super::atmosphere::sync));
}

#[derive(Component, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum WindSurface {
    Leaves,
    Brush { sway: bool },
    AuthoredGroundCover,
    PairedCrown,
}

#[derive(Resource)]
pub(super) struct WindMaterials {
    cached: BTreeMap<(AssetId<StandardMaterial>, WindSurface), Handle<FoliageMaterial>>,
    grass: Handle<FoliageMaterial>,
    patches: [Handle<Mesh>; 3],
    pub(super) root_map: Handle<Image>,
    pub(super) cover: MeadowCover,
    pub(super) edit_mask: Handle<Image>,
    last_surface: Option<Arc<alife_world::TerrainSurface>>,
    canopy: Vec<Handle<FoliageMaterial>>,
    branch_textures: Vec<Handle<Image>>,
    shared: Wind,
    next_cull: f32,
    last_foliage_ratio: f32,
    last_reduced_motion: bool,
}

#[derive(Component)]
struct GrassPatch(IVec2);

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(super) struct MeadowCover {
    focus: Vec4,
    rows: [UVec4; 11],
    edits: Vec4,
}

impl MeadowCover {
    fn mark(&mut self, cell: IVec2, center: IVec2, turn: u32) {
        if (cell - center).abs().max_element() > CONTACT_RADIUS {
            return;
        }
        let side = self.rows.len() as i32;
        let x = cell.x.rem_euclid(side);
        let row = &mut self.rows[cell.y.rem_euclid(side) as usize];
        row.x |= 1 << x;
        row.y |= (turn & 3) << (2 * x);
    }
}

#[derive(Component)]
struct Forest;
pub(super) fn distant_canopy(world: &mut World) {
    let village = world.get_resource::<sanctuary_render::Dressing>().and_then(|d| d.village.clone());
    refresh_forest(world, village.as_deref());
}
pub(super) fn refresh_forest(world: &mut World, village: Option<&alife_world::Village>) {
    if !world.contains_resource::<WindMaterials>() {
        return;
    }
    let previous: Vec<_> = world.query_filtered::<Entity, With<Forest>>().iter(world).collect();
    for e in previous {
        world.despawn(e);
    }
    world.resource_mut::<WindMaterials>().canopy.clear();
    for (species, mesh) in canopy::batches(village) {
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let texture =
            world.resource::<AssetServer>().load(format!("landscape/island-v2/materials/{species}-paint.png"));
        let mut ext = world.resource::<WindMaterials>().shared.clone();
        ext.tuning.focus.w = TREE_RANGE;
        ext.tuning.settings = Vec4::new(-1., 0., 0.22, 0.);
        let mat = world.resource_mut::<Assets<FoliageMaterial>>().add(FoliageMaterial {
            base: StandardMaterial {
                base_color_texture: Some(texture.clone()),
                cull_mode: None,
                perceptual_roughness: 0.9,
                ..default()
            },
            extension: ext,
        });
        let mut cache = world.resource_mut::<WindMaterials>();
        cache.canopy.push(mat.clone());
        cache.branch_textures.push(texture);
        world.spawn((
            Forest,
            Name::new(format!("Distant island forest {species}")),
            Mesh3d(mesh),
            MeshMaterial3d(mat),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

fn patch_cell(slot: IVec2, center: IVec2) -> IVec2 {
    let (side, first) = (GRID_RADIUS * 2 + 1, center - IVec2::splat(GRID_RADIUS));
    first + IVec2::new((slot.x - first.x).rem_euclid(side), (slot.y - first.y).rem_euclid(side))
}

pub(super) fn start(world: &mut World, heights: Handle<Image>, bounds: Vec4) {
    let pigment = world.resource::<AssetServer>().load("landscape/island-v2/geology/pigment.png");
    let garden_cover = garden_ground::start(world);
    let shared = Wind {
        tuning: WindUniform { bounds, sunlight: Vec3::Y.extend(1.), ..default() },
        heights,
        pigment,
        edit_mask: garden_cover.clone(),
        garden_cover,
    };
    let mut gw = shared.clone();
    gw.tuning.settings = Vec4::new(2., 0.28, 0.18, 0.);
    let grass = world.resource_mut::<Assets<FoliageMaterial>>().add(FoliageMaterial {
        base: StandardMaterial { cull_mode: None, perceptual_roughness: 0.96, ..default() },
        extension: gw,
    });
    let patches = std::array::from_fn(|lvl| world.resource_mut::<Assets<Mesh>>().add(meadow::mesh(lvl)));
    for z in -GRID_RADIUS..=GRID_RADIUS {
        for x in -GRID_RADIUS..=GRID_RADIUS {
            world.spawn((
                GrassPatch(IVec2::new(x, z)),
                Mesh3d(patches[0].clone()),
                MeshMaterial3d(grass.clone()),
                Transform::default(),
                Aabb::from_min_max(Vec3::new(-4.5, -8., -4.5), Vec3::new(4.5, 8., 4.5)),
                Visibility::Hidden,
                NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
    let root_map = world.resource_mut::<Assets<Image>>().add(meadow::root_map());
    world.insert_resource(WindMaterials {
        cached: BTreeMap::new(),
        grass,
        patches,
        root_map,
        cover: MeadowCover::default(),
        edit_mask: shared.edit_mask.clone(),
        last_surface: None,
        canopy: Vec::new(),
        branch_textures: Vec::new(),
        shared,
        next_cull: 0.,
        last_foliage_ratio: 0.75,
        last_reduced_motion: false,
    });
}

pub(super) fn scatter(seed: u32) -> f32 {
    let n = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let m = ((n >> ((n >> 28) + 4)) ^ n).wrapping_mul(277_803_737);
    ((m >> 22) ^ m) as f32 / u32::MAX as f32
}

fn brush_focus(
    camera: &Transform,
    projection: &Projection,
    follow: Option<Vec3>,
    creatures: impl Iterator<Item = (Vec3, f32)>,
) -> Vec4 {
    let Projection::Perspective(lens) = projection else { return Vec4::ZERO };
    let (fwd, slope) = (*camera.forward(), (lens.fov * 0.5).tan());
    let (mut best, mut focus) = (f32::INFINITY, Vec4::ZERO);
    for (feet, scale) in creatures {
        if follow.is_some_and(|t| t.distance_squared(feet) > 0.01) {
            continue;
        }
        let chest = feet + Vec3::Y * (0.73 * scale);
        let delta = chest - camera.translation;
        let depth = fwd.dot(delta);
        if depth <= 0. || depth > 7. * scale {
            continue;
        }
        let offset = (delta - fwd * depth).length();
        if offset > 0.42 * scale + 0.32 * slope * depth {
            continue;
        }
        let score = (offset + 0.08 * depth) / scale;
        if score < best {
            (best, focus) = (score, chest.extend(-scale));
        }
    }
    focus
}

#[allow(clippy::too_many_arguments)]
fn apply_wind(
    mut commands: Commands,
    mut cache: Option<ResMut<WindMaterials>>,
    mut materials: ResMut<Assets<FoliageMaterial>>,
    originals: Option<Res<Assets<StandardMaterial>>>,
    leaves: Query<(Entity, &MeshMaterial3d<StandardMaterial>, &WindSurface)>,
    parents: Query<&ChildOf>,
    scenes: Query<&Name, With<WorldAssetRoot>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    creatures: Query<(&Transform, &hearthling::HearthlingVisual), With<ProductionCreatureAssemblyRoot>>,
    island: Option<Res<IslandAssets>>,
) {
    let (Some(cache), Some(originals)) = (cache.as_mut(), originals) else { return };
    let subject = cameras.iter().next().map_or(Vec4::ZERO, |(pose, proj)| {
        brush_focus(
            pose,
            proj,
            island.as_deref().and_then(|a| a.follow_focus),
            creatures.iter().map(|(b, v)| (b.translation, v.portrait_scale())),
        )
    });
    for ((_, kind), handle) in &cache.cached {
        if matches!(kind, WindSurface::Brush { .. })
            && materials.get(handle).is_some_and(|m| m.extension.tuning.focus.distance_squared(subject) > 0.0001)
        {
            if let Some(mut m) = materials.get_mut(handle) {
                m.extension.tuning.focus = subject;
            }
        }
    }
    for (entity, handle, mode) in &leaves {
        let Some(base) = originals.get(&handle.0) else { continue };
        let grass = matches!(mode, WindSurface::AuthoredGroundCover);
        let kind = if !grass
            && !cache.canopy.is_empty()
            && parents
                .iter_ancestors(entity)
                .find_map(|p| scenes.get(p).ok())
                .is_some_and(|n| canopy::species(n.as_str()).is_some())
        {
            WindSurface::PairedCrown
        } else {
            *mode
        };
        let cache = &mut **cache;
        let converted = cache.cached.entry((handle.id(), kind)).or_insert_with(|| {
            let mut ext = cache.shared.clone();
            if kind == WindSurface::PairedCrown {
                ext.tuning.focus.w = TREE_RANGE;
            }
            ext.tuning.settings.x = f32::from(grass);
            ext.tuning.settings.z = if grass { 0.16 } else { 0.26 };
            if let WindSurface::Brush { sway } = kind {
                ext.tuning.focus = subject;
                if !sway {
                    ext.tuning.settings.z = 0.;
                }
            }
            materials.add(FoliageMaterial { base: base.clone(), extension: ext })
        });
        commands.entity(entity).remove::<MeshMaterial3d<StandardMaterial>>().insert(MeshMaterial3d(converted.clone()));
    }
}

// One texel per Shaper node, centred on the patch pool. Linear sampling
// reconstructs paving's four-corner coverage, including mixed finishes.
// Keep sculpting separate: roots on displaced ground still use baked heights.
const EDIT_SIDE: i32 = 160;
// Include the outermost patch and a full linear-filter footprint.
const _: () = assert!(PATCH * (GRID_RADIUS as f32 + 0.5) + grid::STEP * 2. < EDIT_SIDE as f32 * grid::STEP * 0.5);

fn edit_mask(relief: &Relief, center: IVec2) -> Option<(Image, Vec4)> {
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};

    if relief.finish.is_empty() && relief.heights.is_empty() {
        return None;
    }
    let origin = (center.as_vec2() * (PATCH / grid::STEP)).round().as_ivec2() - IVec2::splat(EDIT_SIDE / 2);
    let mut pixels = vec![0; (2 * EDIT_SIDE * EDIT_SIDE) as usize];
    let mut any = false;
    for (&id, channel) in relief.finish.keys().map(|k| (k, 0)).chain(relief.heights.keys().map(|k| (k, 1))) {
        let (x, z) = grid::coords(id);
        let p = IVec2::new(x, z) - origin;
        if p.min_element() >= 0 && p.max_element() < EDIT_SIDE {
            pixels[(2 * (p.y * EDIT_SIDE + p.x) + channel) as usize] = 255;
            any = true;
        }
    }
    if !any {
        return None;
    }
    let image = Image::new(
        Extent3d { width: EDIT_SIDE as u32, height: EDIT_SIDE as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rg8Unorm,
        RenderAssetUsages::default(),
    );
    let corner = (origin.as_vec2() - Vec2::splat(0.5)) * grid::STEP;
    Some((image, corner.extend((EDIT_SIDE as f32 * grid::STEP).recip()).extend(0.)))
}

pub(super) fn sync(
    world: &mut World,
    focus: Vec3,
    surface: &Arc<alife_world::TerrainSurface>,
    weather: alife_world::IslandWeather,
    day: f32,
    sun: Vec3,
) {
    if !world.contains_resource::<WindMaterials>() {
        return;
    }
    let now = world.resource::<Time>().elapsed_secs();
    let foliage_ratio = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map_or(0.75, |g| g.foliage_density_ratio)
        .clamp(0.0, 1.0);
    let reduced_motion = world
        .get_resource::<super::super::settings_runtime::PlayerSettingsState>()
        .is_some_and(|s| s.live_preview().accessibility.reduced_motion);
    world.resource_scope(|world, mut cache: Mut<WindMaterials>| {
        if !cache.branch_textures.is_empty() {
            let mut images = world.resource_mut::<Assets<Image>>();
            if let Some(i) = cache.branch_textures.iter().position(|h| images.contains(h)) {
                let h = cache.branch_textures.swap_remove(i);
                if let Some(mut img) = images.get_mut(&h) {
                    materials::filter_terrain_texture_with_anisotropy(&mut img, 2);
                }
            }
        }
        let settings_changed =
            (foliage_ratio - cache.last_foliage_ratio).abs() > 0.01 || reduced_motion != cache.last_reduced_motion;
        let jumped = cache.shared.tuning.focus.xz().distance_squared(focus.xz()) > super::VIEW_JUMP_SQUARED;
        let relief_changed = cache.last_surface.as_ref().is_none_or(|old| {
            !std::ptr::eq(old.relief(), surface.relief())
                && (old.relief().finish != surface.relief().finish || old.relief().heights != surface.relief().heights)
        });
        if !relief_changed && !settings_changed && !jumped && now < cache.next_cull {
            return;
        }
        (cache.next_cull, cache.last_foliage_ratio, cache.last_reduced_motion) =
            (now + 0.18, foliage_ratio, reduced_motion);
        let draw_range = meadow_range(foliage_ratio);
        let center = (focus.xz() / PATCH).round().as_ivec2();
        let old_center = (cache.shared.tuning.focus.xz() / PATCH).round().as_ivec2();
        cache.last_surface = Some(surface.clone());
        if relief_changed || center != old_center {
            if let Some((image, mapping)) = edit_mask(surface.relief(), center) {
                cache.edit_mask = world.resource_mut::<Assets<Image>>().add(image);
                cache.cover.edits = mapping;
            } else {
                cache.edit_mask = cache.shared.edit_mask.clone();
                cache.cover.edits = Vec4::ZERO;
            }
        }
        // The instanced meadow grows from the authored height field. A steep
        // sculpt at the centre must not invalidate seven metres of neighbours.
        let original = (!surface.relief().heights.is_empty()).then(alife_world::island_v2_terrain);
        let ground_surface = original.as_ref().map_or(surface, |t| t.surface());
        let mut cover = MeadowCover {
            edits: cache.cover.edits,
            focus: Vec4::new(focus.x, focus.z, (draw_range - 5.).clamp(0., CONTACT_RADIUS as f32 * PATCH), PATCH),
            ..default()
        };
        for (slot, mut pose, mut vis, mut mesh) in
            world.query::<(&GrassPatch, &mut Transform, &mut Visibility, &mut Mesh3d)>().iter_mut(world)
        {
            let cell = patch_cell(slot.0, center);
            let at = cell.as_vec2() * PATCH;
            let d2 = at.distance_squared(focus.xz());
            let ground = (d2 < draw_range * draw_range)
                .then(|| ground_surface.sample(at.x, at.y))
                .filter(|_| surface.water_height_at(at.x, at.y).is_none())
                .flatten()
                .filter(|(y, s)| *y > 0.45 && Vec2::from_array(*s).length_squared() < 1.8);
            if let Some((y, _)) = ground {
                let lvl = meadow::level(d2);
                if mesh.0 != cache.patches[lvl] {
                    mesh.0 = cache.patches[lvl].clone();
                }
                let turn = (scatter((cell.x as u32).wrapping_mul(7351) ^ cell.y as u32) * 4.) as u32;
                cover.mark(cell, center, turn);
                pose.set_if_neq(
                    Transform::from_xyz(at.x, y, at.y)
                        .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 * turn as f32)),
                );
            }
            vis.set_if_neq(if ground.is_some() { Visibility::Inherited } else { Visibility::Hidden });
        }
        cache.cover = cover;
        let strength = if reduced_motion {
            0.0
        } else {
            match weather {
                alife_world::IslandWeather::Clear => 0.25,
                alife_world::IslandWeather::Breeze => 0.64,
                alife_world::IslandWeather::Rain => 0.93,
                alife_world::IslandWeather::Mist => 0.15,
            }
        };
        let garden = garden_ground::update(world);
        let gcover = world.resource::<garden_ground::Cover>().image.clone();
        let edits = cache.cover.edits;
        let t = &mut cache.shared.tuning;
        t.edits = edits;
        (t.garden, t.focus, t.sunlight) = (garden.extend(0.), focus.extend(0.), sun.normalize().extend(day));
        t.settings.y = if reduced_motion { 0.0 } else { t.settings.y + (strength - t.settings.y) * 0.31 };
        let tuning = *t;
        let mut mats = world.resource_mut::<Assets<FoliageMaterial>>();
        for handle in cache.cached.values().chain([&cache.grass]).chain(cache.canopy.iter()) {
            let Some(asset) = mats.get(handle) else { continue };
            let old = asset.extension.tuning;
            let mut new = tuning;
            new.focus.w = old.focus.w;
            if old.focus.w <= 0. && handle != &cache.grass {
                new.focus = old.focus;
            }
            (new.settings.x, new.settings.z, new.settings.w) = (old.settings.x, old.settings.z, draw_range);
            let upd_cover = handle == &cache.grass
                && (asset.extension.garden_cover != gcover || asset.extension.edit_mask != cache.edit_mask);
            if settings_changed
                || upd_cover
                || (handle == &cache.grass && (old.garden != new.garden || old.settings.w != draw_range))
                || ((handle == &cache.grass || old.focus.w > 0.)
                    && old.focus.xz().distance_squared(new.focus.xz()) > 0.35)
                || (old.settings.y - new.settings.y).abs() > 0.015
                || old.sunlight.distance_squared(new.sunlight) > 0.0008
            {
                if let Some(mut a) = mats.get_mut(handle) {
                    a.extension.tuning = new;
                    if upd_cover {
                        a.extension.garden_cover = gcover.clone();
                        a.extension.edit_mask = cache.edit_mask.clone();
                    }
                }
            }
        }
    });
}

#[test]
fn path_mask_tracks_off_center_paint_sculpt_restore_and_undo() {
    use grid::{Brush, Water};

    let terrain = alife_world::island_v2_terrain();
    let center = IVec2::new(13, 28);
    let root = grid::at(89., 195.);
    let patch_center = grid::at(91., 196.);
    let paint = |r: &mut Relief, tool| {
        let mut clay = 0.;
        r.sculpt(terrain.surface(), tool, grid::point(root), 0.4, 0.5, 0.5, 0., &mut clay, &mut Water::default());
    };
    let sample = |r: &Relief, point: u32, cell: IVec2| {
        let (image, mapping) = edit_mask(r, cell).unwrap();
        let uv = (Vec2::from_array(grid::point(point)) - mapping.xy()) * mapping.z;
        let pixel = uv * EDIT_SIDE as f32 - Vec2::splat(0.5);
        assert!(pixel.distance(pixel.round()) < 0.001);
        let p = pixel.round().as_ivec2();
        let i = 2 * (p.y * EDIT_SIDE + p.x) as usize;
        let data = image.data.unwrap();
        [data[i], data[i + 1]]
    };
    let untouched = Relief::default();
    let mut r = untouched.clone();
    paint(&mut r, Brush::Soil);
    assert_eq!(sample(&r, root, center), [255, 0]);
    assert_eq!(sample(&r, patch_center, center), [0, 0]);
    assert_eq!(sample(&r, root, center - IVec2::X), [255, 0]);
    assert!(edit_mask(&r, -center).is_none());
    let brick = r.clone();
    paint(&mut r, Brush::Restore);
    assert!(edit_mask(&r, center).is_none());
    paint(&mut r, Brush::Raise);
    assert_eq!(sample(&r, root, center), [0, 255]);
    paint(&mut r, Brush::Stone);
    assert_eq!(sample(&r, root, center), [255, 255]);
    paint(&mut r, Brush::Restore);
    assert!(edit_mask(&r, center).is_none());
    // Undo swaps in an earlier relief snapshot, even while the camera is still.
    assert_eq!(sample(&brick, root, center), [255, 0]);
    assert!(edit_mask(&untouched, center).is_none());
}

#[test]
fn brush_focus_contact_window_and_patch_pool_wrap_correctly() {
    let (lens, cam) = (Projection::Perspective(default()), Transform::from_xyz(0., 0.73, 2.));
    let (adult, baby) = ((Vec3::ZERO, 1.), (Vec3::new(0.18, 0., 0.25), 0.58));
    assert_eq!(brush_focus(&cam, &lens, None, [baby, adult].into_iter()), Vec4::new(0., 0.73, 0., -1.));
    assert_eq!(
        brush_focus(&cam, &lens, Some(baby.0), [baby, adult].into_iter()),
        (baby.0 + Vec3::Y * (0.73 * baby.1)).extend(-baby.1)
    );
    assert_eq!(
        brush_focus(
            &Transform::from_xyz(0., 0.64, -0.72).looking_at(Vec3::Y * 0.60, Vec3::Y),
            &lens,
            None,
            [(Vec3::ZERO, 0.58)].into_iter()
        )
        .w,
        -0.58
    );
    assert_eq!(
        brush_focus(&cam, &lens, None, [(Vec3::X * 2., 1.), (Vec3::Z * 3., 1.), (-Vec3::Z * 3., 0.58)].into_iter()),
        Vec4::ZERO
    );
    assert_eq!(
        brush_focus(
            &cam,
            &Projection::Orthographic(OrthographicProjection::default_3d()),
            Some(Vec3::ZERO),
            [adult].into_iter()
        ),
        Vec4::ZERO
    );
    assert_eq!(brush_focus(&cam, &lens, Some(Vec3::X), [adult].into_iter()), Vec4::ZERO);

    assert!(meadow_range(1.) <= (GRID_RADIUS as f32 + 0.5) * PATCH);
    let mut cover = MeadowCover::default();
    let center = IVec2::new(-18, 32);
    for z in -GRID_RADIUS..=GRID_RADIUS {
        for x in -GRID_RADIUS..=GRID_RADIUS {
            let off = IVec2::new(x, z);
            cover.mark(center + off, center, if off.abs().max_element() > CONTACT_RADIUS { 3 } else { 1 });
        }
    }
    assert!(cover.rows.iter().all(|r| r.x == 0x7ff && r.y == 0x155555));
    for c in [IVec2::ZERO, IVec2::new(-33, 27), IVec2::new(29, -48)] {
        let mut cells = std::collections::HashSet::new();
        for z in -GRID_RADIUS..=GRID_RADIUS {
            for x in -GRID_RADIUS..=GRID_RADIUS {
                let cell = patch_cell(IVec2::new(x, z), c);
                assert!((cell - c).abs().max_element() <= GRID_RADIUS && cells.insert(cell));
            }
        }
    }
}
