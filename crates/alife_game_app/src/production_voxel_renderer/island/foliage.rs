//! Shared, textured PBR wind materials and instanced ground cover.
mod canopy;
mod meadow;
use super::*;
use bevy::{
    camera::primitives::Aabb,
    math::UVec4,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::{AsBindGroup, ShaderType},
    shader::ShaderRef,
};

pub(super) type FoliageMaterial = ExtendedMaterial<StandardMaterial, Wind>;
const PATCH: f32 = 7.0;
const DRAW_RANGE: f32 = 34.0;
const CONTACT_RADIUS: i32 = 5;
const GRID_RADIUS: i32 = CONTACT_RADIUS + 1;

fn meadow_range(density: f32) -> f32 {
    // Spend the upper two settings on the shared coarse patch only.
    DRAW_RANGE * density.sqrt() + 10.0 * (2.0 * density - 1.0).max(0.0)
}

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
struct WindUniform {
    bounds: Vec4,
    // Positive W is tree handoff distance. Negative W marks a portrait
    // in the brush, with XYZ at the chest and -W the subject's scale.
    focus: Vec4,
    // Mode (foliage, authored grass, instanced grass), wind strength, translucency.
    settings: Vec4,
    sunlight: Vec4,
    garden: Vec4,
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
}

impl MaterialExtension for Wind {
    fn vertex_shader() -> ShaderRef {
        "shaders/island_foliage.wgsl".into()
    }
    fn fragment_shader() -> ShaderRef {
        "shaders/island_foliage.wgsl".into()
    }
}

pub(super) fn install(app: &mut App) {
    app.add_plugins(MaterialPlugin::<FoliageMaterial>::default());
    app.add_systems(
        bevy::prelude::PostUpdate,
        apply_wind.after(super::atmosphere::sync),
    );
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
    canopy: Vec<Handle<FoliageMaterial>>,
    branch_textures: Vec<Handle<Image>>,
    shared: Wind,
    next_cull: f32,
    last_foliage_ratio: f32,
    last_reduced_motion: bool,
}

#[derive(Component)]
struct GrassPatch(IVec2);

// Share the actual culled patch turns with the terrain. Each row has an
// occupancy mask and two bits per cell for the quarter turn. Terrain samples
// an 11x11 window. Never wrap a distant patch onto a nearer contact slot.
#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
pub(super) struct MeadowCover {
    focus: Vec4,
    rows: [UVec4; 11],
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

pub(super) const TREE_RANGE: f32 = 158.0;

// Batch all trees of a species together. The shader clips the entire tree
// using the same root and focus as sanctuary_render::update_dressing.
pub(super) fn distant_canopy(world: &mut World) {
    for (species, mesh) in canopy::batches() {
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let texture = world
            .resource::<AssetServer>()
            .load(format!("landscape/island-v2/materials/{species}-paint.png"));
        let mut extension = world.resource::<WindMaterials>().shared.clone();
        extension.tuning.focus.w = TREE_RANGE;
        extension.tuning.settings = Vec4::new(-1., 0., 0.22, 0.);
        let material = world
            .resource_mut::<Assets<FoliageMaterial>>()
            .add(FoliageMaterial {
                base: StandardMaterial {
                    base_color_texture: Some(texture.clone()),
                    cull_mode: None,
                    perceptual_roughness: 0.9,
                    ..default()
                },
                extension,
            });
        let mut cache = world.resource_mut::<WindMaterials>();
        cache.canopy.push(material.clone());
        cache.branch_textures.push(texture);
        world.spawn((
            Name::new(format!("Distant island forest {species}")),
            Mesh3d(mesh),
            MeshMaterial3d(material),
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

// Each slot wraps on a world-aligned lattice. Walking across a cell boundary
// only moves the trailing edge of the pool, beyond the shader fade.
fn patch_cell(slot: IVec2, center: IVec2) -> IVec2 {
    let side = GRID_RADIUS * 2 + 1;
    let first = center - IVec2::splat(GRID_RADIUS);
    first
        + IVec2::new(
            (slot.x - first.x).rem_euclid(side),
            (slot.y - first.y).rem_euclid(side),
        )
}

pub(super) fn start(world: &mut World, heights: Handle<Image>, bounds: Vec4) {
    let pigment = world
        .resource::<AssetServer>()
        .load("landscape/island-v2/geology/pigment.png");
    let garden_cover = garden_ground::start(world);
    let shared = Wind {
        tuning: WindUniform {
            bounds,
            sunlight: Vec3::Y.extend(1.),
            ..default()
        },
        heights,
        pigment,
        garden_cover,
    };
    let mut grass_wind = shared.clone();
    grass_wind.tuning.settings = Vec4::new(2., 0.28, 0.18, 0.);
    let grass = world
        .resource_mut::<Assets<FoliageMaterial>>()
        .add(FoliageMaterial {
            base: StandardMaterial {
                cull_mode: None,
                perceptual_roughness: 0.96,
                ..default()
            },
            extension: grass_wind,
        });
    let patches = std::array::from_fn(|level| {
        world
            .resource_mut::<Assets<Mesh>>()
            .add(meadow::mesh(level))
    });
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
    let root_map = world
        .resource_mut::<Assets<Image>>()
        .add(meadow::root_map());
    world.insert_resource(WindMaterials {
        cached: BTreeMap::new(),
        grass,
        patches,
        root_map,
        cover: MeadowCover::default(),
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

// Use the same framing point as field_portrait. A free camera can also
// frame a creature, but shouldn't clear plants for someone off to one side.
fn brush_focus(
    camera: &Transform,
    projection: &Projection,
    follow: Option<Vec3>,
    creatures: impl Iterator<Item = (Vec3, f32)>,
) -> Vec4 {
    let Projection::Perspective(lens) = projection else {
        return Vec4::ZERO;
    };
    let forward = *camera.forward();
    let slope = (lens.fov * 0.5).tan();
    let mut best = f32::INFINITY;
    let mut focus = Vec4::ZERO;
    for (feet, scale) in creatures {
        if follow.is_some_and(|target| target.distance_squared(feet) > 0.01) {
            continue;
        }
        let chest = feet + Vec3::Y * (0.73 * scale);
        let delta = chest - camera.translation;
        let depth = forward.dot(delta);
        if depth <= 0. || depth > 7. * scale {
            continue;
        }
        let offset = (delta - forward * depth).length();
        if offset > 0.42 * scale + 0.32 * slope * depth {
            continue;
        }
        let score = (offset + 0.08 * depth) / scale;
        if score < best {
            best = score;
            focus = chest.extend(-scale);
        }
    }
    focus
}

fn apply_wind(
    mut commands: Commands,
    mut cache: Option<ResMut<WindMaterials>>,
    mut materials: ResMut<Assets<FoliageMaterial>>,
    originals: Option<Res<Assets<StandardMaterial>>>,
    leaves: Query<(Entity, &MeshMaterial3d<StandardMaterial>, &WindSurface)>,
    parents: Query<&ChildOf>,
    scenes: Query<&Name, With<SceneRoot>>,
    cameras: Query<(&Transform, &Projection), With<Fvr03ProductionVoxelCamera>>,
    creatures: Query<
        (&Transform, &hearthling::HearthlingVisual),
        With<ProductionCreatureAssemblyRoot>,
    >,
    island: Option<Res<IslandAssets>>,
) {
    let (Some(cache), Some(originals)) = (cache.as_mut(), originals) else {
        return;
    };
    // Camera motion itself is handled in the shader. Only a moving or
    // changing subject needs a new uniform between wind updates.
    let subject = cameras
        .iter()
        .next()
        .map_or(Vec4::ZERO, |(pose, projection)| {
            brush_focus(
                pose,
                projection,
                island.as_deref().and_then(|assets| assets.follow_focus),
                creatures
                    .iter()
                    .map(|(body, visual)| (body.translation, visual.portrait_scale())),
            )
        });
    for ((_, kind), handle) in &cache.cached {
        if matches!(kind, WindSurface::Brush { .. })
            && materials.get(handle).is_some_and(|material| {
                material.extension.tuning.focus.distance_squared(subject) > 0.0001
            })
        {
            if let Some(material) = materials.get_mut(handle) {
                material.extension.tuning.focus = subject;
            }
        }
    }
    for (entity, handle, mode) in &leaves {
        let Some(base) = originals.get(&handle.0) else {
            continue;
        };
        let grass = matches!(mode, WindSurface::AuthoredGroundCover);
        // Only the streamed tree roots have a matching batched crown. Other
        // foliage (including the mother tree) must never fade out with them.
        let kind = if !grass
            && !cache.canopy.is_empty()
            && parents
                .iter_ancestors(entity)
                .find_map(|parent| scenes.get(parent).ok())
                .is_some_and(|name| canopy::species(name.as_str()).is_some())
        {
            WindSurface::PairedCrown
        } else {
            *mode
        };
        let cache = &mut **cache;
        let converted = cache.cached.entry((handle.id(), kind)).or_insert_with(|| {
            let mut extension = cache.shared.clone();
            if kind == WindSurface::PairedCrown {
                extension.tuning.focus.w = TREE_RANGE;
            }
            extension.tuning.settings.x = f32::from(grass);
            extension.tuning.settings.z = if grass { 0.16 } else { 0.26 };
            if let WindSurface::Brush { sway } = kind {
                extension.tuning.focus = subject;
                if !sway {
                    extension.tuning.settings.z = 0.;
                }
            }
            materials.add(FoliageMaterial {
                base: base.clone(),
                extension,
            })
        });
        commands
            .entity(entity)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert(MeshMaterial3d(converted.clone()));
    }
}

pub(super) fn sync(
    world: &mut World,
    focus: Vec3,
    surface: &alife_world::TerrainSurface,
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
        // Build the branch mip chains once, spread across load frames.
        if !cache.branch_textures.is_empty() {
            let mut images = world.resource_mut::<Assets<Image>>();
            if let Some(index) = cache
                .branch_textures
                .iter()
                .position(|h| images.contains(h))
            {
                let handle = cache.branch_textures.swap_remove(index);
                if let Some(image) = images.get_mut(&handle) {
                    materials::filter_terrain_texture_with_anisotropy(image, 2);
                }
            }
        }
        let settings_changed = (foliage_ratio - cache.last_foliage_ratio).abs() > 0.01
            || reduced_motion != cache.last_reduced_motion;
        let jumped =
            cache.shared.tuning.focus.xz().distance_squared(focus.xz()) > super::VIEW_JUMP_SQUARED;
        if !settings_changed && !jumped && now < cache.next_cull {
            return;
        }
        cache.next_cull = now + 0.18;
        cache.last_foliage_ratio = foliage_ratio;
        cache.last_reduced_motion = reduced_motion;
        let draw_range = meadow_range(foliage_ratio);
        let center = (focus.xz() / PATCH).round().as_ivec2();
        let contact_range = (draw_range - 5.).clamp(0., CONTACT_RADIUS as f32 * PATCH);
        let mut cover = MeadowCover {
            focus: Vec4::new(focus.x, focus.z, contact_range, PATCH),
            ..default()
        };
        for (slot, mut pose, mut visibility, mut mesh) in world
            .query::<(&GrassPatch, &mut Transform, &mut Visibility, &mut Mesh3d)>()
            .iter_mut(world)
        {
            let cell = patch_cell(slot.0, center);
            let at = cell.as_vec2() * PATCH;
            let distance_squared = at.distance_squared(focus.xz());
            let ground = (distance_squared < draw_range * draw_range)
                .then(|| surface.sample(at.x, at.y))
                .flatten()
                .filter(|(y, slope)| *y > 0.45 && Vec2::from_array(*slope).length_squared() < 1.8);
            if let Some((y, _)) = ground {
                let level = meadow::level(distance_squared);
                if mesh.0 != cache.patches[level] {
                    mesh.0 = cache.patches[level].clone();
                }
                let turn =
                    (scatter((cell.x as u32).wrapping_mul(7351) ^ cell.y as u32) * 4.) as u32;
                cover.mark(cell, center, turn);
                pose.set_if_neq(Transform::from_xyz(at.x, y, at.y).with_rotation(
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 * turn as f32),
                ));
            }
            visibility.set_if_neq(if ground.is_some() {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            });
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
        let cover = world.resource::<garden_ground::Cover>().image.clone();
        let tuning = &mut cache.shared.tuning;
        tuning.garden = garden.extend(0.);
        tuning.focus = focus.extend(0.);
        if reduced_motion {
            tuning.settings.y = 0.0;
        } else {
            tuning.settings.y += (strength - tuning.settings.y) * 0.31;
        }
        tuning.sunlight = sun.normalize().extend(day);
        let tuning = *tuning;
        let mut materials = world.resource_mut::<Assets<FoliageMaterial>>();
        for handle in cache
            .cached
            .values()
            .chain([&cache.grass])
            .chain(cache.canopy.iter())
        {
            let Some(asset) = materials.get(handle) else {
                continue;
            };
            let old = asset.extension.tuning;
            let mut new = tuning;
            new.focus.w = old.focus.w;
            if old.focus.w <= 0. && handle != &cache.grass {
                new.focus = old.focus;
            }
            new.settings.x = old.settings.x;
            new.settings.z = old.settings.z;
            new.settings.w = draw_range;
            // Only the grass variant reads the contact texture.
            let update_cover = handle == &cache.grass && asset.extension.garden_cover != cover;
            if settings_changed
                || update_cover
                || (handle == &cache.grass
                    && (old.garden != new.garden || old.settings.w != draw_range))
                || ((handle == &cache.grass || old.focus.w > 0.)
                    && old.focus.xz().distance_squared(new.focus.xz()) > 0.35)
                || (old.settings.y - new.settings.y).abs() > 0.015
                || old.sunlight.distance_squared(new.sunlight) > 0.0008
            {
                if let Some(asset) = materials.get_mut(handle) {
                    asset.extension.tuning = new;
                    if update_cover {
                        asset.extension.garden_cover = cover.clone();
                    }
                }
            }
        }
    });
}

#[test]
fn brush_clearance_tracks_the_framed_creature_only() {
    let lens = Projection::Perspective(PerspectiveProjection::default());
    let camera = Transform::from_xyz(0., 0.73, 2.);
    let adult = (Vec3::ZERO, 1.);
    let baby = (Vec3::new(0.18, 0., 0.25), 0.58);
    let group = [baby, adult];
    let focus = brush_focus(&camera, &lens, None, group.into_iter());
    assert_eq!(focus, Vec4::new(0., 0.73, 0., -1.));
    let tracked = brush_focus(&camera, &lens, Some(baby.0), group.into_iter());
    assert_eq!(
        tracked,
        (baby.0 + Vec3::Y * (0.73 * baby.1)).extend(-baby.1)
    );
    let high = Transform::from_xyz(0., 0.64, -0.72).looking_at(Vec3::Y * 0.60, Vec3::Y);
    assert_eq!(
        brush_focus(&high, &lens, None, [(Vec3::ZERO, 0.58)].into_iter()).w,
        -0.58
    );
}

#[test]
fn brush_stays_solid_in_landscapes_and_away_from_the_subject() {
    let lens = Projection::Perspective(PerspectiveProjection::default());
    let camera = Transform::from_xyz(0., 0.73, 2.);
    let outside = [
        (Vec3::X * 2., 1.),
        (Vec3::Z * 3., 1.),
        (-Vec3::Z * 3., 0.58),
    ];
    assert_eq!(
        brush_focus(&camera, &lens, None, outside.into_iter()),
        Vec4::ZERO
    );
    let ortho = Projection::Orthographic(OrthographicProjection::default_3d());
    let subject = [(Vec3::ZERO, 1.)];
    assert_eq!(
        brush_focus(&camera, &ortho, Some(Vec3::ZERO), subject.into_iter()),
        Vec4::ZERO
    );
    assert_eq!(
        brush_focus(&camera, &lens, Some(Vec3::X), subject.into_iter()),
        Vec4::ZERO
    );
}

#[test]
fn distant_meadow_preserves_the_near_contact_window() {
    assert!(meadow_range(1.) <= (GRID_RADIUS as f32 + 0.5) * PATCH);
    let center = IVec2::new(-18, 32);
    let mut cover = MeadowCover::default();
    for z in -GRID_RADIUS..=GRID_RADIUS {
        for x in -GRID_RADIUS..=GRID_RADIUS {
            let offset = IVec2::new(x, z);
            let outer = offset.abs().max_element() > CONTACT_RADIUS;
            cover.mark(center + offset, center, if outer { 3 } else { 1 });
        }
    }
    for row in cover.rows {
        assert_eq!(row.x, 0x7ff);
        assert_eq!(row.y, 0x155555);
    }
}

#[test]
fn patch_pool_is_contiguous_across_negative_coordinates_and_wraps() {
    for center in [IVec2::ZERO, IVec2::new(-33, 27), IVec2::new(29, -48)] {
        let mut cells = std::collections::HashSet::new();
        for z in -GRID_RADIUS..=GRID_RADIUS {
            for x in -GRID_RADIUS..=GRID_RADIUS {
                let cell = patch_cell(IVec2::new(x, z), center);
                assert!((cell - center).abs().max_element() <= GRID_RADIUS);
                assert!(cells.insert(cell));
            }
        }
    }
}
