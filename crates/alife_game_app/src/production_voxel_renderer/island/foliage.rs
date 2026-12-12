//! Shared, textured PBR wind materials and instanced ground cover.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::primitives::Aabb,
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    render::render_resource::{AsBindGroup, ShaderType},
    shader::ShaderRef,
};

pub(super) type FoliageMaterial = ExtendedMaterial<StandardMaterial, Wind>;
const PATCH: f32 = 7.0;
const DRAW_RANGE: f32 = 34.0;

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
struct WindUniform {
    bounds: Vec4,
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

#[derive(Component)]
pub(super) enum WindSurface {
    Leaves,
    AuthoredGroundCover,
}

#[derive(Resource)]
pub(super) struct WindMaterials {
    cached: BTreeMap<(AssetId<StandardMaterial>, bool), Handle<FoliageMaterial>>,
    grass: Handle<FoliageMaterial>,
    canopy: Option<Handle<FoliageMaterial>>,
    shared: Wind,
    next_cull: f32,
    last_foliage_ratio: f32,
    last_reduced_motion: bool,
}

#[derive(Component)]
struct GrassPatch(IVec2);

pub(super) const TREE_RANGE: f32 = 158.0;

// Beyond the authored scenes, keep the wooded ridgelines in one opaque draw.
// UV0 holds each tree's root in world space for the distance hand-off.
pub(super) fn distant_canopy(world: &mut World) {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut roots = Vec::new();
    let mut indices = Vec::new();
    for (i, row) in alife_world::island_dressing::island_dressing()
        .iter()
        .enumerate()
    {
        let (height, width, dye) = match row.kind.as_str() {
            "highland_pine" => (13.8, 3.6, [0.035, 0.11, 0.065]),
            "coastal_cypress" => (9.9, 3.5, [0.055, 0.14, 0.06]),
            "silver_birch" => (9.5, 3.2, [0.13, 0.25, 0.047]),
            "hearth_oak" => (10.1, 5.6, [0.071, 0.17, 0.035]),
            "autumn_maple" => (10.4, 4.0, [0.42, 0.12, 0.023]),
            "river_willow" => (9.0, 5.8, [0.085, 0.21, 0.06]),
            "golden_peach_tree" | "lantern_pear_tree" | "sun_fig_tree" => {
                (5.0, 3.1, [0.09, 0.20, 0.04])
            }
            _ => continue,
        };
        let root = Vec3::from_array(row.position);
        let pine = row.kind == "highland_pine";
        let seed = i as u32 * 43;
        let tint = Vec3::from_array(dye) * (0.72 + 0.5 * scatter(seed));
        // A tapered trunk and overlapping, independently tilted boughs.
        // Each closed lobe costs 12 vertices. UV0 is still the parent root,
        // even on lobes which project past the trunk at the hand-off.
        let mut lobe = |id: u32, center: Vec3, radii: Vec3, shade: Vec3, is_trunk: bool| {
            const SIDES: u32 = 5;
            let base = positions.len() as u32;
            let key = seed + id * 83;
            let mut push = |offset: Vec3, normal: Vec3, gain: f32| {
                positions.push((root + (center + radii * offset) * row.scale).to_array());
                normals.push(normal.to_array());
                colors.push(
                    (shade * gain)
                        .extend(if is_trunk { 0. } else { 1. })
                        .to_array(),
                );
                roots.push(root.xz().to_array());
            };
            let axis = Vec3::new(
                0.22 * scatter(key + 2) - 0.11,
                1.,
                0.29 * scatter(key + 5) - 0.145,
            );
            push(-axis, Vec3::NEG_Y, 0.44);
            for layer in 0..2 {
                let upper = layer == 1;
                let y = if is_trunk {
                    if upper {
                        0.89
                    } else {
                        -0.95
                    }
                } else if upper {
                    0.43
                } else {
                    -0.44
                };
                for k in 0..SIDES {
                    let angle = row.yaw
                        + id as f32 * 2.4
                        + (k as f32 + 0.34 * layer as f32) * std::f32::consts::TAU / SIDES as f32;
                    let radial = Vec3::new(angle.cos(), 0., angle.sin());
                    let r = scatter(key + 7 + layer * SIDES + k);
                    let radius = if is_trunk {
                        1. - 0.36 * y
                    } else if pine && upper {
                        0.47
                    } else {
                        0.78 + 0.31 * r
                    };
                    let at =
                        radial * radius + axis * (y + if is_trunk { 0. } else { (r - 0.5) * 0.32 });
                    let tilt = if is_trunk {
                        0.
                    } else if pine {
                        0.45
                    } else {
                        y
                    };
                    push(
                        at,
                        (radial + Vec3::Y * tilt).normalize(),
                        0.82 + 0.31 * y + 0.18 * r,
                    );
                }
            }
            push(axis, Vec3::Y, 1.34);
            for k in 0..SIDES {
                let a = base + 1 + k;
                let b = base + 1 + (k + 1) % SIDES;
                let c = a + SIDES;
                let d = b + SIDES;
                indices.extend([base, a, b, a, c, b, b, c, d, c, base + 1 + SIDES * 2, d]);
            }
        };
        let birch = row.kind == "silver_birch";
        let willow = row.kind == "river_willow";
        let bark = if birch {
            Vec3::new(0.32, 0.29, 0.22)
        } else {
            Vec3::new(0.064, 0.037, 0.017)
        };
        let trunk = width * if birch { 0.055 } else { 0.068 };
        lobe(
            0,
            Vec3::Y * height * 0.28,
            Vec3::new(trunk, height * 0.36, trunk),
            bark,
            true,
        );
        if pine {
            for j in 0..5 {
                let t = j as f32 * 0.25;
                let radius = width * (1. - 0.63 * t);
                let center = Vec3::Y * height * (0.37 + 0.48 * t);
                lobe(
                    j + 1,
                    center,
                    Vec3::new(radius, height * (0.21 - 0.05 * t), radius),
                    tint * (0.67 + 0.52 * t),
                    false,
                );
            }
        } else {
            let sway =
                Vec3::new(scatter(seed + 2) - 0.5, 0., scatter(seed + 3) - 0.5) * width * 0.39;
            let apex = height * (0.76 + 0.05 * scatter(seed + 7));
            lobe(
                1,
                sway + Vec3::Y * apex,
                Vec3::new(width * 0.57, height * 0.26, width * 0.61),
                tint * 1.09,
                false,
            );
            for j in 0..5 {
                let angle = row.yaw + j as f32 * 2.4;
                let r = scatter(seed + 12 + j);
                let side = Vec3::new(angle.cos(), 0., angle.sin());
                let center = side * width * (0.37 + r * 0.22)
                    + Vec3::Y * height * (0.49 + 0.20 * scatter(seed + 22 + j))
                    + sway * 0.44;
                let reach = width * (0.51 + 0.11 * scatter(seed + 34 + j));
                let depth = height * (if willow { 0.34 } else { 0.22 } + 0.05 * r);
                lobe(
                    j + 2,
                    center,
                    Vec3::new(reach, depth, reach * 0.92),
                    tint * (0.74 + r * 0.27),
                    false,
                );
            }
        }
    }
    if positions.is_empty() {
        return;
    }
    let mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, roots)
    .with_inserted_indices(Indices::U32(indices));
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let mut extension = world.resource::<WindMaterials>().shared.clone();
    extension.tuning.settings = Vec4::new(-1., 0., TREE_RANGE, 0.);
    let material = world
        .resource_mut::<Assets<FoliageMaterial>>()
        .add(FoliageMaterial {
            base: StandardMaterial {
                perceptual_roughness: 0.95,
                ..default()
            },
            extension,
        });
    world.resource_mut::<WindMaterials>().canopy = Some(material.clone());
    world.spawn((
        Name::new("Distant island forest"),
        Mesh3d(mesh),
        MeshMaterial3d(material),
        NotShadowCaster,
        bevy::picking::Pickable::IGNORE,
        Fvr04ProductionRuntimeSceneRoot,
    ));
}

// Each slot wraps on a world-aligned lattice. Walking across a cell boundary
// only moves the trailing edge of the pool, beyond the shader fade.
const GRID_RADIUS: i32 = 5;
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
    let mesh = world.resource_mut::<Assets<Mesh>>().add(grass_patch());
    for z in -GRID_RADIUS..=GRID_RADIUS {
        for x in -GRID_RADIUS..=GRID_RADIUS {
            world.spawn((
                GrassPatch(IVec2::new(x, z)),
                Mesh3d(mesh.clone()),
                MeshMaterial3d(grass.clone()),
                Transform::default(),
                Aabb::from_min_max(Vec3::new(-4., -8., -4.), Vec3::new(4., 8., 4.)),
                Visibility::Hidden,
                NotShadowCaster,
                bevy::picking::Pickable::IGNORE,
                Fvr04ProductionRuntimeSceneRoot,
            ));
        }
    }
    world.insert_resource(WindMaterials {
        cached: BTreeMap::new(),
        grass,
        canopy: None,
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

fn grass_patch() -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    let mut blade_uv = Vec::new();
    let mut shape = |points: &[(Vec3, f32)], pigment: [f32; 3], faces: &[u32], blade: bool| {
        let index = positions.len() as u32;
        // Five-point ribbons have a shaded midrib and a folded cross section.
        // Keep a negative UV for flower heads and clover.
        let across = (points[1].0 - points[0].0).normalize_or_zero();
        let radial = across.cross(Vec3::Y);
        for (i, &(point, anchor)) in points.iter().enumerate() {
            positions.push(point.to_array());
            if blade {
                let side = [-1., 1., 1., -1., 0.][i];
                blade_uv.push([side, anchor]);
                normals.push(
                    (Vec3::Y * (0.43 + anchor) - radial * 0.7 + across * (side * 0.66))
                        .normalize()
                        .to_array(),
                );
            } else {
                blade_uv.push([0., -1.]);
                normals.push([0., 1., 0.]);
            }
            colors.push([pigment[0], pigment[1], pigment[2], anchor]);
        }
        indices.extend(faces.iter().map(|vertex| index + vertex));
    };
    // Shared patches hold tufts, low clover and a few taller blooms.
    // World-space gusts and the terrain heightfield break up repetition.
    for i in 0..256 {
        let root = Vec3::new(
            ((i % 16) as f32 + scatter(i * 13)) * PATCH / 16. - PATCH * 0.5,
            0.,
            ((i / 16) as f32 + scatter(i * 7 + 19)) * PATCH / 16. - PATCH * 0.5,
        );
        let turn = scatter(i * 11 + 4) * std::f32::consts::TAU;
        let lush = scatter(i + 613);
        let blade_color = [0.065 + lush * 0.18, 0.18 + lush * 0.22, 0.028 + lush * 0.04];
        for blade in 0..5 {
            let angle = turn + 2.399_963 * blade as f32;
            let outward = Vec3::new(angle.cos(), 0., angle.sin());
            let across = Vec3::Y.cross(outward) * (0.012 + 0.011 * scatter(i * 5 + blade + 115));
            let height = (0.13 + lush * 0.24) * (0.67 + 0.43 * scatter(i * 5 + blade + 161));
            let bend = height * (0.32 + 0.48 * scatter(i * 5 + blade + 77));
            let base = root + outward * (0.035 + blade as f32 * 0.009);
            let mid = base + Vec3::Y * (height * 0.60) + outward * (bend * 0.21);
            let tip =
                base + Vec3::Y * height + outward * bend + across * (scatter(i + blade) * 3. - 1.5);
            shape(
                &[
                    (base - across, 0.),
                    (base + across, 0.),
                    (mid + across * 0.55, 0.45),
                    (mid - across * 0.55, 0.45),
                    (tip, 1.),
                ],
                blade_color,
                &[0, 1, 2, 0, 2, 3, 3, 2, 4],
                true,
            );
        }
        if scatter(i + 2104) < 0.19 {
            let center = root + Vec3::Y * 0.084;
            for leaf in 0..3 {
                let angle = turn + std::f32::consts::TAU / 3. * leaf as f32;
                let along = Vec3::new(angle.cos(), 0., angle.sin()) * 0.087;
                let side = Vec3::Y.cross(along) * 0.40;
                shape(
                    &[
                        (center, 0.24),
                        (center + along * 0.57 + side, 0.24),
                        (center + along + Vec3::Y * 0.02, 0.24),
                        (center + along * 0.57 - side, 0.24),
                    ],
                    [0.12, 0.35, 0.17],
                    &[0, 1, 2, 0, 2, 3],
                    false,
                );
            }
        }
        if scatter(i + 813) < 0.036 {
            let stem = Vec3::new(turn.cos(), 0., turn.sin());
            let head = root + Vec3::Y * (0.24 + lush * 0.22) + stem * 0.061;
            let petal_color = match i % 5 {
                0 => [0.98, 0.53, 0.035],
                1 => [0.47, 0.21, 0.86],
                2 => [0.85, 0.09, 0.035],
                3 => [0.19, 0.41, 0.91],
                _ => [0.90, 0.82, 0.63],
            };
            shape(
                &[(root, 0.), (root + Vec3::X * 0.017, 0.), (head, 1.)],
                [0.20, 0.38, 0.12],
                &[0, 1, 2],
                false,
            );
            let petals = if i % 2 == 0 { 5 } else { 8 };
            for petal in 0..petals {
                let angle = turn + std::f32::consts::TAU / petals as f32 * petal as f32;
                let length = 0.047 + 0.028 * scatter(i * 11 + petal);
                let along = Vec3::new(angle.cos(), 0., angle.sin()) * length;
                let side = Vec3::Y.cross(along) * 0.34;
                shape(
                    &[
                        (head, 1.),
                        (head + along * 0.62 + side + Vec3::Y * 0.012, 1.),
                        (
                            head + along + Vec3::Y * (0.012 + 0.016 * stem.dot(along.normalize())),
                            1.,
                        ),
                        (head + along * 0.62 - side + Vec3::Y * 0.012, 1.),
                    ],
                    petal_color,
                    &[0, 1, 2, 0, 2, 3],
                    false,
                );
            }
            shape(
                &[
                    (head + Vec3::Y * 0.019, 1.),
                    (head + Vec3::X * 0.021, 1.),
                    (head + Vec3::Z * 0.021, 1.),
                    (head - Vec3::X * 0.021, 1.),
                    (head - Vec3::Z * 0.021, 1.),
                ],
                [0.92, 0.51, 0.07],
                &[0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4],
                false,
            );
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, blade_uv)
    .with_inserted_indices(Indices::U32(indices))
}

fn apply_wind(
    mut commands: Commands,
    mut cache: Option<ResMut<WindMaterials>>,
    mut materials: ResMut<Assets<FoliageMaterial>>,
    originals: Option<Res<Assets<StandardMaterial>>>,
    leaves: Query<(Entity, &MeshMaterial3d<StandardMaterial>, &WindSurface)>,
) {
    let (Some(cache), Some(originals)) = (cache.as_mut(), originals) else {
        return;
    };
    for (entity, handle, mode) in &leaves {
        let Some(base) = originals.get(&handle.0) else {
            continue;
        };
        let grass = matches!(mode, WindSurface::AuthoredGroundCover);
        let shared = &cache.shared;
        let mut extension = shared.clone();
        let converted = cache.cached.entry((handle.id(), grass)).or_insert_with(|| {
            extension.tuning.settings.x = f32::from(grass);
            extension.tuning.settings.z = if grass { 0.16 } else { 0.26 };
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
        let settings_changed = (foliage_ratio - cache.last_foliage_ratio).abs() > 0.01
            || reduced_motion != cache.last_reduced_motion;
        if !settings_changed && now < cache.next_cull {
            return;
        }
        cache.next_cull = now + 0.18;
        cache.last_foliage_ratio = foliage_ratio;
        cache.last_reduced_motion = reduced_motion;
        let draw_range = DRAW_RANGE * foliage_ratio.sqrt();
        let center = (focus.xz() / PATCH).round().as_ivec2();
        for (slot, mut pose, mut visibility) in world
            .query::<(&GrassPatch, &mut Transform, &mut Visibility)>()
            .iter_mut(world)
        {
            let cell = patch_cell(slot.0, center);
            let at = cell.as_vec2() * PATCH;
            let ground = (at.distance_squared(focus.xz()) < draw_range * draw_range)
                .then(|| surface.sample(at.x, at.y))
                .flatten()
                .filter(|(y, slope)| *y > 0.45 && Vec2::from_array(*slope).length_squared() < 1.8);
            if let Some((y, _)) = ground {
                let turn =
                    (scatter((cell.x as u32).wrapping_mul(7351) ^ cell.y as u32) * 4.) as u32;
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
        let garden = garden_ground::update(world, focus.xz());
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
            new.settings.x = old.settings.x;
            new.settings.z = old.settings.z;
            new.settings.w = draw_range;
            // Only the grass variant reads the contact texture.
            let update_cover = handle == &cache.grass && asset.extension.garden_cover != cover;
            if settings_changed
                || update_cover
                || old.garden != new.garden
                || old.settings.w != draw_range
                || old.focus.distance_squared(new.focus) > 0.35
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
