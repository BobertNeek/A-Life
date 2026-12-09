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
const DRAW_RANGE: f32 = 52.0;

#[derive(Clone, Copy, Default, PartialEq, ShaderType)]
struct WindUniform {
    bounds: Vec4,
    focus: Vec4,
    // Mode (foliage, authored grass, instanced grass), wind strength, translucency.
    settings: Vec4,
    sunlight: Vec4,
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
    shared: Wind,
    next_cull: f32,
    last_foliage_ratio: f32,
    last_reduced_motion: bool,
}

#[derive(Component)]
struct GrassPatch;

pub(super) fn start(
    world: &mut World,
    terrain: &alife_world::TerrainSurface,
    heights: Handle<Image>,
    bounds: Vec4,
) {
    let pigment = world
        .resource::<AssetServer>()
        .load("landscape/island-v2/geology/pigment.png");
    let shared = Wind {
        tuning: WindUniform {
            bounds,
            sunlight: Vec3::Y.extend(1.),
            ..default()
        },
        heights,
        pigment,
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
    let areas = [
        (Vec2::new(95., 185.), 95.),
        (Vec2::new(105., 82.), 39.),
        (Vec2::new(-245., 0.), 68.),
        (Vec2::new(-201., 164.), 56.),
        (Vec2::new(17., 125.), 44.),
        (Vec2::new(31., 213.), 44.),
        (Vec2::new(247., 80.), 40.),
        (Vec2::new(175., -163.), 37.),
    ];
    for z in -51..50 {
        for x in -51..50 {
            let at = Vec2::new(x as f32, z as f32) * PATCH;
            if !areas
                .iter()
                .any(|(center, radius)| at.distance_squared(*center) <= radius * radius)
            {
                continue;
            }
            let Some((height, gradient)) = terrain.sample(at.x, at.y) else {
                continue;
            };
            if height < 0.5 || Vec2::from_array(gradient).length_squared() > 1.8 {
                continue;
            }
            world.spawn((
                GrassPatch,
                Mesh3d(mesh.clone()),
                MeshMaterial3d(grass.clone()),
                Transform::from_xyz(at.x, height, at.y)
                    .with_rotation(Quat::from_rotation_y(1.570_796_4 * ((x ^ z) & 3) as f32)),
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
        shared,
        next_cull: 0.,
        last_foliage_ratio: 0.75,
        last_reduced_motion: false,
    });
}

fn scatter(seed: u32) -> f32 {
    let n = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let m = ((n >> ((n >> 28) + 4)) ^ n).wrapping_mul(277_803_737);
    ((m >> 22) ^ m) as f32 / u32::MAX as f32
}

fn grass_patch() -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    let mut shape = |points: &[(Vec3, f32)], pigment: [f32; 3], faces: &[u32]| {
        let index = positions.len() as u32;
        for &(point, anchor) in points {
            positions.push(point.to_array());
            normals.push([0., 1., 0.]);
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
        let blade_color = [0.19 + lush * 0.26, 0.34 + lush * 0.21, 0.085 + lush * 0.10];
        for blade in 0..5 {
            let angle = turn + 2.399_963 * blade as f32;
            let outward = Vec3::new(angle.cos(), 0., angle.sin());
            let across = Vec3::Y.cross(outward) * (0.020 + 0.016 * lush);
            let height = (0.15 + lush * 0.34) * (1. - blade as f32 * 0.093);
            let base = root + outward * (0.035 + blade as f32 * 0.009);
            let mid = base + Vec3::Y * (height * 0.60) + outward * 0.040;
            let tip = base + Vec3::Y * height + outward * (height * 0.55);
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
            );
        }
        if i % 11 == 0 {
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
                );
            }
        }
        if i % 53 == 0 {
            let head = root + Vec3::Y * 0.39;
            shape(
                &[(root, 0.), (root + Vec3::X * 0.017, 0.), (head, 1.)],
                [0.20, 0.38, 0.12],
                &[0, 1, 2],
            );
            for petal in 0..5 {
                let angle = turn + std::f32::consts::TAU / 5. * petal as f32;
                let along = Vec3::new(angle.cos(), 0., angle.sin()) * 0.066;
                let side = Vec3::Y.cross(along) * 0.34;
                shape(
                    &[
                        (head + along * 0.15, 1.),
                        (head + along + side, 1.),
                        (head + along - side, 1.),
                    ],
                    [0.90, 0.82, 0.63],
                    &[0, 1, 2],
                );
            }
            shape(
                &[
                    (head + Vec3::Y * 0.013, 1.),
                    (head + Vec3::X * 0.019, 1.),
                    (head + Vec3::Z * 0.018, 1.),
                ],
                [0.92, 0.51, 0.07],
                &[0, 1, 2],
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
        let kept_quarters = (foliage_ratio * 4.0).round() as u32;
        let draw_range = DRAW_RANGE * foliage_ratio.sqrt();
        for (entity, pose, mut visibility) in world
            .query_filtered::<(Entity, &Transform, &mut Visibility), With<GrassPatch>>()
            .iter_mut(world)
        {
            let in_density = foliage_ratio > 0.0 && (entity.index().index() % 4) < kept_quarters;
            let visible = in_density
                && pose.translation.xz().distance_squared(focus.xz()) < draw_range * draw_range;
            visibility.set_if_neq(if visible {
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
        let tuning = &mut cache.shared.tuning;
        tuning.focus = focus.extend(0.);
        if reduced_motion {
            tuning.settings.y = 0.0;
        } else {
            tuning.settings.y += (strength - tuning.settings.y) * 0.31;
        }
        tuning.sunlight = sun.normalize().extend(day);
        let tuning = *tuning;
        let mut materials = world.resource_mut::<Assets<FoliageMaterial>>();
        for handle in cache.cached.values().chain([&cache.grass]) {
            let Some(asset) = materials.get(handle) else {
                continue;
            };
            let old = asset.extension.tuning;
            let mut new = tuning;
            new.settings.x = old.settings.x;
            new.settings.z = old.settings.z;
            if old.focus.distance_squared(new.focus) > 0.35
                || (old.settings.y - new.settings.y).abs() > 0.015
                || old.sunlight.distance_squared(new.sunlight) > 0.0008
            {
                if let Some(asset) = materials.get_mut(handle) {
                    asset.extension.tuning = new;
                }
            }
        }
    });
}
