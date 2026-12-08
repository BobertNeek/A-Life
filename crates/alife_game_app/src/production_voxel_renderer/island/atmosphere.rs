//! Tick-driven island lighting and bounded presentation-only weather effects.
use super::*;
use alife_world::{DayPhase, IslandClimate, IslandWeather, ISLAND_DAY_TICKS, NURSERY_CENTER};

#[derive(Component)]
pub(super) struct WeatherParticle {
    index: usize,
    kind: ParticleKind,
}

#[derive(Clone, Copy)]
enum ParticleKind {
    Rain,
    Firefly(Vec3),
}

#[derive(Component, Clone)]
struct CameraBaseline(bevy::camera::ClearColorConfig, AmbientLight, DistanceFog);

pub(super) fn restore_camera(world: &mut World) {
    let camera = world
        .query::<(Entity, &CameraBaseline)>()
        .iter(world)
        .next()
        .map(|(entity, baseline)| (entity, baseline.clone()));
    if let Some((entity, baseline)) = camera {
        let mut camera = world.entity_mut(entity);
        if let Some(mut optics) = camera.get_mut::<Camera>() {
            optics.clear_color = baseline.0;
        }
        camera
            .insert((baseline.1, baseline.2))
            .remove::<CameraBaseline>();
    }
}

#[derive(Clone, Copy)]
struct Lighting {
    sun: Color,
    lux: f32,
    position: Vec3,
    sky: Color,
    ambient: Color,
    fill: f32,
    fog: Color,
    haze: f32,
}

fn lighting(climate: IslandClimate) -> Lighting {
    let time = climate.tick_of_day as f32 / ISLAND_DAY_TICKS as f32;
    let orbital = (time - 0.25) * std::f32::consts::TAU;
    let altitude = orbital.sin();
    let daylight = smooth(-0.14, 0.22, altitude);
    let gold = (1. - smooth(0., 0.52, altitude.abs())) * daylight;
    let night = Color::srgb(0.52, 0.66, 1.0);
    let daylight_ink = Color::srgb(1.0, 0.96, 0.84);
    let warm = Color::srgb(1.0, 0.56, 0.25);
    use bevy::color::Mix;
    let mut result = Lighting {
        sun: night.mix(&daylight_ink, daylight).mix(&warm, gold * 0.88),
        lux: 6400. + 24500. * daylight,
        position: Vec3::new(
            -orbital.cos(),
            (altitude.abs() * 0.79 + 0.10).max(0.15),
            -0.44,
        ),
        sky: Color::srgb(0.16, 0.20, 0.38)
            .mix(&Color::srgb(0.58, 0.75, 0.82), daylight)
            .mix(&Color::srgb(0.80, 0.52, 0.34), gold * 0.65),
        ambient: Color::srgb(0.42, 0.53, 0.95).mix(&Color::srgb(0.80, 0.86, 0.98), daylight),
        fill: 410. + 290. * daylight,
        fog: Color::srgb(0.24, 0.32, 0.49)
            .mix(&Color::srgb(0.51, 0.61, 0.61), daylight)
            .mix(&Color::srgb(0.71, 0.49, 0.37), gold * 0.6),
        haze: 0.24 + gold * 0.10,
    };
    match climate.weather {
        IslandWeather::Rain => {
            result.lux *= 0.42;
            result.sky = result.sky.mix(&Color::srgb(0.47, 0.54, 0.61), 0.56);
            result.haze += 0.20;
        }
        IslandWeather::Mist => {
            result.lux *= 0.62;
            result.fog = result.fog.mix(&Color::srgb(0.69, 0.74, 0.72), 0.52);
            result.haze += 0.40;
        }
        IslandWeather::Clear | IslandWeather::Breeze => {}
    }
    result
}

fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(in crate::production_voxel_renderer) fn world_climate(world: &World) -> Option<IslandClimate> {
    #[cfg(feature = "gpu-runtime")]
    {
        world
            .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()?
            .runtime
            .world()
            .island_climate()
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let _ = world;
        None
    }
}

fn unit(index: usize, axis: u32) -> f32 {
    let value = (index as u32 + 1)
        .wrapping_mul(0x9e37_79b9)
        .rotate_left(axis)
        .wrapping_mul(0x85eb_ca6b);
    (value >> 8) as f32 / 16_777_216.
}

pub(super) fn spawn_particles(world: &mut World, surface: &alife_world::TerrainSurface) {
    let rain_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(0.018, 0.62, 0.018));
    let fly_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Sphere::new(0.065).mesh().uv(8, 4));
    let rain = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgba(0.73, 0.84, 0.96, 0.31),
            unlit: true,
            alpha_mode: AlphaMode::Blend,
            ..default()
        });
    let fly = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.77, 0.32),
            emissive: LinearRgba::rgb(3.1, 1.6, 0.25),
            unlit: true,
            ..default()
        });
    let firefly_patches = [
        (NURSERY_CENTER.x, NURSERY_CENTER.z, 14.),
        (68., 180., 9.),
        (26., 145., 13.),
        (33., 219., 13.),
    ];
    for i in 0..248 {
        let (kind, mesh, material) = if i < 160 {
            (ParticleKind::Rain, rain_mesh.clone(), rain.clone())
        } else {
            let (x, z, extent) = firefly_patches[(i - 160) / 22];
            let x = x + (unit(i, 5) - 0.5) * extent * 2.;
            let z = z + (unit(i, 13) - 0.5) * extent * 2.;
            let y = surface.height(x, z).unwrap_or(0.) + 0.4 + unit(i, 22) * 2.1;
            (
                ParticleKind::Firefly(Vec3::new(x, y, z)),
                fly_mesh.clone(),
                fly.clone(),
            )
        };
        world.spawn((
            WeatherParticle { index: i, kind },
            Mesh3d(mesh),
            MeshMaterial3d(material),
            Transform::default(),
            Visibility::Hidden,
            NotShadowCaster,
            bevy::picking::Pickable::IGNORE,
            Fvr04ProductionRuntimeSceneRoot,
        ));
    }
}

pub(in crate::production_voxel_renderer) fn sync(world: &mut World) {
    let Some(climate) = world_climate(world) else {
        return;
    };
    let Some(surface) = world
        .get_resource::<IslandAssets>()
        .filter(|assets| assets.v2)
        .map(|assets| assets.surface.clone())
    else {
        return;
    };
    let lighting = lighting(climate);
    let camera = world.query_filtered::<
        (Entity, &Camera, &AmbientLight, &DistanceFog),
        (With<Fvr03ProductionVoxelCamera>, Without<CameraBaseline>),
    >().iter(world).next().map(|(entity, camera, ambient, fog)| {
        (entity, CameraBaseline(camera.clear_color.clone(), ambient.clone(), fog.clone()))
    });
    if let Some((entity, baseline)) = camera {
        world.entity_mut(entity).insert(baseline);
    }
    let mut focus = Vec3::ZERO;
    let mut span = 38.;
    for (pose, projection, mut camera, mut ambient, mut fog) in world
        .query_filtered::<(
            &Transform,
            &Projection,
            &mut Camera,
            &mut AmbientLight,
            &mut DistanceFog,
        ), With<Fvr03ProductionVoxelCamera>>()
        .iter_mut(world)
    {
        focus = focus_on_surface(pose, &surface);
        span = (view_height(projection) * 1.35).clamp(16., 66.);
        let camera_distance = pose.translation.distance(focus);
        camera.clear_color = bevy::camera::ClearColorConfig::Custom(lighting.sky);
        ambient.color = lighting.ambient;
        ambient.brightness = lighting.fill;
        fog.color = lighting.fog.with_alpha(lighting.haze);
        fog.falloff = FogFalloff::Linear {
            start: camera_distance * 0.73 + 18.,
            end: camera_distance
                + if climate.weather == IslandWeather::Mist {
                    70.
                } else {
                    240.
                },
        };
    }
    for (mut light, mut pose) in world
        .query_filtered::<(&mut DirectionalLight, &mut Transform), With<TerrainSun>>()
        .iter_mut(world)
    {
        light.color = lighting.sun;
        light.illuminance = lighting.lux;
        pose.rotation = Transform::from_translation(lighting.position)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .rotation;
    }
    let elapsed = world.resource::<Time>().elapsed_secs();
    let raining = climate.weather == IslandWeather::Rain;
    world.resource_scope(|world, mut island: Mut<IslandAssets>| {
        if !island.terrain_roughness.is_empty() && island.wet != raining {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            for (handle, dry) in &island.terrain_roughness {
                if let Some(material) = materials.get_mut(handle) {
                    material.perceptual_roughness = if raining {
                        (dry * 0.65).max(0.34)
                    } else {
                        *dry
                    };
                }
            }
            island.wet = raining;
        }
    });
    let evening = matches!(climate.phase(), DayPhase::Dusk | DayPhase::Night);
    for (particle, mut pose, mut visibility) in world
        .query::<(&WeatherParticle, &mut Transform, &mut Visibility)>()
        .iter_mut(world)
    {
        let i = particle.index;
        let active = match particle.kind {
            ParticleKind::Rain if raining => {
                let t = (elapsed * 0.85 + unit(i, 17)).fract();
                pose.translation = focus
                    + Vec3::new(
                        (unit(i, 3) - 0.5) * span * 2.5 + t * 2.1,
                        18. - t * 16.,
                        (unit(i, 11) - 0.5) * span * 1.7,
                    );
                pose.rotation = Quat::from_rotation_z(0.14);
                true
            }
            ParticleKind::Firefly(center) if evening && center.distance(focus) < 95. => {
                let phase = elapsed * (0.66 + unit(i, 12) * 0.55) + i as f32 * 2.4;
                pose.translation =
                    center + Vec3::new(phase.sin(), (phase * 0.51).sin() * 0.58, phase.cos()) * 1.1;
                pose.scale = Vec3::splat(0.52 + 0.64 * (phase.cos() * 0.5 + 0.5));
                true
            }
            _ => false,
        };
        visibility.set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}
