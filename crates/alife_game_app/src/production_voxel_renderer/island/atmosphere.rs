//! Tick-driven island lighting and bounded presentation-only weather effects.
use super::*;
use alife_world::{DayPhase, IslandClimate, IslandWeather, ISLAND_DAY_TICKS, NURSERY_CENTER};

#[derive(Component)]
struct Firefly {
    index: usize,
    center: Vec3,
    halo: bool,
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
        materials::disable_hdr(&mut camera);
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
    let twilight = matches!(climate.phase(), DayPhase::Dawn | DayPhase::Dusk);
    let gold = if twilight {
        0.86
    } else {
        (1. - smooth(0., 0.52, altitude.abs())) * daylight * 0.60
    };
    let night = Color::srgb(0.61, 0.70, 1.0);
    let daylight_ink = Color::srgb(1.0, 0.96, 0.89);
    let warm = Color::srgb(1.0, 0.61, 0.30);
    use bevy::color::Mix;
    let mut result = Lighting {
        sun: night.mix(&daylight_ink, daylight).mix(&warm, gold * 0.88),
        lux: 3300.
            + 9500.
                * if twilight {
                    daylight.max(0.62)
                } else {
                    daylight
                },
        position: Vec3::new(
            -orbital.cos(),
            if twilight {
                0.21 + altitude.max(0.) * 0.28
            } else {
                0.19 + altitude.abs() * 0.72
            },
            -0.46,
        ),
        sky: Color::srgb(0.085, 0.105, 0.235)
            .mix(&Color::srgb(0.58, 0.73, 0.82), daylight)
            .mix(&Color::srgb(0.92, 0.65, 0.66), gold * 0.86),
        ambient: Color::srgb(0.31, 0.37, 1.0)
            .mix(&Color::srgb(0.83, 0.91, 1.0), daylight)
            .mix(&Color::srgb(0.88, 0.70, 0.86), gold),
        fill: 285. + 475. * daylight.max(gold),
        fog: Color::srgb(0.097, 0.136, 0.32)
            .mix(&Color::srgb(0.54, 0.70, 0.86), daylight)
            .mix(&Color::srgb(0.68, 0.52, 0.64), gold * 0.72),
        haze: 0.69 + gold * 0.09,
    };
    match climate.weather {
        IslandWeather::Rain => {
            result.lux *= 0.24;
            result.sun = Color::srgb(0.66, 0.78, 0.97);
            result.sky = Color::srgb(0.30, 0.37, 0.49);
            result.ambient = Color::srgb(0.51, 0.62, 0.86);
            result.fill = 510. + 115. * daylight;
            result.fog = Color::srgb(0.39, 0.46, 0.57);
            result.haze = 0.73;
        }
        IslandWeather::Mist => {
            result.lux *= 0.62;
            result.fog = result.fog.mix(&Color::srgb(0.69, 0.74, 0.72), 0.52);
            result.haze = 0.91;
        }
        IslandWeather::Clear | IslandWeather::Breeze => {}
    }
    result
}

pub(in crate::production_voxel_renderer) fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(in crate::production_voxel_renderer) fn world_climate(world: &World) -> Option<IslandClimate> {
    #[cfg(feature = "gpu-runtime")]
    {
        match world.get_non_send_resource::<ProductionGpuBrainRuntimeResource>() {
            Some(runtime) => runtime.runtime.world().island_climate(),
            None => world
                .get_resource::<crate::bevy_shell::LastCommittedIslandClimate>()
                .and_then(|climate| climate.0),
        }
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

fn halo_texture() -> Image {
    use bevy::asset::RenderAssetUsages;
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    const SIZE: u32 = 32;
    let mut pixels = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let r = ((Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) * (2. / SIZE as f32)
                - Vec2::ONE)
                .length_squared();
            let alpha = ((-5.5 * r).exp() * (1. - r).max(0.) * 148.) as u8;
            pixels.extend_from_slice(&[255, 190, 67, alpha]);
        }
    }
    Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

pub(super) fn spawn_particles(world: &mut World, surface: &alife_world::TerrainSurface) {
    rain::spawn(world, surface);
    let mut meshes = world.resource_mut::<Assets<Mesh>>();
    let fly_mesh = meshes.add(Sphere::new(0.028).mesh().uv(8, 4));
    let halo_mesh = meshes.add(Rectangle::new(0.53, 0.53));
    let halo_image = world.resource_mut::<Assets<Image>>().add(halo_texture());
    let fly = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(1.0, 0.85, 0.48),
            emissive: LinearRgba::rgb(9.0, 4.3, 0.55),
            fog_enabled: false,
            ..default()
        });
    let halo = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color_texture: Some(halo_image),
            alpha_mode: AlphaMode::Add,
            unlit: true,
            fog_enabled: false,
            cull_mode: None,
            ..default()
        });
    let firefly_patches = [
        (NURSERY_CENTER.x, NURSERY_CENTER.z, 14.),
        (68., 180., 9.),
        (26., 145., 13.),
        (33., 219., 13.),
    ];
    for (patch, (x, z, extent)) in firefly_patches.into_iter().enumerate() {
        for offset in 0..22 {
            let i = patch * 22 + offset;
            let x = x + (unit(i, 5) - 0.5) * extent * 2.;
            let z = z + (unit(i, 13) - 0.5) * extent * 2.;
            let y = surface.height(x, z).unwrap_or(0.) + 0.4 + unit(i, 22) * 2.1;
            let center = Vec3::new(x, y, z);
            for (mesh, material, halo) in [(&fly_mesh, &fly, false), (&halo_mesh, &halo, true)] {
                world.spawn((
                    Firefly {
                        index: i,
                        center,
                        halo,
                    },
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                    Fvr04ProductionRuntimeSceneRoot,
                ));
            }
        }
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
    materials::sync(
        world,
        climate,
        lighting.sky,
        lighting.sun,
        lighting.position,
    );
    let raining = climate.weather == IslandWeather::Rain;
    let camera = world.query_filtered::<
        (Entity, &Camera, &AmbientLight, &DistanceFog),
        (With<Fvr03ProductionVoxelCamera>, Without<CameraBaseline>),
    >().iter(world).next().map(|(entity, camera, ambient, fog)| {
        (entity, CameraBaseline(camera.clear_color.clone(), ambient.clone(), fog.clone()))
    });
    if let Some((entity, baseline)) = camera {
        let mut entity = world.entity_mut(entity);
        entity.insert(baseline);
        materials::enable_hdr(&mut entity);
    }
    let graphics = world.get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>();
    let optics = illumination::IslandLight::new(
        graphics.map_or(0.65, |g| g.ao_strength),
        graphics.is_none_or(|g| g.contact_shadows_enabled),
        lighting.lux,
        raining,
    );
    for mut setting in world
        .query::<&mut illumination::IslandLight>()
        .iter_mut(world)
    {
        setting.set_if_neq(optics);
    }
    let gfx_settings = world
        .get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>()
        .map(|g| (g.atmospheric_fog, g.effects_quality));
    let (fog_tier, effects_tier) = gfx_settings.unwrap_or((
        crate::player_settings::QualityLevelWithOff::Medium,
        crate::player_settings::QualityLevelWithOff::High,
    ));
    let fog_scale = match fog_tier {
        crate::player_settings::QualityLevelWithOff::Off => 0.0_f32,
        crate::player_settings::QualityLevelWithOff::Low => 0.45,
        crate::player_settings::QualityLevelWithOff::Medium => 1.0,
        crate::player_settings::QualityLevelWithOff::High => 1.30,
    };
    let mut focus = Vec3::ZERO;
    let mut span = 38.;
    let mut camera_rotation = Quat::IDENTITY;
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
        camera_rotation = pose.rotation;
        span = if matches!(projection, Projection::Perspective(_)) {
            18.
        } else {
            (view_height(projection) * 0.9).clamp(13., 56.)
        };
        let camera_distance = pose.translation.distance(focus);
        camera.clear_color = bevy::camera::ClearColorConfig::Custom(lighting.sky);
        ambient.color = lighting.ambient;
        ambient.brightness = lighting.fill;
        fog.color = lighting
            .fog
            .with_alpha((lighting.haze * fog_scale).clamp(0.0, 1.0));
        let density = match climate.weather {
            IslandWeather::Rain => 0.0080,
            IslandWeather::Mist => 0.0140,
            _ => 0.0049,
        };
        let altitude = (-focus.y.max(0.) / 95.).exp();
        let overhead = 1. / (1. + (camera_distance - 75.).max(0.) / 165.);
        fog.falloff = FogFalloff::Exponential {
            density: density * altitude * overhead * fog_scale,
        };
    }
    for (mut light, mut pose) in world
        .query_filtered::<(&mut DirectionalLight, &mut Transform), With<TerrainSun>>()
        .iter_mut(world)
    {
        light.color = lighting.sun;
        light.illuminance = lighting.lux;
        if raining {
            light.shadows_enabled = false;
        }
        pose.rotation = Transform::from_translation(lighting.position)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .rotation;
    }
    let orbit =
        (climate.tick_of_day as f32 / ISLAND_DAY_TICKS as f32 - 0.25) * std::f32::consts::TAU;
    foliage::sync(
        world,
        focus,
        &surface,
        climate.weather,
        smooth(-0.14, 0.22, orbit.sin()),
        lighting.position,
    );
    let elapsed = world.resource::<Time>().elapsed_secs();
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
    rain::sync(world, focus, span, raining, effects_tier);
    for (fly, mut pose, mut visibility) in world
        .query::<(&Firefly, &mut Transform, &mut Visibility)>()
        .iter_mut(world)
    {
        let Firefly {
            index: i,
            center,
            halo,
        } = *fly;
        let allowed = match effects_tier {
            crate::player_settings::QualityLevelWithOff::Off => false,
            crate::player_settings::QualityLevelWithOff::Low => i % 4 == 0,
            crate::player_settings::QualityLevelWithOff::Medium => i % 2 == 0,
            crate::player_settings::QualityLevelWithOff::High => true,
        };
        let active = evening && allowed && center.distance(focus) < 95.;
        if active {
            let phase = elapsed * (0.66 + unit(i, 12) * 0.55) + i as f32 * 2.4;
            pose.translation =
                center + Vec3::new(phase.sin(), (phase * 0.51).sin() * 0.58, phase.cos()) * 1.1;
            if halo {
                pose.translation += camera_rotation * Vec3::Z * 0.043;
                pose.rotation = camera_rotation;
            }
            pose.scale = Vec3::splat(0.52 + 0.53 * (phase.cos() * 0.5 + 0.5));
        }
        visibility.set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}
