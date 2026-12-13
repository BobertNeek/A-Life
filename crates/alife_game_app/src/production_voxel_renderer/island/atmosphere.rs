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
    world.remove_resource::<WeatherBlend>();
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

// Light, air and reflections ease together. Actual precipitation and
// shelter still follow the committed world immediately.
#[derive(Resource, Clone, Copy, PartialEq)]
struct WeatherBlend(Vec2);

impl WeatherBlend {
    fn target(weather: IslandWeather) -> Self {
        Self(match weather {
            IslandWeather::Clear | IslandWeather::Breeze => Vec2::ZERO,
            IslandWeather::Rain => Vec2::X,
            IslandWeather::Mist => Vec2::Y,
        })
    }

    fn advance(self, target: Self, seconds: f32) -> Self {
        Self(self.0.move_towards(target.0, seconds / 2.5))
    }

    fn rain(self) -> f32 {
        smooth(0., 1., self.0.x)
    }

    fn mist(self) -> f32 {
        smooth(0., 1., self.0.y)
    }
}

#[derive(Clone, Copy)]
struct Lighting {
    daylight: f32,
    sun: Color,
    lux: f32,
    position: Vec3,
    sky: Color,
    ambient: Color,
    fill: f32,
    fog: Color,
    haze: f32,
    density: f32,
    scattering: f32,
}

// Bevy measures fog from the camera origin. Orthographic views back that
// origin hundreds of metres away for shadow coverage, even at close zoom.
// Use one visible screen height at the focus, matching the island's LOD eye.
fn fog_distance_scale(distance: f32, ortho_height: Option<f32>) -> f32 {
    let scale = ortho_height.map_or(1., |height| (height / distance.max(0.01)).min(1.));
    scale / (1. + (distance * scale - 75.).max(0.) / 165.)
}

fn lighting(tick_of_day: u32, weather: WeatherBlend) -> Lighting {
    let time = tick_of_day as f32 / ISLAND_DAY_TICKS as f32;
    let orbital = (time - 0.25) * std::f32::consts::TAU;
    let altitude = orbital.sin();
    // Same dawn and dusk interval as the sky and its water reflections.
    let daylight = smooth(-0.15, 0.23, altitude);
    // Follow the solar arc across the phase boundaries. A step in either
    // the colour or the elevation is particularly conspicuous in shadows.
    let gold = (1. - smooth(0.02, 0.52, altitude.abs())) * smooth(-0.25, 0.03, altitude) * 0.92;
    let night = Color::srgb(0.61, 0.70, 1.0);
    let daylight_ink = Color::srgb(1.0, 0.96, 0.89);
    let warm = Color::srgb(1.0, 0.61, 0.30);
    use bevy::color::Mix;
    let rain = weather.rain();
    let mist = weather.mist();
    let clear = (1. - rain - mist).max(0.);
    let key = 3300. + 9500. * daylight.max(gold * 0.72);
    let mut result = Lighting {
        daylight,
        sun: night.mix(&daylight_ink, daylight).mix(&warm, gold * 0.88),
        lux: key * (clear + 0.27 * rain + 0.62 * mist),
        position: Vec3::new(-orbital.cos(), 0.19 + altitude.abs() * 0.72, -0.46),
        sky: Color::srgb(0.085, 0.105, 0.235)
            .mix(&Color::srgb(0.69, 0.84, 0.96), daylight)
            .mix(&Color::srgb(0.92, 0.65, 0.66), gold * 0.86),
        ambient: Color::srgb(0.31, 0.37, 1.0)
            .mix(&Color::srgb(0.83, 0.91, 1.0), daylight)
            .mix(&Color::srgb(0.88, 0.70, 0.86), gold),
        // More diffuse illumination under cloud keeps wet coats and timber
        // readable without restoring the clear sky's directional highlights.
        fill: (285. + 545. * daylight.max(gold)) * clear
            + (510. + 280. * daylight) * rain
            + (285. + 605. * daylight.max(gold)) * mist,
        fog: Color::srgb(0.097, 0.136, 0.32)
            .mix(&Color::srgb(0.48, 0.68, 0.88), daylight)
            .mix(&Color::srgb(0.68, 0.52, 0.64), gold * 0.72),
        haze: (0.59 + gold * 0.09) * clear + 0.73 * rain + 0.91 * mist,
        // One squared falloff keeps the foreground clear and avoids a
        // discontinuity when the old and new visibility curves cross.
        density: 0.0036 * clear + 0.0062 * rain + 0.0125 * mist,
        scattering: (0.20 * daylight + 0.08 * gold) * (clear + 0.24 * mist),
    };
    if mist > 0. {
        let veil = Color::srgb(0.69, 0.74, 0.72);
        result.fog = result.fog.mix(&veil, 0.52 * daylight * mist);
        result.sky = result.sky.mix(&result.fog, 0.44 * mist);
    }
    if rain > 0. {
        let overcast = night.mix(&Color::srgb(0.84, 0.89, 0.97), daylight);
        let diffuse = Color::srgb(0.44, 0.53, 0.82).mix(&Color::srgb(0.72, 0.78, 0.88), daylight);
        result.sun = result.sun.mix(&overcast, rain);
        result.sky = result
            .sky
            .mix(&Color::srgb(0.43, 0.51, 0.61), daylight * rain);
        result.ambient = result.ambient.mix(&diffuse, rain);
        result.fog = result
            .fog
            .mix(&Color::srgb(0.39, 0.46, 0.57), daylight * rain);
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
    let Some((surface, follow_focus)) = world
        .get_resource::<IslandAssets>()
        .filter(|assets| assets.v2)
        .map(|assets| (assets.surface.clone(), assets.follow_focus))
    else {
        return;
    };
    // Start restored worlds at their actual conditions. Keep the blend
    // independent of render rate and don't dirty it between transitions.
    let target = WeatherBlend::target(climate.weather);
    let delta = world.resource::<Time>().delta_secs();
    let mut blend = world.get_resource_or_insert_with(|| target);
    let weather = blend.advance(target, delta);
    blend.set_if_neq(weather);
    let lighting = lighting(climate.tick_of_day, weather);
    materials::sync(
        world,
        climate.tick_of_day,
        Vec2::new(weather.rain(), weather.mist()),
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
        weather.rain(),
        world.get_resource::<water_surface::BakedWater>(),
    );
    let gfx_settings = graphics.map(|g| (g.atmospheric_fog, g.effects_quality));
    for mut setting in world
        .query::<&mut illumination::IslandLight>()
        .iter_mut(world)
    {
        setting.set_if_neq(optics);
    }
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
    let mut near_enough_for_shadows = false;
    let mut view = None;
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
        focus = follow_focus.unwrap_or_else(|| island_detail_focus(pose, projection, &surface));
        let height = view_height(projection);
        near_enough_for_shadows = height < 240.;
        view = Some(*pose);
        span = if matches!(projection, Projection::Perspective(_)) {
            18.
        } else {
            (height * 0.9).clamp(13., 56.)
        };
        let camera_distance = pose.translation.distance(focus);
        use bevy::camera::ClearColorConfig;
        if !matches!(camera.clear_color, ClearColorConfig::Custom(color) if color == lighting.sky) {
            camera.clear_color = ClearColorConfig::Custom(lighting.sky);
        }
        if ambient.color != lighting.ambient || ambient.brightness != lighting.fill {
            ambient.color = lighting.ambient;
            ambient.brightness = lighting.fill;
        }
        let color = lighting
            .fog
            .with_alpha((lighting.haze * fog_scale).clamp(0.0, 1.0));
        // Bevy already multiplies inscattering by the directional light.
        // Suppress the camera's permanent amber halo at night and in rain.
        let scatter = Color::srgba(1., 0.94, 0.84, lighting.scattering * fog_scale.min(1.));
        let altitude = (-focus.y.max(0.) / 95.).exp();
        let ortho_height = matches!(projection, Projection::Orthographic(_)).then_some(height);
        let distance_scale = fog_distance_scale(camera_distance, ortho_height);
        let density = lighting.density * altitude * distance_scale * fog_scale;
        if fog.color != color
            || fog.directional_light_color != scatter
            || !matches!(fog.falloff, FogFalloff::ExponentialSquared { density: old } if old == density)
        {
            fog.color = color;
            fog.directional_light_color = scatter;
            fog.falloff = FogFalloff::ExponentialSquared { density };
        }
    }
    for (mut light, mut pose, sun) in world
        .query::<(&mut DirectionalLight, &mut Transform, &TerrainSun)>()
        .iter_mut(world)
    {
        // Switch off cascades only once the key has dimmed. Otherwise the
        // first rainy frame illuminates sheltered ground with full sunlight.
        let shadows = sun.enabled && near_enough_for_shadows && weather.rain() < 0.96;
        if light.color != lighting.sun
            || light.illuminance != lighting.lux
            || light.shadows_enabled != shadows
        {
            light.color = lighting.sun;
            light.illuminance = lighting.lux;
            light.shadows_enabled = shadows;
        }
        let rotation = Transform::from_translation(lighting.position)
            .looking_at(Vec3::ZERO, Vec3::Y)
            .rotation;
        if pose.rotation != rotation {
            pose.rotation = rotation;
        }
    }
    // Use the same camera and terrain intersection for trees and ground cover.
    // Scene loading can progress even while the worker owns the live world.
    if let Some(camera) = view {
        sanctuary_render::update(world, focus, camera, raining);
    }
    let camera_rotation = view.map_or(Quat::IDENTITY, |camera| camera.rotation);
    foliage::sync(
        world,
        focus,
        &surface,
        climate.weather,
        lighting.daylight,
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
    sanctuary_render::animate_hearth(world, climate, focus, elapsed, effects_tier);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_cover_eases_at_the_same_rate_across_frame_rates() {
        let clear = WeatherBlend::target(IslandWeather::Clear);
        let rain = WeatherBlend::target(IslandWeather::Rain);
        let mist = WeatherBlend::target(IslandWeather::Mist);
        for fps in [24, 60, 120] {
            let mut weather = clear;
            for _ in 0..fps {
                weather = weather.advance(rain, 1. / fps as f32);
            }
            assert!((weather.rain() - clear.advance(rain, 1.).rain()).abs() < 0.0001);
            let noon = (ISLAND_DAY_TICKS / 2) as u32;
            let partial = lighting(noon, weather);
            assert!(
                lighting(noon, clear).lux > partial.lux && partial.lux > lighting(noon, rain).lux
            );
            assert!(weather.advance(mist, 4.) == mist);
        }
        assert_eq!(lighting(0, clear).scattering, 0.);
        assert_eq!(lighting((ISLAND_DAY_TICKS / 2) as u32, rain).scattering, 0.);
    }

    #[test]
    fn orthographic_shadow_setback_does_not_thicken_fog() {
        for height in [15., 30., 120.] {
            let field = height * fog_distance_scale(height, None);
            for distance in [300., 650., 1200.] {
                let survey = distance * fog_distance_scale(distance, Some(height));
                assert!((survey - field).abs() < 0.0001);
            }
        }
    }
}
