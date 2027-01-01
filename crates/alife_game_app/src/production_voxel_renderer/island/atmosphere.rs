//! Tick-driven island lighting and bounded presentation-only weather effects.
use super::*;
use crate::player_settings::QualityLevelWithOff as Q;
use alife_world::{DayPhase, IslandClimate, IslandWeather, ISLAND_DAY_TICKS, NURSERY_CENTER};
use bevy::camera::ClearColorConfig;
use bevy::color::Mix;
use bevy::light::{FogVolume, VolumetricFog, VolumetricLight};

#[derive(Component)]
struct IslandMist;

// Limit shadow-map ray marching to the high preset. The ordinary distance
// haze and low-lying patches still work without a shadow map.
fn sunlight(world: &mut World, enabled: bool, focus: Vec3, fog: Color, humidity: f32) {
    let sun = world
        .query_filtered::<(Entity, &DirectionalLight, Has<VolumetricLight>), With<TerrainSun>>()
        .iter(world)
        .next()
        .map(|(e, s, active)| (e, s.shadow_maps_enabled, active));
    let on = enabled && sun.is_some_and(|(_, shadows, _)| shadows);
    if let Some((e, _, active)) = sun {
        if on != active {
            if on {
                world.entity_mut(e).insert(VolumetricLight);
            } else {
                world.entity_mut(e).remove::<VolumetricLight>();
            }
        }
    }
    let cam = world.query_filtered::<(Entity, Has<VolumetricFog>), With<VoxelCamera>>().iter(world).next();
    if let Some((e, active)) = cam {
        if on != active {
            if on {
                world.entity_mut(e).insert(VolumetricFog {
                    ambient_intensity: 0.025,
                    step_count: 16,
                    jitter: 0.,
                    ..default()
                });
            } else {
                world.entity_mut(e).remove::<VolumetricFog>();
            }
        }
    }
    let old = world.query_filtered::<Entity, With<IslandMist>>().iter(world).next();
    if !on {
        if let Some(e) = old {
            let _ = world.despawn(e);
        }
        return;
    }
    let pose = Transform::from_translation(focus).with_scale(Vec3::new(84., 28., 84.));
    let medium = FogVolume {
        fog_color: fog,
        density_factor: 0.0016 + 0.004 * humidity,
        scattering_asymmetry: 0.45,
        light_intensity: 0.28,
        ..default()
    };
    if let Some(e) = old {
        world.entity_mut(e).insert((medium, pose));
    } else {
        world.spawn((IslandMist, RuntimeSceneRoot, medium, pose));
    }
}

#[derive(Component)]
struct Firefly {
    index: usize,
    center: Vec3,
    halo: bool,
}

#[derive(Component, Clone)]
struct CameraBaseline(ClearColorConfig, AmbientLight, DistanceFog);

pub(super) fn restore_camera(world: &mut World) {
    world.remove_resource::<WeatherBlend>();
    sunlight(world, false, Vec3::ZERO, Color::WHITE, 0.);
    let cam = world.query::<(Entity, &CameraBaseline)>().iter(world).next().map(|(e, b)| (e, b.clone()));
    if let Some((e, b)) = cam {
        let mut cam = world.entity_mut(e);
        if let Some(mut optics) = cam.get_mut::<Camera>() {
            optics.clear_color = b.0;
        }
        cam.insert((b.1, b.2)).remove::<CameraBaseline>();
        materials::disable_hdr(&mut cam);
    }
}

#[derive(Resource, Clone, Copy, PartialEq)]
struct WeatherBlend(Vec2);

impl WeatherBlend {
    fn target(w: IslandWeather) -> Self {
        Self(match w {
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

fn fog_distance_scale(distance: f32, ortho_height: Option<f32>) -> f32 {
    let scale = ortho_height.map_or(1., |h| (h / distance.max(0.01)).min(1.));
    scale / (1. + (distance * scale - 75.).max(0.) / 165.)
}

fn lighting(tick_of_day: u32, weather: WeatherBlend) -> Lighting {
    let orbital = (tick_of_day as f32 / ISLAND_DAY_TICKS as f32 - 0.25) * std::f32::consts::TAU;
    let alt = orbital.sin();
    let daylight = smooth(-0.15, 0.23, alt);
    let gold = (1. - smooth(0.02, 0.52, alt.abs())) * smooth(-0.25, 0.03, alt) * 0.92;
    let (night, day_ink, warm) =
        (Color::srgb(0.61, 0.70, 1.0), Color::srgb(1.0, 0.936, 0.846), Color::srgb(1.0, 0.61, 0.30));
    let (rain, mist) = (weather.rain(), weather.mist());
    let clear = (1. - rain - mist).max(0.);
    let key = 3300. + 9500. * daylight.max(gold * 0.72);
    let mut r = Lighting {
        daylight,
        sun: night.mix(&day_ink, daylight).mix(&warm, gold * 0.88),
        lux: key * (clear + 0.27 * rain + 0.62 * mist),
        position: Vec3::new(-orbital.cos(), 0.19 + alt.abs() * 0.72, -0.46),
        sky: Color::srgb(0.085, 0.105, 0.235)
            .mix(&Color::srgb(0.69, 0.84, 0.96), daylight)
            .mix(&Color::srgb(0.92, 0.65, 0.66), gold * 0.86),
        ambient: Color::srgb(0.31, 0.37, 1.0)
            .mix(&Color::srgb(0.83, 0.91, 1.0), daylight)
            .mix(&Color::srgb(0.88, 0.70, 0.86), gold),
        fill: (285. + 390. * daylight.max(gold)) * clear
            + (510. + 280. * daylight) * rain
            + (285. + 605. * daylight.max(gold)) * mist,
        fog: Color::srgb(0.097, 0.136, 0.32)
            .mix(&Color::srgb(0.48, 0.68, 0.88), daylight)
            .mix(&Color::srgb(0.68, 0.52, 0.64), gold * 0.72),
        haze: (0.49 + gold * 0.13) * clear + 0.73 * rain + 0.91 * mist,
        density: 0.0026 * clear + 0.0062 * rain + 0.0125 * mist,
        scattering: (0.20 * daylight + 0.08 * gold) * (clear + 0.24 * mist),
    };
    if mist > 0. {
        r.fog = r.fog.mix(&Color::srgb(0.69, 0.74, 0.72), 0.52 * daylight * mist);
        r.sky = r.sky.mix(&r.fog, 0.44 * mist);
    }
    if rain > 0. {
        r.sun = r.sun.mix(&night.mix(&Color::srgb(0.84, 0.89, 0.97), daylight), rain);
        r.sky = r.sky.mix(&Color::srgb(0.43, 0.51, 0.61), daylight * rain);
        r.ambient = r.ambient.mix(&Color::srgb(0.44, 0.53, 0.82).mix(&Color::srgb(0.72, 0.78, 0.88), daylight), rain);
        r.fog = r.fog.mix(&Color::srgb(0.39, 0.46, 0.57), daylight * rain);
    }
    r
}

pub(in crate::production_voxel_renderer) fn smooth(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(in crate::production_voxel_renderer) fn world_climate(world: &World) -> Option<IslandClimate> {
    {
        match world.get_non_send::<BrainRuntime>() {
            Some(rt) => rt.runtime.world().island_climate(),
            None => world.get_resource::<crate::bevy_shell::LastCommittedIslandClimate>().and_then(|c| c.0),
        }
    }
}

fn unit(index: usize, axis: u32) -> f32 {
    (((index as u32 + 1).wrapping_mul(0x9e37_79b9).rotate_left(axis).wrapping_mul(0x85eb_ca6b)) >> 8) as f32
        / 16_777_216.
}

fn halo_texture() -> Image {
    use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
    const SIZE: u32 = 32;
    let mut px = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let r =
                ((Vec2::new(x as f32, y as f32) + Vec2::splat(0.5)) * (2. / SIZE as f32) - Vec2::ONE).length_squared();
            px.extend_from_slice(&[255, 190, 67, ((-5.5 * r).exp() * (1. - r).max(0.) * 148.) as u8]);
        }
    }
    Image::new(
        Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        TextureDimension::D2,
        px,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

pub(super) fn spawn_particles(world: &mut World, surface: &alife_world::TerrainSurface) {
    rain::spawn(world, surface);
    let (fly_mesh, halo_mesh) = {
        let mut m = world.resource_mut::<Assets<Mesh>>();
        (m.add(Sphere::new(0.028).mesh().uv(8, 4)), m.add(Rectangle::new(0.53, 0.53)))
    };
    let halo_img = world.resource_mut::<Assets<Image>>().add(halo_texture());
    let (fly, halo) = {
        let mut mats = world.resource_mut::<Assets<StandardMaterial>>();
        (
            mats.add(StandardMaterial {
                base_color: Color::srgb(1.0, 0.85, 0.48),
                emissive: LinearRgba::rgb(9.0, 4.3, 0.55),
                fog_enabled: false,
                ..default()
            }),
            mats.add(StandardMaterial {
                base_color_texture: Some(halo_img),
                alpha_mode: AlphaMode::Add,
                unlit: true,
                fog_enabled: false,
                cull_mode: None,
                ..default()
            }),
        )
    };
    for (patch, (px, pz, ext)) in
        [(NURSERY_CENTER.x, NURSERY_CENTER.z, 14.), (68., 180., 9.), (26., 145., 13.), (33., 219., 13.)]
            .into_iter()
            .enumerate()
    {
        for off in 0..22 {
            let i = patch * 22 + off;
            let (x, z) = (px + (unit(i, 5) - 0.5) * ext * 2., pz + (unit(i, 13) - 0.5) * ext * 2.);
            let center = Vec3::new(x, surface.height(x, z).unwrap_or(0.) + 0.4 + unit(i, 22) * 2.1, z);
            for (mesh, mat, is_halo) in [(&fly_mesh, &fly, false), (&halo_mesh, &halo, true)] {
                world.spawn((
                    Firefly { index: i, center, halo: is_halo },
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    NotShadowCaster,
                    bevy::picking::Pickable::IGNORE,
                    RuntimeSceneRoot,
                ));
            }
        }
    }
}

pub(in crate::production_voxel_renderer) fn sync(world: &mut World, mut fireflies_active: Local<bool>) {
    let Some(climate) = world_climate(world) else { return };
    let Some((surface, follow_focus)) =
        world.get_resource::<IslandAssets>().map(|a| (a.surface.clone(), a.follow_focus))
    else {
        return;
    };
    let target = WeatherBlend::target(climate.weather);
    let delta = world.resource::<Time>().delta_secs();
    let mut blend = world.get_resource_or_insert_with(|| target);
    let weather = blend.advance(target, delta);
    blend.set_if_neq(weather);
    let light = lighting(climate.tick_of_day, weather);
    materials::sync(
        world,
        climate.tick_of_day,
        Vec2::new(weather.rain(), weather.mist()),
        light.sky,
        light.sun,
        light.position,
    );
    let raining = climate.weather == IslandWeather::Rain;
    let cam = world
        .query_filtered::<(Entity, &Camera, &AmbientLight, &DistanceFog), (With<VoxelCamera>, Without<CameraBaseline>)>(
        )
        .iter(world)
        .next()
        .map(|(e, c, a, f)| (e, CameraBaseline(c.clear_color, a.clone(), f.clone())));
    if let Some((e, base)) = cam {
        let mut em = world.entity_mut(e);
        em.insert(base);
        materials::enable_hdr(&mut em);
    }
    let gfx = world.get_resource::<super::super::settings_runtime::GraphicsQualityRuntime>();
    let mut optics = illumination::IslandLight::new(
        gfx.map_or(0.65, |g| g.ao_strength),
        gfx.is_none_or(|g| g.contact_shadows_enabled),
        light.lux,
        weather.rain(),
        world.get_resource::<water_surface::BakedWater>(),
    );
    let (fog_tier, effects_tier) = gfx.map_or((Q::Medium, Q::High), |g| (g.atmospheric_fog, g.effects_quality));
    let strength = match (fog_tier, effects_tier) {
        (Q::High, Q::High) => 1.,
        (Q::High | Q::Medium, Q::Medium | Q::High) => 0.6,
        _ => 0.,
    };
    let humidity = (weather.mist() + 0.38 * weather.rain()).min(1.);
    optics.mist = Vec4::new(strength, humidity, world.resource::<Time>().elapsed_secs() * 0.07, light.daylight);
    optics.shafts = light
        .position
        .normalize()
        .extend(strength * light.daylight * (1. - weather.rain()) * (0.64 + 0.36 * weather.mist()));
    for mut setting in world.query::<&mut illumination::IslandLight>().iter_mut(world) {
        setting.set_if_neq(optics);
    }
    let fog_scale = match fog_tier {
        Q::Off => 0.0_f32,
        Q::Low => 0.45,
        Q::Medium => 1.0,
        Q::High => 1.30,
    };
    let (mut focus, mut span, mut near_shadows, mut view) = (Vec3::ZERO, 38., false, None);
    for (pose, proj, mut cam, mut amb, mut fog) in world.query_filtered::<(&Transform, &Projection, &mut Camera, &mut AmbientLight, &mut DistanceFog), With<VoxelCamera>>().iter_mut(world) {
        focus = follow_focus.unwrap_or_else(|| island_detail_focus(pose, proj, &surface));
        let h = view_height(proj);
        near_shadows = h < 240.;
        view = Some(*pose);
        span = if matches!(proj, Projection::Perspective(_)) { 18. } else { (h * 0.9).clamp(13., 56.) };
        if !matches!(cam.clear_color, ClearColorConfig::Custom(c) if c == light.sky) { cam.clear_color = ClearColorConfig::Custom(light.sky); }
        if amb.color != light.ambient || amb.brightness != light.fill { (amb.color, amb.brightness) = (light.ambient, light.fill); }
        let color = light.fog.with_alpha((light.haze * fog_scale).clamp(0.0, 1.0));
        let scatter = Color::srgba(1., 0.94, 0.84, light.scattering * fog_scale.min(1.));
        let density = light.density * (-focus.y.max(0.) / 95.).exp() * fog_distance_scale(pose.translation.distance(focus), matches!(proj, Projection::Orthographic(_)).then_some(h)) * fog_scale;
        if fog.color != color || fog.directional_light_color != scatter || !matches!(fog.falloff, FogFalloff::ExponentialSquared { density: o } if o == density) {
            (fog.color, fog.directional_light_color, fog.falloff) = (color, scatter, FogFalloff::ExponentialSquared { density });
        }
    }
    for (mut dl, mut pose, sun) in world.query::<(&mut DirectionalLight, &mut Transform, &TerrainSun)>().iter_mut(world)
    {
        let shadows = sun.enabled && near_shadows && weather.rain() < 0.96;
        if dl.color != light.sun || dl.illuminance != light.lux || dl.shadow_maps_enabled != shadows {
            (dl.color, dl.illuminance, dl.shadow_maps_enabled) = (light.sun, light.lux, shadows);
        }
        let rot = Transform::from_translation(light.position).looking_at(Vec3::ZERO, Vec3::Y).rotation;
        if pose.rotation != rot {
            pose.rotation = rot;
        }
    }
    sunlight(world, strength >= 1. && near_shadows, focus, light.fog, humidity);
    if let Some(camera) = view {
        sanctuary_render::update(world, focus, camera, raining);
    }
    let cam_rot = view.map_or(Quat::IDENTITY, |c| c.rotation);
    foliage::sync(world, focus, &surface, climate.weather, light.daylight, light.position);
    let elapsed = world.resource::<Time>().elapsed_secs();
    world.resource_scope(|world, mut island: Mut<IslandAssets>| {
        if !island.terrain_roughness.is_empty() && island.wet != raining {
            let mut mats = world.resource_mut::<Assets<StandardMaterial>>();
            for (h, dry) in &island.terrain_roughness {
                if let Some(mut m) = mats.get_mut(h) {
                    m.perceptual_roughness = if raining { (dry * 0.65).max(0.34) } else { *dry };
                }
            }
            island.wet = raining;
        }
    });
    let evening = matches!(climate.phase(), DayPhase::Dusk | DayPhase::Night);
    sanctuary_render::animate_hearth(world, climate, focus, elapsed, effects_tier);
    rain::sync(world, focus, span, raining, effects_tier);
    let pollen = !evening && !raining && matches!(effects_tier, Q::Medium | Q::High) && light.daylight > 0.18;
    if pollen || evening || *fireflies_active {
        let mut any_visible = false;
        for (&Firefly { index: i, center, halo }, mut pose, mut vis) in
            world.query::<(&Firefly, &mut Transform, &mut Visibility)>().iter_mut(world)
        {
            let allowed = match effects_tier {
                Q::Off => false,
                Q::Low => i % 4 == 0,
                Q::Medium => i % 2 == 0,
                Q::High => true,
            };
            let distance = center.distance(focus);
            let dust = pollen && halo && i % 3 != 1;
            let active = allowed && ((evening && distance < 95.) || (dust && distance < 26.));
            if active {
                any_visible = true;
                let ph = elapsed * (0.66 + unit(i, 12) * 0.55) + i as f32 * 2.4;
                pose.translation = center
                    + Vec3::new(ph.sin(), (ph * 0.51).sin() * 0.58, ph.cos()) * 1.1
                    + if halo { cam_rot * Vec3::Z * 0.043 } else { Vec3::ZERO };
                if halo {
                    pose.rotation = cam_rot;
                }
                let pulse = 0.5 + 0.5 * (ph + 0.7 * (ph * 0.27).sin()).cos();
                if dust {
                    pose.translation =
                        center + Vec3::new((ph * 0.29).sin() * 1.2, (ph * 0.31).cos() * 0.56, (ph * 0.41).sin() * 0.69);
                    pose.scale = Vec3::splat(
                        0.18 * pulse * (1. - smooth(12., 26., distance)) * smooth(0.18, 0.65, light.daylight),
                    );
                } else {
                    pose.scale = Vec3::splat((0.23 + 0.82 * pulse) * (1. - smooth(72., 95., distance)));
                }
            }
            vis.set_if_neq(if active { Visibility::Inherited } else { Visibility::Hidden });
        }
        *fireflies_active = any_visible;
    }
}
