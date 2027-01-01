//! Island light sources and camera response. Reuse the main pass's opaque depth.
use super::super::live_food_projection::LanternLight;
use super::water_surface::BakedWater;
use bevy::{
    core_pipeline::{schedule::Core3d, Core3dSystems, FullscreenShader},
    prelude::*,
    render::{
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin, UniformComponentPlugin,
        },
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::RenderAssets,
        render_resource::{
            binding_types::{sampler, texture_2d, texture_depth_2d, texture_depth_2d_multisampled, uniform_buffer},
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, CachedRenderPipelineId,
            ColorTargetState, ColorWrites, FragmentState, Operations, PipelineCache, RenderPassColorAttachment,
            RenderPassDescriptor, RenderPipelineDescriptor, SamplerBindingType, ShaderStages, ShaderType,
            TextureSampleType, TextureUsages,
        },
        renderer::{RenderContext, ViewQuery},
        texture::{FallbackImageZero, GpuImage},
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
        RenderApp, RenderStartup,
    },
};

#[derive(Component, Copy, Clone, Default, PartialEq, ExtractComponent, ShaderType)]
#[extract_app(RenderApp)]
pub(super) struct IslandLight {
    tuning: Vec4,
    water_uv: Vec4,
    pub(super) shafts: Vec4,
    pub(super) mist: Vec4,
}

#[derive(Resource)]
struct WaterMask(AssetId<Image>);

impl ExtractResource<RenderApp> for WaterMask {
    type Source = BakedWater;
    fn extract_resource(water: &Self::Source) -> Self {
        Self(water.contact_image.id())
    }
}

impl IslandLight {
    pub(super) fn new(ao: f32, contact: bool, lux: f32, rain: f32, water: Option<&BakedWater>) -> Self {
        Self {
            tuning: Vec4::new(
                ao.clamp(0., 1.),
                u8::from(contact) as f32,
                ((lux - 3300.) / 9500.).clamp(0., 1.),
                rain.clamp(0., 1.),
            ),
            shafts: Vec4::ZERO,
            mist: Vec4::ZERO,
            water_uv: water.map_or(Vec4::ZERO, |w| w.contact_uv),
        }
    }
}

#[derive(Component)]
struct AddedDepthBinding;

pub(super) fn enable(camera: &mut EntityWorldMut) {
    if let Some(mut lens) = camera.get_mut::<Camera3d>() {
        let flags = TextureUsages::from(lens.depth_texture_usages);
        if !flags.contains(TextureUsages::TEXTURE_BINDING) {
            lens.depth_texture_usages = (flags | TextureUsages::TEXTURE_BINDING).into();
            camera.insert(AddedDepthBinding);
        }
        camera.insert(IslandLight::default());
    }
}

pub(super) fn disable(camera: &mut EntityWorldMut) {
    if camera.contains::<AddedDepthBinding>() {
        if let Some(mut lens) = camera.get_mut::<Camera3d>() {
            lens.depth_texture_usages =
                (TextureUsages::from(lens.depth_texture_usages) - TextureUsages::TEXTURE_BINDING).into();
        }
        camera.remove::<AddedDepthBinding>();
    }
    camera.remove::<IslandLight>();
}

pub(super) fn install(app: &mut App) {
    app.add_systems(
        PostUpdate,
        (nursery_lights, workshop_lights)
            .chain()
            .after(super::atmosphere::sync)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_plugins((
        ExtractComponentPlugin::<IslandLight>::default(),
        UniformComponentPlugin::<IslandLight>::default(),
        ExtractResourcePlugin::<WaterMask>::default(),
    ));
    let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
    render
        .add_systems(RenderStartup, prepare)
        .add_systems(Core3d, island_light_pass.after(Core3dSystems::MainPass).before(Core3dSystems::EarlyPostProcess));
}

#[derive(Component)]
struct WorkshopGlow;

// Keep a small pool for the nearest finished workshops. Re-evaluate the
// threshold after moves, terrain edits, demolition, and dusk.
fn workshop_lights(
    time: Res<Time>,
    gfx: Option<Res<super::super::settings_runtime::GraphicsQualityRuntime>>,
    mut initial: Local<Option<std::sync::Arc<alife_world::Village>>>,
    mut commands: Commands,
    runtime: Option<NonSend<super::super::BrainRuntime>>,
    cached: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    dressing: Option<Res<super::sanctuary_render::Dressing>>,
    terrain: Option<Res<super::super::creature_grounding::SelectedTerrain>>,
    cameras: Query<&Transform, (With<super::super::VoxelCamera>, Without<WorkshopGlow>)>,
    mut lamps: Query<(&mut PointLight, &mut Transform, &mut Visibility), With<WorkshopGlow>>,
) {
    let night = read_climate(runtime.as_deref(), cached.as_deref()).map_or(0., |c| night_weight(c.tick_of_day));
    let mut sources = Vec::new();
    if dressing.is_none() {
        *initial = None;
    }
    if dressing.as_ref().is_some_and(|d| d.village.is_none()) && initial.is_none() {
        *initial = runtime.as_ref().map(|r| r.runtime.world().village_snapshot());
    }
    let shadows = gfx.as_ref().is_some_and(|g| {
        matches!(g.effects_quality, crate::player_settings::QualityLevelWithOff::High) && g.contact_shadows_enabled
    });
    if let (Some(v), Some(t), Some(cam)) =
        (dressing.as_ref().and_then(|d| d.village.as_ref().or(initial.as_ref())), terrain, cameras.iter().next())
    {
        if night > 0. {
            let focus = super::focus_on_surface(cam, t.0.surface());
            for (id, p) in &v.pieces {
                if !matches!(p.kind.as_str(), "studio" | "egg_incubator_cradle" | "lineage_shrine")
                    || v.forming.contains_key(id)
                {
                    continue;
                }
                let Some(y) = t.0.surface().bed_height(p.x, p.z) else { continue };
                let pos = Vec3::new(p.x, y + 1.32 * p.scale, p.z)
                    + Quat::from_rotation_y(p.yaw) * Vec3::Z * p.extent()[1] * 0.9;
                let d = focus.distance(pos);
                if d < 38. {
                    sources.push((d, pos, p.kind == "egg_incubator_cradle"));
                }
            }
            sources.sort_by(|a, b| a.0.total_cmp(&b.0));
            sources.truncate(4);
        }
    }
    let mut active = lamps.iter_mut();
    for (i, (dist, pos, kiln)) in sources.into_iter().enumerate() {
        let phase = time.elapsed_secs() * 2.8 + pos.x * 0.5 + pos.z;
        let flicker = 1. + 0.045 * phase.sin() + 0.024 * (phase * 2.67).sin();
        let power = night * (1. - super::atmosphere::smooth(24., 38., dist));
        let light = PointLight {
            color: if kiln { Color::srgb(1., 0.39, 0.13) } else { Color::srgb(1., 0.64, 0.30) },
            intensity: power * flicker * if kiln { 5400. } else { 4100. },
            range: if kiln { 7.4 } else { 6.6 },
            radius: 0.38,
            shadow_maps_enabled: shadows && i == 0 && dist < 18.,
            ..default()
        };
        let pose = Transform::from_translation(pos);
        if let Some((mut old, mut tf, mut vis)) = active.next() {
            old.range = light.range;
            old.shadow_maps_enabled = light.shadow_maps_enabled;
            old.color = light.color;
            old.intensity = light.intensity;
            tf.set_if_neq(pose);
            vis.set_if_neq(Visibility::Inherited);
        } else {
            commands.spawn((WorkshopGlow, light, pose, super::RuntimeSceneRoot));
        }
    }
    for (mut l, _, mut vis) in active {
        l.shadow_maps_enabled = false;
        l.intensity = 0.;
        vis.set_if_neq(Visibility::Hidden);
    }
}

fn night_weight(tick: u32) -> f32 {
    let orbit = tick as f32 / alife_world::ISLAND_DAY_TICKS as f32 - 0.25;
    1. - super::atmosphere::smooth(-0.15, 0.38, (orbit * std::f32::consts::TAU).sin())
}

fn read_climate(
    runtime: Option<&super::super::BrainRuntime>,
    cached: Option<&crate::bevy_shell::LastCommittedIslandClimate>,
) -> Option<alife_world::IslandClimate> {
    match runtime {
        Some(rt) => rt.runtime.world().island_climate(),
        None => cached.and_then(|c| c.0),
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn nursery_lights(
    runtime: Option<NonSend<super::super::BrainRuntime>>,
    cached_climate: Option<Res<crate::bevy_shell::LastCommittedIslandClimate>>,
    time: Res<Time>,
    dressing: Option<Res<super::sanctuary_render::Dressing>>,
    cameras: Query<
        &Transform,
        (With<super::super::VoxelCamera>, Without<PointLight>, Without<super::sanctuary_render::PavilionBounce>),
    >,
    mut lights: Query<
        (Entity, Option<&Name>, Has<LanternLight>, &mut PointLight, &mut Transform, &mut Visibility),
        Without<super::sanctuary_render::PavilionBounce>,
    >,
    mut fill: Query<(&mut SpotLight, &mut Visibility), With<super::sanctuary_render::PavilionBounce>>,
    mut hearth: Local<Option<(Entity, Vec3)>>,
) {
    let climate = read_climate(runtime.as_deref(), cached_climate.as_deref());

    let Some(climate) = climate else { return };
    let has_hearth = dressing
        .as_deref()
        .and_then(|d| d.village.as_ref())
        .is_none_or(|v| v.pieces.iter().any(|(id, p)| p.kind == "hearth_pavilion" && !v.forming.contains_key(id)));
    let night = night_weight(climate.tick_of_day);
    let power = if has_hearth { 19_000. * super::atmosphere::smooth(0.82, 1., night) } else { 0. };
    for (mut light, mut vis) in &mut fill {
        if light.intensity != power {
            light.intensity = power;
        }
        vis.set_if_neq(if power > 0. { Visibility::Inherited } else { Visibility::Hidden });
    }
    let camera_pos = cameras.iter().next().map(|t| t.translation);
    let t = time.elapsed_secs();
    for (id, name, lantern, mut light, mut pose, mut vis) in &mut lights {
        if lantern {
            if night == 0. {
                if light.intensity != 0. {
                    light.intensity = 0.;
                }
                vis.set_if_neq(Visibility::Hidden);
                continue;
            }
            let wick = 0.036 * (3.1 * t + 0.6 * (1.7 * t).sin()).sin() + 0.019 * (10.7 * t).sin();
            (light.intensity, light.color, light.radius, light.range) =
                (4_600. * night * (1. + wick), Color::srgb(1., 0.67 + 0.24 * wick, 0.33), 0.16, 7.5);
            vis.set_if_neq(Visibility::Inherited);
        } else if name.is_some_and(|n| n.as_str() == "Pavilion firelight") {
            let origin = match *hearth {
                Some((o, p)) if o == id => p,
                _ => {
                    *hearth = Some((id, pose.translation));
                    pose.translation
                }
            };
            if !has_hearth {
                if light.intensity != 0. {
                    light.intensity = 0.;
                }
                if light.shadow_maps_enabled {
                    light.shadow_maps_enabled = false;
                }
                vis.set_if_neq(Visibility::Hidden);
                continue;
            }
            let src = origin + Vec3::new(0., -0.055, -0.08) * night;
            if pose.translation != src {
                pose.translation = src;
            }
            let day = if climate.weather == alife_world::IslandWeather::Rain { 14_000. } else { 19_000. };
            let pulse = 0.085 * (11.3 * t).sin() + 0.055 * (20.7 * t).sin();
            light.intensity = (day + (12_400. - day) * night) * (1. + pulse);
            light.color = Color::srgb(1., 0.54 + night * (0.055 + 0.18 * pulse), 0.18 + 0.05 * night);
            light.radius = 0.20 + 0.065 * night;
            let cast_shadows = camera_pos.is_none_or(|cam| cam.distance_squared(src) < 32.0 * 32.0);
            if light.shadow_maps_enabled != cast_shadows {
                light.shadow_maps_enabled = cast_shadows;
            }
            vis.set_if_neq(Visibility::Inherited);
        }
    }
}

struct Variant {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedRenderPipelineId,
}
#[derive(Resource)]
struct Pipelines([Variant; 2]);

fn prepare(
    mut commands: Commands,
    assets: Res<AssetServer>,
    fullscreen: Res<FullscreenShader>,
    cache: Res<PipelineCache>,
) {
    let shader = assets.load("shaders/island_light.wesl");
    let variants = [false, true].map(|msaa| {
        let layout = BindGroupLayoutDescriptor::new(
            "Island light",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    if msaa { texture_depth_2d_multisampled() } else { texture_depth_2d() },
                    uniform_buffer::<ViewUniform>(true),
                    uniform_buffer::<IslandLight>(true),
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    sampler(SamplerBindingType::Filtering),
                ),
            ),
        );
        let pipeline = cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("Island light".into()),
            layout: vec![layout.clone()],
            vertex: fullscreen.to_vertex_state(),
            fragment: Some(FragmentState {
                shader: shader.clone(),
                shader_defs: if msaa { vec!["ISLAND_MSAA".into()] } else { Vec::new() },
                targets: vec![Some(ColorTargetState {
                    format: bevy::render::render_resource::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        });
        Variant { layout, pipeline }
    });
    commands.insert_resource(Pipelines(variants));
}

fn island_light_pass(
    view: ViewQuery<(&ViewTarget, &ViewDepthStencilTexture, &ViewUniformOffset, &DynamicUniformIndex<IslandLight>)>,
    mut ctx: RenderContext,
    pipelines: Res<Pipelines>,
    cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    light_uniforms: Res<ComponentUniforms<IslandLight>>,
    (water, images, fallback): (Option<Res<WaterMask>>, Res<RenderAssets<GpuImage>>, Res<FallbackImageZero>),
) {
    let (view, depth, offset, index) = view.into_inner();
    if view.main_texture_format() != bevy::render::render_resource::TextureFormat::Rgba16Float
        || !depth.texture().usage().contains(TextureUsages::TEXTURE_BINDING)
    {
        return;
    }
    let variant = &pipelines.0[usize::from(depth.texture().sample_count() > 1)];
    let (Some(pipeline), Some(view_data), Some(settings)) = (
        cache.get_render_pipeline(variant.pipeline),
        view_uniforms.uniforms.binding(),
        light_uniforms.uniforms().binding(),
    ) else {
        return;
    };
    let mask = water.and_then(|id| images.get(id.0)).unwrap_or(&fallback);
    let Some(depth_view) = depth.attachment.depth_stencil_views().depth_only_view() else { return };
    let post = view.post_process_write();
    let bindings = ctx.render_device().create_bind_group(
        "Island light",
        &cache.get_bind_group_layout(&variant.layout),
        &BindGroupEntries::sequential((
            post.source,
            depth_view,
            view_data,
            settings,
            &mask.texture_view,
            &mask.sampler,
        )),
    );
    let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("Island light"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: post.destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        ..default()
    });
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &bindings, &[offset.offset, index.index()]);
    pass.draw(0..3, 0..1);
}
