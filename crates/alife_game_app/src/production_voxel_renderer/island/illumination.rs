//! Island light sources and camera response. Reuse the main pass's opaque depth.
use super::super::live_food_projection::LanternLight;
use super::water_surface::BakedWater;
use bevy::{
    core_pipeline::{
        core_3d::graph::{Core3d, Node3d},
        FullscreenShader,
    },
    ecs::query::{QueryItem, QueryState},
    prelude::*,
    render::{
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::RenderAssets,
        render_graph::{
            NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
        },
        render_resource::{
            binding_types::{
                sampler, texture_2d, texture_depth_2d, texture_depth_2d_multisampled,
                uniform_buffer,
            },
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, FragmentState, Operations,
            PipelineCache, RenderPassColorAttachment, RenderPassDescriptor,
            RenderPipelineDescriptor, SamplerBindingType, ShaderStages, ShaderType,
            TextureSampleType, TextureUsages,
        },
        renderer::RenderContext,
        texture::{FallbackImageZero, GpuImage},
        view::{ViewDepthTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
        RenderApp, RenderStartup,
    },
};

#[derive(Component, Copy, Clone, Default, PartialEq, ExtractComponent, ShaderType)]
pub(super) struct IslandLight {
    // Ambient occlusion, contact shadows, strength of the sun, precipitation.
    tuning: Vec4,
    water_uv: Vec4,
}

// Only extract the ID. BakedWater owns the image for the island's lifetime.
#[derive(Resource)]
struct WaterMask(AssetId<Image>);

impl ExtractResource for WaterMask {
    type Source = BakedWater;

    fn extract_resource(water: &Self::Source) -> Self {
        Self(water.contact_image.id())
    }
}

impl IslandLight {
    pub(super) fn new(
        ao: f32,
        contact: bool,
        lux: f32,
        rain: f32,
        water: Option<&BakedWater>,
    ) -> Self {
        Self {
            tuning: Vec4::new(
                ao.clamp(0., 1.),
                u8::from(contact) as f32,
                ((lux - 3300.) / 9500.).clamp(0., 1.),
                rain.clamp(0., 1.),
            ),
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
            let flags = TextureUsages::from(lens.depth_texture_usages);
            lens.depth_texture_usages = (flags - TextureUsages::TEXTURE_BINDING).into();
        }
        camera.remove::<AddedDepthBinding>();
    }
    camera.remove::<IslandLight>();
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct IslandPass;

pub(super) fn install(app: &mut App) {
    app.add_systems(
        PostUpdate,
        nursery_lights
            .after(super::atmosphere::sync)
            .before(bevy::transform::TransformSystems::Propagate),
    );
    app.add_plugins((
        ExtractComponentPlugin::<IslandLight>::default(),
        UniformComponentPlugin::<IslandLight>::default(),
        ExtractResourcePlugin::<WaterMask>::default(),
    ));
    let Some(render) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render
        .add_systems(RenderStartup, prepare)
        .add_render_graph_node::<ViewNodeRunner<LightNode>>(Core3d, IslandPass)
        .add_render_graph_edges(
            Core3d,
            (
                Node3d::EndMainPass,
                IslandPass,
                Node3d::StartMainPassPostProcessing,
            ),
        );
}

// Match the solar arc used by AmberGlass. Start lighting the ground as the
// glass warms and keep it lit through first light, without a phase switch.
fn night_weight(tick: u32) -> f32 {
    let orbit = tick as f32 / alife_world::ISLAND_DAY_TICKS as f32 - 0.25;
    1. - super::atmosphere::smooth(-0.15, 0.38, (orbit * std::f32::consts::TAU).sin())
}

type NurseryLights = QueryState<(
    Entity,
    Option<&'static Name>,
    Has<LanternLight>,
    &'static mut PointLight,
    &'static mut Transform,
)>;

type PavilionFill = QueryState<
    (&'static mut SpotLight, &'static mut Visibility),
    With<super::sanctuary_render::PavilionBounce>,
>;

// The world projection runs at simulation cadence. Resolve the nursery
// lights at render cadence so the hearth stays in step with island_flame.wgsl
// even while the tick worker owns the live world. Never accumulate gains.
fn nursery_lights(
    world: &mut World,
    lights: &mut NurseryLights,
    fill: &mut PavilionFill,
    mut hearth: Local<Option<(Entity, Vec3)>>,
) {
    let Some(climate) = super::atmosphere::world_climate(world) else {
        return;
    };
    let night = night_weight(climate.tick_of_day);
    // Keep the bounce steady as the fire flickers. Hide it outside deep twilight and night.
    let power = 19_000. * super::atmosphere::smooth(0.82, 1., night);
    for (mut light, mut visibility) in fill.iter_mut(world) {
        if light.intensity != power {
            light.intensity = power;
        }
        visibility.set_if_neq(if power > 0. {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    let t = world.resource::<Time>().elapsed_secs();
    for (id, name, lantern, mut light, mut pose) in lights.iter_mut(world) {
        if lantern {
            if night == 0. && light.intensity == 0. {
                continue;
            }
            // Keep the inherited AmberGlass centre (0.18, 0.965, 0) when carried.
            // The glass shields the wick from the faster open-fire fluctuations.
            let wick = 0.036 * (3.1 * t + 0.6 * (1.7 * t).sin()).sin() + 0.019 * (10.7 * t).sin();
            light.intensity = 4_600. * night * (1. + wick);
            light.color = Color::srgb(1., 0.67 + 0.24 * wick, 0.33);
            light.radius = 0.16;
            light.range = 7.5;
        } else if name.is_some_and(|name| name.as_str() == "Pavilion firelight") {
            // Keep the daytime position. At night pull the source closer to the
            // burning wood, still in front of the logs so light reaches the floor.
            let origin = match *hearth {
                Some((owner, origin)) if owner == id => origin,
                _ => {
                    *hearth = Some((id, pose.translation));
                    pose.translation
                }
            };
            let source = origin + Vec3::new(0., -0.055, -0.08) * night;
            if pose.translation != source {
                pose.translation = source;
            }
            let day = if climate.weather == alife_world::IslandWeather::Rain {
                14_000.
            } else {
                19_000.
            };
            let pulse = 0.085 * (11.3 * t).sin() + 0.055 * (20.7 * t).sin();
            light.intensity = (day + (12_400. - day) * night) * (1. + pulse);
            light.color = Color::srgb(
                1.,
                0.54 + night * (0.055 + 0.18 * pulse),
                0.18 + 0.05 * night,
            );
            light.radius = 0.20 + 0.065 * night;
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
    let shader = assets.load("shaders/island_light.wgsl");
    let variants = [false, true].map(|msaa| {
        let layout = BindGroupLayoutDescriptor::new(
            "Island light",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: false }),
                    if msaa {
                        texture_depth_2d_multisampled()
                    } else {
                        texture_depth_2d()
                    },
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
                shader_defs: if msaa {
                    vec!["ISLAND_MSAA".into()]
                } else {
                    Vec::new()
                },
                targets: vec![Some(ColorTargetState {
                    format: ViewTarget::TEXTURE_FORMAT_HDR,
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

#[derive(Default)]
struct LightNode;
impl ViewNode for LightNode {
    type ViewQuery = (
        &'static ViewTarget,
        &'static ViewDepthTexture,
        &'static ViewUniformOffset,
        &'static DynamicUniformIndex<IslandLight>,
    );
    fn run(
        &self,
        _: &mut RenderGraphContext,
        context: &mut RenderContext,
        (view, depth, offset, index): QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), NodeRunError> {
        if !view.is_hdr()
            || !depth
                .texture
                .usage()
                .contains(TextureUsages::TEXTURE_BINDING)
        {
            return Ok(());
        }
        let variant =
            &world.resource::<Pipelines>().0[usize::from(depth.texture.sample_count() > 1)];
        let cache = world.resource::<PipelineCache>();
        let (Some(pipeline), Some(view_data), Some(settings)) = (
            cache.get_render_pipeline(variant.pipeline),
            world.resource::<ViewUniforms>().uniforms.binding(),
            world
                .resource::<ComponentUniforms<IslandLight>>()
                .uniforms()
                .binding(),
        ) else {
            return Ok(());
        };
        let mask = world
            .get_resource::<WaterMask>()
            .and_then(|id| world.resource::<RenderAssets<GpuImage>>().get(id.0))
            .unwrap_or_else(|| world.resource::<FallbackImageZero>());
        // Flip the HDR target only once the pipeline and all bindings exist.
        let post = view.post_process_write();
        let bindings = context.render_device().create_bind_group(
            "Island light",
            &cache.get_bind_group_layout(&variant.layout),
            &BindGroupEntries::sequential((
                post.source,
                depth.view(),
                view_data,
                settings,
                &mask.texture_view,
                &mask.sampler,
            )),
        );
        let mut pass = context.begin_tracked_render_pass(RenderPassDescriptor {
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
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nursery_light_fades_without_a_phase_or_midnight_jump() {
        let ticks = alife_world::ISLAND_DAY_TICKS as u32;
        assert_eq!(night_weight(0), 1.);
        assert!(night_weight(14_400) > 0.75);
        assert!((6_800..13_200).all(|t| night_weight(t) == 0.));
        assert!(
            (0..ticks).all(|t| { (night_weight(t) - night_weight((t + 1) % ticks)).abs() < 0.001 })
        );
    }

    #[test]
    fn leaving_island_preserves_existing_depth_consumers() {
        let mut world = World::new();
        for flags in [
            TextureUsages::RENDER_ATTACHMENT,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        ] {
            let mut camera = world.spawn(Camera3d {
                depth_texture_usages: flags.into(),
                ..default()
            });
            enable(&mut camera);
            assert!(
                TextureUsages::from(camera.get::<Camera3d>().unwrap().depth_texture_usages)
                    .contains(TextureUsages::TEXTURE_BINDING)
            );
            disable(&mut camera);
            assert_eq!(
                TextureUsages::from(camera.get::<Camera3d>().unwrap().depth_texture_usages),
                flags
            );
            assert!(!camera.contains::<IslandLight>());
        }
    }
}

#[cfg(test)]
mod contact_light_tests {
    use super::*;

    #[test]
    fn absent_and_empty_water_disable_contacts_without_changing_the_old_uniform_prefix() {
        let mut images = Assets::<Image>::default();
        let mut water = BakedWater::new(alife_world::island_v2_terrain().surface());
        water.bake_contacts(&mut images);
        assert!(images.is_empty());
        let optics = |water: Option<&BakedWater>| IslandLight::new(0.65, true, 8050., 0.25, water);
        let absent = optics(None);
        assert_eq!(absent.water_uv, Vec4::ZERO);
        assert!(absent == optics(Some(&water)));
        water.contact_uv = Vec4::new(-47., 12., 0.125, 0.0625);
        water.contact_image = images.add(Image::default());
        let active = optics(Some(&water));
        assert_eq!(
            WaterMask::extract_resource(&water).0,
            water.contact_image.id()
        );
        assert_eq!(active.tuning, absent.tuning);
        let mut buffer =
            bevy::render::render_resource::encase::UniformBuffer::new(Vec::<u8>::new());
        buffer.write(&active).unwrap();
        let legacy = [0.65_f32, 1., 0.5, 0.25];
        let bytes = buffer.into_inner();
        assert_eq!(bytes.len(), 32);
        assert_eq!(&bytes[..16], &legacy.map(f32::to_le_bytes).concat());
        assert_eq!(
            &bytes[16..],
            &water.contact_uv.to_array().map(f32::to_le_bytes).concat()
        );
    }
}
