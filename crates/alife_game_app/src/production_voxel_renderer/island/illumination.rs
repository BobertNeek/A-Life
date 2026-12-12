//! Local occlusion and daylight response for the island camera. Read the
//! opaque depth already produced by the main pass, without drawing a prepass.
use bevy::{
    core_pipeline::{
        core_3d::graph::{Core3d, Node3d},
        FullscreenShader,
    },
    ecs::query::QueryItem,
    prelude::*,
    render::{
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        render_graph::{
            NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
        },
        render_resource::{
            binding_types::{
                texture_2d, texture_depth_2d, texture_depth_2d_multisampled, uniform_buffer,
            },
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            CachedRenderPipelineId, ColorTargetState, ColorWrites, FragmentState, Operations,
            PipelineCache, RenderPassColorAttachment, RenderPassDescriptor,
            RenderPipelineDescriptor, ShaderStages, ShaderType, TextureSampleType, TextureUsages,
        },
        renderer::RenderContext,
        view::{ViewDepthTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
        RenderApp, RenderStartup,
    },
};

#[derive(Component, Copy, Clone, Default, PartialEq, ExtractComponent, ShaderType)]
pub(super) struct IslandLight {
    // Ambient occlusion, contact shadows, strength of the sun, precipitation.
    tuning: Vec4,
}

impl IslandLight {
    pub(super) fn new(ao: f32, contact: bool, lux: f32, raining: bool) -> Self {
        Self {
            tuning: Vec4::new(
                ao.clamp(0., 1.),
                u8::from(contact) as f32,
                ((lux - 3300.) / 9500.).clamp(0., 1.),
                u8::from(raining) as f32,
            ),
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
    app.add_plugins((
        ExtractComponentPlugin::<IslandLight>::default(),
        UniformComponentPlugin::<IslandLight>::default(),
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
        // Flip the HDR target only once the pipeline and all bindings exist.
        let post = view.post_process_write();
        let bindings = context.render_device().create_bind_group(
            "Island light",
            &cache.get_bind_group_layout(&variant.layout),
            &BindGroupEntries::sequential((post.source, depth.view(), view_data, settings)),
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
