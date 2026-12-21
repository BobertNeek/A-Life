//! One transparent draw per furry surface on direct-draw views. The upper
//! bits of the first instance retain Bevy's per-mesh buffer offset. Five
//! low bits select layers from the inside out. No expanded vertex buffers.
use bevy::{
    core_pipeline::core_3d::Transparent3d,
    ecs::{
        query::ROQueryItem,
        system::{lifetimeless::SRes, SystemParamItem},
    },
    pbr::{DrawMesh, SetMaterialBindGroup, SetMeshBindGroup, SetMeshViewBindGroup, SetMeshViewBindingArrayBindGroup},
    prelude::*,
    render::{
        render_phase::{
            AddRenderCommand, DrawFunctions, PhaseItemExtraIndex, RenderCommand, RenderCommandResult, SetItemPipeline,
            TrackedRenderPass, ViewSortedRenderPhases,
        },
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::collections::HashMap;

#[derive(Component)]
pub(super) struct Layers(pub u32);

#[derive(Resource, Default)]
struct Batches(HashMap<Entity, u32>);

type DrawCoat = (
    SetItemPipeline,
    SetMeshViewBindGroup<0>,
    SetMeshViewBindingArrayBindGroup<1>,
    SetMeshBindGroup<2>,
    SetMaterialBindGroup<3>,
    DrawLayers,
);

pub(super) fn install(app: &mut App) {
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        render
            .init_resource::<Batches>()
            .add_render_command::<Transparent3d, DrawCoat>()
            .add_systems(ExtractSchedule, extract)
            .add_systems(Render, route.in_set(RenderSystems::PhaseSort));
    }
}

fn extract(mut batches: ResMut<Batches>, coats: Extract<Query<(Entity, &Layers)>>) {
    batches.0.clear();
    batches.0.extend(coats.iter().map(|(e, c)| (e, c.0)));
}

fn route(
    mut phases: ResMut<ViewSortedRenderPhases<Transparent3d>>,
    functions: Res<DrawFunctions<Transparent3d>>,
    batches: Res<Batches>,
) {
    if batches.0.is_empty() {
        return;
    }
    let id = functions.read().id::<DrawCoat>();
    for phase in phases.values_mut() {
        for item in phase.items.values_mut() {
            if batches.0.contains_key(&item.entity.1.id()) {
                item.draw_function = id;
            }
        }
    }
}

struct DrawLayers;
impl RenderCommand<Transparent3d> for DrawLayers {
    type Param = (<DrawMesh as RenderCommand<Transparent3d>>::Param, SRes<Batches>);
    type ViewQuery = <DrawMesh as RenderCommand<Transparent3d>>::ViewQuery;
    type ItemQuery = ();
    fn render<'w>(
        item: &Transparent3d,
        view: ROQueryItem<Self::ViewQuery>,
        query: Option<()>,
        (params, batches): SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(&n) = batches.0.get(&item.entity.1.id()) else { return RenderCommandResult::Skip };
        if matches!(item.extra_index, PhaseItemExtraIndex::IndirectParametersIndex { .. }) {
            return RenderCommandResult::Skip;
        }
        // Don't widen the phase's own batch_range. Bevy also uses its length
        // to skip coalesced items while iterating the transparent phase.
        // Five low bits carry the layer index; the offset must survive the shift.
        debug_assert!(n <= 32, "fur shell layer count {n} exceeds the 5-bit instance field");
        debug_assert!(item.batch_range.start < 1 << 27, "mesh instance offset overflows the layer shift");
        let start = item.batch_range.start << 5;
        let instanced = Transparent3d {
            sorting_info: item.sorting_info,
            distance: item.distance,
            pipeline: item.pipeline,
            entity: item.entity,
            draw_function: item.draw_function,
            batch_range: start..start + n,
            extra_index: item.extra_index.clone(),
            indexed: item.indexed,
        };
        DrawMesh::render(&instanced, view, query, params, pass)
    }
}
