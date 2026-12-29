//! Let Bevy compile pipelines in the background while showing the opening artwork.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::core_3d::Opaque3d,
    ecs::system::{SystemParam, SystemState},
    material::{
        key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
        MaterialProperties,
    },
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        alpha_mode_pipeline_key, MeshPipelineKey, PreparedMaterial, RenderMaterialInstances, RenderMeshInstanceFlags,
        RenderMeshInstances, SpecializedMaterialPipelineCache, ViewKeyCache,
    },
    render::{
        erased_render_asset::ErasedRenderAssets,
        mesh::RenderMesh,
        render_asset::RenderAssets,
        render_phase::{BinnedRenderPhase, ViewBinnedRenderPhases},
        render_resource::{CachedPipelineState, CachedRenderPipelineId, PipelineCache},
        view::{Msaa, RenderVisibilityRanges, RetainedViewEntity},
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
    },
};
use std::{
    collections::HashSet,
    sync::{
        atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock,
    },
};

const STREAMING: u8 = 0;
const CHECK_DRAWS: u8 = 1;
const FINISHED: u8 = 2;
const CHECK_HIGH_SHADOWS: u8 = 3;
const CHECK_FINAL: u8 = 6;
const FADE: f32 = 0.45;
const STALL_TIMEOUT: f32 = 45.;
const UNSET_MS: u32 = u32::MAX;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AlternateWarmMode {
    #[default]
    None = 0,
    Standard = 1,
    HighShadows = 2,
}

impl AlternateWarmMode {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Standard,
            2 => Self::HighShadows,
            _ => Self::None,
        }
    }
}

fn check_stage_for_mode(mode: AlternateWarmMode) -> u8 {
    match mode {
        AlternateWarmMode::HighShadows => CHECK_HIGH_SHADOWS,
        AlternateWarmMode::Standard => CHECK_DRAWS,
        AlternateWarmMode::None => CHECK_FINAL,
    }
}

fn required_alternate_mode(stage: u8) -> AlternateWarmMode {
    match stage {
        CHECK_HIGH_SHADOWS => AlternateWarmMode::HighShadows,
        CHECK_DRAWS => AlternateWarmMode::Standard,
        _ => AlternateWarmMode::None,
    }
}

fn desired_alternate_mode_for(
    v2: bool,
    shadow_quality: Option<crate::player_settings::ShadowQuality>,
) -> AlternateWarmMode {
    if !v2 {
        return AlternateWarmMode::None;
    }
    if shadow_quality == Some(crate::player_settings::ShadowQuality::High) {
        AlternateWarmMode::HighShadows
    } else {
        AlternateWarmMode::Standard
    }
}

fn desired_alternate_mode(
    island: Option<&IslandAssets>,
    settings: Option<&crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>,
) -> AlternateWarmMode {
    desired_alternate_mode_for(island.is_some_and(|i| i.v2), settings.map(|s| s.applied.graphics.shadow_quality))
}

fn extract_opening_snapshot(raw_stage: Option<u8>, mode: AlternateWarmMode) -> (u8, AlternateWarmMode) {
    let Some(raw_stage) = raw_stage else {
        return (FINISHED, AlternateWarmMode::None);
    };
    if raw_stage == FINISHED {
        return (FINISHED, AlternateWarmMode::None);
    }
    let stage =
        if matches!(raw_stage, CHECK_DRAWS | CHECK_HIGH_SHADOWS) { check_stage_for_mode(mode) } else { raw_stage };
    (stage, mode)
}

fn alternate_view_key(primary: MeshPipelineKey, mode: AlternateWarmMode) -> Option<MeshPipelineKey> {
    if mode == AlternateWarmMode::None {
        return None;
    }
    let mask = MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE;
    let proj = primary & mask;
    if proj != MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC && proj != MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE {
        return None;
    }
    let mut alt = primary;
    alt.toggle(mask);
    if mode == AlternateWarmMode::HighShadows {
        alt.remove(MeshPipelineKey::SHADOW_FILTER_METHOD_RESERVED_BITS);
        if proj == MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE {
            alt.insert(MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN);
        }
    }
    Some(alt)
}

fn alternate_material_mesh_key(
    alt_view_key: MeshPipelineKey,
    mesh_key_bits: u64,
    properties: &MaterialProperties,
    lightmapped: bool,
    crossfading_visibility: bool,
    instance_flags: RenderMeshInstanceFlags,
) -> MeshPipelineKey {
    let mut mesh_pipeline_key_bits: MeshPipelineKey = properties.mesh_pipeline_key_bits.downcast();
    mesh_pipeline_key_bits
        .insert(alpha_mode_pipeline_key(properties.alpha_mode, &Msaa::from_samples(alt_view_key.msaa_samples())));
    let mut mesh_key = alt_view_key | MeshPipelineKey::from_bits_retain(mesh_key_bits) | mesh_pipeline_key_bits;
    if lightmapped {
        mesh_key |= MeshPipelineKey::LIGHTMAPPED;
    }
    if crossfading_visibility {
        mesh_key |= MeshPipelineKey::VISIBILITY_RANGE_DITHER;
    }
    if alt_view_key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS) {
        if instance_flags.contains(RenderMeshInstanceFlags::HAS_PREVIOUS_SKIN) {
            mesh_key |= MeshPipelineKey::HAS_PREVIOUS_SKIN;
        }
        if instance_flags.contains(RenderMeshInstanceFlags::HAS_PREVIOUS_MORPH) {
            mesh_key |= MeshPipelineKey::HAS_PREVIOUS_MORPH;
        }
    }
    mesh_key
}

fn check_mode_label(stage: u8) -> &'static str {
    match stage {
        CHECK_HIGH_SHADOWS => "high_shadows",
        CHECK_DRAWS => "draws",
        CHECK_FINAL => "direct_final",
        _ => "streaming",
    }
}

fn fmt_opt_seconds(seconds: Option<f32>) -> String {
    seconds.map_or_else(|| "na".to_owned(), |s| format!("{s:.3}"))
}

struct RenderStages {
    started: OnceLock<std::time::Instant>,
    primary_done_ms: AtomicU32,
    primary_frames: AtomicU32,
    primary_peak_wait: AtomicUsize,
    primary_compiled: AtomicUsize,
    final_done_ms: AtomicU32,
    final_frames: AtomicU32,
    final_peak_wait: AtomicUsize,
    final_compiled: AtomicUsize,
    alt_warmed: AtomicUsize,
}

impl RenderStages {
    fn new() -> Self {
        Self {
            started: OnceLock::new(),
            primary_done_ms: AtomicU32::new(UNSET_MS),
            primary_frames: AtomicU32::new(0),
            primary_peak_wait: AtomicUsize::new(0),
            primary_compiled: AtomicUsize::new(0),
            final_done_ms: AtomicU32::new(UNSET_MS),
            final_frames: AtomicU32::new(0),
            final_peak_wait: AtomicUsize::new(0),
            final_compiled: AtomicUsize::new(0),
            alt_warmed: AtomicUsize::new(0),
        }
    }

    fn mark_started(&self, started: std::time::Instant) {
        let _ = self.started.set(started);
    }

    fn elapsed_ms(&self) -> u32 {
        self.started.get().map_or(UNSET_MS, |t| {
            u32::try_from(t.elapsed().as_millis()).map_or(UNSET_MS - 1, |ms| ms.min(UNSET_MS - 1))
        })
    }

    fn primary_done(&self) -> bool {
        self.primary_done_ms.load(Ordering::Acquire) != UNSET_MS
    }

    fn record_frame(&self, stage: u8, total_waiting: usize, primary_waiting: usize) {
        self.final_frames.fetch_add(1, Ordering::Relaxed);
        self.final_peak_wait.fetch_max(total_waiting, Ordering::Relaxed);
        if stage != CHECK_FINAL && !self.primary_done() {
            self.primary_frames.fetch_add(1, Ordering::Relaxed);
            self.primary_peak_wait.fetch_max(primary_waiting, Ordering::Relaxed);
        }
    }

    fn record_primary_complete(&self, compiled_primary: usize) {
        let ms = self.elapsed_ms();
        self.primary_compiled.store(compiled_primary, Ordering::Relaxed);
        let _ = self.primary_done_ms.compare_exchange(UNSET_MS, ms, Ordering::Release, Ordering::Acquire);
    }

    fn record_final_complete(&self, compiled_total: usize, alt_warmed: usize) {
        let ms = self.elapsed_ms();
        self.final_compiled.store(compiled_total, Ordering::Relaxed);
        self.alt_warmed.store(alt_warmed, Ordering::Relaxed);
        self.final_done_ms.store(ms, Ordering::Release);
    }

    fn done_seconds(slot: &AtomicU32) -> Option<f32> {
        let ms = slot.load(Ordering::Acquire);
        (ms != UNSET_MS).then_some(ms as f32 / 1000.)
    }
}

#[derive(Default)]
struct StageTimings {
    first_frame_s: Option<f32>,
    terrain_s: Option<f32>,
    water_s: Option<f32>,
    dressing_s: Option<f32>,
    streaming_s: Option<f32>,
    streaming_frames: u32,
    streaming_compiled: usize,
    check_mode: &'static str,
}

impl StageTimings {
    fn observe_frame(&mut self, elapsed: f32, terrain_ready: bool, water_ready: bool, dressing_ready: bool) {
        self.first_frame_s.get_or_insert(elapsed);
        if terrain_ready {
            self.terrain_s.get_or_insert(elapsed);
        }
        if water_ready {
            self.water_s.get_or_insert(elapsed);
        }
        if dressing_ready {
            self.dressing_s.get_or_insert(elapsed);
        }
    }

    fn observe_streaming(&mut self, elapsed: f32, next_stage: u8, compiled: usize) {
        self.streaming_frames = self.streaming_frames.saturating_add(1);
        if next_stage != STREAMING && self.streaming_s.is_none() {
            self.streaming_s = Some(elapsed);
            self.streaming_compiled = compiled;
            self.check_mode = check_mode_label(next_stage);
        }
    }

    fn format_line(&self, fade_s: Option<f32>, render: Option<&RenderStages>) -> String {
        let mode = if self.check_mode.is_empty() { "streaming" } else { self.check_mode };
        let (
            primary_s,
            primary_frames,
            primary_peak_wait,
            primary_compiled,
            final_s,
            final_frames,
            final_peak_wait,
            final_compiled,
            alt_warmed,
        ) = match render {
            Some(r) => (
                RenderStages::done_seconds(&r.primary_done_ms),
                r.primary_frames.load(Ordering::Relaxed),
                r.primary_peak_wait.load(Ordering::Relaxed),
                r.primary_compiled.load(Ordering::Relaxed),
                RenderStages::done_seconds(&r.final_done_ms),
                r.final_frames.load(Ordering::Relaxed),
                r.final_peak_wait.load(Ordering::Relaxed),
                r.final_compiled.load(Ordering::Relaxed),
                r.alt_warmed.load(Ordering::Relaxed),
            ),
            None => (None, 0, 0, 0, None, 0, 0, 0, 0),
        };
        let first_frame = fmt_opt_seconds(self.first_frame_s);
        let terrain = fmt_opt_seconds(self.terrain_s);
        let water = fmt_opt_seconds(self.water_s);
        let dressing = fmt_opt_seconds(self.dressing_s);
        let streaming = fmt_opt_seconds(self.streaming_s);
        let streaming_frames = self.streaming_frames;
        let streaming_compiled = self.streaming_compiled;
        let primary = fmt_opt_seconds(primary_s);
        let final_done = fmt_opt_seconds(final_s);
        let fade = fmt_opt_seconds(fade_s);
        format!(
            "island_opening_stages mode={mode} first_frame_s={first_frame} terrain_s={terrain} water_s={water} \
             dressing_s={dressing} streaming_s={streaming} streaming_frames={streaming_frames} \
             streaming_compiled={streaming_compiled} primary_s={primary} primary_frames={primary_frames} \
             primary_peak_wait={primary_peak_wait} primary_compiled={primary_compiled} final_s={final_done} \
             final_frames={final_frames} final_peak_wait={final_peak_wait} final_compiled={final_compiled} \
             fade_s={fade} alt_warmed={alt_warmed}"
        )
    }
}

#[derive(Clone, Resource, Deref)]
pub(in crate::production_voxel_renderer) struct Opening(Arc<OpeningState>);

pub(in crate::production_voxel_renderer) struct OpeningState {
    stage: AtomicU8,
    alternate_mode: AtomicU8,
    compiled: AtomicUsize,
    render_stages: Option<RenderStages>,
    illustration: Handle<Image>,
    _blit: Handle<bevy::shader::Shader>,
}

impl Opening {
    pub(super) fn is_streaming(&self) -> bool {
        self.stage.load(Ordering::Acquire) == STREAMING
    }

    fn alternate_mode(&self) -> AlternateWarmMode {
        AlternateWarmMode::from_u8(self.alternate_mode.load(Ordering::Acquire))
    }

    fn set_alternate_mode(&self, mode: AlternateWarmMode) {
        self.alternate_mode.store(mode as u8, Ordering::Release);
    }

    #[cfg(test)]
    pub(super) fn for_test(streaming: bool) -> Self {
        Self(Arc::new(OpeningState {
            stage: AtomicU8::new(if streaming { STREAMING } else { FINISHED }),
            alternate_mode: AtomicU8::new(AlternateWarmMode::None as u8),
            compiled: AtomicUsize::new(0),
            render_stages: None,
            illustration: Handle::default(),
            _blit: Handle::default(),
        }))
    }
}

#[derive(Component)]
struct Illustration;
#[derive(Component, Clone, Copy, PartialEq, Eq, Debug)]
struct Caption {
    phase: &'static str,
    seconds: u32,
}

impl Caption {
    fn label(self) -> String {
        if self.seconds < 3 {
            format!("{}    •    Shift to skip", self.phase)
        } else {
            format!("{}    •    {} s    •    Shift to skip", self.phase, self.seconds)
        }
    }
}

type AlternateWarmToken = (RetainedViewEntity, MeshPipelineKey, CachedRenderPipelineId);

#[derive(Resource, Default)]
struct AlternateWarmState {
    warmed: HashSet<AlternateWarmToken>,
    primary_pipelines: HashSet<usize>,
    alternate_pipelines: HashSet<usize>,
    checked_views: HashSet<RetainedViewEntity>,
    has_unchecked_specialized_views: bool,
    extracted_stage: Option<u8>,
    extracted_mode: Option<AlternateWarmMode>,
    last_mode: AlternateWarmMode,
    queued_this_frame: usize,
}

impl AlternateWarmState {
    fn reset_gpu_cache(&mut self) {
        self.warmed.clear();
        self.primary_pipelines.clear();
        self.alternate_pipelines.clear();
        self.checked_views.clear();
        self.has_unchecked_specialized_views = false;
        self.last_mode = AlternateWarmMode::None;
        self.queued_this_frame = 0;
    }

    fn active_stage(&self, state: &Opening) -> u8 {
        let live = state.stage.load(Ordering::Acquire);
        if live == FINISHED {
            FINISHED
        } else {
            self.extracted_stage.unwrap_or(live)
        }
    }

    fn active_mode(&self, state: &Opening) -> AlternateWarmMode {
        self.extracted_mode.unwrap_or_else(|| state.alternate_mode())
    }

    fn is_ready_for(&self, required: AlternateWarmMode) -> bool {
        required == AlternateWarmMode::None
            || (self.last_mode == required
                && self.queued_this_frame == 0
                && !self.checked_views.is_empty()
                && !self.has_unchecked_specialized_views)
    }
}

struct AlternateWorkItem {
    view: RetainedViewEntity,
    alt_view_key: MeshPipelineKey,
    primary_pipeline: CachedRenderPipelineId,
    key: ErasedMaterialPipelineKey,
    layout: MeshVertexBufferLayoutRef,
    properties: Arc<MaterialProperties>,
}

#[derive(SystemParam)]
struct WarmAlternateParam<'w> {
    state: Res<'w, Opening>,
    warm: ResMut<'w, AlternateWarmState>,
    view_keys: Res<'w, ViewKeyCache>,
    specialized: Res<'w, SpecializedMaterialPipelineCache>,
    render_meshes: Res<'w, RenderAssets<RenderMesh>>,
    render_materials: Res<'w, ErasedRenderAssets<PreparedMaterial>>,
    render_mesh_instances: Res<'w, RenderMeshInstances>,
    render_material_instances: Res<'w, RenderMaterialInstances>,
    render_visibility_ranges: Res<'w, RenderVisibilityRanges>,
}

pub(super) fn install(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
    // Bevy requests its final blit shader during RenderStartup. Load it with
    // the illustration before the island meshes can fill the compiler queue.
    let server = render.world().resource::<AssetServer>();
    let state = Opening(Arc::new(OpeningState {
        stage: AtomicU8::new(STREAMING),
        alternate_mode: AtomicU8::new(AlternateWarmMode::None as u8),
        compiled: AtomicUsize::new(0),
        render_stages: renderer_benchmark::enabled().then(RenderStages::new),
        illustration: server.load("landscape/island-v2/first-light.png"),
        _blit: server.load("embedded://bevy_core_pipeline/blit/blit.wesl"),
    }));
    render
        .insert_resource(state.clone())
        .init_resource::<AlternateWarmState>()
        .add_systems(RenderStartup, reset_alternate_warm_state)
        .add_systems(ExtractSchedule, extract_opening)
        .add_systems(
            Render,
            (
                warm_alternate_projection.in_set(RenderSystems::PrepareViews).run_if(resource_exists::<Opening>),
                check_draws.in_set(RenderSystems::Cleanup).run_if(resource_exists::<Opening>),
            ),
        );
    app.insert_resource(state).add_systems(Update, reveal.run_if(resource_exists::<Opening>));
}

fn reset_alternate_warm_state(warm: Option<ResMut<AlternateWarmState>>) {
    if let Some(mut warm) = warm {
        warm.reset_gpu_cache();
    }
}

// Snapshot main-world opening stage and shadow-quality mode in ExtractSchedule
// so pipelined render frames always pair AlternateWarmMode with the matching
// extracted camera ViewKeyCache.
fn extract_opening(
    warm: Option<ResMut<AlternateWarmState>>,
    opening: Extract<Option<Res<Opening>>>,
    island: Extract<Option<Res<IslandAssets>>>,
    settings: Extract<Option<Res<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>>>,
) {
    let Some(mut warm) = warm else {
        return;
    };
    let raw_stage = opening.as_deref().map(|o| o.stage.load(Ordering::Acquire));
    let mode = desired_alternate_mode(island.as_deref(), settings.as_deref());
    let (stage, mode) = extract_opening_snapshot(raw_stage, mode);
    warm.extracted_stage = Some(stage);
    warm.extracted_mode = Some(mode);
}

// Specialize the alternate projection's real material pipelines alongside the
// primary view in PrepareViews (immediately after Bevy's Specialize pass)
// without mutating ViewKeyCache or wiping render phases.
fn warm_alternate_projection(
    world: &mut World,
    params: &mut SystemState<WarmAlternateParam<'static>>,
    mut work_items: Local<Vec<AlternateWorkItem>>,
    mut seen_this_frame: Local<HashSet<AlternateWarmToken>>,
) {
    work_items.clear();
    seen_this_frame.clear();

    let mode = {
        let Ok(WarmAlternateParam {
            state,
            mut warm,
            view_keys,
            specialized,
            render_meshes,
            render_materials,
            render_mesh_instances,
            render_material_instances,
            render_visibility_ranges,
        }) = params.get_mut(world)
        else {
            return;
        };

        if warm.active_stage(&state) == FINISHED {
            return;
        }

        let mode = warm.active_mode(&state);
        warm.last_mode = mode;
        warm.checked_views.clear();
        warm.has_unchecked_specialized_views = false;
        warm.queued_this_frame = 0;
        if mode == AlternateWarmMode::None {
            return;
        }

        warm.has_unchecked_specialized_views =
            specialized.iter().any(|(view, view_cache)| !view_cache.is_empty() && !view_keys.contains_key(view));

        for (&view, &primary_view_key) in view_keys.iter() {
            let Some(view_cache) = specialized.get(&view) else {
                continue;
            };
            if view_cache.is_empty() {
                continue;
            }
            warm.checked_views.insert(view);
            let alt_view_key = alternate_view_key(primary_view_key, mode);
            for (&visible_entity, &primary_pipeline) in view_cache.iter() {
                let primary_id = primary_pipeline.id();
                warm.primary_pipelines.insert(primary_id);
                warm.alternate_pipelines.remove(&primary_id);
                let Some(alt_view_key) = alt_view_key else {
                    continue;
                };
                let token = (view, alt_view_key, primary_pipeline);
                if warm.warmed.contains(&token) || seen_this_frame.contains(&token) {
                    continue;
                }
                let Some(material_instance) = render_material_instances.instances.get(&visible_entity) else {
                    continue;
                };
                let Some(mesh_instance) = render_mesh_instances.render_mesh_queue_data(visible_entity) else {
                    continue;
                };
                let Some(mesh) = render_meshes.get(mesh_instance.mesh_asset_id()) else {
                    continue;
                };
                let Some(material) = render_materials.get(material_instance.asset_id) else {
                    continue;
                };
                if material.properties.base_specialize.is_none() {
                    warm.warmed.insert(token);
                    continue;
                }
                let mesh_key = alternate_material_mesh_key(
                    alt_view_key,
                    mesh.key_bits.bits(),
                    &material.properties,
                    mesh_instance.lightmap_slab_index().is_some(),
                    render_visibility_ranges.entity_has_crossfading_visibility_ranges(visible_entity),
                    mesh_instance.flags(),
                );
                seen_this_frame.insert(token);
                work_items.push(AlternateWorkItem {
                    view,
                    alt_view_key,
                    primary_pipeline,
                    key: ErasedMaterialPipelineKey {
                        type_id: material_instance.asset_id.type_id(),
                        mesh_key: ErasedMeshPipelineKey::new(mesh_key),
                        material_key: material.properties.material_key.clone(),
                    },
                    layout: mesh.layout.clone(),
                    properties: material.properties.clone(),
                });
            }
        }
        mode
    };

    if work_items.is_empty() {
        return;
    }

    let mut queued_this_frame = 0usize;
    let mut completed = Vec::with_capacity(work_items.len());
    for item in work_items.drain(..) {
        let token = (item.view, item.alt_view_key, item.primary_pipeline);
        let Some(base_specialize) = item.properties.base_specialize else {
            completed.push((token, None));
            continue;
        };
        match base_specialize(world, item.key, &item.layout, &item.properties) {
            Ok(alt_pipeline) => {
                queued_this_frame += 1;
                completed.push((token, Some(alt_pipeline.id())));
            }
            Err(err) => {
                bevy::log::error!("{err}");
                completed.push((token, None));
            }
        }
    }

    if let Some(mut warm) = world.get_resource_mut::<AlternateWarmState>() {
        warm.last_mode = mode;
        warm.queued_this_frame = queued_this_frame;
        for (token, alt_pipeline) in completed {
            warm.warmed.insert(token);
            if let Some(id) = alt_pipeline.filter(|id| !warm.primary_pipelines.contains(id)) {
                warm.alternate_pipelines.insert(id);
            }
        }
    }
}

#[derive(Default)]
struct QuietFrames(u8);
impl QuietFrames {
    fn ready(&mut self, queued: bool, compiling: bool) -> bool {
        self.0 = if queued && !compiling { self.0.saturating_add(1) } else { 0 };
        self.0 >= 4
    }
}

#[derive(Default)]
struct DrawCheckState {
    quiet: QuietFrames,
    primary_quiet: QuietFrames,
    last_stage: u8,
}

impl DrawCheckState {
    fn sync_stage(&mut self, stage: u8) {
        if self.last_stage != stage {
            self.quiet.0 = 0;
            self.primary_quiet.0 = 0;
            self.last_stage = stage;
        }
    }
}

fn phase_has_draws(phase: &BinnedRenderPhase<Opaque3d>) -> bool {
    !phase.multidrawable_meshes.is_empty() || !phase.batchable_meshes.is_empty() || !phase.unbatchable_meshes.is_empty()
}

fn count_compiled_primary(cache: &PipelineCache, alternate_pipelines: &HashSet<usize>) -> usize {
    cache
        .pipelines()
        .enumerate()
        .filter(|(id, p)| matches!(p.state, CachedPipelineState::Ok(_)) && !alternate_pipelines.contains(id))
        .count()
}

fn check_draws(
    mut commands: Commands,
    state: Res<Opening>,
    mut check: Local<DrawCheckState>,
    warm: Res<AlternateWarmState>,
    opaque: Res<ViewBinnedRenderPhases<Opaque3d>>,
    cache: Res<PipelineCache>,
) {
    let compiled = cache.pipelines().filter(|p| matches!(p.state, CachedPipelineState::Ok(_))).count();
    state.compiled.store(compiled, Ordering::Relaxed);
    let stage = warm.active_stage(&state);
    check.sync_stage(stage);
    match stage {
        STREAMING => return,
        stage @ (CHECK_DRAWS | CHECK_HIGH_SHADOWS | CHECK_FINAL) => {
            let required_mode = required_alternate_mode(stage);
            let queued = opaque.values().any(phase_has_draws);
            let alternate_ready = warm.is_ready_for(required_mode)
                && (required_mode == AlternateWarmMode::None
                    || opaque.iter().any(|(view, phase)| phase_has_draws(phase) && warm.checked_views.contains(view)));
            let compiling = if let Some(stages) = state.render_stages.as_ref() {
                let (mut waiting, mut primary_waiting) = (0usize, 0usize);
                for id in cache.waiting_pipelines() {
                    waiting += 1;
                    if !warm.alternate_pipelines.contains(&id) {
                        primary_waiting += 1;
                    }
                }
                stages.record_frame(stage, waiting, primary_waiting);
                if stage != CHECK_FINAL
                    && !stages.primary_done()
                    && check.primary_quiet.ready(queued, primary_waiting > 0)
                {
                    stages.record_primary_complete(count_compiled_primary(&cache, &warm.alternate_pipelines));
                }
                waiting > 0
            } else {
                cache.waiting_pipelines().next().is_some()
            };
            if !check.quiet.ready(queued && alternate_ready, compiling) {
                return;
            }
            if let Some(stages) = state.render_stages.as_ref() {
                if stage != CHECK_FINAL && !stages.primary_done() {
                    stages.record_primary_complete(count_compiled_primary(&cache, &warm.alternate_pipelines));
                }
                stages.record_final_complete(compiled, warm.alternate_pipelines.len());
            }
            state.stage.store(FINISHED, Ordering::Release);
        }
        _ => {}
    }
    commands.remove_resource::<Opening>();
    commands.remove_resource::<AlternateWarmState>();
}

fn cover(view: Vec2) -> Rect {
    let source = Vec2::new(1672., 941.);
    Rect::from_center_size(source * 0.5, view * (source / view.max(Vec2::ONE)).min_element())
}

#[derive(Default)]
struct Transition {
    start: Option<f32>,
    fade: Option<f32>,
    last_progress: f32,
    compiled: usize,
    warm_chunks: [Option<Entity>; 3],
    stages: StageTimings,
}

impl Transition {
    // A fixed deadline can expose a blank sky while the other camera is
    // still compiling. Keep the escape hatch for genuinely stalled loads.
    fn stalled(&mut self, elapsed: f32, compiled: usize) -> bool {
        if compiled > self.compiled {
            self.compiled = compiled;
            self.last_progress = elapsed;
        }
        elapsed - self.last_progress >= STALL_TIMEOUT
    }
}

// Use the same readiness checks for the cover and for entering the draw check.
// The total number of pipelines is unknown while assets arrive.
fn loading_assets(
    island: Option<&IslandAssets>,
    water: Option<&water_surface::BakedWater>,
    dressing: Option<&sanctuary_render::Dressing>,
) -> Option<&'static str> {
    let island = island?;
    if !island.spawned {
        return Some("Loading the island");
    }
    if island.v2 {
        if water.is_none() {
            return Some("Preparing water");
        }
        if dressing.is_some_and(|d| !d.initial_scenes_attached()) {
            return Some("Placing the village");
        }
    }
    None
}

// The demo and older worlds have no v2 water or sanctuary. They still need
// the render thread to confirm opaque draws and a quiet pipeline queue.
fn initial_draw_check(
    island: Option<&IslandAssets>,
    water: Option<&water_surface::BakedWater>,
    dressing: Option<&sanctuary_render::Dressing>,
    settings: Option<&crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>,
) -> u8 {
    if loading_assets(island, water, dressing).is_some() {
        return STREAMING;
    }
    let Some(island) = island.filter(|i| i.v2) else { return CHECK_FINAL };
    check_stage_for_mode(desired_alternate_mode(Some(island), settings))
}

#[allow(clippy::too_many_arguments)]
fn reveal(
    mut commands: Commands,
    state: Res<Opening>,
    settings: Option<Res<crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>>,
    island: Option<Res<IslandAssets>>,
    water: Option<Res<water_surface::BakedWater>>,
    dressing: Option<Res<sanctuary_render::Dressing>>,
    time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    window: Query<&Window, With<bevy::window::PrimaryWindow>>,
    mut picture: Query<(Entity, &mut ImageNode, &mut BackgroundColor), With<Illustration>>,
    mut caption: Query<(&mut Caption, &mut Text, &mut TextColor)>,
    chunks: Query<(Entity, &TerrainLod), Without<NoFrustumCulling>>,
    mut transition: Local<Transition>,
) {
    let now = time.elapsed_secs();
    let skip = keys.any_just_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let rect = window.single().ok().map(|w| cover(w.size()));
    let mode = desired_alternate_mode(island.as_deref(), settings.as_deref());
    state.set_alternate_mode(mode);
    if transition.start.is_none() && !skip {
        transition.start = Some(now);
        if let Some(stages) = state.render_stages.as_ref() {
            stages.mark_started(time.last_update().unwrap_or_else(std::time::Instant::now));
        }
        if renderer_benchmark::enabled() && std::env::var("ALIFE_RENDER_SCENERY_TRACE").as_deref() == Ok("observe") {
            return;
        }
        let initial =
            Caption { phase: if island.is_some() { "Loading the island" } else { "Loading the world" }, seconds: 0 };
        commands
            .spawn((
                Name::new("First light"),
                Illustration,
                Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), ..default() },
                GlobalZIndex(99),
                UiPointer::default(),
                BackgroundColor(Color::srgb(0.056, 0.086, 0.073)),
                ImageNode {
                    image: state.illustration.clone(),
                    image_mode: bevy::ui::widget::NodeImageMode::Stretch,
                    rect,
                    ..default()
                },
            ))
            .with_child((
                initial,
                Node { position_type: PositionType::Absolute, bottom: percent(5), width: percent(100), ..default() },
                Text::new(initial.label()),
                TextLayout::justify(Justify::Center),
                TextFont::from_font_size(18.),
                TextColor(Color::srgb(1., 0.93, 0.79)),
                bevy::picking::Pickable::IGNORE,
            ));
        return;
    }
    let elapsed = now - transition.start.unwrap_or(now);
    if state.render_stages.is_some() {
        transition.stages.observe_frame(
            elapsed,
            island.as_ref().is_some_and(|i| i.spawned),
            water.is_some(),
            dressing.as_ref().is_some_and(|d| d.initial_scenes_attached()),
        );
    }
    if !skip && island.as_ref().is_some_and(|i| i.v2 && i.spawned) && transition.fade.is_none() {
        for (entity, lod) in &chunks {
            if transition.warm_chunks[lod.current].is_none() {
                commands.entity(entity).insert(NoFrustumCulling);
                transition.warm_chunks[lod.current] = Some(entity);
            }
        }
    }
    let current_stage = state.stage.load(Ordering::Acquire);
    if current_stage == STREAMING {
        let check = initial_draw_check(island.as_deref(), water.as_deref(), dressing.as_deref(), settings.as_deref());
        if state.render_stages.is_some() {
            transition.stages.observe_streaming(elapsed, check, state.compiled.load(Ordering::Relaxed));
        }
        state.stage.store(check, Ordering::Release);
    } else if matches!(current_stage, CHECK_DRAWS | CHECK_HIGH_SHADOWS) {
        let target_stage = check_stage_for_mode(mode);
        if current_stage != target_stage {
            let _ = state.stage.compare_exchange(current_stage, target_stage, Ordering::AcqRel, Ordering::Acquire);
        }
    }
    let ready = state.stage.load(Ordering::Acquire) == FINISHED;
    let alpha = if skip {
        0.
    } else if ready || transition.fade.is_some() || transition.stalled(elapsed, state.compiled.load(Ordering::Relaxed))
    {
        let t = ((now - *transition.fade.get_or_insert(now)) / FADE).clamp(0., 1.);
        1. - t * t * (3. - 2. * t)
    } else {
        1.
    };
    if alpha <= 0. {
        for e in transition.warm_chunks.into_iter().flatten() {
            if let Ok(mut c) = commands.get_entity(e) {
                c.remove::<NoFrustumCulling>();
            }
        }
        if let Ok((e, ..)) = picture.single() {
            commands.entity(e).despawn();
        }
        if renderer_benchmark::enabled() {
            let fade_s = transition.fade.map(|start| (now - start).max(0.));
            commands.insert_resource(renderer_benchmark::WorldVisible);
            eprintln!("island_opening seconds={elapsed:.3} ready={ready} skip={skip}");
            eprintln!("{}", transition.stages.format_line(fade_s, state.render_stages.as_ref()));
        }
        state.stage.store(FINISHED, Ordering::Release);
        commands.remove_resource::<Opening>();
    } else if let Ok((_, mut image, mut bg)) = picture.single_mut() {
        if image.rect != rect {
            image.rect = rect;
        }
        if alpha < 1. {
            image.color.set_alpha(alpha);
            bg.0.set_alpha(alpha);
        }
        if let Ok((mut old, mut label, mut color)) = caption.single_mut() {
            if alpha < 1. {
                color.0.set_alpha(alpha);
            } else if transition.fade.is_none() {
                let current = Caption {
                    phase: loading_assets(island.as_deref(), water.as_deref(), dressing.as_deref())
                        .unwrap_or("Preparing views"),
                    seconds: elapsed as u32,
                };
                if old.phase != current.phase || (current.seconds >= 3 && old.seconds != current.seconds) {
                    label.0 = current.label();
                    *old = current;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        ecs::change_detection::Tick as EcsTick,
        material::key::ErasedMaterialKey,
        mesh::{MeshVertexBufferLayouts, PrimitiveTopology},
        pbr::{MeshTransforms, RenderMaterialInstance, RenderMeshInstanceCpu, RenderMeshInstancesCpu},
        render::{
            material_bind_groups::MaterialBindingId,
            mesh::{BaseMeshPipelineKey, RenderMeshBufferInfo},
            render_resource::SpecializedMeshPipelineError,
            sync_world::MainEntity,
        },
    };
    use std::any::TypeId;

    #[derive(Resource, Default)]
    struct RecordedSpecializations {
        calls: Vec<(MeshPipelineKey, TypeId)>,
        next_id: usize,
        fail_next: bool,
    }

    fn record_specialize(
        world: &mut World,
        key: ErasedMaterialPipelineKey,
        layout: &MeshVertexBufferLayoutRef,
        _: &Arc<MaterialProperties>,
    ) -> Result<CachedRenderPipelineId, SpecializedMeshPipelineError> {
        let mut recorded = world.resource_mut::<RecordedSpecializations>();
        let mesh_key: MeshPipelineKey = key.mesh_key.downcast();
        recorded.calls.push((mesh_key, key.type_id));
        if recorded.fail_next {
            recorded.fail_next = false;
            return Err(layout.0.get_layout(&[Mesh::ATTRIBUTE_UV_0.at_shader_location(0)]).unwrap_err().into());
        }
        let id = 1000 + recorded.next_id;
        recorded.next_id += 1;
        Ok(CachedRenderPipelineId::new(id))
    }

    #[test]
    fn opening_gives_elapsed_time_without_guessing_a_completion_percentage() {
        let mut caption = Caption { phase: "Preparing views", seconds: 0 };
        assert_eq!(caption.label(), "Preparing views    •    Shift to skip");
        caption.seconds = 2;
        assert!(!caption.label().contains("2 s"));
        caption.seconds = 3;
        assert_eq!(caption.label(), "Preparing views    •    3 s    •    Shift to skip");
        caption.seconds = 46;
        assert!(caption.label().contains("46 s"));
        assert_eq!(loading_assets(None, None, None), None);
    }

    #[test]
    fn demo_waits_for_draws_without_requiring_island_assets() {
        use crate::player_settings::ShadowQuality;
        assert_eq!(initial_draw_check(None, None, None, None), CHECK_FINAL);
        assert_eq!(desired_alternate_mode(None, None), AlternateWarmMode::None);
        assert_eq!(desired_alternate_mode_for(false, Some(ShadowQuality::High)), AlternateWarmMode::None);
        for quality in [
            None,
            Some(ShadowQuality::Off),
            Some(ShadowQuality::Low),
            Some(ShadowQuality::Medium),
            Some(ShadowQuality::Ultra),
        ] {
            assert_eq!(desired_alternate_mode_for(true, quality), AlternateWarmMode::Standard);
        }
        assert_eq!(desired_alternate_mode_for(true, Some(ShadowQuality::High)), AlternateWarmMode::HighShadows);
    }

    #[test]
    fn extract_snapshot_and_draw_check_state_stay_lockstep_across_mode_changes_and_escape() {
        assert_eq!(extract_opening_snapshot(None, AlternateWarmMode::HighShadows), (FINISHED, AlternateWarmMode::None));
        assert_eq!(
            extract_opening_snapshot(Some(FINISHED), AlternateWarmMode::HighShadows),
            (FINISHED, AlternateWarmMode::None)
        );
        assert_eq!(
            extract_opening_snapshot(Some(STREAMING), AlternateWarmMode::HighShadows),
            (STREAMING, AlternateWarmMode::HighShadows)
        );
        assert_eq!(
            extract_opening_snapshot(Some(CHECK_FINAL), AlternateWarmMode::HighShadows),
            (CHECK_FINAL, AlternateWarmMode::HighShadows)
        );
        // Mode updates arriving at ExtractSchedule keep stage and mode aligned on the same frame.
        assert_eq!(
            extract_opening_snapshot(Some(CHECK_DRAWS), AlternateWarmMode::HighShadows),
            (CHECK_HIGH_SHADOWS, AlternateWarmMode::HighShadows)
        );
        assert_eq!(
            extract_opening_snapshot(Some(CHECK_HIGH_SHADOWS), AlternateWarmMode::Standard),
            (CHECK_DRAWS, AlternateWarmMode::Standard)
        );
        assert_eq!(
            extract_opening_snapshot(Some(CHECK_HIGH_SHADOWS), AlternateWarmMode::None),
            (CHECK_FINAL, AlternateWarmMode::None)
        );

        let mut warm = AlternateWarmState {
            extracted_stage: Some(CHECK_DRAWS),
            extracted_mode: Some(AlternateWarmMode::Standard),
            ..default()
        };
        let opening = Opening::for_test(true);
        opening.stage.store(CHECK_HIGH_SHADOWS, Ordering::Release);
        opening.set_alternate_mode(AlternateWarmMode::HighShadows);
        // Before ExtractSchedule runs for the new frame, pipelined render uses the extracted snapshot.
        assert_eq!(warm.active_stage(&opening), CHECK_DRAWS);
        assert_eq!(warm.active_mode(&opening), AlternateWarmMode::Standard);
        // Shift/STALL_TIMEOUT FINISHED still takes effect immediately.
        opening.stage.store(FINISHED, Ordering::Release);
        assert_eq!(warm.active_stage(&opening), FINISHED);

        // Changing stage resets both quiet counters so a mode switch cannot finish on stale quiet frames.
        let mut check = DrawCheckState::default();
        check.sync_stage(CHECK_DRAWS);
        for _ in 0..3 {
            assert!(!check.quiet.ready(true, false));
            assert!(!check.primary_quiet.ready(true, false));
        }
        check.sync_stage(CHECK_HIGH_SHADOWS);
        assert_eq!((check.quiet.0, check.primary_quiet.0), (0, 0));
        for _ in 0..3 {
            assert!(!check.quiet.ready(true, false));
        }
        assert!(check.quiet.ready(true, false));

        // RenderStartup recovery clears GPU-side caches without touching extracted stage/mode,
        // and stays a no-op once AlternateWarmState is removed after opening completes.
        warm.warmed.insert((
            RetainedViewEntity::new(MainEntity::from(Entity::PLACEHOLDER), None, 0),
            MeshPipelineKey::empty(),
            CachedRenderPipelineId::new(1),
        ));
        warm.primary_pipelines.insert(1);
        warm.alternate_pipelines.insert(2);
        warm.last_mode = AlternateWarmMode::Standard;
        let mut recovery_world = World::new();
        recovery_world.insert_resource(warm);
        let mut recovery_schedule = Schedule::default();
        recovery_schedule.add_systems(reset_alternate_warm_state);
        recovery_schedule.run(&mut recovery_world);
        let warm = recovery_world.resource::<AlternateWarmState>();
        assert!(warm.warmed.is_empty());
        assert!(warm.primary_pipelines.is_empty());
        assert!(warm.alternate_pipelines.is_empty());
        assert!(warm.checked_views.is_empty());
        assert_eq!(warm.last_mode, AlternateWarmMode::None);
        assert_eq!(warm.extracted_stage, Some(CHECK_DRAWS));
        recovery_world.remove_resource::<AlternateWarmState>();
        recovery_schedule.run(&mut recovery_world);
        assert!(recovery_world.get_resource::<AlternateWarmState>().is_none());

        // ExtractSchedule system snapshots main-world Opening + IslandAssets in lockstep.
        let mut main_world = bevy::render::MainWorld::default();
        let main_opening = Opening::for_test(true);
        main_opening.stage.store(CHECK_DRAWS, Ordering::Release);
        main_world.insert_resource(main_opening);
        main_world.insert_resource(IslandAssets {
            terrain: Handle::default(),
            props: BTreeMap::new(),
            v2: true,
            surface: alife_world::island_v2_terrain().surface().clone(),
            spawned: true,
            bootstrap_ground: None,
            follow_focus: None,
            last_eye: Vec2::ZERO,
            next_update: 0.0,
            terrain_roughness: Vec::new(),
            terrain_textures: Vec::new(),
            wet: false,
        });
        let mut extract_world = World::new();
        extract_world.insert_resource(main_world);
        extract_world.insert_resource(AlternateWarmState::default());
        let mut extract_schedule = Schedule::default();
        extract_schedule.add_systems(extract_opening);
        extract_schedule.run(&mut extract_world);
        let extracted = extract_world.resource::<AlternateWarmState>();
        assert_eq!(extracted.extracted_stage, Some(CHECK_DRAWS));
        assert_eq!(extracted.extracted_mode, Some(AlternateWarmMode::Standard));
        extract_world.resource_mut::<bevy::render::MainWorld>().remove_resource::<Opening>();
        extract_schedule.run(&mut extract_world);
        let extracted = extract_world.resource::<AlternateWarmState>();
        assert_eq!(extracted.extracted_stage, Some(FINISHED));
        assert_eq!(extracted.extracted_mode, Some(AlternateWarmMode::None));
    }

    #[test]
    fn alternate_view_key_preserves_view_bits_and_matches_shadow_filter_rules() {
        let base = MeshPipelineKey::from_msaa_samples(4)
            | MeshPipelineKey::DISTANCE_FOG
            | MeshPipelineKey::TONEMAP_IN_SHADER
            | MeshPipelineKey::INVERT_CULLING;

        let persp_hw =
            base | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE | MeshPipelineKey::SHADOW_FILTER_METHOD_HARDWARE_2X2;
        let ortho_gauss =
            base | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC | MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN;
        let ortho_hw =
            base | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC | MeshPipelineKey::SHADOW_FILTER_METHOD_HARDWARE_2X2;
        let nonstandard = base | MeshPipelineKey::VIEW_PROJECTION_NONSTANDARD;

        assert_eq!(alternate_view_key(persp_hw, AlternateWarmMode::None), None);
        assert_eq!(alternate_view_key(nonstandard, AlternateWarmMode::Standard), None);
        assert_eq!(alternate_view_key(nonstandard, AlternateWarmMode::HighShadows), None);

        // Standard mode swaps projection while keeping shadow filtering intact.
        assert_eq!(alternate_view_key(persp_hw, AlternateWarmMode::Standard), Some(ortho_hw));
        assert_eq!(
            alternate_view_key(ortho_gauss, AlternateWarmMode::Standard),
            Some(base | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE | MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN)
        );

        // HighShadows mode maps Perspective -> Orthographic+Gaussian and Orthographic -> Perspective+Hardware2x2.
        assert_eq!(alternate_view_key(persp_hw, AlternateWarmMode::HighShadows), Some(ortho_gauss));
        assert_eq!(alternate_view_key(ortho_gauss, AlternateWarmMode::HighShadows), Some(persp_hw));
    }

    #[test]
    fn alternate_material_mesh_key_preserves_alpha_lightmap_visibility_and_motion_bits() {
        let alt_view = MeshPipelineKey::from_msaa_samples(4)
            | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC
            | MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN
            | MeshPipelineKey::MOTION_VECTOR_PREPASS;
        let properties = MaterialProperties {
            alpha_mode: AlphaMode::AlphaToCoverage,
            mesh_pipeline_key_bits: ErasedMeshPipelineKey::new(MeshPipelineKey::empty()),
            ..default()
        };
        let mesh_bits =
            BaseMeshPipelineKey::from_primitive_topology_and_strip_index(PrimitiveTopology::TriangleList, None)
                | BaseMeshPipelineKey::MORPH_TARGETS;
        let key = alternate_material_mesh_key(
            alt_view,
            mesh_bits.bits(),
            &properties,
            true,
            true,
            RenderMeshInstanceFlags::HAS_PREVIOUS_SKIN | RenderMeshInstanceFlags::HAS_PREVIOUS_MORPH,
        );
        assert!(key.contains(MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC));
        assert!(key.contains(MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN));
        assert!(key.contains(MeshPipelineKey::BLEND_ALPHA_TO_COVERAGE));
        assert!(key.contains(MeshPipelineKey::MORPH_TARGETS));
        assert!(key.contains(MeshPipelineKey::LIGHTMAPPED));
        assert!(key.contains(MeshPipelineKey::VISIBILITY_RANGE_DITHER));
        assert!(key.contains(MeshPipelineKey::HAS_PREVIOUS_SKIN));
        assert!(key.contains(MeshPipelineKey::HAS_PREVIOUS_MORPH));

        // Without MOTION_VECTOR_PREPASS, previous skin/morph flags must not be set.
        let no_motion = alternate_material_mesh_key(
            MeshPipelineKey::from_msaa_samples(1) | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC,
            mesh_bits.bits(),
            &properties,
            false,
            false,
            RenderMeshInstanceFlags::HAS_PREVIOUS_SKIN | RenderMeshInstanceFlags::HAS_PREVIOUS_MORPH,
        );
        assert!(no_motion.contains(MeshPipelineKey::MAY_DISCARD));
        assert!(!no_motion.contains(MeshPipelineKey::LIGHTMAPPED));
        assert!(!no_motion.contains(MeshPipelineKey::VISIBILITY_RANGE_DITHER));
        assert!(!no_motion.contains(MeshPipelineKey::HAS_PREVIOUS_SKIN));
        assert!(!no_motion.contains(MeshPipelineKey::HAS_PREVIOUS_MORPH));
    }

    #[test]
    fn warm_alternate_projection_deduplicates_tracks_late_arrivals_and_gates_readiness() {
        let mut world = World::new();
        let opening = Opening::for_test(true);
        opening.set_alternate_mode(AlternateWarmMode::HighShadows);
        let view_entity = MainEntity::from(world.spawn_empty().id());
        let view = RetainedViewEntity::new(view_entity, None, 0);
        let entity_a = MainEntity::from(world.spawn_empty().id());
        let entity_b = MainEntity::from(world.spawn_empty().id());
        let entity_late = MainEntity::from(world.spawn_empty().id());
        let entity_broken = MainEntity::from(world.spawn_empty().id());

        let meshes = Assets::<Mesh>::default();
        let mesh_id = meshes.reserve_handle().id();
        let standard_materials = Assets::<StandardMaterial>::default();
        let mat_a_id = standard_materials.reserve_handle().id().untyped();
        let mat_late_id = standard_materials.reserve_handle().id().untyped();
        assert_ne!(mat_a_id, mat_late_id);
        let mut layouts = MeshVertexBufferLayouts::default();
        let layout = Mesh::new(PrimitiveTopology::TriangleList, bevy::asset::RenderAssetUsages::default())
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, vec![[0.0_f32; 3]])
            .get_mesh_vertex_buffer_layout(&mut layouts);

        let mut render_meshes = RenderAssets::<RenderMesh>::default();
        render_meshes.insert(
            mesh_id,
            RenderMesh {
                vertex_count: 1,
                aabb_center: Vec3::ZERO,
                buffer_info: RenderMeshBufferInfo::NonIndexed,
                key_bits: BaseMeshPipelineKey::from_primitive_topology_and_strip_index(
                    PrimitiveTopology::TriangleList,
                    None,
                ),
                layout,
            },
        );

        let props = |alpha_mode| {
            Arc::new(MaterialProperties {
                alpha_mode,
                mesh_pipeline_key_bits: ErasedMeshPipelineKey::new(MeshPipelineKey::empty()),
                material_key: ErasedMaterialKey::new(()),
                base_specialize: Some(record_specialize),
                ..default()
            })
        };
        let mut render_materials = ErasedRenderAssets::<PreparedMaterial>::default();
        render_materials.insert(
            mat_a_id,
            PreparedMaterial { binding: MaterialBindingId::default(), properties: props(AlphaMode::Opaque) },
        );
        render_materials.insert(
            mat_late_id,
            PreparedMaterial { binding: MaterialBindingId::default(), properties: props(AlphaMode::Blend) },
        );

        let make_instance = || {
            let shared = bevy::pbr::RenderMeshInstanceSharedFlatBlob::default();
            shared.set_mesh_asset_id(mesh_id);
            shared.set_lightmap_slab_index(None);
            RenderMeshInstanceCpu {
                shared,
                transforms: MeshTransforms {
                    world_from_local: bevy::math::Affine3A::IDENTITY.into(),
                    previous_world_from_local: bevy::math::Affine3A::IDENTITY.into(),
                    flags: 0,
                },
                render_layers: None,
            }
        };
        let mut cpu_instances = RenderMeshInstancesCpu::default();
        cpu_instances.insert(entity_a, make_instance());
        cpu_instances.insert(entity_b, make_instance());
        cpu_instances.insert(entity_late, make_instance());
        cpu_instances.insert(entity_broken, make_instance());

        let mut material_instances = RenderMaterialInstances::default();
        for (entity, asset_id) in
            [(entity_a, mat_a_id), (entity_b, mat_a_id), (entity_late, mat_late_id), (entity_broken, mat_a_id)]
        {
            material_instances
                .instances
                .insert(entity, RenderMaterialInstance { asset_id, last_change_tick: EcsTick::new(0) });
        }

        let primary_key = MeshPipelineKey::from_msaa_samples(1)
            | MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE
            | MeshPipelineKey::SHADOW_FILTER_METHOD_HARDWARE_2X2
            | MeshPipelineKey::DISTANCE_FOG;
        let expected_alt = alternate_view_key(primary_key, AlternateWarmMode::HighShadows).unwrap();

        let mut view_keys = ViewKeyCache::default();
        view_keys.insert(view, primary_key);
        let mut specialized = SpecializedMaterialPipelineCache::default();
        // Two entities sharing primary pipeline 10 should trigger only ONE alternate specialization.
        specialized.entry(view).or_default().insert(entity_a, CachedRenderPipelineId::new(10));
        specialized.entry(view).or_default().insert(entity_b, CachedRenderPipelineId::new(10));

        world.insert_resource(opening.clone());
        world.insert_resource(AlternateWarmState::default());
        world.insert_resource(RecordedSpecializations::default());
        world.insert_resource(view_keys);
        world.insert_resource(specialized);
        world.insert_resource(render_meshes);
        world.insert_resource(render_materials);
        world.insert_resource(RenderMeshInstances::CpuBuilding(cpu_instances));
        world.insert_resource(material_instances);
        world.insert_resource(RenderVisibilityRanges::default());

        let mut schedule = Schedule::default();
        schedule.add_systems(warm_alternate_projection);

        // Frame 1 (during STREAMING): primary ViewKeyCache stays untouched, alternate pipeline is queued once.
        let empty_view = RetainedViewEntity::new(MainEntity::from(world.spawn_empty().id()), None, 0);
        world.resource_mut::<ViewKeyCache>().insert(empty_view, primary_key);
        world.resource_mut::<SpecializedMaterialPipelineCache>().entry(empty_view).or_default();
        schedule.run(&mut world);
        assert_eq!(world.resource::<ViewKeyCache>().get(&view), Some(&primary_key));
        assert!(!world.resource::<AlternateWarmState>().checked_views.contains(&empty_view));
        world.resource_mut::<ViewKeyCache>().remove(&empty_view);
        world.resource_mut::<SpecializedMaterialPipelineCache>().remove(&empty_view);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), 1);
        assert_eq!(
            world.resource::<RecordedSpecializations>().calls[0],
            (
                expected_alt
                    | MeshPipelineKey::from_primitive_topology_and_strip_index(PrimitiveTopology::TriangleList, None),
                TypeId::of::<StandardMaterial>()
            )
        );
        let warm = world.resource::<AlternateWarmState>();
        assert_eq!((warm.queued_this_frame, warm.checked_views.len(), warm.alternate_pipelines.len()), (1, 1, 1));
        assert!(warm.primary_pipelines.contains(&10));
        assert!(!warm.is_ready_for(AlternateWarmMode::HighShadows));
        assert!(warm.is_ready_for(AlternateWarmMode::None));

        // Frame 2 (steady): zero new pipelines queued, readiness gate now passes for HighShadows only.
        schedule.run(&mut world);
        let warm = world.resource::<AlternateWarmState>();
        assert_eq!((warm.queued_this_frame, warm.checked_views.len()), (0, 1));
        assert!(warm.is_ready_for(AlternateWarmMode::HighShadows));
        assert!(!warm.is_ready_for(AlternateWarmMode::Standard));

        // Empty view cache or a specialized view absent from ViewKeyCache must block readiness.
        let unkeyed_view = RetainedViewEntity::new(MainEntity::from(world.spawn_empty().id()), None, 0);
        world
            .resource_mut::<SpecializedMaterialPipelineCache>()
            .entry(unkeyed_view)
            .or_default()
            .insert(entity_a, CachedRenderPipelineId::new(10));
        schedule.run(&mut world);
        assert!(!world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::HighShadows));
        world.resource_mut::<SpecializedMaterialPipelineCache>().remove(&unkeyed_view);
        schedule.run(&mut world);
        assert!(world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::HighShadows));

        // Frame 3 (late-arriving blend material): immediately specializes its alternate pipeline and blocks readiness for that frame.
        world
            .resource_mut::<SpecializedMaterialPipelineCache>()
            .entry(view)
            .or_default()
            .insert(entity_late, CachedRenderPipelineId::new(11));
        schedule.run(&mut world);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), 2);
        assert!(world.resource::<RecordedSpecializations>().calls[1].0.contains(MeshPipelineKey::BLEND_ALPHA));
        assert!(!world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::HighShadows));

        // Frame 4 (broken specialization): logs error once, marks token attempted, and does not hang readiness.
        world.resource_mut::<RecordedSpecializations>().fail_next = true;
        world
            .resource_mut::<SpecializedMaterialPipelineCache>()
            .entry(view)
            .or_default()
            .insert(entity_broken, CachedRenderPipelineId::new(12));
        schedule.run(&mut world);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), 3);
        assert_eq!(world.resource::<AlternateWarmState>().queued_this_frame, 0);
        assert!(world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::HighShadows));
        schedule.run(&mut world);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), 3);

        // Frame 5 (mode switch from HighShadows -> Standard): re-warms active primary pipelines for the new alternate key.
        opening.set_alternate_mode(AlternateWarmMode::Standard);
        schedule.run(&mut world);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), 6);
        assert!(!world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::Standard));
        schedule.run(&mut world);
        assert!(world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::Standard));

        // Frame 6 (primary camera adopts a previously warmed alternate ID + RenderStartup device reset):
        // promoted primary pipeline is removed from alternate_pipelines, and reset forces fresh re-warming.
        let promoted_id = *world.resource::<AlternateWarmState>().alternate_pipelines.iter().next().unwrap();
        world
            .resource_mut::<SpecializedMaterialPipelineCache>()
            .entry(view)
            .or_default()
            .insert(entity_a, CachedRenderPipelineId::new(promoted_id));
        schedule.run(&mut world);
        assert!(!world.resource::<AlternateWarmState>().alternate_pipelines.contains(&promoted_id));
        assert!(world.resource::<AlternateWarmState>().primary_pipelines.contains(&promoted_id));

        let calls_before_reset = world.resource::<RecordedSpecializations>().calls.len();
        world.resource_mut::<AlternateWarmState>().reset_gpu_cache();
        schedule.run(&mut world);
        assert_eq!(world.resource::<RecordedSpecializations>().calls.len(), calls_before_reset + 4);
        assert!(!world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::Standard));
        schedule.run(&mut world);
        assert!(world.resource::<AlternateWarmState>().is_ready_for(AlternateWarmMode::Standard));
    }

    #[test]
    fn a_slow_compile_keeps_the_cover_until_progress_stops() {
        let mut transition = Transition::default();
        assert!(!transition.stalled(40., 5));
        assert!(!transition.stalled(70., 6));
        assert!(!transition.stalled(114., 6));
        assert!(transition.stalled(115., 6));
        assert!(Transition::default().stalled(STALL_TIMEOUT, 0));
    }

    #[test]
    fn both_draws_and_an_idle_pipeline_queue_are_required_for_four_frames() {
        for (queued, compiling) in [(false, false), (true, true)] {
            let mut quiet = QuietFrames::default();
            for _ in 0..3 {
                assert!(!quiet.ready(true, false));
            }
            assert!(!quiet.ready(queued, compiling));
            for _ in 0..3 {
                assert!(!quiet.ready(true, false));
            }
            assert!(quiet.ready(true, false));
        }
    }

    #[test]
    fn stage_timings_record_streaming_and_render_phases_without_matching_opening_prefix() {
        let mut stages = StageTimings::default();
        let render = RenderStages::new();
        assert_eq!(RenderStages::done_seconds(&render.primary_done_ms), None);
        assert_eq!(render.elapsed_ms(), UNSET_MS);

        stages.observe_frame(0.125, false, true, false);
        stages.observe_streaming(0.125, STREAMING, 3);
        stages.observe_frame(1.250, true, true, false);
        stages.observe_streaming(1.250, STREAMING, 9);
        stages.observe_frame(2.400, true, true, true);
        stages.observe_streaming(2.400, CHECK_HIGH_SHADOWS, 14);
        stages.observe_frame(5.000, true, true, true);

        let backdated = std::time::Instant::now().checked_sub(std::time::Duration::from_millis(250));
        render.mark_started(backdated.unwrap_or_else(std::time::Instant::now));
        render.record_frame(CHECK_HIGH_SHADOWS, 38, 24);
        render.record_frame(CHECK_HIGH_SHADOWS, 19, 7);
        render.record_primary_complete(48);
        render.record_frame(CHECK_HIGH_SHADOWS, 12, 0);
        render.record_final_complete(82, 25);

        let line = stages.format_line(Some(0.45), Some(&render));
        assert!(line.starts_with("island_opening_stages "));
        assert!(!line.contains("island_opening "));
        assert!(line.contains(
            "mode=high_shadows first_frame_s=0.125 terrain_s=1.250 water_s=0.125 dressing_s=2.400 \
             streaming_s=2.400 streaming_frames=3 streaming_compiled=14 "
        ));
        assert!(line.contains(" primary_frames=2 primary_peak_wait=24 primary_compiled=48 "));
        assert!(line.contains(" final_frames=3 final_peak_wait=38 final_compiled=82 fade_s=0.450 alt_warmed=25"));
        assert!(RenderStages::done_seconds(&render.primary_done_ms).is_some());
        if backdated.is_some() {
            assert!(RenderStages::done_seconds(&render.primary_done_ms).is_some_and(|s| s >= 0.25));
        }
        assert!(RenderStages::done_seconds(&render.final_done_ms).is_some());
        assert_eq!(
            (check_mode_label(CHECK_DRAWS), check_mode_label(CHECK_FINAL), check_mode_label(STREAMING)),
            ("draws", "direct_final", "streaming")
        );

        let demo_render = RenderStages::new();
        demo_render.mark_started(std::time::Instant::now());
        demo_render.record_frame(CHECK_FINAL, 5, 5);
        demo_render.record_final_complete(20, 0);
        let mut demo_stages = StageTimings::default();
        demo_stages.observe_streaming(0.2, CHECK_FINAL, 4);
        let demo_line = demo_stages.format_line(Some(0.45), Some(&demo_render));
        assert!(demo_line.contains("mode=direct_final "));
        assert!(demo_line.contains(" primary_s=na primary_frames=0 primary_peak_wait=0 primary_compiled=0 "));
        assert!(demo_line.contains(" final_frames=1 final_peak_wait=5 final_compiled=20 fade_s=0.450 alt_warmed=0"));
    }
}
