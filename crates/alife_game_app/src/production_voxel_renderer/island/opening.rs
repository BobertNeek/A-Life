//! Let Bevy compile pipelines in the background while showing the opening artwork.
use super::*;
use crate::production_voxel_renderer::ui_kit::UiPointer;
use bevy::{
    camera::visibility::NoFrustumCulling,
    core_pipeline::core_3d::Opaque3d,
    render::{
        render_phase::ViewBinnedRenderPhases,
        render_resource::{CachedPipelineState, PipelineCache},
        Render, RenderApp, RenderSystems,
    },
};
use std::sync::{
    atomic::{AtomicU32, AtomicU8, AtomicUsize, Ordering},
    Arc, OnceLock,
};

const STREAMING: u8 = 0;
const CHECK_DRAWS: u8 = 1;
const FINISHED: u8 = 2;
const CHECK_HIGH_SHADOWS: u8 = 3;
const WARM_OTHER: u8 = 4;
const WARM_OTHER_HIGH: u8 = 5;
const CHECK_FINAL: u8 = 6;
const FADE: f32 = 0.45;
const STALL_TIMEOUT: f32 = 45.;
const UNSET_MS: u32 = u32::MAX;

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

    fn record_frame(&self, stage: u8, waiting: usize) {
        let (frames, peak) = if stage == CHECK_FINAL {
            (&self.final_frames, &self.final_peak_wait)
        } else {
            (&self.primary_frames, &self.primary_peak_wait)
        };
        frames.fetch_add(1, Ordering::Relaxed);
        peak.fetch_max(waiting, Ordering::Relaxed);
    }

    fn record_complete(&self, stage: u8, compiled: usize) {
        let ms = self.elapsed_ms();
        if stage == CHECK_FINAL {
            self.final_compiled.store(compiled, Ordering::Relaxed);
            self.final_done_ms.store(ms, Ordering::Release);
        } else {
            self.primary_compiled.store(compiled, Ordering::Relaxed);
            self.primary_done_ms.store(ms, Ordering::Release);
        }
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
            ),
            None => (None, 0, 0, 0, None, 0, 0, 0),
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
             fade_s={fade}"
        )
    }
}

#[derive(Clone, Resource, Deref)]
pub(in crate::production_voxel_renderer) struct Opening(Arc<OpeningState>);

pub(in crate::production_voxel_renderer) struct OpeningState {
    stage: AtomicU8,
    compiled: AtomicUsize,
    render_stages: Option<RenderStages>,
    illustration: Handle<Image>,
    _blit: Handle<bevy::shader::Shader>,
}

impl Opening {
    pub(super) fn is_streaming(&self) -> bool {
        self.stage.load(Ordering::Acquire) == STREAMING
    }

    #[cfg(test)]
    pub(super) fn for_test(streaming: bool) -> Self {
        Self(Arc::new(OpeningState {
            stage: AtomicU8::new(if streaming { STREAMING } else { FINISHED }),
            compiled: AtomicUsize::new(0),
            render_stages: None,
            illustration: Handle::default(),
            _blit: Handle::default(),
        }))
    }
}

#[derive(Component)]
struct Illustration;
#[derive(Component)]
struct Caption;

pub(super) fn install(app: &mut App) {
    let Some(render) = app.get_sub_app_mut(RenderApp) else { return };
    // Bevy requests its final blit shader during RenderStartup. Load it with
    // the illustration before the island meshes can fill the compiler queue.
    let server = render.world().resource::<AssetServer>();
    let state = Opening(Arc::new(OpeningState {
        stage: AtomicU8::new(STREAMING),
        compiled: AtomicUsize::new(0),
        render_stages: renderer_benchmark::enabled().then(RenderStages::new),
        illustration: server.load("landscape/island-v2/first-light.png"),
        _blit: server.load("embedded://bevy_core_pipeline/blit/blit.wesl"),
    }));
    render.insert_resource(state.clone()).add_systems(
        Render,
        (
            warm_alternate_projection
                .in_set(RenderSystems::PrepareAssets)
                .after(bevy::pbr::check_views_need_specialization)
                .run_if(resource_exists::<Opening>),
            check_draws.in_set(RenderSystems::Cleanup).run_if(resource_exists::<Opening>),
        ),
    );
    app.insert_resource(state).add_systems(Update, reveal.run_if(resource_exists::<Opening>));
}

fn warm_alternate_projection(
    state: Res<Opening>,
    mut keys: ResMut<bevy::pbr::ViewKeyCache>,
    mut changed: ResMut<bevy::render::camera::DirtySpecializations>,
) {
    use bevy::pbr::MeshPipelineKey as Key;
    let stage = state.stage.load(Ordering::Acquire);
    if !matches!(stage, WARM_OTHER | WARM_OTHER_HIGH) {
        return;
    }
    let mask = Key::VIEW_PROJECTION_ORTHOGRAPHIC | Key::VIEW_PROJECTION_PERSPECTIVE;
    for (view, key) in keys.iter_mut() {
        let proj = *key & mask;
        if proj == Key::VIEW_PROJECTION_ORTHOGRAPHIC || proj == Key::VIEW_PROJECTION_PERSPECTIVE {
            key.toggle(mask);
            if stage == WARM_OTHER_HIGH {
                key.remove(Key::SHADOW_FILTER_METHOD_RESERVED_BITS);
                if proj == Key::VIEW_PROJECTION_PERSPECTIVE {
                    key.insert(Key::SHADOW_FILTER_METHOD_GAUSSIAN);
                }
            }
            changed.views.insert(*view);
        }
    }
    let _ = state.stage.compare_exchange(stage, CHECK_FINAL, Ordering::AcqRel, Ordering::Acquire);
}

#[derive(Default)]
struct QuietFrames(u8);
impl QuietFrames {
    fn ready(&mut self, queued: bool, compiling: bool) -> bool {
        self.0 = if queued && !compiling { self.0.saturating_add(1) } else { 0 };
        self.0 >= 4
    }
}

fn check_draws(
    mut commands: Commands,
    state: Res<Opening>,
    mut quiet: Local<QuietFrames>,
    opaque: Res<ViewBinnedRenderPhases<Opaque3d>>,
    cache: Res<PipelineCache>,
) {
    let compiled = cache.pipelines().filter(|p| matches!(p.state, CachedPipelineState::Ok(_))).count();
    state.compiled.store(compiled, Ordering::Relaxed);
    match state.stage.load(Ordering::Acquire) {
        STREAMING | WARM_OTHER | WARM_OTHER_HIGH => return,
        stage @ (CHECK_DRAWS | CHECK_HIGH_SHADOWS | CHECK_FINAL) => {
            let queued = opaque.values().any(|p| {
                !p.multidrawable_meshes.is_empty() || !p.batchable_meshes.is_empty() || !p.unbatchable_meshes.is_empty()
            });
            let compiling = if let Some(stages) = state.render_stages.as_ref() {
                let waiting = cache.waiting_pipelines().count();
                stages.record_frame(stage, waiting);
                waiting > 0
            } else {
                cache.waiting_pipelines().next().is_some()
            };
            if !quiet.ready(queued, compiling) {
                return;
            }
            if let Some(stages) = state.render_stages.as_ref() {
                stages.record_complete(stage, compiled);
            }
            if stage != CHECK_FINAL {
                quiet.0 = 0;
                let _ = state.stage.compare_exchange(
                    stage,
                    if stage == CHECK_HIGH_SHADOWS { WARM_OTHER_HIGH } else { WARM_OTHER },
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return;
            }
            state.stage.store(FINISHED, Ordering::Release);
        }
        _ => {}
    }
    commands.remove_resource::<Opening>();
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

// The demo and older worlds have no v2 water or sanctuary. They still need
// the render thread to confirm opaque draws and a quiet pipeline queue.
fn initial_draw_check(
    island: Option<&IslandAssets>,
    water: Option<&water_surface::BakedWater>,
    dressing: Option<&sanctuary_render::Dressing>,
    settings: Option<&crate::production_voxel_renderer::settings_runtime::PlayerSettingsState>,
) -> u8 {
    let Some(island) = island else { return CHECK_FINAL };
    if !island.spawned {
        return STREAMING;
    }
    if !island.v2 {
        return CHECK_FINAL;
    }
    if water.is_none() || dressing.is_some_and(|d| !d.initial_scenes_attached()) {
        return STREAMING;
    }
    if settings.is_some_and(|s| s.applied.graphics.shadow_quality == crate::player_settings::ShadowQuality::High) {
        CHECK_HIGH_SHADOWS
    } else {
        CHECK_DRAWS
    }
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
    mut caption: Query<&mut TextColor, With<Caption>>,
    chunks: Query<(Entity, &TerrainLod), Without<NoFrustumCulling>>,
    mut transition: Local<Transition>,
) {
    let now = time.elapsed_secs();
    let skip = keys.any_just_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let rect = window.single().ok().map(|w| cover(w.size()));
    if transition.start.is_none() && !skip {
        transition.start = Some(now);
        if let Some(stages) = state.render_stages.as_ref() {
            stages.mark_started(time.last_update().unwrap_or_else(std::time::Instant::now));
        }
        if renderer_benchmark::enabled() && std::env::var("ALIFE_RENDER_SCENERY_TRACE").as_deref() == Ok("observe") {
            return;
        }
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
                Caption,
                Node { position_type: PositionType::Absolute, bottom: percent(5), width: percent(100), ..default() },
                Text::new(if island.is_some() {
                    "Loading the island    •    Shift to skip"
                } else {
                    "Loading the world    •    Shift to skip"
                }),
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
    if state.stage.load(Ordering::Acquire) == STREAMING {
        let check = initial_draw_check(island.as_deref(), water.as_deref(), dressing.as_deref(), settings.as_deref());
        if state.render_stages.is_some() {
            transition.stages.observe_streaming(elapsed, check, state.compiled.load(Ordering::Relaxed));
        }
        state.stage.store(check, Ordering::Release);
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
            if let Ok(mut c) = caption.single_mut() {
                c.0.set_alpha(alpha);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_waits_for_draws_without_requiring_island_assets() {
        assert_eq!(initial_draw_check(None, None, None, None), CHECK_FINAL);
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
        render.record_frame(CHECK_HIGH_SHADOWS, 24);
        render.record_frame(CHECK_HIGH_SHADOWS, 7);
        render.record_complete(CHECK_HIGH_SHADOWS, 48);
        render.record_frame(CHECK_FINAL, 19);
        render.record_complete(CHECK_FINAL, 82);

        let line = stages.format_line(Some(0.45), Some(&render));
        assert!(line.starts_with("island_opening_stages "));
        assert!(!line.contains("island_opening "));
        assert!(line.contains(
            "mode=high_shadows first_frame_s=0.125 terrain_s=1.250 water_s=0.125 dressing_s=2.400 \
             streaming_s=2.400 streaming_frames=3 streaming_compiled=14 "
        ));
        assert!(line.contains(" primary_frames=2 primary_peak_wait=24 primary_compiled=48 "));
        assert!(line.contains(" final_frames=1 final_peak_wait=19 final_compiled=82 fade_s=0.450"));
        assert!(RenderStages::done_seconds(&render.primary_done_ms).is_some());
        if backdated.is_some() {
            assert!(RenderStages::done_seconds(&render.primary_done_ms).is_some_and(|s| s >= 0.25));
        }
        assert!(RenderStages::done_seconds(&render.final_done_ms).is_some());
        assert_eq!(
            (check_mode_label(CHECK_DRAWS), check_mode_label(CHECK_FINAL), check_mode_label(STREAMING)),
            ("draws", "direct_final", "streaming")
        );
    }
}
