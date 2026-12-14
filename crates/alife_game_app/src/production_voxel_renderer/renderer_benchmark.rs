//! Opt-in presentation recording. GPU queries are a separate, optional run
//! so normal frame pacing measurements never pay for the query readback.
use super::*;
use bevy::{
    app::{First, Last},
    core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transparent3d},
    diagnostic::DiagnosticsStore,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_phase::{
            BinnedPhaseItem, BinnedRenderPhase, ViewBinnedRenderPhases, ViewSortedRenderPhases,
        },
        renderer::RenderAdapterInfo,
        view::window::{prepare_windows, ExtractedWindows},
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::time::Instant;

const PATH: &str = "ALIFE_RENDER_BENCHMARK_PATH";
const WARMUP: Duration = Duration::from_secs(20);
const SAMPLE: Duration = Duration::from_secs(25);

// Long walks can reach a landmark after the normal 25-second recording.
// Preserve the standard warm-up and minimum duration for comparisons.
fn sample_duration(seconds: Option<&str>) -> Duration {
    seconds
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|seconds| (SAMPLE.as_secs()..=600).contains(seconds))
        .map_or(SAMPLE, Duration::from_secs)
}

pub(crate) fn enabled() -> bool {
    std::env::var_os(PATH).is_some()
}

// Normal renderer samples measure headroom. A paced sample keeps the
// player's presentation policy while leaving benchmark audio disabled.
// The explicit throughput CLI always retains its uncapped semantics.
fn bypass_limits(throughput: bool, recording: bool, paced: Option<&str>) -> bool {
    throughput || (recording && paced != Some("1"))
}

pub(crate) fn uncapped(throughput: bool) -> bool {
    bypass_limits(
        throughput,
        enabled(),
        std::env::var("ALIFE_RENDER_BENCHMARK_PACED")
            .ok()
            .as_deref(),
    )
}

pub(super) fn install(app: &mut App) {
    let Some(path) = std::env::var_os(PATH) else {
        return;
    };
    let profile_passes = std::env::var("ALIFE_RENDER_PASS_TIMINGS").as_deref() == Ok("1");
    if profile_passes && !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
        app.add_plugins(RenderDiagnosticsPlugin);
    }
    app.init_resource::<UpdateTiming>()
        .add_systems(First, start_update)
        .add_systems(Last, finish_update.before(settings_runtime::FramePacing));
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .insert_resource(Recording {
                path: PathBuf::from(path),
                bypass_limits: false,
                duration: sample_duration(
                    std::env::var("ALIFE_RENDER_BENCHMARK_SECONDS")
                        .ok()
                        .as_deref(),
                ),
                follow: None,
                terrain_ready_at: None,
                start_tick: 0,
                tick: 0,
                residents: 0,
                authority_error: None,
                previous: None,
                extracted_at: Instant::now(),
                marks: FrameMarks::default(),
                update_ms: 0.,
                route: "world",
                #[cfg(feature = "gpu-runtime")]
                profile: Default::default(),
                #[cfg(feature = "gpu-runtime")]
                baseline: Default::default(),
                frames: Vec::new(),
                passes: profile_passes.then(Default::default),
                finished: false,
            })
            .add_systems(ExtractSchedule, extract_tick)
            .add_systems(
                Render,
                (
                    mark_before_surface
                        .before(prepare_windows)
                        .in_set(RenderSystems::ManageViews),
                    mark_after_surface
                        .after(prepare_windows)
                        .in_set(RenderSystems::ManageViews),
                    mark_before_render
                        .after(RenderSystems::Prepare)
                        .before(RenderSystems::Render),
                ),
            )
            .add_systems(Render, sample.in_set(RenderSystems::Cleanup));
    }
}

// Measure the main app before its optional frame limiter. Bevy can overlap
// this work with rendering, so the two intervals must not be added together.
#[derive(Resource, Default)]
struct UpdateTiming {
    start: Option<Instant>,
    last: Option<Instant>,
    gap_ms: f64,
    key_down: bool,
    ms: f64,
}

fn start_update(mut timing: ResMut<UpdateTiming>) {
    let now = Instant::now();
    timing.gap_ms = timing.last.map_or(0., |last| elapsed_ms(last, now));
    timing.start = Some(now);
}

fn finish_update(mut timing: ResMut<UpdateTiming>, keys: Option<Res<ButtonInput<KeyCode>>>) {
    // Only record the edge. Typed text and key identities stay out of the trace.
    timing.key_down = keys.is_some_and(|keys| keys.get_just_pressed().next().is_some());
    if let Some(start) = timing.start.take() {
        let now = Instant::now();
        timing.ms = elapsed_ms(start, now);
        timing.last = Some(now);
    }
}

fn elapsed_ms(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() * 1000.
}

#[derive(Default)]
struct FrameMarks {
    update_gap_ms: f64,
    key_down: bool,
    before_surface: Option<Instant>,
    after_surface: Option<Instant>,
    before_render: Option<Instant>,
}

fn mark_before_surface(mut recording: ResMut<Recording>) {
    recording.marks.before_surface = Some(Instant::now());
}

fn mark_after_surface(mut recording: ResMut<Recording>) {
    recording.marks.after_surface = Some(Instant::now());
}

fn mark_before_render(mut recording: ResMut<Recording>) {
    recording.marks.before_render = Some(Instant::now());
}

#[derive(Resource)]
struct Recording {
    path: PathBuf,
    bypass_limits: bool,
    duration: Duration,
    follow: Option<FollowSample>,
    terrain_ready_at: Option<Instant>,
    start_tick: u64,
    tick: u64,
    residents: usize,
    authority_error: Option<String>,
    previous: Option<Instant>,
    extracted_at: Instant,
    marks: FrameMarks,
    update_ms: f64,
    route: &'static str,
    #[cfg(feature = "gpu-runtime")]
    profile: crate::bevy_shell::ProductionTickProfile,
    #[cfg(feature = "gpu-runtime")]
    baseline: crate::bevy_shell::ProductionTickProfile,
    frames: Vec<Frame>,
    passes: Option<std::collections::BTreeMap<String, PassSamples>>,
    finished: bool,
}

#[derive(Default)]
struct PassSamples {
    last: Option<bevy::platform::time::Instant>,
    ms: Vec<f64>,
}

impl PassSamples {
    fn collect(&mut self, diagnostic: &bevy::diagnostic::Diagnostic, sampling: bool) {
        let Some(latest) = diagnostic.measurement() else {
            return;
        };
        // Bevy can publish several views under one path together. Sum that
        // batch once, even when readback skips the next display frame.
        if self.last.replace(latest.time) == Some(latest.time) || !sampling {
            return;
        }
        let ms: f64 = diagnostic
            .measurements()
            .filter(|m| m.time == latest.time)
            .map(|m| m.value)
            .sum();
        if ms.is_finite() && ms >= 0.0 {
            self.ms.push(ms);
        }
    }
}

#[derive(Clone, Copy, serde::Serialize)]
struct FollowSample {
    position: [f32; 3],
    camera_distance: f32,
}

#[derive(serde::Serialize)]
struct Frame {
    ms: f64,
    route: &'static str,
    update_ms: f64,
    // End of the preceding update to start of this one, including pacing,
    // render synchronization and window event processing.
    update_gap_ms: f64,
    key_down: bool,
    // Wall-clock brackets, not GPU timestamps. Other scheduled work can
    // overlap prepare_windows, which acquires the presentation surface.
    surface_phase_ms: Option<f64>,
    render_to_cleanup_ms: Option<f64>,
    // Wall time from extract_tick to render cleanup, including driver waits.
    extract_to_cleanup_ms: f64,
    // Track which published pose the renderer received, so stalls on a
    // simulation commit can be distinguished from ordinary display frames.
    world_tick: u64,
    #[cfg(feature = "gpu-runtime")]
    input_wait_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    follow: Option<FollowSample>,
    waiting_pipelines: usize,
    draw_groups: usize,
    instances: usize,
}

fn extract_tick(
    timing: Extract<Res<UpdateTiming>>,
    menu: Extract<Option<Res<menu::MenuState>>>,
    settings: Extract<Option<Res<settings_runtime::PlayerSettingsState>>>,
    diagnostics: Extract<Option<Res<DiagnosticsStore>>>,
    frame: Extract<Option<Res<LiveBrainPresentationFrameResource>>>,
    terrain: Extract<Option<Res<island::IslandAssets>>>,
    cameras: Extract<bevy::prelude::Query<&Transform, With<Fvr03ProductionVoxelCamera>>>,
    water: Extract<Option<Res<island::water_surface::BakedWater>>>,
    #[cfg(feature = "gpu-runtime")] authority: Extract<
        Option<Res<ProductionGpuBrainAuthorityResource>>,
    >,
    #[cfg(feature = "gpu-runtime")] profile: Extract<
        Option<Res<crate::bevy_shell::ProductionTickProfile>>,
    >,
    mut recording: ResMut<Recording>,
) {
    if recording.finished {
        return;
    }
    recording.extracted_at = Instant::now();
    recording.marks = FrameMarks {
        update_gap_ms: timing.gap_ms,
        key_down: timing.key_down,
        ..Default::default()
    };
    recording.update_ms = timing.ms;
    recording.route = match menu.as_deref() {
        Some(state) if menu::settings_open(state) => "settings",
        Some(state) if menu::is_open(state) => "menu",
        _ => "world",
    };
    recording.bypass_limits = settings.as_ref().is_some_and(|s| s.record_performance);
    recording.follow = terrain.as_ref().and_then(|assets| {
        let target = assets.follow_focus?;
        Some(FollowSample {
            position: target.to_array(),
            camera_distance: cameras.iter().next()?.translation.distance(target),
        })
    });
    let sampling = recording.previous.is_some();
    if let (Some(passes), Some(store)) = (&mut recording.passes, diagnostics.as_ref()) {
        for diagnostic in store.iter() {
            let Some(name) = diagnostic.path().as_str().strip_suffix("/elapsed_gpu") else {
                continue;
            };
            if let Some(pass) = passes.get_mut(name) {
                pass.collect(diagnostic, sampling);
            } else {
                let mut pass = PassSamples::default();
                pass.collect(diagnostic, sampling);
                passes.insert(name.to_owned(), pass);
            }
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(profile) = profile.as_ref() {
        recording.profile = **profile;
    }
    if let Some(frame) = frame.as_ref() {
        recording.tick = frame.current.authoritative_world_tick.raw();
        if recording.residents == 0 {
            recording.residents = frame
                .current
                .objects()
                .filter(|object| object.kind == WorldObjectKind::Agent)
                .count();
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if recording.authority_error.is_none() {
        if let Some(reason) = authority
            .as_ref()
            .and_then(|authority| authority.telemetry.unavailable_reason.as_ref())
        {
            eprintln!("Renderer benchmark: {reason}");
            recording.authority_error = Some(reason.clone());
        }
    }
    if recording.terrain_ready_at.is_none()
        && terrain.as_ref().is_some_and(|terrain| terrain.spawned)
        && water.is_some()
    {
        recording.terrain_ready_at = Some(Instant::now());
    }
}

fn sample(
    mut recording: ResMut<Recording>,
    pipelines: Res<bevy::render::render_resource::PipelineCache>,
    adapter: Res<RenderAdapterInfo>,
    windows: Res<ExtractedWindows>,
    opaque: Res<ViewBinnedRenderPhases<Opaque3d>>,
    masked: Res<ViewBinnedRenderPhases<AlphaMask3d>>,
    blended: Res<ViewSortedRenderPhases<Transparent3d>>,
) {
    let Some(ready_at) = recording.terrain_ready_at else {
        return;
    };
    if recording.finished || ready_at.elapsed() < WARMUP {
        return;
    }
    let Some(window) = windows.primary.and_then(|entity| windows.get(&entity)) else {
        return;
    };
    let now = Instant::now();
    let Some(previous) = recording.previous.replace(now) else {
        recording.start_tick = recording.tick;
        #[cfg(feature = "gpu-runtime")]
        {
            recording.baseline = recording.profile;
        }
        return;
    };
    let (mut draws, mut instances) = (0, 0);
    for (groups, items) in opaque
        .values()
        .map(count_binned)
        .chain(masked.values().map(count_binned))
    {
        draws += groups;
        instances += items;
    }
    for phase in blended.values() {
        draws += phase.items.len();
        instances += phase.items.len();
    }
    let world_tick = recording.tick;
    let route = recording.route;
    let update_ms = recording.update_ms;
    let extract_to_cleanup_ms = now
        .saturating_duration_since(recording.extracted_at)
        .as_secs_f64()
        * 1000.;
    let follow = recording.follow;
    #[cfg(feature = "gpu-runtime")]
    let input_wait_ms = {
        let waited = recording.profile.input_wait_ns;
        let delta = waited.saturating_sub(recording.baseline.input_wait_ns);
        recording.baseline.input_wait_ns = waited;
        delta as f64 / 1_000_000.
    };
    let marks = std::mem::take(&mut recording.marks);
    recording.frames.push(Frame {
        route,
        update_ms,
        update_gap_ms: marks.update_gap_ms,
        key_down: marks.key_down,
        surface_phase_ms: marks
            .before_surface
            .zip(marks.after_surface)
            .map(|(a, b)| elapsed_ms(a, b)),
        render_to_cleanup_ms: marks.before_render.map(|a| elapsed_ms(a, now)),
        extract_to_cleanup_ms,
        #[cfg(feature = "gpu-runtime")]
        input_wait_ms,
        ms: (now - previous).as_secs_f64() * 1000.,
        world_tick,
        follow,
        waiting_pipelines: pipelines.waiting_pipelines().count(),
        draw_groups: draws,
        instances,
    });
    if ready_at.elapsed() < WARMUP + recording.duration {
        return;
    }
    // Anchor outside event logs to the last measured frame, before sorting
    // and writing a potentially large trace to disk.
    let ended_at_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs_f64() * 1000. - elapsed_ms(now, Instant::now()));
    let mut sorted_ms: Vec<f64> = recording.frames.iter().map(|frame| frame.ms).collect();
    let seconds = sorted_ms.iter().sum::<f64>() / 1000.;
    sorted_ms.sort_by(f64::total_cmp);
    let count = sorted_ms.len();
    let ticks = recording.tick.saturating_sub(recording.start_tick);
    let mut evidence = serde_json::json!({
        "adapter": adapter.name,
        "graphics_backend": format!("{:?}", adapter.backend),
        "render_extent": [window.physical_width, window.physical_height],
        "warmup_seconds": WARMUP.as_secs(),
        "requested_seconds": recording.duration.as_secs(),
        "ended_at_unix_ms": ended_at_unix_ms,
        "seconds": seconds,
        "frame_count": count,
        "fps": count as f64 / seconds,
        "bypassed_display_limits": recording.bypass_limits,
        "p50_ms": sorted_ms[count / 2],
        "p99_ms": sorted_ms[(count as f64 * 0.99).ceil() as usize - 1],
        "frames_within_60hz_budget": sorted_ms.partition_point(|ms| *ms <= 1000. / 60.),
        "p95_ms": sorted_ms[(count as f64 * 0.95).ceil() as usize - 1],
        "committed_world_ticks": ticks,
        "authoritative_residents_at_startup": recording.residents,
        "authority_error": recording.authority_error,
        "world_ticks_per_second": ticks as f64 / seconds,
        "main_3d_draw_groups_mean": recording.frames.iter().map(|row| row.draw_groups).sum::<usize>() as f64 / count as f64,
        "main_3d_mesh_instances_mean": recording.frames.iter().map(|row| row.instances).sum::<usize>() as f64 / count as f64,
        "frames": recording.frames,
    });
    if let Some(passes) = &mut recording.passes {
        let mut results = serde_json::Map::new();
        for (name, pass) in passes {
            let n = pass.ms.len();
            if n == 0 {
                continue;
            }
            pass.ms.sort_unstable_by(f64::total_cmp);
            results.insert(
                name.clone(),
                serde_json::json!({
                    "samples": n,
                    "mean_ms": pass.ms.iter().sum::<f64>() / n as f64,
                    "p95_ms": pass.ms[(n * 95).div_ceil(100) - 1],
                }),
            );
        }
        evidence["gpu_pass_timings"] = serde_json::Value::Object(results);
    }
    #[cfg(feature = "gpu-runtime")]
    let evidence = {
        let mut evidence = evidence;
        evidence["runtime_stages"] = serde_json::json!(recording
            .profile
            .runtime
            .delta_from(recording.baseline.runtime));
        evidence["presentation_publication_ns"] = serde_json::json!(recording
            .profile
            .publication_ns
            .saturating_sub(recording.baseline.publication_ns));
        evidence["presentation_preparation_ns"] = serde_json::json!(recording
            .profile
            .preparation_ns
            .saturating_sub(recording.baseline.preparation_ns));
        evidence["worker_committed_ticks"] = serde_json::json!(recording
            .profile
            .worker_ticks
            .saturating_sub(recording.baseline.worker_ticks));
        evidence["neural_gpu_timestamp_samples"] =
            serde_json::json!(recording.profile.gpu_samples - recording.baseline.gpu_samples);
        evidence["neural_gpu_inference_ns"] = serde_json::json!(
            recording.profile.gpu_inference_ns - recording.baseline.gpu_inference_ns
        );
        evidence["neural_gpu_plasticity_ns"] = serde_json::json!(
            recording.profile.gpu_plasticity_ns - recording.baseline.gpu_plasticity_ns
        );
        evidence
    };
    if let Err(error) = fs::write(&recording.path, evidence.to_string()) {
        eprintln!("Renderer benchmark write failed: {error}");
    }
    recording.finished = true;
}

#[test]
fn only_explicit_paced_renderer_samples_keep_the_players_limits() {
    assert!(!bypass_limits(false, false, None));
    assert!(bypass_limits(false, true, None));
    assert!(bypass_limits(false, true, Some("0")));
    assert!(!bypass_limits(false, true, Some("1")));
    assert!(bypass_limits(true, true, Some("1")));
}

#[test]
fn renderer_benchmark_can_extend_but_never_shorten_the_sample() {
    for value in [None, Some("0"), Some("24"), Some("bad"), Some("601")] {
        assert_eq!(sample_duration(value), SAMPLE);
    }
    assert_eq!(sample_duration(Some("90")), Duration::from_secs(90));
}

fn count_binned<B: BinnedPhaseItem>(phase: &BinnedRenderPhase<B>) -> (usize, usize) {
    let mut draws = phase.multidrawable_meshes.len() + phase.batchable_meshes.len();
    let mut instances = phase
        .multidrawable_meshes
        .values()
        .flat_map(|set| set.values())
        .chain(phase.batchable_meshes.values())
        .map(|bin| bin.entities().len())
        .sum();
    for bin in phase.unbatchable_meshes.values() {
        let entities = bin.entities.len();
        draws += entities;
        instances += entities;
    }
    (draws, instances)
}
