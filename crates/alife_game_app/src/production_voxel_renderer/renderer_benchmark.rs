//! Opt-in presentation recording.
use super::*;
use bevy::{
    app::{First, Last},
    core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transparent3d},
    diagnostic::DiagnosticsStore,
    pbr::{MeshInputUniform, MeshUniform},
    prelude::Query,
    render::{
        batching::gpu_preprocessing::BatchedInstanceBuffers,
        diagnostic::RenderDiagnosticsPlugin,
        render_phase::{BinnedPhaseItem, ViewBinnedRenderPhases, ViewSortedRenderPhases},
        renderer::RenderAdapterInfo,
        view::window::{prepare_windows, ExtractedWindow},
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::time::Instant;

const PATH: &str = "ALIFE_RENDER_BENCHMARK_PATH";
const WARMUP: Duration = Duration::from_secs(20);
const SAMPLE: Duration = Duration::from_secs(25);

// Set when the loading cover comes off. Island resources never appear in
// the demo, and even on the island the meshes can precede ready pipelines.
#[derive(Resource)]
pub(super) struct WorldVisible;

fn sample_duration(seconds: Option<&str>) -> Duration {
    seconds
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|s| (SAMPLE.as_secs()..=600).contains(s))
        .map_or(SAMPLE, Duration::from_secs)
}

pub(crate) fn enabled() -> bool {
    std::env::var_os(PATH).is_some()
}

fn bypass_limits(throughput: bool, recording: bool, paced: Option<&str>) -> bool {
    throughput || (recording && paced != Some("1"))
}

pub(crate) fn uncapped(throughput: bool) -> bool {
    bypass_limits(throughput, enabled(), std::env::var("ALIFE_RENDER_BENCHMARK_PACED").ok().as_deref())
}

pub(super) fn install(app: &mut App) {
    let Some(path) = std::env::var_os(PATH) else { return };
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
                duration: sample_duration(std::env::var("ALIFE_RENDER_BENCHMARK_SECONDS").ok().as_deref()),
                follow: None,
                world_ready_at: None,
                start_tick: 0,
                tick: 0,
                residents: 0,
                authority_error: None,
                previous: None,
                extracted_at: Instant::now(),
                marks: FrameMarks::default(),
                update_ms: 0.0,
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
                    (|mut r: ResMut<Recording>| r.marks.before_surface = Some(Instant::now()))
                        .before(prepare_windows)
                        .in_set(RenderSystems::PrepareViews),
                    (|mut r: ResMut<Recording>| r.marks.after_surface = Some(Instant::now()))
                        .after(prepare_windows)
                        .in_set(RenderSystems::PrepareViews),
                    (|mut r: ResMut<Recording>| r.marks.before_render = Some(Instant::now()))
                        .after(RenderSystems::Prepare)
                        .before(RenderSystems::Render),
                ),
            )
            .add_systems(Render, sample.in_set(RenderSystems::Cleanup));
    }
}

#[derive(Resource, Default)]
struct UpdateTiming {
    start: Option<Instant>,
    last: Option<Instant>,
    gap_ms: f64,
    key_down: bool,
    ms: f64,
}
fn elapsed_ms(start: Instant, end: Instant) -> f64 {
    end.saturating_duration_since(start).as_secs_f64() * 1000.0
}
fn start_update(mut t: ResMut<UpdateTiming>) {
    let now = Instant::now();
    t.gap_ms = t.last.map_or(0.0, |l| elapsed_ms(l, now));
    t.start = Some(now);
}
fn finish_update(mut t: ResMut<UpdateTiming>, keys: Option<Res<ButtonInput<KeyCode>>>) {
    t.key_down = keys.is_some_and(|k| k.get_just_pressed().next().is_some());
    if let Some(s) = t.start.take() {
        let now = Instant::now();
        t.ms = elapsed_ms(s, now);
        t.last = Some(now);
    }
}

#[derive(Default)]
struct FrameMarks {
    update_gap_ms: f64,
    key_down: bool,
    before_surface: Option<Instant>,
    after_surface: Option<Instant>,
    before_render: Option<Instant>,
}

#[derive(Resource)]
struct Recording {
    path: PathBuf,
    bypass_limits: bool,
    duration: Duration,
    follow: Option<FollowSample>,
    world_ready_at: Option<Instant>,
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
    passes: Option<BTreeMap<String, PassSamples>>,
    finished: bool,
}

#[derive(Default)]
struct PassSamples {
    last: Option<bevy::platform::time::Instant>,
    ms: Vec<f64>,
}
impl PassSamples {
    fn collect(&mut self, diagnostic: &bevy::diagnostic::Diagnostic, sampling: bool) {
        let Some(latest) = diagnostic.measurement() else { return };
        if self.last.replace(latest.time) == Some(latest.time) || !sampling {
            return;
        }
        let ms: f64 = diagnostic.measurements().filter(|m| m.time == latest.time).map(|m| m.value).sum();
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
    update_gap_ms: f64,
    key_down: bool,
    surface_phase_ms: Option<f64>,
    render_to_cleanup_ms: Option<f64>,
    extract_to_cleanup_ms: f64,
    world_tick: u64,
    #[cfg(feature = "gpu-runtime")]
    input_wait_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    follow: Option<FollowSample>,
    waiting_pipelines: usize,
    draw_groups: usize,
    instances: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
fn extract_tick(
    timing: Extract<Res<UpdateTiming>>,
    menu: Extract<Option<Res<menu::MenuState>>>,
    settings: Extract<Option<Res<settings_runtime::PlayerSettingsState>>>,
    diagnostics: Extract<Option<Res<DiagnosticsStore>>>,
    frame: Extract<Option<Res<LiveBrainPresentationFrameResource>>>,
    terrain: Extract<Option<Res<island::IslandAssets>>>,
    cameras: Extract<bevy::prelude::Query<&Transform, With<Fvr03ProductionVoxelCamera>>>,
    visible: Extract<Option<Res<WorldVisible>>>,
    #[cfg(feature = "gpu-runtime")] authority: Extract<Option<Res<ProductionGpuBrainAuthorityResource>>>,
    #[cfg(feature = "gpu-runtime")] profile: Extract<Option<Res<crate::bevy_shell::ProductionTickProfile>>>,
    mut recording: ResMut<Recording>,
) {
    if recording.finished {
        return;
    }
    recording.extracted_at = Instant::now();
    recording.marks = FrameMarks { update_gap_ms: timing.gap_ms, key_down: timing.key_down, ..Default::default() };
    recording.update_ms = timing.ms;
    recording.route = match menu.as_deref() {
        Some(s) if menu::settings_open(s) => "settings",
        Some(s) if menu::is_open(s) => "menu",
        _ => "world",
    };
    recording.bypass_limits = settings.as_ref().is_some_and(|s| s.record_performance);
    recording.follow = terrain.as_ref().and_then(|a| {
        let target = a.follow_focus?;
        Some(FollowSample {
            position: target.to_array(),
            camera_distance: cameras.iter().next()?.translation.distance(target),
        })
    });
    let sampling = recording.previous.is_some();
    if let (Some(passes), Some(store)) = (&mut recording.passes, diagnostics.as_ref()) {
        for d in store.iter() {
            let Some(name) = d.path().as_str().strip_suffix("/elapsed_gpu") else { continue };
            passes.entry(name.to_owned()).or_default().collect(d, sampling);
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(p) = profile.as_ref() {
        recording.profile = **p;
    }
    if let Some(f) = frame.as_ref() {
        recording.tick = f.current.authoritative_world_tick.raw();
        if recording.residents == 0 {
            recording.residents = f.current.objects().filter(|o| o.kind == WorldObjectKind::Agent).count();
        }
    }
    #[cfg(feature = "gpu-runtime")]
    if recording.authority_error.is_none() {
        if let Some(reason) = authority.as_ref().and_then(|a| a.telemetry.unavailable_reason.as_ref()) {
            eprintln!("Renderer benchmark: {reason}");
            recording.authority_error = Some(reason.clone());
        }
    }
    if recording.world_ready_at.is_none() && visible.is_some() {
        recording.world_ready_at = Some(Instant::now());
    }
}

type MeshBuffers = BatchedInstanceBuffers<MeshUniform, MeshInputUniform>;

fn sample(
    mut recording: ResMut<Recording>,
    pipelines: Res<bevy::render::render_resource::PipelineCache>,
    adapter: Res<RenderAdapterInfo>,
    windows: Query<&ExtractedWindow, With<bevy::window::PrimaryWindow>>,
    (opaque, masked): (Res<ViewBinnedRenderPhases<Opaque3d>>, Res<ViewBinnedRenderPhases<AlphaMask3d>>),
    buffers: Option<Res<MeshBuffers>>,
    blended: Res<ViewSortedRenderPhases<Transparent3d>>,
) {
    let Some(ready_at) = recording.world_ready_at.filter(|t| !recording.finished && t.elapsed() >= WARMUP) else {
        return;
    };
    let Ok(window) = windows.single() else { return };
    let now = Instant::now();
    let Some(previous) = recording.previous.replace(now) else {
        recording.start_tick = recording.tick;
        #[cfg(feature = "gpu-runtime")]
        {
            recording.baseline = recording.profile;
        }
        return;
    };
    let (opaque_draws, opaque_instances) = count_binned(&opaque, buffers.as_deref());
    let (masked_draws, masked_instances) = count_binned(&masked, buffers.as_deref());
    let transparent = blended.values().map(|p| p.items.len()).sum::<usize>();
    let draws = opaque_draws + masked_draws + transparent;
    let instances = opaque_instances.zip(masked_instances).map(|(a, b)| a + b + transparent);
    #[cfg(feature = "gpu-runtime")]
    let input_wait_ms = {
        let w = recording.profile.input_wait_ns;
        let d = w.saturating_sub(recording.baseline.input_wait_ns);
        recording.baseline.input_wait_ns = w;
        d as f64 / 1_000_000.0
    };
    let marks = std::mem::take(&mut recording.marks);
    let (route, update_ms, world_tick, follow, extract_to_cleanup_ms) = (
        recording.route,
        recording.update_ms,
        recording.tick,
        recording.follow,
        elapsed_ms(recording.extracted_at, now),
    );
    recording.frames.push(Frame {
        route,
        update_ms,
        update_gap_ms: marks.update_gap_ms,
        key_down: marks.key_down,
        surface_phase_ms: marks.before_surface.zip(marks.after_surface).map(|(a, b)| elapsed_ms(a, b)),
        render_to_cleanup_ms: marks.before_render.map(|a| elapsed_ms(a, now)),
        extract_to_cleanup_ms,
        #[cfg(feature = "gpu-runtime")]
        input_wait_ms,
        ms: (now - previous).as_secs_f64() * 1000.0,
        world_tick,
        follow,
        waiting_pipelines: pipelines.waiting_pipelines().count(),
        draw_groups: draws,
        instances,
    });
    if ready_at.elapsed() < WARMUP + recording.duration {
        return;
    }
    let ended_at_unix_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs_f64() * 1000.0 - elapsed_ms(now, Instant::now()));
    let mut sorted_ms: Vec<f64> = recording.frames.iter().map(|f| f.ms).collect();
    let seconds = sorted_ms.iter().sum::<f64>() / 1000.0;
    sorted_ms.sort_by(f64::total_cmp);
    let count = sorted_ms.len();
    let ticks = recording.tick.saturating_sub(recording.start_tick);
    let mut evidence = serde_json::json!({
        "adapter": adapter.name, "graphics_backend": format!("{:?}", adapter.backend),
        "render_extent": [window.physical_width, window.physical_height],
        "warmup_seconds": WARMUP.as_secs(), "requested_seconds": recording.duration.as_secs(),
        "ended_at_unix_ms": ended_at_unix_ms, "seconds": seconds, "frame_count": count,
        "fps": count as f64 / seconds, "bypassed_display_limits": recording.bypass_limits,
        "p50_ms": sorted_ms[count / 2],
        "p95_ms": sorted_ms[(count as f64 * 0.95).ceil() as usize - 1],
        "p99_ms": sorted_ms[(count as f64 * 0.99).ceil() as usize - 1],
        "frames_within_60hz_budget": sorted_ms.partition_point(|ms| *ms <= 1000.0 / 60.0),
        "committed_world_ticks": ticks, "authoritative_residents_at_startup": recording.residents,
        "authority_error": recording.authority_error, "world_ticks_per_second": ticks as f64 / seconds,
        "main_3d_draw_groups_mean": recording.frames.iter().map(|r| r.draw_groups).sum::<usize>() as f64 / count as f64,
        "main_3d_mesh_instances_mean": recording.frames.iter().map(|r| r.instances).sum::<Option<usize>>().map(|n| n as f64 / count as f64),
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
            results.insert(name.clone(), serde_json::json!({
                "samples": n, "mean_ms": pass.ms.iter().sum::<f64>() / n as f64, "p95_ms": pass.ms[(n * 95).div_ceil(100) - 1],
            }));
        }
        evidence["gpu_pass_timings"] = serde_json::Value::Object(results);
    }
    #[cfg(feature = "gpu-runtime")]
    {
        let (p, b) = (recording.profile, recording.baseline);
        let runtime_delta = p.runtime.delta_from(b.runtime);
        let presentation_publication_ns = p.publication_ns.saturating_sub(b.publication_ns);
        let presentation_preparation_ns = p.preparation_ns.saturating_sub(b.preparation_ns);
        evidence["runtime_stages"] = serde_json::json!(runtime_delta);
        evidence["runtime_timing_summary"] = runtime_delta.timing_summary_json();
        evidence["presentation_publication_ns"] = serde_json::json!(presentation_publication_ns);
        evidence["presentation_preparation_ns"] = serde_json::json!(presentation_preparation_ns);
        evidence["presentation_publish_only_wall_ns"] =
            serde_json::json!(presentation_publication_ns.saturating_sub(presentation_preparation_ns));
        evidence["worker_committed_ticks"] = serde_json::json!(p.worker_ticks.saturating_sub(b.worker_ticks));
        evidence["neural_gpu_timestamp_samples"] = serde_json::json!(p.gpu_samples.saturating_sub(b.gpu_samples));
        evidence["neural_gpu_inference_ns"] = serde_json::json!(p.gpu_inference_ns.saturating_sub(b.gpu_inference_ns));
        evidence["neural_gpu_plasticity_ns"] =
            serde_json::json!(p.gpu_plasticity_ns.saturating_sub(b.gpu_plasticity_ns));
    }
    if let Err(err) = fs::write(&recording.path, evidence.to_string()) {
        eprintln!("Renderer benchmark write failed: {err}");
    }
    recording.finished = true;
}

fn count_binned<B: BinnedPhaseItem>(
    phases: &ViewBinnedRenderPhases<B>,
    buffers: Option<&MeshBuffers>,
) -> (usize, Option<usize>) {
    let mut draws = 0;
    let mut instances = 0;
    let mut multidraw = false;
    for phase in phases.values() {
        multidraw |= !phase.multidrawable_meshes.is_empty();
        draws += phase.multidrawable_meshes.len() + phase.batchable_meshes.len();
        instances += phase.batchable_meshes.values().map(|b| b.entities().len()).sum::<usize>();
        for bin in phase.unbatchable_meshes.values() {
            draws += bin.entities.len();
            instances += bin.entities.len();
        }
    }
    if !multidraw {
        return (draws, Some(instances));
    }
    // GPU preprocessing reserves one mesh uniform per instance across all views
    // of this phase, including ordinary batches. Read the logical length before
    // the next extract clears it. Never count those batches twice.
    let all_instances =
        buffers.and_then(|b| b.phase_instance_buffers.get(&std::any::TypeId::of::<B>())).map(|b| b.data_buffer.len());
    (draws, all_instances)
}

#[test]
fn benchmark_pacing_and_duration_bounds() {
    assert!(
        !bypass_limits(false, false, None)
            && bypass_limits(false, true, None)
            && !bypass_limits(false, true, Some("1"))
            && bypass_limits(true, true, Some("1"))
    );
    for v in [None, Some("0"), Some("24"), Some("bad"), Some("601")] {
        assert_eq!(sample_duration(v), SAMPLE);
    }
    assert_eq!(sample_duration(Some("90")), Duration::from_secs(90));
}
