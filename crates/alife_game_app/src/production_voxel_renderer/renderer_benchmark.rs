//! Opt-in presentation recording. No render readback and no display overlay.
use super::*;
use bevy::{
    core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transparent3d},
    render::{
        render_phase::{
            BinnedPhaseItem, BinnedRenderPhase, ViewBinnedRenderPhases, ViewSortedRenderPhases,
        },
        renderer::RenderAdapterInfo,
        view::window::ExtractedWindows,
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
    },
};
use std::time::Instant;

const PATH: &str = "ALIFE_RENDER_BENCHMARK_PATH";
const WARMUP: Duration = Duration::from_secs(20);
const SAMPLE: Duration = Duration::from_secs(25);

pub(crate) fn enabled() -> bool {
    std::env::var_os(PATH).is_some()
}

pub(super) fn install(app: &mut App) {
    let Some(path) = std::env::var_os(PATH) else {
        return;
    };
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app
            .insert_resource(Recording {
                path: PathBuf::from(path),
                terrain_ready_at: None,
                start_tick: 0,
                tick: 0,
                residents: 0,
                authority_error: None,
                previous: None,
                #[cfg(feature = "gpu-runtime")]
                profile: Default::default(),
                #[cfg(feature = "gpu-runtime")]
                baseline: Default::default(),
                frames: Vec::new(),
                finished: false,
            })
            .add_systems(ExtractSchedule, extract_tick)
            .add_systems(Render, sample.in_set(RenderSystems::Cleanup));
    }
}

#[derive(Resource)]
struct Recording {
    path: PathBuf,
    terrain_ready_at: Option<Instant>,
    start_tick: u64,
    tick: u64,
    residents: usize,
    authority_error: Option<String>,
    previous: Option<Instant>,
    #[cfg(feature = "gpu-runtime")]
    profile: crate::bevy_shell::ProductionTickProfile,
    #[cfg(feature = "gpu-runtime")]
    baseline: crate::bevy_shell::ProductionTickProfile,
    frames: Vec<Frame>,
    finished: bool,
}

#[derive(serde::Serialize)]
struct Frame {
    ms: f64,
    draw_groups: usize,
    instances: usize,
}

fn extract_tick(
    frame: Extract<Option<Res<LiveBrainPresentationFrameResource>>>,
    terrain: Extract<Option<Res<island::IslandAssets>>>,
    water: Extract<Option<Res<island::water_surface::BakedWater>>>,
    #[cfg(feature = "gpu-runtime")] authority: Extract<
        Option<Res<ProductionGpuBrainAuthorityResource>>,
    >,
    #[cfg(feature = "gpu-runtime")] profile: Extract<
        Option<Res<crate::bevy_shell::ProductionTickProfile>>,
    >,
    mut recording: ResMut<Recording>,
) {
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
    recording.frames.push(Frame {
        ms: (now - previous).as_secs_f64() * 1000.,
        draw_groups: draws,
        instances,
    });
    if ready_at.elapsed() < WARMUP + SAMPLE {
        return;
    }
    let mut sorted_ms: Vec<f64> = recording.frames.iter().map(|frame| frame.ms).collect();
    let seconds = sorted_ms.iter().sum::<f64>() / 1000.;
    sorted_ms.sort_by(f64::total_cmp);
    let count = sorted_ms.len();
    let ticks = recording.tick.saturating_sub(recording.start_tick);
    let evidence = serde_json::json!({
        "adapter": adapter.name,
        "graphics_backend": format!("{:?}", adapter.backend),
        "render_extent": [window.physical_width, window.physical_height],
        "seconds": seconds,
        "frame_count": count,
        "fps": count as f64 / seconds,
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
