//! Production Bevy shell for the canonical Vulkan voxel frontend.

pub fn run_production_voxel_player_window(
    launch: &VoxelLaunchConfig,
) -> Result<Option<VoxelLaunchSummary>, GameAppShellError> {
    let launch = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    run_production_voxel_frontend_window(&launch).map(Some)
}

mod live_tick_worker;

pub(crate) use live_tick_worker::{run_command as run_authoritative_command, LastCommittedIslandClimate};

#[cfg(feature = "gpu-tests")]
#[doc(hidden)]
pub fn enable_authoritative_worker_for_test(app: &mut bevy::prelude::App) {
    live_tick_worker::install(app);
}

#[cfg(feature = "gpu-tests")]
#[doc(hidden)]
pub fn authoritative_worker_idle_for_test(app: &bevy::prelude::App) -> bool {
    app.world().get_non_send::<BrainRuntime>().is_some()
}

#[cfg(feature = "gpu-tests")]
#[doc(hidden)]
pub fn authoritative_persistence_diagnostics_for_test(app: &bevy::prelude::App) -> String {
    let world = app.world();
    let schedule = world.resource::<BrainTickSchedule>();
    let diag = world
        .get_non_send::<BrainRuntime>()
        .map(|o| o.runtime.persistence_shutdown_diagnostics())
        .unwrap_or_else(|| "runtime in authoritative worker".into());
    format!("paused={}, failed={}, {diag}", schedule.is_paused(), schedule.failed)
}

use std::path::PathBuf;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use crate::BevyEntityMap;
use alife_core::{OrganismId, Tick, WorldEntityId};
use alife_world::persistence::PortableSaveFile;
use alife_world::presentation::{WorldOrganismPresentationRow, WorldPresentationSnapshot};
use alife_world::WorldObjectKind;
use alife_world::{HeadlessWorld, WorldObject};
use bevy::ecs::schedule::IntoScheduleConfigs;
use bevy::prelude::Update;
use bevy::prelude::{Commands, DetectChanges, Entity, NonSendMut, Query, ResMut, Time};
use bevy::{
    app::AppExit,
    asset::{AssetPlugin, Assets},
    prelude::{
        default, App, ButtonInput, ClearColor, Color, DefaultPlugins, KeyCode, Mesh, MessageWriter, MinimalPlugins,
        MouseButton, PluginGroup, Res, Resource, StandardMaterial,
    },
    render::{
        settings::{RenderCreation, WgpuSettings},
        RenderPlugin,
    },
    window::{
        ExitCondition, MonitorSelection, PresentMode, VideoModeSelection, Window, WindowMode, WindowPlugin, WindowTheme,
    },
    winit::WinitSettings,
};

use crate::{AppShellLaunchConfig, RuntimePlaybackState, VoxelLaunchConfig, VoxelLaunchSummary};
use crate::{GameAppShellError, LiveBrainTickSummary, LiveCognitivePresentationSnapshot};

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct ProductionVoxelFrontendResource {
    pub summary: crate::VoxelLaunchSummary,
}

fn sync_world_objects(dst: &mut BTreeMap<u64, WorldObject>, src: &BTreeMap<u64, WorldObject>) {
    if dst.is_empty() {
        *dst = src.clone();
        return;
    }
    dst.retain(|id, _| src.contains_key(id));
    for (&id, obj) in src {
        match dst.get_mut(&id) {
            Some(existing) => {
                if existing != obj {
                    existing.clone_from(obj);
                }
            }
            None => {
                dst.insert(id, obj.clone());
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveBrainPresentationFrame {
    pub tick_summaries: Vec<LiveBrainTickSummary>,
    pub authoritative_world_tick: Tick,
    world_objects_by_id: BTreeMap<u64, WorldObject>,
    organisms_by_world_id: BTreeMap<u64, WorldOrganismPresentationRow>,
    cognitive_by_organism_id: BTreeMap<u64, LiveCognitivePresentationSnapshot>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveBrainPresentationFrameError {
    DuplicateWorldEntityId(WorldEntityId),
    DuplicateTickSummaryOrganismId(OrganismId),
    UnexpectedTickSummaryOrganismId(OrganismId),
    DuplicateCognitiveOrganismId(OrganismId),
    UnexpectedCognitiveOrganismId(OrganismId),
    MissingCognitiveOrganismId(OrganismId),
}

impl LiveBrainPresentationFrame {
    pub fn try_new(
        tick_summaries: Vec<LiveBrainTickSummary>,
        authoritative_world_tick: Tick,
        world_objects: Vec<WorldObject>,
    ) -> Result<Self, LiveBrainPresentationFrameError> {
        let mut world_objects_by_id = BTreeMap::new();
        for object in world_objects {
            let id = object.id;
            if world_objects_by_id.insert(id.raw(), object).is_some() {
                return Err(LiveBrainPresentationFrameError::DuplicateWorldEntityId(id));
            }
        }
        Ok(Self {
            tick_summaries,
            authoritative_world_tick,
            world_objects_by_id,
            organisms_by_world_id: BTreeMap::new(),
            cognitive_by_organism_id: BTreeMap::new(),
        })
    }

    pub fn from_authoritative_world(
        tick_summaries: Vec<LiveBrainTickSummary>,
        world: &HeadlessWorld,
    ) -> Result<Self, LiveBrainPresentationFrameError> {
        Ok(Self::assemble(world, world.presentation_snapshot(), tick_summaries, BTreeMap::new()))
    }

    pub fn object(&self, id: WorldEntityId) -> Option<&WorldObject> {
        self.world_objects_by_id.get(&id.raw())
    }
    pub fn object_snapshots(&self) -> Vec<WorldObject> {
        self.world_objects_by_id.values().cloned().collect()
    }
    pub fn objects(&self) -> impl ExactSizeIterator<Item = &WorldObject> {
        self.world_objects_by_id.values()
    }
    pub fn object_count(&self) -> usize {
        self.world_objects_by_id.len()
    }
    pub fn organism(&self, id: WorldEntityId) -> Option<&WorldOrganismPresentationRow> {
        self.organisms_by_world_id.get(&id.raw())
    }
    pub fn organism_snapshots(&self) -> Vec<WorldOrganismPresentationRow> {
        self.organisms_by_world_id.values().cloned().collect()
    }
    pub fn organisms(&self) -> impl ExactSizeIterator<Item = &WorldOrganismPresentationRow> {
        self.organisms_by_world_id.values()
    }
    pub fn organism_count(&self) -> usize {
        self.organisms_by_world_id.len()
    }
    pub fn cognitive_for_organism(&self, id: OrganismId) -> Option<&LiveCognitivePresentationSnapshot> {
        self.cognitive_by_organism_id.get(&id.raw())
    }

    pub(crate) fn into_world_objects(self) -> BTreeMap<u64, WorldObject> {
        self.world_objects_by_id
    }

    fn assemble(
        world: &HeadlessWorld,
        snapshot: WorldPresentationSnapshot,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_by_organism_id: BTreeMap<u64, LiveCognitivePresentationSnapshot>,
    ) -> Self {
        Self::assemble_with_objects(world, snapshot, tick_summaries, cognitive_by_organism_id, BTreeMap::new())
    }

    fn assemble_with_objects(
        world: &HeadlessWorld,
        snapshot: WorldPresentationSnapshot,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_by_organism_id: BTreeMap<u64, LiveCognitivePresentationSnapshot>,
        mut world_objects_by_id: BTreeMap<u64, WorldObject>,
    ) -> Self {
        let mut organisms_by_world_id: BTreeMap<_, _> =
            snapshot.organisms.into_iter().map(|row| (row.world_entity_id.raw(), row)).collect();
        for s in &tick_summaries {
            let Some(record) = world.organism_registry().get(s.organism_id) else { continue };
            let Some(row) = organisms_by_world_id.get_mut(&record.world_entity_id().raw()) else { continue };
            row.motor = Some(alife_world::PresentationMotorSnapshot {
                action_kind: s.selected_action_kind,
                action_id: s.selected_action_id,
                target_entity: s.target_entity,
            });
            row.outcome = Some(alife_world::PresentationOutcomeSnapshot {
                patch_sealed: s.patch_sealed,
                patch_sequence_id: s.patch_sequence_id,
                patch_success: s.patch_success,
                physical_contact: s.physical_contact,
                action_failure: s.action_failure,
            });
        }
        sync_world_objects(&mut world_objects_by_id, world.object_snapshot_map());
        Self {
            tick_summaries,
            authoritative_world_tick: snapshot.tick,
            world_objects_by_id,
            organisms_by_world_id,
            cognitive_by_organism_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct PresentationFrames {
    pub previous: LiveBrainPresentationFrame,
    pub current: LiveBrainPresentationFrame,
}

impl PresentationFrames {
    pub fn from_authoritative_world(world: &HeadlessWorld) -> Result<Self, LiveBrainPresentationFrameError> {
        Ok(Self::from_current_frame(LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), world)?))
    }

    pub fn from_current_frame(current: LiveBrainPresentationFrame) -> Self {
        Self { previous: current.clone(), current }
    }

    pub(crate) fn refresh_world_objects(&mut self, world: &HeadlessWorld) {
        self.current.world_objects_by_id.clone_from(world.object_snapshot_map());
    }

    pub fn try_publish_successful_tick(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        world: &HeadlessWorld,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let next = Self::prepare_tick(tick_summaries, Vec::new(), world, false)?;
        self.publish_prepared(next);
        Ok(())
    }

    pub fn try_publish_successful_tick_with_cognitive(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let next = Self::prepare_tick(tick_summaries, cognitive_snapshots, world, true)?;
        self.publish_prepared(next);
        Ok(())
    }

    fn publish_prepared(&mut self, next: Option<LiveBrainPresentationFrame>) -> Option<LiveBrainPresentationFrame> {
        next.map(|next| std::mem::replace(&mut self.previous, std::mem::replace(&mut self.current, next)))
    }

    fn prepare_tick(
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
        require_cognitive: bool,
    ) -> Result<Option<LiveBrainPresentationFrame>, LiveBrainPresentationFrameError> {
        Self::prepare_tick_reusing(tick_summaries, cognitive_snapshots, world, require_cognitive, None)
    }

    fn prepare_tick_reusing(
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
        require_cognitive: bool,
        reusable_world_objects: Option<BTreeMap<u64, WorldObject>>,
    ) -> Result<Option<LiveBrainPresentationFrame>, LiveBrainPresentationFrameError> {
        use LiveBrainPresentationFrameError as E;
        let tick = world.tick();
        if (tick_summaries.is_empty() && world.organism_registry().iter().any(|r| r.lifecycle().is_alive()))
            || tick_summaries.iter().any(|s| s.tick_after != tick || s.world_tick_after != tick)
        {
            return Ok(None);
        }
        let snapshot = world.presentation_snapshot();
        // Track completeness in the same index used for membership checks.
        let mut expected: BTreeMap<_, _> = snapshot
            .organisms
            .iter()
            .filter(|o| o.lifecycle.is_alive())
            .map(|o| (o.organism_id.raw(), false))
            .collect();
        for s in &tick_summaries {
            let seen =
                expected.get_mut(&s.organism_id.raw()).ok_or(E::UnexpectedTickSummaryOrganismId(s.organism_id))?;
            alife_core::bail_if!(*seen, E::DuplicateTickSummaryOrganismId(s.organism_id));
            *seen = true;
        }
        if tick_summaries.len() != expected.len() {
            return Ok(None);
        }
        let mut cognitive_by_id = BTreeMap::new();
        for c in cognitive_snapshots {
            if !expected.contains_key(&c.organism_id.raw()) {
                return Err(E::UnexpectedCognitiveOrganismId(c.organism_id));
            }
            let id = c.organism_id;
            alife_core::bail_if!(cognitive_by_id.insert(id.raw(), c).is_some(), E::DuplicateCognitiveOrganismId(id));
        }
        if require_cognitive {
            if let Some(m) = snapshot
                .organisms
                .iter()
                .find(|o| o.lifecycle.is_alive() && !cognitive_by_id.contains_key(&o.organism_id.raw()))
            {
                return Err(E::MissingCognitiveOrganismId(m.organism_id));
            }
        }
        Ok(Some(LiveBrainPresentationFrame::assemble_with_objects(
            world,
            snapshot,
            tick_summaries,
            cognitive_by_id,
            reusable_world_objects.unwrap_or_default(),
        )))
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub(crate) struct BrainAuthority {
    pub telemetry: crate::GpuBrainAuthorityTelemetry,
}

#[derive(Resource)]
struct ComputeGpuPriorityGateResource(alife_gpu_backend::GpuComputePriorityGate);

fn yield_render_for_compute_gpu(gate: Res<ComputeGpuPriorityGateResource>) {
    // Cap render-thread deferral to half a 60 Hz frame so compute priority
    // protects inference headroom without turning a single overlap into a long stall.
    gate.0.yield_if_compute_active(Duration::from_millis(8));
}

pub(crate) struct BrainRuntime {
    pub(crate) runtime: crate::GpuLiveBrainRuntime,
    pub(crate) audio: crate::production_voxel_renderer::spatial_audio::CommittedSounds,
}

impl BrainRuntime {
    pub(crate) fn new(runtime: crate::GpuLiveBrainRuntime) -> Self {
        let audio = crate::production_voxel_renderer::spatial_audio::CommittedSounds::seeded(runtime.world());
        Self { runtime, audio }
    }
}

enum PreparedTick {
    Progressed {
        next: Result<Option<LiveBrainPresentationFrame>, LiveBrainPresentationFrameError>,
        preparation: Duration,
    },
    NoProgress(crate::GpuLiveNoProgressReason),
}

impl PreparedTick {
    fn new_reusing(
        outcome: crate::GpuLiveTickOutcome,
        owner: &mut BrainRuntime,
        reusable_objects: &mut Option<BTreeMap<u64, WorldObject>>,
    ) -> Self {
        match outcome {
            crate::GpuLiveTickOutcome::NoProgress(reason) => Self::NoProgress(reason),
            crate::GpuLiveTickOutcome::Progressed(summaries) => {
                let start = Instant::now();
                let runtime = &owner.runtime;
                let cognitive = runtime.live_cognitive_presentation_snapshots(&summaries);
                let next = PresentationFrames::prepare_tick_reusing(
                    summaries,
                    cognitive,
                    runtime.world(),
                    true,
                    reusable_objects.take(),
                );
                if let Ok(Some(frame)) = &next {
                    owner.audio.observe(runtime.world(), Some(frame));
                }
                Self::Progressed { next, preparation: start.elapsed() }
            }
        }
    }
}

#[derive(Resource, Default, Clone, Copy)]
pub(crate) struct ProductionTickProfile {
    pub(crate) runtime: crate::gpu_live_runtime::GpuLivePerformanceMetrics,
    pub(crate) publication_ns: u64,
    pub(crate) input_wait_ns: u64,
    pub(crate) preparation_ns: u64,
    pub(crate) worker_ticks: u64,
    pub(crate) gpu_samples: u64,
    pub(crate) gpu_inference_ns: u64,
    pub(crate) gpu_plasticity_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub(crate) struct BrainTickSchedule {
    startup_render_frames_remaining: u8,
    playback: RuntimePlaybackState,
    run_mode: crate::ProductionRunMode,
    animation_speed: f32,
    step_pending: bool,
    scheduler: crate::DoubleBufferedGraphicalScheduler,
    failed: bool,
}

impl BrainTickSchedule {
    #[cfg(test)]
    pub(crate) fn new(startup_render_frames: u8) -> Self {
        Self::new_with_playback(startup_render_frames, RuntimePlaybackState::Running, crate::ProductionRunMode::OneX)
    }

    fn new_with_playback(
        startup_render_frames: u8,
        playback: RuntimePlaybackState,
        run_mode: crate::ProductionRunMode,
    ) -> Self {
        Self {
            startup_render_frames_remaining: startup_render_frames,
            playback,
            run_mode,
            animation_speed: 0.0,
            step_pending: false,
            scheduler: crate::DoubleBufferedGraphicalScheduler::default(),
            failed: false,
        }
    }
    fn take_dispatch_permit(&mut self) -> bool {
        if self.startup_render_frames_remaining == 0 {
            true
        } else {
            self.startup_render_frames_remaining -= 1;
            false
        }
    }
    pub(crate) fn toggle_playback(&mut self) {
        self.playback = match self.playback {
            RuntimePlaybackState::Paused => RuntimePlaybackState::Running,
            RuntimePlaybackState::Running => RuntimePlaybackState::Paused,
            RuntimePlaybackState::ShutdownRequested => RuntimePlaybackState::ShutdownRequested,
        };
    }
    pub(crate) fn queue_step(&mut self) {
        self.playback = RuntimePlaybackState::Paused;
        self.step_pending = true;
    }
    pub(crate) fn pause_for_menu(&mut self) {
        self.pause();
        self.step_pending = false;
    }
    pub(crate) fn pause(&mut self) {
        self.playback = RuntimePlaybackState::Paused;
    }
    pub(crate) fn set_run_mode(&mut self, mode: crate::ProductionRunMode) {
        self.run_mode = mode;
        self.scheduler.accumulator_micros = 0;
    }
    pub(crate) fn reset_after_load(&mut self, playback: RuntimePlaybackState, mode: crate::ProductionRunMode) {
        *self = Self::new_with_playback(PRODUCTION_GPU_STARTUP_RENDER_FRAMES, playback, mode);
    }
    pub(crate) fn is_paused(&self) -> bool {
        self.playback == RuntimePlaybackState::Paused
    }
    pub(crate) fn run_mode(&self) -> crate::ProductionRunMode {
        self.run_mode
    }
    pub(crate) fn animation_speed(&self) -> f32 {
        self.animation_speed
    }
    fn observe_frame(&mut self, delta_seconds: f32) -> Result<u32, GameAppShellError> {
        let rate = self.run_mode.wall_time_rate();
        let plan =
            self.scheduler.observe_render_frame(rate.map_or(0., |r| delta_seconds * r as f32), self.playback, 1)?;
        Ok(if rate.is_none() && self.playback == RuntimePlaybackState::Running {
            crate::CA13_MAX_CATCH_UP_TICKS_PER_FRAME
        } else {
            plan.ticks_to_run
        })
    }
    pub(crate) const fn performance_failed(&self) -> bool {
        self.failed
    }
}

const PRODUCTION_GPU_STARTUP_RENDER_FRAMES: u8 = 12;

fn production_tick_decision(playback: RuntimePlaybackState, step_pending: bool, scheduled: u32) -> (u32, bool) {
    if step_pending {
        (1, true)
    } else if playback == RuntimePlaybackState::Running {
        (scheduled, false)
    } else {
        (0, false)
    }
}

fn mark_production_gpu_authority_unavailable(authority: &mut BrainAuthority, reason: impl Into<String>) {
    let reason = reason.into();
    if authority.telemetry.authoritative {
        eprintln!("Live simulation stopped: {reason}");
    }
    authority.telemetry.authoritative = false;
    authority.telemetry.unavailable_reason = Some(reason);
}

fn fail_schedule(schedule: &mut BrainTickSchedule, authority: &mut BrainAuthority, reason: impl Into<String>) {
    schedule.failed = true;
    mark_production_gpu_authority_unavailable(authority, reason);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ResumeAge {
    Foreign,
    Older,
    Current,
}

fn resume_age(source: &PortableSaveFile, cached: &PortableSaveFile) -> ResumeAge {
    if cached.save_id != source.save_id || cached.config.deterministic_seed != source.config.deterministic_seed {
        ResumeAge::Foreign
    } else if cached.world.tick.raw() < source.world.tick.raw() {
        ResumeAge::Older
    } else {
        ResumeAge::Current
    }
}

type PreparedGpuRuntimeLaunch =
    (AppShellLaunchConfig, Option<RuntimeScene>, Option<(crate::GpuDurableSaveManifest, crate::GpuLoadedSaveManifest)>);

// A preset is only the initial scene when we publish it. A current checkpoint
// can differ even at the same tick (for example, a paused player picked up a resident).
#[derive(Debug)]
struct RuntimeScene {
    generation: crate::GpuLoadedSaveManifest,
    population: u16,
}

fn checked_runtime_population(
    save: &PortableSaveFile,
    profile_id: crate::FrontendProfileId,
) -> Result<u16, GameAppShellError> {
    let pop = save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).count();
    let cap = profile_id.budget().maximum_profile_population;
    if pop > usize::from(cap) {
        return Err(GameAppShellError::frontend(format!(
            "saved world population {pop} exceeds this graphics profile's capacity of {cap}; select a larger profile"
        )));
    }
    Ok(pop as u16)
}

impl RuntimeScene {
    fn update_summary(&self, launch: &VoxelLaunchConfig, summary: &mut VoxelLaunchSummary) {
        // Keep the source path, preflight receipt and this launch's device/profile.
        // Only the live roster and checkpoint come from the selected generation.
        let gpu = &mut summary.gpu_runtime_state;
        let profile = summary.profile_id.label();
        let tick = self.generation.save.world.tick;
        summary.effective_population = self.population;
        summary.save_metadata.object_count = self.generation.save.world.objects.len();
        summary.save_metadata.creature_count = usize::from(self.population);
        gpu.validation_profile = format!(
            "FVR06:{profile}:population={}:graphics={}:mode={}",
            self.population,
            summary.diagnostics.graphics_backend,
            launch.gpu_mode.label()
        );
        if let [bucket] = gpu.class_bucket_allocations.as_mut_slice() {
            bucket.brain_class = self.generation.save.config.brain_class;
            bucket.max_creatures = self.population.max(1);
        }
        let checkpoint = &mut gpu.last_safe_checkpoint;
        checkpoint.world_tick = tick;
        checkpoint.checkpoint_label = format!("{profile}:{}:tick={}", gpu.selected_backend_mode, tick.raw());
        summary.save_metadata.gpu_runtime_checkpoint_label.clone_from(&checkpoint.checkpoint_label);
    }
}

fn open_existing_verified_runtime_save(
    path: &std::path::Path,
    asset_root: &std::path::Path,
) -> Result<Option<(crate::GpuDurableSaveManifest, crate::GpuLoadedSaveManifest)>, GameAppShellError> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    #[cfg(windows)]
    let reparse = {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    };
    #[cfg(not(windows))]
    let reparse = false;
    if reparse || metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(GameAppShellError::frontend("runtime checkpoint pointer must be a regular file"));
    }
    let (manifest, loaded) = crate::GpuDurableSaveManifest::open_loaded(path, asset_root)?;
    let _ = manifest.published_journal_len(&loaded)?;
    Ok(Some((manifest, loaded)))
}

fn prepare_production_gpu_runtime_launch(
    launch: &VoxelLaunchConfig,
    summary: &VoxelLaunchSummary,
    source: &PortableSaveFile,
) -> Result<PreparedGpuRuntimeLaunch, GameAppShellError> {
    prepare_production_gpu_runtime_launch_at(
        launch,
        PathBuf::from(&summary.ui_settings.runtime_save_path),
        summary.profile_id,
        &summary.asset_root,
        source,
    )
}

fn prepare_production_gpu_runtime_launch_at(
    launch: &VoxelLaunchConfig,
    runtime_save_path: PathBuf,
    profile_id: crate::FrontendProfileId,
    asset_root: &std::path::Path,
    source: &PortableSaveFile,
) -> Result<PreparedGpuRuntimeLaunch, GameAppShellError> {
    if matches!(launch.world_source, crate::ProductionWorldSource::Resume { .. }) {
        // The selected Island is already the validated live save. A failed
        // reopen must never substitute or publish a cached demo checkpoint.
        let mut runtime_launch = launch.app_launch.clone();
        runtime_launch.asset_root = asset_root.to_path_buf();
        return Ok((runtime_launch, None, None));
    }
    let copy_from_owned = crate::is_owned_store_directory(asset_root)
        && !crate::production_voxel_frontend::same_path_identity(&runtime_save_path, &launch.app_launch.save_path);
    let distinct_owned_store = |save: &std::path::Path| -> Option<PathBuf> {
        let owned = crate::owned_world_asset_root(save).ok()?;
        (crate::is_owned_store_directory(&owned)
            && !crate::production_voxel_frontend::same_path_identity(&owned, asset_root))
        .then_some(owned)
    };
    let existing_runtime_assets = if copy_from_owned {
        if let Some(owned) = distinct_owned_store(&runtime_save_path) {
            Some(owned)
        } else if runtime_save_path.try_exists()? {
            return Err(GameAppShellError::frontend(
                "existing runtime checkpoint lacks its own owned asset store; refusing to alias source owned assets",
            ));
        } else {
            None
        }
    } else {
        Some(crate::resolve_save_asset_root(&runtime_save_path, asset_root))
    };
    let static_manifest = if copy_from_owned {
        Some(alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path)?)
    } else {
        None
    };
    let publish_into_runtime_save = |to_publish: &PortableSaveFile| -> Result<
        (crate::GpuDurableSaveManifest, crate::GpuLoadedSaveManifest, PathBuf),
        GameAppShellError,
    > {
        if copy_from_owned {
            let static_manifest = static_manifest.as_ref().expect("loaded static manifest for owned copy");
            let mut materialized = crate::materialize_owned_copy_assets(
                &runtime_save_path,
                asset_root,
                &[static_manifest, &to_publish.assets],
            )?;
            let target_assets = materialized.asset_root().to_path_buf();
            let (durable, published) =
                crate::GpuDurableSaveManifest::publish_snapshot_loaded(&runtime_save_path, &target_assets, to_publish)?;
            materialized.disarm();
            Ok((durable, published, target_assets))
        } else {
            let (durable, published) =
                crate::GpuDurableSaveManifest::publish_snapshot_loaded(&runtime_save_path, asset_root, to_publish)?;
            Ok((durable, published, asset_root.to_path_buf()))
        }
    };
    let existing_verified = match existing_runtime_assets {
        Some(existing_assets) => open_existing_verified_runtime_save(&runtime_save_path, &existing_assets)?
            .map(|verified| (verified, existing_assets)),
        None => None,
    };
    let prepared = if let Some(((manifest, loaded), existing_runtime_assets)) = existing_verified {
        match resume_age(source, &loaded.save) {
            ResumeAge::Foreign => {
                return Err(GameAppShellError::frontend("runtime checkpoint belongs to a different saved world"));
            }
            ResumeAge::Older => None,
            ResumeAge::Current => {
                let population = checked_runtime_population(&loaded.save, profile_id)?;
                let scene = RuntimeScene { generation: loaded.clone(), population };
                Some((manifest, loaded, existing_runtime_assets, scene))
            }
        }
    } else {
        None
    };
    let (durable, loaded, effective_asset_root, scene) = match prepared {
        Some((durable, loaded, root, scene)) => (durable, loaded, root, Some(scene)),
        None => {
            let (durable, loaded, root) = publish_into_runtime_save(source)?;
            (durable, loaded, root, None)
        }
    };
    let mut runtime_launch = launch.app_launch.clone();
    runtime_launch.save_path = runtime_save_path;
    runtime_launch.asset_root = effective_asset_root;
    Ok((runtime_launch, scene, Some((durable, loaded))))
}

#[allow(clippy::too_many_arguments)]
fn tick_production_gpu_brain(
    time: Res<Time>,
    mut runtime: NonSendMut<BrainRuntime>,
    mut authority: ResMut<BrainAuthority>,
    mut schedule: ResMut<BrainTickSchedule>,
    mut presentation: ResMut<PresentationFrames>,
    mut commands: Commands,
    mut map: ResMut<BevyEntityMap>,
    mut worker: Option<NonSendMut<live_tick_worker::LiveTickWorker>>,
    mut profile: ResMut<ProductionTickProfile>,
    mut spare_objects: bevy::prelude::Local<Option<BTreeMap<u64, WorldObject>>>,
) {
    if schedule.failed {
        // A rejected dispatch can return a healthy owner with a save in flight.
        // Stay ends the menu's quit poll while the authorized write continues.
        let Some(w) = worker.as_mut().filter(|w| w.drain_after_disconnect) else { return };
        let rt = &mut runtime.runtime;
        if rt.persistence_terminal_for_shutdown() || rt.session_authority().ensure_neural_actions_available().is_err() {
            return;
        }
        if let Err(e) = rt.poll_persistence_for_shutdown() {
            w.drain_after_disconnect = false;
            fail_schedule(&mut schedule, &mut authority, format!("checkpoint after worker disconnect failed: {e}"));
        }
        return;
    }
    if schedule.is_paused() && !runtime.runtime.persistence_terminal_for_shutdown() {
        if !schedule.step_pending {
            if let Some(w) = worker.as_mut().filter(|w| w.dispatch_enabled) {
                w.elapsed = 0.;
                w.next_tick_deadline = None;
                schedule.animation_speed = 0.;
                w.queued = Some(live_tick_worker::PendingWork::Persistence);
                return;
            }
        }
        if let Err(e) = runtime.runtime.poll_persistence_for_shutdown() {
            fail_schedule(&mut schedule, &mut authority, e.to_string());
            return;
        }
    }

    let mut desktop = worker.as_mut().filter(|w| w.dispatch_enabled);
    let frame_delta = desktop.as_ref().map_or(time.delta_secs(), |w| w.elapsed);
    if desktop.as_ref().is_none_or(|w| !w.published) {
        schedule.animation_speed = 0.0;
    }
    let playback = schedule.playback;
    let rate = schedule.run_mode.wall_time_rate();
    if let Some(w) = desktop.as_mut() {
        w.elapsed = 0.;
        if playback != RuntimePlaybackState::Running
            || schedule.step_pending
            || schedule.startup_render_frames_remaining > 0
        {
            w.next_tick_deadline = None;
        }
    }
    let continuous_active = desktop.as_ref().is_some_and(|w| w.next_tick_deadline.is_some());
    let scheduled = match schedule.observe_frame(if continuous_active { 0.0 } else { frame_delta }) {
        Ok(plan) => plan,
        Err(e) => return fail_schedule(&mut schedule, &mut authority, format!("production scheduler failed: {e}")),
    };
    if !schedule.take_dispatch_permit() {
        return;
    }
    let (planned, consume_step) = production_tick_decision(playback, schedule.step_pending, scheduled);
    if consume_step {
        schedule.step_pending = false;
    }
    let ticks_to_run = if consume_step {
        planned
    } else if rate.is_none() {
        if desktop.is_some() {
            planned.min(1)
        } else {
            planned
        }
    } else {
        let max_ticks = if desktop.is_some() { 1 } else { rate.unwrap_or(1) };
        match schedule.scheduler.pace_planned_ticks(planned, max_ticks) {
            Ok((paced, _)) => paced,
            Err(e) => {
                return fail_schedule(&mut schedule, &mut authority, format!("production scheduler pacing failed: {e}"))
            }
        }
    };

    if !consume_step && playback == RuntimePlaybackState::Running && (ticks_to_run >= 1 || continuous_active) {
        if let Some(w) = desktop {
            w.queued = Some(live_tick_worker::PendingWork::Tick(live_tick_worker::TickAttempt {
                step: false,
                paced: rate.is_some(),
                unspent: ticks_to_run.max(1),
                rate: rate.unwrap_or(1),
                run_immediately: ticks_to_run >= 1,
                collect_gpu_samples: crate::production_voxel_renderer::renderer_benchmark::enabled(),
            }));
            return;
        }
    }

    let frame_started = Instant::now();
    for idx in 0..ticks_to_run {
        let outcome = runtime.runtime.tick_outcome();
        profile.runtime = runtime.runtime.performance_metrics();
        let displaced = match finish_gpu_tick(
            outcome.map(|t| PreparedTick::new_reusing(t, &mut runtime, &mut spare_objects)),
            live_tick_worker::TickAttempt {
                step: consume_step,
                paced: rate.is_some(),
                unspent: ticks_to_run.saturating_sub(idx),
                rate: rate.unwrap_or(1),
                run_immediately: true,
                collect_gpu_samples: false,
            },
            time.delta_secs(),
            &mut runtime.runtime,
            &mut authority,
            &mut schedule,
            &mut presentation,
            &mut commands,
            &mut map,
            &mut profile,
        ) {
            Some(retired) => retired,
            None => return,
        };
        if let Some(retired) = displaced {
            if spare_objects.is_none() {
                *spare_objects = Some(retired.into_world_objects());
            }
        }
        if rate.is_none() && frame_started.elapsed() >= Duration::from_millis(8) {
            break;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_gpu_tick(
    result: live_tick_worker::TickOutcome,
    attempt: live_tick_worker::TickAttempt,
    frame_delta: f32,
    runtime: &mut crate::GpuLiveBrainRuntime,
    authority: &mut BrainAuthority,
    schedule: &mut BrainTickSchedule,
    presentation: &mut PresentationFrames,
    commands: &mut Commands,
    map: &mut BevyEntityMap,
    profile: &mut ProductionTickProfile,
) -> Option<Option<LiveBrainPresentationFrame>> {
    let (next, preparation) = match result {
        Ok(PreparedTick::Progressed { next, preparation }) => (next, preparation),
        Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointPublicationPending)) => {
            if attempt.step {
                schedule.step_pending = true;
            } else if attempt.paced {
                if let Err(e) = schedule.scheduler.preserve_unspent_planned_ticks(attempt.unspent) {
                    fail_schedule(schedule, authority, format!("production scheduler debt preservation failed: {e}"));
                }
            }
            return None;
        }
        Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointFailed)) => {
            fail_schedule(schedule, authority, "exact checkpoint transaction entered the failed state");
            return None;
        }
        Err(e) => {
            fail_schedule(schedule, authority, e.to_string());
            return None;
        }
    };
    if crate::production_voxel_renderer::renderer_benchmark::enabled() {
        if let Some(s) = runtime.take_completed_neural_timing_sample() {
            use crate::production_voxel_renderer::gpu_timestamp_ns;
            profile.gpu_samples = profile.gpu_samples.saturating_add(1);
            profile.gpu_inference_ns = profile
                .gpu_inference_ns
                .saturating_add(gpu_timestamp_ns(s.inference_timestamp_ticks, s.timestamp_period_ns_q24));
            profile.gpu_plasticity_ns = profile
                .gpu_plasticity_ns
                .saturating_add(gpu_timestamp_ns(s.plasticity_timestamp_ticks, s.timestamp_period_ns_q24));
        }
    }
    let pub_start = Instant::now();
    if let Err(e) = schedule.scheduler.record_executed_ticks(1) {
        fail_schedule(schedule, authority, format!("production scheduler accounting failed: {e}"));
        return None;
    }
    schedule.animation_speed += 1.0 / (crate::CA13_FIXED_SIM_TICK_HZ as f32 * frame_delta.max(f32::EPSILON));
    for world_id in runtime.take_presentation_retirements() {
        if let Some(entity) = map.remove_by_world_id(world_id) {
            commands.entity(entity).despawn();
        }
    }
    let displaced = match next {
        Ok(frame) => {
            let displaced = presentation.publish_prepared(frame);
            authority.telemetry = runtime.authority_telemetry();
            displaced
        }
        Err(e) => {
            fail_schedule(schedule, authority, format!("live presentation frame publication failed: {e:?}"));
            return None;
        }
    };
    let publication = preparation.saturating_add(pub_start.elapsed());
    profile.preparation_ns =
        profile.preparation_ns.saturating_add(u64::try_from(preparation.as_nanos()).unwrap_or(u64::MAX));
    profile.publication_ns =
        profile.publication_ns.saturating_add(u64::try_from(publication.as_nanos()).unwrap_or(u64::MAX));
    Some(displaced)
}

pub fn build_production_voxel_frontend_app_shell(
    launch: &crate::VoxelLaunchConfig,
) -> Result<(App, crate::VoxelLaunchSummary), GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    {
        let (admitted, summary, runtime, scene_save) = prepare_production_runtime(&resolved)?;
        build_production_voxel_frontend_app_shell_with_scene_save(&admitted, summary, runtime, Some(scene_save))
    }
}

struct AdmittedScene {
    save: PortableSaveFile,
    resume_card: Option<crate::production_voxel_renderer::menu::VerifiedEntry>,
}

fn prepare_production_runtime(
    launch: &VoxelLaunchConfig,
) -> Result<(VoxelLaunchConfig, VoxelLaunchSummary, crate::GpuLiveBrainRuntime, AdmittedScene), GameAppShellError> {
    if matches!(launch.world_source, crate::ProductionWorldSource::NewGame { .. }) {
        let (admitted, summary, runtime, save) =
            crate::production_voxel_frontend::admit_production_new_game_with_save(launch, None)?;
        return Ok((admitted, summary, runtime, AdmittedScene { save, resume_card: None }));
    }

    if matches!(launch.world_source, crate::ProductionWorldSource::Resume { .. }) {
        let (summary, save, mut resume) = crate::production_voxel_frontend::preflight_resume_with_durable(launch)?;
        let resume_card = crate::production_voxel_renderer::menu::VerifiedEntry::take_from_resume(&mut resume);
        let mut runtime_launch = launch.app_launch.clone();
        runtime_launch.asset_root = summary.asset_root.clone();
        let runtime =
            restore_production_runtime(&runtime_launch, &save.config, &summary, Some((resume.durable, resume.loaded)))?;
        return Ok((launch.clone(), summary, runtime, AdmittedScene { save, resume_card }));
    }

    let (mut summary, save) = crate::production_voxel_frontend::preflight_with_save(launch)?;
    let (runtime_launch, scene, prepared) = prepare_production_gpu_runtime_launch(launch, &summary, &save)?;
    summary.asset_root = runtime_launch.asset_root.clone();
    let world_config = save.config.clone();
    let scene_save = if let Some(scene) = scene {
        drop(save);
        scene.update_summary(launch, &mut summary);
        scene.generation.into_save()
    } else {
        save
    };
    let runtime = restore_production_runtime(&runtime_launch, &world_config, &summary, prepared)?;
    Ok((launch.clone(), summary, runtime, AdmittedScene { save: scene_save, resume_card: None }))
}

fn restore_production_runtime(
    runtime_launch: &AppShellLaunchConfig,
    world_config: &alife_world::RuntimeConfig,
    summary: &VoxelLaunchSummary,
    preloaded: Option<(crate::GpuDurableSaveManifest, crate::GpuLoadedSaveManifest)>,
) -> Result<crate::GpuLiveBrainRuntime, GameAppShellError> {
    let backend =
        alife_gpu_backend::GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .map_err(|e| GameAppShellError::NeuralBackendUnavailable { message: e.to_string() })?;
    let mut runtime = match preloaded {
        Some((durable, loaded)) => crate::GpuLiveBrainRuntime::from_validated_loaded_save_at(
            backend,
            runtime_launch,
            world_config,
            durable,
            loaded,
            None,
        )?,
        None => {
            crate::GpuLiveBrainRuntime::from_validated_launch_config_at(backend, runtime_launch, world_config, None)?
        }
    };
    runtime.attach_lineage_archive(
        alife_archive::LineageLibraryConfig::profile_default(
            crate::production_conversation_lineage_ui::lineage_root_for_save(
                &summary.ui_settings_path,
                &runtime_launch.save_path,
            )?,
        ),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    Ok(runtime)
}

pub fn build_production_voxel_frontend_app_shell_with_runtime(
    launch: &crate::VoxelLaunchConfig,
    runtime: crate::GpuLiveBrainRuntime,
) -> Result<(App, crate::VoxelLaunchSummary), GameAppShellError> {
    let summary = crate::run_production_voxel_frontend_preflight(launch)?;
    build_production_voxel_frontend_app_shell_with_scene_save(launch, summary, runtime, None)
}

pub(crate) fn production_window_plugin(window: Window) -> WindowPlugin {
    WindowPlugin {
        primary_window: Some(window),
        exit_condition: ExitCondition::OnPrimaryClosed,
        // The live menu keeps the primary window alive until the exact quit checkpoint is durable.
        close_when_requested: false,
        ..default()
    }
}

// Muting the mixer still opens a system output device. Only interactive
// play or an explicitly audible graphics capture should install AudioPlugin.
fn frontend_audio_enabled(silent: bool, measuring: bool, timed: bool, capture: Option<bool>) -> bool {
    !silent && !measuring && capture.unwrap_or(!timed)
}

fn startup_task_pool(threads: usize, name: &str) -> bevy::tasks::TaskPool {
    let builder = bevy::tasks::TaskPoolBuilder::new().num_threads(threads).thread_name(name.into());
    #[cfg(windows)]
    let builder = builder.stack_size(16 * 1024 * 1024);
    builder.build()
}

fn review_window(mut window: Window, timed: bool, measuring: bool, background: bool) -> Window {
    if timed && measuring && background {
        window.mode = WindowMode::Windowed;
        window.visible = false;
        window.focused = false;
    }
    window
}

fn build_production_voxel_frontend_app_shell_with_scene_save(
    launch: &crate::VoxelLaunchConfig,
    mut summary: crate::VoxelLaunchSummary,
    mut runtime: crate::GpuLiveBrainRuntime,
    preloaded_scene_save: Option<AdmittedScene>,
) -> Result<(App, crate::VoxelLaunchSummary), GameAppShellError> {
    let initial_runtime_settings = {
        let portrait = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some()
            && std::env::var("ALIFE_GRAPHICS_CAPTURE_FAMILY").as_deref() == Ok("generations");
        let start_paused = launch.app_launch.start_paused || summary.ui_settings.paused || portrait;
        let mode = summary.ui_settings.playback_mode();
        summary.ui_settings.paused = start_paused;
        summary.ui_settings.run_mode = Some(mode);
        if start_paused && summary.state_trace.last() == Some(&crate::ProductionAppState::Running) {
            summary.state_trace.push(crate::ProductionAppState::Paused);
        }
        (if start_paused { RuntimePlaybackState::Paused } else { RuntimePlaybackState::Running }, mode)
    };
    let mut app = App::new();
    if launch.dry_run {
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_message::<bevy::input::gamepad::GamepadRumbleRequest>()
            .add_message::<bevy::input::keyboard::KeyboardInput>()
            .add_message::<bevy::input::mouse::MouseWheel>()
            .add_message::<bevy::window::WindowEvent>()
            .add_message::<bevy::window::WindowFocused>();
    } else {
        let available_threads = bevy::tasks::available_parallelism();
        bevy::tasks::IoTaskPool::get_or_init(|| startup_task_pool((available_threads / 2).clamp(1, 4), "IO Task Pool"));
        bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
            startup_task_pool(available_threads.saturating_sub(2).clamp(1, 6), "Async Compute Task Pool")
        });
        let measuring = launch.record_performance || crate::production_voxel_renderer::renderer_benchmark::enabled();
        let present_mode = if crate::production_voxel_renderer::renderer_benchmark::uncapped(launch.record_performance)
            || summary.ui_settings.playback_mode() == crate::ProductionRunMode::MaxSpeed
        {
            PresentMode::AutoNoVsync
        } else {
            match summary.player_settings.display.vsync {
                crate::VSyncMode::Off => PresentMode::AutoNoVsync,
                crate::VSyncMode::On | crate::VSyncMode::HalfRate => PresentMode::Fifo,
                crate::VSyncMode::Adaptive => PresentMode::AutoVsync,
            }
        };
        let window_mode = match summary.player_settings.display.display_mode {
            crate::DisplayMode::ExclusiveFullscreen => {
                WindowMode::Fullscreen(MonitorSelection::Primary, VideoModeSelection::Current)
            }
            crate::DisplayMode::BorderlessWindowed => WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
            crate::DisplayMode::Windowed => WindowMode::Windowed,
        };
        let mut wgpu_settings = WgpuSettings::default();
        if launch.record_performance {
            wgpu_settings.instance_flags = bevy::render::settings::InstanceFlags::empty();
        }
        #[cfg(windows)]
        if wgpu_settings.backends.is_some_and(|apis| apis.contains(bevy::render::settings::Backends::DX12))
            && std::env::var_os("WGPU_DX12_COMPILER").is_none()
        {
            wgpu_settings.dx12_shader_compiler = alife_gpu_backend::installed_dx12_compiler().unwrap_or_default();
        }
        let plugins = DefaultPlugins
            .set(AssetPlugin {
                file_path: crate::game_app_root().join("assets").to_string_lossy().into_owned(),
                ..default()
            })
            .set(RenderPlugin {
                render_creation: RenderCreation::Automatic(Box::new(wgpu_settings)),
                // PrimusVK can unload the NVIDIA driver at process exit
                // while a background pipeline task drops its last device.
                // Keep creation on the render thread only for this layer.
                synchronous_pipeline_compilation: cfg!(target_os = "linux")
                    && std::env::var("ENABLE_PRIMUS_LAYER").as_deref() == Ok("1"),
                debug_flags: default(),
            })
            .set(production_window_plugin(review_window(
                Window {
                    title: summary.window_title.clone(),
                    name: Some("alife.production_voxel_frontend".into()),
                    resolution: summary.resolution.into(),
                    mode: window_mode,
                    present_mode,
                    window_theme: Some(WindowTheme::Dark),
                    ..default()
                },
                launch.smoke_seconds.is_some(),
                measuring,
                std::env::var("ALIFE_BACKGROUND_RENDER").as_deref() == Ok("1"),
            )));
        // Hidden GPU interaction tests run on the Rust test runner's thread.
        #[cfg(all(test, feature = "production-voxel-frontend"))]
        let plugins = plugins.set(bevy::winit::WinitPlugin { run_on_any_thread: true });
        let plugins = {
            let capture_audio = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
                .map(|_| std::env::var("ALIFE_CAPTURE_AUDIO").ok().as_deref() == Some("1"));
            let silent = cfg!(test) || std::env::var("ALIFE_NO_AUDIO").as_deref() == Ok("1");
            if frontend_audio_enabled(silent, measuring, launch.smoke_seconds.is_some(), capture_audio) {
                plugins
            } else {
                plugins.disable::<bevy::audio::AudioPlugin>()
            }
        };
        app.add_plugins(plugins).add_plugins((
            bevy::diagnostic::FrameTimeDiagnosticsPlugin::default(),
            #[cfg(not(windows))]
            bevy::diagnostic::SystemInformationDiagnosticsPlugin,
        ));
        app.add_systems(
            bevy::prelude::PreUpdate,
            crate::production_voxel_renderer::ui_kit::update_pointer.after(bevy::picking::PickingSystems::Last),
        );
        let shadow_size = match summary.player_settings.graphics.shadow_quality {
            crate::ShadowQuality::Off | crate::ShadowQuality::Low => 1024,
            crate::ShadowQuality::Medium => 1536,
            crate::ShadowQuality::High => 2048,
            crate::ShadowQuality::Ultra => 4096,
        };
        app.insert_resource(bevy::light::DirectionalLightShadowMap { size: shadow_size });
    }
    crate::production_voxel_renderer::sanctuary_audio::install(&mut app, launch.dry_run);
    app.init_resource::<BevyEntityMap>()
        .insert_resource(WinitSettings::continuous())
        .insert_resource(ClearColor(Color::srgb(0.065, 0.105, 0.090)))
        .insert_resource(ProductionVoxelFrontendResource { summary: summary.clone() });
    let initial_authority = crate::GpuBrainAuthorityTelemetry::pending(
        summary
            .gpu_runtime_state
            .class_bucket_allocations
            .first()
            .and_then(|a| a.brain_class.neuron_count())
            .map_or_else(|| "unknown".into(), |n| format!("N{n}")),
    );
    app.insert_resource(BrainAuthority { telemetry: initial_authority });
    let (scene_save, resume_card) = match preloaded_scene_save {
        Some(scene) => (Some(scene.save), scene.resume_card),
        None => (runtime.published_save_for_path(&summary.save_path).cloned(), None),
    };
    {
        runtime.set_performance_measurement_enabled(
            launch.record_performance || crate::production_voxel_renderer::renderer_benchmark::enabled(),
        );
        let telemetry = runtime.authority_telemetry();
        let presentation = PresentationFrames::from_authoritative_world(runtime.world())
            .map_err(|e| GameAppShellError::frontend(format!("failed to seed live presentation frames: {e:?}")))?;
        let compute_gate = runtime.gpu_compute_priority_gate();
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.insert_resource(ComputeGpuPriorityGateResource(compute_gate)).add_systems(
                bevy::render::Render,
                yield_render_for_compute_gpu
                    .after(bevy::render::RenderSystems::Prepare)
                    .before(bevy::render::RenderSystems::Render),
            );
        }
        app.insert_resource(BrainAuthority { telemetry })
            .insert_resource(presentation)
            .init_resource::<ProductionTickProfile>()
            .insert_resource(BrainTickSchedule::new_with_playback(
                PRODUCTION_GPU_STARTUP_RENDER_FRAMES,
                initial_runtime_settings.0,
                initial_runtime_settings.1,
            ))
            .insert_non_send(BrainRuntime::new(runtime))
            .add_systems(
                Update,
                tick_production_gpu_brain.in_set(crate::production_voxel_renderer::PresentationSet::LiveGpuTick),
            );
    }
    if let Some(save) = scene_save {
        crate::production_voxel_renderer::spawn_production_scene_from_validated_save(&mut app, &summary, save)?;
    } else {
        crate::spawn_production_voxel_scene(&mut app, &summary)?;
    }

    if let Some(card) = resume_card {
        card.install(&mut app);
    }
    if !summary.dry_run && !launch.record_performance {
        live_tick_worker::install(&mut app);
    }
    app.add_systems(
        Update,
        reconcile_production_presentation
            .in_set(crate::production_voxel_renderer::PresentationSet::ProceduralAnimation),
    );
    if let Some(seconds) = launch.smoke_seconds {
        app.insert_resource(ProductionVoxelSmokeTimer {
            started: Instant::now(),
            duration: Duration::from_secs(u64::from(seconds)),
        })
        .add_systems(bevy::prelude::Last, close_after_production_smoke_timeout);
    }
    Ok((app, summary))
}

fn reconcile_production_presentation(
    frame: Res<PresentationFrames>,
    mut entity_map: ResMut<BevyEntityMap>,
    roots: Query<(Entity, &crate::production_voxel_renderer::CreatureAssemblyRoot)>,
    mut selection: ResMut<crate::production_voxel_renderer::VoxelSelection>,
    mut follow: ResMut<crate::production_voxel_renderer::CreatureFollow>,
    mut scene: ResMut<crate::production_voxel_renderer::CreatureScene>,
) {
    if !frame.is_changed() {
        return;
    }
    for (entity, root) in roots.iter() {
        let is_live = frame.current.organism(root.stable_id).is_some_and(|r| {
            r.organism_id == root.organism_id && r.lifecycle.is_alive() && r.object.kind == WorldObjectKind::Agent
        });
        if is_live {
            let _ = entity_map.bind(entity, root.stable_id);
        } else {
            entity_map.remove_by_world_id(root.stable_id);
        }
    }
    let live_bound = |id: WorldEntityId| {
        frame.current.organism(id).is_some_and(|r| r.lifecycle.is_alive()) && entity_map.bevy_entity(id).is_some()
    };
    let live_ref = |r: &alife_world::StableVoxelObjectRef| {
        r.kind != alife_world::StableVoxelRefKind::Creature || r.stable_id.is_some_and(live_bound)
    };
    let next_sel = selection.selected.filter(live_ref);
    if selection.selected != next_sel {
        selection.selected = next_sel;
    }
    let next_hov = selection.hovered.filter(live_ref);
    if selection.hovered != next_hov {
        selection.hovered = next_hov;
    }
    if follow.enabled && !follow.target_stable_id.is_some_and(live_bound) {
        follow.enabled = false;
        follow.target_stable_id = None;
    }

    let prior_count = scene.expression_buffer.len();
    scene.expression_buffer.retain(|sample| {
        frame.current.organism(sample.stable_id).is_some_and(|row| {
            row.organism_id == sample.organism_id
                && row.lifecycle.is_alive()
                && entity_map.bevy_entity(sample.stable_id).is_some()
        })
    });
    if scene.expression_buffer.len() != prior_count {
        let s = &mut *scene;
        s.stable_lookup_by_raw_id.clear();
        for (i, sample) in s.expression_buffer.iter().enumerate() {
            s.stable_lookup_by_raw_id.insert(sample.stable_id.raw(), i);
        }
    }
    let count = scene.expression_buffer.len();
    if scene.rendered_creature_count != count {
        scene.rendered_creature_count = count;
    }
}

struct ProductionHeadlessHandoff(
    std::rc::Rc<std::cell::RefCell<Option<(crate::GpuLiveBrainRuntime, VoxelLaunchSummary)>>>,
);

fn handoff_production_to_headless(world: &mut bevy::prelude::World) {
    if world.get_resource::<BrainTickSchedule>().is_some_and(|s| s.failed || s.is_paused())
        || world
            .get_resource::<crate::production_voxel_renderer::menu::MenuState>()
            .is_some_and(crate::production_voxel_renderer::menu::is_open)
    {
        return;
    }
    use crate::production_voxel_renderer::PlayState;
    if world.resource::<PlayState>().settings.playback_mode() != crate::ProductionRunMode::HeadlessMaxSpeed {
        return;
    }
    let mut summary = world.resource::<ProductionVoxelFrontendResource>().summary.clone();
    summary.ui_settings = world.resource::<PlayState>().settings.clone();
    let stop_path = std::path::Path::new(&summary.ui_settings.runtime_save_path).with_extension("stop");
    if stop_path.exists() {
        let mut ux = world.resource_mut::<PlayState>();
        ux.last_error =
            Some(format!("Remove the existing headless stop file before starting: {}", stop_path.display()));
        ux.settings.run_mode = Some(crate::ProductionRunMode::OneX);
        world.resource_mut::<BrainTickSchedule>().set_run_mode(crate::ProductionRunMode::OneX);
        return;
    }
    if let Some(runtime) = world.remove_non_send::<BrainRuntime>() {
        *world.non_send::<ProductionHeadlessHandoff>().0.borrow_mut() = Some((runtime.runtime, summary));
        world.write_message(AppExit::Success);
    }
}

pub fn run_production_voxel_frontend_window(
    launch: &crate::VoxelLaunchConfig,
) -> Result<crate::VoxelLaunchSummary, GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    {
        let (admitted, summary, runtime, scene_save) = prepare_production_runtime(&resolved)?;
        run_prepared_window_with_scene_save(&admitted, summary, runtime, Some(scene_save))
    }
}

fn run_prepared_window_with_scene_save(
    launch: &crate::VoxelLaunchConfig,
    summary: VoxelLaunchSummary,
    runtime: crate::GpuLiveBrainRuntime,
    preloaded_scene_save: Option<AdmittedScene>,
) -> Result<crate::VoxelLaunchSummary, GameAppShellError> {
    let (mut app, mut summary) = {
        if summary.ui_settings.playback_mode() == crate::ProductionRunMode::HeadlessMaxSpeed {
            crate::production_run_mode::run_headless_max_runtime(
                runtime,
                &summary,
                launch.smoke_seconds.map(|s| Duration::from_secs(u64::from(s))),
            )?;
            return Ok(summary);
        }
        build_production_voxel_frontend_app_shell_with_scene_save(launch, summary, runtime, preloaded_scene_save)?
    };

    let handoff = std::rc::Rc::new(std::cell::RefCell::new(None));
    app.insert_non_send(ProductionHeadlessHandoff(handoff.clone()))
        .add_systems(bevy::prelude::Last, handoff_production_to_headless);
    if let AppExit::Error(code) = app.run() {
        return Err(GameAppShellError::frontend(format!("production voxel window exited with error code {code}")));
    }
    if let Some((runtime, headless_summary)) = handoff.borrow_mut().take() {
        crate::production_run_mode::run_headless_max_runtime(
            runtime,
            &headless_summary,
            launch.smoke_seconds.map(|s| Duration::from_secs(u64::from(s))),
        )?;
    }
    if summary.state_trace.last() != Some(&crate::ProductionAppState::Shutdown) {
        summary.state_trace.push(crate::ProductionAppState::Shutdown);
    }
    Ok(summary)
}

#[derive(Debug, Resource)]
pub(crate) struct ProductionVoxelSmokeTimer {
    started: Instant,
    duration: Duration,
}

pub(crate) fn accepting_screenshots(timer: Option<Res<ProductionVoxelSmokeTimer>>) -> bool {
    timer.is_none_or(|t| t.started.elapsed() < t.duration)
}

fn close_after_production_smoke_timeout(
    timer: Res<ProductionVoxelSmokeTimer>,
    screenshots: bevy::prelude::Query<&bevy::render::view::screenshot::Screenshot>,
    mut draining: bevy::prelude::Local<Option<Instant>>,
    mut exit: MessageWriter<AppExit>,
) {
    if timer.started.elapsed() < timer.duration {
        return;
    }
    // GPU readbacks can span several frames. Bevy clears each screenshot after its observers ran.
    if screenshots.is_empty() {
        exit.write(AppExit::Success);
    } else if draining.get_or_insert_with(Instant::now).elapsed() >= Duration::from_secs(15) {
        eprintln!("Timed out waiting for {} screenshot readbacks", screenshots.iter().len());
        exit.write(AppExit::error());
    }
}

#[cfg(test)]
mod production_schedule_regression_tests {
    fn copy_scene_assets(
        fixture_root: &std::path::Path,
        asset_root: &std::path::Path,
        save: &alife_world::PortableSaveFile,
    ) {
        std::fs::create_dir_all(asset_root).unwrap();
        for entry in &save.assets.entries {
            let source = fixture_root.join(&entry.relative_path);
            let target = asset_root.join(&entry.relative_path);
            if source.exists() && !target.exists() {
                std::fs::create_dir_all(target.parent().unwrap()).unwrap();
                std::fs::copy(&source, &target).unwrap();
            }
        }
    }

    #[test]
    fn load_existing_from_owned_store_materializes_self_contained_runtime_assets() {
        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let source_dir = scratch.path().join("source");
        let runtime_dir = scratch.path().join("runtime");
        let empty_fallback = scratch.path().join("empty-fallback");
        std::fs::create_dir_all(&source_dir).unwrap();
        std::fs::create_dir_all(&runtime_dir).unwrap();
        std::fs::create_dir_all(&empty_fallback).unwrap();

        let mut launch =
            crate::VoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path()).unwrap();
        let static_manifest =
            alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        let source_save = source_dir.join("phase3-new-game-42.json");
        let source_owned =
            crate::initialize_owned_world_asset_root(&source_save, &fixture_root, &static_manifest).unwrap();
        let source = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        copy_scene_assets(&fixture_root, &source_owned, &source);
        crate::GpuDurableSaveManifest::publish_snapshot(&source_save, &source_owned, &source).unwrap();

        launch.world_source = crate::ProductionWorldSource::LoadExisting;
        launch.app_launch.save_path = source_save;
        launch.dry_run = false;
        let profile = crate::FrontendProfileId::MinSpecComfort1080p;
        let runtime_save = runtime_dir.join("MinSpecComfort1080p_scoped_runtime_save.json");

        let (runtime_launch, _, prepared) = super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_save.clone(),
            profile,
            &source_owned,
            &source,
        )
        .unwrap();
        let expected_runtime_owned = crate::owned_world_asset_root(&runtime_save).unwrap();
        assert_eq!(runtime_launch.save_path, runtime_save);
        assert_eq!(runtime_launch.asset_root, expected_runtime_owned);
        assert!(crate::is_owned_store_directory(&expected_runtime_owned));
        assert_eq!(prepared.unwrap().1.save, source);

        // Resolving the copied runtime save with an empty fallback finds its own
        // `.assets` store and validates cleanly without touching the source store.
        let resolved = crate::resolve_save_asset_root(&runtime_save, &empty_fallback);
        assert_eq!(resolved, expected_runtime_owned);
        let (_, reopened) = crate::GpuDurableSaveManifest::open_loaded(&runtime_save, &resolved).unwrap();
        assert_eq!(reopened.save, source);
        static_manifest.validate_with_root(resolved).unwrap();

        // Relaunching reuses the materialized owned store without error.
        let (relaunch, _, _) =
            super::prepare_production_gpu_runtime_launch_at(&launch, runtime_save, profile, &source_owned, &source)
                .unwrap();
        assert_eq!(relaunch.asset_root, expected_runtime_owned);
    }
}

#[cfg(test)]
mod live_presentation_regression_tests {
    use super::{LiveBrainPresentationFrameError as ErrKind, PresentationFrames};
    use crate::{
        LiveBrainTickSummary, LiveCognitivePresentationSnapshot, G03_LIVE_BRAIN_LOOP_SCHEMA,
        G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
    };
    use alife_core::{BrainTickStatus, OrganismId, Tick, Vec3f};
    use alife_world::HeadlessScenarioBuilder;

    fn tick_summary(organism_id: OrganismId) -> LiveBrainTickSummary {
        LiveBrainTickSummary {
            schema: G03_LIVE_BRAIN_LOOP_SCHEMA,
            schema_version: G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
            organism_id,
            tick_before: Tick::ZERO,
            tick_after: Tick::new(1),
            world_tick_before: Tick::ZERO,
            world_tick_after: Tick::new(1),
            status: BrainTickStatus::Normal,
            selected_action_kind: None,
            selected_action_id: None,
            target_entity: None,
            patch_sealed: true,
            patch_sequence_id: Some(1),
            patch_success: Some(true),
            physical_contact: None,
            action_failure: None,
            motor_execution: None,
            sealed_patch_count: 1,
            packed_record_count: 1,
            memory_updates: 0,
            topology_updates: 0,
            learning_updates: 0,
            invalid_or_rejected_action_count: 0,
            last_diagnostic: None,
            causal_stages: Vec::new(),
        }
    }

    fn cog(organism_id: OrganismId) -> LiveCognitivePresentationSnapshot {
        LiveCognitivePresentationSnapshot {
            organism_id,
            brain_class_id: None,
            brain_neuron_count: None,
            fast_memory_count: None,
            lifetime_memory_count: None,
            concept_count: None,
            unresolved_gap_count: None,
            learning_active: None,
            sleep_phase_raw: None,
            consolidation_state_raw: None,
            last_consolidated_tick: None,
            topology_update_count: None,
        }
    }

    #[test]
    fn publication_rotates_on_complete_tick_rejects_bad_cognition_and_clears_retirement() {
        let (resident, foreign) = (OrganismId::new(1).unwrap(), OrganismId::new(2).unwrap());
        let mut world = HeadlessScenarioBuilder::new(21).agent("agent", resident, Vec3f::ZERO).build().unwrap();
        let eid = world.entity_id("agent").unwrap();
        crate::tests::register_founder(&mut world, resident, "agent", 21);
        let mut frames = PresentationFrames::from_authoritative_world(&world).unwrap();

        world.advance_tick();
        assert_eq!(
            frames.try_publish_successful_tick_with_cognitive(vec![tick_summary(resident)], vec![cog(foreign)], &world),
            Err(ErrKind::UnexpectedCognitiveOrganismId(foreign))
        );
        assert_eq!(
            frames.try_publish_successful_tick_with_cognitive(vec![tick_summary(resident)], vec![], &world),
            Err(ErrKind::MissingCognitiveOrganismId(resident))
        );
        assert_eq!(
            frames.try_publish_successful_tick(vec![tick_summary(resident), tick_summary(resident)], &world),
            Err(ErrKind::DuplicateTickSummaryOrganismId(resident))
        );

        let next =
            PresentationFrames::prepare_tick(vec![tick_summary(resident)], vec![cog(resident)], &world, true).unwrap();
        assert_eq!(frames.current.authoritative_world_tick, Tick::ZERO);
        frames.publish_prepared(next);
        assert_eq!(
            (frames.previous.authoritative_world_tick, frames.current.authoritative_world_tick),
            (Tick::ZERO, Tick::new(1))
        );
        assert_eq!(frames.current.cognitive_for_organism(resident), Some(&cog(resident)));

        let published = frames.clone();
        world.advance_tick();
        for s in [vec![], vec![tick_summary(resident)]] {
            let stale = PresentationFrames::prepare_tick(s, vec![], &world, true).unwrap();
            assert!(stale.is_none());
            frames.publish_prepared(stale);
            assert_eq!(frames, published);
        }

        let mut dead = world.organism_registry().get(resident).unwrap().clone();
        dead.mark_dead(world.tick()).unwrap();
        world.replace_organism_registry_exact([dead]).unwrap();
        world.link_birth_manifest(resident, alife_core::Blake3Digest::from_bytes([1; 32])).unwrap();
        world.link_life_manifest(resident, alife_core::Blake3Digest::from_bytes([2; 32])).unwrap();
        world.retire_dead_organism(resident).unwrap();
        frames.try_publish_successful_tick_with_cognitive(vec![], vec![], &world).unwrap();
        assert_eq!((frames.current.authoritative_world_tick, frames.current.organism_count()), (world.tick(), 0));
        assert!(frames.current.object(eid).is_none());
    }

    #[test]
    fn reused_world_objects_map_matches_fresh_snapshot_across_add_update_and_remove() {
        let resident = OrganismId::new(1).unwrap();
        let mut world = HeadlessScenarioBuilder::new(29)
            .agent("agent", resident, Vec3f::ZERO)
            .food("berry", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .obstacle("rock", Vec3f::new(-3.0, 0.0, 1.0), 0.75)
            .build()
            .unwrap();
        let (berry_id, rock_id) = (world.entity_id("berry").unwrap(), world.entity_id("rock").unwrap());
        crate::tests::register_founder(&mut world, resident, "agent", 29);
        world.advance_tick();

        let fresh = PresentationFrames::prepare_tick(vec![tick_summary(resident)], vec![cog(resident)], &world, true)
            .unwrap()
            .unwrap();

        let mut reused_map = world.object_snapshot_map().clone();
        if let Some(berry) = reused_map.get_mut(&berry_id.raw()) {
            berry.position = Vec3f::new(9.0, 0.0, -4.0);
            berry.label = "stale-berry".into();
        }
        reused_map.remove(&rock_id.raw());
        let mut stale_obj = world.object_snapshot_map()[&berry_id.raw()].clone();
        stale_obj.id = alife_core::WorldEntityId(999_999);
        reused_map.insert(999_999, stale_obj);

        for map in [reused_map, std::collections::BTreeMap::new()] {
            let reused = PresentationFrames::prepare_tick_reusing(
                vec![tick_summary(resident)],
                vec![cog(resident)],
                &world,
                true,
                Some(map),
            )
            .unwrap()
            .unwrap();
            assert_eq!(reused, fresh);
        }
    }
}
