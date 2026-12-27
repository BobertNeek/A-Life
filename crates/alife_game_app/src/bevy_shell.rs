//! Production Bevy shell for the canonical Vulkan voxel frontend.

#[cfg(feature = "gpu-runtime")]
mod cold_recovery;
#[cfg(feature = "gpu-runtime")]
pub use cold_recovery::run_production_voxel_player_window;

#[cfg(feature = "gpu-runtime")]
mod live_tick_worker;

#[cfg(feature = "gpu-runtime")]
pub(crate) use live_tick_worker::{run_command as run_authoritative_command, LastCommittedIslandClimate};

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
#[doc(hidden)]
pub fn enable_authoritative_worker_for_test(app: &mut bevy::prelude::App) {
    live_tick_worker::install(app);
}

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
#[doc(hidden)]
pub fn authoritative_worker_idle_for_test(app: &bevy::prelude::App) -> bool {
    app.world().get_non_send::<ProductionGpuBrainRuntimeResource>().is_some()
}

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
#[doc(hidden)]
pub fn authoritative_persistence_diagnostics_for_test(app: &bevy::prelude::App) -> String {
    let world = app.world();
    let schedule = world.resource::<ProductionGpuBrainTickScheduleResource>();
    let diag = world
        .get_non_send::<ProductionGpuBrainRuntimeResource>()
        .map(|o| o.runtime.persistence_shutdown_diagnostics())
        .unwrap_or_else(|| "runtime in authoritative worker".into());
    format!("paused={}, failed={}, {diag}", schedule.is_paused(), schedule.failed)
}

#[cfg(feature = "gpu-runtime")]
use std::path::PathBuf;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

use crate::BevyEntityMap;
#[cfg(feature = "gpu-runtime")]
use alife_core::Validate;
use alife_core::{OrganismId, Tick, WorldEntityId};
#[cfg(feature = "gpu-runtime")]
use alife_world::persistence::PortableSaveFile;
use alife_world::presentation::{WorldOrganismPresentationRow, WorldPresentationSnapshot};
#[cfg(feature = "gpu-runtime")]
use alife_world::WorldObjectKind;
use alife_world::{HeadlessWorld, WorldObject};
use bevy::ecs::schedule::IntoScheduleConfigs;
#[cfg(any(feature = "gpu-runtime", test))]
use bevy::prelude::Update;
#[cfg(feature = "gpu-runtime")]
use bevy::prelude::{Commands, DetectChanges, Entity, Message, NonSendMut, Query, ResMut, Time};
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

#[cfg(feature = "gpu-runtime")]
use crate::{AppShellLaunchConfig, ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, RuntimePlaybackState};
use crate::{GameAppShellError, LiveBrainTickSummary, LiveCognitivePresentationSnapshot};

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct ProductionVoxelFrontendResource {
    pub summary: crate::ProductionVoxelLaunchSummary,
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

    fn assemble(
        world: &HeadlessWorld,
        snapshot: WorldPresentationSnapshot,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_by_organism_id: BTreeMap<u64, LiveCognitivePresentationSnapshot>,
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
        Self {
            tick_summaries,
            authoritative_world_tick: snapshot.tick,
            world_objects_by_id: world.object_snapshot_map().clone(),
            organisms_by_world_id,
            cognitive_by_organism_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct LiveBrainPresentationFrameResource {
    pub previous: LiveBrainPresentationFrame,
    pub current: LiveBrainPresentationFrame,
}

impl LiveBrainPresentationFrameResource {
    pub fn from_authoritative_world(world: &HeadlessWorld) -> Result<Self, LiveBrainPresentationFrameError> {
        Ok(Self::from_current_frame(LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), world)?))
    }

    pub fn from_current_frame(current: LiveBrainPresentationFrame) -> Self {
        Self { previous: current.clone(), current }
    }

    pub fn reseed_from_loaded_world(&mut self, world: &HeadlessWorld) -> Result<(), LiveBrainPresentationFrameError> {
        let baseline = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), world)?;
        self.previous = baseline.clone();
        self.current = baseline;
        Ok(())
    }

    #[cfg(feature = "gpu-runtime")]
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
            if *seen {
                return Err(E::DuplicateTickSummaryOrganismId(s.organism_id));
            }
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
            if cognitive_by_id.insert(id.raw(), c).is_some() {
                return Err(E::DuplicateCognitiveOrganismId(id));
            }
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
        Ok(Some(LiveBrainPresentationFrame::assemble(world, snapshot, tick_summaries, cognitive_by_id)))
    }

    pub fn try_publish(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        authoritative_world_tick: Tick,
        world_objects: Vec<WorldObject>,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let next = LiveBrainPresentationFrame::try_new(tick_summaries, authoritative_world_tick, world_objects)?;
        self.previous = std::mem::replace(&mut self.current, next);
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub(crate) struct ProductionGpuBrainAuthorityResource {
    pub telemetry: crate::GpuBrainAuthorityTelemetry,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Resource)]
struct ComputeGpuPriorityGateResource(alife_gpu_backend::GpuComputePriorityGate);

#[cfg(feature = "gpu-runtime")]
fn yield_render_for_compute_gpu(gate: Res<ComputeGpuPriorityGateResource>) {
    gate.0.yield_if_compute_active(Duration::from_millis(16));
}

#[cfg(feature = "gpu-runtime")]
pub(crate) struct ProductionGpuBrainRuntimeResource {
    pub(crate) runtime: crate::GpuLiveBrainRuntime,
    pub(crate) audio: crate::production_voxel_renderer::spatial_audio::CommittedSounds,
}

#[cfg(feature = "gpu-runtime")]
impl ProductionGpuBrainRuntimeResource {
    pub(crate) fn new(runtime: crate::GpuLiveBrainRuntime) -> Self {
        let audio = crate::production_voxel_renderer::spatial_audio::CommittedSounds::seeded(runtime.world());
        Self { runtime, audio }
    }
}

#[cfg(feature = "gpu-runtime")]
enum PreparedTick {
    Progressed {
        next: Result<Option<LiveBrainPresentationFrame>, LiveBrainPresentationFrameError>,
        preparation: Duration,
    },
    NoProgress(crate::GpuLiveNoProgressReason),
}

#[cfg(feature = "gpu-runtime")]
impl PreparedTick {
    fn new(outcome: crate::GpuLiveTickOutcome, owner: &mut ProductionGpuBrainRuntimeResource) -> Self {
        match outcome {
            crate::GpuLiveTickOutcome::NoProgress(reason) => Self::NoProgress(reason),
            crate::GpuLiveTickOutcome::Progressed(summaries) => {
                let start = Instant::now();
                let runtime = &owner.runtime;
                let cognitive = runtime.live_cognitive_presentation_snapshots(&summaries);
                let next =
                    LiveBrainPresentationFrameResource::prepare_tick(summaries, cognitive, runtime.world(), true);
                if let Ok(Some(frame)) = &next {
                    owner.audio.observe(runtime.world(), Some(frame));
                }
                Self::Progressed { next, preparation: start.elapsed() }
            }
        }
    }
}

#[cfg(feature = "gpu-runtime")]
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

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, PartialEq, Eq, Message)]
pub(crate) enum ProductionCuratedFounderResetCommand {
    Attempt(crate::gpu_live_runtime::LiveAgentResetIntent),
    Retry,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, PartialEq, Eq, Resource)]
pub(crate) struct ProductionCuratedFounderResetResultResource {
    pub(crate) outcome: crate::gpu_live_runtime::CuratedFounderResetDispatchResult,
}

#[cfg(feature = "gpu-runtime")]
impl Default for ProductionCuratedFounderResetResultResource {
    fn default() -> Self {
        Self { outcome: crate::gpu_live_runtime::CuratedFounderResetDispatchResult::Idle }
    }
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, PartialEq, Resource)]
pub(crate) struct ProductionGpuBrainTickScheduleResource {
    startup_render_frames_remaining: u8,
    playback: RuntimePlaybackState,
    run_mode: crate::ProductionRunMode,
    animation_speed: f32,
    step_pending: bool,
    scheduler: crate::DoubleBufferedGraphicalScheduler,
    scheduler_attempts: u64,
    checkpoint_publication_waits: u64,
    checkpoint_failed_waits: u64,
    deferred_catch_up_ticks: u64,
    failed: bool,
}

#[cfg(feature = "gpu-runtime")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ProductionGpuTickPerformanceCounters {
    pub run_mode: crate::ProductionRunMode,
    pub fixed_tick_hz: u32,
    pub frames_observed: u64,
    pub completed_ticks: u64,
    pub catch_up_ticks_dropped: u64,
    pub scheduler_attempts: u64,
    pub checkpoint_publication_waits: u64,
    pub checkpoint_failed_waits: u64,
    pub deferred_catch_up_ticks: u64,
    pub deferred_debt_micros: u64,
}

#[cfg(feature = "gpu-runtime")]
impl ProductionGpuBrainTickScheduleResource {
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
            scheduler_attempts: 0,
            checkpoint_publication_waits: 0,
            checkpoint_failed_waits: 0,
            deferred_catch_up_ticks: 0,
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
    pub(crate) fn performance_counters(&self) -> ProductionGpuTickPerformanceCounters {
        ProductionGpuTickPerformanceCounters {
            run_mode: self.run_mode,
            fixed_tick_hz: self.scheduler.config.fixed_tick_hz,
            frames_observed: self.scheduler.frames_observed,
            completed_ticks: self.scheduler.ticks_executed,
            catch_up_ticks_dropped: self.scheduler.catch_up_ticks_dropped,
            scheduler_attempts: self.scheduler_attempts,
            checkpoint_publication_waits: self.checkpoint_publication_waits,
            checkpoint_failed_waits: self.checkpoint_failed_waits,
            deferred_catch_up_ticks: self.deferred_catch_up_ticks,
            deferred_debt_micros: self.scheduler.accumulator_micros,
        }
    }
    pub(crate) const fn performance_failed(&self) -> bool {
        self.failed
    }
}

#[cfg(feature = "gpu-runtime")]
const PRODUCTION_GPU_STARTUP_RENDER_FRAMES: u8 = 12;

#[cfg(feature = "gpu-runtime")]
fn production_tick_decision(playback: RuntimePlaybackState, step_pending: bool, scheduled: u32) -> (u32, bool) {
    if step_pending {
        (1, true)
    } else if playback == RuntimePlaybackState::Running {
        (scheduled, false)
    } else {
        (0, false)
    }
}

#[cfg(feature = "gpu-runtime")]
fn mark_production_gpu_authority_unavailable(
    authority: &mut ProductionGpuBrainAuthorityResource,
    reason: impl Into<String>,
) {
    let reason = reason.into();
    if authority.telemetry.authoritative {
        eprintln!("Live simulation stopped: {reason}");
    }
    authority.telemetry.authoritative = false;
    authority.telemetry.unavailable_reason = Some(reason);
}

#[cfg(feature = "gpu-runtime")]
fn fail_schedule(
    schedule: &mut ProductionGpuBrainTickScheduleResource,
    authority: &mut ProductionGpuBrainAuthorityResource,
    reason: impl Into<String>,
) {
    schedule.failed = true;
    mark_production_gpu_authority_unavailable(authority, reason);
}

#[cfg(feature = "gpu-runtime")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ResumeAge {
    Foreign,
    Older,
    Current,
}

#[cfg(feature = "gpu-runtime")]
fn resume_age(source: &PortableSaveFile, cached: &PortableSaveFile) -> ResumeAge {
    if cached.save_id != source.save_id || cached.config.deterministic_seed != source.config.deterministic_seed {
        ResumeAge::Foreign
    } else if cached.world.tick.raw() < source.world.tick.raw() {
        ResumeAge::Older
    } else {
        ResumeAge::Current
    }
}

#[cfg(feature = "gpu-runtime")]
fn prepare_production_gpu_runtime_launch(
    launch: &ProductionVoxelLaunchConfig,
    summary: &ProductionVoxelLaunchSummary,
    source: PortableSaveFile,
) -> Result<(AppShellLaunchConfig, alife_world::RuntimeConfig), GameAppShellError> {
    if matches!(launch.world_source, crate::ProductionWorldSource::Resume { .. }) {
        // The selected Island is already the validated live save. A failed
        // reopen must never substitute or publish a cached demo checkpoint.
        return Ok((launch.app_launch.clone(), source.config));
    }
    let runtime_save_path = PathBuf::from(&summary.ui_settings.runtime_save_path);
    let legacy_path = runtime_save_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(format!("{}_runtime_save.json", summary.profile_id.label()));
    let resumed = if runtime_save_path.exists() {
        Some((PortableSaveFile::from_json_file(&runtime_save_path)?, false))
    } else if !launch.dry_run && legacy_path.exists() {
        let saved = PortableSaveFile::from_json_file(&legacy_path)?;
        (resume_age(&source, &saved) == ResumeAge::Current).then_some((saved, true))
    } else {
        None
    };
    let resumed = match resumed {
        Some((existing, migrate_legacy)) => match resume_age(&source, &existing) {
            ResumeAge::Foreign => {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: "runtime checkpoint belongs to a different saved world".into(),
                });
            }
            ResumeAge::Older => {
                existing.validate_with_asset_root(&summary.asset_root)?;
                None
            }
            ResumeAge::Current => {
                existing.validate_with_asset_root(&summary.asset_root)?;
                let pop = existing.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).count();
                let cap = summary.profile_id.budget().maximum_profile_population;
                if pop > usize::from(cap) {
                    return Err(GameAppShellError::InvalidProductionFrontend {
                        message: format!("saved world population {pop} exceeds this graphics profile's capacity of {cap}; select a larger profile"),
                    });
                }
                Some((existing, migrate_legacy))
            }
        },
        None => None,
    };
    if let Some((existing, migrate_legacy)) = resumed {
        if migrate_legacy {
            crate::GpuDurableSaveManifest::publish_snapshot(&runtime_save_path, &summary.asset_root, &existing)?;
        }
    } else {
        crate::GpuDurableSaveManifest::publish_snapshot(&runtime_save_path, &summary.asset_root, &source)?;
    }
    let mut runtime_launch = launch.app_launch.clone();
    runtime_launch.save_path = runtime_save_path;
    Ok((runtime_launch, source.config))
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::too_many_arguments)]
fn tick_production_gpu_brain(
    time: Res<Time>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut authority: ResMut<ProductionGpuBrainAuthorityResource>,
    mut schedule: ResMut<ProductionGpuBrainTickScheduleResource>,
    mut presentation: ResMut<LiveBrainPresentationFrameResource>,
    mut performance: Option<ResMut<crate::production_voxel_renderer::Phase31PerformanceMetricsResource>>,
    mut commands: Commands,
    mut map: ResMut<BevyEntityMap>,
    mut worker: Option<NonSendMut<live_tick_worker::LiveTickWorker>>,
    mut profile: ResMut<ProductionTickProfile>,
) {
    if performance.as_deref().is_some_and(|m| m.draining()) {
        if let Err(e) = runtime.runtime.poll_persistence_for_shutdown() {
            fail_schedule(&mut schedule, &mut authority, e.to_string());
        }
        return;
    }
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
    let (ticks_to_run, deferred) = if consume_step {
        (planned, 0)
    } else if rate.is_none() {
        (if desktop.is_some() { planned.min(1) } else { planned }, 0)
    } else {
        let max_ticks = if desktop.is_some() { 1 } else { rate.unwrap_or(1) };
        match schedule.scheduler.pace_planned_ticks(planned, max_ticks) {
            Ok(paced) => paced,
            Err(e) => {
                return fail_schedule(&mut schedule, &mut authority, format!("production scheduler pacing failed: {e}"))
            }
        }
    };
    schedule.deferred_catch_up_ticks = schedule.deferred_catch_up_ticks.saturating_add(u64::from(deferred));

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
        schedule.scheduler_attempts = schedule.scheduler_attempts.saturating_add(1);
        let t0 = Instant::now();
        let outcome = runtime.runtime.tick_outcome();
        let elapsed = t0.elapsed();
        profile.runtime = runtime.runtime.performance_metrics();
        let displaced = match finish_gpu_tick(
            outcome.map(|t| PreparedTick::new(t, &mut runtime)),
            elapsed,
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
            performance.as_deref_mut(),
            &mut commands,
            &mut map,
            &mut profile,
        ) {
            Some(retired) => retired,
            None => return,
        };
        drop(displaced);
        if rate.is_none() && frame_started.elapsed() >= Duration::from_millis(8) {
            break;
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[allow(clippy::too_many_arguments)]
fn finish_gpu_tick(
    result: live_tick_worker::TickOutcome,
    tick_elapsed: Duration,
    attempt: live_tick_worker::TickAttempt,
    frame_delta: f32,
    runtime: &mut crate::GpuLiveBrainRuntime,
    authority: &mut ProductionGpuBrainAuthorityResource,
    schedule: &mut ProductionGpuBrainTickScheduleResource,
    presentation: &mut LiveBrainPresentationFrameResource,
    mut performance: Option<&mut crate::production_voxel_renderer::Phase31PerformanceMetricsResource>,
    commands: &mut Commands,
    map: &mut BevyEntityMap,
    profile: &mut ProductionTickProfile,
) -> Option<Option<LiveBrainPresentationFrame>> {
    let (next, preparation) = match result {
        Ok(PreparedTick::Progressed { next, preparation }) => (next, preparation),
        Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointPublicationPending)) => {
            schedule.checkpoint_publication_waits = schedule.checkpoint_publication_waits.saturating_add(1);
            if attempt.step {
                schedule.step_pending = true;
            } else if attempt.paced {
                if let Err(e) = schedule.scheduler.preserve_unspent_planned_ticks(attempt.unspent) {
                    fail_schedule(schedule, authority, format!("production scheduler debt preservation failed: {e}"));
                    return None;
                }
                schedule.deferred_catch_up_ticks =
                    schedule.deferred_catch_up_ticks.saturating_add(u64::from(attempt.unspent));
            }
            return None;
        }
        Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointFailed)) => {
            schedule.checkpoint_failed_waits = schedule.checkpoint_failed_waits.saturating_add(1);
            fail_schedule(schedule, authority, "exact checkpoint transaction entered the failed state");
            return None;
        }
        Err(e) => {
            fail_schedule(schedule, authority, e.to_string());
            return None;
        }
    };
    let phase31 = performance.as_deref().is_some_and(|m| m.measuring());
    if let Some(m) = performance.as_deref_mut().filter(|_| phase31) {
        m.record_completed_tick(tick_elapsed, runtime);
    }
    if phase31 || crate::production_voxel_renderer::renderer_benchmark::enabled() {
        if let Some(s) = runtime.take_completed_neural_timing_sample() {
            use crate::production_voxel_renderer::gpu_timestamp_ns;
            profile.gpu_samples = profile.gpu_samples.saturating_add(1);
            profile.gpu_inference_ns = profile
                .gpu_inference_ns
                .saturating_add(gpu_timestamp_ns(s.inference_timestamp_ticks, s.timestamp_period_ns_q24));
            profile.gpu_plasticity_ns = profile
                .gpu_plasticity_ns
                .saturating_add(gpu_timestamp_ns(s.plasticity_timestamp_ticks, s.timestamp_period_ns_q24));
            if let Some(m) = performance.filter(|_| phase31) {
                m.record_gpu_sample(s);
            }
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
    launch: &crate::ProductionVoxelLaunchConfig,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    #[cfg(feature = "gpu-runtime")]
    {
        let (admitted, summary, runtime) = prepare_production_runtime(&resolved)?;
        build_production_voxel_frontend_app_shell_inner(&admitted, summary, runtime, None)
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let summary = crate::run_production_voxel_frontend_preflight(&resolved)?;
        build_production_voxel_frontend_app_shell_inner(&resolved, summary)
    }
}

#[cfg(feature = "gpu-runtime")]
fn prepare_production_runtime(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<(ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, crate::GpuLiveBrainRuntime), GameAppShellError>
{
    if matches!(launch.world_source, crate::ProductionWorldSource::NewGame { .. }) {
        return crate::production_voxel_frontend::admit_production_new_game(launch, None);
    }

    let (summary, save) = crate::production_voxel_frontend::preflight_with_save(launch)?;
    let (runtime_launch, world_config) = prepare_production_gpu_runtime_launch(launch, &summary, save)?;
    let runtime = restore_production_runtime(&runtime_launch, &world_config, &summary, None)?;
    Ok((launch.clone(), summary, runtime))
}

#[cfg(feature = "gpu-runtime")]
fn restore_production_runtime(
    runtime_launch: &AppShellLaunchConfig,
    world_config: &alife_world::RuntimeConfig,
    summary: &ProductionVoxelLaunchSummary,
    expected: Option<&crate::GpuSaveManifestDigest>,
) -> Result<crate::GpuLiveBrainRuntime, GameAppShellError> {
    let backend =
        alife_gpu_backend::GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .map_err(|e| GameAppShellError::NeuralBackendUnavailable { message: e.to_string() })?;
    let mut runtime =
        crate::GpuLiveBrainRuntime::from_validated_launch_config_at(backend, runtime_launch, world_config, expected)?;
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

#[cfg(feature = "gpu-runtime")]
pub fn build_production_voxel_frontend_app_shell_with_runtime(
    launch: &crate::ProductionVoxelLaunchConfig,
    runtime: crate::GpuLiveBrainRuntime,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    let summary = crate::run_production_voxel_frontend_preflight(launch)?;
    build_production_voxel_frontend_app_shell_inner(launch, summary, runtime, None)
}

pub(crate) fn production_window_plugin(window: Window) -> WindowPlugin {
    WindowPlugin {
        primary_window: Some(window),
        exit_condition: ExitCondition::OnPrimaryClosed,
        // The live menu keeps the primary window alive until the exact quit checkpoint is durable.
        close_when_requested: !cfg!(feature = "gpu-runtime"),
        ..default()
    }
}

// Muting the mixer still opens a system output device. Only interactive
// play or an explicitly audible graphics capture should install AudioPlugin.
fn frontend_audio_enabled(silent: bool, measuring: bool, timed: bool, capture: Option<bool>) -> bool {
    !silent && !measuring && capture.unwrap_or(!timed)
}

#[test]
fn automated_audio_modes_never_open_an_output_by_default() {
    for capture in [None, Some(false), Some(true)] {
        for timed in [false, true] {
            assert!(!frontend_audio_enabled(true, false, timed, capture));
            assert!(!frontend_audio_enabled(false, true, timed, capture));
        }
    }
    assert!(!frontend_audio_enabled(false, false, true, None));
    assert!(!frontend_audio_enabled(false, false, false, Some(false)));
    assert!(frontend_audio_enabled(false, false, false, None));
    assert!(frontend_audio_enabled(false, false, true, Some(true)));
}

fn review_window(mut window: Window, timed: bool, measuring: bool, background: bool) -> Window {
    if timed && measuring && background {
        window.mode = WindowMode::Windowed;
        window.visible = false;
        window.focused = false;
    }
    window
}

fn build_production_voxel_frontend_app_shell_inner(
    launch: &crate::ProductionVoxelLaunchConfig,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_mut))] mut summary: crate::ProductionVoxelLaunchSummary,
    #[cfg(feature = "gpu-runtime")] mut runtime: crate::GpuLiveBrainRuntime,
    #[cfg(feature = "gpu-runtime")] confirmed_save: Option<PortableSaveFile>,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    #[cfg(feature = "gpu-runtime")]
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
        #[cfg(feature = "vfx-hanabi")]
        app.init_resource::<Assets<bevy_hanabi::prelude::EffectAsset>>();
    } else {
        #[cfg(windows)]
        bevy::tasks::IoTaskPool::get_or_init(|| {
            bevy::tasks::TaskPoolBuilder::new()
                .num_threads(((bevy::tasks::available_parallelism() + 2) / 4).clamp(1, 4))
                .thread_name("IO Task Pool".into())
                .stack_size(16 * 1024 * 1024)
                .build()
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
        if wgpu_settings.backends.is_some_and(|apis| apis.contains(bevy::render::settings::Backends::DX12)) {
            use bevy::render::settings::InstanceFlags;
            // DXC treats Hanabi labels such as "hanabi:shader:utils" as input
            // file names. Keep validation and omit only the native debug labels.
            wgpu_settings.instance_flags |= InstanceFlags::DISCARD_HAL_LABELS | InstanceFlags::VALIDATION_INDIRECT_CALL;
            #[cfg(feature = "gpu-runtime")]
            if std::env::var_os("WGPU_DX12_COMPILER").is_none() {
                wgpu_settings.dx12_shader_compiler = alife_gpu_backend::installed_dx12_compiler().unwrap_or_default();
            }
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
        #[cfg(feature = "vfx-hanabi")]
        app.add_plugins(bevy_hanabi::prelude::HanabiPlugin);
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
    app.insert_resource(ProductionGpuBrainAuthorityResource { telemetry: initial_authority });
    #[cfg(feature = "gpu-runtime")]
    {
        app.add_message::<ProductionCuratedFounderResetCommand>()
            .insert_resource(ProductionCuratedFounderResetResultResource::default());
        runtime.set_performance_measurement_enabled(
            launch.record_performance || crate::production_voxel_renderer::renderer_benchmark::enabled(),
        );
        let telemetry = runtime.authority_telemetry();
        let presentation =
            LiveBrainPresentationFrameResource::from_authoritative_world(runtime.world()).map_err(|e| {
                GameAppShellError::InvalidProductionFrontend {
                    message: format!("failed to seed live presentation frames: {e:?}"),
                }
            })?;
        let compute_gate = runtime.gpu_compute_priority_gate();
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.insert_resource(ComputeGpuPriorityGateResource(compute_gate)).add_systems(
                bevy::render::Render,
                yield_render_for_compute_gpu
                    .after(bevy::render::RenderSystems::Prepare)
                    .before(bevy::render::RenderSystems::Render),
            );
        }
        app.insert_resource(ProductionGpuBrainAuthorityResource { telemetry })
            .insert_resource(presentation)
            .init_resource::<ProductionTickProfile>()
            .insert_resource(ProductionGpuBrainTickScheduleResource::new_with_playback(
                PRODUCTION_GPU_STARTUP_RENDER_FRAMES,
                initial_runtime_settings.0,
                initial_runtime_settings.1,
            ))
            .insert_non_send(ProductionGpuBrainRuntimeResource::new(runtime))
            .add_systems(
                Update,
                tick_production_gpu_brain
                    .in_set(crate::production_voxel_renderer::ProductionVoxelPresentationSet::LiveGpuTick),
            );
    }
    #[cfg(feature = "gpu-runtime")]
    if let Some(save) = &confirmed_save {
        // Use the confirmed generation for presentation as well as cognition.
        // Another writer may already have advanced the on-disk pointer.
        crate::production_voxel_renderer::spawn_production_scene_from_save(&mut app, &summary, save)?;
    } else {
        crate::spawn_fvr03_production_voxel_scene(&mut app, &summary)?;
    }
    #[cfg(not(feature = "gpu-runtime"))]
    crate::spawn_fvr03_production_voxel_scene(&mut app, &summary)?;
    #[cfg(feature = "gpu-runtime")]
    if !summary.dry_run && !launch.record_performance {
        live_tick_worker::install(&mut app);
    }
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        reconcile_production_presentation
            .in_set(crate::production_voxel_renderer::ProductionVoxelPresentationSet::ProceduralAnimation),
    );
    if let Some(seconds) = launch.smoke_seconds {
        app.insert_resource(ProductionVoxelSmokeTimer {
            started: Instant::now(),
            duration: Duration::from_secs(u64::from(seconds)),
        })
        .add_systems(bevy::prelude::Last, close_after_production_smoke_timeout);
    }
    #[cfg(feature = "gpu-runtime")]
    if confirmed_save.is_some() {
        crate::production_voxel_renderer::menu::finish_cold_load(app.world_mut());
    }
    Ok((app, summary))
}

#[cfg(feature = "gpu-runtime")]
fn reconcile_production_presentation(
    frame: Res<LiveBrainPresentationFrameResource>,
    mut entity_map: ResMut<BevyEntityMap>,
    roots: Query<(Entity, &crate::production_voxel_renderer::ProductionCreatureAssemblyRoot)>,
    mut selection: ResMut<crate::production_voxel_renderer::Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<crate::production_voxel_renderer::Fvr04ProductionCreatureFollowResource>,
    mut scene: ResMut<crate::production_voxel_renderer::Fvr04ProductionCreatureSceneResource>,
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
    scene.expression_buffer.retain_mut(|sample| {
        let Some(row) = frame.current.organism(sample.stable_id) else {
            return false;
        };
        if row.organism_id != sample.organism_id
            || !row.lifecycle.is_alive()
            || entity_map.bevy_entity(sample.stable_id).is_none()
        {
            return false;
        }
        let h = &row.biochemistry.homeostasis;
        let cog = frame.current.cognitive_for_organism(sample.organism_id);
        sample.brain_class_id = cog.and_then(|c| c.brain_class_id);
        sample.brain_neuron_count = cog.and_then(|c| c.brain_neuron_count);
        sample.fast_memory_count = cog.and_then(|c| c.fast_memory_count);
        sample.lifetime_memory_count = cog.and_then(|c| c.lifetime_memory_count);
        sample.memory_record_count =
            sample.fast_memory_count.zip(sample.lifetime_memory_count).and_then(|(f, l)| f.checked_add(l));
        sample.concept_count = cog.and_then(|c| c.concept_count);
        sample.unresolved_gap_count = cog.and_then(|c| c.unresolved_gap_count);
        sample.lifetime_learning_enabled = cog.and_then(|c| c.learning_active);
        sample.sleep_phase_raw = cog.and_then(|c| c.sleep_phase_raw);
        sample.consolidation_state_raw = cog.and_then(|c| c.consolidation_state_raw);
        sample.last_consolidated_tick = cog.and_then(|c| c.last_consolidated_tick);
        sample.topology_update_count = cog.and_then(|c| c.topology_update_count);
        sample.hunger = h.drives.hunger;
        sample.body_energy = Some(row.biochemistry.body.energy);
        sample.praise_signal = h.hormones.extension[0];
        sample.last_attempt_blocked = row.outcome.as_ref().is_some_and(|o| {
            o.patch_sealed
                && o.patch_success == Some(false)
                && (o.physical_contact == Some(alife_core::PhysicalContactKind::Blocked)
                    || o.action_failure == Some(alife_core::ReferenceActionFailure::Blocked))
        });
        let target = row.motor.as_ref().and_then(|m| m.target_entity).and_then(|t| frame.current.object(t));
        if let Some(resp) = crate::production_voxel_renderer::v0_confirmed_creature_response(
            row,
            frame.previous.organism(sample.stable_id),
            target,
        ) {
            if resp != "Attempt blocked" {
                sample.last_response = Some(resp);
            }
        }
        sample.fatigue = h.drives.fatigue;
        sample.fear = h.drives.fear;
        sample.cortisol = h.hormones.cortisol;
        sample.dopamine = h.hormones.dopamine;
        sample.reproductive_drive = h.drives.reproductive_drive;
        sample.sleep_pressure = h.hormones.sleep_pressure;
        sample.social = ((row.object.social_affinity + 1.0) * 0.5).clamp(0.0, 1.0);
        if h.validate_contract().is_ok() {
            sample.expression = crate::creature_expression_state(row.sleep_phase, h);
            sample.animation =
                crate::creature_animation_state(row.sleep_phase, h, row.motor.as_ref().and_then(|m| m.action_kind));
        }
        if sample.display_label != row.object.label {
            sample.display_label.clone_from(&row.object.label);
        }
        true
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

#[cfg(feature = "gpu-runtime")]
struct ProductionHeadlessHandoff(
    std::rc::Rc<std::cell::RefCell<Option<(crate::GpuLiveBrainRuntime, ProductionVoxelLaunchSummary)>>>,
);

#[cfg(feature = "gpu-runtime")]
fn handoff_production_to_headless(world: &mut bevy::prelude::World) {
    if world.get_resource::<ProductionGpuBrainTickScheduleResource>().is_some_and(|s| s.failed || s.is_paused())
        || world
            .get_resource::<crate::production_voxel_renderer::menu::MenuState>()
            .is_some_and(crate::production_voxel_renderer::menu::is_open)
    {
        return;
    }
    use crate::production_voxel_renderer::Fvr05ProductionUxStateResource;
    if world.resource::<Fvr05ProductionUxStateResource>().settings.playback_mode()
        != crate::ProductionRunMode::HeadlessMaxSpeed
    {
        return;
    }
    let mut summary = world.resource::<ProductionVoxelFrontendResource>().summary.clone();
    summary.ui_settings = world.resource::<Fvr05ProductionUxStateResource>().settings.clone();
    let stop_path = std::path::Path::new(&summary.ui_settings.runtime_save_path).with_extension("stop");
    if stop_path.exists() {
        let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
        ux.last_error =
            Some(format!("Remove the existing headless stop file before starting: {}", stop_path.display()));
        ux.settings.run_mode = Some(crate::ProductionRunMode::OneX);
        world.resource_mut::<ProductionGpuBrainTickScheduleResource>().set_run_mode(crate::ProductionRunMode::OneX);
        return;
    }
    if let Some(runtime) = world.remove_non_send::<ProductionGpuBrainRuntimeResource>() {
        *world.non_send::<ProductionHeadlessHandoff>().0.borrow_mut() = Some((runtime.runtime, summary));
        world.write_message(AppExit::Success);
    }
}

pub fn run_production_voxel_frontend_window(
    launch: &crate::ProductionVoxelLaunchConfig,
) -> Result<crate::ProductionVoxelLaunchSummary, GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    #[cfg(feature = "gpu-runtime")]
    {
        let (admitted, summary, runtime) = prepare_production_runtime(&resolved)?;
        run_prepared_window(&admitted, summary, runtime, None)
    }
    #[cfg(not(feature = "gpu-runtime"))]
    run_prepared_window(&resolved)
}

fn run_prepared_window(
    launch: &crate::ProductionVoxelLaunchConfig,
    #[cfg(feature = "gpu-runtime")] summary: ProductionVoxelLaunchSummary,
    #[cfg(feature = "gpu-runtime")] runtime: crate::GpuLiveBrainRuntime,
    #[cfg(feature = "gpu-runtime")] confirmed_save: Option<PortableSaveFile>,
) -> Result<crate::ProductionVoxelLaunchSummary, GameAppShellError> {
    #[cfg(feature = "gpu-runtime")]
    let (mut app, mut summary) = {
        if summary.ui_settings.playback_mode() == crate::ProductionRunMode::HeadlessMaxSpeed {
            crate::production_run_mode::run_headless_max_runtime(
                runtime,
                &summary,
                launch.smoke_seconds.map(|s| Duration::from_secs(u64::from(s))),
            )?;
            return Ok(summary);
        }
        build_production_voxel_frontend_app_shell_inner(launch, summary, runtime, confirmed_save)?
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let (mut app, mut summary) = build_production_voxel_frontend_app_shell(launch)?;
    #[cfg(feature = "gpu-runtime")]
    let handoff = std::rc::Rc::new(std::cell::RefCell::new(None));
    #[cfg(feature = "gpu-runtime")]
    app.insert_non_send(ProductionHeadlessHandoff(handoff.clone()))
        .add_systems(bevy::prelude::Last, handoff_production_to_headless);
    if let AppExit::Error(code) = app.run() {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!("production voxel window exited with error code {code}"),
        });
    }
    #[cfg(feature = "gpu-runtime")]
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

#[test]
fn timed_capture_stops_requesting_frames_and_waits_for_gpu_readback() {
    use bevy::{prelude::Last, render::view::screenshot::Screenshot};

    let mut app = App::new();
    app.insert_resource(ProductionVoxelSmokeTimer { started: Instant::now(), duration: Duration::ZERO })
        .add_systems(Update, (|| panic!("capture after timeout")).run_if(accepting_screenshots))
        .add_systems(Last, close_after_production_smoke_timeout);
    let pending = app.world_mut().spawn(Screenshot::primary_window()).id();
    app.update();
    assert_eq!(app.should_exit(), None);
    app.world_mut().despawn(pending);
    app.update();
    assert_eq!(app.should_exit(), Some(AppExit::Success));
}

#[cfg(all(test, feature = "gpu-runtime"))]
mod production_schedule_regression_tests {
    use super::ProductionGpuBrainTickScheduleResource;
    use crate::{ProductionRunMode as Mode, RuntimePlaybackState};

    #[test]
    fn an_older_same_world_autosave_cannot_roll_back_a_selected_save() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let mut source = crate::tests::fixtures::current_scene_save(&root, 0);
        source.world.tick = alife_core::Tick::new(1807);
        let mut cached = source.clone();
        assert_eq!(super::resume_age(&source, &cached), super::ResumeAge::Current);
        cached.world.tick = alife_core::Tick::new(942);
        assert_eq!(super::resume_age(&source, &cached), super::ResumeAge::Older);
        cached.save_id.push_str("-different");
        assert_eq!(super::resume_age(&source, &cached), super::ResumeAge::Foreign);
    }

    #[test]
    fn care_pacing_preserves_clock_pause_step_speed_and_unpaced_modes() {
        for (mode, ticks) in [(Mode::TwoX, 2), (Mode::FourX, 4)] {
            let mut s = ProductionGpuBrainTickScheduleResource::new(0);
            s.set_run_mode(mode);
            assert_eq!(s.observe_frame(0.05).unwrap(), ticks);
            s.pause();
            assert_eq!(s.observe_frame(0.05).unwrap(), 0);
        }
        let mut s =
            ProductionGpuBrainTickScheduleResource::new_with_playback(12, RuntimePlaybackState::Paused, Mode::MaxSpeed);
        s.set_run_mode(Mode::OneX);
        assert!(s.is_paused() && s.observe_frame(30.0).unwrap() == 0);
        s.toggle_playback();
        let normal_ticks: u32 = (0..60).map(|_| s.observe_frame(1.0 / 60.0).unwrap()).sum();
        assert_eq!(normal_ticks, 20);
        s.set_run_mode(Mode::MaxSpeed);
        assert_eq!(s.scheduler.accumulator_micros, 0);
        assert_eq!(s.observe_frame(0.0).unwrap(), 4);
        assert_eq!(s.observe_frame(30.0).unwrap(), 4);
        s.queue_step();
        let scheduled = s.observe_frame(30.0).unwrap();
        assert_eq!(super::production_tick_decision(s.playback, s.step_pending, scheduled), (1, true));
        s.set_run_mode(Mode::HeadlessMaxSpeed);
        assert!(s.is_paused() && s.observe_frame(0.0).unwrap() == 0);
        s.toggle_playback();
        assert_eq!(s.observe_frame(0.0).unwrap(), 4);
    }
}

#[cfg(test)]
mod live_presentation_regression_tests {
    use super::{LiveBrainPresentationFrameError as ErrKind, LiveBrainPresentationFrameResource};
    use crate::{
        LiveBrainTickSummary, LiveCognitivePresentationSnapshot, G03_LIVE_BRAIN_LOOP_SCHEMA,
        G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
    };
    use alife_core::{
        BrainCapacityClass, BrainTickStatus, CreatureGenome, FoundationGeneticIdentity, OrganismId, Tick, Vec3f,
    };
    use alife_world::{HeadlessScenarioBuilder, WorldOrganismRecord};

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
        let resident = OrganismId::new(1).unwrap();
        let foreign = OrganismId::new(2).unwrap();
        let mut world = HeadlessScenarioBuilder::new(21).agent("agent", resident, Vec3f::ZERO).build().unwrap();
        let eid = world.entity_id("agent").unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let pheno = genome.express().unwrap();
        world
            .register_organism_record(WorldOrganismRecord::newborn(resident, eid, genome, pheno, Tick::ZERO).unwrap())
            .unwrap();
        let mut frames = LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();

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

        let next = LiveBrainPresentationFrameResource::prepare_tick(
            vec![tick_summary(resident)],
            vec![cog(resident)],
            &world,
            true,
        )
        .unwrap();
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
            let stale = LiveBrainPresentationFrameResource::prepare_tick(s, vec![], &world, true).unwrap();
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
}
