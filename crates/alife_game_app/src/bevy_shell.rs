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

    #[cfg(feature = "gpu-runtime")]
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
        Ok(Some(LiveBrainPresentationFrame::assemble_with_objects(
            world,
            snapshot,
            tick_summaries,
            cognitive_by_id,
            reusable_world_objects.unwrap_or_default(),
        )))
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
    // Cap render-thread deferral to half a 60 Hz frame so compute priority
    // protects inference headroom without turning a single overlap into a long stall.
    gate.0.yield_if_compute_active(Duration::from_millis(8));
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
        Self::new_reusing(outcome, owner, &mut None)
    }

    fn new_reusing(
        outcome: crate::GpuLiveTickOutcome,
        owner: &mut ProductionGpuBrainRuntimeResource,
        reusable_objects: &mut Option<BTreeMap<u64, WorldObject>>,
    ) -> Self {
        match outcome {
            crate::GpuLiveTickOutcome::NoProgress(reason) => Self::NoProgress(reason),
            crate::GpuLiveTickOutcome::Progressed(summaries) => {
                let start = Instant::now();
                let runtime = &owner.runtime;
                let cognitive = runtime.live_cognitive_presentation_snapshots(&summaries);
                let next = LiveBrainPresentationFrameResource::prepare_tick_reusing(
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
type PreparedGpuRuntimeLaunch =
    (AppShellLaunchConfig, Option<RuntimeScene>, Option<(crate::GpuDurableSaveManifest, crate::GpuLoadedSaveManifest)>);

// A preset is only the initial scene when we publish it. A current checkpoint
// can differ even at the same tick (for example, a paused player picked up a resident).
#[cfg(feature = "gpu-runtime")]
#[derive(Debug)]
struct RuntimeScene {
    generation: crate::GpuLoadedSaveManifest,
    population: u16,
}

#[cfg(feature = "gpu-runtime")]
fn checked_runtime_population(
    save: &PortableSaveFile,
    profile_id: crate::ProductionFrontendProfileId,
) -> Result<u16, GameAppShellError> {
    let pop = save.world.objects.iter().filter(|o| o.kind == WorldObjectKind::Agent).count();
    let cap = profile_id.budget().maximum_profile_population;
    if pop > usize::from(cap) {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!("saved world population {pop} exceeds this graphics profile's capacity of {cap}; select a larger profile"),
        });
    }
    Ok(pop as u16)
}

#[cfg(feature = "gpu-runtime")]
impl RuntimeScene {
    fn update_summary(&self, launch: &ProductionVoxelLaunchConfig, summary: &mut ProductionVoxelLaunchSummary) {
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

#[cfg(feature = "gpu-runtime")]
struct VerifiedRuntimeSave {
    manifest: crate::GpuDurableSaveManifest,
    loaded: crate::GpuLoadedSaveManifest,
    journal_len: usize,
}

#[cfg(feature = "gpu-runtime")]
fn open_existing_verified_runtime_save(
    path: &std::path::Path,
    asset_root: &std::path::Path,
) -> Result<Option<VerifiedRuntimeSave>, GameAppShellError> {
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
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: "runtime checkpoint pointer must be a regular file".into(),
        });
    }
    let (manifest, loaded) = crate::GpuDurableSaveManifest::open_loaded(path, asset_root)?;
    let journal_len = manifest.published_journal_len(&loaded)?;
    Ok(Some(VerifiedRuntimeSave { manifest, loaded, journal_len }))
}

#[cfg(feature = "gpu-runtime")]
fn prepare_production_gpu_runtime_launch(
    launch: &ProductionVoxelLaunchConfig,
    summary: &ProductionVoxelLaunchSummary,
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

#[cfg(feature = "gpu-runtime")]
fn prepare_production_gpu_runtime_launch_at(
    launch: &ProductionVoxelLaunchConfig,
    runtime_save_path: PathBuf,
    profile_id: crate::ProductionFrontendProfileId,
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
            return Err(GameAppShellError::InvalidProductionFrontend {
                message:
                    "existing runtime checkpoint lacks its own owned asset store; refusing to alias source owned assets"
                        .into(),
            });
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
    let legacy_path = runtime_save_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(format!("{}_runtime_save.json", profile_id.label()));
    let existing_verified = match existing_runtime_assets {
        Some(existing_assets) => open_existing_verified_runtime_save(&runtime_save_path, &existing_assets)?
            .map(|verified| (verified, existing_assets)),
        None => None,
    };
    let prepared = if let Some((VerifiedRuntimeSave { manifest, loaded, .. }, existing_runtime_assets)) =
        existing_verified
    {
        match resume_age(source, &loaded.save) {
            ResumeAge::Foreign => {
                return Err(GameAppShellError::InvalidProductionFrontend {
                    message: "runtime checkpoint belongs to a different saved world".into(),
                });
            }
            ResumeAge::Older => None,
            ResumeAge::Current => {
                let population = checked_runtime_population(&loaded.save, profile_id)?;
                // Share the immutable generation until the preset has been dropped.
                // Never reopen a pointer that another writer may already have advanced.
                let scene = RuntimeScene { generation: loaded.clone(), population };
                Some((manifest, loaded, existing_runtime_assets, scene))
            }
        }
    } else if !launch.dry_run && !crate::production_voxel_frontend::same_path_identity(&runtime_save_path, &legacy_path)
    {
        let legacy_assets = if copy_from_owned {
            distinct_owned_store(&legacy_path)
        } else {
            Some(crate::resolve_save_asset_root(&legacy_path, asset_root))
        };
        let legacy_verified = match legacy_assets {
            Some(assets) => open_existing_verified_runtime_save(&legacy_path, &assets)?.map(|v| (v, assets)),
            None => None,
        };
        if let Some((
            VerifiedRuntimeSave { manifest: legacy_manifest, loaded: legacy_loaded, journal_len },
            legacy_assets,
        )) = legacy_verified
        {
            if resume_age(source, &legacy_loaded.save) == ResumeAge::Current {
                let population = checked_runtime_population(&legacy_loaded.save, profile_id)?;
                let journal = (journal_len > 0)
                    .then(|| legacy_manifest.load_sleep_transaction_journal(&legacy_loaded))
                    .transpose()?;
                legacy_loaded.save.restore_headless_world()?;
                let (durable, published, target_assets) = if copy_from_owned {
                    let static_manifest = static_manifest.as_ref().expect("loaded static manifest for owned copy");
                    let mut materialized = crate::materialize_owned_copy_assets(
                        &runtime_save_path,
                        &legacy_assets,
                        &[static_manifest, &legacy_loaded.save.assets],
                    )?;
                    let target_assets = materialized.asset_root().to_path_buf();
                    let (durable, published) = crate::GpuDurableSaveManifest::publish_snapshot_loaded(
                        &runtime_save_path,
                        &target_assets,
                        &legacy_loaded.save,
                    )?;
                    materialized.disarm();
                    (durable, published, target_assets)
                } else {
                    publish_into_runtime_save(&legacy_loaded.save)?
                };
                let loaded = if let Some(journal) = journal {
                    durable.publish_sleep_transaction_journal_profiled(&published, &journal, false)?.published
                } else {
                    published
                };
                // Migration published this exact snapshot. Reuse the legacy copy.
                let scene = RuntimeScene { generation: legacy_loaded, population };
                Some((durable, loaded, target_assets, scene))
            } else {
                None
            }
        } else {
            None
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
        let (admitted, summary, runtime, scene_save) = prepare_production_runtime(&resolved)?;
        build_production_voxel_frontend_app_shell_with_scene_save(&admitted, summary, runtime, None, Some(scene_save))
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let summary = crate::run_production_voxel_frontend_preflight(&resolved)?;
        build_production_voxel_frontend_app_shell_inner(&resolved, summary)
    }
}

#[cfg(feature = "gpu-runtime")]
struct AdmittedScene {
    save: PortableSaveFile,
    resume_card: Option<crate::production_voxel_renderer::menu::VerifiedEntry>,
}

#[cfg(feature = "gpu-runtime")]
fn prepare_production_runtime(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<
    (ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary, crate::GpuLiveBrainRuntime, AdmittedScene),
    GameAppShellError,
> {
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
        let runtime = restore_production_runtime_from_loaded(
            &runtime_launch,
            &save.config,
            &summary,
            resume.durable,
            resume.loaded,
            None,
        )?;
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
    let runtime = match prepared {
        Some((durable, loaded)) => {
            restore_production_runtime_from_loaded(&runtime_launch, &world_config, &summary, durable, loaded, None)?
        }
        None => restore_production_runtime(&runtime_launch, &world_config, &summary, None)?,
    };
    Ok((launch.clone(), summary, runtime, AdmittedScene { save: scene_save, resume_card: None }))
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
    let runtime =
        crate::GpuLiveBrainRuntime::from_validated_launch_config_at(backend, runtime_launch, world_config, expected)?;
    attach_production_lineage_archive(runtime, runtime_launch, summary)
}

#[cfg(feature = "gpu-runtime")]
fn restore_production_runtime_from_loaded(
    runtime_launch: &AppShellLaunchConfig,
    world_config: &alife_world::RuntimeConfig,
    summary: &ProductionVoxelLaunchSummary,
    durable_manifest: crate::GpuDurableSaveManifest,
    loaded_save: crate::GpuLoadedSaveManifest,
    expected: Option<&crate::GpuSaveManifestDigest>,
) -> Result<crate::GpuLiveBrainRuntime, GameAppShellError> {
    let backend =
        alife_gpu_backend::GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .map_err(|e| GameAppShellError::NeuralBackendUnavailable { message: e.to_string() })?;
    let runtime = crate::GpuLiveBrainRuntime::from_validated_loaded_save_at(
        backend,
        runtime_launch,
        world_config,
        durable_manifest,
        loaded_save,
        expected,
    )?;
    attach_production_lineage_archive(runtime, runtime_launch, summary)
}

#[cfg(feature = "gpu-runtime")]
fn attach_production_lineage_archive(
    mut runtime: crate::GpuLiveBrainRuntime,
    runtime_launch: &AppShellLaunchConfig,
    summary: &ProductionVoxelLaunchSummary,
) -> Result<crate::GpuLiveBrainRuntime, GameAppShellError> {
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

fn startup_io_task_pool_threads(available: usize) -> usize {
    (available / 2).clamp(1, 4)
}

fn startup_async_compute_task_pool_threads(available: usize) -> usize {
    available.saturating_sub(2).clamp(1, 6)
}

fn review_window(mut window: Window, timed: bool, measuring: bool, background: bool) -> Window {
    if timed && measuring && background {
        window.mode = WindowMode::Windowed;
        window.visible = false;
        window.focused = false;
    }
    window
}

#[cfg(feature = "gpu-runtime")]
fn build_production_voxel_frontend_app_shell_inner(
    launch: &crate::ProductionVoxelLaunchConfig,
    summary: crate::ProductionVoxelLaunchSummary,
    runtime: crate::GpuLiveBrainRuntime,
    confirmed_save: Option<PortableSaveFile>,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    build_production_voxel_frontend_app_shell_with_scene_save(launch, summary, runtime, confirmed_save, None)
}

#[cfg(not(feature = "gpu-runtime"))]
fn build_production_voxel_frontend_app_shell_inner(
    launch: &crate::ProductionVoxelLaunchConfig,
    summary: crate::ProductionVoxelLaunchSummary,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    build_production_voxel_frontend_app_shell_with_scene_save(launch, summary)
}

fn build_production_voxel_frontend_app_shell_with_scene_save(
    launch: &crate::ProductionVoxelLaunchConfig,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_mut))] mut summary: crate::ProductionVoxelLaunchSummary,
    #[cfg(feature = "gpu-runtime")] mut runtime: crate::GpuLiveBrainRuntime,
    #[cfg(feature = "gpu-runtime")] confirmed_save: Option<PortableSaveFile>,
    #[cfg(feature = "gpu-runtime")] preloaded_scene_save: Option<AdmittedScene>,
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
        let available_threads = bevy::tasks::available_parallelism();
        bevy::tasks::IoTaskPool::get_or_init(|| {
            let builder = bevy::tasks::TaskPoolBuilder::new()
                .num_threads(startup_io_task_pool_threads(available_threads))
                .thread_name("IO Task Pool".into());
            #[cfg(windows)]
            let builder = builder.stack_size(16 * 1024 * 1024);
            builder.build()
        });
        // Bevy's PipelineCache compiles render pipelines on AsyncComputeTaskPool;
        // default TaskPoolOptions gives it only 25% of cores (2 threads on 8-core).
        // Pre-initializing here scales cold pipeline compilation while reserving
        // headroom for main/render/simulation threads and leaving ComputeTaskPool intact.
        bevy::tasks::AsyncComputeTaskPool::get_or_init(|| {
            let builder = bevy::tasks::TaskPoolBuilder::new()
                .num_threads(startup_async_compute_task_pool_threads(available_threads))
                .thread_name("Async Compute Task Pool".into());
            #[cfg(windows)]
            let builder = builder.stack_size(16 * 1024 * 1024);
            builder.build()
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
    let is_cold_confirmed = confirmed_save.is_some();
    #[cfg(feature = "gpu-runtime")]
    let (scene_save, resume_card) = match (confirmed_save, preloaded_scene_save) {
        // A confirmed generation wins even if the on-disk pointer has advanced.
        (Some(save), _) => (Some(save), None),
        (None, Some(scene)) => (Some(scene.save), scene.resume_card),
        (None, None) => (runtime.published_save_for_path(&summary.save_path).cloned(), None),
    };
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
    if let Some(save) = scene_save {
        crate::production_voxel_renderer::spawn_production_scene_from_validated_save(&mut app, &summary, save)?;
    } else {
        crate::spawn_fvr03_production_voxel_scene(&mut app, &summary)?;
    }
    #[cfg(not(feature = "gpu-runtime"))]
    crate::spawn_fvr03_production_voxel_scene(&mut app, &summary)?;
    #[cfg(feature = "gpu-runtime")]
    if let Some(card) = resume_card {
        card.install(&mut app);
    }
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
    if is_cold_confirmed {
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
        let (admitted, summary, runtime, scene_save) = prepare_production_runtime(&resolved)?;
        run_prepared_window_with_scene_save(&admitted, summary, runtime, None, Some(scene_save))
    }
    #[cfg(not(feature = "gpu-runtime"))]
    run_prepared_window(&resolved)
}

#[cfg(feature = "gpu-runtime")]
fn run_prepared_window(
    launch: &crate::ProductionVoxelLaunchConfig,
    summary: ProductionVoxelLaunchSummary,
    runtime: crate::GpuLiveBrainRuntime,
    confirmed_save: Option<PortableSaveFile>,
) -> Result<crate::ProductionVoxelLaunchSummary, GameAppShellError> {
    run_prepared_window_with_scene_save(launch, summary, runtime, confirmed_save, None)
}

#[cfg(not(feature = "gpu-runtime"))]
fn run_prepared_window(
    launch: &crate::ProductionVoxelLaunchConfig,
) -> Result<crate::ProductionVoxelLaunchSummary, GameAppShellError> {
    run_prepared_window_with_scene_save(launch)
}

fn run_prepared_window_with_scene_save(
    launch: &crate::ProductionVoxelLaunchConfig,
    #[cfg(feature = "gpu-runtime")] summary: ProductionVoxelLaunchSummary,
    #[cfg(feature = "gpu-runtime")] runtime: crate::GpuLiveBrainRuntime,
    #[cfg(feature = "gpu-runtime")] confirmed_save: Option<PortableSaveFile>,
    #[cfg(feature = "gpu-runtime")] preloaded_scene_save: Option<AdmittedScene>,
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
        build_production_voxel_frontend_app_shell_with_scene_save(
            launch,
            summary,
            runtime,
            confirmed_save,
            preloaded_scene_save,
        )?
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
fn startup_task_pool_thread_budgets_scale_io_and_async_pipeline_compilers() {
    assert_eq!((startup_io_task_pool_threads(1), startup_async_compute_task_pool_threads(1)), (1, 1));
    assert_eq!((startup_io_task_pool_threads(2), startup_async_compute_task_pool_threads(2)), (1, 1));
    assert_eq!((startup_io_task_pool_threads(3), startup_async_compute_task_pool_threads(3)), (1, 1));
    assert_eq!((startup_io_task_pool_threads(4), startup_async_compute_task_pool_threads(4)), (2, 2));
    assert_eq!((startup_io_task_pool_threads(6), startup_async_compute_task_pool_threads(6)), (3, 4));
    assert_eq!((startup_io_task_pool_threads(8), startup_async_compute_task_pool_threads(8)), (4, 6));
    assert_eq!((startup_io_task_pool_threads(16), startup_async_compute_task_pool_threads(16)), (4, 6));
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
    fn load_existing_scene_tracks_the_selected_checkpoint_even_when_paused() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let assets = scratch.path().join("assets");
        let preset = crate::tests::fixtures::current_scene_save(&root, 1);
        let paused = crate::tests::fixtures::current_scene_save(&root, 2);
        let mut current = paused.clone();
        copy_scene_assets(&root, &assets, &current);
        let mut world = current.restore_headless_world().unwrap();
        let held = world.organism_entity_ids()[1].1;
        world.begin_player_hold(held).unwrap();
        current.replace_headless_world_snapshot(&world).unwrap();
        let mut launch =
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
        launch.app_launch.save_path = scratch.path().join("preset.json");
        let profile = crate::ProductionFrontendProfileId::MinSpecComfort1080p;
        // Same roster and tick with a different hand, then a newer roster than the preset.
        for (source, tick) in [(&paused, paused.world.tick), (&preset, alife_core::Tick::new(15))] {
            current.world.tick = tick;
            let path = scratch.path().join(format!("runtime-{}.json", tick.raw()));
            crate::GpuDurableSaveManifest::publish_snapshot(&path, &assets, &current).unwrap();
            let (runtime, scene, prepared) =
                super::prepare_production_gpu_runtime_launch_at(&launch, path.clone(), profile, &assets, source)
                    .unwrap();
            assert_eq!(runtime.save_path, path);
            assert_eq!(launch.app_launch.save_path, scratch.path().join("preset.json"));
            let scene = scene.unwrap();
            assert_eq!(scene.population, 2);
            let (_, loaded) = prepared.unwrap();
            assert!(scene.generation.same_exact_save(&loaded));
            let save = scene.generation.into_save();
            assert_eq!(save, loaded.save);
            assert_eq!(save.world.player_hold.as_ref().unwrap().object_id, held);
            let projected = crate::production_voxel_frontend::production_voxel_save_with_population_validated(
                save,
                profile,
                scene.population,
            )
            .unwrap();
            assert_eq!(projected.world.tick, tick);
            assert!(crate::saved_terrain_view(&projected).unwrap().creatures.iter().any(|c| c.stable_id == held));
        }
    }

    #[test]
    fn load_existing_runtime_cache_rejects_damaged_authority_journal_and_non_files() {
        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let asset_root = scratch.path().join("assets_root");
        let mut source = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        source.world.tick = alife_core::Tick::new(10);
        copy_scene_assets(&fixture_root, &asset_root, &source);

        let mut launch =
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
        launch.world_source = crate::ProductionWorldSource::LoadExisting;
        launch.dry_run = false;
        let profile = crate::ProductionFrontendProfileId::MinSpecComfort1080p;
        let runtime_path = scratch.path().join("runtime/MinSpecComfort1080p_4242_runtime_save.json");

        // Fresh publish creates a verified durable generation and reuses the source scene.
        let (runtime_launch, scene, prepared) = super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .unwrap();
        assert!(scene.is_none());
        let (durable, loaded) = prepared.unwrap();
        assert_eq!(runtime_launch.save_path, runtime_path);
        assert_eq!(loaded.save, source);
        assert_eq!(durable.published_journal_len(&loaded).unwrap(), 0);

        // Current runtime checkpoint is reused in place without republishing.
        let (_, _, reused) = super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .unwrap();
        assert_eq!(reused.unwrap().1.digest, loaded.digest);

        let header: serde_json::Value = serde_json::from_slice(&std::fs::read(&runtime_path).unwrap()).unwrap();
        let dir = runtime_path.parent().unwrap();
        let save_artifact = dir.join(header["gpu_checkpoint_authority"]["save"]["file_name"].as_str().unwrap());
        let journal_artifact = dir.join(header["gpu_checkpoint_authority"]["journal"]["file_name"].as_str().unwrap());

        let mut newer_source = source.clone();
        newer_source.world.tick = alife_core::Tick::new(20);

        // Damaged authority save artifact must fail for both Current and Older sources
        // without overwriting the damaged checkpoint.
        let orig_save = std::fs::read(&save_artifact).unwrap();
        let mut bad_save = orig_save.clone();
        bad_save[0] ^= 1;
        std::fs::write(&save_artifact, &bad_save).unwrap();
        assert_eq!(alife_world::PortableSaveFile::from_json_file(&runtime_path).unwrap(), source);
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &newer_source,
        )
        .is_err());
        assert_eq!(std::fs::read(&save_artifact).unwrap(), bad_save);
        std::fs::write(&save_artifact, &orig_save).unwrap();

        // Damaged authority journal artifact must also fail for Current and Older sources.
        let orig_journal = std::fs::read(&journal_artifact).unwrap();
        let mut bad_journal = orig_journal.clone();
        bad_journal[0] ^= 1;
        std::fs::write(&journal_artifact, &bad_journal).unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &newer_source,
        )
        .is_err());
        std::fs::write(&journal_artifact, &orig_journal).unwrap();

        // Healthy older runtime checkpoint advances to newer_source; foreign save fails.
        let (_, _, refreshed) = super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &newer_source,
        )
        .unwrap();
        assert_eq!(refreshed.unwrap().1.save, newer_source);

        let mut foreign = source.clone();
        foreign.save_id = "other-world".into();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            runtime_path.clone(),
            profile,
            &asset_root,
            &foreign,
        )
        .is_err());

        // Legacy direct runtime save remains supported, but a corrupt sidecar journal fails.
        let direct_path = scratch.path().join("direct/MinSpecComfort1080p_4242_runtime_save.json");
        std::fs::create_dir_all(direct_path.parent().unwrap()).unwrap();
        source.to_json_file(&direct_path).unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            direct_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_ok());
        std::fs::write(
            direct_path.with_file_name(".MinSpecComfort1080p_4242_runtime_save.json.sleep-journal-v2.json"),
            b"{corrupt journal",
        )
        .unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            direct_path.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            direct_path,
            profile,
            &asset_root,
            &newer_source,
        )
        .is_err());

        // Non-file pointers (directories and symlinks) must never be accepted.
        let dir_pointer = scratch.path().join("dir_pointer");
        std::fs::create_dir_all(&dir_pointer).unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(&launch, dir_pointer, profile, &asset_root, &source,)
            .is_err());
        let link_pointer = scratch.path().join("linked_runtime_save.json");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&runtime_path, &link_pointer).unwrap();
            assert!(super::prepare_production_gpu_runtime_launch_at(
                &launch,
                link_pointer,
                profile,
                &asset_root,
                &newer_source,
            )
            .is_err());
        }
        #[cfg(windows)]
        match std::os::windows::fs::symlink_file(&runtime_path, &link_pointer) {
            Ok(()) => assert!(super::prepare_production_gpu_runtime_launch_at(
                &launch,
                link_pointer,
                profile,
                &asset_root,
                &newer_source,
            )
            .is_err()),
            Err(err) => assert_eq!(err.raw_os_error(), Some(1314)),
        }
    }

    #[test]
    fn load_existing_legacy_migration_verifies_authority_journal_and_preserves_compatibility() {
        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let asset_root = scratch.path().join("assets_root");
        let mut source = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        source.world.tick = alife_core::Tick::new(10);
        copy_scene_assets(&fixture_root, &asset_root, &source);
        let mut legacy_current = source.clone();
        legacy_current.world.tick = alife_core::Tick::new(15);

        let mut launch =
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
        launch.world_source = crate::ProductionWorldSource::LoadExisting;
        launch.dry_run = false;
        let profile = crate::ProductionFrontendProfileId::MinSpecComfort1080p;

        // Case A: damaged GPU authority save or journal on legacy_path must fail
        // without creating or laundering into runtime_save_path.
        let case_a = scratch.path().join("case_a");
        let legacy_a = case_a.join("MinSpecComfort1080p_runtime_save.json");
        let target_a = case_a.join("MinSpecComfort1080p_scoped_runtime_save.json");
        crate::GpuDurableSaveManifest::publish_snapshot(&legacy_a, &asset_root, &legacy_current).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&std::fs::read(&legacy_a).unwrap()).unwrap();
        let save_artifact = case_a.join(header["gpu_checkpoint_authority"]["save"]["file_name"].as_str().unwrap());
        let journal_artifact =
            case_a.join(header["gpu_checkpoint_authority"]["journal"]["file_name"].as_str().unwrap());

        let orig_save = std::fs::read(&save_artifact).unwrap();
        let mut bad_save = orig_save.clone();
        bad_save[0] ^= 1;
        std::fs::write(&save_artifact, &bad_save).unwrap();
        assert_eq!(alife_world::PortableSaveFile::from_json_file(&legacy_a).unwrap(), legacy_current);
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            target_a.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(!target_a.exists());
        std::fs::write(&save_artifact, &orig_save).unwrap();

        let orig_journal = std::fs::read(&journal_artifact).unwrap();
        let mut bad_journal = orig_journal.clone();
        bad_journal[0] ^= 1;
        std::fs::write(&journal_artifact, &bad_journal).unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            target_a.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(!target_a.exists());
        std::fs::write(&journal_artifact, &orig_journal).unwrap();

        // Case B: corrupt legacy sidecar journal fails; removing it allows normal migration.
        let case_b = scratch.path().join("case_b");
        std::fs::create_dir_all(&case_b).unwrap();
        let legacy_b = case_b.join("MinSpecComfort1080p_runtime_save.json");
        let target_b = case_b.join("MinSpecComfort1080p_scoped_runtime_save.json");
        let sidecar_b = case_b.join(".MinSpecComfort1080p_runtime_save.json.sleep-journal-v2.json");
        legacy_current.to_json_file(&legacy_b).unwrap();
        std::fs::write(&sidecar_b, b"{corrupt").unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            target_b.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(!target_b.exists());

        std::fs::remove_file(&sidecar_b).unwrap();
        let (_, scene, migrated) =
            super::prepare_production_gpu_runtime_launch_at(&launch, target_b.clone(), profile, &asset_root, &source)
                .unwrap();
        assert_eq!(scene.unwrap().generation.into_save(), legacy_current);
        assert_eq!(migrated.unwrap().1.save, legacy_current);
        assert!(target_b.is_file());

        // Case C: healthy foreign legacy save is ignored rather than treated as an error.
        let case_c = scratch.path().join("case_c");
        std::fs::create_dir_all(&case_c).unwrap();
        let legacy_c = case_c.join("MinSpecComfort1080p_runtime_save.json");
        let target_c = case_c.join("MinSpecComfort1080p_scoped_runtime_save.json");
        let mut foreign = legacy_current.clone();
        foreign.save_id = "foreign-world".into();
        foreign.to_json_file(&legacy_c).unwrap();
        let (_, _, published) =
            super::prepare_production_gpu_runtime_launch_at(&launch, target_c.clone(), profile, &asset_root, &source)
                .unwrap();
        assert_eq!(published.unwrap().1.save, source);

        // Case D: broken player_hold on legacy_path must fail without creating target.
        let case_d = scratch.path().join("case_d");
        std::fs::create_dir_all(&case_d).unwrap();
        let legacy_d = case_d.join("MinSpecComfort1080p_runtime_save.json");
        let target_d = case_d.join("MinSpecComfort1080p_scoped_runtime_save.json");
        let mut bad_hold = legacy_current;
        let mut world = bad_hold.restore_headless_world().unwrap();
        let held_entity = world.organism_entity_ids()[0].1;
        world.begin_player_hold(held_entity).unwrap();
        bad_hold.replace_headless_world_snapshot(&world).unwrap();
        bad_hold.world.player_hold.as_mut().unwrap().object_id = alife_core::WorldEntityId(999_999);
        bad_hold.to_json_file(&legacy_d).unwrap();
        assert!(super::prepare_production_gpu_runtime_launch_at(
            &launch,
            target_d.clone(),
            profile,
            &asset_root,
            &source,
        )
        .is_err());
        assert!(!target_d.exists());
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
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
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
        let profile = crate::ProductionFrontendProfileId::MinSpecComfort1080p;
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

    #[cfg(feature = "gpu-runtime")]
    #[test]
    fn load_existing_from_owned_store_refuses_preexisting_legacy_runtime_cache_without_aliasing() {
        let fixture_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../alife_world/tests/fixtures/production_voxel");
        let scratch = alife_storage::TemporaryDirectory::new().unwrap();
        let source_dir = scratch.path().join("source");
        let runtime_dir = scratch.path().join("runtime");
        std::fs::create_dir_all(&source_dir).unwrap();
        std::fs::create_dir_all(&runtime_dir).unwrap();

        let mut launch =
            crate::ProductionVoxelLaunchConfig::default_from_manifest(crate::default_environment_manifest_path())
                .unwrap();
        let static_manifest =
            alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path).unwrap();
        let source_save = source_dir.join("phase3-new-game-43.json");
        let source_owned =
            crate::initialize_owned_world_asset_root(&source_save, &fixture_root, &static_manifest).unwrap();
        let source = crate::tests::fixtures::current_scene_save(&fixture_root, 1);
        copy_scene_assets(&fixture_root, &source_owned, &source);
        crate::GpuDurableSaveManifest::publish_snapshot(&source_save, &source_owned, &source).unwrap();

        // Simulate a pre-existing legacy MinSpec runtime cache in `runtime_dir` with NO
        // `.assets` store of its own (e.g., created by an older build).
        let profile = crate::ProductionFrontendProfileId::MinSpecComfort1080p;
        let runtime_save = runtime_dir.join("MinSpecComfort1080p_scoped_runtime_save.json");
        crate::GpuDurableSaveManifest::publish_snapshot(&runtime_save, fixture_root, &source).unwrap();
        let runtime_owned = crate::owned_world_asset_root(&runtime_save).unwrap();
        assert!(!runtime_owned.exists());

        launch.world_source = crate::ProductionWorldSource::LoadExisting;
        launch.app_launch.save_path = source_save;
        launch.dry_run = false;

        let err =
            super::prepare_production_gpu_runtime_launch_at(&launch, runtime_save, profile, &source_owned, &source)
                .expect_err("R4: pre-existing unowned runtime cache must never alias source owned store");
        assert!(err.to_string().contains("lacks its own owned asset store"), "{err}");
        assert!(!runtime_owned.exists(), "refused legacy cache must not create a partial owned store");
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

    #[test]
    fn reused_world_objects_map_matches_fresh_snapshot_across_add_update_and_remove() {
        let resident = OrganismId::new(1).unwrap();
        let mut world = HeadlessScenarioBuilder::new(29)
            .agent("agent", resident, Vec3f::ZERO)
            .food("berry", Vec3f::new(2.0, 0.0, 0.0), 0.5)
            .obstacle("rock", Vec3f::new(-3.0, 0.0, 1.0), 0.75)
            .build()
            .unwrap();
        let eid = world.entity_id("agent").unwrap();
        let berry_id = world.entity_id("berry").unwrap();
        let rock_id = world.entity_id("rock").unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            29,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let pheno = genome.express().unwrap();
        world
            .register_organism_record(WorldOrganismRecord::newborn(resident, eid, genome, pheno, Tick::ZERO).unwrap())
            .unwrap();
        world.advance_tick();

        let fresh = LiveBrainPresentationFrameResource::prepare_tick(
            vec![tick_summary(resident)],
            vec![cog(resident)],
            &world,
            true,
        )
        .unwrap()
        .unwrap();

        let mut reused_map = world.object_snapshot_map().clone();
        // Exercise all four sync paths: update, add, remove, and unchanged (agent).
        if let Some(berry) = reused_map.get_mut(&berry_id.raw()) {
            berry.position = Vec3f::new(9.0, 0.0, -4.0);
            berry.label = "stale-berry".into();
        }
        reused_map.remove(&rock_id.raw());
        let mut stale_obj = world.object_snapshot_map()[&berry_id.raw()].clone();
        stale_obj.id = alife_core::WorldEntityId(999_999);
        reused_map.insert(999_999, stale_obj);

        let reused = LiveBrainPresentationFrameResource::prepare_tick_reusing(
            vec![tick_summary(resident)],
            vec![cog(resident)],
            &world,
            true,
            Some(reused_map),
        )
        .unwrap()
        .unwrap();
        assert_eq!(reused, fresh);

        let from_empty = LiveBrainPresentationFrameResource::prepare_tick_reusing(
            vec![tick_summary(resident)],
            vec![cog(resident)],
            &world,
            true,
            Some(std::collections::BTreeMap::new()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(from_empty, fresh);
    }
}
