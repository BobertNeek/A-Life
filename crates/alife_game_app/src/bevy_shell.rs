//! Production Bevy shell for the canonical Vulkan voxel frontend.

#[cfg(feature = "gpu-runtime")]
mod live_tick_worker;

#[cfg(feature = "gpu-runtime")]
pub(crate) use live_tick_worker::run_command as run_authoritative_command;

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
#[doc(hidden)]
pub fn enable_authoritative_worker_for_test(app: &mut bevy::prelude::App) {
    live_tick_worker::install(app);
}

#[cfg(all(feature = "gpu-runtime", feature = "gpu-tests"))]
#[doc(hidden)]
pub fn authoritative_persistence_diagnostics_for_test(app: &bevy::prelude::App) -> String {
    let world = app.world();
    let schedule = world.resource::<ProductionGpuBrainTickScheduleResource>();
    let diagnostics = world
        .get_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .map(|owner| owner.runtime.persistence_shutdown_diagnostics())
        .unwrap_or_else(|| "runtime in authoritative worker".into());
    format!(
        "paused={}, failed={}, {diagnostics}",
        schedule.is_paused(),
        schedule.failed
    )
}
#[cfg(feature = "gpu-runtime")]
pub(crate) use live_tick_worker::LastCommittedIslandClimate;

#[cfg(feature = "gpu-runtime")]
use std::path::PathBuf;
use std::{
    collections::{BTreeMap, BTreeSet},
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
#[cfg(feature = "gpu-runtime")]
use bevy::ecs::schedule::IntoScheduleConfigs;
#[cfg(feature = "gpu-runtime")]
use bevy::prelude::{DetectChanges, Entity, Message, NonSendMut, Query, ResMut, Time};
use bevy::{
    app::AppExit,
    asset::{AssetPlugin, Assets},
    prelude::{
        default, App, ButtonInput, ClearColor, Color, Commands, DefaultPlugins, KeyCode, Mesh,
        MessageWriter, MinimalPlugins, MouseButton, PluginGroup, Res, Resource, StandardMaterial,
        Update,
    },
    render::{
        settings::{RenderCreation, WgpuSettings},
        RenderPlugin,
    },
    window::{
        ExitCondition, MonitorSelection, PresentMode, VideoModeSelection, Window, WindowMode,
        WindowPlugin, WindowTheme,
    },
    winit::WinitSettings,
};

#[cfg(feature = "gpu-runtime")]
use crate::{AppShellLaunchConfig, RuntimePlaybackState};
use crate::{GameAppShellError, LiveBrainTickSummary, LiveCognitivePresentationSnapshot};
#[cfg(feature = "gpu-runtime")]
use crate::{ProductionVoxelLaunchConfig, ProductionVoxelLaunchSummary};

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
            let stable_id = object.id;
            if world_objects_by_id
                .insert(stable_id.raw(), object)
                .is_some()
            {
                return Err(LiveBrainPresentationFrameError::DuplicateWorldEntityId(
                    stable_id,
                ));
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
        let snapshot = world.presentation_snapshot();
        let mut frame = Self::try_new(tick_summaries, world.tick(), world.object_snapshots())?;
        frame.install_organism_snapshot(snapshot);
        Ok(frame)
    }

    pub fn object(&self, stable_id: WorldEntityId) -> Option<&WorldObject> {
        self.world_objects_by_id.get(&stable_id.raw())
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

    pub fn organism(&self, stable_id: WorldEntityId) -> Option<&WorldOrganismPresentationRow> {
        self.organisms_by_world_id.get(&stable_id.raw())
    }

    pub fn organism_snapshots(&self) -> Vec<WorldOrganismPresentationRow> {
        self.organisms_by_world_id.values().cloned().collect()
    }

    /// Borrow presentation rows without cloning their genomes and phenotypes.
    pub fn organisms(&self) -> impl ExactSizeIterator<Item = &WorldOrganismPresentationRow> {
        self.organisms_by_world_id.values()
    }

    pub fn organism_count(&self) -> usize {
        self.organisms_by_world_id.len()
    }

    pub fn cognitive_for_organism(
        &self,
        organism_id: OrganismId,
    ) -> Option<&LiveCognitivePresentationSnapshot> {
        self.cognitive_by_organism_id.get(&organism_id.raw())
    }

    fn install_organism_snapshot(&mut self, snapshot: WorldPresentationSnapshot) {
        let mut world_id_by_organism = BTreeMap::new();
        self.organisms_by_world_id = snapshot
            .organisms
            .into_iter()
            .map(|row| {
                world_id_by_organism.insert(row.organism_id.raw(), row.world_entity_id.raw());
                (row.world_entity_id.raw(), row)
            })
            .collect();
        for summary in &self.tick_summaries {
            let Some(world_id) = world_id_by_organism.get(&summary.organism_id.raw()) else {
                continue;
            };
            let Some(row) = self.organisms_by_world_id.get_mut(world_id) else {
                continue;
            };
            row.motor = Some(alife_world::PresentationMotorSnapshot {
                action_kind: summary.selected_action_kind,
                action_id: summary.selected_action_id,
                target_entity: summary.target_entity,
            });
            row.outcome = Some(alife_world::PresentationOutcomeSnapshot {
                patch_sealed: summary.patch_sealed,
                patch_sequence_id: summary.patch_sequence_id,
                patch_success: summary.patch_success,
                physical_contact: summary.physical_contact,
                action_failure: summary.action_failure,
            });
        }
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub struct LiveBrainPresentationFrameResource {
    pub previous: LiveBrainPresentationFrame,
    pub current: LiveBrainPresentationFrame,
}

impl LiveBrainPresentationFrameResource {
    pub fn from_authoritative_world(
        world: &HeadlessWorld,
    ) -> Result<Self, LiveBrainPresentationFrameError> {
        let baseline = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), world)?;
        Ok(Self {
            previous: baseline.clone(),
            current: baseline,
        })
    }

    pub fn from_current_frame(current: LiveBrainPresentationFrame) -> Self {
        Self {
            previous: current.clone(),
            current,
        }
    }

    pub fn reseed_from_loaded_world(
        &mut self,
        world: &HeadlessWorld,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let baseline = LiveBrainPresentationFrame::from_authoritative_world(Vec::new(), world)?;
        self.previous = baseline.clone();
        self.current = baseline;
        Ok(())
    }

    /// Refresh placed resources immediately, including while paused. Neural evidence stays intact.
    pub(crate) fn refresh_world_objects(&mut self, world: &HeadlessWorld) {
        self.current.world_objects_by_id = world
            .object_snapshots()
            .into_iter()
            .map(|object| (object.id.raw(), object))
            .collect();
    }

    pub fn try_publish_successful_tick(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        world: &HeadlessWorld,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        self.try_publish_successful_tick_inner(tick_summaries, Vec::new(), world, false)
    }

    pub fn try_publish_successful_tick_with_cognitive(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        self.try_publish_successful_tick_inner(tick_summaries, cognitive_snapshots, world, true)
    }

    fn try_publish_successful_tick_inner(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
        require_cognitive_snapshots: bool,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let next = Self::prepare_tick(
            tick_summaries,
            cognitive_snapshots,
            world,
            require_cognitive_snapshots,
        )?;
        self.publish_prepared(next);
        Ok(())
    }

    fn publish_prepared(&mut self, next: Option<LiveBrainPresentationFrame>) {
        if let Some(next) = next {
            self.previous = std::mem::replace(&mut self.current, next);
        }
    }

    // Build a self-contained frame while the tick worker still owns the
    // world. None retains both interpolation endpoints for a partial tick.
    fn prepare_tick(
        tick_summaries: Vec<LiveBrainTickSummary>,
        cognitive_snapshots: Vec<LiveCognitivePresentationSnapshot>,
        world: &HeadlessWorld,
        require_cognitive_snapshots: bool,
    ) -> Result<Option<LiveBrainPresentationFrame>, LiveBrainPresentationFrameError> {
        let authoritative_world_tick = world.tick();
        if (tick_summaries.is_empty()
            && world
                .organism_registry()
                .iter()
                .any(|record| record.lifecycle().is_alive()))
            || tick_summaries.iter().any(|summary| {
                summary.tick_after != authoritative_world_tick
                    || summary.world_tick_after != authoritative_world_tick
            })
        {
            // Empty habitats can publish ecology ticks and the final retirement.
            // Render-only frames with live creatures retain the last frame whose summaries were
            // produced by the same authoritative world tick. Never rotate a
            // moved snapshot with an empty or stale summary batch.
            return Ok(None);
        }
        let snapshot = world.presentation_snapshot();
        let expected_organism_ids = snapshot
            .organisms
            .iter()
            .filter(|organism| organism.lifecycle.is_alive())
            .map(|organism| organism.organism_id.raw())
            .collect::<BTreeSet<_>>();
        let mut returned_organism_ids = BTreeSet::new();
        for summary in &tick_summaries {
            if !expected_organism_ids.contains(&summary.organism_id.raw()) {
                return Err(
                    LiveBrainPresentationFrameError::UnexpectedTickSummaryOrganismId(
                        summary.organism_id,
                    ),
                );
            }
            if !returned_organism_ids.insert(summary.organism_id.raw()) {
                return Err(
                    LiveBrainPresentationFrameError::DuplicateTickSummaryOrganismId(
                        summary.organism_id,
                    ),
                );
            }
        }
        if tick_summaries.len() != expected_organism_ids.len()
            || returned_organism_ids != expected_organism_ids
        {
            // A partial production tick advances the world but does not prove
            // that absent organisms ticked. Keep the last complete causal
            // frame until the next all-resident batch arrives.
            return Ok(None);
        }
        let mut next = LiveBrainPresentationFrame::try_new(
            tick_summaries,
            authoritative_world_tick,
            world.object_snapshots(),
        )?;
        let mut cognitive_by_organism_id = BTreeMap::new();
        for cognitive in cognitive_snapshots {
            if !expected_organism_ids.contains(&cognitive.organism_id.raw()) {
                return Err(
                    LiveBrainPresentationFrameError::UnexpectedCognitiveOrganismId(
                        cognitive.organism_id,
                    ),
                );
            }
            let organism_id = cognitive.organism_id;
            if cognitive_by_organism_id
                .insert(organism_id.raw(), cognitive)
                .is_some()
            {
                return Err(
                    LiveBrainPresentationFrameError::DuplicateCognitiveOrganismId(organism_id),
                );
            }
        }
        if require_cognitive_snapshots {
            if let Some(missing) = snapshot.organisms.iter().find(|organism| {
                organism.lifecycle.is_alive()
                    && !cognitive_by_organism_id.contains_key(&organism.organism_id.raw())
            }) {
                return Err(LiveBrainPresentationFrameError::MissingCognitiveOrganismId(
                    missing.organism_id,
                ));
            }
        }
        next.install_organism_snapshot(snapshot);
        next.cognitive_by_organism_id = cognitive_by_organism_id;
        Ok(Some(next))
    }

    pub fn try_publish(
        &mut self,
        tick_summaries: Vec<LiveBrainTickSummary>,
        authoritative_world_tick: Tick,
        world_objects: Vec<WorldObject>,
    ) -> Result<(), LiveBrainPresentationFrameError> {
        let next = LiveBrainPresentationFrame::try_new(
            tick_summaries,
            authoritative_world_tick,
            world_objects,
        )?;
        self.previous = std::mem::replace(&mut self.current, next);
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Resource)]
pub(crate) struct ProductionGpuBrainAuthorityResource {
    pub telemetry: crate::GpuBrainAuthorityTelemetry,
}

#[cfg(feature = "gpu-runtime")]
pub(crate) struct ProductionGpuBrainRuntimeResource {
    pub(crate) runtime: crate::GpuLiveBrainRuntime,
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
    fn new(outcome: crate::GpuLiveTickOutcome, runtime: &crate::GpuLiveBrainRuntime) -> Self {
        match outcome {
            crate::GpuLiveTickOutcome::NoProgress(reason) => Self::NoProgress(reason),
            crate::GpuLiveTickOutcome::Progressed(summaries) => {
                let start = Instant::now();
                let cognitive = runtime.live_cognitive_presentation_snapshots(&summaries);
                let next = LiveBrainPresentationFrameResource::prepare_tick(
                    summaries,
                    cognitive,
                    runtime.world(),
                    true,
                );
                Self::Progressed {
                    next,
                    preparation: start.elapsed(),
                }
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
        Self {
            outcome: crate::gpu_live_runtime::CuratedFounderResetDispatchResult::Idle,
        }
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
    pub(crate) fn new(startup_render_frames: u8) -> Self {
        Self {
            startup_render_frames_remaining: startup_render_frames,
            playback: RuntimePlaybackState::Running,
            run_mode: crate::ProductionRunMode::OneX,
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

    fn new_with_playback(
        startup_render_frames: u8,
        playback: RuntimePlaybackState,
        run_mode: crate::ProductionRunMode,
    ) -> Self {
        let mut schedule = Self::new(startup_render_frames);
        schedule.playback = playback;
        schedule.run_mode = run_mode;
        schedule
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

    /// A modal pauses time and cancels an unconsumed debug step.
    pub(crate) fn pause_for_menu(&mut self) {
        self.pause();
        self.step_pending = false;
    }

    pub(crate) fn pause(&mut self) {
        self.playback = RuntimePlaybackState::Paused;
    }

    /// Mode switches discard wall-clock debt; acceleration never invents missed time.
    pub(crate) fn set_run_mode(&mut self, mode: crate::ProductionRunMode) {
        self.run_mode = mode;
        self.scheduler.accumulator_micros = 0;
    }

    pub(crate) fn reset_after_load(
        &mut self,
        playback: RuntimePlaybackState,
        mode: crate::ProductionRunMode,
    ) {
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
        let plan = self.scheduler.observe_render_frame(
            rate.map_or(0., |rate| delta_seconds * rate as f32),
            self.playback,
            1,
        )?;
        Ok(
            if rate.is_none() && self.playback == RuntimePlaybackState::Running {
                crate::CA13_MAX_CATCH_UP_TICKS_PER_FRAME
            } else {
                plan.ticks_to_run
            },
        )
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
fn production_tick_decision(
    playback: RuntimePlaybackState,
    step_pending: bool,
    scheduled_ticks: u32,
) -> (u32, bool) {
    if step_pending {
        (1, true)
    } else if playback == RuntimePlaybackState::Running {
        (scheduled_ticks, false)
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
fn prepare_production_gpu_runtime_launch(
    launch: &ProductionVoxelLaunchConfig,
    summary: &ProductionVoxelLaunchSummary,
) -> Result<(AppShellLaunchConfig, alife_world::RuntimeConfig), GameAppShellError> {
    let runtime_save_path = PathBuf::from(&summary.ui_settings.runtime_save_path);
    let source = PortableSaveFile::from_json_file(&summary.save_path)?;
    if let Some((existing, migrate_legacy)) =
        load_production_resume_checkpoint(launch, summary, &source)?
    {
        if migrate_legacy {
            crate::GpuDurableSaveManifest::publish_snapshot(
                &runtime_save_path,
                &summary.asset_root,
                &existing,
            )?;
        }
    } else {
        let production = crate::production_voxel_save_with_population(
            &source,
            &summary.asset_root,
            summary.profile_id,
            summary.effective_population,
        )?
        .with_gpu_runtime_state(summary.gpu_runtime_state.clone())?;
        crate::GpuDurableSaveManifest::publish_snapshot(
            &runtime_save_path,
            &summary.asset_root,
            &production,
        )?;
    }
    let mut runtime_launch = launch.app_launch.clone();
    runtime_launch.save_path = runtime_save_path;
    Ok((runtime_launch, source.config))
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
    if cached.save_id != source.save_id
        || cached.config.deterministic_seed != source.config.deterministic_seed
    {
        ResumeAge::Foreign
    } else if cached.world.tick.raw() < source.world.tick.raw() {
        ResumeAge::Older
    } else {
        ResumeAge::Current
    }
}

#[cfg(feature = "gpu-runtime")]
fn load_production_resume_checkpoint(
    launch: &ProductionVoxelLaunchConfig,
    summary: &ProductionVoxelLaunchSummary,
    source: &PortableSaveFile,
) -> Result<Option<(PortableSaveFile, bool)>, GameAppShellError> {
    let runtime_save_path = PathBuf::from(&summary.ui_settings.runtime_save_path);
    let legacy_save_path = runtime_save_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(format!("{}_runtime_save.json", summary.profile_id.label()));
    let resumed = if launch.dry_run {
        None
    } else if runtime_save_path.exists() {
        Some((PortableSaveFile::from_json_file(&runtime_save_path)?, false))
    } else if legacy_save_path.exists() {
        // Copy a matching legacy autosave to its world-specific location. An
        // unrelated world's old autosave is retained and never chosen here.
        let saved = PortableSaveFile::from_json_file(&legacy_save_path)?;
        (resume_age(source, &saved) == ResumeAge::Current).then_some((saved, true))
    } else {
        None
    };
    if let Some((existing, _)) = &resumed {
        let age = resume_age(source, existing);
        if age == ResumeAge::Foreign {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "runtime checkpoint belongs to a different saved world".to_string(),
            });
        }
        existing.validate_with_asset_root(&summary.asset_root)?;
        if age == ResumeAge::Older {
            // An older autosave must never resurrect a resident or undo a harvest
            // in the newer file the player actually opened.
            return Ok(None);
        }
        let existing_population = existing
            .world
            .objects
            .iter()
            .filter(|object| object.kind == alife_world::WorldObjectKind::Agent)
            .count();
        let capacity = summary.profile_id.budget().maximum_profile_population;
        if existing_population > usize::from(capacity) {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: format!(
                    "saved world population {existing_population} exceeds this graphics profile's capacity of {capacity}; select a larger profile"
                ),
            });
        }
    }
    Ok(resumed)
}

fn apply_presentation_retirements(
    commands: &mut Commands,
    map: &mut BevyEntityMap,
    retired_ids: &[WorldEntityId],
) {
    for world_id in retired_ids.iter().copied() {
        if let Some(entity) = map.remove_by_world_id(world_id) {
            commands.entity(entity).despawn();
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[allow(
    clippy::too_many_arguments,
    reason = "Bevy injects independent ECS system parameters."
)]
fn tick_production_gpu_brain(
    time: Res<Time>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut authority: ResMut<ProductionGpuBrainAuthorityResource>,
    mut schedule: ResMut<ProductionGpuBrainTickScheduleResource>,
    mut presentation: ResMut<LiveBrainPresentationFrameResource>,
    mut performance: Option<
        ResMut<crate::production_voxel_renderer::Phase31PerformanceMetricsResource>,
    >,
    mut commands: Commands,
    mut map: ResMut<BevyEntityMap>,
    mut worker: Option<NonSendMut<live_tick_worker::LiveTickWorker>>,
    mut profile: ResMut<ProductionTickProfile>,
) {
    if performance
        .as_deref()
        .is_some_and(|metrics| metrics.draining())
    {
        if let Err(error) = runtime.runtime.poll_persistence_for_shutdown() {
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(&mut authority, error.to_string());
        }
        return;
    }

    if schedule.failed {
        return;
    }

    // Pausing stops simulation time, not the asynchronous publication of a
    // checkpoint already requested by Save (or an in-flight sleep journal).
    if schedule.is_paused() && !runtime.runtime.persistence_terminal_for_shutdown() {
        if !schedule.step_pending {
            if let Some(worker) = worker.as_mut().filter(|worker| worker.dispatch_enabled) {
                worker.elapsed = 0.;
                schedule.animation_speed = 0.;
                worker.queued = Some(live_tick_worker::PendingWork::Persistence);
                return;
            }
        }
        if let Err(error) = runtime.runtime.poll_persistence_for_shutdown() {
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(&mut authority, error.to_string());
            return;
        }
    }

    let desktop = worker.as_mut().filter(|worker| worker.dispatch_enabled);
    let frame_delta = desktop
        .as_ref()
        .map_or(time.delta_secs(), |worker| worker.elapsed);
    if desktop.as_ref().is_none_or(|worker| !worker.published) {
        schedule.animation_speed = 0.0;
    }
    let desktop = desktop.map(|worker| {
        worker.elapsed = 0.;
        worker
    });
    let playback = schedule.playback;
    let rate = schedule.run_mode.wall_time_rate();
    let scheduled_ticks = match schedule.observe_frame(frame_delta) {
        Ok(plan) => plan,
        Err(error) => {
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(
                &mut authority,
                format!("production scheduler failed: {error}"),
            );
            return;
        }
    };
    if !schedule.take_dispatch_permit() {
        return;
    }
    let (planned_ticks, consume_step) =
        production_tick_decision(playback, schedule.step_pending, scheduled_ticks);
    if consume_step {
        schedule.step_pending = false;
    }
    let (ticks_to_run, paced_deferred_ticks) = if consume_step {
        (planned_ticks, 0)
    } else if rate.is_none() {
        // Max has no wall-time debt. Keep the worker busy without blocking
        // a desktop frame on a batch of synchronous ticks.
        (
            if desktop.is_some() {
                planned_ticks.min(1)
            } else {
                planned_ticks
            },
            0,
        )
    } else {
        let max_ticks_this_frame = if desktop.is_some() {
            1
        } else {
            rate.unwrap_or(1)
        };
        match schedule
            .scheduler
            .pace_planned_ticks(planned_ticks, max_ticks_this_frame)
        {
            Ok(paced) => paced,
            Err(error) => {
                schedule.failed = true;
                mark_production_gpu_authority_unavailable(
                    &mut authority,
                    format!("production scheduler pacing failed: {error}"),
                );
                return;
            }
        }
    };
    schedule.deferred_catch_up_ticks = schedule
        .deferred_catch_up_ticks
        .saturating_add(u64::from(paced_deferred_ticks));

    // The desktop worker owns one authoritative tick at a time. The scheduler
    // retains deferred paced ticks. Debug steps and offline runs stay synchronous.
    if ticks_to_run == 1 && !consume_step {
        if let Some(worker) = desktop {
            schedule.scheduler_attempts = schedule.scheduler_attempts.saturating_add(1);
            worker.queued = Some(live_tick_worker::PendingWork::Tick(
                live_tick_worker::TickAttempt {
                    step: false,
                    paced: rate.is_some(),
                    unspent: 1,
                },
            ));
            return;
        }
    }

    let frame_started = Instant::now();
    for attempt_index in 0..ticks_to_run {
        schedule.scheduler_attempts = schedule.scheduler_attempts.saturating_add(1);
        let tick_started = Instant::now();
        let outcome = runtime.runtime.tick_outcome();
        let tick_elapsed = tick_started.elapsed();
        profile.runtime = runtime.runtime.performance_metrics();
        if !finish_gpu_tick(
            outcome.map(|tick| PreparedTick::new(tick, &runtime.runtime)),
            tick_elapsed,
            live_tick_worker::TickAttempt {
                step: consume_step,
                paced: rate.is_some(),
                unspent: ticks_to_run.saturating_sub(attempt_index),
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
            return;
        }
        if rate.is_none() && frame_started.elapsed() >= Duration::from_millis(8) {
            break;
        }
    }
}

#[cfg(feature = "gpu-runtime")]
#[allow(
    clippy::too_many_arguments,
    reason = "Foreground and worker ticks share one publication boundary."
)]
fn finish_gpu_tick(
    result: live_tick_worker::TickOutcome,
    tick_elapsed: Duration,
    attempt: live_tick_worker::TickAttempt,
    frame_delta: f32,
    runtime: &mut crate::GpuLiveBrainRuntime,
    authority: &mut ProductionGpuBrainAuthorityResource,
    schedule: &mut ProductionGpuBrainTickScheduleResource,
    presentation: &mut LiveBrainPresentationFrameResource,
    mut performance: Option<
        &mut crate::production_voxel_renderer::Phase31PerformanceMetricsResource,
    >,
    commands: &mut Commands,
    map: &mut BevyEntityMap,
    profile: &mut ProductionTickProfile,
) -> bool {
    let (next, preparation) = match result {
        Ok(PreparedTick::Progressed { next, preparation }) => (next, preparation),
        Ok(PreparedTick::NoProgress(
            crate::GpuLiveNoProgressReason::CheckpointPublicationPending,
        )) => {
            schedule.checkpoint_publication_waits =
                schedule.checkpoint_publication_waits.saturating_add(1);
            if attempt.step {
                schedule.step_pending = true;
            } else if attempt.paced {
                let unspent = attempt.unspent;
                if let Err(error) = schedule.scheduler.preserve_unspent_planned_ticks(unspent) {
                    schedule.failed = true;
                    mark_production_gpu_authority_unavailable(
                        authority,
                        format!("production scheduler debt preservation failed: {error}"),
                    );
                    return false;
                }
                schedule.deferred_catch_up_ticks = schedule
                    .deferred_catch_up_ticks
                    .saturating_add(u64::from(unspent));
            }
            return false;
        }
        Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointFailed)) => {
            schedule.checkpoint_failed_waits = schedule.checkpoint_failed_waits.saturating_add(1);
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(
                authority,
                "exact checkpoint transaction entered the failed state".to_string(),
            );
            return false;
        }
        Err(error) => {
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(authority, error.to_string());
            return false;
        }
    };
    let phase31 = performance
        .as_deref()
        .is_some_and(|metrics| metrics.measuring());
    if let Some(metrics) = performance.as_deref_mut().filter(|_| phase31) {
        metrics.record_completed_tick(tick_elapsed, runtime);
    }
    if phase31 || crate::production_voxel_renderer::renderer_benchmark::enabled() {
        if let Some(sample) = runtime.take_completed_neural_timing_sample() {
            use crate::production_voxel_renderer::gpu_timestamp_ns;
            profile.gpu_samples = profile.gpu_samples.saturating_add(1);
            profile.gpu_inference_ns = profile.gpu_inference_ns.saturating_add(gpu_timestamp_ns(
                sample.inference_timestamp_ticks,
                sample.timestamp_period_ns_q24,
            ));
            profile.gpu_plasticity_ns = profile.gpu_plasticity_ns.saturating_add(gpu_timestamp_ns(
                sample.plasticity_timestamp_ticks,
                sample.timestamp_period_ns_q24,
            ));
            if let Some(metrics) = performance.filter(|_| phase31) {
                metrics.record_gpu_sample(sample);
            }
        }
    }
    let publication_started = Instant::now();
    if let Err(error) = schedule.scheduler.record_executed_ticks(1) {
        schedule.failed = true;
        mark_production_gpu_authority_unavailable(
            authority,
            format!("production scheduler accounting failed: {error}"),
        );
        return false;
    }
    schedule.animation_speed +=
        1.0 / (crate::CA13_FIXED_SIM_TICK_HZ as f32 * frame_delta.max(f32::EPSILON));
    let retired_ids = runtime.take_presentation_retirements();
    apply_presentation_retirements(commands, map, &retired_ids);
    match next {
        Ok(frame) => {
            presentation.publish_prepared(frame);
            authority.telemetry = runtime.authority_telemetry();
        }
        Err(error) => {
            schedule.failed = true;
            mark_production_gpu_authority_unavailable(
                authority,
                format!("live presentation frame publication failed: {error:?}"),
            );
            return false;
        }
    }
    // Keep the original end-to-end counter comparable across both paths.
    let publication = preparation.saturating_add(publication_started.elapsed());
    profile.preparation_ns = profile
        .preparation_ns
        .saturating_add(u64::try_from(preparation.as_nanos()).unwrap_or(u64::MAX));
    profile.publication_ns = profile
        .publication_ns
        .saturating_add(u64::try_from(publication.as_nanos()).unwrap_or(u64::MAX));
    true
}

pub fn build_production_voxel_frontend_app_shell(
    launch: &crate::ProductionVoxelLaunchConfig,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    let launch = &resolved;
    #[cfg(feature = "gpu-runtime")]
    {
        let (admitted, summary, runtime) = prepare_production_runtime(launch)?;
        build_production_voxel_frontend_app_shell_inner(&admitted, summary, runtime)
    }
    #[cfg(not(feature = "gpu-runtime"))]
    {
        let summary = crate::run_production_voxel_frontend_preflight(launch)?;
        build_production_voxel_frontend_app_shell_inner(launch, summary)
    }
}

#[cfg(feature = "gpu-runtime")]
fn prepare_production_runtime(
    launch: &ProductionVoxelLaunchConfig,
) -> Result<
    (
        ProductionVoxelLaunchConfig,
        ProductionVoxelLaunchSummary,
        crate::GpuLiveBrainRuntime,
    ),
    GameAppShellError,
> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    let launch = &resolved;
    if let crate::ProductionWorldSource::NewGame { seed } = launch.world_source {
        let population = launch.effective_population();
        crate::production_voxel_frontend::validate_production_population_budget(
            launch.profile_id,
            population,
        )?;
        let save_path = launch.canonical_new_game_save_path()?;
        let save_directory =
            save_path
                .parent()
                .ok_or_else(|| GameAppShellError::InvalidProductionFrontend {
                    message: "canonical New Game save path requires a parent directory".to_string(),
                })?;
        std::fs::create_dir_all(save_directory)?;
        let assets =
            alife_world::AssetManifest::from_json_file(&launch.app_launch.asset_manifest_path)?;
        assets.validate_with_root(&launch.app_launch.asset_root)?;
        let config = crate::new_game_lifecycle::gpu_new_game_config(seed);
        let create = if launch.record_performance
            && launch.run_mode != Some(crate::ProductionRunMode::HeadlessMaxSpeed)
            && population > alife_world::PHASE3_MAX_POPULATION
        {
            crate::new_game_lifecycle::create_rendered_performance_cohort_runtime
        } else {
            crate::create_canonical_new_game_runtime_with_founder
        };
        let created = create(
            crate::CanonicalNewGameLaunchRequest {
                world_seed: seed,
                population,
                disable_age_death: launch.organ_aging_disabled_for_new_game(),
                save_path,
                asset_root: launch.app_launch.asset_root.clone(),
                config,
                assets,
            },
            launch.new_game_founder.clone(),
        )?;
        let exact_save = created.exact_save.clone();
        let mut admitted_launch = launch.clone();
        admitted_launch.app_launch.save_path = created.save_path;
        let summary = crate::run_production_voxel_frontend_preflight(&admitted_launch)?;
        let persisted = PortableSaveFile::from_json_file(&summary.save_path)?;
        if persisted != exact_save {
            return Err(GameAppShellError::InvalidProductionFrontend {
                message: "production New Game preflight changed the exact canonical save"
                    .to_string(),
            });
        }
        return Ok((admitted_launch, summary, created.runtime));
    }

    let summary = crate::run_production_voxel_frontend_preflight(launch)?;
    let (runtime_launch, world_config) = prepare_production_gpu_runtime_launch(launch, &summary)?;
    let backend = alife_gpu_backend::GpuClosedLoopBackend::new_required(
        alife_gpu_backend::GpuRuntimeProfile::production_v1(),
    )
    .map_err(|error| GameAppShellError::NeuralBackendUnavailable {
        message: error.to_string(),
    })?;
    let mut runtime = crate::GpuLiveBrainRuntime::from_validated_launch_config(
        backend,
        &runtime_launch,
        &world_config,
    )?;
    runtime.attach_lineage_archive(
        alife_archive::LineageLibraryConfig::profile_default(
            crate::production_conversation_lineage_ui::default_lineage_root(),
        ),
        alife_core::ArchiveLearnedCapturePolicy::GeneticOnly,
    )?;
    Ok((launch.clone(), summary, runtime))
}

#[cfg(feature = "gpu-runtime")]
pub fn build_production_voxel_frontend_app_shell_with_runtime(
    launch: &crate::ProductionVoxelLaunchConfig,
    runtime: crate::GpuLiveBrainRuntime,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    let summary = crate::run_production_voxel_frontend_preflight(launch)?;
    build_production_voxel_frontend_app_shell_inner(launch, summary, runtime)
}

#[cfg(feature = "production-voxel-frontend")]
fn configure_frontend_audio(
    plugins: bevy::app::PluginGroupBuilder,
    silent: bool,
    capture_audio: Option<bool>,
) -> bevy::app::PluginGroupBuilder {
    if silent || capture_audio == Some(false) {
        plugins.disable::<bevy::audio::AudioPlugin>()
    } else {
        plugins
    }
}

#[cfg(all(test, feature = "production-voxel-frontend"))]
#[test]
fn automation_audio_is_disabled_before_the_device_opens() {
    use bevy::audio::AudioPlugin;

    for (silent, capture_audio, enabled) in [
        (true, None, false),
        (true, Some(true), false),
        (false, Some(false), false),
        (false, Some(true), true),
        (false, None, true),
    ] {
        assert_eq!(
            configure_frontend_audio(DefaultPlugins.build(), silent, capture_audio)
                .enabled::<AudioPlugin>(),
            enabled
        );
    }
}

// Keep the real swapchain and screenshot path without opening a desktop
// window. Only a timed measurement can opt in, so an ordinary game never
// becomes invisible because a review variable was left in the environment.
fn review_window(mut window: Window, timed: bool, measuring: bool, background: bool) -> Window {
    if timed && measuring && background {
        window.mode = WindowMode::Windowed;
        window.visible = false;
        window.focused = false;
    }
    window
}

#[cfg(test)]
#[test]
fn only_explicit_timed_measurements_may_hide_the_game_window() {
    for timed in [false, true] {
        for measuring in [false, true] {
            for background in [false, true] {
                let fullscreen = WindowMode::BorderlessFullscreen(MonitorSelection::Primary);
                let window = review_window(
                    Window {
                        mode: fullscreen,
                        visible: true,
                        focused: true,
                        ..default()
                    },
                    timed,
                    measuring,
                    background,
                );
                let hidden = timed && measuring && background;
                assert_eq!(window.visible, !hidden);
                assert_eq!(window.focused, !hidden);
                assert_eq!(
                    window.mode,
                    if hidden {
                        WindowMode::Windowed
                    } else {
                        fullscreen
                    }
                );
            }
        }
    }
}

fn build_production_voxel_frontend_app_shell_inner(
    launch: &crate::ProductionVoxelLaunchConfig,
    #[cfg_attr(not(feature = "gpu-runtime"), allow(unused_mut))]
    mut summary: crate::ProductionVoxelLaunchSummary,
    #[cfg(feature = "gpu-runtime")] mut runtime: crate::GpuLiveBrainRuntime,
) -> Result<(App, crate::ProductionVoxelLaunchSummary), GameAppShellError> {
    #[cfg(feature = "gpu-runtime")]
    let initial_runtime_settings = {
        // Hold the portrait lineup in place while the renderer warms up.
        // Ordinary performance runs always keep the simulation running.
        let portrait = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR").is_some()
            && std::env::var("ALIFE_GRAPHICS_CAPTURE_FAMILY").as_deref() == Ok("generations");
        let start_paused = launch.app_launch.start_paused || summary.ui_settings.paused || portrait;
        let mode = summary.ui_settings.playback_mode();
        summary.ui_settings.paused = start_paused;
        summary.ui_settings.run_mode = Some(mode);
        if start_paused && summary.state_trace.last() == Some(&crate::ProductionAppState::Running) {
            summary.state_trace.push(crate::ProductionAppState::Paused);
        }
        (
            if start_paused {
                RuntimePlaybackState::Paused
            } else {
                RuntimePlaybackState::Running
            },
            mode,
        )
    };
    let mut app = App::new();
    if launch.dry_run {
        app.add_plugins(MinimalPlugins);
        app.init_resource::<Assets<Mesh>>();
        app.init_resource::<Assets<StandardMaterial>>();
        #[cfg(feature = "vfx-hanabi")]
        app.init_resource::<Assets<bevy_hanabi::prelude::EffectAsset>>();
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.add_message::<bevy::input::keyboard::KeyboardInput>();
        app.add_message::<bevy::input::mouse::MouseWheel>();
        app.add_message::<bevy::window::WindowFocused>();
    } else {
        // The sanctuary glTF files decode their embedded textures on the asset
        // worker, where the Windows debug stack is too small for the loader.
        #[cfg(windows)]
        bevy::tasks::IoTaskPool::get_or_init(|| {
            bevy::tasks::TaskPoolBuilder::new()
                .num_threads(((bevy::tasks::available_parallelism() + 2) / 4).clamp(1, 4))
                .thread_name("IO Task Pool".into())
                .stack_size(16 * 1024 * 1024)
                .build()
        });
        let measuring_performance = launch.record_performance
            || crate::production_voxel_renderer::renderer_benchmark::enabled();
        let present_mode = if crate::production_voxel_renderer::renderer_benchmark::uncapped(
            launch.record_performance,
        ) || summary.ui_settings.playback_mode()
            == crate::ProductionRunMode::MaxSpeed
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
            crate::DisplayMode::BorderlessWindowed => {
                WindowMode::BorderlessFullscreen(MonitorSelection::Primary)
            }
            crate::DisplayMode::Windowed => WindowMode::Windowed,
        };
        let plugins = DefaultPlugins
            .set(AssetPlugin {
                file_path: production_voxel_asset_root(),
                ..default()
            })
            .set(production_voxel_render_plugin(launch.record_performance))
            .set(WindowPlugin {
                primary_window: Some(review_window(
                    Window {
                        title: summary.window_title.clone(),
                        name: Some("alife.production_voxel_frontend".to_string()),
                        resolution: summary.resolution.into(),
                        mode: window_mode,
                        present_mode,
                        window_theme: Some(WindowTheme::Dark),
                        ..default()
                    },
                    launch.smoke_seconds.is_some(),
                    measuring_performance,
                    std::env::var("ALIFE_BACKGROUND_RENDER").as_deref() == Ok("1"),
                )),
                exit_condition: ExitCondition::OnPrimaryClosed,
                ..default()
            });
        #[cfg(feature = "production-voxel-frontend")]
        let plugins = {
            // A dedicated audio review can opt in. Image capture is silent by default.
            let capture_audio = std::env::var_os("ALIFE_GRAPHICS_CAPTURE_DIR")
                .map(|_| std::env::var("ALIFE_CAPTURE_AUDIO").ok().as_deref() == Some("1"));
            configure_frontend_audio(plugins, cfg!(test) || measuring_performance, capture_audio)
        };
        app.add_plugins(plugins);
        app.add_plugins((
            bevy_anti_alias::fxaa::FxaaPlugin,
            bevy_anti_alias::smaa::SmaaPlugin,
            bevy_anti_alias::contrast_adaptive_sharpening::CasPlugin,
            bevy::diagnostic::FrameTimeDiagnosticsPlugin::default(),
            // Windows samples only this process, on demand in the detailed HUD.
            #[cfg(not(windows))]
            bevy::diagnostic::SystemInformationDiagnosticsPlugin,
        ));
        let shadow_map_size = match summary.player_settings.graphics.shadow_quality {
            crate::ShadowQuality::Off | crate::ShadowQuality::Low => 1024,
            crate::ShadowQuality::Medium => 1536,
            crate::ShadowQuality::High => 2048,
            crate::ShadowQuality::Ultra => 4096,
        };
        app.insert_resource(bevy::light::DirectionalLightShadowMap {
            size: shadow_map_size,
        });
        #[cfg(feature = "vfx-hanabi")]
        app.add_plugins(bevy_hanabi::prelude::HanabiPlugin);
    }
    crate::production_voxel_renderer::sanctuary_audio::install(&mut app, launch.dry_run);
    app.init_resource::<BevyEntityMap>()
        .insert_resource(WinitSettings::continuous())
        .insert_resource(ClearColor(Color::srgb(0.065, 0.105, 0.090)))
        .insert_resource(ProductionVoxelFrontendResource {
            summary: summary.clone(),
        });
    let initial_authority = crate::GpuBrainAuthorityTelemetry::pending(
        summary
            .gpu_runtime_state
            .class_bucket_allocations
            .first()
            .and_then(|allocation| allocation.brain_class.neuron_count())
            .map_or_else(|| "unknown".to_string(), |count| format!("N{count}")),
    );
    app.insert_resource(ProductionGpuBrainAuthorityResource {
        telemetry: initial_authority,
    });
    #[cfg(feature = "gpu-runtime")]
    app.add_message::<ProductionCuratedFounderResetCommand>()
        .insert_resource(ProductionCuratedFounderResetResultResource::default());
    #[cfg(feature = "gpu-runtime")]
    {
        runtime.set_performance_measurement_enabled(
            launch.record_performance
                || crate::production_voxel_renderer::renderer_benchmark::enabled(),
        );
        let telemetry = runtime.authority_telemetry();
        let initial_world = runtime.world_snapshot();
        let presentation = LiveBrainPresentationFrameResource::from_authoritative_world(
            &initial_world,
        )
        .map_err(|error| GameAppShellError::InvalidProductionFrontend {
            message: format!("failed to seed live presentation frames: {error:?}"),
        })?;
        app.insert_resource(ProductionGpuBrainAuthorityResource { telemetry })
            .insert_resource(presentation)
            .init_resource::<ProductionTickProfile>()
            .insert_resource(ProductionGpuBrainTickScheduleResource::new_with_playback(
                PRODUCTION_GPU_STARTUP_RENDER_FRAMES,
                initial_runtime_settings.0,
                initial_runtime_settings.1,
            ))
            .insert_non_send_resource(ProductionGpuBrainRuntimeResource { runtime })
            .add_systems(
                Update,
                tick_production_gpu_brain.in_set(
                    crate::production_voxel_renderer::ProductionVoxelPresentationSet::LiveGpuTick,
                ),
            );
    }
    crate::spawn_fvr03_production_voxel_scene(&mut app, &summary)?;
    #[cfg(feature = "gpu-runtime")]
    // The synchronous Phase31 diagnostic attributes wall time inside Update.
    // The renderer benchmark records worker completions independently.
    if !summary.dry_run && !launch.record_performance {
        live_tick_worker::install(&mut app);
    }
    #[cfg(feature = "gpu-runtime")]
    app.add_systems(
        Update,
        reconcile_production_presentation.in_set(
            crate::production_voxel_renderer::ProductionVoxelPresentationSet::ProceduralAnimation,
        ),
    );
    if let Some(seconds) = launch.smoke_seconds {
        app.insert_resource(ProductionVoxelSmokeTimer {
            started: Instant::now(),
            duration: Duration::from_secs(seconds as u64),
        })
        .add_systems(Update, close_after_production_smoke_timeout);
    }
    Ok((app, summary))
}

#[cfg(feature = "gpu-runtime")]
fn reconcile_production_presentation(
    frame: Res<LiveBrainPresentationFrameResource>,
    mut entity_map: ResMut<BevyEntityMap>,
    roots: Query<(
        Entity,
        &crate::production_voxel_renderer::ProductionCreatureAssemblyRoot,
    )>,
    mut selection: ResMut<crate::production_voxel_renderer::Fvr03ProductionVoxelSelectionResource>,
    mut follow: ResMut<crate::production_voxel_renderer::Fvr04ProductionCreatureFollowResource>,
    mut scene: ResMut<crate::production_voxel_renderer::Fvr04ProductionCreatureSceneResource>,
) {
    if !frame.is_changed() {
        return;
    }

    for (entity, root) in roots.iter() {
        let is_live = frame.current.organism(root.stable_id).is_some_and(|row| {
            row.organism_id == root.organism_id
                && row.lifecycle.is_alive()
                && row.object.kind == WorldObjectKind::Agent
        });
        if is_live {
            let _ = entity_map.bind(entity, root.stable_id);
        } else {
            entity_map.remove_by_world_id(root.stable_id);
        }
    }

    let is_live_creature_ref = |reference: &alife_world::StableVoxelObjectRef| {
        if reference.kind != alife_world::StableVoxelRefKind::Creature {
            return true;
        }
        reference.stable_id.is_some_and(|stable_id| {
            frame.current.organism(stable_id).is_some_and(|row| {
                row.lifecycle.is_alive() && entity_map.bevy_entity(stable_id).is_some()
            })
        })
    };
    let next_selected = selection
        .selected
        .filter(|reference| is_live_creature_ref(reference));
    if selection.selected != next_selected {
        selection.selected = next_selected;
    }
    let next_hovered = selection
        .hovered
        .filter(|reference| is_live_creature_ref(reference));
    if selection.hovered != next_hovered {
        selection.hovered = next_hovered;
    }

    if follow.enabled
        && !follow.target_stable_id.is_some_and(|stable_id| {
            frame.current.organism(stable_id).is_some_and(|row| {
                row.lifecycle.is_alive() && entity_map.bevy_entity(stable_id).is_some()
            })
        })
    {
        follow.enabled = false;
        follow.target_stable_id = None;
    }

    let prior_expression_count = scene.expression_buffer.len();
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
        let homeostasis = &row.biochemistry.homeostasis;
        let cognitive = frame.current.cognitive_for_organism(sample.organism_id);
        let memory_record_count = cognitive.and_then(|snapshot| {
            snapshot
                .fast_memory_count
                .zip(snapshot.lifetime_memory_count)
                .and_then(|(fast, lifetime)| fast.checked_add(lifetime))
        });
        sample.brain_class_id = cognitive.and_then(|snapshot| snapshot.brain_class_id);
        sample.brain_neuron_count = cognitive.and_then(|snapshot| snapshot.brain_neuron_count);
        sample.fast_memory_count = cognitive.and_then(|snapshot| snapshot.fast_memory_count);
        sample.lifetime_memory_count =
            cognitive.and_then(|snapshot| snapshot.lifetime_memory_count);
        sample.memory_record_count = memory_record_count;
        sample.concept_count = cognitive.and_then(|snapshot| snapshot.concept_count);
        sample.unresolved_gap_count = cognitive.and_then(|snapshot| snapshot.unresolved_gap_count);
        sample.lifetime_learning_enabled = cognitive.and_then(|snapshot| snapshot.learning_active);
        sample.sleep_phase_raw = cognitive.and_then(|snapshot| snapshot.sleep_phase_raw);
        sample.consolidation_state_raw =
            cognitive.and_then(|snapshot| snapshot.consolidation_state_raw);
        sample.last_consolidated_tick =
            cognitive.and_then(|snapshot| snapshot.last_consolidated_tick);
        sample.topology_update_count =
            cognitive.and_then(|snapshot| snapshot.topology_update_count);
        sample.hunger = homeostasis.drives.hunger;
        sample.body_energy = Some(row.biochemistry.body.energy);
        sample.praise_signal = homeostasis.hormones.extension[0];
        sample.last_attempt_blocked = row.outcome.as_ref().is_some_and(|outcome| {
            outcome.patch_sealed
                && outcome.patch_success == Some(false)
                && (outcome.physical_contact == Some(alife_core::PhysicalContactKind::Blocked)
                    || outcome.action_failure == Some(alife_core::ReferenceActionFailure::Blocked))
        });
        if let Some(response) = crate::production_voxel_renderer::v0_confirmed_creature_response(
            row,
            frame.previous.organism(sample.stable_id),
            row.motor
                .as_ref()
                .and_then(|motor| motor.target_entity)
                .and_then(|target| frame.current.object(target)),
        ) {
            if response != "Attempt blocked" {
                sample.last_response = Some(response);
            }
        }
        sample.fatigue = homeostasis.drives.fatigue;
        sample.fear = homeostasis.drives.fear;
        sample.cortisol = homeostasis.hormones.cortisol;
        sample.dopamine = homeostasis.hormones.dopamine;
        sample.reproductive_drive = homeostasis.drives.reproductive_drive;
        sample.sleep_pressure = homeostasis.hormones.sleep_pressure;
        sample.social = ((row.object.social_affinity + 1.0) * 0.5).clamp(0.0, 1.0);

        let selected_action_kind = row.motor.as_ref().and_then(|motor| motor.action_kind);
        if homeostasis.validate_contract().is_ok() {
            sample.expression = crate::creature_expression_state(row.sleep_phase, homeostasis);
            sample.animation =
                crate::creature_animation_state(row.sleep_phase, homeostasis, selected_action_kind);
        }
        sample.display_label = row.object.label.clone();
        true
    });
    if scene.expression_buffer.len() != prior_expression_count {
        let lookup_entries = scene
            .expression_buffer
            .iter()
            .enumerate()
            .map(|(index, sample)| (sample.stable_id.raw(), index))
            .collect::<Vec<_>>();
        scene.stable_lookup_by_raw_id.clear();
        for (raw_id, index) in lookup_entries {
            scene.stable_lookup_by_raw_id.insert(raw_id, index);
        }
    }
    let rendered_creature_count = scene.expression_buffer.len();
    if scene.rendered_creature_count != rendered_creature_count {
        scene.rendered_creature_count = rendered_creature_count;
    }
}

fn production_voxel_render_plugin(record_performance: bool) -> RenderPlugin {
    let mut wgpu_settings = WgpuSettings::default();
    if record_performance {
        wgpu_settings.instance_flags = wgpu::InstanceFlags::empty();
    }
    RenderPlugin {
        render_creation: RenderCreation::Automatic(wgpu_settings),
        synchronous_pipeline_compilation: false,
        debug_flags: default(),
    }
}

fn production_voxel_asset_root() -> String {
    crate::ca12_workspace_root()
        .join("crates/alife_game_app/assets")
        .to_string_lossy()
        .to_string()
}

#[cfg(feature = "gpu-runtime")]
struct ProductionHeadlessHandoff(
    std::rc::Rc<
        std::cell::RefCell<Option<(crate::GpuLiveBrainRuntime, ProductionVoxelLaunchSummary)>>,
    >,
);

#[cfg(feature = "gpu-runtime")]
fn handoff_production_to_headless(world: &mut bevy::prelude::World) {
    if world
        .get_resource::<ProductionGpuBrainTickScheduleResource>()
        .is_some_and(|schedule| schedule.is_paused())
    {
        return;
    }
    if world
        .get_resource::<crate::production_voxel_renderer::menu::MenuState>()
        .is_some_and(crate::production_voxel_renderer::menu::is_open)
    {
        return;
    }
    use crate::production_voxel_renderer::Fvr05ProductionUxStateResource;
    if world
        .resource::<Fvr05ProductionUxStateResource>()
        .settings
        .playback_mode()
        != crate::ProductionRunMode::HeadlessMaxSpeed
    {
        return;
    }
    let mut summary = world
        .resource::<ProductionVoxelFrontendResource>()
        .summary
        .clone();
    summary.ui_settings = world
        .resource::<Fvr05ProductionUxStateResource>()
        .settings
        .clone();
    let stop_path =
        std::path::Path::new(&summary.ui_settings.runtime_save_path).with_extension("stop");
    if stop_path.exists() {
        let mut ux = world.resource_mut::<Fvr05ProductionUxStateResource>();
        ux.last_error = Some(format!(
            "Remove the existing headless stop file before starting: {}",
            stop_path.display()
        ));
        ux.settings.run_mode = Some(crate::ProductionRunMode::OneX);
        world
            .resource_mut::<ProductionGpuBrainTickScheduleResource>()
            .set_run_mode(crate::ProductionRunMode::OneX);
        return;
    }
    if let Some(runtime) = world.remove_non_send_resource::<ProductionGpuBrainRuntimeResource>() {
        let handoff = world.non_send_resource::<ProductionHeadlessHandoff>();
        *handoff.0.borrow_mut() = Some((runtime.runtime, summary));
        world.write_message(AppExit::Success);
    }
}

pub fn run_production_voxel_frontend_window(
    launch: &crate::ProductionVoxelLaunchConfig,
) -> Result<crate::ProductionVoxelLaunchSummary, GameAppShellError> {
    let resolved = crate::production_voxel_frontend::resolve_saved_world_scale_profile(launch);
    let launch = &resolved;
    #[cfg(feature = "gpu-runtime")]
    let (mut app, mut summary) = {
        let (admitted, summary, runtime) = prepare_production_runtime(launch)?;
        if summary.ui_settings.playback_mode() == crate::ProductionRunMode::HeadlessMaxSpeed {
            crate::production_run_mode::run_headless_max_runtime(
                runtime,
                &summary,
                launch.smoke_seconds.map(|s| Duration::from_secs(s as u64)),
            )?;
            return Ok(summary);
        }
        build_production_voxel_frontend_app_shell_inner(&admitted, summary, runtime)?
    };
    #[cfg(not(feature = "gpu-runtime"))]
    let (mut app, mut summary) = build_production_voxel_frontend_app_shell(launch)?;
    #[cfg(feature = "gpu-runtime")]
    let handoff = std::rc::Rc::new(std::cell::RefCell::new(None));
    #[cfg(feature = "gpu-runtime")]
    app.insert_non_send_resource(ProductionHeadlessHandoff(handoff.clone()))
        .add_systems(bevy::prelude::Last, handoff_production_to_headless);
    require_successful_production_app_exit(app.run())?;
    #[cfg(feature = "gpu-runtime")]
    if let Some((runtime, headless_summary)) = handoff.borrow_mut().take() {
        crate::production_run_mode::run_headless_max_runtime(
            runtime,
            &headless_summary,
            launch.smoke_seconds.map(|s| Duration::from_secs(s as u64)),
        )?;
    }
    if summary.state_trace.last() != Some(&crate::ProductionAppState::Shutdown) {
        summary
            .state_trace
            .push(crate::ProductionAppState::Shutdown);
    }
    Ok(summary)
}

fn require_successful_production_app_exit(exit: AppExit) -> Result<(), GameAppShellError> {
    if let AppExit::Error(code) = exit {
        return Err(GameAppShellError::InvalidProductionFrontend {
            message: format!("production voxel window exited with error code {code}"),
        });
    }
    Ok(())
}

#[cfg(all(test, feature = "gpu-runtime"))]
mod production_schedule_regression_tests {
    use super::ProductionGpuBrainTickScheduleResource;
    use crate::RuntimePlaybackState;

    #[test]
    fn an_older_same_world_autosave_cannot_roll_back_a_selected_save() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../alife_world/tests/fixtures/production_voxel");
        let mut source = crate::tests::fixtures::current_scene_save(&root, 0);
        source.world.tick = alife_core::Tick::new(1807);
        let mut cached = source.clone();
        assert_eq!(
            super::resume_age(&source, &cached),
            super::ResumeAge::Current
        );
        cached.world.tick = alife_core::Tick::new(942);
        assert_eq!(super::resume_age(&source, &cached), super::ResumeAge::Older);
        cached.save_id.push_str("-different");
        assert_eq!(
            super::resume_age(&source, &cached),
            super::ResumeAge::Foreign
        );
    }

    #[test]
    fn sanctuary_speed_controls_pace_multiple_authoritative_ticks_per_interval() {
        for (mode, ticks) in [
            (crate::ProductionRunMode::TwoX, 2),
            (crate::ProductionRunMode::FourX, 4),
        ] {
            let mut schedule = ProductionGpuBrainTickScheduleResource::new(0);
            schedule.set_run_mode(mode);
            assert_eq!(schedule.observe_frame(0.05).unwrap(), ticks);
            schedule.pause();
            assert_eq!(schedule.observe_frame(0.05).unwrap(), 0);
        }
    }

    #[test]
    fn care_pacing_preserves_clock_pause_step_and_unpaced_modes() {
        let mut schedule = ProductionGpuBrainTickScheduleResource::new_with_playback(
            12,
            RuntimePlaybackState::Paused,
            crate::ProductionRunMode::MaxSpeed,
        );
        assert!(schedule.is_paused());
        assert_eq!(schedule.run_mode(), crate::ProductionRunMode::MaxSpeed);
        schedule.set_run_mode(crate::ProductionRunMode::OneX);
        assert!(schedule.is_paused());
        assert_eq!(schedule.run_mode(), crate::ProductionRunMode::OneX);
        assert_eq!(schedule.observe_frame(30.0).unwrap(), 0);
        schedule.toggle_playback();
        let mut normal_ticks = 0;
        for _ in 0..60 {
            normal_ticks += schedule.observe_frame(1.0 / 60.0).unwrap();
        }
        assert_eq!(normal_ticks, 20);
        schedule.set_run_mode(crate::ProductionRunMode::MaxSpeed);
        assert_eq!(schedule.scheduler.accumulator_micros, 0);
        assert_eq!(schedule.observe_frame(0.0).unwrap(), 4);
        assert_eq!(schedule.observe_frame(30.0).unwrap(), 4);
        schedule.queue_step();
        let scheduled = schedule.observe_frame(30.0).unwrap();
        assert_eq!(
            super::production_tick_decision(schedule.playback, schedule.step_pending, scheduled),
            (1, true)
        );
        schedule.set_run_mode(crate::ProductionRunMode::HeadlessMaxSpeed);
        assert!(schedule.is_paused());
        assert_eq!(schedule.observe_frame(0.0).unwrap(), 0);
        schedule.toggle_playback();
        assert_eq!(schedule.observe_frame(0.0).unwrap(), 4);
    }
}

#[cfg(test)]
mod live_presentation_regression_tests {
    use super::{LiveBrainPresentationFrameError, LiveBrainPresentationFrameResource};
    use crate::{
        LiveBrainTickSummary, LiveCognitivePresentationSnapshot, G03_LIVE_BRAIN_LOOP_SCHEMA,
        G03_LIVE_BRAIN_LOOP_SCHEMA_VERSION,
    };
    use alife_core::{
        BrainCapacityClass, BrainTickStatus, CreatureGenome, FoundationGeneticIdentity, OrganismId,
        Tick, Vec3f,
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

    fn cognitive_snapshot(organism_id: OrganismId) -> LiveCognitivePresentationSnapshot {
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

    fn resident_world() -> (alife_world::HeadlessWorld, OrganismId) {
        let resident = OrganismId::new(1).unwrap();
        let mut world = HeadlessScenarioBuilder::new(21)
            .agent("agent", resident, Vec3f::ZERO)
            .build()
            .unwrap();
        let resident_entity = world.entity_id("agent").unwrap();
        let genome = CreatureGenome::early_mammal_founder(
            21,
            FoundationGeneticIdentity::new(10, 1, 7, BrainCapacityClass::N512_ID).unwrap(),
        )
        .unwrap();
        let phenotype = genome.express().unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::newborn(
                    resident,
                    resident_entity,
                    genome,
                    phenotype,
                    Tick::ZERO,
                )
                .unwrap(),
            )
            .unwrap();
        (world, resident)
    }

    #[test]
    fn prepared_frame_rotates_only_on_publication_and_retains_its_tick() {
        let (mut world, resident) = resident_world();
        let mut frames =
            LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();
        world.advance_tick();
        let next = LiveBrainPresentationFrameResource::prepare_tick(
            vec![tick_summary(resident)],
            vec![cognitive_snapshot(resident)],
            &world,
            true,
        )
        .unwrap();
        assert_eq!(frames.current.authoritative_world_tick, Tick::ZERO);
        frames.publish_prepared(next);
        assert_eq!(frames.previous.authoritative_world_tick, Tick::ZERO);
        assert_eq!(frames.current.authoritative_world_tick, Tick::new(1));
        assert_eq!(
            frames.current.cognitive_for_organism(resident),
            Some(&cognitive_snapshot(resident))
        );

        let published = frames.clone();
        world.advance_tick();
        for summaries in [vec![], vec![tick_summary(resident)]] {
            let stale =
                LiveBrainPresentationFrameResource::prepare_tick(summaries, vec![], &world, true)
                    .unwrap();
            assert!(stale.is_none());
            frames.publish_prepared(stale);
            assert_eq!(frames, published);
        }
    }

    #[test]
    fn publication_rejects_incomplete_or_foreign_cognition() {
        let (mut world, resident) = resident_world();
        let resident_entity = world.entity_id("agent").unwrap();
        let foreign = OrganismId::new(2).unwrap();
        let mut frames =
            LiveBrainPresentationFrameResource::from_authoritative_world(&world).unwrap();
        world.advance_tick();

        assert_eq!(
            frames.try_publish_successful_tick_with_cognitive(
                vec![tick_summary(resident)],
                vec![cognitive_snapshot(foreign)],
                &world,
            ),
            Err(LiveBrainPresentationFrameError::UnexpectedCognitiveOrganismId(foreign,)),
        );
        assert_eq!(
            frames.try_publish_successful_tick_with_cognitive(
                vec![tick_summary(resident)],
                Vec::new(),
                &world,
            ),
            Err(LiveBrainPresentationFrameError::MissingCognitiveOrganismId(
                resident,
            )),
        );
        let summary = tick_summary(resident);
        assert_eq!(
            frames.try_publish_successful_tick(vec![summary.clone(), summary], &world),
            Err(LiveBrainPresentationFrameError::DuplicateTickSummaryOrganismId(resident,)),
        );

        // The final resident can die during this tick and be archived/retired
        // before publication. No live summaries remain, but the scene must clear.
        let mut dead = world.organism_registry().get(resident).unwrap().clone();
        dead.mark_dead(world.tick()).unwrap();
        world.replace_organism_registry_exact([dead]).unwrap();
        world
            .link_birth_manifest(resident, alife_core::Blake3Digest::from_bytes([1; 32]))
            .unwrap();
        world
            .link_life_manifest(resident, alife_core::Blake3Digest::from_bytes([2; 32]))
            .unwrap();
        world.retire_dead_organism(resident).unwrap();
        frames
            .try_publish_successful_tick_with_cognitive(Vec::new(), Vec::new(), &world)
            .unwrap();
        assert_eq!(frames.current.authoritative_world_tick, world.tick());
        assert_eq!(frames.current.organism_count(), 0);
        assert!(frames.current.object(resident_entity).is_none());
        world.advance_tick();
        frames
            .try_publish_successful_tick_with_cognitive(Vec::new(), Vec::new(), &world)
            .unwrap();
        assert_eq!(frames.current.authoritative_world_tick, world.tick());
    }
}

#[derive(Debug, Resource)]
struct ProductionVoxelSmokeTimer {
    started: Instant,
    duration: Duration,
}

fn close_after_production_smoke_timeout(
    timer: Res<ProductionVoxelSmokeTimer>,
    mut exit: MessageWriter<AppExit>,
) {
    if timer.started.elapsed() >= timer.duration {
        exit.write(AppExit::Success);
    }
}
