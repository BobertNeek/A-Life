//! Owns GPU simulation ticks and persistence work between desktop updates.
use super::*;
use bevy::{
    a11y::ActionRequest,
    app::{Last, MainScheduleOrder},
    ecs::{
        message::{MessageCursor, Messages},
        schedule::ScheduleLabel,
        world::World,
    },
    input::mouse::MouseWheel,
    window::{WindowCloseRequested, WindowFocused},
};
use std::sync::{
    mpsc::{self, Receiver, Sender, TryRecvError},
    Arc, Condvar, Mutex,
};

#[derive(ScheduleLabel, Debug, PartialEq, Eq, Hash, Clone)]
struct DesktopUpdate;

pub(super) type TickOutcome = Result<PreparedTick, GameAppShellError>;

#[derive(Clone, Copy)]
pub(super) struct TickAttempt {
    pub(super) step: bool,
    pub(super) paced: bool,
    pub(super) unspent: u32,
    pub(super) rate: u32,
    pub(super) run_immediately: bool,
    pub(super) collect_gpu_samples: bool,
}

struct WorkerJob {
    runtime: ProductionGpuBrainRuntimeResource,
    work: PendingWork,
    retire_frame: Option<LiveBrainPresentationFrame>,
    next_tick_deadline: Option<Instant>,
}

pub(super) enum PendingWork {
    Tick(TickAttempt),
    Persistence,
}

enum WorkerMessage {
    Job(Box<WorkerJob>),
    Command(Box<dyn FnOnce() + Send>),
    Shutdown,
    #[cfg(test)]
    Simulate(Box<dyn FnOnce(&Mailbox) + Send>),
}

type Mailbox = (Mutex<SharedMailbox>, Condvar);

struct WorkerTick {
    outcome: TickOutcome,
    gpu_sample: Option<alife_gpu_backend::GpuNeuralTimingSample>,
    retirements: Vec<WorldEntityId>,
    climate: Option<alife_world::IslandClimate>,
    metrics: crate::gpu_live_runtime::GpuLivePerformanceMetrics,
    telemetry: crate::GpuBrainAuthorityTelemetry,
}

struct MailboxTickMeta {
    preparation: Duration,
    gpu_sample: Option<alife_gpu_backend::GpuNeuralTimingSample>,
    retirements: Vec<WorldEntityId>,
}

enum MailboxTerminal {
    NoProgress { reason: crate::GpuLiveNoProgressReason, attempt: TickAttempt },
    PresentationError(String),
    RuntimeError(String),
}

#[derive(Default)]
struct SharedMailbox {
    attempts: u64,
    ticks: Vec<MailboxTickMeta>,
    latest_frame: Option<LiveBrainPresentationFrame>,
    latest_climate: Option<alife_world::IslandClimate>,
    latest_metrics: Option<crate::gpu_live_runtime::GpuLivePerformanceMetrics>,
    latest_telemetry: Option<crate::GpuBrainAuthorityTelemetry>,
    terminal: Option<MailboxTerminal>,
    retire_frames: Vec<LiveBrainPresentationFrame>,
    yield_requested: bool,
    sleeping_between_ticks: bool,
}

struct DrainedMailbox {
    attempts: u64,
    ticks: Vec<MailboxTickMeta>,
    latest_frame: Option<LiveBrainPresentationFrame>,
    latest_climate: Option<alife_world::IslandClimate>,
    latest_metrics: Option<crate::gpu_live_runtime::GpuLivePerformanceMetrics>,
    latest_telemetry: Option<crate::GpuBrainAuthorityTelemetry>,
    terminal: Option<MailboxTerminal>,
}

impl DrainedMailbox {
    fn is_empty(&self) -> bool {
        self.attempts == 0 && self.ticks.is_empty() && self.latest_frame.is_none() && self.terminal.is_none()
    }
}

struct CompletedJob {
    // Return the same allocation so neither channel copies the large GPU owner.
    job: Box<WorkerJob>,
    persistence_error: Option<GameAppShellError>,
    next_tick_deadline: Option<Instant>,
}

pub(super) struct LiveTickWorker {
    send: Sender<WorkerMessage>,
    receive: Receiver<CompletedJob>,
    mailbox: Arc<Mailbox>,
    thread: Option<std::thread::JoinHandle<()>>,
    busy: bool,
    pub(super) queued: Option<PendingWork>,
    retire_frame: Option<LiveBrainPresentationFrame>,
    pub(super) next_tick_deadline: Option<Instant>,
    since_last_update: Instant,
    pub(super) elapsed: f32,
    pub(super) published: bool,
    pub(super) dispatch_enabled: bool,
    pub(super) drain_after_disconnect: bool,
}

fn request_yield((lock, cv): &Mailbox) {
    // Drop must still wake a waiter if the other side unwound while holding the lock.
    lock.lock().unwrap_or_else(|e| e.into_inner()).yield_requested = true;
    cv.notify_all();
}

impl Drop for LiveTickWorker {
    fn drop(&mut self) {
        // A continuous job never polls the job channel. Wake both waits, then join
        // outside the mailbox lock. CompletedJob uses an unbounded reply channel.
        request_yield(&self.mailbox);
        let _ = self.send.send(WorkerMessage::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Resource, Default)]
pub(crate) struct LastCommittedIslandClimate(pub Option<alife_world::IslandClimate>);

const WORKER_UPDATE_SYNC_INTERVAL: Duration = Duration::from_millis(250);

fn drain_mailbox_locked(state: &mut SharedMailbox) -> DrainedMailbox {
    DrainedMailbox {
        attempts: std::mem::take(&mut state.attempts),
        ticks: std::mem::take(&mut state.ticks),
        latest_frame: state.latest_frame.take(),
        latest_climate: state.latest_climate.take(),
        latest_metrics: state.latest_metrics.take(),
        latest_telemetry: state.latest_telemetry.take(),
        terminal: state.terminal.take(),
    }
}

fn execute_tick(owner: &mut ProductionGpuBrainRuntimeResource, collect_gpu_samples: bool) -> WorkerTick {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let out = owner.runtime.tick_outcome()?;
        Ok(PreparedTick::new(out, owner))
    }))
    .unwrap_or_else(|_| {
        Err(GameAppShellError::InvalidProductionFrontend { message: "authoritative tick worker failed".into() })
    });
    let rt = &mut owner.runtime;
    WorkerTick {
        outcome,
        gpu_sample: if collect_gpu_samples { rt.take_completed_neural_timing_sample() } else { None },
        retirements: rt.take_presentation_retirements(),
        climate: rt.world().island_climate(),
        metrics: rt.performance_metrics(),
        telemetry: rt.authority_telemetry(),
    }
}

fn run_continuous_tick_job(
    next_tick_deadline: Option<Instant>,
    attempt: TickAttempt,
    mailbox: &Mailbox,
    mut tick: impl FnMut() -> WorkerTick,
) -> Option<Instant> {
    let tick_period = if attempt.paced {
        Duration::from_secs_f64(1.0 / (crate::CA13_FIXED_SIM_TICK_HZ as f64 * attempt.rate.max(1) as f64))
    } else {
        Duration::ZERO
    };
    let mut next_deadline = next_tick_deadline.unwrap_or_else(Instant::now);
    let mut first = true;
    loop {
        let (yield_now, retired) = {
            let (lock, cv) = mailbox;
            let mut state = lock.lock().expect("live tick mailbox lock");
            if tick_period > Duration::ZERO && (!first || !attempt.run_immediately) {
                while !state.yield_requested {
                    let wait = next_deadline.saturating_duration_since(Instant::now());
                    if wait.is_zero() {
                        break;
                    }
                    state.sleeping_between_ticks = true;
                    state = cv.wait_timeout(state, wait).expect("live tick mailbox condvar").0;
                }
                state.sleeping_between_ticks = false;
            }
            // Admission and yield are serialized here, even for an immediate first
            // tick. An admitted tick must finish its commit or rollback undisturbed.
            (state.yield_requested, std::mem::take(&mut state.retire_frames))
        };
        drop(retired);
        if yield_now {
            return Some(next_deadline);
        }

        let tick_started = Instant::now();
        if tick_period > Duration::ZERO {
            if first && attempt.run_immediately && next_tick_deadline.is_none() {
                next_deadline = tick_started + tick_period;
            } else {
                let floor = tick_started.checked_sub(tick_period).unwrap_or(tick_started);
                next_deadline = (next_deadline + tick_period).max(floor);
            }
        }
        first = false;

        let WorkerTick { outcome, gpu_sample, retirements, climate, metrics, telemetry } = tick();

        let (displaced_frame, should_stop) = {
            let (lock, _) = mailbox;
            let mut state = lock.lock().expect("live tick mailbox lock");
            state.attempts = state.attempts.saturating_add(1);
            state.latest_climate = climate;
            state.latest_metrics = Some(metrics);
            state.latest_telemetry = Some(telemetry);
            let mut displaced = None;
            let mut stop = attempt.step;
            match outcome {
                Ok(PreparedTick::Progressed { next, preparation }) => match next {
                    Ok(maybe_frame) => {
                        state.ticks.push(MailboxTickMeta { preparation, gpu_sample, retirements });
                        if let Some(frame) = maybe_frame {
                            displaced = state.latest_frame.replace(frame);
                        }
                    }
                    Err(e) => {
                        state.terminal = Some(MailboxTerminal::PresentationError(format!(
                            "live presentation frame publication failed: {e:?}"
                        )));
                        stop = true;
                    }
                },
                Ok(PreparedTick::NoProgress(reason)) => {
                    state.terminal = Some(MailboxTerminal::NoProgress { reason, attempt });
                    stop = true;
                }
                Err(e) => {
                    state.terminal = Some(MailboxTerminal::RuntimeError(e.to_string()));
                    stop = true;
                }
            }
            (displaced, stop || state.yield_requested)
        };
        drop(displaced_frame);
        if should_stop {
            return (!attempt.step).then_some(next_deadline);
        }
    }
}

pub(super) fn install(app: &mut App) {
    let Some(slot) = app
        .world()
        .get_resource::<MainScheduleOrder>()
        .and_then(|order| order.labels.iter().position(|label| *label == Update.intern()))
    else {
        return;
    };
    let (send, jobs) = mpsc::channel::<WorkerMessage>();
    let (done, receive) = mpsc::channel();
    let mailbox = Arc::new((Mutex::new(SharedMailbox::default()), Condvar::new()));
    let worker_mailbox = Arc::clone(&mailbox);
    let Ok(thread) = std::thread::Builder::new()
        .name("alife-authoritative-tick".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            while let Ok(message) = jobs.recv() {
                let mut job = match message {
                    WorkerMessage::Shutdown => break,
                    WorkerMessage::Job(job) => job,
                    WorkerMessage::Command(run) => {
                        run();
                        continue;
                    }
                    #[cfg(test)]
                    WorkerMessage::Simulate(run) => {
                        run(&worker_mailbox);
                        continue;
                    }
                };
                // Free displaced presentation snapshots off the main render thread.
                drop(job.retire_frame.take());
                let (persistence_error, next_tick_deadline) = match job.work {
                    PendingWork::Tick(attempt) => {
                        let deadline =
                            run_continuous_tick_job(job.next_tick_deadline, attempt, &worker_mailbox, || {
                                execute_tick(&mut job.runtime, attempt.collect_gpu_samples)
                            });
                        (None, deadline)
                    }
                    PendingWork::Persistence => {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            job.runtime.runtime.poll_persistence_for_shutdown()
                        }))
                        .unwrap_or_else(|_| {
                            Err(GameAppShellError::InvalidProductionFrontend {
                                message: "authoritative tick worker failed".into(),
                            })
                        });
                        (res.err(), None)
                    }
                };
                if done.send(CompletedJob { job, persistence_error, next_tick_deadline }).is_err() {
                    break;
                }
            }
        })
    else {
        return;
    };
    app.world_mut().resource_mut::<MainScheduleOrder>().labels[slot] = DesktopUpdate.intern();
    app.insert_non_send(LiveTickWorker {
        send,
        receive,
        mailbox,
        thread: Some(thread),
        busy: false,
        queued: None,
        retire_frame: None,
        next_tick_deadline: None,
        since_last_update: Instant::now(),
        elapsed: 0.,
        published: false,
        dispatch_enabled: false,
        drain_after_disconnect: false,
    })
    .init_resource::<LastCommittedIslandClimate>()
    .add_systems(DesktopUpdate, drive_desktop_update)
    .add_systems(
        Last,
        dispatch_pending_work.after(handoff_production_to_headless).after(close_after_production_smoke_timeout),
    );
}

#[derive(Default)]
struct InputCursors {
    wheel: MessageCursor<MouseWheel>,
    focus: MessageCursor<WindowFocused>,
    close: MessageCursor<WindowCloseRequested>,
    accessibility: MessageCursor<ActionRequest>,
}

#[derive(Clone, Copy)]
struct FrameInput {
    wheel: bool,
    full_update: bool,
}

impl InputCursors {
    fn sample(&mut self, world: &World) -> FrameInput {
        fn fresh<T: bevy::ecs::message::Message>(world: &World, reader: &mut MessageCursor<T>) -> bool {
            world.get_resource::<Messages<T>>().is_some_and(|events| {
                let pending = !reader.is_empty(events);
                reader.clear(events);
                pending
            })
        }
        let focus = fresh(world, &mut self.focus);
        let close = fresh(world, &mut self.close);
        // Sample every cursor, even when another event already requires Update.
        // Menu and HUD readers must still receive the original action exactly once.
        let accessibility = fresh(world, &mut self.accessibility);
        FrameInput { wheel: fresh(world, &mut self.wheel), full_update: focus || close || accessibility }
    }
}

fn input_waiting(world: &World, camera_only: bool, frame: FrameInput) -> bool {
    let key = world.get_resource::<ButtonInput<KeyCode>>().is_some_and(|i| {
        i.get_just_pressed().any(|&k| !(camera_only && crate::production_voxel_renderer::is_camera_only_key(world, k)))
    });
    let mouse = world.get_resource::<ButtonInput<MouseButton>>().is_some_and(|i| {
        i.get_just_pressed().chain(i.get_just_released()).any(|&b| !(camera_only && b == MouseButton::Middle))
    });
    let pad =
        world.get_resource::<Messages<bevy::input::gamepad::GamepadButtonStateChangedEvent>>().is_some_and(|events| {
            events.iter_current_update_messages().any(|e| {
                !camera_only
                    || (e.state == bevy::input::ButtonState::Pressed
                        && !crate::production_voxel_renderer::is_camera_only_button(world, e.button))
            })
        });
    key || mouse || (!camera_only && frame.wheel) || frame.full_update || pad
}

fn apply_mailbox_batch(
    world: &mut World,
    batch: DrainedMailbox,
    elapsed: f32,
) -> (bool, Option<LiveBrainPresentationFrame>) {
    if batch.is_empty() {
        return (false, None);
    }
    let pub_start = Instant::now();
    if let Some(climate) = batch.latest_climate {
        world.resource_mut::<LastCommittedIslandClimate>().0 = Some(climate);
    }
    if let Some(telemetry) = batch.latest_telemetry {
        world.resource_mut::<ProductionGpuBrainAuthorityResource>().telemetry = telemetry;
    }
    let tick_count = batch.ticks.len() as u32;
    let mut retirements = Vec::new();
    let mut prep_ns = 0_u64;
    if tick_count > 0 {
        let mut profile = world.resource_mut::<ProductionTickProfile>();
        profile.worker_ticks = profile.worker_ticks.saturating_add(u64::from(tick_count));
        for meta in batch.ticks {
            prep_ns = prep_ns.saturating_add(u64::try_from(meta.preparation.as_nanos()).unwrap_or(u64::MAX));
            if let Some(s) = meta.gpu_sample {
                use crate::production_voxel_renderer::gpu_timestamp_ns;
                profile.gpu_samples = profile.gpu_samples.saturating_add(1);
                profile.gpu_inference_ns = profile
                    .gpu_inference_ns
                    .saturating_add(gpu_timestamp_ns(s.inference_timestamp_ticks, s.timestamp_period_ns_q24));
                profile.gpu_plasticity_ns = profile
                    .gpu_plasticity_ns
                    .saturating_add(gpu_timestamp_ns(s.plasticity_timestamp_ticks, s.timestamp_period_ns_q24));
            }
            retirements.extend(meta.retirements);
        }
        profile.preparation_ns = profile.preparation_ns.saturating_add(prep_ns);
    }
    if let Some(metrics) = batch.latest_metrics {
        world.resource_mut::<ProductionTickProfile>().runtime = metrics;
    }
    for world_id in retirements {
        let entity = world.resource_mut::<BevyEntityMap>().remove_by_world_id(world_id);
        if let Some(entity) = entity {
            let _ = world.despawn(entity);
        }
    }
    let displaced = batch
        .latest_frame
        .and_then(|frame| world.resource_mut::<LiveBrainPresentationFrameResource>().publish_prepared(Some(frame)));
    if batch.attempts > 0 {
        let mut schedule = world.resource_mut::<ProductionGpuBrainTickScheduleResource>();
        schedule.scheduler_attempts = schedule.scheduler_attempts.saturating_add(batch.attempts);
    }
    if tick_count > 0 {
        let res =
            world.resource_mut::<ProductionGpuBrainTickScheduleResource>().scheduler.record_executed_ticks(tick_count);
        if let Err(e) = res {
            fail_authority(world, format!("production scheduler accounting failed: {e}"));
        } else {
            let mut schedule = world.resource_mut::<ProductionGpuBrainTickScheduleResource>();
            schedule.animation_speed =
                tick_count as f32 / (crate::CA13_FIXED_SIM_TICK_HZ as f32 * elapsed.max(f32::EPSILON));
        }
        let pub_ns = prep_ns.saturating_add(u64::try_from(pub_start.elapsed().as_nanos()).unwrap_or(u64::MAX));
        let mut profile = world.resource_mut::<ProductionTickProfile>();
        profile.publication_ns = profile.publication_ns.saturating_add(pub_ns);
    }
    if let Some(terminal) = batch.terminal {
        match terminal {
            MailboxTerminal::NoProgress { reason, attempt } => match reason {
                crate::GpuLiveNoProgressReason::CheckpointPublicationPending => {
                    let mut schedule = world.resource_mut::<ProductionGpuBrainTickScheduleResource>();
                    schedule.checkpoint_publication_waits = schedule.checkpoint_publication_waits.saturating_add(1);
                    if attempt.step {
                        schedule.step_pending = true;
                    } else if attempt.paced {
                        if let Err(e) = schedule.scheduler.preserve_unspent_planned_ticks(attempt.unspent) {
                            fail_authority(world, format!("production scheduler debt preservation failed: {e}"));
                        } else {
                            schedule.deferred_catch_up_ticks =
                                schedule.deferred_catch_up_ticks.saturating_add(u64::from(attempt.unspent));
                        }
                    }
                }
                crate::GpuLiveNoProgressReason::CheckpointFailed => {
                    world.resource_mut::<ProductionGpuBrainTickScheduleResource>().checkpoint_failed_waits += 1;
                    fail_authority(world, "exact checkpoint transaction entered the failed state".into());
                }
            },
            MailboxTerminal::PresentationError(msg) | MailboxTerminal::RuntimeError(msg) => {
                fail_authority(world, msg);
            }
        }
    }
    (tick_count > 0, displaced)
}

fn drive_desktop_update(world: &mut World, mut cursors: bevy::prelude::Local<InputCursors>) {
    let frame = cursors.sample(world);
    let busy = world.non_send::<LiveTickWorker>().busy;
    // Update has mandatory NonSend runtime parameters. Never enter it after
    // losing the owner, even if the runner pumps another frame before exit.
    if !busy && world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_none() {
        if !exiting(world) {
            fail_disconnected(world);
        }
        return;
    }
    let camera_only = busy && crate::production_voxel_renderer::camera_navigation_only_between_ticks(world);
    let wait = busy && input_waiting(world, camera_only, frame);
    let dt = world.resource::<Time>().delta_secs();
    let mut input_wait = Duration::ZERO;
    let completed = {
        let mut worker = world.non_send_mut::<LiveTickWorker>();
        worker.elapsed += dt;
        worker.published = false;
        if worker.busy {
            let mut result = worker.receive.try_recv();
            if matches!(result, Err(TryRecvError::Empty)) {
                let mailbox = Arc::clone(&worker.mailbox);
                let since_last_update = worker.since_last_update;
                if wait {
                    // The HUD can acknowledge Pause without running Update. Close
                    // admission before changing playback, even on that fast path.
                    request_yield(&mailbox);
                    if !frame.full_update
                        && !frame.wheel
                        && crate::production_voxel_renderer::try_hud_input_between_ticks(world)
                    {
                        return;
                    }
                    worker = world.non_send_mut::<LiveTickWorker>();
                    let start = Instant::now();
                    result = worker.receive.recv().map_err(|_| TryRecvError::Disconnected);
                    input_wait = start.elapsed();
                } else {
                    let (reclaim_now, drained) = {
                        let (lock, cv) = &*mailbox;
                        // A worker can unwind between try_recv and this lock.
                        let Ok(mut state) = lock.lock() else {
                            fail_disconnected(world);
                            return;
                        };
                        if state.sleeping_between_ticks || state.terminal.is_some() {
                            state.yield_requested = true;
                            cv.notify_all();
                            (true, None)
                        } else {
                            if !state.ticks.is_empty() && since_last_update.elapsed() >= WORKER_UPDATE_SYNC_INTERVAL {
                                state.yield_requested = true;
                                cv.notify_all();
                            }
                            let batch = drain_mailbox_locked(&mut state);
                            (false, (!batch.is_empty()).then_some(batch))
                        }
                    };
                    if reclaim_now {
                        worker = world.non_send_mut::<LiveTickWorker>();
                        result = worker.receive.recv().map_err(|_| TryRecvError::Disconnected);
                    } else {
                        if let Some(batch) = drained {
                            let elapsed = world.non_send::<LiveTickWorker>().elapsed;
                            let (progressed, displaced) = apply_mailbox_batch(world, batch, elapsed);
                            if let Some(retired) = displaced {
                                let (lock, _) = &*mailbox;
                                if let Ok(mut state) = lock.lock() {
                                    state.retire_frames.push(retired);
                                }
                            }
                            if progressed {
                                world.non_send_mut::<LiveTickWorker>().elapsed = 0.;
                                crate::production_voxel_renderer::project_live_world_to_fvr04_creature_roots(world);
                            }
                        }
                        if camera_only {
                            crate::production_voxel_renderer::drive_camera_between_ticks(world);
                        }
                        return;
                    }
                }
            }
            match result {
                Ok(done) => {
                    worker.busy = false;
                    worker.next_tick_deadline = done.next_tick_deadline;
                    worker.since_last_update = Instant::now();
                    Some(done)
                }
                Err(TryRecvError::Empty) => {
                    if camera_only {
                        crate::production_voxel_renderer::drive_camera_between_ticks(world);
                    }
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    fail_disconnected(world);
                    return;
                }
            }
        } else {
            None
        }
    };
    if let Some(CompletedJob { job, persistence_error, .. }) = completed {
        if !input_wait.is_zero() {
            let mut p = world.resource_mut::<ProductionTickProfile>();
            p.input_wait_ns = p.input_wait_ns.saturating_add(input_wait.as_nanos() as u64);
        }
        let WorkerJob { runtime, work, .. } = *job;
        world.insert_non_send(runtime);
        match work {
            PendingWork::Tick(_) => {
                let (drained, elapsed) = {
                    let worker = world.non_send::<LiveTickWorker>();
                    let (lock, _) = &*worker.mailbox;
                    let batch = lock.lock().ok().map(|mut state| drain_mailbox_locked(&mut state));
                    (batch, worker.elapsed)
                };
                let Some(drained) = drained else {
                    fail_disconnected(world);
                    return;
                };
                let (progressed, retired) = apply_mailbox_batch(world, drained, elapsed);
                let mut worker = world.non_send_mut::<LiveTickWorker>();
                if progressed {
                    worker.published = true;
                    worker.elapsed = 0.;
                }
                if retired.is_some() {
                    worker.retire_frame = retired;
                }
            }
            PendingWork::Persistence => {
                if let Some(e) = persistence_error {
                    fail_authority(world, e.to_string());
                }
            }
        }
    }
    world.non_send_mut::<LiveTickWorker>().dispatch_enabled = true;
    world.run_schedule(Update);
    world.non_send_mut::<LiveTickWorker>().dispatch_enabled = false;
    // Start the next authoritative tick immediately after Update so it overlaps
    // PostUpdate, transform propagation, and rendering (preserving HeadlessMaxSpeed
    // handoff which consumes the runtime in Last).
    let headless_handoff_pending = world
        .get_resource::<crate::production_voxel_renderer::Fvr05ProductionUxStateResource>()
        .is_some_and(|ux| ux.settings.playback_mode() == crate::ProductionRunMode::HeadlessMaxSpeed);
    if !headless_handoff_pending {
        dispatch_pending_work(world);
    }
}

fn exiting(world: &World) -> bool {
    world.get_resource::<Messages<AppExit>>().is_some_and(|events| !events.is_empty())
}

fn dispatch_pending_work(world: &mut World) {
    let worker = world.non_send::<LiveTickWorker>();
    if !worker.busy && worker.queued.is_none() {
        return;
    }
    // Playback, ownership or the loaded world can change between planning
    // and dispatch. A paused save still needs its persistence polls.
    let schedule = world.resource::<ProductionGpuBrainTickScheduleResource>();
    let ticks_allowed = schedule.playback == RuntimePlaybackState::Running
        && !schedule.step_pending
        && schedule.startup_render_frames_remaining == 0
        && schedule.run_mode != crate::ProductionRunMode::HeadlessMaxSpeed;
    let persistence = matches!(worker.queued, Some(PendingWork::Persistence));
    if exiting(world) || schedule.failed || (!ticks_allowed && !persistence) {
        if worker.busy {
            request_yield(&worker.mailbox);
        }
        let mut worker = world.non_send_mut::<LiveTickWorker>();
        worker.queued = None;
        worker.next_tick_deadline = None;
        return;
    }
    if worker.busy {
        return;
    }
    let (work, retire_frame, next_tick_deadline, mailbox) = {
        let mut worker = world.non_send_mut::<LiveTickWorker>();
        let Some(work) = worker.queued.take() else {
            return;
        };
        (work, worker.retire_frame.take(), worker.next_tick_deadline, Arc::clone(&worker.mailbox))
    };
    {
        let (lock, _) = &*mailbox;
        let Ok(mut state) = lock.lock() else {
            fail_disconnected(world);
            return;
        };
        state.yield_requested = false;
        state.sleeping_between_ticks = false;
    }
    let Some(runtime) = world.remove_non_send::<ProductionGpuBrainRuntimeResource>() else {
        fail_disconnected(world);
        return;
    };
    world.resource_mut::<LastCommittedIslandClimate>().0 = runtime.runtime.world().island_climate();
    let mut worker = world.non_send_mut::<LiveTickWorker>();
    let job = Box::new(WorkerJob { runtime, work, retire_frame, next_tick_deadline });
    match worker.send.send(WorkerMessage::Job(job)) {
        Ok(()) => worker.busy = true,
        Err(e) => {
            if let WorkerMessage::Job(job) = e.0 {
                let WorkerJob { runtime, .. } = *job;
                world.insert_non_send(runtime);
            }
            fail_disconnected(world);
        }
    }
}

fn fail_disconnected(world: &mut World) {
    let retained = world.get_non_send::<ProductionGpuBrainRuntimeResource>().is_some();
    let already_failed = world.resource::<ProductionGpuBrainTickScheduleResource>().failed;
    let mut worker = world.non_send_mut::<LiveTickWorker>();
    worker.busy = false;
    worker.queued = None;
    worker.next_tick_deadline = None;
    worker.dispatch_enabled = false;
    // A later rejected command must never re-enable polling after a fatal failure.
    worker.drain_after_disconnect = retained && (!already_failed || worker.drain_after_disconnect);
    if retained {
        // A rejected dispatch returns the untouched runtime. Stop ticking but
        // keep Update available for native close and the normal exact-save checks.
        fail_authority(world, "authoritative tick worker disconnected".into());
    } else {
        // No runtime can certify a new save. Leave durable state alone.
        let reason = "fatal: authoritative tick worker disconnected and the live runtime was lost";
        if !world.resource::<ProductionGpuBrainAuthorityResource>().telemetry.authoritative {
            eprintln!("Live simulation stopped: {reason}");
        }
        fail_authority(world, reason.into());
        world.write_message(AppExit::error());
    }
}

fn fail_authority(world: &mut World, message: String) {
    world.resource_mut::<ProductionGpuBrainTickScheduleResource>().failed = true;
    mark_production_gpu_authority_unavailable(
        &mut world.resource_mut::<ProductionGpuBrainAuthorityResource>(),
        message,
    );
}

// Commands run synchronously inside Update. Even if the worker dies with an
// unstarted command in its queue, later systems still need the runtime back.
struct CommandReply<R, T> {
    owner: Option<R>,
    outcome: Option<T>,
    reply: mpsc::SyncSender<(R, Option<T>)>,
}

impl<R, T> Drop for CommandReply<R, T> {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            let _ = self.reply.send((owner, self.outcome.take()));
        }
    }
}

fn submit_command<R: Send + 'static, T: Send + 'static>(
    sender: &Sender<WorkerMessage>,
    owner: R,
    command: impl FnOnce(&mut R) -> T + Send + 'static,
) -> Receiver<(R, Option<std::thread::Result<T>>)> {
    let (reply, result) = mpsc::sync_channel(1);
    let mut response = CommandReply { owner: Some(owner), outcome: None, reply };
    // A rejected send drops the closure here, so the reply must be buffered.
    let _ = sender.send(WorkerMessage::Command(Box::new(move || {
        if let Some(owner) = response.owner.as_mut() {
            response.outcome = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| command(owner))));
        }
        // Consume the whole guard here so the owner and outcome arrive together
        // before the worker takes another command.
        drop(response);
    })));
    result
}

pub(crate) fn run_command<T: Send + 'static>(
    world: &mut World,
    command: impl FnOnce(&mut crate::GpuLiveBrainRuntime) -> Result<T, GameAppShellError> + Send + 'static,
) -> Result<T, GameAppShellError> {
    let unavailable =
        || GameAppShellError::InvalidProductionFrontend { message: "Authoritative worker unavailable".into() };
    let Some(worker) = world.get_non_send::<LiveTickWorker>() else {
        let mut owner = world.get_non_send_mut::<ProductionGpuBrainRuntimeResource>().ok_or_else(unavailable)?;
        return command(&mut owner.runtime);
    };
    let sender = worker.send.clone();
    let Some(owner) = world.remove_non_send::<ProductionGpuBrainRuntimeResource>() else {
        // A live job legitimately holds the owner until its next boundary.
        if !world.non_send::<LiveTickWorker>().busy && !exiting(world) {
            fail_disconnected(world);
        }
        return Err(unavailable());
    };
    let result = submit_command(&sender, owner, move |owner| command(&mut owner.runtime));
    let (owner, outcome) = result.recv().map_err(|_| {
        fail_disconnected(world);
        unavailable()
    })?;
    world.insert_non_send(owner);
    let Some(outcome) = outcome else {
        fail_disconnected(world);
        return Err(unavailable());
    };
    outcome.unwrap_or_else(|_| {
        fail_authority(world, "authoritative command panicked".into());
        Err(unavailable())
    })
}

#[cfg(test)]
mod lifecycle_tests;

#[cfg(all(test, feature = "production-voxel-frontend"))]
mod retained_save_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::mouse::MouseScrollUnit;

    fn test_world() -> World {
        let mut w = World::new();
        w.init_resource::<ButtonInput<KeyCode>>();
        w.init_resource::<ButtonInput<MouseButton>>();
        w.init_resource::<Messages<MouseWheel>>();
        w.init_resource::<Messages<WindowFocused>>();
        w.init_resource::<Messages<WindowCloseRequested>>();
        w
    }

    fn waiting(world: &World, camera_only: bool) -> bool {
        super::input_waiting(world, camera_only, InputCursors::default().sample(world))
    }

    #[test]
    fn replayed_wheel_and_window_messages_do_not_wait_for_a_second_tick() {
        let mut w = test_world();
        let mut cursors = InputCursors::default();
        w.write_message(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.,
            y: 2.,
            window: Entity::PLACEHOLDER,
        });
        w.write_message(WindowFocused { window: Entity::PLACEHOLDER, focused: true });
        w.write_message(WindowCloseRequested { window: Entity::PLACEHOLDER });
        w.resource_mut::<Messages<MouseWheel>>().update();
        let frame = cursors.sample(&w);
        assert!(frame.full_update && frame.wheel && input_waiting(&w, false, frame));
        assert_eq!(w.resource::<Messages<MouseWheel>>().len(), 1);
        assert!(!input_waiting(&w, false, cursors.sample(&w)));
        w.write_message(WindowCloseRequested { window: Entity::PLACEHOLDER });
        assert!(input_waiting(&w, true, cursors.sample(&w)));
    }

    #[test]
    fn controller_presses_releases_and_camera_bypass_follow_ui_rules() {
        use crate::player_settings::GamepadAction;
        use crate::production_voxel_renderer::settings_runtime::{bindable_to_gamepad_button, GamepadWorldInput};
        use bevy::input::{
            gamepad::{GamepadButton, GamepadButtonStateChangedEvent},
            ButtonState,
        };
        let mut w = test_world();
        w.init_resource::<Messages<GamepadButtonStateChangedEvent>>();
        for state in [ButtonState::Pressed, ButtonState::Released] {
            w.write_message(GamepadButtonStateChangedEvent::new(Entity::PLACEHOLDER, GamepadButton::South, state));
            assert_eq!(waiting(&w, true), state == ButtonState::Pressed);
            assert!(waiting(&w, false));
            w.resource_mut::<Messages<GamepadButtonStateChangedEvent>>().update();
            assert!(!waiting(&w, true));
        }
        for action in [
            GamepadAction::NextCreature,
            GamepadAction::PrevCreature,
            GamepadAction::ResetView,
            GamepadAction::FollowToggle,
            GamepadAction::UrgentCreature,
        ] {
            let mut w = test_world();
            w.init_resource::<Messages<GamepadButtonStateChangedEvent>>();
            let ev = |b| GamepadButtonStateChangedEvent::new(Entity::PLACEHOLDER, b, ButtonState::Pressed);
            w.write_message(ev(bindable_to_gamepad_button(action.default_button())));
            assert!(waiting(&w, true));
            w.insert_resource(GamepadWorldInput { just_pressed: vec![action], ..default() });
            assert!(!waiting(&w, true) && waiting(&w, false));
            w.write_message(ev(GamepadButton::Start));
            assert!(waiting(&w, true));
        }
    }

    #[test]
    fn camera_vs_world_care_modifier_and_mouse_drop_wait_rules() {
        for key in [
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
            KeyCode::KeyO,
            KeyCode::KeyI,
            KeyCode::KeyR,
            KeyCode::Home,
            KeyCode::KeyF,
            KeyCode::PageDown,
            KeyCode::PageUp,
            KeyCode::Tab,
            KeyCode::KeyN,
        ] {
            let mut w = test_world();
            w.resource_mut::<ButtonInput<KeyCode>>().press(key);
            assert!(!waiting(&w, true) && waiting(&w, false));
        }
        for key in [
            KeyCode::KeyS,
            KeyCode::KeyE,
            KeyCode::KeyC,
            KeyCode::Escape,
            KeyCode::Space,
            KeyCode::Enter,
            KeyCode::KeyM,
            KeyCode::F5,
        ] {
            let mut w = test_world();
            w.resource_mut::<ButtonInput<KeyCode>>().press(key);
            assert!(waiting(&w, true));
        }
        // Key up does not wait, mouse drop does; middle-click & wheel are camera-only; left/right & chords wait.
        let mut w = test_world();
        {
            let mut k = w.resource_mut::<ButtonInput<KeyCode>>();
            k.press(KeyCode::Escape);
            k.clear();
            k.release(KeyCode::Escape);
        }
        assert!(!waiting(&w, false));
        {
            let mut m = w.resource_mut::<ButtonInput<MouseButton>>();
            m.press(MouseButton::Left);
            m.clear();
            m.release(MouseButton::Left);
        }
        assert!(waiting(&w, false));
        let mut w = test_world();
        w.resource_mut::<ButtonInput<MouseButton>>().press(MouseButton::Middle);
        assert!(!waiting(&w, true) && waiting(&w, false));
        let mut w = test_world();
        w.resource_mut::<Messages<MouseWheel>>().write(MouseWheel {
            phase: bevy::input::touch::TouchPhase::Moved,
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: Entity::PLACEHOLDER,
        });
        assert!(!waiting(&w, true) && waiting(&w, false));
        let mut w = test_world();
        {
            let mut k = w.resource_mut::<ButtonInput<KeyCode>>();
            k.press(KeyCode::ControlLeft);
            k.clear_just_pressed(KeyCode::ControlLeft);
            k.press(KeyCode::KeyF);
        }
        assert!(waiting(&w, true));
    }
}
