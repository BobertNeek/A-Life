//! Owns GPU simulation ticks and persistence work between desktop updates.
use super::*;
use bevy::{
    app::{Last, MainScheduleOrder},
    ecs::{message::Messages, schedule::ScheduleLabel, world::World},
    input::mouse::MouseWheel,
    window::{WindowCloseRequested, WindowFocused},
};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};

#[derive(ScheduleLabel, Debug, PartialEq, Eq, Hash, Clone)]
struct DesktopUpdate;

pub(super) type TickOutcome = Result<PreparedTick, GameAppShellError>;

pub(super) struct TickAttempt {
    pub(super) step: bool,
    pub(super) paced: bool,
    pub(super) unspent: u32,
}

struct WorkerJob {
    runtime: ProductionGpuBrainRuntimeResource,
    work: PendingWork,
}

pub(super) enum PendingWork {
    Tick(TickAttempt),
    Persistence,
}

enum WorkerMessage {
    Job(WorkerJob),
    Command(
        ProductionGpuBrainRuntimeResource,
        Box<dyn FnOnce(ProductionGpuBrainRuntimeResource) + Send>,
    ),
}

struct CompletedJob {
    job: WorkerJob,
    outcome: Result<Option<PreparedTick>, GameAppShellError>,
    tick_elapsed: Duration,
}

pub(super) struct LiveTickWorker {
    send: Sender<WorkerMessage>,
    receive: Receiver<CompletedJob>,
    busy: bool,
    pub(super) queued: Option<PendingWork>,
    pub(super) elapsed: f32,
    pub(super) published: bool,
    pub(super) dispatch_enabled: bool,
}

#[derive(Resource, Default)]
pub(crate) struct LastCommittedIslandClimate(pub Option<alife_world::IslandClimate>);

pub(super) fn install(app: &mut App) {
    let (send, jobs) = mpsc::channel::<WorkerMessage>();
    let (done, receive) = mpsc::channel();
    let started = std::thread::Builder::new()
        .name("alife-authoritative-tick".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            while let Ok(message) = jobs.recv() {
                let mut job = match message {
                    WorkerMessage::Job(job) => job,
                    WorkerMessage::Command(owner, run) => {
                        run(owner);
                        continue;
                    }
                };
                let tick_started = Instant::now();
                let outcome =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.work {
                        PendingWork::Tick(_) => {
                            let runtime = &mut job.runtime.runtime;
                            let outcome = runtime.tick_outcome()?;
                            Ok(Some(PreparedTick::new(outcome, runtime)))
                        }
                        PendingWork::Persistence => job
                            .runtime
                            .runtime
                            .poll_persistence_for_shutdown()
                            .map(|()| None),
                    }))
                    .unwrap_or_else(|_| {
                        Err(GameAppShellError::InvalidProductionFrontend {
                            message: "authoritative tick worker failed".to_string(),
                        })
                    });
                let tick_elapsed = tick_started.elapsed();
                if done
                    .send(CompletedJob {
                        job,
                        outcome,
                        tick_elapsed,
                    })
                    .is_err()
                {
                    break;
                }
            }
        });
    if started.is_err() {
        return;
    }
    let mut schedules = app.world_mut().resource_mut::<MainScheduleOrder>();
    let Some(label) = schedules
        .labels
        .iter_mut()
        .find(|label| **label == Update.intern())
    else {
        return;
    };
    *label = DesktopUpdate.intern();
    app.insert_non_send_resource(LiveTickWorker {
        send,
        receive,
        busy: false,
        queued: None,
        elapsed: 0.,
        published: false,
        dispatch_enabled: false,
    })
    .init_resource::<LastCommittedIslandClimate>()
    .add_systems(DesktopUpdate, drive_desktop_update)
    .add_systems(Last, dispatch_pending_work);
}

fn input_waiting(world: &World) -> bool {
    fn has_edge<T: Copy + Eq + std::hash::Hash + Send + Sync + 'static>(
        input: Option<&ButtonInput<T>>,
    ) -> bool {
        input.is_some_and(|input| {
            input.get_just_pressed().next().is_some() || input.get_just_released().next().is_some()
        })
    }
    has_edge(world.get_resource::<ButtonInput<KeyCode>>())
        || has_edge(world.get_resource::<ButtonInput<MouseButton>>())
        || world
            .get_resource::<Messages<WindowFocused>>()
            .is_some_and(|events| !events.is_empty())
        || world
            .get_resource::<Messages<WindowCloseRequested>>()
            .is_some_and(|events| !events.is_empty())
}

fn drive_desktop_update(world: &mut World) {
    // A live tick can outlast many display frames. Only the camera projection
    // changes on a plain scroll, so don't wait for ownership of the world.
    // Preserve normal Update ordering for resets, clicks and UI input.
    let wait = input_waiting(world)
        || (world.non_send_resource::<LiveTickWorker>().busy
            && world
                .get_resource::<Messages<MouseWheel>>()
                .is_some_and(|events| !events.is_empty())
            && !crate::production_voxel_renderer::try_scroll_between_ticks(world));
    let dt = world.resource::<Time>().delta_secs();
    let completed = {
        let mut worker = world.non_send_resource_mut::<LiveTickWorker>();
        worker.elapsed += dt;
        worker.published = false;
        if worker.busy {
            let result = if wait {
                worker
                    .receive
                    .recv()
                    .map_err(|_| TryRecvError::Disconnected)
            } else {
                worker.receive.try_recv()
            };
            match result {
                Ok(completed) => {
                    worker.busy = false;
                    worker.published = matches!(completed.job.work, PendingWork::Tick(_));
                    Some(completed)
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    fail_disconnected(world);
                    return;
                }
            }
        } else {
            None
        }
    };
    if let Some(CompletedJob {
        job,
        outcome,
        tick_elapsed,
    }) = completed
    {
        world.insert_non_send_resource(job.runtime);
        match job.work {
            PendingWork::Tick(attempt) => {
                let elapsed = world.non_send_resource::<LiveTickWorker>().elapsed;
                world
                    .run_system_cached_with(
                        publish_outcome,
                        (
                            attempt,
                            outcome.map(|tick| tick.expect("ordinary tick outcome")),
                            tick_elapsed,
                            elapsed,
                        ),
                    )
                    .expect("desktop tick publication system");
            }
            PendingWork::Persistence => {
                if let Err(error) = outcome {
                    fail_authority(world, error.to_string());
                }
            }
        }
    }
    // Runtime readers and writers run only while the owner holds the live world.
    // PreUpdate, PostUpdate and Bevy's render sub-app still run on every frame.
    world
        .non_send_resource_mut::<LiveTickWorker>()
        .dispatch_enabled = true;
    world.run_schedule(Update);
    world
        .non_send_resource_mut::<LiveTickWorker>()
        .dispatch_enabled = false;
}

fn dispatch_pending_work(world: &mut World) {
    let Some(work) = world
        .non_send_resource_mut::<LiveTickWorker>()
        .queued
        .take()
    else {
        return;
    };
    // Keep the authoritative world available to PostUpdate capture and input
    // consumers until they have read the newly committed frame.
    let runtime = world
        .remove_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .expect("desktop update retains the authoritative runtime");
    world.resource_mut::<LastCommittedIslandClimate>().0 = runtime.runtime.world().island_climate();
    let mut worker = world.non_send_resource_mut::<LiveTickWorker>();
    match worker
        .send
        .send(WorkerMessage::Job(WorkerJob { runtime, work }))
    {
        Ok(()) => worker.busy = true,
        Err(error) => {
            if let WorkerMessage::Job(job) = error.0 {
                world.insert_non_send_resource(job.runtime);
            }
            fail_disconnected(world);
        }
    }
}

fn fail_disconnected(world: &mut World) {
    fail_authority(world, "authoritative tick worker disconnected".into());
}

fn fail_authority(world: &mut World, message: String) {
    world
        .resource_mut::<ProductionGpuBrainTickScheduleResource>()
        .failed = true;
    mark_production_gpu_authority_unavailable(
        &mut world.resource_mut::<ProductionGpuBrainAuthorityResource>(),
        message,
    );
}

/// Explicit modal commands run against the same sole runtime owner as ticks.
/// The scene commits their result only after the worker returns that owner.
pub(crate) fn run_command<T: Send + 'static>(
    world: &mut World,
    command: impl FnOnce(&mut crate::GpuLiveBrainRuntime) -> Result<T, GameAppShellError>
        + Send
        + 'static,
) -> Result<T, GameAppShellError> {
    let unavailable = || GameAppShellError::InvalidProductionFrontend {
        message: "Authoritative worker unavailable".into(),
    };
    let Some(worker) = world.get_non_send_resource::<LiveTickWorker>() else {
        let mut owner = world
            .get_non_send_resource_mut::<ProductionGpuBrainRuntimeResource>()
            .ok_or_else(unavailable)?;
        return command(&mut owner.runtime);
    };
    let sender = worker.send.clone();
    let owner = world
        .remove_non_send_resource::<ProductionGpuBrainRuntimeResource>()
        .ok_or_else(unavailable)?;
    let (reply, result) = mpsc::sync_channel(1);
    let work = WorkerMessage::Command(
        owner,
        Box::new(move |mut owner| {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                command(&mut owner.runtime)
            }));
            let _ = reply.send((owner, outcome));
        }),
    );
    if let Err(error) = sender.send(work) {
        if let WorkerMessage::Command(owner, _) = error.0 {
            world.insert_non_send_resource(owner);
        }
        fail_disconnected(world);
        return Err(unavailable());
    }
    let (owner, outcome) = result.recv().map_err(|_| {
        fail_disconnected(world);
        unavailable()
    })?;
    world.insert_non_send_resource(owner);
    match outcome {
        Ok(outcome) => outcome,
        Err(_) => {
            fail_authority(world, "authoritative command panicked".into());
            Err(unavailable())
        }
    }
}

fn publish_outcome(
    bevy::prelude::In((attempt, outcome, tick_elapsed, elapsed)): bevy::prelude::In<(
        TickAttempt,
        TickOutcome,
        Duration,
        f32,
    )>,
    mut runtime: NonSendMut<ProductionGpuBrainRuntimeResource>,
    mut authority: ResMut<ProductionGpuBrainAuthorityResource>,
    mut schedule: ResMut<ProductionGpuBrainTickScheduleResource>,
    mut presentation: ResMut<LiveBrainPresentationFrameResource>,
    mut performance: Option<
        ResMut<crate::production_voxel_renderer::Phase31PerformanceMetricsResource>,
    >,
    mut commands: Commands,
    mut map: ResMut<BevyEntityMap>,
    mut profile: ResMut<ProductionTickProfile>,
) {
    schedule.animation_speed = 0.;
    if finish_gpu_tick(
        outcome,
        tick_elapsed,
        attempt,
        elapsed,
        &mut runtime.runtime,
        &mut authority,
        &mut schedule,
        &mut presentation,
        performance.as_deref_mut(),
        &mut commands,
        &mut map,
        &mut profile,
    ) {
        profile.worker_ticks = profile.worker_ticks.saturating_add(1);
    }
    profile.runtime = runtime.runtime.performance_metrics();
}
