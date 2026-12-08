//! One ordinary GPU-authoritative tick can run between desktop updates.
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

pub(super) type TickOutcome = Result<crate::GpuLiveTickOutcome, GameAppShellError>;

pub(super) struct TickAttempt {
    pub(super) step: bool,
    pub(super) paced: bool,
    pub(super) unspent: u32,
}

struct TickJob {
    runtime: ProductionGpuBrainRuntimeResource,
    attempt: TickAttempt,
}

struct CompletedTick {
    job: TickJob,
    outcome: TickOutcome,
}

pub(super) struct LiveTickWorker {
    send: Sender<TickJob>,
    receive: Receiver<CompletedTick>,
    busy: bool,
    pub(super) queued: Option<TickAttempt>,
    pub(super) elapsed: f32,
    pub(super) published: bool,
    pub(super) dispatch_enabled: bool,
}

#[derive(Resource, Default)]
pub(crate) struct LastCommittedIslandClimate(pub Option<alife_world::IslandClimate>);

pub(super) fn install(app: &mut App) {
    let (send, jobs) = mpsc::channel::<TickJob>();
    let (done, receive) = mpsc::channel();
    let started = std::thread::Builder::new()
        .name("alife-authoritative-tick".into())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            while let Ok(mut job) = jobs.recv() {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job.runtime.runtime.tick_outcome()
                }))
                .unwrap_or_else(|_| {
                    Err(GameAppShellError::InvalidProductionFrontend {
                        message: "authoritative tick worker failed".to_string(),
                    })
                });
                if done.send(CompletedTick { job, outcome }).is_err() {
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
    .add_systems(Last, dispatch_pending_tick);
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
        || world
            .get_resource::<Messages<MouseWheel>>()
            .is_some_and(|events| !events.is_empty())
}

fn drive_desktop_update(world: &mut World) {
    let wait = input_waiting(world);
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
                    worker.published = true;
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
    if let Some(CompletedTick { job, outcome }) = completed {
        world.insert_non_send_resource(job.runtime);
        let elapsed = world.non_send_resource::<LiveTickWorker>().elapsed;
        world
            .run_system_cached_with(publish_outcome, (job.attempt, outcome, elapsed))
            .expect("desktop tick publication system");
    }
    // Runtime readers and writers run only while the owner holds the live world.
    // PreUpdate, PostUpdate and Bevy's render sub-app still run on every frame.
    world.non_send_resource_mut::<LiveTickWorker>().dispatch_enabled = true;
    world.run_schedule(Update);
    world.non_send_resource_mut::<LiveTickWorker>().dispatch_enabled = false;
}

fn dispatch_pending_tick(world: &mut World) {
    let Some(attempt) = world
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
    match worker.send.send(TickJob { runtime, attempt }) {
        Ok(()) => worker.busy = true,
        Err(error) => {
            world.insert_non_send_resource(error.0.runtime);
            fail_disconnected(world);
        }
    }
}

fn fail_disconnected(world: &mut World) {
    world
        .resource_mut::<ProductionGpuBrainTickScheduleResource>()
        .failed = true;
    mark_production_gpu_authority_unavailable(
        &mut world.resource_mut::<ProductionGpuBrainAuthorityResource>(),
        "authoritative tick worker disconnected",
    );
}

fn publish_outcome(
    bevy::prelude::In((attempt, outcome, elapsed)): bevy::prelude::In<(TickAttempt, TickOutcome, f32)>,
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
