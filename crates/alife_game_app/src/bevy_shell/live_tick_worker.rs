//! Owns GPU simulation ticks and persistence work between desktop updates.
use super::*;
use bevy::{
    app::{Last, MainScheduleOrder},
    ecs::{
        message::{MessageCursor, Messages},
        schedule::ScheduleLabel,
        world::World,
    },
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
    Command(ProductionGpuBrainRuntimeResource, Box<dyn FnOnce(ProductionGpuBrainRuntimeResource) + Send>),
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
                let t0 = Instant::now();
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match job.work {
                    PendingWork::Tick(_) => {
                        let rt = &mut job.runtime.runtime;
                        let out = rt.tick_outcome()?;
                        Ok(Some(PreparedTick::new(out, rt)))
                    }
                    PendingWork::Persistence => job.runtime.runtime.poll_persistence_for_shutdown().map(|()| None),
                }))
                .unwrap_or_else(|_| {
                    Err(GameAppShellError::InvalidProductionFrontend {
                        message: "authoritative tick worker failed".into(),
                    })
                });
                if done.send(CompletedJob { job, outcome, tick_elapsed: t0.elapsed() }).is_err() {
                    break;
                }
            }
        });
    if started.is_err() {
        return;
    }
    let mut schedules = app.world_mut().resource_mut::<MainScheduleOrder>();
    let Some(label) = schedules.labels.iter_mut().find(|l| **l == Update.intern()) else {
        return;
    };
    *label = DesktopUpdate.intern();
    app.insert_non_send(LiveTickWorker {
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

#[derive(Default)]
struct InputCursors {
    wheel: MessageCursor<MouseWheel>,
    focus: MessageCursor<WindowFocused>,
    close: MessageCursor<WindowCloseRequested>,
}

#[derive(Clone, Copy)]
struct FrameInput {
    wheel: bool,
    window: bool,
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
        FrameInput { wheel: fresh(world, &mut self.wheel), window: focus || close }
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
    key || mouse || (!camera_only && frame.wheel) || frame.window || pad
}

fn drive_desktop_update(world: &mut World, mut cursors: bevy::prelude::Local<InputCursors>) {
    let frame = cursors.sample(world);
    let busy = world.non_send::<LiveTickWorker>().busy;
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
            if wait && matches!(result, Err(TryRecvError::Empty)) {
                if !frame.window && !frame.wheel && crate::production_voxel_renderer::try_hud_input_between_ticks(world)
                {
                    return;
                }
                worker = world.non_send_mut::<LiveTickWorker>();
                let start = Instant::now();
                result = worker.receive.recv().map_err(|_| TryRecvError::Disconnected);
                input_wait = start.elapsed();
            }
            match result {
                Ok(done) => {
                    worker.busy = false;
                    worker.published = matches!(done.job.work, PendingWork::Tick(_));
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
    if let Some(CompletedJob { job, outcome, tick_elapsed }) = completed {
        if !input_wait.is_zero() {
            let mut p = world.resource_mut::<ProductionTickProfile>();
            p.input_wait_ns = p.input_wait_ns.saturating_add(input_wait.as_nanos() as u64);
        }
        world.insert_non_send(job.runtime);
        match job.work {
            PendingWork::Tick(attempt) => {
                let elapsed = world.non_send::<LiveTickWorker>().elapsed;
                world
                    .run_system_cached_with(
                        publish_outcome,
                        (attempt, outcome.map(|t| t.expect("ordinary tick outcome")), tick_elapsed, elapsed),
                    )
                    .expect("desktop tick publication system");
            }
            PendingWork::Persistence => {
                if let Err(e) = outcome {
                    fail_authority(world, e.to_string());
                }
            }
        }
    }
    world.non_send_mut::<LiveTickWorker>().dispatch_enabled = true;
    world.run_schedule(Update);
    world.non_send_mut::<LiveTickWorker>().dispatch_enabled = false;
}

fn dispatch_pending_work(world: &mut World) {
    let Some(work) = world.non_send_mut::<LiveTickWorker>().queued.take() else {
        return;
    };
    let runtime = world
        .remove_non_send::<ProductionGpuBrainRuntimeResource>()
        .expect("desktop update retains the authoritative runtime");
    world.resource_mut::<LastCommittedIslandClimate>().0 = runtime.runtime.world().island_climate();
    let mut worker = world.non_send_mut::<LiveTickWorker>();
    match worker.send.send(WorkerMessage::Job(WorkerJob { runtime, work })) {
        Ok(()) => worker.busy = true,
        Err(e) => {
            if let WorkerMessage::Job(job) = e.0 {
                world.insert_non_send(job.runtime);
            }
            fail_disconnected(world);
        }
    }
}

fn fail_disconnected(world: &mut World) {
    fail_authority(world, "authoritative tick worker disconnected".into());
}

fn fail_authority(world: &mut World, message: String) {
    world.resource_mut::<ProductionGpuBrainTickScheduleResource>().failed = true;
    mark_production_gpu_authority_unavailable(
        &mut world.resource_mut::<ProductionGpuBrainAuthorityResource>(),
        message,
    );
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
    let owner = world.remove_non_send::<ProductionGpuBrainRuntimeResource>().ok_or_else(unavailable)?;
    let (reply, result) = mpsc::sync_channel(1);
    let work = WorkerMessage::Command(
        owner,
        Box::new(move |mut owner| {
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| command(&mut owner.runtime)));
            let _ = reply.send((owner, out));
        }),
    );
    if let Err(e) = sender.send(work) {
        if let WorkerMessage::Command(owner, _) = e.0 {
            world.insert_non_send(owner);
        }
        fail_disconnected(world);
        return Err(unavailable());
    }
    let (owner, outcome) = result.recv().map_err(|_| {
        fail_disconnected(world);
        unavailable()
    })?;
    world.insert_non_send(owner);
    outcome.unwrap_or_else(|_| {
        fail_authority(world, "authoritative command panicked".into());
        Err(unavailable())
    })
}

#[allow(clippy::too_many_arguments, reason = "Bevy injects independent system parameters and query filters.")]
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
    mut performance: Option<ResMut<crate::production_voxel_renderer::Phase31PerformanceMetricsResource>>,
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
        assert!(frame.window && frame.wheel && input_waiting(&w, false, frame));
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
