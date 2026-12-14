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

// Bevy keeps messages available for two frames. Track dispatch independently
// of the actual input readers so a retained wheel or window event cannot make
// the render thread wait for a second tick. Winit can write before First.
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
        fn fresh<T: bevy::ecs::message::Message>(
            world: &World,
            reader: &mut MessageCursor<T>,
        ) -> bool {
            world.get_resource::<Messages<T>>().is_some_and(|events| {
                let pending = !reader.is_empty(events);
                reader.clear(events);
                pending
            })
        }
        let focus = fresh(world, &mut self.focus);
        let close = fresh(world, &mut self.close);
        FrameInput {
            wheel: fresh(world, &mut self.wheel),
            window: focus || close,
        }
    }
}

fn input_waiting(world: &World, camera_only: bool, frame: FrameInput) -> bool {
    let key_waiting = world
        .get_resource::<ButtonInput<KeyCode>>()
        .is_some_and(|input| {
            // Keyboard commands use press edges or held state. PreUpdate has
            // already cleared held state on release. Mouse drops, in contrast,
            // need their release edge delivered to the world.
            input.get_just_pressed().any(|&key| {
                !(camera_only && crate::production_voxel_renderer::is_camera_only_key(world, key))
            })
        });
    let mouse_waiting = world
        .get_resource::<ButtonInput<MouseButton>>()
        .is_some_and(|input| {
            input
                .get_just_pressed()
                .chain(input.get_just_released())
                .any(|&button| !(camera_only && button == MouseButton::Middle))
        });
    // Gamepad buttons are produced in PreUpdate. World actions use press
    // edges. Settings can also need a release to finish a hold.
    let pad_waiting = world
        .get_resource::<Messages<bevy::input::gamepad::GamepadButtonStateChangedEvent>>()
        .is_some_and(|events| {
            events.iter_current_update_messages().any(|event| {
                !camera_only
                    || (event.state == bevy::input::ButtonState::Pressed
                        && !crate::production_voxel_renderer::is_camera_only_button(
                            world,
                            event.button,
                        ))
            })
        });
    key_waiting || mouse_waiting || (!camera_only && frame.wheel) || frame.window || pad_waiting
}

fn drive_desktop_update(world: &mut World, mut cursors: bevy::prelude::Local<InputCursors>) {
    let frame = cursors.sample(world);
    // A live tick can outlast many display frames. Camera-only navigation
    // uses the last published frame for cycling, following and view resets.
    // Preserve normal Update ordering for clicks, care commands, menus,
    // overlays, and UI input.
    let worker_busy = world.non_send_resource::<LiveTickWorker>().busy;
    let camera_only = worker_busy
        && crate::production_voxel_renderer::camera_navigation_only_between_ticks(world);
    let wait = worker_busy && input_waiting(world, camera_only, frame);
    let dt = world.resource::<Time>().delta_secs();
    let mut input_wait = Duration::ZERO;
    let completed = {
        let mut worker = world.non_send_resource_mut::<LiveTickWorker>();
        worker.elapsed += dt;
        worker.published = false;
        if worker.busy {
            let mut result = worker.receive.try_recv();
            if wait && matches!(result, Err(TryRecvError::Empty)) {
                // Playback changes the next dispatch. Panel clicks can wait
                // for publication without blocking the render thread.
                drop(worker);
                if !frame.window
                    && !frame.wheel
                    && crate::production_voxel_renderer::try_hud_input_between_ticks(world)
                {
                    return;
                }
                worker = world.non_send_resource_mut::<LiveTickWorker>();
                let start = Instant::now();
                result = worker
                    .receive
                    .recv()
                    .map_err(|_| TryRecvError::Disconnected);
                input_wait = start.elapsed();
            }
            match result {
                Ok(completed) => {
                    worker.busy = false;
                    worker.published = matches!(completed.job.work, PendingWork::Tick(_));
                    Some(completed)
                }
                Err(TryRecvError::Empty) => {
                    drop(worker);
                    if camera_only {
                        crate::production_voxel_renderer::drive_camera_between_ticks(world);
                    }
                    return;
                }
                Err(TryRecvError::Disconnected) => {
                    drop(worker);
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
        if !input_wait.is_zero() {
            let mut profile = world.resource_mut::<ProductionTickProfile>();
            profile.input_wait_ns = profile
                .input_wait_ns
                .saturating_add(input_wait.as_nanos() as u64);
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::mouse::MouseScrollUnit;

    fn test_world() -> World {
        let mut world = World::new();
        world.init_resource::<ButtonInput<KeyCode>>();
        world.init_resource::<ButtonInput<MouseButton>>();
        world.init_resource::<Messages<MouseWheel>>();
        world.init_resource::<Messages<WindowFocused>>();
        world.init_resource::<Messages<WindowCloseRequested>>();
        world
    }

    fn waiting(world: &World, camera_only: bool) -> bool {
        super::input_waiting(world, camera_only, InputCursors::default().sample(world))
    }

    #[test]
    fn replayed_wheel_and_window_messages_do_not_wait_for_a_second_tick() {
        let mut world = test_world();
        let mut cursors = InputCursors::default();
        world.write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.,
            y: 2.,
            window: Entity::PLACEHOLDER,
        });
        world.write_message(WindowFocused {
            window: Entity::PLACEHOLDER,
            focused: true,
        });
        world.write_message(WindowCloseRequested {
            window: Entity::PLACEHOLDER,
        });
        // Simulate events delivered before Bevy's message-buffer rotation.
        world.resource_mut::<Messages<MouseWheel>>().update();
        let frame = cursors.sample(&world);
        assert!(frame.window && frame.wheel);
        assert!(input_waiting(&world, false, frame));
        // The actual UI reader must still see its wheel event.
        assert_eq!(world.resource::<Messages<MouseWheel>>().len(), 1);
        assert!(!input_waiting(&world, false, cursors.sample(&world)));
        world.write_message(WindowCloseRequested {
            window: Entity::PLACEHOLDER,
        });
        assert!(input_waiting(&world, true, cursors.sample(&world)));
    }

    #[test]
    fn controller_presses_reach_update_once_and_releases_only_wait_in_ui() {
        use bevy::input::{
            gamepad::{GamepadButton, GamepadButtonStateChangedEvent},
            ButtonState,
        };
        let mut world = test_world();
        world.init_resource::<Messages<GamepadButtonStateChangedEvent>>();
        for state in [ButtonState::Pressed, ButtonState::Released] {
            world.write_message(GamepadButtonStateChangedEvent::new(
                Entity::PLACEHOLDER,
                GamepadButton::South,
                state,
            ));
            assert_eq!(waiting(&world, true), state == ButtonState::Pressed);
            assert!(waiting(&world, false));
            world
                .resource_mut::<Messages<GamepadButtonStateChangedEvent>>()
                .update();
            assert!(!waiting(&world, true));
        }
    }

    #[test]
    fn only_confirmed_camera_buttons_bypass_a_busy_worker() {
        use crate::player_settings::GamepadAction;
        use crate::production_voxel_renderer::settings_runtime::GamepadWorldInput;
        use bevy::input::{
            gamepad::{GamepadButton, GamepadButtonStateChangedEvent},
            ButtonState,
        };
        for action in [
            GamepadAction::NextCreature,
            GamepadAction::PrevCreature,
            GamepadAction::ResetView,
            GamepadAction::FollowToggle,
            GamepadAction::UrgentCreature,
        ] {
            let mut world = test_world();
            world.init_resource::<Messages<GamepadButtonStateChangedEvent>>();
            let press = |button| {
                GamepadButtonStateChangedEvent::new(
                    Entity::PLACEHOLDER,
                    button,
                    ButtonState::Pressed,
                )
            };
            world.write_message(press(
                crate::production_voxel_renderer::settings_runtime::bindable_to_gamepad_button(
                    action.default_button(),
                ),
            ));
            assert!(waiting(&world, true), "never skip an unmapped edge");
            world.insert_resource(GamepadWorldInput {
                just_pressed: vec![action],
                ..default()
            });
            assert!(!waiting(&world, true));
            assert!(waiting(&world, false));
            world.write_message(press(GamepadButton::Start));
            assert!(waiting(&world, true), "the menu must own mixed input");
        }
    }

    #[test]
    fn camera_only_inputs_do_not_stall_live_tick_worker() {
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
            let mut world = test_world();
            world.resource_mut::<ButtonInput<KeyCode>>().press(key);
            assert!(
                !waiting(&world, true),
                "camera-only key {key:?} should not stall when camera_only is true"
            );
            assert!(
                waiting(&world, false),
                "key {key:?} must still wait when camera_only is false (menu/UI active)"
            );
        }

        let mut world = test_world();
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Middle);
        assert!(!waiting(&world, true));
        assert!(waiting(&world, false));

        let mut world = test_world();
        world
            .resource_mut::<Messages<MouseWheel>>()
            .write(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: 1.0,
                window: Entity::PLACEHOLDER,
            });
        assert!(!waiting(&world, true));
        assert!(waiting(&world, false));
    }

    #[test]
    fn key_up_does_not_wait_for_world_ownership_but_mouse_drop_does() {
        let mut world = test_world();
        let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
        keys.press(KeyCode::Escape);
        keys.clear();
        keys.release(KeyCode::Escape);
        assert!(!waiting(&world, false));
        let mut mouse = world.resource_mut::<ButtonInput<MouseButton>>();
        mouse.press(MouseButton::Left);
        mouse.clear();
        mouse.release(MouseButton::Left);
        assert!(waiting(&world, false));
    }

    #[test]
    fn world_care_modifier_and_window_inputs_still_wait_for_live_tick() {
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
            let mut world = test_world();
            world.resource_mut::<ButtonInput<KeyCode>>().press(key);
            assert!(
                waiting(&world, true),
                "non-camera key {key:?} must wait for worker ownership"
            );
        }

        // Follow alone can use published poses, but a simultaneous pet
        // must reach the authoritative world in the ordinary input batch.
        let mut world = test_world();
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        assert!(!waiting(&world, true));
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyC);
        assert!(waiting(&world, true));

        // A modifier chord cannot be assumed to be camera-only.
        let mut world = test_world();
        {
            let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::ControlLeft);
            keys.clear_just_pressed(KeyCode::ControlLeft);
            keys.press(KeyCode::KeyF);
        }
        assert!(waiting(&world, true));

        for button in [MouseButton::Left, MouseButton::Right] {
            let mut world = test_world();
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(button);
            assert!(
                waiting(&world, true),
                "mouse button {button:?} must wait for worker ownership"
            );
        }

        let mut world = test_world();
        world
            .resource_mut::<Messages<WindowFocused>>()
            .write(WindowFocused {
                window: Entity::PLACEHOLDER,
                focused: false,
            });
        assert!(waiting(&world, true));

        let mut world = test_world();
        world
            .resource_mut::<Messages<WindowCloseRequested>>()
            .write(WindowCloseRequested {
                window: Entity::PLACEHOLDER,
            });
        assert!(waiting(&world, true));
    }
}
