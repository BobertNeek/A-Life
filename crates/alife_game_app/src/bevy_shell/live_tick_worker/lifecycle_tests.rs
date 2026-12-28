//! Drive the installed worker and its real mailbox without a device or window.
use super::*;

const TIMEOUT: Duration = Duration::from_secs(15);

fn continuous(paced: bool) -> TickAttempt {
    TickAttempt { step: false, paced, unspent: 1, rate: 1, run_immediately: true, collect_gpu_samples: false }
}

fn success(tick: u64) -> WorkerTick {
    let frame = LiveBrainPresentationFrame::try_new(vec![], Tick(tick), vec![]).unwrap();
    WorkerTick {
        outcome: Ok(PreparedTick::Progressed { next: Ok(Some(frame)), preparation: Duration::ZERO }),
        gpu_sample: None,
        retirements: vec![],
        climate: None,
        metrics: default(),
        telemetry: crate::GpuBrainAuthorityTelemetry::pending("test"),
    }
}

fn simulate(app: &mut App, run: impl FnOnce(&Mailbox) + Send + 'static) -> Arc<Mailbox> {
    let mut worker = app.world_mut().non_send_mut::<LiveTickWorker>();
    worker.busy = true;
    worker.send.send(WorkerMessage::Simulate(Box::new(run))).unwrap();
    Arc::clone(&worker.mailbox)
}

pub(super) fn click_accessible(world: &mut World, target: Entity) {
    world.write_message(ActionRequest(accesskit::ActionRequest {
        action: accesskit::Action::Click,
        target_tree: accesskit::TreeId::ROOT,
        target_node: accesskit::NodeId(target.to_bits()),
        data: None,
    }));
}

#[test]
fn accessibility_requires_one_full_update_and_preserves_the_hud_reader() {
    use crate::production_voxel_renderer::{
        status_hud::{collect_input, Control, HudInput},
        ui_kit::UiPointer,
    };
    let mut world = World::new();
    world.init_resource::<Messages<ActionRequest>>();
    world.init_resource::<Messages<WindowFocused>>();
    world.init_resource::<ButtonInput<MouseButton>>();
    world.init_resource::<HudInput>();
    let target = world.spawn((Control::Pause, UiPointer::None, bevy::prelude::InheritedVisibility::VISIBLE)).id();
    let mut cursors = InputCursors::default();
    for with_focus in [false, true] {
        if with_focus {
            world.write_message(WindowFocused { window: Entity::PLACEHOLDER, focused: true });
        }
        click_accessible(&mut world, target);
        let frame = cursors.sample(&world);
        assert!(frame.full_update && input_waiting(&world, true, frame));
        collect_input(&mut world);
        assert_eq!(world.resource::<HudInput>().action, Some(Control::Pause));
        world.resource_mut::<Messages<ActionRequest>>().update();
        assert!(!input_waiting(&world, false, cursors.sample(&world)));
        collect_input(&mut world);
        assert_eq!(world.resource::<HudInput>().action, None);
    }
}

#[test]
fn an_idle_restart_releases_unread_frames_and_uses_a_fresh_mailbox() {
    for tick in 1..=3 {
        let mut app = App::new();
        install(&mut app);
        let old = Arc::downgrade(&app.world().non_send::<LiveTickWorker>().mailbox);
        install(&mut app);
        let worker = app.world().non_send::<LiveTickWorker>();
        assert!(old.ptr_eq(&Arc::downgrade(&worker.mailbox)), "a second install replaced the worker");
        {
            let mut state = worker.mailbox.0.lock().unwrap();
            assert!(drain_mailbox_locked(&mut state).is_empty());
            state.latest_frame = Some(LiveBrainPresentationFrame::try_new(vec![], Tick(tick), vec![]).unwrap());
        }
        drop(app);
        assert!(old.upgrade().is_none());
    }
}

#[test]
fn dropping_after_a_worker_panic_does_not_panic_again_or_detach() {
    let mut app = disconnect_app();
    let (locked, ready) = mpsc::channel();
    let mailbox = simulate(&mut app, move |mailbox| {
        let _guard = mailbox.0.lock().unwrap();
        locked.send(()).unwrap();
        panic!("simulated failure while publishing");
    });
    ready.recv_timeout(TIMEOUT).unwrap();
    // Both a poisoned mailbox and an already disconnected channel are fatal.
    app.world_mut().run_schedule(DesktopUpdate);
    assert_fatal_disconnect(&mut app);
    drop(app);
    assert!(mailbox.0.is_poisoned());
    assert_eq!(Arc::strong_count(&mailbox), 1);
}

fn disconnect_app() -> App {
    fn unexpected_update() {
        panic!("Update requires the missing authoritative runtime");
    }
    let mut app = App::new();
    app.init_resource::<Time>()
        .init_resource::<Messages<WindowCloseRequested>>()
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0))
        .insert_resource(ProductionGpuBrainAuthorityResource {
            telemetry: crate::GpuBrainAuthorityTelemetry::pending("test"),
        })
        .add_systems(Update, unexpected_update)
        .add_systems(Last, handoff_production_to_headless);
    install(&mut app);
    {
        let mut worker = app.world_mut().non_send_mut::<LiveTickWorker>();
        worker.queued = Some(PendingWork::Persistence);
        worker.next_tick_deadline = Some(Instant::now());
    }
    app
}

fn assert_fatal_disconnect(app: &mut App) {
    let worker = app.world().non_send::<LiveTickWorker>();
    assert!(!worker.drain_after_disconnect);
    assert!(!worker.busy && !worker.dispatch_enabled && worker.queued.is_none() && worker.next_tick_deadline.is_none());
    let schedule = app.world().resource::<ProductionGpuBrainTickScheduleResource>();
    assert!(schedule.failed);
    assert_eq!(schedule.scheduler_attempts, 0);
    let telemetry = &app.world().resource::<ProductionGpuBrainAuthorityResource>().telemetry;
    assert!(!telemetry.authoritative);
    assert!(telemetry.unavailable_reason.as_deref().unwrap().contains("runtime was lost"));
    assert_eq!(app.should_exit(), Some(AppExit::error()));
    // A runner can still pump schedules before it observes AppExit.
    app.world_mut().run_schedule(DesktopUpdate);
    app.world_mut().run_schedule(Last);
    assert_eq!(app.world().resource::<Messages<AppExit>>().len(), 1);
}

#[test]
fn disconnected_completion_channel_clears_busy_and_exits_instead_of_spinning() {
    let mut app = disconnect_app();
    let mut worker = app.world_mut().non_send_mut::<LiveTickWorker>();
    worker.busy = true;
    worker.send.send(WorkerMessage::Shutdown).unwrap();
    worker.thread.take().unwrap().join().unwrap();
    app.world_mut().run_schedule(DesktopUpdate);
    assert_fatal_disconnect(&mut app);
}

pub(super) fn wait_for_yield(mailbox: &Mailbox) {
    let guard = mailbox.0.lock().unwrap();
    let (state, _) = mailbox.1.wait_timeout_while(guard, TIMEOUT, |s| !s.yield_requested).unwrap();
    assert!(state.yield_requested);
}

#[test]
fn disconnect_during_native_close_or_accessibility_reclaim_exits_without_publishing_or_saving() {
    for native_close in [true, false] {
        let mut app = disconnect_app();
        let mailbox = simulate(&mut app, wait_for_yield);
        // The worker cannot reach Shutdown until the input path requests the runtime.
        app.world().non_send::<LiveTickWorker>().send.send(WorkerMessage::Shutdown).unwrap();
        assert!(run_command(app.world_mut(), |_| Ok(())).is_err());
        assert!(app.should_exit().is_none(), "a busy worker still owns the runtime");
        if native_close {
            app.world_mut().write_message(WindowCloseRequested { window: Entity::PLACEHOLDER });
        } else {
            app.init_resource::<Messages<ActionRequest>>();
            click_accessible(app.world_mut(), Entity::PLACEHOLDER);
        }
        app.world_mut().run_schedule(DesktopUpdate);
        assert!(mailbox.0.lock().unwrap().yield_requested);
        assert_fatal_disconnect(&mut app);
    }
}

#[test]
fn missing_runtime_at_job_or_command_dispatch_fails_closed() {
    for command in [false, true] {
        let mut app = disconnect_app();
        if command {
            assert!(run_command(app.world_mut(), |_| Ok(())).is_err());
        } else {
            dispatch_pending_work(app.world_mut());
        }
        assert_fatal_disconnect(&mut app);
    }
}

#[test]
fn rejected_and_abandoned_commands_return_the_untouched_owner() {
    let (send, jobs) = mpsc::channel();
    let queued = submit_command(&send, 41, |tick| *tick += 1);
    assert!(matches!(queued.try_recv(), Err(TryRecvError::Empty)));
    drop(jobs);
    let rejected = submit_command(&send, 41, |tick| *tick += 1);
    for result in [queued, rejected] {
        let (owner, outcome) = result.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(owner, 41);
        assert!(outcome.is_none());
    }
}

#[test]
fn executed_command_delivers_the_owner_and_value_before_returning() {
    let (send, jobs) = mpsc::channel();
    let result = submit_command(&send, String::from("before"), |owner| std::mem::replace(owner, "after".into()));
    let WorkerMessage::Command(run) = jobs.try_recv().unwrap() else { panic!("expected a command") };
    run();
    let (owner, outcome) = result.try_recv().unwrap();
    assert_eq!(owner, "after");
    assert_eq!(outcome.unwrap().unwrap(), "before");
    assert!(matches!(result.try_recv(), Err(TryRecvError::Disconnected)));
}

#[test]
fn running_commands_return_the_owner_once_on_success_and_unwind() {
    let mut app = App::new();
    install(&mut app);
    let send = &app.world().non_send::<LiveTickWorker>().send;
    for fail in [true, false] {
        let result = submit_command(send, 41, move |tick| {
            assert!(!fail, "simulated command failure");
            *tick += 1;
        });
        let (owner, outcome) = result.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(owner, if fail { 41 } else { 42 });
        assert_eq!(outcome.unwrap().is_err(), fail);
        assert!(matches!(result.recv_timeout(TIMEOUT), Err(mpsc::RecvTimeoutError::Disconnected)));
    }
}

#[test]
fn owner_drop_joins_a_successful_continuous_job() {
    for paced in [true, false] {
        let mut app = App::new();
        install(&mut app);
        let (running, started) = mpsc::channel();
        let (exited, finished) = mpsc::channel();
        let mailbox = simulate(&mut app, move |mailbox| {
            // Park the paced job between ticks and the unpaced job inside its first tick.
            let deadline = paced.then(|| Instant::now() + TIMEOUT);
            let mut first = true;
            run_continuous_tick_job(deadline, continuous(paced), mailbox, || {
                assert!(std::mem::take(&mut first), "started another tick during shutdown");
                let tick = success(1);
                running.send(()).unwrap();
                if !paced {
                    let guard = mailbox.0.lock().unwrap();
                    let (state, _) = mailbox.1.wait_timeout_while(guard, TIMEOUT, |s| !s.yield_requested).unwrap();
                    assert!(state.yield_requested);
                }
                tick
            });
            exited.send(()).unwrap();
        });
        started.recv_timeout(TIMEOUT).unwrap();
        if paced {
            let deadline = Instant::now() + TIMEOUT;
            while !mailbox.0.lock().unwrap().sleeping_between_ticks {
                assert!(Instant::now() < deadline, "worker never reached the pacing wait");
                std::thread::yield_now();
            }
        }

        drop(app);
        let joined = finished.try_recv().is_ok();
        if !joined {
            // Rescue the old detached implementation so a failing test never leaves it running.
            mailbox.0.lock().unwrap().yield_requested = true;
            mailbox.1.notify_all();
            finished.recv_timeout(TIMEOUT).unwrap();
        }
        assert!(joined, "owner returned with a live continuous job (paced={paced})");
        assert_eq!(Arc::strong_count(&mailbox), 1, "worker still holds the mailbox");
        assert_eq!(mailbox.0.lock().unwrap().attempts, 1);
    }
}

#[test]
fn a_yield_before_admission_cancels_even_the_first_immediate_tick() {
    for paced in [true, false] {
        let mailbox = (Mutex::new(SharedMailbox { yield_requested: true, ..default() }), Condvar::new());
        run_continuous_tick_job(None, continuous(paced), &mailbox, || success(1));
        let mut state = mailbox.0.lock().unwrap();
        assert!(drain_mailbox_locked(&mut state).is_empty(), "extra tick after pause (paced={paced})");
    }
}

#[test]
fn hud_pause_requests_a_boundary_without_waiting_for_an_in_flight_tick() {
    use crate::production_voxel_renderer::{care_dock::tests::layout_app, menu::MenuState, status_hud::HudInput};
    use bevy::{
        input::{
            keyboard::{Key, KeyboardInput, NativeKey},
            ButtonState,
        },
        prelude::{Vec2, With},
        window::PrimaryWindow,
    };
    let mut app = layout_app(Vec2::new(1280., 720.));
    app.init_resource::<Time>()
        .init_resource::<HudInput>()
        .init_resource::<MenuState>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<Messages<KeyboardInput>>()
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
    install(&mut app);
    let (release, hold) = mpsc::channel::<()>();
    let mailbox = simulate(&mut app, move |_| {
        hold.recv_timeout(TIMEOUT).expect("HUD must stay responsive while the tick runs");
    });
    let world = app.world_mut();
    let window = world.query_filtered::<Entity, With<PrimaryWindow>>().single(world).unwrap();
    world.resource_mut::<ButtonInput<KeyCode>>().press(KeyCode::KeyP);
    world.write_message(KeyboardInput {
        key_code: KeyCode::KeyP,
        logical_key: Key::Unidentified(NativeKey::Unidentified),
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window,
    });
    world.run_schedule(DesktopUpdate);
    release.send(()).unwrap();
    assert!(world.resource::<ProductionGpuBrainTickScheduleResource>().is_paused());
    assert!(mailbox.0.lock().unwrap().yield_requested, "HUD accepted pause but left simulation running");
}

#[test]
fn late_pause_failure_exit_or_load_cannot_dispatch_a_previously_queued_tick() {
    for case in ["pause", "failed", "exit", "load", "handoff"] {
        let mut app = App::new();
        install(&mut app);
        let world = app.world_mut();
        world.insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
        {
            let mut worker = world.non_send_mut::<LiveTickWorker>();
            worker.queued = Some(PendingWork::Tick(continuous(true)));
            worker.next_tick_deadline = Some(Instant::now());
        }
        let mut schedule = world.resource_mut::<ProductionGpuBrainTickScheduleResource>();
        match case {
            "pause" => schedule.pause_for_menu(),
            "failed" => schedule.failed = true,
            "exit" => {
                world.write_message(AppExit::Success);
            }
            "load" => schedule.reset_after_load(RuntimePlaybackState::Running, crate::ProductionRunMode::OneX),
            "handoff" => schedule.run_mode = crate::ProductionRunMode::HeadlessMaxSpeed,
            _ => unreachable!(),
        }
        // The old runtime may even have been moved to the headless loop by now.
        dispatch_pending_work(world);
        let worker = world.non_send::<LiveTickWorker>();
        assert!(!worker.busy && worker.queued.is_none() && worker.next_tick_deadline.is_none(), "{case}");
    }
}

#[test]
fn a_failed_tick_never_replaces_the_last_commit_or_restarts_the_job() {
    for terminal in ["runtime", "presentation", "checkpoint", "waiting"] {
        let mailbox = Mailbox::default();
        let mut calls = 0;
        run_continuous_tick_job(None, continuous(false), &mailbox, || {
            calls += 1;
            if calls == 1 {
                return success(41);
            }
            assert_eq!(calls, 2, "worker retried after {terminal}");
            let outcome = match terminal {
                "runtime" => Err(GameAppShellError::InvalidProductionFrontend { message: "rolled back".into() }),
                "presentation" => Ok(PreparedTick::Progressed {
                    next: Err(LiveBrainPresentationFrameError::DuplicateWorldEntityId(WorldEntityId(9))),
                    preparation: Duration::ZERO,
                }),
                "checkpoint" => Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointFailed)),
                "waiting" => Ok(PreparedTick::NoProgress(crate::GpuLiveNoProgressReason::CheckpointPublicationPending)),
                _ => unreachable!(),
            };
            WorkerTick { outcome, ..success(42) }
        });

        let mut world = World::new();
        world.insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
        world.insert_resource(ProductionGpuBrainAuthorityResource {
            telemetry: crate::GpuBrainAuthorityTelemetry::pending("test"),
        });
        world.init_resource::<ProductionTickProfile>();
        world.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
            LiveBrainPresentationFrame::try_new(vec![], Tick(40), vec![]).unwrap(),
        ));
        let batch = drain_mailbox_locked(&mut mailbox.0.lock().unwrap());
        let (progressed, _) = apply_mailbox_batch(&mut world, batch, 0.05);
        assert!(progressed);
        let schedule = world.resource::<ProductionGpuBrainTickScheduleResource>();
        assert_eq!(schedule.scheduler_attempts, 2);
        assert_eq!(schedule.performance_counters().completed_ticks, 1);
        assert_eq!(schedule.failed, terminal != "waiting");
        assert_eq!(schedule.checkpoint_publication_waits, u64::from(terminal == "waiting"));
        let frames = world.resource::<LiveBrainPresentationFrameResource>();
        assert_eq!(frames.previous.authoritative_world_tick, Tick(40));
        assert_eq!(frames.current.authoritative_world_tick, Tick(41));
        assert!(drain_mailbox_locked(&mut mailbox.0.lock().unwrap()).is_empty());
    }
}

#[test]
fn yielding_one_tick_keeps_the_real_time_deadline_across_render_updates() {
    for rate in [1, 2, 4] {
        let mailbox = Mailbox::default();
        let start = Instant::now() + TIMEOUT;
        let attempt = TickAttempt { rate, ..continuous(true) };
        let next = run_continuous_tick_job(Some(start), attempt, &mailbox, || {
            mailbox.0.lock().unwrap().yield_requested = true;
            success(1)
        });
        assert_eq!(next, Some(start + Duration::from_micros(50_000 / u64::from(rate))));
        let mut state = mailbox.0.lock().unwrap();
        assert_eq!(drain_mailbox_locked(&mut state).ticks.len(), 1);
        assert!(drain_mailbox_locked(&mut state).is_empty());
    }
}

#[test]
fn sync_yield_decision_uses_render_slack_defers_mid_frame_and_caps_deferral() {
    let ms = Duration::from_millis;
    assert_eq!(sync_reclaim_slack(None, Some(ms(24))), Duration::ZERO);
    assert_eq!(sync_reclaim_slack(Some(ms(6)), Some(ms(24))), Duration::ZERO);
    assert_eq!(sync_reclaim_slack(Some(ms(22)), Some(ms(30))), ms(14));
    assert_eq!(sync_reclaim_slack(Some(ms(40)), Some(ms(40))), SYNC_RECLAIM_MAX_WAIT);

    // Zero render slack (e.g. fast 4-8 resident frames or dry-run tests) preserves immediate-return yields.
    assert_eq!(
        decide_sync_yield(false, true, ms(249), Some(ms(5)), Some(ms(33)), Duration::ZERO),
        SyncYieldDecision::Continue
    );
    assert_eq!(
        decide_sync_yield(false, true, ms(250), Some(ms(5)), Some(ms(33)), Duration::ZERO),
        SyncYieldDecision::RequestYieldOnly
    );
    assert_eq!(
        decide_sync_yield(true, false, ms(260), Some(ms(5)), Some(ms(33)), Duration::ZERO),
        SyncYieldDecision::Continue
    );

    let slack = ms(14);
    let frame = Some(ms(33));
    // In-flight tick finishing within render slack reclaims on this frame instead of parking idle.
    assert_eq!(
        decide_sync_yield(false, true, ms(250), Some(ms(10)), frame, slack),
        SyncYieldDecision::WaitForReclaim(slack)
    );
    assert_eq!(
        decide_sync_yield(true, false, ms(280), Some(ms(14)), frame, slack),
        SyncYieldDecision::WaitForReclaim(slack)
    );
    // Mid-frame completion past slack but before next frame defers requesting yield once to avoid parking.
    assert_eq!(decide_sync_yield(false, true, ms(260), Some(ms(22)), frame, slack), SyncYieldDecision::Continue);
    // Hard deferral cap guarantees Update is never starved regardless of tick/frame phase alignment.
    let cap = WORKER_UPDATE_SYNC_INTERVAL + WORKER_UPDATE_SYNC_MAX_DEFER;
    assert_eq!(decide_sync_yield(false, true, cap, Some(ms(22)), frame, slack), SyncYieldDecision::RequestYieldOnly);
    // Tick extending past the next frame requests yield now so the next frame can reclaim within slack.
    assert_eq!(
        decide_sync_yield(false, true, ms(260), Some(ms(40)), frame, slack),
        SyncYieldDecision::RequestYieldOnly
    );
}

#[test]
fn continuous_tick_job_recycles_retired_world_objects() {
    let world =
        alife_world::HeadlessScenarioBuilder::new(7).food("berry", alife_core::Vec3f::ZERO, 0.5).build().unwrap();
    let retired = LiveBrainPresentationFrame::try_new(vec![], Tick(1), world.object_snapshots()).unwrap();
    let expected_count = retired.object_count();
    let mailbox = Mailbox::default();
    mailbox.0.lock().unwrap().retire_frames.push(retired);

    let mut spare = None;
    let mut observed_recycled = None;
    run_continuous_tick_job_with_recycle(None, continuous(false), &mailbox, &mut spare, |objects| {
        observed_recycled = objects.take().map(|m| m.len());
        mailbox.0.lock().unwrap().yield_requested = true;
        success(2)
    });

    assert_eq!(observed_recycled, Some(expected_count));
    assert!(spare.is_none());
    let batch = {
        let mut state = mailbox.0.lock().unwrap();
        assert!(state.in_flight_tick_started.is_none());
        assert!(state.smoothed_tick_wall.is_some());
        let batch = drain_mailbox_locked(&mut state);
        assert!(drain_mailbox_locked(&mut state).is_empty());
        batch
    };
    assert_eq!(batch.ticks.len(), 1);

    let mut app_world = World::new();
    app_world.insert_resource(ProductionGpuBrainTickScheduleResource::new(0));
    app_world.insert_resource(ProductionGpuBrainAuthorityResource {
        telemetry: crate::GpuBrainAuthorityTelemetry::pending("test"),
    });
    app_world.init_resource::<ProductionTickProfile>();
    app_world.insert_resource(LiveBrainPresentationFrameResource::from_current_frame(
        LiveBrainPresentationFrame::try_new(vec![], Tick(1), vec![]).unwrap(),
    ));
    let (progressed, _) = apply_mailbox_batch(&mut app_world, batch, 0.05);
    assert!(progressed);
    let profile = app_world.resource::<ProductionTickProfile>();
    assert_eq!(profile.worker_ticks, 1);

    // Frames retired while the final tick is in flight are recycled on stop rather than left in the mailbox.
    let mut stop_spare = None;
    let stop_mailbox = Mailbox::default();
    let mut mid_tick_retired =
        Some(LiveBrainPresentationFrame::try_new(vec![], Tick(3), world.object_snapshots()).unwrap());
    run_continuous_tick_job_with_recycle(None, continuous(false), &stop_mailbox, &mut stop_spare, |_| {
        let mut state = stop_mailbox.0.lock().unwrap();
        if let Some(frame) = mid_tick_retired.take() {
            state.retire_frames.push(frame);
        }
        state.yield_requested = true;
        success(4)
    });
    assert!(stop_mailbox.0.lock().unwrap().retire_frames.is_empty());
    assert_eq!(stop_spare.as_ref().map(BTreeMap::len), Some(expected_count));
}

#[test]
fn drained_between_tick_progress_keeps_sync_yield_armed_and_consumes_frame_end() {
    let mut app = App::new();
    app.init_resource::<Time>()
        .init_resource::<ProductionTickProfile>()
        .insert_resource(ProductionGpuBrainTickScheduleResource::new(0))
        .insert_resource(ProductionGpuBrainAuthorityResource {
            telemetry: crate::GpuBrainAuthorityTelemetry::pending("test"),
        });
    install(&mut app);
    let (release, hold) = mpsc::channel::<()>();
    let mailbox = simulate(&mut app, move |_| {
        hold.recv_timeout(TIMEOUT).expect("worker must not hang");
    });

    // Without any progressed tick (e.g. a persistence poll or slow first tick),
    // crossing the sync interval must not prematurely request a yield.
    app.world_mut().non_send_mut::<LiveTickWorker>().since_last_update =
        Instant::now() - WORKER_UPDATE_SYNC_INTERVAL - Duration::from_millis(10);
    app.world_mut().run_schedule(DesktopUpdate);
    assert!(!mailbox.0.lock().unwrap().yield_requested);
    app.world_mut().non_send_mut::<LiveTickWorker>().since_last_update = Instant::now();

    // Frame 1: a tick completes between updates and is drained before the sync interval.
    {
        let mut state = mailbox.0.lock().unwrap();
        state.attempts = 1;
        state.ticks.push(MailboxTickMeta { preparation: Duration::ZERO, gpu_sample: None, retirements: vec![] });
        state.in_flight_tick_started = Some(Instant::now());
        state.smoothed_tick_wall = Some(Duration::from_secs(5));
    }
    app.world_mut().run_schedule(DesktopUpdate);
    assert!(app.world().non_send::<LiveTickWorker>().ticks_since_last_update);
    assert!(mailbox.0.lock().unwrap().ticks.is_empty());
    assert!(!mailbox.0.lock().unwrap().yield_requested);

    // Frame 2: state.ticks is empty, since_last_update crossed the interval, and an
    // in-flight tick extends past the next frame. Sync yield must still arm.
    {
        let mut worker = app.world_mut().non_send_mut::<LiveTickWorker>();
        worker.since_last_update = Instant::now() - WORKER_UPDATE_SYNC_INTERVAL - Duration::from_millis(10);
        worker.last_frame_end = Some(Instant::now() - Duration::from_millis(30));
        worker.prev_render_gap = Some(Duration::from_millis(30));
        worker.curr_render_gap = Some(Duration::from_millis(30));
        worker.smoothed_frame_period = Some(Duration::from_millis(33));
    }
    app.world_mut().run_schedule(DesktopUpdate);
    assert!(mailbox.0.lock().unwrap().yield_requested, "drained tick progress must still trigger sync yield");
    assert!(app.world().non_send::<LiveTickWorker>().last_frame_end.is_none());

    // A second DesktopUpdate without Last must clear stale render-gap slack.
    app.world_mut().run_schedule(DesktopUpdate);
    let worker = app.world().non_send::<LiveTickWorker>();
    assert!(worker.prev_render_gap.is_none() && worker.curr_render_gap.is_none());
    release.send(()).unwrap();
}
