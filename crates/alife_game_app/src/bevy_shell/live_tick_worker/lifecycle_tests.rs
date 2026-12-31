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

pub(super) fn wait_for_yield(mailbox: &Mailbox) {
    let guard = mailbox.0.lock().unwrap();
    let (state, _) = mailbox.1.wait_timeout_while(guard, TIMEOUT, |s| !s.yield_requested).unwrap();
    assert!(state.yield_requested);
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

