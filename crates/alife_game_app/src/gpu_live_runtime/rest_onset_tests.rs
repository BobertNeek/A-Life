//! Replay a real, unassisted Rest from World Epoch 1. No assigned action,
//! chemistry edit, forced sleep, teacher, or player data is needed.
use super::*;
use alife_core::{sleep::SleepWorkStatus, BrainActivityPolicyV1, SleepTrigger};
use alife_gpu_backend::GpuRuntimeProfile;
use std::{fs, process::Command, time::Duration};

const ADULT: OrganismId = OrganismId(4);
const FIXTURE: &str = "ALIFE_REST_ONSET_EPOCH_21419_3000";

fn sleep(runtime: &GpuLiveBrainRuntime) -> SleepState {
    runtime.residents[&ADULT.raw()].sleep_scheduler.state()
}

fn body(runtime: &GpuLiveBrainRuntime) -> &WorldOrganismRecord {
    runtime.world.organism_registry().get(ADULT).unwrap()
}

// Deny replay on copies of the genuine qualifying record and scheduler.
// Nothing in this negative control changes the subsequent device run.
fn check_missing_replay(runtime: &GpuLiveBrainRuntime, patch: &ExperiencePatch) {
    struct Unavailable(bool);
    impl GpuSleepConsolidationDriver for Unavailable {
        fn has_bounded_sleep_phase_data(
            &mut self,
            owner: OrganismId,
            state: SleepState,
        ) -> Result<bool, ScaffoldContractError> {
            assert_eq!(owner, ADULT);
            assert_eq!(state.phase, SleepPhase::Awake);
            self.0 = true;
            Ok(false)
        }
        fn progress(&mut self, _: OrganismId, _: SleepState, _: Option<ConsolidationIntent>) -> SleepProgressResult {
            panic!("attempted a cycle without replay");
        }
    }
    let mut unavailable = Unavailable(false);
    let mut scheduler = runtime.residents[&ADULT.raw()].sleep_scheduler;
    let event = scheduler
        .scheduled_tick_with_rest_onset_v1(
            &mut body(runtime).clone(),
            HomeostaticParameters::reference(),
            runtime.world.tick(),
            &mut unavailable,
            false,
            Some(patch),
        )
        .unwrap();
    assert!(unavailable.0 && event.transition.is_none() && event.motor_eligible);
    assert_eq!(scheduler.state(), sleep(runtime));
}

fn open(root: &Path, file: &str) -> GpuLiveBrainRuntime {
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(root.join(file), root).unwrap();
    let saved = loaded.save.creatures.iter().find(|c| c.organism_id == ADULT).unwrap().gpu_brain.as_ref().unwrap();
    let expected = (loaded.save.world.tick, saved.sleep, saved.life_statistics.clone());
    let backend = GpuClosedLoopBackend::new_required(GpuRuntimeProfile::production_v1()).unwrap();
    let mut runtime =
        GpuLiveBrainRuntime::restore_loaded_save(backend, manifest, loaded, 21_419, BrainScaleTier::Standard2048)
            .unwrap();
    assert_eq!(runtime.session_authority().consumer(), GpuSessionConsumerKind::Gameplay);
    assert_eq!(runtime.activity_policy_digest(), BrainActivityPolicyV1::production_v2().policy_digest);
    assert_eq!(runtime.world.tick(), expected.0);
    assert_eq!(sleep(&runtime), expected.1);
    assert_eq!(runtime.passive_life_statistics(ADULT), expected.2.as_ref());
    println!(
        "open {file} pid={} tick={} adapter={:?}",
        std::process::id(),
        expected.0.raw(),
        runtime.hardware_receipt().adapter_name
    );
    runtime
        .attach_lineage_archive(
            LineageLibraryConfig::profile_default(root.join(format!("{file}.lineage"))),
            ArchiveLearnedCapturePolicy::GeneticOnly,
        )
        .unwrap();
    runtime
}

fn step(runtime: &mut GpuLiveBrainRuntime, opt_in: bool) -> LiveBrainTickSummary {
    let before = runtime.world.tick();
    loop {
        // As in offline survival runs, do not age the population waiting for
        // the exact Completed boundary. Every transition still runs on device.
        let outcome =
            if opt_in { runtime.survivor_tick_outcome_with_rest_onset_v1() } else { runtime.survivor_tick_outcome() };
        match outcome.unwrap_or_else(|error| panic!("tick {before:?}, {:?}: {error:?}", sleep(runtime))) {
            GpuLiveTickOutcome::Progressed(rows) => {
                assert_eq!(runtime.world.tick().raw(), before.raw() + 1);
                return rows.into_iter().find(|r| r.organism_id == ADULT).unwrap();
            }
            GpuLiveTickOutcome::NoProgress(GpuLiveNoProgressReason::CheckpointPublicationPending) => {
                assert_eq!(runtime.world.tick(), before);
                thread::sleep(Duration::from_millis(5));
            }
            GpuLiveTickOutcome::NoProgress(reason) => panic!("{reason:?} at {before:?}"),
        }
    }
}

fn capture(runtime: &mut GpuLiveBrainRuntime, root: &Path, file: &str) -> PortableSaveFile {
    while !runtime.persistence_idle_for_shutdown() {
        assert!(!runtime.persistence_failed_for_shutdown(), "{}", runtime.persistence_shutdown_diagnostics());
        runtime.poll_persistence_for_shutdown().unwrap();
        thread::sleep(Duration::from_millis(5));
    }
    let exact = runtime.capture_portable_checkpoint().unwrap();
    GpuDurableSaveManifest::publish_snapshot(root.join(file), root, &exact).unwrap();
    let (_, reopened) = GpuDurableSaveManifest::open_loaded(root.join(file), root).unwrap();
    assert!(reopened.save == exact, "reopened checkpoint differs from {file}");
    exact
}

fn active_slots(runtime: &mut GpuLiveBrainRuntime, root: &Path, save: &PortableSaveFile) -> (usize, usize) {
    let brain = save.creatures.iter().find(|c| c.organism_id == ADULT).unwrap().gpu_brain.as_ref().unwrap();
    let asset = |id: &str| {
        let entry = save.assets.entries.iter().find(|e| e.asset_id == id).unwrap();
        let bytes = fs::read(root.join(&entry.relative_path)).unwrap();
        assert_eq!(PortableAssetDigest::for_bytes(&bytes), entry.digest);
        bytes
    };
    // Sleep can grow or prune recurrent connections. Compare the banks to
    // this resident's new execution plan, including after a cold load.
    let topology: alife_gpu_backend::GpuLiveTopologyCheckpointV1 =
        serde_json::from_slice(&asset(&brain.live_structural_topology.as_ref().unwrap().asset_id)).unwrap();
    let handle = runtime.evidence_handle(ADULT).unwrap();
    let live_topology = runtime.backend.checkpoint_live_topology(handle).unwrap();
    assert!(topology == live_topology, "saved structural plan differs from the GPU");
    let count = |id: &str, live: Vec<f32>| {
        let bank: serde_json::Value = serde_json::from_slice(&asset(id)).unwrap();
        assert_eq!(bank["phenotype_hash"], serde_json::to_value(brain.phenotype_hash).unwrap());
        assert_eq!(bank["active_generation"], brain.active_weight_generation);
        assert_eq!(bank["synapse_count"], topology.total_synapse_count);
        let side = bank["active_bank"].as_u64().unwrap();
        assert_eq!(side, u64::from(brain.active_weight_bank));
        let bits = bank[format!("bank_{side}_bits")].as_array().unwrap();
        assert_eq!(bits.len(), topology.total_synapse_count as usize);
        assert_eq!(bits.len(), live.len());
        for (saved, value) in bits.iter().zip(&live) {
            assert!(value.is_finite());
            assert_eq!(saved.as_u64().unwrap(), u64::from(value.to_bits()));
        }
        live.into_iter().filter(|value| *value != 0.0).count()
    };
    let pair = (
        count(&brain.fast_weights.asset_id, runtime.active_fast_weights_for_test(ADULT).unwrap()),
        count(&brain.lifetime_weights.asset_id, runtime.active_lifetime_weights_for_test(ADULT).unwrap()),
    );
    println!(
        "tick={} cycle={} weight_generation={} synapses={} fast={} lifetime={} compactions={}",
        save.world.tick.raw(),
        brain.sleep.cycles_completed,
        brain.active_weight_generation,
        topology.total_synapse_count,
        pair.0,
        pair.1,
        brain.memory.summary.compaction_count
    );
    pair
}

fn advance_admitted_in_fresh_process(root: &Path) {
    let mut runtime = open(root, "entered.json");
    assert_eq!(sleep(&runtime).phase, SleepPhase::EnteringSleep);
    let replay = runtime.sleep_replay_for_test(ADULT).unwrap();
    assert!(!replay.events.is_empty());
    println!("retained replay events={}", replay.events.len());
    let mut stages = Vec::new();
    let mut billed = 0;
    while sleep(&runtime).phase != SleepPhase::Awake {
        assert!(runtime.world.tick().raw() < 3040, "failed to wake: {:?}", sleep(&runtime));
        let measured = body(&runtime).biochemistry().homeostasis;
        let row = step(&mut runtime, false);
        let state = sleep(&runtime);
        let phase = (state.phase, state.consolidation.kind_raw());
        if stages.last() != Some(&phase) {
            println!("tick={} phase={phase:?}", row.tick_after.raw());
            stages.push(phase);
        }
        assert_eq!(state.last_trigger, Some(SleepTrigger::RestOnsetV1));
        assert!(!row.patch_sealed && row.selected_action_id.is_none() && row.learning_updates == 0);
        assert_eq!(row.causal_stages, [LiveBrainCausalStage::EvaluateSleep, LiveBrainCausalStage::AdvanceSleep]);
        assert!(runtime.last_learning_receipts().iter().all(|r| r.handle.organism_id() != ADULT));
        assert_eq!(body(&runtime).sleep_phase(), state.phase);
        assert_eq!(body(&runtime).sleep_cycle_id(), 1);
        assert_eq!(body(&runtime).cognitive_energy_debit(), 0.0);
        if let Some(work) =
            runtime.residents[&ADULT.raw()].last_sleep_work.as_ref().filter(|w| w.tick == row.tick_before)
        {
            work.validate_contract().unwrap();
            assert_eq!(work.status, SleepWorkStatus::Consolidated);
            assert!(work.replay_event_count > 0 && work.replay_event_count as usize <= replay.events.len());
            assert_eq!(work.fatigue.raw(), measured.drives.fatigue);
            assert_eq!(work.sleep_pressure.raw(), measured.hormones.sleep_pressure);
            assert_eq!(billed, 0);
            assert!(work.work_units > 0);
            billed = work.work_units;
            let receipt = sleep_cognitive_work_receipt(work).unwrap();
            assert!(runtime.last_cognitive_work_receipts().contains(&receipt));
            assert_eq!(receipt.sleep_ops, billed);
            println!("sleep work {}", serde_json::to_string(work).unwrap());
        }
        assert_eq!(body(&runtime).sleep_work_units(), billed);
    }
    use SleepPhase::{Awake, Consolidating, EnteringSleep, Waking};
    assert_eq!(
        stages,
        [
            (EnteringSleep, 0),
            (Consolidating, 1),
            (Consolidating, 2),
            (Consolidating, 3),
            (Consolidating, 4),
            (Consolidating, 5),
            (Waking, 5),
            (Awake, 0)
        ]
    );
    assert!(billed > 0);
    assert_eq!(sleep(&runtime).cycles_completed, 1);
    assert_eq!(sleep(&runtime).last_consolidated_cycle_id, 1);
    let handle = runtime.evidence_handle(ADULT).unwrap();
    assert!(!runtime.backend.has_bounded_sleep_phase_data(handle).unwrap());
    assert!(runtime.active_lifetime_weights_for_test(ADULT).unwrap().iter().any(|w| *w != 0.0));
    assert!(step(&mut runtime, false).patch_sealed);
    assert!(runtime.last_learning_receipts().iter().any(|r| r.handle.organism_id() == ADULT));
    let after = capture(&mut runtime, root, "after.json");
    assert!(active_slots(&mut runtime, root, &after).1 > 0);
}

// The negative arm fails replay preparation only after a real entry. It is
// separate from the control and successful continuation.
fn check_rollback(root: &Path) {
    let mut runtime = open(root, "rollback.json");
    while runtime.world.tick().raw() < 3005 {
        step(&mut runtime, false);
    }
    runtime.flush_sleep_journal_publication_blocking().unwrap();
    let before = sleep_atomicity_tests::HostSleepSnapshot::capture(&runtime);
    let mut reached_replay = false;
    let result = runtime.tick_with_sleep_progress_outcome(SleepProgress::Fault(&mut |_, _, id, state, intent| {
        assert_eq!(id, ADULT);
        assert_eq!(state.last_trigger, Some(SleepTrigger::RestOnsetV1));
        reached_replay = intent.is_some();
        Err(ScaffoldContractError::InvalidMemoryQuery)
    }));
    assert!(reached_replay && result.is_err());
    assert!(sleep_atomicity_tests::HostSleepSnapshot::capture(&runtime) == before, "host state leaked");
    println!("voluntary replay failure rolled back");
}

#[test]
#[ignore = "requires the unassisted Epoch 1 seed 21419 tick 3000 snapshot and production Vulkan"]
fn matched_rest_onset_and_cold_continuation() {
    if let Some(root) = std::env::var_os("ALIFE_REST_ONSET_TEST_CHILD") {
        advance_admitted_in_fresh_process(Path::new(&root));
        return;
    }
    let source = PathBuf::from(std::env::var_os(FIXTURE).expect(FIXTURE));
    let assets = source.join("assets");
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(source.join("save.json"), &assets).unwrap();
    assert!(manifest.load_sleep_transaction_journal(&loaded).unwrap().entries.is_empty());
    assert_eq!(loaded.save.deterministic_seed, 21_419);
    assert_eq!(loaded.save.world.tick.raw(), 3000);
    let scratch = alife_storage::TemporaryDirectory::new().unwrap();
    let root = scratch.path();
    for entry in &loaded.save.assets.entries {
        let relative = Path::new(&entry.relative_path);
        assert!(relative.components().all(|part| matches!(part, std::path::Component::Normal(_))));
        let dest = root.join(relative);
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::copy(assets.join(relative), dest).unwrap();
    }
    GpuDurableSaveManifest::publish_snapshot(root.join("control.json"), root, &loaded.save).unwrap();
    let mut prefix = open(root, "control.json");
    for _ in 0..2 {
        assert!(step(&mut prefix, false).patch_sealed);
    }
    let patch = prefix.latest_sealed_patch_for(ADULT).unwrap();
    let measured = patch.outcome().measured_physiology.as_ref().unwrap();
    assert!(
        !measured.before.body.sleeping
            && measured.after.body.sleeping
            && measured.after.development.sleep_maturation_ready
    );
    assert_eq!(measured.after.body.health, 1.0);
    assert_eq!(measured.before.homeostasis.hormones.sleep_pressure, 0.101711325);
    assert_eq!(measured.after.homeostasis.hormones.sleep_pressure, 0.06327808);
    check_missing_replay(&prefix, patch);
    let onset = capture(&mut prefix, root, "onset.json");
    let (fast, lifetime) = active_slots(&mut prefix, root, &onset);
    assert!(fast > 0 && lifetime == 0);
    GpuDurableSaveManifest::publish_snapshot(root.join("untreated.json"), root, &onset).unwrap();
    // The live patch and the exact replay path must admit the same cycle.
    let GpuLiveTickOutcome::Progressed(rows) = prefix.tick_outcome_with_rest_onset_v1().unwrap() else {
        panic!("live entry did not advance");
    };
    assert!(!rows.iter().find(|row| row.organism_id == ADULT).unwrap().patch_sealed);
    let live_entry = sleep(&prefix);
    assert_eq!(live_entry.last_trigger, Some(SleepTrigger::RestOnsetV1));
    prefix.flush_sleep_journal_publication_blocking().unwrap();
    let (manifest, loaded) = GpuDurableSaveManifest::open_loaded(root.join("control.json"), root).unwrap();
    let journal = manifest.load_sleep_transaction_journal(&loaded).unwrap();
    assert!(journal
        .entries
        .iter()
        .any(|edge| edge.organism_id == ADULT && edge.transition_tick == Tick::new(3003) && edge.target == live_entry));
    drop(prefix);

    let mut experiment = open(root, "onset.json");
    assert_eq!(active_slots(&mut experiment, root, &onset), (fast, lifetime));
    let row = step(&mut experiment, true);
    assert!(!row.patch_sealed);
    assert_eq!(sleep(&experiment), live_entry);
    assert_eq!(sleep(&experiment).entered_sleep_tick, Some(Tick::new(3002)));
    assert_eq!(sleep(&experiment).last_trigger, Some(SleepTrigger::RestOnsetV1));
    assert_eq!(sleep(&experiment).phase, SleepPhase::EnteringSleep);
    let entered = capture(&mut experiment, root, "entered.json");
    GpuDurableSaveManifest::publish_snapshot(root.join("rollback.json"), root, &entered).unwrap();
    drop(experiment);

    let status = Command::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "gpu_live_runtime::rest_onset_tests::matched_rest_onset_and_cold_continuation",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("ALIFE_REST_ONSET_TEST_CHILD", root)
        .status()
        .unwrap();
    assert!(status.success());
    let mut resumed = open(root, "after.json");
    assert_eq!(sleep(&resumed).cycles_completed, 1);
    let (_, after) = GpuDurableSaveManifest::open_loaded(root.join("after.json"), root).unwrap();
    assert!(active_slots(&mut resumed, root, &after.save).1 > 0);
    assert!(step(&mut resumed, false).patch_sealed);
    assert_eq!(sleep(&resumed).phase, SleepPhase::Awake);
    drop(resumed);
    // Same restored population, exact starting tick, and end tick. The control
    // never opts in, including at the qualifying boundary immediately on load.
    let mut control = open(root, "untreated.json");
    assert_eq!(active_slots(&mut control, root, &onset), (fast, lifetime));
    while control.world.tick() < after.save.world.tick {
        assert!(step(&mut control, false).patch_sealed);
        assert_eq!(sleep(&control).phase, SleepPhase::Awake);
        assert_eq!(body(&control).sleep_cycle_id(), 0);
    }
    let untreated = capture(&mut control, root, "control-end.json");
    assert_eq!(active_slots(&mut control, root, &untreated).1, 0);
    drop(control);
    check_rollback(root);
}
