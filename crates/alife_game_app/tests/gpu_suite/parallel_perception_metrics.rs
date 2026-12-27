#![cfg(feature = "gpu-tests")]

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::{BrainScaleTier, CognitiveWorkReceipt, GpuPressureSample, NeuralThrottleDecision};
use alife_game_app::{
    create_canonical_new_game_runtime, CanonicalNewGameLaunchRequest, GpuLiveBrainRuntime, LiveBrainTickSummary,
};
use alife_gpu_backend::{GpuAuthorityReceiptV1, GpuHardwareReceipt};
use alife_world::{AssetManifest, HeadlessWorldSignatureDigest, RuntimeConfig};
use serde::{Deserialize, Serialize};

static NONCE: AtomicU64 = AtomicU64::new(1);

const PARITY_TEST_NAME: &str =
    "gpu_suite::parallel_perception_metrics::parallel_and_serial_populated_worlds_report_non_zero_perception_and_cpu_metrics_with_parity";
const PARITY_CHILD_ROLE_ENV: &str = "ALIFE_PARITY_METRICS_CHILD_ROLE";
const PARITY_CHILD_DIR_ENV: &str = "ALIFE_PARITY_METRICS_CHILD_DIR";
const PARITY_ROLE_UNMEASURED: &str = "unmeasured";
const PARITY_ROLE_MEASURED: &str = "measured";
const PARITY_UNMEASURED_FILE: &str = "unmeasured.json";
const PARITY_MEASURED_FILE: &str = "measured.json";
const PARITY_SEED: u64 = 98_602;
const PARITY_POPULATION: u16 = 4;
const PARITY_TICKS: usize = 3;
const PARITY_TICKS_U64: u64 = PARITY_TICKS as u64;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ParityTickRecord {
    tick: u64,
    summaries_debug: Vec<String>,
    pressure_samples: Vec<GpuPressureSample>,
    throttle_decisions: Vec<NeuralThrottleDecision>,
    cognitive_work_receipts: Vec<CognitiveWorkReceipt>,
    learning_hardware_generations: Vec<u64>,
    authority_receipt_digests: Vec<[u64; 4]>,
    authority_receipts_debug: Vec<String>,
    world_signature: HeadlessWorldSignatureDigest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct ParityChildArtifact {
    hardware_receipt: GpuHardwareReceipt,
    initial_world_signature: HeadlessWorldSignatureDigest,
    ticks: Vec<ParityTickRecord>,
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct TempRuntimeFixture {
    // Drop the runtime before deleting its on-disk asset/save directory.
    runtime: GpuLiveBrainRuntime,
    _temp_dir: TempDirGuard,
}

fn expects_parallel_workers() -> bool {
    // Gameplay reserves one thread for rendering. A two-thread runner still
    // exercises the serial path unless it also enables the offline workbench.
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    available >= if cfg!(feature = "hot-weight-workbench") { 2 } else { 3 }
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let seq = NONCE.fetch_add(1, Ordering::Relaxed);
    env::temp_dir().join(format!("{prefix}-{}-{stamp}-{seq}", std::process::id()))
}

fn spawn_standard_island_runtime(seed: u64, population: u16) -> TempRuntimeFixture {
    let root = unique_temp_dir("alife-perc-metrics");
    let asset_root = root.join("assets");
    let save_path = root.join("save.json");
    fs::create_dir_all(&asset_root).unwrap();
    let mut config = RuntimeConfig::deterministic_default(seed, BrainScaleTier::Standard2048);
    config.features.gpu_backend_enabled = true;
    let created = create_canonical_new_game_runtime(CanonicalNewGameLaunchRequest {
        world_seed: seed,
        population,
        disable_age_death: true,
        save_path,
        asset_root,
        config,
        assets: AssetManifest::empty(),
    })
    .unwrap();
    TempRuntimeFixture { runtime: created.runtime, _temp_dir: TempDirGuard(root) }
}

fn summaries_are_reflexive(left: &[LiveBrainTickSummary], right: &[LiveBrainTickSummary]) -> bool {
    left == right
}

fn capture_parity_tick(
    runtime: &GpuLiveBrainRuntime,
    tick: u64,
    summaries: &[LiveBrainTickSummary],
    expected_hardware_generation: u64,
) -> ParityTickRecord {
    let expected_len = usize::from(PARITY_POPULATION);
    assert_eq!(summaries.len(), expected_len, "unexpected tick summary count at tick {tick}");
    assert!(summaries_are_reflexive(summaries, summaries), "tick summaries contained NaN at tick {tick}");
    let decisions = runtime.last_throttle_decisions();
    assert_eq!(decisions.len(), expected_len, "unexpected throttle decision count at tick {tick}");
    let learning_receipts = runtime.last_learning_receipts();
    assert_eq!(learning_receipts.len(), expected_len, "unexpected learning receipt count at tick {tick}");
    let learning_hardware_generations: Vec<u64> =
        learning_receipts.iter().map(|receipt| receipt.hardware_receipt_generation).collect();
    assert!(
        learning_hardware_generations.iter().all(|&generation| generation == expected_hardware_generation),
        "learning receipt hardware generation drifted at tick {tick}: {learning_hardware_generations:?}"
    );
    let authority_receipts = runtime.last_gpu_authority_receipts();
    assert_eq!(authority_receipts.len(), expected_len, "unexpected GPU authority receipt count at tick {tick}");
    ParityTickRecord {
        tick,
        summaries_debug: summaries.iter().map(|summary| format!("{summary:?}")).collect(),
        pressure_samples: decisions.iter().map(|decision| decision.pressure).collect(),
        throttle_decisions: decisions.to_vec(),
        cognitive_work_receipts: runtime.last_cognitive_work_receipts().to_vec(),
        learning_hardware_generations,
        authority_receipt_digests: authority_receipts.iter().map(GpuAuthorityReceiptV1::receipt_digest).collect(),
        authority_receipts_debug: authority_receipts.iter().map(|receipt| format!("{receipt:?}")).collect(),
        world_signature: runtime.world_snapshot().canonical_signature_digest().unwrap(),
    }
}

fn run_unmeasured_parity_child(dir: &Path) {
    let mut unmeasured = spawn_standard_island_runtime(PARITY_SEED, PARITY_POPULATION);
    let hardware_receipt = unmeasured.runtime.live_hardware_receipt();
    assert_eq!(hardware_receipt.generation, 1, "fresh unmeasured child must receive hardware receipt generation 1");
    let before = unmeasured.runtime.performance_metrics();
    assert!(before.all_timing_fields_zero(), "initial unmeasured checkpoint leaked timings: {before:?}");
    let initial_world_signature = unmeasured.runtime.world_snapshot().canonical_signature_digest().unwrap();

    let mut ticks = Vec::with_capacity(PARITY_TICKS);
    for tick in 1..=PARITY_TICKS_U64 {
        let summaries = unmeasured.runtime.tick().unwrap();
        ticks.push(capture_parity_tick(&unmeasured.runtime, tick, &summaries, hardware_receipt.generation));
    }
    let after = unmeasured.runtime.performance_metrics();
    assert!(
        after.all_timing_fields_zero(),
        "disabled measurement populated a timing field during parity run: {after:?}"
    );
    let artifact = ParityChildArtifact { hardware_receipt, initial_world_signature, ticks };
    fs::write(dir.join(PARITY_UNMEASURED_FILE), serde_json::to_vec(&artifact).unwrap()).unwrap();
}

fn run_measured_parity_child(dir: &Path) {
    let unmeasured: ParityChildArtifact =
        serde_json::from_slice(&fs::read(dir.join(PARITY_UNMEASURED_FILE)).unwrap()).unwrap();
    assert_eq!(unmeasured.ticks.len(), PARITY_TICKS);

    let mut measured = spawn_standard_island_runtime(PARITY_SEED, PARITY_POPULATION);
    let hardware_receipt = measured.runtime.live_hardware_receipt();
    assert_eq!(hardware_receipt.generation, 1, "fresh measured child must receive hardware receipt generation 1");
    let initial_world_signature = measured.runtime.world_snapshot().canonical_signature_digest().unwrap();
    measured.runtime.set_performance_measurement_enabled(true);
    let measured_before = measured.runtime.performance_metrics();

    let mut ticks = Vec::with_capacity(PARITY_TICKS);
    for expected_tick in &unmeasured.ticks {
        // The previous hardware duration is authenticated in the pressure
        // receipt even when production_v2 makes no scheduling decision from
        // it. Feed identical evidence to both runs before comparing digests.
        let summaries =
            measured.runtime.tick_with_recorded_pressure_for_test(expected_tick.pressure_samples.clone()).unwrap();
        ticks.push(capture_parity_tick(&measured.runtime, expected_tick.tick, &summaries, hardware_receipt.generation));
    }

    let delta4 = measured.runtime.performance_metrics().delta_from(measured_before);
    assert_eq!(delta4.tick_calls, PARITY_TICKS_U64);
    assert_eq!(delta4.perception_grounded_organisms, PARITY_TICKS_U64 * u64::from(PARITY_POPULATION));
    assert_eq!(delta4.preparation_cpu_organisms, PARITY_TICKS_U64 * u64::from(PARITY_POPULATION));
    let parallel_batches = if expects_parallel_workers() { PARITY_TICKS_U64 } else { 0 };
    assert_eq!(delta4.perception_grounded_parallel_batches, parallel_batches);
    assert_eq!(delta4.preparation_cpu_parallel_batches, parallel_batches);
    assert!(delta4.perception_visibility_task_ns > 0, "pop4 visibility reported zero: {delta4:?}");
    assert!(delta4.candidate_enumeration_task_ns > 0, "pop4 candidates reported zero: {delta4:?}");
    assert!(delta4.perception_terrain_vision_task_ns > 0, "pop4 terrain vision reported zero: {delta4:?}");
    assert!(delta4.preparation_grounded_perception_wall_ns > 0);
    assert!(delta4.preparation_cpu_wall_ns > 0);
    assert!(delta4.preparation_episodic_retrieval_task_ns > 0);
    assert!(delta4.preparation_attention_context_task_ns > 0);
    assert!(delta4.preparation_topology_concept_task_ns > 0);
    assert!(delta4.preparation_gpu_upload_task_ns > 0);
    assert!(
        delta4.measured_preparation_wall_ns() <= delta4.perception_sleep_preparation_wall_ns,
        "pop4 preparation wall substages exceeded parent: {} > {}",
        delta4.measured_preparation_wall_ns(),
        delta4.perception_sleep_preparation_wall_ns
    );
    assert!(
        delta4.measured_top_level_tick_wall_ns() <= delta4.tick_wall_ns,
        "pop4 top-level tick wall stages exceeded tick_wall_ns: {} > {}",
        delta4.measured_top_level_tick_wall_ns(),
        delta4.tick_wall_ns
    );

    let artifact = ParityChildArtifact { hardware_receipt, initial_world_signature, ticks };
    fs::write(dir.join(PARITY_MEASURED_FILE), serde_json::to_vec(&artifact).unwrap()).unwrap();
}

fn run_parity_child_process(role: &str, dir: &Path, expected_artifact: &str) {
    let output = Command::new(env::current_exe().unwrap())
        .args(["--exact", PARITY_TEST_NAME, "--test-threads=1"])
        .env(PARITY_CHILD_ROLE_ENV, role)
        .env(PARITY_CHILD_DIR_ENV, dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "parity child ({role}) failed with {}:\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        dir.join(expected_artifact).is_file(),
        "parity child ({role}) exited cleanly without writing {expected_artifact};\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_independent_process_parity() {
    // Each GPU backend acquires a monotonic process-local GpuHardwareReceipt
    // generation that is hashed into GpuAuthorityReceiptV1 -> brain_digest ->
    // HeadlessWorldSignatureDigest. Run the unmeasured and measured worlds in
    // separate fresh processes so both preserve genuine generation-1 hardware
    // provenance and can be compared bit-for-bit without weakening digests.
    let parity_dir = unique_temp_dir("alife-perc-parity");
    fs::create_dir_all(&parity_dir).unwrap();
    let _parity_guard = TempDirGuard(parity_dir.clone());

    run_parity_child_process(PARITY_ROLE_UNMEASURED, &parity_dir, PARITY_UNMEASURED_FILE);
    run_parity_child_process(PARITY_ROLE_MEASURED, &parity_dir, PARITY_MEASURED_FILE);

    let unmeasured: ParityChildArtifact =
        serde_json::from_slice(&fs::read(parity_dir.join(PARITY_UNMEASURED_FILE)).unwrap()).unwrap();
    let measured: ParityChildArtifact =
        serde_json::from_slice(&fs::read(parity_dir.join(PARITY_MEASURED_FILE)).unwrap()).unwrap();

    assert_eq!(unmeasured.hardware_receipt.generation, 1);
    assert_eq!(measured.hardware_receipt.generation, 1);
    assert_eq!(
        unmeasured.hardware_receipt, measured.hardware_receipt,
        "independent parity processes ran with different hardware provenance"
    );
    assert_eq!(
        unmeasured.initial_world_signature, measured.initial_world_signature,
        "independent parity processes diverged before tick 1"
    );
    assert_eq!(unmeasured.ticks.len(), PARITY_TICKS);
    assert_eq!(measured.ticks.len(), PARITY_TICKS);
    for (off, on) in unmeasured.ticks.iter().zip(&measured.ticks) {
        let tick = off.tick;
        assert_eq!(off.tick, on.tick);
        assert_eq!(off.pressure_samples, on.pressure_samples, "pressure replay mismatch at tick {tick}");
        assert_eq!(
            off.summaries_debug, on.summaries_debug,
            "performance measurement altered live tick summaries at tick {tick}"
        );
        assert_eq!(
            off.throttle_decisions, on.throttle_decisions,
            "performance measurement altered throttle decisions at tick {tick}"
        );
        assert_eq!(
            off.cognitive_work_receipts, on.cognitive_work_receipts,
            "performance measurement altered cognitive work receipts at tick {tick}"
        );
        assert_eq!(
            off.learning_hardware_generations,
            vec![1; usize::from(PARITY_POPULATION)],
            "unmeasured learning receipts lost generation-1 hardware provenance at tick {tick}"
        );
        assert_eq!(
            off.learning_hardware_generations, on.learning_hardware_generations,
            "measured learning receipts had mismatched hardware provenance at tick {tick}"
        );
        assert_eq!(
            off.authority_receipt_digests, on.authority_receipt_digests,
            "performance measurement altered GPU authority receipt digests at tick {tick}"
        );
        assert_eq!(
            off.authority_receipts_debug, on.authority_receipts_debug,
            "performance measurement altered GPU authority receipts at tick {tick}"
        );
        assert_eq!(
            off.world_signature, on.world_signature,
            "performance measurement altered authoritative world state at tick {tick}"
        );
    }
}

#[test]
fn disabled_measurement_keeps_all_timings_zero_while_tracking_parallel_counters() {
    let mut fixture = spawn_standard_island_runtime(98_601, 8);
    // Performance measurement defaults to disabled.
    let before = fixture.runtime.performance_metrics();
    assert!(before.all_timing_fields_zero(), "initial checkpoint leaked timings: {before:?}");
    assert!(before.checkpoint_capture_calls > 0);
    assert!(before.checkpoint_snapshot_calls > 0);
    assert!(before.checkpoint_snapshot_bytes > 0);

    for _ in 0..2 {
        let summaries = fixture.runtime.tick().unwrap();
        assert_eq!(summaries.len(), 8);
    }
    let delta = fixture.runtime.performance_metrics().delta_from(before);
    assert!(delta.all_timing_fields_zero(), "disabled measurement must not populate any clock-timed field: {delta:?}");
    assert_eq!(delta.tick_calls, 2);
    assert_eq!(delta.rollback_clone_calls, 2);
    assert_eq!(delta.perception_grounded_organisms, 16);
    assert_eq!(delta.preparation_cpu_organisms, 16);
    assert_eq!(delta.inference_batches, 2);
    assert_eq!(delta.inference_rows, 16);
    assert_eq!(delta.learning_batches, 2);
    assert_eq!(delta.learning_rows, 16);
    assert_eq!(delta.state_reference_hash_calls, 16);
    let parallel_batches = if expects_parallel_workers() { 2 } else { 0 };
    assert_eq!(delta.perception_grounded_parallel_batches, parallel_batches);
    assert_eq!(delta.preparation_cpu_parallel_batches, parallel_batches);
}

#[test]
fn parallel_and_serial_populated_worlds_report_non_zero_perception_and_cpu_metrics_with_parity() {
    if let Some(role) = env::var_os(PARITY_CHILD_ROLE_ENV) {
        let dir = PathBuf::from(env::var_os(PARITY_CHILD_DIR_ENV).expect("missing parity child dir"));
        match role.to_str() {
            Some(PARITY_ROLE_UNMEASURED) => run_unmeasured_parity_child(&dir),
            Some(PARITY_ROLE_MEASURED) => run_measured_parity_child(&dir),
            other => panic!("unexpected {PARITY_CHILD_ROLE_ENV}={other:?}"),
        }
        return;
    }

    let multi_core = expects_parallel_workers();

    // 1. Deterministic parity: measurement disabled vs enabled on identical 4-resident Standard2048 islands.
    assert_independent_process_parity();

    // 2. Serial (pop=2, workers=1) vs parallel (pop=8, workers>1) accounting invariants.
    for (seed, population, expect_parallel) in [(98_603, 2_u16, false), (98_604, 8_u16, multi_core)] {
        let mut fixture = spawn_standard_island_runtime(seed, population);
        fixture.runtime.set_performance_measurement_enabled(true);
        let before = fixture.runtime.performance_metrics();
        let ticks = 4_u64;
        for _ in 0..ticks {
            let summaries = fixture.runtime.tick().unwrap();
            assert_eq!(summaries.len(), usize::from(population));
        }
        let delta = fixture.runtime.performance_metrics().delta_from(before);
        let expected_organisms = ticks * u64::from(population);

        assert_eq!(delta.tick_calls, ticks);
        assert_eq!(delta.perception_grounded_organisms, expected_organisms);
        assert_eq!(delta.preparation_cpu_organisms, expected_organisms);
        assert_eq!(delta.perception_grounded_parallel_batches, if expect_parallel { ticks } else { 0 });
        assert_eq!(delta.preparation_cpu_parallel_batches, if expect_parallel { ticks } else { 0 });

        // Primary audit regression assertions: grounded perception and CPU preparation timings are non-zero.
        assert!(delta.perception_visibility_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.candidate_enumeration_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.perception_terrain_vision_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_grounded_perception_wall_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_cpu_wall_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_episodic_retrieval_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_attention_context_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_topology_concept_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.preparation_gpu_upload_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.rollback_clone_wall_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.rollback_world_clone_task_ns > 0, "pop={population}: {delta:?}");
        assert!(delta.rollback_residents_clone_task_ns > 0, "pop={population}: {delta:?}");

        // No double counts in wall-time decompositions or leaf stages.
        assert!(
            delta.measured_preparation_wall_ns() <= delta.perception_sleep_preparation_wall_ns,
            "pop={population} preparation wall substages exceeded parent: {} > {}",
            delta.measured_preparation_wall_ns(),
            delta.perception_sleep_preparation_wall_ns
        );
        assert!(
            delta.measured_top_level_tick_wall_ns() <= delta.tick_wall_ns,
            "pop={population} top-level tick wall stages exceeded tick_wall_ns: {} > {}",
            delta.measured_top_level_tick_wall_ns(),
            delta.tick_wall_ns
        );
        assert!(
            delta.episodic_retrieval_leaf_task_sum_ns() <= delta.preparation_episodic_retrieval_task_ns,
            "pop={population} episodic leaves exceeded parent"
        );
        assert!(
            delta.topology_concept_leaf_task_sum_ns() <= delta.preparation_topology_concept_task_ns,
            "pop={population} topology leaves exceeded parent"
        );
        // Ordinary gameplay runs approximate cognition with a single recall pass (no routed_recall double count).
        assert_eq!(delta.preparation_routed_recall_task_ns, 0, "pop={population} routed_recall double-counted");
        assert_eq!(delta.preparation_baseline_recall_task_ns, delta.preparation_episodic_retrieval_task_ns);
        assert!(delta.sidecar_overlapped_with_learning_wall_ns <= delta.learning_transaction_wall_ns);
        assert!(delta.perception_index_wall_ns <= delta.tick_preamble_wall_ns);
        assert!(delta.world_ecology_wall_ns <= delta.world_authority_advance_wall_ns);
        assert!(delta.state_reference_hash_wall_ns <= delta.cognitive_authority_seal_wall_ns);

        if !expect_parallel {
            assert!(
                delta.grounded_perception_substage_task_sum_ns() <= delta.preparation_grounded_perception_wall_ns,
                "serial grounded perception task sum exceeded enclosing wall time"
            );
            assert!(
                delta.cpu_preparation_substage_task_sum_ns() <= delta.preparation_cpu_wall_ns,
                "serial CPU preparation task sum exceeded enclosing wall time"
            );
        }

        let summary = delta.timing_summary_json();
        eprintln!(
            "population={population} ticks={ticks} parallel_batches={} perception_wall_ns={} perception_tasks_ns={} cpu_wall_ns={} cpu_tasks_ns={}",
            delta.perception_grounded_parallel_batches,
            delta.preparation_grounded_perception_wall_ns,
            delta.grounded_perception_substage_task_sum_ns(),
            delta.preparation_cpu_wall_ns,
            delta.cpu_preparation_substage_task_sum_ns()
        );
        assert_eq!(
            summary["preparation_task_durations"]["grounded_perception"]["organisms"].as_u64(),
            Some(expected_organisms)
        );
        assert_eq!(
            summary["preparation_task_durations"]["grounded_perception"]["terrain_vision_task_ns"].as_u64(),
            Some(delta.perception_terrain_vision_task_ns)
        );
        assert_eq!(
            summary["preparation_substages"]["cpu_preparation_wall_ns"].as_u64(),
            Some(delta.preparation_cpu_wall_ns)
        );
    }
}
