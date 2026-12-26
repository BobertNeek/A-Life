#![cfg(feature = "gpu-tests")]

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use alife_core::BrainScaleTier;
use alife_game_app::{create_canonical_new_game_runtime, CanonicalNewGameLaunchRequest, GpuLiveBrainRuntime};
use alife_world::{AssetManifest, RuntimeConfig};

static NONCE: AtomicU64 = AtomicU64::new(1);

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

fn spawn_standard_island_runtime(seed: u64, population: u16) -> TempRuntimeFixture {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let seq = NONCE.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("alife-perc-metrics-{}-{stamp}-{seq}", std::process::id()));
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
    let multi_core = expects_parallel_workers();

    // 1. Deterministic parity: measurement disabled vs enabled on identical 4-resident Standard2048 islands.
    let mut unmeasured = spawn_standard_island_runtime(98_602, 4);
    let mut measured = spawn_standard_island_runtime(98_602, 4);
    measured.runtime.set_performance_measurement_enabled(true);
    let measured_before = measured.runtime.performance_metrics();
    for tick in 1..=3 {
        let s_off = unmeasured.runtime.tick().unwrap();
        // The previous hardware duration is authenticated in the pressure
        // receipt even when production_v2 makes no scheduling decision from
        // it. Feed identical evidence to both runs before comparing digests.
        let decisions = unmeasured.runtime.last_throttle_decisions();
        assert_eq!(decisions.len(), 4);
        let samples = decisions.iter().map(|d| d.pressure).collect();
        let s_on = measured.runtime.tick_with_recorded_pressure_for_test(samples).unwrap();
        assert_eq!(s_off, s_on, "performance measurement altered live tick summaries at tick {tick}");
        assert_eq!(decisions, measured.runtime.last_throttle_decisions());
        assert_eq!(unmeasured.runtime.last_cognitive_work_receipts(), measured.runtime.last_cognitive_work_receipts());
        assert_eq!(
            unmeasured.runtime.world_snapshot().canonical_signature_digest().unwrap(),
            measured.runtime.world_snapshot().canonical_signature_digest().unwrap(),
            "performance measurement altered authoritative world state at tick {tick}"
        );
    }
    assert!(unmeasured.runtime.performance_metrics().all_timing_fields_zero());
    let delta4 = measured.runtime.performance_metrics().delta_from(measured_before);
    assert_eq!(delta4.tick_calls, 3);
    assert_eq!(delta4.perception_grounded_organisms, 12);
    assert_eq!(delta4.preparation_cpu_organisms, 12);
    let parallel_batches = if multi_core { 3 } else { 0 };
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
    drop((unmeasured, measured));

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
