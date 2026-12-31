//! Real-hardware learning and candidate-conditioned memory checks for the production GPU loop.
#![cfg(feature = "gpu-tests")]

use alife_core::{BrainScaleTier, OrganismId, Vec3f};
use alife_game_app::{GpuLiveBrainRuntime, LiveBrainCausalStage};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_world::HeadlessScenarioBuilder;

#[test]
fn live_loop_observes_sealed_patches_even_when_learning_must_retry() {
    let organism_id = OrganismId(1);
    for (seed, nutrition, reject) in [(9_301, 0.8, false), (9_304, 1.0, true)] {
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU adapter");
        let mut world = HeadlessScenarioBuilder::new(seed)
            .agent("learner", organism_id, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), nutrition)
            .build()
            .unwrap();
        let entries: Vec<_> = world.organism_entity_ids().into_iter().map(|(o, e)| (o, e, seed ^ o.raw())).collect();
        super::support::register_founders(&mut world, &entries, BrainScaleTier::Nano512);
        let mut runtime = GpuLiveBrainRuntime::new(backend, world, seed, BrainScaleTier::Nano512).unwrap();
        if reject {
            runtime.force_learning_rejections_for_test(1);
        }
        let summaries = runtime.tick().unwrap();
        let summary = &summaries[0];
        assert!(summary.patch_sealed);
        assert_eq!((summary.memory_updates, summary.topology_updates), (1, 1));
        if !reject {
            let patch = &runtime.sealed_patches()[0];
            let learning = runtime.last_learning_receipts()[0];
            let recall = &runtime.last_memory_recall_receipts()[0];
            let update = runtime.last_memory_update_receipts()[0];
            let topology = runtime.last_topology_observations()[0].receipt().unwrap();
            assert_eq!((recall.organism_id_raw, recall.input_generation, recall.bank_digest), (1, 0, [1, 0, 0, 1]));
            assert!(recall.runtime_approximate && recall.candidates.is_empty());
            assert_eq!(
                (update.organism_id_raw, update.sealed_sequence_id, update.input_generation, update.output_generation),
                (1, patch.header().sequence_id, recall.input_generation, recall.input_generation + 1)
            );
            assert_eq!((summary.learning_updates, learning.sequence_id), (1, patch.header().sequence_id));
            assert_eq!((topology.sealed_sequence_id, topology.organism_id_raw), (patch.header().sequence_id, 1));
            assert!(patch.decision().episodic_key().is_some());
            use LiveBrainCausalStage::*;
            assert_eq!(
                summary.causal_stages,
                vec![
                    EvaluateSleep,
                    AdvanceSleep,
                    GatherSensory,
                    RecallMemory,
                    GpuBrainTick,
                    ExecuteAction,
                    MeasureOutcome,
                    SealPatch,
                    ApplyLearning,
                    ObserveMemory,
                    ObserveTopology,
                    UpdateLogs,
                ]
            );
            let telemetry = runtime.authority_telemetry();
            assert_eq!((telemetry.learning_updates, telemetry.last_learning_delta), (1, learning.max_abs_delta));
            runtime.tick().unwrap();
            assert_eq!(runtime.last_memory_recall_receipts()[0].input_generation, 1);
            continue;
        }
        assert_eq!((summary.learning_updates, summary.sealed_patch_count), (0, 1));
        assert!(runtime.sealed_patches().is_empty(), "uncommitted learning entered replay");
        assert_eq!((runtime.last_memory_update_receipts().len(), runtime.last_topology_observations().len()), (1, 1));
        assert!(runtime.last_topology_observations()[0].was_observed());
        assert_eq!(runtime.last_post_seal_learning_failures().len(), 1);
        assert!(runtime.last_post_seal_learning_failures()[0].retained_for_recovery);
        let retained = runtime.retained_learning_recovery(organism_id).expect("sealed learning transaction retained");
        assert_eq!((retained.attempts, Some(retained.sequence_id.raw())), (0, summary.patch_sequence_id));

        let second = runtime.tick().unwrap();
        assert!(runtime.retained_learning_recovery(organism_id).is_none());
        assert_eq!(runtime.sealed_patches().len(), 2);
        assert_eq!(retained.sequence_id, runtime.sealed_patches()[0].header().sequence_id);
        assert_eq!((runtime.last_memory_update_receipts().len(), runtime.last_learning_receipts().len()), (1, 2));
        assert_eq!(
            (second[0].learning_updates, second[0].memory_updates, second[0].topology_updates),
            (1, 1, u32::from(runtime.last_topology_observations()[0].was_observed()))
        );
    }
}
