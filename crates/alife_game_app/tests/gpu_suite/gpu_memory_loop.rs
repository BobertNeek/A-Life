//! Real-hardware learning and candidate-conditioned memory checks for the production GPU loop.
#![cfg(feature = "gpu-tests")]

use alife_core::{
    BiochemistryState, BrainCapacityClass, BrainScaleTier, CreatureGenome, FoundationGeneticIdentity,
    FoundationWeightAsset, OrganismId, SensorProfile, Tick, Vec3f,
};
use alife_game_app::{GpuLiveBrainRuntime, LiveBrainCausalStage};
use alife_gpu_backend::GpuClosedLoopBackend;
use alife_world::{HeadlessScenarioBuilder, HeadlessWorld, WorldOrganismRecord};

pub(super) fn registered_runtime(
    backend: GpuClosedLoopBackend,
    mut world: HeadlessWorld,
    seed: u64,
) -> GpuLiveBrainRuntime {
    let asset = FoundationWeightAsset::builtin_nano512_v1(SensorProfile::GroundedObjectSlotsV1).unwrap();
    let manifest = asset.manifest();
    let foundation = FoundationGeneticIdentity::new(
        manifest.foundation_id().raw(),
        manifest.foundation_version().raw() as u16,
        manifest.compatibility_family_id().raw(),
        BrainCapacityClass::N512_ID,
    )
    .unwrap();
    for (organism_id, entity_id) in world.organism_entity_ids() {
        let genome = CreatureGenome::early_mammal_founder(seed ^ organism_id.raw(), foundation).unwrap();
        let phenotype = genome.express().unwrap();
        let biology = BiochemistryState::new(&phenotype, Tick::ZERO).unwrap();
        world
            .register_organism_record(
                WorldOrganismRecord::new(organism_id, entity_id, genome, phenotype, biology, Tick::ZERO).unwrap(),
            )
            .unwrap();
    }
    GpuLiveBrainRuntime::new(backend, world, seed, BrainScaleTier::Nano512).unwrap()
}

#[test]
fn live_loop_observes_sealed_patches_even_when_learning_must_retry() {
    let organism_id = OrganismId(1);
    for (seed, nutrition, reject) in [(9_301, 0.8, false), (9_304, 1.0, true)] {
        let backend = GpuClosedLoopBackend::new_test_session().expect("required GPU adapter");
        let world = HeadlessScenarioBuilder::new(seed)
            .agent("learner", organism_id, Vec3f::ZERO)
            .food("food", Vec3f::new(1.0, 0.0, 0.0), nutrition)
            .build()
            .unwrap();
        let mut runtime = registered_runtime(backend, world, seed);
        if reject {
            runtime.force_learning_rejections_for_test(1);
        }
        let summaries = runtime.tick().unwrap();
        let summary = &summaries[0];
        assert!(summary.patch_sealed);
        assert_eq!(summary.memory_updates, 1);
        assert_eq!(summary.topology_updates, 1);
        if !reject {
            let patch = &runtime.sealed_patches()[0];
            let learning = runtime.last_learning_receipts()[0];
            let recall = &runtime.last_memory_recall_receipts()[0];
            let update = runtime.last_memory_update_receipts()[0];
            let topology = runtime.last_topology_observations()[0]
                .receipt()
                .expect("sealed patch reaches its organism topology sidecar");

            assert_eq!(recall.organism_id_raw, 1);
            assert_eq!(recall.input_generation, 0);
            assert!(recall.runtime_approximate);
            assert!(recall.candidates.is_empty());
            assert_eq!(recall.bank_digest, [1, 0, 0, 1]);
            assert_eq!(update.organism_id_raw, 1);
            assert_eq!(update.sealed_sequence_id, patch.header().sequence_id);
            assert_eq!(update.input_generation, recall.input_generation);
            assert_eq!(update.output_generation, recall.input_generation + 1);
            assert_eq!(summary.learning_updates, 1);
            assert_eq!(learning.sequence_id, patch.header().sequence_id);
            assert_eq!(topology.sealed_sequence_id, patch.header().sequence_id);
            assert_eq!(topology.organism_id_raw, 1);
            assert!(patch.decision().episodic_key().is_some());
            assert_eq!(
                summary.causal_stages,
                vec![
                    LiveBrainCausalStage::EvaluateSleep,
                    LiveBrainCausalStage::AdvanceSleep,
                    LiveBrainCausalStage::GatherSensory,
                    LiveBrainCausalStage::RecallMemory,
                    LiveBrainCausalStage::GpuBrainTick,
                    LiveBrainCausalStage::ExecuteAction,
                    LiveBrainCausalStage::MeasureOutcome,
                    LiveBrainCausalStage::SealPatch,
                    LiveBrainCausalStage::ApplyLearning,
                    LiveBrainCausalStage::ObserveMemory,
                    LiveBrainCausalStage::ObserveTopology,
                    LiveBrainCausalStage::UpdateLogs,
                ]
            );

            let telemetry = runtime.authority_telemetry();
            assert_eq!(telemetry.learning_updates, 1);
            assert_eq!(telemetry.last_learning_delta, learning.max_abs_delta);

            runtime.tick().unwrap();
            assert_eq!(runtime.last_memory_recall_receipts()[0].input_generation, 1);
            continue;
        }
        assert_eq!(summary.learning_updates, 0);
        assert_eq!(summary.sealed_patch_count, 1);
        assert!(runtime.sealed_patches().is_empty(), "uncommitted learning entered replay");
        assert_eq!(runtime.last_memory_update_receipts().len(), 1);
        assert_eq!(runtime.last_topology_observations().len(), 1);
        assert!(runtime.last_topology_observations()[0].was_observed());
        assert_eq!(runtime.last_post_seal_learning_failures().len(), 1);
        assert!(runtime.last_post_seal_learning_failures()[0].retained_for_recovery);
        let retained = runtime.retained_learning_recovery(organism_id).expect("sealed learning transaction retained");
        assert_eq!(retained.attempts, 0);
        assert_eq!(Some(retained.sequence_id.raw()), summary.patch_sequence_id);

        let second = runtime.tick().unwrap();
        assert!(runtime.retained_learning_recovery(organism_id).is_none());
        assert_eq!(runtime.sealed_patches().len(), 2);
        assert_eq!(retained.sequence_id, runtime.sealed_patches()[0].header().sequence_id);
        assert_eq!(runtime.last_memory_update_receipts().len(), 1);
        assert_eq!(second[0].learning_updates, 1);
        assert_eq!(second[0].memory_updates, 1);
        assert_eq!(second[0].topology_updates, u32::from(runtime.last_topology_observations()[0].was_observed()));
        assert_eq!(runtime.last_learning_receipts().len(), 2);
    }
}
