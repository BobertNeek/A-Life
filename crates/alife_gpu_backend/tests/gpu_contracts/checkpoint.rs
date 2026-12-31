//! Real-hardware exact checkpoint/restore acceptance for the GPU-authoritative brain.
#![cfg(feature = "gpu-tests")]

use std::collections::BTreeSet;

use crate::support;

use alife_core::{BodyEventDelta, ConsolidationIntent, Tick};
use alife_gpu_backend::{
    GpuBrainBatchRestoreItem, GpuBrainRestoreRequest, GpuClosedLoopBackend, GpuExactPopulationCapturePollV1,
};

use crate::{sealed_reward, sealed_reward_for_development};

fn install_full_recorded_pressure(
    backend: &mut GpuClosedLoopBackend,
    handle: alife_gpu_backend::GpuBrainHandle,
    final_frame: &alife_core::PerceptionFrame,
    snapshot_tick: Tick,
    prior: Option<&alife_gpu_backend::GpuClosedLoopTick>,
) {
    let activity = backend.snapshot_activity_state(handle).unwrap();
    let checkpoint = backend.snapshot_brain(handle, snapshot_tick).unwrap().into_parts();
    let pressure = alife_core::GpuPressureSample::try_new(
        backend.activity_policy(),
        alife_core::GpuPressureSampleInput {
            identity: alife_core::BrainDispatchIdentity {
                organism_id_raw: handle.organism_id().raw(),
                tick: final_frame.tick().raw(),
                class_id_raw: handle.class_id().raw(),
                handle_slot: handle.slot(),
                handle_generation: handle.generation(),
                sequence_cursor: activity.next_sequence_cursor,
                dispatch_generation: checkpoint.logical_dispatch_generation + 1,
                frame_digest: final_frame.frame_digest().0,
            },
            source_dispatch_generation: prior.map_or(0, |tick| tick.dispatch_generation),
            source_frame_digest: prior.map_or([0; 4], |tick| tick.frame_digest.0),
            completed_gpu_time_ns: 0,
            queue_depth: 0,
            logical_heap_used: backend.admission_receipt().logical_committed_bytes,
            logical_heap_capacity: backend.runtime_budget().logical_neural_heap_budget_bytes,
            brain_atp_remaining_q16: activity.brain_atp_q16,
            brain_atp_capacity_q16: alife_core::BRAIN_ATP_Q16_MAX,
        },
    )
    .unwrap();
    backend.install_recorded_pressure_replay(vec![pressure]).unwrap();
}

fn assert_pending_checkpoint_roundtrip() {
    let organism = alife_core::OrganismId(71_001);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let mut source = GpuClosedLoopBackend::new_test_session().unwrap();
    let physiology = support::test_physiology(71_001, &phenotype).unwrap();
    let source_handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &frame).unwrap();
    let snapshot = source.snapshot_brain(source_handle, Tick::new(4_000)).unwrap();
    let checkpoint_digest = snapshot.canonical_digest();
    let compact = source.compact_checkpoint_authority(source_handle).unwrap();
    let mut capture_ticket = source.submit_exact_population_capture(Tick::new(4_000), 1, &[source_handle]).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let capture = loop {
        match source.poll_exact_population_capture(&mut capture_ticket).unwrap() {
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            _ => panic!("pending checkpoint capture failed or exceeded its poll deadline"),
        }
    };
    assert_eq!(capture.rows()[0].compact_checkpoint_authority().unwrap(), compact);

    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let receipt = restored
        .restore_brain(organism, phenotype.clone(), GpuBrainRestoreRequest::try_new(snapshot).unwrap())
        .unwrap();
    assert_eq!(receipt.checkpoint_digest, checkpoint_digest);
    let restored_snapshot = restored.snapshot_brain(receipt.handle, Tick::new(4_000)).unwrap();
    assert_eq!(restored_snapshot.canonical_digest(), checkpoint_digest);

    let pending = receipt.pending_eligibility.expect("pending checkpoint must mint a new-process receipt");
    let identity = *pending.identity();
    restored.discard_pending_eligibility(receipt.handle, &identity).unwrap();
    assert!(restored.discard_pending_eligibility(receipt.handle, &identity).is_err());

    let next_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        4_001,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (_, next_tick) =
        support::tick_with_receptors(&mut restored, receipt.handle, &phenotype, &physiology, &next_frame).unwrap();
    assert_eq!(next_tick.handle, receipt.handle);
}

fn assert_learned_checkpoint_roundtrip() {
    let organism = alife_core::OrganismId(71_002);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut source = GpuClosedLoopBackend::new_test_session().unwrap();
    let physiology = support::test_physiology(71_002, &phenotype).unwrap();
    let source_handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let learning_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        5_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (learning_frame, learning_tick) =
        support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &learning_frame).unwrap();
    let (learning_patch, learning_receptors) = sealed_reward(
        source_handle,
        &phenotype,
        &physiology,
        &learning_frame,
        &learning_tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    source.apply_sealed_outcome(source_handle, &learning_patch, &learning_receptors).unwrap();

    let snapshot = source.snapshot_brain(source_handle, Tick::new(5_001)).unwrap();
    let digest = snapshot.canonical_digest();
    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let restore = restored
        .restore_brain(organism, phenotype.clone(), GpuBrainRestoreRequest::try_new(snapshot).unwrap())
        .unwrap();
    assert_eq!(restore.checkpoint_digest, digest);
    assert!(restore.pending_eligibility.is_none());

    let probe = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        5_002,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (final_probe, _) = support::empty_recall(&probe);
    install_full_recorded_pressure(&mut source, source_handle, &final_probe, Tick::new(5_001), Some(&learning_tick));
    install_full_recorded_pressure(&mut restored, restore.handle, &final_probe, Tick::new(5_001), None);
    let (source_probe, source_tick) =
        support::tick_with_receptors(&mut source, source_handle, &phenotype, &physiology, &probe).unwrap();
    let (probe, restored_tick) =
        support::tick_with_receptors(&mut restored, restore.handle, &phenotype, &physiology, &probe).unwrap();
    assert_eq!(source_probe.frame_digest(), final_probe.frame_digest());
    assert_eq!(probe.frame_digest(), final_probe.frame_digest());
    assert_eq!(source_tick.throttle.level, alife_core::NeuralThrottleLevel::Full);
    assert_eq!(restored_tick.throttle.level, source_tick.throttle.level);
    assert_eq!(restored_tick.throttle.microsteps, source_tick.throttle.microsteps);
    assert_eq!(restored_tick.throttle.enabled_route_ids, source_tick.throttle.enabled_route_ids);
    for tick in [&source_tick, &restored_tick] {
        assert_eq!(tick.pressure.completed_gpu_time_ns, 0);
        assert_eq!(tick.pressure.queue_depth, 0);
    }
    assert_eq!(source_tick.selection.candidate_index, restored_tick.selection.candidate_index);
    assert_eq!(source_tick.selection.logit.to_bits(), restored_tick.selection.logit.to_bits());

    let (duplicate, duplicate_receptors) = sealed_reward(
        restore.handle,
        &phenotype,
        &physiology,
        &probe,
        &restored_tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    assert!(restored.apply_sealed_outcome(restore.handle, &duplicate, &duplicate_receptors).is_err());
}

fn assert_completed_sleep_staging_restore() {
    let organism = alife_core::OrganismId(71_003);
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let mut source = GpuClosedLoopBackend::new_test_session().unwrap();
    let physiology = support::test_physiology(71_003, &phenotype).unwrap();
    let handle = source.insert_brain(organism, phenotype.clone()).unwrap();
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        6_000,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (frame, tick) = support::tick_with_receptors(&mut source, handle, &phenotype, &physiology, &frame).unwrap();
    let (patch, receptors) = sealed_reward(
        handle,
        &phenotype,
        &physiology,
        &frame,
        &tick,
        1,
        BodyEventDelta { nutrition: 1.0, ..BodyEventDelta::zero() },
    );
    source.apply_sealed_outcome(handle, &patch, &receptors).unwrap();
    let replay = source.build_sleep_replay_batch(handle).unwrap();
    let request = source.prepare_sleep_consolidation(handle, ConsolidationIntent { cycle_id: 1 }, &replay).unwrap();
    let job = source.submit_sleep_consolidation(handle, &request, &replay).unwrap();
    let staged = source.poll_sleep_consolidation(handle, job).unwrap().unwrap();
    let completed_parts = source.snapshot_completed_sleep_staging(handle, &request, &staged.staged).unwrap();
    let snapshot = source.snapshot_brain(handle, Tick::new(6_001)).unwrap();

    let mut restored = GpuClosedLoopBackend::new_test_session().unwrap();
    let restore = restored
        .restore_brain(organism, phenotype.clone(), GpuBrainRestoreRequest::try_new(snapshot).unwrap())
        .unwrap();
    let restored_staging = restored
        .restore_completed_sleep_staging(restore.handle, &request, &replay, &staged.staged, completed_parts.clone())
        .unwrap();
    assert_eq!(restored_staging.staged, staged.staged);
    let paused = restored.snapshot_completed_sleep_staging(restore.handle, &request, &staged.staged).unwrap();
    assert_eq!(paused, completed_parts);
    assert_eq!(restored.build_sleep_replay_batch(restore.handle).unwrap(), replay);
    let mut other_request = request;
    other_request.input_digest[0] ^= 1;
    assert!(restored.snapshot_completed_sleep_staging(restore.handle, &other_request, &staged.staged).is_err());

    let first = restored.commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged).unwrap();
    let second = restored.commit_sleep_consolidation(restore.handle, &request, &restored_staging.staged).unwrap();
    assert_eq!(first.commit_digest, second.commit_digest);
    assert_eq!(first.output_generation, request.expected_output_generation);
    assert_eq!(first.generation_swaps, 1);
}

#[test]
fn checkpoint_roundtrips_preserve_pending_learned_and_completed_sleep_state() {
    assert_pending_checkpoint_roundtrip();
    assert_learned_checkpoint_roundtrip();
    assert_completed_sleep_staging_restore();
}

#[test]
fn exact_population_capture_is_one_nonblocking_identity_bound_gpu_transaction() {
    let phenotype = support::controlled_learning_n512_phenotype(1.0);
    let organisms = [alife_core::OrganismId(5_105), alife_core::OrganismId(5_106)];
    let mut backend = GpuClosedLoopBackend::new_test_session().unwrap();
    println!(
        "PHASE31_GPU_ADAPTER={} BACKEND={:?}",
        backend.hardware_receipt().adapter_name,
        backend.hardware_receipt().backend_api
    );
    let handles = organisms.map(|organism| backend.insert_brain(organism, phenotype.clone()).unwrap());
    let submissions_before_rejection = backend.exact_population_capture_metrics().gpu_copy_submissions;
    let mut foreign_backend = GpuClosedLoopBackend::new_test_session().unwrap();
    let foreign = foreign_backend.insert_brain(alife_core::OrganismId(71_103), phenotype.clone()).unwrap();
    assert!(backend.submit_exact_population_capture(Tick::new(100), 1, &[foreign]).is_err());
    let stale = backend.insert_brain(alife_core::OrganismId(71_104), phenotype).unwrap();
    backend.remove_brain(stale).unwrap();
    assert!(backend.submit_exact_population_capture(Tick::new(100), 1, &[stale]).is_err());
    assert!(backend.submit_exact_population_capture(Tick::new(100), 1, &handles[..1]).is_err());
    assert_eq!(
        backend.exact_population_capture_metrics().gpu_copy_submissions,
        submissions_before_rejection,
        "foreign and stale identity must fail before GPU submission"
    );

    let mut tick_t = backend.submit_exact_population_capture(Tick::new(100), 1, &handles).unwrap();
    assert_eq!(tick_t.capture_transaction_generation(), 1);
    assert_ne!(tick_t.population_set_digest(), [0; 4]);
    assert_eq!(tick_t.gpu_copy_submissions(), 1);
    assert_eq!(tick_t.map_operations(), 1);
    assert!(tick_t.staging_bytes() > 0);

    // The later topology upload is queued after the capture copy. It may
    // advance the live resident before mapping completes, but cannot change
    // the already ordered tick-T bytes.
    backend.set_v11_dendritic_branches(handles[0], alife_core::DendriticBranchSet::default()).unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let captured_t = loop {
        match backend.poll_exact_population_capture(&mut tick_t).unwrap() {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("tick-T exact population capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Failed(failure) => {
                panic!("tick-T exact population capture failed: {failure:?}")
            }
        }
    };
    assert_eq!(captured_t.checkpoint_tick(), Tick::new(100));
    assert_eq!(captured_t.capture_transaction_generation(), 1);
    assert_eq!(captured_t.population_set_digest(), tick_t.population_set_digest());
    assert_eq!(captured_t.rows().len(), handles.len());
    for (row, handle) in captured_t.rows().iter().zip(handles) {
        assert_eq!(row.identity().organism_id, handle.organism_id());
        assert_eq!(row.identity().class_id, handle.class_id());
        assert_eq!(row.identity().slot, handle.slot());
        assert_eq!(row.identity().slot_generation, handle.generation());
        assert_eq!(row.identity().phenotype_hash, handle.phenotype_hash());
        assert!(row.identity().graph_epoch > 0);
        assert!(row.identity().logical_dispatch_generation > 0);
        assert!(row.identity().active_activation_side <= 1);
        assert!(row.identity().active_weight_generation > 0);
        assert!(row.identity().active_weight_bank <= 1);
        assert!(row.identity().active_eligibility_generation > 0);
        assert!(row.identity().active_eligibility_bank <= 1);
        assert!(row.identity().replay_journal_generation > 0);
        assert!(row.identity().transaction_generation > 0);
        assert_eq!(row.identity().activity_sequence_cursor, 1);
        assert!(row.identity().last_throttle.is_none());
        assert!(row.identity().last_work.is_none());
        assert!(!row.immutable_plan_bytes().is_empty());
        assert!(!row.immutable_weight_bytes().is_empty());
        assert!(!row.mutable_state_bytes().is_empty());
    }

    let mut after_advance = backend.submit_exact_population_capture(Tick::new(101), 2, &handles).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let captured_after = loop {
        match backend.poll_exact_population_capture(&mut after_advance).unwrap() {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("post-advance exact population capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(capture) => break capture,
            GpuExactPopulationCapturePollV1::Failed(failure) => {
                panic!("post-advance exact population capture failed: {failure:?}")
            }
        }
    };
    assert_ne!(
        captured_t.rows()[0].immutable_plan_bytes(),
        captured_after.rows()[0].immutable_plan_bytes(),
        "the first capture must retain immutable tick-T bytes after live advance"
    );
    assert_ne!(
        captured_t.rows()[0].identity().v11,
        captured_after.rows()[0].identity().v11,
        "the capture identity must bind the graph state paired with the copied plan"
    );
    assert_eq!(captured_t.rows()[1], captured_after.rows()[1]);
    assert_eq!(tick_t.retained_staging_bytes(), 0);
    assert_eq!(after_advance.retained_staging_bytes(), 0);

    let released_before_failure = backend.exact_population_capture_metrics().released_staging_bytes;
    let mut forced_failure = backend.submit_exact_population_capture(Tick::new(101), 3, &handles).unwrap();
    let forced_bytes = forced_failure.staging_bytes();
    forced_failure.force_decode_identity_failure_for_test();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let failure = loop {
        match backend.poll_exact_population_capture(&mut forced_failure).unwrap() {
            GpuExactPopulationCapturePollV1::Pending if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            GpuExactPopulationCapturePollV1::Pending => {
                panic!("forced-failure capture exceeded the bounded poll deadline")
            }
            GpuExactPopulationCapturePollV1::Ready(_) => {
                panic!("forced identity mismatch unexpectedly completed")
            }
            GpuExactPopulationCapturePollV1::Failed(failure) => break failure,
        }
    };
    assert_eq!(failure.stage, alife_gpu_backend::GpuExactPopulationCaptureFailureStageV1::DecodeIdentity);
    assert_eq!(forced_failure.retained_staging_bytes(), 0);
    assert_eq!(
        backend.exact_population_capture_metrics().released_staging_bytes,
        released_before_failure + forced_bytes
    );
    assert!(matches!(
        backend
            .poll_exact_population_capture(&mut forced_failure)
            .unwrap(),
        GpuExactPopulationCapturePollV1::Failed(repeated) if repeated == failure
    ));
    assert_eq!(
        backend.exact_population_capture_metrics().released_staging_bytes,
        released_before_failure + forced_bytes,
        "terminal failure polling must not release or account staging twice"
    );
}

struct Standard2048Fixture {
    organism_id: alife_core::OrganismId,
    inputs: alife_core::PhenotypeCompilerInputs,
    brain: alife_core::BrainPhenotype,
    physiology: alife_core::CreaturePhenotype,
}

fn production_standard2048_residents() -> [Standard2048Fixture; 4] {
    use alife_core::{
        dendritic::InheritedNeuralWiring, BrainCapacityClass, CreatureGenome, DevelopmentState,
        FoundationGeneticIdentity, NormalizedScalar, OrganismId, PhenotypeCompiler, PhenotypeCompilerInputs,
        SensorProfile,
    };

    let capacity = BrainCapacityClass::production_for_id(BrainCapacityClass::N2048_ID).unwrap();
    let base: PhenotypeCompilerInputs =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/compiler-inputs.json"))
            .unwrap();
    let donor_raw: CreatureGenome =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/donor-genome.json"))
            .unwrap();
    let wiring: InheritedNeuralWiring =
        serde_json::from_slice(include_bytes!("../../../../assets/founders/standard-n2048-r86/inherited-wiring.json"))
            .unwrap();
    assert_eq!(wiring.dendritic_branches.branches().len(), 512);
    assert_eq!(wiring.vnext_sparse_edges.len(), 18);
    let r86_asset = base.n2048_candidate_asset().unwrap().clone();

    let mut donor = donor_raw.clone();
    donor.brain.construction.n2048_germline_branches = Some(512);
    donor.brain.construction.inherited_wiring = Some(wiring.clone().into());
    let donor_physiology = donor.bind_newborn_foundation().unwrap().express().unwrap();
    let donor_inputs = PhenotypeCompilerInputs::try_new_with_n2048_candidate(
        donor_physiology.brain_genome.clone(),
        &capacity,
        base.development().clone(),
        base.sensor_profile(),
        r86_asset.clone(),
    )
    .unwrap();
    let donor_brain = PhenotypeCompiler::compile_validated(&donor_inputs, &capacity).unwrap();
    assert_eq!(donor_brain.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
    assert_eq!(donor_brain.synapses().len(), 32_768);
    let r0 = Standard2048Fixture {
        organism_id: OrganismId(72_001),
        inputs: donor_inputs,
        brain: donor_brain,
        physiology: donor_physiology,
    };

    let build_r86_founder = |organism_raw: u64, founder_seed: u64| -> Standard2048Fixture {
        let mut founder = CreatureGenome::early_mammal_founder(founder_seed, donor_raw.foundation)
            .unwrap()
            .with_n2048_foundation_candidate(r86_asset.clone())
            .unwrap();
        founder.n2048_sensor_layout_seed = Some(base.genome().seeds.sensor_layout_seed);
        founder.brain = donor_raw.brain.clone();
        founder.body.sensory_acuity = donor_raw.body.sensory_acuity;
        founder.predisposition.reflex_strength = donor_raw.predisposition.reflex_strength;
        founder.predisposition.food_attraction = donor_raw.predisposition.food_attraction;
        founder.predisposition.hazard_aversion = donor_raw.predisposition.hazard_aversion;
        if (donor_raw.conception_seed ^ founder.conception_seed) & 1 != 0 {
            let construction = &mut founder.brain.construction;
            std::mem::swap(&mut construction.maternal_architecture, &mut construction.paternal_architecture);
            std::mem::swap(&mut construction.maternal_learning, &mut construction.paternal_learning);
        }
        founder.brain.construction.n2048_germline_branches = Some(512);
        founder.brain.construction.inherited_wiring = Some(wiring.clone().into());
        let founder = founder.bind_newborn_foundation().unwrap();
        let physiology = founder.express().unwrap();
        let development = DevelopmentState::new(founder.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let asset = founder.n2048_foundation_candidate.clone().unwrap();
        let (brain, inputs) =
            PhenotypeCompiler::compile_n2048_foundation_candidate(physiology.brain_genome.clone(), development, asset)
                .unwrap();
        assert_eq!(brain.brain_class_id(), BrainCapacityClass::N2048_ID);
        assert_eq!(brain.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
        assert_eq!(brain.synapses().len(), 32_768);
        Standard2048Fixture { organism_id: OrganismId(organism_raw), inputs, brain, physiology }
    };
    let r1 = build_r86_founder(72_002, 72_002);
    let r2 = build_r86_founder(72_003, 72_003);

    // Fourth resident uses a distinct procedural Standard2048 genotype so immutable
    // weights, synapse layout, and canonical V11 wiring also vary across slots.
    let foundation3 = FoundationGeneticIdentity::new(72_004, 1, 1, capacity.id()).unwrap();
    let physiology3 = CreatureGenome::early_mammal_founder(72_004, foundation3).unwrap().express().unwrap();
    let development3 =
        DevelopmentState::new(physiology3.source_genome_id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
    let inputs3 = PhenotypeCompilerInputs::try_new(
        physiology3.brain_genome.clone(),
        &capacity,
        development3,
        SensorProfile::GroundedTerrainVisionV1,
    )
    .unwrap();
    let brain3 = PhenotypeCompiler::compile_validated(&inputs3, &capacity).unwrap();
    assert_eq!(brain3.brain_class_id(), BrainCapacityClass::N2048_ID);
    assert_eq!(brain3.sensor_profile(), SensorProfile::GroundedTerrainVisionV1);
    let r3 = Standard2048Fixture {
        organism_id: OrganismId(72_004),
        inputs: inputs3,
        brain: brain3,
        physiology: physiology3,
    };

    let residents = [r0, r1, r2, r3];
    let unique_hashes: BTreeSet<[u64; 4]> =
        residents.iter().map(|resident| resident.brain.phenotype_hash().0).collect();
    assert_eq!(unique_hashes.len(), 4, "every batched Standard2048 resident must have a distinct phenotype hash");
    residents
}

fn standard2048_terrain_frame(id: alife_core::OrganismId, tick_raw: u64) -> alife_core::PerceptionFrame {
    use alife_core::{
        ActionCandidate, ActionKind, ActionTarget, BodySnapshot, CandidateActionFamily, CandidateFeatureVector,
        CandidateObservationRef, Confidence, DurationTicks, HomeostaticSnapshot, NormalizedScalar, PerceptionFrame,
        Pose, SensorProfile, SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Vec3f,
        Velocity,
    };

    let tick = Tick::new(tick_raw);
    let profile = SensorProfile::GroundedTerrainVisionV1;
    let mut channels = SensoryChannels::ZERO;
    channels.auditory_acoustic[0] = 0.5;
    channels.novelty_signal = NormalizedScalar::new(0.6).unwrap();
    let candidates = [
        (ActionKind::Idle, CandidateActionFamily::Idle),
        (ActionKind::Move, CandidateActionFamily::Approach),
        (ActionKind::Interact, CandidateActionFamily::Contact),
        (ActionKind::Rest, CandidateActionFamily::Rest),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (kind, family))| {
        ActionCandidate::new(
            index as u16,
            kind.canonical_id(),
            kind,
            family,
            CandidateObservationRef::None,
            ActionTarget::NONE,
            CandidateFeatureVector::zero().with_intrinsic_action_basis(kind),
            Confidence::new(1.0).unwrap(),
            NormalizedScalar::ZERO,
            DurationTicks::new(1),
            DurationTicks::new(1),
        )
        .unwrap()
    })
    .collect();
    PerceptionFrame::new(
        id,
        tick,
        profile,
        SensorySnapshot::new(id, tick, Vec3f::ZERO, channels, Default::default()).unwrap(),
        BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
        HomeostaticSnapshot::baseline(tick),
        candidates,
        SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
        Vec::new(),
    )
    .unwrap()
}

fn install_full_recorded_pressures_for_batch(
    backend: &mut GpuClosedLoopBackend,
    rows: &[(alife_gpu_backend::GpuBrainHandle, &alife_core::PerceptionFrame)],
    dispatch_generation: u64,
) {
    let logical_heap_used = backend.admission_receipt().logical_committed_bytes;
    let logical_heap_capacity = backend.runtime_budget().logical_neural_heap_budget_bytes;
    let pressures = rows
        .iter()
        .map(|(handle, final_frame)| {
            let activity = backend.snapshot_activity_state(*handle).unwrap();
            let prior = activity.pressure;
            alife_core::GpuPressureSample::try_new(
                backend.activity_policy(),
                alife_core::GpuPressureSampleInput {
                    identity: alife_core::BrainDispatchIdentity {
                        organism_id_raw: handle.organism_id().raw(),
                        tick: final_frame.tick().raw(),
                        class_id_raw: handle.class_id().raw(),
                        handle_slot: handle.slot(),
                        handle_generation: handle.generation(),
                        sequence_cursor: activity.next_sequence_cursor,
                        dispatch_generation,
                        frame_digest: final_frame.frame_digest().0,
                    },
                    source_dispatch_generation: prior.map_or(0, |pressure| pressure.dispatch_generation),
                    source_frame_digest: prior.map_or([0; 4], |pressure| pressure.frame_digest),
                    completed_gpu_time_ns: 0,
                    queue_depth: 0,
                    logical_heap_used,
                    logical_heap_capacity,
                    brain_atp_remaining_q16: activity.brain_atp_q16,
                    brain_atp_capacity_q16: alife_core::BRAIN_ATP_Q16_MAX,
                },
            )
            .unwrap()
        })
        .collect();
    backend.install_recorded_pressure_replay(pressures).unwrap();
}

