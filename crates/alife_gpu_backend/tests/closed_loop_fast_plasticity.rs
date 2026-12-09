//! Real-hardware tests for sealed-outcome GPU fast plasticity.
//!
//! These tests apply sealed experience patches through the production GPU path.
#![cfg(feature = "gpu-tests")]

mod support;

use alife_core::{
    AlphaMask, BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, Confidence,
    DecisionSnapshot, DevelopmentState, ExperiencePatch, ExperienceSequenceId, HomeostaticDelta,
    JointMotorCondition, JointPhysicalOutcome, MeasuredPhysiologyTransition, NeuralActionSelection,
    NormalizedScalar, OutcomeCreditPacket, PhenotypeCompiler, PhysicalActionOutcome,
    PhysicalContactKind, PlasticityGenomeParameters, PostActionOutcome, PreActionSnapshot,
    PredictionTargetReceipt, SemanticStateVector, SensorProfile, SignedValence, Tick, Vec3f,
};
use alife_gpu_backend::{GpuClosedLoopBackend, GpuOutcomeCreditRecord};

const GPU_LEARNING_TOLERANCE: f32 = 1.0e-5;

#[test]
fn zero_projected_credit_commits_without_canceling_inherited_strength() {
    let capacity = BrainCapacityClass::n512();
    // Nonzero Oja and learning rates, but a receptor insensitive to this
    // outcome's lanes. This exercises a real sealed-outcome transaction.
    let parameters = PlasticityGenomeParameters::try_new(
        0.95,
        0.01,
        0.001,
        0.25,
        alife_core::PlasticityReceptorProfile::try_new([0.0; 8]).unwrap(),
        -2.0,
        2.0,
        0.5,
        4.0,
        0.5,
    )
    .unwrap();
    let genome = BrainGenome::scaffold(42, capacity.id())
        .with_plasticity_parameters(parameters)
        .unwrap();
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();
    assert!(phenotype
        .plasticity_receptors()
        .iter()
        .any(|row| row.normalization_rate() > 0.0));
    assert!(phenotype
        .synapses()
        .iter()
        .any(|synapse| synapse.genetic_weight() != 0.0));
    let organism = alife_core::OrganismId(4_301);
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
    let physiology = support::test_physiology(organism.raw(), &phenotype).unwrap();
    let before = backend.plasticity_probe_for_test(handle).unwrap();
    for sequence in 1..=4 {
        let source = support::perception_frame_for_profile_at_tick(
            organism.raw(),
            2_000 + sequence * 2,
            SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        );
        let (frame, tick) =
            support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &source)
                .unwrap();
        let (patch, receptors) = sealed_measured_event(
            handle,
            &phenotype,
            &genome,
            &development,
            &physiology,
            &frame,
            &tick,
            sequence,
            nutrition_event(),
        );
        let receipt = backend
            .apply_sealed_outcome(handle, &patch, &receptors)
            .unwrap();
        assert_eq!(receipt.fast_weights_changed, 0);
        assert_eq!(receipt.max_abs_delta, 0.0);
        assert!(backend.pending_eligibility(handle).unwrap().is_none());
        let after = backend.plasticity_probe_for_test(handle).unwrap();
        assert_eq!(after.active_fast, before.active_fast);
        assert_eq!(after.active_lifetime, before.active_lifetime);
    }
}

fn controlled_learning_fixture(
    modulator_sign: f32,
) -> (BrainGenome, DevelopmentState, alife_core::BrainPhenotype) {
    let capacity = BrainCapacityClass::n512();
    let parameters = PlasticityGenomeParameters::try_new_v1(
        0.95,
        1.0,
        0.0,
        0.25,
        modulator_sign,
        -2.0,
        2.0,
        0.5,
        4.0,
        0.5,
    )
    .unwrap();
    let mut genome = BrainGenome::scaffold(42, capacity.id())
        .with_plasticity_parameters(parameters)
        .unwrap();
    genome.alpha_mask = AlphaMask::default_for_projection(NormalizedScalar::new(1.0).unwrap());
    let development =
        DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let phenotype = PhenotypeCompiler::compile(
        &genome,
        &capacity,
        &development,
        SensorProfile::PrivilegedAffordanceV1,
    )
    .unwrap();
    (genome, development, phenotype)
}

#[expect(
    clippy::too_many_arguments,
    reason = "fixture validates independent resident, compiler, physiology, frame, tick, and outcome authorities"
)]
fn sealed_measured_event(
    handle: alife_gpu_backend::GpuBrainHandle,
    brain: &alife_core::BrainPhenotype,
    genome: &BrainGenome,
    development: &DevelopmentState,
    physiology: &alife_core::CreaturePhenotype,
    frame: &alife_core::PerceptionFrame,
    tick: &alife_gpu_backend::GpuClosedLoopTick,
    sequence_raw: u64,
    body_event: BodyEventDelta,
) -> (ExperiencePatch, alife_core::NeuralReceptorFrame) {
    let sequence_id = ExperienceSequenceId(sequence_raw);
    assert_eq!(handle.organism_id(), frame.organism_id());
    assert_eq!(handle.class_id(), brain.brain_class_id());
    assert_eq!(handle.phenotype_hash(), brain.phenotype_hash());
    assert_eq!(genome.id, development.genome_id);
    let capacity = BrainCapacityClass::n512();
    assert_eq!(capacity.id(), handle.class_id());
    let compiled =
        PhenotypeCompiler::compile(genome, &capacity, development, brain.sensor_profile()).unwrap();
    assert_eq!(compiled.phenotype_hash(), brain.phenotype_hash());

    let selection = NeuralActionSelection {
        candidate_index: tick.selection.candidate_index,
        logit: tick.selection.logit,
        confidence: tick.selection.confidence,
        active_tiles: tick.selection.active_tiles,
        active_synapses: tick.selection.active_synapses,
    };
    let command = frame.candidates()[usize::from(selection.candidate_index)]
        .to_command(
            handle.organism_id(),
            Confidence::new(selection.confidence.raw()).unwrap(),
        )
        .unwrap();
    let selected_action_id = command.action_id;
    let prompted = frame
        .sensory()
        .language_context
        .heard_tokens
        .iter()
        .flatten()
        .any(|token| token.source_kind == alife_core::UtteranceSourceKind::Player);
    let bundle = alife_core::factorized_motor_bundle_for_candidates(
        handle.organism_id(),
        sequence_id,
        frame.tick(),
        frame,
        tick.factorized_motor_candidates,
        &brain
            .candidate_decoder()
            .factorized_motor_channels(brain)
            .unwrap(),
        &command,
        selection.candidate_index,
        tick.speech_payload.as_ref(),
        prompted,
    )
    .unwrap();
    tick.pending_eligibility
        .identity()
        .joint_selection()
        .unwrap()
        .validate_bundle(&bundle)
        .unwrap();
    let pre_action = PreActionSnapshot::from_neural_frame(
        sequence_id,
        handle.class_id(),
        handle.phenotype_hash(),
        genome.id,
        genome.schema_version,
        development.clone(),
        frame.clone(),
    )
    .unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        sequence_id,
        handle.phenotype_hash(),
        tick.dispatch_generation,
        tick.active_activation_side,
        frame,
        selection,
        command,
    )
    .unwrap();
    let before = BiochemistryState::new(physiology, frame.tick()).unwrap();
    let receptors = support::physiology_receptor_frame(physiology, frame.tick()).unwrap();
    assert_eq!(receptors, before.neural_receptor_frame(physiology).unwrap());
    assert!(!receptors.activations.is_empty());
    let outcome_tick = Tick::new(frame.tick().raw() + 1);
    let after = before
        .advance(outcome_tick, body_event, physiology)
        .unwrap();
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    assert_ne!(measured.homeostatic_delta, HomeostaticDelta::zero());
    let physical = PhysicalActionOutcome {
        contact: PhysicalContactKind::None,
        target_entity: None,
        displacement: Vec3f::ZERO,
        collision_normal: None,
        energy_cost: NormalizedScalar::ZERO,
    };
    let work = alife_core::CognitiveWorkReceipt::zero();
    let outcome = PostActionOutcome::new(
        handle.organism_id(),
        sequence_id,
        outcome_tick,
        true,
        physical,
        measured.homeostatic_delta,
        SignedValence::ZERO,
        NormalizedScalar::ZERO,
        NormalizedScalar::new(measured.aversive_harm()).unwrap(),
        measured.energy_delta,
        NormalizedScalar::ZERO,
    )
    .unwrap()
    .with_measured_physiology(measured)
    .unwrap()
    .with_v11_joint(
        JointPhysicalOutcome::new(physical, Vec::new()).unwrap(),
        work,
    )
    .unwrap();
    let target = PredictionTargetReceipt::for_successor(
        handle.organism_id(),
        sequence_id,
        selected_action_id,
        frame.tick(),
        frame.frame_digest().0,
        SemanticStateVector::new(vec![0.5, 0.25]).unwrap(),
        JointMotorCondition::from_bundle(&bundle).unwrap(),
        SemanticStateVector::new(vec![0.4, 0.3]).unwrap(),
    )
    .unwrap();
    let patch = ExperiencePatch::new_v11_with_decision(
        pre_action,
        decision,
        bundle,
        outcome,
        target,
        work,
        alife_core::CognitiveContextFrame::empty(handle.organism_id(), sequence_id, frame.tick())
            .unwrap(),
    )
    .unwrap();
    OutcomeCreditPacket::from_sealed_patch(&patch)
        .unwrap()
        .with_biochemical_receptors(&receptors)
        .unwrap();
    (patch, receptors)
}

fn nutrition_event() -> BodyEventDelta {
    BodyEventDelta {
        nutrition: 1.0,
        ..BodyEventDelta::zero()
    }
}

fn harm_event() -> BodyEventDelta {
    BodyEventDelta {
        damage: 0.8,
        energy: -0.2,
        ..BodyEventDelta::zero()
    }
}

fn install_full_recorded_pressures(
    backend: &mut GpuClosedLoopBackend,
    rows: &[(
        alife_gpu_backend::GpuBrainHandle,
        &alife_core::PerceptionFrame,
    )],
    snapshot_tick: Tick,
    dispatch_generation: u64,
) {
    let completed_dispatches = backend.runtime_counters_for_test().0;
    let expected_resident_dispatch = if completed_dispatches == 0 {
        dispatch_generation
    } else {
        dispatch_generation - 1
    };
    let logical_heap_used = backend.admission_receipt().logical_committed_bytes;
    let logical_heap_capacity = backend.runtime_budget().logical_neural_heap_budget_bytes;
    let pressures = rows
        .iter()
        .map(|(handle, final_frame)| {
            let activity = backend.snapshot_activity_state(*handle).unwrap();
            let checkpoint = backend
                .snapshot_brain(*handle, snapshot_tick)
                .unwrap()
                .into_parts();
            assert_eq!(
                checkpoint.logical_dispatch_generation, expected_resident_dispatch,
                "pressure fixture must use the resident logical dispatch identity"
            );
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
                    source_dispatch_generation: prior
                        .map_or(0, |pressure| pressure.dispatch_generation),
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

fn matched_chemistry_tick(
    backend: &mut GpuClosedLoopBackend,
    rows: &[(
        alife_gpu_backend::GpuBrainHandle,
        &alife_core::BrainPhenotype,
        &alife_core::CreaturePhenotype,
        &alife_core::PerceptionFrame,
    )],
) -> Result<
    Vec<(
        alife_core::PerceptionFrame,
        alife_gpu_backend::GpuClosedLoopTick,
    )>,
    alife_core::ScaffoldContractError,
> {
    if rows.is_empty() {
        return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
    }
    let final_frames = rows
        .iter()
        .map(|(_, _, _, source)| support::empty_recall(source).0)
        .collect::<Vec<_>>();
    if final_frames
        .iter()
        .any(|frame| frame.tick() != final_frames[0].tick())
    {
        return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
    }
    let dispatch_generation = backend.runtime_counters_for_test().0 + 1;
    let pressure_rows = rows
        .iter()
        .zip(&final_frames)
        .map(|((handle, _, _, _), frame)| (*handle, frame))
        .collect::<Vec<_>>();
    install_full_recorded_pressures(
        backend,
        &pressure_rows,
        final_frames[0].tick(),
        dispatch_generation,
    );
    let result = support::tick_chemistry_batch(backend, rows)?;
    if result.len() != rows.len() {
        return Err(alife_core::ScaffoldContractError::InvalidDecisionEvidence);
    }
    for (index, (frame, tick)) in result.iter().enumerate() {
        assert_eq!(frame.frame_digest(), final_frames[index].frame_digest());
        assert_eq!(tick.pressure.dispatch_generation, dispatch_generation);
        assert_eq!(
            tick.pressure.frame_digest,
            final_frames[index].frame_digest().0
        );
        assert_eq!(tick.throttle.level, alife_core::NeuralThrottleLevel::Full);
        assert_eq!(tick.pressure.completed_gpu_time_ns, 0);
        assert_eq!(tick.pressure.queue_depth, 0);
        assert_eq!(tick.throttle.microsteps, result[0].1.throttle.microsteps);
        assert_eq!(
            tick.throttle.enabled_route_ids,
            result[0].1.throttle.enabled_route_ids
        );
    }
    Ok(result)
}

#[test]
fn outcome_credit_record_matches_the_frozen_abi() {
    assert_eq!(std::mem::align_of::<GpuOutcomeCreditRecord>(), 16);
    assert_eq!(std::mem::size_of::<GpuOutcomeCreditRecord>(), 176);
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, active_activation_side),
        76
    );
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, candidate_feature_digest),
        80
    );
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, frame_digest),
        96
    );
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, dispatch_generation),
        128
    );
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, biochemical_aversive),
        164
    );
    assert_eq!(
        std::mem::offset_of!(GpuOutcomeCreditRecord, biochemical_appetitive),
        160
    );
    assert_eq!(std::mem::offset_of!(GpuOutcomeCreditRecord, reserved), 168);

    let fields = [
        (
            "schema_version",
            0,
            std::mem::offset_of!(GpuOutcomeCreditRecord, schema_version),
        ),
        (
            "selected_candidate_and_family",
            4,
            std::mem::offset_of!(GpuOutcomeCreditRecord, selected_candidate_and_family),
        ),
        (
            "organism_id",
            8,
            std::mem::offset_of!(GpuOutcomeCreditRecord, organism_id),
        ),
        (
            "phenotype_hash",
            16,
            std::mem::offset_of!(GpuOutcomeCreditRecord, phenotype_hash),
        ),
        (
            "sequence_id",
            48,
            std::mem::offset_of!(GpuOutcomeCreditRecord, sequence_id),
        ),
        (
            "originating_tick",
            56,
            std::mem::offset_of!(GpuOutcomeCreditRecord, originating_tick),
        ),
        (
            "outcome_tick",
            64,
            std::mem::offset_of!(GpuOutcomeCreditRecord, outcome_tick),
        ),
        (
            "selected_action",
            72,
            std::mem::offset_of!(GpuOutcomeCreditRecord, selected_action),
        ),
        (
            "active_activation_side",
            76,
            std::mem::offset_of!(GpuOutcomeCreditRecord, active_activation_side),
        ),
        (
            "candidate_feature_digest",
            80,
            std::mem::offset_of!(GpuOutcomeCreditRecord, candidate_feature_digest),
        ),
        (
            "frame_digest",
            96,
            std::mem::offset_of!(GpuOutcomeCreditRecord, frame_digest),
        ),
        (
            "dispatch_generation",
            128,
            std::mem::offset_of!(GpuOutcomeCreditRecord, dispatch_generation),
        ),
        (
            "prediction_residual",
            136,
            std::mem::offset_of!(GpuOutcomeCreditRecord, prediction_residual),
        ),
        (
            "pain",
            140,
            std::mem::offset_of!(GpuOutcomeCreditRecord, pain),
        ),
        (
            "homeostatic_improvement",
            144,
            std::mem::offset_of!(GpuOutcomeCreditRecord, homeostatic_improvement),
        ),
        (
            "frustration",
            148,
            std::mem::offset_of!(GpuOutcomeCreditRecord, frustration),
        ),
        (
            "novelty",
            152,
            std::mem::offset_of!(GpuOutcomeCreditRecord, novelty),
        ),
        (
            "social_consequence",
            156,
            std::mem::offset_of!(GpuOutcomeCreditRecord, social_consequence),
        ),
        (
            "biochemical_appetitive",
            160,
            std::mem::offset_of!(GpuOutcomeCreditRecord, biochemical_appetitive),
        ),
        (
            "biochemical_aversive",
            164,
            std::mem::offset_of!(GpuOutcomeCreditRecord, biochemical_aversive),
        ),
        (
            "reserved",
            168,
            std::mem::offset_of!(GpuOutcomeCreditRecord, reserved),
        ),
    ];
    let module = naga::front::wgsl::parse_str(alife_gpu_backend::CLOSED_LOOP_PLASTICITY_WGSL)
        .expect("plasticity WGSL must parse");
    let (handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("GpuOutcomeCreditRecord"))
        .expect("outcome credit WGSL record exists");
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("outcome credit WGSL record must be a struct");
    };
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    assert_eq!(*span, 176);
    assert_eq!(layouter[handle].size, 176);
    assert_eq!(members.len(), fields.len());
    for (member, (name, expected_offset, rust_offset)) in members.iter().zip(fields) {
        assert_eq!(member.name.as_deref(), Some(name));
        assert_eq!(member.offset, expected_offset, "WGSL {name} offset");
        assert_eq!(rust_offset, expected_offset as usize, "Rust {name} offset");
    }
}

#[test]
fn plasticity_wgsl_parses_with_four_passes_and_exactly_seven_heap_bindings() {
    let module = naga::front::wgsl::parse_str(alife_gpu_backend::CLOSED_LOOP_PLASTICITY_WGSL)
        .expect("plasticity WGSL must parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .expect("plasticity WGSL must validate");
    let entries = module
        .entry_points
        .iter()
        .map(|entry| (entry.name.as_str(), entry.stage, entry.workgroup_size))
        .collect::<Vec<_>>();
    for expected in [
        (
            "initialize_fast_plasticity",
            naga::ShaderStage::Compute,
            [1, 1, 1],
        ),
        (
            "apply_fast_plasticity",
            naga::ShaderStage::Compute,
            [64, 1, 1],
        ),
        (
            "capture_fast_plasticity_replay",
            naga::ShaderStage::Compute,
            [64, 1, 1],
        ),
        (
            "finalize_fast_plasticity",
            naga::ShaderStage::Compute,
            [1, 1, 1],
        ),
    ] {
        assert!(
            entries.contains(&expected),
            "missing WGSL pass {expected:?}"
        );
    }
    let bindings = module
        .global_variables
        .iter()
        .filter_map(|(_, global)| global.binding.as_ref())
        .map(|binding| (binding.group, binding.binding))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        bindings,
        (0_u32..7).map(|binding| (0, binding)).collect(),
        "plasticity must reuse the exact seven production heaps"
    );
}

#[test]
fn reward_and_pain_change_the_next_decision_in_opposite_directions() {
    let (learning_genome, learning_development, learning_phenotype) =
        controlled_learning_fixture(1.0);
    let (control_genome, control_development, control_phenotype) = controlled_learning_fixture(0.0);
    assert_eq!(
        learning_phenotype.neuron_count(),
        control_phenotype.neuron_count()
    );
    assert_eq!(learning_phenotype.synapses(), control_phenotype.synapses());
    let organisms = [
        alife_core::OrganismId(4_131),
        alife_core::OrganismId(4_132),
        alife_core::OrganismId(4_133),
        alife_core::OrganismId(4_134),
    ];
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handles = [
        backend
            .insert_brain(organisms[0], learning_phenotype.clone())
            .unwrap(),
        backend
            .insert_brain(organisms[1], control_phenotype.clone())
            .unwrap(),
        backend
            .insert_brain(organisms[2], learning_phenotype.clone())
            .unwrap(),
        backend
            .insert_brain(organisms[3], control_phenotype.clone())
            .unwrap(),
    ];
    let physiologies = [
        support::test_physiology(42, &learning_phenotype).unwrap(),
        support::test_physiology(42, &control_phenotype).unwrap(),
        support::test_physiology(42, &learning_phenotype).unwrap(),
        support::test_physiology(42, &control_phenotype).unwrap(),
    ];
    let phenotype_for = |index: usize| {
        if index.is_multiple_of(2) {
            &learning_phenotype
        } else {
            &control_phenotype
        }
    };
    for exposure in 0_u64..8 {
        let tick_raw = 1_200 + exposure * 2;
        let frames = organisms.map(|organism| {
            support::perception_frame_for_profile_at_tick(
                organism.raw(),
                tick_raw,
                alife_core::SensorProfile::PrivilegedAffordanceV1,
                true,
                2,
            )
        });
        let rows = std::array::from_fn::<_, 4, _>(|index| {
            (
                handles[index],
                phenotype_for(index),
                &physiologies[index],
                &frames[index],
            )
        });
        let (_, ticks): (Vec<_>, Vec<_>) = matched_chemistry_tick(&mut backend, &rows)
            .unwrap()
            .into_iter()
            .unzip();
        assert_eq!(
            ticks[0].selection.candidate_index,
            ticks[1].selection.candidate_index
        );
        assert_eq!(
            ticks[2].selection.candidate_index,
            ticks[3].selection.candidate_index
        );
        assert!((ticks[0].selection.logit - ticks[1].selection.logit).abs() <= f32::EPSILON);
        assert!((ticks[2].selection.logit - ticks[3].selection.logit).abs() <= f32::EPSILON);
        for tick in &ticks {
            assert_eq!(
                backend.pending_eligibility(tick.handle).unwrap(),
                Some(tick.pending_eligibility)
            );
            backend
                .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
                .unwrap_or_else(|error| {
                    panic!("activation-only warmup exposure {exposure} failed: {error:?}")
                });
            assert!(backend
                .read_active_fast_weights_for_test(tick.handle)
                .unwrap()
                .iter()
                .all(|value| *value == 0.0));
        }
    }
    let frames = organisms.map(|organism| {
        support::perception_frame_for_profile_at_tick(
            organism.raw(),
            1_300,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        )
    });
    let rows = std::array::from_fn::<_, 4, _>(|index| {
        (
            handles[index],
            phenotype_for(index),
            &physiologies[index],
            &frames[index],
        )
    });
    let (frames, before): (Vec<_>, Vec<_>) = matched_chemistry_tick(&mut backend, &rows)
        .unwrap()
        .into_iter()
        .unzip();
    assert_eq!(
        before[0].selection.candidate_index,
        before[1].selection.candidate_index
    );
    assert_eq!(
        before[2].selection.candidate_index,
        before[3].selection.candidate_index
    );
    assert!((before[0].selection.logit - before[1].selection.logit).abs() <= f32::EPSILON);
    assert!((before[2].selection.logit - before[3].selection.logit).abs() <= f32::EPSILON);
    let reward = sealed_measured_event(
        handles[0],
        &learning_phenotype,
        &learning_genome,
        &learning_development,
        &physiologies[0],
        &frames[0],
        &before[0],
        9,
        nutrition_event(),
    );
    let reward_control = sealed_measured_event(
        handles[1],
        &control_phenotype,
        &control_genome,
        &control_development,
        &physiologies[1],
        &frames[1],
        &before[1],
        9,
        nutrition_event(),
    );
    let pain = sealed_measured_event(
        handles[2],
        &learning_phenotype,
        &learning_genome,
        &learning_development,
        &physiologies[2],
        &frames[2],
        &before[2],
        9,
        harm_event(),
    );
    let pain_control = sealed_measured_event(
        handles[3],
        &control_phenotype,
        &control_genome,
        &control_development,
        &physiologies[3],
        &frames[3],
        &before[3],
        9,
        harm_event(),
    );
    assert_eq!(reward.1, reward_control.1);
    assert_eq!(pain.1, pain_control.1);
    let reward_credit = OutcomeCreditPacket::from_sealed_patch(&reward.0)
        .unwrap()
        .with_biochemical_receptors(&reward.1)
        .unwrap();
    let pain_credit = OutcomeCreditPacket::from_sealed_patch(&pain.0)
        .unwrap()
        .with_biochemical_receptors(&pain.1)
        .unwrap();
    assert!(reward_credit.modulator().homeostatic_improvement() > 0.0);
    assert!(pain_credit.modulator().homeostatic_improvement() < 0.0);
    let receipts = backend
        .apply_sealed_outcome_batch(&[
            (handles[0], &reward.0, &reward.1),
            (handles[1], &reward_control.0, &reward_control.1),
            (handles[2], &pain.0, &pain.1),
            (handles[3], &pain_control.0, &pain_control.1),
        ])
        .unwrap();
    assert!(receipts[0].fast_weights_changed > 0);
    assert_eq!(receipts[1].fast_weights_changed, 0);
    assert!(receipts[2].fast_weights_changed > 0);
    assert_eq!(receipts[3].fast_weights_changed, 0);
    assert_eq!(receipts[1].max_abs_delta, 0.0);
    assert_eq!(receipts[3].max_abs_delta, 0.0);

    let next_frames = organisms.map(|organism| {
        support::perception_frame_for_profile_at_tick(
            organism.raw(),
            1_302,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        )
    });
    let rows = std::array::from_fn::<_, 4, _>(|index| {
        (
            handles[index],
            phenotype_for(index),
            &physiologies[index],
            &next_frames[index],
        )
    });
    let after = matched_chemistry_tick(&mut backend, &rows)
        .unwrap()
        .into_iter()
        .map(|(_, tick)| tick)
        .collect::<Vec<_>>();
    let reward_delta = after[0].selection.logit - after[1].selection.logit;
    let pain_delta = after[2].selection.logit - after[3].selection.logit;
    assert!(reward_delta.abs() > GPU_LEARNING_TOLERANCE);
    assert!(pain_delta.abs() > GPU_LEARNING_TOLERANCE);
    assert!(
        reward_delta * pain_delta < 0.0,
        "reward={reward_delta}, pain={pain_delta} must oppose their inherited no-learning controls"
    );
    for tick in &after {
        backend
            .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
            .unwrap();
    }
}

#[test]
fn decoder_credit_is_selected_family_and_selected_feature_specific() {
    let (learning_genome, learning_development, learning_phenotype) =
        controlled_learning_fixture(1.0);
    let (control_genome, control_development, control_phenotype) = controlled_learning_fixture(0.0);
    assert_eq!(
        learning_phenotype.neuron_count(),
        control_phenotype.neuron_count()
    );
    assert_eq!(learning_phenotype.synapses(), control_phenotype.synapses());
    let organisms = [alife_core::OrganismId(4_141), alife_core::OrganismId(4_142)];
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handles = [
        backend
            .insert_brain(organisms[0], learning_phenotype.clone())
            .unwrap(),
        backend
            .insert_brain(organisms[1], control_phenotype.clone())
            .unwrap(),
    ];
    let physiologies = [
        support::test_physiology(42, &learning_phenotype).unwrap(),
        support::test_physiology(42, &control_phenotype).unwrap(),
    ];
    for exposure in 0_u64..8 {
        let frames = organisms.map(|organism| {
            support::perception_frame_for_profile_at_tick(
                organism.raw(),
                1_400 + exposure * 2,
                alife_core::SensorProfile::PrivilegedAffordanceV1,
                true,
                2,
            )
        });
        let (_, ticks): (Vec<_>, Vec<_>) = matched_chemistry_tick(
            &mut backend,
            &[
                (
                    handles[0],
                    &learning_phenotype,
                    &physiologies[0],
                    &frames[0],
                ),
                (handles[1], &control_phenotype, &physiologies[1], &frames[1]),
            ],
        )
        .unwrap()
        .into_iter()
        .unzip();
        assert_eq!(
            ticks[0].selection.candidate_index,
            ticks[1].selection.candidate_index
        );
        assert!((ticks[0].selection.logit - ticks[1].selection.logit).abs() <= f32::EPSILON);
        for tick in &ticks {
            assert_eq!(
                backend.pending_eligibility(tick.handle).unwrap(),
                Some(tick.pending_eligibility)
            );
            backend
                .discard_pending_eligibility(tick.handle, tick.pending_eligibility.identity())
                .unwrap_or_else(|error| {
                    panic!("activation-only warmup exposure {exposure} failed: {error:?}")
                });
            assert!(backend
                .read_active_fast_weights_for_test(tick.handle)
                .unwrap()
                .iter()
                .all(|value| *value == 0.0));
        }
    }
    let frames = organisms.map(|organism| {
        support::perception_frame_for_profile_at_tick(
            organism.raw(),
            1_500,
            alife_core::SensorProfile::PrivilegedAffordanceV1,
            true,
            2,
        )
    });
    let (frames, ticks): (Vec<_>, Vec<_>) = matched_chemistry_tick(
        &mut backend,
        &[
            (
                handles[0],
                &learning_phenotype,
                &physiologies[0],
                &frames[0],
            ),
            (handles[1], &control_phenotype, &physiologies[1], &frames[1]),
        ],
    )
    .unwrap()
    .into_iter()
    .unzip();
    assert_eq!(
        ticks[0].selection.candidate_index,
        ticks[1].selection.candidate_index
    );
    assert!((ticks[0].selection.logit - ticks[1].selection.logit).abs() <= f32::EPSILON);
    let selected = frames[0].candidates()[usize::from(ticks[0].selection.candidate_index)];
    let reward = sealed_measured_event(
        handles[0],
        &learning_phenotype,
        &learning_genome,
        &learning_development,
        &physiologies[0],
        &frames[0],
        &ticks[0],
        9,
        nutrition_event(),
    );
    let no_learning_control = sealed_measured_event(
        handles[1],
        &control_phenotype,
        &control_genome,
        &control_development,
        &physiologies[1],
        &frames[1],
        &ticks[1],
        9,
        nutrition_event(),
    );
    assert_eq!(reward.1, no_learning_control.1);
    let receipts = backend
        .apply_sealed_outcome_batch(&[
            (handles[0], &reward.0, &reward.1),
            (handles[1], &no_learning_control.0, &no_learning_control.1),
        ])
        .unwrap();
    assert!(receipts[0].fast_weights_changed > 0);
    assert_eq!(receipts[1].fast_weights_changed, 0);
    assert_eq!(receipts[1].max_abs_delta, 0.0);
    let fast = backend
        .read_active_fast_weights_for_test(handles[0])
        .unwrap();
    let control_fast = backend
        .read_active_fast_weights_for_test(handles[1])
        .unwrap();
    assert_eq!(fast.len(), learning_phenotype.synapses().len());
    assert!(control_fast.iter().all(|value| *value == 0.0));

    let mut credited_decoder_weights = 0_usize;
    for (index, synapse) in learning_phenotype.synapses().iter().enumerate() {
        let alife_core::CompiledSynapseKind::Decoder(coordinate) = synapse.kind() else {
            continue;
        };
        let should_receive_credit = if coordinate.head()
            == alife_core::DecoderHeadKind::ActionCandidate
            && coordinate.family() == selected.family
        {
            *selected
                .features
                .0
                .get(usize::from(coordinate.input_lane()))
                .expect("action decoder lanes must stay inside the action feature ABI")
                != 0.0
        } else {
            false
        };
        if should_receive_credit {
            credited_decoder_weights += usize::from(fast[index] != 0.0);
        } else {
            assert_eq!(
                fast[index],
                0.0,
                "credit leaked to decoder {:?} lane {}",
                coordinate.family(),
                coordinate.input_lane()
            );
        }
    }
    assert!(credited_decoder_weights > 0);
}

#[test]
fn replayed_sealed_credit_is_rejected_without_blocking_a_later_tick() {
    let (genome, development, phenotype) = controlled_learning_fixture(1.0);
    let organism = alife_core::OrganismId(4_121);
    let mut backend =
        GpuClosedLoopBackend::new_required(alife_gpu_backend::GpuRuntimeProfile::production_v1())
            .unwrap();
    let handle = backend.insert_brain(organism, phenotype.clone()).unwrap();
    let physiology = support::test_physiology(organism.raw(), &phenotype).unwrap();
    let frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        1_100,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (frame, tick) =
        support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &frame)
            .unwrap();
    let (patch, receptors) = sealed_measured_event(
        handle,
        &phenotype,
        &genome,
        &development,
        &physiology,
        &frame,
        &tick,
        1,
        nutrition_event(),
    );
    let committed = backend
        .apply_sealed_outcome(handle, &patch, &receptors)
        .unwrap();
    assert_eq!(
        backend.apply_sealed_outcome(handle, &patch, &receptors),
        Err(alife_core::ScaffoldContractError::LearningReplayRejected)
    );

    let next_frame = support::perception_frame_for_profile_at_tick(
        organism.raw(),
        1_102,
        alife_core::SensorProfile::PrivilegedAffordanceV1,
        true,
        2,
    );
    let (_, next_tick) =
        support::tick_with_receptors(&mut backend, handle, &phenotype, &physiology, &next_frame)
            .unwrap();
    assert_eq!(committed.output_fast_generation, 2);
    backend
        .discard_pending_eligibility(handle, next_tick.pending_eligibility.identity())
        .unwrap();
}
