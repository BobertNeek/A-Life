//! Exercise the research readout with a real GPU choice and measured chemistry.
//! The interventions here are controlled stimuli and decoder weights, never a
//! substitute action chooser or a trained Large4096 policy.
#![cfg(feature = "gpu-tests")]

use alife_core::{
    BiochemistryState, BodyEventDelta, BrainCapacityClass, BrainGenome, BrainPhenotype, CandidateActionFamily,
    ChemicalOverrides, Confidence, CreaturePhenotype, DecisionSnapshot, DecoderHeadKind, DevelopmentState,
    ExperiencePatch, ExperiencePatchBuilder, ExperienceSequenceId, FinalizedMemoryRecall, MeasuredPhysiologyTransition,
    MemoryBankConfig, MemorySidecarState, N4096ResearchLayoutV1, NeuralReceptorEffects, NeuralReceptorPhenotype,
    NormalizedScalar, OrganismId, PerceptionFrame, PerceptionFrameDraft, PhenotypeCompiler, PhenotypeCompilerInputs,
    PhenotypeGrowthMigration, PhysicalActionOutcome, PhysicalContactKind, PostActionOutcome, PreActionSnapshot,
    SensorProfile, SignedValence, Tick, Vec3f,
};
use alife_gpu_backend::{
    GpuBrainCheckpointSnapshot, GpuBrainHandle, GpuBrainRestoreRequest, GpuClosedLoopBackend,
    GpuClosedLoopMemoryBatchInput, GpuClosedLoopMemoryTickInput, GpuClosedLoopTick, GpuPhenotypeUpload,
};

use crate::support;

const SEED: u64 = 177;
const OWNER: OrganismId = OrganismId(73);
const PROFILE: SensorProfile = SensorProfile::GroundedObjectSlotsV1;
const START: u32 = N4096ResearchLayoutV1::DRIVE_LANE_START as u32;
const N: usize = N4096ResearchLayoutV1::DRIVE_COUNT;
const BEFORE: [f32; N] = [0.5; N];
const AFTER: [f32; N] = [0.25, 0.625, 0.4375, 0.875, 0.40625, 0.71875, 0.6875, 0.78125, 0.34375, 0.125];

fn scaffold(capacity: &BrainCapacityClass) -> (BrainPhenotype, PhenotypeCompilerInputs) {
    let genome = BrainGenome::scaffold(SEED, capacity.id());
    let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
    let brain = PhenotypeCompiler::compile(&genome, capacity, &development, PROFILE).unwrap();
    let inputs = PhenotypeCompilerInputs::try_new(genome, capacity, development, PROFILE).unwrap();
    (brain, inputs)
}

fn backend() -> GpuClosedLoopBackend {
    let backend = GpuClosedLoopBackend::new_required(support::scaling::bounded_profile(
        256 * 1024 * 1024,
        512 * 1024 * 1024,
        4,
        1,
    ))
    .expect("required Vulkan backend");
    let device = backend.hardware_receipt();
    eprintln!(
        "GPU {:?} {} ({:04x}:{:04x})",
        device.backend_api, device.adapter_name, device.vendor_id, device.device_id
    );
    backend
}

fn dose(state: &mut BiochemistryState, body: &CreaturePhenotype, values: [f32; N]) {
    state
        .apply_chemical_overrides(
            body,
            &ChemicalOverrides {
                hunger: Some(values[0]),
                fatigue: Some(values[1]),
                fear: Some(values[2]),
                pain: Some(values[3]),
                loneliness: Some(values[4]),
                curiosity: Some(values[5]),
                brain_atp: Some(values[6]),
                temperature_stress: Some(values[7]),
                reproductive_drive: Some(values[8]),
                boredom: Some(values[9]),
                drive_ext1: Some(0.0),
                ..Default::default()
            },
        )
        .unwrap();
}

fn chemistry(body: &CreaturePhenotype, t: u64, adult: bool) -> BiochemistryState {
    let tick = Tick::new(body.development.puberty_tick.raw() + t);
    let age = if adult { tick } else { Tick::ZERO };
    let mut state = BiochemistryState::new_with_age(body, tick, age).unwrap();
    assert_eq!(state.development.puberty_reached, adult);
    dose(&mut state, body, BEFORE);
    state
}

fn draft(chem: &BiochemistryState, candidates: usize) -> PerceptionFrameDraft {
    let raw = support::perception_frame_for_profile_at_tick(OWNER.raw(), chem.tick.raw(), PROFILE, true, candidates);
    PerceptionFrameDraft::new(
        raw.organism_id(),
        raw.tick(),
        raw.sensor_profile(),
        raw.sensory().clone(),
        raw.body(),
        chem.homeostasis,
        raw.candidates().to_vec(),
        raw.profile_provenance(),
        raw.grounded_object_slots().to_vec(),
    )
    .unwrap()
}

fn new_memory(draft: &PerceptionFrameDraft) -> MemorySidecarState {
    MemorySidecarState::new_profiled(
        OWNER,
        draft.profile_provenance().identity(),
        MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap(),
    )
    .unwrap()
}

fn bound_upload(
    gpu: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    brain: &BrainPhenotype,
    body: &CreaturePhenotype,
    chem: &BiochemistryState,
    frame: &PerceptionFrame,
    recall: &FinalizedMemoryRecall,
) -> alife_gpu_backend::GpuMemoryContextUpload {
    let effects = NeuralReceptorEffects::from_frame(
        &chem.neural_receptor_frame(body).unwrap(),
        &NeuralReceptorPhenotype::compile(brain).unwrap(),
    )
    .unwrap();
    gpu.prepare_memory_context_upload(handle, frame, recall).unwrap().bind_neural_receptor_effects(effects).unwrap()
}

fn dispatch(
    gpu: &mut GpuClosedLoopBackend,
    handle: GpuBrainHandle,
    brain: &BrainPhenotype,
    body: &CreaturePhenotype,
    chem: &BiochemistryState,
    frame: &PerceptionFrame,
    recall: &FinalizedMemoryRecall,
) -> GpuClosedLoopTick {
    let upload = bound_upload(gpu, handle, brain, body, chem, frame, recall);
    let input = GpuClosedLoopMemoryTickInput::try_new(handle, frame, &upload).unwrap();
    gpu.tick_memory_batch(&GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap()).unwrap().remove(0)
}

fn seal(
    handle: GpuBrainHandle,
    inputs: &PhenotypeCompilerInputs,
    body: &CreaturePhenotype,
    before: BiochemistryState,
    frame: &PerceptionFrame,
    recall: &FinalizedMemoryRecall,
    tick: &GpuClosedLoopTick,
) -> ExperiencePatch {
    let sequence = ExperienceSequenceId(before.tick.raw());
    let pre = PreActionSnapshot::from_neural_frame(
        sequence,
        handle.class_id(),
        handle.phenotype_hash(),
        inputs.genome().id,
        inputs.genome().schema_version,
        inputs.development().clone(),
        frame.clone(),
    )
    .unwrap();
    let command = frame.candidates()[usize::from(tick.selection.candidate_index)]
        .to_command(OWNER, tick.selection.confidence)
        .unwrap();
    let decision = DecisionSnapshot::from_neural_selection(
        sequence,
        handle.phenotype_hash(),
        tick.dispatch_generation,
        tick.active_activation_side,
        frame,
        tick.selection,
        command,
    )
    .unwrap()
    .with_finalized_memory_recall(frame, recall, tick.selection.candidate_index)
    .unwrap();
    let mut after = before.advance(Tick::new(before.tick.raw() + 1), BodyEventDelta::zero(), body).unwrap();
    dose(&mut after, body, AFTER);
    let measured = MeasuredPhysiologyTransition::new(before, after).unwrap();
    let physical = PhysicalActionOutcome {
        contact: PhysicalContactKind::None,
        target_entity: None,
        displacement: Vec3f::ZERO,
        collision_normal: None,
        energy_cost: NormalizedScalar::ZERO,
    };
    let outcome = PostActionOutcome::new(
        OWNER,
        sequence,
        after.tick,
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
    .unwrap();
    ExperiencePatchBuilder::new(sequence)
        .record_pre_action(pre)
        .unwrap()
        .record_decision(decision)
        .unwrap()
        .record_outcome(outcome)
        .unwrap()
        .seal()
        .unwrap()
}

fn checkpoint(memory: &mut MemorySidecarState, patch: &ExperiencePatch, brain: &BrainPhenotype) {
    let initial = memory.export_active_bank().unwrap();
    assert_eq!(initial.schema_version, 2);
    let (_, undo) = memory.observe_sealed_patch_with_undo(patch, true).unwrap();
    let asset = memory.export_active_bank().unwrap();
    assert_eq!(asset.schema_version, 4);
    let mut damaged = asset.clone();
    damaged.records[0].predicted_drive_delta_bits.as_mut().unwrap()[1] = 0;
    let profile = memory.profile();
    let stamp = *memory.compaction_checkpoint();
    assert!(MemorySidecarState::restore_portable(profile, stamp, asset.clone(), None).is_err());
    assert!(MemorySidecarState::restore_portable_with_joint_membership(profile, stamp, asset.clone(), None).is_err());
    assert!(MemorySidecarState::restore_portable_with_drive_memory(brain, profile, stamp, damaged, None).is_err());
    memory.restore_observation_undo(undo);
    assert_eq!(memory.export_active_bank().unwrap(), initial);
    memory.observe_sealed_patch(patch).unwrap();
    assert_eq!(memory.export_active_bank().unwrap(), asset);
    let compaction = memory.prepare_compaction(1, 4, 1).unwrap();
    let staged = memory.export_staged_bank().unwrap();
    let mut restored = MemorySidecarState::restore_portable_with_drive_memory(
        brain,
        profile,
        *memory.compaction_checkpoint(),
        asset,
        staged,
    )
    .unwrap();
    restored.commit_compaction(compaction).unwrap();
    *memory = restored;
}

fn close(value: f32, expected: f32) {
    assert!((value - expected).abs() < 2.0e-6, "GPU {value} vs expected {expected}");
}

// A clean, cold checkpoint has zero prior eligibility. Read every selected
// memory row from the staged GPU bank, including the unchanged ordinary lanes.
fn staged_inputs(
    snapshot: GpuBrainCheckpointSnapshot,
    layout: &GpuPhenotypeUpload,
    frame: &PerceptionFrame,
    selected: usize,
) -> [f32; N] {
    let parts = snapshot.into_parts();
    let staged = if parts.active_eligibility_bank == 0 {
        parts.decoder_eligibility_bank_1_bits
    } else {
        parts.decoder_eligibility_bank_0_bits
    };
    let row = &frame.context().values()[selected * 16..][..16];
    let deltas = frame.context().research_drive_deltas();
    let mut found = [false; N];
    let mut actual = [0.0; N];
    let mut ordinary = [false; 12];
    for meta in &layout.decoder_eligibility_metadata {
        if meta.decoder_head != DecoderHeadKind::MemoryContext.raw() {
            continue;
        }
        let observed = f32::from_bits(staged[meta.eligibility_local_index as usize]);
        if meta.family != u32::from(frame.candidates()[selected].family.raw()) {
            assert_eq!(observed, 0.0);
        } else if (24..36).contains(&meta.input_lane) {
            let lane = (meta.input_lane - 24) as usize;
            ordinary[lane] = true;
            close(observed, row[lane] * row[if lane < 8 { 12 } else { 13 }]);
        } else {
            let lane = (meta.input_lane - START) as usize;
            let change = deltas.expect("ordinary brain has no drive rows")[selected][lane];
            close(observed, (if lane == 6 { change } else { -change }) * row[13]);
            found[lane] = true;
            actual[lane] = observed;
        }
    }
    assert_eq!(ordinary, [true; 12]);
    assert_eq!(found, [deltas.is_some(); N]);
    actual
}

// Cancel the inherited memory weights and set one controlled research row. A
// paired restore with no such row is the exact same non-memory computation.
fn readout(
    base: &GpuBrainCheckpointSnapshot,
    layout: &GpuPhenotypeUpload,
    mut probe: Option<(u32, f32)>,
) -> GpuBrainRestoreRequest {
    let mut parts = base.clone().into_parts();
    for row in &layout.decoder_eligibility_metadata {
        if row.decoder_head != DecoderHeadKind::MemoryContext.raw() {
            continue;
        }
        let id = row.global_synapse_id as usize;
        let mut offset = -layout.genetic_weights[id];
        if row.family == u32::from(CandidateActionFamily::Inspect.raw())
            && probe.is_some_and(|(lane, _)| lane == row.input_lane)
        {
            assert_eq!(offset, 0.0);
            offset = probe.take().unwrap().1;
        }
        let bits = if offset == 0.0 { 0 } else { offset.to_bits() };
        parts.lifetime_bank_0_bits[id] = bits;
        parts.lifetime_bank_1_bits[id] = bits;
    }
    assert_eq!(probe, None);
    GpuBrainRestoreRequest::try_new(GpuBrainCheckpointSnapshot::try_from_parts(parts).unwrap()).unwrap()
}

#[test]
fn sealed_drives_reach_the_gpu_selector_and_eligibility_only_when_enabled() {
    let (source, inputs) = scaffold(&BrainCapacityClass::n2048());
    let body = support::test_physiology(SEED, &source).unwrap();
    let ordinary = PhenotypeGrowthMigration::compile_n2048_to_n4096(&source, &inputs).unwrap();
    let growth = ordinary.clone().with_research_drive_memory().unwrap();
    let brain = &growth.phenotype;
    assert!(!growth.receipt.promoted);
    assert!(!ordinary.phenotype.research_drive_memory_enabled());
    assert!(growth.clone().with_research_drive_memory().is_err());
    assert_ne!(brain.phenotype_hash(), ordinary.phenotype.phenotype_hash());
    assert_eq!(brain.persistent_address_map(), ordinary.phenotype.persistent_address_map());
    let layout = GpuPhenotypeUpload::try_from(brain).unwrap();
    let original = GpuPhenotypeUpload::try_from(&ordinary.phenotype).unwrap();
    assert_eq!(original.genetic_weights, layout.genetic_weights);
    assert_eq!(original.memory_weight_indices, layout.memory_weight_indices);
    assert_eq!(original.synapse_learning_metadata, layout.synapse_learning_metadata);
    assert_eq!(original.decoder_eligibility_metadata.len(), layout.decoder_eligibility_metadata.len());
    for (old, new) in original.decoder_eligibility_metadata.iter().zip(&layout.decoder_eligibility_metadata) {
        let mut expected = *old;
        if new.input_lane >= START {
            assert_eq!(old.decoder_head, DecoderHeadKind::MemoryContext.raw());
            assert_eq!(layout.genetic_weights[old.global_synapse_id as usize], 0.0);
            assert_eq!(layout.alpha[old.global_synapse_id as usize], 0.0);
            expected.input_lane = START + old.input_lane - 24;
        }
        assert_eq!(*new, expected);
    }
    let mut gpu = backend();
    assert!(gpu.insert_brain(OWNER, brain.clone()).is_err());
    let handle = gpu.insert_research_brain(OWNER, brain.clone()).unwrap();
    let before = chemistry(&body, 1000, true);
    let first = draft(&before, 1);
    let mut memory = new_memory(&first);
    assert!(memory.recall_frame_with_drive_memory(&first, &ordinary.phenotype, &before).is_err());
    let (plain, plain_recall) = memory.recall_frame(&first).unwrap().finalize(first.clone()).unwrap();
    assert!(gpu.prepare_memory_context_upload(handle, &plain, &plain_recall).is_err());
    let (frame, recall) =
        memory.recall_frame_with_drive_memory(&first, brain, &before).unwrap().finalize(first).unwrap();
    assert_eq!(frame.context().research_drive_deltas().unwrap(), &[[0.0; N]]);
    let base = gpu.snapshot_brain(handle, Tick::new(before.tick.raw() - 1)).unwrap();
    let tick = dispatch(&mut gpu, handle, brain, &body, &before, &frame, &recall);
    let pending = gpu.snapshot_brain(handle, frame.tick()).unwrap();
    assert_eq!(staged_inputs(pending, &layout, &frame, 0), [0.0; N]);
    let patch = seal(handle, &growth.compiler_inputs, &body, before, &frame, &recall, &tick);
    gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
    gpu.remove_brain(handle).unwrap();
    assert!(gpu
        .restore_research_brain(
            OWNER,
            ordinary.phenotype.clone(),
            GpuBrainRestoreRequest::try_new(base.clone()).unwrap(),
        )
        .is_err());
    let old_handle = gpu.insert_research_brain(OWNER, ordinary.phenotype.clone()).unwrap();
    assert!(gpu.prepare_memory_context_upload(old_handle, &frame, &recall).is_err());
    gpu.remove_brain(old_handle).unwrap();
    assert!(memory.observe_sealed_patch_with_joint_membership(&patch).is_err());
    checkpoint(&mut memory, &patch, brain);
    let measured = patch.outcome().homeostatic_delta.drives.to_array();
    assert_eq!(measured[N], 0.0);
    for lane in 0..N {
        close(measured[lane], AFTER[lane] - BEFORE[lane]);
    }
    let probe = chemistry(&body, 1400, true);
    let query = draft(&probe, 1);
    assert!(memory.recall_frame_with_drive_memory(&query, brain, &before).is_err());
    let (plain, plain_recall) =
        memory.recall_frame_with_family_sources(&query).unwrap().finalize(query.clone()).unwrap();
    let (frame, recall) =
        memory.recall_frame_with_drive_memory(&query, brain, &probe).unwrap().finalize(query).unwrap();
    assert_eq!(plain_recall.family_sources(), recall.family_sources());
    assert_eq!(plain_recall.context(), recall.context());
    assert_ne!(plain.frame_digest(), frame.frame_digest());
    assert!(recall.validate_for_frame(&plain).is_err());
    assert_eq!(frame.context().research_drive_deltas().unwrap()[0], measured[..N]);
    let confidence = frame.context().values()[13];
    assert!(confidence > 0.0 && confidence < 1.0);
    let mut run = |lane, chem: &BiochemistryState, frame: &PerceptionFrame, recall: &FinalizedMemoryRecall| {
        let request = readout(&base, &layout, lane);
        let handle = gpu.restore_research_brain(OWNER, brain.clone(), request).unwrap().handle;
        let tick = dispatch(&mut gpu, handle, brain, &body, chem, frame, recall);
        let logits =
            gpu.candidate_logits_for_evidence(handle, frame, tick.pending_eligibility.identity()).unwrap().logits;
        let pending = gpu.snapshot_brain(handle, frame.tick()).unwrap();
        let inputs = staged_inputs(pending, &layout, frame, usize::from(tick.selection.candidate_index));
        gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
        gpu.remove_brain(handle).unwrap();
        (logits, inputs, tick.selection.candidate_index)
    };
    let (control, inputs, _) = run(None, &probe, &frame, &recall);
    assert!(inputs.iter().all(|value| value.abs() > 0.01));
    let (hunger, _, _) = run(Some((START, 0.5)), &probe, &frame, &recall);
    let (fatigue, _, _) = run(Some((START + 1, 0.5)), &probe, &frame, &recall);
    let (atp, _, _) = run(Some((START + 6, 0.5)), &probe, &frame, &recall);
    for (lane, score) in [(0, hunger[0]), (1, fatigue[0]), (6, atp[0])] {
        close(score - control[0], inputs[lane] * 0.5);
    }
    eprintln!(
        "family confidence {confidence}, GPU relief {inputs:?}, logits control/hunger/fatigue/ATP {:?}",
        [control[0], hunger[0], fatigue[0], atp[0]]
    );
    let child = chemistry(&body, 1400, false);
    let query = draft(&child, 1);
    let (frame, recall) =
        memory.recall_frame_with_drive_memory(&query, brain, &child).unwrap().finalize(query).unwrap();
    let (_, young, _) = run(Some((START + 8, 0.5)), &child, &frame, &recall);
    assert!(young[0] > 0.0);
    assert_eq!(young[8].to_bits(), 0);
    let query = draft(&probe, 2);
    let (frame, recall) =
        memory.recall_frame_with_drive_memory(&query, brain, &probe).unwrap().finalize(query).unwrap();
    assert_eq!(frame.context().research_drive_deltas().unwrap()[1], [0.0; N]);
    let (control, _, _) = run(None, &probe, &frame, &recall);
    let (half, _, half_choice) = run(Some((START, 0.5)), &probe, &frame, &recall);
    let (fed, _, hunger_choice) = run(Some((START, 1.0)), &probe, &frame, &recall);
    let (hurt, _, pain_choice) = run(Some((START + 3, 1.0)), &probe, &frame, &recall);
    for (weighted, lane, weight) in [(&half, 0, 0.5), (&fed, 0, 1.0), (&hurt, 3, 1.0)] {
        close(weighted[0] - control[0], inputs[lane] * weight);
        assert_eq!(control[1].to_bits(), weighted[1].to_bits());
    }
    eprintln!("two targets: half hunger {half:?} chose {half_choice}, hunger {fed:?} chose {hunger_choice}, pain {hurt:?} chose {pain_choice}");
    assert_eq!((half_choice, hunger_choice, pain_choice), (1, 0, 1));

    // The offline sampling entry point uses the same logits before sampling.
    // This checks one dispatch, without applying learning or fitting a policy.
    #[cfg(feature = "training-rollout")]
    {
        let request = readout(&base, &layout, Some((START, 1.0)));
        let handle = gpu.restore_research_brain(OWNER, brain.clone(), request).unwrap().handle;
        let upload = bound_upload(&mut gpu, handle, brain, &body, &probe, &frame, &recall);
        let input = GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        let sampling =
            alife_gpu_backend::GpuTrainingSamplingConfig { seed: 19, counter: 0, temperature: 1.0, demonstrator: None };
        let tick = gpu.tick_memory_batch_training(&batch, &[sampling]).unwrap().remove(0);
        let pending = tick.pending_eligibility.identity();
        assert!(tick.training_rollout.is_some());
        let sampled = gpu.candidate_logits_for_evidence(handle, &frame, pending).unwrap().logits;
        assert_eq!(sampled, fed);
        gpu.discard_pending_eligibility(handle, pending).unwrap();
        gpu.remove_brain(handle).unwrap();
        eprintln!("training sampler received the same two drive-conditioned logits {sampled:?}");
    }

    // Additional measured events for the same target, using the same GPU route.
    let mut record = |bank: &mut MemorySidecarState, state: BiochemistryState| {
        let query = draft(&state, 1);
        let (frame, recall) =
            bank.recall_frame_with_drive_memory(&query, brain, &state).unwrap().finalize(query).unwrap();
        let handle = gpu.insert_research_brain(OWNER, brain.clone()).unwrap();
        let tick = dispatch(&mut gpu, handle, brain, &body, &state, &frame, &recall);
        let event = seal(handle, &growth.compiler_inputs, &body, state, &frame, &recall, &tick);
        gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
        gpu.remove_brain(handle).unwrap();
        bank.observe_sealed_patch(&event).unwrap();
        event.outcome().homeostatic_delta.drives.to_array()
    };
    let adult = chemistry(&body, 1600, true);
    // Contradictory outcomes stay in the bank, but only the current compatible
    // source contributes to either the ordinary estimate or the drive vector.
    let mut conflicting = memory.clone();
    let mut contrary = chemistry(&body, 1500, true);
    dose(&mut contrary, &body, [0.95, 0.05, 0.1, 0.125, 0.2, 0.95, 0.25, 0.16, 0.8, 0.75]);
    let incompatible = record(&mut conflicting, contrary);
    assert_eq!(conflicting.export_active_bank().unwrap().records.len(), 2);
    let query = draft(&adult, 1);
    let (frame, recall) =
        conflicting.recall_frame_with_drive_memory(&query, brain, &adult).unwrap().finalize(query).unwrap();
    let retained = &recall.family_sources().unwrap()[0].sources;
    assert_eq!(retained.iter().flatten().count(), 1);
    let retained = retained.iter().flatten().next().unwrap();
    let only = if retained.sequence_id.raw() == before.tick.raw() {
        measured
    } else {
        assert_eq!(retained.sequence_id.raw(), contrary.tick.raw());
        incompatible
    };
    assert_eq!(frame.context().research_drive_deltas().unwrap()[0], only[..N]);

    // Vary drives outside the target latent to obtain two compatible,
    // unmerged observations with different retrieval weights.
    let mut second = chemistry(&body, 1500, true);
    dose(&mut second, &body, [0.5, 0.0, 0.5, 0.5, 1.0, 0.5, 0.5, 0.0, 1.0, 0.0]);
    let other = record(&mut memory, second);
    assert_eq!(memory.export_active_bank().unwrap().records.len(), 2);
    let query = draft(&adult, 1);
    let (frame, recall) =
        memory.recall_frame_with_drive_memory(&query, brain, &adult).unwrap().finalize(query).unwrap();
    let weights = &recall.family_sources().unwrap()[0].sources;
    assert_eq!(weights.iter().flatten().count(), 2);
    let pair = weights.iter().flatten().map(|s| s.aggregate_weight).collect::<Vec<_>>();
    assert_ne!(pair[0], pair[1]);
    eprintln!("compatible family weights {pair:?}");
    let mut expected = [0.0; N];
    for source in weights.iter().flatten() {
        let event = if source.sequence_id.raw() == before.tick.raw() {
            measured
        } else {
            assert_eq!(source.sequence_id.raw(), second.tick.raw());
            other
        };
        assert!(source.aggregate_weight > 0.0 && source.aggregate_weight < 1.0);
        for lane in 0..N {
            expected[lane] += source.aggregate_weight * event[lane];
        }
    }
    assert_eq!(frame.context().research_drive_deltas().unwrap()[0], expected);

    // Even a real onset of reproductive drive during the boundary step
    // cannot retroactively credit an action chosen before puberty.
    let mut crossing = BiochemistryState::new_with_age(
        &body,
        Tick::new(body.development.puberty_tick.raw() + 1800),
        Tick::new(body.development.puberty_tick.raw() - 1),
    )
    .unwrap();
    // Development refreshes on its own cadence. Stop one tick before the
    // first refresh that can open puberty, using ordinary biology updates.
    let period = u64::from(crossing.cadence.development_ticks);
    let remaining = period - 1 - crossing.development.age_ticks.raw() % period;
    if remaining != 0 {
        crossing = crossing.advance(Tick::new(crossing.tick.raw() + remaining), BodyEventDelta::zero(), &body).unwrap();
    }
    dose(&mut crossing, &body, BEFORE);
    assert!(!crossing.development.puberty_reached);
    let mut juvenile = new_memory(&draft(&crossing, 1));
    let onset = record(&mut juvenile, crossing);
    assert!(onset[8] > 0.0);
    let saved = juvenile.export_active_bank().unwrap();
    let retained = saved.records[0].predicted_drive_delta_bits.as_ref().unwrap();
    assert_eq!(retained[8], 0);
    assert_eq!(retained[0], onset[0].to_bits());
    eprintln!("puberty boundary measured L8 {}, retained L8 0, current juvenile L8 {}", onset[8], young[8]);
}

// Instrument control only. Replay a measured, nonempty ordinary recall on
// independent fresh sessions. No weight edits and no second pass on a live tick.
#[test]
fn selector_memory_probe_matches_recall_and_preserves_the_native_tick() {
    use alife_gpu_backend::GpuSelectorMemoryRequest;

    let (brain, inputs) = scaffold(&BrainCapacityClass::n2048());
    let body = support::test_physiology(SEED, &brain).unwrap();
    let before = chemistry(&body, 1000, true);
    let first = draft(&before, 1);
    let mut memory = new_memory(&first);
    let (frame, recall) = memory.recall_frame(&first).unwrap().finalize(first).unwrap();
    let mut gpu = GpuClosedLoopBackend::new_test_session().unwrap();
    let handle = gpu.insert_brain(OWNER, brain.clone()).unwrap();
    let tick = dispatch(&mut gpu, handle, &brain, &body, &before, &frame, &recall);
    let patch = seal(handle, &inputs, &body, before, &frame, &recall, &tick);
    gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
    drop(gpu);
    memory.observe_sealed_patch(&patch).unwrap();

    let probe = chemistry(&body, 1400, true);
    let query = draft(&probe, 1);
    let (frame, recall) = memory.recall_frame(&query).unwrap().finalize(query).unwrap();
    let row = frame.context().values();
    let after = std::array::from_fn(|i| row[8 + i] * row[13]);
    assert!(after.iter().any(|&x| x != 0.0));
    let request = GpuSelectorMemoryRequest {
        frame_digest: frame.frame_digest(),
        candidate_index: 0,
        weighted_family_before: [0.0; 4],
        weighted_family_after: after,
    };
    let run = |request: Option<GpuSelectorMemoryRequest>| {
        let mut gpu = GpuClosedLoopBackend::new_test_session().unwrap();
        let handle = gpu.insert_brain(OWNER, brain.clone()).unwrap();
        crate::install_full_recorded_pressures(&mut gpu, &[(handle, &frame)], frame.tick(), 1);
        let upload = bound_upload(&mut gpu, handle, &brain, &body, &probe, &frame, &recall);
        let input = GpuClosedLoopMemoryTickInput::try_new(handle, &frame, &upload).unwrap();
        let batch = GpuClosedLoopMemoryBatchInput::try_new(vec![input]).unwrap();
        let (mut ticks, evidence) = if request.is_some() {
            let (ticks, mut probes) =
                gpu.tick_memory_batch_with_selector_memory_probe(&batch, &[0], vec![request]).unwrap();
            (ticks, probes.remove(0))
        } else {
            (gpu.tick_memory_batch_with_selector_diagnostics(&batch, &[0]).unwrap(), None)
        };
        assert_eq!(gpu.runtime_counters_for_test(), (1, 1, 1));
        let tick = ticks.remove(0);
        let pending = gpu.snapshot_brain(handle, frame.tick()).unwrap();
        gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
        (tick, pending, evidence)
    };
    let (control, reference, _) = run(None);
    let (tick, pending, observed) = run(Some(request));
    assert_eq!(tick.selection, control.selection);
    assert_eq!(tick.factorized_motor_candidates, control.factorized_motor_candidates);
    assert_eq!(tick.selector_diagnostic, control.selector_diagnostic);
    assert_eq!(pending.canonical_digest(), reference.canonical_digest());
    let observed = observed.unwrap();
    assert_eq!(observed.gpu_weighted_family, after);
    assert!(observed.after_matches_gpu && observed.selected_for_eligibility);
    assert_eq!(observed.selected_family_candidates, [0]);
    let traces = observed.family_eligibility;
    assert_eq!(traces.active_nonzero, [0; 4]);
    assert_eq!(traces.staged_different, traces.staged_nonzero);
    assert_eq!(traces.staged_nonzero, std::array::from_fn(|i| if after[i] != 0.0 { traces.rows[i] } else { 0 }));
    let layout = GpuPhenotypeUpload::try_from(&brain).unwrap();
    assert_eq!(staged_inputs(pending, &layout, &frame, 0), [0.0; N]);
    // This cold fixture has neither a cognitive projection nor learned weights.
    let estimate = observed.projected_memory.unwrap();
    let selector = &tick.selector_diagnostic.as_ref().unwrap().candidates[0];
    close(estimate.clamped_after, selector.memory_context_delta.unwrap());
    let (_, unchanged, mismatch) = run(Some(GpuSelectorMemoryRequest { weighted_family_after: [0.0; 4], ..request }));
    assert_eq!(unchanged.canonical_digest(), reference.canonical_digest());
    let mismatch = mismatch.unwrap();
    assert!(!mismatch.after_matches_gpu && mismatch.projected_memory.is_none());
}

#[test]
fn ordinary_tiers_keep_their_twelve_memory_inputs_and_v2_checkpoints() {
    let mut gpu = backend();
    for capacity in [BrainCapacityClass::n512(), BrainCapacityClass::n1024(), BrainCapacityClass::n2048()] {
        let (brain, inputs) = scaffold(&capacity);
        let body = support::test_physiology(SEED, &brain).unwrap();
        let before = chemistry(&body, 1000, true);
        let first = draft(&before, 1);
        let mut memory = new_memory(&first);
        assert!(memory.recall_frame_with_drive_memory(&first, &brain, &before).is_err());
        let (frame, recall) = memory.recall_frame(&first).unwrap().finalize(first).unwrap();
        let handle = gpu.insert_brain(OWNER, brain.clone()).unwrap();
        let tick = dispatch(&mut gpu, handle, &brain, &body, &before, &frame, &recall);
        let patch = seal(handle, &inputs, &body, before, &frame, &recall, &tick);
        gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
        gpu.remove_brain(handle).unwrap();
        memory.observe_sealed_patch(&patch).unwrap();
        let asset = memory.export_active_bank().unwrap();
        assert_eq!(asset.schema_version, 2);
        assert!(asset.records[0].predicted_drive_delta_bits.is_none());
        let restored = MemorySidecarState::restore_portable(
            memory.profile(),
            *memory.compaction_checkpoint(),
            asset.clone(),
            None,
        )
        .unwrap();
        assert_eq!(restored.export_active_bank().unwrap(), asset);
        let probe = chemistry(&body, 1400, true);
        let query = draft(&probe, 1);
        let (frame, recall) = restored.recall_frame(&query).unwrap().finalize(query).unwrap();
        assert_eq!(frame.context().values().len(), 16);
        assert!(frame.context().values()[13] > 0.0);
        let handle = gpu.insert_brain(OWNER, brain.clone()).unwrap();
        let layout = GpuPhenotypeUpload::try_from(&brain).unwrap();
        let tick = dispatch(&mut gpu, handle, &brain, &body, &probe, &frame, &recall);
        let pending = gpu.snapshot_brain(handle, frame.tick()).unwrap();
        #[cfg(feature = "hot-shaders")]
        let evidence = gpu.candidate_logits_for_evidence(handle, &frame, tick.pending_eligibility.identity()).unwrap();
        assert_eq!(staged_inputs(pending, &layout, &frame, 0), [0.0; N]);
        eprintln!(
            "ordinary class {} selected logit {} with the original 12 memory lanes",
            capacity.id().raw(),
            tick.selection.logit
        );
        gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
        gpu.remove_brain(handle).unwrap();
        #[cfg(feature = "hot-shaders")]
        if let Some(reference) = std::env::var_os("ALIFE_REFERENCE_SHADER_DIR") {
            assert!(gpu.reload_shaders_from_dir_if_changed(std::path::Path::new(&reference)).unwrap());
            let old_handle = gpu.insert_brain(OWNER, brain.clone()).unwrap();
            let old_tick = dispatch(&mut gpu, old_handle, &brain, &body, &probe, &frame, &recall);
            let old =
                gpu.candidate_logits_for_evidence(old_handle, &frame, old_tick.pending_eligibility.identity()).unwrap();
            assert_eq!(
                evidence.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                old.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(tick.selection, old_tick.selection);
            let pending = gpu.snapshot_brain(old_handle, frame.tick()).unwrap();
            assert_eq!(staged_inputs(pending, &layout, &frame, 0), [0.0; N]);
            gpu.discard_pending_eligibility(old_handle, old_tick.pending_eligibility.identity()).unwrap();
            gpu.remove_brain(old_handle).unwrap();
            assert!(gpu.reload_shaders_from_disk_if_changed().unwrap());
            eprintln!("class {} matched reference shader logits bit for bit", capacity.id().raw());
        }
        if capacity.id() == BrainCapacityClass::N2048_ID {
            let ordinary = PhenotypeGrowthMigration::compile_n2048_to_n4096(&brain, &inputs).unwrap();
            let research = ordinary.clone().with_research_drive_memory().unwrap();
            let continued = MemorySidecarState::restore_portable_with_drive_memory(
                &research.phenotype,
                restored.profile(),
                *restored.compaction_checkpoint(),
                asset,
                None,
            )
            .unwrap();
            let query = draft(&probe, 1);
            let (enriched, extended) = continued
                .recall_frame_with_drive_memory(&query, &research.phenotype, &probe)
                .unwrap()
                .finalize(query)
                .unwrap();
            assert_eq!(enriched.context().research_drive_deltas().unwrap()[0], [0.0; N]);
            assert_eq!(extended.context(), recall.context());
            let run =
                |gpu: &mut GpuClosedLoopBackend, p: &BrainPhenotype, f: &PerceptionFrame, r: &FinalizedMemoryRecall| {
                    let handle = gpu.insert_research_brain(OWNER, p.clone()).unwrap();
                    let tick = dispatch(gpu, handle, p, &body, &probe, f, r);
                    gpu.discard_pending_eligibility(handle, tick.pending_eligibility.identity()).unwrap();
                    gpu.remove_brain(handle).unwrap();
                    tick.selection
                };
            let old = run(&mut gpu, &ordinary.phenotype, &frame, &recall);
            let new = run(&mut gpu, &research.phenotype, &enriched, &extended);
            assert_eq!(old, new);
            eprintln!("V2 carryover ordinary/research N4096 identical logit {}", new.logit);
            #[cfg(feature = "hot-shaders")]
            if let Some(reference) = std::env::var_os("ALIFE_REFERENCE_SHADER_DIR") {
                assert!(gpu.reload_shaders_from_dir_if_changed(std::path::Path::new(&reference)).unwrap());
                let previous = run(&mut gpu, &ordinary.phenotype, &frame, &recall);
                assert_eq!(old, previous);
                assert_eq!(old.logit.to_bits(), previous.logit.to_bits());
                assert!(gpu.reload_shaders_from_disk_if_changed().unwrap());
                eprintln!("unextended N4096 matched reference shader selection and logit");
            }
        }
    }
}
