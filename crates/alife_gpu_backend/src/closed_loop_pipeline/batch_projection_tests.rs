//! CPU-only coverage of the production preflight, including release builds.

use super::*;
use alife_core::{
    ActionCandidate, ActionTarget, BodySnapshot, BrainActivityPolicyV1, BrainDispatchIdentity, BrainGenome,
    CandidateActionFamily, CandidateFeatureVector, CandidateObservationRef, DevelopmentState, DurationTicks,
    GpuPressureSample, GpuPressureSampleInput, HomeostaticSnapshot, MemoryBank, MemoryBankConfig,
    NeuralReceptorEffects, NormalizedScalar, OrganismId, PerceptionFrameDraft, PhenotypeCompiler, Pose, SensorProfile,
    SensorProfileProvenance, SensoryAbiVersion, SensoryChannels, SensorySnapshot, Tick, Vec3f, Velocity,
};

struct Fixture {
    phenotype: BrainPhenotype,
    slots: Vec<GpuBrainSlot>,
    frames: Vec<PerceptionFrame>,
    decisions: Vec<NeuralThrottleDecision>,
    memories: Vec<GpuMemoryContextUpload>,
}

impl Fixture {
    fn new(capacity: BrainCapacityClass) -> Self {
        Self::with_profile(capacity, SensorProfile::PrivilegedAffordanceV1)
    }
    fn with_profile(capacity: BrainCapacityClass, profile: SensorProfile) -> Self {
        Self::with_rows(capacity, profile, 2, 1)
    }

    fn with_rows(
        capacity: BrainCapacityClass,
        profile: SensorProfile,
        rows: u32,
        object_profile_candidates: usize,
    ) -> Self {
        let genome = BrainGenome::scaffold(41, capacity.id());
        let development = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype = PhenotypeCompiler::compile(&genome, &capacity, &development, profile).unwrap();
        let mut plan = crate::GpuClassBucketPlan::new(capacity, rows).unwrap();
        let mut slots = Vec::new();
        let mut frames = Vec::new();
        let mut decisions = Vec::new();
        let mut memories = Vec::new();
        for row in 0..rows {
            let slot = plan.insert_phenotype(row, row + 7, &phenotype).unwrap();
            let owner = OrganismId(u64::from(row) + 1);
            let tick = Tick(100);
            let candidates = if profile == SensorProfile::GroundedTerrainObjectPortsV2 {
                (0..object_profile_candidates)
                    .map(|index| {
                        ActionCandidate::new(
                            index as u16,
                            ActionKind::Idle.canonical_id(),
                            ActionKind::Idle,
                            CandidateActionFamily::Idle,
                            CandidateObservationRef::None,
                            ActionTarget::NONE,
                            CandidateFeatureVector::zero(),
                            Confidence::new(1.0).unwrap(),
                            NormalizedScalar::new(0.0).unwrap(),
                            DurationTicks::new(1),
                            DurationTicks::new(1),
                        )
                        .unwrap()
                    })
                    .collect()
            } else {
                [(ActionKind::Idle, CandidateActionFamily::Idle), (ActionKind::Inspect, CandidateActionFamily::Inspect)]
                    .into_iter()
                    .enumerate()
                    .map(|(index, (kind, family))| {
                        let mut features = CandidateFeatureVector::zero();
                        features.0[0] = (row as f32 + 1.0) * (index as f32 - 0.5);
                        ActionCandidate::new(
                            index as u16,
                            kind.canonical_id(),
                            kind,
                            family,
                            CandidateObservationRef::None,
                            ActionTarget::NONE,
                            features,
                            Confidence::new(0.8).unwrap(),
                            NormalizedScalar::new(0.1).unwrap(),
                            DurationTicks::new(1),
                            DurationTicks::new(1),
                        )
                        .unwrap()
                    })
                    .collect()
            };
            let draft = PerceptionFrameDraft::new(
                owner,
                tick,
                profile,
                SensorySnapshot::new(owner, tick, Vec3f::ZERO, SensoryChannels::ZERO, Default::default()).unwrap(),
                BodySnapshot { pose: Pose::IDENTITY, velocity: Velocity::ZERO },
                HomeostaticSnapshot::baseline(tick),
                candidates,
                SensorProfileProvenance::new(profile, SensoryAbiVersion::CURRENT, tick).unwrap(),
                Vec::new(),
            )
            .unwrap();
            let bank =
                MemoryBank::new(MemoryBankConfig::new(8, 64, 4, 0.72, Confidence::new(0.0).unwrap()).unwrap()).unwrap();
            let (frame, recall) = bank.recall_frame(&draft).unwrap().finalize(draft).unwrap();
            let perception = GpuPerceptionUpload::try_from_frame(&frame, &slot, 0).unwrap();
            let memory = GpuMemoryContextUpload::try_from_finalized(&frame, &recall, perception.frame_binding, &slot)
                .unwrap()
                .bind_neural_receptor_effects(NeuralReceptorEffects {
                    source_tick: tick,
                    source_chemistry_version: 1,
                    interoceptive_gain: 0.5,
                    regional_excitability: 0.5,
                    projection_gain: 0.5,
                    local_threshold_shift: 0.25,
                    attention_gain: 0.5,
                    plasticity_appetitive: 0.0,
                    plasticity_aversive: 0.0,
                    structural_growth_gate: 0.0,
                    sleep_gate: 0.0,
                    consolidation_gate: 0.0,
                })
                .unwrap();
            let identity = BrainDispatchIdentity {
                organism_id_raw: owner.raw(),
                tick: tick.raw(),
                class_id_raw: capacity.id().raw(),
                handle_slot: slot.record().slot,
                handle_generation: slot.record().slot_generation,
                sequence_cursor: 1,
                dispatch_generation: 1,
                frame_digest: frame.frame_digest().0,
            };
            let policy = BrainActivityPolicyV1::production_v1();
            let pressure = GpuPressureSample::try_new(
                &policy,
                GpuPressureSampleInput {
                    identity,
                    source_dispatch_generation: 0,
                    source_frame_digest: [0; 4],
                    completed_gpu_time_ns: 0,
                    queue_depth: 0,
                    logical_heap_used: 0,
                    logical_heap_capacity: 1,
                    brain_atp_remaining_q16: 65_535,
                    brain_atp_capacity_q16: 65_535,
                },
            )
            .unwrap();
            decisions.push(
                NeuralThrottleDecision::derive(&policy, &phenotype, capacity.execution(), identity, pressure).unwrap(),
            );
            slots.push(slot);
            frames.push(frame);
            memories.push(memory);
        }
        Self { phenotype, slots, frames, decisions, memories }
    }

    fn build(&self, with_memory: bool) -> Result<GpuActiveBatchUpload, GpuClosedLoopError> {
        self.build_with_capacity(with_memory, GPU_REQUIRED_MAX_BUFFER_WORDS)
    }

    fn build_with_capacity(
        &self,
        with_memory: bool,
        payload_capacity: usize,
    ) -> Result<GpuActiveBatchUpload, GpuClosedLoopError> {
        self.build_for_rows(|_| with_memory, payload_capacity)
    }

    fn build_for_rows(
        &self,
        with_memory: impl Fn(usize) -> bool,
        payload_capacity: usize,
    ) -> Result<GpuActiveBatchUpload, GpuClosedLoopError> {
        let entries = (0..self.frames.len())
            .map(|row| GpuActiveBatchEntry {
                frame: &self.frames[row],
                slot: &self.slots[row],
                phenotype: &self.phenotype,
                activity: &self.decisions[row],
                memory_upload: with_memory(row).then_some(&self.memories[row]),
                active_eligibility_generation: 3 + row as u64,
            })
            .collect::<Vec<_>>();
        let sides = self
            .slots
            .iter()
            .map(|slot| {
                let record = slot.record();
                ((record.slot, record.slot_generation), record.slot % 2)
            })
            .collect();
        GpuActiveBatchUpload::try_from_views(
            &entries,
            37,
            11,
            &sides,
            GPU_REQUIRED_MAX_BUFFER_WORDS,
            payload_capacity,
            NonZeroU64::new(1).unwrap(),
            13,
        )
    }
}

#[test]
fn batch_projection_packs_context_preserves_bindings_and_rejects_malformed_memory() {
    let n2048 = BrainCapacityClass::n2048();
    let slots = u32::from(crate::GpuRuntimeProfile::production_v1().growth_chunk_slots);
    let arena = crate::GpuFixedClassArenaPlan::new(n2048, slots, 2 * 1024 * 1024 * 1024).unwrap();
    let mut wide = Fixture::with_rows(n2048, SensorProfile::GroundedTerrainObjectPortsV2, slots, MAX_ACTION_CANDIDATES);
    wide.memories.last_mut().unwrap().blockage_support.fill(0.75);
    let batch = wide.build_with_capacity(true, (arena.buffer_sizes().frame_payload_words / 4) as usize).unwrap();
    assert_eq!(batch.memory_context_bindings.len(), slots as usize);
    assert!(batch.memory_context_bindings.iter().all(Option::is_some));
    let end = *batch.frame_payload_row_ends.last().unwrap();
    assert_eq!(
        &batch.frame_payload_words[end - MAX_ACTION_CANDIDATES..end],
        &[0.75_f32.to_bits(); MAX_ACTION_CANDIDATES]
    );
    validate_dispatch(wide.phenotype.neuron_count(), &batch).unwrap();

    for capacity in BrainCapacityClass::production_classes() {
        let fixture = Fixture::new(capacity);
        for with_memory in [false, true] {
            let batch = fixture.build(with_memory).unwrap();
            assert_eq!(batch.row_count(), 2);
            assert_eq!(&batch.frame_payload_words[..37], &[0; 37]);
            for row in 0..2 {
                let frame = &fixture.frames[row];
                let slot = &fixture.slots[row];
                let header = &batch.headers[row];
                let mut local = GpuPerceptionUpload::try_from_frame(frame, slot, row as u32).unwrap();
                local.rebase((row * GPU_ACTIVE_DISPATCH_ROW_WORDS) as u32, header.sensory_offset).unwrap();
                assert_eq!(header.slot, local.header.slot);
                assert_eq!(header.candidate_offset, local.header.candidate_offset);
                let prefix = local.frame_payload_words.len() - 256;
                let start = header.sensory_offset as usize;
                assert_eq!(&batch.frame_payload_words[start..start + prefix], &local.frame_payload_words[..prefix]);
                assert_eq!(batch.memory_context_bindings[row].is_some(), with_memory);
            }
        }
    }

    let mut fixture = Fixture::new(BrainCapacityClass::n512());
    let valid = fixture.memories[1].clone();
    let mutations: [fn(&mut GpuMemoryContextUpload); 9] = [
        |memory| memory.header.slot_generation += 1,
        |memory| memory.perception_binding.tick = Tick(101),
        |memory| memory.records[0].target_latent[0] = f32::NAN,
        |memory| memory.records[0].family_value[0] = 0.5,
        |memory| memory.records[0].candidate_index += 1,
        |memory| {
            memory.records.pop();
        },
        |memory| memory.cognitive_records[0].values[0] = f32::INFINITY,
        |memory| {
            memory.cognitive_records.pop();
        },
        |memory| memory.neural_receptor_effects.as_mut().unwrap().source_tick = Tick(99),
    ];
    for mutate in mutations {
        fixture.memories[1] = valid.clone();
        mutate(&mut fixture.memories[1]);
        let before = format!("{:?}", fixture.memories);
        assert!(fixture.build(true).is_err());
        assert_eq!(format!("{:?}", fixture.memories), before);
    }
    fixture.memories[1] = valid;
    fixture.build(true).unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn selector_logits_only_fit_a_full_batch_without_detail_payload() {
    let slots = u32::from(crate::GpuRuntimeProfile::production_v1().growth_chunk_slots);
    let fixture = Fixture::with_rows(
        BrainCapacityClass::n2048(),
        SensorProfile::GroundedTerrainObjectPortsV2,
        slots,
        MAX_ACTION_CANDIDATES,
    );
    let mut batch = fixture.build(true).unwrap();
    let all = slots as usize * MAX_ACTION_CANDIDATES;
    let bytes = batch.selector_diagnostic_bytes().unwrap();
    assert_eq!(bytes, (all * 8) as u64);
    let words: Vec<_> = (0..(all as u32 * 2)).collect();
    let decode = GpuClosedLoopPipelines::decode_selector_diagnostics;
    let rows = decode(&batch, &words).unwrap();
    assert_eq!(rows.len(), slots as usize);
    for (i, row) in rows.iter().enumerate() {
        let start = i * MAX_ACTION_CANDIDATES;
        assert_eq!(row.pre_context_logit_bits, words[start..start + MAX_ACTION_CANDIDATES]);
        assert_eq!(row.final_logit_bits, words[all + start..all + start + MAX_ACTION_CANDIDATES]);
        assert!(row.contributions.is_empty() && row.requested_candidate_indices.is_empty());
    }
    assert!(decode(&batch, &words[1..]).is_err());
    let mut extra = words.clone();
    extra.push(0);
    assert!(decode(&batch, &extra).is_err());
    // Lost contribution evidence must never be decoded as a logits-only row.
    batch.selector_diagnostic_requests[0].push(0);
    assert!(decode(&batch, &words).is_err());
    batch.selector_diagnostic_requests[0].clear();
    batch.headers[0].reserved = 1;
    assert!(decode(&batch, &words).is_err());
    batch.headers[0].reserved = 0;
    batch.selector_diagnostic_offsets[0] = 1;
    assert!(decode(&batch, &words).is_err());
    batch.selector_diagnostic_offsets[0] = 0;
    batch.selector_diagnostic_word_counts[0] = 1;
    assert!(decode(&batch, &extra).is_err());
    assert!(selector_diagnostic_sparse_block(&[384], &[]).is_err());
}
