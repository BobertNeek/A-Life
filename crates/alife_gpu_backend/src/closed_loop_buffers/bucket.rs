use std::collections::{BTreeMap, VecDeque};
use std::mem::size_of;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use crate::closed_loop_memory::GpuMemoryChannelPlan;
use alife_core::{
    BrainCapacityClass, BrainPhenotype, DendriticBranchSet, MAX_DENDRITIC_BRANCHES_PER_NEURON, MAX_DENDRITIC_INPUTS,
    MAX_REPLAY_CAPTURE_SYNAPSES,
};

#[cfg(feature = "gpu-tests")]
use crate::closed_loop_v11::GpuV11MutableStateProbe;
use crate::closed_loop_v11::{
    AddLifetimeSynapse, GpuLiveTopologyCheckpointV1, GpuV11Checkpoint, GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION,
};

use super::{
    GpuBrainSlotExtensionRecord, GpuBrainSlotRecord, GpuClosedLoopError, GpuDecoderEligibilityMetadata,
    GpuDecoderFamilyRecord, GpuDecoderWeightIndexRecord, GpuDendriticBranchRecord, GpuDendriticInputRecord,
    GpuPhenotypeIdentityRecord, GpuPhenotypeUpload, GpuPlasticityReceptorRecord, GpuReplayCaptureIdentityRecord,
    GpuReplaySynapseSpanRecord, GpuSleepParameterRecord, GpuSlotLearningStateRecord, GpuSynapseLearningMetadata,
    GpuVNextConfigRecord, GpuVNextSparseEdgeRecord, GPU_CLOSED_LOOP_LAYOUT_VERSION, GPU_DENDRITIC_BRANCH_RECORD_WORDS,
    GPU_DENDRITIC_INPUT_RECORD_WORDS, GPU_NO_EXTENSION_SENTINEL, GPU_VNEXT_CONFIG_WORDS, GPU_VNEXT_KV_WORDS,
    GPU_VNEXT_MAGIC_V1, GPU_VNEXT_SPARSE_EDGE_WORDS, GPU_VNEXT_STATE_WORDS,
};

use crate::{
    add_u32, add_u64, add_usize, join_u64, mul_u32, mul_u64, mul_usize, sub_u64, sum_u64, to_u32, to_usize, GpuResult,
};

const GPU_PENDING_ELIGIBILITY_RECORD_WORDS: u32 = 36;
const GPU_REPLAY_EVENT_RECORD_WORDS: u32 = words_of::<super::GpuReplayEventRecord>() as u32;

const fn words_of<T>() -> usize {
    size_of::<T>() / 4
}

static NEXT_BUCKET_OWNERSHIP_TOKEN: AtomicU64 = AtomicU64::new(1);
static NEXT_BUFFER_SET_TOKEN: AtomicU64 = AtomicU64::new(1);

const OVF: GpuClosedLoopError = GpuClosedLoopError::ArithmeticOverflow;
const BAD: GpuClosedLoopError = GpuClosedLoopError::MalformedUpload;
const CAP: GpuClosedLoopError = GpuClosedLoopError::CapacityExceeded;
const STALE: GpuClosedLoopError = GpuClosedLoopError::StaleOrForeignHandle;

fn dendritic_branch_capacity(neuron_count: u32) -> GpuResult<u32> {
    Ok(mul_u32(neuron_count, MAX_DENDRITIC_BRANCHES_PER_NEURON as u32)?
        .min(alife_core::dendritic::max_dendritic_branches(neuron_count) as u32))
}

fn dendritic_branch_plan_words(neuron_count: u32) -> GpuResult<u32> {
    let cap = dendritic_branch_capacity(neuron_count)?;
    let offsets = add_u32(neuron_count, 1)?;
    let descs = mul_u32(cap, GPU_DENDRITIC_BRANCH_RECORD_WORDS)?;
    let inputs = mul_u32(mul_u32(cap, MAX_DENDRITIC_INPUTS as u32)?, GPU_DENDRITIC_INPUT_RECORD_WORDS)?;
    add_u32(add_u32(add_u32(1, offsets)?, descs)?, inputs)
}

fn vnext_plan_words(neuron_count: u32) -> GpuResult<u32> {
    let offsets = add_u32(neuron_count, 1)?;
    let edges =
        mul_u32(alife_core::dendritic::max_vnext_sparse_edges(neuron_count) as u32, GPU_VNEXT_SPARSE_EDGE_WORDS)?;
    add_u32(add_u32(GPU_VNEXT_CONFIG_WORDS, offsets)?, edges)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuTypedCounts {
    pub encoder_plans: usize,
    pub encoder_assignments: usize,
    pub encoder_target_offsets: usize,
    pub neuron_dynamics: usize,
    pub projections: usize,
    pub route_metadata: usize,
    pub target_offsets: usize,
    pub source_indices: usize,
    pub route_indices: usize,
    pub decoder_plans: usize,
    pub decoder_families: usize,
    pub decoder_weight_indices: usize,
    pub memory_channel_plans: usize,
    pub memory_weight_indices: usize,
    pub plasticity_receptors: usize,
    pub synapse_learning_metadata: usize,
    pub decoder_eligibility_metadata: usize,
    pub replay_capture_synapses: usize,
    pub sleep_parameters: usize,
}

impl GpuTypedCounts {
    fn from_upload(u: &GpuPhenotypeUpload) -> Self {
        Self {
            encoder_plans: u.encoder_plans.len(),
            encoder_assignments: u.encoder_assignments.len(),
            encoder_target_offsets: u.encoder_target_offsets.len(),
            neuron_dynamics: u.neuron_dynamics.len(),
            projections: u.projections.len(),
            route_metadata: u.route_metadata.len(),
            target_offsets: u.target_offsets.len(),
            source_indices: u.source_indices.len(),
            route_indices: u.route_indices.len(),
            decoder_plans: u.decoder_plans.len(),
            decoder_families: u.decoder_families.len(),
            decoder_weight_indices: u.decoder_weight_indices.len(),
            memory_channel_plans: u.memory_channel_plans.len(),
            memory_weight_indices: u.memory_weight_indices.len(),
            plasticity_receptors: u.plasticity_receptors.len(),
            synapse_learning_metadata: u.synapse_learning_metadata.len(),
            decoder_eligibility_metadata: u.decoder_eligibility_metadata.len(),
            replay_capture_synapses: u.replay_capture_local_synapse_ids.len(),
            sleep_parameters: u.sleep_parameters.len(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuSlotWordRanges {
    pub encoder_plan_words: Range<u32>,
    pub encoder_assignment_words: Range<u32>,
    pub encoder_target_offset_words: Range<u32>,
    pub neuron_dynamics_words: Range<u32>,
    pub projection_words: Range<u32>,
    pub route_metadata_words: Range<u32>,
    pub target_offset_words: Range<u32>,
    pub source_index_words: Range<u32>,
    pub route_index_words: Range<u32>,
    pub decoder_plan_words: Range<u32>,
    pub decoder_family_words: Range<u32>,
    pub decoder_weight_index_words: Range<u32>,
    pub memory_channel_plan_words: Range<u32>,
    pub memory_weight_index_words: Range<u32>,
    pub receptor_words: Range<u32>,
    pub synapse_learning_metadata_words: Range<u32>,
    pub decoder_eligibility_metadata_words: Range<u32>,
    pub replay_plan_identity_words: Range<u32>,
    pub sleep_parameter_words: Range<u32>,
    pub dendritic_branch_words: Range<u32>,
    pub vnext_plan_words: Range<u32>,
    pub genetic_weight_words: Range<u32>,
    pub alpha_words: Range<u32>,
    pub activation_a_words: Range<u32>,
    pub activation_b_words: Range<u32>,
    pub accumulator_words: Range<u32>,
    pub homeostasis_words: Range<u32>,
    pub lifetime_weight_words: Range<u32>,
    pub fast_weight_words: Range<u32>,
    pub recurrent_eligibility_words: Range<u32>,
    pub decoder_eligibility_words: Range<u32>,
    pub lifetime_weight_bank_1_words: Range<u32>,
    pub fast_weight_bank_1_words: Range<u32>,
    pub recurrent_eligibility_bank_1_words: Range<u32>,
    pub decoder_eligibility_bank_1_words: Range<u32>,
    pub encoded_input_words: Range<u32>,
    pub candidate_logit_words: Range<u32>,
    pub diagnostic_words: Range<u32>,
    pub selection_words: Range<u32>,
    pub speech_payload_words: Range<u32>,
    pub extension_words: Range<u32>,
    pub learning_state_words: Range<u32>,
    pub pending_eligibility_words: Range<u32>,
    pub replay_event_words: Range<u32>,
    pub replay_sample_words: Range<u32>,
    pub replay_span_words: Range<u32>,
    pub vnext_state_words: Range<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuBrainSlot {
    record: GpuBrainSlotRecord,
    identity: GpuPhenotypeIdentityRecord,
    counts: GpuTypedCounts,
    ranges: GpuSlotWordRanges,
    decoder_input_stride: u32,
    sensor_profile_raw: u32,
    cognitive_channels: bool,
    grounded_orientation_repertoire: bool,
    brain_slot_index: u32,
    bucket_ownership_token: u64,
}

impl GpuBrainSlot {
    pub(crate) const fn cognitive_channels(&self) -> bool {
        self.cognitive_channels
    }
    pub(crate) const fn grounded_orientation_repertoire(&self) -> bool {
        self.grounded_orientation_repertoire
    }
    pub const fn sensor_profile_raw(&self) -> u32 {
        self.sensor_profile_raw
    }
    alife_core::ref_getters! { record: &GpuBrainSlotRecord, identity: &GpuPhenotypeIdentityRecord }
    pub const fn typed_counts(&self) -> &GpuTypedCounts {
        &self.counts
    }
    pub const fn word_ranges(&self) -> &GpuSlotWordRanges {
        &self.ranges
    }
    alife_core::copy_getters! { decoder_input_stride: u32, brain_slot_index: u32 }
}

#[derive(Debug)]
pub struct GpuClassBucketPlan {
    fixed: GpuFixedClassArenaPlan,
    slots: Vec<Option<GpuBrainSlot>>,
}

fn validated_capacity(phenotype: &BrainPhenotype) -> GpuResult<BrainCapacityClass> {
    let capacity = BrainCapacityClass::production_for_id(phenotype.brain_class_id())
        .map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    phenotype.validate_against(&capacity).map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    Ok(capacity)
}

impl GpuClassBucketPlan {
    pub fn for_phenotype(phenotype: &BrainPhenotype) -> GpuResult<Self> {
        let mut plan = Self::new(validated_capacity(phenotype)?, 1)?;
        plan.insert_phenotype(0, 1, phenotype)?;
        Ok(plan)
    }

    pub fn slot_allocation_receipt(&self) -> GpuResult<crate::GpuSlotAllocationReceipt> {
        GpuFixedClassArenaPlan::new(*self.fixed.capacity(), 1, u64::MAX)?.slot_allocation_receipt()
    }

    pub fn validate_adapter(phenotype: &BrainPhenotype, runtime: &crate::GpuRuntimeBudget) -> GpuResult<()> {
        runtime.validate_for(validated_capacity(phenotype)?.execution()).map_err(|_| CAP)
    }

    pub fn new(capacity: BrainCapacityClass, slot_capacity: u32) -> GpuResult<Self> {
        let fixed = GpuFixedClassArenaPlan::new(capacity, slot_capacity, u64::MAX)?;
        let slot_count = usize::try_from(slot_capacity).map_err(|_| CAP)?;
        let mut slots = Vec::new();
        slots.try_reserve_exact(slot_count).map_err(|_| CAP)?;
        slots.resize(slot_count, None);
        Ok(Self { fixed, slots })
    }

    pub fn insert_phenotype(
        &mut self,
        slot: u32,
        generation: u32,
        phenotype: &BrainPhenotype,
    ) -> GpuResult<GpuBrainSlot> {
        bail_if!(
            generation == 0
                || slot >= self.fixed.slot_capacity()
                || self.slots[slot as usize].is_some()
                || phenotype.brain_class_id() != self.fixed.capacity().id(),
            STALE
        );
        let brain = self.fixed.prepare_slot_upload(slot, generation, phenotype)?.brain_slot().clone();
        self.slots[slot as usize] = Some(brain.clone());
        Ok(brain)
    }
}

fn make_slot_extension(
    r: &GpuSlotWordRanges,
    c: &GpuTypedCounts,
    recurrent_synapse_count: u32,
) -> GpuResult<GpuBrainSlotExtensionRecord> {
    Ok(GpuBrainSlotExtensionRecord {
        schema_version: GPU_CLOSED_LOOP_LAYOUT_VERSION,
        projection_count: to_u32(c.projections)?,
        decoder_synapse_local_start: recurrent_synapse_count,
        decoder_synapse_count: to_u32(c.decoder_eligibility_metadata)?,
        receptor_offset: r.receptor_words.start,
        decoder_input_plan_offset: r.decoder_plan_words.start,
        decoder_metadata_offset: r.decoder_eligibility_metadata_words.start,
        synapse_metadata_offset: r.synapse_learning_metadata_words.start,
        recurrent_eligibility_bank_1_offset: r.recurrent_eligibility_bank_1_words.start,
        decoder_eligibility_bank_1_offset: r.decoder_eligibility_bank_1_words.start,
        fast_bank_1_offset: r.fast_weight_bank_1_words.start,
        lifetime_bank_1_offset: r.lifetime_weight_bank_1_words.start,
        sleep_parameter_offset: r.sleep_parameter_words.start,
        memory_plan_offset: if c.memory_channel_plans == 1 {
            r.memory_channel_plan_words.start
        } else {
            GPU_NO_EXTENSION_SENTINEL
        },
        memory_weight_map_offset: if c.memory_weight_indices > 0 {
            r.memory_weight_index_words.start
        } else {
            GPU_NO_EXTENSION_SENTINEL
        },
        learning_state_offset: r.learning_state_words.start,
        pending_eligibility_offset: r.pending_eligibility_words.start,
        replay_plan_identity_offset: r.replay_plan_identity_words.start,
        reserved0: r.speech_payload_words.start,
        reserved1: r.dendritic_branch_words.start,
    })
}

fn write_vnext_plan_words(
    dest: &mut [u32],
    plan_base: u32,
    range: &Range<u32>,
    neuron_count: u32,
    config: &alife_core::VNextNeuralConfig,
    sparse_edges: &[crate::GpuV11SparseEdge],
) -> GpuResult<()> {
    config.validate_for_neuron_count(neuron_count).map_err(|_| BAD)?;
    bail_if!(sparse_edges.len() > alife_core::dendritic::max_vnext_sparse_edges(neuron_count), CAP);
    let local_start = range.start.checked_sub(plan_base).ok_or(BAD)? as usize;
    let local_end = range.end.checked_sub(plan_base).ok_or(BAD)? as usize;
    dest.get_mut(local_start..local_end).ok_or(CAP)?.fill(0);

    if config.is_enabled() || !sparse_edges.is_empty() {
        let mut sorted = sparse_edges.to_vec();
        sorted.sort_by_key(|e| (e.target, e.source, e.route));
        let cfg_rec = GpuVNextConfigRecord {
            magic_version: GPU_VNEXT_MAGIC_V1,
            flags: config.flags_u32(!sorted.is_empty()),
            max_ponder_microsteps: u32::from(config.max_ponder_microsteps),
            ponder_conflict_margin_bits: config.ponder_conflict_margin.to_bits(),
            inner_speech_gain_bits: config.inner_speech_gain.to_bits(),
            kv_decay_bits: config.kv_decay.to_bits(),
            kv_write_gain_bits: config.kv_write_gain.to_bits(),
            kv_read_gain_bits: config.kv_read_gain.to_bits(),
            kv_write_gate_neuron: config.kv_write_gate_neuron,
            kv_reset_gate_neuron: config.kv_reset_gate_neuron,
            consequence_rollout_gain_bits: config.consequence_rollout_gain.to_bits(),
            sparse_edge_count: to_u32(sorted.len())?,
            semantic_role_gain_bits: config.semantic_role_gain.to_bits(),
            lexical_mirror_gain_bits: config.lexical_mirror_gain.to_bits(),
            reserved: [0; 2],
        };
        store_pod_at(dest, plan_base, range.start, &cfg_rec)?;
        let mut target_offsets = vec![0_u32; neuron_count as usize + 1];
        for e in &sorted {
            bail_if!(e.source >= neuron_count || e.target >= neuron_count || !e.weight.is_finite(), BAD);
            target_offsets[e.target as usize + 1] += 1;
        }
        for i in 1..target_offsets.len() {
            target_offsets[i] += target_offsets[i - 1];
        }
        let offsets_start = add_u32(range.start, GPU_VNEXT_CONFIG_WORDS)?;
        store_words_at(dest, plan_base, offsets_start, &target_offsets)?;
        let edge_recs: Vec<_> = sorted
            .iter()
            .map(|e| GpuVNextSparseEdgeRecord {
                source: e.source,
                target: e.target,
                weight_bits: e.weight.to_bits(),
                route: e.route,
            })
            .collect();
        if !edge_recs.is_empty() {
            store_pod_slice_at(dest, plan_base, add_u32(offsets_start, neuron_count + 1)?, &edge_recs)?;
        }
    }
    Ok(())
}

#[cfg(feature = "hot-weight-workbench")]
pub(crate) fn pack_dendritic_and_vnext_plan_words(
    ranges: &GpuFixedSlotRanges,
    neuron_count: u32,
    branches: &DendriticBranchSet,
    config: &alife_core::VNextNeuralConfig,
    sparse_edges: &[crate::GpuV11SparseEdge],
) -> GpuResult<Vec<u32>> {
    let (b_range, v_range) = (&ranges.layout.dendritic_branch_words, &ranges.layout.vnext_plan_words);
    bail_if!(v_range.start != b_range.end || v_range.end < b_range.start, BAD);
    let mut words = vec![0_u32; to_usize(v_range.end - b_range.start)?];
    write_dendritic_branch_plan(&mut words, b_range.start, b_range, neuron_count, branches)?;
    write_vnext_plan_words(&mut words, b_range.start, v_range, neuron_count, config, sparse_edges)?;
    Ok(words)
}

fn write_dendritic_branch_plan(
    dest: &mut [u32],
    base: u32,
    range: &Range<u32>,
    neuron_count: u32,
    branches: &DendriticBranchSet,
) -> GpuResult<()> {
    let cap = dendritic_branch_capacity(neuron_count)?;
    let allocated = to_usize(range.end - range.start)?;
    bail_if!(
        allocated < dendritic_branch_plan_words(neuron_count)? as usize || branches.branches().len() > cap as usize,
        CAP
    );
    let local_start = range.start.checked_sub(base).ok_or(BAD)? as usize;
    dest.get_mut(local_start..add_usize(local_start, allocated)?).ok_or(CAP)?.fill(0);
    store_words_at(dest, base, range.start, &[to_u32(branches.branches().len())?])?;
    let (target_offset_start, target_offset_count) = (add_u32(range.start, 1)?, add_u32(neuron_count, 1)?);
    let descriptor_start = add_u32(target_offset_start, target_offset_count)?;
    let input_start = add_u32(descriptor_start, mul_u32(cap, GPU_DENDRITIC_BRANCH_RECORD_WORDS)?)?;
    let mut target_offsets = vec![0_u32; to_usize(target_offset_count)?];
    for (idx, branch) in branches.branches().iter().enumerate() {
        bail_if!(
            branch.target >= neuron_count
                || !branch.threshold.is_finite()
                || !branch.output_gain.is_finite()
                || branch.inputs.is_empty()
                || branch.inputs.len() > MAX_DENDRITIC_INPUTS
                || branch.inputs.iter().any(|i| i.source >= neuron_count || !i.weight.is_finite()),
            BAD
        );
        let t_off = add_usize(to_usize(branch.target)?, 1)?;
        target_offsets[t_off] = add_u32(target_offsets[t_off], 1)?;
        let idx_u32 = to_u32(idx)?;
        let desc_off = add_u32(descriptor_start, mul_u32(idx_u32, GPU_DENDRITIC_BRANCH_RECORD_WORDS)?)?;
        let inp_off = add_u32(
            input_start,
            mul_u32(mul_u32(idx_u32, MAX_DENDRITIC_INPUTS as u32)?, GPU_DENDRITIC_INPUT_RECORD_WORDS)?,
        )?;
        store_pod_at(
            dest,
            base,
            desc_off,
            &GpuDendriticBranchRecord {
                target: branch.target,
                threshold_bits: branch.threshold.to_bits(),
                output_gain_bits: branch.output_gain.to_bits(),
                input_offset: inp_off,
                input_count: to_u32(branch.inputs.len())?,
                reserved0: 0,
                reserved1: 0,
                reserved2: 0,
            },
        )?;
        let inp_recs: Vec<_> = branch
            .inputs
            .iter()
            .map(|inp| GpuDendriticInputRecord {
                source: inp.source,
                weight_bits: inp.weight.to_bits(),
                reserved0: 0,
                reserved1: 0,
            })
            .collect();
        store_pod_slice_at(dest, base, inp_off, &inp_recs)?;
    }
    for i in 1..target_offsets.len() {
        target_offsets[i] = add_u32(target_offsets[i], target_offsets[i - 1])?;
    }
    store_words_at(dest, base, target_offset_start, &target_offsets)?;
    validate_dendritic_branch_plan(dest, base, range, neuron_count)
}

fn validate_dendritic_branch_plan(
    plan_words: &[u32],
    plan_base: u32,
    range: &Range<u32>,
    neuron_count: u32,
) -> GpuResult<()> {
    let allocated = to_usize(range.end - range.start)?;
    let cap = dendritic_branch_capacity(neuron_count)?;
    bail_if!(allocated < to_usize(dendritic_branch_plan_words(neuron_count)?)?, BAD);
    let local_start = to_usize(range.start - plan_base)?;
    let heap = plan_words.get(local_start..add_usize(local_start, allocated)?).ok_or(BAD)?;
    let count = *heap.first().ok_or(BAD)?;
    let target_offset_count = add_usize(to_usize(neuron_count)?, 1)?;
    let target_offsets = heap.get(1..1 + target_offset_count).ok_or(BAD)?;
    bail_if!(
        count > cap
            || target_offsets.first() != Some(&0)
            || target_offsets.last() != Some(&count)
            || target_offsets.windows(2).any(|w| w[0] > w[1] || w[1] > count),
        BAD
    );
    let descriptor_start = add_u32(add_u32(range.start, 1)?, to_u32(target_offset_count)?)?;
    let input_start = add_u32(descriptor_start, mul_u32(cap, GPU_DENDRITIC_BRANCH_RECORD_WORDS)?)?;
    for index in 0..count {
        let d = read_pod_at::<GpuDendriticBranchRecord>(
            plan_words,
            plan_base,
            add_u32(descriptor_start, mul_u32(index, GPU_DENDRITIC_BRANCH_RECORD_WORDS)?)?,
        )?;
        let inp_words = mul_u32(d.input_count, GPU_DENDRITIC_INPUT_RECORD_WORDS)?;
        bail_if!(
            d.target >= neuron_count
                || d.input_count == 0
                || d.input_count > MAX_DENDRITIC_INPUTS as u32
                || !f32::from_bits(d.threshold_bits).is_finite()
                || !f32::from_bits(d.output_gain_bits).is_finite()
                || (d.reserved0 | d.reserved1 | d.reserved2) != 0
                || d.input_offset < input_start
                || usize::try_from(d.target).ok().and_then(|t| target_offsets.get(t)).is_none_or(|&s| index < s)
                || usize::try_from(d.target).ok().and_then(|t| target_offsets.get(t + 1)).is_none_or(|&e| index >= e)
                || d.input_offset.checked_add(inp_words).is_none_or(|end| end > range.end),
            BAD
        );
        for ii in 0..d.input_count {
            let inp = read_pod_at::<GpuDendriticInputRecord>(
                plan_words,
                plan_base,
                add_u32(d.input_offset, mul_u32(ii, GPU_DENDRITIC_INPUT_RECORD_WORDS)?)?,
            )?;
            bail_if!(
                inp.source >= neuron_count
                    || !f32::from_bits(inp.weight_bits).is_finite()
                    || (inp.reserved0 | inp.reserved1) != 0,
                BAD
            );
        }
    }
    Ok(())
}

fn make_learning_state(
    ranges: &GpuSlotWordRanges,
    replay_event_capacity: u32,
    replay_sample_capacity: u32,
    replay_span_count: u32,
) -> GpuSlotLearningStateRecord {
    GpuSlotLearningStateRecord {
        schema_version: u32::from(alife_core::SchemaVersions::CURRENT.learning.raw()),
        active_weight_bank: 0,
        active_eligibility_bank: 0,
        pending_valid: 0,
        active_weight_generation_lo: 1,
        active_weight_generation_hi: 0,
        active_eligibility_generation_lo: 1,
        active_eligibility_generation_hi: 0,
        inactive_eligibility_generation_lo: 0,
        inactive_eligibility_generation_hi: 0,
        replay_generation_lo: 1,
        replay_generation_hi: 0,
        replay_cursor: 0,
        replay_event_count: 0,
        replay_event_capacity,
        replay_sample_capacity,
        replay_span_count,
        replay_event_rows_offset: ranges.replay_event_words.start,
        replay_sample_offset: ranges.replay_sample_words.start,
        replay_span_offset: ranges.replay_span_words.start,
        replay_plan_identity_offset: ranges.replay_plan_identity_words.start,
        pending_eligibility_offset: ranges.pending_eligibility_words.start,
        transaction_generation_lo: 1,
        transaction_generation_hi: 0,
    }
}

fn make_replay_spans(local_synapse_ids: &[u32], event_capacity: u32) -> GpuResult<Vec<GpuReplaySynapseSpanRecord>> {
    local_synapse_ids
        .iter()
        .enumerate()
        .map(|(i, &local_synapse_id)| {
            Ok(GpuReplaySynapseSpanRecord {
                local_synapse_id,
                sample_start: mul_u32(to_u32(i)?, event_capacity)?,
                sample_count: 0,
                reserved: 0,
            })
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn validate_learning_slot_layout(
    record: &GpuBrainSlotRecord,
    counts: &GpuTypedCounts,
    ranges: &GpuSlotWordRanges,
    plan_words: &[u32],
    plan_base: u32,
    weight_words: &[u32],
    weight_base: u32,
    mutable_words: &[u32],
    mutable_base: u32,
) -> GpuResult<()> {
    let synapse_count = to_usize(record.synapse_count)?;
    let recurrent_count = to_usize(record.recurrent_synapse_count)?;
    let decoder_count = synapse_count.checked_sub(recurrent_count).ok_or(BAD)?;
    bail_if!(
        counts.synapse_learning_metadata != synapse_count
            || counts.decoder_eligibility_metadata != decoder_count
            || counts.plasticity_receptors == 0
            || counts.memory_channel_plans != 1
            || counts.memory_weight_indices == 0,
        BAD
    );

    validate_active_range(weight_words, weight_base, &ranges.genetic_weight_words, synapse_count)?;
    validate_active_range(weight_words, weight_base, &ranges.alpha_words, synapse_count)?;
    validate_dendritic_branch_plan(plan_words, plan_base, &ranges.dendritic_branch_words, record.neuron_count)?;
    for (range, active) in [
        (&ranges.memory_channel_plan_words, counts.memory_channel_plans * 8),
        (&ranges.memory_weight_index_words, counts.memory_weight_indices),
        (&ranges.receptor_words, counts.plasticity_receptors * 16),
        (&ranges.synapse_learning_metadata_words, counts.synapse_learning_metadata * 8),
        (&ranges.decoder_eligibility_metadata_words, counts.decoder_eligibility_metadata * 8),
        (&ranges.replay_plan_identity_words, 8),
        (&ranges.sleep_parameter_words, counts.sleep_parameters * words_of::<GpuSleepParameterRecord>()),
    ] {
        validate_active_range(plan_words, plan_base, range, active)?;
    }
    for (range, active) in [
        (&ranges.lifetime_weight_words, synapse_count),
        (&ranges.fast_weight_words, synapse_count),
        (&ranges.recurrent_eligibility_words, recurrent_count),
        (&ranges.decoder_eligibility_words, decoder_count),
        (&ranges.lifetime_weight_bank_1_words, synapse_count),
        (&ranges.fast_weight_bank_1_words, synapse_count),
        (&ranges.recurrent_eligibility_bank_1_words, recurrent_count),
        (&ranges.decoder_eligibility_bank_1_words, decoder_count),
        (&ranges.speech_payload_words, words_of::<crate::GpuSpeechPayloadRecord>()),
        (&ranges.extension_words, words_of::<GpuBrainSlotExtensionRecord>()),
        (&ranges.learning_state_words, words_of::<GpuSlotLearningStateRecord>()),
        (&ranges.pending_eligibility_words, GPU_PENDING_ELIGIBILITY_RECORD_WORDS as usize),
    ] {
        validate_active_range(mutable_words, mutable_base, range, active)?;
    }

    let ext: GpuBrainSlotExtensionRecord = read_pod_at(mutable_words, mutable_base, ranges.extension_words.start)?;
    bail_if!(
        (
            record.genetic_weight_offset,
            record.alpha_offset,
            record.lifetime_weight_offset,
            record.fast_weight_offset,
            record.recurrent_eligibility_offset,
            record.decoder_eligibility_offset,
            record.extension_record_offset,
        ) != (
            ranges.genetic_weight_words.start,
            ranges.alpha_words.start,
            ranges.lifetime_weight_words.start,
            ranges.fast_weight_words.start,
            ranges.recurrent_eligibility_words.start,
            ranges.decoder_eligibility_words.start,
            ranges.extension_words.start,
        ) || ext != make_slot_extension(ranges, counts, record.recurrent_synapse_count)?,
        BAD
    );

    let state: GpuSlotLearningStateRecord = read_pod_at(mutable_words, mutable_base, ext.learning_state_offset)?;
    let learning_schema = u32::from(alife_core::SchemaVersions::CURRENT.learning.raw());
    bail_if!(
        state.schema_version != learning_schema
            || state.active_weight_bank > 1
            || state.active_eligibility_bank > 1
            || state.pending_valid > 1
            || join_u64(state.active_weight_generation_lo, state.active_weight_generation_hi) == 0
            || join_u64(state.active_eligibility_generation_lo, state.active_eligibility_generation_hi) == 0
            || join_u64(state.replay_generation_lo, state.replay_generation_hi) == 0
            || join_u64(state.transaction_generation_lo, state.transaction_generation_hi) == 0
            || state.replay_event_capacity == 0
            || state.replay_span_count != to_u32(counts.replay_capture_synapses)?
            || state.replay_span_count == 0
            || state.replay_sample_capacity != mul_u32(state.replay_event_capacity, state.replay_span_count)?
            || state.replay_cursor >= state.replay_event_capacity
            || state.replay_event_count > state.replay_event_capacity
            || (
                state.replay_event_rows_offset,
                state.replay_sample_offset,
                state.replay_span_offset,
                state.replay_plan_identity_offset,
                state.pending_eligibility_offset,
            ) != (
                ranges.replay_event_words.start,
                ranges.replay_sample_words.start,
                ranges.replay_span_words.start,
                ranges.replay_plan_identity_words.start,
                ranges.pending_eligibility_words.start,
            ),
        BAD
    );

    for (range, active) in [
        (
            &ranges.replay_event_words,
            mul_usize(to_usize(state.replay_event_capacity)?, words_of::<super::GpuReplayEventRecord>())?,
        ),
        (&ranges.replay_sample_words, to_usize(state.replay_sample_capacity)?),
        (
            &ranges.replay_span_words,
            mul_usize(to_usize(state.replay_span_count)?, words_of::<GpuReplaySynapseSpanRecord>())?,
        ),
    ] {
        validate_active_range(mutable_words, mutable_base, range, active)?;
    }

    let receptors = read_pod_prefix::<GpuPlasticityReceptorRecord>(
        plan_words,
        plan_base,
        &ranges.receptor_words,
        counts.plasticity_receptors,
    )?;
    for r in &receptors {
        let unit = [r.eligibility_decay, r.learning_rate, r.sleep_replay_rate, r.normalization_rate];
        let finite = unit.into_iter().chain([r.fast_min, r.fast_max]).chain(r.receptor_weights).all(f32::is_finite);
        bail_if!(
            !finite
                || !unit.into_iter().all(|v| (0.0..=1.0).contains(&v))
                || !(-8.0..=8.0).contains(&r.fast_min)
                || !(-8.0..=8.0).contains(&r.fast_max)
                || r.fast_min >= r.fast_max
                || r.reserved != [0.0; 2],
            BAD
        );
    }
    let disabled = receptors.first().ok_or(BAD)?;
    bail_if!(
        (disabled.learning_rate.to_bits()
            | disabled.sleep_replay_rate.to_bits()
            | disabled.normalization_rate.to_bits())
            != 0,
        BAD
    );

    let synapse_meta = read_pod_prefix::<GpuSynapseLearningMetadata>(
        plan_words,
        plan_base,
        &ranges.synapse_learning_metadata_words,
        synapse_count,
    )?;
    let route_meta = read_pod_prefix::<super::GpuRouteMetadataRecord>(
        plan_words,
        plan_base,
        &ranges.route_metadata_words,
        counts.route_metadata,
    )?;
    let route_indices = validate_active_range(plan_words, plan_base, &ranges.route_index_words, recurrent_count)?;
    let mut route_has_withdrawn = vec![false; route_meta.len()];
    for (i, row) in synapse_meta.iter().enumerate() {
        let idx = to_u32(i)?;
        let recurrent = idx < record.recurrent_synapse_count;
        let expected_elig = if recurrent { idx } else { idx - record.recurrent_synapse_count };
        bail_if!(
            row.global_synapse_id != idx
                || row.kind != if recurrent { 1 } else { 2 }
                || row.source_neuron >= record.neuron_count
                || row.target_neuron >= record.neuron_count
                || usize::try_from(row.receptor_index).ok().is_none_or(|v| v >= receptors.len())
                || row.eligibility_local_index != expected_elig
                || row.decoder_metadata_local_or_max != if recurrent { u32::MAX } else { expected_elig }
                || (row.reserved != 0 && !(recurrent && row.reserved == 1 && row.receptor_index == 0)),
            BAD
        );
        if recurrent && row.reserved != 0 {
            let ri = *route_indices.get(i).ok_or(BAD)?;
            let slot = route_meta
                .get(ri as usize)
                .filter(|e| e.route_index == ri)
                .map(|_| ri as usize)
                .or_else(|| route_meta.iter().position(|e| e.route_index == ri))
                .ok_or(BAD)?;
            route_has_withdrawn[slot] = true;
        }
    }
    bail_if!(
        route_meta.iter().zip(&route_has_withdrawn).any(|(e, &w)| e.reserved0 != u32::from(w) || e.reserved1 != 0),
        BAD
    );

    let decoder_meta = read_pod_prefix::<GpuDecoderEligibilityMetadata>(
        plan_words,
        plan_base,
        &ranges.decoder_eligibility_metadata_words,
        decoder_count,
    )?;
    for (i, row) in decoder_meta.iter().enumerate() {
        let local = to_u32(i)?;
        let global = add_u32(record.recurrent_synapse_count, local)?;
        let syn = synapse_meta.get(global as usize).ok_or(BAD)?;
        bail_if!(
            row.global_synapse_id != global
                || !(1..=4).contains(&row.decoder_head)
                || (row.decoder_head == 4 && !(36..54).contains(&row.input_lane))
                || row.family >= 8
                || row.receptor_index != syn.receptor_index
                || row.eligibility_local_index != local
                || row.reserved != 0,
            BAD
        );
    }

    let mem_plan: GpuMemoryChannelPlan = read_pod_at(plan_words, plan_base, ranges.memory_channel_plan_words.start)?;
    bail_if!(
        !mem_plan.has_valid_gain_contract()
            || mem_plan.target_latent_lane_start != 24
            || mem_plan.family_value_lane_start != 32
            || mem_plan.decoder_input_stride != 36
            || mem_plan.memory_decoder_synapse_count as usize != counts.memory_weight_indices
            || counts.memory_weight_indices < 96
            || !counts.memory_weight_indices.is_multiple_of(8)
            || mem_plan.reserved != [0; 2],
        BAD
    );
    let mem_map =
        validate_active_range(plan_words, plan_base, &ranges.memory_weight_index_words, counts.memory_weight_indices)?;
    let rows_per_family = counts.memory_weight_indices / 8;
    let mut seen_mem = vec![false; decoder_count];
    for (mi, &global_id) in mem_map.iter().enumerate() {
        let dec_local =
            global_id.checked_sub(record.recurrent_synapse_count).and_then(|v| usize::try_from(v).ok()).ok_or(BAD)?;
        let meta = decoder_meta.get(dec_local).ok_or(BAD)?;
        bail_if!(
            seen_mem[dec_local]
                || meta.global_synapse_id != global_id
                || meta.decoder_head != 2
                || meta.family as usize != mi / rows_per_family
                || !(24..36).contains(&meta.input_lane),
            BAD
        );
        seen_mem[dec_local] = true;
    }
    bail_if!(decoder_meta.iter().enumerate().any(|(i, m)| (m.decoder_head == 2) != seen_mem[i]), BAD);

    let replay_id: GpuReplayCaptureIdentityRecord =
        read_pod_at(plan_words, plan_base, ranges.replay_plan_identity_words.start)?;
    bail_if!(replay_id.replay_capture_plan_digest == [0; 8] || counts.sleep_parameters != 1, BAD);
    let sleep: GpuSleepParameterRecord = read_pod_at(plan_words, plan_base, ranges.sleep_parameter_words.start)?;
    bail_if!(
        sleep.schema_version != crate::GPU_SLEEP_PARAMETER_SCHEMA_VERSION
            || ![sleep.staging_rate, sleep.weight_limit, sleep.fast_decay_rate].into_iter().all(f32::is_finite)
            || !(0.0..=1.0).contains(&sleep.staging_rate)
            || !(0.0..=8.0).contains(&sleep.weight_limit)
            || sleep.weight_limit == 0.0
            || !(0.0..=1.0).contains(&sleep.fast_decay_rate)
            || sleep.eligibility_reset_policy != 1
            || sleep.replay_consume_policy != 1
            || sleep.reserved != [0; 2],
        BAD
    );

    let replay_spans = read_pod_prefix::<GpuReplaySynapseSpanRecord>(
        mutable_words,
        mutable_base,
        &ranges.replay_span_words,
        counts.replay_capture_synapses,
    )?;
    let mut seen = vec![false; synapse_count];
    for (i, span) in replay_spans.iter().enumerate() {
        let local = to_usize(span.local_synapse_id)?;
        let expected_start = mul_u32(to_u32(i)?, state.replay_event_capacity)?;
        let receptor = synapse_meta.get(local).and_then(|m| receptors.get(m.receptor_index as usize));
        bail_if!(
            local >= seen.len()
                || seen[local]
                || span.sample_start != expected_start
                || span.sample_count > state.replay_event_count
                || span.sample_count > state.replay_event_capacity
                || span.reserved != 0
                || receptor.is_none_or(|r| r.learning_rate == 0.0
                    && r.sleep_replay_rate == 0.0
                    && r.normalization_rate == 0.0),
            BAD
        );
        seen[local] = true;
    }
    Ok(())
}

pub(crate) fn validate_active_range<'a>(
    heap: &'a [u32],
    heap_base: u32,
    range: &Range<u32>,
    active_words: usize,
) -> GpuResult<&'a [u32]> {
    bail_if!(
        range.start > range.end || range.start < heap_base || range.end > add_u32(heap_base, to_u32(heap.len())?)?,
        BAD
    );
    let (local_start, allocated_words) = (to_usize(range.start - heap_base)?, to_usize(range.end - range.start)?);
    bail_if!(allocated_words < active_words, BAD);
    let allocated = heap.get(local_start..add_usize(local_start, allocated_words)?).ok_or(BAD)?;
    bail_if!(allocated[active_words..].iter().any(|&w| w != 0), BAD);
    Ok(&allocated[..active_words])
}

fn read_pod_at<T: bytemuck::Pod + Copy>(heap: &[u32], heap_base: u32, absolute_start: u32) -> GpuResult<T> {
    let words = words_of::<T>();
    let slice =
        validate_active_range(heap, heap_base, &(absolute_start..add_u32(absolute_start, to_u32(words)?)?), words)?;
    Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(slice)))
}

fn read_pod_prefix<T: bytemuck::Pod + Copy>(
    heap: &[u32],
    heap_base: u32,
    range: &Range<u32>,
    count: usize,
) -> GpuResult<Vec<T>> {
    let wpr = words_of::<T>();
    let words = validate_active_range(heap, heap_base, range, mul_usize(count, wpr)?)?;
    Ok(words.chunks_exact(wpr).map(|c| bytemuck::pod_read_unaligned(bytemuck::cast_slice(c))).collect())
}

fn map_pod_prefix<T: bytemuck::Pod + Copy>(
    heap: &mut [u32],
    heap_base: u32,
    range: &Range<u32>,
    count: usize,
    f: impl FnOnce(&mut [T]) -> GpuResult<()>,
) -> GpuResult<()> {
    let mut rows = read_pod_prefix::<T>(heap, heap_base, range, count)?;
    f(&mut rows)?;
    store_pod_slice_at(heap, heap_base, range.start, &rows)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBufferAccess {
    ReadOnly,
    ReadWrite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuClassBucketBufferRole {
    BrainSlots,
    PhenotypeIdentities,
    ImmutablePlanWords,
    ImmutableWeightWords,
    DispatchHeaderWords,
    FramePayloadWords,
    MutableStateWords,
    UploadStaging,
    CompactReadback,
}

impl GpuClassBucketBufferRole {
    pub const fn is_staging_or_readback(self) -> bool {
        matches!(self, Self::UploadStaging | Self::CompactReadback)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuClassBucketBufferManifestEntry {
    pub group: u32,
    pub binding: u32,
    pub role: GpuClassBucketBufferRole,
    pub access: GpuBufferAccess,
    pub neural_pipeline_bindable: bool,
    pub minimum_binding_size_bytes: u64,
}

pub const fn neural_binding_manifest() -> [GpuClassBucketBufferManifestEntry; 7] {
    use GpuBufferAccess::*;
    use GpuClassBucketBufferRole::*;
    const fn e(
        binding: u32,
        role: GpuClassBucketBufferRole,
        access: GpuBufferAccess,
        min: u64,
    ) -> GpuClassBucketBufferManifestEntry {
        GpuClassBucketBufferManifestEntry {
            group: 0,
            binding,
            role,
            access,
            neural_pipeline_bindable: true,
            minimum_binding_size_bytes: min,
        }
    }
    [
        e(0, BrainSlots, ReadOnly, 144),
        e(1, PhenotypeIdentities, ReadOnly, 32),
        e(2, ImmutablePlanWords, ReadOnly, 4),
        e(3, ImmutableWeightWords, ReadOnly, 4),
        e(4, DispatchHeaderWords, ReadOnly, 4),
        e(5, FramePayloadWords, ReadWrite, 4),
        e(6, MutableStateWords, ReadWrite, 4),
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GpuFixedArenaHeap {
    BrainSlots,
    PhenotypeIdentities,
    ImmutablePlanWords,
    ImmutableWeightWords,
    MutableStateWords,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuFixedSlotStrides {
    pub(crate) encoder_assignment_count: u32,
    pub(crate) projection_count: u32,
    pub(crate) route_count: u32,
    pub(crate) immutable_plan_words: u32,
    pub(crate) immutable_weight_words: u32,
    pub(crate) mutable_state_words: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuFixedSlotRanges {
    arena_ownership_token: u64,
    slot: u32,
    pub(crate) brain_slot_bytes: Range<u64>,
    pub(crate) identity_bytes: Range<u64>,
    pub(crate) immutable_plan_words: Range<u32>,
    pub(crate) immutable_weight_words: Range<u32>,
    pub(crate) mutable_state_words: Range<u32>,
    pub(crate) layout: GpuSlotWordRanges,
}

impl GpuFixedSlotRanges {
    pub(crate) fn kv_words(&self) -> GpuResult<Range<u32>> {
        let all = &self.layout.vnext_state_words;
        bail_if!(
            all.start < self.mutable_state_words.start
                || all.end > self.mutable_state_words.end
                || all.len() < GPU_VNEXT_KV_WORDS as usize,
            BAD
        );
        Ok(all.start..all.start + GPU_VNEXT_KV_WORDS)
    }

    pub(crate) fn capture_vnext_kv(
        &self,
        mutable_words: &[u32],
        checkpoint: &mut crate::GpuV11Checkpoint,
    ) -> GpuResult<()> {
        if checkpoint.vnext_config.kv_scratchpad_enabled {
            let bits = validate_active_range(
                mutable_words,
                self.mutable_state_words.start,
                &self.kv_words()?,
                GPU_VNEXT_KV_WORDS as usize,
            )?;
            let values: &[f32] = bytemuck::cast_slice(bits);
            bail_if!(values.iter().any(|v| !v.is_finite()), BAD);
            checkpoint.vnext_kv_scratchpad.clear();
            checkpoint.vnext_kv_scratchpad.extend_from_slice(values);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) const fn slot(&self) -> u32 {
        self.slot
    }

    pub(crate) fn full_scrub_ranges(&self) -> [(GpuFixedArenaHeap, Range<u64>); 5] {
        let to_bytes = |r: &Range<u32>| u64::from(r.start) * 4..u64::from(r.end) * 4;
        [
            (GpuFixedArenaHeap::BrainSlots, self.brain_slot_bytes.clone()),
            (GpuFixedArenaHeap::PhenotypeIdentities, self.identity_bytes.clone()),
            (GpuFixedArenaHeap::ImmutablePlanWords, to_bytes(&self.immutable_plan_words)),
            (GpuFixedArenaHeap::ImmutableWeightWords, to_bytes(&self.immutable_weight_words)),
            (GpuFixedArenaHeap::MutableStateWords, to_bytes(&self.mutable_state_words)),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GpuFixedArenaBufferSizes {
    pub(crate) brain_slots: u64,
    pub(crate) phenotype_identities: u64,
    pub(crate) immutable_plan_words: u64,
    pub(crate) immutable_weight_words: u64,
    pub(crate) dispatch_header_words: u64,
    pub(crate) frame_payload_words: u64,
    pub(crate) mutable_state_words: u64,
    pub(crate) compact_readback: u64,
    pub(crate) aggregate: u64,
}

impl GpuFixedArenaBufferSizes {
    const fn storage_buffers(self) -> [u64; 7] {
        [
            self.brain_slots,
            self.phenotype_identities,
            self.immutable_plan_words,
            self.immutable_weight_words,
            self.dispatch_header_words,
            self.frame_payload_words,
            self.mutable_state_words,
        ]
    }
}

#[derive(Debug)]
pub(crate) struct GpuFixedClassArenaPlan {
    capacity: BrainCapacityClass,
    slot_capacity: u32,
    strides: GpuFixedSlotStrides,
    relative_layout: GpuSlotWordRanges,
    sizes: GpuFixedArenaBufferSizes,
    arena_ownership_token: u64,
}

impl GpuFixedClassArenaPlan {
    pub(crate) fn new(
        capacity: BrainCapacityClass,
        slot_capacity: u32,
        aggregate_resident_ceiling_bytes: u64,
    ) -> GpuResult<Self> {
        capacity.validate_contract().map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
        let exec = capacity.execution();
        bail_if!(slot_capacity == 0 || slot_capacity > exec.required_max_compute_workgroups_per_dimension(), CAP);
        let (n, total, recurrent) = (exec.max_neurons(), exec.max_total_synapses(), exec.max_recurrent_synapses());
        let cand_dec = exec.max_action_decoder_synapses();
        let decoder = add_u32(cand_dec, exec.max_memory_decoder_synapses())?;
        let (tiles, candidates) = (exec.max_active_tiles(), u32::from(exec.max_candidates()));
        let enc_assigns = mul_u32(n, 2)?;
        let align = exec.storage_offset_alignment_bytes();

        let (mut pc, mut wc, mut mc) = (0_u32, 0_u32, 0_u32);
        let relative_layout = GpuSlotWordRanges {
            encoder_plan_words: span_u32(&mut pc, 8)?,
            encoder_assignment_words: span_u32(&mut pc, mul_u32(enc_assigns, 8)?)?,
            encoder_target_offset_words: span_u32(&mut pc, add_u32(enc_assigns, 1)?)?,
            neuron_dynamics_words: span_u32(&mut pc, mul_u32(n, 8)?)?,
            projection_words: span_u32(&mut pc, mul_u32(tiles, 8)?)?,
            route_metadata_words: span_u32(&mut pc, mul_u32(tiles, 12)?)?,
            target_offset_words: span_u32(&mut pc, add_u32(n, 1)?)?,
            source_index_words: span_u32(&mut pc, recurrent)?,
            route_index_words: span_u32(&mut pc, recurrent)?,
            decoder_plan_words: span_u32(&mut pc, 8)?,
            decoder_family_words: span_u32(&mut pc, 64)?,
            decoder_weight_index_words: span_u32(&mut pc, mul_u32(cand_dec, 4)?)?,
            memory_channel_plan_words: span_u32(&mut pc, 8)?,
            memory_weight_index_words: span_u32(&mut pc, exec.max_memory_decoder_synapses())?,
            receptor_words: span_u32(&mut pc, mul_u32(add_u32(tiles, 4)?, 16)?)?,
            synapse_learning_metadata_words: span_u32(&mut pc, mul_u32(total, 8)?)?,
            decoder_eligibility_metadata_words: span_u32(&mut pc, mul_u32(decoder, 8)?)?,
            replay_plan_identity_words: span_u32(&mut pc, 8)?,
            sleep_parameter_words: span_u32(&mut pc, to_u32(words_of::<GpuSleepParameterRecord>())?)?,
            dendritic_branch_words: span_u32(&mut pc, dendritic_branch_plan_words(n)?)?,
            vnext_plan_words: span_u32(&mut pc, vnext_plan_words(n)?)?,
            genetic_weight_words: span_u32(&mut wc, total)?,
            alpha_words: span_u32(&mut wc, total)?,
            activation_a_words: span_u32(&mut mc, n)?,
            activation_b_words: span_u32(&mut mc, n)?,
            accumulator_words: span_u32(&mut mc, n)?,
            homeostasis_words: span_u32(&mut mc, mul_u32(n, 2)?)?,
            lifetime_weight_words: span_u32(&mut mc, total)?,
            fast_weight_words: span_u32(&mut mc, total)?,
            recurrent_eligibility_words: span_u32(&mut mc, recurrent)?,
            decoder_eligibility_words: span_u32(&mut mc, decoder)?,
            lifetime_weight_bank_1_words: span_u32(&mut mc, total)?,
            fast_weight_bank_1_words: span_u32(&mut mc, total)?,
            recurrent_eligibility_bank_1_words: span_u32(&mut mc, recurrent)?,
            decoder_eligibility_bank_1_words: span_u32(&mut mc, decoder)?,
            encoded_input_words: span_u32(&mut mc, n)?,
            candidate_logit_words: span_u32(&mut mc, candidates)?,
            diagnostic_words: span_u32(&mut mc, 4)?,
            selection_words: span_u32(&mut mc, 16)?,
            speech_payload_words: span_u32(&mut mc, 4)?,
            extension_words: span_u32(&mut mc, 20)?,
            learning_state_words: span_u32(&mut mc, 24)?,
            pending_eligibility_words: span_u32(&mut mc, GPU_PENDING_ELIGIBILITY_RECORD_WORDS)?,
            replay_event_words: span_u32(&mut mc, mul_u32(exec.max_replay_events(), GPU_REPLAY_EVENT_RECORD_WORDS)?)?,
            replay_sample_words: span_u32(&mut mc, exec.max_replay_eligibility_samples())?,
            replay_span_words: span_u32(&mut mc, mul_u32(MAX_REPLAY_CAPTURE_SYNAPSES, 4)?)?,
            vnext_state_words: span_u32(&mut mc, GPU_VNEXT_STATE_WORDS)?,
        };
        let (immutable_plan_stride, immutable_weight_stride, mutable_state_stride) =
            (align_words(pc, align)?, align_words(wc, align)?, align_words(mc, align)?);
        let strides = GpuFixedSlotStrides {
            encoder_assignment_count: enc_assigns,
            projection_count: tiles,
            route_count: tiles,
            immutable_plan_words: immutable_plan_stride,
            immutable_weight_words: immutable_weight_stride,
            mutable_state_words: mutable_state_stride,
        };
        let sc = u64::from(slot_capacity);
        let brain_slots = mul_u64(sc, size_of::<GpuBrainSlotRecord>() as u64)?;
        let phenotype_identities = mul_u64(sc, size_of::<GpuPhenotypeIdentityRecord>() as u64)?;
        let immutable_plan_words = mul_u64(u64::from(immutable_plan_stride), mul_u64(sc, 4)?)?;
        let immutable_weight_words = mul_u64(u64::from(immutable_weight_stride), mul_u64(sc, 4)?)?;
        let mutable_state_words = mul_u64(u64::from(mutable_state_stride), mul_u64(sc, 4)?)?;
        let dispatch_row_words = u64::try_from(crate::GPU_ACTIVE_DISPATCH_ROW_WORDS).map_err(|_| OVF)?;
        let dispatch_header_words = mul_u64(sc, mul_u64(dispatch_row_words, 4)?)?;
        let cands = u64::from(candidates);
        let extra_per_cand = (crate::GAME_EXPLORATION_IDENTITY_WORDS
            + crate::GPU_CANDIDATE_MEMORY_RECORD_WORDS
            + crate::GPU_COGNITIVE_PROJECTION_RECORD_WORDS
            + 1) as u64;
        let frame_words_per_row = sum_u64(&[
            77,
            4 + u64::from(tiles),
            256 + alife_core::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u64
                + crate::GPU_NEURAL_RECEPTOR_EFFECTS_WORDS as u64,
            mul_u64(cands, u64::from(exec.max_decoder_input_lanes()))?,
            cands * 4,
            crate::GPU_PENDING_ELIGIBILITY_WORDS as u64,
            cands * extra_per_cand,
        ])?;
        let dev_words = crate::GpuDevelopmentalPlasticity::payload_words(tiles as usize) as u64;
        let active_frame_bytes =
            mul_u64(sc, mul_u64(frame_words_per_row.max(crate::GPU_OUTCOME_CREDIT_WORDS as u64 + dev_words), 4)?)?;
        let sleep_words = sum_u64(&[
            44,
            dev_words,
            mul_u64(u64::from(exec.max_replay_events()), u64::from(GPU_REPLAY_EVENT_RECORD_WORDS))?,
            u64::from(MAX_REPLAY_CAPTURE_SYNAPSES) * 4,
            u64::from(exec.max_replay_eligibility_samples()),
        ])?;
        let frame_payload_words = active_frame_bytes.max(mul_u64(sleep_words, 4)?);
        let compact_readback = mul_u64(sc, crate::GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES as u64)?;
        let storage_sizes = [
            brain_slots,
            phenotype_identities,
            immutable_plan_words,
            immutable_weight_words,
            dispatch_header_words,
            frame_payload_words,
            mutable_state_words,
        ];
        let aggregate = add_u64(sum_u64(&storage_sizes)?, compact_readback)?;
        let sizes = GpuFixedArenaBufferSizes {
            brain_slots,
            phenotype_identities,
            immutable_plan_words,
            immutable_weight_words,
            dispatch_header_words,
            frame_payload_words,
            mutable_state_words,
            compact_readback,
            aggregate,
        };
        let storage_limit = exec.required_max_buffer_size().min(exec.required_max_storage_buffer_binding_size());
        bail_if!(
            storage_sizes.into_iter().any(|b| b == 0 || b > storage_limit)
                || aggregate > aggregate_resident_ceiling_bytes,
            CAP
        );
        let arena_ownership_token = NEXT_BUCKET_OWNERSHIP_TOKEN
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| OVF)?;
        Ok(Self { capacity, slot_capacity, strides, relative_layout, sizes, arena_ownership_token })
    }

    pub(crate) const fn capacity(&self) -> &BrainCapacityClass {
        &self.capacity
    }
    pub(crate) const fn slot_capacity(&self) -> u32 {
        self.slot_capacity
    }
    #[cfg(test)]
    pub(crate) const fn strides(&self) -> GpuFixedSlotStrides {
        self.strides
    }
    pub(crate) const fn buffer_sizes(&self) -> GpuFixedArenaBufferSizes {
        self.sizes
    }
    pub(crate) const fn aggregate_resident_bytes(&self) -> u64 {
        self.sizes.aggregate
    }

    pub(crate) fn fits_device_limits(&self, limits: &wgpu::Limits) -> bool {
        let storage_limit = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
        self.slot_capacity <= limits.max_compute_workgroups_per_dimension
            && self.sizes.storage_buffers().into_iter().all(|b| b <= storage_limit)
            && self.sizes.compact_readback <= limits.max_buffer_size
    }

    pub(crate) fn slot_allocation_receipt(&self) -> GpuResult<crate::GpuSlotAllocationReceipt> {
        let l = &self.relative_layout;
        let range_bytes = |r: &Range<u32>| mul_u64(u64::from(r.end.checked_sub(r.start).ok_or(OVF)?), 4);
        let sum = |rs: &[&Range<u32>]| rs.iter().try_fold(0_u64, |acc, r| add_u64(acc, range_bytes(r)?));
        let fixed_hdr =
            add_u64(size_of::<GpuBrainSlotRecord>() as u64, size_of::<GpuPhenotypeIdentityRecord>() as u64)?;
        let immutable_topology_bytes =
            add_u64(add_u64(fixed_hdr, u64::from(l.vnext_plan_words.end) * 4)?, u64::from(l.alpha_words.end) * 4)?;
        let activation_bytes =
            sum(&[&l.activation_a_words, &l.activation_b_words, &l.accumulator_words, &l.encoded_input_words])?;
        let learning_bytes = sum(&[
            &l.homeostasis_words,
            &l.lifetime_weight_words,
            &l.fast_weight_words,
            &l.recurrent_eligibility_words,
            &l.decoder_eligibility_words,
            &l.lifetime_weight_bank_1_words,
            &l.fast_weight_bank_1_words,
            &l.recurrent_eligibility_bank_1_words,
            &l.decoder_eligibility_bank_1_words,
            &l.learning_state_words,
            &l.pending_eligibility_words,
            &l.replay_event_words,
            &l.replay_sample_words,
            &l.replay_span_words,
            &l.vnext_state_words,
        ])?;
        let candidate_and_memory_bytes = range_bytes(&l.candidate_logit_words)?;
        let dispatch_row_bytes = mul_u64(crate::GPU_ACTIVE_DISPATCH_ROW_WORDS as u64, 4)?;
        let compact_readback_bytes = crate::GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES as u64;
        let diagnostic_and_readback_bytes = sum_u64(&[
            sum(&[&l.diagnostic_words, &l.selection_words, &l.speech_payload_words, &l.extension_words])?,
            dispatch_row_bytes,
            compact_readback_bytes,
        ])?;
        let cands = u64::from(self.capacity.execution().max_candidates());
        let staging_bytes = mul_u64(
            sum_u64(&[
                77,
                256,
                mul_u64(cands, u64::from(self.capacity.execution().max_decoder_input_lanes()))?,
                cands * 4,
                crate::GPU_PENDING_ELIGIBILITY_WORDS as u64,
                cands * crate::GAME_EXPLORATION_IDENTITY_WORDS as u64,
            ])?,
            4,
        )?;
        let components = crate::GpuSlotComponentBytes {
            immutable_topology_bytes,
            activation_bytes,
            learning_bytes,
            candidate_and_memory_bytes,
            diagnostic_and_readback_bytes,
            staging_bytes,
        };
        let logical = components.checked_sum().ok_or(OVF)?;
        let sc = u64::from(self.slot_capacity);
        let per_slot_phys = sum_u64(&[
            fixed_hdr,
            u64::from(self.strides.immutable_plan_words) * 4,
            u64::from(self.strides.immutable_weight_words) * 4,
            u64::from(self.strides.mutable_state_words) * 4,
            dispatch_row_bytes,
            staging_bytes,
            compact_readback_bytes,
        ])?;
        let alignment_padding_bytes = sub_u64(per_slot_phys, logical)?;
        let shared_class_bytes = self.sizes.frame_payload_words.saturating_sub(mul_u64(staging_bytes, sc)?);
        let receipt = crate::GpuSlotAllocationReceipt::new(
            self.capacity.id().raw(),
            components,
            alignment_padding_bytes,
            shared_class_bytes,
        )
        .map_err(|_| CAP)?;
        bail_if!(
            add_u64(shared_class_bytes, mul_u64(add_u64(logical, alignment_padding_bytes)?, sc)?)?
                != self.sizes.aggregate,
            GpuClosedLoopError::LayoutMismatch
        );
        Ok(receipt)
    }

    pub(crate) fn slot_ranges(&self, slot: u32) -> GpuResult<GpuFixedSlotRanges> {
        bail_if!(slot >= self.slot_capacity, CAP);
        let (brain_stride, id_stride) =
            (size_of::<GpuBrainSlotRecord>() as u64, size_of::<GpuPhenotypeIdentityRecord>() as u64);
        let (brain_start, id_start) = (mul_u64(u64::from(slot), brain_stride)?, mul_u64(u64::from(slot), id_stride)?);
        let (plan_base, weight_base, mutable_base) = (
            mul_u32(slot, self.strides.immutable_plan_words)?,
            mul_u32(slot, self.strides.immutable_weight_words)?,
            mul_u32(slot, self.strides.mutable_state_words)?,
        );
        macro_rules! shift {
            ($l:expr, $b:expr; $($f:ident),+) => { $(shift_range(&mut $l.$f, $b)?;)+ };
        }
        let mut l = self.relative_layout.clone();
        shift!(l, plan_base; encoder_plan_words, encoder_assignment_words, encoder_target_offset_words,
            neuron_dynamics_words, projection_words, route_metadata_words, target_offset_words,
            source_index_words, route_index_words, decoder_plan_words, decoder_family_words,
            decoder_weight_index_words, memory_channel_plan_words, memory_weight_index_words, receptor_words,
            synapse_learning_metadata_words, decoder_eligibility_metadata_words, replay_plan_identity_words,
            sleep_parameter_words, dendritic_branch_words, vnext_plan_words);
        shift!(l, weight_base; genetic_weight_words, alpha_words);
        shift!(l, mutable_base; activation_a_words, activation_b_words, accumulator_words, homeostasis_words,
            lifetime_weight_words, fast_weight_words, recurrent_eligibility_words, decoder_eligibility_words,
            lifetime_weight_bank_1_words, fast_weight_bank_1_words, recurrent_eligibility_bank_1_words,
            decoder_eligibility_bank_1_words, encoded_input_words, candidate_logit_words, diagnostic_words,
            selection_words, speech_payload_words, extension_words, learning_state_words,
            pending_eligibility_words, replay_event_words, replay_sample_words, replay_span_words,
            vnext_state_words);
        Ok(GpuFixedSlotRanges {
            arena_ownership_token: self.arena_ownership_token,
            slot,
            brain_slot_bytes: brain_start..brain_start + brain_stride,
            identity_bytes: id_start..id_start + id_stride,
            immutable_plan_words: plan_base..plan_base + self.strides.immutable_plan_words,
            immutable_weight_words: weight_base..weight_base + self.strides.immutable_weight_words,
            mutable_state_words: mutable_base..mutable_base + self.strides.mutable_state_words,
            layout: l,
        })
    }

    pub(crate) fn prepare_slot_upload(
        &self,
        slot: u32,
        generation: u32,
        phenotype: &BrainPhenotype,
    ) -> GpuResult<GpuFixedSlotUpload> {
        bail_if!(generation == 0 || phenotype.brain_class_id() != self.capacity.id(), STALE);
        let u = GpuPhenotypeUpload::try_from(phenotype)?;
        let exec = self.capacity.execution();
        let counts = GpuTypedCounts::from_upload(&u);
        let enc_ceil = to_usize(self.strides.encoder_assignment_count)?;
        bail_if!(
            counts.encoder_plans != 1
                || counts.encoder_assignments > enc_ceil
                || counts.encoder_target_offsets > enc_ceil + 1
                || counts.neuron_dynamics > exec.max_neurons() as usize
                || counts.projections > exec.max_active_tiles() as usize
                || counts.route_metadata > exec.max_active_tiles() as usize
                || counts.target_offsets > exec.max_neurons() as usize + 1
                || counts.source_indices > exec.max_recurrent_synapses() as usize
                || counts.route_indices > exec.max_recurrent_synapses() as usize
                || counts.decoder_plans != 1
                || counts.decoder_families > 8
                || counts.decoder_weight_indices > exec.max_action_decoder_synapses() as usize
                || counts.memory_channel_plans != 1
                || counts.memory_weight_indices == 0
                || counts.memory_weight_indices > exec.max_memory_decoder_synapses() as usize
                || counts.plasticity_receptors > exec.max_active_tiles() as usize + 4
                || counts.synapse_learning_metadata > exec.max_total_synapses() as usize
                || counts.decoder_eligibility_metadata
                    > exec.max_action_decoder_synapses().saturating_add(exec.max_memory_decoder_synapses()) as usize
                || counts.replay_capture_synapses > MAX_REPLAY_CAPTURE_SYNAPSES as usize
                || counts.sleep_parameters != 1
                || u.genetic_weights.len() > exec.max_total_synapses() as usize
                || u.alpha.len() != u.genetic_weights.len(),
            CAP
        );
        let ranges = self.slot_ranges(slot)?;
        let l = &ranges.layout;
        let mut plan = vec![0_u32; self.strides.immutable_plan_words as usize];
        let pb = ranges.immutable_plan_words.start;
        let mut enc_plan = u.encoder_plans[0];
        enc_plan.assignment_offset = l.encoder_assignment_words.start;
        enc_plan.target_offsets_offset = l.encoder_target_offset_words.start;
        let mut dec_plan = u.decoder_plans[0];
        dec_plan.family_offset = l.decoder_family_words.start;
        let relocated_families = u
            .decoder_families
            .iter()
            .map(|row| {
                let local = row.weight_index_start.checked_sub(u.decoder_weight_index_word_base).ok_or(BAD)? / 4;
                Ok(GpuDecoderFamilyRecord {
                    weight_index_start: add_u32(l.decoder_weight_index_words.start, mul_u32(local, 4)?)?,
                    ..*row
                })
            })
            .collect::<Result<Vec<_>, GpuClosedLoopError>>()?;
        for (off, words) in [
            (l.encoder_plan_words.start, bytemuck::cast_slice(std::slice::from_ref(&enc_plan))),
            (l.encoder_assignment_words.start, bytemuck::cast_slice(&u.encoder_assignments)),
            (l.encoder_target_offset_words.start, u.encoder_target_offsets.as_slice()),
            (l.neuron_dynamics_words.start, bytemuck::cast_slice(&u.neuron_dynamics)),
            (l.projection_words.start, bytemuck::cast_slice(&u.projections)),
            (l.route_metadata_words.start, bytemuck::cast_slice(&u.route_metadata)),
            (l.target_offset_words.start, u.target_offsets.as_slice()),
            (l.source_index_words.start, u.source_indices.as_slice()),
            (l.route_index_words.start, u.route_indices.as_slice()),
            (l.decoder_plan_words.start, bytemuck::cast_slice(std::slice::from_ref(&dec_plan))),
            (l.decoder_family_words.start, bytemuck::cast_slice(&relocated_families)),
            (l.decoder_weight_index_words.start, bytemuck::cast_slice(&u.decoder_weight_indices)),
            (l.memory_channel_plan_words.start, bytemuck::cast_slice(&u.memory_channel_plans)),
            (l.memory_weight_index_words.start, u.memory_weight_indices.as_slice()),
            (l.receptor_words.start, bytemuck::cast_slice(&u.plasticity_receptors)),
            (l.synapse_learning_metadata_words.start, bytemuck::cast_slice(&u.synapse_learning_metadata)),
            (l.decoder_eligibility_metadata_words.start, bytemuck::cast_slice(&u.decoder_eligibility_metadata)),
            (
                l.replay_plan_identity_words.start,
                bytemuck::cast_slice(std::slice::from_ref(&u.replay_capture_identity)),
            ),
            (l.sleep_parameter_words.start, bytemuck::cast_slice(&u.sleep_parameters)),
        ] {
            store_words_at(&mut plan, pb, off, words)?;
        }

        let mut weights = vec![0_u32; self.strides.immutable_weight_words as usize];
        let wb = ranges.immutable_weight_words.start;
        store_words_at(&mut weights, wb, l.genetic_weight_words.start, bytemuck::cast_slice(&u.genetic_weights))?;
        store_words_at(&mut weights, wb, l.alpha_words.start, bytemuck::cast_slice(&u.alpha))?;

        let mut mutable = vec![0_u32; self.strides.mutable_state_words as usize];
        let mb = ranges.mutable_state_words.start;
        let extension = make_slot_extension(l, &counts, to_u32(u.source_indices.len())?)?;
        let learning_state = make_learning_state(
            l,
            phenotype.replay_capture_plan().event_capacity(),
            phenotype.replay_capture_plan().sample_capacity(),
            to_u32(u.replay_capture_local_synapse_ids.len())?,
        );
        let replay_spans =
            make_replay_spans(&u.replay_capture_local_synapse_ids, phenotype.replay_capture_plan().event_capacity())?;
        store_pod_at(&mut mutable, mb, l.extension_words.start, &extension)?;
        store_pod_at(&mut mutable, mb, l.learning_state_words.start, &learning_state)?;
        store_pod_slice_at(&mut mutable, mb, l.replay_span_words.start, &replay_spans)?;

        let record = GpuBrainSlotRecord {
            schema_version: u32::from(u.gpu_layout_version),
            class_id: u.class_id,
            slot,
            slot_generation: generation,
            neuron_count: u.neuron_count,
            microstep_count: u.microstep_count,
            synapse_count: u.genetic_weights.len() as u32,
            recurrent_synapse_count: u.source_indices.len() as u32,
            encoder_plan_offset: l.encoder_plan_words.start,
            neuron_dynamics_offset: l.neuron_dynamics_words.start,
            projection_offset: l.projection_words.start,
            route_metadata_offset: l.route_metadata_words.start,
            target_offsets_offset: l.target_offset_words.start,
            source_indices_offset: l.source_index_words.start,
            route_indices_offset: l.route_index_words.start,
            decoder_plan_offset: l.decoder_plan_words.start,
            decoder_family_offset: l.decoder_family_words.start,
            decoder_weight_indices_offset: l.decoder_weight_index_words.start,
            genetic_weight_offset: l.genetic_weight_words.start,
            alpha_offset: l.alpha_words.start,
            activation_a_offset: l.activation_a_words.start,
            activation_b_offset: l.activation_b_words.start,
            accumulator_offset: l.accumulator_words.start,
            lifetime_weight_offset: l.lifetime_weight_words.start,
            fast_weight_offset: l.fast_weight_words.start,
            recurrent_eligibility_offset: l.recurrent_eligibility_words.start,
            decoder_eligibility_offset: l.decoder_eligibility_words.start,
            encoded_input_offset: l.encoded_input_words.start,
            candidate_logit_offset: l.candidate_logit_words.start,
            diagnostic_offset: l.diagnostic_words.start,
            selection_offset: l.selection_words.start,
            neuron_homeostasis_offset: l.homeostasis_words.start,
            extension_record_offset: l.extension_words.start,
            reserved: [u.joint_motor_mode, l.vnext_plan_words.start, l.vnext_state_words.start],
        };
        record.validate_slice_a()?;
        validate_learning_slot_layout(&record, &counts, l, &plan, pb, &weights, wb, &mutable, mb)?;
        let brain_slot = GpuBrainSlot {
            record,
            identity: u.identity,
            counts,
            ranges: l.clone(),
            decoder_input_stride: u.decoder_plans[0].flattened_input_lane_count,
            sensor_profile_raw: u.encoder_plans[0].sensor_profile_raw,
            cognitive_channels: phenotype.cognitive_channel_plan().is_some(),
            grounded_orientation_repertoire: phenotype.cognitive_architecture().grounded_orientation_repertoire()
                && phenotype.sensor_profile() == alife_core::SensorProfile::GroundedObjectSlotsV1,
            brain_slot_index: slot,
            bucket_ownership_token: self.arena_ownership_token,
        };
        Ok(GpuFixedSlotUpload {
            arena_ownership_token: self.arena_ownership_token,
            brain_slot,
            ranges,
            immutable_plan_words: plan,
            immutable_weight_words: weights,
            mutable_state_words: mutable,
        })
    }

    #[cfg(test)]
    pub(crate) fn validate_slot_handle(&self, slot: &GpuBrainSlot) -> GpuResult<()> {
        alife_core::reject_if(
            slot.bucket_ownership_token != self.arena_ownership_token
                || slot.brain_slot_index >= self.slot_capacity
                || slot.record.class_id != u32::from(self.capacity.id().raw())
                || slot.record.slot != slot.brain_slot_index
                || slot.record.slot_generation == 0
                || self.slot_ranges(slot.brain_slot_index)?.layout != slot.ranges,
            STALE,
        )
    }
}

struct LiveTopologySlices<'a> {
    decoder_u32: u32,
    family_words: &'a [u32],
    weight_index_words: &'a [u32],
    target_offsets: &'a [u32],
    source_indices: &'a [u32],
    route_indices: &'a [u32],
    genetic_weight_bits: &'a [u32],
    alpha_bits: &'a [u32],
    synapse_learning_metadata_words: &'a [u32],
    decoder_eligibility_metadata_words: &'a [u32],
    memory_weight_indices: &'a [u32],
}

impl LiveTopologySlices<'_> {
    fn decoder_synapse_starts(&self) -> impl Iterator<Item = u32> + '_ {
        self.family_words.as_chunks::<{ words_of::<GpuDecoderFamilyRecord>() }>().0.iter().map(|c| {
            bytemuck::pod_read_unaligned::<GpuDecoderFamilyRecord>(bytemuck::cast_slice(c)).decoder_synapse_start
        })
    }
    fn decoder_weight_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.weight_index_words.as_chunks::<{ words_of::<GpuDecoderWeightIndexRecord>() }>().0.iter().map(|c| {
            bytemuck::pod_read_unaligned::<GpuDecoderWeightIndexRecord>(bytemuck::cast_slice(c)).global_synapse_id
        })
    }
}

#[derive(Debug)]
pub(crate) struct GpuFixedSlotUpload {
    arena_ownership_token: u64,
    brain_slot: GpuBrainSlot,
    ranges: GpuFixedSlotRanges,
    immutable_plan_words: Vec<u32>,
    immutable_weight_words: Vec<u32>,
    mutable_state_words: Vec<u32>,
}

impl GpuFixedSlotUpload {
    #[cfg_attr(not(feature = "hot-weight-workbench"), allow(dead_code))]
    pub(crate) fn validate_weight_only_successor(&self, next: &Self) -> GpuResult<Range<usize>> {
        bail_if!(
            self.ranges != next.ranges
                || self.brain_slot.grounded_orientation_repertoire != next.brain_slot.grounded_orientation_repertoire
                || self.record() != next.record()
                || self.immutable_plan_words != next.immutable_plan_words
                || self.mutable_state_words.len() != next.mutable_state_words.len()
                || self.immutable_weight_words.len() != next.immutable_weight_words.len(),
            BAD
        );
        let start = self
            .ranges
            .layout
            .genetic_weight_words
            .start
            .checked_sub(self.ranges.immutable_weight_words.start)
            .ok_or(BAD)? as usize;
        let end = add_usize(start, self.record().synapse_count as usize)?;
        bail_if!(
            end > self.immutable_weight_words.len()
                || self.immutable_weight_words[..start] != next.immutable_weight_words[..start]
                || self.immutable_weight_words[end..] != next.immutable_weight_words[end..]
                || next.immutable_weight_words[start..end].iter().any(|&v| !f32::from_bits(v).is_finite()),
            BAD
        );
        Ok(start..end)
    }

    pub(crate) fn from_existing_slot(
        brain_slot: GpuBrainSlot,
        ranges: GpuFixedSlotRanges,
        immutable_plan_words: Vec<u32>,
        immutable_weight_words: Vec<u32>,
        mutable_state_words: Vec<u32>,
    ) -> Self {
        Self {
            arena_ownership_token: ranges.arena_ownership_token,
            brain_slot,
            ranges,
            immutable_plan_words,
            immutable_weight_words,
            mutable_state_words,
        }
    }

    pub(crate) const fn record(&self) -> &GpuBrainSlotRecord {
        self.brain_slot.record()
    }
    pub(crate) const fn identity(&self) -> &GpuPhenotypeIdentityRecord {
        self.brain_slot.identity()
    }
    pub(crate) const fn ranges(&self) -> &GpuFixedSlotRanges {
        &self.ranges
    }
    pub(crate) const fn brain_slot(&self) -> &GpuBrainSlot {
        &self.brain_slot
    }
    pub(crate) fn mutable_state_words_slice(&self) -> &[u32] {
        &self.mutable_state_words
    }
    pub(crate) fn mutable_state_words_mut(&mut self) -> &mut [u32] {
        &mut self.mutable_state_words
    }

    pub(crate) fn validate_learning_layout(&self) -> GpuResult<()> {
        validate_learning_slot_layout(
            &self.brain_slot.record,
            &self.brain_slot.counts,
            &self.ranges.layout,
            &self.immutable_plan_words,
            self.ranges.immutable_plan_words.start,
            &self.immutable_weight_words,
            self.ranges.immutable_weight_words.start,
            &self.mutable_state_words,
            self.ranges.mutable_state_words.start,
        )
    }

    fn live_topology_slices(&self) -> GpuResult<LiveTopologySlices<'_>> {
        let (rec, counts, l) = (self.brain_slot.record(), self.brain_slot.typed_counts(), &self.ranges.layout);
        let (pb, wb) = (self.ranges.immutable_plan_words.start, self.ranges.immutable_weight_words.start);
        let (recurrent, total) = (to_usize(rec.recurrent_synapse_count)?, to_usize(rec.synapse_count)?);
        let decoder = total.checked_sub(recurrent).ok_or(BAD)?;
        let plan = |r: &Range<u32>, n| validate_active_range(&self.immutable_plan_words, pb, r, n);
        let wt = |r: &Range<u32>, n| validate_active_range(&self.immutable_weight_words, wb, r, n);
        Ok(LiveTopologySlices {
            decoder_u32: to_u32(decoder)?,
            family_words: plan(
                &l.decoder_family_words,
                mul_usize(counts.decoder_families, words_of::<GpuDecoderFamilyRecord>())?,
            )?,
            weight_index_words: plan(
                &l.decoder_weight_index_words,
                mul_usize(counts.decoder_weight_indices, words_of::<GpuDecoderWeightIndexRecord>())?,
            )?,
            target_offsets: plan(&l.target_offset_words, add_usize(to_usize(rec.neuron_count)?, 1)?)?,
            source_indices: plan(&l.source_index_words, recurrent)?,
            route_indices: plan(&l.route_index_words, recurrent)?,
            genetic_weight_bits: wt(&l.genetic_weight_words, total)?,
            alpha_bits: wt(&l.alpha_words, total)?,
            synapse_learning_metadata_words: plan(
                &l.synapse_learning_metadata_words,
                mul_usize(total, words_of::<GpuSynapseLearningMetadata>())?,
            )?,
            decoder_eligibility_metadata_words: plan(
                &l.decoder_eligibility_metadata_words,
                mul_usize(decoder, words_of::<GpuDecoderEligibilityMetadata>())?,
            )?,
            memory_weight_indices: plan(&l.memory_weight_index_words, counts.memory_weight_indices)?,
        })
    }

    pub(crate) fn matches_live_topology_checkpoint(
        &self,
        phenotype_hash: alife_core::PhenotypeHash,
        v11_checkpoint: &GpuV11Checkpoint,
        checkpoint: &GpuLiveTopologyCheckpointV1,
    ) -> GpuResult<bool> {
        let s = self.live_topology_slices()?;
        let (rec, counts) = (self.brain_slot.record(), self.brain_slot.typed_counts());
        Ok(checkpoint.schema_version == GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION
            && checkpoint.canonical_digest != [0; 4]
            && checkpoint.phenotype_hash == phenotype_hash
            && checkpoint.neuron_count == rec.neuron_count
            && checkpoint.total_synapse_count == rec.synapse_count
            && checkpoint.recurrent_synapse_count == rec.recurrent_synapse_count
            && checkpoint.decoder_synapse_count == s.decoder_u32
            && checkpoint.target_offsets.as_slice() == s.target_offsets
            && checkpoint.source_indices.as_slice() == s.source_indices
            && checkpoint.route_indices.as_slice() == s.route_indices
            && checkpoint.genetic_weight_bits.as_slice() == s.genetic_weight_bits
            && checkpoint.alpha_bits.as_slice() == s.alpha_bits
            && checkpoint.synapse_learning_metadata_words.as_slice() == s.synapse_learning_metadata_words
            && checkpoint.decoder_eligibility_metadata_words.as_slice() == s.decoder_eligibility_metadata_words
            && checkpoint.decoder_synapse_starts.len() == counts.decoder_families
            && s.decoder_synapse_starts().eq(checkpoint.decoder_synapse_starts.iter().copied())
            && checkpoint.decoder_weight_global_synapse_ids.len() == counts.decoder_weight_indices
            && s.decoder_weight_ids().eq(checkpoint.decoder_weight_global_synapse_ids.iter().copied())
            && checkpoint.memory_weight_indices.as_slice() == s.memory_weight_indices
            && checkpoint.v11_checkpoint == *v11_checkpoint)
    }

    pub(crate) fn live_topology_checkpoint(
        &self,
        phenotype_hash: alife_core::PhenotypeHash,
        v11_checkpoint: GpuV11Checkpoint,
    ) -> GpuResult<GpuLiveTopologyCheckpointV1> {
        let s = self.live_topology_slices()?;
        let rec = self.brain_slot.record();
        let mut checkpoint = GpuLiveTopologyCheckpointV1 {
            schema_version: GPU_LIVE_TOPOLOGY_CHECKPOINT_SCHEMA_VERSION,
            phenotype_hash,
            neuron_count: rec.neuron_count,
            total_synapse_count: rec.synapse_count,
            recurrent_synapse_count: rec.recurrent_synapse_count,
            decoder_synapse_count: s.decoder_u32,
            target_offsets: s.target_offsets.to_vec(),
            source_indices: s.source_indices.to_vec(),
            route_indices: s.route_indices.to_vec(),
            genetic_weight_bits: s.genetic_weight_bits.to_vec(),
            alpha_bits: s.alpha_bits.to_vec(),
            synapse_learning_metadata_words: s.synapse_learning_metadata_words.to_vec(),
            decoder_eligibility_metadata_words: s.decoder_eligibility_metadata_words.to_vec(),
            decoder_synapse_starts: s.decoder_synapse_starts().collect(),
            decoder_weight_global_synapse_ids: s.decoder_weight_ids().collect(),
            memory_weight_indices: s.memory_weight_indices.to_vec(),
            v11_checkpoint,
            canonical_digest: [0; 4],
        };
        checkpoint.canonical_digest = checkpoint.recompute_canonical_digest().map_err(|_| BAD)?;
        Ok(checkpoint)
    }

    pub(crate) fn with_live_topology_checkpoint(mut self, cp: &GpuLiveTopologyCheckpointV1) -> GpuResult<Self> {
        let (rec, counts, l) = (&self.brain_slot.record, &self.brain_slot.counts, &self.ranges.layout);
        bail_if!(
            rec.neuron_count != cp.neuron_count
                || rec.synapse_count != cp.total_synapse_count
                || rec.recurrent_synapse_count != cp.recurrent_synapse_count
                || counts.decoder_families != cp.decoder_synapse_starts.len()
                || counts.decoder_weight_indices != cp.decoder_weight_global_synapse_ids.len()
                || counts.memory_weight_indices != cp.memory_weight_indices.len(),
            BAD
        );
        let (pb, wb) = (self.ranges.immutable_plan_words.start, self.ranges.immutable_weight_words.start);
        let mut plan = std::mem::take(&mut self.immutable_plan_words);
        let expected =
            validate_active_range(&plan, pb, &l.synapse_learning_metadata_words, counts.synapse_learning_metadata * 8)?;
        bail_if!(
            cp.synapse_learning_metadata_words.len() != expected.len()
                || expected
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(cp.synapse_learning_metadata_words.as_chunks::<8>().0.iter())
                    .any(|(orig, stored)| orig[7] != stored[7] || (orig[7] != 0 && orig != stored)),
            BAD
        );
        for (range, words) in [
            (&l.target_offset_words, &cp.target_offsets),
            (&l.source_index_words, &cp.source_indices),
            (&l.route_index_words, &cp.route_indices),
            (&l.synapse_learning_metadata_words, &cp.synapse_learning_metadata_words),
            (&l.decoder_eligibility_metadata_words, &cp.decoder_eligibility_metadata_words),
            (&l.memory_weight_index_words, &cp.memory_weight_indices),
        ] {
            store_words_at(&mut plan, pb, range.start, words)?;
        }
        map_pod_prefix::<GpuDecoderFamilyRecord>(
            &mut plan,
            pb,
            &l.decoder_family_words,
            counts.decoder_families,
            |rows| {
                for (f, &s) in rows.iter_mut().zip(&cp.decoder_synapse_starts) {
                    f.decoder_synapse_start = s;
                }
                Ok(())
            },
        )?;
        map_pod_prefix::<GpuDecoderWeightIndexRecord>(
            &mut plan,
            pb,
            &l.decoder_weight_index_words,
            counts.decoder_weight_indices,
            |rows| {
                for (row, &gid) in rows.iter_mut().zip(&cp.decoder_weight_global_synapse_ids) {
                    row.global_synapse_id = gid;
                }
                Ok(())
            },
        )?;
        let mut weights = std::mem::take(&mut self.immutable_weight_words);
        store_words_at(&mut weights, wb, l.genetic_weight_words.start, &cp.genetic_weight_bits)?;
        store_words_at(&mut weights, wb, l.alpha_words.start, &cp.alpha_bits)?;
        validate_learning_slot_layout(
            rec,
            counts,
            l,
            &plan,
            pb,
            &weights,
            wb,
            &self.mutable_state_words,
            self.ranges.mutable_state_words.start,
        )?;
        self.immutable_plan_words = plan;
        self.immutable_weight_words = weights;
        Ok(self)
    }

    pub(crate) fn with_dendritic_branches(mut self, branches: &DendriticBranchSet) -> GpuResult<Self> {
        let mut plan = std::mem::take(&mut self.immutable_plan_words);
        write_dendritic_branch_plan(
            &mut plan,
            self.ranges.immutable_plan_words.start,
            &self.ranges.layout.dendritic_branch_words,
            self.brain_slot.record.neuron_count,
            branches,
        )?;
        self.immutable_plan_words = plan;
        Ok(self)
    }

    pub(crate) fn capture_vnext_kv(&self, checkpoint: &mut crate::GpuV11Checkpoint) -> GpuResult<()> {
        self.ranges.capture_vnext_kv(&self.mutable_state_words, checkpoint)
    }

    pub(crate) fn with_vnext_state(
        mut self,
        config: &alife_core::VNextNeuralConfig,
        sparse_edges: &[crate::GpuV11SparseEdge],
        kv_scratchpad: &[f32],
    ) -> GpuResult<Self> {
        let mut plan = std::mem::take(&mut self.immutable_plan_words);
        write_vnext_plan_words(
            &mut plan,
            self.ranges.immutable_plan_words.start,
            &self.ranges.layout.vnext_plan_words,
            self.brain_slot.record.neuron_count,
            config,
            sparse_edges,
        )?;
        self.immutable_plan_words = plan;
        if !kv_scratchpad.is_empty() {
            self = self.with_restored_vnext_kv(kv_scratchpad)?;
        }
        Ok(self)
    }

    pub(crate) fn with_restored_vnext_kv(mut self, kv: &[f32]) -> GpuResult<Self> {
        let kv = if kv.is_empty() { &[0.0; alife_core::VNEXT_KV_LEN] } else { kv };
        bail_if!(kv.len() != GPU_VNEXT_KV_WORDS as usize || kv.iter().any(|v| !v.is_finite()), BAD);
        store_words_at(
            &mut self.mutable_state_words,
            self.ranges.mutable_state_words.start,
            self.ranges.layout.vnext_state_words.start,
            bytemuck::cast_slice(kv),
        )?;
        Ok(self)
    }

    pub(crate) fn with_added_lifetime_synapse(mut self, syn: &AddLifetimeSynapse) -> GpuResult<Self> {
        let (old_rec, old_counts) = (self.brain_slot.record, self.brain_slot.counts);
        let (neuron_count, synapse_count, recurrent_count) = (
            to_usize(old_rec.neuron_count)?,
            to_usize(old_rec.synapse_count)?,
            to_usize(old_rec.recurrent_synapse_count)?,
        );
        let (target, source) = (to_usize(syn.target)?, to_usize(syn.source)?);
        bail_if!(
            target >= neuron_count
                || source >= neuron_count
                || !syn.initial_weight.is_finite()
                || syn.route as usize >= old_counts.route_metadata
                || syn.evidence.source != syn.source
                || syn.evidence.target != syn.target
                || syn.route != syn.evidence.region as u32
                || old_counts.target_offsets != neuron_count.saturating_add(1)
                || old_counts.source_indices != recurrent_count
                || old_counts.route_indices != recurrent_count
                || old_counts.synapse_learning_metadata != synapse_count
                || old_counts.decoder_eligibility_metadata != synapse_count.saturating_sub(recurrent_count),
            BAD
        );
        let (new_syn, new_rec) = (add_usize(synapse_count, 1)?, add_usize(recurrent_count, 1)?);
        let l = &self.ranges.layout;
        for (r, count) in [
            (&l.genetic_weight_words, new_syn),
            (&l.alpha_words, new_syn),
            (&l.lifetime_weight_words, new_syn),
            (&l.fast_weight_words, new_syn),
            (&l.lifetime_weight_bank_1_words, new_syn),
            (&l.fast_weight_bank_1_words, new_syn),
            (&l.recurrent_eligibility_words, new_rec),
            (&l.recurrent_eligibility_bank_1_words, new_rec),
        ] {
            bail_if!(to_usize(r.end - r.start)? < count, CAP);
        }
        let (pb, wb, mb) = (
            self.ranges.immutable_plan_words.start,
            self.ranges.immutable_weight_words.start,
            self.ranges.mutable_state_words.start,
        );
        let mut plan = std::mem::take(&mut self.immutable_plan_words);
        let mut weights = std::mem::take(&mut self.immutable_weight_words);
        let mut mutable = std::mem::take(&mut self.mutable_state_words);
        let mut target_offsets = active_words_copy(&plan, pb, &l.target_offset_words, old_counts.target_offsets)?;
        bail_if!(
            target_offsets.first().copied() != Some(0)
                || target_offsets.last().copied() != Some(old_rec.recurrent_synapse_count)
                || target_offsets.windows(2).any(|w| w[0] > w[1]),
            BAD
        );
        let insertion = to_usize(*target_offsets.get(target + 1).ok_or(BAD)?)?;
        let target_start = to_usize(*target_offsets.get(target).ok_or(BAD)?)?;
        let mut source_indices = active_words_copy(&plan, pb, &l.source_index_words, recurrent_count)?;
        let mut route_indices = active_words_copy(&plan, pb, &l.route_index_words, recurrent_count)?;
        let mut alpha = active_words_copy(&weights, wb, &l.alpha_words, synapse_count)?;
        bail_if!(
            insertion > recurrent_count
                || target_start > insertion
                || source_indices.iter().any(|&v| v >= old_rec.neuron_count)
                || route_indices.iter().any(|&v| v as usize >= old_counts.route_metadata)
                || (target_start..insertion)
                    .any(|i| source_indices[i] == syn.source && alpha[i] == (-0.0_f32).to_bits()),
            BAD
        );
        let ins_u32 = to_u32(insertion)?;
        source_indices.insert(insertion, syn.source);
        route_indices.insert(insertion, syn.route);
        for o in target_offsets.iter_mut().skip(target + 1) {
            *o = add_u32(*o, 1)?;
        }
        let mut genetic_weights = active_words_copy(&weights, wb, &l.genetic_weight_words, synapse_count)?;
        genetic_weights.insert(insertion, syn.initial_weight.to_bits());
        alpha.insert(insertion, (-0.0_f32).to_bits());

        let mut syn_meta = read_pod_prefix::<GpuSynapseLearningMetadata>(
            &plan,
            pb,
            &l.synapse_learning_metadata_words,
            synapse_count,
        )?;
        for (i, row) in syn_meta.iter_mut().enumerate().skip(insertion) {
            row.global_synapse_id = add_u32(row.global_synapse_id, 1)?;
            if i < recurrent_count {
                row.eligibility_local_index = add_u32(row.eligibility_local_index, 1)?;
            }
        }
        syn_meta.insert(
            insertion,
            GpuSynapseLearningMetadata {
                global_synapse_id: ins_u32,
                kind: 1,
                source_neuron: syn.source,
                target_neuron: syn.target,
                receptor_index: 0,
                eligibility_local_index: ins_u32,
                decoder_metadata_local_or_max: u32::MAX,
                reserved: 0,
            },
        );
        map_pod_prefix::<GpuDecoderEligibilityMetadata>(
            &mut plan,
            pb,
            &l.decoder_eligibility_metadata_words,
            old_counts.decoder_eligibility_metadata,
            |rows| {
                rows.iter_mut().try_for_each(|r| add_u32(r.global_synapse_id, 1).map(|next| r.global_synapse_id = next))
            },
        )?;
        map_pod_prefix::<GpuDecoderFamilyRecord>(
            &mut plan,
            pb,
            &l.decoder_family_words,
            old_counts.decoder_families,
            |rows| {
                rows.iter_mut()
                    .try_for_each(|f| add_u32(f.decoder_synapse_start, 1).map(|next| f.decoder_synapse_start = next))
            },
        )?;
        map_pod_prefix::<GpuDecoderWeightIndexRecord>(
            &mut plan,
            pb,
            &l.decoder_weight_index_words,
            old_counts.decoder_weight_indices,
            |rows| {
                rows.iter_mut().try_for_each(|r| add_u32(r.global_synapse_id, 1).map(|next| r.global_synapse_id = next))
            },
        )?;
        let mut mem_wi = active_words_copy(&plan, pb, &l.memory_weight_index_words, old_counts.memory_weight_indices)?;
        for v in mem_wi.iter_mut().filter(|v| **v >= ins_u32) {
            *v = add_u32(*v, 1)?;
        }

        let mut ext = read_pod_at::<GpuBrainSlotExtensionRecord>(&mutable, mb, l.extension_words.start)?;
        bail_if!(ext.decoder_synapse_local_start != old_rec.recurrent_synapse_count, BAD);
        ext.decoder_synapse_local_start = to_u32(new_rec)?;
        store_pod_at(&mut mutable, mb, l.extension_words.start, &ext)?;
        map_pod_prefix::<GpuReplaySynapseSpanRecord>(
            &mut mutable,
            mb,
            &l.replay_span_words,
            old_counts.replay_capture_synapses,
            |rows| {
                rows.iter_mut()
                    .filter(|s| s.local_synapse_id >= ins_u32)
                    .try_for_each(|s| add_u32(s.local_synapse_id, 1).map(|next| s.local_synapse_id = next))
            },
        )?;

        for (off, words) in [
            (l.target_offset_words.start, target_offsets.as_slice()),
            (l.source_index_words.start, source_indices.as_slice()),
            (l.route_index_words.start, route_indices.as_slice()),
            (l.synapse_learning_metadata_words.start, bytemuck::cast_slice(&syn_meta)),
            (l.memory_weight_index_words.start, mem_wi.as_slice()),
        ] {
            store_words_at(&mut plan, pb, off, words)?;
        }
        store_words_at(&mut weights, wb, l.genetic_weight_words.start, &genetic_weights)?;
        store_words_at(&mut weights, wb, l.alpha_words.start, &alpha)?;

        let record = GpuBrainSlotRecord {
            synapse_count: to_u32(new_syn)?,
            recurrent_synapse_count: to_u32(new_rec)?,
            ..old_rec
        };
        let counts = GpuTypedCounts {
            source_indices: add_usize(old_counts.source_indices, 1)?,
            route_indices: add_usize(old_counts.route_indices, 1)?,
            synapse_learning_metadata: add_usize(old_counts.synapse_learning_metadata, 1)?,
            ..old_counts
        };
        record.validate_slice_a()?;
        validate_learning_slot_layout(&record, &counts, l, &plan, pb, &weights, wb, &mutable, mb)?;
        self.immutable_plan_words = plan;
        self.immutable_weight_words = weights;
        self.mutable_state_words = mutable;
        self.brain_slot.record = record;
        self.brain_slot.counts = counts;
        Ok(self)
    }

    pub(crate) fn with_remapped_live_mutable_state(
        mut self,
        previous: &GpuFixedSlotUpload,
        live_words: Vec<u32>,
    ) -> GpuResult<Self> {
        bail_if!(
            self.arena_ownership_token != previous.arena_ownership_token
                || self.ranges != previous.ranges
                || self.brain_slot.record.slot_generation != previous.brain_slot.record.slot_generation
                || live_words.len() != self.mutable_state_words.len(),
            STALE
        );
        let base = self.ranges.mutable_state_words.start;
        let fresh_ext = read_pod_at::<GpuBrainSlotExtensionRecord>(
            &self.mutable_state_words,
            base,
            self.ranges.layout.extension_words.start,
        )?;
        let mut fresh_spans = read_pod_prefix::<GpuReplaySynapseSpanRecord>(
            &self.mutable_state_words,
            base,
            &self.ranges.layout.replay_span_words,
            self.brain_slot.counts.replay_capture_synapses,
        )?;
        let live_spans = read_pod_prefix::<GpuReplaySynapseSpanRecord>(
            &live_words,
            base,
            &previous.ranges.layout.replay_span_words,
            previous.brain_slot.counts.replay_capture_synapses,
        )?;
        let mut old_by_id = BTreeMap::<(u32, u32, u32), VecDeque<usize>>::new();
        for (i, id) in recurrent_edge_identities(previous)?.into_iter().enumerate() {
            old_by_id.entry(id).or_default().push_back(i);
        }
        let (old_rec, new_rec) = (
            previous.brain_slot.record.recurrent_synapse_count as usize,
            self.brain_slot.record.recurrent_synapse_count as usize,
        );
        let (old_tot, new_tot) =
            (previous.brain_slot.record.synapse_count as usize, self.brain_slot.record.synapse_count as usize);
        let dec_count = old_tot.checked_sub(old_rec).filter(|&c| c == new_tot.saturating_sub(new_rec)).ok_or(BAD)?;
        let mut old_for_new = vec![None; new_tot];
        for (ni, id) in recurrent_edge_identities(&self)?.into_iter().enumerate() {
            old_for_new[ni] = old_by_id.get_mut(&id).and_then(VecDeque::pop_front);
        }
        for local in 0..dec_count {
            old_for_new[new_rec + local] = Some(old_rec + local);
        }
        bail_if!(fresh_spans.len() != live_spans.len(), BAD);
        let mut new_for_old = vec![None; old_tot];
        for (n, &o) in old_for_new.iter().enumerate() {
            if let Some(o) = o {
                new_for_old[o] = Some(n);
            }
        }
        for (fresh, live) in fresh_spans.iter_mut().zip(live_spans) {
            let new_id = new_for_old.get(live.local_synapse_id as usize).copied().flatten().ok_or(BAD)?;
            *fresh = live;
            fresh.local_synapse_id = to_u32(new_id)?;
        }

        let mut scratch = std::mem::replace(&mut self.mutable_state_words, live_words);
        let layout = &self.ranges.layout;
        let mut remap = |range: &Range<u32>, indices: &[Option<usize>]| -> GpuResult<()> {
            let bank = mutable_bank(&mut self.mutable_state_words, base, range)?;
            let src = scratch.get_mut(..bank.len()).ok_or(CAP)?;
            src.copy_from_slice(bank);
            let (active, pad) = bank.split_at_mut_checked(indices.len()).ok_or(CAP)?;
            for (v, idx) in active.iter_mut().zip(indices) {
                *v = match idx {
                    Some(i) => *src.get(*i).ok_or(BAD)?,
                    None => 0,
                };
            }
            pad.fill(0);
            Ok(())
        };
        for r in [
            &layout.lifetime_weight_words,
            &layout.fast_weight_words,
            &layout.lifetime_weight_bank_1_words,
            &layout.fast_weight_bank_1_words,
        ] {
            remap(r, &old_for_new)?;
        }
        for r in [&layout.recurrent_eligibility_words, &layout.recurrent_eligibility_bank_1_words] {
            remap(r, &old_for_new[..new_rec])?;
        }
        for r in [&layout.decoder_eligibility_words, &layout.decoder_eligibility_bank_1_words] {
            mutable_bank(&mut self.mutable_state_words, base, r)?.get_mut(dec_count..).ok_or(CAP)?.fill(0);
        }
        store_pod_at(&mut self.mutable_state_words, base, layout.extension_words.start, &fresh_ext)?;
        store_pod_slice_at(&mut self.mutable_state_words, base, layout.replay_span_words.start, &fresh_spans)?;
        self.validate_learning_layout()?;
        Ok(self)
    }
}

fn recurrent_edge_identities(u: &GpuFixedSlotUpload) -> GpuResult<Vec<(u32, u32, u32)>> {
    let pb = u.ranges.immutable_plan_words.start;
    let rec = u.brain_slot.record.recurrent_synapse_count as usize;
    let targets = validate_active_range(
        &u.immutable_plan_words,
        pb,
        &u.ranges.layout.target_offset_words,
        u.brain_slot.counts.target_offsets,
    )?;
    let sources = validate_active_range(&u.immutable_plan_words, pb, &u.ranges.layout.source_index_words, rec)?;
    let routes = validate_active_range(&u.immutable_plan_words, pb, &u.ranges.layout.route_index_words, rec)?;
    let mut ids = vec![(0, 0, 0); rec];
    for t in 0..u.brain_slot.record.neuron_count as usize {
        let (begin, end) = (*targets.get(t).ok_or(BAD)? as usize, *targets.get(t + 1).ok_or(BAD)? as usize);
        bail_if!(begin > end || end > rec, BAD);
        for i in begin..end {
            ids[i] = (sources[i], t as u32, routes[i]);
        }
    }
    Ok(ids)
}

fn mutable_bank<'a>(words: &'a mut [u32], base: u32, range: &Range<u32>) -> GpuResult<&'a mut [u32]> {
    let off = |w: u32| w.checked_sub(base).map(|n| n as usize).ok_or(BAD);
    words.get_mut(off(range.start)?..off(range.end)?).ok_or(CAP)
}

#[cfg(feature = "gpu-tests")]
fn v11_probe_offsets(u: &GpuFixedSlotUpload, decoder_local: u32, neuron: u32) -> GpuResult<[u32; 8]> {
    let dec_count =
        u.brain_slot.record.synapse_count.checked_sub(u.brain_slot.record.recurrent_synapse_count).ok_or(BAD)?;
    bail_if!(decoder_local >= dec_count || neuron >= u.brain_slot.record.neuron_count, BAD);
    let global = add_u32(u.brain_slot.record.recurrent_synapse_count, decoder_local)?;
    let l = &u.ranges.layout;
    Ok([
        add_u32(l.lifetime_weight_words.start, global)?,
        add_u32(l.lifetime_weight_bank_1_words.start, global)?,
        add_u32(l.fast_weight_words.start, global)?,
        add_u32(l.fast_weight_bank_1_words.start, global)?,
        add_u32(l.decoder_eligibility_words.start, decoder_local)?,
        add_u32(l.decoder_eligibility_bank_1_words.start, decoder_local)?,
        add_u32(l.activation_a_words.start, neuron)?,
        add_u32(l.activation_b_words.start, neuron)?,
    ])
}

fn active_words_copy(heap: &[u32], base: u32, range: &Range<u32>, count: usize) -> GpuResult<Vec<u32>> {
    Ok(validate_active_range(heap, base, range, count)?.to_vec())
}

fn store_pod_at<T: bytemuck::Pod>(dest: &mut [u32], base: u32, start: u32, value: &T) -> GpuResult<()> {
    store_words_at(dest, base, start, bytemuck::cast_slice(std::slice::from_ref(value)))
}

fn store_pod_slice_at<T: bytemuck::Pod>(dest: &mut [u32], base: u32, start: u32, values: &[T]) -> GpuResult<()> {
    store_words_at(dest, base, start, bytemuck::cast_slice(values))
}

fn store_words_at(dest: &mut [u32], base: u32, start: u32, words: &[u32]) -> GpuResult<()> {
    let local_start = start.checked_sub(base).ok_or(BAD)? as usize;
    dest.get_mut(local_start..add_usize(local_start, words.len())?).ok_or(CAP)?.copy_from_slice(words);
    Ok(())
}

#[derive(Default)]
pub(crate) struct ReusableReadbackPool(std::sync::Mutex<Option<wgpu::Buffer>>);

impl ReusableReadbackPool {
    pub(crate) fn take(&self, device: &wgpu::Device, min_size: u64, label: &'static str) -> wgpu::Buffer {
        if let Some(buf) = self.0.lock().unwrap_or_else(|e| e.into_inner()).take() {
            if buf.size() >= min_size {
                return buf;
            }
        }
        create_fixed_buffer(device, label, min_size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ)
    }

    pub(crate) fn put(&self, buffer: wgpu::Buffer) {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_none_or(|existing| buffer.size() >= existing.size()) {
            *slot = Some(buffer);
        }
    }

    pub(crate) fn read_mapped<R>(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        byte_count: u64,
        label: &'static str,
        encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer) -> GpuResult<()>,
        decode: impl FnOnce(&[u8]) -> GpuResult<R>,
    ) -> (Result<R, GpuClosedLoopError>, u64, u64) {
        let readback = self.take(device, byte_count, label);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        if let Err(err) = encode(&mut encoder, &readback) {
            self.put(readback);
            return (Err(err), 0, 0);
        }
        let command = encoder.finish();
        let (tx, rx) = mpsc::channel();
        command.map_buffer_on_submit(&readback, wgpu::MapMode::Read, 0..byte_count, move |r| {
            let _ = tx.send(r);
        });
        let sub = queue.submit(Some(command));
        let poll_started = std::time::Instant::now();
        let poll_ok = device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None }).is_ok();
        let poll_ns = u64::try_from(poll_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if !poll_ok {
            readback.unmap();
            return (Err(GpuClosedLoopError::SubmissionFailed), poll_ns, 0);
        }
        let recv_started = std::time::Instant::now();
        let recv_ok = rx.recv().ok().and_then(Result::ok).is_some();
        let recv_ns = u64::try_from(recv_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if !recv_ok {
            readback.unmap();
            return (Err(GpuClosedLoopError::SubmissionFailed), poll_ns, recv_ns);
        }
        let mapped = match readback.slice(..byte_count).get_mapped_range() {
            Ok(m) => m,
            Err(_) => {
                readback.unmap();
                return (Err(GpuClosedLoopError::SubmissionFailed), poll_ns, recv_ns);
            }
        };
        let out = decode(&mapped);
        drop(mapped);
        readback.unmap();
        self.put(readback);
        (out, poll_ns, recv_ns)
    }
}

pub(crate) struct GpuFixedClassArenaBuffers {
    brain_slots: wgpu::Buffer,
    phenotype_identities: wgpu::Buffer,
    immutable_plan_words: wgpu::Buffer,
    immutable_weight_words: wgpu::Buffer,
    dispatch_header_words: wgpu::Buffer,
    frame_payload_words: wgpu::Buffer,
    mutable_state_words: wgpu::Buffer,
    compact_readback: wgpu::Buffer,
    readback_pool: ReusableReadbackPool,
    arena_ownership_token: u64,
    buffer_set_token: u64,
    max_neurons: u32,
    slot_capacity: u32,
    sizes: GpuFixedArenaBufferSizes,
}

impl GpuFixedClassArenaBuffers {
    pub(crate) fn allocate(device: &wgpu::Device, plan: &GpuFixedClassArenaPlan) -> GpuResult<Self> {
        let sizes = plan.buffer_sizes();
        bail_if!(!plan.fits_device_limits(&device.limits()), CAP);
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let buffer_set_token = NEXT_BUFFER_SET_TOKEN
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .map_err(|_| OVF)?;
        let mk = |label, size| create_fixed_buffer(device, label, size, storage);
        Ok(Self {
            brain_slots: mk("closed-loop-runtime-brain-slots", sizes.brain_slots),
            phenotype_identities: mk("closed-loop-runtime-identities", sizes.phenotype_identities),
            immutable_plan_words: mk("closed-loop-runtime-immutable-plan", sizes.immutable_plan_words),
            immutable_weight_words: mk("closed-loop-runtime-immutable-weights", sizes.immutable_weight_words),
            dispatch_header_words: mk("closed-loop-runtime-dispatch", sizes.dispatch_header_words),
            frame_payload_words: mk("closed-loop-runtime-frame-payload", sizes.frame_payload_words),
            mutable_state_words: mk("closed-loop-runtime-mutable-state", sizes.mutable_state_words),
            compact_readback: create_fixed_buffer(
                device,
                "closed-loop-runtime-compact-readback",
                sizes.compact_readback,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            readback_pool: ReusableReadbackPool::default(),
            arena_ownership_token: plan.arena_ownership_token,
            buffer_set_token,
            max_neurons: plan.capacity().execution().max_neurons(),
            slot_capacity: plan.slot_capacity(),
            sizes,
        })
    }

    fn validate_slot_upload(&self, u: &GpuFixedSlotUpload) -> GpuResult<()> {
        alife_core::reject_if(
            u.arena_ownership_token != self.arena_ownership_token
                || u.ranges.arena_ownership_token != self.arena_ownership_token
                || u.ranges.slot >= self.slot_capacity
                || u.immutable_plan_words.len() != u.ranges.immutable_plan_words.len()
                || u.immutable_weight_words.len() != u.ranges.immutable_weight_words.len()
                || u.mutable_state_words.len() != u.ranges.mutable_state_words.len(),
            STALE,
        )
    }

    pub(crate) fn write_slot_upload(&self, queue: &wgpu::Queue, u: &GpuFixedSlotUpload) -> GpuResult<()> {
        self.validate_slot_upload(u)?;
        self.write_immutable_slot(queue, u);
        Ok(())
    }

    fn write_immutable_slot(&self, queue: &wgpu::Queue, u: &GpuFixedSlotUpload) {
        queue.write_buffer(&self.brain_slots, u.ranges.brain_slot_bytes.start, bytemuck::bytes_of(u.record()));
        queue.write_buffer(&self.phenotype_identities, u.ranges.identity_bytes.start, bytemuck::bytes_of(u.identity()));
        queue.write_buffer(
            &self.immutable_plan_words,
            u64::from(u.ranges.immutable_plan_words.start) * 4,
            bytemuck::cast_slice(&u.immutable_plan_words),
        );
        queue.write_buffer(
            &self.immutable_weight_words,
            u64::from(u.ranges.immutable_weight_words.start) * 4,
            bytemuck::cast_slice(&u.immutable_weight_words),
        );
    }

    #[cfg_attr(not(feature = "hot-weight-workbench"), allow(dead_code))]
    fn stage_copy(
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        staging: &mut Vec<wgpu::Buffer>,
        label: &'static str,
        contents: &[u8],
        dst: &wgpu::Buffer,
        dst_off: u64,
    ) {
        use wgpu::util::DeviceExt;
        if !contents.is_empty() {
            let src = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            encoder.copy_buffer_to_buffer(&src, 0, dst, dst_off, contents.len() as u64);
            staging.push(src);
        }
    }

    #[cfg_attr(not(feature = "hot-weight-workbench"), allow(dead_code))]
    pub(crate) fn record_weight_only_policy_upload(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        previous: &GpuFixedSlotUpload,
        next: &GpuFixedSlotUpload,
        staging: &mut Vec<wgpu::Buffer>,
    ) -> GpuResult<()> {
        self.validate_ranges(previous.ranges())?;
        let weights = previous.validate_weight_only_successor(next)?;
        Self::stage_copy(
            device,
            encoder,
            staging,
            "live-policy-compiled-identity",
            bytemuck::bytes_of(next.identity()),
            &self.phenotype_identities,
            next.ranges.identity_bytes.start,
        );
        Self::stage_copy(
            device,
            encoder,
            staging,
            "live-policy-learned-base-weights",
            bytemuck::cast_slice(&next.immutable_weight_words[weights]),
            &self.immutable_weight_words,
            u64::from(next.ranges.layout.genetic_weight_words.start) * 4,
        );
        Ok(())
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn validate_dendritic_successor(
        prev: &GpuFixedSlotUpload,
        next: &GpuFixedSlotUpload,
    ) -> GpuResult<Range<usize>> {
        bail_if!(
            prev.ranges != next.ranges
                || prev.record() != next.record()
                || prev.identity() != next.identity()
                || prev.immutable_weight_words != next.immutable_weight_words
                || prev.immutable_plan_words.len() != next.immutable_plan_words.len(),
            BAD
        );
        let base = prev.ranges.immutable_plan_words.start;
        let start = prev.ranges.layout.dendritic_branch_words.start.checked_sub(base).ok_or(BAD)? as usize;
        let end = prev.ranges.layout.vnext_plan_words.end.checked_sub(base).ok_or(BAD)? as usize;
        bail_if!(
            end > prev.immutable_plan_words.len()
                || start > end
                || prev.immutable_plan_words[..start] != next.immutable_plan_words[..start]
                || prev.immutable_plan_words[end..] != next.immutable_plan_words[end..],
            BAD
        );
        Ok(start..end)
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn record_dendritic_plan_upload(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        previous: &GpuFixedSlotUpload,
        next: &GpuFixedSlotUpload,
        staging: &mut Vec<wgpu::Buffer>,
    ) -> GpuResult<()> {
        self.validate_ranges(next.ranges())?;
        let words = Self::validate_dendritic_successor(previous, next)?;
        Self::stage_copy(
            device,
            encoder,
            staging,
            "workbench-dendritic-plan",
            bytemuck::cast_slice(&next.immutable_plan_words[words]),
            &self.immutable_plan_words,
            u64::from(next.ranges.layout.dendritic_branch_words.start) * 4,
        );
        Ok(())
    }

    #[cfg(feature = "hot-weight-workbench")]
    pub(crate) fn record_dendritic_plan_slice_upload(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ranges: &GpuFixedSlotRanges,
        source: &wgpu::Buffer,
        byte_len: u64,
    ) -> GpuResult<()> {
        self.validate_ranges(ranges)?;
        let expected_words =
            ranges.layout.vnext_plan_words.end.checked_sub(ranges.layout.dendritic_branch_words.start).ok_or(BAD)?;
        bail_if!(u64::from(expected_words) * 4 != byte_len, BAD);
        if byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                source,
                0,
                &self.immutable_plan_words,
                u64::from(ranges.layout.dendritic_branch_words.start) * 4,
                byte_len,
            );
        }
        Ok(())
    }

    pub(crate) fn write_mutable_slot_upload(&self, queue: &wgpu::Queue, u: &GpuFixedSlotUpload) -> GpuResult<()> {
        bail_if!(
            u.arena_ownership_token != self.arena_ownership_token
                || u.ranges.arena_ownership_token != self.arena_ownership_token
                || u.ranges.slot >= self.slot_capacity
                || u.mutable_state_words.len() != u.ranges.mutable_state_words.len(),
            STALE
        );
        self.write_mutable_slot(queue, u);
        Ok(())
    }

    fn write_mutable_slot(&self, queue: &wgpu::Queue, u: &GpuFixedSlotUpload) {
        queue.write_buffer(
            &self.mutable_state_words,
            u64::from(u.ranges.mutable_state_words.start) * 4,
            bytemuck::cast_slice(&u.mutable_state_words),
        );
    }

    pub(crate) fn validate_v11_topology_upload(&self, u: &GpuFixedSlotUpload) -> GpuResult<()> {
        self.validate_slot_upload(u)?;
        self.validate_ranges(&u.ranges)
    }

    pub(crate) fn write_v11_topology_upload(&self, queue: &wgpu::Queue, u: &GpuFixedSlotUpload) -> GpuResult<()> {
        self.validate_v11_topology_upload(u)?;
        self.write_immutable_slot(queue, u);
        self.write_mutable_slot(queue, u);
        Ok(())
    }

    pub(crate) fn read_live_mutable_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges: &GpuFixedSlotRanges,
    ) -> GpuResult<Vec<u32>> {
        self.validate_ranges(ranges)?;
        let bytes = mul_u64(u64::from(ranges.mutable_state_words.end - ranges.mutable_state_words.start), 4)?;
        self.readback_pool
            .read_mapped(
                device,
                queue,
                bytes,
                "closed-loop-v11-mutable-readback",
                |enc, rb| {
                    enc.copy_buffer_to_buffer(
                        &self.mutable_state_words,
                        u64::from(ranges.mutable_state_words.start) * 4,
                        rb,
                        0,
                        bytes,
                    );
                    Ok(())
                },
                |mapped| Ok(bytemuck::cast_slice::<u8, u32>(mapped).to_vec()),
            )
            .0
    }

    pub(crate) fn snapshot_fixed_slot_upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        brain_slot: GpuBrainSlot,
        ranges: GpuFixedSlotRanges,
        include_kv: bool,
    ) -> GpuResult<(GpuFixedSlotUpload, u64, u64, u64)> {
        self.validate_ranges(&ranges)?;
        let plan_bytes = mul_u64(u64::from(ranges.immutable_plan_words.end - ranges.immutable_plan_words.start), 4)?;
        let weight_bytes =
            mul_u64(u64::from(ranges.immutable_weight_words.end - ranges.immutable_weight_words.start), 4)?;
        let imm_bytes = add_u64(plan_bytes, weight_bytes)?;
        let kv_bytes = if include_kv { u64::from(GPU_VNEXT_KV_WORDS) * 4 } else { 0 };
        let total_bytes = add_u64(imm_bytes, kv_bytes)?;
        let plan_words_len = usize::try_from(plan_bytes / 4).map_err(|_| OVF)?;
        let (res, poll_ns, recv_ns) = self.readback_pool.read_mapped(
            device,
            queue,
            total_bytes,
            "closed-loop-live-topology-readback",
            |enc, rb| {
                enc.copy_buffer_to_buffer(
                    &self.immutable_plan_words,
                    u64::from(ranges.immutable_plan_words.start) * 4,
                    rb,
                    0,
                    plan_bytes,
                );
                enc.copy_buffer_to_buffer(
                    &self.immutable_weight_words,
                    u64::from(ranges.immutable_weight_words.start) * 4,
                    rb,
                    plan_bytes,
                    weight_bytes,
                );
                if include_kv {
                    enc.copy_buffer_to_buffer(
                        &self.mutable_state_words,
                        u64::from(ranges.kv_words()?.start) * 4,
                        rb,
                        imm_bytes,
                        kv_bytes,
                    );
                }
                Ok(())
            },
            |mapped| {
                let words = bytemuck::cast_slice::<u8, u32>(mapped);
                let (imm, kv) = words.split_at(words.len() - (kv_bytes / 4) as usize);
                let (p, w) = imm.split_at(plan_words_len);
                let mut mutable = vec![0; ranges.mutable_state_words.len()];
                if include_kv {
                    store_words_at(
                        &mut mutable,
                        ranges.mutable_state_words.start,
                        ranges.layout.vnext_state_words.start,
                        kv,
                    )?;
                }
                Ok((p.to_vec(), w.to_vec(), mutable))
            },
        );
        let (plan, weights, mutable) = res?;
        Ok((
            GpuFixedSlotUpload::from_existing_slot(brain_slot, ranges, plan, weights, mutable),
            total_bytes,
            poll_ns,
            recv_ns,
        ))
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn read_v11_mutable_probe(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &GpuFixedSlotUpload,
        decoder_local: u32,
        neuron: u32,
    ) -> GpuResult<GpuV11MutableStateProbe> {
        let words = self.read_live_mutable_slot(device, queue, upload.ranges())?;
        let off = v11_probe_offsets(upload, decoder_local, neuron)?;
        let base = upload.ranges.mutable_state_words.start;
        let rd = |abs: u32| words.get((abs - base) as usize).copied().ok_or(GpuClosedLoopError::CapacityExceeded);
        Ok(GpuV11MutableStateProbe {
            lifetime_weight_banks: [rd(off[0])?, rd(off[1])?],
            fast_weight_banks: [rd(off[2])?, rd(off[3])?],
            decoder_eligibility_banks: [rd(off[4])?, rd(off[5])?],
            activation_sides: [rd(off[6])?, rd(off[7])?],
        })
    }

    #[cfg(feature = "gpu-tests")]
    pub(crate) fn seed_v11_mutable_probe(
        &self,
        queue: &wgpu::Queue,
        upload: &GpuFixedSlotUpload,
        decoder_local: u32,
        neuron: u32,
        probe: GpuV11MutableStateProbe,
    ) -> GpuResult<()> {
        self.validate_ranges(upload.ranges())?;
        let values = [
            probe.lifetime_weight_banks,
            probe.fast_weight_banks,
            probe.decoder_eligibility_banks,
            probe.activation_sides,
        ]
        .concat();
        for (offset, value) in v11_probe_offsets(upload, decoder_local, neuron)?.into_iter().zip(values) {
            queue.write_buffer(&self.mutable_state_words, u64::from(offset) * 4, bytemuck::bytes_of(&value));
        }
        Ok(())
    }

    pub(crate) fn record_full_slot_scrub(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ranges: &GpuFixedSlotRanges,
    ) -> GpuResult<()> {
        self.validate_ranges(ranges)?;
        for (heap, range) in ranges.full_scrub_ranges() {
            let buffer = match heap {
                GpuFixedArenaHeap::BrainSlots => &self.brain_slots,
                GpuFixedArenaHeap::PhenotypeIdentities => &self.phenotype_identities,
                GpuFixedArenaHeap::ImmutablePlanWords => &self.immutable_plan_words,
                GpuFixedArenaHeap::ImmutableWeightWords => &self.immutable_weight_words,
                GpuFixedArenaHeap::MutableStateWords => &self.mutable_state_words,
            };
            encoder.clear_buffer(buffer, range.start, Some(range.end - range.start));
        }
        Ok(())
    }

    fn validate_ranges(&self, r: &GpuFixedSlotRanges) -> GpuResult<()> {
        alife_core::reject_if(
            r.arena_ownership_token != self.arena_ownership_token
                || r.slot >= self.slot_capacity
                || r.brain_slot_bytes.end > self.sizes.brain_slots
                || r.identity_bytes.end > self.sizes.phenotype_identities
                || u64::from(r.immutable_plan_words.end) * 4 > self.sizes.immutable_plan_words
                || u64::from(r.immutable_weight_words.end) * 4 > self.sizes.immutable_weight_words
                || u64::from(r.mutable_state_words.end) * 4 > self.sizes.mutable_state_words,
            STALE,
        )
    }

    pub(crate) fn neural_buffers(&self) -> [&wgpu::Buffer; 7] {
        [
            &self.brain_slots,
            &self.phenotype_identities,
            &self.immutable_plan_words,
            &self.immutable_weight_words,
            &self.dispatch_header_words,
            &self.frame_payload_words,
            &self.mutable_state_words,
        ]
    }
    pub(crate) const fn compact_readback(&self) -> &wgpu::Buffer {
        &self.compact_readback
    }
    pub(crate) const fn ownership_token(&self) -> u64 {
        self.arena_ownership_token
    }
    pub(crate) const fn buffer_set_token(&self) -> u64 {
        self.buffer_set_token
    }
    pub(crate) const fn max_neurons(&self) -> u32 {
        self.max_neurons
    }
    pub(crate) fn dispatch_capacity_words(&self) -> usize {
        (self.sizes.dispatch_header_words / 4) as usize
    }
    pub(crate) fn frame_payload_capacity_words(&self) -> usize {
        (self.sizes.frame_payload_words / 4) as usize
    }
    pub(crate) const fn compact_readback_capacity_bytes(&self) -> u64 {
        self.sizes.compact_readback
    }
}

fn create_fixed_buffer(
    device: &wgpu::Device,
    label: &'static str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

fn span_u32(cursor: &mut u32, len: u32) -> GpuResult<Range<u32>> {
    let start = *cursor;
    *cursor = add_u32(start, len)?;
    Ok(start..*cursor)
}

fn align_words(words: u32, alignment_bytes: u32) -> GpuResult<u32> {
    let aw = alignment_bytes
        .checked_div(4)
        .filter(|&v| v > 0 && alignment_bytes.is_multiple_of(4))
        .ok_or(GpuClosedLoopError::LayoutMismatch)?;
    let rem = words % aw;
    if rem == 0 {
        Ok(words)
    } else {
        add_u32(words, aw - rem)
    }
}

fn shift_range(range: &mut Range<u32>, base: u32) -> GpuResult<()> {
    range.start = add_u32(range.start, base)?;
    range.end = add_u32(range.end, base)?;
    Ok(())
}

#[cfg(test)]
mod fixed_arena_tests {
    use super::*;
    use alife_core::{
        BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
        MAX_REPLAY_CAPTURE_SYNAPSES,
    };

    #[test]
    fn fixed_slot_ranges_are_disjoint_and_ceiling_derived_for_every_promoted_class() {
        for capacity in BrainCapacityClass::production_classes() {
            let plan = GpuFixedClassArenaPlan::new(capacity, 4, 512 * 1024 * 1024).unwrap();
            assert_eq!(plan.relative_layout.replay_span_words.len(), (MAX_REPLAY_CAPTURE_SYNAPSES * 4) as usize);
            assert_eq!(plan.strides().encoder_assignment_count, capacity.execution().max_neurons() * 2);
            assert_eq!(plan.strides().projection_count, capacity.execution().max_active_tiles());
            assert_eq!(plan.strides().route_count, capacity.execution().max_active_tiles());
            for slot in 0..4 {
                let current = plan.slot_ranges(slot).unwrap();
                assert_eq!(current.slot(), slot);
                if slot > 0 {
                    let prev = plan.slot_ranges(slot - 1).unwrap();
                    assert!(prev.brain_slot_bytes.end <= current.brain_slot_bytes.start);
                    assert!(prev.identity_bytes.end <= current.identity_bytes.start);
                    assert!(prev.immutable_plan_words.end <= current.immutable_plan_words.start);
                    assert!(prev.immutable_weight_words.end <= current.immutable_weight_words.start);
                    assert!(prev.mutable_state_words.end <= current.mutable_state_words.start);
                }
            }
        }
        assert_eq!(
            GpuFixedClassArenaPlan::new(BrainCapacityClass::n512(), 3, 512 * 1024 * 1024)
                .unwrap()
                .sizes
                .compact_readback,
            3 * crate::GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES as u64
        );
        const {
            assert!(crate::GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES >= crate::GPU_FAST_PLASTICITY_COMMIT_BYTES);
            assert!(crate::GPU_COMPACT_READBACK_CAPACITY_PER_ROW_BYTES >= crate::GPU_CLOSED_LOOP_TICK_READBACK_BYTES);
        }
        let capacity = BrainCapacityClass::n512();
        let genome = BrainGenome::scaffold(701, capacity.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &dev, SensorProfile::PrivilegedAffordanceV1).unwrap();
        let plan = GpuFixedClassArenaPlan::new(capacity, 2, 512 * 1024 * 1024).unwrap();
        let upload = plan.prepare_slot_upload(1, 9, &phenotype).unwrap();
        plan.validate_slot_handle(upload.brain_slot()).unwrap();
        assert_eq!((upload.record().slot, upload.record().slot_generation), (1, 9));
        assert_eq!(upload.record().encoder_plan_offset, upload.ranges().layout.encoder_plan_words.start);
        let mb = upload.ranges().mutable_state_words.start;
        let ext: GpuBrainSlotExtensionRecord =
            read_pod_at(&upload.mutable_state_words, mb, upload.record().extension_record_offset).unwrap();
        assert_eq!(ext.schema_version, GPU_CLOSED_LOOP_LAYOUT_VERSION);
        let state: GpuSlotLearningStateRecord =
            read_pod_at(&upload.mutable_state_words, mb, ext.learning_state_offset).unwrap();
        assert_eq!((state.active_weight_bank, state.active_eligibility_bank, state.pending_valid), (0, 0, 0));
    }

    #[test]
    fn live_topology_checkpoint_matcher_agrees_with_projection_and_rejects_every_field_mutation() {
        let capacity = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(709, capacity.id());
        let dev = DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(0.35).unwrap());
        let phenotype =
            PhenotypeCompiler::compile(&genome, &capacity, &dev, SensorProfile::GroundedObjectSlotsV1).unwrap();
        let plan = GpuFixedClassArenaPlan::new(capacity, 1, 512 * 1024 * 1024).unwrap();
        let mut v11 = crate::GpuV11CausalState::for_phenotype(&phenotype).unwrap();
        v11.set_vnext_config(alife_core::VNextNeuralConfig {
            kv_scratchpad_enabled: true,
            kv_write_gate_neuron: 1680,
            kv_reset_gate_neuron: 1681,
            ..alife_core::VNextNeuralConfig::default()
        })
        .unwrap();
        v11.set_vnext_sparse_edges(vec![
            crate::GpuV11SparseEdge { source: 0, target: 10, weight: 0.25, route: 0 },
            crate::GpuV11SparseEdge { source: 1, target: 5, weight: -0.25, route: 0 },
        ])
        .unwrap();
        v11.set_vnext_kv_scratchpad((0..alife_core::VNEXT_KV_LEN).map(|i| (i as f32) * 0.015_625).collect()).unwrap();
        let inherited =
            phenotype.synapses().iter().find(|s| s.kind() == alife_core::CompiledSynapseKind::Recurrent).unwrap();
        let addition = AddLifetimeSynapse {
            source: inherited.source(),
            target: inherited.target(),
            route: u32::from(inherited.route_index()),
            initial_weight: 0.125,
            evidence: alife_core::CoactivationEvidence {
                region: inherited.route_index(),
                source: inherited.source(),
                target: inherited.target(),
                coactivation: 1,
                eligibility: 1,
                concept_gap_support: 0,
            },
        };
        let mut upload = plan
            .prepare_slot_upload(0, 1, &phenotype)
            .unwrap()
            .with_dendritic_branches(v11.dendritic_branches())
            .unwrap()
            .with_vnext_state(v11.vnext_config(), v11.vnext_sparse_edges(), v11.vnext_kv_scratchpad())
            .unwrap()
            .with_added_lifetime_synapse(&addition)
            .unwrap();
        upload.validate_learning_layout().unwrap();
        let v11_cp = v11.checkpoint();
        let expected = upload.live_topology_checkpoint(phenotype.phenotype_hash(), v11_cp.clone()).unwrap();
        expected.validate_for_capacity(&capacity).unwrap();
        assert!(upload.matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11_cp, &expected).unwrap());

        let mutations: [fn(&mut GpuLiveTopologyCheckpointV1); 18] = [
            |c| c.schema_version ^= 1,
            |c| c.canonical_digest = [0; 4],
            |c| c.phenotype_hash.0[0] ^= 1,
            |c| c.neuron_count ^= 1,
            |c| c.total_synapse_count ^= 1,
            |c| c.recurrent_synapse_count ^= 1,
            |c| c.decoder_synapse_count ^= 1,
            |c| c.target_offsets[1] ^= 1,
            |c| c.source_indices[0] ^= 1,
            |c| c.route_indices[0] ^= 1,
            |c| c.genetic_weight_bits[0] ^= 1,
            |c| c.alpha_bits[0] ^= 1,
            |c| c.synapse_learning_metadata_words[0] ^= 1,
            |c| c.decoder_eligibility_metadata_words[0] ^= 1,
            |c| c.decoder_synapse_starts[0] ^= 1,
            |c| c.decoder_weight_global_synapse_ids[0] ^= 1,
            |c| {
                if let Some(first) = c.memory_weight_indices.first_mut() {
                    *first ^= 1;
                } else {
                    c.memory_weight_indices.push(0);
                }
            },
            |c| c.v11_checkpoint.vnext_kv_scratchpad[0] += 1.0,
        ];
        for mutate in mutations {
            let mut mutated = expected.clone();
            mutate(&mut mutated);
            assert!(!upload.matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11_cp, &mutated).unwrap());
        }
        let mut unsorted = expected.clone();
        unsorted.v11_checkpoint.vnext_sparse_edges.reverse();
        assert!(!upload.matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11_cp, &unsorted).unwrap());
        let mut tampered = expected.clone();
        tampered.canonical_digest[0] ^= 1;
        assert!(tampered.validate_for_capacity(&capacity).is_err());

        let active_syn = upload.brain_slot.record.synapse_count as usize;
        let g_start =
            (upload.ranges.layout.genetic_weight_words.start - upload.ranges.immutable_weight_words.start) as usize;
        let g_end =
            (upload.ranges.layout.genetic_weight_words.end - upload.ranges.immutable_weight_words.start) as usize;
        if g_start + active_syn < g_end {
            upload.immutable_weight_words[g_start + active_syn] = 1;
            assert!(matches!(
                upload.matches_live_topology_checkpoint(phenotype.phenotype_hash(), &v11_cp, &expected),
                Err(GpuClosedLoopError::MalformedUpload)
            ));
            assert!(matches!(upload.validate_learning_layout(), Err(GpuClosedLoopError::MalformedUpload)));
        }
    }
}
