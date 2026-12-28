//! Passive, test-only observation of one candidate per existing selector row.
//! Nothing here writes a dispatch input or runs a second neural pass.

use super::*;
use crate::{GpuCandidateRecord, GpuMemoryChannelPlan, GpuSlotLearningStateRecord};
use alife_core::{CompiledSynapseKind, DecoderHeadKind, N2048FoundationLayoutV1};
use std::ops::Range;

#[cfg(test)]
mod tests;

const FAMILIES: usize = N2048FoundationLayoutV1::CANDIDATE_FAMILY_COUNT as usize;
const ROWS: usize = N2048FoundationLayoutV1::MEMORY_DECODER_SYNAPSE_COUNT as usize / FAMILIES;
const CANDIDATE_WORDS: u32 = (std::mem::size_of::<GpuCandidateRecord>() / 4) as u32;
const STATE_WORDS: u32 = (std::mem::size_of::<GpuSlotLearningStateRecord>() / 4) as u32;
const PLAN_WORDS: u32 = (std::mem::size_of::<GpuMemoryChannelPlan>() / 4) as u32;

/// Host observations for a within-frame comparison. Only the candidate index
/// determines the readback address. Neither vector is sent to the device.
#[derive(Clone, Copy, Debug)]
pub struct GpuSelectorMemoryRequest {
    pub frame_digest: PerceptionFrameDigest,
    pub candidate_index: u16,
    pub weighted_family_before: [f32; 4],
    pub weighted_family_after: [f32; 4],
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuSelectorMemoryProbe {
    pub candidate_index: u16,
    pub action_id: u32,
    pub family: u32,
    pub dispatch_generation: u64,
    pub active_weight_bank: u32,
    pub active_weight_generation: u64,
    pub active_eligibility_bank: u32,
    pub active_eligibility_generation: u64,
    pub staged_eligibility_generation: u64,
    pub gpu_weighted_family: [f32; 4],
    pub after_matches_gpu: bool,
    pub projected_memory: Option<GpuSelectorMemoryProjection>,
    pub selected_for_eligibility: bool,
    /// Joint motor slots are zero-based. None denotes single-selection mode.
    pub selected_slots: Option<Vec<usize>>,
    pub selected_family_candidates: Vec<u16>,
    pub family_eligibility: GpuSelectorFamilyEligibility,
}

/// CPU estimate from the same 12 inputs, active banks and memory map. Only
/// lanes 32..35 vary. Cognitive context has a separate clamp in WGSL.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuSelectorMemoryProjection {
    pub rows: usize,
    pub max_gain: f32,
    pub raw_before: f32,
    pub raw_after: f32,
    pub clamped_before: f32,
    pub clamped_after: f32,
    pub clamped_delta: f32,
}

/// Counts in lane order 32..35, across all rows of the candidate's family.
/// Decay and other selected candidates of this family can also change staging.
/// A pending trace does not establish a committed weight update.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct GpuSelectorFamilyEligibility {
    pub rows: [u32; 4],
    pub active_nonzero: [u32; 4],
    pub staged_nonzero: [u32; 4],
    pub staged_different: [u32; 4],
}

// Copy the candidate's family only. The original fixed-slot heaps stay on
// device. The copy list below follows this record in declaration order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Readback {
    candidate: GpuCandidateRecord,
    learning: GpuSlotLearningStateRecord,
    plan: GpuMemoryChannelPlan,
    inputs: [f32; 12],
    map: [u32; ROWS],
    genetic: [f32; ROWS],
    lifetime: [f32; ROWS],
    alpha: [f32; ROWS],
    fast: [f32; ROWS],
    active: [f32; ROWS],
    staged: [f32; ROWS],
}

const ROW_BYTES: u64 = std::mem::size_of::<Readback>() as u64;

struct Binding {
    original: usize,
    request: GpuSelectorMemoryRequest,
    candidate: GpuCandidateRecord,
    plan: GpuMemoryChannelPlan,
    first: u32,
    lane_counts: [usize; 12],
    dispatch_generation: u64,
    weight_bank: u8,
    weight_generation: u64,
    eligibility_bank: u8,
}

// The upload sorts decoders by (head, family, lane, ...). Only the lane
// multiplicities are needed here. We read the actual weights in device order
// and check every mapped local ID before using them, including duplicate lanes.
fn lane_counts(brain: &BrainPhenotype, family: CandidateActionFamily) -> Option<[usize; 12]> {
    if brain.brain_class_id() != BrainCapacityClass::N2048_ID {
        return None;
    }
    let decoder = brain.memory_decoder()?;
    if decoder.decoder_synapse_count() as usize != ROWS * FAMILIES {
        return None;
    }
    let first = (decoder.decoder_synapse_start() as usize).checked_add(usize::from(family.raw()) * ROWS)?;
    let mut counts = [0; 12];
    for row in brain.synapses().get(first..first.checked_add(ROWS)?)? {
        let CompiledSynapseKind::Decoder(c) = row.kind() else { return None };
        if c.head() != DecoderHeadKind::MemoryContext || c.family() != family {
            return None;
        }
        *counts.get_mut(usize::from(c.input_lane().checked_sub(24)?))? += 1;
    }
    (!counts.contains(&0)).then_some(counts)
}

// (neural_buffers binding, absolute source word range).
type Span = (usize, Range<u32>);

fn span(binding: usize, range: &Range<u32>, offset: u32, words: u32) -> Option<Span> {
    let start = range.start.checked_add(offset)?;
    let end = start.checked_add(words)?;
    (end <= range.end).then_some((binding, start..end))
}

impl Binding {
    fn prepare(
        original: usize,
        request: GpuSelectorMemoryRequest,
        input: GpuRuntimeTickInput<'_>,
        resident: &ResidentBrainSlot,
        batch: &GpuActiveBatchUpload,
        row: usize,
    ) -> Option<(Self, [Span; 11])> {
        let header = batch.learning_headers().get(row)?;
        let slot = &resident.brain_slot;
        let index = u32::from(request.candidate_index);
        let action = input.frame.candidates().get(index as usize)?;
        if request.frame_digest != input.frame.frame_digest()
            || request.candidate_index != action.candidate_index
            || header.slot != input.handle.slot()
            || header.slot_generation != input.handle.generation()
            || header.brain_slot_index != slot.brain_slot_index()
            || header.class_id != slot.record().class_id
            || header.recurrent_synapse_count != slot.record().recurrent_synapse_count
            || header.candidate_count as usize != input.frame.candidates().len()
            || header.decoder_input_stride < 36
            || header.decoder_input_stride != slot.decoder_input_stride()
            || batch.memory_context_bindings().get(row)?.as_ref()?.final_frame_digest != request.frame_digest
            || !request.weighted_family_before.iter().chain(&request.weighted_family_after).all(|v| v.is_finite())
        {
            return None;
        }
        let candidate_start = header.candidate_offset.checked_add(index.checked_mul(CANDIDATE_WORDS)?)?;
        let candidate_end = candidate_start.checked_add(CANDIDATE_WORDS)?;
        let candidate = GpuCandidateRecord::from_words(
            batch.dispatch_header_words().get(candidate_start as usize..candidate_end as usize)?,
        )
        .ok()?;
        let feature =
            header.decoder_learning_input_offset.checked_add(index.checked_mul(header.decoder_input_stride)?)?;
        if candidate.candidate_index != index
            || candidate.action_id != action.action_id.raw()
            || candidate.family != u32::from(action.family.raw())
            || candidate.feature_offset != feature
        {
            return None;
        }
        let plan = GpuMemoryChannelPlan::try_from(resident.phenotype.candidate_decoder().memory_channel()?).ok()?;
        if plan.memory_decoder_synapse_count as usize != ROWS * FAMILIES {
            return None;
        }
        let lane_counts = lane_counts(&resident.phenotype, action.family)?;
        let n = ROWS as u32;
        let family_offset = candidate.family.checked_mul(n)?;
        let decoder = u32::try_from(slot.typed_counts().decoder_weight_indices).ok()?.checked_add(family_offset)?;
        let first = header.recurrent_synapse_count.checked_add(decoder)?;
        if decoder.checked_add(n)? > header.decoder_synapse_count || first.checked_add(n)? > slot.record().synapse_count
        {
            return None;
        }
        let r = slot.word_ranges();
        let weight_bank = resident.active_weight_bank;
        let eligibility_bank = resident.active_eligibility_bank;
        let (lifetime, fast) = match weight_bank {
            0 => (&r.lifetime_weight_words, &r.fast_weight_words),
            1 => (&r.lifetime_weight_bank_1_words, &r.fast_weight_bank_1_words),
            _ => return None,
        };
        let (active, staged) = match eligibility_bank {
            0 => (&r.decoder_eligibility_words, &r.decoder_eligibility_bank_1_words),
            1 => (&r.decoder_eligibility_bank_1_words, &r.decoder_eligibility_words),
            _ => return None,
        };
        let payload = 0..u32::try_from(batch.frame_payload_words().len()).ok()?;
        let spans = [
            (4, candidate_start..candidate_end),
            span(6, &r.learning_state_words, 0, STATE_WORDS)?,
            span(2, &r.memory_channel_plan_words, 0, PLAN_WORDS)?,
            span(5, &payload, feature.checked_add(24)?, 12)?,
            span(2, &r.memory_weight_index_words, family_offset, n)?,
            span(3, &r.genetic_weight_words, first, n)?,
            span(6, lifetime, first, n)?,
            span(3, &r.alpha_words, first, n)?,
            span(6, fast, first, n)?,
            span(6, active, decoder, n)?,
            span(6, staged, decoder, n)?,
        ];
        Some((
            Self {
                original,
                request,
                candidate,
                plan,
                first,
                lane_counts,
                weight_bank,
                eligibility_bank,
                dispatch_generation: header.dispatch_generation(),
                weight_generation: resident.active_weight_generation,
            },
            spans,
        ))
    }

    fn project(&self, data: &Readback) -> Option<(GpuSelectorMemoryProjection, GpuSelectorFamilyEligibility)> {
        if data.candidate != self.candidate
            || data.plan != self.plan
            || !data.plan.has_valid_gain_contract()
            || data.learning.schema_version != u32::from(alife_core::SchemaVersions::CURRENT.learning.raw())
            || data.learning.active_weight_bank != u32::from(self.weight_bank)
            || data.learning.active_eligibility_bank != u32::from(self.eligibility_bank)
            || data.learning.pending_valid != 1
            || generation(data.learning.active_weight_generation_lo, data.learning.active_weight_generation_hi)
                != self.weight_generation
            || !data.inputs.iter().all(|x| x.is_finite())
        {
            return None;
        }
        let mut eligibility = GpuSelectorFamilyEligibility::default();
        let mut before = 0.0_f32;
        let mut after = 0.0_f32;
        let mut i = 0;
        // Match add_candidate_memory_context in WGSL. Summing the family
        // separately or subtracting two unclamped terms loses saturation.
        for (lane, count) in self.lane_counts.into_iter().enumerate() {
            let observed = data.inputs[lane];
            let baseline = if lane < 8 { observed } else { self.request.weighted_family_before[lane - 8] };
            for _ in 0..count {
                if data.map.get(i).copied()? != self.first.checked_add(i as u32)? {
                    return None;
                }
                let weight = data.genetic[i] + data.lifetime[i] + data.alpha[i] * data.fast[i];
                before += baseline * weight;
                after += observed * weight;
                if !before.is_finite() || !after.is_finite() {
                    return None;
                }
                if lane >= 8 {
                    let k = lane - 8;
                    let (old, new) = (data.active[i], data.staged[i]);
                    if !(-1.0..=1.0).contains(&old) || !(-1.0..=1.0).contains(&new) {
                        return None;
                    }
                    eligibility.rows[k] += 1;
                    eligibility.active_nonzero[k] += u32::from(old != 0.0);
                    eligibility.staged_nonzero[k] += u32::from(new != 0.0);
                    eligibility.staged_different[k] += u32::from(old != new);
                }
                i += 1;
            }
        }
        let max_gain = data.plan.max_candidate_gain;
        let clamped_before = before.clamp(-max_gain, max_gain);
        let clamped_after = after.clamp(-max_gain, max_gain);
        let clamped_delta = clamped_after - clamped_before;
        if i != ROWS || !clamped_delta.is_finite() {
            return None;
        }
        Some((
            GpuSelectorMemoryProjection {
                rows: i,
                max_gain,
                raw_before: before,
                raw_after: after,
                clamped_before,
                clamped_after,
                clamped_delta,
            },
            eligibility,
        ))
    }

    fn decode(&self, data: &Readback, tick: &GpuClosedLoopTick) -> Option<GpuSelectorMemoryProbe> {
        let diag = tick.selector_diagnostic.as_ref()?;
        let pending = tick.pending_eligibility.identity();
        let state = &data.learning;
        let index = self.request.candidate_index;
        let candidate = diag.candidates.get(usize::from(index))?;
        if tick.frame_digest != self.request.frame_digest
            || tick.dispatch_generation != self.dispatch_generation
            || diag.frame_digest != tick.frame_digest
            || diag.dispatch_generation != tick.dispatch_generation
            || diag.phenotype_hash != pending.phenotype_hash()
            || pending.dispatch_generation() != tick.dispatch_generation
            || pending.frame_digest() != tick.frame_digest
            || pending.active_eligibility_generation()
                != generation(state.active_eligibility_generation_lo, state.active_eligibility_generation_hi)
            || pending.staging_eligibility_generation()
                != generation(state.inactive_eligibility_generation_lo, state.inactive_eligibility_generation_hi)
            || candidate.candidate_index != index
            || candidate.action_id.raw() != self.candidate.action_id
            || u32::from(candidate.family.raw()) != self.candidate.family
            || candidate.final_logit.is_none()
        {
            return None;
        }
        let (projection, family_eligibility) = self.project(data)?;
        let gpu_weighted_family = <[f32; 4]>::try_from(&data.inputs[8..]).ok()?;
        let after_matches_gpu = gpu_weighted_family == self.request.weighted_family_after;
        // Mirror the selected, deduplicated slot membership used by
        // accumulate_decoder_eligibility. The global winner can differ.
        let mut selected_family_candidates = Vec::new();
        let mut selected_slots = None;
        if let Some(joint) = pending.joint_selection() {
            if joint.candidate_slots() != tick.factorized_motor_candidates {
                return None;
            }
            let mut slots = Vec::new();
            for (slot, encoded) in joint.candidate_slots().iter().enumerate() {
                let Some(i) = encoded.checked_sub(1) else { continue };
                if i == index {
                    slots.push(slot);
                }
                if diag.candidates.get(usize::from(i))?.family == candidate.family
                    && !selected_family_candidates.contains(&i)
                {
                    selected_family_candidates.push(i);
                }
            }
            selected_slots = Some(slots);
        } else if pending.action_family() == candidate.family {
            selected_family_candidates.push(pending.candidate_index());
        }
        Some(GpuSelectorMemoryProbe {
            candidate_index: index,
            action_id: data.candidate.action_id,
            family: data.candidate.family,
            dispatch_generation: tick.dispatch_generation,
            active_weight_bank: state.active_weight_bank,
            active_weight_generation: self.weight_generation,
            active_eligibility_bank: state.active_eligibility_bank,
            active_eligibility_generation: pending.active_eligibility_generation(),
            staged_eligibility_generation: pending.staging_eligibility_generation(),
            gpu_weighted_family,
            after_matches_gpu,
            projected_memory: after_matches_gpu.then_some(projection),
            selected_for_eligibility: selected_family_candidates.contains(&index),
            selected_slots,
            selected_family_candidates,
            family_eligibility,
        })
    }
}

fn generation(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

#[derive(Default)]
pub(super) struct MemoryCapture {
    requests: Vec<Option<GpuSelectorMemoryRequest>>,
    bindings: Vec<Binding>,
    buffer: Option<wgpu::Buffer>,
    ticket: Option<GpuCompactMapTicket>,
}

impl MemoryCapture {
    pub(super) fn record(
        &mut self,
        backend: &GpuClosedLoopBackend,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &[GpuRuntimeTickInput<'_>],
        dispatches: &[PreparedClassDispatch],
    ) {
        if self.requests.len() != inputs.len() {
            return;
        }
        let mut copies = Vec::new();
        for dispatch in dispatches {
            let Some(batch) = dispatch.batch.as_ref() else { continue };
            let Some(pool) = backend.class_buckets.get(&dispatch.class_id) else { continue };
            let Some(bucket) = pool.chunks.get(dispatch.chunk_index) else { continue };
            let buffers = bucket.buffers.neural_buffers();
            for (row, &original) in dispatch.original_indices.iter().enumerate() {
                let Some(&Some(request)) = self.requests.get(original) else { continue };
                let input = inputs[original];
                if pool.bucket_index_for_handle(input.handle) != Some(dispatch.chunk_index) {
                    continue;
                }
                let Ok(resident) = pool.resident(input.handle) else { continue };
                let Some((binding, spans)) = Binding::prepare(original, request, input, resident, batch, row) else {
                    continue;
                };
                if spans.iter().any(|(b, r)| u64::from(r.end) * 4 > buffers[*b].size())
                    || spans.iter().map(|(_, r)| u64::from(r.end - r.start) * 4).sum::<u64>() != ROW_BYTES
                {
                    continue;
                }
                self.bindings.push(binding);
                copies.extend(spans.map(|(b, r)| (buffers[b], r)));
            }
        }
        let Some(size) = ROW_BYTES.checked_mul(self.bindings.len() as u64) else { return };
        if size == 0 || size > backend.device.limits().max_buffer_size {
            return;
        }
        let buffer = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("selector-memory-family-observation"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut offset = 0;
        for (source, range) in copies {
            let bytes = u64::from(range.end - range.start) * 4;
            encoder.copy_buffer_to_buffer(source, u64::from(range.start) * 4, &buffer, offset, bytes);
            offset += bytes;
        }
        self.buffer = Some(buffer);
    }

    pub(super) fn register(&mut self, command: &wgpu::CommandBuffer) {
        if let Some(buffer) = &self.buffer {
            self.ticket = Some(GpuCompactMapTicket::register(command, buffer, buffer.size()));
        }
    }

    fn finish(self, ticks: &[GpuClosedLoopTick]) -> Vec<Option<GpuSelectorMemoryProbe>> {
        let mut probes = vec![None; ticks.len()];
        let Some(buffer) = self.buffer else { return probes };
        if self.ticket.is_some_and(GpuCompactMapTicket::mapping_succeeded) {
            if let Ok(view) = buffer.slice(..).get_mapped_range() {
                let (rows, remainder) = view.as_chunks::<{ ROW_BYTES as usize }>();
                debug_assert!(remainder.is_empty() && rows.len() == self.bindings.len());
                for (binding, bytes) in self.bindings.iter().zip(rows) {
                    let Some(tick) = ticks.get(binding.original) else { continue };
                    probes[binding.original] = binding.decode(&bytemuck::pod_read_unaligned(bytes), tick);
                }
            }
            buffer.unmap();
        }
        probes
    }
}

impl GpuClosedLoopBackend {
    /// Read all pre/post logits, optionally observing memory on the same dispatch.
    /// No per-synapse contribution block is requested or appended to any frame.
    pub fn tick_memory_batch_with_selector_logits(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
        requests: Option<Vec<Option<GpuSelectorMemoryRequest>>>,
    ) -> Result<(Vec<GpuClosedLoopTick>, Vec<Option<GpuSelectorMemoryProbe>>), GpuRuntimeSelectorDiagnosticError> {
        let mut capture = SelectorDiagnosticErrorCapture {
            logits_only: true,
            memory: requests.map(|requests| MemoryCapture { requests, ..MemoryCapture::default() }),
            ..SelectorDiagnosticErrorCapture::default()
        };
        let ticks = self.tick_with_selector_capture(batch, &[], &mut capture)?;
        let probes = capture.memory.map_or_else(Vec::new, |m| m.finish(&ticks));
        Ok((ticks, probes))
    }

    /// One ordinary native selector dispatch. Missing or unsupported evidence
    /// yields None in the original batch position without changing any tick.
    pub fn tick_memory_batch_with_selector_memory_probe(
        &mut self,
        batch: &GpuClosedLoopMemoryBatchInput<'_>,
        requested_candidate_indices: &[u16],
        requests: Vec<Option<GpuSelectorMemoryRequest>>,
    ) -> Result<(Vec<GpuClosedLoopTick>, Vec<Option<GpuSelectorMemoryProbe>>), GpuRuntimeSelectorDiagnosticError> {
        let mut capture = SelectorDiagnosticErrorCapture {
            memory: Some(MemoryCapture { requests, ..MemoryCapture::default() }),
            ..SelectorDiagnosticErrorCapture::default()
        };
        let ticks = self.tick_with_selector_capture(batch, requested_candidate_indices, &mut capture)?;
        let probes = capture.memory.expect("requested a memory probe").finish(&ticks);
        Ok((ticks, probes))
    }
}

#[cfg(test)]
#[test]
fn selector_logits_only_cannot_pass_as_a_synapse_receipt() {
    for policy in [GpuSelectorPolicyIdentity::PRODUCTION_V1, GpuSelectorPolicyIdentity::PRODUCTION_ADAPTIVE_V1] {
        assert!(!policy.accepts_requests(&[]));
        assert!(policy.accepts_requests(&[0]));
    }
    assert!(GpuSelectorPolicyIdentity::LOGITS_ONLY.accepts_requests(&[]));
    assert!(!GpuSelectorPolicyIdentity::LOGITS_ONLY.accepts_requests(&[0]));
}
