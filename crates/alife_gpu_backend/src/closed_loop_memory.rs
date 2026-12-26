//! Candidate-local episodic-context ABI and production WGSL entry point.

use alife_core::{
    FinalizedMemoryRecall, MemoryChannelPlan, NeuralReceptorEffects, PerceptionBaseDigest, PerceptionContextDigest,
    PerceptionFrame, PerceptionFrameDigest, Tick, Validate,
};
use bytemuck::{Pod, Zeroable};

use crate::{GpuBrainSlot, GpuClosedLoopError};
use alife_core::N4096ResearchLayoutV1 as Large;

/// Only the duplicated upper memory sources in an opted-in growth layout
/// consume the new inputs. Keep canonical coordinates and packed row order
/// stable for transport of the old weights, eligibility and replay indices.
pub(crate) fn drive_memory_sources(
    class_id: u32,
    neurons: u32,
    stride: u32,
) -> Result<Option<std::ops::Range<u32>>, GpuClosedLoopError> {
    if stride != u32::from(Large::DRIVE_LANE_END) {
        return Ok(None);
    }
    if class_id != u32::from(alife_core::BrainCapacityClass::N4096_RESEARCH_ID.raw()) || neurons != Large::NEURON_COUNT
    {
        return Err(GpuClosedLoopError::LayoutMismatch);
    }
    let layout = Large::lobe_layout().map_err(|_| GpuClosedLoopError::LayoutMismatch)?;
    let lobe = layout.region(alife_core::LobeKind::MemoryInterface).ok_or(GpuClosedLoopError::LayoutMismatch)?;
    Ok(Some(lobe.start + lobe.len / 2..lobe.end()))
}

pub(crate) fn drive_memory_lane(upper: &std::ops::Range<u32>, source: u32) -> Option<u32> {
    if !upper.contains(&source) {
        return None;
    }
    // Growth duplicates the twelve interleaved N2048 memory channels. The
    // final two retain their existing inputs, even in the upper half.
    let channel =
        (source - upper.start) % (MemoryChannelPlan::TARGET_LATENT_WIDTH + MemoryChannelPlan::FAMILY_VALUE_WIDTH);
    (channel < Large::DRIVE_COUNT as u32).then_some(u32::from(Large::DRIVE_LANE_START) + channel)
}

pub(crate) fn validate_drive_memory_frame(
    frame: &PerceptionFrame,
    slot: &GpuBrainSlot,
) -> Result<(), GpuClosedLoopError> {
    let enabled = slot.decoder_input_stride() == u32::from(Large::DRIVE_LANE_END);
    let deltas = frame.context().research_drive_deltas();
    if deltas.is_some() != enabled
        || deltas.is_some_and(|rows| {
            rows.len() != frame.candidates().len()
                || slot.record().class_id != u32::from(alife_core::BrainCapacityClass::N4096_RESEARCH_ID.raw())
                || slot.record().neuron_count != Large::NEURON_COUNT
        })
    {
        return Err(GpuClosedLoopError::MalformedUpload);
    }
    Ok(())
}

pub const GPU_MEMORY_CONTEXT_HEADER_WORDS: usize = 16;
pub const GPU_CANDIDATE_MEMORY_RECORD_WORDS: usize = 16;
pub const GPU_COGNITIVE_PROJECTION_RECORD_WORDS: usize = 24;
pub const GPU_MEMORY_CHANNEL_PLAN_WORDS: usize = 8;
pub const GPU_NEURAL_RECEPTOR_EFFECTS_WORDS: usize = 16;

pub const CLOSED_LOOP_MEMORY_CONTEXT_WGSL: &str = concat!(
    include_str!("../shaders/closed_loop_abi.wgsl"),
    include_str!("../shaders/closed_loop_activity_validation.wgsl"),
    include_str!("../shaders/closed_loop_memory_context.wgsl")
);

/// Host-only identity binding for one exact dynamic perception header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPerceptionFrameBinding {
    pub perception_header_index: u32,
    pub slot: u32,
    pub slot_generation: u32,
    pub tick: Tick,
    pub candidate_count: u16,
    pub base_frame_digest: PerceptionBaseDigest,
    pub context_digest: PerceptionContextDigest,
    pub final_frame_digest: PerceptionFrameDigest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuMemoryOffsetDomain {
    Local,
}

/// Host receipt proving that one finalized memory context was bound to the
/// exact perception row consumed by the GPU dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemoryContextDispatchReceipt {
    pub slot: u32,
    pub slot_generation: u32,
    pub perception_header_index: u32,
    pub base_frame_digest: PerceptionBaseDigest,
    pub context_digest: PerceptionContextDigest,
    pub final_frame_digest: PerceptionFrameDigest,
    pub candidate_count: u16,
}

/// Finalized candidate memory rows plus the exact frame identities they encode.
#[derive(Debug, Clone)]
pub struct GpuMemoryContextUpload {
    pub(crate) header: GpuMemoryContextHeader,
    pub(crate) records: Vec<GpuCandidateMemoryRecord>,
    pub(crate) cognitive_records: Vec<GpuCognitiveProjectionRecord>,
    pub(crate) blockage_support: Vec<f32>,
    pub(crate) candidate_feature_digests: std::sync::Arc<[alife_core::CandidateFeatureDigest]>,
    pub(crate) candidate_exploration_identities: std::sync::Arc<[[u32; crate::GAME_EXPLORATION_IDENTITY_WORDS]]>,
    pub(crate) base_frame_digest: PerceptionBaseDigest,
    pub(crate) context_digest: PerceptionContextDigest,
    pub(crate) final_frame_digest: PerceptionFrameDigest,
    pub(crate) perception_binding: GpuPerceptionFrameBinding,
    pub(crate) neural_receptor_effects: Option<NeuralReceptorEffects>,
    forecast_enabled: bool,
    runtime_validated: bool,
    offset_domain: GpuMemoryOffsetDomain,
}

impl PartialEq for GpuMemoryContextUpload {
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header
            && self.records == other.records
            && self.cognitive_records == other.cognitive_records
            && self.blockage_support == other.blockage_support
            && self.base_frame_digest == other.base_frame_digest
            && self.context_digest == other.context_digest
            && self.final_frame_digest == other.final_frame_digest
            && self.perception_binding == other.perception_binding
            && self.neural_receptor_effects == other.neural_receptor_effects
            && self.forecast_enabled == other.forecast_enabled
            && self.offset_domain == other.offset_domain
    }
}

impl GpuMemoryContextUpload {
    pub fn header(&self) -> &GpuMemoryContextHeader {
        &self.header
    }

    pub fn records(&self) -> &[GpuCandidateMemoryRecord] {
        &self.records
    }

    pub fn cognitive_records(&self) -> &[GpuCognitiveProjectionRecord] {
        &self.cognitive_records
    }

    pub const fn base_frame_digest(&self) -> PerceptionBaseDigest {
        self.base_frame_digest
    }

    pub const fn context_digest(&self) -> PerceptionContextDigest {
        self.context_digest
    }

    pub const fn final_frame_digest(&self) -> PerceptionFrameDigest {
        self.final_frame_digest
    }

    pub const fn perception_binding(&self) -> GpuPerceptionFrameBinding {
        self.perception_binding
    }

    pub const fn neural_receptor_effects(&self) -> Option<NeuralReceptorEffects> {
        self.neural_receptor_effects
    }

    pub(crate) fn validate_borrowed_for_batch(
        &self,
        frame: &PerceptionFrame,
        slot: &GpuBrainSlot,
    ) -> Result<(), GpuClosedLoopError> {
        self.validate_for_frame_and_slot(frame, slot)
    }

    pub(crate) fn rebased_header_and_receipt(
        &self,
        perception_binding: GpuPerceptionFrameBinding,
        memory_context_offset: u32,
        candidate_offset: u32,
        decoder_learning_input_offset: u32,
        neural_receptor_effects_offset: u32,
    ) -> Result<(GpuMemoryContextHeader, GpuMemoryContextDispatchReceipt), GpuClosedLoopError> {
        if perception_binding.slot != self.perception_binding.slot
            || perception_binding.slot_generation != self.perception_binding.slot_generation
            || perception_binding.tick != self.perception_binding.tick
            || perception_binding.candidate_count != self.perception_binding.candidate_count
            || perception_binding.base_frame_digest != self.base_frame_digest
            || perception_binding.context_digest != self.context_digest
            || perception_binding.final_frame_digest != self.final_frame_digest
            || memory_context_offset == 0
            || candidate_offset == 0
            || decoder_learning_input_offset == 0
            || neural_receptor_effects_offset == 0
            || self.neural_receptor_effects.is_none()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let mut header = self.header;
        header.memory_context_offset = memory_context_offset;
        header.candidate_offset = candidate_offset;
        header.decoder_learning_input_offset = decoder_learning_input_offset;
        header.neural_receptor_effects_offset = neural_receptor_effects_offset;
        header.perception_header_index = perception_binding.perception_header_index;
        let receipt = GpuMemoryContextDispatchReceipt {
            slot: header.slot,
            slot_generation: header.slot_generation,
            perception_header_index: header.perception_header_index,
            base_frame_digest: self.base_frame_digest,
            context_digest: self.context_digest,
            final_frame_digest: self.final_frame_digest,
            candidate_count: u16::try_from(header.candidate_count).map_err(|_| GpuClosedLoopError::CapacityExceeded)?,
        };
        Ok((header, receipt))
    }

    pub fn bind_neural_receptor_effects(mut self, effects: NeuralReceptorEffects) -> Result<Self, GpuClosedLoopError> {
        effects.validate_contract().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        if effects.source_tick != self.perception_binding.tick {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        self.neural_receptor_effects = Some(effects);
        Ok(self)
    }

    pub fn try_from_finalized(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
    ) -> Result<Self, GpuClosedLoopError> {
        Self::try_from_finalized_with_forecasts(frame, recall, perception_binding, slot, true)
    }

    /// Suppress the forecast lanes alone for a matched native comparison.
    /// Recall, candidate bindings, gaps, concepts and predictor learning remain intact.
    pub fn try_from_finalized_with_forecasts(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
        forecast_enabled: bool,
    ) -> Result<Self, GpuClosedLoopError> {
        recall.validate_for_frame(frame).map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        Self::build_local(frame, recall, perception_binding, slot, forecast_enabled)
    }

    /// Builds a memory context upload from a frame and recall that were freshly
    /// finalized together in the same preparation pass, skipping redundant
    /// per-candidate re-validation while still checking binding consistency.
    pub fn try_from_finalized_runtime(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
        forecast_enabled: bool,
    ) -> Result<Self, GpuClosedLoopError> {
        if recall.final_frame_digest() != frame.frame_digest()
            || recall.base_frame_digest() != frame.base_digest()
            || recall.candidate_keys().len() != frame.candidates().len()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let mut upload = Self::build_local(frame, recall, perception_binding, slot, forecast_enabled)?;
        upload.runtime_validated = true;
        Ok(upload)
    }

    pub fn validate_against(
        &self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        slot: &GpuBrainSlot,
    ) -> Result<(), GpuClosedLoopError> {
        recall.validate_for_frame(frame).map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        let mut expected = Self::build_local(frame, recall, self.perception_binding, slot, self.forecast_enabled)?;
        expected.neural_receptor_effects = self.neural_receptor_effects;
        if self == &expected {
            Ok(())
        } else {
            Err(GpuClosedLoopError::MalformedUpload)
        }
    }

    pub(crate) fn validate_for_frame_and_slot(
        &self,
        frame: &PerceptionFrame,
        slot: &GpuBrainSlot,
    ) -> Result<(), GpuClosedLoopError> {
        validate_drive_memory_frame(frame, slot)?;
        if self.offset_domain != GpuMemoryOffsetDomain::Local {
            return Err(GpuClosedLoopError::InvalidOffsetDomain);
        }
        let record = slot.record();
        let profile = frame.profile_provenance().identity();
        let candidate_count =
            u16::try_from(frame.candidates().len()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        if self.header.schema_version == 0
            || self.header.class_id != record.class_id
            || self.header.slot != record.slot
            || self.header.slot_generation != record.slot_generation
            || self.header.tick() != frame.tick().raw()
            || self.header.candidate_count != u32::from(candidate_count)
            || self.header.memory_context_offset != 0
            || self.header.candidate_offset != 16
            || self.header.profile_id != u32::from(profile.profile_id.raw())
            || self.header.profile_schema_version != u32::from(profile.profile_schema_version)
            || self.header.sensory_abi_version != u32::from(profile.sensory_abi_version)
            || self.header.brain_slot_index != slot.brain_slot_index()
            || self.header.decoder_learning_input_offset != 77
            || self.header.perception_header_index != self.perception_binding.perception_header_index
            || self.header.neural_receptor_effects_offset != 0
            || self.perception_binding.slot != record.slot
            || self.perception_binding.slot_generation != record.slot_generation
            || self.perception_binding.tick != frame.tick()
            || self.perception_binding.candidate_count != candidate_count
            || self.base_frame_digest != frame.base_digest()
            || self.context_digest != frame.context().canonical_digest()
            || self.final_frame_digest != frame.frame_digest()
            || self.perception_binding.base_frame_digest != self.base_frame_digest
            || self.perception_binding.context_digest != self.context_digest
            || self.perception_binding.final_frame_digest != self.final_frame_digest
            || self.records.len() != frame.candidates().len()
            || self.cognitive_records.len() != frame.candidates().len()
            || self.blockage_support.len() != frame.candidates().len()
            || self.neural_receptor_effects.is_none()
            || self
                .neural_receptor_effects
                .is_some_and(|effects| effects.source_tick != frame.tick() || effects.validate_contract().is_err())
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        if !self.runtime_validated || cfg!(debug_assertions) {
            for (index, row) in self.records.iter().enumerate() {
                if row.candidate_index != u32::try_from(index).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                    || row
                        .target_latent
                        .iter()
                        .chain(row.family_value.iter())
                        .chain([&row.target_confidence, &row.family_confidence])
                        .any(|value| !value.is_finite())
                {
                    return Err(GpuClosedLoopError::NonFinitePayload);
                }
            }
            for (index, row) in self.cognitive_records.iter().enumerate() {
                if row.candidate_index != u32::try_from(index).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?
                    || row.values.iter().any(|value| !value.is_finite())
                {
                    return Err(GpuClosedLoopError::NonFinitePayload);
                }
            }
            if self.blockage_support.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return Err(GpuClosedLoopError::NonFinitePayload);
            }
            // Finish every record check before comparing context, preserving the
            // error priority for malformed caller-owned uploads. Runtime uploads
            // already validated this exact binding on construction against the same
            // immutable frame digests checked above.
            if !memory_records_match_context(&self.records, frame.context()) {
                return Err(GpuClosedLoopError::MalformedUpload);
            }
        }
        Ok(())
    }

    fn build_local(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
        forecast_enabled: bool,
    ) -> Result<Self, GpuClosedLoopError> {
        validate_drive_memory_frame(frame, slot)?;
        let record = slot.record();
        let profile = frame.profile_provenance().identity();
        let candidate_count =
            u16::try_from(frame.candidates().len()).map_err(|_| GpuClosedLoopError::CapacityExceeded)?;
        if perception_binding.slot != record.slot
            || perception_binding.slot_generation != record.slot_generation
            || perception_binding.tick != frame.tick()
            || perception_binding.candidate_count != candidate_count
            || perception_binding.base_frame_digest != frame.base_digest()
            || perception_binding.context_digest != frame.context().canonical_digest()
            || perception_binding.final_frame_digest != frame.frame_digest()
        {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let records = recall
            .context()
            .candidates
            .iter()
            .enumerate()
            .map(|(index, context)| {
                if usize::from(context.candidate_index) != index {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                Ok(GpuCandidateMemoryRecord {
                    candidate_index: u32::try_from(index).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?,
                    target_confidence: context.target_confidence.raw(),
                    family_confidence: context.family_confidence.raw(),
                    source_counts_packed: u32::from(context.target_source_count)
                        | (u32::from(context.family_source_count) << 16),
                    target_latent: context.target_latent,
                    family_value: context.family_value,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cognitive_records = recall
            .cognitive_context()
            .and_then(|context| context.cognitive_projection.as_ref())
            .filter(|_| slot.cognitive_channels())
            .map(|projection| {
                if projection.base_frame_digest != frame.base_digest()
                    || projection.candidates.len() != frame.candidates().len()
                {
                    return Err(GpuClosedLoopError::MalformedUpload);
                }
                projection
                    .candidates
                    .iter()
                    .enumerate()
                    .map(|(index, candidate)| {
                        let expected_index =
                            u32::try_from(index).map_err(|_| GpuClosedLoopError::ArithmeticOverflow)?;
                        if u32::from(candidate.candidate_index) != expected_index {
                            return Err(GpuClosedLoopError::MalformedUpload);
                        }
                        let values = candidate
                            .decoder_values(forecast_enabled)
                            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
                        let forecast_available = forecast_enabled && candidate.forecast_available;
                        if values.iter().any(|value| !value.is_finite()) {
                            return Err(GpuClosedLoopError::NonFinitePayload);
                        }
                        Ok(GpuCognitiveProjectionRecord {
                            schema_version: 1,
                            candidate_index: expected_index,
                            forecast_available: forecast_available as u32,
                            reserved: 0,
                            values,
                            reserved_tail: [0; 2],
                        })
                    })
                    .collect::<Result<Vec<_>, GpuClosedLoopError>>()
            })
            .transpose()?
            .unwrap_or_else(|| {
                (0..frame.candidates().len())
                    .map(|index| GpuCognitiveProjectionRecord {
                        schema_version: 0,
                        candidate_index: index as u32,
                        forecast_available: 0,
                        reserved: 0,
                        values: [0.0; 18],
                        reserved_tail: [0; 2],
                    })
                    .collect()
            });
        if !memory_records_match_context(&records, frame.context()) {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        let candidate_feature_digests = match recall
            .cognitive_context()
            .and_then(|context| context.cognitive_projection.as_ref())
            .filter(|projection| projection.candidates.len() == frame.candidates().len())
        {
            Some(projection) => {
                projection.candidates.iter().map(|candidate| candidate.candidate_feature_digest).collect()
            }
            None => frame
                .candidates()
                .iter()
                .map(|candidate| candidate.feature_digest().map_err(|_| GpuClosedLoopError::MalformedUpload))
                .collect::<Result<Vec<_>, _>>()?,
        };
        let candidate_exploration_identities = frame
            .candidates()
            .iter()
            .map(crate::game_candidate_exploration_identity)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        let tick = frame.tick().raw();
        Ok(Self {
            header: GpuMemoryContextHeader {
                schema_version: u32::from(recall.context().schema_version),
                class_id: record.class_id,
                slot: record.slot,
                slot_generation: record.slot_generation,
                tick_lo: tick as u32,
                tick_hi: (tick >> 32) as u32,
                candidate_count: u32::from(candidate_count),
                memory_context_offset: 0,
                candidate_offset: 16,
                profile_id: u32::from(profile.profile_id.raw()),
                profile_schema_version: u32::from(profile.profile_schema_version),
                sensory_abi_version: u32::from(profile.sensory_abi_version),
                brain_slot_index: slot.brain_slot_index(),
                decoder_learning_input_offset: 77,
                perception_header_index: perception_binding.perception_header_index,
                neural_receptor_effects_offset: 0,
            },
            records,
            cognitive_records,
            blockage_support: recall
                .blockage_support()
                .map_or_else(|| vec![0.0; usize::from(candidate_count)], <[f32]>::to_vec),
            candidate_feature_digests: candidate_feature_digests.into(),
            candidate_exploration_identities: candidate_exploration_identities.into(),
            base_frame_digest: frame.base_digest(),
            context_digest: frame.context().canonical_digest(),
            final_frame_digest: frame.frame_digest(),
            perception_binding,
            neural_receptor_effects: None,
            forecast_enabled,
            runtime_validated: false,
            offset_domain: GpuMemoryOffsetDomain::Local,
        })
    }
}

// Compare the exact encoded lane sequence without temporary heap storage.
// Iterator equality checks length and f32 equality; signed zeros compare equal.
fn memory_records_match_context(
    records: &[GpuCandidateMemoryRecord],
    block: &alife_core::PerceptionContextBlock,
) -> bool {
    let tail = block.research_drive_deltas().map_or(0, |rows| rows.len() * Large::DRIVE_COUNT);
    let context = &block.values()[..block.values().len() - tail];
    records
        .iter()
        .flat_map(|row| {
            row.target_latent.iter().chain(row.family_value.iter()).copied().chain([
                row.target_confidence,
                row.family_confidence,
                (row.source_counts_packed & 0xffff) as f32,
                (row.source_counts_packed >> 16) as f32,
            ])
        })
        .eq(context.iter().copied())
}

/// One finalized candidate-local retrieval row. It contains no raw entity ID.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuCandidateMemoryRecord {
    pub candidate_index: u32,
    pub target_confidence: f32,
    pub family_confidence: f32,
    pub source_counts_packed: u32,
    pub target_latent: [f32; 8],
    pub family_value: [f32; 4],
}

/// Candidate-local cognitive projection lanes consumed by the production GPU
/// context pass. Schema zero is an explicit absent projection.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuCognitiveProjectionRecord {
    pub schema_version: u32,
    pub candidate_index: u32,
    pub forecast_available: u32,
    pub reserved: u32,
    pub values: [f32; 18],
    pub reserved_tail: [u32; 2],
}

impl GpuCognitiveProjectionRecord {
    pub fn words(&self) -> &[u32; GPU_COGNITIVE_PROJECTION_RECORD_WORDS] {
        bytemuck::cast_ref(self)
    }

    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != GPU_COGNITIVE_PROJECTION_RECORD_WORDS {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

impl GpuCandidateMemoryRecord {
    pub fn words(&self) -> &[u32; GPU_CANDIDATE_MEMORY_RECORD_WORDS] {
        bytemuck::cast_ref(self)
    }

    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != GPU_CANDIDATE_MEMORY_RECORD_WORDS {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

/// Dynamic dispatch identity for one frame's finalized memory context.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMemoryContextHeader {
    pub schema_version: u32,
    pub class_id: u32,
    pub slot: u32,
    pub slot_generation: u32,
    pub tick_lo: u32,
    pub tick_hi: u32,
    pub candidate_count: u32,
    pub memory_context_offset: u32,
    pub candidate_offset: u32,
    pub profile_id: u32,
    pub profile_schema_version: u32,
    pub sensory_abi_version: u32,
    pub brain_slot_index: u32,
    pub decoder_learning_input_offset: u32,
    pub perception_header_index: u32,
    pub neural_receptor_effects_offset: u32,
}

impl GpuMemoryContextHeader {
    pub fn words(&self) -> &[u32; GPU_MEMORY_CONTEXT_HEADER_WORDS] {
        bytemuck::cast_ref(self)
    }

    pub fn tick(&self) -> u64 {
        u64::from(self.tick_lo) | (u64::from(self.tick_hi) << 32)
    }

    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != GPU_MEMORY_CONTEXT_HEADER_WORDS {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuNeuralReceptorEffectsRecord {
    pub schema_version: u32,
    pub source_chemistry_version: u32,
    pub tick_lo: u32,
    pub tick_hi: u32,
    pub interoceptive_gain: f32,
    pub regional_excitability: f32,
    pub projection_gain: f32,
    pub local_threshold_shift: f32,
    pub attention_gain: f32,
    pub plasticity_appetitive: f32,
    pub plasticity_aversive: f32,
    pub structural_growth_gate: f32,
    pub sleep_gate: f32,
    pub consolidation_gate: f32,
    pub reserved: [u32; 2],
}

impl GpuNeuralReceptorEffectsRecord {
    pub fn try_from_effects(effects: NeuralReceptorEffects) -> Result<Self, GpuClosedLoopError> {
        effects.validate_contract().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        let tick = effects.source_tick.raw();
        Ok(Self {
            schema_version: 1,
            source_chemistry_version: u32::from(effects.source_chemistry_version),
            tick_lo: tick as u32,
            tick_hi: (tick >> 32) as u32,
            interoceptive_gain: effects.interoceptive_gain,
            regional_excitability: effects.regional_excitability,
            projection_gain: effects.projection_gain,
            local_threshold_shift: effects.local_threshold_shift,
            attention_gain: effects.attention_gain,
            plasticity_appetitive: effects.plasticity_appetitive,
            plasticity_aversive: effects.plasticity_aversive,
            structural_growth_gate: effects.structural_growth_gate,
            sleep_gate: effects.sleep_gate,
            consolidation_gate: effects.consolidation_gate,
            reserved: [0; 2],
        })
    }

    pub fn words(&self) -> &[u32; GPU_NEURAL_RECEPTOR_EFFECTS_WORDS] {
        bytemuck::cast_ref(self)
    }

    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != GPU_NEURAL_RECEPTOR_EFFECTS_WORDS {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

/// Immutable per-phenotype memory-channel plan uploaded once with the phenotype.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuMemoryChannelPlan {
    pub schema_version: u32,
    pub target_latent_lane_start: u32,
    pub family_value_lane_start: u32,
    pub decoder_input_stride: u32,
    pub max_candidate_gain: f32,
    pub memory_decoder_synapse_count: u32,
    pub reserved: [u32; 2],
}

impl GpuMemoryChannelPlan {
    /// Plan version is independent of the unchanged dynamic context ABI.
    pub(crate) fn has_valid_gain_contract(&self) -> bool {
        self.max_candidate_gain.is_finite()
            && self.max_candidate_gain >= 0.0
            && match self.schema_version {
                1 => self.max_candidate_gain.to_bits() == 0.5_f32.to_bits(),
                2 => true,
                _ => false,
            }
    }

    pub fn words(&self) -> &[u32; GPU_MEMORY_CHANNEL_PLAN_WORDS] {
        bytemuck::cast_ref(self)
    }

    pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> {
        if words.len() != GPU_MEMORY_CHANNEL_PLAN_WORDS {
            return Err(GpuClosedLoopError::MalformedUpload);
        }
        Ok(bytemuck::pod_read_unaligned(bytemuck::cast_slice(words)))
    }
}

impl TryFrom<&MemoryChannelPlan> for GpuMemoryChannelPlan {
    type Error = GpuClosedLoopError;

    fn try_from(plan: &MemoryChannelPlan) -> Result<Self, Self::Error> {
        plan.validate_contract().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        if !plan.max_candidate_gain().is_finite() {
            return Err(GpuClosedLoopError::NonFinitePayload);
        }
        Ok(Self {
            schema_version: u32::from(plan.schema_version()),
            target_latent_lane_start: plan.target_latent_lane_start(),
            family_value_lane_start: plan.family_value_lane_start(),
            decoder_input_stride: plan.decoder_input_stride(),
            max_candidate_gain: plan.max_candidate_gain(),
            memory_decoder_synapse_count: plan.memory_decoder_synapse_count(),
            reserved: [0; 2],
        })
    }
}

#[cfg(test)]
mod memory_gain_contract_tests {
    use super::*;

    fn plan(schema: u32, gain: f32) -> GpuMemoryChannelPlan {
        GpuMemoryChannelPlan {
            schema_version: schema,
            target_latent_lane_start: 24,
            family_value_lane_start: 32,
            decoder_input_stride: 36,
            max_candidate_gain: gain,
            memory_decoder_synapse_count: 96,
            reserved: [0; 2],
        }
    }

    #[test]
    fn memory_gain_plan_preserves_legacy_words_and_versioned_bounds() {
        let legacy = plan(1, 0.5);
        assert_eq!(legacy.words(), &[1, 24, 32, 36, 0.5_f32.to_bits(), 96, 0, 0]);
        assert!(legacy.has_valid_gain_contract());
        for gain in [0.0, 0.5, 2.0, f32::MAX] {
            let p = plan(2, gain);
            let roundtrip = GpuMemoryChannelPlan::from_words(p.words()).unwrap();
            assert_eq!(roundtrip.words(), p.words());
            assert!(roundtrip.has_valid_gain_contract());
        }
        for gain in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!plan(2, gain).has_valid_gain_contract());
        }
        assert!(!plan(1, 2.0).has_valid_gain_contract());
        assert!(!plan(1, 0.0).has_valid_gain_contract());
        assert!(!plan(3, 0.5).has_valid_gain_contract());
    }
}
