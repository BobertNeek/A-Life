//! Candidate-local episodic-context ABI and production WGSL entry point.

use alife_core::{
    FinalizedMemoryRecall, MemoryChannelPlan, NeuralReceptorEffects, PerceptionBaseDigest, PerceptionContextDigest,
    PerceptionFrame, PerceptionFrameDigest, Tick, Validate,
};
use bytemuck::{Pod, Zeroable};

use crate::{join_u64, read_pod_words, split_u64, to_u32, GpuBrainSlot, GpuClosedLoopError, GpuResult};

const BAD: GpuClosedLoopError = GpuClosedLoopError::MalformedUpload;
const CAP: GpuClosedLoopError = GpuClosedLoopError::CapacityExceeded;
const NONFIN: GpuClosedLoopError = GpuClosedLoopError::NonFinitePayload;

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

type FrameBindingKey = (u32, u32, Tick, u16, PerceptionBaseDigest, PerceptionContextDigest, PerceptionFrameDigest);

impl GpuPerceptionFrameBinding {
    fn key(self) -> FrameBindingKey {
        (
            self.slot,
            self.slot_generation,
            self.tick,
            self.candidate_count,
            self.base_frame_digest,
            self.context_digest,
            self.final_frame_digest,
        )
    }

    fn expected_key(frame: &PerceptionFrame, slot: &GpuBrainSlot) -> GpuResult<FrameBindingKey> {
        let rec = slot.record();
        Ok((
            rec.slot,
            rec.slot_generation,
            frame.tick(),
            u16::try_from(frame.candidates().len()).map_err(|_| CAP)?,
            frame.base_digest(),
            frame.context().canonical_digest(),
            frame.frame_digest(),
        ))
    }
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
    }
}

impl GpuMemoryContextUpload {
    pub fn header(&self) -> &GpuMemoryContextHeader {
        &self.header
    }
    alife_core::slice_getters! {
        records: &[GpuCandidateMemoryRecord],
        cognitive_records: &[GpuCognitiveProjectionRecord],
    }
    alife_core::copy_getters! {
        base_frame_digest: PerceptionBaseDigest,
        context_digest: PerceptionContextDigest,
        final_frame_digest: PerceptionFrameDigest,
        neural_receptor_effects: Option<NeuralReceptorEffects>,
    }

    pub(crate) fn validate_borrowed_for_batch(&self, frame: &PerceptionFrame, slot: &GpuBrainSlot) -> GpuResult<()> {
        self.validate_for_frame_and_slot(frame, slot)
    }

    pub(crate) fn rebased_header_and_receipt(
        &self,
        binding: GpuPerceptionFrameBinding,
        memory_context_offset: u32,
        candidate_offset: u32,
        decoder_learning_input_offset: u32,
        neural_receptor_effects_offset: u32,
    ) -> GpuResult<(GpuMemoryContextHeader, GpuMemoryContextDispatchReceipt)> {
        let pb = self.perception_binding;
        bail_if!(
            binding.key()
                != (
                    pb.slot,
                    pb.slot_generation,
                    pb.tick,
                    pb.candidate_count,
                    self.base_frame_digest,
                    self.context_digest,
                    self.final_frame_digest,
                )
                || memory_context_offset == 0
                || candidate_offset == 0
                || decoder_learning_input_offset == 0
                || neural_receptor_effects_offset == 0
                || self.neural_receptor_effects.is_none(),
            BAD
        );
        let header = GpuMemoryContextHeader {
            memory_context_offset,
            candidate_offset,
            decoder_learning_input_offset,
            neural_receptor_effects_offset,
            perception_header_index: binding.perception_header_index,
            ..self.header
        };
        let receipt = GpuMemoryContextDispatchReceipt {
            slot: header.slot,
            slot_generation: header.slot_generation,
            perception_header_index: header.perception_header_index,
            base_frame_digest: self.base_frame_digest,
            context_digest: self.context_digest,
            final_frame_digest: self.final_frame_digest,
            candidate_count: u16::try_from(header.candidate_count).map_err(|_| CAP)?,
        };
        Ok((header, receipt))
    }

    pub fn bind_neural_receptor_effects(mut self, effects: NeuralReceptorEffects) -> GpuResult<Self> {
        effects.validate_contract().map_err(|_| BAD)?;
        bail_if!(effects.source_tick != self.perception_binding.tick, BAD);
        self.neural_receptor_effects = Some(effects);
        Ok(self)
    }

    pub fn try_from_finalized(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
    ) -> GpuResult<Self> {
        recall.validate_for_frame(frame).map_err(|_| BAD)?;
        Self::build_local(frame, recall, perception_binding, slot, true)
    }

    pub fn try_from_finalized_runtime(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        perception_binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
        forecast_enabled: bool,
    ) -> GpuResult<Self> {
        bail_if!(
            recall.final_frame_digest() != frame.frame_digest()
                || recall.base_frame_digest() != frame.base_digest()
                || recall.candidate_keys().len() != frame.candidates().len(),
            BAD
        );
        let mut upload = Self::build_local(frame, recall, perception_binding, slot, forecast_enabled)?;
        upload.runtime_validated = true;
        Ok(upload)
    }

    pub fn validate_against(
        &self,
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        slot: &GpuBrainSlot,
    ) -> GpuResult<()> {
        recall.validate_for_frame(frame).map_err(|_| BAD)?;
        let mut expected = Self::build_local(frame, recall, self.perception_binding, slot, self.forecast_enabled)?;
        expected.neural_receptor_effects = self.neural_receptor_effects;
        alife_core::reject_if(self != &expected, BAD)
    }

    pub(crate) fn validate_for_frame_and_slot(&self, frame: &PerceptionFrame, slot: &GpuBrainSlot) -> GpuResult<()> {
        let frame_key = GpuPerceptionFrameBinding::expected_key(frame, slot)?;
        let (h, b) = (&self.header, self.perception_binding);
        bail_if!(
            h.schema_version == 0
                || *h != GpuMemoryContextHeader::local(frame, slot, b, h.schema_version)
                || b.key() != frame_key
                || (self.base_frame_digest, self.context_digest, self.final_frame_digest)
                    != (frame_key.4, frame_key.5, frame_key.6)
                || self.records.len() != frame.candidates().len()
                || self.cognitive_records.len() != frame.candidates().len()
                || self.blockage_support.len() != frame.candidates().len()
                || self
                    .neural_receptor_effects
                    .is_none_or(|e| e.source_tick != frame.tick() || e.validate_contract().is_err()),
            BAD
        );
        if !self.runtime_validated || cfg!(debug_assertions) {
            for (i, row) in self.records.iter().enumerate() {
                bail_if!(
                    row.candidate_index != to_u32(i)?
                        || row
                            .target_latent
                            .iter()
                            .chain(&row.family_value)
                            .chain([&row.target_confidence, &row.family_confidence])
                            .any(|v| !v.is_finite()),
                    NONFIN
                );
            }
            for (i, row) in self.cognitive_records.iter().enumerate() {
                bail_if!(row.candidate_index != to_u32(i)? || row.values.iter().any(|v| !v.is_finite()), NONFIN);
            }
            bail_if!(self.blockage_support.iter().any(|p| !(0.0..=1.0).contains(p)), NONFIN);
            bail_if!(!memory_records_match_context(&self.records, frame.context()), BAD);
        }
        Ok(())
    }

    fn build_local(
        frame: &PerceptionFrame,
        recall: &FinalizedMemoryRecall,
        binding: GpuPerceptionFrameBinding,
        slot: &GpuBrainSlot,
        forecast_enabled: bool,
    ) -> GpuResult<Self> {
        let expected_key = GpuPerceptionFrameBinding::expected_key(frame, slot)?;
        let cand_count = expected_key.3;
        bail_if!(binding.key() != expected_key, BAD);
        let records = recall
            .context()
            .candidates
            .iter()
            .enumerate()
            .map(|(i, ctx)| {
                bail_if!(usize::from(ctx.candidate_index) != i, BAD);
                Ok(GpuCandidateMemoryRecord {
                    candidate_index: to_u32(i)?,
                    target_confidence: ctx.target_confidence.raw(),
                    family_confidence: ctx.family_confidence.raw(),
                    source_counts_packed: u32::from(ctx.target_source_count)
                        | (u32::from(ctx.family_source_count) << 16),
                    target_latent: ctx.target_latent,
                    family_value: ctx.family_value,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cognitive_records = recall
            .cognitive_context()
            .and_then(|c| c.cognitive_projection.as_ref())
            .filter(|_| slot.cognitive_channels())
            .map(|proj| {
                bail_if!(
                    proj.base_frame_digest != frame.base_digest() || proj.candidates.len() != frame.candidates().len(),
                    BAD
                );
                proj.candidates
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let expected_index = to_u32(i)?;
                        bail_if!(u32::from(c.candidate_index) != expected_index, BAD);
                        let values = c.decoder_values(forecast_enabled).map_err(|_| BAD)?;
                        bail_if!(values.iter().any(|v| !v.is_finite()), NONFIN);
                        Ok(GpuCognitiveProjectionRecord {
                            schema_version: 1,
                            candidate_index: expected_index,
                            forecast_available: u32::from(forecast_enabled && c.forecast_available),
                            reserved: 0,
                            values,
                            reserved_tail: [0; 2],
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_else(|| {
                (0..frame.candidates().len())
                    .map(|i| GpuCognitiveProjectionRecord {
                        schema_version: 0,
                        candidate_index: i as u32,
                        forecast_available: 0,
                        reserved: 0,
                        values: [0.0; 18],
                        reserved_tail: [0; 2],
                    })
                    .collect()
            });
        bail_if!(!memory_records_match_context(&records, frame.context()), BAD);
        let candidate_feature_digests: Vec<_> = match recall
            .cognitive_context()
            .and_then(|c| c.cognitive_projection.as_ref())
            .filter(|p| p.candidates.len() == frame.candidates().len())
        {
            Some(p) => p.candidates.iter().map(|c| c.candidate_feature_digest).collect(),
            None => frame.candidates().iter().map(|c| c.feature_digest().map_err(|_| BAD)).collect::<Result<_, _>>()?,
        };
        let candidate_exploration_identities: Vec<_> = frame
            .candidates()
            .iter()
            .map(crate::game_candidate_exploration_identity)
            .collect::<Result<_, _>>()
            .map_err(|_| BAD)?;
        Ok(Self {
            header: GpuMemoryContextHeader::local(frame, slot, binding, u32::from(recall.context().schema_version)),
            records,
            cognitive_records,
            blockage_support: recall
                .blockage_support()
                .map_or_else(|| vec![0.0; usize::from(cand_count)], <[f32]>::to_vec),
            candidate_feature_digests: candidate_feature_digests.into(),
            candidate_exploration_identities: candidate_exploration_identities.into(),
            base_frame_digest: frame.base_digest(),
            context_digest: frame.context().canonical_digest(),
            final_frame_digest: frame.frame_digest(),
            perception_binding: binding,
            neural_receptor_effects: None,
            forecast_enabled,
            runtime_validated: false,
        })
    }
}

fn memory_records_match_context(
    records: &[GpuCandidateMemoryRecord],
    block: &alife_core::PerceptionContextBlock,
) -> bool {
    records
        .iter()
        .flat_map(|row| {
            row.target_latent.iter().chain(&row.family_value).copied().chain([
                row.target_confidence,
                row.family_confidence,
                (row.source_counts_packed & 0xffff) as f32,
                (row.source_counts_packed >> 16) as f32,
            ])
        })
        .eq(block.values().iter().copied())
}

macro_rules! memory_pod {
    ($name:ident, $words:ident $(, $extra:ident)? { $($field:ident : $ty:ty),+ $(,)? }) => {
        #[repr(C, align(16))]
        #[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable $(, $extra)?)]
        pub struct $name { $(pub $field: $ty),+ }
        impl $name {
            pub fn words(&self) -> &[u32; $words] { bytemuck::cast_ref(self) }
            pub fn from_words(words: &[u32]) -> Result<Self, GpuClosedLoopError> { read_pod_words(words) }
        }
    };
}

memory_pod!(
    GpuCandidateMemoryRecord,
    GPU_CANDIDATE_MEMORY_RECORD_WORDS {
        candidate_index: u32,
        target_confidence: f32,
        family_confidence: f32,
        source_counts_packed: u32,
        target_latent: [f32; 8],
        family_value: [f32; 4]
    }
);
memory_pod!(
    GpuCognitiveProjectionRecord,
    GPU_COGNITIVE_PROJECTION_RECORD_WORDS {
        schema_version: u32,
        candidate_index: u32,
        forecast_available: u32,
        reserved: u32,
        values: [f32; 18],
        reserved_tail: [u32; 2]
    }
);
memory_pod!(
    GpuMemoryContextHeader,
    GPU_MEMORY_CONTEXT_HEADER_WORDS,
    Eq {
        schema_version: u32,
        class_id: u32,
        slot: u32,
        slot_generation: u32,
        tick_lo: u32,
        tick_hi: u32,
        candidate_count: u32,
        memory_context_offset: u32,
        candidate_offset: u32,
        profile_id: u32,
        profile_schema_version: u32,
        sensory_abi_version: u32,
        brain_slot_index: u32,
        decoder_learning_input_offset: u32,
        perception_header_index: u32,
        neural_receptor_effects_offset: u32
    }
);
impl GpuMemoryContextHeader {
    fn local(
        frame: &PerceptionFrame,
        slot: &GpuBrainSlot,
        binding: GpuPerceptionFrameBinding,
        schema_version: u32,
    ) -> Self {
        let (rec, profile) = (slot.record(), frame.profile_provenance().identity());
        let [tick_lo, tick_hi] = split_u64(frame.tick().raw());
        Self {
            schema_version,
            class_id: rec.class_id,
            slot: rec.slot,
            slot_generation: rec.slot_generation,
            tick_lo,
            tick_hi,
            candidate_count: u32::from(binding.candidate_count),
            memory_context_offset: 0,
            candidate_offset: 16,
            profile_id: u32::from(profile.profile_id.raw()),
            profile_schema_version: u32::from(profile.profile_schema_version),
            sensory_abi_version: u32::from(profile.sensory_abi_version),
            brain_slot_index: slot.brain_slot_index(),
            decoder_learning_input_offset: 77,
            perception_header_index: binding.perception_header_index,
            neural_receptor_effects_offset: 0,
        }
    }
    pub fn tick(&self) -> u64 {
        join_u64(self.tick_lo, self.tick_hi)
    }
}

memory_pod!(
    GpuNeuralReceptorEffectsRecord,
    GPU_NEURAL_RECEPTOR_EFFECTS_WORDS {
        schema_version: u32,
        source_chemistry_version: u32,
        tick_lo: u32,
        tick_hi: u32,
        interoceptive_gain: f32,
        regional_excitability: f32,
        projection_gain: f32,
        local_threshold_shift: f32,
        attention_gain: f32,
        plasticity_appetitive: f32,
        plasticity_aversive: f32,
        structural_growth_gate: f32,
        sleep_gate: f32,
        consolidation_gate: f32,
        reserved: [u32; 2]
    }
);
impl GpuNeuralReceptorEffectsRecord {
    pub fn try_from_effects(e: NeuralReceptorEffects) -> GpuResult<Self> {
        e.validate_contract().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        let [tick_lo, tick_hi] = split_u64(e.source_tick.raw());
        Ok(Self {
            schema_version: 1,
            source_chemistry_version: u32::from(e.source_chemistry_version),
            tick_lo,
            tick_hi,
            interoceptive_gain: e.interoceptive_gain,
            regional_excitability: e.regional_excitability,
            projection_gain: e.projection_gain,
            local_threshold_shift: e.local_threshold_shift,
            attention_gain: e.attention_gain,
            plasticity_appetitive: e.plasticity_appetitive,
            plasticity_aversive: e.plasticity_aversive,
            structural_growth_gate: e.structural_growth_gate,
            sleep_gate: e.sleep_gate,
            consolidation_gate: e.consolidation_gate,
            reserved: [0; 2],
        })
    }
}

memory_pod!(
    GpuMemoryChannelPlan,
    GPU_MEMORY_CHANNEL_PLAN_WORDS {
        schema_version: u32,
        target_latent_lane_start: u32,
        family_value_lane_start: u32,
        decoder_input_stride: u32,
        max_candidate_gain: f32,
        memory_decoder_synapse_count: u32,
        reserved: [u32; 2]
    }
);
impl GpuMemoryChannelPlan {
    pub(crate) fn has_valid_gain_contract(&self) -> bool {
        self.max_candidate_gain.is_finite()
            && self.max_candidate_gain >= 0.0
            && match self.schema_version {
                1 => self.max_candidate_gain.to_bits() == 0.5_f32.to_bits(),
                2 => true,
                _ => false,
            }
    }
}

impl TryFrom<&MemoryChannelPlan> for GpuMemoryChannelPlan {
    type Error = GpuClosedLoopError;
    fn try_from(plan: &MemoryChannelPlan) -> Result<Self, Self::Error> {
        plan.validate_contract().map_err(|_| GpuClosedLoopError::MalformedUpload)?;
        bail_if!(!plan.max_candidate_gain().is_finite(), GpuClosedLoopError::NonFinitePayload);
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
