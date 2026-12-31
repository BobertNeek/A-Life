//! Compiled candidate-conditioned decoder plans.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    CandidateActionFamily, CanonicalDigestBuilder, ContractError::PhenotypeCompile, ContractResult, LobeKind,
    MotorChannel, CANDIDATE_FEATURE_COUNT,
};

use super::{BrainPhenotype, CompiledSynapseKind, DecoderHeadKind, MemoryChannelPlan};

const DECODER_SCHEMA_VERSION: u16 = 1;
const DECODER_DOMAIN: &[u8] = b"alife.phenotype.candidate-decoder.v1";
const FAMILY_COUNT: usize = 8;
/// Compiler cue code for the complement of physically observed contact.
/// It uses the existing cue word without adding a feature or synapse address.
pub(super) const INNATE_NONCONTACT_CUE: u8 = CANDIDATE_FEATURE_COUNT as u8;

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn is_zero_f32(value: &f32) -> bool {
    *value == 0.0
}

fn is_false(value: &bool) -> bool {
    !*value
}

pub const FACTORIZED_MOTOR_CHANNEL_COUNT: usize = 4;

const FACTORIZED_MOTOR_CHANNELS: [MotorChannel; FACTORIZED_MOTOR_CHANNEL_COUNT] =
    [MotorChannel::Locomotion, MotorChannel::Manipulation, MotorChannel::Vocal, MotorChannel::Posture];

/// Explicit schema2 layout; never reinterpret the legacy two-head L+Manipulation ABI.
const ORIENTATION_MOTOR_CHANNELS_V2: [MotorChannel; 5] = [
    MotorChannel::Locomotion,
    MotorChannel::Orientation,
    MotorChannel::Manipulation,
    MotorChannel::Vocal,
    MotorChannel::Posture,
];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateDecoderFamilyPlan {
    family: CandidateActionFamily,
    bias: f32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    innate_drive_mask: u32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    innate_gain: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    innate_cue_lane: Option<u8>,
    #[serde(default, skip_serializing_if = "is_false")]
    innate_cue_inverted: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    innate_requires_reach: bool,
    decoder_synapse_start: u32,
    decoder_synapse_count: u32,
}

impl CandidateDecoderFamilyPlan {
    copy_getters! {
        family: CandidateActionFamily, bias: f32, innate_drive_mask: u32, innate_gain: f32,
        innate_cue_lane: Option<u8>, innate_cue_inverted: bool, innate_requires_reach: bool,
        decoder_synapse_start: u32, decoder_synapse_count: u32,
    }
    pub(super) const fn with_innate_priority(
        mut self,
        drive_mask: u32,
        gain: f32,
        cue_lane: Option<u8>,
        cue_inverted: bool,
        requires_reach: bool,
    ) -> Self {
        self.innate_drive_mask = drive_mask;
        self.innate_gain = gain;
        self.innate_cue_lane = cue_lane;
        self.innate_cue_inverted = cue_inverted;
        self.innate_requires_reach = requires_reach;
        self
    }
    pub(super) const fn new(
        family: CandidateActionFamily,
        bias: f32,
        decoder_synapse_start: u32,
        decoder_synapse_count: u32,
    ) -> Self {
        Self {
            family,
            bias,
            innate_drive_mask: 0,
            innate_gain: 0.0,
            innate_cue_lane: None,
            innate_cue_inverted: false,
            innate_requires_reach: false,
            decoder_synapse_start,
            decoder_synapse_count,
        }
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct CandidateDecoderPlan {
        schema_version: u16,
        motor_start: u32,
        motor_width: u16,
        feature_count: u16,
        flattened_input_lane_count: u16,
        memory_channel: Option<MemoryChannelPlan>,
        families: Vec<CandidateDecoderFamilyPlan>,
        canonical_digest: [u64; 4],
    } => validate_local
}

impl CandidateDecoderPlan {
    copy_getters! {
        schema_version: u16, motor_start: u32, motor_width: u16, feature_count: u16,
        flattened_input_lane_count: u16, canonical_digest: [u64; 4],
    }
    opt_ref_getters! { memory_channel: &MemoryChannelPlan }
    slice_getters! { families: &[CandidateDecoderFamilyPlan] }
    pub fn decoder_synapse_count(&self) -> u32 {
        self.families.iter().try_fold(0_u32, |sum, row| sum.checked_add(row.decoder_synapse_count)).unwrap_or(u32::MAX)
    }
    pub fn factorized_motor_channels(&self, phenotype: &BrainPhenotype) -> ContractResult<Vec<MotorChannel>> {
        let architecture = phenotype.cognitive_architecture();
        let head_count = usize::from(architecture.motor_head_count());
        let width = architecture.motor_head_width();
        let channels: &[MotorChannel] = match architecture.motor_layout_schema_version() {
            1 => &FACTORIZED_MOTOR_CHANNELS,
            2 | 3 => &ORIENTATION_MOTOR_CHANNELS_V2,
            _ => return Err(PhenotypeCompile),
        };
        bail_if!(
            head_count == 0
                || head_count > channels.len()
                || width == 0
                || u32::from(width) * head_count as u32 > u32::from(self.motor_width),
            PhenotypeCompile
        );
        Ok(channels[..head_count].to_vec())
    }
    pub(super) fn try_new(
        motor_start: u32,
        motor_width: u16,
        feature_count: u16,
        flattened_input_lane_count: u16,
        memory_channel: Option<MemoryChannelPlan>,
        families: Vec<CandidateDecoderFamilyPlan>,
    ) -> ContractResult<Self> {
        let mut value = Self {
            schema_version: DECODER_SCHEMA_VERSION,
            motor_start,
            motor_width,
            feature_count,
            flattened_input_lane_count,
            memory_channel,
            families,
            canonical_digest: [0; 4],
        };
        value.validate_shape()?;
        value.canonical_digest = value.recompute_digest()?;
        Ok(value)
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        self.validate_local()?;
        self.factorized_motor_channels(phenotype)?;
        if let Some(plan) = self.memory_channel {
            let architecture = phenotype.cognitive_architecture();
            bail_if!(
                plan.max_candidate_gain().to_bits() != architecture.memory_candidate_bound().to_bits()
                    || (plan.schema_version() == 2) != (matches!(architecture.schema_version(), 4 | 5)),
                PhenotypeCompile
            );
        } else if matches!(phenotype.cognitive_architecture().schema_version(), 4 | 5) {
            return Err(PhenotypeCompile);
        }
        let capacity = crate::BrainCapacityClass::production_for_id(phenotype.brain_class_id())?;
        let execution = capacity.execution();
        let expected_stride = self
            .memory_channel
            .map_or(u32::from(execution.candidate_feature_count()), |plan| plan.decoder_input_stride());
        let expected_lanes =
            phenotype.cognitive_channel_plan().map_or(self.flattened_input_lane_count, |plan| plan.input_lane_end());
        bail_if!(
            self.feature_count != execution.candidate_feature_count()
                || u32::from(self.flattened_input_lane_count) != expected_stride
                || expected_lanes != phenotype.budgets().global.decoder_input_lanes
                || self.flattened_input_lane_count > execution.max_decoder_input_lanes()
                || self.decoder_synapse_count() > phenotype.budgets().global.action_decoder_synapses,
            PhenotypeCompile
        );
        let motor = phenotype.lobe_layout().region(LobeKind::ActionPlanning).ok_or(PhenotypeCompile)?;
        let motor_end = self.motor_start.checked_add(u32::from(self.motor_width)).ok_or(PhenotypeCompile)?;
        if !motor.enabled || self.motor_width == 0 || self.motor_start < motor.start || motor_end > motor.end() {
            return Err(PhenotypeCompile);
        }
        for row in &self.families {
            let end = row.decoder_synapse_start.checked_add(row.decoder_synapse_count).ok_or(PhenotypeCompile)?;
            let slice =
                phenotype.synapses().get(row.decoder_synapse_start as usize..end as usize).ok_or(PhenotypeCompile)?;
            for synapse in slice {
                let CompiledSynapseKind::Decoder(coordinate) = synapse.kind() else {
                    return Err(PhenotypeCompile);
                };
                bail_if!(
                    coordinate.head() != DecoderHeadKind::ActionCandidate
                        || coordinate.family() != row.family
                        || coordinate.input_lane() >= self.feature_count
                        || coordinate.motor_index() >= self.motor_width
                        || synapse.source() != self.motor_start + u32::from(coordinate.motor_index())
                        || synapse.target() != self.motor_start + u32::from(coordinate.motor_index()),
                    PhenotypeCompile
                );
            }
        }
        Ok(())
    }
    fn validate_shape(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != DECODER_SCHEMA_VERSION
                || self.motor_width == 0
                || self.feature_count != CANDIDATE_FEATURE_COUNT as u16
                || self.flattened_input_lane_count
                    != self.memory_channel.map_or(CANDIDATE_FEATURE_COUNT as u16, |plan| {
                        u16::try_from(plan.decoder_input_stride()).unwrap_or(u16::MAX)
                    })
                || self.families.len() != FAMILY_COUNT,
            PhenotypeCompile
        );
        if let Some(plan) = self.memory_channel {
            plan.validate_contract()?;
        }
        let mut cursor = self.families.first().map_or(0, |row| row.decoder_synapse_start);
        for (raw, row) in self.families.iter().enumerate() {
            let raw = u8::try_from(raw).map_err(|_| PhenotypeCompile)?;
            bail_if!(
                row.family.raw() != raw
                    || row.bias.to_bits() != 0.0_f32.to_bits()
                    || row.innate_drive_mask & !0x1ff != 0
                    || !row.innate_gain.is_finite()
                    || row.innate_gain.abs() > 128.0
                    || row.innate_cue_lane.is_some_and(|lane| lane > INNATE_NONCONTACT_CUE)
                    || (row.innate_cue_lane == Some(INNATE_NONCONTACT_CUE)
                        && (row.family != CandidateActionFamily::Approach
                            || row.innate_cue_inverted
                            || row.innate_requires_reach))
                    || (row.innate_cue_inverted && row.innate_cue_lane.is_none())
                    || (row.innate_drive_mask == 0
                        && (row.innate_gain != 0.0
                            || row.innate_cue_lane.is_some()
                            || row.innate_cue_inverted
                            || row.innate_requires_reach))
                    || (row.innate_drive_mask != 0 && row.innate_gain == 0.0)
                    || row.decoder_synapse_start != cursor,
                PhenotypeCompile
            );
            CandidateActionFamily::try_from_raw(raw)?;
            cursor = cursor.checked_add(row.decoder_synapse_count).ok_or(PhenotypeCompile)?;
        }
        Ok(())
    }
    pub(super) fn validate_local(&self) -> ContractResult<()> {
        self.validate_shape()?;
        crate::reject_if(self.recompute_digest()? != self.canonical_digest, PhenotypeCompile)
    }
    fn recompute_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(DECODER_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32(self.motor_start);
        d.write_u16s(&[self.motor_width, self.feature_count, self.flattened_input_lane_count]);
        d.write_bool(self.memory_channel.is_some());
        if let Some(plan) = self.memory_channel {
            d.write_u64s(&plan.canonical_digest());
        }
        d.try_write_seq(&self.families, |d, row| {
            d.write_u8(row.family.raw());
            d.write_f32(row.bias)?;
            if row.innate_drive_mask != 0 {
                d.write_u32(row.innate_drive_mask);
                d.write_f32(row.innate_gain)?;
                d.write_u8(row.innate_cue_lane.map_or(0, |lane| lane + 1));
                d.write_bools(&[row.innate_cue_inverted, row.innate_requires_reach]);
            }
            d.write_u32s(&[row.decoder_synapse_start, row.decoder_synapse_count]);
            Ok(())
        })?;
        Ok(d.finish256())
    }
}

const AUXILIARY_DECODER_SCHEMA_VERSION: u16 = 1;
const AUXILIARY_DECODER_DOMAIN: &[u8] = b"alife.phenotype.auxiliary-decoder.v1";

validated_record! {
    /// A bounded decoder head reserved inside the immutable phenotype ABI.
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct AuxiliaryDecoderPlan {
        schema_version: u16,
        head: DecoderHeadKind,
        input_width: u16,
        output_width: u16,
        decoder_synapse_start: u32,
        decoder_synapse_count: u32,
        canonical_digest: [u64; 4],
    } => validate_local
}

impl AuxiliaryDecoderPlan {
    pub(super) fn try_new(
        head: DecoderHeadKind,
        input_width: u16,
        output_width: u16,
        decoder_synapse_start: u32,
        decoder_synapse_count: u32,
    ) -> ContractResult<Self> {
        let mut value = Self {
            schema_version: AUXILIARY_DECODER_SCHEMA_VERSION,
            head,
            input_width,
            output_width,
            decoder_synapse_start,
            decoder_synapse_count,
            canonical_digest: [0; 4],
        };
        value.validate_shape()?;
        value.canonical_digest = value.recompute_digest();
        Ok(value)
    }
    copy_getters! {
        head: DecoderHeadKind,
        input_width: u16,
        output_width: u16,
        decoder_synapse_start: u32,
        decoder_synapse_count: u32,
        canonical_digest: [u64; 4],
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        self.validate_local()?;
        let end = self.decoder_synapse_start.checked_add(self.decoder_synapse_count).ok_or(PhenotypeCompile)?;
        let slice =
            phenotype.synapses().get(self.decoder_synapse_start as usize..end as usize).ok_or(PhenotypeCompile)?;
        bail_if!(
            slice.iter().any(|synapse| {
                !matches!(synapse.kind(), CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == self.head)
            }),
            PhenotypeCompile
        );
        let total_for_head = phenotype.synapses().iter().filter(|synapse| {
                matches!(synapse.kind(), CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == self.head)
            }).count();
        crate::reject_if(
            total_for_head != usize::try_from(self.decoder_synapse_count).map_err(|_| PhenotypeCompile)?,
            PhenotypeCompile,
        )
    }
    pub(super) fn validate_local(&self) -> ContractResult<()> {
        self.validate_shape()?;
        crate::reject_if(self.canonical_digest != self.recompute_digest(), PhenotypeCompile)
    }
    fn validate_shape(&self) -> ContractResult<()> {
        crate::reject_if(
            self.schema_version != AUXILIARY_DECODER_SCHEMA_VERSION
                || !matches!(
                    self.head,
                    DecoderHeadKind::SpeechPayload | DecoderHeadKind::MemoryContext | DecoderHeadKind::CognitiveContext
                )
                || self.input_width == 0
                || self.output_width == 0
                || self.decoder_synapse_count != u32::from(self.input_width) * u32::from(self.output_width)
                || self.decoder_synapse_start.checked_add(self.decoder_synapse_count).is_none(),
            PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(AUXILIARY_DECODER_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32(self.head.raw());
        d.write_u16s(&[self.input_width, self.output_width]);
        d.write_u32s(&[self.decoder_synapse_start, self.decoder_synapse_count]);
        d.finish256()
    }
}
