//! Compiled candidate-conditioned decoder plans.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    CandidateActionFamily, CandidateFeatureVector, CanonicalDigestBuilder, DriveSnapshot, LobeKind, MotorChannel,
    ScaffoldContractError, CANDIDATE_FEATURE_COUNT,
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
        family: CandidateActionFamily,
        bias: f32,
        innate_drive_mask: u32,
        innate_gain: f32,
        innate_cue_lane: Option<u8>,
        innate_cue_inverted: bool,
        innate_requires_reach: bool,
    }
    /// Innate salience is a gene-compiled part of this decoder, not a world score.
    pub fn innate_contribution(&self, drives: DriveSnapshot, features: CandidateFeatureVector) -> f32 {
        // Targetless NO_POSTURE is the neutral Posture choice; emergency drives
        // must not penalize it below Rest.
        if self.family == CandidateActionFamily::Other
            && features.0[0] == 0.0
            && features.0[1] == 0.0
            && features.0[21] == 1.0
            && features.0[22] == 0.0
            && features.0[23] == 1.0
        {
            return 0.0;
        }
        let noncontact_avoid = self.family == CandidateActionFamily::Avoid
            && self.innate_cue_lane == Some(15)
            && self.innate_cue_inverted
            && !self.innate_requires_reach
            && features.0[18] == 0.0;
        // Non-contact Avoid responds to fear/pain threats only, never bare
        // ambient temperature stress (e.g. fleeing a safe hearth when cold).
        let effective_mask =
            if noncontact_avoid { self.innate_drive_mask & ((1 << 2) | (1 << 3)) } else { self.innate_drive_mask };
        let urgency = drives
            .to_array()
            .iter()
            .enumerate()
            .filter(|(lane, _)| effective_mask & (1 << lane) != 0)
            .map(|(_, value)| *value)
            .fold(0.0_f32, f32::max);
        let cue = self.innate_cue_lane.map_or(1.0, |lane| {
            let noncontact_bearing =
                (1.0 - features.0[18]) * (features.0[0].abs() + features.0[1].abs()).clamp(0.0, 1.0);
            let signal = if lane == INNATE_NONCONTACT_CUE {
                let chem = features.0[15];
                let valence_scale = if chem < -0.2 {
                    0.0
                } else if chem > 0.2 {
                    1.0
                } else {
                    0.75
                };
                noncontact_bearing * valence_scale
            } else {
                features.0[usize::from(lane)]
            };
            // Before contact chemistry is unavailable; reviewed avoidance uses
            // observed geometry while preserving the original cue metadata.
            let signal = if noncontact_avoid {
                noncontact_bearing
            } else if self.innate_cue_inverted {
                -signal
            } else {
                signal
            };
            ((signal - 0.4) / 0.6).clamp(0.0, 1.0)
        });
        // Match physical EAT_RADIUS (1.25 m / 8.0 m = 0.15625) so innate Ingest
        // never fires beyond reachable distance.
        let reach = if self.innate_requires_reach { ((0.15625 - features.0[2]) / 0.10).clamp(0.0, 1.0) } else { 1.0 };
        (urgency - 0.55).max(0.0) * self.innate_gain * cue * reach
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
    pub const fn decoder_synapse_start(&self) -> u32 {
        self.decoder_synapse_start
    }
    pub const fn decoder_synapse_count(&self) -> u32 {
        self.decoder_synapse_count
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
        schema_version: u16,
        motor_start: u32,
        motor_width: u16,
        feature_count: u16,
        flattened_input_lane_count: u16,
    }
    pub const fn memory_channel(&self) -> Option<&MemoryChannelPlan> {
        self.memory_channel.as_ref()
    }
    pub fn families(&self) -> &[CandidateDecoderFamilyPlan] {
        &self.families
    }
    pub fn decoder_synapse_count(&self) -> u32 {
        self.families.iter().try_fold(0_u32, |sum, row| sum.checked_add(row.decoder_synapse_count)).unwrap_or(u32::MAX)
    }
    pub const fn canonical_digest(&self) -> [u64; 4] {
        self.canonical_digest
    }
    pub fn factorized_motor_channels(
        &self,
        phenotype: &BrainPhenotype,
    ) -> Result<Vec<MotorChannel>, ScaffoldContractError> {
        let architecture = phenotype.cognitive_architecture();
        let head_count = usize::from(architecture.motor_head_count());
        let width = architecture.motor_head_width();
        let channels: &[MotorChannel] = match architecture.motor_layout_schema_version() {
            1 => &FACTORIZED_MOTOR_CHANNELS,
            2 | 3 => &ORIENTATION_MOTOR_CHANNELS_V2,
            _ => return Err(ScaffoldContractError::PhenotypeCompile),
        };
        if head_count == 0
            || head_count > channels.len()
            || width == 0
            || u32::from(width) * head_count as u32 > u32::from(self.motor_width)
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(channels[..head_count].to_vec())
    }
    pub(super) fn try_new(
        motor_start: u32,
        motor_width: u16,
        feature_count: u16,
        flattened_input_lane_count: u16,
        memory_channel: Option<MemoryChannelPlan>,
        families: Vec<CandidateDecoderFamilyPlan>,
    ) -> Result<Self, ScaffoldContractError> {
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
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> Result<(), ScaffoldContractError> {
        self.validate_local()?;
        self.factorized_motor_channels(phenotype)?;
        if let Some(plan) = self.memory_channel {
            let architecture = phenotype.cognitive_architecture();
            if plan.max_candidate_gain().to_bits() != architecture.memory_candidate_bound().to_bits()
                || (plan.schema_version() == 2) != (matches!(architecture.schema_version(), 4 | 5))
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
        } else if matches!(phenotype.cognitive_architecture().schema_version(), 4 | 5) {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let capacity = crate::BrainCapacityClass::supported_for_id(phenotype.brain_class_id())?;
        let execution = capacity.execution();
        let expected_stride = self
            .memory_channel
            .map_or(u32::from(execution.candidate_feature_count()), |plan| plan.decoder_input_stride());
        let expected_lanes = if phenotype.research_drive_memory_enabled() {
            if self.memory_channel.is_none() || phenotype.lobe_layout() != &super::N4096ResearchLayoutV1::lobe_layout()?
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            super::N4096ResearchLayoutV1::DRIVE_LANE_END
        } else {
            phenotype.cognitive_channel_plan().map_or(self.flattened_input_lane_count, |plan| plan.input_lane_end())
        };
        if self.feature_count != execution.candidate_feature_count()
            || u32::from(self.flattened_input_lane_count) != expected_stride
            || expected_lanes != phenotype.budgets().global.decoder_input_lanes
            || self.flattened_input_lane_count > execution.max_decoder_input_lanes()
            || self.decoder_synapse_count() > phenotype.budgets().global.action_decoder_synapses
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        let motor =
            phenotype.lobe_layout().region(LobeKind::ActionPlanning).ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let motor_end =
            self.motor_start.checked_add(u32::from(self.motor_width)).ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if !motor.enabled || self.motor_width == 0 || self.motor_start < motor.start || motor_end > motor.end() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        for row in &self.families {
            let end = row
                .decoder_synapse_start
                .checked_add(row.decoder_synapse_count)
                .ok_or(ScaffoldContractError::PhenotypeCompile)?;
            let slice = phenotype
                .synapses()
                .get(row.decoder_synapse_start as usize..end as usize)
                .ok_or(ScaffoldContractError::PhenotypeCompile)?;
            for synapse in slice {
                let CompiledSynapseKind::Decoder(coordinate) = synapse.kind() else {
                    return Err(ScaffoldContractError::PhenotypeCompile);
                };
                if coordinate.head() != DecoderHeadKind::ActionCandidate
                    || coordinate.family() != row.family
                    || coordinate.input_lane() >= self.feature_count
                    || coordinate.motor_index() >= self.motor_width
                    || synapse.source() != self.motor_start + u32::from(coordinate.motor_index())
                    || synapse.target() != self.motor_start + u32::from(coordinate.motor_index())
                {
                    return Err(ScaffoldContractError::PhenotypeCompile);
                }
            }
        }
        Ok(())
    }
    fn validate_shape(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != DECODER_SCHEMA_VERSION
            || self.motor_width == 0
            || self.feature_count != CANDIDATE_FEATURE_COUNT as u16
            || self.flattened_input_lane_count
                != self.memory_channel.map_or(CANDIDATE_FEATURE_COUNT as u16, |plan| {
                    u16::try_from(plan.decoder_input_stride()).unwrap_or(u16::MAX)
                })
            || self.families.len() != FAMILY_COUNT
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        if let Some(plan) = self.memory_channel {
            plan.validate_contract()?;
        }
        let mut cursor = self.families.first().map_or(0, |row| row.decoder_synapse_start);
        for (raw, row) in self.families.iter().enumerate() {
            let raw = u8::try_from(raw).map_err(|_| ScaffoldContractError::PhenotypeCompile)?;
            if row.family.raw() != raw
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
                || row.decoder_synapse_start != cursor
            {
                return Err(ScaffoldContractError::PhenotypeCompile);
            }
            CandidateActionFamily::try_from_raw(raw)?;
            cursor = cursor.checked_add(row.decoder_synapse_count).ok_or(ScaffoldContractError::PhenotypeCompile)?;
        }
        Ok(())
    }
    pub(super) fn validate_local(&self) -> Result<(), ScaffoldContractError> {
        self.validate_shape()?;
        if self.recompute_digest()? != self.canonical_digest {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
    fn recompute_digest(&self) -> Result<[u64; 4], ScaffoldContractError> {
        let mut digest = CanonicalDigestBuilder::new(DECODER_DOMAIN);
        digest.write_u16(self.schema_version);
        digest.write_u32(self.motor_start);
        digest.write_u16(self.motor_width);
        digest.write_u16(self.feature_count);
        digest.write_u16(self.flattened_input_lane_count);
        digest.write_bool(self.memory_channel.is_some());
        if let Some(plan) = self.memory_channel {
            for word in plan.canonical_digest() {
                digest.write_u64(word);
            }
        }
        digest.write_sequence_len(self.families.len());
        for row in &self.families {
            digest.write_u8(row.family.raw());
            digest.write_f32(row.bias)?;
            if row.innate_drive_mask != 0 {
                digest.write_u32(row.innate_drive_mask);
                digest.write_f32(row.innate_gain)?;
                digest.write_u8(row.innate_cue_lane.map_or(0, |lane| lane + 1));
                digest.write_bool(row.innate_cue_inverted);
                digest.write_bool(row.innate_requires_reach);
            }
            digest.write_u32(row.decoder_synapse_start);
            digest.write_u32(row.decoder_synapse_count);
        }
        Ok(digest.finish256())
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
    ) -> Result<Self, ScaffoldContractError> {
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
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> Result<(), ScaffoldContractError> {
        self.validate_local()?;
        let end = self
            .decoder_synapse_start
            .checked_add(self.decoder_synapse_count)
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        let slice = phenotype
            .synapses()
            .get(self.decoder_synapse_start as usize..end as usize)
            .ok_or(ScaffoldContractError::PhenotypeCompile)?;
        if slice.iter().any(|synapse| {
            !matches!(synapse.kind(), CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == self.head)
        }) { return Err(ScaffoldContractError::PhenotypeCompile); }
        let total_for_head = phenotype.synapses().iter().filter(|synapse| {
                matches!(synapse.kind(), CompiledSynapseKind::Decoder(coordinate) if coordinate.head() == self.head)
            }).count();
        if total_for_head
            != usize::try_from(self.decoder_synapse_count).map_err(|_| ScaffoldContractError::PhenotypeCompile)?
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
    pub(super) fn validate_local(&self) -> Result<(), ScaffoldContractError> {
        self.validate_shape()?;
        if self.canonical_digest != self.recompute_digest() {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
    fn validate_shape(&self) -> Result<(), ScaffoldContractError> {
        if self.schema_version != AUXILIARY_DECODER_SCHEMA_VERSION
            || !matches!(
                self.head,
                DecoderHeadKind::SpeechPayload | DecoderHeadKind::MemoryContext | DecoderHeadKind::CognitiveContext
            )
            || self.input_width == 0
            || self.output_width == 0
            || self.decoder_synapse_count != u32::from(self.input_width) * u32::from(self.output_width)
            || self.decoder_synapse_start.checked_add(self.decoder_synapse_count).is_none()
        {
            return Err(ScaffoldContractError::PhenotypeCompile);
        }
        Ok(())
    }
    fn recompute_digest(&self) -> [u64; 4] {
        let mut d = CanonicalDigestBuilder::new(AUXILIARY_DECODER_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32(self.head.raw());
        d.write_u16(self.input_width);
        d.write_u16(self.output_width);
        d.write_u32(self.decoder_synapse_start);
        d.write_u32(self.decoder_synapse_count);
        d.finish256()
    }
}

#[cfg(test)]
mod innate_rule_tests {
    use super::*;
    use crate::DriveSnapshot;

    #[test]
    fn no_posture_neutral_bias_cold_avoid_and_ingest_reach_rules() {
        let mut emergency = DriveSnapshot::baseline();
        emergency.hunger = 0.95;
        emergency.fear = 0.95;
        emergency.temperature_stress = 0.95;

        // NO_POSTURE (Other family + intrinsic Hold basis) must never be penalized under emergency drives.
        let other_plan = CandidateDecoderFamilyPlan::new(CandidateActionFamily::Other, 0.0, 0, 0)
            .with_innate_priority(0x3f, -8.0, None, false, false);
        let mut no_posture = CandidateFeatureVector::zero();
        no_posture.0[21] = 1.0;
        no_posture.0[23] = 1.0;
        assert_eq!(other_plan.innate_contribution(emergency, no_posture), 0.0);

        // Non-contact Avoid must ignore bare temperature_stress (cold) while firing for fear/pain or contact hazard.
        let avoid_plan = CandidateDecoderFamilyPlan::new(CandidateActionFamily::Avoid, 0.0, 0, 0).with_innate_priority(
            (1 << 2) | (1 << 3) | (1 << 7),
            6.0,
            Some(15),
            true,
            false,
        );
        let mut cold_only = DriveSnapshot::baseline();
        cold_only.fear = 0.0;
        cold_only.pain = 0.0;
        cold_only.temperature_stress = 0.95;
        let mut noncontact_hearth = CandidateFeatureVector::zero();
        noncontact_hearth.0[1] = 1.0; // ahead, contact (18) == 0.0
        assert_eq!(avoid_plan.innate_contribution(cold_only, noncontact_hearth), 0.0);

        let mut fear_drive = DriveSnapshot::baseline();
        fear_drive.fear = 0.95;
        assert!(avoid_plan.innate_contribution(fear_drive, noncontact_hearth) > 0.0);

        let mut contact_hot_hazard = CandidateFeatureVector::zero();
        contact_hot_hazard.0[15] = -0.9; // toxic/painful chem
        contact_hot_hazard.0[18] = 1.0; // in contact
        assert!(avoid_plan.innate_contribution(cold_only, contact_hot_hazard) > 0.0);

        // Innate Ingest reach matches physical EAT_RADIUS (1.25 m / 8.0 m = 0.15625).
        let ingest_plan = CandidateDecoderFamilyPlan::new(CandidateActionFamily::Ingest, 0.0, 0, 0)
            .with_innate_priority(1 << 0, 8.0, Some(15), false, true);
        let mut hungry = DriveSnapshot::baseline();
        hungry.hunger = 0.95;
        let mut food_far = CandidateFeatureVector::zero();
        food_far.0[2] = 0.175; // 1.4 m > 1.25 m
        food_far.0[15] = 0.9;
        assert_eq!(ingest_plan.innate_contribution(hungry, food_far), 0.0);

        let mut food_in_reach = food_far;
        food_in_reach.0[2] = 0.125; // 1.0 m <= 1.25 m
        assert!(ingest_plan.innate_contribution(hungry, food_in_reach) > 0.0);
    }
}
