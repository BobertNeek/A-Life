//! Candidate-local episodic context lanes owned by the compiled phenotype.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{CanonicalDigestBuilder, ContractError, ContractResult, CANDIDATE_FEATURE_COUNT};

const MEMORY_CHANNEL_SCHEMA_VERSION: u16 = 1;
const MEMORY_CHANNEL_DOMAIN: &[u8] = b"alife.phenotype.memory-channel.v1";

validated_record! {
    /// Immutable mapping from candidate memory rows into decoder-learning lanes.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct MemoryChannelPlan {
        schema_version: u16,
        target_latent_lane_start: u32,
        family_value_lane_start: u32,
        decoder_input_stride: u32,
        max_candidate_gain: f32,
        memory_decoder_synapse_count: u32,
        canonical_digest: [u64; 4],
    } => validate_contract
}

impl MemoryChannelPlan {
    pub const TARGET_LATENT_WIDTH: u32 = 8;
    pub const FAMILY_VALUE_WIDTH: u32 = 4;
    pub const FAMILY_COUNT: u32 = 8;
    pub const MINIMUM_SYNAPSE_COUNT: u32 = Self::FAMILY_COUNT * (Self::TARGET_LATENT_WIDTH + Self::FAMILY_VALUE_WIDTH);
    pub(super) fn try_new_v1(memory_decoder_synapse_count: u32) -> ContractResult<Self> {
        let mut value = Self {
            schema_version: MEMORY_CHANNEL_SCHEMA_VERSION,
            target_latent_lane_start: CANDIDATE_FEATURE_COUNT as u32,
            family_value_lane_start: CANDIDATE_FEATURE_COUNT as u32 + Self::TARGET_LATENT_WIDTH,
            decoder_input_stride: CANDIDATE_FEATURE_COUNT as u32 + Self::TARGET_LATENT_WIDTH + Self::FAMILY_VALUE_WIDTH,
            max_candidate_gain: 0.5,
            memory_decoder_synapse_count,
            canonical_digest: [0; 4],
        };
        value.validate_shape()?;
        value.canonical_digest = value.recompute_digest()?;
        Ok(value)
    }
    pub(super) fn try_new_v2(count: u32, bound: f32) -> ContractResult<Self> {
        let mut value = Self::try_new_v1(count)?;
        value.schema_version = 2;
        value.max_candidate_gain = bound;
        value.validate_shape()?;
        value.canonical_digest = value.recompute_digest()?;
        Ok(value)
    }
    copy_getters! {
        schema_version: u16,
        target_latent_lane_start: u32,
        family_value_lane_start: u32,
        decoder_input_stride: u32,
        max_candidate_gain: f32,
        memory_decoder_synapse_count: u32,
        canonical_digest: [u64; 4],
    }
    pub const fn synapses_per_family(&self) -> u32 {
        self.memory_decoder_synapse_count / Self::FAMILY_COUNT
    }
    pub fn validate_contract(&self) -> ContractResult<()> {
        self.validate_shape()?;
        crate::reject_if(self.canonical_digest != self.recompute_digest()?, ContractError::PhenotypeCompile)
    }
    fn validate_shape(&self) -> ContractResult<()> {
        let lane_width = Self::TARGET_LATENT_WIDTH + Self::FAMILY_VALUE_WIDTH;
        crate::reject_if(
            !matches!(self.schema_version, 1 | 2)
                || self.target_latent_lane_start != CANDIDATE_FEATURE_COUNT as u32
                || self.family_value_lane_start != self.target_latent_lane_start + Self::TARGET_LATENT_WIDTH
                || self.decoder_input_stride != self.target_latent_lane_start + lane_width
                || !self.max_candidate_gain.is_finite()
                || self.max_candidate_gain < 0.0
                || (self.schema_version == 1 && self.max_candidate_gain.to_bits() != 0.5_f32.to_bits())
                || self.memory_decoder_synapse_count < Self::MINIMUM_SYNAPSE_COUNT
                || !self.memory_decoder_synapse_count.is_multiple_of(Self::FAMILY_COUNT)
                || self.synapses_per_family() < lane_width,
            ContractError::PhenotypeCompile,
        )
    }
    fn recompute_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(MEMORY_CHANNEL_DOMAIN);
        d.write_u16(self.schema_version);
        d.write_u32s(&[self.target_latent_lane_start, self.family_value_lane_start, self.decoder_input_stride]);
        d.write_f32(self.max_candidate_gain)?;
        d.write_u32(self.memory_decoder_synapse_count);
        Ok(d.finish256())
    }
}
