//! Compiled sensory, body, and homeostatic encoder plans.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{CanonicalDigestBuilder, ContractError::PhenotypeCompile, ContractResult, SensorProfile};

use super::{BrainPhenotype, PhenotypeCompilerInputs};

const ENCODER_SCHEMA_VERSION: u16 = 1;
const ENCODER_DOMAIN: &[u8] = b"alife.phenotype.sensor-encoder.v1";
const SENSORY_LANES: u16 = 42;
const BODY_LANES: u16 = 13;
const HOMEOSTASIS_LANES: u16 = 22;

#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SensorEncoderSourceGroup {
    SensoryChannel = 1,
    Body = 2,
    Homeostasis = 3,
    HeardLanguage = 4,
    SemanticPrior = 5,
    VisibleObject = 6,
}

impl SensorEncoderSourceGroup {
    pub const fn raw(self) -> u16 {
        self as u16
    }
    pub fn try_from_raw(raw: u16) -> ContractResult<Self> {
        match raw {
            1 => Ok(Self::SensoryChannel),
            2 => Ok(Self::Body),
            3 => Ok(Self::Homeostasis),
            4 => Ok(Self::HeardLanguage),
            5 => Ok(Self::SemanticPrior),
            6 => Ok(Self::VisibleObject),
            _ => Err(PhenotypeCompile),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SensorEncoderAssignment {
    source_group: SensorEncoderSourceGroup,
    source_index: u16,
    target_neuron: u32,
    scale: f32,
    bias: f32,
    clamp_min: f32,
    clamp_max: f32,
}

impl SensorEncoderAssignment {
    copy_getters! {
        source_group: SensorEncoderSourceGroup,
        source_index: u16,
        target_neuron: u32,
        scale: f32,
        bias: f32,
    }
    pub const fn clamp_range(&self) -> (f32, f32) {
        (self.clamp_min, self.clamp_max)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) const fn new(
        source_group: SensorEncoderSourceGroup,
        source_index: u16,
        target_neuron: u32,
        scale: f32,
        bias: f32,
        clamp_min: f32,
        clamp_max: f32,
    ) -> Self {
        Self { source_group, source_index, target_neuron, scale, bias, clamp_min, clamp_max }
    }
    fn validate_local(&self, widths: (u16, u16, u16)) -> ContractResult<()> {
        let width = match self.source_group {
            SensorEncoderSourceGroup::SensoryChannel => widths.0,
            SensorEncoderSourceGroup::Body => widths.1,
            SensorEncoderSourceGroup::Homeostasis => widths.2,
            SensorEncoderSourceGroup::HeardLanguage | SensorEncoderSourceGroup::SemanticPrior => 128,
            SensorEncoderSourceGroup::VisibleObject => crate::visible_object_neural::NEURAL_VISIBLE_OBJECT_LANES as u16,
        };
        crate::reject_if(
            self.source_index >= width
                || ![self.scale, self.bias, self.clamp_min, self.clamp_max].into_iter().all(f32::is_finite)
                || self.clamp_min > self.clamp_max,
            PhenotypeCompile,
        )
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Serialize)]
    pub struct SensorEncoderPlan {
        schema_version: u16,
        sensor_profile: SensorProfile,
        sensory_lane_count: u16,
        body_lane_count: u16,
        homeostasis_lane_count: u16,
        assignments: Vec<SensorEncoderAssignment>,
        canonical_digest: [u64; 4],
    } => validate_local
}

impl SensorEncoderPlan {
    copy_getters! {
        schema_version: u16, sensor_profile: SensorProfile, sensory_lane_count: u16,
        body_lane_count: u16, homeostasis_lane_count: u16, canonical_digest: [u64; 4],
    }
    slice_getters! { assignments: &[SensorEncoderAssignment] }
    pub(super) fn try_new(
        sensor_profile: SensorProfile,
        assignments: Vec<SensorEncoderAssignment>,
    ) -> ContractResult<Self> {
        let mut value = Self {
            schema_version: ENCODER_SCHEMA_VERSION,
            sensor_profile,
            sensory_lane_count: SENSORY_LANES,
            body_lane_count: BODY_LANES,
            homeostasis_lane_count: HOMEOSTASIS_LANES,
            assignments,
            canonical_digest: [0; 4],
        };
        value.validate_shape()?;
        value.canonical_digest = value.recompute_digest()?;
        Ok(value)
    }
    pub fn validate_against(&self, phenotype: &BrainPhenotype) -> ContractResult<()> {
        self.validate_local()?;
        bail_if!(self.sensor_profile != phenotype.sensor_profile(), PhenotypeCompile);
        for a in &self.assignments {
            let region = phenotype.lobe_layout().lobe_by_neuron_index(a.target_neuron).ok_or(PhenotypeCompile)?;
            bail_if!(!region.enabled, PhenotypeCompile);
        }
        Ok(())
    }
    pub(super) fn validate_against_inputs(
        &self,
        phenotype: &BrainPhenotype,
        inputs: &PhenotypeCompilerInputs,
    ) -> ContractResult<()> {
        self.validate_against(phenotype)?;
        let expected = super::io_compile::compile_encoder(
            inputs.genome(),
            inputs.development(),
            phenotype.lobe_layout(),
            self.sensor_profile,
        )?;
        crate::reject_if(self != &expected, PhenotypeCompile)
    }
    fn validate_shape(&self) -> ContractResult<()> {
        bail_if!(
            self.schema_version != ENCODER_SCHEMA_VERSION
                || (self.sensory_lane_count, self.body_lane_count, self.homeostasis_lane_count)
                    != (SENSORY_LANES, BODY_LANES, HOMEOSTASIS_LANES),
            PhenotypeCompile
        );
        let widths = (self.sensory_lane_count, self.body_lane_count, self.homeostasis_lane_count);
        let mut previous = None;
        for assignment in &self.assignments {
            assignment.validate_local(widths)?;
            let key = (assignment.target_neuron, assignment.source_group.raw(), assignment.source_index);
            bail_if!(previous.is_some_and(|prior| prior >= key), PhenotypeCompile);
            previous = Some(key);
        }
        Ok(())
    }
    pub(super) fn validate_local(&self) -> ContractResult<()> {
        self.validate_shape()?;
        crate::reject_if(self.recompute_digest()? != self.canonical_digest, PhenotypeCompile)
    }
    fn recompute_digest(&self) -> ContractResult<[u64; 4]> {
        let mut d = CanonicalDigestBuilder::new(ENCODER_DOMAIN);
        d.write_u16s(&[
            self.schema_version,
            self.sensor_profile.raw(),
            self.sensory_lane_count,
            self.body_lane_count,
            self.homeostasis_lane_count,
        ]);
        d.try_write_seq(&self.assignments, |d, a| {
            d.write_u16s(&[a.source_group.raw(), a.source_index]);
            d.write_u32(a.target_neuron);
            d.write_f32s(&[a.scale, a.bias, a.clamp_min, a.clamp_max])
        })?;
        Ok(d.finish256())
    }
}
