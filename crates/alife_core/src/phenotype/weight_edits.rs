//! Stable coordinates and bit-exact calibration of immutable genetic weights.
use super::{
    BrainCapacityClass, BrainPhenotype, CompiledSynapseKind, DecoderHeadKind,
    GeneticWeightSignPolicy,
};
use crate::{CandidateActionFamily, LobeKind, ProjectionType, ScaffoldContractError};
use serde::{Deserialize, Serialize};

macro_rules! wire_enum {
    ($name:ident, $native:ident, $($variant:ident),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name { $($variant),+ }

        impl From<$native> for $name {
            fn from(value: $native) -> Self {
                match value { $($native::$variant => Self::$variant),+ }
            }
        }
    };
}

wire_enum!(
    LobeKindDto,
    LobeKind,
    PerceptualIntegration,
    InteroceptiveMotivational,
    MultimodalAssociation,
    TemporalPredictive,
    WorkingContextExecutive,
    MemoryInterface,
    ActionPlanning,
    SocialCommunication,
    FlexibleReserve,
);
wire_enum!(
    ProjectionTypeDto,
    ProjectionType,
    FeedForward,
    Feedback,
    Recurrent,
    Modulatory,
    MotorProposal,
    Homeostatic,
    LateralInhibition,
);
wire_enum!(
    CandidateActionFamilyDto,
    CandidateActionFamily,
    Idle,
    Rest,
    Inspect,
    Approach,
    Avoid,
    Contact,
    Ingest,
    Other,
);
wire_enum!(
    DecoderHeadDto,
    DecoderHeadKind,
    ActionCandidate,
    MemoryContext,
    SpeechPayload,
    CognitiveContext
);
wire_enum!(
    SignPolicyDto,
    GeneticWeightSignPolicy,
    Signed,
    StrictNegative,
    Nonnegative
);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynapseKindDto {
    Recurrent,
    Decoder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightEditScope {
    ActionCandidateOnly,
    DecoderAll,
    RecurrentOnly,
    RecurrentAndDecoder,
}

impl WeightEditScope {
    fn includes(self, kind: CompiledSynapseKind) -> bool {
        match (self, kind) {
            (Self::RecurrentAndDecoder, _)
            | (Self::DecoderAll, CompiledSynapseKind::Decoder(_))
            | (Self::RecurrentOnly, CompiledSynapseKind::Recurrent) => true,
            (Self::ActionCandidateOnly, CompiledSynapseKind::Decoder(coordinate)) => {
                coordinate.head() == DecoderHeadKind::ActionCandidate
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynapseAddressInfo {
    pub index: u32,
    pub source: u32,
    pub target: u32,
    pub source_lobe: LobeKindDto,
    pub target_lobe: LobeKindDto,
    pub route_index: u16,
    pub projection_type: ProjectionTypeDto,
    pub kind: SynapseKindDto,
    pub decoder_head: Option<DecoderHeadDto>,
    pub decoder_family: Option<CandidateActionFamilyDto>,
    pub input_lane: Option<u16>,
    pub motor_index: Option<u16>,
    pub sign_policy: SignPolicyDto,
    pub genetic_weight_bits: u32,
    pub alpha_bits: u32,
}

impl BrainPhenotype {
    pub fn synapse_address_table(&self) -> Result<Vec<SynapseAddressInfo>, ScaffoldContractError> {
        self.synapses()
            .iter()
            .enumerate()
            .map(|(index, synapse)| {
                let projection = self
                    .projections()
                    .get(usize::from(synapse.route_index()))
                    .ok_or(ScaffoldContractError::PhenotypeCompile)?;
                let (kind, decoder) = match synapse.kind() {
                    CompiledSynapseKind::Recurrent => (SynapseKindDto::Recurrent, None),
                    CompiledSynapseKind::Decoder(coordinate) => {
                        (SynapseKindDto::Decoder, Some(coordinate))
                    }
                };
                Ok(SynapseAddressInfo {
                    index: u32::try_from(index)
                        .map_err(|_| ScaffoldContractError::PhenotypeCompile)?,
                    source: synapse.source(),
                    target: synapse.target(),
                    source_lobe: projection.source_lobe().into(),
                    target_lobe: projection.target_lobe().into(),
                    route_index: synapse.route_index(),
                    projection_type: projection.projection_type().into(),
                    kind,
                    decoder_head: decoder.map(|c| c.head().into()),
                    decoder_family: decoder.map(|c| c.family().into()),
                    input_lane: decoder.map(|c| c.input_lane()),
                    motor_index: decoder.map(|c| c.motor_index()),
                    sign_policy: self
                        .genetic_weight_sign_policy(synapse.kind(), projection.projection_type())
                        .into(),
                    genetic_weight_bits: synapse.genetic_weight().to_bits(),
                    alpha_bits: synapse.alpha().to_bits(),
                })
            })
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SynapseWeightEdit {
    pub index: u32,
    pub old_bits: u32,
    pub new_bits: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightEditGuardrails {
    pub max_edited_synapses: Option<usize>,
    pub max_edited_fraction: Option<f32>,
    pub max_relative_l2_delta: Option<f32>,
    pub max_abs_weight: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum WeightEditValidationError {
    #[error("calibration requires the canonical N2048 base weights")]
    InvalidBase,
    #[error("weight edit guardrails must be finite and nonnegative, with fraction at most one")]
    InvalidGuardrail,
    #[error("invalid, stale or out-of-order synapse edit at index {0}")]
    InvalidEdit(u32),
    #[error("synapse {0} is outside the requested scope")]
    OutsideScope(u32),
    #[error("synapse {index} cannot take {value} under {required_policy:?}")]
    Sign {
        index: u32,
        value: f32,
        required_policy: SignPolicyDto,
    },
    #[error("weight edit exceeds {0}")]
    Limit(&'static str),
}

pub fn weights_bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub fn validate_n2048_weight_edits(
    phenotype: &BrainPhenotype,
    base_weights: &[f32],
    edits: &[SynapseWeightEdit],
    scope: WeightEditScope,
    guardrails: WeightEditGuardrails,
) -> Result<Vec<f32>, WeightEditValidationError> {
    use WeightEditValidationError::*;
    let synapses = phenotype.synapses();
    if phenotype.brain_class_id() != BrainCapacityClass::N2048_ID
        || base_weights.len() != synapses.len()
        || base_weights
            .iter()
            .zip(synapses)
            .any(|(w, s)| w.to_bits() != s.genetic_weight().to_bits())
    {
        return Err(InvalidBase);
    }
    if [
        guardrails.max_edited_fraction,
        guardrails.max_relative_l2_delta,
        guardrails.max_abs_weight,
    ]
    .into_iter()
    .flatten()
    .any(|v| !v.is_finite() || v < 0.0)
        || guardrails.max_edited_fraction.is_some_and(|v| v > 1.0)
    {
        return Err(InvalidGuardrail);
    }
    if guardrails
        .max_edited_synapses
        .is_some_and(|limit| edits.len() > limit)
    {
        return Err(Limit("max_edited_synapses"));
    }
    let mut weights = base_weights.to_vec();
    let mut previous = None;
    let mut delta_squared = 0.0;
    for edit in edits {
        let i = edit.index as usize;
        let synapse = synapses.get(i).ok_or(InvalidEdit(edit.index))?;
        let next = f32::from_bits(edit.new_bits);
        if previous.is_some_and(|p| p >= edit.index)
            || base_weights[i].to_bits() != edit.old_bits
            || edit.new_bits == edit.old_bits
            || !next.is_finite()
        {
            return Err(InvalidEdit(edit.index));
        }
        if !scope.includes(synapse.kind()) {
            return Err(OutsideScope(edit.index));
        }
        if guardrails
            .max_abs_weight
            .is_some_and(|max| next.abs() > max)
        {
            return Err(Limit("max_abs_weight"));
        }
        let projection = phenotype
            .projections()
            .get(usize::from(synapse.route_index()))
            .ok_or(InvalidBase)?;
        let policy =
            phenotype.genetic_weight_sign_policy(synapse.kind(), projection.projection_type());
        if !policy.accepts(next) {
            return Err(Sign {
                index: edit.index,
                value: next,
                required_policy: policy.into(),
            });
        }
        delta_squared += (f64::from(next) - f64::from(base_weights[i])).powi(2);
        weights[i] = next;
        previous = Some(edit.index);
    }
    if let Some(limit) = guardrails.max_edited_fraction {
        let count = synapses.iter().filter(|s| scope.includes(s.kind())).count();
        if count == 0 || edits.len() as f64 / count as f64 > f64::from(limit) {
            return Err(Limit("max_edited_fraction"));
        }
    }
    if let Some(limit) = guardrails.max_relative_l2_delta {
        let base_squared: f64 = synapses
            .iter()
            .filter(|s| scope.includes(s.kind()))
            .map(|s| f64::from(s.genetic_weight()).powi(2))
            .sum();
        if delta_squared.sqrt() > f64::from(limit) * base_squared.sqrt() {
            return Err(Limit("max_relative_l2_delta"));
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BrainGenome, DevelopmentState, NormalizedScalar, PhenotypeCompiler, SensorProfile, Tick,
    };

    #[test]
    fn calibration_preserves_exact_bits_and_refuses_wrong_scope_or_stale_base() {
        let capacity = BrainCapacityClass::n2048();
        let genome = BrainGenome::scaffold(0x74_04, capacity.id());
        let development =
            DevelopmentState::new(genome.id, Tick::ZERO, NormalizedScalar::new(1.0).unwrap());
        let phenotype = PhenotypeCompiler::compile_testing_procedural_baseline(
            &genome,
            &capacity,
            &development,
            SensorProfile::GroundedObjectSlotsV1,
        )
        .unwrap();
        let weights: Vec<_> = phenotype
            .synapses()
            .iter()
            .map(|s| s.genetic_weight())
            .collect();
        let table = phenotype.synapse_address_table().unwrap();
        let entry = table
            .iter()
            .find(|r| {
                r.kind == SynapseKindDto::Recurrent
                    && r.sign_policy == SignPolicyDto::Signed
                    && r.genetic_weight_bits != (-0.0_f32).to_bits()
            })
            .unwrap();
        let edit = SynapseWeightEdit {
            index: entry.index,
            old_bits: entry.genetic_weight_bits,
            new_bits: (-0.0_f32).to_bits(),
        };
        let validated = validate_n2048_weight_edits(
            &phenotype,
            &weights,
            &[edit],
            WeightEditScope::RecurrentOnly,
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            validated[entry.index as usize].to_bits(),
            (-0.0_f32).to_bits()
        );
        assert!(!weights_bits_equal(&[-0.0], &[0.0]));
        assert!(matches!(
            validate_n2048_weight_edits(
                &phenotype,
                &weights,
                &[edit],
                WeightEditScope::DecoderAll,
                Default::default(),
            ),
            Err(WeightEditValidationError::OutsideScope(_))
        ));
        assert!(matches!(
            validate_n2048_weight_edits(
                &phenotype,
                &validated,
                &[edit],
                WeightEditScope::RecurrentOnly,
                Default::default(),
            ),
            Err(WeightEditValidationError::InvalidBase)
        ));
        assert!(matches!(
            validate_n2048_weight_edits(
                &phenotype,
                &weights,
                &[edit, edit],
                WeightEditScope::RecurrentOnly,
                Default::default(),
            ),
            Err(WeightEditValidationError::InvalidEdit(_))
        ));
    }
}
