//! Stable synapse addresses for inspecting immutable genetic weights.
use super::{BrainPhenotype, CompiledSynapseKind, DecoderHeadKind, GeneticWeightSignPolicy};
use crate::{CandidateActionFamily, ContractError, LobeKind, ProjectionType};
use serde::{Deserialize, Serialize};

macro_rules! wire_enum {
    ($name:ident, $native:ident, $($variant:ident),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name { $($variant),+ }
        impl From<$native> for $name {
            fn from(value: $native) -> Self { match value { $($native::$variant => Self::$variant),+ } }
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
wire_enum!(DecoderHeadDto, DecoderHeadKind, ActionCandidate, MemoryContext, SpeechPayload, CognitiveContext);
wire_enum!(SignPolicyDto, GeneticWeightSignPolicy, Signed, StrictNegative, Nonnegative);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynapseKindDto {
    Recurrent,
    Decoder,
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
    pub fn synapse_address_table(&self) -> crate::ContractResult<Vec<SynapseAddressInfo>> {
        self.synapses()
            .iter()
            .enumerate()
            .map(|(index, synapse)| {
                let projection = self
                    .projections()
                    .get(usize::from(synapse.route_index()))
                    .ok_or(ContractError::PhenotypeCompile)?;
                let (kind, decoder) = match synapse.kind() {
                    CompiledSynapseKind::Recurrent => (SynapseKindDto::Recurrent, None),
                    CompiledSynapseKind::Decoder(coordinate) => (SynapseKindDto::Decoder, Some(coordinate)),
                };
                Ok(SynapseAddressInfo {
                    index: u32::try_from(index).map_err(|_| ContractError::PhenotypeCompile)?,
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
                    sign_policy: self.genetic_weight_sign_policy(synapse.kind(), projection.projection_type()).into(),
                    genetic_weight_bits: synapse.genetic_weight().to_bits(),
                    alpha_bits: synapse.alpha().to_bits(),
                })
            })
            .collect()
    }
}

pub fn weights_bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
