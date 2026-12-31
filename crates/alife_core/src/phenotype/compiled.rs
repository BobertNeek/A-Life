//! Compiled projection, synapse, and neuron-dynamics records.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

use crate::{
    ActivationFunction, ActiveTilePolicy, BiologicalPriority, CandidateActionFamily, ContractError, LobeKind,
    ProjectionType, UpdateCadence,
};

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct NeuronDynamics {
        bias: f32,
        leak: f32,
        activation: ActivationFunction,
        activity_ema_decay: f32,
        metabolic_decay: f32,
        homeostatic_gain: f32,
    } => validate
}

impl NeuronDynamics {
    copy_getters! {
        bias: f32, leak: f32, activation: ActivationFunction,
        activity_ema_decay: f32, metabolic_decay: f32, homeostatic_gain: f32,
    }
    pub(super) fn validate(&self) -> crate::ContractResult<()> {
        crate::reject_if(
            ![self.bias, self.leak, self.activity_ema_decay, self.metabolic_decay, self.homeostatic_gain]
                .into_iter()
                .all(f32::is_finite)
                || !(0.0..=1.0).contains(&self.leak)
                || !(0.0..=1.0).contains(&self.activity_ema_decay)
                || !(0.0..=1.0).contains(&self.metabolic_decay)
                || !(0.0..=2.0).contains(&self.homeostatic_gain),
            ContractError::PhenotypeCompile,
        )
    }
    pub(super) const fn new(
        bias: f32,
        leak: f32,
        activation: ActivationFunction,
        activity_ema_decay: f32,
        metabolic_decay: f32,
        homeostatic_gain: f32,
    ) -> Self {
        Self { bias, leak, activation, activity_ema_decay, metabolic_decay, homeostatic_gain }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DecoderHeadKind {
    ActionCandidate = 1,
    MemoryContext = 2,
    SpeechPayload = 3,
    CognitiveContext = 4,
}

impl DecoderHeadKind {
    pub const fn raw(self) -> u32 {
        self as u32
    }
    pub fn try_from_raw(raw: u32) -> crate::ContractResult<Self> {
        match raw {
            1 => Ok(Self::ActionCandidate),
            2 => Ok(Self::MemoryContext),
            3 => Ok(Self::SpeechPayload),
            4 => Ok(Self::CognitiveContext),
            _ => Err(ContractError::PhenotypeCompile),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecoderSynapseCoordinate {
    head: DecoderHeadKind,
    family: CandidateActionFamily,
    input_lane: u16,
    motor_index: u16,
}

impl DecoderSynapseCoordinate {
    copy_getters! { head: DecoderHeadKind, family: CandidateActionFamily, input_lane: u16, motor_index: u16 }
    pub(super) const fn new(
        head: DecoderHeadKind,
        family: CandidateActionFamily,
        input_lane: u16,
        motor_index: u16,
    ) -> Self {
        Self { head, family, input_lane, motor_index }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompiledSynapseKind {
    Recurrent,
    Decoder(DecoderSynapseCoordinate),
}

impl CompiledSynapseKind {
    pub const RECURRENT_RAW: u32 = 1;
    pub const DECODER_RAW: u32 = 2;
    pub const fn kind_raw(self) -> u32 {
        match self {
            Self::Recurrent => Self::RECURRENT_RAW,
            Self::Decoder(_) => Self::DECODER_RAW,
        }
    }
}

validated_record! {
    #[derive(Debug, Clone, Copy, PartialEq, Serialize)]
    pub struct CompiledSynapse {
        source: u32,
        target: u32,
        genetic_weight: f32,
        alpha: f32,
        route_index: u16,
        receptor_index: u16,
        kind: CompiledSynapseKind,
    } => validate_local
}

impl CompiledSynapse {
    copy_getters! {
        source: u32, target: u32, genetic_weight: f32, alpha: f32,
        route_index: u16, receptor_index: u16, kind: CompiledSynapseKind,
    }
    pub(super) const fn new(
        source: u32,
        target: u32,
        genetic_weight: f32,
        alpha: f32,
        route_index: u16,
        kind: CompiledSynapseKind,
    ) -> Self {
        Self { source, target, genetic_weight, alpha, route_index, receptor_index: 0, kind }
    }
    pub(super) fn set_receptor_index(&mut self, receptor_index: u16) {
        self.receptor_index = receptor_index;
    }
    pub(super) fn set_genetic_weight(&mut self, genetic_weight: f32) {
        self.genetic_weight = genetic_weight;
    }
    pub(super) fn validate_local(&self) -> crate::ContractResult<()> {
        crate::reject_if(
            !self.genetic_weight.is_finite() || !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha),
            ContractError::PhenotypeCompile,
        )
    }
}

validated_record! {
    #[derive(Debug, Clone, PartialEq, Eq, Serialize)]
    pub struct CompiledProjection {
        route_index: u16,
        source_lobe: LobeKind,
        target_lobe: LobeKind,
        projection_type: ProjectionType,
        active_tile_policy: ActiveTilePolicy,
        update_cadence: UpdateCadence,
        priority: BiologicalPriority,
        delay_microsteps: u8,
        synapse_start: u32,
        synapse_len: u32,
        active_tile_count: u32,
    } => validate_local
}

impl CompiledProjection {
    copy_getters! {
        route_index: u16, source_lobe: LobeKind, target_lobe: LobeKind, projection_type: ProjectionType,
        active_tile_policy: ActiveTilePolicy, update_cadence: UpdateCadence, priority: BiologicalPriority,
        delay_microsteps: u8, active_tile_count: u32,
    }
    pub const fn synapse_range(&self) -> (u32, u32) {
        (self.synapse_start, self.synapse_len)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) const fn new(
        route_index: u16,
        source_lobe: LobeKind,
        target_lobe: LobeKind,
        projection_type: ProjectionType,
        active_tile_policy: ActiveTilePolicy,
        update_cadence: UpdateCadence,
        priority: BiologicalPriority,
        delay_microsteps: u8,
        synapse_start: u32,
        synapse_len: u32,
        active_tile_count: u32,
    ) -> Self {
        Self {
            route_index,
            source_lobe,
            target_lobe,
            projection_type,
            active_tile_policy,
            update_cadence,
            priority,
            delay_microsteps,
            synapse_start,
            synapse_len,
            active_tile_count,
        }
    }
    pub(super) fn validate_local(&self) -> crate::ContractResult<()> {
        crate::reject_if(
            self.delay_microsteps != 0 || self.synapse_start.checked_add(self.synapse_len).is_none(),
            ContractError::PhenotypeCompile,
        )
    }
}
