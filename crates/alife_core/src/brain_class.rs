//! Named reference brain classes, compute budgets, and lobe layouts.

use serde::{Deserialize, Serialize};

use crate::{
    require_current_version, BrainClassId, ContractError, LobeKind, LobeLayout, RoutingMatrix, SchemaKind,
    SchemaVersions,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BrainScaleTier {
    Nano512,
    Small1024,
    Standard2048,
    Large4096,
    Cognitive32768,
    Student131k,
    Ascended1M,
    Ascended5M,
    ResearchCustom,
}

impl BrainScaleTier {
    pub const fn neuron_count(self) -> Option<u32> {
        match self {
            Self::Nano512 => Some(512),
            Self::Small1024 => Some(1024),
            Self::Standard2048 => Some(2048),
            Self::Large4096 => Some(4096),
            Self::Cognitive32768 => Some(32_768),
            Self::Student131k => Some(131_072),
            Self::Ascended1M => Some(1_048_576),
            Self::Ascended5M => Some(5_242_880),
            Self::ResearchCustom => None,
        }
    }
    pub const fn default_class_id(self) -> BrainClassId {
        BrainClassId(match self {
            Self::Nano512 => 1,
            Self::Small1024 => 2,
            Self::Standard2048 => 3,
            Self::Large4096 => 4,
            Self::Cognitive32768 => 5,
            Self::Student131k => 6,
            Self::Ascended1M => 7,
            Self::Ascended5M => 8,
            Self::ResearchCustom => 65_535,
        })
    }
    pub const fn is_near_term_gpu_class(self) -> bool {
        matches!(self, Self::Nano512 | Self::Small1024 | Self::Standard2048 | Self::Large4096 | Self::Cognitive32768)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainComputeBudget {
    pub max_active_synapses: u32,
    pub max_active_tiles: u32,
    pub essential_lobes: Vec<LobeKind>,
    pub max_replay_events: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrainClassSpec {
    pub id: BrainClassId,
    pub tier: BrainScaleTier,
    pub neuron_count: u32,
    pub microtile_edge: u32,
    pub supertile_edge: u32,
    pub compute_budget: BrainComputeBudget,
    pub max_active_microtiles: u32,
    pub max_active_synapses: u32,
    pub active_loop_resizing_allowed: bool,
    pub motor_logical_nodes: u32,
    pub motor_physical_stride: u32,
    pub routing_schema_version: u16,
    pub lobe_layout: LobeLayout,
    pub routing_matrix: RoutingMatrix,
}

impl BrainClassSpec {
    pub fn for_tier(tier: BrainScaleTier) -> Self {
        Self::try_for_tier(tier).expect("ResearchCustom requires BrainClassSpec::research_custom")
    }
    pub fn try_for_tier(tier: BrainScaleTier) -> crate::ContractResult<Self> {
        let neuron_count = tier.neuron_count().ok_or(ContractError::MissingCanonicalNeuronCount)?;
        let lobe_layout = LobeLayout::reference_for_neuron_count(neuron_count)?;
        Self::from_parts(
            tier.default_class_id(),
            tier,
            neuron_count,
            BrainComputeBudget::for_tier(tier, neuron_count),
            lobe_layout,
        )
    }
    pub fn research_custom(id: BrainClassId, neuron_count: u32) -> crate::ContractResult<Self> {
        let lobe_layout = LobeLayout::reference_for_neuron_count(neuron_count)?;
        Self::from_parts(
            id,
            BrainScaleTier::ResearchCustom,
            neuron_count,
            BrainComputeBudget::for_custom(neuron_count),
            lobe_layout,
        )
    }
    pub fn validate(&self) -> crate::ContractResult<()> {
        self.id.validate()?;
        bail_if!(self.neuron_count < 512, ContractError::BrainClassTooSmall);
        bail_if!(
            (self.tier.is_near_term_gpu_class() && !self.neuron_count.is_multiple_of(128))
                || self.microtile_edge != 16
                || self.supertile_edge != 128
                || self.max_active_synapses != self.compute_budget.max_active_synapses
                || self.max_active_microtiles != self.compute_budget.max_active_tiles,
            ContractError::BrainClassAlignment
        );
        self.lobe_layout.validate_for_neuron_count(self.neuron_count)?;
        self.routing_matrix.validate_for_layout(&self.lobe_layout)?;
        let motor = self.lobe_layout.region(LobeKind::ActionPlanning).ok_or(ContractError::LobeRangeCoverage)?;
        bail_if!(
            !motor.enabled
                || self.motor_logical_nodes != motor.len
                || self.motor_logical_nodes == 0
                || !self.motor_logical_nodes.is_multiple_of(16)
                || self.motor_physical_stride < self.motor_logical_nodes
                || !self.motor_physical_stride.is_multiple_of(16),
            ContractError::LobeAlignment
        );
        require_current_version(SchemaKind::NeuralProjection, self.routing_schema_version)
    }
    pub fn lobe_by_neuron_index(&self, neuron_index: u32) -> Option<&crate::LobeRegion> {
        self.lobe_layout.lobe_by_neuron_index(neuron_index)
    }
    fn from_parts(
        id: BrainClassId,
        tier: BrainScaleTier,
        neuron_count: u32,
        compute_budget: BrainComputeBudget,
        lobe_layout: LobeLayout,
    ) -> crate::ContractResult<Self> {
        let motor_logical_nodes =
            lobe_layout.region(LobeKind::ActionPlanning).ok_or(ContractError::LobeRangeCoverage)?.len;
        let routing_matrix = RoutingMatrix::canonical_for_layout(&lobe_layout);
        let spec = Self {
            id,
            tier,
            neuron_count,
            microtile_edge: 16,
            supertile_edge: 128,
            max_active_microtiles: compute_budget.max_active_tiles,
            max_active_synapses: compute_budget.max_active_synapses,
            active_loop_resizing_allowed: false,
            motor_logical_nodes,
            motor_physical_stride: padded_motor_stride(motor_logical_nodes),
            routing_schema_version: SchemaVersions::CURRENT.neural_projection.raw(),
            compute_budget,
            lobe_layout,
            routing_matrix,
        };
        spec.validate()?;
        Ok(spec)
    }
}

impl BrainComputeBudget {
    pub fn for_tier(tier: BrainScaleTier, neuron_count: u32) -> Self {
        const CHAIN: [LobeKind; 6] = [
            LobeKind::InteroceptiveMotivational,
            LobeKind::PerceptualIntegration,
            LobeKind::ActionPlanning,
            LobeKind::TemporalPredictive,
            LobeKind::MemoryInterface,
            LobeKind::WorkingContextExecutive,
        ];
        let (max_active_synapses, max_active_tiles, essential_count) = match tier {
            BrainScaleTier::Nano512 => (8_192, 64, 3),
            BrainScaleTier::Small1024 => (16_384, 128, 4),
            BrainScaleTier::Standard2048 => (32_768, 192, 5),
            BrainScaleTier::Large4096 => (65_536, 384, 6),
            BrainScaleTier::Cognitive32768
            | BrainScaleTier::Student131k
            | BrainScaleTier::Ascended1M
            | BrainScaleTier::Ascended5M => {
                (neuron_count.saturating_mul(16), (neuron_count / 32).saturating_mul(3).max(384), 6)
            }
            BrainScaleTier::ResearchCustom => return Self::for_custom(neuron_count),
        };
        Self {
            max_active_synapses,
            max_active_tiles,
            essential_lobes: CHAIN[..essential_count].to_vec(),
            max_replay_events: replay_events_for_neuron_count(neuron_count),
        }
    }
    pub fn for_custom(neuron_count: u32) -> Self {
        Self {
            max_active_synapses: neuron_count.saturating_mul(16),
            max_active_tiles: (neuron_count / 16).max(1),
            essential_lobes: vec![
                LobeKind::InteroceptiveMotivational,
                LobeKind::PerceptualIntegration,
                LobeKind::ActionPlanning,
                LobeKind::FlexibleReserve,
            ],
            max_replay_events: replay_events_for_neuron_count(neuron_count),
        }
    }
}

fn padded_motor_stride(logical_nodes: u32) -> u32 {
    logical_nodes.checked_next_power_of_two().unwrap_or_else(|| logical_nodes.div_ceil(16) * 16).max(16)
}

fn replay_events_for_neuron_count(neuron_count: u32) -> u32 {
    match neuron_count {
        512 => 32,
        1024 => 64,
        2048 => 128,
        4096 => 256,
        _ => (neuron_count / 16).clamp(256, 16_384),
    }
}
