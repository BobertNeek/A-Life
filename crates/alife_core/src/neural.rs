//! Core neural activation and routing reference types.

use serde::{Deserialize, Serialize};

use crate::dendritic::{apply_dendritic_conjunctions, DendriticBranchSet, DendriticWorkReceipt};
use crate::{
    validate_finite, BrainClassId, BrainClassSpec, LobeKind, ProjectionType, ScaffoldContractError, Tick,
    WeightSplitContract,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionRoutingRef {
    pub source_lobe: LobeKind,
    pub target_lobe: LobeKind,
    pub projection_type: ProjectionType,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationFunction {
    Identity = 0,
    Relu = 1,
    Tanh = 2,
    Logistic = 3,
}

impl ActivationFunction {
    pub const fn raw(self) -> u8 {
        self as u8
    }
    pub fn try_from_raw(raw: u8) -> Result<Self, ScaffoldContractError> {
        match raw {
            0 => Ok(Self::Identity),
            1 => Ok(Self::Relu),
            2 => Ok(Self::Tanh),
            3 => Ok(Self::Logistic),
            _ => Err(ScaffoldContractError::PhenotypeCompile),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralUpdateMetadata {
    pub tick: Tick,
    pub max_active_synapses: u32,
    pub max_active_tiles: u32,
    pub overflow_events: u64,
    pub range_rejections: u64,
    pub nan_rejections: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuNeuralState {
    pub brain_class_id: BrainClassId,
    pub neuron_count: u32,
    pub activations: Vec<f32>,
    pub previous_activations: Vec<f32>,
    pub accumulators: Vec<f32>,
    pub dendritic_branches: DendriticBranchSet,
    pub weight_split: WeightSplitContract,
    pub update_metadata: NeuralUpdateMetadata,
}

impl CpuNeuralState {
    pub fn for_brain_class(spec: &BrainClassSpec) -> Result<Self, ScaffoldContractError> {
        spec.validate()?;
        let n = spec.neuron_count as usize;
        Ok(Self {
            brain_class_id: spec.id,
            neuron_count: spec.neuron_count,
            activations: vec![0.0; n],
            previous_activations: vec![0.0; n],
            accumulators: vec![0.0; n],
            dendritic_branches: DendriticBranchSet::default(),
            weight_split: WeightSplitContract::for_brain_class(
                spec.id,
                spec.max_active_synapses,
                spec.max_active_microtiles,
                1,
            )?,
            update_metadata: NeuralUpdateMetadata {
                tick: Tick::ZERO,
                max_active_synapses: spec.max_active_synapses,
                max_active_tiles: spec.max_active_microtiles,
                overflow_events: 0,
                range_rejections: 0,
                nan_rejections: 0,
            },
        })
    }
    fn validate_shape(&self) -> Result<(), ScaffoldContractError> {
        let expected = self.neuron_count as usize;
        if self.activations.len() != expected
            || self.previous_activations.len() != expected
            || self.accumulators.len() != expected
        {
            return Err(ScaffoldContractError::InvalidSparseProjectionSchema);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeuralActivationConfig {
    pub function: ActivationFunction,
    pub clamp_min: f32,
    pub clamp_max: f32,
    pub clear_accumulators: bool,
}

impl NeuralActivationConfig {
    pub const fn reference() -> Self {
        Self { function: ActivationFunction::Tanh, clamp_min: -1.0, clamp_max: 1.0, clear_accumulators: true }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NeuralUpdateReport {
    pub range_rejections: u32,
    pub dendritic_work: DendriticWorkReceipt,
}

pub fn finalize_cpu_activations(
    state: &mut CpuNeuralState,
    config: NeuralActivationConfig,
) -> Result<NeuralUpdateReport, ScaffoldContractError> {
    state.validate_shape()?;
    validate_finite(config.clamp_min)?;
    validate_finite(config.clamp_max)?;
    if config.clamp_min > config.clamp_max {
        return Err(ScaffoldContractError::ScalarOutOfRange);
    }
    state.previous_activations.clone_from(&state.activations);
    let dendritic_work =
        apply_dendritic_conjunctions(&state.activations, &mut state.accumulators, &state.dendritic_branches)?;
    let mut report = NeuralUpdateReport { dendritic_work, ..Default::default() };
    for (activation, accumulator) in state.activations.iter_mut().zip(&mut state.accumulators) {
        let raw = validate_finite(*accumulator)?;
        let activated = match config.function {
            ActivationFunction::Identity => raw,
            ActivationFunction::Relu => raw.max(0.0),
            ActivationFunction::Tanh => raw.tanh(),
            ActivationFunction::Logistic => 1.0 / (1.0 + (-raw).exp()),
        };
        let clamped = validate_finite(activated)?.clamp(config.clamp_min, config.clamp_max);
        if clamped != activated {
            report.range_rejections = report.range_rejections.saturating_add(1);
        }
        *activation = clamped;
        if config.clear_accumulators {
            *accumulator = 0.0;
        }
    }
    state.update_metadata.range_rejections =
        state.update_metadata.range_rejections.saturating_add(u64::from(report.range_rejections));
    Ok(report)
}
