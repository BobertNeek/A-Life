//! Immutable production phenotype compilation records.

use serde::{Deserialize, Serialize};

mod abi_validation;
mod allocation;
mod budgets;
mod capacity;
mod compiled;
mod compiler;
mod construction;
mod decoder;
mod encoder;
pub(crate) mod experimental_sensor_anchor;
mod genetic_sign;
mod inputs;
mod io_compile;
mod layout_compile;
mod learning;
mod live_policy;
mod memory_channel;
mod migration;
mod n512_founder_projection;
mod persistent_address;
mod record;
#[cfg(feature = "n4096-selective-plasticity")]
pub mod selective_plasticity;
mod topology_compile;
mod weight_edits;

pub use crate::evidence_digest::PhenotypeEvidenceManifest;
pub use allocation::RecurrentExpression;
pub use budgets::{CompiledBudgets, GlobalPhenotypeBudgetReceipt, RouteBudgetReceipt};
pub use capacity::{BrainCapacityClass, BrainExecutionBudget, REQUIRED_GPU_FEATURE_MASK};
pub use compiled::{
    CompiledProjection, CompiledSynapse, CompiledSynapseKind, DecoderHeadKind, DecoderSynapseCoordinate, NeuronDynamics,
};
pub use compiler::PhenotypeCompiler;
pub use decoder::{
    AuxiliaryDecoderPlan, CandidateDecoderFamilyPlan, CandidateDecoderPlan, FACTORIZED_MOTOR_CHANNEL_COUNT,
};
pub use encoder::{SensorEncoderAssignment, SensorEncoderPlan, SensorEncoderSourceGroup};
pub use genetic_sign::GeneticWeightSignPolicy;
pub use inputs::{FoundationWeightApplication, PhenotypeCompilerInputs};
pub use learning::{PlasticityReceptorPlan, ReplayCapturePlan, SleepConsolidationPlan, MAX_REPLAY_CAPTURE_SYNAPSES};
pub use live_policy::{validate_weight_only_policy_successor, N2048LivePolicyProvenanceV1, N2048LivePolicyTransition};
pub use memory_channel::MemoryChannelPlan;
pub use migration::{N4096ResearchLayoutV1, PhenotypeGrowthMigration, PhenotypeGrowthReceipt};
pub use n512_founder_projection::{N512FounderFoundationProjection, N512FounderProjectionReceipt, N512FrozenAbiRecipe};
pub use persistent_address::{
    PersistentAddressMap, PersistentDecoderAddress, PersistentDecoderAddressEntry, PersistentNeuronAddress,
    PersistentNeuronAddressEntry, PersistentProjectionAddress, PersistentProjectionAddressEntry,
    PersistentProjectionRole, PersistentSynapseAddress, PersistentSynapseAddressEntry,
};
pub use record::{BrainPhenotype, CognitiveArchitecturePlan};

/// Stable content hash of one compiled brain phenotype.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhenotypeHash(pub [u64; 4]);

pub use weight_edits::{
    validate_n2048_weight_edits, weights_bits_equal, CandidateActionFamilyDto, DecoderHeadDto, LobeKindDto,
    ProjectionTypeDto, SignPolicyDto, SynapseAddressInfo, SynapseKindDto, SynapseWeightEdit, WeightEditGuardrails,
    WeightEditScope, WeightEditValidationError,
};
