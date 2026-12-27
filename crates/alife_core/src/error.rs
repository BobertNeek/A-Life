//! Validation and execution errors.

use thiserror::Error;

use crate::SchemaKind;

// Declaration order is the serialized DiagnosticCode discriminant.
macro_rules! contract_errors {
    ($($name:ident $({ $($field:ident: $ty:ty),+ })? => $message:literal,)*) => {
        #[derive(Debug, Error, PartialEq, Eq)]
        pub enum ScaffoldContractError {
            $(#[error($message)] $name $({ $($field: $ty),+ })?,)*
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
        pub enum DiagnosticCode {
            $($name,)*
        }

        impl ScaffoldContractError {
            pub(crate) const fn diagnostic_code(&self) -> DiagnosticCode {
                match self {
                    $(Self::$name { .. } => DiagnosticCode::$name,)*
                }
            }
        }
    };
}

contract_errors! {
    BrainClassTooSmall => "brain class must contain at least 512 neurons",
    BrainClassAlignment => "GPU brain classes must align neuron count to 128",
    LobeTotalMismatch => "lobe layout total does not match brain neuron count",
    LobeAlignment => "lobe starts and lengths must align to 16",
    LobeRangeCoverage => "lobe layout has a gap, overlap, or out-of-order enabled range",
    RoutingReferencesDisabledLobe => "routing mask references a missing or disabled lobe",
    RoutingDuplicateMask => "routing mask duplicates an existing source-target projection",
    MissingCanonicalNeuronCount => "requested brain tier has no canonical neuron count",
    InvalidId => "ID value zero is reserved as invalid",
    UnknownBrainClass => "brain class ID is not registered",
    NonFiniteFloat => "float value must be finite",
    ScalarOutOfRange => "scalar value is outside its allowed range",
    DenseAlphaRequiresOptIn => "dense alpha storage requires an explicit debug/reference opt-in",
    LamarckianInheritanceRequiresOptIn => "lifetime weight inheritance requires explicit Lamarckian opt-in",
    InvalidGeneticBounds => "diploid locus bounds or blend weights are invalid",
    IncompatibleGeneticClass => "parental foundation families or brain classes are incompatible",
    MutationOverflow => "mutation exceeds the configured bounds",
    NonMonotonicTick => "tick value moved backward",
    InvalidBounds => "axis-aligned bounds are invalid",
    MissingPhaseData => "required phase data is missing",
    UnorderedExperiencePhase => "experience phases were recorded out of causal order",
    MismatchedCreatureId => "experience phases reference different creatures",
    InvalidActionDecision => "action decision is internally inconsistent",
    OutOfRangeDriveHormone => "drive or hormone value is outside its allowed range",
    IncompatibleAbi { kind: SchemaKind, expected: u16, actual: u16 } => "incompatible {kind:?} version: expected {expected}, got {actual}",
    PackedLogSchemaMismatch { expected: u16, actual: u16 } => "packed log schema mismatch: expected {expected}, got {actual}",
    PackedLogSideBufferOverflow => "packed log side buffer capacity exceeded",
    PackedLogFrameCapacityExceeded => "packed log frame capacity exceeded",
    TopologyCapacityExceeded => "topological map bounded storage capacity exceeded",
    InvalidSparseProjectionSchema => "sparse projection schema is invalid",
    UnsupportedSparseTileFormat => "sparse tile format is unsupported by the CPU reference",
    BackendParity => "backend parity check failed",
    InvalidPerceptionFrame => "perception frame failed identity, timing, bounds, or digest validation",
    InvalidActionCandidate => "action candidate failed index, family, feature, target, or duration validation",
    InvalidDecisionEvidence => "decision evidence does not bind to the selected candidate and command",
    EvidenceKindMismatch => "requested evidence accessor does not match the recorded policy kind",
    PhenotypeCompile => "phenotype compilation failed",
    UnsupportedProductionBrainClass => "brain class is unavailable for production neural execution",
    GpuLayoutMismatch => "GPU buffer layout does not match the compiled phenotype",
    SensorProfileMismatch => "sensor profile does not match the compiled phenotype or perception",
    TrackedObjectIdentityExhausted => "tracked-object identity space is exhausted",
    InvalidMemoryQuery => "candidate-conditioned memory query or retrieval context is invalid",
    MemoryModeConflict => "legacy diagnostic memory and candidate-conditioned memory cannot share one bank",
    MemoryReplayRejected => "sealed episodic sequence was already observed or is not strictly newer",
    MemoryCompactionConflict => "memory compaction cycle, policy, generation, or digest conflicts with active state",
    BrainOwnershipMismatch => "brain handle or evidence belongs to a different organism",
    LearningEvidenceMismatch => "sealed outcome credit does not match the installed neural decision evidence",
    LearningReplayRejected => "sealed outcome credit sequence was already applied or is not strictly newer",
    ConsolidationGenerationMismatch => "sleep consolidation generation does not match the installed GPU brain slot",
    BrainActivityPolicyMismatch => "brain activity policy, fixed-point cost, or pressure mismatch",
    BrainActivitySequenceMismatch => "brain activity pressure, throttle, or work sequence mismatch",
    BrainAtpExhausted => "brain ATP is insufficient for the completed neural dispatch",
    GpuTimestampQueryUnavailable => "required GPU timestamp queries are unavailable",
    NeuralBackendUnavailable => "the GPU-authoritative neural backend is unavailable",
    PhenotypeGenomeMismatch => "stored phenotype differs from the inherited genome's expression",
}
