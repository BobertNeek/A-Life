//! Shared GPU-authoritative brain runtime boundary.

pub mod canonical_preparation;
mod checkpoint_assets;
mod session;
mod sleep_scheduler;

pub use checkpoint_assets::{
    backend_provenance_from_receipt_and_budget, current_backend_provenance, initialize_owned_world_asset_root,
    is_owned_store_directory, materialize_owned_copy_assets, merge_gpu_checkpoint_manifest_entries,
    owned_world_asset_root, resolve_save_asset_root, retain_current_gpu_checkpoint_manifest_entries,
    ExactPopulationEncoder, GpuBrainCheckpointWrite, GpuBrainSidecarCapture, GpuCheckpointAssetStore,
    GpuCheckpointRestore, GpuDurableFounderWrite, GpuDurableSaveManifest, GpuExactCheckpointTransactionContextV1,
    GpuExactSave, GpuLoadedSaveManifest, GpuSaveManifestCasOutcome, GpuSaveManifestDigest,
    GpuSleepJournalPublicationReceipt, GpuSleepJournalPublicationTiming, GpuSleepTransactionJournalEntryV2,
    GpuSleepTransactionJournalV2, GpuVerifiedManifestProof, MaterializedOwnedCopy, PreparedExactBrainRestore,
    RestoredGpuBrainCheckpoint, RestoredRetainedLearning, RetainedLearningCapture,
    GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES,
};
pub use session::*;
pub use sleep_scheduler::*;

/// Only an entirely encoded and validated population can report a refusal.
/// No replacement or publication permit escapes on that branch.
pub enum ExactPopulationEncoding {
    Encoded(Box<alife_world::persistence::PortableSaveFile>),
    NewAssetStageFull(std::io::Error),
}

#[derive(Debug, thiserror::Error)]
pub enum GpuRuntimeError {
    #[error("persistence/config error: {0}")]
    Persistence(#[from] alife_world::persistence::PersistenceError),
    #[error("core contract error: {0}")]
    Core(#[from] alife_core::ContractError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("GPU checkpoint manifest compare-and-swap conflict: expected {expected}, found {actual}")]
    GpuCheckpointManifestConflict { expected: String, actual: String },
    #[error(
        "GPU checkpoint authority generation {committed_generation} committed but post-commit validation failed; last known-good generation was {last_known_good_generation}: {message}"
    )]
    GpuCheckpointAuthorityPostCommitValidation {
        committed_generation: u64,
        last_known_good_generation: u64,
        /// True only after verifying the previous pointer's contents and
        /// generation, or durable absence for a new destination.
        rollback_verified: bool,
        message: String,
    },
    #[error("invalid GPU checkpoint boundary: {message}")]
    InvalidProductionFrontend { message: String },
}

type GameAppShellError = GpuRuntimeError;

macro_rules! bail_if {
    ($cond:expr, $err:expr $(,)?) => {
        if $cond {
            return Err(($err).into());
        }
    };
}
pub(crate) use bail_if;

pub(crate) fn invalid(msg: impl Into<String>) -> GameAppShellError {
    GameAppShellError::InvalidProductionFrontend { message: msg.into() }
}

#[cfg(feature = "hot-weight-workbench")]
pub use checkpoint_assets::WorkbenchPortableRestoreClosure;
