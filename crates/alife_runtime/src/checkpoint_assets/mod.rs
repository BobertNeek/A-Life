//! Shared content-addressed GPU-brain checkpoint assets.
//!
//! Active ticks never call this module. It is the explicit sealed save/restore
//! boundary between portable world persistence and GPU-authoritative state.

mod content_store;
mod durable_manifest;
mod owned_store;
mod phenotype_cache;
mod replay_codec;
mod state_codec;

pub use content_store::{
    merge_gpu_checkpoint_manifest_entries, retain_current_gpu_checkpoint_manifest_entries, ExactPopulationEncoder,
    GpuCheckpointAssetStore,
};
pub use durable_manifest::{
    GpuDurableSaveManifest, GpuExactSave, GpuLoadedSaveManifest, GpuSaveManifestCasOutcome, GpuSaveManifestDigest,
    GpuSleepJournalPublicationReceipt, GpuSleepJournalPublicationTiming, GpuSleepTransactionJournalEntryV2,
    GpuSleepTransactionJournalV2, GpuVerifiedManifestProof, GPU_SLEEP_TRANSACTION_JOURNAL_MAX_ENTRIES,
};
pub use owned_store::{
    initialize_owned_world_asset_root, is_owned_store_directory, materialize_owned_copy_assets, owned_world_asset_root,
    resolve_save_asset_root, MaterializedOwnedCopy,
};
#[cfg(feature = "hot-weight-workbench")]
pub use state_codec::WorkbenchPortableRestoreClosure;
pub use state_codec::{backend_provenance_from_receipt_and_budget, current_backend_provenance};
pub use state_codec::{
    GpuBrainCheckpointWrite, GpuBrainSidecarCapture, GpuCheckpointRestore, GpuDurableFounderWrite,
    GpuExactCheckpointTransactionContextV1, PreparedExactBrainRestore, RestoredGpuBrainCheckpoint,
    RestoredRetainedLearning, RetainedLearningCapture,
};
