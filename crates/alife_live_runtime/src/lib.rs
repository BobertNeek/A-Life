//! Engine-free application launch, live GPU cognition runtime, settings,
//! speech presentation, persistence orchestration, and N2048 workbench.

#![recursion_limit = "256"]

#[macro_use(bail_if)]
extern crate alife_core;

pub(crate) mod prelude {
    pub(crate) use std::path::{Path, PathBuf};

    pub(crate) use alife_core::{
        ActionId, ActionKind, BrainTickStatus, ContractDiagnostic, ContractError, HomeostaticSnapshot,
        NormalizedScalar, OrganismId, PhysicalContactKind, PolicyBackend, ReferenceActionFailure, SleepPhase, Tick,
        Validate, Vec3f, WorldEntityId,
    };
    pub(crate) use alife_world::persistence::{
        AssetManifest, GpuRuntimeActiveProfileCaps, GpuRuntimeAdapterIdentity, GpuRuntimeAuthorityState,
        GpuRuntimeClassBucketAllocation, GpuRuntimeResidencySlots, GpuRuntimeSafeCheckpoint, GpuRuntimeSaveState,
        GpuRuntimeShaderAbiVersions, PersistenceError, PortableSaveFile, RuntimeConfig, FVR06_GPU_RUNTIME_STATE_SCHEMA,
        FVR06_GPU_RUNTIME_STATE_SCHEMA_VERSION,
    };
    pub(crate) use alife_world::{
        CreatureAppearanceGenome, CreatureWorldAnchor, PersistentVoxelProfileId, PersistentVoxelWorldBackend,
        WorldObject, WorldObjectKind,
    };
    pub(crate) use serde::{Deserialize, Serialize};
    pub(crate) use thiserror::Error;
}

pub fn tier_badge(class_id: alife_core::BrainClassId) -> &'static str {
    if class_id == alife_core::BrainCapacityClass::N512_ID {
        "N512"
    } else if class_id == alife_core::BrainCapacityClass::N1024_ID {
        "N1024"
    } else if class_id == alife_core::BrainCapacityClass::N2048_ID {
        "N2048"
    } else if class_id == alife_core::BrainScaleTier::Large4096.default_class_id() {
        "N4096"
    } else {
        "Unknown"
    }
}

pub mod schema;
pub use schema::*;

pub mod production_run_mode;
pub use production_run_mode::*;

pub mod app_shell;
pub use app_shell::*;

pub mod habitat_lab_commands;
pub use habitat_lab_commands::*;

pub mod brain_policy;
pub use brain_policy::*;

pub mod certified_founder;
pub use certified_founder::*;

pub mod app_bundle_ingestion;
pub use app_bundle_ingestion::*;

pub mod visible_world;
pub use visible_world::*;

pub mod creature_visuals;
pub use creature_visuals::*;
pub mod creature_visual_geometry;
pub use creature_visual_geometry::*;

pub mod live_brain_bridge;
pub use live_brain_bridge::*;

#[cfg(feature = "gpu-runtime")]
pub use alife_runtime::{
    initialize_owned_world_asset_root, is_owned_store_directory, materialize_owned_copy_assets,
    merge_gpu_checkpoint_manifest_entries, owned_world_asset_root, resolve_save_asset_root, GpuBrainCheckpointWrite,
    GpuBrainSidecarCapture, GpuCheckpointAssetStore, GpuDurableSaveManifest, GpuLoadedSaveManifest, GpuRuntimeError,
    GpuSaveManifestCasOutcome, GpuSaveManifestDigest, GpuSleepConsolidationDriver, GpuSleepScheduleEvent,
    GpuSleepScheduler, GpuVerifiedManifestProof, MaterializedOwnedCopy, RestoredGpuBrainCheckpoint,
    RestoredRetainedLearning, RetainedLearningCapture,
};

#[cfg(feature = "gpu-runtime")]
pub mod founder_promotion;

pub mod runtime_prereq_diagnostics;
pub use runtime_prereq_diagnostics::*;

pub mod environment_launcher;
pub use environment_launcher::*;

pub mod production_voxel_frontend;
pub use production_voxel_frontend::*;

pub mod player_settings;
pub use player_settings::*;

pub mod speech_presentation;

pub mod new_game_lifecycle;
pub use new_game_lifecycle::*;

pub mod action_trace;

pub mod runtime_playback;
pub use runtime_playback::RuntimePlaybackState;

pub mod double_buffered_scheduler;
pub use double_buffered_scheduler::*;

pub mod production_assets;
pub use production_assets::*;

pub mod gpu_authority_telemetry;
pub use gpu_authority_telemetry::*;

#[cfg(feature = "gpu-runtime")]
pub mod gpu_live_runtime;
#[cfg(feature = "gpu-runtime")]
pub use gpu_live_runtime::*;

#[doc(hidden)]
pub mod test_fixtures;

#[cfg(feature = "hot-weight-workbench")]
pub mod generational_survivor;
#[cfg(feature = "hot-weight-workbench")]
pub mod hot_weight_workbench;
#[cfg(feature = "hot-weight-workbench")]
pub mod r86_checkpoint;

pub type AppResult<T> = Result<T, GameAppShellError>;
