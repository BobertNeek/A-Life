//! Application launch, runtime scheduling, controls, and presentation.
//! The default build is headless; Bevy and GPU support are feature-gated.

#![recursion_limit = "256"]

#[cfg(feature = "cpu-training")]
mod foundation_cpu_care;
#[cfg(feature = "cpu-training")]
pub use foundation_cpu_care::*;

mod prelude {
    pub(crate) use std::path::{Path, PathBuf};

    pub(crate) use alife_core::{
        ActionId, ActionKind, BrainTickStatus, ContractDiagnostic, HomeostaticSnapshot, NormalizedScalar, OrganismId,
        PhysicalContactKind, PolicyBackend, ReferenceActionFailure, ScaffoldContractError, SleepPhase, Tick, Validate,
        Vec3f, WorldEntityId,
    };
    pub(crate) use alife_world::persistence::{
        AssetManifest, GpuRuntimeActiveProfileCaps, GpuRuntimeAdapterIdentity, GpuRuntimeAuthorityState,
        GpuRuntimeClassBucketAllocation, GpuRuntimeResidencySlots, GpuRuntimeSafeCheckpoint, GpuRuntimeSaveState,
        GpuRuntimeShaderAbiVersions, PersistenceError, PortableSaveFile, RuntimeConfig, WorldObjectSaveState,
        FVR06_GPU_RUNTIME_STATE_SCHEMA, FVR06_GPU_RUNTIME_STATE_SCHEMA_VERSION,
    };
    pub(crate) use alife_world::{
        CreatureAppearanceGenome, CreatureWorldAnchor, PersistentVoxelProfileId, PersistentVoxelWorldBackend,
        WorldObjectKind,
    };
    pub(crate) use serde::{Deserialize, Serialize};
    pub(crate) use thiserror::Error;
}

mod schema;
pub use schema::*;

mod production_run_mode;
pub use production_run_mode::*;

mod app_shell;
pub use app_shell::*;

mod habitat_lab_commands;
pub use habitat_lab_commands::*;

mod brain_policy;
pub use brain_policy::*;

mod certified_founder;
pub use certified_founder::*;

mod app_bundle_ingestion;
pub use app_bundle_ingestion::*;

mod visible_world;
pub use visible_world::*;

mod creature_visuals;
pub use creature_visuals::*;
mod creature_visual_geometry;
pub use creature_visual_geometry::*;

mod live_brain_bridge;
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
mod founder_import;
#[cfg(feature = "gpu-runtime")]
mod founder_promotion;
#[cfg(feature = "gpu-runtime")]
pub use founder_import::*;
#[cfg(feature = "gpu-tests")]
pub use founder_promotion::create_breeding_fixture;
#[cfg(feature = "hot-weight-workbench")]
pub use founder_promotion::diagnose_recovery_sleep;
#[cfg(feature = "gpu-runtime")]
pub use founder_promotion::{inspect_breeding_save, promote_saved_adult};

mod runtime_prereq_diagnostics;
pub use runtime_prereq_diagnostics::*;

mod environment_launcher;
pub use environment_launcher::*;

mod production_voxel_frontend;
pub use production_voxel_frontend::*;

mod player_settings;
pub use player_settings::*;

pub(crate) mod speech_presentation;

#[cfg(feature = "foundation-training")]
mod foundation_acquisition_rehearsal;
#[cfg(feature = "foundation-training")]
pub use foundation_acquisition_rehearsal::FoundationAcquisitionRehearsalReceipt;
#[cfg(feature = "foundation-training")]
mod foundation_archived_success_replay;
#[cfg(feature = "foundation-training")]
pub use foundation_archived_success_replay::{
    inspect_archived_successes, inspect_foundation_checkpoint, ArchivedSuccessEntry, ArchivedSuccessInspection,
    ArchivedSuccessManifest, ArchivedSuccessReplayReceipt, FoundationCheckpointFileDigest,
    FoundationCheckpointInspection,
};
#[cfg(feature = "foundation-training")]
mod foundation_critic_correction;
#[cfg(feature = "foundation-training")]
mod foundation_grab_food;
#[cfg(feature = "foundation-training")]
mod foundation_training;
#[cfg(feature = "foundation-training")]
mod foundation_training_cycle;
#[cfg(feature = "foundation-training")]
pub use foundation_grab_food::{FoundationCurriculumRewardRow, FoundationGrabAcquisition, FoundationGrabFoodSetup};
#[cfg(feature = "foundation-training")]
mod foundation_training_output;
#[cfg(feature = "foundation-training")]
mod foundation_training_warmup;
mod new_game_lifecycle;
#[cfg(feature = "foundation-training")]
pub use foundation_training::*;
#[cfg(feature = "foundation-training")]
pub use foundation_training_cycle::*;
#[cfg(feature = "foundation-training")]
pub use foundation_training_warmup::*;
pub use new_game_lifecycle::*;

mod curated_founder_reset;
pub use curated_founder_reset::*;

mod curated_founder_materializer;

#[cfg(feature = "gpu-runtime")]
mod curated_founder_staging;

#[cfg(feature = "bevy-app")]
mod production_terrain;
#[cfg(feature = "bevy-app")]
pub use production_terrain::{
    Fvr11ProductionTerrainLayer, Fvr11ProductionTerrainSceneResource, Fvr11TerrainSurfaceRole,
    FVR11_PRODUCTION_TERRAIN_VISUAL_VERSION,
};

#[cfg(feature = "bevy-app")]
mod terrain_mesh;

#[cfg(feature = "bevy-app")]
mod terrain_materials;
#[cfg(feature = "bevy-app")]
pub use terrain_materials::Fvr11ProductionTerrainMaterialContract;

#[cfg(feature = "bevy-app")]
mod terrain_water;

#[cfg(feature = "bevy-app")]
mod terrain_dressing;

#[cfg(feature = "bevy-app")]
mod terrain_lighting;
#[cfg(feature = "bevy-app")]
pub use terrain_lighting::{Fvr11ProductionContactShadow, Fvr11ProductionTerrainLightingMarker};

#[cfg(feature = "bevy-app")]
mod action_trace;
#[cfg(feature = "bevy-app")]
mod production_voxel_renderer;
#[cfg(feature = "bevy-app")]
pub use production_voxel_renderer::*;

#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
mod production_conversation_lineage_ui;
#[cfg(all(feature = "bevy-app", feature = "gpu-runtime"))]
pub use production_conversation_lineage_ui::*;

mod runtime_playback;
pub use runtime_playback::RuntimePlaybackState;

mod double_buffered_scheduler;
pub use double_buffered_scheduler::*;

mod production_assets;
pub use production_assets::*;

mod gpu_authority_telemetry;
pub use gpu_authority_telemetry::*;

#[cfg(feature = "gpu-runtime")]
mod gpu_live_runtime;
#[cfg(feature = "gpu-runtime")]
pub use gpu_live_runtime::*;

#[cfg(feature = "world-epoch")]
pub mod world_epoch;

#[cfg(feature = "gpu-runtime")]
mod gpu_evidence;
#[cfg(feature = "gpu-runtime")]
pub use gpu_evidence::*;

#[cfg(feature = "bevy-app")]
mod bevy_entity_map;
#[cfg(feature = "bevy-app")]
pub use bevy_entity_map::BevyEntityMap;

#[cfg(feature = "bevy-app")]
pub mod bevy_shell;

#[cfg(test)]
mod tests;

#[cfg(feature = "foundation-training")]
mod critic_qualification;
#[cfg(feature = "foundation-training")]
pub use critic_qualification::{evaluate_critic_capture, run_critic_gradient_regression, run_critic_qualification};
#[cfg(feature = "foundation-training")]
pub mod generational_survivor;
#[cfg(feature = "foundation-training")]
pub mod simulator_rehearsal;

#[cfg(feature = "hot-weight-workbench")]
pub mod arch_mutation_experiment;
#[cfg(feature = "hot-weight-workbench")]
pub mod hot_weight_workbench;
