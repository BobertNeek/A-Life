//! Application launch, runtime scheduling, controls, and presentation.
//! Engine-free runtime, persistence, settings, and workbench live in `alife_live_runtime`.

#![recursion_limit = "256"]

pub use alife_live_runtime::*;
pub use alife_live_runtime::{
    action_trace, new_game_lifecycle, player_settings, production_run_mode, production_voxel_frontend,
    speech_presentation,
};
#[cfg(feature = "gpu-runtime")]
pub use alife_live_runtime::{founder_promotion, gpu_live_runtime};
#[cfg(feature = "hot-weight-workbench")]
pub use alife_live_runtime::{generational_survivor, hot_weight_workbench, r86_checkpoint};

#[cfg(feature = "bevy-app")]
mod production_terrain;
#[cfg(feature = "bevy-app")]
pub use production_terrain::TerrainSurfaceRole;

#[cfg(feature = "bevy-app")]
mod terrain_mesh;

#[cfg(feature = "bevy-app")]
mod terrain_materials;
#[cfg(feature = "bevy-app")]
pub use terrain_materials::TerrainMaterialContract;

#[cfg(feature = "bevy-app")]
mod terrain_water;

#[cfg(feature = "bevy-app")]
mod terrain_lighting;
#[cfg(feature = "bevy-app")]
pub use terrain_lighting::ContactShadow;

#[cfg(feature = "bevy-app")]
mod production_voxel_renderer;
#[cfg(feature = "bevy-app")]
pub use production_voxel_renderer::*;

#[cfg(feature = "bevy-app")]
mod production_conversation_lineage_ui;
#[cfg(feature = "bevy-app")]
pub use production_conversation_lineage_ui::*;

#[cfg(feature = "bevy-app")]
mod bevy_entity_map;
#[cfg(feature = "bevy-app")]
pub use bevy_entity_map::BevyEntityMap;

#[cfg(feature = "bevy-app")]
pub mod bevy_shell;

#[cfg(all(test, feature = "production-voxel-frontend"))]
mod production_new_game_tests;

#[cfg(test)]
mod tests;
