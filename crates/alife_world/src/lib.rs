//! Engine-independent world state, perception, action execution, and persistence.

#[macro_use(copy_getters, ref_getters, slice_getters, opt_ref_getters, bail_if)]
extern crate alife_core;

use alife_core::ActionCommand;

pub mod appearance;
pub mod candidate_enumerator;
pub mod care_objects;
pub mod ecology;
pub mod grounded_sensing;
pub mod habitat;
pub mod headless;
pub mod new_game;
pub mod orchard;
pub mod organism;
pub mod persistence;
pub mod persistent_voxel;
pub mod player_interaction;
pub mod presentation;
pub use player_interaction::{PlayerInteractionQueueOutcomeV1, PlayerInteractionV1};
pub mod procedural_chunks;
pub mod speech;
pub mod terrain_surface;
pub mod tracked_objects;

pub use appearance::*;
pub use candidate_enumerator::*;
pub use care_objects::*;
pub use ecology::*;
pub use grounded_sensing::*;
pub use habitat::*;
pub use headless::*;
pub use terrain_surface::{TerrainBinding, TerrainSurface};
mod terrain;
pub use new_game::*;
pub use organism::*;
pub use persistence::*;
pub use persistent_voxel::*;
pub use presentation::*;
pub use procedural_chunks::*;
pub use speech::*;
pub use terrain::{LocomotionLimits, TerrainData, TerrainState, WorldTerrain};
mod island;
mod island_climate;
pub use island::{island_terrain, island_v2_terrain, NURSERY_CENTER};
pub use island_climate::{
    DayPhase, IslandClimate, IslandWater, IslandWeather, ZoneMicroclimate, ISLAND_DAY_TICKS, SILVER_RUN_CROSSING,
    SILVER_RUN_FORD,
};
pub use tracked_objects::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionLegality {
    Legal,
    ImpossibleTarget,
    BlockedByWorldState,
}

pub trait ActionLegalityChecker {
    fn check_action(&self, action: &ActionCommand) -> ActionLegality;
}
pub mod island_dressing;
pub mod sanctuary;
pub mod shaping;
