//! Physical examples within shared categories. These recipes are construction
//! data, never semantic labels or desirability scores supplied to the brain.
use crate::{GroundedPhysicalProperties, HeadlessWorld, WorldEditorSpawnSpec, WorldObjectKind};
use alife_core::{ScaffoldContractError, Vec3f, WorldEntityId};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FoodVariety {
    Root,
    Fruit,
    Seed,
    LanternPear,
    Sunberry,
    SunFig,
    GoldenPeach,
    HoneyMelon,
    SweetRoot,
    LotusBulb,
    MeadowSeed,
    HearthAcorn,
    PineNut,
    GoldenChantrelle,
    SalveMoss,
    AlpineStarBerry,
    VenomPuffShroom,
    SpoiledFood,
}

pub(crate) struct FoodRecipe {
    pub nutrition: f32,
    pub warmth: f32,
    pub recovery: f32,
    pub discomfort: f32,
    pub fresh_ticks: u64,
    pub bites: u8,
    color: [f32; 3],
    shape: [f32; 3],
    chemical: [f32; 3],
}

impl FoodVariety {
    pub const ISLAND: [Self; 14] = [
        Self::LanternPear,
        Self::Sunberry,
        Self::SunFig,
        Self::GoldenPeach,
        Self::HoneyMelon,
        Self::SweetRoot,
        Self::LotusBulb,
        Self::MeadowSeed,
        Self::HearthAcorn,
        Self::PineNut,
        Self::GoldenChantrelle,
        Self::SalveMoss,
        Self::AlpineStarBerry,
        Self::VenomPuffShroom,
    ];

    pub const fn from_seed(seed: u64) -> Self {
        match seed % 3 {
            0 => Self::Root,
            1 => Self::Fruit,
            _ => Self::Seed,
        }
    }
    pub const fn nutrition(self) -> f32 {
        self.recipe().nutrition
    }

    pub(crate) const fn island_recipe(self) -> Self {
        match self {
            Self::Root => Self::SweetRoot,
            Self::Fruit => Self::LanternPear,
            Self::Seed => Self::MeadowSeed,
            variety => variety,
        }
    }

    pub(crate) const fn recipe(self) -> FoodRecipe {
        let (nutrition, warmth, recovery, discomfort, days, bites, color, shape, chemical) =
            match self {
                Self::Root => (
                    0.65,
                    0.,
                    0.,
                    0.,
                    4,
                    1,
                    [0.95, 0.38, 0.08],
                    [0.45, 0.9, 0.45],
                    [0.8, 0.25, 0.35],
                ),
                Self::Fruit => (
                    0.45,
                    0.,
                    0.,
                    0.,
                    4,
                    1,
                    [0.85, 0.12, 0.08],
                    [0.85, 0.8, 0.85],
                    [0.85, 0.65, 0.8],
                ),
                Self::Seed => (
                    0.85,
                    0.,
                    0.,
                    0.,
                    16,
                    1,
                    [0.65, 0.5, 0.22],
                    [0.55, 0.35, 0.45],
                    [0.75, 0.1, 0.15],
                ),
                Self::LanternPear => (
                    0.55,
                    0.045,
                    0.,
                    0.,
                    4,
                    1,
                    [0.93, 0.74, 0.19],
                    [0.72, 0.94, 0.70],
                    [0.85, 0.60, 0.74],
                ),
                Self::Sunberry => (
                    0.35,
                    0.,
                    0.,
                    0.,
                    3,
                    1,
                    [0.78, 0.14, 0.21],
                    [0.85, 0.50, 0.72],
                    [0.73, 0.46, 0.65],
                ),
                Self::SunFig => (
                    0.70,
                    0.,
                    0.,
                    0.,
                    3,
                    1,
                    [0.55, 0.30, 0.44],
                    [0.63, 0.90, 0.65],
                    [0.92, 0.48, 0.77],
                ),
                Self::GoldenPeach => (
                    0.60,
                    -0.045,
                    0.,
                    0.,
                    3,
                    1,
                    [0.99, 0.54, 0.28],
                    [0.80, 0.67, 0.81],
                    [0.82, 0.74, 0.65],
                ),
                Self::HoneyMelon => (
                    0.85,
                    0.,
                    0.,
                    0.,
                    5,
                    3,
                    [0.87, 0.66, 0.25],
                    [1., 0.72, 0.85],
                    [0.79, 0.51, 0.63],
                ),
                Self::SweetRoot => (
                    0.65,
                    0.,
                    0.,
                    0.,
                    8,
                    1,
                    [0.95, 0.38, 0.08],
                    [0.45, 0.9, 0.45],
                    [0.8, 0.25, 0.35],
                ),
                Self::LotusBulb => (
                    0.50,
                    0.,
                    0.,
                    0.,
                    5,
                    1,
                    [0.92, 0.87, 0.68],
                    [0.49, 0.54, 0.93],
                    [0.44, 0.68, 0.31],
                ),
                Self::MeadowSeed => (
                    0.85,
                    0.,
                    0.,
                    0.,
                    16,
                    1,
                    [0.65, 0.5, 0.22],
                    [0.55, 0.35, 0.45],
                    [0.75, 0.1, 0.15],
                ),
                Self::HearthAcorn => (
                    0.80,
                    0.035,
                    0.,
                    0.,
                    16,
                    1,
                    [0.66, 0.38, 0.19],
                    [0.56, 0.66, 0.56],
                    [0.73, 0.22, 0.39],
                ),
                Self::PineNut => (
                    0.80,
                    0.035,
                    0.,
                    0.,
                    16,
                    1,
                    [0.79, 0.62, 0.37],
                    [0.34, 0.53, 0.43],
                    [0.68, 0.24, 0.28],
                ),
                Self::GoldenChantrelle => (
                    0.50,
                    0.,
                    0.,
                    0.,
                    4,
                    1,
                    [0.95, 0.64, 0.16],
                    [0.74, 0.68, 0.64],
                    [0.55, 0.59, 0.50],
                ),
                Self::SalveMoss => (
                    0.15,
                    0.,
                    0.12,
                    0.,
                    8,
                    1,
                    [0.46, 0.72, 0.53],
                    [0.92, 0.25, 0.65],
                    [0.39, 0.45, 0.25],
                ),
                Self::AlpineStarBerry => (
                    0.60,
                    0.16,
                    0.,
                    0.,
                    6,
                    1,
                    [0.46, 0.66, 0.92],
                    [0.61, 0.61, 0.61],
                    [0.77, 0.55, 0.72],
                ),
                Self::VenomPuffShroom => (
                    0.15,
                    0.,
                    0.,
                    0.08,
                    4,
                    1,
                    [0.54, 0.32, 0.65],
                    [0.48, 0.94, 0.48],
                    [0.22, 0.84, 0.10],
                ),
                Self::SpoiledFood => (
                    0.15,
                    0.,
                    0.,
                    0.06,
                    1,
                    1,
                    [0.44, 0.40, 0.31],
                    [0.67, 0.29, 0.67],
                    [0.12, 0.91, 0.07],
                ),
            };
        FoodRecipe {
            nutrition,
            warmth,
            recovery,
            discomfort,
            fresh_ticks: days * crate::ISLAND_DAY_TICKS / 2,
            bites,
            color,
            shape,
            chemical,
        }
    }
    pub fn physical(self, mut physical: GroundedPhysicalProperties) -> GroundedPhysicalProperties {
        let variation = (physical.color[0] - 0.5) * 0.08;
        let FoodRecipe {
            color,
            shape,
            chemical,
            ..
        } = self.recipe();
        physical.color = color.map(|v: f32| (v + variation).clamp(0.0, 1.0));
        physical.shape = shape;
        physical.material = [0.35, 0.15, 0.65];
        physical.chemical = chemical;
        physical
    }
}

impl HeadlessWorld {
    /// A planted harvest and a direct offering use the same existing physical food recipes.
    pub fn spawn_player_food(
        &mut self,
        position: Vec3f,
        variety: FoodVariety,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        let variety = if self.island_climate().is_some() {
            variety.island_recipe()
        } else {
            variety
        };
        let label = (0..=self.object_count())
            .map(|suffix| format!("player-food-t{}-{suffix}", self.tick().raw()))
            .find(|label| self.entity_id(label).is_none())
            .ok_or(ScaffoldContractError::InvalidId)?;
        let id = self.editor_spawn_object(WorldEditorSpawnSpec {
            label,
            kind: WorldObjectKind::Food,
            organism_id: None,
            position,
            nutrition: variety.nutrition(),
            radius: if variety == FoodVariety::HoneyMelon {
                0.67
            } else {
                0.5
            },
            hazard_pain: variety.recipe().discomfort,
            token_id: None,
        })?;
        self.set_food_variety(id, variety)?;
        Ok(id)
    }

    /// Saved objects keep the resulting values; loading never reruns recipes.
    pub fn set_food_variety(
        &mut self,
        id: WorldEntityId,
        variety: FoodVariety,
    ) -> Result<(), ScaffoldContractError> {
        let object = self.entity(id).ok_or(ScaffoldContractError::InvalidId)?;
        if object.kind != WorldObjectKind::Food || object.consumed || object.carried_by.is_some() {
            return Err(ScaffoldContractError::InvalidActionDecision);
        }
        let physical = variety.physical(object.grounded_physical);
        self.set_grounded_physical_properties(id, physical)?;
        self.set_food_recipe_nutrition(id, variety.nutrition())?;
        self.record_island_food(id, variety);
        Ok(())
    }

    pub fn spawn_toy(
        &mut self,
        label: &str,
        position: Vec3f,
        movable: bool,
    ) -> Result<WorldEntityId, ScaffoldContractError> {
        self.editor_spawn_object(WorldEditorSpawnSpec {
            label: label.into(),
            kind: if movable {
                WorldObjectKind::Ball
            } else {
                WorldObjectKind::ActivityToy
            },
            organism_id: None,
            position,
            nutrition: 0.0,
            hazard_pain: 0.0,
            radius: if movable { 0.3 } else { 0.5 },
            token_id: None,
        })
    }
}
