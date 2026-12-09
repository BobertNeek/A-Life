//! Prospective scene preparation, never a biological or reward override.
use super::{FoundationTeacherLesson, Result};
use alife_core::OrganismId;
use alife_world::HeadlessWorld;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundationFoodNeedCondition {
    #[default]
    NewbornV1,
    OrdinaryHealthyAgingV1,
}

impl std::str::FromStr for FoundationFoodNeedCondition {
    type Err = &'static str;
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "newborn_v1" => Ok(Self::NewbornV1),
            "ordinary_healthy_aging_v1" => Ok(Self::OrdinaryHealthyAgingV1),
            _ => Err("food need condition must be newborn_v1 or ordinary_healthy_aging_v1"),
        }
    }
}

impl FoundationFoodNeedCondition {
    #[cfg(feature = "cpu-training")]
    pub(crate) fn is_newborn(&self) -> bool {
        *self == Self::NewbornV1
    }
    pub(crate) fn validate_lesson(self, lesson: Option<FoundationTeacherLesson>) -> Result<()> {
        if self != Self::NewbornV1
            && !matches!(
                lesson,
                Some(FoundationTeacherLesson::Feeding | FoundationTeacherLesson::RelocatedFood)
            )
        {
            return Err("ordinary healthy food aging requires Feeding or RelocatedFood".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoundationFoodNeedInitialization {
    pub condition: FoundationFoodNeedCondition,
    pub organism: OrganismId,
    pub before: FoodNeedState,
    pub prepared: FoodNeedState,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoodNeedState {
    pub tick: u64,
    pub energy: f32,
    pub hunger: f32,
    pub health: f32,
    pub injury: f32,
    pub pain: f32,
    pub sleeping: bool,
}

fn state(world: &HeadlessWorld, organism: OrganismId) -> Result<FoodNeedState> {
    let bio = world
        .organism_registry()
        .get(organism)
        .ok_or("food need organism missing")?
        .biochemistry();
    Ok(FoodNeedState {
        tick: world.tick().raw(),
        energy: bio.body.energy,
        hunger: bio.homeostasis.drives.hunger,
        health: bio.body.health,
        injury: bio.body.injury,
        pain: bio.homeostasis.drives.pain,
        sleeping: bio.body.sleeping,
    })
}

/// Shared with held/reachable setup: same ordinary ticks and admission bounds.
pub(super) fn advance_healthy_need(world: &mut HeadlessWorld, organism: OrganismId) -> Result<()> {
    for _ in 0..2400 {
        let current = state(world, organism)?;
        if current.hunger >= 0.12 && current.energy <= 0.9 {
            break;
        }
        world.try_advance_tick()?;
    }
    let current = state(world, organism)?;
    validate_ready(&current)
}

fn validate_ready(current: &FoodNeedState) -> Result<()> {
    if [
        current.energy,
        current.hunger,
        current.health,
        current.injury,
        current.pain,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || current.sleeping
        || current.health < 0.95
        || current.injury > 0.01
        || current.pain > 0.01
        || current.energy <= 0.2
        || current.energy > 0.9
        || current.hunger < 0.12
    {
        return Err("food lesson requires a healthy awake organism with ordinary measurable hunger and reserve headroom".into());
    }
    Ok(())
}

pub(super) fn initialize(
    world: &mut HeadlessWorld,
    condition: FoundationFoodNeedCondition,
) -> Result<FoundationFoodNeedInitialization> {
    let organism = world
        .organism_entity_ids()
        .first()
        .ok_or("food need organism missing")?
        .0;
    let before = state(world, organism)?;
    if condition == FoundationFoodNeedCondition::OrdinaryHealthyAgingV1 {
        advance_healthy_need(world, organism)?;
    }
    Ok(FoundationFoodNeedInitialization {
        condition,
        organism,
        before,
        prepared: state(world, organism)?,
    })
}
