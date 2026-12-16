//! Prospective scene preparation, never a biological or reward override.
use super::{FoundationTeacherLesson as Lesson, Result};
use alife_core::{BiochemistryState, OrganismId};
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
    fn from_str(v: &str) -> std::result::Result<Self, Self::Err> {
        match v {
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
    pub(crate) fn validate_lesson(self, l: Option<Lesson>) -> Result<()> {
        super::chk(
            self == Self::NewbornV1 || matches!(l, Some(Lesson::Feeding | Lesson::RelocatedFood)),
            "ordinary healthy food aging requires Feeding or RelocatedFood",
        )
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

fn bio(w: &HeadlessWorld, org: OrganismId) -> Result<&BiochemistryState> {
    Ok(w.organism_registry().get(org).ok_or("food need organism missing")?.biochemistry())
}

fn state(w: &HeadlessWorld, org: OrganismId) -> Result<FoodNeedState> {
    let (b, d) = (&bio(w, org)?.body, &bio(w, org)?.homeostasis.drives);
    Ok(FoodNeedState {
        tick: w.tick().raw(),
        energy: b.energy,
        hunger: d.hunger,
        health: b.health,
        injury: b.injury,
        pain: d.pain,
        sleeping: b.sleeping,
    })
}

pub(super) fn validate_biochemistry(state: &BiochemistryState, msg: &'static str) -> Result<()> {
    let (b, d) = (&state.body, &state.homeostasis.drives);
    let ok = [b.energy, d.hunger, b.health, b.injury, d.pain].iter().all(|v| v.is_finite())
        && !b.sleeping
        && b.health >= 0.95
        && b.injury <= 0.01
        && d.pain <= 0.01
        && b.energy > 0.2
        && b.energy <= 0.9
        && d.hunger >= 0.12;
    super::chk(ok, msg)
}

pub(super) fn advance_healthy_need(w: &mut HeadlessWorld, org: OrganismId) -> Result<()> {
    for _ in 0..2400 {
        let s = bio(w, org)?;
        if s.homeostasis.drives.hunger >= 0.12 && s.body.energy <= 0.9 {
            break;
        }
        w.try_advance_tick()?;
    }
    validate_biochemistry(
        bio(w, org)?,
        "food lesson requires a healthy awake organism with ordinary measurable hunger and reserve headroom",
    )
}

pub(super) fn initialize(
    w: &mut HeadlessWorld,
    condition: FoundationFoodNeedCondition,
) -> Result<FoundationFoodNeedInitialization> {
    let organism = w.organism_entity_ids().first().ok_or("food need organism missing")?.0;
    let before = state(w, organism)?;
    if condition == FoundationFoodNeedCondition::OrdinaryHealthyAgingV1 {
        advance_healthy_need(w, organism)?;
    }
    Ok(FoundationFoodNeedInitialization { condition, organism, before, prepared: state(w, organism)? })
}
