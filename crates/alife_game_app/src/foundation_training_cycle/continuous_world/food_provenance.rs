//! Passive, session-local acquisition/meal associations; never causal attribution.
use crate::foundation_training::food_outcome::{
    FoodAcquisitionKind, FoodOutcomeEvents, FoodOutcomeObservation,
};

#[derive(Default)]
pub(super) struct FoodMealProvenance {
    last_reposition: Option<u64>,
    last_cue_emission: Option<u64>,
    last_outcome: Option<u64>,
    acquisition: Option<(FoodAcquisitionKind, u64, bool)>,
}

#[derive(Clone, Copy)]
pub(super) struct MealLink {
    acquisition: Option<(FoodAcquisitionKind, u64, bool)>,
    outcome_tick: u64,
    cue_emission: Option<u64>,
    food_token_heard: Option<u64>,
    target_reposition: Option<u64>,
}

impl FoodMealProvenance {
    pub fn repositioned(&mut self, tick: u64) {
        self.last_reposition = Some(tick);
    }

    pub fn cue_emitted(&mut self, tick: u64) {
        self.last_cue_emission = Some(tick);
    }

    pub fn observe(
        &mut self,
        observation: FoodOutcomeObservation,
        events: FoodOutcomeEvents,
        last_food_token_heard: Option<u64>,
    ) -> Option<MealLink> {
        // Do not link through a release, missing ownership or unobserved gap.
        // PPO window boundaries themselves do not reset any history.
        if observation.held_before() != Some(true)
            || self.last_outcome != Some(observation.decision_tick.raw())
        {
            self.acquisition = None;
        }
        let assisted = self.last_reposition.is_some()
            || self.last_cue_emission.is_some()
            || last_food_token_heard.is_some();
        if let Some(kind) = events.acquisition {
            self.acquisition = Some((kind, observation.outcome_tick.raw(), assisted));
        }
        let meal = events.nourished.then_some(MealLink {
            acquisition: self.acquisition,
            outcome_tick: observation.outcome_tick.raw(),
            cue_emission: self.last_cue_emission,
            food_token_heard: last_food_token_heard,
            target_reposition: self.last_reposition,
        });
        if observation
            .after
            .is_none_or(|food| food.consumed || food.owner != Some(observation.organism))
        {
            self.acquisition = None;
        }
        self.last_outcome = Some(observation.outcome_tick.raw());
        // Placement and cue history deliberately survive consumption/regrowth:
        // the same entity can regrow at its earlier assisted position.
        meal
    }
}

#[derive(Default, serde::Serialize)]
struct TickRange {
    count: u64,
    min: Option<u64>,
    max: Option<u64>,
}

impl TickRange {
    fn observe(&mut self, ticks: u64) {
        self.count += 1;
        self.min = Some(self.min.map_or(ticks, |old| old.min(ticks)));
        self.max = Some(self.max.map_or(ticks, |old| old.max(ticks)));
    }
}

#[derive(Default, serde::Serialize)]
struct MealAssociations {
    meals: u64,
    with_prior_session_cue_emission: u64,
    with_prior_session_food_token_heard: u64,
    with_prior_session_target_reposition: u64,
    with_no_observed_session_assistance: u64,
    with_observed_assistance_before_acquisition: u64,
    acquisition_to_meal_ticks: TickRange,
    cue_emission_to_meal_ticks: TickRange,
    food_token_heard_to_meal_ticks: TickRange,
    target_reposition_to_meal_ticks: TickRange,
}

/// Three fixed categories, not a per-meal archive. Counts can overlap within a
/// category; no absence of observed session assistance proves independence.
#[derive(Default, serde::Serialize)]
pub(super) struct MealProvenanceSummary {
    eat_acquired: MealAssociations,
    grab_acquired: MealAssociations,
    acquisition_unobserved: MealAssociations,
}

impl MealProvenanceSummary {
    pub fn observe(&mut self, meal: MealLink) {
        let counts = match meal.acquisition.map(|(kind, _, _)| kind) {
            Some(FoodAcquisitionKind::Eat) => &mut self.eat_acquired,
            Some(FoodAcquisitionKind::Grab) => &mut self.grab_acquired,
            None => &mut self.acquisition_unobserved,
        };
        counts.meals += 1;
        if let Some((_, tick, assisted)) = meal.acquisition {
            counts
                .acquisition_to_meal_ticks
                .observe(meal.outcome_tick - tick);
            counts.with_observed_assistance_before_acquisition += u64::from(assisted);
        }
        for (tick, count, range) in [
            (
                meal.cue_emission,
                &mut counts.with_prior_session_cue_emission,
                &mut counts.cue_emission_to_meal_ticks,
            ),
            (
                meal.food_token_heard,
                &mut counts.with_prior_session_food_token_heard,
                &mut counts.food_token_heard_to_meal_ticks,
            ),
            (
                meal.target_reposition,
                &mut counts.with_prior_session_target_reposition,
                &mut counts.target_reposition_to_meal_ticks,
            ),
        ] {
            if let Some(tick) = tick {
                *count += 1;
                range.observe(meal.outcome_tick - tick);
            }
        }
        if meal.cue_emission.is_none()
            && meal.food_token_heard.is_none()
            && meal.target_reposition.is_none()
        {
            counts.with_no_observed_session_assistance += 1;
        }
    }

    pub fn rows(rows: &[(usize, MealLink)], trained_rows: usize) -> Self {
        let mut summary = Self::default();
        for (_, meal) in rows.iter().filter(|(row, _)| *row < trained_rows) {
            summary.observe(*meal);
        }
        summary
    }
}

pub(super) const SCOPE: &str = "Exact-target nourishing meals only; last observed acquisition linked through contiguous captured ownership, including Eat pickup. Cue emission is not hearing; addressed teacher food/eat tokens are not target-grounded. Prior session assistance is temporal association, not causal attribution. History survives PPO windows and same-entity regrowth, but starts unknown before this collector session/restart; no-observed assistance is not independence. Tick ranges end at meal outcome; categories include captured bootstrap unless explicitly trained.";
