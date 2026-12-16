//! Passive, session-local acquisition/meal associations; never causal attribution.
use crate::foundation_training::food_outcome::{FoodAcquisitionKind, FoodOutcomeEvents, FoodOutcomeObservation};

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
        obs: FoodOutcomeObservation,
        ev: FoodOutcomeEvents,
        heard: Option<u64>,
    ) -> Option<MealLink> {
        if obs.held_before() != Some(true) || self.last_outcome != Some(obs.decision_tick.raw()) {
            self.acquisition = None;
        }
        let assisted = self.last_reposition.is_some() || self.last_cue_emission.is_some() || heard.is_some();
        if let Some(kind) = ev.acquisition {
            self.acquisition = Some((kind, obs.outcome_tick.raw(), assisted));
        }
        let meal = ev.nourished.then_some(MealLink {
            acquisition: self.acquisition,
            outcome_tick: obs.outcome_tick.raw(),
            cue_emission: self.last_cue_emission,
            food_token_heard: heard,
            target_reposition: self.last_reposition,
        });
        if obs.after.is_none_or(|f| f.consumed || f.owner != Some(obs.organism)) {
            self.acquisition = None;
        }
        self.last_outcome = Some(obs.outcome_tick.raw());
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
    fn observe(&mut self, t: u64) {
        self.count += 1;
        self.min = Some(self.min.map_or(t, |o| o.min(t)));
        self.max = Some(self.max.map_or(t, |o| o.max(t)));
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

#[derive(Default, serde::Serialize)]
pub(super) struct MealProvenanceSummary {
    eat_acquired: MealAssociations,
    grab_acquired: MealAssociations,
    acquisition_unobserved: MealAssociations,
}

impl MealProvenanceSummary {
    pub fn observe(&mut self, m: MealLink) {
        let c = match m.acquisition.map(|(k, _, _)| k) {
            Some(FoodAcquisitionKind::Eat) => &mut self.eat_acquired,
            Some(FoodAcquisitionKind::Grab) => &mut self.grab_acquired,
            None => &mut self.acquisition_unobserved,
        };
        c.meals += 1;
        if let Some((_, t, assisted)) = m.acquisition {
            c.acquisition_to_meal_ticks.observe(m.outcome_tick - t);
            c.with_observed_assistance_before_acquisition += u64::from(assisted);
        }
        let mut hit = false;
        for (tick, cnt, rng) in [
            (m.cue_emission, &mut c.with_prior_session_cue_emission, &mut c.cue_emission_to_meal_ticks),
            (m.food_token_heard, &mut c.with_prior_session_food_token_heard, &mut c.food_token_heard_to_meal_ticks),
            (m.target_reposition, &mut c.with_prior_session_target_reposition, &mut c.target_reposition_to_meal_ticks),
        ] {
            if let Some(t) = tick {
                hit = true;
                *cnt += 1;
                rng.observe(m.outcome_tick - t);
            }
        }
        c.with_no_observed_session_assistance += u64::from(!hit);
    }

    pub fn rows(rows: &[(usize, MealLink)], trained: usize) -> Self {
        let mut s = Self::default();
        for &(_, m) in rows.iter().filter(|(r, _)| *r < trained) {
            s.observe(m);
        }
        s
    }
}

pub(super) const SCOPE: &str = "Exact-target nourishing meals only; last observed acquisition linked through contiguous captured ownership, including Eat pickup. Cue emission is not hearing; addressed teacher food/eat tokens are not target-grounded. Prior session assistance is temporal association, not causal attribution. History survives PPO windows and same-entity regrowth, but starts unknown before this collector session/restart; no-observed assistance is not independence. Tick ranges end at meal outcome; categories include captured bootstrap unless explicitly trained.";
