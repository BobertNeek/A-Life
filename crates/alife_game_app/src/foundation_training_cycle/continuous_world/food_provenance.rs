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

pub(super) const SCOPE: &str = "Exact-target nourishing meals only; last observed acquisition linked through contiguous captured ownership, including same-tick Eat acquire-and-first-bite (acquisition_to_meal_ticks is 0 on simultaneous acquire-and-bite; protocol single_eat_acquire_first_bite_v1). Cue emission is not hearing; addressed teacher food/eat tokens are not target-grounded. Prior session assistance is temporal association, not causal attribution. History survives PPO windows and same-entity regrowth, but starts unknown before this collector session/restart; no-observed assistance is not independence. Tick ranges end at meal outcome; categories include captured bootstrap unless explicitly trained.";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation_training::food_outcome::FoodOwnershipSnapshot;
    use alife_core::{OrganismId, Tick, WorldEntityId};

    #[test]
    fn same_tick_eat_acquire_and_bite_records_zero_tick_eat_provenance_and_preserves_multi_bite_link() {
        let (org, target) = (OrganismId(1), WorldEntityId(2));
        let unheld = Some(FoodOwnershipSnapshot { owner: None, consumed: false });
        let held = Some(FoodOwnershipSnapshot { owner: Some(org), consumed: false });
        let consumed = Some(FoodOwnershipSnapshot { owner: None, consumed: true });

        // Single-bite simultaneous acquire + consume.
        let mut single = FoodMealProvenance::default();
        let link = single
            .observe(
                FoodOutcomeObservation {
                    organism: org,
                    target,
                    decision_tick: Tick(10),
                    outcome_tick: Tick(11),
                    before: unheld,
                    after: consumed,
                },
                FoodOutcomeEvents { acquisition: Some(FoodAcquisitionKind::Eat), nourished: true },
                None,
            )
            .expect("single-step Eat must produce meal provenance");
        let mut summary = MealProvenanceSummary::default();
        summary.observe(link);
        assert_eq!(summary.eat_acquired.meals, 1);
        assert_eq!(summary.grab_acquired.meals, 0);
        assert_eq!(summary.eat_acquired.acquisition_to_meal_ticks.min, Some(0));
        assert_eq!(summary.eat_acquired.acquisition_to_meal_ticks.max, Some(0));

        // Multi-bite Eat: bite 1 acquires+nourishes at tick 21, bite 2 nourishes at tick 22 linked to tick 21.
        let mut multi = FoodMealProvenance::default();
        let m1 = multi
            .observe(
                FoodOutcomeObservation {
                    organism: org,
                    target,
                    decision_tick: Tick(20),
                    outcome_tick: Tick(21),
                    before: unheld,
                    after: held,
                },
                FoodOutcomeEvents { acquisition: Some(FoodAcquisitionKind::Eat), nourished: true },
                None,
            )
            .unwrap();
        let m2 = multi
            .observe(
                FoodOutcomeObservation {
                    organism: org,
                    target,
                    decision_tick: Tick(21),
                    outcome_tick: Tick(22),
                    before: held,
                    after: consumed,
                },
                FoodOutcomeEvents { acquisition: None, nourished: true },
                None,
            )
            .unwrap();
        let mut multi_sum = MealProvenanceSummary::default();
        multi_sum.observe(m1);
        multi_sum.observe(m2);
        assert_eq!(multi_sum.eat_acquired.meals, 2);
        assert_eq!(multi_sum.eat_acquired.acquisition_to_meal_ticks.min, Some(0));
        assert_eq!(multi_sum.eat_acquired.acquisition_to_meal_ticks.max, Some(1));
    }
}
