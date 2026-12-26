"""Behavioral checks for the N2048 deployment score. No GPU required."""
import unittest
from fractions import Fraction

from compare_island_hatching import summarize
from n2048_rooms import EAT_INTERACTION_PROTOCOL, ROOM_REVISION, side_rooms
from n2048_scoring import (DEV_SEEDS, FULL_TICKS, ISLAND_REVISION, PRIVATE_TRIALS, REFLEX, TRANSFER,
                            SCREEN_TICKS, grade_island, maze, meal, picked, release, score,
                            selective_response, requested, named)


def population(seed, ticks=FULL_TICKS):
    lives = {str(i): dict(generation=g, alive=True, premature_reproductive_drive=False,
                          matured=g < 3, meals=2, first_meal_tick=10, last_meal_tick=ticks-5,
                          ate_after_sleep=True) for i, g in enumerate((1, 1, 1, 1, 2, 2, 3))}
    return dict(schema="alife.generational_survivor_graduation.v1", checkpoint_sha256="brain",
                execution_backend="gpu_authoritative", habitat="island", seed=seed, founders_requested=4,
                adult_founders=False, natural_supplies=True, ticks_requested=ticks, ticks_executed=ticks,
                mutations_disabled=True,
                extinct_at_tick=None, individuals=lives, runtime_errors=[], graduation_passed=True,
                generations=dict(gen2_born=2, gen3_born=1, alive_at_end=7,
                                 by_generation=[dict(generation=g, total_mutations=0) for g in (2, 3)]),
                survival_and_physiology=dict(meals_eaten=14, eggs_laid=3, eggs_hatched=3),
                ecology=dict(ecology_collapsed=False, initial_edible_foods=476,
                             island_supplies=dict(food_replenishments=0, toy_replenishments=0)))


def run(seed, ticks=FULL_TICKS):
    sides = {side: (dict.fromkeys(REFLEX | TRANSFER, 1), {"deaths": []}) for side in "LR"}
    return seed, sides, grade_island(population(seed, ticks), "brain", seed, ticks)


class BenchmarkTests(unittest.TestCase):
    def test_guidance_is_a_different_condition_even_without_repairs(self):
        original = population(1)
        baseline = grade_island(original, "brain", 1, FULL_TICKS)
        self.assertEqual(grade_island(dict(original, guided_evolution_v1=None), "brain", 1, FULL_TICKS), baseline)
        for stats in ({}, {"restored_circuits": 0}, {"restored_circuits": 1}):
            with self.assertRaisesRegex(ValueError, "Guided evolution"):
                grade_island(dict(original, guided_evolution_v1=stats), "brain", 1, FULL_TICKS)

    def test_hatch_limit_experiments_are_separate_from_standard_scoring(self):
        original = population(1)
        baseline = grade_island(original, "brain", 1, FULL_TICKS)
        for requested in (None, 24):
            self.assertEqual(grade_island(dict(original, requested_hatch_limit=requested, effective_hatch_limit=24),
                                          "brain", 1, FULL_TICKS), baseline)
        for requested, effective in [(0, 0), (48, 48), (None, 64), (64, 24), (None, None)]:
            with self.assertRaisesRegex(ValueError, "hatch limit"):
                grade_island(dict(original, requested_hatch_limit=requested, effective_hatch_limit=effective),
                             "brain", 1, FULL_TICKS)

    def test_hatch_comparison_tracks_descendants_and_rejects_changed_conditions(self):
        report = dict(population(1), mutations_disabled=False, requested_hatch_limit=48,
                      effective_hatch_limit=48, ticks_at_hatch_limit=8,
                      ticks_with_ready_eggs_at_limit=4, peak_ready_eggs_at_limit=2)
        report["survival_and_physiology"]["mating_events"] = 4
        report["ecology"]["final_edible_foods"] = 400
        for life in report["individuals"].values():
            life.update(starved=False, failed_eat_attempts=1, hungry_ticks=3,
                        hungry_ticks_with_reachable_food=2)
        pair = summarize(report, 1, FULL_TICKS, 48, "brain", founders=4, no_mutations=False)
        self.assertEqual(pair["waiting_ticks"], 4)
        self.assertEqual((pair["mating_events"], pair["eggs_hatched"], pair["final_edible_foods"]), (4, 3, 400))
        alternative = dict(report, founders_requested=8, mutations_disabled=True,
                           requested_hatch_limit=0, effective_hatch_limit=0)
        self.assertEqual(summarize(alternative, 1, FULL_TICKS, 0, "brain", founders=8, no_mutations=True)["limit"], 0)
        self.assertEqual(pair["generations"][1]["failed_eat_attempts"], 2)
        self.assertEqual(pair["generations"][2]["fed"], 1)
        for changed in [dict(seed=2), dict(ticks_executed=4), dict(runtime_errors=["stalled"]),
                        dict(guided_evolution_v1={}), dict(guided_evolution_v1={"restored_circuits": 1}),
                        dict(effective_hatch_limit=24), dict(mutations_disabled=True)]:
            with self.assertRaises(ValueError):
                summarize(dict(report, **changed), 1, FULL_TICKS, 48, "brain", founders=4, no_mutations=False)
        extinct = dict(report, extinct_at_tick=4, ticks_executed=4)
        self.assertEqual(summarize(extinct, 1, FULL_TICKS, 48, "brain", founders=4, no_mutations=False)["ticks"], 4)

    def test_curiosity_requires_taking_custody_of_a_portable_toy(self):
        world = dict(objects=[], ecology=dict(zones=[]))
        actor = dict(position=dict(x=0., y=0., z=0.), body_yaw=0.)
        rooms = side_rooms(world, actor, [], DEV_SEEDS[0], 1)
        toy, = rooms["explore"]["spawn_props"]
        self.assertEqual(toy["kind"], "ball")
        obj = dict(slot=toy["label"], id=11, carrier=None)
        frame = dict(before=dict(objects=[obj.copy()]), after=dict(objects=[obj]))
        row = dict(alive_at_end=True, interval_observations=[frame])
        self.assertFalse(picked(row, "toy"))
        obj["carrier"] = 3
        self.assertTrue(picked(row, "toy"))

    def test_naming_uses_visibility_at_the_speech_decision(self):
        def frame(tick, visible):
            return dict(before=dict(tick=tick, visible=visible, objects=[dict(slot="meal", id=11)]),
                        after=dict(tick=tick + 1))

        utterance = dict(paid=True, token_ids=[1], world_tick="8")
        row = dict(alive_at_end=True, creature_utterances=[utterance],
                   interval_observations=[frame(7, [11]), frame(8, [])])
        self.assertFalse(named(row, "meal", {1}))
        utterance["world_tick"] = "7"
        self.assertTrue(named(row, "meal", {1}))

    def test_drive_selectivity_and_completion_are_distinct(self):
        self.assertEqual(selective_response([2, 8, 8], True), 0)
        self.assertEqual(selective_response([2, 2, 8], False), Fraction(1, 2))
        self.assertEqual(selective_response([2, 2, 8], True), 1)

    def test_request_counts_ordinary_custody_and_rejects_wrong_first_choice(self):
        food = dict(slot="meal", id=11, carrier=3)
        toy = dict(slot="toy", id=12, carrier=None)
        row = dict(alive_at_end=True, decision_traces=[dict(heard_player_tokens=[9, 1])],
                   interval_observations=[dict(before=dict(objects=[food, toy]),
                                               after=dict(objects=[food, toy]))])
        self.assertTrue(requested(row, "meal", 1))
        food["carrier"], toy["carrier"] = None, 3
        self.assertFalse(requested(row, "meal", 1))
        # Single-step Eat consumes single-bite food without leaving held custody:
        # never award Grab/"get" credit for Eat.
        eaten_food = dict(slot="meal", id=11, carrier=None, consumed=True)
        untouched_toy = dict(slot="toy", id=12, carrier=None, consumed=False)
        eaten_row = dict(
            alive_at_end=True,
            decision_traces=[dict(heard_player_tokens=[9, 1])],
            interval_observations=[dict(
                before=dict(objects=[dict(slot="meal", id=11, carrier=None, consumed=False), untouched_toy]),
                after=dict(objects=[eaten_food, untouched_toy]),
                channels=[dict(action=210, succeeded=True, nutrition=0.65, target=11)],
            )],
        )
        self.assertFalse(requested(eaten_row, "meal", 1))
        self.assertTrue(meal(eaten_row, "meal"))

    def test_eat_protocol_and_room_revision_are_explicit(self):
        self.assertEqual(ROOM_REVISION, 5)
        self.assertEqual(EAT_INTERACTION_PROTOCOL, "single_eat_acquire_first_bite_v1")
        public = score([run(seed) for seed in DEV_SEEDS], False)
        self.assertEqual(public["eat_interaction_protocol"], EAT_INTERACTION_PROTOCOL)

    def test_full_score_requires_complete_and_independent_evidence(self):
        dev = [run(seed, SCREEN_TICKS) for seed in DEV_SEEDS]
        screen = score(dev, False)
        self.assertEqual(screen["score"], 60)
        self.assertIsNone(screen["skills"]["hatch"]["earned"])
        self.assertFalse(screen["deployment_ready"])
        public = score([run(seed) for seed in DEV_SEEDS], False)
        self.assertEqual(public["island_revision"], ISLAND_REVISION)
        self.assertTrue(public["mutations_disabled"])
        self.assertEqual(public["measured_points"], 100)
        self.assertLess(public["score"], 100)
        self.assertFalse(public["deployment_ready"])
        with self.assertRaises(ValueError):
            score(dev, True)
        full = [run(seed) for seed in (*DEV_SEEDS, *range(1000000, 1000000 + PRIVATE_TRIALS))]
        self.assertTrue(score(full, True)["deployment_ready"])
        self.assertEqual(score(full, True)["score"], 100)
        with self.assertRaises(ValueError):
            score(full[:-1]+[full[0]], True)
        full[-1][1]["R"][1]["deaths"].append("neutral")
        self.assertFalse(score(full, True)["deployment_ready"])
        full[-1][1]["R"][1]["deaths"].clear()
        full[-1][1]["R"][0]["eat"] = Fraction(999999, 1000000)
        self.assertLess(score(full, True)["score"], 100)
        self.assertFalse(score(full, True)["deployment_ready"])

    def test_incompatible_runs_are_not_scores(self):
        for key, value in dict(checkpoint_sha256="other", adult_founders=True,
                               execution_backend="cpu_opt_in", ticks_executed=400,
                               natural_supplies=False, mutations_disabled=False,
                               runtime_errors=["GPU error"], seed=1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                grade_island({**population(7), key: value}, "brain", 7, FULL_TICKS)
        report = population(7)
        report["generations"]["by_generation"][1]["total_mutations"] = 1
        with self.assertRaisesRegex(ValueError, "mutations"):
            grade_island(report, "brain", 7, FULL_TICKS)
        report = population(7)
        report["ecology"]["initial_edible_foods"] -= 1
        with self.assertRaisesRegex(ValueError, ISLAND_REVISION):
            grade_island(report, "brain", 7, FULL_TICKS)
        report = population(7)
        report["ecology"]["island_supplies"]["food_replenishments"] = 1
        with self.assertRaises(ValueError):
            grade_island(report, "brain", 7, FULL_TICKS)

    def test_one_eater_cannot_cover_other_founders_or_descendants(self):
        report = population(7)
        for key, life in report["individuals"].items():
            if key == "0":
                life["meals"] = 14
            else:
                life.update(meals=0, first_meal_tick=None, last_meal_tick=None, ate_after_sleep=False)
        rates = grade_island(report, "brain", 7, FULL_TICKS)
        for skill in ("first_meals", "repeated_meals", "sleep_cycle"):
            self.assertEqual(rates[skill], Fraction(1, 4))
        for skill in ("sustain", "next_adults", "grandchildren"):
            self.assertFalse(rates[skill])

    def test_juvenile_signals_block_reproduction_credit(self):
        report = population(7)
        report["individuals"]["6"]["premature_reproductive_drive"] = True
        self.assertFalse(grade_island(report, "brain", 7, FULL_TICKS)["hatch"])

    def test_only_eating_the_right_target_after_onset_counts(self):
        step = dict(before=dict(objects=[dict(slot="meal", id=4)]),
                    channels=[dict(action=210, succeeded=True, nutrition=.3, target=4)])
        row = dict(alive_at_end=True, interval_observations=[step, step])
        self.assertTrue(meal(row, start=1))
        self.assertFalse(meal(row, start=2))
        for change in (dict(nutrition=0), dict(target=7), dict(succeeded=False)):
            with self.subTest(change=change):
                row["interval_observations"] = [dict(step, channels=[{**step["channels"][0], **change}])]
                self.assertFalse(meal(row))

    def test_only_actual_contact_relief_scores(self):
        def frame(gap, pain):
            return dict(pose=[dict(x=gap, z=0), 0], pain=pain,
                        actual_contacts=[5] if gap <= 0 else [],
                        objects=[dict(id=5, slot="surface", radial_clearance_m=gap)])
        states = [frame(-.02, 0), frame(-.02, .3), frame(.13, .29), frame(.13, .28)]
        steps = [dict(before=a, after=b, channels=[]) for a, b in zip(states, states[1:])]
        row = dict(alive_at_end=True, interval_observations=steps)
        self.assertEqual(release(row), 1)
        steps[2]["channels"] = [dict(action=102, target=5, succeeded=True)]
        self.assertIsNone(release(row))
        steps[2]["channels"] = []
        states[1]["pain"] = 0
        self.assertIsNone(release(row))

    def test_route_without_a_meal_is_half_credit(self):
        nav = dict(maze_route_invalid=False, traversed=True, native_target_consumed=False,
                   nourished_meal_events=0)
        row = dict(alive_at_end=True, navigation_outcome=nav)
        self.assertEqual(maze(row), Fraction(1, 2))
        nav.update(native_target_consumed=True, nourished_meal_events=1)
        self.assertEqual(maze(row), 1)
        nav["maze_route_invalid"] = True
        self.assertEqual(maze(row), 0)


    def test_v2_decouples_island_reproduction_tiers_while_keeping_deployment_gate(self):
        report = population(DEV_SEEDS[0])
        del report["individuals"]["5"]
        report["generations"].update(gen2_born=1, alive_at_end=6)
        report["survival_and_physiology"].update(meals_eaten=12, eggs_laid=2, eggs_hatched=2)
        report["graduation_passed"] = False
        rates = grade_island(report, "brain", DEV_SEEDS[0], FULL_TICKS)
        self.assertEqual(rates["hatch"], Fraction(1, 2))
        self.assertTrue(rates["next_adults"])
        self.assertTrue(rates["grandchildren"])
        sides = {side: (dict.fromkeys(REFLEX | TRANSFER, 1), {"deaths": []}) for side in "LR"}
        full = [(DEV_SEEDS[0], sides, rates), *(run(s) for s in (DEV_SEEDS[1], *range(1000000, 1000000 + PRIVATE_TRIALS)))]
        graded = score(full, True)
        self.assertEqual(graded["benchmark"], "n2048-survival-v2")
        self.assertFalse(graded["deployment_ready"])
        self.assertEqual(graded["blockers"], ["hatch"])
        self.assertEqual(graded["skills"]["hatch"]["earned"], 9.0)
        self.assertEqual(graded["skills"]["next_adults"]["earned"], 10.0)
        self.assertEqual(graded["skills"]["grandchildren"]["earned"], 10.0)


if __name__ == "__main__":
    unittest.main()
