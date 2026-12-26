"""Protocol and reporting checks that do not require a GPU."""
from collections import Counter
import unittest

import run_r86_care_lesson as care


class CareProtocol(unittest.TestCase):
    def test_design_matches_controls_and_balances_first_layout(self):
        rows = list(care.design("protocol-test", 8))
        self.assertEqual(len(rows), 16 * len(care.ARMS))
        seeds = {row["seed"] for row in rows}
        self.assertEqual(len(seeds), 16)
        for seed in seeds:
            matched = {r["arm"]: r for r in rows if r["seed"] == seed}
            self.assertEqual(set(matched), set(care.ARMS))
            self.assertEqual(len({(r["safe"], r["first"], r["start_red"]) for r in matched.values()}), 1)
            self.assertEqual(matched["lesson"]["feedback"], matched["lesson"]["safe"])
            self.assertNotEqual(matched["reversed"]["feedback"], matched["lesson"]["safe"])
        for color in ("red", "blue"):
            trials = [r for r in rows if r["arm"] == "lesson" and r["safe"] == color]
            self.assertEqual(sorted(r["first"] for r in trials), list(range(8)))
            self.assertEqual(Counter(r["start_red"] for r in trials), {True: 4, False: 4})

    @staticmethod
    def example():
        def choice(layout, hue):
            return dict(context=layout, choice=hue, safe=hue == "red", both_at_start=hue is not None,
                        variety="Sunberry", safe_positive=True, safe_spawned_first=False)
        return [
            dict(seed=42, safe="red", arm=arm, outcomes=[
                choice(3, "red" if arm == "lesson" else "blue"),
                choice(4, "other" if arm == "lesson" else "red"),
                choice(5, None),
            ]) for arm in care.ARMS
        ]

    def test_separate_repeat_and_transfer_keep_misses(self):
        results = care.comparisons(self.example())
        live = results["live_and_repeat"]
        self.assertEqual(live["counts"]["lesson"]["trials"], 1)
        self.assertEqual(live["safe_pairs"]["cue"], {"lesson_only": 1})
        transfer = results["restart_transfer"]
        self.assertEqual(transfer["safe_pairs"]["cue"], {"control_only": 1, "neither": 1})
        self.assertEqual(transfer["counts"]["lesson"]["trials"], 2)
        self.assertEqual(transfer["counts"]["lesson"]["no_bite"], 1)
        self.assertEqual(transfer["counts"]["lesson"]["other"], 1)
        self.assertEqual(transfer["lesson_safe_bites_per_learner_vs_control"]["cue"], {"fewer": 1})
        self.assertEqual(transfer["safe_by_condition"]["cue"]["red"], {"safe": 1, "trials": 2})

    def test_no_dropping_or_mismatching_controls(self):
        rows = self.example()
        with self.assertRaises(ValueError):
            care.comparisons(rows[:-1])
        with self.assertRaises(ValueError):
            care.comparisons(rows + rows[:1])
        rows[-1]["outcomes"][0]["context"] = 7
        with self.assertRaises(ValueError):
            care.comparisons(rows)


if __name__ == "__main__":
    unittest.main()
