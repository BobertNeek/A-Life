"""Protocol and reporting checks that do not require a GPU."""
from collections import Counter
from copy import deepcopy
import unittest

import run_r86_care_lesson as care


class CareProtocol(unittest.TestCase):
    def test_structural_insertion_changes_addresses_without_changing_replay_credit(self):
        def plan(sources):
            records = [[i, 1, source, 7, 3, i, 2**32 - 1, 0] for i, source in enumerate(sources)]
            return dict(phenotype_hash=[1] * 4, total_synapse_count=len(sources), recurrent_synapse_count=len(sources),
                        synapse_learning_metadata_words=sum(records, []), route_indices=[2] * len(sources),
                        genetic_weight_bits=[0] * len(sources), alpha_bits=[1] * len(sources))

        old, new = plan([4, 5]), plan([4, 8, 5])
        before = dict(schema_version=1, events=[dict(sequence_id=1)], eligibility_samples=[dict(eligibility_q15=2)],
                      synapse_spans=[dict(local_synapse_id=1, sample_count=1, sample_start=0)], canonical_digest=[1] * 4)
        admitted = deepcopy(before)
        admitted["synapse_spans"][0]["local_synapse_id"] = 2
        admitted["canonical_digest"] = [2] * 4
        request = dict(cycle_id=1, replay_digest=[2] * 4, expected_output_generation=4)
        pending = dict(intent=dict(cycle_id=1), replay_digest=[2] * 4, replay_event_count=1,
                       replay_eligibility_sample_count=1)
        output = dict(output_generation=4, output_digest=[3] * 4)
        phases = [dict(consolidation=stage) for stage in [
            dict(Pending=pending), dict(Prepared=dict(request=request)), dict(Submitted=dict(request=request, job_id=8)),
            dict(Completed=dict(request=request, staged=dict(job_id=8, **output))),
            dict(Committed=dict(cycle_id=1, **output)),
        ]]
        self.assertEqual(care.verify_replay(before, admitted, old, new, phases), 1)
        for field in ("events", "eligibility_samples", "synapse_spans", "canonical_digest"):
            broken = deepcopy(admitted)
            if field == "synapse_spans":
                broken[field][0]["local_synapse_id"] = 1  # Same row number now points at another source.
            else:
                broken[field].clear()
            with self.assertRaises(ValueError):
                care.verify_replay(before, broken, old, new, phases)
        phases[-1]["consolidation"]["Committed"]["output_digest"] = [0] * 4
        with self.assertRaises(ValueError):
            care.verify_replay(before, admitted, old, new, phases)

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

    def test_quiet_care_changes_only_teacher_speech_in_feedback_arms(self):
        normal = list(care.design("cue-test", 1))
        quiet = list(care.design("cue-test", 1, quiet_care=True))
        for spoken, silent in zip(normal, quiet, strict=True):
            self.assertEqual(spoken["spoken"], spoken["arm"] != "silent")
            self.assertEqual(silent["spoken"], spoken["arm"] == "cue")
            self.assertEqual(silent, dict(spoken, spoken=silent["spoken"]))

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
