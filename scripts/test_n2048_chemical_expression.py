"""Validate chemical attribution independently of a WGPU adapter."""
from copy import deepcopy
import unittest

import n2048_chemical_expression as probe


def trace():
    return dict(candidate_inputs=[dict(action_id=3, entity="5", family=1),
                                  dict(action_id=5, entity=None, family=2)],
                logits=[.75, .25], selected_action_id=3, selected_target_entity_id="5",
                motor_indices=[0] + [65535] * 5)


def row(key):
    act = dict(activations=[0.] * 2048, microsteps=4, observed_drives=[.2] * 11,
               observed_hormones=[.5] * 11)
    return dict(room_id=key, decisions_executed=probe.STEPS, world_ticks_executed=probe.STEPS,
                alive_at_end=True, activations=[deepcopy(act) for _ in range(probe.STEPS)],
                decision_traces=[trace() for _ in range(probe.STEPS)])


class TestChemicalExpression(unittest.TestCase):
    def setUp(self):
        self.channels = ("hunger",)
        self.rooms = probe.batch({"initial_chemicals": {"hunger": .2}}, self.channels)
        self.rows = [row(room["room_id"]) for room in self.rooms]
        for room, result in zip(self.rooms, self.rows):
            result["activations"][0]["observed_drives"][0] = room["setup"]["initial_chemicals"]["hunger"]

    def compare_doses(self):
        return probe.analyze(dict(rooms=self.rows), self.rooms, self.channels)["hunger"]["low_high"]

    def test_candidate_reordering_does_not_change_an_action(self):
        high = self.rows[-1]["decision_traces"][0]
        high["candidate_inputs"].reverse()
        high["logits"].reverse()
        high["motor_indices"][0] = 1
        delta = self.compare_doses()
        self.assertFalse(delta["first_choice_changed"])
        self.assertEqual(delta["common_logit_max"], 0.)
        high["candidate_inputs"][1]["entity"] = "7"
        self.assertTrue(self.compare_doses()["first_choice_changed"])

    def test_neural_change_is_not_behavioral_evidence(self):
        self.rows[-1]["activations"][0]["activations"][261] = .5
        delta = self.compare_doses()
        self.assertEqual(delta["changed_units"], 1)
        self.assertFalse(delta["trajectory_changed"])
        self.rows[-1]["decision_traces"][-1]["motor_indices"][0] = 1
        self.assertTrue(self.compare_doses()["trajectory_changed"])

    def test_reject_unmatched_doses_or_repeated_controls(self):
        for field in ("cross-talk", "unapplied", "nonfinite", "drift", "duplicate", "short"):
            with self.subTest(field=field):
                rows = deepcopy(self.rows)
                act = rows[-1]["activations"][0]
                if field == "cross-talk":
                    act["observed_hormones"][4] = .9
                if field == "unapplied":
                    act["observed_drives"][0] = .2
                if field == "nonfinite":
                    act["observed_drives"][4] = float("nan")
                if field == "drift":
                    rows[1]["activations"][1]["activations"][0] = .2
                if field == "duplicate":
                    rows.append(rows[0])
                if field == "short":
                    rows[-1]["decision_traces"].pop()
                with self.assertRaises(ValueError):
                    probe.analyze(dict(rooms=rows), self.rooms, self.channels)

    def test_behavior_fingerprints_cover_late_decisions_and_private_activations(self):
        for r in self.rows:
            for t in r["activations"]:
                del t["observed_drives"], t["observed_hormones"]
        rows = probe.validated_rows(dict(rooms=self.rows), self.rooms)
        before = probe.fingerprint(rows)
        rows["hunger-2"]["decision_traces"][-1]["motor_indices"][0] = 1
        rows["hunger-1"]["activations"][-1]["activations"][-1] = -.25
        after = probe.fingerprint(rows)
        self.assertNotEqual(before["hunger-2"]["actions"], after["hunger-2"]["actions"])
        self.assertEqual(before["hunger-2"]["neurons"], after["hunger-2"]["neurons"])
        self.assertNotEqual(before["hunger-1"]["neurons"], after["hunger-1"]["neurons"])
        self.assertEqual(before["hunger-1"]["actions"], after["hunger-1"]["actions"])
        self.assertEqual(before["hunger-0"], after["hunger-0"])
        with self.assertRaises((KeyError, ValueError)):
            probe.effects(rows, self.channels)

    def test_paired_reports_verify_the_stimuli_and_preserve_disagreements(self):
        shots = {str(i): dict(actions="a"*64, neurons="b"*64) for i in range(67)}
        base = dict(checkpoint="identical", binary="old", room_revision=4, scenes=1, horizon=6,
                    stimulus_sha256="fixed", trajectories={"scene": shots},
                    hardware=dict(adapter_name="gpu", backend_api="Vulkan", vendor_id=1,
                                  device_id=2, driver_digest_hex="same"))
        new = deepcopy(base)
        new["binary"] = "new"
        new["trajectories"]["scene"]["5"]["neurons"] = "f"*64
        comparisons = probe.paired_trajectories(base, new)
        self.assertEqual(comparisons["matched_actions"], 67)
        self.assertEqual(comparisons["matched_neural_traces"], 66)
        self.assertEqual(comparisons["different_neural_traces"], [["scene", "5"]])
        for bad in (dict(stimulus_sha256="different"), dict(horizon=5),
                    dict(hardware=dict(new["hardware"], device_id=99)), dict(trajectories={})):
            with self.assertRaises(ValueError):
                probe.paired_trajectories(base, dict(new, **bad))

    def test_all_channels_and_no_shared_mutable_setup(self):
        setup = dict(initial_chemicals=dict(hunger=.2))
        groups = [probe.batch(setup, channels) for channels in (probe.PRIMARY, probe.OTHER)]
        self.assertEqual([len(g) for g in groups], [47, 20])
        self.assertEqual(len(set(probe.PRIMARY + probe.OTHER)), 21)
        self.assertEqual(probe.PORTS[10], None)
        self.assertEqual(setup["initial_chemicals"], {"hunger": .2})
        self.assertEqual(groups[0][0]["setup"], setup)


if __name__ == "__main__":
    unittest.main()
