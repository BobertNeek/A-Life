"""Contract checks on geometry and accounting only. No simulated experience or active learner."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_environment_learning import inventory, write
from run_environment_transfer import adjudicate, distinct, parent_inputs, regrounded, verify_binding
from test_environment_learning import example


def example_edit():
    row = example()
    row["phase"] = "appearance"
    baseline = deepcopy(row["before"])
    baseline.update(fire=[6, 0, 0])
    baseline["toy"]["physical"] = {"color": [0, 0, 1], "material": [0], "shape": [0]}
    for side in ("before", "after"):
        row[side]["fire"] = baseline["fire"][:]
        row[side]["toy"].update(id=30, physical={"color": [0, 1, 0], "material": [0], "shape": [0]})
        row[side]["toy"]["care"]["kind"] = "WindChimes"
    row["decision"]["offers"][1][2] = 30
    row["decision"]["offers"][2][2] = 30
    return baseline, row


def evaluate(old, row):
    return adjudicate("appearance", dict(probe=1, focus=0), old, dict(pieces=[]), [row])


class TransferTests(unittest.TestCase):
    def test_different_instrument_in_place(self):
        result = evaluate(*example_edit())
        self.assertEqual(result["ticks"], 1)
        self.assertEqual(result["totals"]["both_solo"], 1)
        self.assertIsNone(result["first"]["play"])

    def test_unchanged_instrument(self):
        prior, row = example_edit()
        prior["toy"]["physical"] = row["before"]["toy"]["physical"]
        with self.assertRaisesRegex(ValueError, "unchanged instrument"):
            evaluate(prior, row)

    def test_no_displaced_participant(self):
        for actor in ("peer", "learner"):
            prior, row = example_edit()
            if actor == "peer":
                prior[actor] = deepcopy(prior["learner"])
                row["before"][actor] = deepcopy(prior[actor])
            row["before"][actor]["pos"][0] += .001
            with self.assertRaisesRegex(ValueError, "displaced"):
                evaluate(prior, row)

    def test_real_floor_change_is_recorded_but_never_scored(self):
        prior, row = example_edit()
        first = row["before"]
        first["learner"]["pos"][1] += 0.001
        for frame in (prior, first):
            subject = frame["learner"]
            subject["vitals"]["last_position"] = dict(zip("xyz", subject["pos"]))
        with self.assertRaisesRegex(ValueError, "displaced"):
            evaluate(prior, row)
        excluded = {}
        result = adjudicate("appearance", dict(probe=1, focus=0), prior, dict(pieces=[]), [row], excluded=excluded)
        self.assertIsNone(result)
        self.assertEqual(excluded["appearance"]["observations"]["ticks"], 1)
        self.assertEqual(excluded["appearance"]["regrounded"]["learner"]["after"], [0, 0.001, 0])
        first["learner"]["yaw"] += 0.1
        with self.assertRaisesRegex(ValueError, "state changed"):
            regrounded(prior, first)

    def test_peer_floor_changes_require_matching_vitals(self):
        prior, row = example_edit()
        current = row["before"]
        for side in (prior, current):
            side["peer"] = dict(deepcopy(side["learner"]), entity=2)
        current["peer"]["pos"][1] -= .1
        with self.assertRaisesRegex(ValueError, "unverified floor"):
            regrounded(prior, current)
        for side in (prior, current):
            peer = side["peer"]
            peer["vitals"]["last_position"] = dict(zip("xyz", peer["pos"]))
        self.assertEqual(list(regrounded(prior, current)), ["peer"])
        current["peer"]["entity"] += 1
        with self.assertRaisesRegex(ValueError, "displaced"):
            regrounded(prior, current)

    def test_receipt_still_binds_parent_and_recorder(self):
        expected = dict(transfer="a" * 64, parent="b" * 64, binary="c" * 64, schema=1)
        verify_binding(expected, expected)
        original = dict(expected, transfer="f6d5d312f2e0c9d918128542c3748b5dc11bc1b218f3e47ca699fdffdf8f825a")
        verify_binding(original, expected)
        for changed in (dict(original, parent="d" * 64), dict(expected, binary="e" * 64),
                        dict(expected, transfer="f" * 64), dict(original, schema=2)):
            with self.assertRaisesRegex(ValueError, "binding"):
                verify_binding(changed, expected)

    def test_heating_and_guidance_are_checked(self):
        for field in ("lead", "heat", "exchange"):
            prior, row = example_edit()
            if field == "lead":
                row["lead"] = 1
            elif field == "heat":
                row["before"]["fire"][0] += 1
            else:
                prior["fire"] = row["before"]["fire"] = [-6, 0, 0]
            with self.assertRaisesRegex(ValueError, "guided|hearth|heated site"):
                evaluate(prior, row)

    def test_relocated_nest(self):
        row = example()
        row["phase"] = "moved"
        prior = deepcopy(row["before"])
        prior["fire"] = row["before"]["fire"] = [6, 0, 0]
        spec = dict(probe=1, focus=0)
        with self.assertRaisesRegex(ValueError, "not relocated"):
            adjudicate("moved", spec, prior, dict(pieces=[]), [row])
        for side in ("before", "after"):
            row[side]["nest"]["pos"] = [2.7, 0, 0]
        self.assertEqual(adjudicate("moved", spec, prior, dict(pieces=[]), [row])["ticks"], 1)

    def test_separate_trees_and_unchanged_copies(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp)
            life = src / "life"
            life.mkdir()
            with self.assertRaisesRegex(ValueError, "separate"):
                distinct(src, src / "child")
            with self.assertRaisesRegex(ValueError, "separate"):
                distinct(life, src)
            write(src / "spec.json", {"seed": 1})
            self.assertIsNone(parent_inputs(src, {"seed": 1}))
            with self.assertRaisesRegex(ValueError, "assignment"):
                parent_inputs(src, {"seed": 2})
            write(life / "boundary.json", {"tick": 4})
            files = inventory(life)
            write(src / "inventory.json", files)
            self.assertEqual(parent_inputs(src, {"seed": 1}), files)
            write(life / "other.json", {})
            with self.assertRaisesRegex(ValueError, "changed parent"):
                parent_inputs(src, {"seed": 1})


if __name__ == "__main__":
    unittest.main()
