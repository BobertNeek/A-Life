"""Offline contract checks only. No GPU, simulated learner or executable stand-in."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyze_environment_learning import compare, summarize, validate_layout
from run_environment_learning import plan, running


def example():
    body = dict(entity=1, yaw=0, gaze=0, pos=[0, 0, 0], body=dict(health=.8, temperature_stress=.2),
                drives=dict(temperature_stress=.2, pain=0, curiosity=.3, fatigue=.3),
                vitals=dict(warmth=.5), alive=True)
    def site(i, x, name):
        return dict(id=i, pos=[x, 0, 0], carried=False, consumed=False, care=dict(kind=name, struck_at=None))
    before = dict(learner=body, climate={}, nest=site(10, 1, "Nest"), toy=site(20, -1, "SingingStone"), peer=None)
    after = deepcopy(before)
    after["learner"]["pos"][0] = .1
    action = dict(action=101, target=10, ok=True, play=0,
                  physical=dict(contact="Moved", target_entity=10, displacement=dict(x=.1, y=0, z=0)))
    d = dict(slots=[], channels=dict(auditory_acoustic=[]), offers=[[0, 101, 10, {"ObjectSlot": 0}], [1, 101, 20, {"ObjectSlot": 1}],
                     [2, 213, 20, {"ObjectSlot": 1}]], actions=[action], learning=[1, 2, 3, .01],
             recall=[[1, 2, 1]], memory=None, social=dict(nearest_agents=[]), heard=[])
    return dict(before=before, after=after, decision=d, lead=None)


class EnvironmentTests(unittest.TestCase):
    def test_ridge_counterbalance(self):
        specs = plan("ridge")["specs"]
        self.assertEqual(len(specs), 72)
        self.assertEqual(len({tuple(s[k] for k in ("seed", "arm", "side", "focus", "exposure")) for s in specs}), 72)
        for spec in specs:
            self.assertTrue(spec["ridge"])
            self.assertEqual(spec["lesson"] % 2, 0)
            other = dict(spec, focus=1 - spec["focus"])
            self.assertIn(other, specs)
            for exposure in ("early", "first", "delayed"):
                self.assertIn(dict(spec, exposure=exposure), specs)

    def test_ridge_uses_3d_distance(self):
        from analyze_environment_learning import validate_ridge_heat
        scene = dict(nest={"pos": [0, 101, 0]}, toy={"pos": [0, 101, 2.5]}, fire=[0, 101, -4.49])
        validate_ridge_heat(scene, 0)
        with self.assertRaisesRegex(ValueError, "heated site"):
            validate_ridge_heat(scene, 1)
        scene["fire"][1] += 4
        with self.assertRaisesRegex(ValueError, "heated site"):
            validate_ridge_heat(scene, 0)
        scene["fire"] = None
        validate_ridge_heat(scene, None)
        with self.assertRaisesRegex(ValueError, "missing hearth"):
            validate_ridge_heat(scene, 0)

    def test_balanced(self):
        for panel, n, exposures in (("diagnostic", 8, ["early", "first"]),
                                    ("full", 36, ["early", "first", "delayed"])):
            specs = plan(panel)["specs"]
            self.assertEqual(len(specs), n)
            for s in specs:
                same = [r for r in specs if (r["seed"], r["arm"]) == (s["seed"], s["arm"])]
                self.assertCountEqual([(r["side"], r["exposure"]) for r in same],
                                      [(side, dose) for side in (-1, 1) for dose in exposures])

    def test_choice_and_entry_are_distinct(self):
        row = example()
        s = summarize([row])
        self.assertEqual(s["first"]["choice"], [0, "nest"])
        self.assertEqual(s["first"]["entry"], [0, "nest"])
        self.assertEqual(s["totals"]["toy_recall_matches"], 3)
        row["decision"]["offers"].pop(1)
        s = summarize([row])
        self.assertIsNone(s["first"]["choice"])
        self.assertEqual(s["first"]["entry"], [0, "nest"])
        self.assertEqual(s["first"]["single"], [0, "nest"])

    def test_no_motion_failure_and_lead(self):
        for kind in ("failed", "lead", "stationary", "wrong_direction", "wrong_target", "unsealed"):
            r = example()
            a = r["decision"]["actions"][0]
            if kind == "failed":
                a["ok"] = False
            elif kind == "lead":
                r["lead"] = 1
            elif kind == "stationary":
                a["physical"]["displacement"]["x"] = 0
            elif kind == "wrong_direction":
                r["after"]["learner"]["pos"][0] = -.1
            elif kind == "wrong_target":
                a["physical"]["target_entity"] = 20
            else:
                r["decision"] = None
            self.assertIsNone(summarize([r])["first"]["choice"], kind)

    def test_pressure_is_not_play(self):
        r = example()
        r["after"]["toy"]["care"]["struck_at"] = 8
        self.assertIsNone(summarize([r])["first"]["play"])
        a = r["decision"]["actions"][0]
        a.update(action=213, target=20, physical=dict(contact="Touch", target_entity=20))
        self.assertIsNone(summarize([r])["first"]["play"])
        a["play"] = .25
        self.assertEqual(summarize([r])["totals"]["play_stimulation"], .25)
        a["ok"] = False
        self.assertIsNone(summarize([r])["first"]["play"])

    def test_social_overlap_and_withdrawal(self):
        r = example()
        r["before"]["peer"] = dict(entity=2, pos=[1, 0, 0])
        self.assertNotIn("witnessed_peer_at_nest", summarize([r])["totals"])
        r["decision"]["social"]["nearest_agents"] = [dict(body_entity=2)]
        score = summarize([r])
        self.assertEqual(score["totals"]["witnessed_peer_at_nest"], 1)
        self.assertIsNone(score["first"]["choice"])
        r["before"]["peer"]["pos"] = [10, 0, 0]
        r["decision"]["social"]["nearest_agents"] = []
        r["decision"]["heard"] = [dict(source_entity=2)]
        self.assertIsNone(summarize([r])["first"]["choice"])
        r["decision"]["heard"] = []
        self.assertEqual(summarize([r])["first"]["choice"], [0, "nest"])

    def test_signed_relief_and_dwell(self):
        r = example()
        r["before"]["learner"]["pos"][0] = .1
        r["after"]["learner"]["body"]["temperature_stress"] = .3
        s = summarize([r])
        self.assertAlmostEqual(s["totals"]["nest_stress_drop"], -.1)
        self.assertEqual(s["totals"]["nest_worse_ticks"], 1)
        self.assertIsNone(s["first"]["entry"])
        r["after"]["nest"]["carried"] = True
        self.assertNotIn("nest_dwell", summarize([r])["totals"])

    def test_layout_evidence(self):
        old = example()["before"]
        new = deepcopy(old)
        with self.assertRaises(ValueError):
            validate_layout(old, new, "reversed", [])
        new["nest"]["pos"], new["toy"]["pos"] = old["toy"]["pos"], old["nest"]["pos"]
        validate_layout(old, new, "reversed", [])
        new["nest"]["id"] = 87
        with self.assertRaises(ValueError):
            validate_layout(old, new, "reversed", [])

    def test_denominator_and_genome(self):
        base = dict(seed=2, side=1, arm="independent", start={"genome": "abc"}, hardware={}, source="R86")
        a = dict(**base, exposure="early", phases=dict(immediate=summarize([example()])), blocked={})
        b = dict(**base, exposure="first", phases={}, blocked={"learn": "occupied"})
        report = compare([a, b], ["learn"])
        self.assertEqual(report["counts"]["independent/first"]["planned"], 1)
        self.assertTrue(report["contrasts"][0]["unavailable"])
        b["start"] = {"genome": "wrong"}
        with self.assertRaises(ValueError):
            compare([a, b], ["learn"])

    def test_heat_geometry(self):
        old = example()["before"]
        new = deepcopy(old)
        new["fire"] = [5.5, 0, 0]
        pieces = [[9, {"kind": "hearth_pavilion"}]]
        validate_layout(old, new, "hearth", pieces)
        new["fire"] = [0, 0, 0]
        with self.assertRaises(ValueError):
            validate_layout(old, new, "hearth", pieces)

    def test_delayed_control_and_replay_failure(self):
        def record(exposure):
            score = summarize([example()])
            return dict(seed=1, side=-1, focus=0, arm="guided", start={}, hardware={}, source="R86",
                        exposure=exposure, blocked={}, committed=True, drained=True, replay_differences=[],
                        phases={k: score for k in ["lesson", "withdraw", "immediate", "retained", "reversed"]})
        lives = [record(k) for k in ("early", "first", "delayed")]
        lives[-1]["replay_differences"] = [0]
        immediate, retained, swap = compare(lives, ["learn", "retained", "reversed"])["contrasts"]
        self.assertEqual(immediate["control"], "first")
        self.assertEqual(retained["control"], "delayed")
        self.assertTrue(retained["matched_opening"])
        self.assertFalse(retained["verified_retention_boundary"])
        self.assertTrue(swap["early_followed_nest"])

    def test_no_dose_is_not_discovery(self):
        r = example()
        r["before"]["nest"] = r["before"]["toy"] = None
        score = summarize([r])
        self.assertIsNone(score["first"]["choice"])
        self.assertEqual(score["totals"]["decisions"], 1)

    def test_stop(self):
        with TemporaryDirectory() as tmp:
            stop = Path(tmp) / "STOP-LAB"
            running(stop)
            stop.touch()
            with self.assertRaisesRegex(ValueError, "STOP-LAB"):
                running(stop)


if __name__ == "__main__":
    unittest.main()
