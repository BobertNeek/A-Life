"""Regressions for controls, temporal evidence and the executable Tier A roster."""

import unittest
from qualia_v3.judge import summarize, trial
from qualia_v3.observe import crosses, measure
from qualia_v3.episodes import ARMS, episode
from qualia_v3.scenes import VARIANTS
from qualia_v3_bench import roster


class QualiaCases(unittest.TestCase):
    def test_case_coverage_and_seed_crossings(self):
        cases = roster()
        self.assertEqual(sum(c["weight"] for c in cases.values()), 36)
        self.assertEqual(set(cases), set(ARMS) | set(VARIANTS))

    def test_ordered_milestones_and_silence(self):
        case = "receive-bind"
        design = {}
        measured = {}
        for side in (-1, 1):
            for rev in (False, True):
                for arm in VARIANTS[case]:
                    key = f"{side}_{rev}_{arm}"
                    design[key] = dict(side=side, reverse=rev, arm=arm)
                    noun = arm.split("-")[-1]
                    get = arm.startswith("get")
                    targets = {
                        k: dict(
                            oriented_by_8=True,
                            inspect=[2],
                            acquired=[4] if get and k == noun else [],
                            half_clearance=True,
                            held_three_after_grab=True,
                        )
                        for k in ("ball", "food")
                    }
                    measured[key] = dict(
                        targets=targets,
                        utterance_count=int(arm != "silence"),
                        heard=[]
                        if arm == "silence"
                        else [9 if get else 5, 14 if noun == "ball" else 1],
                        first_pick=noun if get else None,
                        any_pick=get,
                        opening_candidate_slots={
                            "food": [int(rev)],
                            "ball": [int(not rev)],
                        },
                    )
        self.assertEqual(
            summarize(case, design, measured)["paired_diagnostic_milestones"],
            [True] * 4,
        )
        measured["1_True_get-food"]["targets"]["food"]["half_clearance"] = False
        self.assertEqual(
            summarize(case, design, measured)["paired_diagnostic_milestones"],
            [True, False, False, False],
        )
        quiet = measured["1_True_silence"]
        quiet["first_pick"] = "ball"
        quiet["targets"]["ball"]["acquired"] = [1]
        self.assertEqual(
            summarize(case, design, measured)["paired_diagnostic_milestones"],
            [False] * 4,
        )
        measured.pop("1_True_silence")
        with self.assertRaises(ValueError):
            summarize(case, design, measured)

    def test_missing_interval_cannot_be_scored_as_a_creature_failure(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            measure(
                "receive-bind",
                dict(interval_observations=[], world_ticks_executed=1),
                {},
                3,
            )

    def test_carry_gate_requires_forward_crossing_inside_the_gate(self):
        def p(x, z):
            return {"x": x, "z": z}

        self.assertTrue(crosses(p(0.8, 0.2), p(1.2, 0.2), p(0, 0), p(1, 0)))
        self.assertFalse(crosses(p(1.2, 0.2), p(0.8, 0.2), p(0, 0), p(1, 0)))
        self.assertFalse(crosses(p(0.8, 0.2), p(0.9, 0.2), p(0, 0), p(1, 0)))
        self.assertFalse(crosses(p(0.8, 0.6), p(1.2, 0.6), p(0, 0), p(1, 0)))

    def test_answer_foil_requires_a_real_other_addressee(self):
        design = dict(arm="food-peer", peer=9)
        observed = dict(
            targets={},
            heard=[],
            paid_words=[(8, [1])],
            start_tick=0,
            cue_addressees=[None],
        )
        self.assertIsNotNone(trial("express-answer", design, observed)[2])
        observed["cue_addressees"] = [9]
        self.assertEqual(trial("express-answer", design, observed), ([], True, None))

    def test_transfer_geometry_uses_native_precision_and_distinct_conditions(self):
        from qualia_v3.scenes import build
        from struct import pack, unpack

        f32 = lambda n: unpack("<f", pack("<f", n))[0]
        pos = dict(x=-16.169697, y=0, z=205.95122)
        rooms, _ = build(
            {}, dict(position=pos, body_yaw=2.68, organism_id=1), "receive-transfer", 11
        )
        setups = {r["room_id"]: r["setup"] for r in rooms}
        probe = setups["receive-transfer-11-1-0-get-root"]
        familiar = setups["receive-transfer-11-1-0-familiar-get-root"]
        self.assertNotEqual(
            probe["utterances"][0]["source_position"],
            familiar["utterances"][0]["source_position"],
        )
        self.assertEqual(probe["spawn_props"][0]["token_id"], 15)
        distances = [
            f32(sum(f32((o["position"][k] - f32(pos[k])) ** 2) for k in ("x", "z")))
            for o in probe["spawn_props"][:2]
        ]
        self.assertEqual(*distances)

    def test_retained_history_uses_the_same_probe_without_a_new_cue(self):
        actor = dict(organism_id=3, body_yaw=1.0, position=dict(x=4.0, y=0.0, z=9.0))
        a, _ = episode(actor, "memory-reopen", "get-ball", 11, 1, False)
        b, _ = episode(actor, "memory-reopen", "get-food", 11, 1, False)
        self.assertEqual(a[1:], b[1:])
        self.assertNotEqual(a[0][2]["utterances"], b[0][2]["utterances"])
        self.assertFalse(a[-1][2].get("utterances"))
        left, _ = episode(actor, "memory-episode", "cache-left", 11, 1, False)
        right, _ = episode(actor, "memory-episode", "cache-right", 11, 1, False)
        self.assertEqual(left[-1], right[-1])
        self.assertGreaterEqual(left[1][1], 128)


if __name__ == "__main__":
    unittest.main()
