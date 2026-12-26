"""Fail-closed checks for the optional public breed comparison."""
import copy
import json
import unittest
from unittest.mock import patch

import check_breed_promotion as gate


def selection():
    return dict(breed_manifest_blake3="m", genome_blake3="g", lifetime_blake3="l", nonzero_lifetime_weights=9,
                organism_id=29, source_tick=6145)


def candidate():
    return dict(role="candidate", parent_sha256=gate.PARENT, source_sha256="subject", source_blake3="m",
                genome_blake3="g", lifetime_blake3="l", nonzero_lifetime_weights=9,
                selected_adult=dict(organism_id=29, source_tick=6145))


def arm():
    suite = dict(unresolved_count=0, forbidden_count=0, calibrated_v2_pct=75.0)
    return dict(
        tier_zero=dict(passed=True, frozen_ungraded=0, frozen_opening_diffs=0, frozen_score=99.0,
                       frozen_imperfect_rooms=[], retention_errors=[], retention_by_room={str(i): 1 for i in range(63)}),
        capability={str(s): {str(i): dict(suite) for i in range(14)} for s in gate.DEV},
        survival=dict(benchmark="n2048-survival-v2", measured_points=100, qualification=False,
                      deployment_ready=False, blockers=[], score=99.99,
                      skills={k: {"earned": v} for k, v in gate.survival.WEIGHTS.items()}))


class BreedGateTests(unittest.TestCase):
    @patch("check_breed_promotion.subprocess.check_output")
    def test_epoch_member_needs_both_nomination_and_sealed_learning(self, run):
        evidence = dict(lifetime_changed_from_birth=True, fast_only=False, gpu_cycles_completed=1)
        actor = dict(organism_id=7, eligible=True, learning_evidence=evidence)
        inspected = dict(world_epoch=dict(reviewed_ids=[7]), residents=[actor])
        run.return_value = json.dumps(inspected)
        self.assertEqual(gate.reviewed_member("exe", "epoch", 7)["world_epoch"]["selected_evidence"], evidence)
        with self.assertRaises(ValueError):
            gate.reviewed_member("exe", "epoch", 7, recovery=True)
        with self.assertRaises(ValueError):
            gate.reviewed_member("exe", "epoch", 8)
        evidence["lifetime_changed_from_birth"] = False
        run.return_value = json.dumps(inspected)
        with self.assertRaises(ValueError):
            gate.reviewed_member("exe", "epoch", 7)
        evidence.update(fast_only=True, gpu_cycles_completed=0)
        actor["eligible"] = False
        run.return_value = json.dumps(inspected)
        self.assertEqual(gate.reviewed_member("exe", "epoch", 7, recovery=True)["residents"], [actor])
        with self.assertRaises(ValueError):
            gate.reviewed_member("exe", "epoch", 7)

    def test_reject_wrong_parent_or_bank_even_if_scores_match(self):
        gate.bind(candidate(), "candidate", "subject", selection())
        for field in candidate():
            fake = candidate()
            fake[field] = None
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.bind(fake, "candidate", "subject", selection())
        swapped = dict(candidate(), source_sha256=gate.PARENT)
        with self.assertRaises(ValueError):
            gate.bind(swapped, "candidate", gate.PARENT, selection())
        with self.assertRaises(ValueError):
            gate.bind(candidate(), "parent", "subject", selection())
        for key in ("organism_id", "source_tick"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                gate.bind(candidate(), "candidate", "subject", dict(selection(), **{key: 42}))
        parent = dict(candidate(), role="parent", source_sha256=gate.PARENT, nonzero_lifetime_weights=0)
        with self.assertRaises(ValueError):
            gate.bind(parent, "parent", "subject", selection())
        gate.bind(dict(parent, selected_adult=None), "parent", "subject", selection())

    def test_coverage_and_plasticity(self):
        row = dict(room_id="a", decisions_executed=2, decision_traces=[1, 2],
                   world_ticks_executed=2, alive_at_end=True)
        data = dict(cut_id="x", revision="0", plasticity_mode="active", rooms=[row])
        self.assertEqual(gate.checked_rows(data, "x", ["a"], 2), [row])
        for bad in (dict(data, revision="1"), dict(data, cut_id="y"), dict(data, plasticity_mode="frozen"),
                    dict(data, rooms=[row, row]), dict(data, rooms=[]),
                    dict(data, rooms=[dict(row, decision_traces=[])])):
            with self.assertRaises(ValueError):
                gate.checked_rows(bad, "x", ["a"], 2)
        with self.assertRaises(ValueError):
            gate.checked_rows(data, "x", ["a"], 3)

    def test_public_design_allowlist_and_alternation(self):
        self.assertEqual(gate.DEV, (11, 29))
        with self.assertRaises(ValueError):
            gate.capability(None, None, None, None, None, None, 999, None, False)
        for i in range(gate.ROUNDS):
            self.assertEqual(gate.order(i, 0), gate.order(i, 1)[::-1])
            self.assertEqual(gate.order(i, 0), gate.order(i + 1, 0)[::-1])

    def test_room_loss_visible_at_equal_suite_score(self):
        hit = dict(condition="food", atoms=[True, True, True, True], forbidden=False, unresolved=None)
        miss = dict(hit, atoms=[True, True, False, False])
        quiet = dict(hit, condition="silence", atoms=[])
        parent = dict(a=hit, b=miss, c=quiet, d=hit)
        breed = dict(a=miss, b=hit, c=dict(quiet, forbidden=True), d=dict(hit, atoms=None, unresolved="no cue"))
        losses = gate.lost_observations(parent, breed)
        self.assertEqual(set(losses), {"a", "c"})
        self.assertEqual(losses["a"]["lost_atoms"], [3, 4])
        self.assertTrue(losses["c"]["new_forbidden_response"])
        with self.assertRaises(ValueError):
            gate.lost_observations(parent, dict(breed, a=quiet))
        breed.pop("d")
        with self.assertRaises(ValueError):
            gate.lost_observations(parent, breed)

    def test_no_partial_or_official_score(self):
        rounds = [{"parent": arm(), "candidate": arm()} for _ in range(gate.ROUNDS)]
        self.assertEqual(gate.compare(rounds)["observed_drops"], [])
        self.assertTrue(gate.HOLDS)
        with self.assertRaises(ValueError):
            gate.compare(rounds[:-1])
        incomplete = copy.deepcopy(rounds)
        incomplete[0]["candidate"]["capability"].pop("11")
        with self.assertRaises(ValueError):
            gate.compare(incomplete)
        incomplete = copy.deepcopy(rounds)
        incomplete[0]["parent"]["survival"]["qualification"] = True
        with self.assertRaises(ValueError):
            gate.compare(incomplete)
        rounds[0]["candidate"]["survival"]["skills"]["flinch"]["earned"] = 0
        rounds[0]["candidate"]["tier_zero"]["frozen_imperfect_rooms"] = ["miss"]
        rounds[1]["candidate"]["capability"]["11"]["2"]["unresolved_count"] = 1
        rounds[2]["candidate"]["tier_zero"].update(passed=False, frozen_opening_diffs=1)
        result = gate.compare(rounds)
        self.assertEqual(result["new_frozen_misses"], [{"round": 1, "frozen": "miss"}])
        self.assertEqual(result["observed_drops"], ["survival/flinch"])
        self.assertTrue(result["public_issues"])
        self.assertNotIn("capability/11/2", result["paired_means"])
        self.assertNotIn("frozen", result["paired_means"])

    @patch("check_breed_promotion.subprocess.check_output")
    def test_reject_mismatched_hardware_or_island_founder(self, run):
        adapter = {k: "device" for k in ("backend_api", "adapter_name", "vendor_id", "device_id", "driver_digest",
                                          "feature_digest", "limits_digest", "gpu_layout_version", "backend_version")}
        adapter.update(backend_api="vulkan", adapter_name="NVIDIA RTX", vendor_id=0x10DE)
        for bad in (dict(adapter, backend_api="dx12"), dict(adapter, adapter_name="SwiftShader"),
                    dict(adapter, vendor_id=1)):
            with self.assertRaises(ValueError):
                gate.hardware(bad)
        report = dict(hardware=adapter, checkpoint_sha256="subject", seed=21419, ticks_requested=2, ticks_executed=2,
                      eat_interaction_protocol=gate.rooms.EAT_INTERACTION_PROTOCOL, execution_backend="gpu_authoritative",
                      natural_supplies=True, mutations_disabled=True, adult_founders=False, effective_hatch_limit=24,
                      runtime_errors=[], ecology={"initial_edible_foods": gate.survival.INITIAL_EDIBLE_FOODS},
                      individuals={str(i): {"generation": 1} for i in range(4)})
        data = dict(schema="qualia.breed.island.v1", report=report,
                    subjects=[dict(candidate(), organism_id=i, birth_tick=0) for i in range(1, 5)])
        run.return_value = json.dumps(data)
        call = ("exe", "base", "manifest", "candidate", 21419, True, selection(), "subject")
        self.assertIsNone(gate.island(*call, adapter)[1])
        with self.assertRaises(ValueError):
            gate.island(*call, dict(adapter, vendor_id=0))
        data["subjects"][2]["lifetime_blake3"] = "wrong"
        run.return_value = json.dumps(data)
        with self.assertRaises(ValueError):
            gate.island(*call, adapter)


if __name__ == "__main__":
    unittest.main()
