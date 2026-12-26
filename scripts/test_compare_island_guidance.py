"""Matched circuit experiments must keep controls ordinary and failures visible."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_island_guidance as study


def report(guided, checkpoint="original"):
    life = dict(alive=True, premature_reproductive_drive=False, meals=2)
    result = dict(schema="alife.generational_survivor_graduation.v1", checkpoint_sha256=checkpoint,
                  execution_backend="gpu_authoritative", habitat="island", natural_supplies=True,
                  seed=21419, ticks_requested=18000, founders_requested=2, adult_founders=False,
                  effective_hatch_limit=24, requested_hatch_limit=None, mutations_disabled=False,
                  ticks_executed=18000, runtime_errors=[], extinct_at_tick=None, graduation_passed=False,
                  hardware={"adapter_name": "test", "backend_api": "Vulkan"}, germline_v11={"restored": True},
                  policy_version=1, schema_version=1, sensor_profile="GroundedTerrainVisionV1",
                  eat_interaction_protocol="single_eat_acquire_first_bite_v1",
                  generations=dict(alive_at_end=3, dead_at_end=0, max_generation_reached=2,
                                   by_generation=[dict(generation=2, total_mutations=9)]),
                  individuals={str(k): dict(life, generation=2 if k == 3 else 1) for k in (1, 2, 3)},
                  survival_and_physiology=dict(meals_eaten=6, eggs_hatched=1),
                  gpu_learning_v1=dict(observed_ticks=18000, post_seal_failures=0, authority_receipts=4,
                                       by_organism={"3": dict(receipts=4, nonzero_receipts=3, max_abs_delta=0.02,
                                                              fast_weight_changes=14)}))
    if guided:
        result["guided_evolution_v1"] = dict(motor_checks=1, waking_credit_checks=0, learning_checks=0,
                                              sleep_checks=0, restored_circuits=0, restored_alleles=0,
                                              inconclusive_checks=0, skipped_circuits=3)
    return result


class PairTests(unittest.TestCase):
    def compare(self, left, right):
        return study.pair(left, right, seed=21419, ticks=18000, founders=2, checkpoint="original")

    def test_exposure_is_distinct_from_repair(self):
        control, treatment = report(False), report(True)
        summary = self.compare(control, treatment)
        self.assertFalse(summary["any_repair"])
        self.assertEqual(summary["guided"]["descendants_with_weight_changes"], 1)
        self.assertEqual(summary["guided"]["nonzero_updates"], 3)
        treatment["guided_evolution_v1"].update(restored_circuits=1, restored_alleles=2)
        self.assertTrue(self.compare(control, treatment)["any_repair"])

    def test_rejects_wrong_conditions_and_missing_learning(self):
        for edit in [dict(hardware={}), dict(checkpoint_sha256="other"), dict(mutations_disabled=True),
                     dict(graduation_passed=True), dict(adult_founders=True), dict(ticks_executed=900),
                     dict(guided_evolution_v1=None), dict(runtime_errors=["error"])]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.compare(report(False), dict(report(True), **edit))
        for edit in [dict(observed_ticks=17999), dict(post_seal_failures=1), dict(by_organism={"99": {}}),
                     dict(by_organism={}), dict(authority_receipts=-1)]:
            guided = report(True)
            guided["gpu_learning_v1"].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.compare(report(False), guided)
        with self.assertRaises(ValueError):
            self.compare(report(True), report(True))

    def test_extinction_counts_as_a_result_and_cannot_excuse_a_truncated_live_run(self):
        failed = report(True)
        failed.update(ticks_executed=3401, extinct_at_tick=3401)
        failed["gpu_learning_v1"]["observed_ticks"] = 3401
        with self.assertRaises(ValueError):
            self.compare(report(False), failed)
        failed["generations"].update(dead_at_end=3, alive_at_end=0)
        for row in failed["individuals"].values():
            row["alive"] = False
        result = self.compare(report(False), failed)
        self.assertEqual(result["guided"]["deaths"], 3)
        self.assertEqual(result["guided"]["ticks"], 3401)

    def test_rejects_matching_stale_protocol_and_invalid_receipts(self):
        with self.assertRaises(ValueError):
            self.compare(*[dict(report(mode), eat_interaction_protocol="old") for mode in [False, True]])
        for edit in [dict(receipts=0), dict(nonzero_receipts=5), dict(fast_weight_changes=-2),
                     dict(max_abs_delta=0), dict(max_abs_delta=float("nan"))]:
            example = report(True)
            example["gpu_learning_v1"]["by_organism"]["3"].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.compare(report(False), example)

    def test_cli_preserves_both_reports_and_never_overwrites_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            checkpoint = root / "input/Current.alife-checkpoint"
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"trial only")
            binary = root / "test_eval"
            binary.write_bytes(b"placeholder")
            output = root / "results"
            argv = ["compare", "--checkpoint", str(checkpoint), "--evaluator", str(binary),
                    "--output", str(output), "--founders", "2", "--seeds", "21419"]

            def play(args, **kwargs):
                self.assertIn("--observe-learning", args)
                self.assertNotIn("--no-mutations", args)
                self.assertEqual(kwargs["env"]["ALIFE_NO_AUDIO"], "1")
                result = report("--guided-evolution" in args, study.digest(checkpoint))
                Path(args[args.index("--out") + 1]).write_text(json.dumps(result), encoding="utf-8")

            with patch("sys.argv", argv), patch("builtins.print"), patch.object(
                study.subprocess, "run", side_effect=play
            ) as invoke:
                self.assertEqual(study.main(), 0)
                with self.assertRaises(FileExistsError):
                    study.main()
            self.assertEqual(invoke.call_count, 2)
            self.assertEqual(invoke.call_args_list[0].args[0][-1], "--observe-learning")
            self.assertEqual(invoke.call_args_list[1].args[0][-1], "--guided-evolution")
            self.assertFalse(study.read(output / "21419-pair.json")["any_repair"])
            self.assertEqual(study.read(output / "failures.json"), [])


if __name__ == "__main__":
    unittest.main()
