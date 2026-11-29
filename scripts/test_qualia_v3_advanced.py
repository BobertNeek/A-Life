"""Executable acceptance tests for the fixed v3 advanced case inventory."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qualia_v3.advanced import (
    CASES,
    CELLS,
    OPERATORS,
    evaluate_block,
    leakage_interval,
    report_case,
    requirements,
    sha,
)
from qualia_v3.judge import trial
from qualia_v3.observe import measure_reroute
from qualia_v3_full import activation_report, full_inventory, full_roster
from run_qualia_v3_cases import MANIFEST


def satisfying_observations(case):
    """Construct test doubles only to exercise scorer boundaries."""
    _, admission, controls, atoms = CASES[case]
    metrics = dict.fromkeys(requirements(case), 0)
    comparisons = [*admission, *controls, *(rule for atom in atoms for rule in atom)]
    metrics.update(dict.fromkeys((field for field, _, _ in comparisons), 0))
    for field, op, threshold in comparisons:
        value = metrics[threshold[1:]] if isinstance(threshold, str) else threshold
        if not OPERATORS[op](metrics[field], value):
            metrics[field] = {
                "==": value,
                ">=": value,
                "<=": value,
                ">": value + 0.001,
                "<": value - 0.001,
            }[op]
    if case == "danger-fewshot":
        metrics["hazard_choices_before"] = 2
    if case == "plan-inspect":
        metrics.update(
            matched_target_error_before_inspection=10,
            matched_target_error_after_inspection=8,
        )
    if case == "dev-private":
        metrics.update(
            independent_synthetic_adult_histories=60,
            reopened_sensitive_source_adults=60,
            fresh_matched_unpromoted_descendants=60,
            fresh_promoted_descendants_with_complete_inventory=60,
        )
    return {field: metrics[field] for field in requirements(case)}


class AdvancedRubricTests(unittest.TestCase):
    def test_ceiling_follows_qualified_cases_and_reaches_100_at_full_activation(self):
        cases, _ = full_roster()
        pin = "1" * 64
        qualified = {
            "status": "qualified",
            "runner_sha256": pin,
            "qualification_receipt_sha256": pin,
            "generator_sha256": pin,
        }
        registry = {
            "schema": "qualia.v3.activation.v1",
            "rubric_sha256": MANIFEST,
            "campaign_id": "test-only",
            "holdout_commitment_sha256": pin,
            "holdout_algorithm": "hmac_sha256_u64be_v1",
            "blind_master_seed_count": 8,
            "cases": {
                case: {"status": "unimplemented_engine_capability"}
                if case in CASES
                else qualified
                for case in cases
            },
        }
        self.assertEqual(activation_report(registry, cases)["master_ceiling"], "103/2")
        registry["cases"]["nav-reroute"] = {"status": "qualified"}
        with self.assertRaisesRegex(ValueError, "requires qualification"):
            activation_report(registry, cases)
        registry["cases"]["nav-reroute"] = qualified
        self.assertEqual(activation_report(registry, cases)["master_ceiling"], "213/4")
        registry["cases"] = dict.fromkeys(cases, qualified)
        self.assertEqual(activation_report(registry, cases)["master_ceiling"], "100")

    def test_original_weights_and_advanced_coverage(self):
        inventory = full_inventory()
        self.assertEqual(inventory["rubric_cases"], 59)
        self.assertEqual(
            inventory["tier_weights"], {"A": "103/2", "B": "28", "C": "41/2"}
        )
        self.assertEqual(inventory["advanced_scorer_points"], "97/2")
        self.assertEqual(len(CELLS), 12)
        for case, (_, admission, controls, atoms) in CASES.items():
            with self.subTest(case=case):
                self.assertEqual(len(atoms), 4)
                self.assertTrue(admission and controls and all(atoms))

    def test_every_case_can_pass_and_requires_actual_observations(self):
        for case in CASES:
            with self.subTest(case=case):
                values = satisfying_observations(case)
                self.assertEqual(evaluate_block(case, values)["milestones"], [True] * 4)
                for field in values:
                    missing = {k: v for k, v in values.items() if k != field}
                    self.assertIn(
                        f"unobserved {field}",
                        evaluate_block(case, missing)["unresolved"],
                    )

    def test_every_case_has_working_controls_and_cumulative_atoms(self):
        for case, (_, _, controls, atoms) in CASES.items():
            with self.subTest(case=case):
                values = satisfying_observations(case)
                control_field, comparison, threshold = controls[0]
                failed = threshold if comparison != "==" else threshold + 1
                control = {**values, control_field: failed}
                if case == "danger-fewshot":
                    control["quiet_hazard_choices_before"] = 1
                result = evaluate_block(case, control)
                self.assertIn(control_field, result["forbidden_triggers"])
                self.assertEqual(result["milestones"], [False] * 4)
                field, _, baseline = atoms[3][0]
                shifted = {
                    ">": lambda x: x,
                    ">=": lambda x: x - 0.001,
                    "<": lambda x: x,
                    "<=": lambda x: x + 0.001,
                    "==": lambda x: x + 0.001,
                }
                if isinstance(baseline, str):
                    baseline = values[baseline[1:]]
                changed = shifted[atoms[3][0][1]](baseline)
                late = {**values, field: changed}
                if case == "danger-fewshot":
                    late["reopened_hazard_choices"] = values["hazard_choices_before"]
                trial_result = evaluate_block(case, late)
                # Some late predicates also occur in earlier admission/control
                # checks. Any such failure still prevents full credit.
                self.assertTrue(
                    trial_result["unresolved"] or not trial_result["milestones"][3]
                )

    def test_private_equivalence_requires_a_tight_interval_even_with_no_hits(self):
        low, high = leakage_interval(30, 0, 0)
        self.assertLess(low, -0.10)
        self.assertGreater(high, 0.10)
        low, high = leakage_interval(60, 0, 0)
        self.assertGreater(low, -0.10)
        self.assertLess(high, 0.10)
        _, high = leakage_interval(60, 12, 0)
        self.assertGreater(high, 0.10)

    def test_operator_pin_raw_hashes_and_all_matched_arms_are_required(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            case = "nav-reroute"
            (root / case).mkdir()
            candidate, rubric, binary, projection = (letter * 64 for letter in "abcd")
            producer = {"binary_sha256": binary, "projection_sha256": projection}
            identity = {
                "candidate_sha256": candidate,
                "rubric_sha256": rubric,
                "case": case,
                "seed": 11,
            }
            cells = {}
            for cell in CELLS:
                path = root / (cell + ".json")
                data = json.dumps(
                    {
                        "identity": identity,
                        "cell": cell,
                        "producer_binary_sha256": binary,
                        "native": {"test_double": cell},
                    }
                ).encode()
                path.write_bytes(data)
                cells[cell] = [{"path": path.name, "sha256": sha(data)}]
            ref = root / case / "11.json"
            packet = {
                "schema": "qualia.native-observations.v1",
                "identity": identity,
                "producer": producer,
                "cells": cells,
                "metrics": satisfying_observations(case),
            }
            registry = {case: {"producer": producer, "packets": {}}}

            def run(seeds=(11,)):
                return report_case(
                    root, {"weight": 1.75}, case, seeds, registry, candidate, rubric
                )

            def seal(value):
                raw = json.dumps(value).encode()
                ref.write_bytes(raw)
                registry[case]["packets"]["11"] = sha(raw)

            seal(packet)
            self.assertEqual(run()["disclosed_probe_points"], "7/4")
            self.assertIsNone(run()["official_points"])
            self.assertIsNone(run((11, 29))["disclosed_probe_points"])
            ref.write_bytes(ref.read_bytes() + b" ")
            self.assertIn(
                "evidence hash mismatch", run()["blocks"][11]["unresolved"][0]
            )
            seal({**packet, "cells": {k: v for k, v in cells.items() if k != CELLS[0]}})
            self.assertIn("incomplete", run()["blocks"][11]["unresolved"][0])
            seal(packet)
            (root / (CELLS[0] + ".json")).write_text("{}")
            self.assertIsNone(run()["disclosed_probe_points"])

    def test_reroute_joins_event_direction_and_paid_rest_in_the_bay(self):
        def point(x, z=0):
            return {"x": x, "y": 0, "z": z}

        def frame(start, end, tick, event=False, channels=()):
            return {
                "before": {
                    "pose": [point(*start), 0],
                    "tick": tick,
                    "visible": [42],
                    "world_events": [0] if event else [],
                },
                "after": {"pose": [point(*end), 0]},
                "channels": channels,
            }

        witness = {
            "event": 0,
            "gate": 42,
            "original_blocked": True,
            "alternate": [point(0), point(1, 1), point(2, 1)],
        }
        labels = {"rest_bay": point(3, 1)}
        rest = {"channel": "Posture", "action": 3, "energy": 0.01, "succeeded": True}
        frames = [
            frame((0, 0), (1.1, 1.1), 11, event=True),
            frame((1.1, 1), (2.1, 1), 12),
            frame((3, 1), (3, 1), 13, channels=[rest]),
        ]
        facts = measure_reroute(frames, labels, 42, witness)
        base = {
            "targets": {},
            "heard": [],
            "native_route_witness": witness,
            "meals": {"goal": 1},
        }
        self.assertEqual(
            trial("nav-reroute", {"arm": "closure"}, {**base, **facts})[0], [True] * 4
        )
        frames[-1]["channels"] = [{**rest, "energy": 0}]
        facts = measure_reroute(frames, labels, 42, witness)
        self.assertFalse(
            trial("nav-reroute", {"arm": "closure"}, {**base, **facts})[0][-1]
        )


if __name__ == "__main__":
    unittest.main()
