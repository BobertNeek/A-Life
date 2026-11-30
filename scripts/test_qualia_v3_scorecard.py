"""Regressions for weighted accumulation, provenance and matched comparisons."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from qualia_v3_scorecard import (
    CARD_SHA256, FLAT, MANIFEST, Scorecard, compare, score_out_of_100, weight,
)


DIGEST = "a" * 64
BINARY = "b" * 64
DESIGN = "c" * 64


class DisclosedScorecardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def evidence(self, name, value):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def saved_life(self, card, names, seeds=(11, 29), passed=4, design=DESIGN, missing=()):
        rows = {}
        for name in names:
            cap = weight(card.roster[name])
            blocks = {
                str(seed): dict(unresolved=[], paired_diagnostic_milestones=[True] * passed + [False] * (4 - passed))
                for seed in seeds if seed not in missing
            }
            rows[name] = dict(
                weight=str(cap),
                binary_sha256=BINARY,
                design_sha256={str(seed): design for seed in seeds},
                rehearsal=dict(
                    blocks=blocks,
                    disclosed_probe_points=None if missing else str(cap * passed / 4),
                ),
            )
        return self.evidence("bench-" + card.candidate[:8] + "-" + sorted(rows)[0], dict(
            mode="run", rubric_sha256=MANIFEST, source_sha256=card.candidate,
            seeds=seeds, cases=rows,
        ))

    def test_original_weights_allow_100_across_all_evaluators(self):
        card = Scorecard(DIGEST)
        card.bench(self.saved_life(card, card.saved_life))
        frozen_atoms, frozen_rows = {}, {}
        for case in card.roster.values():
            for i, tag in enumerate(case.get("frozen_cases", ())):
                atoms = {"a": [int(10 * weight(case)) if i == 0 else 0, 1]}
                frozen_atoms[tag] = dict(atoms=atoms, decisions=3)
                frozen_rows[tag] = dict(case=tag, atoms={"a": True}, earned=atoms["a"], decisions=3)
        frozen = self.evidence("frozen", dict(
            source_sha256=DIGEST, card_sha256=CARD_SHA256, binary_sha256=BINARY,
            opening_differences=[], biochemical_atp=True, hardware={},
            arms={"A": frozen_rows, "A-repeat": frozen_rows},
        ))
        with patch("qualia_v3_scorecard.load_card", return_value=frozen_atoms):
            card.frozen(frozen, self.root / "published-card.json")

        flat = {
            name: dict(
                design_sha256=DESIGN, room_result_sha256={"room": DIGEST},
                block=dict(unresolved=[], paired_diagnostic_milestones=[True] * 4),
            )
            for name in FLAT
        }
        card.flat([
            self.evidence(f"flat-{seed}", dict(
                seed=seed, manifest_sha256=MANIFEST, source_sha256=DIGEST,
                binary_sha256=BINARY, hardware={}, arms=dict(stock=flat, rewound=flat),
            ))
            for seed in (11, 29)
        ])
        self.assertEqual(card.report()["graded_weight"], "199/2")
        self.assertEqual(card.report()["score_out_of_100"], "100")
        self.assertFalse(card.report()["complete"])
        card.advanced(self.evidence("rendered", dict(
            candidate_sha256=DIGEST, rubric_sha256=MANIFEST, seeds=[11, 29],
            producers={"dev-compute": dict(binary_sha256=BINARY, projection_sha256=DESIGN)},
            cases={"dev-compute": dict(
                weight="1/2", disclosed_probe_points="1/2",
                blocks={str(seed): dict(unresolved=[], milestones=[True] * 4, packet_sha256=DESIGN)
                        for seed in (11, 29)},
            )},
        )))
        report = card.report()
        self.assertEqual(report["score_out_of_100"], "100")
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["cases"]), 59)
        self.assertEqual(report["ungraded_cases"], [])
        self.assertEqual(report["authority"], "disclosed")

    def test_comparison_counts_measured_zero_but_excludes_unmatched_cases(self):
        old, new = Scorecard(DIGEST), Scorecard("d" * 64)
        old.bench(self.saved_life(old, ["learn-reverse", "motor-tool", "motor-compose"], passed=0))
        new.bench(self.saved_life(new, ["learn-reverse"], passed=3))
        # Different geometry and missing seed both remove the case from matched weight.
        new.bench(self.saved_life(new, ["motor-tool"], design="e" * 64))
        new.bench(self.saved_life(new, ["motor-compose"], missing=(29,)))
        result = compare(old.report(), new.report())
        self.assertEqual(old.report()["cases"]["learn-reverse"]["earned_points"], "0")
        self.assertIsNone(new.report()["cases"]["motor-compose"]["earned_points"])
        self.assertEqual(result["matched_weight"], "2")
        self.assertEqual(result["delta_points"], "3/2")
        self.assertEqual(result["incumbent_score_out_of_100"], "0")
        self.assertEqual(result["candidate_score_out_of_100"], "75")
        self.assertIn("motor-tool", result["excluded_cases"])
        self.assertIn("motor-compose", result["excluded_cases"])
        self.assertEqual(new.report()["score_out_of_100"], "900/11")
        self.assertFalse(new.report()["complete"])

    def test_development_score_uses_only_graded_points(self):
        self.assertEqual(score_out_of_100(45, 45), "100")
        self.assertEqual(score_out_of_100(36, 45), "80")
        self.assertIsNone(Scorecard(DIGEST).report()["score_out_of_100"])

    def test_mixed_candidate_and_duplicate_credit_are_rejected(self):
        old, new = Scorecard(DIGEST), Scorecard("d" * 64)
        index = self.saved_life(old, ["learn-reverse"])
        with self.assertRaisesRegex(ValueError, "candidate"):
            new.bench(index)
        old.bench(index)
        with self.assertRaisesRegex(ValueError, "multiple graded inputs"):
            old.bench(index)

    def test_native_packet_can_complete_an_ungraded_diagnostic(self):
        card = Scorecard(DIGEST)
        path = self.saved_life(card, ["plan-predict"])
        receipt = json.loads(path.read_bytes())
        grade = receipt["cases"]["plan-predict"]["rehearsal"]
        grade["disclosed_probe_points"] = None
        for block in grade["blocks"].values():
            block["paired_diagnostic_milestones"] = None
        path.write_text(json.dumps(receipt), encoding="utf-8")
        card.bench(path)
        row = card.report()["cases"]["plan-predict"]
        self.assertIsNone(row["earned_points"])
        self.assertIn("scored native packet", row["unresolved"]["11"][0])
        cap = weight(card.roster["plan-predict"])
        card.advanced(self.evidence("forecast", dict(
            candidate_sha256=DIGEST, rubric_sha256=MANIFEST, seeds=[11, 29],
            cases={"plan-predict": dict(
                weight=str(cap), disclosed_probe_points=str(cap / 4),
                blocks={str(seed): dict(unresolved=[], milestones=[True, False, False, False],
                                        packet_sha256=DESIGN)
                        for seed in (11, 29)},
            )},
        )))
        self.assertEqual(card.report()["cases"]["plan-predict"]["earned_points"], str(cap / 4))


if __name__ == "__main__":
    unittest.main()
