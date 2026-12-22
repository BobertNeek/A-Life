"""Unit tests for setting_evidence.py covering full catalog coverage, interpretable
edit/realized diffs, single vs multi-edit separation, honest small-sample/untested/
replicated/high-harm classification, seed overlap & selection caveats, clamp equivalence,
cross-device repeat deduplication, strict validation, accepted-JSON fallback, and path hygiene.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import setting_evidence  # noqa: E402
import test_experiment_scripts  # noqa: E402


def _base_realized(
    phenotype_hash: str = analyze.EXPECTED_CONTROL_PHENOTYPE_HASH,
    **overrides: object,
) -> dict:
    base = {
        "phenotype_hash": phenotype_hash,
        "foundation_weight_count": 32768,
        "inherited_dendritic_branches_template": 512,
        "inherited_sparse_edges_template": 12,
        "realized_dendritic_branches": 512,
        "realized_sparse_edges": 12,
        "active_recurrent_synapses": 24576,
        "motor_head_count": 1,
        "motor_head_width": 8,
        "motor_layout_schema": 1,
        "factorized_motor_channels": "[Locomotion]",
        "plasticity_enabled_recurrent_count": 24576,
        "learning_receptor_weights": [0.2, -1.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5],
        "decoder_lifetime_rate_policy": None,
        "recurrent_layer_waking_rates": [0.001] * 17,
        "vnext_config": {
            "gated_only_dendritic_atp": True,
            "max_ponder_microsteps": 6,
            "consequence_rollout_enabled": False,
            "consequence_rollout_gain": 0.0,
        },
        "vnext_flags": 119,
    }
    base.update(overrides)
    return base


def _audit_entry(
    vid: str,
    *,
    domain: str,
    group: str,
    edits: dict,
    status: str,
    changed_fields: list[str] | None = None,
    clamps: list[str] | None = None,
    build_error: str | None = None,
    realized: dict | None = None,
    notes: str = "",
) -> dict:
    return {
        "id": vid,
        "domain": domain,
        "group": group,
        "notes": notes,
        "edits": edits,
        "status": status,
        "build_error": build_error,
        "clamps": clamps or [],
        "changed_fields": changed_fields or [],
        "foundation_weights_preserved": True,
        "non_brain_chromosomes_preserved": True,
        "inherited_template_preserved": True,
        "realized": realized,
    }


def _make_trial(audit_row: dict, seed: int, **kwargs: object) -> dict:
    rep = test_experiment_scripts._fake_report(
        audit_row["id"],
        seed,
        edits=audit_row["edits"],
        phenotype_hash=(audit_row.get("realized") or {}).get("phenotype_hash"),
        audit_status=audit_row["status"],
        **kwargs,
    )
    rep["domain"] = audit_row["domain"]
    rep["group"] = audit_row["group"]
    rep["audit"] = copy.deepcopy(audit_row)
    return rep


class TestSettingEvidence(unittest.TestCase):
    def _build_rich_audit(self) -> list[dict]:
        ctrl_r = _base_realized()
        shared_motor_hash = "PhenotypeHash([shared_motor_4h_w56])"
        motor_r = _base_realized(
            phenotype_hash=shared_motor_hash,
            motor_head_count=4,
            motor_head_width=56,
            realized_sparse_edges=396,
            factorized_motor_channels="[Locomotion, Manipulation, Vocal, Posture]",
        )
        return [
            _audit_entry("control_r83", domain="control", group="control", edits={}, status="control", realized=ctrl_r),
            _audit_entry(
                "diag_neutral_sensory",
                domain="diagnostic",
                group="diagnostic",
                edits={"sensory_lobe_ratio": 0.215},
                status="unchanged_neutral",
                realized=copy.deepcopy(ctrl_r),
            ),
            _audit_entry(
                "diag_floor_dendrites_256",
                domain="diagnostic",
                group="diagnostic",
                edits={"dendritic_branch_capacity": 256},
                status="unchanged_neutral",
                clamps=["dendritic_branch_capacity: requested 256 -> realized 512 (inherited template floor 512)"],
                realized=copy.deepcopy(ctrl_r),
            ),
            _audit_entry(
                "diag_genetic_weight_var",
                domain="diagnostic",
                group="diagnostic",
                edits={"genetic_weight_variation": 0.95},
                status="unchanged_neutral",
                realized=_base_realized(phenotype_hash="PhenotypeHash([prior_only_diff])"),
            ),
            _audit_entry(
                "diag_invalid_zero_lr",
                domain="diagnostic",
                group="diagnostic",
                edits={"learning.base_learning_rate": 0.0},
                status="invalid_construction",
                build_error="scalar value is outside its allowed range",
                realized=None,
            ),
            # Single-edit: replicated harm (extinct/low survival in 2A & 2B)
            _audit_entry(
                "motor_width_1",
                domain="motor",
                group="single_locus",
                edits={"motor_head_width": 1},
                status="expressed_changed",
                changed_fields=["motor_head_width"],
                realized=_base_realized(phenotype_hash="PhenotypeHash([mw1])", motor_head_width=1),
            ),
            # Single-edit: replicated benefit candidate in 2A & 2B + tested in 2C & 3
            _audit_entry(
                "credit_pain_0",
                domain="plasticity_learning",
                group="single_locus",
                edits={"receptor.1": 0.0},
                status="expressed_changed",
                changed_fields=["learning_receptor_weights"],
                realized=_base_realized(
                    phenotype_hash="PhenotypeHash([cp0])",
                    learning_receptor_weights=[0.2, 0.0, 1.0, -0.5, 0.2, 0.0, 0.5, -0.5],
                ),
            ),
            # Single-edit: replicated near baseline in 2A & 2B
            _audit_entry(
                "decoder_rate_0",
                domain="plasticity_learning",
                group="single_locus",
                edits={"decoder_lifetime_rate_policy": 0.0},
                status="expressed_changed",
                changed_fields=["decoder_lifetime_rate_policy"],
                realized=_base_realized(
                    phenotype_hash="PhenotypeHash([dr0])",
                    decoder_lifetime_rate_policy={
                        "action_candidate_scale": 0.0,
                        "cognitive_context_scale": 1.0,
                        "memory_context_scale": 1.0,
                        "speech_payload_scale": 1.0,
                        "action_candidate_family_scales": [None] * 8,
                    },
                ),
            ),
            # Single-edit: exploratory high-harm candidate (eliminated after 2A, no 2B)
            _audit_entry(
                "plast_0",
                domain="plasticity_learning",
                group="single_locus",
                edits={"plasticity": 0.0},
                status="expressed_changed",
                changed_fields=["plasticity_enabled_recurrent_count", "recurrent_layer_waking_rates"],
                realized=_base_realized(
                    phenotype_hash="PhenotypeHash([p0])",
                    plasticity_enabled_recurrent_count=0,
                    recurrent_layer_waking_rates=[0.0] * 17,
                ),
            ),
            # Single-edit: untested runnable variant
            _audit_entry(
                "dend_4096",
                domain="dendrites",
                group="single_locus",
                edits={"dendritic_branch_capacity": 4096},
                status="expressed_changed",
                changed_fields=["realized_dendritic_branches"],
                realized=_base_realized(phenotype_hash="PhenotypeHash([d4096])", realized_dendritic_branches=4096),
            ),
            # Coupled 2-key edit in single_locus group
            _audit_entry(
                "vnext_rollout_on",
                domain="inherited_wiring",
                group="single_locus",
                edits={"vnext.consequence_rollout_enabled": True, "vnext.consequence_rollout_gain": 1.0},
                status="expressed_changed",
                changed_fields=["vnext_config", "vnext_flags"],
                realized=_base_realized(
                    phenotype_hash="PhenotypeHash([rollout])",
                    vnext_config={
                        "gated_only_dendritic_atp": True,
                        "max_ponder_microsteps": 6,
                        "consequence_rollout_enabled": True,
                        "consequence_rollout_gain": 1.0,
                    },
                    vnext_flags=127,
                ),
            ),
            # Multi-edit canonical + clamped phenotype-duplicate twin
            _audit_entry(
                "int_motor_4h_w56",
                domain="interactions",
                group="interaction",
                edits={"motor_head_count": 4, "motor_head_width": 56},
                status="expressed_changed",
                changed_fields=["factorized_motor_channels", "motor_head_count", "motor_head_width", "realized_sparse_edges"],
                realized=copy.deepcopy(motor_r),
            ),
            _audit_entry(
                "int_motor_4h_w224_clamped",
                domain="interactions",
                group="clamped_interaction",
                edits={"motor_head_count": 4, "motor_head_width": 224},
                status="clamped_expressed",
                clamps=["motor_head_width: requested 224 -> realized 56 (motor planning area 224 / 4 heads)"],
                changed_fields=["factorized_motor_channels", "motor_head_count", "motor_head_width", "realized_sparse_edges"],
                realized=copy.deepcopy(motor_r),
            ),
        ]

    def test_full_multistage_evidence_csv_and_markdown(self) -> None:
        audit_rows = self._build_rich_audit()
        by_id = {r["id"]: r for r in audit_rows}
        s2a_seeds = [101, 102, 103, 104, 105, 106]
        s2b_seeds = [201, 202, 203, 204, 205, 206]
        s2c_seeds = [201, 202, 203, 204]
        s3_seeds = [201, 202, 203, 204]

        with tempfile.TemporaryDirectory() as td:
            lab = Path(td) / "R83-synthetic-run"
            (lab / "stage2a").mkdir(parents=True)
            (lab / "stage2b").mkdir(parents=True)
            (lab / "stage2c_30k").mkdir(parents=True)
            (lab / "stage3_normal_gpu").mkdir(parents=True)

            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            (lab / "experiment_meta.json").write_text(
                json.dumps({"run_id": "R83-synthetic-run", "checkpoint_sha256": analyze.EXPECTED_R83_SHA256}),
                encoding="utf-8",
            )
            (lab / "stage2b_plan.json").write_text(
                json.dumps({
                    "stage2b_scope": "stratified_6seed_confirmation",
                    "extra_seeds": s2b_seeds,
                    "target_ids": ["control_r83", "motor_width_1", "credit_pain_0", "decoder_rate_0", "vnext_rollout_on"],
                    "audited_early_rejections": ["motor_width_1"],
                    "eliminated_variants": ["plast_0"],
                    "selection_reasons": {
                        "control_r83": "matched_control",
                        "motor_width_1": "audited_early_rejection",
                        "credit_pain_0": "top_signal",
                        "decoder_rate_0": "domain_coverage",
                        "vnext_rollout_on": "key_stress_panel",
                    },
                }),
                encoding="utf-8",
            )
            (lab / "stage2c_plan.json").write_text(
                json.dumps({"focal_ids": ["control_r83", "credit_pain_0"], "seeds": s2c_seeds, "ticks": 30000}),
                encoding="utf-8",
            )
            (lab / "stage3_plan.json").write_text(
                json.dumps({"focal_ids": ["control_r83", "credit_pain_0"], "seeds": s3_seeds, "ticks": 18000}),
                encoding="utf-8",
            )

            # Stage 2A trials (including T4+L4 cross-device technical repeats on control seed 101)
            for s in s2a_seeds:
                (lab / "stage2a" / f"ctrl_t4_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True, adapter_name="Tesla T4")),
                    encoding="utf-8",
                )
                if s == 101:
                    (lab / "stage2a" / f"ctrl_l4_{s}.json").write_text(
                        json.dumps(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True, adapter_name="NVIDIA L4")),
                        encoding="utf-8",
                    )
                (lab / "stage2a" / f"mw1_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["motor_width_1"], s, alive=0, gen2=0, gen3=0, meals=10, starved=4, extinct_at=4000, grad=False)),
                    encoding="utf-8",
                )
                (lab / "stage2a" / f"cp0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=15, gen2=7, gen3=5, meals=160, starved=0, starved_after_meal=False)),
                    encoding="utf-8",
                )
                (lab / "stage2a" / f"dr0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )
                (lab / "stage2a" / f"p0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["plast_0"], s, alive=0, gen2=0, gen3=0, meals=8, starved=4, extinct_at=3500, grad=False)),
                    encoding="utf-8",
                )
                # vnext_rollout_on: positive in 2A, reverses in 2B -> mixed_or_unreplicated
                (lab / "stage2a" / f"ro_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["vnext_rollout_on"], s, alive=14, gen2=6, gen3=4, meals=140, starved=0)),
                    encoding="utf-8",
                )
                # Motor canonical + clamped duplicate match identically
                (lab / "stage2a" / f"m56_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["int_motor_4h_w56"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )
                (lab / "stage2a" / f"m224_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["int_motor_4h_w224_clamped"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )

            # Stage 2B fresh confirmation (disjoint seeds)
            for s in s2b_seeds:
                (lab / "stage2b" / f"ctrl_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )
                (lab / "stage2b" / f"mw1_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["motor_width_1"], s, alive=0, gen2=0, gen3=0, meals=12, starved=4, extinct_at=4200, grad=False)),
                    encoding="utf-8",
                )
                (lab / "stage2b" / f"cp0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=14, gen2=6, gen3=4, meals=150, starved=0, starved_after_meal=False)),
                    encoding="utf-8",
                )
                (lab / "stage2b" / f"dr0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10, gen2=4, gen3=2, meals=120, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )
                # Reverses/vanishes in 2B -> mixed_or_unreplicated
                (lab / "stage2b" / f"ro_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["vnext_rollout_on"], s, alive=9, gen2=4, gen3=2, meals=115, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )

            # Stage 2C (30k) sharing Stage 2B seeds
            for s in s2c_seeds:
                (lab / "stage2c_30k" / f"ctrl_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["control_r83"], s, ticks_requested=30000, alive=9, gen2=4, gen3=3, starved=1, starved_after_meal=True)),
                    encoding="utf-8",
                )
                (lab / "stage2c_30k" / f"cp0_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["credit_pain_0"], s, ticks_requested=30000, alive=13, gen2=6, gen3=5, starved=0)),
                    encoding="utf-8",
                )

            # Stage 3 (W=1 normal GPU) sharing Stage 2B seeds with live GPU timing & throttling
            for s in s3_seeds:
                c3 = _make_trial(by_id["control_r83"], s, controlled_gpu_time_ns=None, alive=10, starved=1, starved_after_meal=True)
                c3["gpu_telemetry"]["mean_reported_gpu_time_ns"] = 2_400_000.0
                c3["gpu_telemetry"]["throttle_full_count"] = 850
                c3["gpu_telemetry"]["throttle_reduced_count"] = 120
                c3["gpu_telemetry"]["throttle_essential_only_count"] = 30
                (lab / "stage3_normal_gpu" / f"ctrl_{s}.json").write_text(json.dumps(c3), encoding="utf-8")

                v3 = _make_trial(by_id["credit_pain_0"], s, controlled_gpu_time_ns=None, alive=13, starved=0)
                v3["gpu_telemetry"]["mean_reported_gpu_time_ns"] = 2_600_000.0
                v3["gpu_telemetry"]["throttle_full_count"] = 800
                v3["gpu_telemetry"]["throttle_reduced_count"] = 150
                v3["gpu_telemetry"]["throttle_essential_only_count"] = 50
                (lab / "stage3_normal_gpu" / f"cp0_{s}.json").write_text(json.dumps(v3), encoding="utf-8")

            out_csv = Path(td) / "out" / "evidence.csv"
            out_md = Path(td) / "out" / "evidence.md"
            bundle = setting_evidence.generate_setting_evidence(lab, out_csv=out_csv, out_md=out_md)

            self.assertEqual(bundle["catalog_total"], len(audit_rows))
            with out_csv.open("r", encoding="utf-8", newline="") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), len(audit_rows))
            by_vid = {r["variant_id"]: r for r in csv_rows}

            # Verify statuses across all categories
            self.assertEqual(by_vid["control_r83"]["evidence_status"], "control_baseline")
            self.assertEqual(by_vid["diag_neutral_sensory"]["evidence_status"], "not_run_unchanged_neutral")
            self.assertEqual(by_vid["diag_floor_dendrites_256"]["evidence_status"], "not_run_unchanged_neutral")
            self.assertEqual(by_vid["diag_floor_dendrites_256"]["clamped"], "true")
            self.assertEqual(by_vid["diag_genetic_weight_var"]["phenotype_equivalence"], "no_expressed_change")
            self.assertEqual(by_vid["diag_invalid_zero_lr"]["evidence_status"], "not_run_invalid_construction")
            self.assertEqual(by_vid["motor_width_1"]["evidence_status"], "repeated_adverse_signal_fdr")
            self.assertEqual(by_vid["credit_pain_0"]["evidence_status"], "repeated_positive_signal_fdr")
            self.assertEqual(by_vid["decoder_rate_0"]["evidence_status"], "no_clear_signal_2a_2b")
            self.assertIn("not evidence of neutrality", by_vid["decoder_rate_0"]["seed_overlap_and_caveats"])
            self.assertEqual(by_vid["plast_0"]["evidence_status"], "exploratory_high_harm_candidate")
            self.assertEqual(by_vid["dend_4096"]["evidence_status"], "untested")
            self.assertEqual(by_vid["vnext_rollout_on"]["evidence_status"], "unrepeated_or_mixed_2a_2b")
            self.assertEqual(by_vid["vnext_rollout_on"]["edit_scope"], "multi_edit_coupled")
            self.assertEqual(by_vid["int_motor_4h_w56"]["edit_scope"], "multi_edit")
            self.assertEqual(by_vid["int_motor_4h_w56"]["evidence_status"], "exploratory_no_clear_signal")
            self.assertEqual(by_vid["int_motor_4h_w56"]["stage2b_selection_role"], "omitted_by_stratified_2b")
            self.assertEqual(by_vid["int_motor_4h_w224_clamped"]["evidence_status"], "clamp_equivalence_check")
            self.assertEqual(by_vid["int_motor_4h_w224_clamped"]["independent_evidence"], "false")
            self.assertIn("duplicate_of:int_motor_4h_w56 (matched 6/6 shared seeds)", by_vid["int_motor_4h_w224_clamped"]["phenotype_equivalence"])

            # Verify BH fdr_q and Holm-Bonferroni holm_p are surfaced in CSV
            self.assertEqual(by_vid["motor_width_1"]["s2b_alive_q"], "0.0417")
            self.assertEqual(by_vid["motor_width_1"]["s2b_alive_holm"], "0.1250")
            self.assertEqual(by_vid["motor_width_1"]["s2b_min_core_q"], "0.0417")
            self.assertEqual(by_vid["motor_width_1"]["s2b_min_core_holm"], "0.1250")
            self.assertEqual(by_vid["credit_pain_0"]["s2b_alive_q"], "0.0417")
            self.assertEqual(by_vid["credit_pain_0"]["s2b_alive_holm"], "0.1250")
            self.assertEqual(by_vid["int_motor_4h_w224_clamped"]["s2a_alive_holm"], "")
            self.assertIn("2A: 6/6 extinct (ctrl 0/6)", by_vid["motor_width_1"]["extinction_warnings"])
            self.assertIn("2B: 6/6 extinct (ctrl 0/6)", by_vid["motor_width_1"]["extinction_warnings"])
            self.assertIn("WARNING: extinction observed", by_vid["motor_width_1"]["seed_overlap_and_caveats"])

            # Verify actual independent seed counts (no inflation from shared 2B/2C/3 seeds or T4/L4 repeats!)
            self.assertEqual(by_vid["control_r83"]["s2a_n"], "6")
            self.assertEqual(by_vid["control_r83"]["unique_seeds_all_stages"], "12")
            self.assertEqual(by_vid["credit_pain_0"]["unique_18k_ctrl_seeds"], "12")
            self.assertEqual(by_vid["credit_pain_0"]["unique_seeds_all_stages"], "12")
            self.assertIn("2C shares 4/4 seeds with 2B", by_vid["credit_pain_0"]["seed_overlap_and_caveats"])
            self.assertIn("Stage 3 shares 4/4 seeds with 2B", by_vid["credit_pain_0"]["seed_overlap_and_caveats"])

            # Verify interpretable realized changes
            self.assertIn("receptor[1:pain]:-1->0", by_vid["credit_pain_0"]["realized_changes"])
            self.assertIn("action_candidate_scale=0", by_vid["decoder_rate_0"]["realized_changes"])
            self.assertIn("vnext.consequence_rollout_enabled:false->true", by_vid["vnext_rollout_on"]["realized_changes"])
            self.assertIn("17/17 layers", by_vid["plast_0"]["realized_changes"])

            # Verify Stage 3 runtime cost and normal-vs-controlled comparison
            self.assertEqual(by_vid["credit_pain_0"]["s3_gpu_ms"], "2.60")
            self.assertEqual(by_vid["credit_pain_0"]["s3_throttle_red_ess"], "150/50")
            self.assertEqual(by_vid["credit_pain_0"]["s3_vs_ctrl_d_alive"], "-1.00")

            # Verify Markdown covers every single catalog entry, plain-language definitions, and leaks no machine paths
            md = out_md.read_text(encoding="utf-8")
            csv_txt = out_csv.read_text(encoding="utf-8")
            for vid in by_id:
                self.assertIn(f"`{vid}`", md)
            self.assertNotIn(str(td), md)
            self.assertNotIn(str(td), csv_txt)
            self.assertNotIn("replicated_near_baseline", md)
            self.assertNotIn("replicated_near_baseline", csv_txt)
            self.assertIn("## Evidence label definitions (plain language)", md)
            self.assertIn("NOT evidence of neutrality or equivalence", md)
            self.assertIn("Extinction warnings", md)
            self.assertIn("Do not infer individual gene effects from these rows", md)
            self.assertIn("no** composite viability score", md)
            self.assertIn("evidence.csv", md)

    def test_tiny_sample_stays_insufficient_even_when_extinct(self) -> None:
        audit_rows = self._build_rich_audit()[:6]  # control + 4 diagnostics + motor_width_1
        by_id = {r["id"]: r for r in audit_rows}
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            # Only 2 seeds for motor_width_1 (both extinct!)
            for s in (101, 102):
                (lab / "stage2a" / f"c_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["control_r83"], s, alive=10)), encoding="utf-8"
                )
                (lab / "stage2a" / f"m_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["motor_width_1"], s, alive=0, gen2=0, gen3=0, meals=0, starved=4, extinct_at=3000, grad=False)),
                    encoding="utf-8",
                )
            bundle = setting_evidence.build_setting_evidence(lab)
            row = next(r for r in bundle["rows"] if r["variant_id"] == "motor_width_1")
            self.assertEqual(row["s2a_n"], 2)
            self.assertEqual(row["evidence_status"], "insufficient_sample")
            self.assertIn("tiny sample n=2 (extinct 2/2; unreplicated)", row["seed_overlap_and_caveats"])

    def test_strict_validation_rejects_errors_and_raises_on_key_conflict(self) -> None:
        audit_rows = self._build_rich_audit()[:6]
        by_id = {r["id"]: r for r in audit_rows}
        # 1. Runtime error and failed birth never count as valid survival trials
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            (lab / "stage2a" / "c_101.json").write_text(
                json.dumps(_make_trial(by_id["control_r83"], 101, alive=10)), encoding="utf-8"
            )
            (lab / "stage2a" / "m_err.json").write_text(
                json.dumps(_make_trial(by_id["motor_width_1"], 101, alive=0, starved=4, extinct_at=500, grad=False, runtime_errors=["GPU lost"])),
                encoding="utf-8",
            )
            bundle = setting_evidence.build_setting_evidence(lab)
            row = next(r for r in bundle["rows"] if r["variant_id"] == "motor_width_1")
            self.assertEqual(row["s2a_n"], 0)
            self.assertEqual(row["evidence_status"], "untested")
            self.assertEqual(bundle["stages"]["stage2a"]["cohort"]["runtime_error_count"], 1)

        # 2. Genuine key conflict raises ValueError
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            c1 = _make_trial(by_id["control_r83"], 101, alive=10, meals=120)
            c2 = _make_trial(by_id["control_r83"], 101, alive=10, meals=129)
            (lab / "stage2a" / "c1.json").write_text(json.dumps(c1), encoding="utf-8")
            (lab / "stage2a" / "c2.json").write_text(json.dumps(c2), encoding="utf-8")
            with self.assertRaises(ValueError):
                setting_evidence.build_setting_evidence(lab)

    def test_accepted_analysis_json_fallback_and_cli(self) -> None:
        audit_rows = self._build_rich_audit()[:7]
        by_id = {r["id"]: r for r in audit_rows}
        s2a_rows = [
            analyze.extract_trial_metrics(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, starved=1, starved_after_meal=True))
            for s in range(1, 7)
        ] + [
            analyze.extract_trial_metrics(_make_trial(by_id["credit_pain_0"], s, alive=14, gen2=7, gen3=5, starved=0))
            for s in range(1, 7)
        ]
        s2a_analysis = analyze.analyze_paired_cohort(s2a_rows)

        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            (lab / "stage2a_analysis.json").write_text(json.dumps(s2a_analysis), encoding="utf-8")
            out_csv = lab / "out" / "table.csv"
            out_md = lab / "out" / "index.md"

            old_argv = sys.argv
            buf = io.StringIO()
            try:
                sys.argv = [
                    "setting_evidence.py",
                    "--lab-dir",
                    str(lab),
                    "--out-csv",
                    str(out_csv),
                    "--out-md",
                    str(out_md),
                ]
                with contextlib.redirect_stdout(buf):
                    setting_evidence.main()
            finally:
                sys.argv = old_argv

            self.assertTrue(out_csv.exists())
            self.assertTrue(out_md.exists())
            with out_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = {r["variant_id"]: r for r in csv.DictReader(fh)}
            self.assertEqual(rows["credit_pain_0"]["s2a_n"], "6")
            self.assertEqual(rows["credit_pain_0"]["evidence_status"], "exploratory_positive_candidate")
            self.assertEqual(rows["motor_width_1"]["evidence_status"], "untested")

    def test_four_seed_stage2b_never_near_baseline_or_repeated(self) -> None:
        """At n=4, even all 4/4 same-sign seeds cannot achieve two-sided p <= 0.05 (min 0.125)."""
        audit_rows = self._build_rich_audit()[:8]  # control + diags + motor_width_1, credit_pain_0, decoder_rate_0
        by_id = {r["id"]: r for r in audit_rows}
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "stage2b").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            (lab / "stage2b_plan.json").write_text(
                json.dumps({
                    "stage2b_scope": "stratified_4seed_confirmation",
                    "extra_seeds": [201, 202, 203, 204],
                    "target_ids": ["control_r83", "credit_pain_0", "decoder_rate_0"],
                }),
                encoding="utf-8",
            )
            for s in (101, 102, 103, 104, 105, 106):
                (lab / "stage2a" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10)), encoding="utf-8")
                (lab / "stage2a" / f"cp_{s}.json").write_text(json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=15)), encoding="utf-8")
                (lab / "stage2a" / f"dr_{s}.json").write_text(json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10)), encoding="utf-8")
            for s in (201, 202, 203, 204):
                (lab / "stage2b" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10)), encoding="utf-8")
                # All 4/4 strictly higher than control, yet n=4 cannot meet p<=0.05
                (lab / "stage2b" / f"cp_{s}.json").write_text(json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=15)), encoding="utf-8")
                # Identical to control on all 4 seeds -> still underpowered, NOT near_baseline!
                (lab / "stage2b" / f"dr_{s}.json").write_text(json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10)), encoding="utf-8")

            bundle = setting_evidence.build_setting_evidence(lab)
            by_vid = {r["variant_id"]: r for r in bundle["rows"]}
            self.assertEqual(by_vid["credit_pain_0"]["evidence_status"], "underpowered_2b_sample")
            self.assertEqual(by_vid["decoder_rate_0"]["evidence_status"], "underpowered_2b_sample")
            self.assertIn("exact two-sided p<=0.05 unattainable", by_vid["decoder_rate_0"]["seed_overlap_and_caveats"])

    def test_no_2a_or_overlapping_seeds_never_produce_repeated_signal(self) -> None:
        """A variant with no 2A or overlapping 2A/2B seeds must NEVER be labeled a repeated signal."""
        audit_rows = self._build_rich_audit()[:8]
        by_id = {r["id"]: r for r in audit_rows}
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "stage2b").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            # motor_width_1: ONLY in 2B (no 2A at all), all 6/6 extinct
            # credit_pain_0: in 2A (101..106) AND 2B (106, 202..206) -> overlaps on seed 106!
            (lab / "stage2b_plan.json").write_text(
                json.dumps({
                    "extra_seeds": [106, 202, 203, 204, 205, 206],
                    "target_ids": ["control_r83", "motor_width_1", "credit_pain_0"],
                }),
                encoding="utf-8",
            )
            for s in (101, 102, 103, 104, 105, 106):
                (lab / "stage2a" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10)), encoding="utf-8")
                (lab / "stage2a" / f"cp_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=0, gen2=0, gen3=0, meals=5, starved=4, extinct_at=3000, grad=False)),
                    encoding="utf-8",
                )
            for s in (106, 202, 203, 204, 205, 206):
                (lab / "stage2b" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10)), encoding="utf-8")
                (lab / "stage2b" / f"mw_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["motor_width_1"], s, alive=0, gen2=0, gen3=0, meals=5, starved=4, extinct_at=3000, grad=False)),
                    encoding="utf-8",
                )
                (lab / "stage2b" / f"cp_{s}.json").write_text(
                    json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=0, gen2=0, gen3=0, meals=5, starved=4, extinct_at=3000, grad=False)),
                    encoding="utf-8",
                )

            bundle = setting_evidence.build_setting_evidence(lab)
            by_vid = {r["variant_id"]: r for r in bundle["rows"]}
            self.assertEqual(by_vid["motor_width_1"]["evidence_status"], "single_stage_2b_only")
            self.assertIn("2B: 6/6 extinct", by_vid["motor_width_1"]["extinction_warnings"])
            self.assertEqual(by_vid["credit_pain_0"]["evidence_status"], "non_disjoint_2a_2b_seeds")
            self.assertIn("2B overlaps 1/6 seeds with 2A", by_vid["credit_pain_0"]["seed_overlap_and_caveats"])
            self.assertIn("2B: 6/6 extinct", by_vid["credit_pain_0"]["extinction_warnings"])

    def test_same_endpoint_requirement_unadjusted_candidate_and_single_world_extinction_warning(self) -> None:
        """Repeated signals require the SAME endpoint in both disjoint stages, flag unadjusted when BH q>0.05,
        and keep single-world extinctions visible as descriptive warnings."""
        audit_rows = self._build_rich_audit()[:10]  # includes motor_width_1, credit_pain_0, decoder_rate_0, plast_0, dend_4096
        by_id = {r["id"]: r for r in audit_rows}
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            (lab / "stage2b").mkdir()
            (lab / "variant_audit.json").write_text(
                json.dumps({"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(audit_rows), "variants": audit_rows}),
                encoding="utf-8",
            )
            (lab / "stage2b_plan.json").write_text(
                json.dumps({
                    "extra_seeds": [201, 202, 203, 204, 205, 206],
                    "target_ids": ["control_r83", "motor_width_1", "credit_pain_0", "decoder_rate_0", "dend_4096"],
                }),
                encoding="utf-8",
            )
            # 4 independent variants in 2B -> a lone variant with p_two_sided=0.03125 gets BH q=0.125, Holm=0.125 (unadjusted!)
            for s in (101, 102, 103, 104, 105, 106):
                (lab / "stage2a" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                # motor_width_1: adverse on alive_at_end in BOTH 2A and 2B, only 1 of 4 in 2B -> BH q=0.125 > 0.05 -> unadjusted candidate!
                (lab / "stage2a" / f"mw_{s}.json").write_text(json.dumps(_make_trial(by_id["motor_width_1"], s, alive=6, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                # credit_pain_0: adverse on gen2_born in 2A ONLY, and adverse on starved_after_prior_meal in 2B ONLY -> NOT same endpoint -> unrepeated_or_mixed_2a_2b!
                (lab / "stage2a" / f"cp_{s}.json").write_text(json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=10, gen2=1, gen3=2, starved=0)), encoding="utf-8")
                # decoder_rate_0: 1/6 single-world extinction in 2A, identical on other 5 seeds -> no clear signal, BUT visible extinction warning!
                if s == 101:
                    (lab / "stage2a" / f"dr_{s}.json").write_text(
                        json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=0, gen2=0, gen3=0, meals=10, starved=4, extinct_at=5000, grad=False)),
                        encoding="utf-8",
                    )
                else:
                    (lab / "stage2a" / f"dr_{s}.json").write_text(json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                # dend_4096: identical to control in 2A and 2B
                (lab / "stage2a" / f"d4_{s}.json").write_text(json.dumps(_make_trial(by_id["dend_4096"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")

            for s in (201, 202, 203, 204, 205, 206):
                (lab / "stage2b" / f"c_{s}.json").write_text(json.dumps(_make_trial(by_id["control_r83"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                (lab / "stage2b" / f"mw_{s}.json").write_text(json.dumps(_make_trial(by_id["motor_width_1"], s, alive=6, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                (lab / "stage2b" / f"cp_{s}.json").write_text(json.dumps(_make_trial(by_id["credit_pain_0"], s, alive=10, gen2=4, gen3=2, starved=2, starved_after_meal=True)), encoding="utf-8")
                (lab / "stage2b" / f"dr_{s}.json").write_text(json.dumps(_make_trial(by_id["decoder_rate_0"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")
                (lab / "stage2b" / f"d4_{s}.json").write_text(json.dumps(_make_trial(by_id["dend_4096"], s, alive=10, gen2=4, gen3=2, starved=0)), encoding="utf-8")

            out_csv = lab / "out" / "ev.csv"
            out_md = lab / "out" / "ev.md"
            setting_evidence.generate_setting_evidence(lab, out_csv=out_csv, out_md=out_md)
            with out_csv.open("r", encoding="utf-8", newline="") as fh:
                by_vid = {r["variant_id"]: r for r in csv.DictReader(fh)}
            md = out_md.read_text(encoding="utf-8")

            # motor_width_1: same-endpoint adverse in disjoint 2A+2B, but 2B BH q=0.125 > 0.05 -> unadjusted candidate!
            self.assertEqual(by_vid["motor_width_1"]["evidence_status"], "repeated_adverse_candidate_unadjusted")
            self.assertEqual(by_vid["motor_width_1"]["s2b_alive_q"], "0.1250")
            self.assertEqual(by_vid["motor_width_1"]["s2b_alive_holm"], "0.1250")
            self.assertIn("unadjusted nominal repeated adverse", by_vid["motor_width_1"]["seed_overlap_and_caveats"])

            # credit_pain_0: different adverse endpoints in 2A vs 2B -> NOT repeated!
            self.assertEqual(by_vid["credit_pain_0"]["evidence_status"], "unrepeated_or_mixed_2a_2b")

            # decoder_rate_0: single-world extinction in 2A stays visibly warned in CSV and Markdown!
            self.assertEqual(by_vid["decoder_rate_0"]["evidence_status"], "no_clear_signal_2a_2b")
            self.assertEqual(by_vid["decoder_rate_0"]["extinction_warnings"], "2A: 1/6 extinct (ctrl 0/6)")
            self.assertIn("WARNING: extinction observed (2A: 1/6 extinct (ctrl 0/6))", by_vid["decoder_rate_0"]["seed_overlap_and_caveats"])
            self.assertIn("`decoder_rate_0` (`no_clear_signal_2a_2b`): 2A: 1/6 extinct (ctrl 0/6).", md)


if __name__ == "__main__":
    unittest.main()
