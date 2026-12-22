"""Offline unit tests for the compact dual-mode R83 paired recheck harness (`paired_recheck.py`).

Shares `test_experiment_scripts._fake_report` and tests:
  - `--mode vocal`: default cohort (control + 8 Vocal + motor_width_1/motor_width_4/motor_heads_2),
    explicit subset, unchanged biology required on control & non-Vocal controls, selective exclusion
    of ONLY newly-added `eat_failure_counts`/`eat_pickups` when absent in old, raw Eat diagnostic
    validation, cause total reporting, and blocking on any real biological deviation
  - `--mode gameplay`: explicit `--variants` + control, intentional pre/post changes allowed,
    within-build matching enforced, never labeled isolated speech evidence
  - Fail-closed rejection of mixed modes/builds/pre-dirs/states/aliases, nested experiments,
    invalid/mismatched post filenames, conflicting vs exact duplicates, partial/errored/ATP-off/unpaired trials
  - Realistic malformed states, inactive Colab creds, mocked remote guards, and cross-adapter T4/L4 resume
  - Zero hardcoded/absolute local paths in generated manifests, plans, JSON summaries, and Markdown reports
  - Read-only integration against archived Stage 2A snapshots (including real T4/L4 controls)
"""

from __future__ import annotations

import contextlib
import copy
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402
import paired_recheck  # noqa: E402
import run_experiment  # noqa: E402
import test_experiment_scripts  # noqa: E402

REAL_LAB_DIR = colab_ops.DEFAULT_LAB_DIR
REAL_AUDIT_PATH = REAL_LAB_DIR / "variant_audit.json"
REAL_STAGE2A_DIR = REAL_LAB_DIR / "stage2a"

EXPECTED_8_VOCAL_IDS = [
    "motor_heads_3",
    "motor_heads_4",
    "int_motor_4h_w56",
    "int_motor_4h_w224_clamped",
    "int_motor_4h_w1",
    "int_sparse_budget_saturated",
    "rand_03_k3",
    "rand_16_k3",
]
EXPECTED_NON_VOCAL_CONTROLS = ["motor_width_1", "motor_width_4", "motor_heads_2"]


def _make_fake_binary_gz(dest: Path, payload: bytes) -> tuple[str, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wb") as fh:
        fh.write(payload)
    return colab_ops.sha256_file(dest), hashlib.sha256(payload).hexdigest()


def _make_synthetic_audit(path: Path) -> dict[str, Any]:
    """Minimal valid variant_audit.json with control, 3 non-vocal motor controls, 2 vocal + alias, and 1 foreign."""
    base_realized = {
        "phenotype_hash": analyze.EXPECTED_CONTROL_PHENOTYPE_HASH,
        "foundation_weight_count": 32768,
        "inherited_dendritic_branches_template": 512,
        "inherited_sparse_edges_template": 12,
        "realized_dendritic_branches": 512,
        "realized_sparse_edges": 12,
        "factorized_motor_channels": "[Locomotion]",
        "vnext_config": {"gated_only_dendritic_atp": True},
        "vnext_flags": 119,
    }
    alias_ph = "PhenotypeHash([009321e395a037ff, b7cf26b81bdbba13, b21d2fdfce957264, aace8a2782471539])"

    def row(vid: str, domain: str, group: str, edits: dict[str, Any], status: str, ph: str, channels: str, clamps: list[str] | None = None) -> dict[str, Any]:
        return {
            "id": vid, "domain": domain, "group": group, "notes": vid, "edits": edits,
            "status": status, "build_error": None, "clamps": clamps or [],
            "changed_fields": [] if status == "control" else ["motor_head_width"],
            "foundation_weights_preserved": True, "non_brain_chromosomes_preserved": True, "inherited_template_preserved": True,
            "realized": {**base_realized, "phenotype_hash": ph, "factorized_motor_channels": channels},
        }

    variants = [
        row("control_r83", "control", "control", {}, "control", analyze.EXPECTED_CONTROL_PHENOTYPE_HASH, "[Locomotion]"),
        row("motor_width_1", "motor", "single_locus", {"motor_head_width": 1}, "expressed_changed", "PhenotypeHash([aaaa1111])", "[Locomotion]"),
        row("motor_width_4", "motor", "single_locus", {"motor_head_width": 4}, "expressed_changed", "PhenotypeHash([aaaa2222])", "[Locomotion]"),
        row("motor_heads_2", "motor", "single_locus", {"motor_head_count": 2}, "expressed_changed", "PhenotypeHash([aaaa3333])", "[Locomotion, Manipulation]"),
        row("dend_4096", "capacity", "single_locus", {"dendritic_branch_capacity": 4096}, "expressed_changed", "PhenotypeHash([dddd4096])", "[Locomotion]"),
        row("motor_heads_4", "motor", "single_locus", {"motor_head_count": 4}, "expressed_changed", "PhenotypeHash([bbbb4444])", "[Locomotion, Manipulation, Vocal, Posture]"),
        row("int_motor_4h_w56", "interactions", "interaction", {"motor_head_count": 4, "motor_head_width": 56}, "expressed_changed", alias_ph, "[Locomotion, Manipulation, Vocal, Posture]"),
        row("int_motor_4h_w224_clamped", "interactions", "clamped_interaction", {"motor_head_count": 4, "motor_head_width": 224}, "clamped_expressed", alias_ph, "[Locomotion, Manipulation, Vocal, Posture]", ["motor_head_width clamped"]),
    ]
    doc = {"checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "total": len(variants), "variants": variants}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def _make_trial(
    audit_row: dict[str, Any],
    seed: int,
    *,
    adapter_name: str = "NVIDIA L4",
    elapsed_s: float = 400.0,
    rejected_actions: int = 2000,
    decision_ticks: int = 100000,
    meals: int = 130,
    starved: int = 1,
    alive: int = 10,
    gen2: int = 3,
    gen3: int = 2,
    failed_eat: int = 5,
    extinct_at: int | None = None,
    grad: bool = True,
    mean_atp_debit: float = 0.021,
    include_eat_diag: bool = False,
    eat_causes: dict[str, int] | None = None,
    eat_pickups: int = 3,
) -> dict[str, Any]:
    """Thin wrapper over `test_experiment_scripts._fake_report` injecting audit row + telemetry + optional Eat diag."""
    rep = test_experiment_scripts._fake_report(
        audit_row["id"],
        seed,
        edits=copy.deepcopy(audit_row["edits"]),
        alive=alive,
        gen2=gen2,
        gen3=gen3,
        meals=meals,
        starved=starved,
        failed_eat=failed_eat,
        extinct_at=extinct_at,
        grad=grad,
        adapter_name=adapter_name,
        phenotype_hash=audit_row["realized"]["phenotype_hash"],
        audit_status=audit_row["status"],
    )
    rep["domain"] = audit_row["domain"]
    rep["group"] = audit_row["group"]
    rep["audit"] = copy.deepcopy(audit_row)
    ticks_exec = rep["survivor"]["ticks_executed"]
    rep["survivor"]["elapsed_seconds"] = elapsed_s
    tele = rep["gpu_telemetry"]
    tele.update({
        "organism_decision_ticks": decision_ticks,
        "throttle_full_count": decision_ticks,
        "microstep_histogram": {"3": decision_ticks},
        "atp_bucket_nonzero_count": decision_ticks // 2,
        "mean_atp_debit": mean_atp_debit,
        "total_learning_updates": decision_ticks,
        "total_memory_updates": decision_ticks,
        "total_rejected_actions": rejected_actions,
        "ticks_per_second": ticks_exec / elapsed_s,
    })
    if include_eat_diag:
        for ind in rep["survivor"]["individuals"].values():
            f_cnt = int(ind["failed_eat_attempts"])
            if f_cnt > 0:
                ind["eat_failure_counts"] = (
                    dict(eat_causes) if eat_causes is not None else {"food_out_of_reach": f_cnt - 1, "food_solid_obstruction": 1}
                )
            else:
                ind["eat_failure_counts"] = {}
            ind["eat_pickups"] = eat_pickups if f_cnt > 0 else 0
    return rep


def _populate_pair_dirs(
    td: Path,
    *,
    mode: str = "vocal",
    seeds: list[int],
    variants: list[str] | None = None,
    skip_alias: bool = False,
    pre_adapter: str = "Tesla T4",
    post_adapter: str = "NVIDIA L4",
    include_post_eat_diag: bool = True,
    ctrl_post_meal_delta: int = 0,
    non_vocal_post_meal_delta: int = 0,
    alias_diverge_in_post: bool = False,
) -> dict[str, Any]:
    audit_path = td / "variant_audit.json"
    _make_synthetic_audit(audit_path)
    cohort = paired_recheck.select_cohort(audit_path, mode=mode, variants=variants, skip_alias=skip_alias)
    audit_by_id = cohort["audit_by_id"]

    bin_gz = td / f"r83_{mode}_post.gz"
    gz_sha, raw_sha = _make_fake_binary_gz(bin_gz, f"ELF-fake-{mode}-v2".encode())
    tag = paired_recheck.make_filename_tag(mode, gz_sha)
    post_slug = colab_ops.adapter_slug(post_adapter)

    pre_dir = td / "pre_stage2a"
    post_dir = td / f"post_{mode}"
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)

    manifest = paired_recheck.verify_or_init_manifest(
        post_dir, mode=mode, binary_gz=bin_gz, binary_gz_sha256=gz_sha,
        binary_uncompressed_sha256=raw_sha, cohort=cohort, seeds=seeds,
        skip_alias=skip_alias, pre_dir=pre_dir,
    )

    for idx, s in enumerate(seeds):
        ctrl_pre = _make_trial(
            audit_by_id["control_r83"], s, adapter_name=pre_adapter, elapsed_s=600.0,
            rejected_actions=2500 + idx * 100, meals=140 + idx * 5, alive=10 + idx, failed_eat=4,
        )
        ctrl_post = _make_trial(
            audit_by_id["control_r83"], s, adapter_name=post_adapter, elapsed_s=320.0,
            rejected_actions=2500 + idx * 100, meals=140 + idx * 5 + ctrl_post_meal_delta,
            alive=10 + idx, failed_eat=4, include_eat_diag=include_post_eat_diag,
            eat_causes={"food_out_of_reach": 3, "reachable_nonfood": 1}, eat_pickups=6,
        )
        (pre_dir / f"control_r83__s{s}__t18000__ctrl0__s2a.json").write_text(json.dumps(ctrl_pre), encoding="utf-8")
        (post_dir / f"control_r83__s{s}__t18000__ctrl0__{tag}_{post_slug}.json").write_text(json.dumps(ctrl_post), encoding="utf-8")

        for vid in cohort["non_control_ids"]:
            role = cohort["role_by_id"][vid]
            is_alias = vid == "int_motor_4h_w224_clamped"
            if role == "non_vocal_control":
                pre_rep = _make_trial(
                    audit_by_id[vid], s, adapter_name=pre_adapter, elapsed_s=580.0,
                    rejected_actions=2400, meals=125, alive=9, failed_eat=3,
                )
                post_rep = _make_trial(
                    audit_by_id[vid], s, adapter_name=post_adapter, elapsed_s=310.0,
                    rejected_actions=2400, meals=125 + non_vocal_post_meal_delta, alive=9, failed_eat=3,
                    include_eat_diag=include_post_eat_diag,
                    eat_causes={"food_out_of_reach": 2, "food_solid_obstruction": 1}, eat_pickups=4,
                )
            else:
                pre_ext = 16000 if (idx == 1 and vid in ("int_motor_4h_w56", "int_motor_4h_w224_clamped")) else None
                pre_rep = _make_trial(
                    audit_by_id[vid], s, adapter_name=pre_adapter, elapsed_s=550.0,
                    rejected_actions=98000 if mode == "vocal" else 3000,
                    meals=70 if pre_ext is None else 45, starved=5, alive=4 if pre_ext is None else 0,
                    gen2=2 if pre_ext is None else 1, gen3=1 if pre_ext is None else 0,
                    failed_eat=6, extinct_at=pre_ext, grad=(pre_ext is None and idx == 0),
                )
                post_meals = 135 + (7 if (is_alias and alias_diverge_in_post) else 0)
                post_rep = _make_trial(
                    audit_by_id[vid], s, adapter_name=post_adapter, elapsed_s=310.0,
                    rejected_actions=2600, meals=post_meals, starved=1, alive=10, gen2=3, gen3=2,
                    failed_eat=2, extinct_at=None, grad=True, include_eat_diag=include_post_eat_diag,
                    eat_causes={"food_out_of_reach": 1, "held_by_other": 1}, eat_pickups=5,
                )
            (pre_dir / f"{vid}__s{s}__t18000__ctrl0__s2a.json").write_text(json.dumps(pre_rep), encoding="utf-8")
            (post_dir / f"{vid}__s{s}__t18000__ctrl0__{tag}_{post_slug}.json").write_text(json.dumps(post_rep), encoding="utf-8")

    return {
        "audit_path": audit_path, "bin_gz": bin_gz, "gz_sha": gz_sha, "raw_sha": raw_sha,
        "tag": tag, "post_slug": post_slug, "pre_dir": pre_dir, "post_dir": post_dir,
        "cohort": cohort, "manifest": manifest,
    }


def _assert_no_local_paths(testcase: unittest.TestCase, text: str, forbidden: list[Path]) -> None:
    for p in forbidden:
        s = str(p.resolve())
        testcase.assertNotIn(s, text)
        testcase.assertNotIn(s.replace("\\", "/"), text)
    testcase.assertNotRegex(text, r"[A-Za-z]:\\")


class TestPairedRecheck(unittest.TestCase):
    def test_cohort_selection_vocal_and_gameplay_on_real_audit(self) -> None:
        if not REAL_AUDIT_PATH.is_file():
            self.skipTest("Real variant_audit.json not present.")
        c_voc = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal")
        self.assertEqual(c_voc["vocal_variant_ids"], EXPECTED_8_VOCAL_IDS)
        self.assertEqual(c_voc["non_vocal_control_ids"], EXPECTED_NON_VOCAL_CONTROLS)
        self.assertEqual(c_voc["selected_variant_ids"], ["control_r83"] + EXPECTED_8_VOCAL_IDS + EXPECTED_NON_VOCAL_CONTROLS)
        self.assertEqual(c_voc["unchanged_required_ids"], ["control_r83"] + EXPECTED_NON_VOCAL_CONTROLS)
        self.assertEqual(c_voc["included_clamp_aliases"], {"int_motor_4h_w224_clamped": "int_motor_4h_w56"})
        self.assertEqual(len(paired_recheck.build_ordered_jobs(c_voc["selected_specs"], paired_recheck.STAGE2A_SEEDS, tag="t")), 72)

        # --skip-alias drops only clamp alias (11 * 6 = 66 jobs)
        c_no_alias = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal", skip_alias=True)
        self.assertNotIn("int_motor_4h_w224_clamped", c_no_alias["selected_variant_ids"])
        self.assertEqual(len(c_no_alias["selected_variant_ids"]), 11)

        # Explicit subset in vocal mode + foreign rejected
        c_sub = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal", variants="motor_heads_4,motor_width_1")
        self.assertEqual(c_sub["selected_variant_ids"], ["control_r83", "motor_heads_4", "motor_width_1"])
        self.assertEqual(c_sub["unchanged_required_ids"], ["control_r83", "motor_width_1"])
        with self.assertRaises(paired_recheck.RecheckValidationError):
            paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal", variants="dend_4096")

        # Gameplay mode requires explicit variants, allows any audited runnable variant, never requires unchanged biology
        with self.assertRaises(paired_recheck.RecheckValidationError):
            paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="gameplay")
        c_gp = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="gameplay", variants="dend_4096,motor_heads_4")
        self.assertEqual(c_gp["selected_variant_ids"], ["control_r83", "dend_4096", "motor_heads_4"])
        self.assertEqual(c_gp["unchanged_required_ids"], [])
        c_gp_ctrl = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="gameplay", variants="control_r83")
        self.assertEqual(c_gp_ctrl["selected_variant_ids"], ["control_r83"])

        # Alias conflicts rejected
        with self.assertRaises(paired_recheck.RecheckValidationError):
            paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="gameplay", variants="int_motor_4h_w224_clamped")
        with self.assertRaises(paired_recheck.RecheckValidationError):
            paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal", variants="int_motor_4h_w56,int_motor_4h_w224_clamped", skip_alias=True)

    def test_vocal_mode_passes_with_eat_diagnostics_reports_causes_and_blocks_real_diffs(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_pair_dirs(td, mode="vocal", seeds=seeds, include_post_eat_diag=True)
            out_json = env["post_dir"] / "_paired_recheck_summary.json"
            out_md = env["post_dir"] / "_paired_recheck_report.md"

            summary = paired_recheck.analyze_paired_recheck(
                env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"],
                seeds=seeds, out_json=out_json, out_md=out_md,
            )
            self.assertEqual(summary["status"], "OK")
            self.assertTrue(summary["passed"])
            self.assertTrue(summary["isolated_speech_evidence"])
            self.assertTrue(summary["unchanged_biology_check"]["passed"])
            self.assertEqual(
                summary["unchanged_biology_check"]["checked_variant_ids"],
                ["control_r83", "motor_width_1", "motor_width_4", "motor_heads_2"],
            )
            # Cause totals reported for control, non-vocal controls, and independent mutated variants
            ed = summary["eat_diagnostics_summary"]
            self.assertEqual(ed["control_post"]["eat_failure_cause_totals"], {"food_out_of_reach": 6, "reachable_nonfood": 2})
            self.assertEqual(ed["control_post"]["eat_pickups_total"], 12)
            self.assertEqual(ed["non_vocal_controls_post"]["eat_failure_cause_totals"], {"food_out_of_reach": 12, "food_solid_obstruction": 6})
            self.assertEqual(ed["mutated_independent_post"]["eat_failure_cause_totals"], {"food_out_of_reach": 4, "held_by_other": 4})
            self.assertEqual(summary["aggregate_independent_target"]["independent_variant_ids"], ["motor_heads_4", "int_motor_4h_w56"])

            # Zero developer/local absolute paths in written outputs
            for p in (env["post_dir"] / paired_recheck.MANIFEST_FILENAME, out_json, out_md):
                _assert_no_local_paths(self, p.read_text(encoding="utf-8"), [td, env["pre_dir"], env["post_dir"], env["bin_gz"]])
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("Eat Failure Causes & Pickups", md_txt)
            self.assertIn("food_out_of_reach=6", md_txt)
            self.assertIn("food_solid_obstruction=2", md_txt)

        # Control biological deviation -> BLOCKED (exit code 2)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729], ctrl_post_meal_delta=1)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = paired_recheck.main(["analyze", "--mode", "vocal", "--post-dir", str(env["post_dir"]), "--pre-dir", str(env["pre_dir"]), "--audit", str(env["audit_path"])])
            self.assertEqual(rc, 2)
            s = json.loads((env["post_dir"] / "_paired_recheck_summary.json").read_text(encoding="utf-8"))
            self.assertIn("control_pre_post_mismatch", [b["kind"] for b in s["blocking_issues"]])

        # Non-Vocal control (motor_width_1/motor_width_4/motor_heads_2) biological deviation -> BLOCKED!
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729], non_vocal_post_meal_delta=1)
            with self.assertRaises(paired_recheck.RecheckBlockingError):
                paired_recheck.analyze_paired_recheck(
                    env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"], fail_on_blocking=True
                )

        # If eat_failure_counts IS present in old AND differs in new -> NOT excluded, MUST BLOCK!
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729], include_post_eat_diag=True)
            pre_f = env["pre_dir"] / "control_r83__s104729__t18000__ctrl0__s2a.json"
            d = json.loads(pre_f.read_text(encoding="utf-8"))
            for ind in d["survivor"]["individuals"].values():
                f_cnt = int(ind["failed_eat_attempts"])
                ind["eat_failure_counts"] = {"other": f_cnt} if f_cnt > 0 else {}
                ind["eat_pickups"] = 6 if f_cnt > 0 else 0
            pre_f.write_text(json.dumps(d), encoding="utf-8")
            res = paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            self.assertEqual(res["status"], "BLOCKED")
            self.assertIn("control_pre_post_mismatch", [b["kind"] for b in res["blocking_issues"]])

        # Extra unknown field in post individual -> NOT excluded, MUST BLOCK!
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729], include_post_eat_diag=True)
            pf = env["post_dir"] / f"control_r83__s104729__t18000__ctrl0__{env['tag']}_{env['post_slug']}.json"
            d = json.loads(pf.read_text(encoding="utf-8"))
            d["survivor"]["individuals"]["1"]["unexpected_extra"] = 1
            pf.write_text(json.dumps(d), encoding="utf-8")
            res = paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            self.assertEqual(res["status"], "BLOCKED")

    def test_raw_eat_diagnostics_validation_rejects_malformed_values(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            doc = _make_synthetic_audit(td / "audit.json")
            ctrl_row = doc["variants"][0]
            base = _make_trial(ctrl_row, 104729, failed_eat=4, include_eat_diag=True, eat_causes={"food_out_of_reach": 3, "other": 1}, eat_pickups=2)
            self.assertEqual(paired_recheck.validate_eat_diagnostics(base), (True, "ok"))

            bad_cases = [
                ("neg_pickup", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_pickups", -1)),
                ("bool_pickup", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_pickups", True)),
                ("float_pickup", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_pickups", 1.5)),
                ("none_pickup", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_pickups", None)),
                ("bad_sum", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_failure_counts", {"other": 2})),
                ("neg_cause", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_failure_counts", {"other": 5, "missing_target": -1})),
                ("bool_cause", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_failure_counts", {"other": True, "missing_target": 3})),
                ("blank_cause", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_failure_counts", {"": 4})),
                ("non_dict_causes", lambda r: r["survivor"]["individuals"]["1"].__setitem__("eat_failure_counts", [4])),
            ]
            for label, mut in bad_cases:
                r = copy.deepcopy(base)
                mut(r)
                ok, reason = paired_recheck.validate_eat_diagnostics(r)
                self.assertFalse(ok, msg=label)
                self.assertIn("eat_diagnostics_violation", reason, msg=label)

    def test_gameplay_mode_allows_world_changes_and_never_claims_isolated_speech(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_pair_dirs(
                td, mode="gameplay", seeds=seeds, variants=["dend_4096", "motor_heads_4"],
                ctrl_post_meal_delta=25, include_post_eat_diag=True,
            )
            out_json = env["post_dir"] / "_paired_recheck_summary.json"
            out_md = env["post_dir"] / "_paired_recheck_report.md"
            summary = paired_recheck.analyze_paired_recheck(
                env["post_dir"], env["pre_dir"], mode="gameplay", audit_path=env["audit_path"],
                out_json=out_json, out_md=out_md,
            )
            self.assertEqual(summary["status"], "OK")
            self.assertTrue(summary["passed"])
            self.assertFalse(summary["isolated_speech_evidence"])
            self.assertFalse(summary["unchanged_biology_check"]["required"])
            self.assertAlmostEqual(summary["control_summary"]["post_minus_pre"]["meals_eaten"]["mean_diff"], 25.0)
            self.assertIn("dend_4096", summary["per_setting"])
            self.assertIn("motor_heads_4", summary["per_setting"])
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("NOT Isolated Speech Evidence", md)
            self.assertIn("N/A (gameplay mode)", md)
            _assert_no_local_paths(self, md, [td, env["pre_dir"], env["post_dir"], env["bin_gz"]])

            # Reject analyzing gameplay dir with --mode vocal
            with self.assertRaises(paired_recheck.RecheckValidationError) as ctx:
                paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            self.assertIn("Mode mixing blocked", str(ctx.exception))

    def test_reject_mixing_modes_builds_aliases_nesting_filenames_duplicates_and_bad_trials(self) -> None:
        # 1. Mixing modes, builds, pre_dir, and alias policy on resume
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729])
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.verify_or_init_manifest(
                    env["post_dir"], mode="gameplay", binary_gz=env["bin_gz"],
                    binary_gz_sha256=env["gz_sha"], binary_uncompressed_sha256=env["raw_sha"],
                    cohort=env["cohort"], seeds=[104729], skip_alias=False, pre_dir=env["pre_dir"],
                )
            bin2 = td / "other.gz"
            gz2, raw2 = _make_fake_binary_gz(bin2, b"different-build")
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.verify_or_init_manifest(
                    env["post_dir"], mode="vocal", binary_gz=bin2, binary_gz_sha256=gz2,
                    binary_uncompressed_sha256=raw2, cohort=env["cohort"], seeds=[104729],
                    skip_alias=False, pre_dir=env["pre_dir"],
                )
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.verify_or_init_manifest(
                    env["post_dir"], mode="vocal", binary_gz=env["bin_gz"],
                    binary_gz_sha256=env["gz_sha"], binary_uncompressed_sha256=env["raw_sha"],
                    cohort=env["cohort"], seeds=[104729], skip_alias=True, pre_dir=env["pre_dir"],
                )
            other_pre = td / "other_pre"
            other_pre.mkdir()
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.verify_or_init_manifest(
                    env["post_dir"], mode="vocal", binary_gz=env["bin_gz"],
                    binary_gz_sha256=env["gz_sha"], binary_uncompressed_sha256=env["raw_sha"],
                    cohort=env["cohort"], seeds=[104729], skip_alias=False, pre_dir=other_pre,
                )

            # Nested experiment blocked (child inside existing manifest dir & parent containing manifest)
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.validate_isolation_paths(out_dir=env["post_dir"] / "nested_child", pre_dir=env["pre_dir"])
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.validate_isolation_paths(out_dir=td, pre_dir=other_pre)

        # 2. Exact duplicate accepted; conflicting duplicate and bad post filenames rejected
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_pair_dirs(td, mode="vocal", seeds=[104729])
            orig = env["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}_l4.json"
            dup_noslug = env["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}.json"
            dup_noslug.write_bytes(orig.read_bytes())
            ok_res = paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            self.assertEqual(ok_res["integrity"]["post_coverage"]["exact_duplicate_count"], 1)

            # Conflicting duplicate at same valid filename pattern -> blocked
            d = json.loads(orig.read_text(encoding="utf-8"))
            d["survivor"]["survival_and_physiology"]["meals_eaten"] += 3
            dup_noslug.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            dup_noslug.unlink()

            # Bogus filename / adapter slug mismatch / Stage2A filename -> blocked
            for bad_name in (
                f"motor_heads_4__dup__s104729__t18000__ctrl0__{env['tag']}.json",
                f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}_t4.json",
                "motor_heads_4__s104729__t18000__ctrl0__s2a.json",
            ):
                bad_p = env["post_dir"] / bad_name
                bad_p.write_bytes(orig.read_bytes())
                with self.assertRaises(paired_recheck.RecheckValidationError, msg=bad_name):
                    paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
                bad_p.unlink()

        # 3. Unpaired adapter, partial truncated, runtime error, ATP off, alias divergence -> rejected/blocked
        for label, mutator, exc_cls in (
            ("unpaired_adapter", lambda e: _rewrite(e["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{e['tag']}_l4.json", lambda d: d["survivor"]["hardware"].__setitem__("adapter_name", "Tesla T4"), rename_to=lambda p: p.with_name(p.name.replace("_l4.json", "_t4.json"))), paired_recheck.RecheckValidationError),
            ("partial_truncated", lambda e: _rewrite(e["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{e['tag']}_l4.json", lambda d: (d["survivor"].__setitem__("ticks_executed", 9000), d["gpu_telemetry"].__setitem__("ticks_per_second", 9000 / d["survivor"]["elapsed_seconds"]))), paired_recheck.RecheckValidationError),
            ("runtime_error", lambda e: _rewrite(e["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{e['tag']}_l4.json", lambda d: d["survivor"].__setitem__("runtime_errors", ["boom"])), paired_recheck.RecheckValidationError),
            ("atp_off", lambda e: _rewrite(e["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{e['tag']}_l4.json", lambda d: d["gpu_telemetry"].__setitem__("mean_atp_debit", 0.0)), paired_recheck.RecheckValidationError),
        ):
            with tempfile.TemporaryDirectory() as td_s:
                env = _populate_pair_dirs(Path(td_s), mode="vocal", seeds=[104729])
                mutator(env)
                with self.assertRaises(exc_cls, msg=label):
                    paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])

        with tempfile.TemporaryDirectory() as td_s:
            env = _populate_pair_dirs(Path(td_s), mode="vocal", seeds=[104729], alias_diverge_in_post=True)
            res = paired_recheck.analyze_paired_recheck(env["post_dir"], env["pre_dir"], mode="vocal", audit_path=env["audit_path"])
            self.assertEqual(res["status"], "BLOCKED")
            self.assertIn("alias_equivalence_mismatch_post", [b["kind"] for b in res["blocking_issues"]])

    def test_malformed_states_inactive_creds_and_mocked_remote_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            b1, b2 = td / "b1.gz", td / "b2.gz"
            _make_fake_binary_gz(b1, b"bin-one")
            _make_fake_binary_gz(b2, b"bin-two")
            good_key = td / "colab_ed25519"
            good_key.write_text("dummy-key", encoding="utf-8")
            empty_key = td / "empty_key"
            empty_key.write_text("", encoding="utf-8")
            sf = td / "state.json"

            bad_states: list[tuple[str, str]] = [
                ("corrupt_json", "{not-json"),
                ("list_root", "[]"),
                ("missing_session", json.dumps({"key": str(good_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256})),
                ("wrong_ckpt", json.dumps({"session": "s1", "key": str(good_key), "checkpoint_sha256": "deadbeef", "binary_gz": str(b1)})),
                ("missing_key", json.dumps({"session": "s1", "key": str(td / "no_key"), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": str(b1)})),
                ("empty_key", json.dumps({"session": "s1", "key": str(empty_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": str(b1)})),
                ("bad_hardware", json.dumps({"session": "s1", "key": str(good_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": str(b1), "hardware": ["not-dict"]})),
                ("bad_bin_type", json.dumps({"session": "s1", "key": str(good_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": 123})),
                ("mode_conflict", json.dumps({"session": "s1", "key": str(good_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": str(b1), "recheck_mode": "gameplay"})),
            ]
            for label, payload in bad_states:
                sf.write_text(payload, encoding="utf-8")
                with self.assertRaises(paired_recheck.RecheckValidationError, msg=label):
                    paired_recheck.validate_session_state(sf, binary_gz=b1, mode="vocal")

            # Mismatched binary_gz SHA
            sf.write_text(json.dumps({"session": "s1", "key": str(good_key), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256, "binary_gz": str(b1)}), encoding="utf-8")
            with self.assertRaises(paired_recheck.RecheckValidationError):
                paired_recheck.validate_session_state(sf, binary_gz=b2, mode="vocal")

        # Inactive credentials / session not active
        with mock.patch.object(colab_ops, "list_active_colab_sessions", return_value=None):
            with self.assertRaises(paired_recheck.RecheckValidationError) as ctx:
                paired_recheck.verify_active_colab_credentials("sess-1")
            self.assertIn("Inactive Colab credentials", str(ctx.exception))
        with mock.patch.object(colab_ops, "list_active_colab_sessions", return_value=["other-sess"]):
            with self.assertRaises(paired_recheck.RecheckValidationError) as ctx:
                paired_recheck.verify_active_colab_credentials("sess-1")
            self.assertIn("not active", str(ctx.exception))

        # A fresh session must not reject its own artifact probe as a worker.
        import re

        def probe(_session, _key, cmd, **_kwargs):
            pattern = re.search(r"pgrep -fc '([^']+)'", cmd).group(1)
            self.assertIsNone(re.search(pattern, "bash -c " + cmd))
            self.assertIsNotNone(re.search(pattern, "/content/work/r83_arch_experiment run-batch --jobs test"))
            self.assertIsNone(re.search(pattern, "/content/work/r83_arch_experiment_backup run-batch"))
            stdout = f"BIN_SHA256=cafe\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n"
            return subprocess.CompletedProcess(["colab"], 0, stdout=stdout.encode())

        with mock.patch.object(colab_ops, "run_ssh", side_effect=probe):
            result = paired_recheck.verify_remote_session_artifacts(
                "sess", Path("k"), expected_binary_uncompressed_sha256="cafe",
                expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256, remote_stage_name="recheck_vocal_12345678",
            )
            self.assertEqual(result["active_procs"], 0)

        # Mocked remote guards: wrong binary SHA, wrong checkpoint SHA, active foreign procs, malformed probe
        for label, stdout_txt, expect_sub in (
            ("bad_bin", f"BIN_SHA256=dead\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n", "Remote binary SHA-256"),
            ("bad_ckpt", "BIN_SHA256=cafe\nCKPT_SHA256=bad\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n", "Remote checkpoint SHA-256"),
            ("busy_vm", f"BIN_SHA256=cafe\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=4\n", "refusing to interfere"),
            ("malformed_probe", "garbage", "Malformed remote process probe"),
        ):
            cp = subprocess.CompletedProcess(["colab"], 0, stdout=stdout_txt.encode(), stderr=b"")
            with mock.patch.object(colab_ops, "run_ssh", return_value=cp):
                with self.assertRaises(paired_recheck.RecheckValidationError, msg=label) as ctx:
                    paired_recheck.verify_remote_session_artifacts(
                        "sess", Path("k"), expected_binary_uncompressed_sha256="cafe",
                        expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256, remote_stage_name="recheck_vocal_12345678",
                    )
                self.assertIn(expect_sub, str(ctx.exception), msg=label)

    def test_cross_adapter_t4_l4_resumable_run_no_clobbering(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_pair_dirs(td, mode="vocal", seeds=seeds, variants=["motor_heads_4", "motor_width_1"])
            for f in list(env["post_dir"].glob("*.json")):
                f.unlink()

            state_file = td / "isolated_state" / "recheck_session.json"
            key_file = td / "isolated_state" / "ssh" / "colab_ed25519"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            key_file.write_text("dummy-test-key", encoding="utf-8")

            def write_state(sess: str, adapter: str, slug: str) -> dict[str, Any]:
                payload = {
                    "session": sess, "gpu": slug.upper(), "key": str(key_file),
                    "binary_gz": str(env["bin_gz"]), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
                    "hardware": {"adapter_name": adapter, "adapter_slug": slug, "ckpt_present": True, "binary_present": True},
                }
                state_file.write_text(json.dumps(payload), encoding="utf-8")
                return payload

            dispatched: list[tuple[str, list[dict[str, Any]]]] = []

            def make_fake_stage(adapter: str):
                def _run_stage(sf, stage_name, jobs, workers, local_out_dir, **kwargs):
                    dispatched.append((adapter, list(jobs)))
                    audit_by_id = env["cohort"]["audit_by_id"]
                    for j in jobs:
                        vid, s = j["variant"]["id"], int(j["seed"])
                        idx = seeds.index(s)
                        if vid == "control_r83":
                            rep = _make_trial(audit_by_id[vid], s, adapter_name=adapter, elapsed_s=315.0, rejected_actions=2500 + idx * 100, meals=140 + idx * 5, alive=10 + idx, failed_eat=4, include_eat_diag=True, eat_causes={"food_out_of_reach": 3, "reachable_nonfood": 1}, eat_pickups=6)
                        elif vid == "motor_width_1":
                            rep = _make_trial(audit_by_id[vid], s, adapter_name=adapter, elapsed_s=310.0, rejected_actions=2400, meals=125, alive=9, failed_eat=3, include_eat_diag=True, eat_causes={"food_out_of_reach": 2, "food_solid_obstruction": 1}, eat_pickups=4)
                        else:
                            rep = _make_trial(audit_by_id[vid], s, adapter_name=adapter, elapsed_s=305.0, rejected_actions=2600, meals=135, starved=1, alive=10, gen2=3, gen3=2, failed_eat=2, include_eat_diag=True, eat_causes={"food_out_of_reach": 1, "held_by_other": 1}, eat_pickups=5)
                        (local_out_dir / Path(j["out_path"]).name).write_text(json.dumps(rep), encoding="utf-8")
                    return local_out_dir
                return _run_stage

            ssh_ok = subprocess.CompletedProcess(
                ["colab"], 0,
                stdout=f"BIN_SHA256={env['raw_sha']}\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n".encode(),
                stderr=b"",
            )

            # Run 1 on NVIDIA L4 for seed 104729
            st1 = write_state("sess-l4", "NVIDIA L4", "l4")
            with (
                mock.patch.object(colab_ops, "list_active_colab_sessions", return_value=["sess-l4"]),
                mock.patch.object(colab_ops, "check_session_alive", return_value=(True, st1)),
                mock.patch.object(colab_ops, "run_ssh", return_value=ssh_ok),
                mock.patch.object(colab_ops, "run_remote_stage", side_effect=make_fake_stage("NVIDIA L4")),
                mock.patch.object(colab_ops, "start_gpu_session", side_effect=AssertionError("must never start")),
                mock.patch.object(colab_ops, "stop_gpu_session", side_effect=AssertionError("must never stop")),
                mock.patch.object(run_experiment, "current_session_adapter", return_value=("NVIDIA L4", "l4")),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    r1 = paired_recheck.run_paired_recheck(
                        mode="vocal", state_file=state_file, out_dir=env["post_dir"], pre_dir=env["pre_dir"],
                        audit_path=env["audit_path"], variants=["motor_heads_4", "motor_width_1"],
                        binary_gz=env["bin_gz"], seeds=[104729], expected_adapter="NVIDIA L4",
                    )
            self.assertEqual(r1["dispatched_jobs"], 3)
            self.assertTrue(r1["analysis"]["passed"])
            self.assertTrue(all(j["out_path"].endswith("_l4.json") for j in dispatched[0][1]))

            # Run 2 resumes on Tesla T4 for BOTH seeds -> skips seed 104729 (done on L4), runs seed 209441 with _t4.json!
            st2 = write_state("sess-t4", "Tesla T4", "t4")
            with (
                mock.patch.object(colab_ops, "list_active_colab_sessions", return_value=["sess-t4"]),
                mock.patch.object(colab_ops, "check_session_alive", return_value=(True, st2)),
                mock.patch.object(colab_ops, "run_ssh", return_value=ssh_ok),
                mock.patch.object(colab_ops, "run_remote_stage", side_effect=make_fake_stage("Tesla T4")),
                mock.patch.object(run_experiment, "current_session_adapter", return_value=("Tesla T4", "t4")),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    r2 = paired_recheck.run_paired_recheck(
                        mode="vocal", state_file=state_file, out_dir=env["post_dir"], pre_dir=env["pre_dir"],
                        audit_path=env["audit_path"], variants=["motor_heads_4", "motor_width_1"],
                        binary_gz=env["bin_gz"], seeds=seeds, expected_adapter="Tesla T4",
                    )
            self.assertEqual(r2["dispatched_jobs"], 3)
            self.assertTrue(r2["analysis"]["passed"])
            self.assertTrue(all(j["seed"] == 209441 and j["out_path"].endswith("_t4.json") for j in dispatched[1][1]))
            # Both _l4.json and _t4.json coexist cleanly without clobbering
            self.assertEqual(len(list(env["post_dir"].glob("*_l4.json"))), 3)
            self.assertEqual(len(list(env["post_dir"].glob("*_t4.json"))), 3)

    def test_real_archived_stage2a_readonly_with_t4_l4_controls_and_eat_diag(self) -> None:
        if not (REAL_AUDIT_PATH.is_file() and REAL_STAGE2A_DIR.is_dir()):
            self.skipTest("Real archived Stage 2A directory not present.")
        seeds_2 = [104729, 209441]
        needed = [
            REAL_STAGE2A_DIR / f"control_r83__s{s}__t18000__ctrl0__s2a_l4.json" for s in seeds_2
        ] + [
            REAL_STAGE2A_DIR / "control_r83__s104729__t18000__ctrl0__s2a.json",
            REAL_STAGE2A_DIR / "motor_width_1__s104729__t18000__ctrl0__s2a.json",
            REAL_STAGE2A_DIR / "motor_heads_2__s209441__t18000__ctrl0__s2a_l4.json",
            REAL_STAGE2A_DIR / "int_motor_4h_w224_clamped__s209441__t18000__ctrl0__s2a_l4.json",
        ]
        if not all(p.is_file() for p in needed):
            self.skipTest("Expected 2-seed archived Stage 2A files not present.")

        pre_count_before = len(list(REAL_STAGE2A_DIR.glob("*")))
        cohort = paired_recheck.select_cohort(REAL_AUDIT_PATH, mode="vocal")
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bin_gz = td / "r83_vocal_post.gz"
            gz_sha, raw_sha = _make_fake_binary_gz(bin_gz, b"simulated-post-vocal-diag-bin")
            tag = paired_recheck.make_filename_tag("vocal", gz_sha)
            post_dir = td / "post_vocal"
            paired_recheck.verify_or_init_manifest(
                post_dir, mode="vocal", binary_gz=bin_gz, binary_gz_sha256=gz_sha,
                binary_uncompressed_sha256=raw_sha, cohort=cohort, seeds=seeds_2,
                skip_alias=False, pre_dir=REAL_STAGE2A_DIR,
            )
            pre_records, pre_cov = paired_recheck._load_pre_strict(
                REAL_STAGE2A_DIR, cohort=cohort, seeds=seeds_2, expected_variant_ids=cohort["selected_variant_ids"]
            )
            self.assertTrue(pre_cov["complete"])
            pre_idx = paired_recheck._index_by_vs(pre_records)
            # Confirm real T4 and L4 controls are BOTH loaded on seed 104729
            self.assertEqual(set(pre_idx[("control_r83", 104729)]), {"Tesla T4", "NVIDIA L4"})

            for s in seeds_2:
                for vid in cohort["selected_variant_ids"]:
                    # Prefer L4 if present, else T4 (e.g. motor_width_1 on seed 104729 is T4 in Stage 2A)
                    dev_map = pre_idx[(vid, s)]
                    src_row = dev_map.get("NVIDIA L4") or dev_map[sorted(dev_map)[0]]
                    doc = json.loads(Path(src_row["source_file"]).read_text(encoding="utf-8"))
                    # Simulate running on L4 with new speech-fix + Eat diagnostics binary
                    doc["survivor"]["hardware"]["adapter_name"] = "NVIDIA L4"
                    doc["survivor"]["elapsed_seconds"] = round(doc["survivor"]["elapsed_seconds"] * 1.1, 3)
                    doc["gpu_telemetry"]["ticks_per_second"] = doc["survivor"]["ticks_executed"] / doc["survivor"]["elapsed_seconds"]
                    if cohort["role_by_id"][vid] == "vocal":
                        doc["gpu_telemetry"]["total_rejected_actions"] = min(2500, doc["gpu_telemetry"]["organism_decision_ticks"])
                    for ind in doc["survivor"]["individuals"].values():
                        f_cnt = int(ind.get("failed_eat_attempts", 0))
                        ind["eat_failure_counts"] = {"food_out_of_reach": f_cnt} if f_cnt > 0 else {}
                        ind["eat_pickups"] = 1 if f_cnt > 0 else 0
                    (post_dir / f"{vid}__s{s}__t18000__ctrl0__{tag}_l4.json").write_text(json.dumps(doc), encoding="utf-8")

            summary = paired_recheck.analyze_paired_recheck(
                post_dir, REAL_STAGE2A_DIR, mode="vocal", audit_path=REAL_AUDIT_PATH, seeds=seeds_2,
                out_json=post_dir / "_paired_recheck_summary.json", out_md=post_dir / "_paired_recheck_report.md",
            )
            self.assertEqual(summary["status"], "OK")
            self.assertTrue(summary["unchanged_biology_check"]["passed"])
            self.assertTrue(summary["integrity"]["within_build_concordance_ok"])
            # Cross-adapter pre(T4) vs post(L4) for motor_width_1 on seed 104729 handled cleanly!
            self.assertGreater(summary["integrity"]["cross_adapter_pre_post_pair_count"], 0)
            self.assertGreater(summary["eat_diagnostics_summary"]["control_post"]["failed_eat_attempts_total"], 0)
            self.assertIsNotNone(summary["eat_diagnostics_summary"]["non_vocal_controls_post"]["eat_failure_cause_totals"])

        self.assertEqual(len(list(REAL_STAGE2A_DIR.glob("*"))), pre_count_before)

    def test_cli_plan_offline_both_modes_and_no_local_paths(self) -> None:
        if not REAL_AUDIT_PATH.is_file():
            self.skipTest("Real variant_audit.json not present.")
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bin_gz = td / "post_fix.gz"
            _make_fake_binary_gz(bin_gz, b"post-fix-plan")

            for mode, extra_args, exp_jobs in (
                ("vocal", [], 72),
                ("gameplay", ["--variants", "dend_4096,motor_heads_4"], 18),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = paired_recheck.main([
                        "plan", "--mode", mode, "--audit", str(REAL_AUDIT_PATH),
                        "--state", str(td / "state" / f"{mode}.json"),
                        "--out-dir", str(td / f"out_{mode}"),
                        "--pre-dir", str(REAL_STAGE2A_DIR),
                        "--binary-gz", str(bin_gz), *extra_args,
                    ])
                self.assertEqual(rc, 0, msg=mode)
                raw = buf.getvalue()
                _assert_no_local_paths(self, raw, [td, REAL_AUDIT_PATH, REAL_STAGE2A_DIR, bin_gz])
                plan = json.loads(raw)
                self.assertEqual(plan["total_jobs"], exp_jobs)
                self.assertEqual(plan["isolated_speech_evidence"], mode == "vocal")


def _rewrite(path: Path, mutator, rename_to=None) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    mutator(d)
    target = rename_to(path) if rename_to else path
    target.write_text(json.dumps(d), encoding="utf-8")
    if target != path:
        path.unlink()


if __name__ == "__main__":
    unittest.main()
