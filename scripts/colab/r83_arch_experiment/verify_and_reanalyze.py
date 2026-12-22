"""Independent post-run verification and hardened reanalysis for the R83 experiment.

Operates directly against on-disk trial JSONs in the Qualia local lab directory using the
hardened `analyze.py` protocol checks and `variant_audit.json`, completely independent of the
already-running driver process.

Verifies per stage:
  - Canonical R83 checkpoint, policy_version, sensor_profile, GPU-authoritative backend
  - Exact variant_id, edits, audit flags, foundation weights, non-brain chromosomes,
    inherited germline template, and realized phenotype match against `variant_audit.json`
  - Fixed unmodified genotype control (`control_r83`)
  - 4 juvenile founders (no failed births), mutations_disabled=True (zero mutations),
    natural Island supplies (476 initial edible foods, 0 replenishments)
  - Coherent GPU timing/load telemetry, zero runtime errors, valid termination
  - Strict separation of exact duplicates, genuine key conflicts, cross-device technical repeats,
    and clamp-equivalence phenotype duplicates
  - Exact SHA-256 manifest of all verified trial files and within-device control pairings
  - Strict end-to-end gate (`--require-complete`): requires all four stages (`stage2a`, `stage2b`,
    `stage2c_30k`, `stage3_normal_gpu`) with nonempty valid plans/expected pairs, strict Stage 2A/2B
    seed disjointness (planned and observed), 100% valid coverage, and no stale precomputed analyses
  - Partial-stage check (`--require-present-complete` or default): verifies present stages cleanly
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402
import run_experiment  # noqa: E402


REQUIRED_STAGES = ("stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _load_json_checked(path: Path) -> tuple[bool, Any, str | None]:
    if not path.exists():
        return False, None, None
    try:
        return True, json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return True, None, f"json_parse_error: {exc}"


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_stage_plan(
    *,
    stage_name: str,
    plan_file: Path | None,
    plan_exists: bool,
    plan_data: Any,
    plan_parse_error: str | None,
    variant_ids_raw: Any,
    seeds_raw: Any,
    ticks_raw: Any,
    runnable_id_set: set[str],
    stage2a_expected_seeds: set[int] | None = None,
    control_id: str = "control_r83",
) -> dict[str, Any]:
    """Validate that a stage plan is present, well-formed, nonempty, and references runnable variants."""
    errors: list[str] = []
    if plan_file is not None:
        if not plan_exists:
            errors.append(f"missing plan file: {plan_file.name}")
        elif plan_parse_error is not None:
            errors.append(f"unreadable plan file {plan_file.name}: {plan_parse_error}")
        elif not isinstance(plan_data, dict):
            errors.append(f"plan file {plan_file.name} must be a JSON object")

    vids: list[str] = []
    if not errors:
        if not isinstance(variant_ids_raw, list) or not all(isinstance(v, str) and v.strip() for v in variant_ids_raw):
            errors.append(f"{stage_name}: planned variant list missing or invalid")
        else:
            vids = list(variant_ids_raw)
            if len(vids) != len(set(vids)):
                errors.append(f"{stage_name}: duplicate variant IDs in plan")
            if control_id not in vids:
                errors.append(f"{stage_name}: plan missing {control_id}")
            non_ctrl = [v for v in vids if v != control_id]
            if not non_ctrl:
                errors.append(f"{stage_name}: planned non-control variant list is empty")
            unknown = sorted(v for v in vids if v not in runnable_id_set)
            if unknown:
                errors.append(f"{stage_name}: plan contains non-runnable/unknown variant(s): {unknown[:10]}")

    seeds: list[int] = []
    if not errors:
        if not isinstance(seeds_raw, list) or not seeds_raw or not all(_is_strict_int(s) for s in seeds_raw):
            errors.append(f"{stage_name}: planned seed list missing or invalid")
        else:
            seeds = list(seeds_raw)
            if len(seeds) != len(set(seeds)):
                errors.append(f"{stage_name}: duplicate seeds in plan")
            if stage_name == "stage2b" and stage2a_expected_seeds is not None:
                overlap = sorted(set(seeds) & stage2a_expected_seeds)
                if overlap:
                    errors.append(f"stage2b: extra_seeds overlap Stage 2A seeds: {overlap}")

    ticks: int | None = None
    if not errors:
        if not _is_strict_int(ticks_raw) or int(ticks_raw) <= 0:
            errors.append(f"{stage_name}: invalid ticks={ticks_raw}")
        else:
            ticks = int(ticks_raw)

    non_ctrl_count = len({v for v in vids if v != control_id})
    expected_pairs = non_ctrl_count * len(set(seeds)) if not errors else 0
    if not errors and expected_pairs <= 0:
        errors.append(f"{stage_name}: expected_pairs must be > 0")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "expected_variant_ids": vids if not errors else [],
        "expected_seeds": seeds if not errors else [],
        "expected_ticks": ticks,
        "expected_pairs": expected_pairs,
    }


def _cohort_analysis_diff(on_disk: Any, fresh: dict[str, Any]) -> str | None:
    """Return a concise mismatch reason if a precomputed cohort JSON disagrees with fresh analysis."""
    if not isinstance(on_disk, dict):
        return "not a JSON object"
    for key in (
        "control_seeds",
        "total_trials_loaded",
        "runtime_error_count",
        "failed_birth_count",
        "partial_truncated_count",
        "invalid_file_count",
        "key_conflict_count",
        "variants_evaluated",
        "nominal_variants_evaluated",
    ):
        if on_disk.get(key) != fresh.get(key):
            return f"{key} mismatch (disk={on_disk.get(key)!r} vs fresh={fresh.get(key)!r})"

    disk_cond = on_disk.get("condition") or {}
    fresh_cond = fresh.get("condition") or {}
    for ckey in (
        "checkpoint_sha256",
        "founders_requested",
        "mutations_disabled",
        "effective_hatch_limit",
        "ticks_requested",
        "controlled_gpu_time_ns",
    ):
        if disk_cond.get(ckey) != fresh_cond.get(ckey):
            return f"condition.{ckey} mismatch (disk={disk_cond.get(ckey)!r} vs fresh={fresh_cond.get(ckey)!r})"

    disk_vars = on_disk.get("variants")
    fresh_vars = fresh.get("variants") or {}
    if not isinstance(disk_vars, dict) or set(disk_vars.keys()) != set(fresh_vars.keys()):
        return "variants key set mismatch"

    check_metrics = ("survived_horizon", "alive_at_end", "gen2_born", "gen3_born", "starved_after_prior_meal")
    for vid, fv in fresh_vars.items():
        dv = disk_vars.get(vid)
        if not isinstance(dv, dict):
            return f"variant {vid} invalid"
        if dv.get("n_pairs") != fv.get("n_pairs") or dv.get("seeds") != fv.get("seeds"):
            return f"variant {vid} seeds/n_pairs mismatch"
        if dv.get("counted_as_independent_evidence") != fv.get("counted_as_independent_evidence"):
            return f"variant {vid} independent_evidence flag mismatch"
        if not analyze._values_match_float_tol(dv.get("raw_totals"), fv.get("raw_totals"), tol=1e-5):
            return f"variant {vid} raw_totals mismatch"
        dm = dv.get("metrics") or {}
        fm = fv.get("metrics") or {}
        for m in check_metrics:
            if m not in fm:
                continue
            if m not in dm:
                return f"variant {vid} missing metric {m}"
            for stat_k in ("mean_diff", "p_two_sided", "fdr_q", "holm_p"):
                if not analyze._values_match_float_tol(dm[m].get(stat_k), fm[m].get(stat_k), tol=1e-5):
                    return f"variant {vid} metric {m}.{stat_k} mismatch"
    return None


def _check_stale_precomputed_analyses(
    lab_dir: Path,
    fresh_analyses: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    """Detect precomputed stage analysis JSONs on disk that lack a valid backing stage or are stale."""
    cohort_files = (
        "stage2a_analysis.json",
        "stage2b_fresh_confirmation_analysis.json",
        "combined_18k_analysis.json",
        "stage2c_30k_analysis.json",
        "stage3_normal_gpu_analysis.json",
    )
    other_files = (
        "stage2b_selection.json",
        "stage2a_vs_2b_replication.json",
        "stage3_vs_controlled_comparison.json",
    )
    stale: list[dict[str, str]] = []

    for fname in (*cohort_files, *other_files):
        fpath = lab_dir / fname
        exists, disk_data, parse_err = _load_json_checked(fpath)
        if not exists:
            continue
        if parse_err is not None:
            stale.append({"file": fname, "reason": parse_err})
            continue
        fresh = fresh_analyses.get(fname)
        if fresh is None:
            stale.append({"file": fname, "reason": "precomputed analysis present without valid/fresh backing stage"})
            continue
        if fname in cohort_files:
            diff = _cohort_analysis_diff(disk_data, fresh)
            if diff is not None:
                stale.append({"file": fname, "reason": f"stale: {diff}"})
        elif fname == "stage2b_selection.json":
            if not isinstance(disk_data, dict):
                stale.append({"file": fname, "reason": "not a JSON object"})
                continue
            for k in (
                "n_total_independent",
                "audited_early_rejections",
                "eliminated_variants",
                "retained_variants",
                "excluded_phenotype_duplicates",
            ):
                if disk_data.get(k) != fresh.get(k):
                    stale.append({"file": fname, "reason": f"stale: {k} mismatch"})
                    break
        elif fname == "stage2a_vs_2b_replication.json":
            if not isinstance(disk_data, dict):
                stale.append({"file": fname, "reason": "not a JSON object"})
                continue
            for k in ("n_shared_variants", "exploratory_seeds", "confirmation_seeds", "seeds_disjoint", "concordance_summary"):
                if disk_data.get(k) != fresh.get(k):
                    stale.append({"file": fname, "reason": f"stale: {k} mismatch"})
                    break
            else:
                if set((disk_data.get("variants") or {}).keys()) != set((fresh.get("variants") or {}).keys()):
                    stale.append({"file": fname, "reason": "stale: variants key set mismatch"})
        elif fname == "stage3_vs_controlled_comparison.json":
            if not isinstance(disk_data, dict):
                stale.append({"file": fname, "reason": "not a JSON object"})
                continue
            dvars = disk_data.get("variants")
            fvars = fresh.get("variants") or {}
            if (
                disk_data.get("require_within_device") != fresh.get("require_within_device")
                or not isinstance(dvars, dict)
                or set(dvars.keys()) != set(fvars.keys())
            ):
                stale.append({"file": fname, "reason": "stale: variants/settings mismatch"})
            else:
                for vid, fv in fvars.items():
                    dv = dvars.get(vid) or {}
                    if dv.get("n_pairs") != fv.get("n_pairs") or dv.get("seeds") != fv.get("seeds"):
                        stale.append({"file": fname, "reason": f"stale: variant {vid} seeds/n_pairs mismatch"})
                        break
    return stale


def verify_and_reanalyze_lab(
    lab_dir: Path,
    *,
    audit_path: Path | None = None,
    write_outputs: bool = True,
    require_complete: bool = False,
    require_present_complete: bool = False,
) -> dict[str, Any]:
    audit_file = audit_path or (lab_dir / "variant_audit.json")
    if not audit_file.exists():
        audit_file = run_experiment.AUDIT_DEFAULT
    audit_idx = analyze.load_variant_audit_index(audit_file)
    _, runnable = run_experiment.load_audited_variants(audit_file)
    runnable_ids = [v["id"] for v in runnable]
    runnable_id_set = set(runnable_ids)

    s2a_dir = lab_dir / "stage2a"
    s2b_dir = lab_dir / "stage2b"
    s2c_dir = lab_dir / "stage2c_30k"
    s3_dir = lab_dir / "stage3_normal_gpu"

    s2b_plan_path = lab_dir / "stage2b_plan.json"
    s2c_plan_path = lab_dir / "stage2c_plan.json"
    s3_plan_path = lab_dir / "stage3_plan.json"

    s2b_plan_exists, s2b_plan, s2b_plan_err = _load_json_checked(s2b_plan_path)
    s2c_plan_exists, s2c_plan, s2c_plan_err = _load_json_checked(s2c_plan_path)
    s3_plan_exists, s3_plan, s3_plan_err = _load_json_checked(s3_plan_path)

    s2a_expected_seeds_set = set(run_experiment.STAGE2A_SEEDS)

    s2a_plan_val = _validate_stage_plan(
        stage_name="stage2a",
        plan_file=None,
        plan_exists=True,
        plan_data={},
        plan_parse_error=None,
        variant_ids_raw=runnable_ids,
        seeds_raw=list(run_experiment.STAGE2A_SEEDS),
        ticks_raw=18000,
        runnable_id_set=runnable_id_set,
    )
    s2b_plan_val = _validate_stage_plan(
        stage_name="stage2b",
        plan_file=s2b_plan_path,
        plan_exists=s2b_plan_exists,
        plan_data=s2b_plan,
        plan_parse_error=s2b_plan_err,
        variant_ids_raw=s2b_plan.get("target_ids") if isinstance(s2b_plan, dict) else None,
        seeds_raw=s2b_plan.get("extra_seeds") if isinstance(s2b_plan, dict) else None,
        ticks_raw=(s2b_plan.get("ticks", 18000) if isinstance(s2b_plan, dict) else None),
        runnable_id_set=runnable_id_set,
        stage2a_expected_seeds=s2a_expected_seeds_set,
    )
    s2c_plan_val = _validate_stage_plan(
        stage_name="stage2c_30k",
        plan_file=s2c_plan_path,
        plan_exists=s2c_plan_exists,
        plan_data=s2c_plan,
        plan_parse_error=s2c_plan_err,
        variant_ids_raw=s2c_plan.get("focal_ids") if isinstance(s2c_plan, dict) else None,
        seeds_raw=s2c_plan.get("seeds") if isinstance(s2c_plan, dict) else None,
        ticks_raw=(s2c_plan.get("ticks", 30000) if isinstance(s2c_plan, dict) else None),
        runnable_id_set=runnable_id_set,
    )
    s3_plan_val = _validate_stage_plan(
        stage_name="stage3_normal_gpu",
        plan_file=s3_plan_path,
        plan_exists=s3_plan_exists,
        plan_data=s3_plan,
        plan_parse_error=s3_plan_err,
        variant_ids_raw=s3_plan.get("focal_ids") if isinstance(s3_plan, dict) else None,
        seeds_raw=s3_plan.get("seeds") if isinstance(s3_plan, dict) else None,
        ticks_raw=(s3_plan.get("ticks", 18000) if isinstance(s3_plan, dict) else None),
        runnable_id_set=runnable_id_set,
    )

    stage_defs: list[dict[str, Any]] = [
        {
            "name": "stage2a",
            "dir": s2a_dir,
            "present": s2a_dir.exists(),
            "plan_file": None,
            "plan_val": s2a_plan_val,
            "default_ticks": 18000,
            "expected_controlled_gpu_time_ns": 0,
        },
        {
            "name": "stage2b",
            "dir": s2b_dir,
            "present": s2b_dir.exists() or s2b_plan_exists,
            "plan_file": s2b_plan_path.name,
            "plan_val": s2b_plan_val,
            "default_ticks": 18000,
            "expected_controlled_gpu_time_ns": 0,
        },
        {
            "name": "stage2c_30k",
            "dir": s2c_dir,
            "present": s2c_dir.exists() or s2c_plan_exists,
            "plan_file": s2c_plan_path.name,
            "plan_val": s2c_plan_val,
            "default_ticks": 30000,
            "expected_controlled_gpu_time_ns": 0,
        },
        {
            "name": "stage3_normal_gpu",
            "dir": s3_dir,
            "present": s3_dir.exists() or s3_plan_exists,
            "plan_file": s3_plan_path.name,
            "plan_val": s3_plan_val,
            "default_ticks": 18000,
            "expected_controlled_gpu_time_ns": None,
        },
    ]

    stages_out: dict[str, Any] = {}
    stage_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    stage_diag_by_name: dict[str, dict[str, Any]] = {}
    file_hashes: dict[str, str] = {}
    total_valid = 0
    total_invalid = 0
    total_errors = 0
    total_failed_births = 0
    total_partial = 0
    total_key_conflicts = 0

    for spec in stage_defs:
        if not spec["present"]:
            continue
        st_name = spec["name"]
        st_dir = spec["dir"]
        pval = spec["plan_val"]
        dir_exists = st_dir.exists() and st_dir.is_dir()

        if dir_exists:
            rows, diag = analyze.load_trials_with_diagnostics(
                [st_dir],
                expected_audit_by_id=audit_idx,
            )
        else:
            rows = []
            diag = {
                "total_files_scanned": 0,
                "valid_trials": 0,
                "runtime_error_count": 0,
                "failed_birth_count": 0,
                "partial_truncated_count": 0,
                "invalid_file_count": 0,
                "invalid_files": [],
                "exact_duplicate_count": 0,
                "conflicting_duplicate_count": 0,
                "key_conflict_count": 0,
                "key_conflicts": [],
            }
        stage_rows_by_name[st_name] = rows
        stage_diag_by_name[st_name] = diag

        exp_ticks = pval["expected_ticks"] if pval["valid"] else spec["default_ticks"]
        if pval["valid"] and dir_exists:
            cov = analyze.validate_stage_coverage(
                [st_dir],
                expected_variant_ids=pval["expected_variant_ids"],
                expected_seeds=pval["expected_seeds"],
                expected_ticks=exp_ticks,
                expected_controlled_gpu_time_ns=spec["expected_controlled_gpu_time_ns"],
                expected_audit_by_id=audit_idx,
            )
            if cov["expected_pairs"] <= 0 or cov["expected_variants"] <= 0 or cov["expected_seeds"] <= 0:
                cov["complete"] = False
        else:
            cov = {
                "complete": False,
                "expected_variants": len([v for v in pval["expected_variant_ids"] if v != "control_r83"]),
                "expected_seeds": len(pval["expected_seeds"]),
                "expected_pairs": pval["expected_pairs"],
                "completed_paired": 0,
                "missing_control_seeds": list(pval["expected_seeds"]),
                "missing_pair_count": pval["expected_pairs"],
                "missing_pairs_sample": [],
                "unpaired_pair_count": 0,
                "unpaired_pairs_sample": [],
                "runtime_error_count": diag["runtime_error_count"],
                "failed_birth_count": diag["failed_birth_count"],
                "partial_truncated_count": diag["partial_truncated_count"],
                "invalid_file_count": diag["invalid_file_count"],
                "duplicate_count": diag.get("duplicate_count", 0),
                "exact_duplicate_count": diag["exact_duplicate_count"],
                "conflicting_duplicate_count": diag["conflicting_duplicate_count"],
                "key_conflict_count": diag["key_conflict_count"],
                "variant_edits_conflict_count": 0,
                "variant_edits_conflicts": [],
            }

        # Hash every valid trial file in this stage
        stage_file_count = 0
        for r in rows:
            sf = r.get("source_file")
            if sf:
                p = Path(sf)
                rel = f"{st_name}/{p.name}"
                file_hashes[rel] = _sha256_file(p)
                stage_file_count += 1

        # Also inspect devices and exact within-device control pairings
        ctrl_by_dev: dict[str, list[int]] = {}
        for r in rows:
            if (
                r["variant_id"] == "control_r83"
                and r["ticks_requested"] == exp_ticks
                and r["controlled_gpu_time_ns"] == spec["expected_controlled_gpu_time_ns"]
            ):
                ctrl_by_dev.setdefault(r["adapter_name"], []).append(r["seed"])
        ctrl_by_dev = {k: sorted(set(v)) for k, v in sorted(ctrl_by_dev.items())}

        files_valid = (
            diag["runtime_error_count"] == 0
            and diag["failed_birth_count"] == 0
            and diag["partial_truncated_count"] == 0
            and diag["invalid_file_count"] == 0
            and diag["key_conflict_count"] == 0
            and diag["conflicting_duplicate_count"] == 0
            and cov["variant_edits_conflict_count"] == 0
        )
        stage_valid = files_valid and pval["valid"] and dir_exists

        stages_out[st_name] = {
            "directory": str(st_dir),
            "directory_exists": dir_exists,
            "plan_file": spec["plan_file"],
            "plan_valid": pval["valid"],
            "plan_errors": pval["errors"],
            "files_scanned": diag["total_files_scanned"],
            "valid_trials": diag["valid_trials"],
            "hashed_valid_files": stage_file_count,
            "all_files_valid": stage_valid,
            "trial_files_valid": files_valid,
            "coverage": cov,
            "control_seeds_by_device": ctrl_by_dev,
            "runtime_error_count": diag["runtime_error_count"],
            "failed_birth_count": diag["failed_birth_count"],
            "partial_truncated_count": diag["partial_truncated_count"],
            "invalid_file_count": diag["invalid_file_count"],
            "invalid_files_sample": diag["invalid_files"][:20],
            "exact_duplicate_count": diag["exact_duplicate_count"],
            "key_conflict_count": diag["key_conflict_count"],
            "key_conflicts_sample": diag["key_conflicts"][:20],
        }

        total_valid += diag["valid_trials"]
        total_invalid += diag["invalid_file_count"]
        total_errors += diag["runtime_error_count"]
        total_failed_births += diag["failed_birth_count"]
        total_partial += diag["partial_truncated_count"]
        total_key_conflicts += diag["key_conflict_count"]

    # Verify strict seed disjointness between Stage 2A and Stage 2B (planned and observed).
    s2a_present = "stage2a" in stages_out
    s2b_present = "stage2b" in stages_out
    s2a_exp_set = set(s2a_plan_val["expected_seeds"]) if s2a_plan_val["valid"] else set()
    s2b_exp_set = set(s2b_plan_val["expected_seeds"]) if s2b_plan_val["valid"] else set()
    s2a_obs_set = {
        r["seed"]
        for r in stage_rows_by_name.get("stage2a", [])
        if r["ticks_requested"] == 18000 and r["controlled_gpu_time_ns"] == 0
    }
    s2b_obs_set = {
        r["seed"]
        for r in stage_rows_by_name.get("stage2b", [])
        if r["ticks_requested"] == (s2b_plan_val["expected_ticks"] or 18000)
        and r["controlled_gpu_time_ns"] == 0
    }
    planned_overlap = sorted(s2a_exp_set & s2b_exp_set)
    observed_overlap = sorted(s2a_obs_set & s2b_obs_set)
    cross_overlap = sorted((s2b_obs_set & s2a_exp_set) | (s2a_obs_set & s2b_exp_set))
    disjoint_checked = s2a_present and s2b_present
    disjoint_ok = (
        disjoint_checked
        and s2a_plan_val["valid"]
        and s2b_plan_val["valid"]
        and bool(s2a_exp_set)
        and bool(s2b_exp_set)
        and len(planned_overlap) == 0
        and len(observed_overlap) == 0
        and len(cross_overlap) == 0
    )
    stage2a_2b_disjointness = {
        "checked": disjoint_checked,
        "disjoint": disjoint_ok if disjoint_checked else None,
        "planned_overlap_seeds": planned_overlap,
        "observed_overlap_seeds": observed_overlap,
        "cross_planned_observed_overlap_seeds": cross_overlap,
    }
    if s2b_present and not disjoint_ok:
        # Also catch Stage 2B planned or observed seeds overlapping Stage 2A expected seeds even if stage2a dir is absent.
        raw_s2b_seeds = (
            {s for s in (s2b_plan.get("extra_seeds") or []) if _is_strict_int(s)}
            if isinstance(s2b_plan, dict) and isinstance(s2b_plan.get("extra_seeds"), list)
            else set()
        )
        raw_planned_ov = sorted(s2a_exp_set & raw_s2b_seeds)
        if raw_planned_ov:
            stage2a_2b_disjointness["planned_overlap_seeds"] = raw_planned_ov
            stage2a_2b_disjointness["disjoint"] = False
        if not s2a_present and (s2b_obs_set & s2a_exp_set):
            stage2a_2b_disjointness["disjoint"] = False
            stage2a_2b_disjointness["cross_planned_observed_overlap_seeds"] = sorted(s2b_obs_set & s2a_exp_set)

    # Also verify calibration trial files (excluding calibration_*.json / verify_*.json summary files)
    cal_dir = lab_dir / "calibration"
    cal_summary: dict[str, Any] | None = None
    if cal_dir.exists():
        cal_trial_files = [
            p for p in sorted(cal_dir.glob("*.json"))
            if not p.name.startswith("calibration_") and not p.name.startswith("verify_") and not p.name.startswith("_")
        ]
        cal_bad: list[dict[str, Any]] = []
        cal_ok = 0
        for p in cal_trial_files:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                ok, reason = analyze.validate_trial_report(d, expected_audit_by_id=audit_idx)
                if ok:
                    cal_ok += 1
                else:
                    cal_bad.append({"file": p.name, "reason": reason})
            except Exception as exc:
                cal_bad.append({"file": p.name, "reason": f"parse_error: {exc}"})
        cal_summary = {
            "trial_files_scanned": len(cal_trial_files),
            "valid_trials": cal_ok,
            "invalid_count": len(cal_bad),
            "invalid_sample": cal_bad[:20],
        }

    # Compute fresh hardened statistical analyses when writing outputs or verifying on-disk precomputed JSONs.
    fresh_analyses: dict[str, dict[str, Any]] = {}
    reanalyzed: list[str] = []

    need_2a = write_outputs or any(
        (lab_dir / fn).exists()
        for fn in ("stage2a_analysis.json", "stage2b_selection.json", "stage2a_vs_2b_replication.json")
    )
    need_2b = write_outputs or any(
        (lab_dir / fn).exists()
        for fn in ("stage2b_fresh_confirmation_analysis.json", "stage2a_vs_2b_replication.json")
    )
    need_comb = write_outputs or (lab_dir / "combined_18k_analysis.json").exists()
    need_2c = write_outputs or (lab_dir / "stage2c_30k_analysis.json").exists()
    need_3 = write_outputs or (lab_dir / "stage3_normal_gpu_analysis.json").exists()
    need_cmp3 = write_outputs or (lab_dir / "stage3_vs_controlled_comparison.json").exists()

    res_2a: dict[str, Any] | None = None
    if need_2a and "stage2a" in stages_out and stages_out["stage2a"]["all_files_valid"]:
        rows_2a = stage_rows_by_name["stage2a"]
        diag_2a = stage_diag_by_name["stage2a"]
        if any(
            r["variant_id"] == "control_r83"
            and r["ticks_requested"] == 18000
            and r["controlled_gpu_time_ns"] == 0
            for r in rows_2a
        ):
            res_2a = analyze.analyze_paired_cohort(
                rows_2a,
                diagnostics=diag_2a,
                expected_ticks=18000,
                expected_controlled_gpu_time_ns=0,
                require_within_device=True,
            )
            fresh_analyses["stage2a_analysis.json"] = res_2a
            if write_outputs:
                ms_2a = analyze.summarize_milestone_trajectories(
                    rows_2a, expected_ticks=18000, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                colab_ops._atomic_write_json(lab_dir / "stage2a_analysis.json", res_2a)
                colab_ops._atomic_write_json(lab_dir / "stage2a_milestones.json", ms_2a)
                reanalyzed.extend(["stage2a_analysis.json", "stage2a_milestones.json"])
            if stages_out["stage2a"]["coverage"]["complete"]:
                sel = analyze.select_early_rejections(res_2a)
                fresh_analyses["stage2b_selection.json"] = sel
                if write_outputs:
                    colab_ops._atomic_write_json(lab_dir / "stage2b_selection.json", sel)
                    reanalyzed.append("stage2b_selection.json")

    if (need_2b or need_comb) and "stage2b" in stages_out and stages_out["stage2b"]["all_files_valid"] and stage2a_2b_disjointness["disjoint"] is not False:
        rows_2b = stage_rows_by_name["stage2b"]
        diag_2b = stage_diag_by_name["stage2b"]
        t2b = int(s2b_plan_val["expected_ticks"] or 18000)
        s2b_seed_set = set(s2b_plan_val["expected_seeds"])
        if any(
            r["variant_id"] == "control_r83"
            and r["ticks_requested"] == t2b
            and r["controlled_gpu_time_ns"] == 0
            and r["seed"] in s2b_seed_set
            for r in rows_2b
        ):
            res_2b: dict[str, Any] | None = None
            if need_2b:
                res_2b = analyze.analyze_paired_cohort(
                    rows_2b,
                    diagnostics=diag_2b,
                    expected_ticks=t2b,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                    seed_subset=s2b_seed_set,
                )
                fresh_analyses["stage2b_fresh_confirmation_analysis.json"] = res_2b
                if write_outputs:
                    colab_ops._atomic_write_json(lab_dir / "stage2b_fresh_confirmation_analysis.json", res_2b)
                    reanalyzed.append("stage2b_fresh_confirmation_analysis.json")
                if res_2a is not None and disjoint_ok:
                    rep = analyze.compare_exploratory_vs_confirmation(res_2a, res_2b)
                    fresh_analyses["stage2a_vs_2b_replication.json"] = rep
                    if write_outputs:
                        colab_ops._atomic_write_json(lab_dir / "stage2a_vs_2b_replication.json", rep)
                        reanalyzed.append("stage2a_vs_2b_replication.json")
            if need_comb and "stage2a" in stages_out and stages_out["stage2a"]["all_files_valid"] and disjoint_ok:
                comb_rows, comb_diag = analyze.load_trials_with_diagnostics(
                    [s2a_dir, s2b_dir], expected_audit_by_id=audit_idx
                )
                comb = analyze.analyze_paired_cohort(
                    comb_rows,
                    diagnostics=comb_diag,
                    expected_ticks=t2b,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                )
                comb["note"] = (
                    "Pooled Stage 2A (exploratory) + Stage 2B (out-of-sample confirmation, disjoint seeds). "
                    "See stage2b_fresh_confirmation_analysis.json for unbiased out-of-sample confirmation."
                )
                fresh_analyses["combined_18k_analysis.json"] = comb
                if write_outputs:
                    colab_ops._atomic_write_json(lab_dir / "combined_18k_analysis.json", comb)
                    reanalyzed.append("combined_18k_analysis.json")

    if need_2c and "stage2c_30k" in stages_out and stages_out["stage2c_30k"]["all_files_valid"]:
        rows_2c = stage_rows_by_name["stage2c_30k"]
        diag_2c = stage_diag_by_name["stage2c_30k"]
        t2c = int(s2c_plan_val["expected_ticks"] or 30000)
        if any(
            r["variant_id"] == "control_r83"
            and r["ticks_requested"] == t2c
            and r["controlled_gpu_time_ns"] == 0
            for r in rows_2c
        ):
            res_2c = analyze.analyze_paired_cohort(
                rows_2c,
                diagnostics=diag_2c,
                expected_ticks=t2c,
                expected_controlled_gpu_time_ns=0,
                require_within_device=True,
            )
            fresh_analyses["stage2c_30k_analysis.json"] = res_2c
            if write_outputs:
                ms_2c = analyze.summarize_milestone_trajectories(
                    rows_2c, expected_ticks=t2c, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                colab_ops._atomic_write_json(lab_dir / "stage2c_30k_analysis.json", res_2c)
                colab_ops._atomic_write_json(lab_dir / "stage2c_30k_milestones.json", ms_2c)
                reanalyzed.extend(["stage2c_30k_analysis.json", "stage2c_30k_milestones.json"])

    if (need_3 or need_cmp3) and "stage3_normal_gpu" in stages_out and stages_out["stage3_normal_gpu"]["all_files_valid"]:
        rows_3 = stage_rows_by_name["stage3_normal_gpu"]
        diag_3 = stage_diag_by_name["stage3_normal_gpu"]
        t3 = int(s3_plan_val["expected_ticks"] or 18000)
        if any(
            r["variant_id"] == "control_r83"
            and r["ticks_requested"] == t3
            and r["controlled_gpu_time_ns"] is None
            for r in rows_3
        ):
            if need_3:
                res_3 = analyze.analyze_paired_cohort(
                    rows_3,
                    diagnostics=diag_3,
                    expected_ticks=t3,
                    expected_controlled_gpu_time_ns=None,
                    require_within_device=True,
                )
                fresh_analyses["stage3_normal_gpu_analysis.json"] = res_3
                if write_outputs:
                    colab_ops._atomic_write_json(lab_dir / "stage3_normal_gpu_analysis.json", res_3)
                    reanalyzed.append("stage3_normal_gpu_analysis.json")
            if need_cmp3:
                ctrl_dirs = [
                    d
                    for name, d in (("stage2a", s2a_dir), ("stage2b", s2b_dir))
                    if name in stages_out and stages_out[name]["all_files_valid"]
                ]
                if ctrl_dirs:
                    ctrl_rows, _ = analyze.load_trials_with_diagnostics(ctrl_dirs, expected_audit_by_id=audit_idx)
                    cmp_3 = analyze.compare_controlled_vs_normal_gpu(ctrl_rows, rows_3, require_within_device=True)
                    fresh_analyses["stage3_vs_controlled_comparison.json"] = cmp_3
                    if write_outputs:
                        colab_ops._atomic_write_json(lab_dir / "stage3_vs_controlled_comparison.json", cmp_3)
                        reanalyzed.append("stage3_vs_controlled_comparison.json")

    stale_precomputed = _check_stale_precomputed_analyses(lab_dir, fresh_analyses)

    missing_required_stages = [name for name in REQUIRED_STAGES if name not in stages_out]
    all_required_stages_present = len(missing_required_stages) == 0
    disjoint_violation = stage2a_2b_disjointness["disjoint"] is False

    all_present_valid = (
        len(stages_out) > 0
        and all(s["all_files_valid"] and s["plan_valid"] for s in stages_out.values())
        and (cal_summary is None or cal_summary["invalid_count"] == 0)
        and not disjoint_violation
    )
    all_present_complete = (
        all_present_valid
        and all(
            s["coverage"]["complete"] and s["coverage"]["expected_pairs"] > 0
            for s in stages_out.values()
        )
        and len(stale_precomputed) == 0
    )
    end_to_end_complete = (
        all_required_stages_present
        and all_present_valid
        and all_present_complete
        and stage2a_2b_disjointness["disjoint"] is True
        and len(stale_precomputed) == 0
    )

    summary = {
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lab_dir": str(lab_dir),
        "audit_file": str(audit_file),
        "audit_sha256": _sha256_file(audit_file),
        "required_stages": list(REQUIRED_STAGES),
        "missing_required_stages": missing_required_stages,
        "all_required_stages_present": all_required_stages_present,
        "all_present_stages_valid": all_present_valid,
        "all_present_stages_complete": all_present_complete,
        "end_to_end_complete": end_to_end_complete,
        "stage2a_2b_disjointness": stage2a_2b_disjointness,
        "stale_precomputed_analyses": stale_precomputed,
        "total_valid_trials": total_valid,
        "total_invalid_files": total_invalid,
        "total_runtime_errors": total_errors,
        "total_failed_births": total_failed_births,
        "total_partial_truncated": total_partial,
        "total_key_conflicts": total_key_conflicts,
        "calibration": cal_summary,
        "stages": stages_out,
        "reanalyzed_outputs": reanalyzed,
        "verified_trial_sha256_count": len(file_hashes),
        "verified_trial_sha256_manifest_digest": hashlib.sha256(
            json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    if write_outputs:
        colab_ops._atomic_write_json(lab_dir / "independent_verification.json", summary)
        colab_ops._atomic_write_json(lab_dir / "verified_trial_hashes.json", file_hashes)

    if require_complete and not end_to_end_complete:
        raise SystemExit(
            f"End-to-end verification failed: present_all_4={all_required_stages_present}, "
            f"missing={missing_required_stages}, valid={all_present_valid}, "
            f"present_complete={all_present_complete}, "
            f"disjoint_2a_2b={stage2a_2b_disjointness['disjoint']}, "
            f"stale_analyses={len(stale_precomputed)}"
        )
    if require_present_complete and not (all_present_valid and all_present_complete):
        raise SystemExit(
            f"Present-stage verification failed: valid={all_present_valid}, "
            f"complete={all_present_complete}, "
            f"disjoint_2a_2b={stage2a_2b_disjointness['disjoint']}, "
            f"stale_analyses={len(stale_precomputed)}"
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-dir", type=Path, default=colab_ops.DEFAULT_LAB_DIR)
    p.add_argument("--audit", type=Path, default=None)
    p.add_argument("--check-only", action="store_true", help="Verify on-disk files without writing analysis JSONs")
    p.add_argument(
        "--require-complete",
        action="store_true",
        help="Strict end-to-end gate: exit non-zero unless all 4 stages have nonempty valid plans, 100%% valid coverage, disjoint 2A/2B seeds, and no stale precomputed analyses",
    )
    p.add_argument(
        "--require-present-complete",
        action="store_true",
        help="Partial-stage gate: exit non-zero unless every present stage has a nonempty valid plan, 100%% valid coverage, disjoint 2A/2B seeds (when both present), and no stale precomputed analyses",
    )
    args = p.parse_args()
    summary = verify_and_reanalyze_lab(
        args.lab_dir,
        audit_path=args.audit,
        write_outputs=not args.check_only,
        require_complete=args.require_complete,
        require_present_complete=args.require_present_complete,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
