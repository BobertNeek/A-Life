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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def verify_and_reanalyze_lab(
    lab_dir: Path,
    *,
    audit_path: Path | None = None,
    write_outputs: bool = True,
    require_complete: bool = False,
) -> dict[str, Any]:
    audit_file = audit_path or (lab_dir / "variant_audit.json")
    if not audit_file.exists():
        audit_file = run_experiment.AUDIT_DEFAULT
    audit_idx = analyze.load_variant_audit_index(audit_file)
    _, runnable = run_experiment.load_audited_variants(audit_file)
    runnable_ids = [v["id"] for v in runnable]

    stage_specs: list[dict[str, Any]] = []

    # Stage 2A
    s2a_dir = lab_dir / "stage2a"
    if s2a_dir.exists():
        stage_specs.append({
            "name": "stage2a",
            "dir": s2a_dir,
            "expected_variant_ids": runnable_ids,
            "expected_seeds": list(run_experiment.STAGE2A_SEEDS),
            "expected_ticks": 18000,
            "expected_controlled_gpu_time_ns": 0,
        })

    # Stage 2B
    s2b_dir = lab_dir / "stage2b"
    s2b_plan = _load_json(lab_dir / "stage2b_plan.json")
    if s2b_dir.exists() and s2b_plan:
        stage_specs.append({
            "name": "stage2b",
            "dir": s2b_dir,
            "expected_variant_ids": list(s2b_plan.get("target_ids") or []),
            "expected_seeds": list(s2b_plan.get("extra_seeds") or []),
            "expected_ticks": 18000,
            "expected_controlled_gpu_time_ns": 0,
        })

    # Stage 2C
    s2c_dir = lab_dir / "stage2c_30k"
    s2c_plan = _load_json(lab_dir / "stage2c_plan.json")
    if s2c_dir.exists() and s2c_plan:
        stage_specs.append({
            "name": "stage2c_30k",
            "dir": s2c_dir,
            "expected_variant_ids": list(s2c_plan.get("focal_ids") or []),
            "expected_seeds": list(s2c_plan.get("seeds") or []),
            "expected_ticks": int(s2c_plan.get("ticks", 30000)),
            "expected_controlled_gpu_time_ns": 0,
        })

    # Stage 3
    s3_dir = lab_dir / "stage3_normal_gpu"
    s3_plan = _load_json(lab_dir / "stage3_plan.json")
    if s3_dir.exists() and s3_plan:
        stage_specs.append({
            "name": "stage3_normal_gpu",
            "dir": s3_dir,
            "expected_variant_ids": list(s3_plan.get("focal_ids") or []),
            "expected_seeds": list(s3_plan.get("seeds") or []),
            "expected_ticks": int(s3_plan.get("ticks", 18000)),
            "expected_controlled_gpu_time_ns": None,
        })

    stages_out: dict[str, Any] = {}
    file_hashes: dict[str, str] = {}
    total_valid = 0
    total_invalid = 0
    total_errors = 0
    total_failed_births = 0
    total_partial = 0
    total_key_conflicts = 0

    for spec in stage_specs:
        st_name = spec["name"]
        st_dir = spec["dir"]
        rows, diag = analyze.load_trials_with_diagnostics(
            [st_dir],
            expected_audit_by_id=audit_idx,
        )
        cov = analyze.validate_stage_coverage(
            [st_dir],
            expected_variant_ids=spec["expected_variant_ids"],
            expected_seeds=spec["expected_seeds"],
            expected_ticks=spec["expected_ticks"],
            expected_controlled_gpu_time_ns=spec["expected_controlled_gpu_time_ns"],
            expected_audit_by_id=audit_idx,
        )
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
            if r["variant_id"] == "control_r83" and r["ticks_requested"] == spec["expected_ticks"] and r["controlled_gpu_time_ns"] == spec["expected_controlled_gpu_time_ns"]:
                ctrl_by_dev.setdefault(r["adapter_name"], []).append(r["seed"])
        ctrl_by_dev = {k: sorted(set(v)) for k, v in sorted(ctrl_by_dev.items())}

        stage_valid = (
            diag["runtime_error_count"] == 0
            and diag["failed_birth_count"] == 0
            and diag["partial_truncated_count"] == 0
            and diag["invalid_file_count"] == 0
            and diag["key_conflict_count"] == 0
            and diag["conflicting_duplicate_count"] == 0
            and cov["variant_edits_conflict_count"] == 0
        )

        stages_out[st_name] = {
            "directory": str(st_dir),
            "files_scanned": diag["total_files_scanned"],
            "valid_trials": diag["valid_trials"],
            "hashed_valid_files": stage_file_count,
            "all_files_valid": stage_valid,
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

    # Re-run hardened statistical analysis outputs if requested and valid
    reanalyzed: list[str] = []
    if write_outputs:
        if "stage2a" in stages_out and stages_out["stage2a"]["all_files_valid"]:
            rows_2a, diag_2a = analyze.load_trials_with_diagnostics([s2a_dir], expected_audit_by_id=audit_idx)
            if any(r["variant_id"] == "control_r83" for r in rows_2a):
                res_2a = analyze.analyze_paired_cohort(
                    rows_2a, diagnostics=diag_2a, expected_ticks=18000, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                ms_2a = analyze.summarize_milestone_trajectories(
                    rows_2a, expected_ticks=18000, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                colab_ops._atomic_write_json(lab_dir / "stage2a_analysis.json", res_2a)
                colab_ops._atomic_write_json(lab_dir / "stage2a_milestones.json", ms_2a)
                reanalyzed.extend(["stage2a_analysis.json", "stage2a_milestones.json"])
                if stages_out["stage2a"]["coverage"]["complete"]:
                    sel = analyze.select_early_rejections(res_2a)
                    colab_ops._atomic_write_json(lab_dir / "stage2b_selection.json", sel)
                    reanalyzed.append("stage2b_selection.json")

        if "stage2b" in stages_out and stages_out["stage2b"]["all_files_valid"]:
            rows_2b, diag_2b = analyze.load_trials_with_diagnostics([s2b_dir], expected_audit_by_id=audit_idx)
            if any(r["variant_id"] == "control_r83" for r in rows_2b):
                res_2b = analyze.analyze_paired_cohort(
                    rows_2b,
                    diagnostics=diag_2b,
                    expected_ticks=18000,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                    seed_subset=set(run_experiment.STAGE2B_EXTRA_SEEDS),
                )
                colab_ops._atomic_write_json(lab_dir / "stage2b_fresh_confirmation_analysis.json", res_2b)
                reanalyzed.append("stage2b_fresh_confirmation_analysis.json")
                s2a_res = _load_json(lab_dir / "stage2a_analysis.json")
                if s2a_res:
                    rep = analyze.compare_exploratory_vs_confirmation(s2a_res, res_2b)
                    colab_ops._atomic_write_json(lab_dir / "stage2a_vs_2b_replication.json", rep)
                    reanalyzed.append("stage2a_vs_2b_replication.json")
                comb_rows, comb_diag = analyze.load_trials_with_diagnostics(
                    [s2a_dir, s2b_dir], expected_audit_by_id=audit_idx
                )
                comb = analyze.analyze_paired_cohort(
                    comb_rows,
                    diagnostics=comb_diag,
                    expected_ticks=18000,
                    expected_controlled_gpu_time_ns=0,
                    require_within_device=True,
                )
                comb["note"] = (
                    "Pooled Stage 2A (exploratory, seeds 1..6) + Stage 2B (out-of-sample confirmation, disjoint seeds). "
                    "See stage2b_fresh_confirmation_analysis.json for unbiased out-of-sample confirmation."
                )
                colab_ops._atomic_write_json(lab_dir / "combined_18k_analysis.json", comb)
                reanalyzed.append("combined_18k_analysis.json")

        if "stage2c_30k" in stages_out and stages_out["stage2c_30k"]["all_files_valid"]:
            rows_2c, diag_2c = analyze.load_trials_with_diagnostics([s2c_dir], expected_audit_by_id=audit_idx)
            if any(r["variant_id"] == "control_r83" for r in rows_2c):
                t2c = int(s2c_plan.get("ticks", 30000))
                res_2c = analyze.analyze_paired_cohort(
                    rows_2c, diagnostics=diag_2c, expected_ticks=t2c, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                ms_2c = analyze.summarize_milestone_trajectories(
                    rows_2c, expected_ticks=t2c, expected_controlled_gpu_time_ns=0, require_within_device=True
                )
                colab_ops._atomic_write_json(lab_dir / "stage2c_30k_analysis.json", res_2c)
                colab_ops._atomic_write_json(lab_dir / "stage2c_30k_milestones.json", ms_2c)
                reanalyzed.extend(["stage2c_30k_analysis.json", "stage2c_30k_milestones.json"])

        if "stage3_normal_gpu" in stages_out and stages_out["stage3_normal_gpu"]["all_files_valid"]:
            rows_3, diag_3 = analyze.load_trials_with_diagnostics([s3_dir], expected_audit_by_id=audit_idx)
            if any(r["variant_id"] == "control_r83" for r in rows_3):
                t3 = int(s3_plan.get("ticks", 18000))
                res_3 = analyze.analyze_paired_cohort(
                    rows_3, diagnostics=diag_3, expected_ticks=t3, expected_controlled_gpu_time_ns=None, require_within_device=True
                )
                colab_ops._atomic_write_json(lab_dir / "stage3_normal_gpu_analysis.json", res_3)
                reanalyzed.append("stage3_normal_gpu_analysis.json")
                ctrl_dirs = [d for d in (s2a_dir, s2b_dir) if d.exists()]
                if ctrl_dirs:
                    ctrl_rows, _ = analyze.load_trials_with_diagnostics(ctrl_dirs, expected_audit_by_id=audit_idx)
                    cmp_3 = analyze.compare_controlled_vs_normal_gpu(ctrl_rows, rows_3, require_within_device=True)
                    colab_ops._atomic_write_json(lab_dir / "stage3_vs_controlled_comparison.json", cmp_3)
                    reanalyzed.append("stage3_vs_controlled_comparison.json")

    all_present_valid = (
        all(s["all_files_valid"] for s in stages_out.values())
        and (cal_summary is None or cal_summary["invalid_count"] == 0)
    )
    all_present_complete = all(s["coverage"]["complete"] for s in stages_out.values()) and len(stages_out) > 0

    summary = {
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lab_dir": str(lab_dir),
        "audit_file": str(audit_file),
        "audit_sha256": _sha256_file(audit_file),
        "all_present_stages_valid": all_present_valid,
        "all_present_stages_complete": all_present_complete,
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

    if require_complete and not (all_present_valid and all_present_complete):
        raise SystemExit(
            f"Verification failed: valid={all_present_valid}, complete={all_present_complete}"
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-dir", type=Path, default=colab_ops.DEFAULT_LAB_DIR)
    p.add_argument("--audit", type=Path, default=None)
    p.add_argument("--check-only", action="store_true", help="Verify on-disk files without writing analysis JSONs")
    p.add_argument("--require-complete", action="store_true", help="Exit non-zero unless every present stage is valid and complete")
    args = p.parse_args()
    summary = verify_and_reanalyze_lab(
        args.lab_dir,
        audit_path=args.audit,
        write_outputs=not args.check_only,
        require_complete=args.require_complete,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
