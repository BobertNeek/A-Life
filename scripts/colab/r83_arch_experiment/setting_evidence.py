"""Build a concise, reproducible evidence table (CSV + Markdown index) covering EVERY
catalog entry in the R83 Standard2048 brain-architecture mutation experiment.

Uses the strict trial loader and paired statistical routines in `analyze.py`, along with
run metadata (`variant_audit.json`, `variants.json`, stage plans, selection records, and
accepted analysis JSONs when raw trial folders are absent).

Design principles:
  - Covers every original catalog entry (control, unchanged/neutral, invalid construction,
    clamped equivalence duplicates, single-edit settings, coupled edits, and multi-locus
    combinations).
  - Separates single-edit settings from multi-edit combinations; never attributes
    combination outcomes to individual genes.
  - Reports actual independent seeds per stage and unique seeds across stages, explicitly
    disclosing seed overlap (e.g. Stage 2C / Stage 3 reusing Stage 2B seeds) and selection
    exposure (exploratory Stage 2A vs disjoint Stage 2B confirmation vs focal 2C/3 panels).
  - Keeps untested, insufficient-sample, exploratory high-harm candidates, and replicated
    effects strictly honest. Emits NO composite fitness score and NO freeze/allow decisions.
  - Never embeds local machine paths in generated CSV or Markdown outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402

EVIDENCE_PRIMARY_METRICS = [
    "graduation_passed",
    "survived_horizon",
    "alive_at_end",
    "gen2_born",
    "gen2_matured",
    "gen3_born",
    "eggs_hatched",
    "meals_eaten",
    "mean_lifespan_ticks",
    "starvation_deaths",
    "starved_after_prior_meal",
    "starved_with_reachable_food_count",
]

EVIDENCE_MECHANISTIC_METRICS = [
    "mean_atp_debit",
    "mean_microsteps",
    "mean_reported_gpu_time_ns",
]

RECEPTOR_LANE_NAMES = (
    "pred_residual",
    "pain",
    "homeo_improve",
    "frustration",
    "novelty",
    "social",
    "appetitive",
    "aversive",
)

CSV_COLUMNS = [
    # Identity, edits & realized phenotype
    "catalog_idx",
    "variant_id",
    "domain",
    "catalog_group",
    "edit_scope",
    "edit_count",
    "requested_edits",
    "audit_status",
    "clamped",
    "realized_changes",
    "phenotype_equivalence",
    "independent_evidence",
    # Evidence summary & independent seed accounting
    "evidence_status",
    "unique_seeds_all_stages",
    "unique_18k_ctrl_seeds",
    "s2a_n",
    "s2b_n",
    "s2c_n",
    "s3_n",
    "stage2b_selection_role",
    "seed_overlap_and_caveats",
    # Stage 2A: exploratory 18k controlled GPU pressure = 0
    "s2a_grad_var",
    "s2a_grad_ctrl",
    "s2a_surv_var",
    "s2a_surv_ctrl",
    "s2a_d_alive",
    "s2a_alive_p",
    "s2a_alive_q",
    "s2a_gen2_var",
    "s2a_gen2_ctrl",
    "s2a_d_gen2",
    "s2a_gen3_var",
    "s2a_gen3_ctrl",
    "s2a_d_gen3",
    "s2a_eggs_hatched_var",
    "s2a_eggs_hatched_ctrl",
    "s2a_d_meals_pct",
    "s2a_starv_after_var",
    "s2a_starv_after_ctrl",
    "s2a_d_starv_after",
    "s2a_starv_tot_var",
    "s2a_starv_tot_ctrl",
    "s2a_d_atp_debit_pct",
    # Stage 2B: out-of-sample fresh-seed confirmation 18k controlled GPU = 0
    "s2b_grad_var",
    "s2b_grad_ctrl",
    "s2b_surv_var",
    "s2b_surv_ctrl",
    "s2b_d_alive",
    "s2b_alive_p",
    "s2b_alive_q",
    "s2b_d_gen2",
    "s2b_gen3_var",
    "s2b_d_gen3",
    "s2b_eggs_hatched_var",
    "s2b_d_meals_pct",
    "s2b_starv_after_var",
    "s2b_starv_after_ctrl",
    "s2b_d_starv_after",
    "s2b_starv_tot_var",
    # Stage 2C: extended 30k horizon controlled GPU = 0
    "s2c_grad_var",
    "s2c_grad_ctrl",
    "s2c_surv_var",
    "s2c_surv_ctrl",
    "s2c_d_alive",
    "s2c_d_gen3",
    "s2c_d_starv_after",
    # Stage 3: serial W=1 normal GPU timing 18k + runtime cost
    "s3_grad_var",
    "s3_grad_ctrl",
    "s3_surv_var",
    "s3_surv_ctrl",
    "s3_d_alive",
    "s3_d_starv_after",
    "s3_gpu_ms",
    "s3_throttle_red_ess",
    "s3_vs_ctrl_d_alive",
]

EVIDENCE_STATUS_ORDER = (
    "control_baseline",
    "replicated_harm",
    "replicated_benefit_candidate",
    "replicated_near_baseline",
    "mixed_or_unreplicated",
    "confirmation_insufficient_n",
    "exploratory_high_harm_candidate",
    "exploratory_harm_signal",
    "exploratory_positive_signal",
    "exploratory_inconclusive",
    "insufficient_sample",
    "untested",
    "clamp_equivalence_check",
    "not_run_unchanged_neutral",
    "not_run_invalid_construction",
)


def _sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        rounded = round(val, 6)
        if abs(rounded - round(rounded)) < 1e-6 and abs(rounded) < 1e12:
            return str(int(round(rounded)))
        return f"{rounded:.6g}"
    return str(val)


def _fmt_num(val: float | int | None, decimals: int = 2, signed: bool = False) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int) and decimals == 0:
        return f"{val:+d}" if signed else str(val)
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(float(val))


def _fmt_p(val: float | None) -> str:
    if val is None:
        return ""
    return f"{float(val):.4f}"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 1)].rstrip() + "..."


def format_requested_edits(edits: dict[str, Any] | None) -> str:
    if not edits:
        return "(none - unaltered R83 baseline)"
    parts = [f"{k}={_fmt_scalar(edits[k])}" for k in sorted(edits.keys())]
    return "; ".join(parts)


def classify_edit_scope(edits: dict[str, Any] | None, catalog_group: str) -> tuple[str, int]:
    n = len(edits or {})
    if n == 0:
        return "control", 0
    if n == 1:
        return "single_edit", 1
    if catalog_group == "single_locus":
        return "multi_edit_coupled", n
    return "multi_edit", n


def _format_rate_array_diff(field_name: str, ctrl_vals: list[Any], var_vals: list[Any]) -> str:
    c_set = sorted({round(float(x), 6) for x in ctrl_vals})
    v_set = sorted({round(float(x), 6) for x in var_vals})
    c_str = _fmt_scalar(c_set[0]) if len(c_set) == 1 else f"{_fmt_scalar(c_set[0])}..{_fmt_scalar(c_set[-1])}"
    v_str = _fmt_scalar(v_set[0]) if len(v_set) == 1 else f"{_fmt_scalar(v_set[0])}..{_fmt_scalar(v_set[-1])}"
    n_changed = sum(1 for a, b in zip(ctrl_vals, var_vals) if not math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6))
    return f"{field_name}: {c_str}->{v_str} ({n_changed}/{len(var_vals)} layers)"


def _format_decoder_policy(val: Any) -> str:
    if val is None:
        return "default"
    if not isinstance(val, dict):
        return _fmt_scalar(val)
    parts: list[str] = []
    for key in sorted(val.keys()):
        v = val[key]
        if key == "action_candidate_family_scales" and isinstance(v, list):
            non_null = [(idx, x) for idx, x in enumerate(v) if x is not None]
            if non_null:
                parts.append("family_scales=" + ",".join(f"{i}:{_fmt_scalar(x)}" for i, x in non_null))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            if not math.isclose(float(v), 1.0, rel_tol=1e-5, abs_tol=1e-6):
                parts.append(f"{key}={_fmt_scalar(v)}")
        elif v is not None:
            parts.append(f"{key}={_fmt_scalar(v)}")
    return ",".join(parts) if parts else "default"


def format_realized_changes(audit_row: dict[str, Any], ctrl_realized: dict[str, Any] | None) -> str:
    status = audit_row.get("status")
    clamps = list(audit_row.get("clamps") or [])
    if status == "control":
        return "baseline R83 (512 branches, 12 sparse edges, 24576 recurrent synapses)"
    if status == "invalid_construction":
        err = audit_row.get("build_error") or "construction rejected"
        return f"invalid construction ({err}); not simulated"
    if status == "unchanged_neutral":
        if clamps:
            return "no realized change; clamped: " + "; ".join(clamps)
        realized = audit_row.get("realized") or {}
        if ctrl_realized and realized.get("phenotype_hash") != ctrl_realized.get("phenotype_hash"):
            return "no realized brain change (procedural prior unused on trained R83)"
        return "no realized brain change (within neutral interval)"
    if status == "missing_from_audit":
        return "missing from variant_audit.json"

    realized = audit_row.get("realized") or {}
    changed_fields = list(audit_row.get("changed_fields") or [])
    if not changed_fields:
        return "no realized change"

    ctrl = ctrl_realized or {}
    parts: list[str] = []
    skip_redundant: set[str] = set()
    if "sleep_trigger_threshold" in changed_fields and "compiled_sleep_pressure_threshold" in changed_fields:
        if analyze._values_match_float_tol(
            realized.get("sleep_trigger_threshold"), realized.get("compiled_sleep_pressure_threshold")
        ):
            skip_redundant.add("compiled_sleep_pressure_threshold")
    if "sleep_consolidation_rate" in changed_fields and "effective_sleep_staging_rate" in changed_fields:
        if analyze._values_match_float_tol(
            realized.get("sleep_consolidation_rate"), realized.get("effective_sleep_staging_rate")
        ):
            skip_redundant.add("effective_sleep_staging_rate")
    if "vnext_config" in changed_fields and "vnext_flags" in changed_fields:
        skip_redundant.add("vnext_flags")

    for fld in changed_fields:
        if fld in skip_redundant:
            continue
        c_val = ctrl.get(fld)
        v_val = realized.get(fld)
        if fld == "vnext_config" and isinstance(c_val, dict) and isinstance(v_val, dict):
            sub_parts = []
            for sk in sorted(set(c_val.keys()) | set(v_val.keys())):
                if not analyze._values_match_float_tol(c_val.get(sk), v_val.get(sk), tol=1e-5):
                    sub_parts.append(f"vnext.{sk}:{_fmt_scalar(c_val.get(sk))}->{_fmt_scalar(v_val.get(sk))}")
            if sub_parts:
                parts.extend(sub_parts)
        elif fld == "learning_receptor_weights" and isinstance(c_val, list) and isinstance(v_val, list):
            for idx, (a, b) in enumerate(zip(c_val, v_val)):
                if not math.isclose(float(a), float(b), rel_tol=1e-5, abs_tol=1e-6):
                    lane = RECEPTOR_LANE_NAMES[idx] if idx < len(RECEPTOR_LANE_NAMES) else str(idx)
                    parts.append(f"receptor[{idx}:{lane}]:{_fmt_scalar(a)}->{_fmt_scalar(b)}")
        elif fld in ("recurrent_layer_waking_rates", "recurrent_layer_sleep_rates") and isinstance(c_val, list) and isinstance(v_val, list):
            parts.append(_format_rate_array_diff(fld, c_val, v_val))
        elif fld == "decoder_lifetime_rate_policy":
            parts.append(f"{fld}:{_format_decoder_policy(c_val)}->{_format_decoder_policy(v_val)}")
        else:
            parts.append(f"{fld}:{_fmt_scalar(c_val)}->{_fmt_scalar(v_val)}")

    text = "; ".join(parts)
    if clamps:
        text += " [clamped: " + "; ".join(clamps) + "]"
    return text


def _has_trial_jsons(stage_dir: Path) -> bool:
    if not stage_dir.exists() or not stage_dir.is_dir():
        return False
    return any(not p.name.startswith("_") for p in stage_dir.glob("*.json"))


def _dedup_rows_by_seed(
    rows: list[dict[str, Any]],
    *,
    expected_ticks: int | None,
    expected_pressure: Any,
    seed_subset: set[int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate accepted rows to at most one entry per (variant_id, seed) for telemetry summaries."""
    by_var_seed: dict[str, dict[int, tuple[str, dict[str, Any]]]] = {}
    for r in rows:
        if r.get("runtime_errors", 0) > 0 or not r.get("valid_termination", True):
            continue
        if expected_ticks is not None and r["ticks_requested"] != expected_ticks:
            continue
        if expected_pressure is not analyze._UNSET and r["controlled_gpu_time_ns"] != expected_pressure:
            continue
        if seed_subset is not None and r["seed"] not in seed_subset:
            continue
        vid = r["variant_id"]
        seed = int(r["seed"])
        dev = str(r.get("adapter_name", "unknown"))
        cur = by_var_seed.setdefault(vid, {})
        if seed not in cur or dev < cur[seed][0]:
            cur[seed] = (dev, r)
    return {vid: [pair[1] for _, pair in sorted(smap.items())] for vid, smap in by_var_seed.items()}


def _stage3_throttle_summary(rows: list[dict[str, Any]], *, expected_ticks: int | None) -> dict[str, dict[str, float]]:
    dedup = _dedup_rows_by_seed(rows, expected_ticks=expected_ticks, expected_pressure=None)
    out: dict[str, dict[str, float]] = {}
    for vid, vrows in dedup.items():
        if not vrows:
            continue
        n = len(vrows)
        out[vid] = {
            "n": float(n),
            "mean_gpu_ms": sum(float(r["mean_reported_gpu_time_ns"]) for r in vrows) / (n * 1e6),
            "mean_throttle_reduced": sum(float(r["throttle_reduced_count"]) for r in vrows) / n,
            "mean_throttle_essential": sum(float(r["throttle_essential_only_count"]) for r in vrows) / n,
        }
    return out


def _load_stage(
    lab_dir: Path,
    *,
    stage_key: str,
    dir_name: str,
    analysis_json_name: str,
    plan_json_name: str | None,
    default_ticks: int,
    expected_pressure: int | None,
    audit_idx: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    stage_dir = lab_dir / dir_name
    plan = _load_json(lab_dir / plan_json_name) if plan_json_name else None
    exp_ticks = int(plan["ticks"]) if isinstance(plan, dict) and plan.get("ticks") else default_ticks
    seed_subset: set[int] | None = None
    if stage_key == "stage2b" and isinstance(plan, dict) and plan.get("extra_seeds"):
        seed_subset = {int(s) for s in plan["extra_seeds"]}

    rows: list[dict[str, Any]] = []
    diag: dict[str, Any] | None = None
    cohort: dict[str, Any] | None = None
    source = "absent"

    if _has_trial_jsons(stage_dir):
        rows, diag = analyze.load_trials_with_diagnostics([stage_dir], expected_audit_by_id=audit_idx)
        source = "raw_trials"
        matching_ctrl = [
            r for r in rows
            if r["variant_id"] == "control_r83"
            and r["ticks_requested"] == exp_ticks
            and r["controlled_gpu_time_ns"] == expected_pressure
            and (seed_subset is None or r["seed"] in seed_subset)
        ]
        if matching_ctrl:
            cohort = analyze.analyze_paired_cohort(
                rows,
                diagnostics=diag,
                metrics=EVIDENCE_PRIMARY_METRICS,
                secondary_metrics=EVIDENCE_MECHANISTIC_METRICS,
                expected_ticks=exp_ticks,
                expected_controlled_gpu_time_ns=expected_pressure,
                require_within_device=True,
                seed_subset=seed_subset,
                fail_on_key_conflicts=True,
            )
    else:
        cached = _load_json(lab_dir / analysis_json_name)
        if isinstance(cached, dict) and cached.get("control_n_seeds"):
            cohort = cached
            source = "accepted_analysis_json"

    throttle_by_var = _stage3_throttle_summary(rows, expected_ticks=exp_ticks) if (stage_key == "stage3" and rows) else {}
    return {
        "stage_key": stage_key,
        "source": source,
        "expected_ticks": exp_ticks,
        "expected_pressure": expected_pressure,
        "plan": plan if isinstance(plan, dict) else {},
        "rows": rows,
        "diagnostics": diag,
        "cohort": cohort,
        "throttle_by_var": throttle_by_var,
    }


def _describe_overlap(
    s2a_seeds: set[int],
    s2b_seeds: set[int],
    s2c_seeds: set[int],
    s3_seeds: set[int],
) -> list[str]:
    notes: list[str] = []
    if s2a_seeds and s2b_seeds:
        ov_ab = len(s2a_seeds & s2b_seeds)
        if ov_ab > 0:
            notes.append(f"2B overlaps {ov_ab}/{len(s2b_seeds)} seeds with 2A")
        else:
            notes.append("2B disjoint from 2A")
    if s2c_seeds:
        ov_cb = len(s2c_seeds & s2b_seeds)
        ov_ca = len(s2c_seeds & s2a_seeds)
        if ov_cb > 0:
            notes.append(f"2C shares {ov_cb}/{len(s2c_seeds)} seeds with 2B (paired horizon, not independent)")
        elif ov_ca > 0:
            notes.append(f"2C shares {ov_ca}/{len(s2c_seeds)} seeds with 2A")
    if s3_seeds:
        ov_3b = len(s3_seeds & s2b_seeds)
        ov_3a = len(s3_seeds & s2a_seeds)
        if ov_3b > 0:
            notes.append(f"Stage 3 shares {ov_3b}/{len(s3_seeds)} seeds with 2B (paired timing, not independent)")
        elif ov_3a > 0:
            notes.append(f"Stage 3 shares {ov_3a}/{len(s3_seeds)} seeds with 2A")
    return notes


def _metric_sign(stat: dict[str, Any] | None) -> int:
    if not stat:
        return 0
    md = float(stat.get("mean_diff", 0.0))
    if abs(md) < 1e-9:
        return 0
    higher_better = bool(stat.get("higher_is_better", True))
    if higher_better:
        return 1 if md > 0 else -1
    return -1 if md > 0 else 1


def _classify_variant_evidence(
    *,
    audit_status: str,
    is_equiv_dup: bool,
    e2a: dict[str, Any] | None,
    e2b: dict[str, Any] | None,
    early_harm_flagged: bool,
) -> str:
    if audit_status == "control":
        return "control_baseline"
    if audit_status == "unchanged_neutral":
        return "not_run_unchanged_neutral"
    if audit_status == "invalid_construction":
        return "not_run_invalid_construction"
    if is_equiv_dup:
        return "clamp_equivalence_check"

    n2a = int(e2a["n_pairs"]) if e2a else 0
    n2b = int(e2b["n_pairs"]) if e2b else 0
    if n2a == 0 and n2b == 0:
        return "untested"

    core_metrics = ("survived_horizon", "alive_at_end", "gen2_born", "gen3_born")
    starv_metric = "starved_after_prior_meal"

    if n2b >= 4:
        m2b = e2b["metrics"]
        m2a = e2a["metrics"] if e2a else {}
        surv_2b = m2b.get("survived_horizon", {})
        extinct_2b = (
            float(surv_2b.get("control_mean", 0.0)) >= 0.80
            and float(surv_2b.get("variant_mean", 1.0)) <= 0.35
        )
        rep_harm = extinct_2b or any(
            m in m2b
            and float(m2b[m]["p_harm_one_sided"]) <= 0.05
            and (not m2a or _metric_sign(m2a.get(m)) == -1)
            for m in (*core_metrics, starv_metric)
        )
        any_2b_harm = extinct_2b or any(
            m in m2b and float(m2b[m]["p_harm_one_sided"]) <= 0.05
            for m in (*core_metrics, starv_metric)
        )
        rep_ben = (not any_2b_harm) and any(
            m in m2b
            and float(m2b[m]["p_benefit_one_sided"]) <= 0.05
            and (not m2a or _metric_sign(m2a.get(m)) == 1)
            for m in ("alive_at_end", "gen2_born", "gen3_born")
        )
        if rep_harm:
            return "replicated_harm"
        if rep_ben:
            return "replicated_benefit_candidate"
        any_2a_p05 = bool(m2a) and any(
            m in m2a and float(m2a[m]["p_two_sided"]) <= 0.05
            for m in (*core_metrics, starv_metric)
        )
        any_2b_p05 = any(
            m in m2b and float(m2b[m]["p_two_sided"]) <= 0.05
            for m in (*core_metrics, starv_metric)
        )
        if not any_2a_p05 and not any_2b_p05:
            return "replicated_near_baseline"
        return "mixed_or_unreplicated"

    if n2b > 0:
        return "confirmation_insufficient_n"

    if n2a < 6:
        return "insufficient_sample"

    m2a = e2a["metrics"]
    if early_harm_flagged:
        return "exploratory_high_harm_candidate"
    any_2a_harm = any(
        m in m2a and float(m2a[m]["p_harm_one_sided"]) <= 0.05
        for m in (*core_metrics, starv_metric)
    )
    any_2a_ben = any(
        m in m2a and float(m2a[m]["p_benefit_one_sided"]) <= 0.05
        for m in ("alive_at_end", "gen2_born", "gen3_born")
    )
    if any_2a_harm:
        return "exploratory_harm_signal"
    if any_2a_ben:
        return "exploratory_positive_signal"
    return "exploratory_inconclusive"


def _compute_stage2b_selection_role(
    vid: str,
    audit_status: str,
    is_equiv_dup: bool,
    s2b_selection: dict[str, Any],
    s2b_plan: dict[str, Any],
    s2b_present: bool,
    n2b: int,
) -> str:
    if audit_status == "control":
        return "matched_control"
    if audit_status in ("unchanged_neutral", "invalid_construction", "missing_from_audit"):
        return f"not_runnable_{audit_status}"
    if is_equiv_dup:
        return "excluded_phenotype_duplicate"

    audited_set = set(s2b_selection.get("audited_early_rejections") or s2b_plan.get("audited_early_rejections") or [])
    elim_set = set(s2b_selection.get("eliminated_variants") or s2b_plan.get("eliminated_variants") or [])
    sel_reasons = s2b_plan.get("selection_reasons") or {}
    target_set = set(s2b_plan.get("target_ids") or [])
    scope = s2b_plan.get("stage2b_scope") or ""

    if vid in audited_set:
        return "audited_early_rejection_2b" if n2b > 0 else "audited_early_rejection_planned"
    if vid in elim_set:
        return "eliminated_early_harm_2a"
    if vid in sel_reasons:
        return f"selected_2b:{sel_reasons[vid].split(':', 1)[0]}"
    if vid in target_set:
        return "selected_2b"
    if s2b_plan or s2b_present:
        if "stratified" in scope or (target_set and vid not in target_set):
            return "omitted_by_stratified_2b"
        return "not_in_2b"
    return "no_2b_yet"


def build_setting_evidence(
    lab_dir: Path,
    *,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    """Load audited catalog + strict stage trial/analysis evidence and build per-setting rows."""
    audit_file = audit_path or (lab_dir / "variant_audit.json")
    if not audit_file.exists():
        raise FileNotFoundError(f"variant_audit.json not found at {audit_file}")

    audit_data = _load_json(audit_file)
    audit_variants: list[dict[str, Any]] = list(audit_data.get("variants") or [])
    audit_idx = analyze.load_variant_audit_index(audit_file)

    # Preserve every original catalog entry (also cross-check variants.json if present).
    catalog_entries = list(audit_variants)
    variants_json = _load_json(lab_dir / "variants.json")
    if isinstance(variants_json, list):
        seen_ids = {v["id"] for v in catalog_entries if isinstance(v, dict) and "id" in v}
        for v in variants_json:
            if isinstance(v, dict) and isinstance(v.get("id"), str) and v["id"] not in seen_ids:
                catalog_entries.append({
                    "id": v["id"],
                    "domain": v.get("domain", "unknown"),
                    "group": v.get("group", "unknown"),
                    "notes": v.get("notes", ""),
                    "edits": v.get("edits") or {},
                    "status": "missing_from_audit",
                    "build_error": None,
                    "clamps": [],
                    "changed_fields": [],
                    "realized": None,
                })

    meta = _load_json(lab_dir / "experiment_meta.json") or {}
    baseline = _load_json(lab_dir / "baseline_manifest.json") or {}
    pipe = _load_json(lab_dir / "pipeline_summary.json") or {}
    verif = _load_json(lab_dir / "independent_verification.json") or {}
    s2b_selection_disk = _load_json(lab_dir / "stage2b_selection.json") or {}

    # Load all four stages strictly.
    st2a = _load_stage(
        lab_dir,
        stage_key="stage2a",
        dir_name="stage2a",
        analysis_json_name="stage2a_analysis.json",
        plan_json_name=None,
        default_ticks=18000,
        expected_pressure=0,
        audit_idx=audit_idx,
    )
    st2b = _load_stage(
        lab_dir,
        stage_key="stage2b",
        dir_name="stage2b",
        analysis_json_name="stage2b_fresh_confirmation_analysis.json",
        plan_json_name="stage2b_plan.json",
        default_ticks=18000,
        expected_pressure=0,
        audit_idx=audit_idx,
    )
    st2c = _load_stage(
        lab_dir,
        stage_key="stage2c",
        dir_name="stage2c_30k",
        analysis_json_name="stage2c_30k_analysis.json",
        plan_json_name="stage2c_plan.json",
        default_ticks=30000,
        expected_pressure=0,
        audit_idx=audit_idx,
    )
    st3 = _load_stage(
        lab_dir,
        stage_key="stage3",
        dir_name="stage3_normal_gpu",
        analysis_json_name="stage3_normal_gpu_analysis.json",
        plan_json_name="stage3_plan.json",
        default_ticks=18000,
        expected_pressure=None,
        audit_idx=audit_idx,
    )

    c2a = st2a["cohort"]
    c2b = st2b["cohort"]
    c2c = st2c["cohort"]
    c3 = st3["cohort"]

    # Stage 3 vs controlled 18k comparison
    s3_cmp: dict[str, Any] | None = None
    if st3["rows"] and (st2a["rows"] or st2b["rows"]):
        s3_cmp = analyze.compare_controlled_vs_normal_gpu(
            st2a["rows"] + st2b["rows"],
            st3["rows"],
            require_within_device=True,
        )
    else:
        cached_cmp = _load_json(lab_dir / "stage3_vs_controlled_comparison.json")
        if isinstance(cached_cmp, dict):
            s3_cmp = cached_cmp

    # Early-rejection selection (read from disk if present; else compute if Stage 2A has n>=6 variants)
    s2b_selection = dict(s2b_selection_disk)
    if not s2b_selection and c2a and any(
        e.get("counted_as_independent_evidence", True) and int(e.get("n_pairs", 0)) >= 6
        for e in (c2a.get("variants") or {}).values()
    ):
        s2b_selection = analyze.select_early_rejections(c2a)

    flagged_early_harm = set(s2b_selection.get("eliminated_variants") or []) | set(
        s2b_selection.get("audited_early_rejections") or []
    )

    # Identify phenotype-equivalence relationships from audit hashes + empirical Stage 2A checks
    ctrl_entry = next((v for v in catalog_entries if v.get("id") == "control_r83"), None)
    ctrl_realized = (ctrl_entry or {}).get("realized")
    ctrl_hash = (ctrl_realized or {}).get("phenotype_hash")

    phash_groups: dict[str, list[dict[str, Any]]] = {}
    for v in catalog_entries:
        if v.get("status") in ("expressed_changed", "clamped_expressed"):
            ph = (v.get("realized") or {}).get("phenotype_hash")
            if ph:
                phash_groups.setdefault(ph, []).append(v)

    canonical_of: dict[str, str] = {}
    dups_of_canonical: dict[str, list[str]] = {}
    for _, grp in sorted(phash_groups.items()):
        if len(grp) <= 1:
            continue
        ordered = sorted(grp, key=lambda x: (1 if x.get("status") == "clamped_expressed" else 0, x["id"]))
        canon_id = ordered[0]["id"]
        for dup in ordered[1:]:
            canonical_of[dup["id"]] = canon_id
            dups_of_canonical.setdefault(canon_id, []).append(dup["id"])

    equiv_checks_by_dup: dict[str, dict[str, Any]] = {}
    for cohort in (c2a, c2b, c2c, c3):
        if not cohort:
            continue
        for chk in cohort.get("phenotype_equivalence_checks") or []:
            dup_id = chk.get("duplicate_variant_id")
            if dup_id and dup_id not in equiv_checks_by_dup:
                equiv_checks_by_dup[dup_id] = chk

    s2a_ctrl_seeds = set(int(s) for s in (c2a or {}).get("control_seeds") or [])
    s2b_ctrl_seeds = set(int(s) for s in (c2b or {}).get("control_seeds") or [])
    s2c_ctrl_seeds = set(int(s) for s in (c2c or {}).get("control_seeds") or [])
    s3_ctrl_seeds = set(int(s) for s in (c3 or {}).get("control_seeds") or [])

    rows_out: list[dict[str, Any]] = []
    for idx, entry in enumerate(catalog_entries, start=1):
        vid = entry["id"]
        domain = str(entry.get("domain", "unknown"))
        group = str(entry.get("group", "unknown"))
        edits = entry.get("edits") or {}
        audit_status = str(entry.get("status", "unknown"))
        clamps = list(entry.get("clamps") or [])
        edit_scope, edit_count = classify_edit_scope(edits, group)
        req_edits_str = format_requested_edits(edits)
        realized_str = format_realized_changes(entry, ctrl_realized)

        is_ctrl = audit_status == "control" or vid == "control_r83"
        is_equiv_dup = vid in canonical_of
        independent_ev = (audit_status in ("expressed_changed", "clamped_expressed")) and (not is_equiv_dup)

        # Phenotype equivalence description
        if is_ctrl:
            pheno_equiv = "baseline"
        elif audit_status == "invalid_construction":
            pheno_equiv = "invalid_not_built"
        elif audit_status == "unchanged_neutral":
            v_hash = (entry.get("realized") or {}).get("phenotype_hash")
            if ctrl_hash and v_hash == ctrl_hash:
                pheno_equiv = "matches_control_phenotype"
            else:
                pheno_equiv = "no_expressed_change"
        elif is_equiv_dup:
            canon_id = canonical_of[vid]
            chk = equiv_checks_by_dup.get(vid)
            if chk and chk.get("shared_seeds"):
                pheno_equiv = (
                    f"duplicate_of:{canon_id} "
                    f"(matched {chk['exact_matches_shared_seeds']}/{len(chk['shared_seeds'])} shared seeds)"
                )
            else:
                pheno_equiv = f"duplicate_of:{canon_id} (audit hash match)"
        elif vid in dups_of_canonical:
            pheno_equiv = "canonical_for:" + ",".join(dups_of_canonical[vid])
        elif audit_status == "missing_from_audit":
            pheno_equiv = "missing_from_audit"
        else:
            pheno_equiv = "unique"

        # Per-stage entries
        e2a = None if is_ctrl else ((c2a or {}).get("variants") or {}).get(vid)
        e2b = None if is_ctrl else ((c2b or {}).get("variants") or {}).get(vid)
        e2c = None if is_ctrl else ((c2c or {}).get("variants") or {}).get(vid)
        e3 = None if is_ctrl else ((c3 or {}).get("variants") or {}).get(vid)

        if is_ctrl:
            s2a_seeds = set(s2a_ctrl_seeds)
            s2b_seeds = set(s2b_ctrl_seeds)
            s2c_seeds = set(s2c_ctrl_seeds)
            s3_seeds = set(s3_ctrl_seeds)
        else:
            s2a_seeds = {int(s) for s in (e2a or {}).get("seeds") or []}
            s2b_seeds = {int(s) for s in (e2b or {}).get("seeds") or []}
            s2c_seeds = {int(s) for s in (e2c or {}).get("seeds") or []}
            s3_seeds = {int(s) for s in (e3 or {}).get("seeds") or []}

        n2a, n2b, n2c, n3 = len(s2a_seeds), len(s2b_seeds), len(s2c_seeds), len(s3_seeds)
        uniq_18k = len(s2a_seeds | s2b_seeds)
        uniq_all = len(s2a_seeds | s2b_seeds | s2c_seeds | s3_seeds)

        ev_status = _classify_variant_evidence(
            audit_status=audit_status,
            is_equiv_dup=is_equiv_dup,
            e2a=e2a,
            e2b=e2b,
            early_harm_flagged=(vid in flagged_early_harm),
        )
        sel_role = _compute_stage2b_selection_role(
            vid,
            audit_status,
            is_equiv_dup,
            s2b_selection,
            st2b["plan"],
            c2b is not None,
            n2b,
        )

        # Build concise caveats / seed overlap note
        caveats: list[str] = []
        caveats.extend(_describe_overlap(s2a_seeds, s2b_seeds, s2c_seeds, s3_seeds))
        if edit_scope == "multi_edit":
            caveats.append("multi-edit combo (do not attribute to single gene)")
        elif edit_scope == "multi_edit_coupled":
            caveats.append("coupled 2-key edit (not isolated single setting)")
        if ev_status == "insufficient_sample":
            rt2a = (e2a or {}).get("raw_totals") or {}
            if n2a > 0 and rt2a.get("survived_horizon_count") == 0:
                caveats.append(f"tiny sample n={n2a} (extinct {n2a}/{n2a}; unreplicated)")
            else:
                caveats.append(f"tiny sample n={n2a} (do not generalize)")
        elif ev_status == "confirmation_insufficient_n":
            caveats.append(f"2B confirmation tiny sample n={n2b}")
        elif ev_status.startswith("exploratory_"):
            caveats.append("exploratory 2A only (no fresh-seed 2B confirmation)")
        elif ev_status == "clamp_equivalence_check":
            caveats.append("excluded from independent counts and FDR/Holm")
        elif ev_status == "not_run_invalid_construction":
            caveats.append("construction error, never biological death")
        elif ev_status == "not_run_unchanged_neutral":
            caveats.append("no expressed brain change; not simulated")
        elif ev_status == "untested":
            caveats.append("no valid paired trials yet")
        if is_ctrl:
            conc = (c2a or {}).get("cross_device_control_concordance") or []
            if conc:
                exact_c = sum(1 for x in conc if x.get("outcomes_match_exactly"))
                caveats.append(f"cross-device repeats deduplicated ({exact_c}/{len(conc)} exact 2A)")

        # Stage 3 runtime cost fields
        s3_gpu_ms_val: float | None = None
        s3_throt_str = ""
        s3_vs_ctrl_alive: float | None = None
        s3_cmp_entry = ((s3_cmp or {}).get("variants") or {}).get(vid)
        if vid in st3["throttle_by_var"]:
            tb = st3["throttle_by_var"][vid]
            s3_gpu_ms_val = tb["mean_gpu_ms"]
            s3_throt_str = f"{tb['mean_throttle_reduced']:.0f}/{tb['mean_throttle_essential']:.0f}"
        elif s3_cmp_entry:
            ms_cmp = s3_cmp_entry.get("metrics_normal_minus_controlled") or {}
            gpu_ns = (ms_cmp.get("mean_reported_gpu_time_ns") or {}).get("variant_mean")
            if gpu_ns is not None:
                s3_gpu_ms_val = float(gpu_ns) / 1e6
            s3_throt_str = (
                f"{float(s3_cmp_entry.get('normal_mean_throttle_reduced', 0.0)):.0f}/"
                f"{float(s3_cmp_entry.get('normal_mean_throttle_essential', 0.0)):.0f}"
            )
        elif is_ctrl and c3 and (c3.get("control_stats") or {}).get("mean_reported_gpu_time_ns"):
            s3_gpu_ms_val = float(c3["control_stats"]["mean_reported_gpu_time_ns"]["mean"]) / 1e6
        elif e3 and (e3.get("mechanistic_metrics") or {}).get("mean_reported_gpu_time_ns"):
            s3_gpu_ms_val = float(e3["mechanistic_metrics"]["mean_reported_gpu_time_ns"]["variant_mean"]) / 1e6

        if s3_cmp_entry:
            ms_cmp = s3_cmp_entry.get("metrics_normal_minus_controlled") or {}
            if "alive_at_end" in ms_cmp:
                s3_vs_ctrl_alive = float(ms_cmp["alive_at_end"]["mean_diff"])

        # Populate CSV row
        row: dict[str, Any] = {col: "" for col in CSV_COLUMNS}
        row.update({
            "catalog_idx": idx,
            "variant_id": vid,
            "domain": domain,
            "catalog_group": group,
            "edit_scope": edit_scope,
            "edit_count": edit_count,
            "requested_edits": req_edits_str,
            "audit_status": audit_status,
            "clamped": "true" if clamps else "false",
            "realized_changes": realized_str,
            "phenotype_equivalence": pheno_equiv,
            "independent_evidence": "true" if independent_ev else "false",
            "evidence_status": ev_status,
            "unique_seeds_all_stages": uniq_all,
            "unique_18k_ctrl_seeds": uniq_18k,
            "s2a_n": n2a,
            "s2b_n": n2b,
            "s2c_n": n2c,
            "s3_n": n3,
            "stage2b_selection_role": sel_role,
            "seed_overlap_and_caveats": "; ".join(caveats) if caveats else "none",
        })

        # Fill Stage 2A fields
        if is_ctrl and c2a and c2a.get("control_raw_totals"):
            crt = c2a["control_raw_totals"]
            row.update({
                "s2a_grad_var": crt.get("graduation_passes", ""),
                "s2a_surv_var": crt.get("survived_horizon_count", ""),
                "s2a_gen2_var": crt.get("total_gen2_born", ""),
                "s2a_gen3_var": crt.get("total_gen3_born", ""),
                "s2a_eggs_hatched_var": crt.get("total_eggs_hatched", ""),
                "s2a_starv_after_var": crt.get("total_starved_after_prior_meal", ""),
                "s2a_starv_tot_var": crt.get("total_starvation_deaths", ""),
            })
        elif e2a:
            rt = e2a.get("raw_totals") or {}
            ms = e2a.get("metrics") or {}
            mech = e2a.get("mechanistic_metrics") or {}
            al = ms.get("alive_at_end") or {}
            g2 = ms.get("gen2_born") or {}
            g3 = ms.get("gen3_born") or {}
            ml = ms.get("meals_eaten") or {}
            sa = ms.get("starved_after_prior_meal") or {}
            atp = mech.get("mean_atp_debit") or {}
            row.update({
                "s2a_grad_var": rt.get("graduation_passes", ""),
                "s2a_grad_ctrl": rt.get("control_graduation_passes", ""),
                "s2a_surv_var": rt.get("survived_horizon_count", ""),
                "s2a_surv_ctrl": rt.get("control_survived_horizon_count", ""),
                "s2a_d_alive": _fmt_num(al.get("mean_diff"), 2, signed=True),
                "s2a_alive_p": _fmt_p(al.get("p_two_sided")) if n2a >= 2 else "",
                "s2a_alive_q": _fmt_p(al.get("fdr_q")) if (n2a >= 2 and al.get("fdr_q") is not None) else "",
                "s2a_gen2_var": rt.get("total_gen2_born", ""),
                "s2a_gen2_ctrl": rt.get("control_total_gen2_born", ""),
                "s2a_d_gen2": _fmt_num(g2.get("mean_diff"), 2, signed=True),
                "s2a_gen3_var": rt.get("total_gen3_born", ""),
                "s2a_gen3_ctrl": rt.get("control_total_gen3_born", ""),
                "s2a_d_gen3": _fmt_num(g3.get("mean_diff"), 2, signed=True),
                "s2a_eggs_hatched_var": rt.get("total_eggs_hatched", ""),
                "s2a_eggs_hatched_ctrl": _control_eggs_hatched(c2a, e2a),
                "s2a_d_meals_pct": _fmt_num(ml.get("rel_pct"), 1, signed=True),
                "s2a_starv_after_var": rt.get("total_starved_after_prior_meal", ""),
                "s2a_starv_after_ctrl": rt.get("control_total_starved_after_prior_meal", ""),
                "s2a_d_starv_after": _fmt_num(sa.get("mean_diff"), 2, signed=True),
                "s2a_starv_tot_var": rt.get("total_starvation_deaths", ""),
                "s2a_starv_tot_ctrl": rt.get("control_total_starvation_deaths", ""),
                "s2a_d_atp_debit_pct": _fmt_num(atp.get("rel_pct"), 1, signed=True),
            })

        # Fill Stage 2B fields
        if is_ctrl and c2b and c2b.get("control_raw_totals"):
            crt = c2b["control_raw_totals"]
            row.update({
                "s2b_grad_var": crt.get("graduation_passes", ""),
                "s2b_surv_var": crt.get("survived_horizon_count", ""),
                "s2b_gen3_var": crt.get("total_gen3_born", ""),
                "s2b_eggs_hatched_var": crt.get("total_eggs_hatched", ""),
                "s2b_starv_after_var": crt.get("total_starved_after_prior_meal", ""),
                "s2b_starv_tot_var": crt.get("total_starvation_deaths", ""),
            })
        elif e2b:
            rt = e2b.get("raw_totals") or {}
            ms = e2b.get("metrics") or {}
            al = ms.get("alive_at_end") or {}
            g2 = ms.get("gen2_born") or {}
            g3 = ms.get("gen3_born") or {}
            ml = ms.get("meals_eaten") or {}
            sa = ms.get("starved_after_prior_meal") or {}
            row.update({
                "s2b_grad_var": rt.get("graduation_passes", ""),
                "s2b_grad_ctrl": rt.get("control_graduation_passes", ""),
                "s2b_surv_var": rt.get("survived_horizon_count", ""),
                "s2b_surv_ctrl": rt.get("control_survived_horizon_count", ""),
                "s2b_d_alive": _fmt_num(al.get("mean_diff"), 2, signed=True),
                "s2b_alive_p": _fmt_p(al.get("p_two_sided")) if n2b >= 2 else "",
                "s2b_alive_q": _fmt_p(al.get("fdr_q")) if (n2b >= 2 and al.get("fdr_q") is not None) else "",
                "s2b_d_gen2": _fmt_num(g2.get("mean_diff"), 2, signed=True),
                "s2b_gen3_var": rt.get("total_gen3_born", ""),
                "s2b_d_gen3": _fmt_num(g3.get("mean_diff"), 2, signed=True),
                "s2b_eggs_hatched_var": rt.get("total_eggs_hatched", ""),
                "s2b_d_meals_pct": _fmt_num(ml.get("rel_pct"), 1, signed=True),
                "s2b_starv_after_var": rt.get("total_starved_after_prior_meal", ""),
                "s2b_starv_after_ctrl": rt.get("control_total_starved_after_prior_meal", ""),
                "s2b_d_starv_after": _fmt_num(sa.get("mean_diff"), 2, signed=True),
                "s2b_starv_tot_var": rt.get("total_starvation_deaths", ""),
            })

        # Fill Stage 2C fields
        if is_ctrl and c2c and c2c.get("control_raw_totals"):
            crt = c2c["control_raw_totals"]
            row.update({
                "s2c_grad_var": crt.get("graduation_passes", ""),
                "s2c_surv_var": crt.get("survived_horizon_count", ""),
            })
        elif e2c:
            rt = e2c.get("raw_totals") or {}
            ms = e2c.get("metrics") or {}
            row.update({
                "s2c_grad_var": rt.get("graduation_passes", ""),
                "s2c_grad_ctrl": rt.get("control_graduation_passes", ""),
                "s2c_surv_var": rt.get("survived_horizon_count", ""),
                "s2c_surv_ctrl": rt.get("control_survived_horizon_count", ""),
                "s2c_d_alive": _fmt_num((ms.get("alive_at_end") or {}).get("mean_diff"), 2, signed=True),
                "s2c_d_gen3": _fmt_num((ms.get("gen3_born") or {}).get("mean_diff"), 2, signed=True),
                "s2c_d_starv_after": _fmt_num((ms.get("starved_after_prior_meal") or {}).get("mean_diff"), 2, signed=True),
            })

        # Fill Stage 3 fields
        if is_ctrl and c3 and c3.get("control_raw_totals"):
            crt = c3["control_raw_totals"]
            row.update({
                "s3_grad_var": crt.get("graduation_passes", ""),
                "s3_surv_var": crt.get("survived_horizon_count", ""),
                "s3_gpu_ms": _fmt_num(s3_gpu_ms_val, 2),
                "s3_throttle_red_ess": s3_throt_str,
                "s3_vs_ctrl_d_alive": _fmt_num(s3_vs_ctrl_alive, 2, signed=True),
            })
        elif e3:
            rt = e3.get("raw_totals") or {}
            ms = e3.get("metrics") or {}
            row.update({
                "s3_grad_var": rt.get("graduation_passes", ""),
                "s3_grad_ctrl": rt.get("control_graduation_passes", ""),
                "s3_surv_var": rt.get("survived_horizon_count", ""),
                "s3_surv_ctrl": rt.get("control_survived_horizon_count", ""),
                "s3_d_alive": _fmt_num((ms.get("alive_at_end") or {}).get("mean_diff"), 2, signed=True),
                "s3_d_starv_after": _fmt_num((ms.get("starved_after_prior_meal") or {}).get("mean_diff"), 2, signed=True),
                "s3_gpu_ms": _fmt_num(s3_gpu_ms_val, 2),
                "s3_throttle_red_ess": s3_throt_str,
                "s3_vs_ctrl_d_alive": _fmt_num(s3_vs_ctrl_alive, 2, signed=True),
            })

        rows_out.append(row)

    return {
        "run_id": str(meta.get("run_id") or lab_dir.name),
        "checkpoint_sha256": str(
            baseline.get("checkpoint_sha256")
            or audit_data.get("checkpoint_sha256")
            or analyze.EXPECTED_R83_SHA256
        ),
        "audit_sha256": _sha256_file(audit_file),
        "pipeline_phase": str(pipe.get("phase") or "snapshot_or_in_progress"),
        "all_stages_complete_and_validated": bool(pipe.get("all_stages_complete_and_validated", False)),
        "independent_verification": verif,
        "catalog_total": len(rows_out),
        "stages": {
            "stage2a": st2a,
            "stage2b": st2b,
            "stage2c": st2c,
            "stage3": st3,
        },
        "stage2b_selection": s2b_selection,
        "stage3_comparison": s3_cmp,
        "rows": rows_out,
    }


def _control_eggs_hatched(cohort: dict[str, Any] | None, entry: dict[str, Any]) -> Any:
    """Compute matched control total eggs hatched from paired control_mean * n_pairs."""
    if not entry:
        return ""
    stat = (entry.get("metrics") or {}).get("eggs_hatched")
    if stat and "control_mean" in stat:
        return int(round(float(stat["control_mean"]) * int(entry["n_pairs"])))
    if cohort and cohort.get("control_raw_totals") and entry.get("n_pairs") == cohort.get("control_n_seeds"):
        return cohort["control_raw_totals"].get("total_eggs_hatched", "")
    return ""


def write_evidence_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})


def _fmt_md_pair(var_val: Any, ctrl_val: Any, *, is_ctrl: bool, n: int) -> str:
    if n == 0 or var_val == "":
        return "-"
    if is_ctrl:
        return f"{var_val}/{n}"
    return f"{var_val}/{n} vs {ctrl_val}/{n}"


def _fmt_md_starv(var_after: Any, ctrl_after: Any, d_after: str, *, is_ctrl: bool, n: int) -> str:
    if n == 0 or var_after == "":
        return "-"
    if is_ctrl:
        return f"{var_after} total"
    return f"{var_after} vs {ctrl_after} ({d_after})" if d_after else f"{var_after} vs {ctrl_after}"


def _primary_stage_prefix(row: dict[str, Any]) -> tuple[str, int]:
    """Choose the strongest stage to highlight in the compact Markdown row (2B if present, else 2A)."""
    n2b = int(row["s2b_n"])
    n2a = int(row["s2a_n"])
    if n2b > 0:
        return "s2b", n2b
    return "s2a", n2a


def _fmt_md_row_summary(row: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Return compact (seeds_str, surv_grad_str, d_alive_str, repro_str, starv_str) for Markdown index."""
    is_ctrl = row["audit_status"] == "control"
    n2a, n2b, n2c, n3 = int(row["s2a_n"]), int(row["s2b_n"]), int(row["s2c_n"]), int(row["s3_n"])
    uniq = int(row["unique_seeds_all_stages"])
    seeds_str = f"{n2a}/{n2b}/{n2c}/{n3} ({uniq})"

    pref, n = _primary_stage_prefix(row)
    tag = "2B" if pref == "s2b" else "2A"
    if n == 0:
        return seeds_str, "-", "-", "-", "-"

    surv = _fmt_md_pair(row[f"{pref}_surv_var"], row[f"{pref}_surv_ctrl"], is_ctrl=is_ctrl, n=n)
    grad = _fmt_md_pair(row[f"{pref}_grad_var"], row[f"{pref}_grad_ctrl"], is_ctrl=is_ctrl, n=n)
    surv_grad = f"{tag} surv {surv}; grad {grad}"

    if is_ctrl:
        d_alive = "baseline"
        if pref == "s2a":
            repro = f"g2={row['s2a_gen2_var']}, g3={row['s2a_gen3_var']}"
        else:
            repro = f"g3={row['s2b_gen3_var']}, hatch={row['s2b_eggs_hatched_var']}"
        starv = f"{tag} {row[f'{pref}_starv_after_var']}/{row[f'{pref}_starv_tot_var']} (after/tot)"
    else:
        p_txt = row[f"{pref}_alive_p"]
        show_p = bool(p_txt) and n >= 4
        d_alive = f"{tag} {row[f'{pref}_d_alive']}" + (f" (p={p_txt})" if show_p else "")
        if pref == "s2b" and n2a > 0:
            d_alive = f"2A {row['s2a_d_alive']}; 2B {row['s2b_d_alive']}" + (f" (p={p_txt})" if show_p else "")
        if n2c > 0 and row["s2c_d_alive"]:
            d_alive += f"; 2C {row['s2c_d_alive']}"
        repro = f"{tag} g2 {row[f'{pref}_d_gen2']}, g3 {row[f'{pref}_d_gen3']}"
        starv = f"{tag} {_fmt_md_starv(row[f'{pref}_starv_after_var'], row[f'{pref}_starv_after_ctrl'], row[f'{pref}_d_starv_after'], is_ctrl=False, n=n)}"
        if n3 > 0 and row["s3_gpu_ms"]:
            starv += f"; S3 {row['s3_gpu_ms']}ms"

    return seeds_str, surv_grad, d_alive, repro, starv


def render_evidence_markdown(
    bundle: dict[str, Any],
    *,
    csv_filename: str,
) -> str:
    rows = bundle["rows"]
    stages = bundle["stages"]
    c2a = stages["stage2a"]["cohort"]
    c2b = stages["stage2b"]["cohort"]
    c2c = stages["stage2c"]["cohort"]
    c3 = stages["stage3"]["cohort"]
    verif = bundle.get("independent_verification") or {}

    status_counts: dict[str, int] = {}
    for r in rows:
        st = r["audit_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    lines: list[str] = []
    lines.append("# R83 Brain-Setting Evidence Index")
    lines.append("")
    lines.append(
        "Plain-language evidence index covering every original catalog entry in the R83 Standard2048 "
        "brain-architecture mutation experiment. Full numeric columns live in the companion CSV "
        f"`{csv_filename}`."
    )
    lines.append("")
    lines.append("## Scope, provenance, and limits")
    lines.append("")
    lines.append(f"- **Run ID:** `{bundle['run_id']}` | **Pipeline state:** `{bundle['pipeline_phase']}` (`all_stages_complete_and_validated={bundle['all_stages_complete_and_validated']}`)")
    lines.append(f"- **Checkpoint SHA-256:** `{bundle['checkpoint_sha256']}`")
    if bundle.get("audit_sha256"):
        lines.append(f"- **Variant audit SHA-256:** `{bundle['audit_sha256']}`")
    if verif:
        lines.append(
            f"- **Independent verification:** `all_present_stages_valid={verif.get('all_present_stages_valid')}`, "
            f"`total_valid_trials={verif.get('total_valid_trials')}`, `invalid_files={verif.get('total_invalid_files')}`, "
            f"`runtime_errors={verif.get('total_runtime_errors')}`, `failed_births={verif.get('total_failed_births')}`, "
            f"`key_conflicts={verif.get('total_key_conflicts')}`."
        )
    lines.append(
        f"- **Catalog coverage ({bundle['catalog_total']} original entries):** "
        + ", ".join(f"`{k}`={v}" for k, v in sorted(status_counts.items()))
        + "."
    )
    lines.append(
        "- **How to read this table honestly:** All trials hold R83's 32,768 foundation weights and non-brain "
        "chromosomes fixed on natural Island (`nursery-grove-v5`, 4 juvenile founders, `mutations_disabled=true`). "
        "This table assigns **no** freeze/allow rules, uses **no** composite viability score, and does **not** infer "
        "individual gene effects from multi-edit combinations. Tiny samples (`n < 6` exploratory or `n < 4` confirmation) "
        "are marked insufficient rather than generalized."
    )
    lines.append(
        "- **Runtime cost note:** Stages 2A, 2B, and 2C run multiple workers per GPU under `controlled_gpu_time_ns=0`, "
        "so wall-clock `ticks_per_second` is confounded by GPU concurrency and population size; deterministic neural work "
        "(`mean_atp_debit` %) is reported in CSV, while live uncontended GPU time (`ms`) and throttling are measured only in Stage 3 (`W=1`)."
    )
    lines.append("")

    # Stage overview table
    lines.append("## Stage coverage, seed overlap, and control baselines")
    lines.append("")
    lines.append(
        "| Stage | Source | Control seeds (n) | Variants (unique / nominal) | Seed overlap / scope | Integrity (err / fb / inv / conf) | Control baseline (grad, surv, g2/g3, starved after meal/tot) |"
    )
    lines.append("|---|---|---:|---:|---|---|---|")

    s2a_s = set((c2a or {}).get("control_seeds") or [])
    s2b_s = set((c2b or {}).get("control_seeds") or [])
    stage_meta = [
        ("Stage 2A (18k, ctrl=0)", stages["stage2a"]),
        ("Stage 2B (18k, ctrl=0)", stages["stage2b"]),
        ("Stage 2C (30k, ctrl=0)", stages["stage2c"]),
        ("Stage 3 (18k, W=1 normal GPU)", stages["stage3"]),
    ]
    for label, st in stage_meta:
        coh = st["cohort"]
        if not coh:
            diag = st.get("diagnostics")
            if diag:
                integ = f"{diag['runtime_error_count']}/{diag['failed_birth_count']}/{diag['invalid_file_count']}/{diag['key_conflict_count']}"
                lines.append(f"| {label} | `{st['source']}` | 0 | 0 / 0 | no matched control yet | {integ} | n/a |")
            else:
                lines.append(f"| {label} | `not_present` | 0 | 0 / 0 | not run yet | - | - |")
            continue

        c_seeds = set(coh.get("control_seeds") or [])
        n_ctrl = int(coh.get("control_n_seeds") or 0)
        n_uniq = int(coh.get("unique_changed_phenotypes_evaluated", coh.get("variants_evaluated", 0)))
        n_nom = int(coh.get("nominal_variants_evaluated", n_uniq))
        ov_parts: list[str] = []
        if st["stage_key"] == "stage2a":
            n_pairs_vals = [int(e["n_pairs"]) for e in (coh.get("variants") or {}).values()]
            if n_pairs_vals and min(n_pairs_vals) < n_ctrl:
                ov_parts.append(f"partial ({min(n_pairs_vals)}..{max(n_pairs_vals)} seeds/variant)")
            else:
                ov_parts.append("exploratory screen")
        elif st["stage_key"] == "stage2b":
            scope = (st.get("plan") or {}).get("stage2b_scope") or "confirmation"
            ov_ab = len(c_seeds & s2a_s)
            ov_parts.append(f"{scope}; shares {ov_ab}/{len(c_seeds)} w/ 2A")
        elif st["stage_key"] in ("stage2c", "stage3"):
            ov_b = len(c_seeds & s2b_s)
            ov_a = len(c_seeds & s2a_s)
            ov_parts.append(f"focal; shares {ov_b}/{len(c_seeds)} w/ 2B, {ov_a}/{len(c_seeds)} w/ 2A")
        conc = coh.get("cross_device_control_concordance") or []
        if conc:
            ex = sum(1 for x in conc if x.get("outcomes_match_exactly"))
            ov_parts.append(f"{ex}/{len(conc)} cross-device ctrl repeats matched")

        integ = (
            f"{coh.get('runtime_error_count', 0)}/"
            f"{coh.get('failed_birth_count', 0)}/"
            f"{coh.get('invalid_file_count', 0)}/"
            f"{coh.get('key_conflict_count', 0)}"
        )
        unpaired_n = int(coh.get("unpaired_variant_trial_count", 0))
        if unpaired_n > 0:
            integ += f" (unpaired={unpaired_n})"
        crt = coh.get("control_raw_totals") or {}
        ctrl_txt = (
            f"grad {crt.get('graduation_passes', '?')}/{n_ctrl}, "
            f"surv {crt.get('survived_horizon_count', '?')}/{n_ctrl}, "
            f"g2/g3 {crt.get('total_gen2_born', '?')}/{crt.get('total_gen3_born', '?')}, "
            f"starv {crt.get('total_starved_after_prior_meal', '?')}/{crt.get('total_starvation_deaths', '?')}"
        )
        lines.append(
            f"| {label} | `{st['source']}` | {n_ctrl} | {n_uniq} / {n_nom} | "
            f"{_md_escape('; '.join(ov_parts))} | {integ} | {ctrl_txt} |"
        )
    lines.append("")

    # Evidence bucket summary
    lines.append("## Evidence status summary (all catalog entries)")
    lines.append("")
    lines.append("| Evidence status | Single-edit | Coupled / multi-edit | Control / diag / clamp-dup | Total |")
    lines.append("|---|---:|---:|---:|---:|")
    for st_name in EVIDENCE_STATUS_ORDER:
        sub = [r for r in rows if r["evidence_status"] == st_name]
        if not sub:
            continue
        n_single = sum(1 for r in sub if r["independent_evidence"] == "true" and r["edit_scope"] == "single_edit")
        n_multi = sum(1 for r in sub if r["independent_evidence"] == "true" and r["edit_scope"] != "single_edit")
        n_other = sum(1 for r in sub if r["independent_evidence"] != "true")
        lines.append(f"| `{st_name}` | {n_single} | {n_multi} | {n_other} | {len(sub)} |")
    lines.append("")

    # Shortlists (honest, plain-language, never inferring single-gene effects from combos)
    lines.append("## Replicated, high-harm, and meaningful runtime-cost highlights")
    lines.append("")

    def _add_shortlist(title: str, subset: list[dict[str, Any]], empty_note: str) -> None:
        if not subset:
            lines.append(f"- **{title}:** {empty_note}")
            return
        lines.append(f"- **{title} ({len(subset)}):**")
        for r in subset:
            scope_lbl = "single-edit" if r["edit_scope"] == "single_edit" else r["edit_scope"]
            seeds_str, surv_grad, d_alive, repro, starv = _fmt_md_row_summary(r)
            lines.append(
                f"  - `{r['variant_id']}` (`{r['domain']}`, {scope_lbl}, seeds `{seeds_str}`): "
                f"{surv_grad}; Δalive `{d_alive}`; {repro}; starved-after-meal `{starv}`."
            )

    rep_harm = [r for r in rows if r["evidence_status"] == "replicated_harm"]
    rep_ben = [r for r in rows if r["evidence_status"] == "replicated_benefit_candidate"]
    exp_high_harm = [r for r in rows if r["evidence_status"] == "exploratory_high_harm_candidate"]
    _add_shortlist(
        "Replicated harm (Stage 2A + disjoint Stage 2B)",
        rep_harm,
        "None yet (requires `n >= 4` disjoint Stage 2B confirmation worlds).",
    )
    _add_shortlist(
        "Replicated benefit candidates (Stage 2A + disjoint Stage 2B)",
        rep_ben,
        "None yet (requires `n >= 4` disjoint Stage 2B confirmation worlds).",
    )
    _add_shortlist(
        "Exploratory high-harm candidates (Stage 2A n>=6, not yet replicated in 2B)",
        exp_high_harm,
        "None yet at current Stage 2A coverage.",
    )

    # Meaningful runtime / metabolic cost shifts
    cost_notes: list[str] = []
    for r in rows:
        if r["independent_evidence"] != "true":
            continue
        if int(r["s3_n"]) > 0 and r["s3_gpu_ms"]:
            cost_notes.append(
                f"`{r['variant_id']}` (Stage 3 W=1: `{r['s3_gpu_ms']} ms`, throttle red/ess `{r['s3_throttle_red_ess'] or 'n/a'}`, "
                f"norm-ctrl Δalive `{r['s3_vs_ctrl_d_alive'] or 'n/a'}`)"
            )
        elif int(r["s2a_n"]) >= 6 and r["s2a_d_atp_debit_pct"]:
            try:
                pct = float(r["s2a_d_atp_debit_pct"])
            except ValueError:
                pct = 0.0
            if abs(pct) >= 10.0:
                cost_notes.append(f"`{r['variant_id']}` (2A ATP debit `{r['s2a_d_atp_debit_pct']}%`, n={r['s2a_n']})")
    if cost_notes:
        lines.append("- **Meaningful runtime / metabolic cost shifts:** " + "; ".join(cost_notes[:12]) + ".")
    else:
        lines.append(
            "- **Meaningful runtime / metabolic cost shifts:** None reportable yet "
            "(Stage 3 W=1 live GPU timing absent and no `n >= 6` variant has >=10% ATP debit shift)."
        )
    lines.append("")

    # Complete catalog tables (3 disjoint, exhaustive groups)
    grp_non_ind = [r for r in rows if r["independent_evidence"] != "true"]
    grp_single = [r for r in rows if r["independent_evidence"] == "true" and r["edit_scope"] == "single_edit"]
    grp_multi = [r for r in rows if r["independent_evidence"] == "true" and r["edit_scope"] != "single_edit"]

    lines.append(f"## Complete index: Control, diagnostics, and clamp-equivalence ({len(grp_non_ind)})")
    lines.append("")
    lines.append("| Variant | Audit status | Requested edits | Realized / equivalence | Seeds 2A/2B/2C/3 (uniq) | Key outcome | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in grp_non_ind:
        seeds_str, surv_grad, d_alive, _, starv = _fmt_md_row_summary(r)
        outcome = f"{surv_grad}; {starv}" if int(r["unique_seeds_all_stages"]) > 0 else "-"
        if r["audit_status"] == "clamped_expressed" and d_alive != "-":
            outcome = f"{surv_grad}; Δalive {d_alive}"
        real_txt = f"[{r['phenotype_equivalence']}] {_truncate(r['realized_changes'], 75)}"
        lines.append(
            f"| `{r['variant_id']}` | `{r['audit_status']}` | `{_md_escape(r['requested_edits'])}` | "
            f"{_md_escape(real_txt)} | {seeds_str} | {_md_escape(outcome)} | `{r['evidence_status']}` |"
        )
    lines.append("")

    def _render_variant_index_table(heading: str, note: str, subset: list[dict[str, Any]]) -> None:
        lines.append(f"## {heading} ({len(subset)})")
        lines.append("")
        if note:
            lines.append(note)
            lines.append("")
        lines.append(
            "| Variant | Domain | Requested edit(s) | Realized change(s) | Seeds 2A/2B/2C/3 (uniq) | Survival & grad | Δ Alive | Δ Gen2 / Gen3 | Starved after meal / S3 ms | Status |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in subset:
            seeds_str, surv_grad, d_alive, repro, starv = _fmt_md_row_summary(r)
            req_short = _truncate(r["requested_edits"], 60)
            real_short = _truncate(r["realized_changes"], 70)
            lines.append(
                f"| `{r['variant_id']}` | `{r['domain']}` | `{_md_escape(req_short)}` | "
                f"{_md_escape(real_short)} | {seeds_str} | {_md_escape(surv_grad)} | "
                f"{_md_escape(d_alive)} | {_md_escape(repro)} | {_md_escape(starv)} | `{r['evidence_status']}` |"
            )
        lines.append("")

    _render_variant_index_table(
        "Complete index: Single-edit settings",
        "Each row changes exactly one requested edit key from unaltered R83 (full realized diffs in CSV).",
        grp_single,
    )
    _render_variant_index_table(
        "Complete index: Coupled and multi-edit combinations",
        "Each row changes 2 or more edit keys together (including 5 coupled 2-key entries grouped under "
        "`single_locus` in the catalog, targeted interactions, compensating pairs, and random combinations). "
        "**Do not infer individual gene effects from these rows.**",
        grp_multi,
    )

    return "\n".join(lines)


def generate_setting_evidence(
    lab_dir: Path,
    *,
    out_csv: Path,
    out_md: Path,
    audit_path: Path | None = None,
) -> dict[str, Any]:
    bundle = build_setting_evidence(lab_dir, audit_path=audit_path)
    write_evidence_csv(bundle["rows"], out_csv)
    md = render_evidence_markdown(bundle, csv_filename=out_csv.name)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    return bundle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-dir", type=Path, default=colab_ops.DEFAULT_LAB_DIR, help="Experiment lab directory (read-only)")
    p.add_argument("--audit", type=Path, default=None, help="Optional path to variant_audit.json (defaults to <lab-dir>/variant_audit.json)")
    p.add_argument("--out-csv", type=Path, required=True, help="Output path for compact CSV table")
    p.add_argument("--out-md", type=Path, required=True, help="Output path for concise Markdown index")
    args = p.parse_args()

    bundle = generate_setting_evidence(
        args.lab_dir,
        out_csv=args.out_csv,
        out_md=args.out_md,
        audit_path=args.audit,
    )
    print(
        f"Wrote {bundle['catalog_total']} catalog rows -> {args.out_csv} and {args.out_md} "
        f"(phase={bundle['pipeline_phase']})"
    )


if __name__ == "__main__":
    main()
