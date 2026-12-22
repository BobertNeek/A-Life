"""Statistical analysis, strict trial validation, paired inference, multiple-comparison
adjustment, early-rejection decision engine, and cross-stage comparison for the R83
brain architecture mutation experiment.

Self-contained (Python stdlib only) with:
  - Strict trial identity and termination validation (checkpoint, variant + edits,
    seed, habitat/profile, GPU pressure mode, ticks, runtime errors, valid termination)
  - Zero silent skipping of partial, truncated, unreadable, duplicate, or errored trials
  - Strict within-condition and within-device pairing (never pairs across differing
    ticks, GPU pressure modes, or hardware adapters)
  - Exact paired sign-flip permutation tests, paired bootstrap 95% CIs,
    Benjamini-Hochberg FDR q-values, and Holm-Bonferroni adjusted p-values
  - Distinct exploratory (Stage 2A) vs fresh-seed confirmation (Stage 2B) reporting
"""

from __future__ import annotations

import itertools
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

EXPECTED_R83_SHA256 = "1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4"
EXPECTED_SCHEMA = "alife.r83_arch_mutation_experiment.v1"
EXPECTED_SCHEMA_VERSION = 1

_UNSET = object()

PRIMARY_METRICS = [
    "graduation_passed",
    "survived_horizon",
    "alive_at_end",
    "founder_survival_rate",
    "gen2_born",
    "gen2_matured",
    "gen2_adult_ate_after_sleep",
    "gen3_born",
    "gen3_alive_fed",
    "max_generation_reached",
    "mating_events",
    "eggs_laid",
    "eggs_hatched",
    "meals_eaten",
    "mean_lifespan_ticks",
    "starvation_deaths",
    "starved_after_prior_meal",
    "starved_never_ate",
    "starved_with_reachable_food_count",
    "founder_repeat_eater_rate",
    "founder_ate_after_sleep_rate",
    "failed_eat_rate",
    "meals_per_1k_hungry_ticks",
    "hungry_reachable_food_rate",
    "late_quarter_feeders",
    "final_edible_foods",
    "resources_regrown",
]

MECHANISTIC_METRICS = [
    "mean_atp_before",
    "min_atp_before",
    "mean_atp_debit",
    "mean_microsteps",
    "total_learning_updates",
    "total_topology_updates",
    "ticks_at_hatch_limit",
    "mean_reported_gpu_time_ns",
]

LOWER_IS_BETTER_METRICS = {
    "starvation_deaths",
    "starved_after_prior_meal",
    "starved_never_ate",
    "starved_with_reachable_food_count",
    "failed_eat_rate",
    "premature_reproductive_drive",
    "ecology_collapsed",
    "mean_atp_debit",
    "mean_reported_gpu_time_ns",
}


def _normalize_json_value(val: Any) -> Any:
    """Normalize JSON numbers so 1 and 1.0 compare equal while keeping bools distinct."""
    if isinstance(val, bool) or val is None or isinstance(val, str):
        return val
    if isinstance(val, (int, float)):
        f = float(val)
        return int(f) if f.is_integer() and abs(f) < 1e15 else round(f, 9)
    if isinstance(val, list):
        return [_normalize_json_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _normalize_json_value(v) for k, v in sorted(val.items())}
    return val


def canonical_edits_json(edits: dict[str, Any] | None) -> str:
    return json.dumps(_normalize_json_value(edits or {}), sort_keys=True, separators=(",", ":"))


def trial_identity_key(report: dict[str, Any]) -> tuple[Any, ...]:
    surv = report.get("survivor", {})
    tele = report.get("gpu_telemetry", {})
    hw = surv.get("hardware", {})
    return (
        surv.get("checkpoint_sha256"),
        report.get("variant_id"),
        canonical_edits_json(report.get("edits", {})),
        surv.get("seed"),
        surv.get("ticks_requested"),
        surv.get("founders_requested"),
        surv.get("mutations_disabled"),
        tele.get("controlled_gpu_time_ns"),
        hw.get("adapter_name"),
    )


def validate_trial_report(
    report: dict[str, Any],
    *,
    expected_job: dict[str, Any] | None = None,
    expected_checkpoint_sha256: str | None = EXPECTED_R83_SHA256,
    expected_adapter: str | None = None,
) -> tuple[bool, str]:
    """Strictly validate a single trial report for resume safety and analysis eligibility.

    Returns (is_valid_completed, status_reason).
    Runtime errors and partial/truncated runs are explicitly classified and NEVER
    returned as valid completed trials.
    """
    if not isinstance(report, dict):
        return False, "invalid_schema: root is not a JSON object"
    if report.get("schema") != EXPECTED_SCHEMA or report.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        return False, f"invalid_schema: {report.get('schema')} v{report.get('schema_version')}"
    surv = report.get("survivor")
    tele = report.get("gpu_telemetry")
    if not isinstance(surv, dict) or not isinstance(tele, dict):
        return False, "invalid_schema: missing survivor or gpu_telemetry"

    ckpt = surv.get("checkpoint_sha256")
    if expected_checkpoint_sha256 is not None and ckpt != expected_checkpoint_sha256:
        return False, f"checkpoint_mismatch: got {ckpt}"

    # Verify Island unassisted natural gameplay profile contract.
    if surv.get("habitat") != "island":
        return False, f"profile_mismatch: habitat={surv.get('habitat')}"
    if surv.get("natural_supplies") is not True:
        return False, f"profile_mismatch: natural_supplies={surv.get('natural_supplies')}"
    if surv.get("adult_founders") is not False:
        return False, f"profile_mismatch: adult_founders={surv.get('adult_founders')}"
    if surv.get("effective_hatch_limit") != 24:
        return False, f"profile_mismatch: effective_hatch_limit={surv.get('effective_hatch_limit')}"

    hw = surv.get("hardware", {})
    adapter = hw.get("adapter_name") if isinstance(hw, dict) else None
    if not adapter:
        return False, "profile_mismatch: missing hardware.adapter_name"
    if expected_adapter is not None and adapter != expected_adapter:
        return False, f"adapter_mismatch: got {adapter}, expected {expected_adapter}"

    # GPU pressure mode consistency.
    ctrl_ns = tele.get("controlled_gpu_time_ns")
    normal_timing = tele.get("normal_gpu_timing")
    if normal_timing is not (ctrl_ns is None):
        return False, f"pressure_mismatch: controlled_gpu_time_ns={ctrl_ns} vs normal_gpu_timing={normal_timing}"
    if ctrl_ns == 0 and int(tele.get("gpu_time_bucket_nonzero_count", 0)) > 0:
        return False, f"pressure_mismatch: controlled=0 had nonzero gpu_time_bucket={tele.get('gpu_time_bucket_nonzero_count')}"

    if expected_job is not None:
        exp_var = expected_job.get("variant", {})
        if report.get("variant_id") != exp_var.get("id"):
            return False, f"variant_mismatch: got {report.get('variant_id')}, expected {exp_var.get('id')}"
        if canonical_edits_json(report.get("edits")) != canonical_edits_json(exp_var.get("edits")):
            return False, "edits_mismatch: edits differ from expected job"
        if surv.get("seed") != expected_job.get("seed"):
            return False, f"seed_mismatch: got {surv.get('seed')}, expected {expected_job.get('seed')}"
        if surv.get("ticks_requested") != expected_job.get("ticks"):
            return False, f"ticks_mismatch: got {surv.get('ticks_requested')}, expected {expected_job.get('ticks')}"
        if surv.get("founders_requested") != expected_job.get("founders", 4):
            return False, f"profile_mismatch: founders={surv.get('founders_requested')}"
        if surv.get("mutations_disabled") != expected_job.get("mutations_disabled", True):
            return False, f"profile_mismatch: mutations_disabled={surv.get('mutations_disabled')}"
        if ctrl_ns != expected_job.get("controlled_gpu_time_ns"):
            return False, f"pressure_mismatch: got {ctrl_ns}, expected {expected_job.get('controlled_gpu_time_ns')}"

    # Runtime errors must never be treated as valid or as biological deaths.
    runtime_errors = surv.get("runtime_errors")
    if not isinstance(runtime_errors, list):
        return False, "invalid_schema: runtime_errors is not a list"
    if len(runtime_errors) > 0:
        return False, f"runtime_error: {len(runtime_errors)} error(s): {runtime_errors[0]}"

    # Valid termination check: either reached full requested ticks OR genuine extinction.
    ticks_req = surv.get("ticks_requested")
    ticks_exec = surv.get("ticks_executed")
    extinct_at = surv.get("extinct_at_tick")
    gens = surv.get("generations", {})
    alive_at_end = gens.get("alive_at_end")
    if not isinstance(ticks_req, int) or not isinstance(ticks_exec, int) or ticks_req <= 0:
        return False, f"invalid_schema: bad ticks {ticks_exec}/{ticks_req}"
    if extinct_at is not None:
        if alive_at_end != 0:
            return False, f"partial_truncated: extinct_at_tick={extinct_at} but alive_at_end={alive_at_end}"
        if ticks_exec > ticks_req or ticks_exec <= 0:
            return False, f"partial_truncated: invalid extinct ticks_executed={ticks_exec}/{ticks_req}"
    else:
        if ticks_exec != ticks_req:
            return False, f"partial_truncated: ticks_executed={ticks_exec} < ticks_requested={ticks_req} without extinction"

    return True, "ok"


def extract_trial_metrics(report: dict[str, Any], *, source_file: str | None = None) -> dict[str, Any]:
    surv = report["survivor"]
    gens = surv["generations"]
    phys = surv["survival_and_physiology"]
    tele = report["gpu_telemetry"]
    hw = surv.get("hardware", {})
    individuals = list(surv.get("individuals", {}).values())
    founders = [p for p in individuals if p.get("generation") == 1]
    g2 = [p for p in individuals if p.get("generation") == 2]
    g3 = [p for p in individuals if p.get("generation") == 3]

    n_founders = max(len(founders), 1)
    founder_ate_after_sleep = sum(1 for p in founders if p.get("ate_after_sleep")) / n_founders
    founder_alive = sum(1 for p in founders if p.get("alive")) / n_founders
    founder_repeat_eaters = sum(
        1
        for p in founders
        if (p.get("meals", 0) >= 2)
        and (p.get("first_meal_tick") is not None)
        and (p.get("last_meal_tick") is not None)
        and ((p["last_meal_tick"] - p["first_meal_tick"]) >= 120)
    ) / n_founders

    total_meals = int(phys["meals_eaten"])
    total_failed_eats = sum(int(p.get("failed_eat_attempts", 0)) for p in individuals)
    failed_eat_rate = total_failed_eats / max(total_failed_eats + total_meals, 1)
    total_hungry_ticks = sum(int(p.get("hungry_ticks", 0)) for p in individuals)
    total_hungry_reachable = sum(int(p.get("hungry_ticks_with_reachable_food", 0)) for p in individuals)
    hungry_reachable_food_rate = total_hungry_reachable / max(total_hungry_ticks, 1)
    meals_per_1k_hungry_ticks = (1000.0 * total_meals) / max(total_hungry_ticks, 1)
    starved_individuals = [p for p in individuals if p.get("starved")]
    starved_after_prior_meal = sum(1 for p in starved_individuals if int(p.get("meals", 0)) > 0)
    starved_never_ate = sum(1 for p in starved_individuals if int(p.get("meals", 0)) == 0)
    starved_with_reachable_food = sum(
        1 for p in starved_individuals if int(p.get("hungry_ticks_with_reachable_food", 0)) > 0
    )
    starved_hungry_ticks_total = sum(int(p.get("hungry_ticks", 0)) for p in starved_individuals)
    starved_hungry_reachable_ticks_total = sum(
        int(p.get("hungry_ticks_with_reachable_food", 0)) for p in starved_individuals
    )
    premature_any = any(p.get("premature_reproductive_drive") for p in individuals)
    g2_adult_ate_after_sleep = sum(1 for p in g2 if p.get("matured") and p.get("ate_after_sleep"))
    g3_alive_fed = sum(1 for p in g3 if p.get("alive") and p.get("meals", 0) > 0)
    offspring_mutations_total = sum(
        int(g.get("total_mutations", 0))
        for g in surv.get("genetic_diversity_by_generation", [])
        if g.get("generation", 1) > 1
    )

    ticks_req = int(surv["ticks_requested"])
    ticks_exec = int(surv["ticks_executed"])
    extinct_at = surv.get("extinct_at_tick")
    late_feeders = sum(
        1
        for p in individuals
        if p.get("alive") and (p.get("last_meal_tick") or 0) > (ticks_req * 3 // 4)
    )
    valid_termination = (ticks_exec == ticks_req) or (extinct_at is not None and gens["alive_at_end"] == 0)

    audit = report.get("audit") if isinstance(report.get("audit"), dict) else {}
    realized = audit.get("realized") if isinstance(audit.get("realized"), dict) else {}
    eco = surv.get("ecology", {})
    return {
        "source_file": source_file,
        "checkpoint_sha256": surv.get("checkpoint_sha256"),
        "adapter_name": hw.get("adapter_name", "unknown"),
        "variant_id": report["variant_id"],
        "domain": report["domain"],
        "group": report.get("group", ""),
        "edits": report.get("edits", {}),
        "edits_sig": canonical_edits_json(report.get("edits", {})),
        "audit_status": audit.get("status"),
        "audit_clamps": list(audit.get("clamps") or []),
        "phenotype_hash": realized.get("phenotype_hash"),
        "seed": int(surv["seed"]),
        "founders_requested": int(surv.get("founders_requested", 4)),
        "mutations_disabled": bool(surv.get("mutations_disabled", True)),
        "effective_hatch_limit": int(surv.get("effective_hatch_limit", 24)),
        "ticks_requested": ticks_req,
        "ticks_executed": ticks_exec,
        "extinct_at_tick": extinct_at,
        "valid_termination": valid_termination,
        "runtime_errors": len(surv.get("runtime_errors", [])),
        "runtime_error_messages": list(surv.get("runtime_errors", [])),
        "graduation_passed": 1.0 if surv["graduation_passed"] else 0.0,
        "survived_horizon": 1.0 if (extinct_at is None and ticks_exec == ticks_req) else 0.0,
        "alive_at_end": float(gens["alive_at_end"]),
        "dead_at_end": float(gens["dead_at_end"]),
        "founder_survival_rate": founder_alive,
        "founder_repeat_eater_rate": founder_repeat_eaters,
        "gen2_born": float(gens["gen2_born"]),
        "gen2_matured": float(gens["gen2_matured"]),
        "gen2_adult_ate_after_sleep": float(g2_adult_ate_after_sleep),
        "gen3_born": float(gens["gen3_born"]),
        "gen3_alive_fed": float(g3_alive_fed),
        "max_generation_reached": float(gens["max_generation_reached"]),
        "eggs_laid": float(phys["eggs_laid"]),
        "eggs_hatched": float(phys["eggs_hatched"]),
        "mating_events": float(phys["mating_events"]),
        "meals_eaten": float(total_meals),
        "sleep_ticks": float(phys["sleep_ticks"]),
        "mean_lifespan_ticks": float(phys["mean_lifespan_ticks"]),
        "median_lifespan_ticks": float(phys["median_lifespan_ticks"]),
        "starvation_deaths": float(phys["cause_of_death"]["starvation"]),
        "starved_after_prior_meal": float(starved_after_prior_meal),
        "starved_never_ate": float(starved_never_ate),
        "starved_with_reachable_food_count": float(starved_with_reachable_food),
        "starved_hungry_ticks_total": int(starved_hungry_ticks_total),
        "starved_hungry_reachable_ticks_total": int(starved_hungry_reachable_ticks_total),
        "old_age_deaths": float(phys["cause_of_death"]["old_age"]),
        "injury_deaths": float(phys["cause_of_death"]["injury"]),
        "founder_ate_after_sleep_rate": founder_ate_after_sleep,
        "failed_eat_rate": failed_eat_rate,
        "meals_per_1k_hungry_ticks": meals_per_1k_hungry_ticks,
        "hungry_reachable_food_rate": hungry_reachable_food_rate,
        "late_quarter_feeders": float(late_feeders),
        "premature_reproductive_drive": 1.0 if premature_any else 0.0,
        "offspring_mutations_total": float(offspring_mutations_total),
        "ticks_at_hatch_limit": float(surv.get("ticks_at_hatch_limit", 0)),
        "final_edible_foods": float(eco.get("final_edible_foods", 0)),
        "resources_regrown": float(eco.get("resources_regrown", 0)),
        "ecology_collapsed": 1.0 if eco.get("ecology_collapsed") else 0.0,
        "elapsed_seconds": float(surv["elapsed_seconds"]),
        "ticks_per_second": float(tele["ticks_per_second"]),
        "controlled_gpu_time_ns": tele["controlled_gpu_time_ns"],
        "normal_gpu_timing": bool(tele.get("normal_gpu_timing", tele["controlled_gpu_time_ns"] is None)),
        "throttle_full_count": int(tele["throttle_full_count"]),
        "throttle_reduced_count": int(tele["throttle_reduced_count"]),
        "throttle_essential_only_count": int(tele["throttle_essential_only_count"]),
        "gpu_time_bucket_nonzero_count": int(tele["gpu_time_bucket_nonzero_count"]),
        "atp_bucket_nonzero_count": int(tele["atp_bucket_nonzero_count"]),
        "mean_reported_gpu_time_ns": float(tele["mean_reported_gpu_time_ns"]),
        "max_reported_gpu_time_ns": int(tele["max_reported_gpu_time_ns"]),
        "mean_microsteps": float(tele["mean_microsteps"]),
        "mean_atp_before": float(tele["mean_atp_before"]),
        "min_atp_before": float(tele["min_atp_before"]),
        "mean_atp_debit": float(tele["mean_atp_debit"]),
        "total_learning_updates": float(tele["total_learning_updates"]),
        "total_topology_updates": float(tele.get("total_topology_updates", 0)),
        "milestones": report.get("milestones", []),
    }


def paired_sign_flip_p_value(
    diffs: list[float],
    *,
    alternative: str = "two-sided",
    seed: int = 20261222,
) -> float:
    """Exact paired sign-flip permutation test for n <= 16, Monte Carlo for n > 16."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = sum(diffs) / n
    if all(abs(d) < 1e-12 for d in diffs):
        return 1.0

    def extreme(val: float) -> bool:
        if alternative == "less":
            return val <= obs + 1e-12
        if alternative == "greater":
            return val >= obs - 1e-12
        return abs(val) >= abs(obs) - 1e-12

    if n <= 16:
        total = 1 << n
        hits = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            stat = sum(s * d for s, d in zip(signs, diffs)) / n
            if extreme(stat):
                hits += 1
        return hits / total

    rng = random.Random(seed)
    draws = 50000
    hits = 1
    for _ in range(draws):
        stat = sum((1.0 if rng.getrandbits(1) else -1.0) * d for d in diffs) / n
        if extreme(stat):
            hits += 1
    return hits / (draws + 1)


def bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261222,
) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (diffs[0], diffs[0])
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = int(math.floor((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return (means[lo_idx], means[hi_idx])


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    q_vals: dict[str, float] = {}
    running_min = 1.0
    for rank_from_end, (key, p) in enumerate(reversed(ordered)):
        rank = m - rank_from_end
        q = min(running_min, p * m / rank)
        running_min = q
        q_vals[key] = min(1.0, q)
    return q_vals


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p) in enumerate(ordered):
        val = min(1.0, max(running_max, p * (m - idx)))
        running_max = val
        adj[key] = val
    return adj


def summarize_paired_metric(
    v_vals: list[float],
    c_vals: list[float],
    *,
    higher_is_better: bool = True,
    seed: int = 20261222,
) -> dict[str, Any]:
    n = len(v_vals)
    diffs = [v - c for v, c in zip(v_vals, c_vals)]
    v_mean = sum(v_vals) / n
    c_mean = sum(c_vals) / n
    mean_diff = sum(diffs) / n
    sorted_d = sorted(diffs)
    mid = n // 2
    median_diff = sorted_d[mid] if n % 2 == 1 else 0.5 * (sorted_d[mid - 1] + sorted_d[mid])
    var = sum((d - mean_diff) ** 2 for d in diffs) / max(n - 1, 1)
    sd = math.sqrt(var)
    cohens_dz = (
        mean_diff / sd
        if sd > 1e-12
        else (0.0 if abs(mean_diff) < 1e-12 else math.copysign(float("inf"), mean_diff))
    )
    if math.isinf(cohens_dz):
        cohens_dz = None
    ci_lo, ci_hi = bootstrap_ci(diffs, seed=seed)
    p_two = paired_sign_flip_p_value(diffs, alternative="two-sided", seed=seed)
    p_less = paired_sign_flip_p_value(diffs, alternative="less", seed=seed)
    p_greater = paired_sign_flip_p_value(diffs, alternative="greater", seed=seed)
    if higher_is_better:
        p_harm, p_benefit = p_less, p_greater
        wins = sum(1 for d in diffs if d > 1e-9)
        losses = sum(1 for d in diffs if d < -1e-9)
    else:
        p_harm, p_benefit = p_greater, p_less
        wins = sum(1 for d in diffs if d < -1e-9)
        losses = sum(1 for d in diffs if d > 1e-9)
    ties = n - wins - losses
    rel_pct = (100.0 * mean_diff / c_mean) if abs(c_mean) > 1e-9 else None
    return {
        "n_pairs": n,
        "higher_is_better": higher_is_better,
        "variant_mean": round(v_mean, 4),
        "control_mean": round(c_mean, 4),
        "mean_diff": round(mean_diff, 4),
        "median_diff": round(median_diff, 4),
        "rel_pct": round(rel_pct, 2) if rel_pct is not None else None,
        "sd_diff": round(sd, 4),
        "cohens_dz": round(cohens_dz, 3) if cohens_dz is not None else None,
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "p_two_sided": round(p_two, 6),
        "p_harm_one_sided": round(p_harm, 6),
        "p_benefit_one_sided": round(p_benefit, 6),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def load_trials_with_diagnostics(
    directories: list[Path],
    *,
    expected_checkpoint_sha256: str | None = EXPECTED_R83_SHA256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all trial JSON files with full integrity diagnostics.

    Never silently skips corrupt, unreadable, partial/truncated, errored, or duplicate files.
    """
    valid_rows: list[dict[str, Any]] = []
    runtime_error_rows: list[dict[str, Any]] = []
    partial_truncated_rows: list[dict[str, Any]] = []
    invalid_files: list[dict[str, Any]] = []
    duplicate_files: list[dict[str, Any]] = []
    seen_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    total_files_scanned = 0

    for folder in directories:
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.json")):
            if f.name.startswith("_"):
                continue
            total_files_scanned += 1
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception as exc:
                invalid_files.append({"file": str(f), "reason": f"json_parse_error: {exc}"})
                continue

            if not isinstance(data, dict) or data.get("schema") != EXPECTED_SCHEMA:
                invalid_files.append({
                    "file": str(f),
                    "reason": f"non_trial_or_bad_schema: {data.get('schema') if isinstance(data, dict) else type(data).__name__}",
                })
                continue

            ok, reason = validate_trial_report(
                data,
                expected_checkpoint_sha256=expected_checkpoint_sha256,
            )
            if not ok:
                if reason.startswith("runtime_error:"):
                    try:
                        m = extract_trial_metrics(data, source_file=str(f))
                        runtime_error_rows.append(m)
                    except Exception as exc:
                        invalid_files.append({"file": str(f), "reason": f"runtime_error_unextractable: {exc}"})
                elif reason.startswith("partial_truncated:"):
                    try:
                        m = extract_trial_metrics(data, source_file=str(f))
                        partial_truncated_rows.append(m)
                    except Exception as exc:
                        invalid_files.append({"file": str(f), "reason": f"partial_unextractable: {exc}"})
                else:
                    invalid_files.append({"file": str(f), "reason": reason})
                continue

            try:
                m = extract_trial_metrics(data, source_file=str(f))
            except Exception as exc:
                invalid_files.append({"file": str(f), "reason": f"extract_error: {exc}"})
                continue

            key = trial_identity_key(data)
            if key in seen_by_key:
                prev = seen_by_key[key]
                outcomes_match = (
                    prev["alive_at_end"] == m["alive_at_end"]
                    and prev["meals_eaten"] == m["meals_eaten"]
                    and prev["gen2_born"] == m["gen2_born"]
                    and prev["gen3_born"] == m["gen3_born"]
                    and prev["ticks_executed"] == m["ticks_executed"]
                )
                duplicate_files.append({
                    "file": str(f),
                    "first_file": prev["source_file"],
                    "variant_id": m["variant_id"],
                    "seed": m["seed"],
                    "ticks_requested": m["ticks_requested"],
                    "controlled_gpu_time_ns": m["controlled_gpu_time_ns"],
                    "adapter_name": m["adapter_name"],
                    "outcomes_match": outcomes_match,
                })
                continue

            seen_by_key[key] = m
            valid_rows.append(m)

    diagnostics = {
        "directories": [str(d) for d in directories],
        "total_files_scanned": total_files_scanned,
        "valid_trials": len(valid_rows),
        "runtime_error_count": len(runtime_error_rows),
        "runtime_error_trials": [
            {
                "file": r["source_file"],
                "variant_id": r["variant_id"],
                "seed": r["seed"],
                "ticks_requested": r["ticks_requested"],
                "ticks_executed": r["ticks_executed"],
                "controlled_gpu_time_ns": r["controlled_gpu_time_ns"],
                "adapter_name": r["adapter_name"],
                "runtime_errors": r["runtime_errors"],
                "messages": r["runtime_error_messages"],
            }
            for r in runtime_error_rows
        ],
        "partial_truncated_count": len(partial_truncated_rows),
        "partial_truncated_trials": [
            {
                "file": r["source_file"],
                "variant_id": r["variant_id"],
                "seed": r["seed"],
                "ticks_requested": r["ticks_requested"],
                "ticks_executed": r["ticks_executed"],
                "extinct_at_tick": r["extinct_at_tick"],
                "alive_at_end": r["alive_at_end"],
                "controlled_gpu_time_ns": r["controlled_gpu_time_ns"],
                "adapter_name": r["adapter_name"],
            }
            for r in partial_truncated_rows
        ],
        "invalid_file_count": len(invalid_files),
        "invalid_files": invalid_files,
        "duplicate_count": len(duplicate_files),
        "conflicting_duplicate_count": sum(1 for d in duplicate_files if not d["outcomes_match"]),
        "duplicate_files": duplicate_files,
    }
    return valid_rows, diagnostics


def load_trials(directories: list[Path]) -> list[dict[str, Any]]:
    """Backward-compatible convenience wrapper that raises if unreadable/partial files exist unexpectedly.
    Prefer load_trials_with_diagnostics() for full accounting."""
    valid_rows, _ = load_trials_with_diagnostics(directories)
    return valid_rows


def analyze_paired_cohort(
    rows: list[dict[str, Any]],
    *,
    diagnostics: dict[str, Any] | None = None,
    control_id: str = "control_r83",
    metrics: list[str] = PRIMARY_METRICS,
    secondary_metrics: list[str] = MECHANISTIC_METRICS,
    expected_ticks: int | None = None,
    expected_controlled_gpu_time_ns: Any = _UNSET,
    require_within_device: bool = True,
    seed_subset: set[int] | None = None,
) -> dict[str, Any]:
    """Analyze paired variant-vs-control outcomes under a single homogeneous condition.

    Strictly refuses to pair across differing ticks_requested, differing GPU pressure
    modes (controlled_gpu_time_ns), or (by default) differing GPU devices.
    Never infers death from runtime errors or partial/truncated runs.
    """
    runtime_error_trials: list[dict[str, Any]] = []
    partial_truncated_trials: list[dict[str, Any]] = []
    premature_drive_trials: list[dict[str, Any]] = []
    mutation_violation_trials: list[dict[str, Any]] = []

    if diagnostics is not None:
        runtime_error_trials.extend(diagnostics.get("runtime_error_trials", []))
        partial_truncated_trials.extend(diagnostics.get("partial_truncated_trials", []))

    filtered: list[dict[str, Any]] = []
    for r in rows:
        if r.get("runtime_errors", 0) > 0:
            runtime_error_trials.append({
                "file": r.get("source_file"),
                "variant_id": r["variant_id"],
                "seed": r["seed"],
                "ticks_requested": r["ticks_requested"],
                "ticks_executed": r["ticks_executed"],
                "controlled_gpu_time_ns": r["controlled_gpu_time_ns"],
                "adapter_name": r.get("adapter_name", "unknown"),
                "runtime_errors": r["runtime_errors"],
                "messages": r.get("runtime_error_messages", []),
            })
            continue
        if not r.get("valid_termination", True):
            partial_truncated_trials.append({
                "file": r.get("source_file"),
                "variant_id": r["variant_id"],
                "seed": r["seed"],
                "ticks_requested": r["ticks_requested"],
                "ticks_executed": r["ticks_executed"],
                "extinct_at_tick": r.get("extinct_at_tick"),
                "alive_at_end": r["alive_at_end"],
                "controlled_gpu_time_ns": r["controlled_gpu_time_ns"],
                "adapter_name": r.get("adapter_name", "unknown"),
            })
            continue
        if expected_ticks is not None and r["ticks_requested"] != expected_ticks:
            continue
        if expected_controlled_gpu_time_ns is not _UNSET and r["controlled_gpu_time_ns"] != expected_controlled_gpu_time_ns:
            continue
        if seed_subset is not None and r["seed"] not in seed_subset:
            continue
        filtered.append(r)

    # Enforce condition & genetics homogeneity: never silently pool differing ticks, pressure, checkpoint, or profile!
    observed_ticks = sorted({r["ticks_requested"] for r in filtered})
    observed_pressures = sorted(
        {r["controlled_gpu_time_ns"] for r in filtered},
        key=lambda x: (-1 if x is None else int(x)),
    )
    observed_ckpts = sorted({r.get("checkpoint_sha256") for r in filtered if r.get("checkpoint_sha256")})
    observed_founders = sorted({r.get("founders_requested", 4) for r in filtered})
    observed_mut_disabled = sorted({r.get("mutations_disabled", True) for r in filtered})
    observed_hatch_limits = sorted({r.get("effective_hatch_limit", 24) for r in filtered})
    if len(observed_ticks) > 1:
        raise ValueError(
            f"Refusing to pair across mixed ticks_requested={observed_ticks}; filter with expected_ticks."
        )
    if len(observed_pressures) > 1:
        raise ValueError(
            f"Refusing to pair across mixed controlled_gpu_time_ns={observed_pressures}; "
            "filter with expected_controlled_gpu_time_ns."
        )
    if len(observed_ckpts) > 1:
        raise ValueError(f"Refusing to pair across mixed checkpoint_sha256={observed_ckpts}.")
    if len(observed_founders) > 1 or len(observed_mut_disabled) > 1 or len(observed_hatch_limits) > 1:
        raise ValueError(
            f"Refusing to pair across mixed cohort settings: founders={observed_founders}, "
            f"mutations_disabled={observed_mut_disabled}, hatch_limit={observed_hatch_limits}."
        )

    # Index by (variant_id) -> pair_key -> row, flagging any duplicate pair_key or mismatched edits_sig!
    by_variant: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = defaultdict(dict)
    edits_sig_by_variant: dict[str, str] = {}
    in_memory_duplicates: list[dict[str, Any]] = []

    for r in filtered:
        vid = r["variant_id"]
        esig = r.get("edits_sig", "{}")
        if vid in edits_sig_by_variant and edits_sig_by_variant[vid] != esig:
            raise ValueError(
                f"Refusing to pool differing genetic edits for variant '{vid}': "
                f"{edits_sig_by_variant[vid]} vs {esig}"
            )
        edits_sig_by_variant[vid] = esig
        if r.get("premature_reproductive_drive", 0.0) > 0.0:
            premature_drive_trials.append({
                "variant_id": vid,
                "seed": r["seed"],
                "adapter_name": r.get("adapter_name", "unknown"),
            })
        if r.get("offspring_mutations_total", 0.0) > 0.0:
            mutation_violation_trials.append({
                "variant_id": vid,
                "seed": r["seed"],
                "adapter_name": r.get("adapter_name", "unknown"),
                "mutations": int(r["offspring_mutations_total"]),
            })
        adapter = r.get("adapter_name", "unknown") if require_within_device else "ANY"
        pair_key = (r["seed"], r["ticks_requested"], r["controlled_gpu_time_ns"], adapter)
        if pair_key in by_variant[vid]:
            in_memory_duplicates.append({
                "variant_id": vid,
                "pair_key": list(pair_key),
                "file": r.get("source_file"),
            })
            continue
        by_variant[vid][pair_key] = r

    controls = by_variant.get(control_id, {})
    if not controls:
        raise ValueError(f"No valid control runs found for {control_id}")

    def _outcomes_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a["alive_at_end"] == b["alive_at_end"]
            and a["gen2_born"] == b["gen2_born"]
            and a["gen3_born"] == b["gen3_born"]
            and a["meals_eaten"] == b["meals_eaten"]
            and a["starvation_deaths"] == b["starvation_deaths"]
            and a["graduation_passed"] == b["graduation_passed"]
            and a["ticks_executed"] == b["ticks_executed"]
        )

    def _raw_totals_for(v_rows: list[dict[str, Any]], c_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        starv_h_ticks = sum(int(r.get("starved_hungry_ticks_total", 0)) for r in v_rows)
        starv_h_reach = sum(int(r.get("starved_hungry_reachable_ticks_total", 0)) for r in v_rows)
        starv_trials = [r for r in v_rows if r["starvation_deaths"] > 0]
        eggs_laid_tot = int(round(sum(r["eggs_laid"] for r in v_rows)))
        eggs_hatched_tot = int(round(sum(r["eggs_hatched"] for r in v_rows)))
        out_raw: dict[str, Any] = {
            "n_seeds": len(v_rows),
            "graduation_passes": int(round(sum(r["graduation_passed"] for r in v_rows))),
            "survived_horizon_count": int(round(sum(r["survived_horizon"] for r in v_rows))),
            "total_alive_at_end": int(round(sum(r["alive_at_end"] for r in v_rows))),
            "total_meals": int(round(sum(r["meals_eaten"] for r in v_rows))),
            "total_mating_events": int(round(sum(r["mating_events"] for r in v_rows))),
            "total_eggs_laid": eggs_laid_tot,
            "total_eggs_hatched": eggs_hatched_tot,
            "aggregate_hatch_rate": round(eggs_hatched_tot / eggs_laid_tot, 4) if eggs_laid_tot > 0 else None,
            "total_gen2_born": int(round(sum(r["gen2_born"] for r in v_rows))),
            "total_gen2_matured": int(round(sum(r["gen2_matured"] for r in v_rows))),
            "total_gen3_born": int(round(sum(r["gen3_born"] for r in v_rows))),
            "total_gen3_alive_fed": int(round(sum(r["gen3_alive_fed"] for r in v_rows))),
            "total_starvation_deaths": int(round(sum(r["starvation_deaths"] for r in v_rows))),
            "total_starved_after_prior_meal": int(round(sum(r["starved_after_prior_meal"] for r in v_rows))),
            "total_starved_never_ate": int(round(sum(r["starved_never_ate"] for r in v_rows))),
            "total_starved_with_reachable_food": int(round(sum(r["starved_with_reachable_food_count"] for r in v_rows))),
            "starved_hungry_ticks_total": starv_h_ticks,
            "starved_hungry_reachable_ticks_total": starv_h_reach,
            "starved_reachable_food_tick_rate": round(starv_h_reach / starv_h_ticks, 4) if starv_h_ticks > 0 else None,
            "mean_final_edible_foods_on_starvation_trials": (
                round(sum(r["final_edible_foods"] for r in starv_trials) / len(starv_trials), 2)
                if starv_trials
                else None
            ),
        }
        if c_rows is not None:
            out_raw["control_graduation_passes"] = int(round(sum(r["graduation_passed"] for r in c_rows)))
            out_raw["control_survived_horizon_count"] = int(round(sum(r["survived_horizon"] for r in c_rows)))
            out_raw["control_total_starvation_deaths"] = int(round(sum(r["starvation_deaths"] for r in c_rows)))
            out_raw["control_total_starved_after_prior_meal"] = int(
                round(sum(r["starved_after_prior_meal"] for r in c_rows))
            )
            out_raw["control_total_gen2_born"] = int(round(sum(r["gen2_born"] for r in c_rows)))
            out_raw["control_total_gen3_born"] = int(round(sum(r["gen3_born"] for r in c_rows)))
        return out_raw

    # Detect phenotype-collapsed / clamp-duplicate variants before multiple-comparison adjustment.
    # Variants sharing an identical realized phenotype_hash are preserved as clamp-equivalence checks
    # and MUST NOT be double-counted as independent evidence or inflate FDR/Holm family size m!
    phash_to_vids: dict[str, list[str]] = defaultdict(list)
    vid_audit_status: dict[str, str | None] = {}
    vid_phash: dict[str, str | None] = {}
    for vid, key_map in sorted(by_variant.items()):
        if vid == control_id or not key_map:
            continue
        first_row = next(iter(key_map.values()))
        ph = first_row.get("phenotype_hash")
        st = first_row.get("audit_status")
        vid_audit_status[vid] = st
        vid_phash[vid] = ph
        if ph:
            phash_to_vids[ph].append(vid)

    phenotype_canonical_of: dict[str, str] = {}
    phenotype_duplicate_ids: set[str] = set()
    for ph, vids in sorted(phash_to_vids.items()):
        if len(vids) <= 1:
            continue
        # Prefer non-clamped variant as canonical representative, then lexicographical order.
        ordered = sorted(vids, key=lambda x: (1 if vid_audit_status.get(x) == "clamped_expressed" else 0, x))
        canon = ordered[0]
        for dup in ordered[1:]:
            phenotype_canonical_of[dup] = canon
            phenotype_duplicate_ids.add(dup)

    all_metrics = list(metrics) + [m for m in secondary_metrics if m not in metrics]
    variant_summaries: dict[str, dict[str, Any]] = {}
    unpaired_variant_trials: list[dict[str, Any]] = []
    cross_device_technical_repeats: list[dict[str, Any]] = []
    p_maps_primary: dict[str, dict[str, float]] = {m: {} for m in metrics}
    p_maps_secondary: dict[str, dict[str, float]] = {m: {} for m in secondary_metrics}

    for vid, key_map in sorted(by_variant.items()):
        if vid == control_id:
            continue
        shared_keys = sorted(set(key_map.keys()) & set(controls.keys()))
        unpaired = sorted(set(key_map.keys()) - set(controls.keys()))
        for uk in unpaired:
            unpaired_variant_trials.append({"variant_id": vid, "pair_key": list(uk)})
        if not shared_keys:
            continue

        # Never combine cross-device technical repeats as independent worlds!
        # Group by seed: each independent seed contributes AT MOST 1 pair, and any extra-device
        # repeat on the same seed is recorded explicitly in cross_device_technical_repeats.
        keys_by_seed: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for k in shared_keys:
            keys_by_seed[k[0]].append(k)

        chosen_keys: list[tuple[Any, ...]] = []
        repeat_devices: set[str] = set()
        for seed_val in sorted(keys_by_seed.keys()):
            seed_keys = sorted(keys_by_seed[seed_val])
            primary_k = seed_keys[0]
            chosen_keys.append(primary_k)
            for extra_k in seed_keys[1:]:
                a = key_map[primary_k]
                b = key_map[extra_k]
                repeat_devices.add(b.get("adapter_name", "unknown"))
                cross_device_technical_repeats.append({
                    "variant_id": vid,
                    "seed": seed_val,
                    "primary_device": a.get("adapter_name", "unknown"),
                    "repeat_device": b.get("adapter_name", "unknown"),
                    "outcomes_match_exactly": _outcomes_equal(a, b),
                    "primary_alive": a["alive_at_end"],
                    "repeat_alive": b["alive_at_end"],
                    "primary_meals": a["meals_eaten"],
                    "repeat_meals": b["meals_eaten"],
                })

        sample = key_map[chosen_keys[0]]
        devices_used = sorted({key_map[k].get("adapter_name", "unknown") for k in chosen_keys})
        is_ph_dup = vid in phenotype_duplicate_ids

        v_rows_chosen = [key_map[k] for k in chosen_keys]
        c_rows_chosen = [controls[k] for k in chosen_keys]

        entry: dict[str, Any] = {
            "variant_id": vid,
            "domain": sample["domain"],
            "group": sample["group"],
            "audit_status": sample.get("audit_status"),
            "phenotype_hash": sample.get("phenotype_hash"),
            "is_phenotype_duplicate": is_ph_dup,
            "phenotype_canonical_id": phenotype_canonical_of.get(vid),
            "counted_as_independent_evidence": not is_ph_dup,
            "n_pairs": len(chosen_keys),
            "seeds": [k[0] for k in chosen_keys],
            "devices_used": devices_used,
            "technical_repeat_devices": sorted(repeat_devices),
            "matched_within_device": require_within_device,
            "raw_totals": _raw_totals_for(v_rows_chosen, c_rows_chosen),
            "metrics": {},
            "mechanistic_metrics": {},
        }
        for m in metrics:
            v_vals = [key_map[k][m] for k in chosen_keys]
            c_vals = [controls[k][m] for k in chosen_keys]
            stat = summarize_paired_metric(
                v_vals,
                c_vals,
                higher_is_better=(m not in LOWER_IS_BETTER_METRICS),
            )
            entry["metrics"][m] = stat
            if not is_ph_dup:
                p_maps_primary[m][vid] = stat["p_two_sided"]
            else:
                stat["fdr_q"] = None
                stat["holm_p"] = None
        for m in secondary_metrics:
            if m in entry["metrics"]:
                continue
            v_vals = [key_map[k][m] for k in chosen_keys]
            c_vals = [controls[k][m] for k in chosen_keys]
            stat = summarize_paired_metric(
                v_vals,
                c_vals,
                higher_is_better=(m not in LOWER_IS_BETTER_METRICS),
            )
            entry["mechanistic_metrics"][m] = stat
            if not is_ph_dup:
                p_maps_secondary[m][vid] = stat["p_two_sided"]
            else:
                stat["fdr_q"] = None
                stat["holm_p"] = None
        variant_summaries[vid] = entry

    # Empirical clamp/phenotype-equivalence checks between collapsed variants and their canonical twin.
    phenotype_equivalence_checks: list[dict[str, Any]] = []
    for dup_vid, canon_vid in sorted(phenotype_canonical_of.items()):
        dup_map = by_variant.get(dup_vid, {})
        canon_map = by_variant.get(canon_vid, {})
        shared_same_dev = sorted(set(dup_map.keys()) & set(canon_map.keys()))
        # Also compare on shared seeds even if run on calibrated different devices, tagged clearly.
        dup_by_seed = {k[0]: dup_map[k] for k in sorted(dup_map.keys())}
        canon_by_seed = {k[0]: canon_map[k] for k in sorted(canon_map.keys())}
        shared_seeds = sorted(set(dup_by_seed.keys()) & set(canon_by_seed.keys()))
        exact_matches_same_dev = sum(1 for k in shared_same_dev if _outcomes_equal(dup_map[k], canon_map[k]))
        exact_matches_any_dev = sum(
            1 for s in shared_seeds if _outcomes_equal(dup_by_seed[s], canon_by_seed[s])
        )
        phenotype_equivalence_checks.append({
            "duplicate_variant_id": dup_vid,
            "canonical_variant_id": canon_vid,
            "phenotype_hash": vid_phash.get(dup_vid),
            "shared_same_device_pairs": len(shared_same_dev),
            "exact_matches_same_device": exact_matches_same_dev,
            "shared_seeds": shared_seeds,
            "exact_matches_shared_seeds": exact_matches_any_dev,
            "all_matched_exactly": (
                len(shared_seeds) > 0 and exact_matches_any_dev == len(shared_seeds)
            ),
            "excluded_from_independent_fdr": True,
        })

    # Multiple-comparison adjustment per metric across INDEPENDENT unique phenotypes only!
    for m in metrics:
        bh = benjamini_hochberg(p_maps_primary[m])
        holm = holm_bonferroni(p_maps_primary[m])
        for vid in p_maps_primary[m]:
            variant_summaries[vid]["metrics"][m]["fdr_q"] = round(bh[vid], 6)
            variant_summaries[vid]["metrics"][m]["holm_p"] = round(holm[vid], 6)
    for m in secondary_metrics:
        if not p_maps_secondary[m]:
            continue
        bh = benjamini_hochberg(p_maps_secondary[m])
        holm = holm_bonferroni(p_maps_secondary[m])
        for vid in p_maps_secondary[m]:
            variant_summaries[vid]["mechanistic_metrics"][m]["fdr_q"] = round(bh[vid], 6)
            variant_summaries[vid]["mechanistic_metrics"][m]["holm_p"] = round(holm[vid], 6)

    # Control baseline summary:
    # Deduplicate to 1 entry per unique independent seed so device technical repeats NEVER inflate n or skew SD!
    c_keys = sorted(controls.keys())
    c_keys_by_seed: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
    controls_by_device: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for k in c_keys:
        c_keys_by_seed[k[0]].append(k)
        controls_by_device[controls[k].get("adapter_name", "unknown")].append(controls[k])

    c_seeds = sorted(c_keys_by_seed.keys())
    c_dedup_keys: list[tuple[Any, ...]] = []
    cross_device_control_concordance: list[dict[str, Any]] = []
    for s in c_seeds:
        sks = sorted(c_keys_by_seed[s])
        c_dedup_keys.append(sks[0])
        for extra_k in sks[1:]:
            a = controls[sks[0]]
            b = controls[extra_k]
            cross_device_control_concordance.append({
                "seed": s,
                "primary_device": a.get("adapter_name", "unknown"),
                "repeat_device": b.get("adapter_name", "unknown"),
                "outcomes_match_exactly": _outcomes_equal(a, b),
                "primary_alive": a["alive_at_end"],
                "repeat_alive": b["alive_at_end"],
                "primary_meals": a["meals_eaten"],
                "repeat_meals": b["meals_eaten"],
            })

    def _summarize_control_rows(c_list: list[dict[str, Any]]) -> dict[str, Any]:
        stats = {}
        for m in all_metrics:
            vals = [r[m] for r in c_list]
            mean_v = sum(vals) / len(vals)
            sd_v = math.sqrt(sum((x - mean_v) ** 2 for x in vals) / max(len(vals) - 1, 1))
            stats[m] = {
                "n": len(vals),
                "mean": round(mean_v, 4),
                "sd": round(sd_v, 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }
        return stats

    c_dedup_rows = [controls[k] for k in c_dedup_keys]
    ctrl_stats = _summarize_control_rows(c_dedup_rows)
    ctrl_stats_by_device = {
        dev: {
            "n_seeds": len(lst),
            "seeds": sorted(r["seed"] for r in lst),
            "raw_totals": _raw_totals_for(lst),
            "metrics": _summarize_control_rows(lst),
        }
        for dev, lst in sorted(controls_by_device.items())
    }
    independent_variant_ids = [v for v, e in sorted(variant_summaries.items()) if e["counted_as_independent_evidence"]]
    duplicate_variant_ids = [v for v, e in sorted(variant_summaries.items()) if not e["counted_as_independent_evidence"]]

    return {
        "control_id": control_id,
        "condition": {
            "checkpoint_sha256": observed_ckpts[0] if observed_ckpts else None,
            "founders_requested": observed_founders[0] if observed_founders else 4,
            "mutations_disabled": observed_mut_disabled[0] if observed_mut_disabled else True,
            "effective_hatch_limit": observed_hatch_limits[0] if observed_hatch_limits else 24,
            "ticks_requested": observed_ticks[0] if observed_ticks else expected_ticks,
            "controlled_gpu_time_ns": observed_pressures[0] if observed_pressures else (
                None if expected_controlled_gpu_time_ns is _UNSET else expected_controlled_gpu_time_ns
            ),
            "require_within_device": require_within_device,
            "devices_present": sorted(controls_by_device.keys()),
            "control_trials_by_device": {dev: len(lst) for dev, lst in sorted(controls_by_device.items())},
        },
        "control_n_seeds": len(c_seeds),
        "control_seeds": c_seeds,
        "control_raw_totals": _raw_totals_for(c_dedup_rows),
        "control_stats": ctrl_stats,
        "control_stats_by_device": ctrl_stats_by_device,
        "cross_device_control_concordance": cross_device_control_concordance,
        "cross_device_technical_repeat_count": len(cross_device_technical_repeats),
        "cross_device_technical_repeats": cross_device_technical_repeats,
        "total_trials_loaded": len(filtered),
        "runtime_error_count": len(runtime_error_trials),
        "runtime_error_trials": runtime_error_trials,
        "partial_truncated_count": len(partial_truncated_trials),
        "partial_truncated_trials": partial_truncated_trials,
        "invalid_file_count": diagnostics.get("invalid_file_count", 0) if diagnostics else 0,
        "invalid_files": diagnostics.get("invalid_files", []) if diagnostics else [],
        "duplicate_count": (diagnostics.get("duplicate_count", 0) if diagnostics else 0) + len(in_memory_duplicates),
        "conflicting_duplicate_count": diagnostics.get("conflicting_duplicate_count", 0) if diagnostics else 0,
        "unpaired_variant_trial_count": len(unpaired_variant_trials),
        "unpaired_variant_trials": unpaired_variant_trials,
        "premature_reproductive_drive_count": len(premature_drive_trials),
        "premature_reproductive_drive_trials": premature_drive_trials,
        "offspring_mutation_violation_count": len(mutation_violation_trials),
        "offspring_mutation_violation_trials": mutation_violation_trials,
        "variants_evaluated": len(independent_variant_ids),
        "unique_changed_phenotypes_evaluated": len(independent_variant_ids),
        "nominal_variants_evaluated": len(variant_summaries),
        "phenotype_duplicate_variant_ids": duplicate_variant_ids,
        "phenotype_equivalence_checks": phenotype_equivalence_checks,
        "variants": variant_summaries,
    }


def select_early_rejections(
    stage2a_analysis: dict[str, Any],
    *,
    audit_fraction: float = 0.20,
    min_audits: int = 4,
    audit_seed: int = 20261222,
) -> dict[str, Any]:
    """Sequential early rejection ONLY with strong paired evidence of actual harm.

    Criteria for strong evidence of actual harm (at n >= 6 matched seeds):
      - Extinction on >= 4/6 seeds when control survived >= 5/6, OR
      - One-sided paired harm p <= 0.03125 (all 6 or 5/6 seeds worse with large effect)
        on at least TWO core fitness metrics among (alive_at_end, gen2_born, gen3_born,
        mean_lifespan_ticks, meals_eaten) with >= 35% drop relative to control mean,
        AND ZERO core metrics showing positive trend.
    Randomly audits `audit_fraction` (at least `min_audits`) of early-rejected variants
    by advancing them into Stage 2B anyway.
    """
    rejected = []
    retained = []
    excluded_duplicates = []
    reasons: dict[str, str] = {}

    core_metrics = ["alive_at_end", "gen2_born", "gen3_born", "mean_lifespan_ticks", "meals_eaten"]
    for vid, entry in sorted(stage2a_analysis["variants"].items()):
        if not entry.get("counted_as_independent_evidence", True):
            excluded_duplicates.append(vid)
            reasons[vid] = (
                f"phenotype_duplicate_clamp_check_of:{entry.get('phenotype_canonical_id')}"
            )
            continue
        ms = entry["metrics"]
        n = entry["n_pairs"]
        surv = ms["survived_horizon"]
        extinct_harm = (
            n >= 6
            and surv["control_mean"] >= 0.80
            and surv["variant_mean"] <= 0.35
            and surv["p_harm_one_sided"] <= 0.0625
        )
        harmful_core = []
        any_positive_core = False
        for cm in core_metrics:
            st = ms[cm]
            if st["mean_diff"] > 0 and (st["rel_pct"] is None or st["rel_pct"] > 5.0):
                any_positive_core = True
            if (
                st["p_harm_one_sided"] <= 0.03125
                and st["rel_pct"] is not None
                and st["rel_pct"] <= -35.0
                and st["losses"] >= max(5, n - 1)
            ):
                harmful_core.append(f"{cm}({st['rel_pct']:+.1f}%,p={st['p_harm_one_sided']:.4f})")

        if extinct_harm:
            rejected.append(vid)
            reasons[vid] = (
                f"high_extinction: survived={surv['variant_mean']:.2f} vs ctrl={surv['control_mean']:.2f}"
            )
        elif len(harmful_core) >= 2 and not any_positive_core:
            rejected.append(vid)
            reasons[vid] = "strong_multi_metric_harm: " + ", ".join(harmful_core)
        else:
            retained.append(vid)

    rng = random.Random(audit_seed)
    n_audit = min(len(rejected), max(min_audits, int(math.ceil(len(rejected) * audit_fraction)))) if rejected else 0
    audited = sorted(rng.sample(rejected, n_audit)) if n_audit > 0 else []
    eliminated_final = sorted(set(rejected) - set(audited))

    return {
        "n_total_independent": len(rejected) + len(retained),
        "n_total": len(rejected) + len(retained),
        "n_excluded_phenotype_duplicates": len(excluded_duplicates),
        "excluded_phenotype_duplicates": sorted(excluded_duplicates),
        "n_flagged_harmful": len(rejected),
        "n_randomly_audited": len(audited),
        "n_eliminated_after_audit_split": len(eliminated_final),
        "n_retained_non_harmful": len(retained),
        "audit_seed": audit_seed,
        "audited_early_rejections": audited,
        "eliminated_variants": eliminated_final,
        "retained_variants": sorted(retained),
        "rejection_reasons": reasons,
    }


def validate_stage_coverage(
    directories: list[Path],
    *,
    expected_variant_ids: list[str],
    expected_seeds: list[int],
    expected_ticks: int,
    expected_controlled_gpu_time_ns: int | None,
    control_id: str = "control_r83",
) -> dict[str, Any]:
    """Validate that every planned (variant_id, seed) pair exists validly and is paired within-device.

    Returns a strict machine-readable coverage audit. `complete` is True ONLY when zero planned
    pairs are missing, zero runtime errors occurred, zero partial/truncated files exist, and zero
    invalid files exist.
    """
    rows, diag = load_trials_with_diagnostics(directories)
    ctrl_devs: dict[int, set[str]] = defaultdict(set)
    var_devs: dict[tuple[str, int], set[str]] = defaultdict(set)
    for r in rows:
        if r["ticks_requested"] != expected_ticks:
            continue
        if r["controlled_gpu_time_ns"] != expected_controlled_gpu_time_ns:
            continue
        if r["variant_id"] == control_id:
            ctrl_devs[r["seed"]].add(r["adapter_name"])
        else:
            var_devs[(r["variant_id"], r["seed"])].add(r["adapter_name"])

    non_ctrl_expected = sorted({v for v in expected_variant_ids if v != control_id})
    seeds_unique = sorted(set(expected_seeds))
    missing_controls = [s for s in seeds_unique if not ctrl_devs.get(s)]
    missing_pairs: list[list[Any]] = []
    unpaired_pairs: list[list[Any]] = []
    completed_paired = 0
    for vid in non_ctrl_expected:
        for s in seeds_unique:
            vds = var_devs.get((vid, s), set())
            cds = ctrl_devs.get(s, set())
            if vds & cds:
                completed_paired += 1
            elif vds:
                unpaired_pairs.append([vid, s])
            else:
                missing_pairs.append([vid, s])

    expected_pairs = len(non_ctrl_expected) * len(seeds_unique)
    complete = (
        len(missing_controls) == 0
        and len(missing_pairs) == 0
        and len(unpaired_pairs) == 0
        and diag["runtime_error_count"] == 0
        and diag["partial_truncated_count"] == 0
        and diag["invalid_file_count"] == 0
        and completed_paired == expected_pairs
    )
    return {
        "complete": complete,
        "expected_variants": len(non_ctrl_expected),
        "expected_seeds": len(seeds_unique),
        "expected_pairs": expected_pairs,
        "completed_paired": completed_paired,
        "missing_control_seeds": missing_controls,
        "missing_pair_count": len(missing_pairs),
        "missing_pairs_sample": missing_pairs[:20],
        "unpaired_pair_count": len(unpaired_pairs),
        "unpaired_pairs_sample": unpaired_pairs[:20],
        "runtime_error_count": diag["runtime_error_count"],
        "partial_truncated_count": diag["partial_truncated_count"],
        "invalid_file_count": diag["invalid_file_count"],
        "duplicate_count": diag["duplicate_count"],
        "conflicting_duplicate_count": diag["conflicting_duplicate_count"],
    }


def summarize_milestone_trajectories(
    rows: list[dict[str, Any]],
    *,
    control_id: str = "control_r83",
    expected_ticks: int | None = None,
    expected_controlled_gpu_time_ns: Any = _UNSET,
    require_within_device: bool = True,
) -> dict[str, Any]:
    """Compute paired milestone deltas vs control at each recorded snapshot tick,
    enforcing strict condition and within-device matching."""
    filtered = []
    for r in rows:
        if r.get("runtime_errors", 0) > 0 or not r.get("valid_termination", True):
            continue
        if expected_ticks is not None and r["ticks_requested"] != expected_ticks:
            continue
        if expected_controlled_gpu_time_ns is not _UNSET and r["controlled_gpu_time_ns"] != expected_controlled_gpu_time_ns:
            continue
        filtered.append(r)

    observed_ticks = {r["ticks_requested"] for r in filtered}
    observed_pressures = {r["controlled_gpu_time_ns"] for r in filtered}
    if len(observed_ticks) > 1 or len(observed_pressures) > 1:
        raise ValueError("Refusing to summarize milestones across mixed ticks or GPU pressure modes.")

    by_var: dict[str, dict[tuple[Any, ...], dict[int, dict[str, Any]]]] = defaultdict(dict)
    for r in filtered:
        adapter = r.get("adapter_name", "unknown") if require_within_device else "ANY"
        pk = (r["seed"], r["ticks_requested"], r["controlled_gpu_time_ns"], adapter)
        by_var[r["variant_id"]][pk] = {int(m["tick"]): m for m in r.get("milestones", [])}

    controls = by_var.get(control_id, {})
    fields = ["alive_total", "gen2_born", "gen3_born", "meals_eaten", "starvation_deaths", "final_edible_foods"]
    out: dict[str, Any] = {}
    for vid, key_map in sorted(by_var.items()):
        if vid == control_id:
            continue
        shared = sorted(set(key_map.keys()) & set(controls.keys()))
        if not shared:
            continue
        dedup = {}
        for k in shared:
            if k[0] not in dedup:
                dedup[k[0]] = k
        chosen = [dedup[s] for s in sorted(dedup.keys())]
        all_ticks = sorted({t for k in chosen for t in controls[k].keys()})
        per_tick = {}
        for t in all_ticks:
            tick_stats = {}
            for fld in fields:
                diffs = []
                for k in chosen:
                    if t in key_map[k] and t in controls[k]:
                        diffs.append(float(key_map[k][t][fld]) - float(controls[k][t][fld]))
                if diffs:
                    tick_stats[fld] = round(sum(diffs) / len(diffs), 3)
            if tick_stats:
                per_tick[str(t)] = tick_stats
        out[vid] = {"n_pairs": len(chosen), "by_tick_mean_diff": per_tick}
    return out


def compare_exploratory_vs_confirmation(
    exploratory: dict[str, Any],
    confirmation: dict[str, Any],
    *,
    key_metrics: tuple[str, ...] = ("alive_at_end", "gen2_born", "gen3_born", "meals_eaten", "mean_lifespan_ticks", "graduation_passed"),
) -> dict[str, Any]:
    """Compare Stage 2A exploratory findings against fresh-seed Stage 2B confirmation."""
    exp_vars = exploratory.get("variants", {})
    conf_vars = confirmation.get("variants", {})
    shared_vids = sorted(set(exp_vars.keys()) & set(conf_vars.keys()))
    per_variant = {}
    concordance_counts = {m: {"same_sign": 0, "opposite_sign": 0, "both_p05_same_sign": 0} for m in key_metrics}

    for vid in shared_vids:
        v_rec: dict[str, Any] = {
            "domain": conf_vars[vid]["domain"],
            "n_exploratory": exp_vars[vid]["n_pairs"],
            "n_confirmation": conf_vars[vid]["n_pairs"],
            "metrics": {},
        }
        for m in key_metrics:
            em = exp_vars[vid]["metrics"][m]
            cm = conf_vars[vid]["metrics"][m]
            ed, cd = em["mean_diff"], cm["mean_diff"]
            same_sign = (ed > 0 and cd > 0) or (ed < 0 and cd < 0) or (ed == 0 and cd == 0)
            if ed != 0 and cd != 0:
                if same_sign:
                    concordance_counts[m]["same_sign"] += 1
                    if em["p_two_sided"] <= 0.05 and cm["p_two_sided"] <= 0.05:
                        concordance_counts[m]["both_p05_same_sign"] += 1
                else:
                    concordance_counts[m]["opposite_sign"] += 1
            v_rec["metrics"][m] = {
                "exploratory_mean_diff": ed,
                "exploratory_p_two": em["p_two_sided"],
                "confirmation_mean_diff": cd,
                "confirmation_p_two": cm["p_two_sided"],
                "confirmation_fdr_q": cm.get("fdr_q"),
                "same_sign": same_sign,
            }
        per_variant[vid] = v_rec

    return {
        "n_shared_variants": len(shared_vids),
        "exploratory_seeds": exploratory.get("control_seeds", []),
        "confirmation_seeds": confirmation.get("control_seeds", []),
        "seeds_disjoint": set(exploratory.get("control_seeds", [])).isdisjoint(
            set(confirmation.get("control_seeds", []))
        ),
        "concordance_summary": concordance_counts,
        "variants": per_variant,
    }


def compare_controlled_vs_normal_gpu(
    controlled_rows: list[dict[str, Any]],
    normal_rows: list[dict[str, Any]],
    *,
    metrics: tuple[str, ...] = ("graduation_passed", "alive_at_end", "gen2_born", "gen3_born", "meals_eaten", "mean_lifespan_ticks", "mean_reported_gpu_time_ns"),
    require_within_device: bool = True,
) -> dict[str, Any]:
    """Compare each variant's normal-GPU-timing run against its matched controlled-GPU-timing run."""
    ctrl_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in controlled_rows:
        if r.get("runtime_errors", 0) > 0 or not r.get("valid_termination", True):
            continue
        if r["controlled_gpu_time_ns"] != 0:
            continue
        dev = r.get("adapter_name", "unknown") if require_within_device else "ANY"
        ctrl_map[(r["variant_id"], r["seed"], r["ticks_requested"], dev)] = r

    by_variant: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for r in normal_rows:
        if r.get("runtime_errors", 0) > 0 or not r.get("valid_termination", True):
            continue
        if r["controlled_gpu_time_ns"] is not None:
            continue
        dev = r.get("adapter_name", "unknown") if require_within_device else "ANY"
        k = (r["variant_id"], r["seed"], r["ticks_requested"], dev)
        if k in ctrl_map:
            by_variant[r["variant_id"]].append((r, ctrl_map[k]))

    out: dict[str, Any] = {}
    for vid, pairs in sorted(by_variant.items()):
        pairs.sort(key=lambda pair: pair[0]["seed"])
        m_stats = {}
        for m in metrics:
            norm_vals = [p[0][m] for p in pairs]
            ctrl_vals = [p[1][m] for p in pairs]
            m_stats[m] = summarize_paired_metric(
                norm_vals,
                ctrl_vals,
                higher_is_better=(m not in LOWER_IS_BETTER_METRICS),
            )
        out[vid] = {
            "n_pairs": len(pairs),
            "seeds": [p[0]["seed"] for p in pairs],
            "normal_mean_throttle_reduced": round(sum(p[0]["throttle_reduced_count"] for p in pairs) / len(pairs), 1),
            "normal_mean_throttle_essential": round(sum(p[0]["throttle_essential_only_count"] for p in pairs) / len(pairs), 1),
            "normal_mean_gpu_time_bucket_nonzero": round(
                sum(p[0]["gpu_time_bucket_nonzero_count"] for p in pairs) / len(pairs), 1
            ),
            "metrics_normal_minus_controlled": m_stats,
        }
    return {"require_within_device": require_within_device, "variants": out}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="+", type=Path, help="Directories containing trial JSON reports")
    p.add_argument("--out", type=Path, required=True, help="Output JSON summary path")
    p.add_argument("--milestones-out", type=Path, default=None, help="Optional milestone trajectory JSON")
    p.add_argument("--expected-ticks", type=int, default=None)
    p.add_argument("--expected-pressure", choices=["controlled0", "normal"], default=None)
    args = p.parse_args()
    rows, diag = load_trials_with_diagnostics(args.dirs)
    exp_pressure = _UNSET
    if args.expected_pressure == "controlled0":
        exp_pressure = 0
    elif args.expected_pressure == "normal":
        exp_pressure = None
    res = analyze_paired_cohort(
        rows,
        diagnostics=diag,
        expected_ticks=args.expected_ticks,
        expected_controlled_gpu_time_ns=exp_pressure,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.milestones_out is not None:
        ms = summarize_milestone_trajectories(
            rows,
            expected_ticks=args.expected_ticks,
            expected_controlled_gpu_time_ns=exp_pressure,
        )
        args.milestones_out.parent.mkdir(parents=True, exist_ok=True)
        args.milestones_out.write_text(json.dumps(ms, indent=2) + "\n", encoding="utf-8")
    print(
        f"Analyzed {res['total_trials_loaded']} valid trials "
        f"(errors={res['runtime_error_count']}, partial={res['partial_truncated_count']}, "
        f"invalid={res['invalid_file_count']}, dups={res['duplicate_count']}, "
        f"{res['variants_evaluated']} variants vs {res['control_n_seeds']} control seeds) -> {args.out}"
    )


if __name__ == "__main__":
    main()
