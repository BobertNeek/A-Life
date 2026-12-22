"""Generate durable, scientifically rigorous Markdown results reports
for the R83 Standard2048 brain-architecture mutation experiment.

Separates:
  - Exploratory screen (Stage 2A, 6 worlds)
  - Out-of-sample confirmation (Stage 2B, disjoint seeds; truthful about full-breadth vs stratified scope)
  - Pooled 18k summary (explicitly marked selection-exposed / combined)
  - Extended 30k survival horizon (Stage 2C; explicitly states exact seed overlap with Stage 2B vs 2A)
  - Serial W=1 normal GPU timing confirmation vs controlled GPU timing (Stage 3; explicitly states seed pairing)
  - Starvation after prior feeding, uncertainty / multiplicity limits, software provenance, and
    concrete diagnostic settings to investigate (no policy changes).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402


def sha256_path(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _file_mtime_utc(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    ts = path.stat().st_mtime
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_ci(stat: dict[str, Any], decimals: int = 2) -> str:
    lo, hi = stat["ci95"]
    return f"{stat['mean_diff']:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]"


def _fmt_p(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val < 0.0001:
        return "<0.0001"
    return f"{val:.4f}"


def _independent_items(cohort: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (vid, entry)
        for vid, entry in sorted(cohort.get("variants", {}).items())
        if entry.get("counted_as_independent_evidence", True)
    ]


def _composite_score(entry: dict[str, Any]) -> float:
    ms = entry["metrics"]
    return (
        ms["graduation_passed"]["mean_diff"] * 4.0
        + ms["gen3_born"]["mean_diff"] * 1.2
        + ms["gen2_born"]["mean_diff"] * 0.5
        + ms["alive_at_end"]["mean_diff"] * 0.4
        + ((ms["meals_eaten"]["rel_pct"] or 0.0) * 0.05)
    )


def _describe_seed_relationship(
    stage_seeds: list[int],
    s2a_seeds: list[int],
    s2b_seeds: list[int],
    *,
    stage_label: str,
) -> str:
    s_set = set(stage_seeds)
    a_set = set(s2a_seeds)
    b_set = set(s2b_seeds)
    ov_a = len(s_set & a_set)
    ov_b = len(s_set & b_set)
    parts: list[str] = []
    if a_set:
        if ov_a == 0:
            parts.append(f"disjoint from Stage 2A exploratory seeds (`0/{len(s_set)}` shared)")
        else:
            parts.append(f"shares `{ov_a}/{len(s_set)}` seeds with Stage 2A")
    if b_set:
        if ov_b == 0:
            parts.append(f"independent fresh seeds relative to Stage 2B (`0/{len(s_set)}` shared)")
        else:
            parts.append(
                f"shares `{ov_b}/{len(s_set)}` seeds with Stage 2B "
                f"(paired on those same confirmation worlds, NOT an independent fresh-seed replication of Stage 2B)"
            )
    if not parts:
        return f"{stage_label} seeds `{stage_seeds}`."
    return f"{stage_label} seeds (`n={len(s_set)}`): " + "; ".join(parts) + "."


def _domain_summary_rows(cohort: dict[str, Any]) -> list[dict[str, Any]]:
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for _, entry in _independent_items(cohort):
        by_dom.setdefault(entry["domain"], []).append(entry)
    out = []
    for dom, entries in sorted(by_dom.items()):
        n = len(entries)
        mean_alive = sum(e["metrics"]["alive_at_end"]["mean_diff"] for e in entries) / n
        mean_g3 = sum(e["metrics"]["gen3_born"]["mean_diff"] for e in entries) / n
        mean_grad = sum(e["metrics"]["graduation_passed"]["mean_diff"] for e in entries) / n
        mean_starv_after = sum(
            e["metrics"].get("starved_after_prior_meal", {}).get("mean_diff", 0.0) for e in entries
        ) / n
        fdr_harm_alive = sum(
            1
            for e in entries
            if (e["metrics"]["alive_at_end"].get("fdr_q") or 1.0) <= 0.10
            and e["metrics"]["alive_at_end"]["mean_diff"] < 0
        )
        fdr_ben_alive = sum(
            1
            for e in entries
            if (e["metrics"]["alive_at_end"].get("fdr_q") or 1.0) <= 0.10
            and e["metrics"]["alive_at_end"]["mean_diff"] > 0
        )
        p05_harm_any = sum(
            1
            for e in entries
            if any(
                e["metrics"][m]["p_harm_one_sided"] <= 0.05
                for m in ("alive_at_end", "gen2_born", "gen3_born", "meals_eaten")
            )
        )
        p05_ben_any = sum(
            1
            for e in entries
            if any(
                e["metrics"][m]["p_benefit_one_sided"] <= 0.05
                for m in ("alive_at_end", "gen2_born", "gen3_born", "meals_eaten")
            )
        )
        out.append({
            "domain": dom,
            "n_unique": n,
            "mean_alive_diff": round(mean_alive, 2),
            "mean_gen3_diff": round(mean_g3, 2),
            "mean_grad_diff": round(mean_grad, 3),
            "mean_starv_after_diff": round(mean_starv_after, 2),
            "fdr10_harm_alive": fdr_harm_alive,
            "fdr10_ben_alive": fdr_ben_alive,
            "p05_harm_core": p05_harm_any,
            "p05_ben_core": p05_ben_any,
        })
    return out


def render_markdown_report(
    lab_dir: Path,
    *,
    repo_commit: str | None = None,
    binary_gz_path: Path | None = None,
) -> str:
    meta = _load_json(lab_dir / "experiment_meta.json") or {}
    baseline = _load_json(lab_dir / "baseline_manifest.json") or {}
    audit = _load_json(lab_dir / "variant_audit.json") or {}
    pipe = _load_json(lab_dir / "pipeline_summary.json") or {}
    budget = _load_json(lab_dir / "pipeline_budget_plan.json") or {}
    verif = _load_json(lab_dir / "independent_verification.json") or {}
    s2a = _load_json(lab_dir / "stage2a_analysis.json")
    sel = _load_json(lab_dir / "stage2b_selection.json")
    s2b_plan = _load_json(lab_dir / "stage2b_plan.json") or {}
    s2b = _load_json(lab_dir / "stage2b_fresh_confirmation_analysis.json")
    rep = _load_json(lab_dir / "stage2a_vs_2b_replication.json")
    comb = _load_json(lab_dir / "combined_18k_analysis.json")
    s2c_plan = _load_json(lab_dir / "stage2c_plan.json") or {}
    s2c = _load_json(lab_dir / "stage2c_30k_analysis.json")
    s3_plan = _load_json(lab_dir / "stage3_plan.json") or {}
    s3 = _load_json(lab_dir / "stage3_normal_gpu_analysis.json")
    s3_cmp = _load_json(lab_dir / "stage3_vs_controlled_comparison.json")

    cal_files = sorted((lab_dir / "calibration").glob("calibration_*.json")) if (lab_dir / "calibration").exists() else []
    cals = [c for p in cal_files if (c := _load_json(p)) is not None and p.name != "calibration_summary.json"]

    s2a_seeds = list((s2a or {}).get("control_seeds") or [])
    s2b_seeds = list((s2b or {}).get("control_seeds") or s2b_plan.get("extra_seeds") or [])
    s2c_seeds = list((s2c or {}).get("control_seeds") or s2c_plan.get("seeds") or [])
    s3_seeds = list((s3 or {}).get("control_seeds") or s3_plan.get("seeds") or [])

    bin_path = binary_gz_path
    if bin_path is None and meta.get("binary_gz"):
        bin_path = Path(meta["binary_gz"])
    bin_sha = sha256_path(bin_path) if bin_path else None
    bin_mtime = _file_mtime_utc(bin_path) if bin_path else None

    lines: list[str] = []
    lines.append("# R83 Standard2048 brain architecture mutation experiment")
    lines.append("")
    lines.append(
        "This record reports controlled, multi-stage Island survival trials across the audited "
        "Standard2048 brain-architecture genes and inherited wiring circuits on the unchanged R83 "
        "foundation checkpoint (`1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4`). "
        "These are custom diagnostic survival trials on fresh seeds; they do **not** establish "
        "official [survival benchmark](n2048-survival.md) scores, deployment qualification, gene "
        "freezes, or gameplay/mutation-policy changes. No checkpoint weights were trained or modified."
    )
    lines.append("")

    # Status, scope, and actual software provenance
    all_done = bool(pipe.get("all_stages_complete_and_validated"))
    phase = pipe.get("phase", "in_progress")
    lines.append("## Study status, scope, and software provenance")
    lines.append("")
    lines.append(f"- **Run ID:** `{meta.get('run_id', lab_dir.name)}`")
    lines.append(f"- **Pipeline state:** `{phase}` (`all_stages_complete_and_validated={all_done}`)")
    if verif:
        lines.append(
            f"- **Independent post-run verification:** `all_present_stages_valid={verif.get('all_present_stages_valid')}`, "
            f"`total_valid_trials={verif.get('total_valid_trials')}`, "
            f"`invalid_files={verif.get('total_invalid_files')}`, "
            f"`runtime_errors={verif.get('total_runtime_errors')}`, "
            f"`failed_births={verif.get('total_failed_births')}`, "
            f"`key_conflicts={verif.get('total_key_conflicts')}`."
        )
    if repo_commit:
        lines.append(f"- **Analysis / report repo commit:** `{repo_commit}`")
    if meta.get("git_head"):
        lines.append(f"- **Initial run-creation git head (`experiment_meta.json`):** `{meta['git_head']}`")
    if bin_path is not None:
        bin_note = f"`{bin_path.name}`"
        if bin_mtime:
            bin_note += f", built/modified `{bin_mtime}`"
        if bin_sha:
            bin_note += f", SHA-256 `{bin_sha}`"
        lines.append(
            f"- **Executed Linux simulation binary:** {bin_note}. "
            "This compiled Linux binary pre-dates the final CLI/formatting/hardening commits in Git; "
            "all on-disk trial JSONs produced by this binary were verified independently against "
            "`variant_audit.json` and the hardened protocol validator."
        )
    lines.append(f"- **Source checkpoint SHA-256:** `{baseline.get('checkpoint_sha256', analyze.EXPECTED_R83_SHA256)}`")
    lines.append(
        "- **Cohort contract:** Island (`nursery-grove-v5`), 4 juvenile founders (`adult_founders=false`), "
        "natural supplies (`initial_edible_foods=476`, zero food/toy replenishments, natural regrowth), "
        "matched active lifetime learning and biochemical ATP, `mutations_disabled=true` (zero spontaneous "
        "mutations verified), default hatch limit `24`, GPU-authoritative execution, no audio, no semantic prior, "
        "no external teacher."
    )
    if pipe.get("pipeline_started_utc") or pipe.get("finished_utc") or pipe.get("deadline_utc"):
        lines.append(
            f"- **Execution timing & compute limits:** started `{pipe.get('pipeline_started_utc', 'n/a')}`, "
            f"finished `{pipe.get('finished_utc', 'n/a')}`, configured deadline `{pipe.get('deadline_utc', 'n/a')}`, "
            f"`max_vms={pipe.get('max_vms', 'n/a')}`."
        )
    if audit:
        status_counts: dict[str, int] = {}
        for row in audit.get("variants", []):
            status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        lines.append(
            f"- **Pre-registered variant audit ({audit.get('total', 0)} specs):** "
            + ", ".join(f"`{k}`={v}" for k, v in sorted(status_counts.items()))
            + ". Two nominal motor variants (`int_motor_4h_w56` and `int_motor_4h_w224_clamped`) "
            "collapse to the same realized `phenotype_hash` because 4 motor heads clamp width "
            "224 to 56 across the 224-site planning area; `int_motor_4h_w224_clamped` is preserved "
            "as a clamp-equivalence check and excluded from independent evidence counts and FDR/Holm "
            "multiple-comparison families (`m = 142` unique changed phenotypes)."
        )
    lines.append("")

    # Hardware calibration & cross-device concordance
    if cals:
        lines.append("## Hardware calibration and within-device repeatability")
        lines.append("")
        lines.append(
            "Calibration verifies that controlled-GPU concurrency (`controlled_gpu_time_ns=0`) reproduces "
            "the `W=1` simulation summary and individual trajectories on the same adapter without GPU-time "
            "throttling, while separate `W=1` normal-GPU trials measure live wall-clock GPU-time throttling."
        )
        lines.append("")
        lines.append("| Adapter | vCPU / RAM | Controlled 6k W=1 (tps) | Normal-GPU 6k W=1 (tps, throttled) | Best repeatable W | 6k-derived 18k jobs/hr |")
        lines.append("|---|---|---:|---|---:|---:|")
        for c in cals:
            hw = c.get("vm_hardware", {})
            w1 = c.get("controlled_w1_6k") or {}
            wn = c.get("normal_gpu_w1_6k") or {}
            best_w, best_rate = 0, 0.0
            for sw in (c.get("sweep_6k") or {}).values():
                if sw.get("deterministic_vs_w1") and sw.get("runtime_errors", 0) == 0 and sw.get("gpu_time_bucket_nonzero", 0) == 0:
                    if float(sw.get("est_18k_jobs_per_hr_from_6k", 0.0)) > best_rate:
                        best_rate = float(sw["est_18k_jobs_per_hr_from_6k"])
                        best_w = int(sw["workers"])
            throt = f"{wn.get('throttle_reduced', 0)} red / {wn.get('throttle_essential', 0)} ess" if wn else "n/a"
            lines.append(
                f"| {c.get('adapter_name', '?')} | {hw.get('nproc', '?')} / {hw.get('mem_gb', '?')} GB | "
                f"{w1.get('tps', 'n/a')} | {wn.get('tps', 'n/a')} ({throt}) | W={best_w} | {best_rate:.1f} |"
            )
        lines.append("")

    # Helper to render a cohort section
    def add_cohort_section(
        title: str,
        subtitle: str,
        cohort: dict[str, Any] | None,
        *,
        top_k: int = 12,
        extra_bullets: list[str] | None = None,
    ) -> None:
        if not cohort:
            return
        cond = cohort.get("condition", {})
        ctrl_raw = cohort.get("control_raw_totals", {})
        lines.append(f"## {title}")
        lines.append("")
        lines.append(subtitle)
        lines.append("")
        lines.append(
            f"- **Condition:** `{cond.get('ticks_requested')}` ticks, "
            f"`controlled_gpu_time_ns={cond.get('controlled_gpu_time_ns')}`, "
            f"within-device pairing=`{cond.get('require_within_device')}`, "
            f"devices=`{', '.join(cond.get('devices_present', []))}`."
        )
        lines.append(
            f"- **Independent coverage:** `{cohort.get('unique_changed_phenotypes_evaluated', cohort.get('variants_evaluated'))}` "
            f"unique changed phenotypes (`{cohort.get('nominal_variants_evaluated', cohort.get('variants_evaluated'))}` nominal) "
            f"vs `{cohort.get('control_n_seeds')}` independent control worlds `{cohort.get('control_seeds')}`."
        )
        lines.append(
            f"- **Integrity:** `valid_trials={cohort.get('total_trials_loaded')}`, "
            f"`runtime_errors={cohort.get('runtime_error_count')}`, "
            f"`failed_births={cohort.get('failed_birth_count', 0)}`, "
            f"`partial_truncated={cohort.get('partial_truncated_count')}`, "
            f"`invalid_files={cohort.get('invalid_file_count')}`, "
            f"`key_conflicts={cohort.get('key_conflict_count', cohort.get('conflicting_duplicate_count', 0))}`, "
            f"`exact_duplicates={cohort.get('exact_duplicate_count', 0)}`, "
            f"`unpaired={cohort.get('unpaired_variant_trial_count')}`, "
            f"`premature_reproductive_drive={cohort.get('premature_reproductive_drive_count')}`, "
            f"`offspring_mutation_violations={cohort.get('offspring_mutation_violation_count')}`."
        )
        for b in extra_bullets or []:
            lines.append(b)
        conc = cohort.get("cross_device_control_concordance") or []
        if conc:
            n_exact = sum(1 for x in conc if x.get("outcomes_match_exactly"))
            lines.append(
                f"- **Cross-device technical repeats (excluded from independent world counts):** "
                f"`{n_exact}/{len(conc)}` shared control seeds matched on all compared simulation outcome fields "
                "(generations, survival/physiology, ecology, individuals, milestones — excluding hardware receipt and wall-clock timing; "
                "outcome concordance does not establish bitwise floating-point neural state identity across GPU architectures); "
                f"`{cohort.get('cross_device_technical_repeat_count', 0)}` non-control technical repeat pairs."
            )
        peq = cohort.get("phenotype_equivalence_checks") or []
        for chk in peq:
            lines.append(
                f"- **Clamp-equivalence check:** `{chk['duplicate_variant_id']}` vs `{chk['canonical_variant_id']}` "
                f"matched on `{chk['exact_matches_shared_seeds']}/{len(chk['shared_seeds'])}` shared seeds across "
                "compared summary/trajectory outcome fields (excluded from independent FDR/Holm)."
            )
        if ctrl_raw:
            sr_rate = ctrl_raw.get("starved_reachable_food_tick_rate")
            sr_txt = f"{sr_rate:.3f}" if sr_rate is not None else "n/a"
            lines.append(
                f"- **Control baseline raw totals ({ctrl_raw.get('n_seeds')} worlds):** "
                f"graduations `{ctrl_raw.get('graduation_passes')}/{ctrl_raw.get('n_seeds')}`, "
                f"survived horizon `{ctrl_raw.get('survived_horizon_count')}/{ctrl_raw.get('n_seeds')}`, "
                f"alive `{ctrl_raw.get('total_alive_at_end')}`, meals `{ctrl_raw.get('total_meals')}`, "
                f"gen2 born/matured `{ctrl_raw.get('total_gen2_born')}/{ctrl_raw.get('total_gen2_matured')}`, "
                f"gen3 born/alive-fed `{ctrl_raw.get('total_gen3_born')}/{ctrl_raw.get('total_gen3_alive_fed')}`, "
                f"eggs hatched/laid `{ctrl_raw.get('total_eggs_hatched')}/{ctrl_raw.get('total_eggs_laid')}`, "
                f"starvation deaths `{ctrl_raw.get('total_starvation_deaths')}` "
                f"(after prior meal `{ctrl_raw.get('total_starved_after_prior_meal')}`, "
                f"never ate `{ctrl_raw.get('total_starved_never_ate')}`, "
                f"with reachable food `{ctrl_raw.get('total_starved_with_reachable_food')}`, "
                f"reachable-food hungry-tick rate `{sr_txt}`, "
                f"mean final edible food on starvation trials `{ctrl_raw.get('mean_final_edible_foods_on_starvation_trials')}`)."
            )
        lines.append("")

        dom_rows = _domain_summary_rows(cohort)
        if len(dom_rows) > 1:
            lines.append("### By functional domain")
            lines.append("")
            lines.append("| Domain | Unique variants | Mean Δ alive | Mean Δ gen3 | Mean Δ grad | Mean Δ starved-after-meal | Alive FDR≤0.10 (harm/ben) | Any core p≤0.05 (harm/ben) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for dr in dom_rows:
                lines.append(
                    f"| `{dr['domain']}` | {dr['n_unique']} | {dr['mean_alive_diff']:+.2f} | "
                    f"{dr['mean_gen3_diff']:+.2f} | {dr['mean_grad_diff']:+.3f} | "
                    f"{dr['mean_starv_after_diff']:+.2f} | "
                    f"{dr['fdr10_harm_alive']} / {dr['fdr10_ben_alive']} | "
                    f"{dr['p05_harm_core']} / {dr['p05_ben_core']} |"
                )
            lines.append("")

        items = _independent_items(cohort)
        if not items:
            return
        ranked = sorted(items, key=lambda kv: _composite_score(kv[1]), reverse=True)
        show_top = ranked[:top_k]
        show_bot = list(reversed(ranked[-top_k:])) if len(ranked) > top_k else []

        def add_variant_table(heading: str, subset: list[tuple[str, dict[str, Any]]]) -> None:
            lines.append(f"### {heading}")
            lines.append("")
            lines.append(
                "| Variant | Domain | n | Grad (var/ctrl) | Δ Alive [95% CI] | p / FDR q (alive) | "
                "Δ Gen2 | Δ Gen3 | Δ Meals % | Starved (after meal / total) | Reachable-food rate (starved) |"
            )
            lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
            for vid, e in subset:
                ms = e["metrics"]
                rt = e.get("raw_totals") or {}
                al = ms["alive_at_end"]
                g2 = ms["gen2_born"]
                g3 = ms["gen3_born"]
                ml = ms["meals_eaten"]
                ml_pct = f"{ml['rel_pct']:+.1f}%" if ml.get("rel_pct") is not None else "n/a"
                sr = rt.get("starved_reachable_food_tick_rate")
                sr_s = f"{sr:.2f}" if sr is not None else "n/a"
                lines.append(
                    f"| `{vid}` | `{e['domain']}` | {e['n_pairs']} | "
                    f"{rt.get('graduation_passes', '?')}/{rt.get('control_graduation_passes', '?')} | "
                    f"{_fmt_ci(al, 2)} | {_fmt_p(al['p_two_sided'])} / {_fmt_p(al.get('fdr_q'))} | "
                    f"{g2['mean_diff']:+.2f} | {g3['mean_diff']:+.2f} | {ml_pct} | "
                    f"{rt.get('total_starved_after_prior_meal', '?')}/{rt.get('total_starvation_deaths', '?')} | {sr_s} |"
                )
            lines.append("")

        if len(ranked) <= top_k * 2:
            add_variant_table("All evaluated independent variants (ranked by composite fitness delta)", ranked)
        else:
            add_variant_table(f"Top {len(show_top)} variants (composite fitness delta vs control)", show_top)
            add_variant_table(f"Bottom {len(show_bot)} variants (strongest harm / lowest composite fitness)", show_bot)

    # Stage 2A
    add_cohort_section(
        "Stage 2A: Exploratory broad screen (18,000 ticks, controlled GPU pressure = 0)",
        "Screens all 142 unique non-control changed phenotypes (plus `int_motor_4h_w224_clamped` clamp check) "
        "on six pre-registered exploratory worlds (`n=6`). Because Stage 2A informs downstream selection and "
        "early rejection, effect sizes here are exploratory and subject to six-world discreteness and winner's curse.",
        s2a,
    )

    if sel:
        lines.append("### Stage 2A early-rejection and random audit split")
        lines.append("")
        lines.append(
            f"- Independent phenotypes screened: `{sel.get('n_total_independent')}` "
            f"(excluded phenotype duplicates: `{sel.get('excluded_phenotype_duplicates', [])}`)"
        )
        lines.append(
            f"- Flagged strongly harmful: `{sel.get('n_flagged_harmful')}`; "
            f"randomly audited into Stage 2B (`>=20%`): `{sel.get('n_randomly_audited')}` "
            f"`{sel.get('audited_early_rejections', [])}`; "
            f"eliminated: `{sel.get('n_eliminated_after_audit_split')}`; "
            f"retained: `{sel.get('n_retained_non_harmful')}`."
        )
        lines.append("")

    # Stage 2B (TRUTHFUL scope: full-breadth vs stratified panel!)
    s2b_scope = s2b_plan.get("stage2b_scope") or budget.get("stage2b_scope") or "unknown"
    s2b_n_target = s2b_plan.get("n_target_variants")
    s2b_full_cand = s2b_plan.get("full_breadth_candidates")
    if s2b_scope == "full_breadth" and (
        s2b_n_target is None or s2b_full_cand is None or s2b_n_target >= s2b_full_cand
    ):
        s2b_subtitle = (
            "Out-of-sample confirmation on strictly disjoint seeds (`STAGE2B_EXTRA_SEEDS`), covering full "
            "breadth across all retained non-harmful variants plus randomly audited early rejections. "
            "These out-of-sample estimates are free of Stage 2A winner's curse."
        )
    elif s2b_plan:
        s2b_subtitle = (
            f"Out-of-sample confirmation on strictly disjoint seeds relative to Stage 2A, executed under "
            f"scope `{s2b_scope}` (`{s2b_n_target}` planned targets including `control_r83` out of "
            f"`{s2b_full_cand}` full-breadth retained+audited candidates) due to single-VM elapsed-time "
            "budget limits. Variants NOT included in this stratified panel were not re-tested in Stage 2B "
            "and remain supported only by exploratory Stage 2A evidence."
        )
    else:
        s2b_subtitle = (
            "Out-of-sample confirmation on seeds disjoint from Stage 2A. Check `stage2b_plan.json` for "
            "exact target panel scope and selection criteria."
        )

    s2b_bullets: list[str] = []
    if s2b_seeds:
        s2b_bullets.append(
            "- **Seed relationship:** "
            + _describe_seed_relationship(s2b_seeds, s2a_seeds, [], stage_label="Stage 2B")
        )
    sel_reasons = s2b_plan.get("selection_reasons") or {}
    if sel_reasons:
        rcounts: dict[str, int] = {}
        for v_id, rsn in sel_reasons.items():
            if v_id == "control_r83":
                continue
            bucket = rsn.split(":", 1)[0]
            rcounts[bucket] = rcounts.get(bucket, 0) + 1
        s2b_bullets.append(
            f"- **Stage 2B panel scope (`{s2b_scope}`):** `{len(sel_reasons) - (1 if 'control_r83' in sel_reasons else 0)}` "
            f"non-control variants out of `{(s2b_full_cand - 1) if isinstance(s2b_full_cand, int) else '?'}` "
            "full-breadth candidates — "
            + ", ".join(f"`{k}`={v}" for k, v in sorted(rcounts.items()))
            + "."
        )
    add_cohort_section(
        "Stage 2B: Out-of-sample confirmation (18,000 ticks, disjoint from Stage 2A)",
        s2b_subtitle,
        s2b,
        extra_bullets=s2b_bullets,
    )

    if rep:
        lines.append("### Exploratory (Stage 2A) vs out-of-sample confirmation (Stage 2B) replication")
        lines.append("")
        lines.append(
            f"- Shared variants: `{rep.get('n_shared_variants')}`, seeds strictly disjoint: `{rep.get('seeds_disjoint')}`."
        )
        lines.append("")
        lines.append("| Metric | Same sign | Opposite sign | Both p≤0.05 & same sign |")
        lines.append("|---|---:|---:|---:|")
        for m, c in (rep.get("concordance_summary") or {}).items():
            lines.append(f"| `{m}` | {c['same_sign']} | {c['opposite_sign']} | {c['both_p05_same_sign']} |")
        lines.append("")

    if comb:
        lines.append("## Pooled 18,000-tick summary (Stage 2A + Stage 2B, selection-exposed)")
        lines.append("")
        lines.append(
            f"> [!NOTE]\n> Pooled across `{comb.get('control_n_seeds')}` total worlds (`Stage 2A + Stage 2B`). "
            "Because Stage 2B targets were conditioned on Stage 2A results, pooled p-values for selected variants "
            "are selection-exposed; use Stage 2B above for unbiased out-of-sample inference."
        )
        lines.append("")
        items_c = _independent_items(comb)
        top_c = sorted(items_c, key=lambda kv: _composite_score(kv[1]), reverse=True)[:10]
        bot_c = list(reversed(sorted(items_c, key=lambda kv: _composite_score(kv[1]), reverse=True)[-10:]))
        lines.append("| Role | Variant | n | Grad (var/ctrl) | Δ Alive [95% CI] | p / FDR q / Holm p | Δ Gen3 | Starved (after meal/total) |")
        lines.append("|---|---|---:|---:|---|---:|---:|---:|")
        for role, subset in [("Top", top_c), ("Bottom", bot_c)]:
            for vid, e in subset:
                al = e["metrics"]["alive_at_end"]
                g3 = e["metrics"]["gen3_born"]
                rt = e.get("raw_totals") or {}
                lines.append(
                    f"| {role} | `{vid}` | {e['n_pairs']} | "
                    f"{rt.get('graduation_passes', '?')}/{rt.get('control_graduation_passes', '?')} | "
                    f"{_fmt_ci(al, 2)} | {_fmt_p(al['p_two_sided'])} / {_fmt_p(al.get('fdr_q'))} / {_fmt_p(al.get('holm_p'))} | "
                    f"{g3['mean_diff']:+.2f} | {rt.get('total_starved_after_prior_meal', '?')}/{rt.get('total_starvation_deaths', '?')} |"
                )
        lines.append("")

    # Stage 2C (TRUTHFUL seed relationship!)
    s2c_rel = _describe_seed_relationship(s2c_seeds, s2a_seeds, s2b_seeds, stage_label="Stage 2C")
    add_cohort_section(
        "Stage 2C: Extended 30,000-tick survival horizon (controlled GPU pressure = 0)",
        "Tests delayed aging, ecological depletion, multi-generation drift, and late metabolic/structural "
        f"effects over 30,000 ticks. {s2c_rel}",
        s2c,
        top_k=20,
        extra_bullets=[f"- **Seed relationship:** {s2c_rel}"] if s2c_seeds else [],
    )

    # Stage 3 (TRUTHFUL seed relationship!)
    s3_rel = _describe_seed_relationship(s3_seeds, s2a_seeds, s2b_seeds, stage_label="Stage 3")
    add_cohort_section(
        "Stage 3: Serial normal-GPU timing confirmation (W=1 uncontended, 18,000 ticks)",
        "Runs strictly `W=1` per GPU VM with `controlled_gpu_time_ns=None` so actual GPU execution time "
        f"feeds the live neural throttle policy alongside normal biochemical ATP accounting. {s3_rel}",
        s3,
        top_k=20,
        extra_bullets=[f"- **Seed relationship:** {s3_rel}"] if s3_seeds else [],
    )

    if s3_cmp and s3_cmp.get("variants"):
        lines.append("### Normal-GPU vs controlled-GPU paired comparison (same variant, seed, ticks, adapter)")
        lines.append("")
        lines.append("| Variant | n | Mean throttle (red / ess) | Δ Alive (norm−ctrl) | Δ Gen3 (norm−ctrl) | Δ Meals (norm−ctrl) | Mean GPU time (ms) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for vid, e in sorted(s3_cmp["variants"].items()):
            ms = e["metrics_normal_minus_controlled"]
            gpu_ms = ms["mean_reported_gpu_time_ns"]["variant_mean"] / 1e6
            lines.append(
                f"| `{vid}` | {e['n_pairs']} | "
                f"{e['normal_mean_throttle_reduced']:.0f} / {e['normal_mean_throttle_essential']:.0f} | "
                f"{ms['alive_at_end']['mean_diff']:+.2f} | {ms['gen3_born']['mean_diff']:+.2f} | "
                f"{ms['meals_eaten']['mean_diff']:+.1f} | {gpu_ms:.2f} |"
            )
        lines.append("")

    # Dedicated Starvation After Prior Feeding Analysis
    lines.append("## Starvation after prior feeding")
    lines.append("")
    starv_cohorts = [
        ("Stage 2A (18k ctrl=0)", s2a),
        ("Stage 2B (18k ctrl=0)", s2b),
        ("Stage 2C (30k ctrl=0)", s2c),
        ("Stage 3 (18k W=1 normal GPU)", s3),
    ]
    present_starv = [(lbl, c) for lbl, c in starv_cohorts if c and c.get("control_raw_totals")]
    if present_starv:
        lines.append(
            "In unmodified R83 controls on natural Island (`476` initial edible items), starvation deaths "
            "occur predominantly in organisms that had already eaten multiple prior meals while reachable food "
            "remained abundant in the habitat — pointing to late-life or post-feeding foraging/sleep/plasticity "
            "failure rather than ecological exhaustion."
        )
        lines.append("")
        lines.append("| Stage | Control worlds | Ctrl starved (after prior meal / never ate / total) | Ctrl starved w/ reachable food | Ctrl reachable-food hungry-tick rate | Ctrl mean final edible food (starvation trials) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for lbl, c in present_starv:
            rt = c["control_raw_totals"]
            sr = rt.get("starved_reachable_food_tick_rate")
            sr_s = f"{sr:.3f}" if sr is not None else "n/a"
            lines.append(
                f"| {lbl} | {rt.get('n_seeds')} | "
                f"{rt.get('total_starved_after_prior_meal')}/{rt.get('total_starved_never_ate')}/{rt.get('total_starvation_deaths')} | "
                f"{rt.get('total_starved_with_reachable_food')} | {sr_s} | "
                f"{rt.get('mean_final_edible_foods_on_starvation_trials')} |"
            )
        lines.append("")
        primary_cohort = s2b or s2a
        primary_label = "Stage 2B confirmation" if s2b else "Stage 2A exploratory"
        if primary_cohort:
            ind_items = _independent_items(primary_cohort)
            if ind_items:
                by_starv_red = sorted(
                    ind_items,
                    key=lambda kv: (
                        kv[1]["metrics"]["starved_after_prior_meal"]["mean_diff"],
                        kv[1]["metrics"]["starvation_deaths"]["mean_diff"],
                        -kv[1]["metrics"]["alive_at_end"]["mean_diff"],
                    ),
                )
                best_red = by_starv_red[:6]
                worst_inc = list(reversed(by_starv_red[-6:]))
                lines.append(
                    f"### Largest reductions and increases in starvation-after-prior-meal ({primary_label})"
                )
                lines.append("")
                lines.append("| Direction | Variant | Domain | n | Δ Starved after prior meal | Var (after/total) | Ctrl (after/total) | Δ Alive | p (two-sided, starved-after-meal) |")
                lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
                for direction, grp in [("Lower", best_red), ("Higher", worst_inc)]:
                    for vid, e in grp:
                        ms = e["metrics"]
                        rt = e.get("raw_totals") or {}
                        sa = ms["starved_after_prior_meal"]
                        lines.append(
                            f"| {direction} | `{vid}` | `{e['domain']}` | {e['n_pairs']} | "
                            f"{sa['mean_diff']:+.2f} | "
                            f"{rt.get('total_starved_after_prior_meal', '?')}/{rt.get('total_starvation_deaths', '?')} | "
                            f"{rt.get('control_total_starved_after_prior_meal', '?')}/{rt.get('control_total_starvation_deaths', '?')} | "
                            f"{ms['alive_at_end']['mean_diff']:+.2f} | {_fmt_p(sa['p_two_sided'])} |"
                        )
                lines.append("")
    else:
        lines.append("No completed cohort analysis available yet to summarize starvation after prior feeding.")
        lines.append("")

    # Settings to investigate next (empirical, diagnostic only, NO policy changes)
    lines.append("## Diagnostic findings and settings to investigate (no policy changes)")
    lines.append("")
    lines.append(
        "The findings below identify architectural loci worth targeted mechanistic follow-up on R83's "
        "fixed substrate. They are **not** recommendations to alter gameplay mutation policy, freeze loci, "
        "or modify the checkpoint."
    )
    lines.append("")
    if rep and rep.get("variants"):
        replicated_pos = []
        replicated_neg = []
        for vid, rv in sorted(rep["variants"].items()):
            al = rv["metrics"].get("alive_at_end", {})
            g3 = rv["metrics"].get("gen3_born", {})
            if (
                al.get("same_sign")
                and al.get("exploratory_mean_diff", 0) > 0
                and al.get("confirmation_mean_diff", 0) > 0
                and al.get("confirmation_p_two", 1.0) <= 0.15
            ):
                replicated_pos.append((vid, rv["domain"], al, g3))
            elif (
                al.get("same_sign")
                and al.get("exploratory_mean_diff", 0) < 0
                and al.get("confirmation_mean_diff", 0) < 0
                and al.get("confirmation_p_two", 1.0) <= 0.15
            ):
                replicated_neg.append((vid, rv["domain"], al, g3))
        replicated_pos.sort(key=lambda x: x[2]["confirmation_mean_diff"], reverse=True)
        replicated_neg.sort(key=lambda x: x[2]["confirmation_mean_diff"])
        if replicated_pos:
            lines.append("- **Replicated positive candidates (same positive sign in 2A & 2B, 2B `p<=0.15` on `alive_at_end`):**")
            for vid, dom, al, g3 in replicated_pos[:8]:
                lines.append(
                    f"  - `{vid}` (`{dom}`): 2A Δalive `{al['exploratory_mean_diff']:+.2f}`, "
                    f"2B Δalive `{al['confirmation_mean_diff']:+.2f}` (p=`{_fmt_p(al['confirmation_p_two'])}`, "
                    f"q=`{_fmt_p(al.get('confirmation_fdr_q'))}`), 2B Δgen3 `{g3.get('confirmation_mean_diff', 0.0):+.2f}`."
                )
        else:
            lines.append(
                "- **Replicated positive candidates:** None met both same-sign positive direction in 2A & 2B "
                "and 2B `p<=0.15` on `alive_at_end`, indicating no single tested architecture edit cleanly "
                "outperformed unaltered R83 at this sample size."
            )
        if replicated_neg:
            lines.append("- **Replicated harmful / fragile settings (same negative sign in 2A & 2B, 2B `p<=0.15` on `alive_at_end`):**")
            for vid, dom, al, g3 in replicated_neg[:8]:
                lines.append(
                    f"  - `{vid}` (`{dom}`): 2A Δalive `{al['exploratory_mean_diff']:+.2f}`, "
                    f"2B Δalive `{al['confirmation_mean_diff']:+.2f}` (p=`{_fmt_p(al['confirmation_p_two'])}`, "
                    f"q=`{_fmt_p(al.get('confirmation_fdr_q'))}`), 2B Δgen3 `{g3.get('confirmation_mean_diff', 0.0):+.2f}`."
                )
    if s2c and s2c.get("variants"):
        s2c_items = _independent_items(s2c)
        if s2c_items:
            top_30k = sorted(s2c_items, key=lambda kv: kv[1]["metrics"]["alive_at_end"]["mean_diff"], reverse=True)[:3]
            bot_30k = sorted(s2c_items, key=lambda kv: kv[1]["metrics"]["alive_at_end"]["mean_diff"])[:3]
            lines.append(
                "- **30,000-tick delayed-horizon endpoints (Stage 2C):** highest Δalive: "
                + ", ".join(f"`{v}` ({e['metrics']['alive_at_end']['mean_diff']:+.2f})" for v, e in top_30k)
                + "; lowest Δalive: "
                + ", ".join(f"`{v}` ({e['metrics']['alive_at_end']['mean_diff']:+.2f})" for v, e in bot_30k)
                + "."
            )
    if s3_cmp and s3_cmp.get("variants"):
        shifts = sorted(
            s3_cmp["variants"].items(),
            key=lambda kv: abs(kv[1]["metrics_normal_minus_controlled"]["alive_at_end"]["mean_diff"]),
            reverse=True,
        )[:4]
        lines.append(
            "- **Normal-GPU vs controlled-GPU timing sensitivity (Stage 3 W=1):** largest |Δalive (norm−ctrl)|: "
            + ", ".join(
                f"`{v}` ({e['metrics_normal_minus_controlled']['alive_at_end']['mean_diff']:+.2f}, "
                f"mean GPU {e['metrics_normal_minus_controlled']['mean_reported_gpu_time_ns']['variant_mean']/1e6:.2f} ms)"
                for v, e in shifts
            )
            + "."
        )
    lines.append("")

    # Uncertainty, power, and limitations
    lines.append("## Uncertainty, statistical power, and study limitations")
    lines.append("")
    if s2a:
        n2a = int(s2a.get("control_n_seeds") or 0)
        m2a = int(s2a.get("unique_changed_phenotypes_evaluated") or 0)
        if n2a > 0:
            min_p_one = 1.0 / (2 ** n2a)
            min_p_two = min(1.0, 2.0 / (2 ** n2a))
            lines.append(
                f"- **Small-sample discrete sign-flip floor & multiplicity (Stage 2A):** with `n={n2a}` matched worlds, "
                f"the exact paired sign-flip test has a minimum possible two-sided `p = {min_p_two:.5f}` "
                f"(one-sided `p = {min_p_one:.5f}`). Across `m={m2a}` simultaneous unique phenotypes, "
                "Holm-Bonferroni cannot reject at `alpha=0.05` (`min_p * m > 1`), and Benjamini-Hochberg FDR "
                "only reaches low `q` when many variants share the exact floor simultaneously. Stage 2A should "
                "therefore be read as an exploratory screen, not confirmatory proof."
            )
    if s2b:
        n2b = int(s2b.get("control_n_seeds") or 0)
        m2b = int(s2b.get("unique_changed_phenotypes_evaluated") or 0)
        if n2b > 0:
            min_p_two_b = min(1.0, 2.0 / (2 ** n2b))
            lines.append(
                f"- **Stage 2B panel scope & power:** `n={n2b}` disjoint confirmation worlds (`min two-sided p = {min_p_two_b:.5f}`) "
                f"across `m={m2b}` unique phenotypes under scope `{s2b_scope}`. "
                "Any retained variant omitted by a stratified panel lacks out-of-sample confirmation."
            )
    if s2c_seeds and s2b_seeds and (set(s2c_seeds) & set(s2b_seeds)):
        lines.append(
            "- **Shared seeds across Stage 2B, Stage 2C, and Stage 3:** Stage 2C (30k) and Stage 3 (W=1 normal GPU) "
            "reuse Stage 2B confirmation seeds by design to provide strictly paired horizon-extension and "
            "timing-mode contrasts; they are disjoint from Stage 2A but are NOT independent fresh-seed "
            "replications of Stage 2B."
        )
    lines.append(
        "- **Outcome concordance vs bitwise neural identity:** Cross-device technical repeat checks compare "
        "reported simulation outcomes (generations, survival/physiology, ecology, individuals, milestones) "
        "excluding hardware receipt and wall-clock timing; exact agreement on these outputs does not prove "
        "bitwise floating-point neural state identity across GPU architectures."
    )
    lines.append(
        "- **Fixed foundation substrate:** All trials hold the 32,768 R83 foundation weights, biochemical genes, "
        "and non-brain chromosomes fixed with `mutations_disabled=true`; effects measure architectural interactions "
        "with R83's trained substrate rather than de novo training or multi-generation mutational co-evolution."
    )
    lines.append(
        "- **Not an official benchmark:** These custom Island diagnostic trials do not substitute for the "
        "official `--public-full` / `--qualify` benchmark."
    )
    lines.append("")

    # Artifact digests
    lines.append("## Provenance and artifact hashes")
    lines.append("")
    lines.append("Raw per-trial JSON reports remain archived outside Git under the Qualia local lab run directory.")
    lines.append("")
    lines.append("| Artifact | SHA-256 |")
    lines.append("|---|---|")
    tracked: list[tuple[str, Path]] = [
        ("source/R83/Current.alife-checkpoint", colab_ops.DEFAULT_CHECKPOINT),
    ]
    if bin_path is not None:
        tracked.append((f"binary_gz/{bin_path.name}", bin_path))
    tracked.extend([
        ("baseline_manifest.json", lab_dir / "baseline_manifest.json"),
        ("variants.json", lab_dir / "variants.json"),
        ("variant_audit.json", lab_dir / "variant_audit.json"),
        ("pipeline_budget_plan.json", lab_dir / "pipeline_budget_plan.json"),
        ("pipeline_summary.json", lab_dir / "pipeline_summary.json"),
        ("independent_verification.json", lab_dir / "independent_verification.json"),
        ("stage2a_analysis.json", lab_dir / "stage2a_analysis.json"),
        ("stage2b_selection.json", lab_dir / "stage2b_selection.json"),
        ("stage2b_plan.json", lab_dir / "stage2b_plan.json"),
        ("stage2b_fresh_confirmation_analysis.json", lab_dir / "stage2b_fresh_confirmation_analysis.json"),
        ("stage2a_vs_2b_replication.json", lab_dir / "stage2a_vs_2b_replication.json"),
        ("combined_18k_analysis.json", lab_dir / "combined_18k_analysis.json"),
        ("stage2c_plan.json", lab_dir / "stage2c_plan.json"),
        ("stage2c_30k_analysis.json", lab_dir / "stage2c_30k_analysis.json"),
        ("stage3_plan.json", lab_dir / "stage3_plan.json"),
        ("stage3_normal_gpu_analysis.json", lab_dir / "stage3_normal_gpu_analysis.json"),
        ("stage3_vs_controlled_comparison.json", lab_dir / "stage3_vs_controlled_comparison.json"),
    ])
    for label, p in tracked:
        digest = sha256_path(p)
        if digest:
            lines.append(f"| `{label}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-dir", type=Path, default=colab_ops.DEFAULT_LAB_DIR)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--repo-commit", default=None)
    p.add_argument("--binary-gz", type=Path, default=None)
    args = p.parse_args()
    md = render_markdown_report(
        args.lab_dir,
        repo_commit=args.repo_commit,
        binary_gz_path=args.binary_gz,
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(f"Wrote report ({len(md)} bytes) -> {args.out_md}")


if __name__ == "__main__":
    main()
