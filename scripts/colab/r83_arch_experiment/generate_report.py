"""Generate durable, scientifically rigorous Markdown and JSON results reports
for the R83 Standard2048 brain-architecture mutation experiment.

Separates:
  - Exploratory screen (Stage 2A, seeds 1..6)
  - Unbiased fresh-seed confirmation (Stage 2B, disjoint seeds)
  - Pooled 18k summary (explicitly marked selection-exposed / combined)
  - Extended 30k survival horizon (Stage 2C)
  - Serial W=1 normal GPU timing confirmation vs controlled GPU timing (Stage 3)
  - Cross-device technical repeats and clamp-equivalence phenotype duplicates
    (never double-counted as independent worlds or independent FDR tests)
"""

from __future__ import annotations

import argparse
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
            "fdr10_harm_alive": fdr_harm_alive,
            "fdr10_ben_alive": fdr_ben_alive,
            "p05_harm_core": p05_harm_any,
            "p05_ben_core": p05_ben_any,
        })
    return out


def render_markdown_report(lab_dir: Path, *, repo_commit: str | None = None) -> str:
    meta = _load_json(lab_dir / "experiment_meta.json") or {}
    baseline = _load_json(lab_dir / "baseline_manifest.json") or {}
    audit = _load_json(lab_dir / "variant_audit.json") or {}
    pipe = _load_json(lab_dir / "pipeline_summary.json") or {}
    s2a = _load_json(lab_dir / "stage2a_analysis.json")
    sel = _load_json(lab_dir / "stage2b_selection.json")
    s2b = _load_json(lab_dir / "stage2b_fresh_confirmation_analysis.json")
    rep = _load_json(lab_dir / "stage2a_vs_2b_replication.json")
    comb = _load_json(lab_dir / "combined_18k_analysis.json")
    s2c = _load_json(lab_dir / "stage2c_30k_analysis.json")
    s3 = _load_json(lab_dir / "stage3_normal_gpu_analysis.json")
    s3_cmp = _load_json(lab_dir / "stage3_vs_controlled_comparison.json")

    cal_files = sorted((lab_dir / "calibration").glob("calibration_*.json")) if (lab_dir / "calibration").exists() else []
    cals = [c for p in cal_files if (c := _load_json(p)) is not None and p.name != "calibration_summary.json"]

    lines: list[str] = []
    lines.append("# R83 Standard2048 brain architecture mutation experiment")
    lines.append("")
    lines.append(
        "This record reports controlled, multi-stage Island survival trials across the audited "
        "Standard2048 brain-architecture genes and inherited wiring circuits on the unchanged R83 "
        "foundation checkpoint (`1871203b747df2f4fe891c55c27fbf51d87dbb3f13afd50768e14440f98011d4`). "
        "These are custom diagnostic survival trials on fresh seeds; they do **not** establish "
        "official [survival benchmark](n2048-survival.md) scores, deployment qualification, gene "
        "freezes, or policy changes. No checkpoint weights were trained or modified."
    )
    lines.append("")

    # Status banner
    all_done = bool(pipe.get("all_stages_complete_and_validated"))
    phase = pipe.get("phase", "in_progress")
    lines.append("## Study status and scope")
    lines.append("")
    lines.append(f"- **Run ID:** `{meta.get('run_id', lab_dir.name)}`")
    lines.append(f"- **Pipeline state:** `{phase}` (`all_stages_complete_and_validated={all_done}`)")
    if repo_commit:
        lines.append(f"- **Harness commit:** `{repo_commit}`")
    lines.append(f"- **Source checkpoint SHA-256:** `{baseline.get('checkpoint_sha256', analyze.EXPECTED_R83_SHA256)}`")
    lines.append(
        "- **Cohort contract:** Island (`nursery-grove-v5`), 4 juvenile founders, natural supplies "
        "(476 initial edible items, natural regrowth), ordinary lifetime learning and biochemical ATP, "
        "`mutations_disabled=true` (zero offspring mutations verified), default hatch limit `24`, "
        "no audio, no semantic prior, no teacher."
    )
    if audit:
        status_counts: dict[str, int] = {}
        for row in audit.get("variants", []):
            status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        lines.append(
            f"- **Pre-registered variant audit ({audit.get('total', 0)} specs):** "
            + ", ".join(f"`{k}`={v}" for k, v in sorted(status_counts.items()))
            + ". Two nominal motor variants (`int_motor_4h_w56` and `int_motor_4h_w224_clamped`) "
            "collapse to the exact same realized `phenotype_hash` because 4 motor heads clamp width "
            "224 to 56 across the 224-site planning area; `int_motor_4h_w224_clamped` is preserved "
            "as a clamp-equivalence check and excluded from independent evidence counts and FDR/Holm "
            "multiple-comparison families (`m = 142` unique changed phenotypes)."
        )
    lines.append("")

    # Hardware calibration & cross-device concordance
    if cals:
        lines.append("## Hardware calibration and determinism")
        lines.append("")
        lines.append("| Adapter | vCPU / RAM | Controlled 6k W=1 (tps) | Normal-GPU 6k W=1 (tps, throttled) | Best deterministic W | 6k-derived 18k jobs/hr |")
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
    def add_cohort_section(title: str, subtitle: str, cohort: dict[str, Any] | None, *, top_k: int = 12) -> None:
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
            f"vs `{cohort.get('control_n_seeds')}` independent control seeds `{cohort.get('control_seeds')}`."
        )
        lines.append(
            f"- **Integrity:** `valid_trials={cohort.get('total_trials_loaded')}`, "
            f"`runtime_errors={cohort.get('runtime_error_count')}`, "
            f"`partial_truncated={cohort.get('partial_truncated_count')}`, "
            f"`invalid_files={cohort.get('invalid_file_count')}`, "
            f"`unpaired={cohort.get('unpaired_variant_trial_count')}`, "
            f"`premature_reproductive_drive={cohort.get('premature_reproductive_drive_count')}`, "
            f"`offspring_mutation_violations={cohort.get('offspring_mutation_violation_count')}`."
        )
        conc = cohort.get("cross_device_control_concordance") or []
        if conc:
            n_exact = sum(1 for x in conc if x.get("outcomes_match_exactly"))
            lines.append(
                f"- **Cross-device technical repeats (excluded from independent world counts):** "
                f"`{n_exact}/{len(conc)}` shared control seeds matched identically across devices; "
                f"`{cohort.get('cross_device_technical_repeat_count', 0)}` non-control technical repeat pairs."
            )
        peq = cohort.get("phenotype_equivalence_checks") or []
        for chk in peq:
            lines.append(
                f"- **Clamp-equivalence check:** `{chk['duplicate_variant_id']}` vs `{chk['canonical_variant_id']}` "
                f"matched `{chk['exact_matches_shared_seeds']}/{len(chk['shared_seeds'])}` shared seeds identically "
                "(excluded from independent FDR/Holm)."
            )
        if ctrl_raw:
            sr_rate = ctrl_raw.get("starved_reachable_food_tick_rate")
            sr_txt = f"{sr_rate:.3f}" if sr_rate is not None else "n/a"
            lines.append(
                f"- **Control baseline raw totals ({ctrl_raw.get('n_seeds')} seeds):** "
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

        # Domain overview table
        dom_rows = _domain_summary_rows(cohort)
        if len(dom_rows) > 1:
            lines.append("### By functional domain")
            lines.append("")
            lines.append("| Domain | Unique variants | Mean Δ alive | Mean Δ gen3 | Mean Δ grad | Alive FDR≤0.10 (harm/ben) | Any core p≤0.05 (harm/ben) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for dr in dom_rows:
                lines.append(
                    f"| `{dr['domain']}` | {dr['n_unique']} | {dr['mean_alive_diff']:+.2f} | "
                    f"{dr['mean_gen3_diff']:+.2f} | {dr['mean_grad_diff']:+.3f} | "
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

    add_cohort_section(
        "Stage 2A: Exploratory broad screen (18,000 ticks, controlled GPU pressure = 0)",
        "All 142 unique non-control changed phenotypes (plus `int_motor_4h_w224_clamped` clamp check) "
        "on six pre-registered exploratory seeds. Because Stage 2A informs early rejection, treat "
        "effect sizes here as exploratory and verify on disjoint fresh seeds in Stage 2B.",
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

    add_cohort_section(
        "Stage 2B: Unbiased fresh-seed confirmation (18,000 ticks, disjoint seeds)",
        "Out-of-sample confirmation on strictly disjoint seeds (`STAGE2B_EXTRA_SEEDS`), keeping full "
        "breadth across all retained variants plus randomly audited early rejections. These estimates "
        "are free of Stage 2A winner's curse / selection bias.",
        s2b,
    )

    if rep:
        lines.append("### Exploratory (Stage 2A) vs fresh confirmation (Stage 2B) replication")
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
            f"> [!NOTE]\n> Pooled across `{comb.get('control_n_seeds')}` total seeds (`Stage 2A + Stage 2B`). "
            "Use Stage 2B above for unbiased out-of-sample inference on selected candidates."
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

    add_cohort_section(
        "Stage 2C: Extended 30,000-tick survival horizon (controlled GPU pressure = 0)",
        "Tests delayed aging, ecological depletion, multi-generation drift, and late metabolic/structural "
        "effects on fresh seeds over 30,000 ticks.",
        s2c,
        top_k=20,
    )

    add_cohort_section(
        "Stage 3: Serial normal-GPU timing confirmation (W=1 uncontended, 18,000 ticks)",
        "Runs strictly `W=1` per GPU VM with `controlled_gpu_time_ns=None` so actual GPU execution time "
        "feeds the live neural throttle policy alongside normal biochemical ATP accounting.",
        s3,
        top_k=20,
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

    # Artifact digests
    lines.append("## Provenance and artifact hashes")
    lines.append("")
    lines.append("Raw per-trial JSON reports remain archived outside Git under the Qualia local lab run directory.")
    lines.append("")
    lines.append("| Artifact | SHA-256 |")
    lines.append("|---|---|")
    tracked = [
        ("source/R83/Current.alife-checkpoint", colab_ops.DEFAULT_CHECKPOINT),
        ("baseline_manifest.json", lab_dir / "baseline_manifest.json"),
        ("variants.json", lab_dir / "variants.json"),
        ("variant_audit.json", lab_dir / "variant_audit.json"),
        ("pipeline_summary.json", lab_dir / "pipeline_summary.json"),
        ("stage2a_analysis.json", lab_dir / "stage2a_analysis.json"),
        ("stage2b_selection.json", lab_dir / "stage2b_selection.json"),
        ("stage2b_fresh_confirmation_analysis.json", lab_dir / "stage2b_fresh_confirmation_analysis.json"),
        ("stage2a_vs_2b_replication.json", lab_dir / "stage2a_vs_2b_replication.json"),
        ("combined_18k_analysis.json", lab_dir / "combined_18k_analysis.json"),
        ("stage2c_30k_analysis.json", lab_dir / "stage2c_30k_analysis.json"),
        ("stage3_normal_gpu_analysis.json", lab_dir / "stage3_normal_gpu_analysis.json"),
        ("stage3_vs_controlled_comparison.json", lab_dir / "stage3_vs_controlled_comparison.json"),
    ]
    for label, p in tracked:
        digest = sha256_path(p)
        if digest:
            lines.append(f"| `{label}` | `{digest}` |")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- All trials hold the 32,768 R83 foundation weights, biochemical genes, and non-brain chromosomes fixed; "
        "effects measure how architectural mutations interact with R83's trained substrate, not de novo training."
    )
    lines.append(
        "- Controlled stages (`controlled_gpu_time_ns=0`) isolate biological/neural architecture effects from "
        "hardware frame-time jitter while retaining real biochemical ATP accounting; Stage 3 tests real serial "
        "GPU timing throttling on focal variants only."
    )
    lines.append(
        "- Offspring mutations are disabled (`mutations_disabled=true`) to isolate the founder edit; multi-generation "
        "co-evolution with live mutation enabled requires separate follow-up experiments."
    )
    lines.append(
        "- These custom Island trials do not substitute for the official `--public-full` / `--qualify` benchmark."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lab-dir", type=Path, default=colab_ops.DEFAULT_LAB_DIR)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--repo-commit", default=None)
    args = p.parse_args()
    md = render_markdown_report(args.lab_dir, repo_commit=args.repo_commit)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(f"Wrote report ({len(md)} bytes) -> {args.out_md}")


if __name__ == "__main__":
    main()
