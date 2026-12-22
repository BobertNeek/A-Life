"""Unit tests verifying validation, resume identity checks, condition/device pairing,
partial/error tallying, statistics, and selection logic for the R83 experiment."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import catalog  # noqa: E402
import generate_report  # noqa: E402
import run_experiment  # noqa: E402


def _fake_report(
    vid: str,
    seed: int,
    *,
    edits: dict | None = None,
    alive: int = 10,
    gen2: int = 8,
    gen3: int = 4,
    meals: int = 120,
    starved: int = 1,
    failed_eat: int = 5,
    regrown: int = 40,
    final_foods: int = 380,
    lifespan: float = 12000.0,
    ticks_requested: int = 18000,
    ticks_executed: int | None = None,
    extinct_at: int | None = None,
    grad: bool = True,
    runtime_errors: list[str] | None = None,
    premature: bool = False,
    offspring_mutations: int = 0,
    controlled_gpu_time_ns: int | None = 0,
    gpu_time_bucket_nonzero: int = 0,
    adapter_name: str = "Tesla T4",
    checkpoint_sha256: str = analyze.EXPECTED_R83_SHA256,
    phenotype_hash: str | None = None,
    audit_status: str | None = None,
    starved_after_meal: bool = False,
) -> dict:
    if ticks_executed is None:
        ticks_executed = extinct_at if extinct_at is not None else ticks_requested
    audit_obj = None
    if phenotype_hash is not None or audit_status is not None:
        audit_obj = {
            "status": audit_status or "expressed_changed",
            "clamps": ["motor_head_width clamped"] if audit_status == "clamped_expressed" else [],
            "realized": {"phenotype_hash": phenotype_hash} if phenotype_hash is not None else None,
        }
    return {
        "schema": "alife.r83_arch_mutation_experiment.v1",
        "schema_version": 1,
        "variant_id": vid,
        "domain": "test",
        "group": "single_locus",
        "edits": edits if edits is not None else {},
        "audit": audit_obj,
        "gpu_telemetry": {
            "controlled_gpu_time_ns": controlled_gpu_time_ns,
            "normal_gpu_timing": controlled_gpu_time_ns is None,
            "organism_decision_ticks": 1000,
            "throttle_full_count": 1000,
            "throttle_reduced_count": 0,
            "throttle_essential_only_count": 0,
            "gpu_time_bucket_nonzero_count": gpu_time_bucket_nonzero,
            "atp_bucket_nonzero_count": 0,
            "heap_bucket_nonzero_count": 0,
            "mean_reported_gpu_time_ns": 0.0 if controlled_gpu_time_ns == 0 else 2500000.0,
            "max_reported_gpu_time_ns": 0 if controlled_gpu_time_ns == 0 else 5000000,
            "mean_microsteps": 3.0,
            "mean_atp_before": 0.9,
            "min_atp_before": 0.5,
            "mean_atp_debit": 0.002,
            "total_learning_updates": 1000,
            "total_topology_updates": 100,
            "ticks_per_second": 30.0,
        },
        "milestones": [
            {
                "tick": 6000,
                "alive_total": max(alive // 2, 0),
                "gen2_born": gen2 // 2,
                "gen3_born": 0,
                "meals_eaten": meals // 2,
                "starvation_deaths": starved,
                "final_edible_foods": final_foods + 30,
            }
        ],
        "survivor": {
            "checkpoint_sha256": checkpoint_sha256,
            "hardware": {"adapter_name": adapter_name},
            "habitat": "island",
            "founders_requested": 4,
            "adult_founders": False,
            "natural_supplies": True,
            "mutations_disabled": True,
            "effective_hatch_limit": 24,
            "seed": seed,
            "ticks_requested": ticks_requested,
            "ticks_executed": ticks_executed,
            "extinct_at_tick": extinct_at,
            "elapsed_seconds": 300.0,
            "runtime_errors": runtime_errors or [],
            "graduation_passed": grad,
            "ticks_at_hatch_limit": 0,
            "generations": {
                "alive_at_end": alive if extinct_at is None else 0,
                "dead_at_end": starved,
                "gen2_born": gen2,
                "gen2_matured": max(gen2 - 1, 0),
                "gen3_born": gen3,
                "max_generation_reached": 3 if gen3 > 0 else (2 if gen2 > 0 else 1),
            },
            "survival_and_physiology": {
                "meals_eaten": meals,
                "eggs_laid": gen2 + gen3,
                "eggs_hatched": gen2 + gen3,
                "mating_events": gen2 + gen3,
                "sleep_ticks": 500,
                "mean_lifespan_ticks": lifespan,
                "median_lifespan_ticks": lifespan,
                "cause_of_death": {"starvation": starved, "old_age": 0, "injury": 0},
            },
            "ecology": {
                "initial_edible_foods": 476,
                "final_edible_foods": final_foods,
                "resources_regrown": regrown,
                "world_objects_at_end": final_foods + 20,
                "ecology_collapsed": False,
            },
            "genetic_diversity_by_generation": [
                {"generation": 1, "total_mutations": 0},
                {"generation": 2, "total_mutations": offspring_mutations},
            ],
            "individuals": {
                "1": {
                    "generation": 1,
                    "alive": alive > 0 and extinct_at is None and not starved_after_meal,
                    "starved": starved_after_meal or (starved > 0),
                    "meals": max(meals // 4, 1) if (starved_after_meal or meals > 0) else 0,
                    "first_meal_tick": 100,
                    "last_meal_tick": 17500 if (alive > 0 and extinct_at is None) else 1000,
                    "failed_eat_attempts": failed_eat,
                    "hungry_ticks": 1000,
                    "hungry_ticks_with_reachable_food": 200,
                    "ate_after_sleep": True,
                    "matured": True,
                    "premature_reproductive_drive": premature,
                }
            },
        },
    }


class TestExperimentScripts(unittest.TestCase):
    def test_catalog_unique_and_deterministic(self) -> None:
        c1 = catalog.build_catalog()
        c2 = catalog.build_catalog()
        self.assertEqual(c1, c2)
        ids = [x["id"] for x in c1]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids[0], "control_r83")

    def test_validate_trial_report_rejects_mismatches_partials_and_errors(self) -> None:
        job = {
            "variant": {"id": "v1", "edits": {"plasticity": 0.0}},
            "seed": 101,
            "ticks": 18000,
            "founders": 4,
            "mutations_disabled": True,
            "controlled_gpu_time_ns": 0,
        }
        good = _fake_report("v1", 101, edits={"plasticity": 0.0})
        self.assertEqual(analyze.validate_trial_report(good, expected_job=job), (True, "ok"))

        # Edits mismatch rejected
        bad_edits = _fake_report("v1", 101, edits={"plasticity": 0.5})
        ok, reason = analyze.validate_trial_report(bad_edits, expected_job=job)
        self.assertFalse(ok)
        self.assertIn("edits_mismatch", reason)

        # Partial truncated run without extinction rejected
        partial = _fake_report("v1", 101, edits={"plasticity": 0.0}, ticks_executed=9000, extinct_at=None)
        ok, reason = analyze.validate_trial_report(partial, expected_job=job)
        self.assertFalse(ok)
        self.assertIn("partial_truncated", reason)

        # Runtime error rejected (never valid, never death)
        errored = _fake_report("v1", 101, edits={"plasticity": 0.0}, runtime_errors=["GPU timeout"])
        ok, reason = analyze.validate_trial_report(errored, expected_job=job)
        self.assertFalse(ok)
        self.assertIn("runtime_error", reason)

        # Pressure mismatch rejected
        wrong_pressure = _fake_report("v1", 101, edits={"plasticity": 0.0}, controlled_gpu_time_ns=None)
        ok, reason = analyze.validate_trial_report(wrong_pressure, expected_job=job)
        self.assertFalse(ok)
        self.assertIn("pressure_mismatch", reason)

        # Checkpoint mismatch rejected
        wrong_ckpt = _fake_report("v1", 101, edits={"plasticity": 0.0}, checkpoint_sha256="deadbeef")
        ok, reason = analyze.validate_trial_report(wrong_ckpt, expected_job=job)
        self.assertFalse(ok)
        self.assertIn("checkpoint_mismatch", reason)

    def test_refuses_pairing_across_mixed_ticks_or_pressure_or_devices(self) -> None:
        # Mixed ticks -> ValueError
        r1 = analyze.extract_trial_metrics(_fake_report("control_r83", 1, ticks_requested=18000))
        r2 = analyze.extract_trial_metrics(_fake_report("v1", 1, ticks_requested=30000))
        with self.assertRaises(ValueError):
            analyze.analyze_paired_cohort([r1, r2])

        # Mixed GPU pressure modes -> ValueError
        p1 = analyze.extract_trial_metrics(_fake_report("control_r83", 1, controlled_gpu_time_ns=0))
        p2 = analyze.extract_trial_metrics(_fake_report("v1", 1, controlled_gpu_time_ns=None))
        with self.assertRaises(ValueError):
            analyze.analyze_paired_cohort([p1, p2])

        # Cross-device mismatch -> NOT paired when require_within_device=True
        d1 = analyze.extract_trial_metrics(_fake_report("control_r83", 1, adapter_name="Tesla T4"))
        d2 = analyze.extract_trial_metrics(_fake_report("v1", 1, adapter_name="NVIDIA L4"))
        res = analyze.analyze_paired_cohort([d1, d2], require_within_device=True)
        self.assertEqual(res["variants_evaluated"], 0)
        self.assertEqual(res["unpaired_variant_trial_count"], 1)

    def test_no_silent_skip_of_partial_corrupt_or_duplicate_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "ctrl.json").write_text(json.dumps(_fake_report("control_r83", 1)), encoding="utf-8")
            (p / "dup_ctrl.json").write_text(json.dumps(_fake_report("control_r83", 1)), encoding="utf-8")
            (p / "partial.json").write_text(
                json.dumps(_fake_report("v_part", 1, ticks_executed=4000, extinct_at=None)), encoding="utf-8"
            )
            (p / "err.json").write_text(
                json.dumps(_fake_report("v_err", 1, runtime_errors=["timeout"])), encoding="utf-8"
            )
            (p / "corrupt.json").write_text("{broken json", encoding="utf-8")

            rows, diag = analyze.load_trials_with_diagnostics([p])
            self.assertEqual(len(rows), 1)
            self.assertEqual(diag["duplicate_count"], 1)
            self.assertEqual(diag["partial_truncated_count"], 1)
            self.assertEqual(diag["runtime_error_count"], 1)
            self.assertEqual(diag["invalid_file_count"], 1)

    def test_within_device_resume_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # T4 has control + v1 on seed 1
            (p / "c_t4.json").write_text(json.dumps(_fake_report("control_r83", 1, adapter_name="Tesla T4")), encoding="utf-8")
            (p / "v1_t4.json").write_text(json.dumps(_fake_report("v1", 1, edits={"plasticity": 0.0}, adapter_name="Tesla T4")), encoding="utf-8")
            # Now running on NVIDIA L4 with v1 and v2 on seed 1:
            # v1 is already paired on T4 -> skipped!
            # v2 is NOT done -> needs L4 control + L4 v2!
            jobs = [
                run_experiment.make_job({"id": "control_r83", "domain": "control", "group": "control", "notes": "", "edits": {}}, 1, 18000, 0, [18000], "s2a_l4"),
                run_experiment.make_job({"id": "v1", "domain": "test", "group": "g", "notes": "", "edits": {"plasticity": 0.0}}, 1, 18000, 0, [18000], "s2a_l4"),
                run_experiment.make_job({"id": "v2", "domain": "test", "group": "g", "notes": "", "edits": {"plasticity": 1.0}}, 1, 18000, 0, [18000], "s2a_l4"),
            ]
            pending, _ = run_experiment.filter_pending_jobs_within_device(jobs, p, "NVIDIA L4")
            pending_ids = [j["variant"]["id"] for j in pending]
            self.assertEqual(pending_ids, ["control_r83", "v2"])

    def test_lower_is_better_and_error_tallying(self) -> None:
        seeds = [1, 2, 3, 4, 5, 6]
        rows = []
        for s in seeds:
            rows.append(analyze.extract_trial_metrics(_fake_report("control_r83", s, starved=1, failed_eat=5)))
            rows.append(
                analyze.extract_trial_metrics(
                    _fake_report("harmful_v", s, alive=0, gen2=0, gen3=0, meals=10, starved=4, failed_eat=50, lifespan=2000.0, extinct_at=3000, grad=False)
                )
            )
            rows.append(
                analyze.extract_trial_metrics(
                    _fake_report("good_v", s, alive=15, gen2=12, gen3=6, meals=180, starved=0, failed_eat=1, regrown=60)
                )
            )
        rows.append(analyze.extract_trial_metrics(_fake_report("err_v", 1, runtime_errors=["GPU timeout"])))

        res = analyze.analyze_paired_cohort(rows)
        self.assertEqual(res["runtime_error_count"], 1)
        self.assertNotIn("err_v", res["variants"])

        st_harm = res["variants"]["harmful_v"]["metrics"]["starvation_deaths"]
        self.assertEqual(st_harm["losses"], 6)
        self.assertEqual(st_harm["wins"], 0)
        self.assertAlmostEqual(st_harm["p_harm_one_sided"], 1 / 64, places=5)

        st_good = res["variants"]["good_v"]["metrics"]["starvation_deaths"]
        self.assertEqual(st_good["wins"], 6)
        self.assertEqual(st_good["losses"], 0)
        self.assertAlmostEqual(st_good["p_benefit_one_sided"], 1 / 64, places=5)

        sel = analyze.select_early_rejections(res)
        self.assertEqual(sel["n_flagged_harmful"], 1)
        self.assertIn("good_v", sel["retained_variants"])
        self.assertEqual(sel["audited_early_rejections"], ["harmful_v"])

    def test_milestone_and_io_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "ctrl.json").write_text(json.dumps(_fake_report("control_r83", 1, alive=10)), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(_fake_report("v1", 1, alive=14)), encoding="utf-8")
            rows, diag = analyze.load_trials_with_diagnostics([p])
            self.assertEqual(diag["invalid_file_count"], 0)
            ms = analyze.summarize_milestone_trajectories(rows)
            self.assertEqual(ms["v1"]["by_tick_mean_diff"]["6000"]["alive_total"], 2.0)

    def test_phenotype_duplicate_excluded_from_independent_fdr_and_checked(self) -> None:
        rows = []
        shared_hash = "PhenotypeHash([dup_motor])"
        for s in [1, 2, 3, 4]:
            rows.append(
                analyze.extract_trial_metrics(
                    _fake_report("control_r83", s, alive=10, phenotype_hash="PhenotypeHash([ctrl])", audit_status="control")
                )
            )
            rows.append(
                analyze.extract_trial_metrics(
                    _fake_report("int_motor_4h_w56", s, edits={"motor_head_width": 56}, alive=12, phenotype_hash=shared_hash, audit_status="expressed_changed")
                )
            )
            rows.append(
                analyze.extract_trial_metrics(
                    _fake_report("int_motor_4h_w224_clamped", s, edits={"motor_head_width": 224}, alive=12, phenotype_hash=shared_hash, audit_status="clamped_expressed")
                )
            )
        res = analyze.analyze_paired_cohort(rows)
        self.assertEqual(res["nominal_variants_evaluated"], 2)
        self.assertEqual(res["unique_changed_phenotypes_evaluated"], 1)
        self.assertEqual(res["phenotype_duplicate_variant_ids"], ["int_motor_4h_w224_clamped"])
        self.assertFalse(res["variants"]["int_motor_4h_w224_clamped"]["counted_as_independent_evidence"])
        self.assertIsNone(res["variants"]["int_motor_4h_w224_clamped"]["metrics"]["alive_at_end"]["fdr_q"])
        self.assertTrue(res["phenotype_equivalence_checks"][0]["all_matched_exactly"])
        sel = analyze.select_early_rejections(res)
        self.assertEqual(sel["excluded_phenotype_duplicates"], ["int_motor_4h_w224_clamped"])
        self.assertNotIn("int_motor_4h_w224_clamped", sel["retained_variants"])

    def test_cross_device_repeats_never_inflated_as_independent_worlds(self) -> None:
        rows = []
        for s in [1, 2]:
            for dev in ["Tesla T4", "NVIDIA L4"]:
                rows.append(analyze.extract_trial_metrics(_fake_report("control_r83", s, alive=10, adapter_name=dev)))
                rows.append(analyze.extract_trial_metrics(_fake_report("v1", s, alive=12, adapter_name=dev, starved_after_meal=True)))
        res = analyze.analyze_paired_cohort(rows, require_within_device=True)
        # 2 independent seeds, NOT 4!
        self.assertEqual(res["control_n_seeds"], 2)
        self.assertEqual(res["control_stats"]["alive_at_end"]["n"], 2)
        self.assertEqual(res["variants"]["v1"]["n_pairs"], 2)
        self.assertEqual(len(res["cross_device_control_concordance"]), 2)
        self.assertEqual(res["cross_device_technical_repeat_count"], 2)
        self.assertTrue(all(x["outcomes_match_exactly"] for x in res["cross_device_control_concordance"]))
        self.assertEqual(res["variants"]["v1"]["raw_totals"]["total_starved_after_prior_meal"], 2)
        self.assertAlmostEqual(res["variants"]["v1"]["raw_totals"]["starved_reachable_food_tick_rate"], 0.2, places=4)

    def test_honest_budget_and_coverage_validation(self) -> None:
        # When time is tiny (1.5h), budget MUST NOT force 4 seeds on 140 variants!
        b = run_experiment.compute_pipeline_budget(
            hrs_left=1.5,
            n_active_vms=1,
            aggregate_18k_jobs_hr=55.0,
            w1_18k_s=360.0,
            n_2b_targets=140,
        )
        self.assertEqual(b["stage2b_fresh_seeds"], 0)

        # With 3 L4s (~170 jobs/hr) and 18h left, budget cleanly fits full-breadth Stage 2B + 2C + 3!
        b3 = run_experiment.compute_pipeline_budget(
            hrs_left=18.0,
            n_active_vms=3,
            aggregate_18k_jobs_hr=170.0,
            w1_18k_s=360.0,
            n_2b_targets=135,
        )
        self.assertGreaterEqual(b3["stage2b_fresh_seeds"], 8)
        self.assertEqual(b3["stage2c_seeds"], 8)
        self.assertEqual(b3["stage3_seeds"], 8)

        # Stage coverage validation catches missing pairs and runtime errors honestly
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "c1.json").write_text(json.dumps(_fake_report("control_r83", 1)), encoding="utf-8")
            (p / "v1.json").write_text(json.dumps(_fake_report("v1", 1)), encoding="utf-8")
            cov_inc = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "v1", "v2"], expected_seeds=[1], expected_ticks=18000, expected_controlled_gpu_time_ns=0
            )
            self.assertFalse(cov_inc["complete"])
            self.assertEqual(cov_inc["missing_pair_count"], 1)
            (p / "v2.json").write_text(json.dumps(_fake_report("v2", 1)), encoding="utf-8")
            cov_ok = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "v1", "v2"], expected_seeds=[1], expected_ticks=18000, expected_controlled_gpu_time_ns=0
            )
            self.assertTrue(cov_ok["complete"])

    def test_generate_report_renders_without_inflating_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            rows = [
                analyze.extract_trial_metrics(_fake_report("control_r83", 1, alive=10, phenotype_hash="h_ctrl", audit_status="control")),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w56", 1, edits={"motor_head_width": 56}, alive=12, phenotype_hash="h_m", audit_status="expressed_changed")),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w224_clamped", 1, edits={"motor_head_width": 224}, alive=12, phenotype_hash="h_m", audit_status="clamped_expressed")),
            ]
            res = analyze.analyze_paired_cohort(rows)
            (lab / "stage2a_analysis.json").write_text(json.dumps(res), encoding="utf-8")
            (lab / "pipeline_summary.json").write_text(
                json.dumps({"phase": "pipeline_incomplete_or_partial", "all_stages_complete_and_validated": False}),
                encoding="utf-8",
            )
            md = generate_report.render_markdown_report(lab, repo_commit="abc12345")
            self.assertIn("Clamp-equivalence check", md)
            self.assertIn("`1` unique changed phenotypes (`2` nominal)", md)
            self.assertIn("pipeline_incomplete_or_partial", md)

    def test_stratified_stage2b_budget_and_selection(self) -> None:
        # 1 VM with 10.5h left cannot fit 4+ seeds across 135 variants -> switches cleanly to stratified 6-seed confirmation
        b = run_experiment.compute_pipeline_budget(
            hrs_left=10.5,
            n_active_vms=1,
            aggregate_18k_jobs_hr=62.0,
            w1_18k_s=360.0,
            n_2b_targets=135,
        )
        self.assertEqual(b["stage2b_scope"], "stratified_6seed_confirmation")
        self.assertEqual(b["stage2b_fresh_seeds"], 6)
        self.assertGreaterEqual(b["stage2b_full_breadth_variants"], 35)
        self.assertEqual(b["stage2c_seeds"], 6)
        self.assertEqual(b["stage3_seeds"], 4)


if __name__ == "__main__":
    unittest.main()
