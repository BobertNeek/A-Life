"""Unit tests verifying strict protocol validation, resume identity checks, condition/device
pairing, genuine key conflicts vs repeats/duplicates, stop_gpu_session safety, truthful
reporting, partial/failed-birth/error tallying, statistics, and selection logic for the R83
experiment."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import catalog  # noqa: E402
import colab_ops  # noqa: E402
import generate_report  # noqa: E402
import run_experiment  # noqa: E402
import verify_and_reanalyze  # noqa: E402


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
    initial_foods: int = 476,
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
    founders_requested: int = 4,
    gen1_founders: int | None = None,
    mutations_disabled: bool = True,
    foundation_weights_preserved: bool = True,
    non_brain_chromosomes_preserved: bool = True,
    inherited_template_preserved: bool = True,
) -> dict:
    if ticks_executed is None:
        ticks_executed = extinct_at if extinct_at is not None else ticks_requested
    is_ctrl = vid == "control_r83"
    if edits is None:
        edits = {} if is_ctrl else {"plasticity": 0.0}
    if audit_status is None:
        audit_status = "control" if is_ctrl else "expressed_changed"
    if phenotype_hash is None:
        phenotype_hash = (
            analyze.EXPECTED_CONTROL_PHENOTYPE_HASH
            if is_ctrl
            else f"PhenotypeHash([{vid}_{analyze.canonical_edits_json(edits)}])"
        )
    eff_gen1 = founders_requested if gen1_founders is None else gen1_founders
    eff_alive = 0 if extinct_at is not None else alive
    eff_starved = max(starved, founders_requested) if extinct_at is not None else (
        max(starved, 1) if starved_after_meal else starved
    )
    eff_dead = eff_starved
    if extinct_at is None and eff_alive + eff_dead < eff_gen1:
        eff_alive = max(eff_gen1 - eff_dead, 1)
    eff_grad = False if extinct_at is not None else grad

    # Build coherent individuals matching exact alive/dead & gen1 founder counts.
    individuals: dict[str, dict] = {}
    dead_remaining = eff_dead
    alive_remaining = eff_alive
    ind_idx = 1

    for i in range(eff_gen1):
        is_dead = dead_remaining > 0 and (extinct_at is not None or (i == 0 and starved_after_meal) or alive_remaining == 0)
        if not is_dead and dead_remaining > 0 and (eff_gen1 - i) <= dead_remaining and (eff_alive + eff_dead) == eff_gen1:
            is_dead = True
        if is_dead:
            dead_remaining -= 1
        else:
            alive_remaining = max(alive_remaining - 1, 0)
        ind_meals = max(meals // max(eff_gen1, 1), 1) if (starved_after_meal or meals > 0) else 0
        individuals[str(ind_idx)] = {
            "generation": 1,
            "birth_tick": 0,
            "death_tick": (extinct_at or max(ticks_executed - 500, 1)) if is_dead else None,
            "alive": not is_dead,
            "starved": is_dead,
            "meals": ind_meals,
            "first_meal_tick": 100 if ind_meals > 0 else None,
            "last_meal_tick": (1000 if is_dead else max(ticks_executed - 500, 100)) if ind_meals > 0 else None,
            "failed_eat_attempts": failed_eat if i == 0 else 0,
            "hungry_ticks": 1000,
            "hungry_ticks_with_reachable_food": 200,
            "slept_after_meal": True,
            "ate_after_sleep": True,
            "matured": True,
            "premature_reproductive_drive": premature if i == 0 else False,
        }
        ind_idx += 1

    # Add offspring individuals to match exact alive_at_end + dead_at_end
    extra_needed = (eff_alive + eff_dead) - len(individuals)
    g2_left = gen2
    for _ in range(max(extra_needed, 0)):
        is_dead = dead_remaining > 0
        if is_dead:
            dead_remaining -= 1
        gen_num = 2 if g2_left > 0 else 3
        if g2_left > 0:
            g2_left -= 1
        individuals[str(ind_idx)] = {
            "generation": gen_num,
            "birth_tick": 3000 if gen_num == 2 else 7000,
            "death_tick": max(ticks_executed - 300, 3100) if is_dead else None,
            "alive": not is_dead,
            "starved": is_dead,
            "meals": 5 if meals > 0 else 0,
            "first_meal_tick": 3200 if meals > 0 else None,
            "last_meal_tick": (max(ticks_executed - 400, 3200) if not is_dead else 4000) if meals > 0 else None,
            "failed_eat_attempts": 0,
            "hungry_ticks": 500,
            "hungry_ticks_with_reachable_food": 100,
            "slept_after_meal": True,
            "ate_after_sleep": True,
            "matured": True,
            "premature_reproductive_drive": False,
        }
        ind_idx += 1

    elapsed_s = max(ticks_executed / 30.0, 1.0)
    tps = ticks_executed / elapsed_s

    audit_obj = {
        "id": vid,
        "domain": "control" if is_ctrl else "test",
        "group": "control" if is_ctrl else "single_locus",
        "notes": "",
        "edits": edits,
        "status": audit_status,
        "build_error": None,
        "clamps": ["motor_head_width clamped"] if audit_status == "clamped_expressed" else [],
        "changed_fields": [] if is_ctrl else ["plasticity_enabled_recurrent_count"],
        "foundation_weights_preserved": foundation_weights_preserved,
        "non_brain_chromosomes_preserved": non_brain_chromosomes_preserved,
        "inherited_template_preserved": inherited_template_preserved,
        "realized": {
            "phenotype_hash": phenotype_hash,
            "foundation_weight_count": 32768,
            "inherited_dendritic_branches_template": 512,
            "inherited_sparse_edges_template": 12,
            "realized_dendritic_branches": 512,
            "realized_sparse_edges": 12,
            "vnext_flags": 119,
        },
    }
    return {
        "schema": "alife.r83_arch_mutation_experiment.v1",
        "schema_version": 1,
        "variant_id": vid,
        "domain": "control" if is_ctrl else "test",
        "group": "control" if is_ctrl else "single_locus",
        "edits": edits,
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
            "microstep_histogram": {"3": 1000},
            "mean_atp_before": 0.9,
            "min_atp_before": 0.5,
            "mean_atp_debit": 0.002,
            "total_learning_updates": 1000,
            "total_memory_updates": 1000,
            "total_topology_updates": 100,
            "total_rejected_actions": 0,
            "peak_logical_heap_bytes": 50000000,
            "ticks_per_second": tps,
        },
        "milestones": (
            [
                {
                    "tick": 6000,
                    "alive_total": max(eff_alive // 2, 0),
                    "gen2_born": gen2 // 2,
                    "gen3_born": 0,
                    "meals_eaten": meals // 2,
                    "starvation_deaths": eff_starved,
                    "final_edible_foods": final_foods + 30,
                }
            ]
            if ticks_executed >= 6000
            else []
        ),
        "survivor": {
            "execution_backend": "gpu_authoritative",
            "checkpoint_sha256": checkpoint_sha256,
            "policy_version": 11973,
            "sensor_profile": "GroundedTerrainVisionV1",
            "hardware": {"adapter_name": adapter_name},
            "habitat": "island",
            "founders_requested": founders_requested,
            "adult_founders": False,
            "natural_supplies": True,
            "mutations_disabled": mutations_disabled,
            "effective_hatch_limit": 24,
            "seed": seed,
            "ticks_requested": ticks_requested,
            "ticks_executed": ticks_executed,
            "extinct_at_tick": extinct_at,
            "elapsed_seconds": elapsed_s,
            "germline_v11": {
                "restored": True,
                "source": "checkpoint_live_structural_topology",
                "dendritic_branch_count": 512,
                "vnext_sparse_edge_count": 12,
                "vnext_flags": 119,
                "kv_scratchpad_enabled": True,
            },
            "runtime_errors": runtime_errors or [],
            "graduation_passed": eff_grad,
            "ticks_at_hatch_limit": 0,
            "generations": {
                "gen1_founders": eff_gen1,
                "alive_at_end": eff_alive,
                "dead_at_end": eff_dead,
                "gen2_born": gen2,
                "gen2_matured": max(gen2 - 1, 0),
                "gen3_born": gen3,
                "max_generation_reached": 3 if gen3 > 0 else (2 if gen2 > 0 else 1),
                "by_generation": [
                    {"generation": 1, "born": eff_gen1, "total_mutations": 0},
                    {"generation": 2, "born": gen2, "total_mutations": offspring_mutations},
                ],
            },
            "survival_and_physiology": {
                "meals_eaten": meals,
                "eggs_laid": gen2 + gen3,
                "eggs_hatched": gen2 + gen3,
                "mating_events": gen2 + gen3,
                "sleep_ticks": 500,
                "mean_lifespan_ticks": lifespan,
                "median_lifespan_ticks": lifespan,
                "cause_of_death": {"starvation": eff_starved, "old_age": 0, "injury": 0, "unknown": 0},
            },
            "ecology": {
                "island_supplies": {
                    "food_replenishments": 0,
                    "toy_replenishments": 0,
                },
                "initial_edible_foods": initial_foods,
                "final_edible_foods": final_foods,
                "resources_regrown": regrown,
                "world_objects_at_end": final_foods + 20,
                "ecology_collapsed": False,
            },
            "genetic_diversity_by_generation": [
                {"generation": 1, "total_mutations": 0},
                {"generation": 2, "total_mutations": offspring_mutations},
            ],
            "individuals": individuals,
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

    def test_validate_trial_report_rejects_mismatches_partials_errors_and_protocol_violations(self) -> None:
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

        # Protocol violations WITHOUT expected_job (reproduces root findings!)
        for label, mutator, expected_substr in [
            ("mutations_disabled=False", lambda d: d["survivor"].__setitem__("mutations_disabled", False), "profile_mismatch"),
            ("founders_requested=8", lambda d: d["survivor"].__setitem__("founders_requested", 8), "profile_mismatch"),
            ("foundation_weights_preserved=False", lambda d: d["audit"].__setitem__("foundation_weights_preserved", False), "audit_violation"),
            ("non_brain_chromosomes_preserved=False", lambda d: d["audit"].__setitem__("non_brain_chromosomes_preserved", False), "audit_violation"),
            ("inherited_template_preserved=False", lambda d: d["audit"].__setitem__("inherited_template_preserved", False), "audit_violation"),
            ("initial_edible_foods=500", lambda d: d["survivor"]["ecology"].__setitem__("initial_edible_foods", 500), "profile_mismatch"),
            ("food_replenishments=1", lambda d: d["survivor"]["ecology"]["island_supplies"].__setitem__("food_replenishments", 1), "profile_mismatch"),
            ("offspring_mutations=1", lambda d: d["survivor"]["genetic_diversity_by_generation"][1].__setitem__("total_mutations", 1), "mutation_violation"),
            ("failed_birth_gen1=3", lambda d: d["survivor"]["generations"].__setitem__("gen1_founders", 3), "failed_birth"),
            ("incoherent_throttle", lambda d: d["gpu_telemetry"].__setitem__("throttle_full_count", 999), "timing_mismatch"),
            ("incoherent_tps", lambda d: d["gpu_telemetry"].__setitem__("ticks_per_second", 9999.0), "timing_mismatch"),
            ("germline_not_restored", lambda d: d["survivor"]["germline_v11"].__setitem__("restored", False), "wiring_mismatch"),
            ("adult_founders=True", lambda d: d["survivor"].__setitem__("adult_founders", True), "profile_mismatch"),
        ]:
            tampered = copy.deepcopy(good)
            mutator(tampered)
            ok, reason = analyze.validate_trial_report(tampered)
            self.assertFalse(ok, f"Expected failure for {label}, got ok")
            self.assertIn(expected_substr, reason, f"Unexpected reason for {label}: {reason}")

        # Fixed unmodified genotype control check
        bad_ctrl = _fake_report("control_r83", 101)
        bad_ctrl["edits"] = {"plasticity": 0.5}
        bad_ctrl["audit"]["edits"] = {"plasticity": 0.5}
        ok, reason = analyze.validate_trial_report(bad_ctrl)
        self.assertFalse(ok)
        self.assertIn("control_violation", reason)

    def test_validate_stage_coverage_rejects_protocol_tampering_and_conflicting_duplicates(self) -> None:
        """Directly reproduces the supervisor's root findings on real-schema control + variant files."""
        ctrl_base = _fake_report("control_r83", 104729)
        var_base = _fake_report("motor_width_1", 104729, edits={"motor_head_width": 1}, alive=0, gen2=0, gen3=0, meals=0, starved=4, extinct_at=7943, grad=False)

        # Baseline clean directory passes
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "ctrl.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(var_base), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertTrue(cov["complete"])

        # 1. mutations_disabled=False -> MUST NOT be complete
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            t = copy.deepcopy(var_base)
            t["survivor"]["mutations_disabled"] = False
            (p / "ctrl.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(t), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertFalse(cov["complete"])
            self.assertEqual(cov["invalid_file_count"], 1)

        # 2. founders_requested=8 -> MUST NOT be complete
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            t = copy.deepcopy(ctrl_base)
            t["survivor"]["founders_requested"] = 8
            (p / "ctrl.json").write_text(json.dumps(t), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(var_base), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertFalse(cov["complete"])
            self.assertEqual(cov["invalid_file_count"], 1)

        # 3. audit.foundation_weights_preserved=False -> MUST NOT be complete
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            t = copy.deepcopy(var_base)
            t["audit"]["foundation_weights_preserved"] = False
            (p / "ctrl.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(t), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertFalse(cov["complete"])
            self.assertEqual(cov["invalid_file_count"], 1)

        # 4. Conflicting duplicate with meals changed -> complete MUST be False & analyze_paired_cohort MUST raise!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            dup = copy.deepcopy(ctrl_base)
            dup["survivor"]["survival_and_physiology"]["meals_eaten"] += 7
            (p / "ctrl.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "ctrl_conflict.json").write_text(json.dumps(dup), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(var_base), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertFalse(cov["complete"])
            self.assertEqual(cov["conflicting_duplicate_count"], 1)
            self.assertEqual(cov["key_conflict_count"], 1)
            rows, diag = analyze.load_trials_with_diagnostics([p])
            with self.assertRaises(ValueError):
                analyze.analyze_paired_cohort(rows, diagnostics=diag)

        # 5. Exact duplicate (identical deterministic outcomes) -> distinguished from conflict!
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "ctrl.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "ctrl_exact_copy.json").write_text(json.dumps(ctrl_base), encoding="utf-8")
            (p / "var.json").write_text(json.dumps(var_base), encoding="utf-8")
            cov = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "motor_width_1"], expected_seeds=[104729],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertTrue(cov["complete"])
            self.assertEqual(cov["exact_duplicate_count"], 1)
            self.assertEqual(cov["key_conflict_count"], 0)

    def test_failed_birth_and_runtime_error_never_count_as_deaths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "ctrl.json").write_text(json.dumps(_fake_report("control_r83", 1)), encoding="utf-8")
            (p / "fb.json").write_text(
                json.dumps(_fake_report("v_fb", 1, gen1_founders=2, alive=0, starved=2, extinct_at=500, grad=False)),
                encoding="utf-8",
            )
            (p / "err.json").write_text(
                json.dumps(_fake_report("v_err", 1, alive=0, starved=4, extinct_at=500, grad=False, runtime_errors=["GPU lost"])),
                encoding="utf-8",
            )
            rows, diag = analyze.load_trials_with_diagnostics([p])
            self.assertEqual(len(rows), 1)
            self.assertEqual(diag["failed_birth_count"], 1)
            self.assertEqual(diag["runtime_error_count"], 1)
            res = analyze.analyze_paired_cohort(rows, diagnostics=diag)
            self.assertNotIn("v_fb", res["variants"])
            self.assertNotIn("v_err", res["variants"])
            self.assertEqual(res["failed_birth_count"], 1)
            self.assertEqual(res["runtime_error_count"], 1)

    def test_stop_gpu_session_preserves_state_on_failure_and_verifies_stop(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            # 1. Stop fails AND session still listed -> state file PRESERVED
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "active_session.json"
                sf.write_text(json.dumps({"session": "alife-exp-deadbeef"}), encoding="utf-8")
                fake_stop_fail = subprocess.CompletedProcess(["colab", "stop"], 1, "", "network error")
                fake_sessions_still = subprocess.CompletedProcess(
                    ["colab", "sessions"], 0, "[alife-exp-deadbeef] gpu-l4 | Hardware: L4\n", ""
                )
                with mock.patch.object(colab_ops.sp, "run", side_effect=[fake_stop_fail, fake_sessions_still]):
                    ok = colab_ops.stop_gpu_session(sf, retries=1, retry_delay_s=0.0, raise_on_failure=False)
                self.assertFalse(ok)
                self.assertTrue(sf.exists())

                with mock.patch.object(colab_ops.sp, "run", side_effect=[fake_stop_fail, fake_sessions_still]):
                    with self.assertRaises(RuntimeError):
                        colab_ops.stop_gpu_session(sf, retries=1, retry_delay_s=0.0, raise_on_failure=True)
                self.assertTrue(sf.exists())

            # 2. Stop returns 0 BUT `colab sessions` fails -> state file PRESERVED
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "active_session.json"
                sf.write_text(json.dumps({"session": "alife-exp-deadbeef"}), encoding="utf-8")
                fake_stop_ok = subprocess.CompletedProcess(["colab", "stop"], 0, "stopped", "")
                fake_sessions_err = subprocess.CompletedProcess(["colab", "sessions"], 1, "", "auth error")
                with mock.patch.object(colab_ops.sp, "run", side_effect=[fake_stop_ok, fake_sessions_err]):
                    ok = colab_ops.stop_gpu_session(sf, retries=1, retry_delay_s=0.0, raise_on_failure=False)
                self.assertFalse(ok)
                self.assertTrue(sf.exists())

            # 3. Stop returns 0 AND `colab sessions` confirms session absent -> state file REMOVED
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "active_session.json"
                sf.write_text(json.dumps({"session": "alife-exp-deadbeef"}), encoding="utf-8")
                fake_stop_ok = subprocess.CompletedProcess(["colab", "stop"], 0, "stopped", "")
                fake_sessions_empty = subprocess.CompletedProcess(["colab", "sessions"], 0, "No active sessions.\n", "")
                with mock.patch.object(colab_ops.sp, "run", side_effect=[fake_stop_ok, fake_sessions_empty]):
                    ok = colab_ops.stop_gpu_session(sf, retries=1, retry_delay_s=0.0, raise_on_failure=True)
                self.assertTrue(ok)
                self.assertFalse(sf.exists())

            # 4. Stop fails (already expired) BUT `colab sessions` succeeds and confirms absent -> REMOVED
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / "active_session.json"
                sf.write_text(json.dumps({"session": "alife-exp-deadbeef"}), encoding="utf-8")
                fake_stop_gone = subprocess.CompletedProcess(["colab", "stop"], 1, "", "session not found")
                fake_sessions_other = subprocess.CompletedProcess(
                    ["colab", "sessions"], 0, "[other-session] gpu-t4\n", ""
                )
                with mock.patch.object(colab_ops.sp, "run", side_effect=[fake_stop_gone, fake_sessions_other]):
                    ok = colab_ops.stop_gpu_session(sf, retries=1, retry_delay_s=0.0, raise_on_failure=True)
                self.assertTrue(ok)
                self.assertFalse(sf.exists())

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
            self.assertEqual(diag["exact_duplicate_count"], 1)
            self.assertEqual(diag["key_conflict_count"], 0)
            self.assertEqual(diag["partial_truncated_count"], 1)
            self.assertEqual(diag["runtime_error_count"], 1)
            self.assertEqual(diag["invalid_file_count"], 1)

    def test_within_device_resume_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "c_t4.json").write_text(json.dumps(_fake_report("control_r83", 1, adapter_name="Tesla T4")), encoding="utf-8")
            (p / "v1_t4.json").write_text(json.dumps(_fake_report("v1", 1, edits={"plasticity": 0.0}, adapter_name="Tesla T4")), encoding="utf-8")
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
                    _fake_report("control_r83", s, alive=10, phenotype_hash=analyze.EXPECTED_CONTROL_PHENOTYPE_HASH, audit_status="control")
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
        self.assertEqual(res["control_n_seeds"], 2)
        self.assertEqual(res["control_stats"]["alive_at_end"]["n"], 2)
        self.assertEqual(res["variants"]["v1"]["n_pairs"], 2)
        self.assertEqual(len(res["cross_device_control_concordance"]), 2)
        self.assertEqual(res["cross_device_technical_repeat_count"], 2)
        self.assertTrue(all(x["outcomes_match_exactly"] for x in res["cross_device_control_concordance"]))
        self.assertEqual(res["variants"]["v1"]["raw_totals"]["total_starved_after_prior_meal"], 2)
        self.assertAlmostEqual(res["variants"]["v1"]["raw_totals"]["starved_reachable_food_tick_rate"], 0.2, places=4)

    def test_honest_budget_and_coverage_validation(self) -> None:
        b = run_experiment.compute_pipeline_budget(
            hrs_left=1.5, n_active_vms=1, aggregate_18k_jobs_hr=55.0, w1_18k_s=360.0, n_2b_targets=140,
        )
        self.assertEqual(b["stage2b_fresh_seeds"], 0)

        b3 = run_experiment.compute_pipeline_budget(
            hrs_left=18.0, n_active_vms=3, aggregate_18k_jobs_hr=170.0, w1_18k_s=360.0, n_2b_targets=135,
        )
        self.assertGreaterEqual(b3["stage2b_fresh_seeds"], 8)
        self.assertEqual(b3["stage2c_seeds"], 8)
        self.assertEqual(b3["stage3_seeds"], 8)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "c1.json").write_text(json.dumps(_fake_report("control_r83", 1)), encoding="utf-8")
            (p / "v1.json").write_text(json.dumps(_fake_report("v1", 1)), encoding="utf-8")
            cov_inc = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "v1", "v2"], expected_seeds=[1],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertFalse(cov_inc["complete"])
            self.assertEqual(cov_inc["missing_pair_count"], 1)
            (p / "v2.json").write_text(json.dumps(_fake_report("v2", 1)), encoding="utf-8")
            cov_ok = analyze.validate_stage_coverage(
                [p], expected_variant_ids=["control_r83", "v1", "v2"], expected_seeds=[1],
                expected_ticks=18000, expected_controlled_gpu_time_ns=0,
            )
            self.assertTrue(cov_ok["complete"])

    def test_generate_report_truthful_scope_shared_seeds_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            s2a_rows = [
                analyze.extract_trial_metrics(_fake_report("control_r83", 101, alive=10)),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w56", 101, edits={"motor_head_width": 56}, alive=12, phenotype_hash="h_m", audit_status="expressed_changed")),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w224_clamped", 101, edits={"motor_head_width": 224}, alive=12, phenotype_hash="h_m", audit_status="clamped_expressed")),
            ]
            s2b_rows = [
                analyze.extract_trial_metrics(_fake_report("control_r83", 701, alive=10)),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w56", 701, edits={"motor_head_width": 56}, alive=13, phenotype_hash="h_m", audit_status="expressed_changed")),
            ]
            s2c_rows = [
                analyze.extract_trial_metrics(_fake_report("control_r83", 701, alive=9, ticks_requested=30000)),
                analyze.extract_trial_metrics(_fake_report("int_motor_4h_w56", 701, edits={"motor_head_width": 56}, alive=11, ticks_requested=30000, phenotype_hash="h_m", audit_status="expressed_changed")),
            ]
            (lab / "stage2a_analysis.json").write_text(json.dumps(analyze.analyze_paired_cohort(s2a_rows)), encoding="utf-8")
            (lab / "stage2b_fresh_confirmation_analysis.json").write_text(json.dumps(analyze.analyze_paired_cohort(s2b_rows)), encoding="utf-8")
            (lab / "stage2c_30k_analysis.json").write_text(json.dumps(analyze.analyze_paired_cohort(s2c_rows)), encoding="utf-8")
            (lab / "stage2b_plan.json").write_text(
                json.dumps({
                    "stage2b_scope": "stratified_6seed_confirmation",
                    "full_breadth_candidates": 135,
                    "n_target_variants": 50,
                    "extra_seeds": [701],
                    "selection_reasons": {"control_r83": "matched_control", "int_motor_4h_w56": "key_stress_panel"},
                }),
                encoding="utf-8",
            )
            (lab / "pipeline_summary.json").write_text(
                json.dumps({"phase": "pipeline_incomplete_or_partial", "all_stages_complete_and_validated": False}),
                encoding="utf-8",
            )
            md = generate_report.render_markdown_report(lab, repo_commit="abc12345")
            self.assertIn("Clamp-equivalence check", md)
            self.assertIn("`1` unique changed phenotypes (`2` nominal)", md)
            self.assertIn("pipeline_incomplete_or_partial", md)
            # Must NOT claim all retained variants when stratified!
            self.assertIn("stratified_6seed_confirmation", md)
            self.assertNotIn("keeping full breadth across all retained", md)
            # Must explicitly disclose shared Stage 2B/2C seeds!
            self.assertIn("NOT an independent fresh-seed replication of Stage 2B", md)
            # Must not imply bitwise neural identity
            self.assertIn("does not prove bitwise floating-point neural state identity", md)
            self.assertIn("## Starvation after prior feeding", md)

    def test_verify_and_reanalyze_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            (lab / "stage2a").mkdir()
            ctrl = _fake_report("control_r83", 104729)
            var = _fake_report("v1", 104729, edits={"plasticity": 0.0}, alive=12)
            audit_payload = {
                "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
                "total": 2,
                "variants": [ctrl["audit"], var["audit"]],
            }
            (lab / "variant_audit.json").write_text(json.dumps(audit_payload), encoding="utf-8")
            (lab / "stage2a" / "ctrl.json").write_text(json.dumps(ctrl), encoding="utf-8")
            (lab / "stage2a" / "v1.json").write_text(json.dumps(var), encoding="utf-8")

            summary = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=True)
            self.assertTrue(summary["all_present_stages_valid"])
            self.assertFalse(summary["end_to_end_complete"])
            self.assertEqual(summary["missing_required_stages"], ["stage2b", "stage2c_30k", "stage3_normal_gpu"])
            self.assertEqual(summary["total_valid_trials"], 2)
            self.assertEqual(summary["total_key_conflicts"], 0)
            self.assertTrue((lab / "independent_verification.json").exists())
            self.assertTrue((lab / "verified_trial_hashes.json").exists())

    def test_verify_and_reanalyze_strict_end_to_end_negative_and_partial_cases(self) -> None:
        """Verify strict 4-stage end-to-end checks, plan/empty-list rejection, 2A/2B disjointness,
        stale precomputed analysis detection, and useful partial-stage checks."""
        s2a_seeds = list(run_experiment.STAGE2A_SEEDS)
        s2b_seeds = list(run_experiment.STAGE2B_EXTRA_SEEDS[:2])
        s2c_seeds = list(s2b_seeds)
        s3_seeds = list(s2b_seeds)

        def _populate_lab(lab: Path, *, stages: set[str]) -> None:
            ctrl_sample = _fake_report("control_r83", s2a_seeds[0])
            var_sample = _fake_report("v1", s2a_seeds[0], edits={"plasticity": 0.0}, alive=12)
            audit_payload = {
                "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
                "total": 2,
                "variants": [ctrl_sample["audit"], var_sample["audit"]],
            }
            (lab / "variant_audit.json").write_text(json.dumps(audit_payload), encoding="utf-8")

            if "stage2a" in stages:
                (lab / "stage2a").mkdir()
                for s in s2a_seeds:
                    (lab / "stage2a" / f"ctrl_{s}.json").write_text(json.dumps(_fake_report("control_r83", s)), encoding="utf-8")
                    (lab / "stage2a" / f"v1_{s}.json").write_text(json.dumps(_fake_report("v1", s, edits={"plasticity": 0.0}, alive=12)), encoding="utf-8")

            if "stage2b" in stages:
                (lab / "stage2b").mkdir()
                (lab / "stage2b_plan.json").write_text(
                    json.dumps({"target_ids": ["control_r83", "v1"], "extra_seeds": s2b_seeds}),
                    encoding="utf-8",
                )
                for s in s2b_seeds:
                    (lab / "stage2b" / f"ctrl_{s}.json").write_text(json.dumps(_fake_report("control_r83", s)), encoding="utf-8")
                    (lab / "stage2b" / f"v1_{s}.json").write_text(json.dumps(_fake_report("v1", s, edits={"plasticity": 0.0}, alive=13)), encoding="utf-8")

            if "stage2c_30k" in stages:
                (lab / "stage2c_30k").mkdir()
                (lab / "stage2c_plan.json").write_text(
                    json.dumps({"focal_ids": ["control_r83", "v1"], "seeds": s2c_seeds, "ticks": 30000}),
                    encoding="utf-8",
                )
                for s in s2c_seeds:
                    (lab / "stage2c_30k" / f"ctrl_{s}.json").write_text(json.dumps(_fake_report("control_r83", s, ticks_requested=30000)), encoding="utf-8")
                    (lab / "stage2c_30k" / f"v1_{s}.json").write_text(json.dumps(_fake_report("v1", s, edits={"plasticity": 0.0}, ticks_requested=30000, alive=11)), encoding="utf-8")

            if "stage3_normal_gpu" in stages:
                (lab / "stage3_normal_gpu").mkdir()
                (lab / "stage3_plan.json").write_text(
                    json.dumps({"focal_ids": ["control_r83", "v1"], "seeds": s3_seeds, "ticks": 18000}),
                    encoding="utf-8",
                )
                for s in s3_seeds:
                    (lab / "stage3_normal_gpu" / f"ctrl_{s}.json").write_text(json.dumps(_fake_report("control_r83", s, controlled_gpu_time_ns=None)), encoding="utf-8")
                    (lab / "stage3_normal_gpu" / f"v1_{s}.json").write_text(json.dumps(_fake_report("v1", s, edits={"plasticity": 0.0}, controlled_gpu_time_ns=None, alive=11)), encoding="utf-8")

        # 1. Stage 2A complete alone: partial check passes, strict --require-complete MUST fail!
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            _populate_lab(lab, stages={"stage2a"})
            partial = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=True, require_present_complete=True)
            self.assertTrue(partial["all_present_stages_valid"])
            self.assertTrue(partial["all_present_stages_complete"])
            self.assertFalse(partial["end_to_end_complete"])
            with self.assertRaises(SystemExit):
                verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)

        # 2. Full 4-stage lab: strict --require-complete PASSES!
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            _populate_lab(lab, stages={"stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu"})
            full = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=True, require_complete=True)
            self.assertTrue(full["all_required_stages_present"])
            self.assertTrue(full["all_present_stages_valid"])
            self.assertTrue(full["all_present_stages_complete"])
            self.assertTrue(full["end_to_end_complete"])
            self.assertTrue(full["stage2a_2b_disjointness"]["disjoint"])
            self.assertEqual(full["stale_precomputed_analyses"], [])

            # 3. Stale precomputed analysis on disk fails --check-only --require-complete, then passes once refreshed!
            s2b_path = lab / "stage2b_fresh_confirmation_analysis.json"
            tampered = json.loads(s2b_path.read_text(encoding="utf-8"))
            tampered["control_seeds"] = [999999]
            s2b_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(SystemExit):
                verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)
            check_stale = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False)
            self.assertEqual([x["file"] for x in check_stale["stale_precomputed_analyses"]], ["stage2b_fresh_confirmation_analysis.json"])
            # Refreshing via write_outputs=True resolves staleness cleanly
            refreshed = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=True, require_complete=True)
            self.assertTrue(refreshed["end_to_end_complete"])
            self.assertEqual(refreshed["stale_precomputed_analyses"], [])

        # 4. Present 2B/2C/3 directories WITHOUT plan files MUST fail both strict and partial complete checks!
        for missing_plan in ("stage2b_plan.json", "stage2c_plan.json", "stage3_plan.json"):
            with tempfile.TemporaryDirectory() as td:
                lab = Path(td)
                _populate_lab(lab, stages={"stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu"})
                (lab / missing_plan).unlink()
                res = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False)
                self.assertFalse(res["all_present_stages_valid"], f"Expected failure when {missing_plan} is missing")
                self.assertFalse(res["end_to_end_complete"])
                with self.assertRaises(SystemExit):
                    verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_present_complete=True)
                with self.assertRaises(SystemExit):
                    verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)

        # 5. Empty non-control variant list or empty seeds in a plan MUST NEVER pass!
        for bad_plan_name, bad_payload in (
            ("stage2b_plan.json", {"target_ids": ["control_r83"], "extra_seeds": s2b_seeds}),
            ("stage2c_plan.json", {"focal_ids": [], "seeds": s2c_seeds, "ticks": 30000}),
            ("stage3_plan.json", {"focal_ids": ["control_r83", "v1"], "seeds": [], "ticks": 18000}),
        ):
            with tempfile.TemporaryDirectory() as td:
                lab = Path(td)
                _populate_lab(lab, stages={"stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu"})
                (lab / bad_plan_name).write_text(json.dumps(bad_payload), encoding="utf-8")
                res = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False)
                self.assertFalse(res["end_to_end_complete"], f"Expected failure for bad {bad_plan_name}")
                with self.assertRaises(SystemExit):
                    verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)

        # 6. Overlapping Stage 2A and Stage 2B seeds (planned OR leaked file in stage2b/) MUST fail!
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            _populate_lab(lab, stages={"stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu"})
            # 6a. Planned overlap in stage2b_plan.json
            (lab / "stage2b_plan.json").write_text(
                json.dumps({"target_ids": ["control_r83", "v1"], "extra_seeds": [s2a_seeds[0], s2b_seeds[0]]}),
                encoding="utf-8",
            )
            res_ov = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False)
            self.assertFalse(res_ov["stage2a_2b_disjointness"]["disjoint"])
            self.assertEqual(res_ov["stage2a_2b_disjointness"]["planned_overlap_seeds"], [s2a_seeds[0]])
            with self.assertRaises(SystemExit):
                verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)

        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            _populate_lab(lab, stages={"stage2a", "stage2b", "stage2c_30k", "stage3_normal_gpu"})
            # 6b. Plan looks disjoint, but a Stage 2A seed trial was accidentally written into stage2b/
            (lab / "stage2b" / f"leaked_ctrl_{s2a_seeds[0]}.json").write_text(
                json.dumps(_fake_report("control_r83", s2a_seeds[0])), encoding="utf-8"
            )
            res_leak = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False)
            self.assertFalse(res_leak["stage2a_2b_disjointness"]["disjoint"])
            self.assertEqual(res_leak["stage2a_2b_disjointness"]["observed_overlap_seeds"], [s2a_seeds[0]])
            with self.assertRaises(SystemExit):
                verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_complete=True)

        # 7. Orphan precomputed analysis for a missing stage MUST fail strict and present-complete checks!
        with tempfile.TemporaryDirectory() as td:
            lab = Path(td)
            _populate_lab(lab, stages={"stage2a"})
            (lab / "stage2b_fresh_confirmation_analysis.json").write_text(
                json.dumps({"control_seeds": s2b_seeds, "variants": {}}), encoding="utf-8"
            )
            res_orphan = verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=True)
            self.assertEqual([x["file"] for x in res_orphan["stale_precomputed_analyses"]], ["stage2b_fresh_confirmation_analysis.json"])
            self.assertFalse(res_orphan["all_present_stages_complete"])
            with self.assertRaises(SystemExit):
                verify_and_reanalyze.verify_and_reanalyze_lab(lab, write_outputs=False, require_present_complete=True)

    def test_stratified_stage2b_budget_and_selection(self) -> None:
        b = run_experiment.compute_pipeline_budget(
            hrs_left=10.5, n_active_vms=1, aggregate_18k_jobs_hr=62.0, w1_18k_s=360.0, n_2b_targets=135,
        )
        self.assertEqual(b["stage2b_scope"], "stratified_6seed_confirmation")
        self.assertEqual(b["stage2b_fresh_seeds"], 6)
        self.assertGreaterEqual(b["stage2b_full_breadth_variants"], 35)
        self.assertEqual(b["stage2c_seeds"], 6)
        self.assertEqual(b["stage3_seeds"], 4)


if __name__ == "__main__":
    unittest.main()
