"""Offline unit tests for the isolated R83 Vocal-channel speech-fix recheck harness.

Verifies:
  - Auto-identification of the 8 audited Vocal settings (including clamp alias) + control_r83
  - Non-vocal baseline check and clamp alias equivalence check (and --skip-alias mode)
  - Seed-ordered job dispatch for early paired recovery + explicit seed subset handling
  - Strict isolation guards (state path, output dir, read-only pre dir, pre-fix binary guard)
  - Pinned binary compressed+uncompressed SHA-256 manifest, stale resume blocking, and remote
    artifact/process verification (fully mocked; zero Colab/network/GPU calls)
  - Control pre-vs-post biological outcome identity check (excluding elapsed & hardware),
    reporting any biological mismatch as BLOCKING with exit code 2
  - Fail-closed rejection of incomplete, corrupt, mixed-tag, foreign-variant, unmanifested,
    ATP-off, errored, partial, and key-conflicting files
  - Accurate compact descriptive statistics on rejected decisions, meals, starvation,
    extinction, graduation, G2/G3, and alive changes, distinct from Stage 2B/2C/3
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
from unittest import mock

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze  # noqa: E402
import colab_ops  # noqa: E402
import run_experiment  # noqa: E402
import vocal_recheck  # noqa: E402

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


def _make_fake_binary_gz(dest: Path, payload: bytes) -> tuple[str, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wb") as fh:
        fh.write(payload)
    return colab_ops.sha256_file(dest), hashlib.sha256(payload).hexdigest()


def _make_synthetic_audit(path: Path) -> dict:
    """Create a minimal valid variant_audit.json with control_r83 + 2 vocal settings + 1 clamp alias + 1 non-vocal."""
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
    variants = [
        {
            "id": "control_r83",
            "domain": "control",
            "group": "control",
            "notes": "unmodified control",
            "edits": {},
            "status": "control",
            "build_error": None,
            "clamps": [],
            "changed_fields": [],
            "foundation_weights_preserved": True,
            "non_brain_chromosomes_preserved": True,
            "inherited_template_preserved": True,
            "realized": dict(base_realized),
        },
        {
            "id": "dend_4096",
            "domain": "capacity",
            "group": "single_locus",
            "notes": "non-vocal variant",
            "edits": {"dendritic_branch_capacity": 4096},
            "status": "expressed_changed",
            "build_error": None,
            "clamps": [],
            "changed_fields": ["realized_dendritic_branches"],
            "foundation_weights_preserved": True,
            "non_brain_chromosomes_preserved": True,
            "inherited_template_preserved": True,
            "realized": {
                **base_realized,
                "phenotype_hash": "PhenotypeHash([1111111111111111, 2222222222222222, 3333333333333333, 4444444444444444])",
                "realized_dendritic_branches": 4096,
            },
        },
        {
            "id": "motor_heads_4",
            "domain": "motor",
            "group": "single_locus",
            "notes": "4 heads vocal",
            "edits": {"motor_head_count": 4},
            "status": "expressed_changed",
            "build_error": None,
            "clamps": [],
            "changed_fields": ["motor_head_count", "factorized_motor_channels"],
            "foundation_weights_preserved": True,
            "non_brain_chromosomes_preserved": True,
            "inherited_template_preserved": True,
            "realized": {
                **base_realized,
                "phenotype_hash": "PhenotypeHash([077bb1cff3e1cd70, df50f017b563da44, 5cf14c6537a6494e, 7bc3f4408ada4b94])",
                "factorized_motor_channels": "[Locomotion, Manipulation, Vocal, Posture]",
            },
        },
        {
            "id": "int_motor_4h_w56",
            "domain": "interactions",
            "group": "interaction",
            "notes": "canonical 4h w56",
            "edits": {"motor_head_count": 4, "motor_head_width": 56},
            "status": "expressed_changed",
            "build_error": None,
            "clamps": [],
            "changed_fields": ["motor_head_count", "motor_head_width", "factorized_motor_channels"],
            "foundation_weights_preserved": True,
            "non_brain_chromosomes_preserved": True,
            "inherited_template_preserved": True,
            "realized": {
                **base_realized,
                "phenotype_hash": alias_ph,
                "factorized_motor_channels": "[Locomotion, Manipulation, Vocal, Posture]",
            },
        },
        {
            "id": "int_motor_4h_w224_clamped",
            "domain": "interactions",
            "group": "clamped_interaction",
            "notes": "clamp alias of int_motor_4h_w56",
            "edits": {"motor_head_count": 4, "motor_head_width": 224},
            "status": "clamped_expressed",
            "build_error": None,
            "clamps": ["motor_head_width: requested 224 -> realized 56"],
            "changed_fields": ["motor_head_count", "motor_head_width", "factorized_motor_channels"],
            "foundation_weights_preserved": True,
            "non_brain_chromosomes_preserved": True,
            "inherited_template_preserved": True,
            "realized": {
                **base_realized,
                "phenotype_hash": alias_ph,
                "factorized_motor_channels": "[Locomotion, Manipulation, Vocal, Posture]",
            },
        },
    ]
    doc = {
        "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
        "total": len(variants),
        "variants": variants,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def _fake_trial(
    audit_row: dict,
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
    extinct_at: int | None = None,
    grad: bool = True,
    mean_atp_debit: float = 0.021,
    ticks_requested: int = 18000,
    ticks_executed: int | None = None,
    controlled_gpu_time_ns: int | None = 0,
    runtime_errors: list[str] | None = None,
    mutations_disabled: bool = True,
) -> dict:
    if ticks_executed is None:
        ticks_executed = extinct_at if extinct_at is not None else ticks_requested
    eff_alive = 0 if extinct_at is not None else alive
    eff_starved = max(starved, 4) if extinct_at is not None else starved
    eff_dead = eff_starved
    if extinct_at is None and eff_alive + eff_dead < 4:
        eff_alive = max(4 - eff_dead, 1)
    eff_grad = False if extinct_at is not None else grad

    individuals: dict[str, dict] = {}
    dead_left = eff_dead
    alive_left = eff_alive
    idx = 1
    for i in range(4):
        is_dead = dead_left > 0 and (extinct_at is not None or alive_left == 0 or (4 - i) <= dead_left)
        if is_dead:
            dead_left -= 1
        else:
            alive_left = max(alive_left - 1, 0)
        individuals[str(idx)] = {
            "generation": 1,
            "birth_tick": 0,
            "death_tick": (extinct_at or max(ticks_executed - 500, 1)) if is_dead else None,
            "alive": not is_dead,
            "starved": is_dead,
            "meals": max(meals // 4, 1) if meals > 0 else 0,
            "first_meal_tick": 120 if meals > 0 else None,
            "last_meal_tick": (1000 if is_dead else max(ticks_executed - 400, 200)) if meals > 0 else None,
            "failed_eat_attempts": 2 if i == 0 else 0,
            "hungry_ticks": 1000,
            "hungry_ticks_with_reachable_food": 150,
            "slept_after_meal": True,
            "ate_after_sleep": True,
            "matured": True,
            "premature_reproductive_drive": False,
        }
        idx += 1

    extra = (eff_alive + eff_dead) - len(individuals)
    g2_left = gen2
    for _ in range(max(extra, 0)):
        is_dead = dead_left > 0
        if is_dead:
            dead_left -= 1
        gnum = 2 if g2_left > 0 else 3
        if g2_left > 0:
            g2_left -= 1
        individuals[str(idx)] = {
            "generation": gnum,
            "birth_tick": 3000 if gnum == 2 else 7000,
            "death_tick": max(ticks_executed - 300, 3100) if is_dead else None,
            "alive": not is_dead,
            "starved": is_dead,
            "meals": 4 if meals > 0 else 0,
            "first_meal_tick": 3200 if meals > 0 else None,
            "last_meal_tick": (max(ticks_executed - 300, 3300) if not is_dead else 4000) if meals > 0 else None,
            "failed_eat_attempts": 0,
            "hungry_ticks": 400,
            "hungry_ticks_with_reachable_food": 50,
            "slept_after_meal": True,
            "ate_after_sleep": True,
            "matured": True,
            "premature_reproductive_drive": False,
        }
        idx += 1

    tps = ticks_executed / elapsed_s
    return {
        "schema": analyze.EXPECTED_SCHEMA,
        "schema_version": analyze.EXPECTED_SCHEMA_VERSION,
        "variant_id": audit_row["id"],
        "domain": audit_row["domain"],
        "group": audit_row["group"],
        "edits": copy.deepcopy(audit_row["edits"]),
        "audit": copy.deepcopy(audit_row),
        "gpu_telemetry": {
            "controlled_gpu_time_ns": controlled_gpu_time_ns,
            "normal_gpu_timing": controlled_gpu_time_ns is None,
            "organism_decision_ticks": decision_ticks,
            "throttle_full_count": decision_ticks,
            "throttle_reduced_count": 0,
            "throttle_essential_only_count": 0,
            "gpu_time_bucket_nonzero_count": 0,
            "atp_bucket_nonzero_count": decision_ticks // 2,
            "heap_bucket_nonzero_count": 0,
            "mean_reported_gpu_time_ns": 0.0 if controlled_gpu_time_ns == 0 else 2000000.0,
            "max_reported_gpu_time_ns": 0 if controlled_gpu_time_ns == 0 else 4000000,
            "mean_microsteps": 3.0,
            "microstep_histogram": {"3": decision_ticks},
            "mean_atp_before": 0.6,
            "min_atp_before": 0.25,
            "mean_atp_debit": mean_atp_debit,
            "total_learning_updates": decision_ticks,
            "total_memory_updates": decision_ticks,
            "total_topology_updates": 12000,
            "total_rejected_actions": rejected_actions,
            "peak_logical_heap_bytes": 55000000,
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
                    "final_edible_foods": 410,
                }
            ]
            if ticks_executed >= 6000
            else []
        ),
        "survivor": {
            "execution_backend": "gpu_authoritative",
            "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
            "policy_version": analyze.EXPECTED_POLICY_VERSION,
            "sensor_profile": analyze.EXPECTED_SENSOR_PROFILE,
            "hardware": {"adapter_name": adapter_name},
            "habitat": "island",
            "founders_requested": 4,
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
                "source": analyze.EXPECTED_GERMLINE_SOURCE,
                "dendritic_branch_count": 512,
                "vnext_sparse_edge_count": 12,
                "vnext_flags": 119,
                "kv_scratchpad_enabled": True,
            },
            "runtime_errors": runtime_errors or [],
            "graduation_passed": eff_grad,
            "ticks_at_hatch_limit": 0,
            "generations": {
                "gen1_founders": 4,
                "alive_at_end": eff_alive,
                "dead_at_end": eff_dead,
                "gen2_born": gen2,
                "gen2_matured": max(gen2 - 1, 0),
                "gen3_born": gen3,
                "max_generation_reached": 3 if gen3 > 0 else (2 if gen2 > 0 else 1),
                "by_generation": [
                    {"generation": 1, "born": 4, "total_mutations": 0},
                    {"generation": 2, "born": gen2, "total_mutations": 0},
                ],
            },
            "survival_and_physiology": {
                "meals_eaten": meals,
                "eggs_laid": gen2 + gen3,
                "eggs_hatched": gen2 + gen3,
                "mating_events": gen2 + gen3,
                "sleep_ticks": 500,
                "mean_lifespan_ticks": 12000.0,
                "median_lifespan_ticks": 12000.0,
                "cause_of_death": {"starvation": eff_starved, "old_age": 0, "injury": 0, "unknown": 0},
            },
            "ecology": {
                "island_supplies": {"food_replenishments": 0, "toy_replenishments": 0},
                "initial_edible_foods": 476,
                "final_edible_foods": 390,
                "resources_regrown": 40,
                "world_objects_at_end": 410,
                "ecology_collapsed": False,
            },
            "genetic_diversity_by_generation": [
                {"generation": 1, "total_mutations": 0},
                {"generation": 2, "total_mutations": 0},
            ],
            "individuals": individuals,
        },
    }


def _populate_synthetic_pair_dirs(
    td: Path,
    *,
    seeds: list[int],
    skip_alias: bool = False,
    pre_ctrl_adapter: str = "Tesla T4",
    post_adapter: str = "NVIDIA L4",
    ctrl_post_meal_delta: int = 0,
    alias_diverge_in_post: bool = False,
) -> dict[str, Any]:
    audit_path = td / "variant_audit.json"
    _make_synthetic_audit(audit_path)
    cohort = vocal_recheck.discover_vocal_cohort(audit_path, skip_alias=skip_alias)
    audit_by_id = cohort["audit_by_id"]

    bin_gz = td / "r83_arch_experiment-postfixed.gz"
    gz_sha, raw_sha = _make_fake_binary_gz(bin_gz, b"ELF-fake-post-fix-binary-v2")
    tag = vocal_recheck.make_filename_tag(gz_sha)

    pre_dir = td / "pre_stage2a"
    post_dir = td / "post_vocal_recheck"
    pre_dir.mkdir(parents=True, exist_ok=True)
    post_dir.mkdir(parents=True, exist_ok=True)

    manifest = vocal_recheck.verify_or_init_manifest(
        post_dir,
        binary_gz=bin_gz,
        binary_gz_sha256=gz_sha,
        binary_uncompressed_sha256=raw_sha,
        cohort=cohort,
        seeds=seeds,
        skip_alias=skip_alias,
        pre_dir=pre_dir,
    )

    for idx, s in enumerate(seeds):
        # Control: pre on T4 (elapsed 600s), post on L4 (elapsed 320s).
        ctrl_pre = _fake_trial(
            audit_by_id["control_r83"],
            s,
            adapter_name=pre_ctrl_adapter,
            elapsed_s=600.0,
            rejected_actions=2500 + idx * 100,
            decision_ticks=120000,
            meals=140 + idx * 5,
            starved=1,
            alive=10 + idx,
            gen2=3,
            gen3=2,
            grad=True,
        )
        ctrl_post = _fake_trial(
            audit_by_id["control_r83"],
            s,
            adapter_name=post_adapter,
            elapsed_s=320.0,
            rejected_actions=2500 + idx * 100,
            decision_ticks=120000,
            meals=140 + idx * 5 + ctrl_post_meal_delta,
            starved=1,
            alive=10 + idx,
            gen2=3,
            gen3=2,
            grad=True,
        )
        (pre_dir / f"control_r83__s{s}__t18000__ctrl0__s2a.json").write_text(json.dumps(ctrl_pre), encoding="utf-8")
        (post_dir / f"control_r83__s{s}__t18000__ctrl0__{tag}.json").write_text(json.dumps(ctrl_post), encoding="utf-8")

        for vid in cohort["selected_vocal_ids"]:
            is_alias = vid == "int_motor_4h_w224_clamped"
            # Pre: ~98% rejected, worse meals/starvation, 1 extinction on idx==1 for w56/alias
            pre_ext = 16000 if (idx == 1 and vid in ("int_motor_4h_w56", "int_motor_4h_w224_clamped")) else None
            pre_rep = _fake_trial(
                audit_by_id[vid],
                s,
                adapter_name=pre_ctrl_adapter,
                elapsed_s=550.0,
                rejected_actions=98000,
                decision_ticks=100000,
                meals=70 if pre_ext is None else 45,
                starved=5,
                alive=4 if pre_ext is None else 0,
                gen2=2 if pre_ext is None else 1,
                gen3=1 if pre_ext is None else 0,
                extinct_at=pre_ext,
                grad=(pre_ext is None and idx == 0),
            )
            post_meals = 135 + (7 if (is_alias and alias_diverge_in_post) else 0)
            post_rep = _fake_trial(
                audit_by_id[vid],
                s,
                adapter_name=post_adapter,
                elapsed_s=310.0,
                rejected_actions=2600,
                decision_ticks=120000,
                meals=post_meals,
                starved=1,
                alive=10,
                gen2=3,
                gen3=2,
                extinct_at=None,
                grad=True,
            )
            (pre_dir / f"{vid}__s{s}__t18000__ctrl0__s2a.json").write_text(json.dumps(pre_rep), encoding="utf-8")
            (post_dir / f"{vid}__s{s}__t18000__ctrl0__{tag}.json").write_text(json.dumps(post_rep), encoding="utf-8")

    return {
        "audit_path": audit_path,
        "bin_gz": bin_gz,
        "gz_sha": gz_sha,
        "raw_sha": raw_sha,
        "tag": tag,
        "pre_dir": pre_dir,
        "post_dir": post_dir,
        "cohort": cohort,
        "manifest": manifest,
    }


class TestVocalRecheck(unittest.TestCase):
    def test_auto_discovery_on_real_variant_audit(self) -> None:
        if not REAL_AUDIT_PATH.is_file():
            self.skipTest(f"Real variant_audit.json not present at {REAL_AUDIT_PATH}")
        cohort = vocal_recheck.discover_vocal_cohort(REAL_AUDIT_PATH, skip_alias=False)
        self.assertEqual(cohort["all_vocal_ids"], EXPECTED_8_VOCAL_IDS)
        self.assertEqual(cohort["selected_variant_ids"], ["control_r83"] + EXPECTED_8_VOCAL_IDS)
        self.assertEqual(cohort["clamp_aliases"], {"int_motor_4h_w224_clamped": "int_motor_4h_w56"})
        self.assertTrue(cohort["non_vocal_baseline_check"]["passed"])
        self.assertFalse(cohort["non_vocal_baseline_check"]["has_vocal_channel"])
        self.assertEqual(len(cohort["independent_vocal_ids"]), 7)

        # --skip-alias omits only the clamp alias
        cohort_no_alias = vocal_recheck.discover_vocal_cohort(REAL_AUDIT_PATH, skip_alias=True)
        self.assertNotIn("int_motor_4h_w224_clamped", cohort_no_alias["selected_vocal_ids"])
        self.assertEqual(len(cohort_no_alias["selected_vocal_ids"]), 7)
        self.assertEqual(cohort_no_alias["skipped_clamp_aliases"], {"int_motor_4h_w224_clamped": "int_motor_4h_w56"})

        # Seed-ordered job generation: 9 variants * 6 seeds = 54 jobs, seed 0 complete in first 9 jobs
        jobs = vocal_recheck.build_ordered_jobs(cohort["selected_specs"], vocal_recheck.STAGE2A_SEEDS, tag="vocal_recheck_deadbeef")
        self.assertEqual(len(jobs), 54)
        self.assertEqual([j["seed"] for j in jobs[:9]], [vocal_recheck.STAGE2A_SEEDS[0]] * 9)
        self.assertEqual(jobs[0]["variant"]["id"], "control_r83")
        self.assertEqual([j["variant"]["id"] for j in jobs[:9]], ["control_r83"] + EXPECTED_8_VOCAL_IDS)
        self.assertEqual(jobs[9]["seed"], vocal_recheck.STAGE2A_SEEDS[1])
        self.assertEqual(jobs[9]["variant"]["id"], "control_r83")

    def test_seed_subset_validation(self) -> None:
        self.assertEqual(vocal_recheck.parse_seeds_arg(None), vocal_recheck.STAGE2A_SEEDS)
        self.assertEqual(vocal_recheck.parse_seeds_arg("209441,104729,209441"), [209441, 104729])
        with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
            vocal_recheck.parse_seeds_arg("999999")
        with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
            vocal_recheck.parse_seeds_arg("not_an_int")
        with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
            vocal_recheck.parse_seeds_arg([])

    def test_isolation_guards_and_pre_fix_binary_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            good_out = td / "out"
            good_state = td / "state" / "recheck.json"
            good_pre = td / "pre"

            # Valid isolated paths pass
            vocal_recheck.validate_isolation_paths(out_dir=good_out, state_file=good_state, pre_dir=good_pre)

            # out_dir inside main lab dir -> blocked
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_isolation_paths(
                    out_dir=colab_ops.DEFAULT_LAB_DIR / "vocal_recheck",
                    state_file=good_state,
                    pre_dir=good_pre,
                )

            # out_dir == pre_dir -> blocked
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_isolation_paths(out_dir=good_pre, state_file=good_state, pre_dir=good_pre)

            # state_file inside main exp dir -> blocked
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_isolation_paths(
                    out_dir=good_out,
                    state_file=colab_ops.DEFAULT_EXP_DIR / "vocal_session.json",
                    pre_dir=good_pre,
                )

            # state_file inside out_dir -> blocked
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_isolation_paths(
                    out_dir=good_out,
                    state_file=good_out / "recheck_session.json",
                    pre_dir=good_pre,
                )

            # Pre-fix binary guard blocks identical binary unless allow_same_binary=True
            pre_root = td / "old_campaign"
            pre_s2a = pre_root / "stage2a"
            pre_s2a.mkdir(parents=True)
            old_bin = td / "old_bin.gz"
            old_sha, _ = _make_fake_binary_gz(old_bin, b"same-old-binary")
            (pre_root / "experiment_meta.json").write_text(
                json.dumps({"binary_gz": str(old_bin)}), encoding="utf-8"
            )
            copy_bin = td / "copied_old_bin.gz"
            copy_bin.write_bytes(old_bin.read_bytes())
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.guard_against_pre_fix_binary(copy_bin, old_sha, pre_s2a, allow_same_binary=False)
            allowed_info = vocal_recheck.guard_against_pre_fix_binary(copy_bin, old_sha, pre_s2a, allow_same_binary=True)
            self.assertTrue(allowed_info["matches_pre_binary"])

    def test_analyze_passes_and_excludes_elapsed_and_hardware(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441, 314159]
            env = _populate_synthetic_pair_dirs(
                td,
                seeds=seeds,
                pre_ctrl_adapter="Tesla T4",
                post_adapter="NVIDIA L4",
            )
            out_json = env["post_dir"] / "_vocal_recheck_summary.json"
            out_md = env["post_dir"] / "_vocal_recheck_report.md"

            summary = vocal_recheck.analyze_vocal_recheck(
                env["post_dir"],
                env["pre_dir"],
                audit_path=env["audit_path"],
                seeds=seeds,
                out_json=out_json,
                out_md=out_md,
            )
            self.assertEqual(summary["status"], "OK")
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["blocking_issue_count"], 0)
            self.assertTrue(summary["non_vocal_baseline_check"]["passed"])
            self.assertTrue(summary["control_pre_post_identity_check"]["passed"])
            self.assertTrue(summary["control_pre_post_identity_check"]["all_exact_match"])
            self.assertTrue(summary["alias_equivalence_checks"]["passed"])
            self.assertEqual(summary["distinct_from_main_stages"], ["stage2b", "stage2c", "stage3"])

            # Verify descriptive stats for motor_heads_4 & int_motor_4h_w56
            mh4 = summary["per_setting"]["motor_heads_4"]
            self.assertAlmostEqual(mh4["pre_summary"]["rejected_decisions"]["pooled_rate"], 0.98, places=4)
            self.assertAlmostEqual(mh4["post_summary"]["rejected_decisions"]["pooled_rate"], 2600 / 120000, places=4)
            self.assertLess(mh4["post_minus_pre"]["rejected_decision_rate"]["mean_diff"], -0.9)
            self.assertGreater(mh4["post_minus_pre"]["meals_eaten"]["mean_diff"], 60.0)
            self.assertLess(mh4["post_minus_pre"]["starvation_deaths"]["mean_diff"], 0.0)

            w56 = summary["per_setting"]["int_motor_4h_w56"]
            self.assertEqual(w56["pre_summary"]["extinct_count"], 1)
            self.assertEqual(w56["post_summary"]["extinct_count"], 0)
            self.assertEqual(w56["pre_summary"]["graduation_passes"], 1)
            self.assertEqual(w56["post_summary"]["graduation_passes"], 3)

            # Clamp alias NOT double-counted in independent aggregate
            agg = summary["aggregate_independent_vocal"]
            self.assertEqual(agg["independent_variant_ids"], ["motor_heads_4", "int_motor_4h_w56"])
            self.assertEqual(agg["excluded_alias_ids"], ["int_motor_4h_w224_clamped"])
            self.assertEqual(summary["post_paired_cohort"]["variants_evaluated"], 2)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Status: OK", md)
            self.assertIn("distinct from original Stages 2B, 2C, and 3", md)
            self.assertIn("alias->int_motor_4h_w56", md)

    def test_control_pre_post_biological_mismatch_is_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_synthetic_pair_dirs(td, seeds=seeds, ctrl_post_meal_delta=1)
            out_json = env["post_dir"] / "_vocal_recheck_summary.json"
            out_md = env["post_dir"] / "_vocal_recheck_report.md"

            summary = vocal_recheck.analyze_vocal_recheck(
                env["post_dir"],
                env["pre_dir"],
                audit_path=env["audit_path"],
                seeds=seeds,
                out_json=out_json,
                out_md=out_md,
                fail_on_blocking=False,
            )
            self.assertEqual(summary["status"], "BLOCKED")
            self.assertFalse(summary["passed"])
            self.assertTrue(summary["control_pre_post_identity_check"]["blocking"])
            self.assertFalse(summary["control_pre_post_identity_check"]["passed"])
            kinds = [b["kind"] for b in summary["blocking_issues"]]
            self.assertIn("control_pre_post_mismatch", kinds)
            self.assertIn("survival_and_physiology", summary["control_pre_post_identity_check"]["per_seed"][0]["diff_fields"])

            # CLI must exit non-zero (2) on blocking control mismatch
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = vocal_recheck.main([
                    "analyze",
                    "--post-dir", str(env["post_dir"]),
                    "--pre-dir", str(env["pre_dir"]),
                    "--audit", str(env["audit_path"]),
                    "--seeds", "104729,209441",
                ])
            self.assertEqual(rc, 2)
            self.assertIn("Status: BLOCKED", out_md.read_text(encoding="utf-8"))

            with self.assertRaises(vocal_recheck.VocalRecheckBlockingError):
                vocal_recheck.analyze_vocal_recheck(
                    env["post_dir"],
                    env["pre_dir"],
                    audit_path=env["audit_path"],
                    seeds=seeds,
                    fail_on_blocking=True,
                )

    def test_alias_divergence_is_blocking_and_skip_alias_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_synthetic_pair_dirs(td, seeds=seeds, alias_diverge_in_post=True)
            summary = vocal_recheck.analyze_vocal_recheck(
                env["post_dir"],
                env["pre_dir"],
                audit_path=env["audit_path"],
                seeds=seeds,
            )
            self.assertEqual(summary["status"], "BLOCKED")
            self.assertTrue(summary["alias_equivalence_checks"]["blocking"])
            self.assertIn("alias_equivalence_mismatch_post", [b["kind"] for b in summary["blocking_issues"]])

        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_synthetic_pair_dirs(td, seeds=seeds, skip_alias=True)
            summary = vocal_recheck.analyze_vocal_recheck(
                env["post_dir"],
                env["pre_dir"],
                audit_path=env["audit_path"],
                seeds=seeds,
            )
            self.assertEqual(summary["status"], "OK")
            self.assertEqual(summary["alias_equivalence_checks"]["status"], "skipped_by_request")
            self.assertNotIn("int_motor_4h_w224_clamped", summary["per_setting"])

    def test_negative_fail_closed_manifest_mixing_corruption_and_incompleteness(self) -> None:
        # 1. Unmanifested non-empty directory blocked
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            (env["post_dir"] / vocal_recheck.MANIFEST_FILENAME).unlink()
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.verify_or_init_manifest(
                    env["post_dir"],
                    binary_gz=env["bin_gz"],
                    binary_gz_sha256=env["gz_sha"],
                    binary_uncompressed_sha256=env["raw_sha"],
                    cohort=env["cohort"],
                    seeds=[104729],
                    skip_alias=False,
                    pre_dir=env["pre_dir"],
                )
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])

        # 2. Stale resume with a different binary hash blocked
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            bin2 = td / "r83_arch_experiment-other.gz"
            gz2, raw2 = _make_fake_binary_gz(bin2, b"ELF-different-binary-v3")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.verify_or_init_manifest(
                    env["post_dir"],
                    binary_gz=bin2,
                    binary_gz_sha256=gz2,
                    binary_uncompressed_sha256=raw2,
                    cohort=env["cohort"],
                    seeds=[104729],
                    skip_alias=False,
                    pre_dir=env["pre_dir"],
                )

        # 3. Mixed filename tag (e.g. copied Stage 2A file) -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            src = env["pre_dir"] / "motor_heads_4__s104729__t18000__ctrl0__s2a.json"
            (env["post_dir"] / src.name).write_bytes(src.read_bytes())
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])
            self.assertIn("mixed_or_foreign_filename_tag", str(ctx.exception))

        # 4. Foreign non-vocal variant inside post_dir -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            dend = _fake_trial(env["cohort"]["audit_by_id"]["dend_4096"], 104729)
            (env["post_dir"] / f"dend_4096__s104729__t18000__ctrl0__{env['tag']}.json").write_text(
                json.dumps(dend), encoding="utf-8"
            )
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])
            self.assertIn("foreign_variant", str(ctx.exception))

        # 5. Corrupt JSON in post_dir -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            (env["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}.json").write_text(
                "{corrupt", encoding="utf-8"
            )
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])

        # 6. ATP off (mean_atp_debit == 0) -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            f = env["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}.json"
            d = json.loads(f.read_text(encoding="utf-8"))
            d["gpu_telemetry"]["mean_atp_debit"] = 0.0
            f.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])
            self.assertIn("atp_violation", str(ctx.exception))

        # 7. Incomplete seed coverage -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729, 209441])
            (env["post_dir"] / f"motor_heads_4__s209441__t18000__ctrl0__{env['tag']}.json").unlink()
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(
                    env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729, 209441]
                )

        # 8. Conflicting duplicate in post_dir (same slot, different outcomes) -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            alt = _fake_trial(env["cohort"]["audit_by_id"]["motor_heads_4"], 104729, meals=99)
            (env["post_dir"] / f"motor_heads_4__dup__s104729__t18000__ctrl0__{env['tag']}.json").write_text(
                json.dumps(alt), encoding="utf-8"
            )
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])

        # 9. Non-vocal baseline violated in audit -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            ap = td / "bad_audit.json"
            doc = _make_synthetic_audit(ap)
            doc["variants"][0]["realized"]["factorized_motor_channels"] = "[Locomotion, Vocal]"
            ap.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.discover_vocal_cohort(ap)

        # 10. Runtime error, partial truncated, and mutations_disabled=False in post_dir -> fail closed
        for label, mutator, expected_sub in [
            ("runtime_error", lambda d: d["survivor"].__setitem__("runtime_errors", ["GPU timeout"]), "runtime_error"),
            ("partial_truncated", lambda d: (d["survivor"].__setitem__("ticks_executed", 9000), d["gpu_telemetry"].__setitem__("ticks_per_second", 9000 / d["survivor"]["elapsed_seconds"])), "partial_truncated"),
            ("mutations_on", lambda d: d["survivor"].__setitem__("mutations_disabled", False), "profile_mismatch"),
        ]:
            with tempfile.TemporaryDirectory() as td_s:
                td = Path(td_s)
                env = _populate_synthetic_pair_dirs(td, seeds=[104729])
                f = env["post_dir"] / f"motor_heads_4__s104729__t18000__ctrl0__{env['tag']}.json"
                d = json.loads(f.read_text(encoding="utf-8"))
                mutator(d)
                f.write_text(json.dumps(d), encoding="utf-8")
                with self.assertRaises(vocal_recheck.VocalRecheckValidationError, msg=label) as ctx:
                    vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])
                self.assertIn(expected_sub, str(ctx.exception), msg=label)

        # 11. Pre-fix directory missing seed or corrupt target file -> fail closed
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729, 209441])
            (env["pre_dir"] / "motor_heads_4__s209441__t18000__ctrl0__s2a.json").unlink()
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(
                    env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729, 209441]
                )
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729])
            (env["pre_dir"] / "motor_heads_4__s104729__t18000__ctrl0__s2a.json").write_text("{bad", encoding="utf-8")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.analyze_vocal_recheck(env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729])

        # 12. validate_session_state rejects wrong checkpoint and mismatched binary_gz
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            b1 = td / "b1.gz"
            b2 = td / "b2.gz"
            _make_fake_binary_gz(b1, b"bin-one")
            _make_fake_binary_gz(b2, b"bin-two")
            sf = td / "sess.json"
            sf.write_text(json.dumps({"session": "s1", "key": "k1", "binary_gz": str(b1), "checkpoint_sha256": "wrong"}), encoding="utf-8")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_session_state(sf, binary_gz=b1)
            sf.write_text(json.dumps({"session": "s1", "key": "k1", "binary_gz": str(b1), "checkpoint_sha256": analyze.EXPECTED_R83_SHA256}), encoding="utf-8")
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError):
                vocal_recheck.validate_session_state(sf, binary_gz=b2)

        # 13. require_same_adapter_pre_post blocks cross-adapter pre vs post
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            env = _populate_synthetic_pair_dirs(td, seeds=[104729], pre_ctrl_adapter="Tesla T4", post_adapter="NVIDIA L4")
            summary = vocal_recheck.analyze_vocal_recheck(
                env["post_dir"], env["pre_dir"], audit_path=env["audit_path"], seeds=[104729], require_same_adapter_pre_post=True
            )
            self.assertEqual(summary["status"], "BLOCKED")
            self.assertIn("pre_post_adapter_mismatch", [b["kind"] for b in summary["blocking_issues"]])

    def test_offline_mocked_run_seed_ordered_single_batch_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            seeds = [104729, 209441]
            env = _populate_synthetic_pair_dirs(td, seeds=seeds)
            # Clear post_dir completely to simulate fresh run
            for f in list(env["post_dir"].glob("*.json")):
                f.unlink()

            state_file = td / "isolated_state" / "recheck_session.json"
            state_file.parent.mkdir(parents=True, exist_ok=True)
            key_file = td / "isolated_state" / "ssh" / "colab_ed25519"
            key_file.parent.mkdir(parents=True, exist_ok=True)
            key_file.write_text("dummy-local-test-key", encoding="utf-8")
            state_payload = {
                "session": "alife-recheck-test01",
                "gpu": "L4",
                "key": str(key_file),
                "binary_gz": str(env["bin_gz"]),
                "checkpoint_sha256": analyze.EXPECTED_R83_SHA256,
                "hardware": {"adapter_name": "NVIDIA L4", "adapter_slug": "l4", "ckpt_present": True, "binary_present": True},
            }
            state_file.write_text(json.dumps(state_payload), encoding="utf-8")

            dispatched_batches: list[tuple[str, int, list[dict]]] = []

            def fake_run_ssh(session, key, cmd, **kwargs):
                out = (
                    f"BIN_SHA256={env['raw_sha']}\n"
                    f"CKPT_SHA256={analyze.EXPECTED_R83_SHA256}\n"
                    "MY_STAGE_ALIVE=0\n"
                    "ACTIVE_PROCS=0\n"
                ).encode("utf-8")
                return subprocess.CompletedProcess(["colab"], 0, stdout=out, stderr=b"")

            def fake_run_remote_stage(sf, stage_name, jobs, workers, local_out_dir, **kwargs):
                dispatched_batches.append((stage_name, workers, list(jobs)))
                # Write valid post-fix outputs for every dispatched job
                audit_by_id = env["cohort"]["audit_by_id"]
                for j in jobs:
                    vid = j["variant"]["id"]
                    s = int(j["seed"])
                    idx = seeds.index(s)
                    if vid == "control_r83":
                        rep = _fake_trial(
                            audit_by_id[vid], s, adapter_name="NVIDIA L4", elapsed_s=315.0,
                            rejected_actions=2500 + idx * 100, decision_ticks=120000,
                            meals=140 + idx * 5, starved=1, alive=10 + idx, gen2=3, gen3=2, grad=True,
                        )
                    else:
                        rep = _fake_trial(
                            audit_by_id[vid], s, adapter_name="NVIDIA L4", elapsed_s=305.0,
                            rejected_actions=2600, decision_ticks=120000,
                            meals=135, starved=1, alive=10, gen2=3, gen3=2, grad=True,
                        )
                    (local_out_dir / Path(j["out_path"]).name).write_text(json.dumps(rep), encoding="utf-8")
                return local_out_dir

            with (
                mock.patch.object(colab_ops, "check_session_alive", return_value=(True, state_payload)),
                mock.patch.object(colab_ops, "run_ssh", side_effect=fake_run_ssh),
                mock.patch.object(colab_ops, "run_remote_stage", side_effect=fake_run_remote_stage),
                mock.patch.object(colab_ops, "start_gpu_session", side_effect=AssertionError("must never start VM")),
                mock.patch.object(colab_ops, "stop_gpu_session", side_effect=AssertionError("must never stop VM")),
                mock.patch.object(colab_ops, "build_linux_binary", side_effect=AssertionError("must never build")),
                mock.patch.object(run_experiment, "current_session_adapter", return_value=("NVIDIA L4", "l4")),
            ):
                # Run 1: seed 0 only -> 4 jobs (control + 3 vocal) ordered with control first
                with contextlib.redirect_stdout(io.StringIO()):
                    res1 = vocal_recheck.run_vocal_recheck(
                        state_file=state_file,
                        out_dir=env["post_dir"],
                        pre_dir=env["pre_dir"],
                        audit_path=env["audit_path"],
                        binary_gz=env["bin_gz"],
                        workers=16,
                        seeds=[104729],
                        expected_adapter="NVIDIA L4",
                        run_analysis=True,
                    )
                self.assertEqual(res1["dispatched_jobs"], 4)
                self.assertTrue(res1["analysis"]["passed"])
                self.assertEqual(len(dispatched_batches), 1)
                st_name, w_used, jobs1 = dispatched_batches[0]
                self.assertEqual(st_name, f"vocal_recheck_{env['gz_sha'][:8]}")
                self.assertEqual(w_used, 16)
                self.assertEqual([j["variant"]["id"] for j in jobs1], ["control_r83", "motor_heads_4", "int_motor_4h_w56", "int_motor_4h_w224_clamped"])

                # Run 2: resume for both seeds with SAME binary -> ONLY seed 209441 (4 jobs) dispatched!
                with contextlib.redirect_stdout(io.StringIO()):
                    res2 = vocal_recheck.run_vocal_recheck(
                        state_file=state_file,
                        out_dir=env["post_dir"],
                        pre_dir=env["pre_dir"],
                        audit_path=env["audit_path"],
                        binary_gz=env["bin_gz"],
                        workers=16,
                        seeds=seeds,
                        expected_adapter="NVIDIA L4",
                        run_analysis=True,
                    )
                self.assertEqual(res2["dispatched_jobs"], 4)
                self.assertTrue(res2["analysis"]["passed"])
                _, _, jobs2 = dispatched_batches[1]
                self.assertTrue(all(j["seed"] == 209441 for j in jobs2))
                self.assertEqual(jobs2[0]["variant"]["id"], "control_r83")

    def test_remote_artifact_and_active_process_guards(self) -> None:
        # Wrong remote binary SHA -> fail closed
        bad_bin = subprocess.CompletedProcess(
            ["colab"], 0,
            stdout=f"BIN_SHA256=deadbeef\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n".encode(),
            stderr=b"",
        )
        with mock.patch.object(colab_ops, "run_ssh", return_value=bad_bin):
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.verify_remote_session_artifacts(
                    "sess", Path("k"),
                    expected_binary_uncompressed_sha256="cafebabe",
                    expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
                    remote_stage_name="vocal_recheck_12345678",
                )
            self.assertIn("Remote binary SHA-256 mismatch", str(ctx.exception))

        # Wrong remote checkpoint SHA -> fail closed
        bad_ckpt = subprocess.CompletedProcess(
            ["colab"], 0,
            stdout=b"BIN_SHA256=cafebabe\nCKPT_SHA256=wrongckpt\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=0\n",
            stderr=b"",
        )
        with mock.patch.object(colab_ops, "run_ssh", return_value=bad_ckpt):
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.verify_remote_session_artifacts(
                    "sess", Path("k"),
                    expected_binary_uncompressed_sha256="cafebabe",
                    expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
                    remote_stage_name="vocal_recheck_12345678",
                )
            self.assertIn("Remote checkpoint SHA-256 mismatch", str(ctx.exception))

        # Another active experiment running on the VM -> fail closed
        busy_vm = subprocess.CompletedProcess(
            ["colab"], 0,
            stdout=f"BIN_SHA256=cafebabe\nCKPT_SHA256={analyze.EXPECTED_R83_SHA256}\nMY_STAGE_ALIVE=0\nACTIVE_PROCS=8\n".encode(),
            stderr=b"",
        )
        with mock.patch.object(colab_ops, "run_ssh", return_value=busy_vm):
            with self.assertRaises(vocal_recheck.VocalRecheckValidationError) as ctx:
                vocal_recheck.verify_remote_session_artifacts(
                    "sess", Path("k"),
                    expected_binary_uncompressed_sha256="cafebabe",
                    expected_checkpoint_sha256=analyze.EXPECTED_R83_SHA256,
                    remote_stage_name="vocal_recheck_12345678",
                )
            self.assertIn("refusing to interfere", str(ctx.exception))

    def test_real_archived_stage2a_readonly_integration(self) -> None:
        """Read-only verification against real archived Stage 2A JSONs (2 seeds currently available)."""
        if not (REAL_AUDIT_PATH.is_file() and REAL_STAGE2A_DIR.is_dir()):
            self.skipTest("Real archived Stage 2A directory not present.")
        seeds_2 = [104729, 209441]
        # Confirm all 9 targets exist on these 2 seeds in the real archive before running read-only test.
        needed = [
            REAL_STAGE2A_DIR / f"control_r83__s{s}__t18000__ctrl0__s2a_l4.json" for s in seeds_2
        ] + [
            REAL_STAGE2A_DIR / f"int_motor_4h_w224_clamped__s{s}__t18000__ctrl0__s2a_l4.json" for s in seeds_2
        ]
        if not all(p.is_file() for p in needed):
            self.skipTest("Expected 2-seed archived Stage 2A files not present.")

        pre_count_before = len(list(REAL_STAGE2A_DIR.glob("*")))
        cohort = vocal_recheck.discover_vocal_cohort(REAL_AUDIT_PATH, skip_alias=False)
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bin_gz = td / "r83_arch_experiment-simulated-post.gz"
            gz_sha, raw_sha = _make_fake_binary_gz(bin_gz, b"simulated-post-fix-linux-bin")
            tag = vocal_recheck.make_filename_tag(gz_sha)
            post_dir = td / "post_vocal_recheck"
            vocal_recheck.verify_or_init_manifest(
                post_dir,
                binary_gz=bin_gz,
                binary_gz_sha256=gz_sha,
                binary_uncompressed_sha256=raw_sha,
                cohort=cohort,
                seeds=seeds_2,
                skip_alias=False,
                pre_dir=REAL_STAGE2A_DIR,
            )
            # Load pre targets strictly read-only, then synthesize valid post JSONs in temp post_dir.
            pre_records, pre_cov = vocal_recheck._load_pre_cohort_strict(
                REAL_STAGE2A_DIR,
                cohort=cohort,
                seeds=seeds_2,
                expected_variant_ids=cohort["selected_variant_ids"],
            )
            self.assertTrue(pre_cov["complete"])
            pre_by_vs = vocal_recheck._index_by_variant_seed(pre_records)

            for s in seeds_2:
                # Copy real L4 control JSON with altered elapsed_seconds only -> control identity must PASS!
                ctrl_src = Path(pre_by_vs[("control_r83", s)]["NVIDIA L4"]["source_file"])
                ctrl_doc = json.loads(ctrl_src.read_text(encoding="utf-8"))
                ctrl_doc["survivor"]["elapsed_seconds"] = round(ctrl_doc["survivor"]["elapsed_seconds"] * 1.15, 3)
                ctrl_doc["gpu_telemetry"]["ticks_per_second"] = (
                    ctrl_doc["survivor"]["ticks_executed"] / ctrl_doc["survivor"]["elapsed_seconds"]
                )
                (post_dir / f"control_r83__s{s}__t18000__ctrl0__{tag}.json").write_text(
                    json.dumps(ctrl_doc), encoding="utf-8"
                )
                for vid in cohort["selected_vocal_ids"]:
                    row_pre = vocal_recheck._select_matched_row(pre_by_vs[(vid, s)], preferred_adapter="NVIDIA L4")
                    doc = json.loads(Path(row_pre["source_file"]).read_text(encoding="utf-8"))
                    # Normalize adapter to NVIDIA L4 and simulate post-fix drop in rejected actions.
                    doc["survivor"]["hardware"]["adapter_name"] = "NVIDIA L4"
                    doc["gpu_telemetry"]["total_rejected_actions"] = min(
                        2500, doc["gpu_telemetry"]["organism_decision_ticks"]
                    )
                    (post_dir / f"{vid}__s{s}__t18000__ctrl0__{tag}.json").write_text(
                        json.dumps(doc), encoding="utf-8"
                    )

            summary = vocal_recheck.analyze_vocal_recheck(
                post_dir,
                REAL_STAGE2A_DIR,
                audit_path=REAL_AUDIT_PATH,
                seeds=seeds_2,
                out_json=post_dir / "_vocal_recheck_summary.json",
                out_md=post_dir / "_vocal_recheck_report.md",
            )
            self.assertEqual(summary["status"], "OK")
            self.assertTrue(summary["passed"])
            self.assertTrue(summary["control_pre_post_identity_check"]["passed"])
            self.assertTrue(summary["alias_equivalence_checks"]["passed"])
            self.assertEqual(len(summary["per_setting"]), 8)
            for vid in EXPECTED_8_VOCAL_IDS:
                self.assertGreater(summary["per_setting"][vid]["pre_summary"]["rejected_decisions"]["pooled_rate"], 0.95)
                self.assertLess(summary["per_setting"][vid]["post_summary"]["rejected_decisions"]["pooled_rate"], 0.05)

        self.assertEqual(len(list(REAL_STAGE2A_DIR.glob("*"))), pre_count_before)

    def test_cli_plan_offline(self) -> None:
        if not REAL_AUDIT_PATH.is_file():
            self.skipTest(f"Real variant_audit.json not present at {REAL_AUDIT_PATH}")
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bin_gz = td / "post_fix.gz"
            _make_fake_binary_gz(bin_gz, b"post-fix-cli-plan")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = vocal_recheck.main([
                    "plan",
                    "--audit", str(REAL_AUDIT_PATH),
                    "--state", str(td / "state" / "recheck.json"),
                    "--out-dir", str(td / "out"),
                    "--pre-dir", str(REAL_STAGE2A_DIR),
                    "--binary-gz", str(bin_gz),
                    "--workers", "16",
                ])
            self.assertEqual(rc, 0)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan["total_jobs"], 54)
            self.assertTrue(plan["isolation_verified"])
            self.assertTrue(plan["binary"]["provided"])
            self.assertEqual(plan["selected_variant_ids"], ["control_r83"] + EXPECTED_8_VOCAL_IDS)


if __name__ == "__main__":
    unittest.main()
