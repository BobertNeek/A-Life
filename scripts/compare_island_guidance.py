"""Compare spontaneous Island pregnancies with and without opt-in circuit checks."""

import argparse
import math
import os
from pathlib import Path
import subprocess

from run_world_epoch import digest, read, write


def summarize(report, *, checkpoint, seed, ticks, founders, treatment):
    settings = dict(schema="alife.generational_survivor_graduation.v1", schema_version=1, checkpoint_sha256=checkpoint,
                    eat_interaction_protocol="single_eat_acquire_first_bite_v1",
                    execution_backend="gpu_authoritative", habitat="island", natural_supplies=True,
                    seed=seed, ticks_requested=ticks, founders_requested=founders, adult_founders=False,
                    effective_hatch_limit=24, requested_hatch_limit=None, mutations_disabled=False)
    for key, expected in settings.items():
        if key not in report or type(report[key]) is not type(expected) or report[key] != expected:
            raise ValueError(f"unexpected {key}")
    actual = report["ticks_executed"]
    extinct = report["extinct_at_tick"]
    if (report["runtime_errors"] or type(actual) is not int or not 0 < actual <= ticks
            or (actual < ticks and extinct is None) or (extinct is not None and extinct != actual)):
        raise ValueError("incomplete cohort or runtime errors")
    if not report["hardware"].get("adapter_name") or not report["hardware"].get("backend_api"):
        raise ValueError("no hardware receipt")
    stats = report.get("guided_evolution_v1")
    if (stats is not None) != treatment:
        raise ValueError("wrong pregnancy treatment")
    if treatment:
        if report["graduation_passed"]:
            raise ValueError("guided cohort awarded graduation")
        counts = [stats[k] for k in ("motor_checks", "waking_credit_checks", "learning_checks", "sleep_checks")]
        if (not all(type(n) is int and n >= 0 for n in stats.values())
                or stats["restored_circuits"] + stats["inconclusive_checks"] > sum(counts)
                or bool(stats["restored_alleles"]) != bool(stats["restored_circuits"])
                or stats["restored_alleles"] < stats["restored_circuits"]):
            raise ValueError("inconsistent circuit counts")
    lives = report["individuals"]
    g = report["generations"]
    survival = report["survival_and_physiology"]
    children = {key for key, life in lives.items() if life["generation"] > 1}
    if (len(lives) != founders + len(children) or len(lives) != g["alive_at_end"] + g["dead_at_end"]
            or (extinct is not None and g["alive_at_end"] != 0)
            or any(life["generation"] < 1 for life in lives.values())
            or g["max_generation_reached"] != max(life["generation"] for life in lives.values())
            or sum(life["alive"] for life in lives.values()) != g["alive_at_end"]
            or any(life["premature_reproductive_drive"] for life in lives.values())):
        raise ValueError("inconsistent life records or premature drive")
    learning = report["gpu_learning_v1"]
    updates = learning["by_organism"]
    if (learning["post_seal_failures"] or learning["observed_ticks"] != actual
            or not updates or not updates.keys() <= lives.keys()
            or type(learning["authority_receipts"]) is not int or learning["authority_receipts"] <= 0):
        raise ValueError("missing or inconsistent GPU observations")
    for row in updates.values():
        if (not all(type(row[k]) is int and row[k] >= 0 for k in ("receipts", "nonzero_receipts", "fast_weight_changes"))
                or row["receipts"] == 0 or row["nonzero_receipts"] > row["receipts"]
                or not math.isfinite(row["max_abs_delta"]) or row["max_abs_delta"] < 0
                or bool(row["nonzero_receipts"]) != (row["max_abs_delta"] > 0)):
            raise ValueError("inconsistent waking updates")
    return dict(ticks=actual, alive=g["alive_at_end"], deaths=g["dead_at_end"], generation=g["max_generation_reached"],
                descendants=len(children), descendant_meals=sum(lives[key]["meals"] for key in children),
                descendants_with_weight_changes=sum(updates.get(key, {}).get("nonzero_receipts", 0) > 0
                                                    for key in children),
                offspring_mutations=sum(row["total_mutations"] for row in g["by_generation"] if row["generation"] > 1),
                meals=survival["meals_eaten"], hatches=survival["eggs_hatched"],
                committed_updates=sum(row["receipts"] for row in updates.values()),
                nonzero_updates=sum(row["nonzero_receipts"] for row in updates.values()),
                authority_receipts=learning["authority_receipts"], prenatal=stats)


def pair(control, guided, **conditions):
    for key in ("hardware", "germline_v11", "policy_version", "sensor_profile"):
        if control[key] != guided[key]:
            raise ValueError(f"{key} changed between arms")
    left = summarize(control, treatment=False, **conditions)
    right = summarize(guided, treatment=True, **conditions)
    # Untouched genomes provide no evidence for the effect of a repair.
    return dict(control=left, guided=right, any_repair=bool(right["prenatal"]["restored_circuits"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--founders", type=int, choices=range(2, 9), default=4)
    parser.add_argument("--ticks", type=int, default=18000)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--stall-control", action="store_true",
                        help="Pause for an explicit wait/stop reply in each arm's .control directory on a GPU stall.")
    args = parser.parse_args()
    if min(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds) or args.ticks < 1:
        parser.error("use distinct positive seeds and a positive horizon")
    binary = args.evaluator.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    output = args.output.resolve()
    if output.is_relative_to(checkpoint.parent):
        parser.error("choose a new directory outside the checkpoint folder")
    inputs = {path: digest(path) for path in (binary, checkpoint)}
    output.mkdir(parents=True)
    env = dict(os.environ, ALIFE_NO_AUDIO="1", ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    plan = dict(evaluator_sha256=inputs[binary], checkpoint_sha256=inputs[checkpoint], wrapper_sha256=digest(Path(__file__)),
                founders=args.founders, ticks=args.ticks, seeds=args.seeds, stall_control=args.stall_control)
    write(output / "plan.json", plan)
    failures = []
    for index, seed in enumerate(args.seeds):
        results = {}
        order = ["control", "guided"] if index % 2 == 0 else ["guided", "control"]
        for arm in order:
            if any(digest(p) != sha for p, sha in inputs.items()):
                raise ValueError("evaluator or checkpoint changed")
            file = output / f"{seed}-{arm}.json"
            cmd = [binary, "--checkpoint", checkpoint, "--out", file, "--habitat", "island",
                   "--seed", str(seed), "--ticks", str(args.ticks), "--founders", str(args.founders),
                   "--natural-supplies", "--observe-learning"]
            if arm == "guided":
                cmd.append("--guided-evolution")
            if args.stall_control:
                cmd.extend(["--stall-control", file.with_suffix(".control")])
            print(f"Running {seed} {arm}", flush=True)
            try:
                with file.with_suffix(".log").open("xb") as log:
                    subprocess.run(cmd, env=env, creationflags=flags, check=True, stdout=log, stderr=subprocess.STDOUT)
                results[arm] = read(file)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                failures.append(dict(seed=seed, arm=arm, error=str(error)))
        if len(results) == 2:
            if any(digest(p) != sha for p, sha in inputs.items()):
                raise ValueError("evaluator or checkpoint changed")
            try:
                summary = pair(**results, seed=seed, checkpoint=inputs[checkpoint], ticks=args.ticks, founders=args.founders)
                write(output / f"{seed}-pair.json", dict(order=order, **summary))
                print(summary, flush=True)
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
                failures.append(dict(seed=seed, error=str(error)))
    write(output / "failures.json", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
