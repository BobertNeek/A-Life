"""Compare natural Island cohorts under two hatch limits. No training or qualification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(report, seed, ticks, limit, checkpoint_hash, *, founders, no_mutations):
    if report.get("guided_evolution_v1") is not None:
        raise ValueError("Guided evolution changes the Island hatch comparison")
    expected = dict(checkpoint_sha256=checkpoint_hash, habitat="island", seed=seed,
                    founders_requested=founders, adult_founders=False, natural_supplies=True,
                    mutations_disabled=no_mutations, execution_backend="gpu_authoritative",
                    requested_hatch_limit=limit, effective_hatch_limit=24 if limit is None else limit,
                    ticks_requested=ticks)
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{key}: expected {value}, received {report[key]}")
    executed = report["ticks_executed"]
    if report["runtime_errors"] or not (executed == ticks or 0 < executed == report["extinct_at_tick"] < ticks):
        raise ValueError(f"Incomplete Island run at tick {executed}: {report['runtime_errors']}")
    lives = list(report["individuals"].values())
    groups = []
    for generation in sorted({life["generation"] for life in lives}):
        members = [life for life in lives if life["generation"] == generation]
        metrics = ("alive", "matured", "ate_after_sleep", "starved", "failed_eat_attempts",
                   "hungry_ticks", "hungry_ticks_with_reachable_food")
        groups.append(dict(generation=generation, observed=len(members),
                           fed=sum(life["meals"] > 0 for life in members),
                           **{key: sum(life[key] for life in members) for key in metrics}))
    physiology = report["survival_and_physiology"]
    return dict(limit=report["effective_hatch_limit"], ticks=executed,
                extinct_at_tick=report["extinct_at_tick"], mating_events=physiology["mating_events"],
                eggs_laid=physiology["eggs_laid"], eggs_hatched=physiology["eggs_hatched"],
                final_edible_foods=report["ecology"]["final_edible_foods"],
                at_limit=report["ticks_at_hatch_limit"],
                waiting_ticks=report["ticks_with_ready_eggs_at_limit"],
                peak_waiting=report["peak_ready_eggs_at_limit"], generations=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--founders", type=int, default=4)
    parser.add_argument("--no-mutations", action="store_true")
    parser.add_argument("--control-limit", type=int, help="default: use the normal Island limit")
    parser.add_argument("--comparison-limit", "--higher-limit", type=int, required=True)
    parser.add_argument("--stall-control", action="store_true",
                        help="wait for supervisor replies in separate per-run directories under the output folder")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ticks", type=int, required=True)
    args = parser.parse_args()
    control = 24 if args.control_limit is None else args.control_limit
    if args.ticks <= 0 or not 2 <= args.founders <= 8:
        parser.error("use 2 to 8 founders and a positive tick count")
    if not all(0 <= limit <= 64 for limit in (control, args.comparison_limit)):
        parser.error("Island hatch limits must be in 0..64")
    binary = args.evaluator.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    folder = args.output.resolve()
    if folder.is_relative_to(checkpoint.parent):
        parser.error("choose an output directory outside the checkpoint directory")
    binary_hash, checkpoint_hash = digest(binary), digest(checkpoint)
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off")
    summary = dict(seed=args.seed, evaluator_sha256=binary_hash, checkpoint_sha256=checkpoint_hash,
                   ticks_requested=args.ticks, founders=args.founders, mutations_disabled=args.no_mutations, runs=[])
    for name, limit in [("control", args.control_limit), (f"limit-{args.comparison_limit}", args.comparison_limit)]:
        result = folder / f"{name}.json"
        command = [binary, "--checkpoint", checkpoint, "--out", result, "--seed", str(args.seed),
                   "--ticks", str(args.ticks), "--natural-supplies", "--founders", str(args.founders)]
        if args.no_mutations:
            command.append("--no-mutations")
        if args.stall_control:
            command.extend(["--stall-control", folder / f"stall-{name}"])
        if limit is not None:
            command.extend(["--hatch-limit", str(limit)])
        print(f"Running {result.name}", flush=True)
        subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL)
        report = json.loads(result.read_bytes())
        if digest(binary) != binary_hash or digest(checkpoint) != checkpoint_hash:
            raise ValueError("Evaluator or checkpoint changed during comparison")
        if report["hardware"] != summary.setdefault("hardware", report["hardware"]):
            raise ValueError("Hardware changed during comparison")
        summary["runs"].append(summarize(report, args.seed, args.ticks, limit, checkpoint_hash,
                                         founders=args.founders, no_mutations=args.no_mutations))
    summary["observed_waiting_at_limit"] = any(run["waiting_ticks"] for run in summary["runs"])
    if not summary["observed_waiting_at_limit"]:
        print("Neither run had a ready egg waiting at its limit. This pair cannot isolate hatch pressure.")
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
