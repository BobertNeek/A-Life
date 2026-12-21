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


def summarize(report, seed, ticks, limit, checkpoint_hash):
    expected = dict(checkpoint_sha256=checkpoint_hash, habitat="island", seed=seed,
                    founders_requested=4, adult_founders=False, natural_supplies=True,
                    mutations_disabled=False, execution_backend="gpu_authoritative",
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
    return dict(limit=report["effective_hatch_limit"], ticks=executed,
                at_limit=report["ticks_at_hatch_limit"],
                waiting_ticks=report["ticks_with_ready_eggs_at_limit"],
                peak_waiting=report["peak_ready_eggs_at_limit"], generations=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--higher-limit", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--ticks", type=int, required=True)
    args = parser.parse_args()
    if not 24 < args.higher_limit <= 64 or args.ticks <= 0:
        parser.error("use a higher Island limit from 25 to 64 and a positive tick count")
    binary = args.evaluator.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    folder = args.output.resolve()
    if folder.is_relative_to(checkpoint.parent):
        parser.error("choose an output directory outside the checkpoint directory")
    binary_hash, checkpoint_hash = digest(binary), digest(checkpoint)
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off")
    summary = dict(seed=args.seed, evaluator_sha256=binary_hash, checkpoint_sha256=checkpoint_hash,
                   ticks_requested=args.ticks, runs=[])
    for limit in (None, args.higher_limit):
        result = folder / ("control.json" if limit is None else f"limit-{limit}.json")
        command = [binary, "--checkpoint", checkpoint, "--out", result, "--seed", str(args.seed),
                   "--ticks", str(args.ticks), "--natural-supplies", "--founders", "4"]
        if limit is not None:
            command.extend(["--hatch-limit", str(limit)])
        print(f"Running {result.name}", flush=True)
        subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL)
        report = json.loads(result.read_bytes())
        if digest(binary) != binary_hash or digest(checkpoint) != checkpoint_hash:
            raise ValueError("Evaluator or checkpoint changed during comparison")
        if report["hardware"] != summary.setdefault("hardware", report["hardware"]):
            raise ValueError("Hardware changed during comparison")
        summary["runs"].append(summarize(report, args.seed, args.ticks, limit, checkpoint_hash))
    (folder / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
