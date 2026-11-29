"""Run disclosed multi-stage Qualia trials using ordinary life, sleep and checkpoint restoration."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
import tempfile
import time
from itertools import product
from pathlib import Path

from qualia_v3.episodes import ARMS, EPISODE_ARMS, episode
from qualia_v3.episode_judge import observe_episode
from qualia_workbench_v3_terrain import read_world
from run_hot_weight_workbench_capacity import sha256
from run_qualia_v3_cases import CARD, MANIFEST, save


def run_phase(
    binary, current, temp, evidence, name, steps, recipe, nonce, world_ticks=None
):
    request = evidence / (name + ".request.json")
    now = int(time.time())
    retention = dict(
        schema=2,
        evaluation_nonce=nonce,
        max_decisions=steps,
        max_world_ticks=world_ticks if world_ticks is not None else steps * 8,
        deadline_unix_seconds=now + 590,
        finalization_deadline_unix_seconds=now + 710,
        max_output_bytes=2**30,
    )
    save(request, dict(retention=retention, stage=recipe))
    target = temp / name
    local_prior = recipe.get("local_semantic_prior", False)
    with (evidence / (name + ".stderr.log")).open("x") as err:
        subprocess.run(
            [binary, current, target, request],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=err,
            cwd=temp if local_prior else None,
            env={
                **os.environ,
                "ALIFE_SLM_PRIOR": "on" if local_prior else "off",
                "ALIFE_SLM_PRIOR_BACKEND": "local" if local_prior else "off",
                "TMP": str(temp.resolve()),
                "TEMP": str(temp.resolve()),
                "TMPDIR": str(temp.resolve()),
            },
        )
    receipt = json.loads((target / "retention.json").read_bytes())
    save(evidence / (name + ".receipt.json"), receipt)
    if (
        not receipt["qualified"]
        or not receipt["gpu_restored"]
        or receipt["source_sha256"] != sha256(current)
    ):
        raise RuntimeError(f"{name} stage not admitted; see its native receipt")
    endpoint = target / "final.alife-checkpoint"
    descriptor = receipt["interval_evidence"]
    if (
        sha256(endpoint) != receipt["final_endpoint"]["sha256"]
        or sha256(target / "intervals.jsonl") != descriptor["sha256"]
    ):
        raise ValueError("stage evidence digest mismatch")
    with (
        gzip.open(evidence / (name + ".jsonl.gz"), "xb", compresslevel=1) as dest,
        (target / "intervals.jsonl").open("rb") as src,
    ):
        shutil.copyfileobj(src, dest)
    with (target / "intervals.jsonl").open() as src:
        frames = [json.loads(line) for line in src]
    if len(frames) != descriptor["intervals"] or len(frames) != receipt["world_ticks"]:
        raise ValueError("missing stage intervals")
    expected = receipt["source_world_tick"]
    for f in frames:
        if f["before"]["tick"] != expected or f["after"]["tick"] != expected + 1:
            raise ValueError("discontinuous native episode")
        expected += 1
    return endpoint, receipt, frames


def run_cell(args, binary, nonce, actor, case, seed, side, reverse, arm, dest):
    phases, design = episode(actor, case, arm, seed, side, reverse)
    save(dest / "plan.json", dict(phases=phases, design=design))
    stages = {}
    stage_receipts = {}
    with tempfile.TemporaryDirectory(dir=args.output, prefix="stage-") as tmp:
        source = current = args.checkpoint.resolve()
        forks = design.get("reopen_from", {})
        retained = {"source": source}
        for name, steps, recipe in phases:
            previous = retained[forks[name]] if name in forks else current
            current, receipt, frames = run_phase(
                binary,
                previous,
                Path(tmp),
                dest,
                name,
                steps,
                recipe,
                nonce,
                design.get("world_ticks", {}).get(name),
            )
            stages[name] = frames
            stage_receipts[name] = receipt
            if name in forks.values():
                retained[name] = current
            if previous not in retained.values():
                previous.unlink()
            if not receipt["alive"]:
                break
        if case == "memory-reopen" and "reopen" in stages:
            # Replay the same intervention on one continuously active ordinary runtime.
            uninterrupted = dict(phases[0][2])
            offset = len(stages["encode"])
            uninterrupted["timed_moves"] = [
                (offset, p) for p in phases[1][2]["move_props"]
            ]
            _, _, control = run_phase(
                binary,
                args.checkpoint.resolve(),
                Path(tmp),
                dest,
                "uninterrupted",
                256,
                uninterrupted,
                nonce,
            )
            cut = offset + len(stages["divert"])
            stages["uninterrupted"] = control[cut:]
    save(
        dest / "behavior.json",
        observe_episode(case, arm, design, stages, stage_receipts),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--cases", choices=sorted(EPISODE_ARMS), nargs="+", default=list(ARMS)
    )
    p.add_argument("--seeds", choices=(11, 29), type=int, nargs="+", default=[11, 29])
    p.add_argument(
        "--cell", help="run one exact case-seed-side-order-arm for diagnosis"
    )
    args = p.parse_args()
    args.output = args.output.resolve()
    if sha256(CARD) != MANIFEST:
        raise ValueError("different v3 rubric")
    args.output.mkdir(parents=True, exist_ok=False)
    binary = args.binary.resolve()
    input_hash = sha256(args.checkpoint)
    base = json.loads(args.checkpoint.read_bytes()[56:])
    nonce = (base.get("same_individual") or {}).get("progress", {}).get("session_nonce")
    if nonce is None:
        nonce = (base.get("training_attempt_origin") or {}).get(
            "attempt_nonce"
        ) or 2026112801
    del base
    _, actor = read_world(args.checkpoint)
    save(
        args.output / "pins.json",
        dict(
            source_sha256=input_hash,
            binary_sha256=sha256(binary),
            rubric_sha256=MANIFEST,
            mode="disclosed ordinary stages",
        ),
    )
    completed = []
    failures = {}
    for case in args.cases:
        for seed, side, reverse, arm in product(
            args.seeds, (1, -1), (False, True), EPISODE_ARMS[case]
        ):
            key = f"{case}-{seed}-{side}-{int(reverse)}-{arm}"
            if args.cell and args.cell != key:
                continue
            dest = args.output / key
            dest.mkdir()
            try:
                run_cell(
                    args, binary, nonce, actor, case, seed, side, reverse, arm, dest
                )
            except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                if sha256(args.checkpoint) != input_hash:
                    raise ValueError("source checkpoint changed") from error
                failures[key] = str(error)
                save(dest / "unresolved.json", {"error": str(error)})
                print(key, str(error), flush=True)
                continue
            completed.append(key)
            print(key, "finished", flush=True)
    if not completed and not failures:
        raise ValueError("no matching native episode")
    if sha256(args.checkpoint) != input_hash:
        raise ValueError("original checkpoint changed")
    save(
        args.output / "results.json",
        dict(
            completed=completed,
            unresolved=failures,
            source_sha256=input_hash,
            official_points=None,
        ),
    )

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
