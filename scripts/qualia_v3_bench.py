"""Prepare or run disclosed Qualia v3 tests on a saved life."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from itertools import product

from qualia_v3.episodes import ADVANCED_EPISODE_ARMS, ARMS, EPISODE_ARMS, episode
from qualia_v3.scenes import ADVANCED_ROOM_VARIANTS, VARIANTS, build
from qualia_v3.report import case_result
from run_qualia_v3_cases import CARD, MANIFEST, save
from qualia_workbench_v3_terrain import read_world
from run_hot_weight_workbench_capacity import sha256

SCRIPTS = Path(__file__).resolve().parent


def roster():
    if sha256(CARD) != MANIFEST:
        raise ValueError("Qualia v3 manifest hash differs")
    cases = {
        c["id"]: c
        for d in json.loads(CARD.read_bytes())["domains"]
        for c in d["cases"]
        if c["activation_status"] == "requires_native_runner_adapter"
    }
    if set(cases) != set(ARMS) | set(VARIANTS) or set(ARMS) & set(VARIANTS):
        raise ValueError("runner inventory differs from the pinned Tier A supplement")
    return cases


def main():
    cases = roster()
    default_cases = list(cases)
    cases.update(
        (case["id"], case)
        for domain in json.loads(CARD.read_bytes())["domains"]
        for case in domain["cases"]
        if case["id"] in ADVANCED_ROOM_VARIANTS or case["id"] in ADVANCED_EPISODE_ARMS
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--bin-dir", type=Path, help="directory containing both Cargo binaries"
    )
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--cases", nargs="+", choices=sorted(cases))
    scope.add_argument(
        "--all-runnable",
        action="store_true",
        help="include the advanced disclosed cases",
    )
    p.add_argument("--seeds", nargs="+", type=int, choices=[11, 29], default=[11, 29])
    p.add_argument(
        "--recorded-prior-bank", type=Path, help="frozen development bank for dev-prior"
    )
    p.add_argument("--slots", type=int, default=4)
    args = p.parse_args()
    args.cases = args.cases or (list(cases) if args.all_runnable else default_cases)
    if args.recorded_prior_bank is not None and "dev-prior" not in args.cases:
        p.error("--recorded-prior-bank requires dev-prior in the selected cases")
    if args.mode == "run" and not args.bin_dir:
        p.error("--bin-dir required to run")
    if (
        len(set(args.cases)) != len(args.cases)
        or len(set(args.seeds)) != len(args.seeds)
        or args.slots < 1
    ):
        p.error("use unique cases, unique seeds and positive slots")
    args.output.mkdir(parents=True, exist_ok=False)
    source_digest = sha256(args.checkpoint)
    world, actor = read_world(args.checkpoint)
    index = {}
    errors = {}
    for case in args.cases:
        bank = args.recorded_prior_bank if case == "dev-prior" else None
        case_dir = args.output / case
        case_dir.mkdir()
        directory = case_dir / "designs"
        directory.mkdir()
        total = 0
        for seed in args.seeds:
            if case in EPISODE_ARMS:
                plans = {}
                for side, reverse, arm in product(
                    (1, -1), (False, True), EPISODE_ARMS[case]
                ):
                    key = f"{case}-{seed}-{side}-{int(reverse)}-{arm}"
                    phases, design = episode(
                        actor,
                        case,
                        arm,
                        seed,
                        side,
                        reverse,
                        "recorded" if bank is not None else "local",
                    )
                    plans[key] = dict(phases=phases, design=design)
                total += len(plans)
                save(directory / f"{seed}.json", plans)
            else:
                rooms, bindings = build(world, actor, case, seed)
                total += len(rooms)
                save(directory / f"{seed}.json", dict(suite=rooms, bindings=bindings))
        index[case] = dict(
            weight=cases[case]["weight"],
            families=1,
            cells=total,
            design_sha256={
                seed: sha256(directory / f"{seed}.json") for seed in args.seeds
            },
        )
        if args.mode == "run":
            binary = (
                "qualia_v3_stage" if case in EPISODE_ARMS else "hot_weight_workbench"
            )
            program = (
                "run_qualia_v3_episodes.py"
                if case in EPISODE_ARMS
                else "run_qualia_v3_cases.py"
            )
            exe = args.bin_dir / (binary + (".exe" if sys.platform == "win32" else ""))
            if not exe.is_file():
                raise FileNotFoundError(exe)
            index[case]["binary_sha256"] = sha256(exe)
            if bank is not None:
                index[case]["recorded_prior_bank_sha256"] = sha256(bank)
            cmd = [
                sys.executable,
                SCRIPTS / program,
                exe,
                args.checkpoint,
                case_dir / "run",
                "--cases",
                case,
                "--seeds",
                *map(str, args.seeds),
            ]
            if case in VARIANTS or case in ADVANCED_ROOM_VARIANTS:
                cmd += ["--slots", str(args.slots)]
            if bank is not None:
                cmd += ["--recorded-prior-bank", bank]
            with (case_dir / "run.log").open("x") as log:
                code = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT
                ).returncode
            if sha256(exe) != index[case]["binary_sha256"]:
                raise ValueError(f"{case}: evaluator binary changed during run")
            if bank is not None and sha256(bank) != index[case]["recorded_prior_bank_sha256"]:
                raise ValueError(f"{case}: recorded prior bank changed during run")
            if code:
                errors[case] = code
            index[case]["rehearsal"] = case_result(
                case_dir / "run", case, cases[case]["weight"], args.seeds
            )
            print(
                case,
                "finished" if not code else f"unresolved (exit {code})",
                flush=True,
            )
    if sha256(args.checkpoint) != source_digest:
        raise ValueError("source checkpoint changed during the run")
    index_path = args.output / "index.json"
    save(
        index_path,
        dict(
            mode=args.mode,
            rubric_sha256=MANIFEST,
            source_sha256=source_digest,
            seeds=args.seeds,
            covered_rubric_weight=sum(cases[k]["weight"] for k in index),
            cases=index,
            run_errors=errors,
            master_score=None,
        ),
    )
    if args.mode == "run":
        # Import after the roster is available to the full rubric loader.
        from qualia_v3_scorecard import Scorecard, write_scorecard

        card = Scorecard(source_digest)
        card.bench(index_path)
        write_scorecard(args.output / "scorecard.json", card.report())
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
