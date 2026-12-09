"""Admit all requested room fixtures on the real daemon and execute their first native interval."""

import argparse
import os
import tempfile
from pathlib import Path

from qualia_v3.observe import approach_indices
from qualia_v3.scenes import ADVANCED_ROOM_VARIANTS, VARIANTS, build
from qualia_workbench_v3_terrain import read_world
from run_hot_weight_workbench_capacity import daemon, sha256
from run_qualia_v3_cases import Native, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, choices=(11, 29), default=11)
    p.add_argument("--slots", type=int, choices=range(1, 65), default=4)
    p.add_argument(
        "--cases",
        choices=sorted(VARIANTS | ADVANCED_ROOM_VARIANTS),
        nargs="+",
        default=list(VARIANTS),
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    world, actor = read_world(args.checkpoint)
    errors = {}
    report = {}
    with tempfile.TemporaryDirectory(dir=args.output.resolve()) as temp:
        os.environ.update(TMP=temp, TEMP=temp, TMPDIR=temp)
        with daemon(args.binary.resolve(), args.output, "preflight") as proc:
            client = Native(proc, args.output)
            loaded = client.call(
                "load_checkpoint",
                checkpoint_path=str(args.checkpoint.resolve()),
                max_parallel_slots=args.slots,
            )
            for case in args.cases:
                suite, design = build(world, actor, case, args.seed)
                pressure_indices = {}
                try:
                    client.call(
                        "capture_cut",
                        cut_id=case,
                        suite=suite,
                        biochemical_atp=True,
                        controlled_gpu_time_ns="0",
                    )
                    for offset in range(0, len(suite), args.slots):
                        wave = [
                            r["room_id"] for r in suite[offset : offset + args.slots]
                        ]
                        run = client.call(
                            "evaluate",
                            room_ids=wave,
                            cut_id=case,
                            plasticity_mode="active",
                            max_decisions=1,
                            max_world_ticks=1,
                            controlled_gpu_time_ns="0",
                            include_decision_traces=True,
                        )
                        if [r["room_id"] for r in run["rooms"]] != wave or any(
                            len(r["interval_observations"]) != 1 for r in run["rooms"]
                        ):
                            raise ValueError("incomplete native fixture preflight")
                        if case in ("motor-tool", "motor-compose"):
                            for room in run["rooms"]:
                                rid = room["room_id"]
                                binding = design[rid]
                                if binding["arm"] == "silence":
                                    continue
                                frame = room["interval_observations"][0]
                                ids = {
                                    o["slot"]: o["id"] for o in frame["before"]["objects"]
                                }
                                key = binding["side"], binding["arm"], binding["reverse"]
                                role_ids = {
                                    role: ids[binding["roles"][role]] for role in ("cargo", "decoy")
                                }
                                pressure_indices[key] = approach_indices(frame["candidates"], role_ids)
                    for (side, arm, reverse), indices in pressure_indices.items():
                        if reverse:
                            continue
                        alternate = pressure_indices[side, arm, True]
                        if any(
                            not slots or not alternate[role] or slots == alternate[role]
                            for role, slots in indices.items()
                        ):
                            raise ValueError(
                                f"native target indices did not change on {side} {arm}"
                            )
                    report[case] = len(suite)
                except (RuntimeError, ValueError) as err:
                    errors[case] = str(err)
                print(case, errors.get(case, report.get(case)), flush=True)
            client.call("shutdown")
    save(
        args.output / "preflight.json",
        dict(
            hardware=loaded["hardware"],
            source_sha256=sha256(args.checkpoint),
            binary_sha256=sha256(args.binary),
            admitted_rooms=report,
            errors=errors,
            awarded_points=None,
        ),
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
