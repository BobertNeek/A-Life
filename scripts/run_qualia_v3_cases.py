"""Run paired, disclosed behavioral trials against a caller-supplied native Current."""

import argparse
import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

from qualia_v3.scenes import ADVANCED_ROOM_VARIANTS, VARIANTS, build
from qualia_v3.observe import measure
from qualia_v3.judge import summarize
from qualia_workbench_v3_terrain import read_world
from qualia_workbench_v3_screen import MANIFEST
from run_hot_weight_workbench_capacity import daemon, sha256

CARD = (
    Path(__file__).resolve().parents[1]
    / "docs/benchmarks/qualia-capability-v3/qualia-capability-v3.json"
)


def save(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, allow_nan=False, indent=2)


class Native:
    def __init__(self, process, directory):
        self.process = process
        self.directory = directory
        self.sequence = 0

    def call(self, op, **args):
        self.sequence += 1
        key = f"{self.sequence:04}-{op}"
        request = dict(schema=1, id=key, op=op, args=args)
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"native daemon stopped at {key}")
        response = json.loads(line)
        with gzip.open(
            self.directory / (key + ".json.gz"), "xt", encoding="utf-8", compresslevel=1
        ) as out:
            json.dump(
                dict(request=request, response=response), out, separators=(",", ":")
            )
        if response["id"] != key or not response["ok"]:
            raise RuntimeError(f"{key}: {response.get('error')}")
        return response["result"]


def run(args, scratch):
    os.environ.update(TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch))
    return run_trials(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cases",
        choices=sorted(VARIANTS | ADVANCED_ROOM_VARIANTS),
        nargs="+",
        default=list(VARIANTS),
    )
    parser.add_argument(
        "--seeds", type=int, choices=(11, 29), nargs="+", default=[11, 29]
    )
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    if (
        args.slots < 1
        or len(set(args.cases)) != len(args.cases)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("choose positive slots and distinct cases and seeds")
    if sha256(CARD) != MANIFEST:
        raise ValueError("v3 rubric digest differs")
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix="v3-native-"
    ) as scratch:
        run(args, scratch)


def run_trials(args):
    cases = {
        c["id"]: c for d in json.loads(CARD.read_bytes())["domains"] for c in d["cases"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "input.alife-checkpoint"
    shutil.copyfile(args.checkpoint, source)
    digest = sha256(source)
    world, actor = read_world(source)
    report = dict(
        mode="disclosed native trials",
        source_sha256=digest,
        binary_sha256=sha256(args.binary),
        manifest_sha256=MANIFEST,
        results={},
    )
    for case in args.cases:
        for seed in args.seeds:
            key = f"{case}-{seed}"
            directory = args.output / key
            directory.mkdir()
            rooms, design = build(world, actor, case, seed)
            save(directory / "design.json", dict(suite=rooms, bindings=design))
            with daemon(args.binary.resolve(), directory, key) as process:
                client = Native(process, directory)
                loaded = client.call(
                    "load_checkpoint",
                    checkpoint_path=str(source.resolve()),
                    max_parallel_slots=min(len(rooms), args.slots),
                )
                opened = client.call(
                    "capture_cut",
                    cut_id=key,
                    suite=rooms,
                    biochemical_atp=True,
                    controlled_gpu_time_ns="0",
                )
                for rid, layout in opened.get("published_openings", {}).items():
                    if "social_peer" in layout:
                        design[rid]["peer"] = layout["social_peer"]
                    if "route_witness" in layout:
                        design[rid]["roles"]["route"] = layout["route_witness"][1:]
                        design[rid]["route_admitted"] = True
                        design[rid]["cargo_radius"] = layout.get("carried_prop_radius")
                        design[rid]["hazards"] = layout.get("hazard_properties", {})
                        if "after_move_route" in layout:
                            design[rid]["after_move_route"] = layout["after_move_route"]
                        if "pressure_gate" in layout:
                            design[rid]["pressure_gate"] = layout["pressure_gate"]
                budget = cases[case]["budget_per_stage"]
                batch = max(1, min(args.slots, 384 // budget["paid_decisions"]))
                measured = {}
                for offset in range(0, len(rooms), batch):
                    ids = [r["room_id"] for r in rooms[offset : offset + batch]]
                    result = client.call(
                        "evaluate",
                        cut_id=key,
                        room_ids=ids,
                        plasticity_mode="active",
                        controlled_gpu_time_ns="0",
                        max_decisions=budget["paid_decisions"],
                        max_world_ticks=budget["world_ticks"],
                        include_decision_traces=True,
                    )
                    if (
                        result["revision"] != "0"
                        or result["cut_id"] != key
                        or [r["room_id"] for r in result["rooms"]] != ids
                    ):
                        raise RuntimeError("native result differs from request")
                    for row in result["rooms"]:
                        rid = row["room_id"]
                        if (
                            row["alive_at_end"]
                            and row["decisions_executed"] != budget["paid_decisions"]
                        ):
                            raise ValueError("incomplete live episode")
                        measured[rid] = measure(
                            case, row, design[rid], actor["organism_id"]
                        )
                client.call("shutdown")
            if process.returncode:
                raise RuntimeError("daemon exited unsuccessfully")
            summary = dict(
                adapter=loaded["hardware"],
                rooms=len(measured),
                metrics=measured,
                block=summarize(case, design, measured),
            )
            save(directory / "behavior.json", summary)
            report["results"][key] = dict(
                rooms=len(measured), behavior_sha256=sha256(directory / "behavior.json")
            )
            print(key, len(measured), "native rooms completed", flush=True)
    if sha256(source) != digest or sha256(args.checkpoint) != digest:
        raise ValueError("input changed")
    save(args.output / "results.json", report)


if __name__ == "__main__":
    main()
