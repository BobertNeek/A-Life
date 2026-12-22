"""Measure an N2048 checkpoint on the GPU, without changing or training it."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile

from n2048_rooms import EAT_INTERACTION_PROTOCOL, ROOM_REVISION, batches, suite
from n2048_scoring import (DEV_SEEDS, PRIVATE_TRIALS, FULL_TICKS, SCREEN_TICKS,
                            grade_rooms, grade_island, score)
from run_hot_weight_workbench_capacity import Client, daemon, sha256


def measure_rooms(binary, checkpoint, digest, seed, folder):
    rooms = suite(checkpoint, seed)
    rows = {}
    with daemon(binary, folder, "rooms") as process:
        client = Client(process, folder, "rooms")
        loaded = client.call("load_checkpoint", checkpoint_path=str(checkpoint),
                             max_parallel_slots=48, max_vram_snapshot_cache_bytes="1073741824")
        if loaded["source_sha256"] != digest or loaded["synapse_count"] != 32768:
            raise ValueError("Expected the original Standard2048 checkpoint")
        for horizon, batch in batches(rooms):
            cut_id = f"probe-{horizon}"
            cut = client.call("capture_cut", cut_id=cut_id, suite=batch,
                              biochemical_atp=True, controlled_gpu_time_ns="0")
            if not cut["biochemical_atp"] or cut["captured_at_revision"] != loaded["revision"]:
                raise ValueError("Wrong ATP policy or brain revision")
            result = client.call("evaluate", cut_id=cut_id, max_decisions=horizon,
                                 max_world_ticks=8*horizon, plasticity_mode="active",
                                 include_decision_traces=True, controlled_gpu_time_ns="0")
            if (result["cut_id"] != cut_id or result["revision"] != loaded["revision"]
                    or result["plasticity_mode"] != "active" or len(result["rooms"]) != len(batch)
                    or {r["room_id"] for r in result["rooms"]} != {r["room_id"] for r in batch}):
                raise ValueError("Workbench changed the trial or omitted rooms")
            for row in result["rooms"]:
                n = row["decisions_executed"]
                if (n != len(row["decision_traces"]) or n != row["world_ticks_executed"]
                        or (row["alive_at_end"] and n != horizon)):
                    raise ValueError(f"Incomplete run in {row['room_id']}")
                rows[row["room_id"]] = row
    sides = {}
    for side, setups in rooms.items():
        sides[side] = grade_rooms({k: rows[f"{side}-{k}"] for k in setups})
    return sides, loaded["hardware"]


def measure_island(binary, checkpoint, seed, ticks, stall_control=None):
    print(f"Island, four juvenile founders, {ticks} ticks", flush=True)
    command = [binary, "--checkpoint", checkpoint, "--seed", str(seed),
               "--ticks", str(ticks), "--founders", "4", "--habitat", "island",
               "--natural-supplies", "--no-mutations"]
    if stall_control is not None:
        command.extend(["--stall-control", stall_control])
    run = subprocess.run(command, stdout=subprocess.PIPE, check=True)
    return json.loads(run.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--bin-dir", type=Path, required=True, help="Directory with both native executables")
    p.add_argument("--output", type=Path, required=True, help="New directory outside the checkpoint")
    p.add_argument("--ask-on-stall", action="store_true",
                   help="Pause on checkpoint timeouts and wait for a supervisor's wait/stop reply")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--qualify", action="store_true", help="Full horizons and fresh private trials")
    mode.add_argument("--public-full", action="store_true", help="Full lifetimes on the two public seeds")
    mode.add_argument("--rooms-only", action="store_true", help="Quick development check, at most 40 points")
    args = p.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    digest = sha256(checkpoint)
    suffix = ".exe" if os.name == "nt" else ""
    bench = (args.bin_dir / ("hot_weight_workbench" + suffix)).resolve(strict=True)
    island = (args.bin_dir / ("generational_survivor_eval" + suffix)).resolve()
    fingerprints = {"workbench": sha256(bench)}
    if not args.rooms_only:
        fingerprints["island"] = sha256(island)
    os.environ.update(ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    seeds = list(DEV_SEEDS)
    if args.qualify:
        seeds.extend(secrets.SystemRandom().sample(range(1000000, 2**31), PRIVATE_TRIALS))
    ticks = FULL_TICKS if args.qualify or args.public_full else SCREEN_TICKS
    trials = []
    for index, seed in enumerate(seeds):
        public = index < len(DEV_SEEDS)
        # Never put private layouts, seeds or action traces into a coaching report.
        with tempfile.TemporaryDirectory(dir=output) as work:
            sides, hardware = measure_rooms(bench, checkpoint, digest, seed, Path(work))
            if public:
                save(output / f"rooms-{seed}.json", {
                    "hardware": hardware, "checkpoint_sha256": digest, "room_revision": ROOM_REVISION,
                    "eat_interaction_protocol": EAT_INTERACTION_PROTOCOL,
                    "orientations": {side: {"rates": {k: float(x) for k, x in rates.items()},
                                            "observations": info}
                                     for side, (rates, info) in sides.items()}})
            cohort = None
            if not args.rooms_only:
                control = output / f"checkpoint-{index + 1}" if args.ask_on_stall else None
                report = measure_island(island, checkpoint, seed, ticks, control)
                if public:
                    save(output / f"island-{seed}.json", report)
                cohort = grade_island(report, digest, seed, ticks)
            trials.append((seed, sides, cohort))
        if sha256(checkpoint) != digest:
            raise ValueError("Checkpoint changed during evaluation")
    result = score(trials, args.qualify)
    result.update(checkpoint_sha256=digest, binaries=fingerprints, hardware=hardware,
                  room_revision=ROOM_REVISION, eat_interaction_protocol=EAT_INTERACTION_PROTOCOL)
    save(output / "score.json", result)
    print(json.dumps(result, indent=2))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
