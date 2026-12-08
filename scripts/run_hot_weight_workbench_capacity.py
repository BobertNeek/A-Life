#!/usr/bin/env python3
"""Exercise the physical hot_weight_workbench daemon at its advertised room and slot limits."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import time


@contextmanager
def daemon(binary, run_dir, name):
    with (run_dir / f"{name}.stderr.log").open("w", encoding="utf-8") as stderr:
        with subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=stderr, text=True, encoding="utf-8",
        ) as process:
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.stdin.close()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


class Client:
    def __init__(self, process, run_dir, name):
        self.process = process
        self.run_dir = run_dir
        self.name = name
        self.sequence = 0

    def call(self, op, **args):
        self.sequence += 1
        request_id = f"{self.name}-{self.sequence:02d}-{op}"
        print(f"{request_id} started", flush=True)
        start = time.perf_counter()
        request = dict(schema=1, id=request_id, op=op, args=args)
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        response_line = self.process.stdout.readline()
        elapsed = time.perf_counter() - start
        if not response_line:
            raise RuntimeError(f"{request_id}: daemon closed stdout, see {self.name}.stderr.log")
        response = json.loads(response_line)
        evidence = dict(request=request, wall_seconds=elapsed, response=response)
        (self.run_dir / f"{request_id}.json").write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8",
        )
        print(f"{request_id} finished in {elapsed:.3f}s", flush=True)
        if response["id"] != request_id or not response["ok"]:
            raise RuntimeError(f"{request_id}: {response}")
        return response["result"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def room(index):
    setups = (
        {"kind": "saved_life_baseline"},
        {"kind": "cue_free_food"},
        {"kind": "navigation_task", "task": {
            "kind": "two_turn_maze", "rotation_radians": index * math.tau / 64,
            "mirror": bool(index & 4), "prey_speed_per_tick": 0.0,
        }},
        {"kind": "custom_world", "spawn_props": [{
            "kind": "food", "label": f"capacity-food-{index}",
            "position": {"x": 1.0 + index / 64, "y": 0.0, "z": -1.0},
            "nutrition": 0.25, "hazard_pain": 0.0, "radius": 0.2,
        }]},
    )
    return {
        "room_id": f"room-{index:02d}", "setup": setups[index % len(setups)],
        "assertions": [{"kind": "require_alive_at_end"}],
    }


def evaluate(client, cut_id, suite, slots, decisions, revision):
    result = client.call(
        "evaluate", cut_id=cut_id, plasticity_mode="active",
        max_decisions=decisions, max_world_ticks=decisions,
    )
    rooms = result["rooms"]
    telemetry = result["submission_telemetry"]
    print(json.dumps(dict(
        cut=cut_id, revision=result["revision"], rooms=len(rooms),
        decisions=sum(item["decisions_executed"] for item in rooms),
        world_ticks=sum(item["world_ticks_executed"] for item in rooms),
        waves=result["wave_count"], gpu_wall_ns=result["measured_gpu_wall_ns"],
        telemetry=telemetry, memory=result["memory_accounting"],
    )), flush=True)
    require(result["revision"] == revision, "evaluation used the wrong policy revision")
    require(result["admitted_wave_slots"] == slots, "admission changed during evaluation")
    require({r["room_id"] for r in rooms} == {r["room_id"] for r in suite}, "missing or extra rooms")
    require(result["wave_count"] == math.ceil(len(suite) / slots), "unexpected wave count")
    require(result["all_passed"], "a room failed its survival assertion")
    require(all(r["decisions_executed"] == r["world_ticks_executed"] == decisions for r in rooms),
            "a room failed to finish the requested decision and world ticks")
    require(int(telemetry["learning_queue_submits"]) >= decisions * result["wave_count"],
            "active learning submissions did not cover every wave tick")
    return result


def make_edits(client):
    edits = []
    for head in (None, "action_candidate", "speech_payload", "memory_context", "cognitive_context"):
        filters = {"kind": "recurrent"} if head is None else {"decoder_head": head}
        rows = client.call("list_synapses", limit=16, **filters)["rows"]
        for row in rows:
            old_bits = row["genetic_weight_bits"]
            old = struct.unpack("<f", struct.pack("<I", old_bits))[0]
            seed = -0.01 if row["sign_policy"] == "strict_negative" else 0.01
            new = old * 0.875 if old else seed
            new_bits = struct.unpack("<I", struct.pack("<f", new))[0]
            if old_bits != new_bits:
                edits.append(dict(index=row["index"], old_bits=old_bits, new_bits=new_bits))
        print(f"{head or 'recurrent'}: selected {len(rows)} weight rows", flush=True)
    require(edits, "checkpoint has no editable synapses")
    return sorted(edits, key=lambda edit: edit["index"])


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(binary, source, run_dir, expected_adapter):
    run_dir.mkdir()
    copy = run_dir / "source.alife-checkpoint"
    shutil.copyfile(source, copy)
    digest = sha256(copy)
    (run_dir / "inputs.json").write_text(json.dumps({
        "binary": str(binary), "binary_sha256": sha256(binary),
        "source": str(source), "source_sha256": digest,
    }, indent=2) + "\n", encoding="utf-8")
    with daemon(binary, run_dir, "live") as process:
        client = Client(process, run_dir, "live")
        limits = client.call("capabilities")["limits"]
        requested = limits["max_parallel_slots"]
        decisions = limits["max_decisions"]
        suite = [room(index) for index in range(limits["max_suite_rooms"])]
        load_args = dict(max_parallel_slots=requested,
                         max_vram_snapshot_cache_bytes=limits["max_vram_snapshot_cache_bytes"])
        imported = client.call("load_checkpoint", checkpoint_path=str(copy), **load_args)
        slots = imported["admitted_wave_slots"]
        print(json.dumps(dict(requested_slots=requested, admitted_slots=slots,
                              rooms=len(suite), decisions_per_room=decisions,
                              synapses=imported["synapse_count"], hardware=imported["hardware"])),
              flush=True)
        require(expected_adapter in imported["hardware"]["adapter_name"], "unexpected GPU adapter")
        client.call("capture_cut", cut_id="suite", suite=suite)
        evaluate(client, "suite", suite, slots, decisions, "0")

        live_suite = suite[:slots]
        live_cut = "suite"
        if len(suite) > slots:
            live_cut = "resident-wave"
            client.call("capture_cut", cut_id=live_cut, suite=live_suite)
            evaluate(client, live_cut, live_suite, slots, decisions, "0")

        edits = make_edits(client)
        patched = client.call("patch_weights", expected_revision="0",
                              scope="recurrent_and_decoder", edits=edits)
        require(patched["changed_weights"] == len(edits), "patch did not apply every edit")
        live = evaluate(client, live_cut, live_suite, slots, decisions, patched["revision"])
        require(live["memory_accounting"]["active_clone_slots"] == slots,
                "the edited wave did not keep all slots resident")
        require(int(live["submission_telemetry"]["policy_broadcast_queue_submits"]) > 0,
                "the new policy did not reach the resident GPU slots")
        if live_cut != "suite":
            evaluate(client, "suite", suite, slots, decisions, patched["revision"])

        recipe = client.call("export_recipe", output_path=str(run_dir / "recipe.json"))
        require(recipe["recipe"]["edits"] == edits, "recipe edit bits differ")
        exported = client.call("export_checkpoint", output_dir=str(run_dir / "export"))
        require(exported["cold_verified"] and exported["source_unchanged"],
                "export failed internal cold verification or changed its source")
        client.call("shutdown")
        require(process.wait(timeout=30) == 0, "live daemon failed to shut down")

    with daemon(binary, run_dir, "cold") as process:
        client = Client(process, run_dir, "cold")
        reopened = client.call("load_checkpoint", checkpoint_path=exported["calibrated_checkpoint_path"],
                               **load_args)
        require(reopened["world_tick"] == imported["world_tick"], "cold export moved the source tick")
        require(reopened["base_phenotype_hash"] == patched["phenotype_hash"],
                "cold-reopened phenotype differs from the patched phenotype")
        require(reopened["hardware"]["adapter_name"] == imported["hardware"]["adapter_name"],
                "cold reopen selected a different adapter")
        require(reopened["admitted_wave_slots"] == slots, "cold reopen changed admission")
        client.call("capture_cut", cut_id="cold-suite", suite=suite)
        evaluate(client, "cold-suite", suite, slots, decisions, "0")
        client.call("shutdown")
        require(process.wait(timeout=30) == 0, "cold daemon failed to shut down")

    require(sha256(source) == sha256(copy) == digest, "source checkpoint bytes changed")
    print("Full-capacity daemon run passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="path to the built physical-adapter daemon")
    parser.add_argument("checkpoint", type=Path, help="eligible marked same-individual checkpoint")
    parser.add_argument("output", type=Path, help="new directory for the disposable copy and receipts")
    parser.add_argument("--adapter", default="RTX 3050", help="expected adapter name substring")
    args = parser.parse_args()
    start = time.perf_counter()
    try:
        run(args.binary.resolve(strict=True), args.checkpoint.resolve(strict=True),
            args.output.resolve(), args.adapter)
    finally:
        print(f"Total wall time {time.perf_counter() - start:.3f}s", flush=True)


if __name__ == "__main__":
    main()
