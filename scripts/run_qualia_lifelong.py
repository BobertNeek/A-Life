"""Run two compound habitats from an ordinary GPU save, with matched reversal and sham histories.

Usage: python scripts/run_qualia_lifelong.py CHECKPOINT qualia_v3_stage OUTPUT
The native qualia_v3_stage producer used for this protocol is from A-Life commit
cdc54cb25180331756aa34a17c655faea4ac4cd0, built with hot-weight-workbench.
Each completed phase is an independently reopenable native save. All private evidence
stays under OUTPUT. On Windows this process gives its native child idle GPU priority.
"""

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from qualia_lifelong_habitat import (
    long_habitat,
    population_phases,
    single_phases,
    taste_phases,
)


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(scratch, path)


def execute(binary, args, log, scratch):
    options = {}
    if os.name == "nt":
        options.update(
            creationflags=subprocess.CREATE_NO_WINDOW
            | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        )
    env = dict(
        os.environ,
        ALIFE_SLM_PRIOR="off",
        ALIFE_SLM_PRIOR_BACKEND="off",
        TMP=str(scratch),
        TEMP=str(scratch),
        TMPDIR=str(scratch),
    )
    with (
        log.open("xb") as errors,
        subprocess.Popen(
            [binary, *args],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            **options,
        ) as proc,
    ):
        priority = None
        if os.name == "nt":
            from ctypes import wintypes

            g = ctypes.WinDLL("gdi32")
            handle = wintypes.HANDLE(int(proc._handle))
            p = ctypes.c_int(-1)
            try:
                # WDDM can return STATUS_INVALID_PARAMETER until the native child
                # creates its adapter. Input admission errors may exit before then.
                until = time.monotonic() + 30
                while proc.poll() is None:
                    set_status = g.D3DKMTSetProcessSchedulingPriorityClass(handle, 0)
                    get_status = g.D3DKMTGetProcessSchedulingPriorityClass(
                        handle, ctypes.byref(p)
                    )
                    if (set_status, get_status, p.value) == (0, 0, 0):
                        priority = p.value
                        break
                    if time.monotonic() >= until:
                        raise RuntimeError(
                            f"GPU priority admission failed: {set_status}, {get_status}"
                        )
                    time.sleep(0.15)
            except BaseException:
                proc.kill()
                raise
        if proc.wait():
            raise RuntimeError(f"native stage failed; see {log}")
        return priority


def run_stage(binary, source, folder, phase, nonce, population=False):
    name, ticks, recipe = phase
    folder = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    proof = folder / "sealed.json"
    source_hash = digest(source)
    specification = {
        "name": name,
        "ticks": ticks,
        "recipe": recipe,
        "population": population,
        "nonce": nonce,
    }
    if proof.exists():
        r = read(proof)
        if (
            r["specification"] != specification
            or r["source"] != source_hash
            or r["runner"] != digest(binary)
            or digest(folder / r["endpoint"]) != r["sha256"]
            or digest(folder / r["trace"]) != r["trace_sha256"]
        ):
            raise ValueError(f"changed sealed input or evidence: {folder}")
        return folder / r["endpoint"], r
    if shutil.disk_usage(folder).free < 11 * 1024**3:
        raise OSError("native evidence reserve reached")
    attempt = Path(tempfile.mkdtemp(dir=folder, prefix="native-"))
    target = attempt / "run"
    args = []
    if population:
        args.append("--population")
        request = recipe
    else:
        now = int(time.time())
        request = {
            "retention": {
                "schema": 2,
                "evaluation_nonce": nonce,
                "max_decisions": min(256, ticks),
                "max_world_ticks": ticks,
                "deadline_unix_seconds": now + 590,
                "finalization_deadline_unix_seconds": now + 710,
                "max_output_bytes": 2**30,
            },
            "stage": recipe,
        }
        if name == "trail":
            request["retention"]["navigation_task"] = {
                "kind": "doorway_chambers",
                "rotation_radians": 0.12,
                "mirror": nonce == 29,
                "prey_speed_per_tick": 0.0,
            }
    req = attempt / "request.json"
    save(req, request)
    qos = execute(binary, [*args, source, target, req], attempt / "stderr.log", attempt)
    receipt = read(
        target / ("population.receipt.json" if population else "retention.json")
    )
    if population:
        endpoint = target / receipt["endpoint"]
        end_hash = receipt["endpoint_sha256"]
        trace = target / "population.jsonl"
        raw_hash = receipt["trace_sha256"]
        start, end = receipt["opening_tick"], receipt["end_tick"]
        residents = read(endpoint)["world"]["organism_records"]
        focal = next(
            (c for c in residents if c["organism_id"] == recipe["actor"]), None
        )
        alive = None if focal is None else focal["lifecycle"] == "Alive"
    else:
        if not receipt["gpu_restored"] or not receipt["qualified"]:
            raise ValueError(f"unqualified native stage at {target}")
        endpoint = target / "final.alife-checkpoint"
        end_hash = receipt["final_endpoint"]["sha256"]
        trace = target / "intervals.jsonl"
        raw_hash = receipt["interval_evidence"]["sha256"]
        start = receipt["source_world_tick"]
        end = start + receipt["world_ticks"]
        alive = receipt["alive"]
    if (
        receipt["source_sha256"] != source_hash
        or digest(endpoint) != end_hash
        or digest(trace) != raw_hash
    ):
        raise ValueError(f"source, endpoint or interval digest mismatch at {target}")
    packed = attempt / "intervals.jsonl.gz"
    count = 0
    with trace.open("rb") as raw, gzip.open(packed, "xb", compresslevel=1) as out:
        for line in raw:
            f = json.loads(line)
            t = f["tick"] if population else f["before"]["tick"]
            if t != start + count or (not population and f["after"]["tick"] != t + 1):
                raise ValueError("native tick sequence is discontinuous")
            out.write(line)
            count += 1
    if count != end - start or count > ticks:
        raise ValueError("invalid native interval count")
    with gzip.open(packed, "rb") as check:
        if hashlib.file_digest(check, "sha256").hexdigest() != raw_hash:
            raise ValueError("trace compression mismatch")
    r = {
        "specification": specification,
        "source": source_hash,
        "runner": digest(binary),
        "sha256": end_hash,
        "endpoint": str(endpoint.relative_to(folder)),
        "trace": str(packed.relative_to(folder)),
        "trace_sha256": digest(packed),
        "native_trace_sha256": raw_hash,
        "start": start,
        "end": end,
        "alive": alive,
        "idle_gpu_priority": qos,
    }
    save(proof, r)
    trace.unlink()
    print(name, start, end, alive, end_hash[:10], flush=True)
    return endpoint, r


def focal_present(endpoint, actor):
    return any(c["organism_id"] == actor for c in read(endpoint)["creatures"])


def continuation(binary, root, folder, seed, actor, shared, opening, phases):
    endpoint, prior = shared, opening
    chain = [
        str(
            (
                root / str(seed) / opening["specification"]["name"] / "sealed.json"
            ).relative_to(root)
        )
    ]
    terminal = "horizon"
    for phase, population in phases:
        if prior["alive"] is False:
            terminal = "focal_dead"
            break
        source = endpoint
        endpoint, row = run_stage(binary, source, folder, phase, seed, population)
        if row["start"] != prior["end"]:
            raise ValueError("world clock changed at reopen")
        chain.append(str((folder / phase[0] / "sealed.json").relative_to(root)))
        prior = row
        if population and not focal_present(endpoint, actor):
            terminal = "focal_absent_from_population_save"
            break
        if row["alive"] is False:
            terminal = "focal_dead"
            break
    save(
        folder.with_suffix(".json"),
        {
            "chain": chain,
            "start": opening["start"],
            "end": prior["end"],
            "terminal": terminal,
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "binary", "output"):
        ap.add_argument(field, type=Path)
    ap.add_argument("--seeds", type=int, choices=[11, 29], nargs="+", default=[11, 29])
    ap.add_argument("--actor", type=int, default=3)
    ap.add_argument(
        "--protocol",
        choices=["compound", "taste", "reopen", "all", "ten-minutes"],
        default="all",
        help="ten-minutes runs the continuous life for 12,000 ticks or until the focal creature is lost",
    )
    a = ap.parse_args()
    source = a.checkpoint.resolve()
    binary = a.binary.resolve()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        dest = root / str(seed)
        dest.mkdir(exist_ok=True)
        shared, opening = run_stage(
            binary, source, dest, single_phases(seed, "sham")[0], seed
        )
        if a.protocol == "ten-minutes":
            continuation(
                binary,
                root,
                dest / "long-habitat",
                seed,
                a.actor,
                shared,
                opening,
                long_habitat(seed, a.actor),
            )
            continue
        if a.protocol in ("reopen", "all"):
            quiet = single_phases(seed, "sham")[2][2]
            for name, intervals in (
                ("unbroken", [256]),
                ("repeat-unbroken", [256]),
                ("extra-reopen", [128, 128]),
            ):
                phases = [
                    ((f"quiet-{i + 1}", n, quiet), False)
                    for i, n in enumerate(intervals)
                ]
                continuation(
                    binary, root, dest / name, seed, a.actor, shared, opening, phases
                )
        if a.protocol in ("taste", "all"):
            for rich in (True, False):
                first, *rest = taste_phases(seed, rich)
                cut, begin = run_stage(binary, source, dest, first, seed)
                folder = dest / ("rich-taste" if rich else "lean-taste")
                continuation(
                    binary,
                    root,
                    folder,
                    seed,
                    a.actor,
                    cut,
                    begin,
                    [(phase, False) for phase in rest],
                )
        if a.protocol in ("reopen", "taste"):
            continue
        for history in ("reversal", "sham"):
            solo = single_phases(seed, history)[1:]
            phases = [(phase, False) for phase in solo] + [
                (phase, True) for phase in population_phases(seed, a.actor)
            ]
            continuation(
                binary, root, dest / history, seed, a.actor, shared, opening, phases
            )
        phases = [(phase, True) for phase in population_phases(seed, a.actor)]
        continuation(
            binary, root, dest / "early-peer", seed, a.actor, shared, opening, phases
        )
    if digest(source) != opening["source"]:
        raise ValueError("source changed during run")


if __name__ == "__main__":
    main()
