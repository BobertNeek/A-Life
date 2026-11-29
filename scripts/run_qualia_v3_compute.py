"""Run the disclosed Qualia rendered compute cells in the production frontend."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

from run_hot_weight_workbench_capacity import sha256

POPULATIONS = (1, 10, 25, 50)
REFERENCE_WIDTH, REFERENCE_HEIGHT = 1920, 1080
MAX_PAID_DECISIONS_PER_STAGE = 4096
MAX_WORLD_TICKS_PER_STAGE = 65536
RENDER_STARTUP_AND_DRAIN_SECONDS = 900


def nvidia_metrics():
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).splitlines()
        return {
            index: dict(
                name=name,
                memory_total_mib=int(total),
                memory_used_mib=int(used),
                driver=driver,
            )
            for index, name, total, used, driver in (row.split(", ") for row in lines)
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("faults", wintypes.DWORD),
        ("peak_resident", ctypes.c_size_t),
        ("resident", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t),
        ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t),
        ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile", ctypes.c_size_t),
        ("peak_pagefile", ctypes.c_size_t),
    ]


def peak_process_memory(pid):
    if os.name != "nt":
        try:
            status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        row = next(
            (line.split() for line in status.splitlines() if line.startswith("VmHWM:")),
            None,
        )
        return int(row[1]) * 1024 if row else None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemory),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        info = ProcessMemory()
        info.size = ctypes.sizeof(info)
        return (
            info.peak_resident
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(info), info.size)
            else None
        )
    finally:
        kernel.CloseHandle(handle)


def save(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
        output.write("\n")


def cohort(receipt):
    opening = {
        life["organism_id"]: life for life in receipt["resident_progress"]["baseline"]
    }
    subjects = []
    for life in receipt["resident_progress"]["completed"]:
        if (start := opening.get(life["organism_id"])) is None:
            continue
        ticks = life["survival_ticks"] - start["survival_ticks"]
        dispatches = life["gpu_dispatches"] - start["gpu_dispatches"]
        food = life["food_success"]["sum_q16"] - start["food_success"]["sum_q16"]
        movement = life["movement"]["sum_q16"] - start["movement"]["sum_q16"]
        subjects.append(
            dict(
                organism_id=life["organism_id"],
                lived_ticks=ticks,
                gpu_dispatches=dispatches,
                food_success_q16=food,
                measured_motion_q16=movement,
            )
        )
    return subjects


def matched_cost_comparisons(cells):
    comparisons = []
    for key, candidate in cells.items():
        if not key.endswith("-candidate"):
            continue
        prefix = key.removesuffix("-candidate")
        for mode in ("baseline", "ablation", "smaller"):
            reference = cells.get(f"{prefix}-{mode}")
            if reference is None:
                continue
            costs = ("active_synapse_visits", "peak_resident_bytes", "tick_p95_ms", "frame_p95_ms")
            gains = ("useful_live_subjects", "achieved_hz")
            same_workload = all(candidate[k] == reference[k] for k in ("renderer", "adapter", "population", "seed"))
            values = {k: [candidate[k], reference[k]] for k in (*costs, *gains)}
            complete = same_workload and all(a is not None and b is not None for a, b in values.values())
            dominates = complete and all(reference[k] <= candidate[k] for k in costs) and all(
                reference[k] >= candidate[k] for k in gains
            ) and any(a != b for a, b in values.values())
            comparisons.append(dict(candidate=key, reference=f"{prefix}-{mode}", same_workload=same_workload,
                                    reference_dominates=dominates if complete else None, measurements=values))
    return comparisons


def paid_work_stages(receipt):
    stages = receipt.get("paid_work_stages")
    if not stages:
        raise RuntimeError("rendered receipt has no native bounded paid-work stages")
    next_tick = receipt["world_tick"]["start"]
    for stage in stages:
        if (
            stage["opening_tick"] != next_tick
            or not 0 < stage["end_tick"] - next_tick <= MAX_WORLD_TICKS_PER_STAGE
            or not 0 <= stage["paid_decisions"] <= MAX_PAID_DECISIONS_PER_STAGE
        ):
            raise RuntimeError(
                "rendered paid-work stages exceed their tick or decision budget"
            )
        next_tick = stage["end_tick"]
    if (
        next_tick != receipt["world_tick"]["end"]
        or sum(stage["active_synapse_visits"] for stage in stages)
        != receipt["active_synapse_visits"]
    ):
        raise RuntimeError("rendered paid-work stages do not cover the native interval")
    return stages


def render_cell(
    binary, workspace, output, population, seed, founder, seconds, revision
):
    output.mkdir()
    output = output.resolve()
    founder_digest = None
    if founder.startswith(("n2048:", "n2048-experimental:")):
        kind, path = founder.split(":", 1)
        founder_path = Path(path).resolve(strict=True)
        founder_digest = sha256(founder_path)
        founder = f"{kind}:{founder_path}"
    settings = output / "workbench-settings.json"
    args = [
        str(binary),
        "production-voxel",
        "--new-game",
        "--seed",
        str(seed),
        "--founder",
        founder,
        "--profile",
        "MinSpecComfort1080p",
        "--population",
        str(population),
        "--resolution",
        f"{REFERENCE_WIDTH}x{REFERENCE_HEIGHT}",
        "--brain-policy",
        "gpu-required",
        "--graphics-backend",
        "vulkan",
        "--require-gpu",
        "--run-mode",
        "1x",
        "--record-performance",
        "--ui-settings",
        str(settings),
    ]
    save(
        output / "launch.json",
        dict(args=args, revision=revision, measurement_seconds=seconds),
    )
    env = {
        **os.environ,
        "ALIFE_PHASE31_SOURCE_HEAD": revision,
        "ALIFE_PHASE31_MEASUREMENT_SECONDS": str(seconds),
        "ALIFE_SLM_PRIOR": "off",
        "ALIFE_SLM_PRIOR_BACKEND": "off",
    }
    peak = None
    gpu_peaks = {}
    next_sample = 0.0
    with (
        (output / "frontend.log").open("x") as log,
        subprocess.Popen(
            args, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT
        ) as process,
    ):
        # Large cohorts publish and reload an exact GPU save before warmup.
        deadline = time.monotonic() + seconds + RENDER_STARTUP_AND_DRAIN_SECONDS
        while process.poll() is None:
            if time.monotonic() > deadline:
                process.terminate()
                process.wait(timeout=30)
                raise RuntimeError(
                    "production frontend did not publish its timed receipt"
                )
            sample = peak_process_memory(process.pid)
            if sample is not None:
                peak = max(peak or 0, sample)
            if time.monotonic() >= next_sample:
                for index, row in nvidia_metrics().items():
                    gpu_peaks[index] = max(
                        gpu_peaks.get(index, 0), row["memory_used_mib"]
                    )
                next_sample = time.monotonic() + 10.0
            time.sleep(1)
        if process.returncode:
            raise RuntimeError(
                f"production frontend exited {process.returncode}; see frontend.log"
            )
    path = (
        output
        / "target/artifacts/phase31-performance"
        / f"phase31-before-release-population-{population}.json"
    )
    receipt = json.loads(path.read_bytes())
    sim, tick = receipt["simulation"], receipt["completed_tick"]
    if (
        receipt["source_head"] != revision
        or receipt["population"] != population
        or receipt["resolution"] != [REFERENCE_WIDTH, REFERENCE_HEIGHT]
        or receipt["measurement_seconds"] < seconds
        or not sim["wall_time_paced"]
        or sim["configured_tps"] != 20
        or sim["completed_world_ticks"] != tick["count"]
        or receipt["teacher_exposures"]
        or (receipt["semantic_prior"] or {}).get("requests", 0)
    ):
        raise RuntimeError(
            "native performance receipt does not match the disclosed workload"
        )
    if (
        subprocess.check_output(
            ["git", "-C", workspace, "rev-parse", "HEAD"], text=True
        ).strip()
        != revision
    ):
        raise RuntimeError("workspace revision changed during rendered campaign")
    if founder_digest is not None and sha256(founder_path) != founder_digest:
        raise RuntimeError("founder asset changed during rendered campaign")
    stages = paid_work_stages(receipt)
    lives = cohort(receipt)
    return dict(
        seed=seed,
        population=population,
        founder=founder,
        founder_sha256=founder_digest,
        renderer=receipt["backend"],
        adapter=receipt["adapter"],
        seconds=receipt["measurement_seconds"],
        achieved_hz=sim["achieved_tps"],
        tick_p50_ms=tick["p50_ms"],
        tick_p95_ms=tick["p95_ms"],
        frame_p50_ms=receipt["frame"]["p50_ms"],
        frame_p95_ms=receipt["frame"]["p95_ms"],
        frame_count=receipt["frame"]["count"],
        average_fps=receipt["frame"]["count"] / receipt["measurement_seconds"],
        paid_work_stages=stages,
        active_synapse_visits=receipt["active_synapse_visits"],
        peak_resident_bytes=peak,
        adapter_peak_memory_used_mib=gpu_peaks,
        native_receipt_sha256=sha256(path),
        lives=lives,
        useful_live_subjects=sum(
            x["lived_ticks"] == sim["completed_world_ticks"]
            and x["gpu_dispatches"] > 0
            and x["food_success_q16"] > 0
            and x["measured_motion_q16"] > 0
            for x in lives
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--ablation")
    parser.add_argument("--smaller", default="builtin-nano512")
    parser.add_argument(
        "--populations", type=int, choices=POPULATIONS, nargs="+", default=POPULATIONS
    )
    parser.add_argument(
        "--seeds", type=int, choices=(11, 29), nargs="+", default=(11, 29)
    )
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument(
        "--cell", help="one case key such as dev-compute-11-1-candidate"
    )
    args = parser.parse_args()
    if not 300 <= args.seconds <= 600:
        parser.error("rendered measurements require 300 to 600 seconds per cell")
    workspace = Path(__file__).resolve().parent.parent
    revision = subprocess.check_output(
        ["git", "-C", workspace, "rev-parse", "HEAD"], text=True
    ).strip()
    binary = args.game_binary.resolve(strict=True)
    args.output.mkdir()
    hardware = dict(
        os=platform.platform(),
        machine=platform.machine(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        adapters=nvidia_metrics(),
    )
    results = {}
    for seed in dict.fromkeys(args.seeds):
        for population in dict.fromkeys(args.populations):
            for condition in ("candidate", "baseline", "ablation", "smaller"):
                if founder := getattr(args, condition):
                    key = f"dev-compute-{seed}-{population}-{condition}"
                    if args.cell and key != args.cell:
                        continue
                    folder = args.output / key
                    print(key, flush=True)
                    result = render_cell(
                        binary,
                        workspace,
                        folder,
                        population,
                        seed,
                        founder,
                        args.seconds,
                        revision,
                    )
                    save(folder / "behavior.json", result)
                    results[key] = result
    if not results:
        parser.error("requested rendered cell is not in the selected layout")
    save(
        args.output / "report.json",
        dict(
            source_head=revision,
            executable_sha256=sha256(binary),
            hardware=hardware,
            cells=results,
            matched_cost_comparisons=matched_cost_comparisons(results),
            official_points=None,
        ),
    )


if __name__ == "__main__":
    main()
