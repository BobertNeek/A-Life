"""Matched fresh V1/V3 feeding experiment.

Plan and audit are read-only. Run trains and evaluates. Screen verifies an
already frozen study and runs only its evaluator, in a separate new directory.
Resume extends only a verified detached screen after a documented guard stop.
Transfer-plan and transfer-train select the fixed cue-free temperature study.
The latter stops after freezing all four arms for a detached screen.
Transfer-check verifies a guarded training interruption. Transfer-resume
continues the same fixed journal without overwriting an earlier attempt.
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time

from care_host import read_json, sha256
from n2048_scoring import DEV_SEEDS, EAT_INTERACTION_PROTOCOL, SCREEN_TICKS, grade_island
from run_mixed_care_serial import validate_feeding_food, validate_receipt
from sensor_feeding_replay import decode, decompress, inspect_cycle, replay_revision, require
from sensor_screen_recovery import (ScreenRecovery, check_archive, interrupted_files, journal_json,
                                    plain_path, read_journal)
import sensor_transfer as transfer


PROFILES = {
    "v1": ("GroundedTerrainVisionV1", "grounded-terrain-vision-v1", 3),
    "v3": ("GroundedTerrainMotionV3", "grounded-terrain-motion-v3", 5),
}
EVALUATOR = "generational_survivor_eval"
PROGRAMS = ("train_cpu_care", "train_n2048_care", "export_native_training_handoff", EVALUATOR)
OVERLAP_ERROR = 'Error: Custom { kind: InvalidInput, error: "training output must not overlap any read-only native source directory" }'
PREVIOUS_TRAINING = {862601, 862602, 862603, 862604, 862605, 862611}
ENV = dict(ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off", ALIFE_NO_AUDIO="1",
           ALIFE_AUDIO="off", RUST_MIN_STACK="33554432", TEMP=r"E:\Dev\tmp", TMP=r"E:\Dev\tmp")


def design(first):
    # One 512-decision block at a time. No outcome-dependent branches.
    schedule = [("longer", "feeding", 256, 1.0)] * 2
    for temperature in (2.5, 2.5, 2.5, 1.0):
        for lesson in ("eat_held_food", "eat_reachable_food"):
            schedule.append(("prepared", lesson, 64, temperature))
    schedule += [("transfer", "feeding", 256, 1.0)] * 2
    last = first + len(schedule) - 1
    require(0 < first <= last < 1_000_000 and
            set(range(first, last + 1)).isdisjoint((*DEV_SEEDS, *PREVIOUS_TRAINING)),
            "training block overlaps public or past sensor trials, or is outside the development range")
    rows = [dict(policy=i, seed=first + i, stage=stage, lesson=lesson, decisions=n, temperature=t)
            for i, (stage, lesson, n, t) in enumerate(schedule)]
    ranges = sorted([[seed, seed] for seed in DEV_SEEDS] + [[first, last]])
    return dict(schema=1, founder=first, profiles=[s[0] for s in PROFILES.values()], schedule=rows,
                snapshots=[1, len(rows) - 1], public_seeds=list(DEV_SEEDS), public_ticks=SCREEN_TICKS,
                exclusions=dict(historical_freshness="unknown", excluded_ranges=ranges, pending_range=None))


def arguments(row, lane, previous, target):
    if previous is None:
        args = ["--cycle", target, row["decisions"], "--sensor-profile", PROFILES[lane][1]]
    else:
        args = ["--resume-cycle", previous, target, row["decisions"], "--preserve-final-private-life",
                "--sampling-temperature", row["temperature"]]
    return [*args, "--seed", row["seed"], "--lesson", row["lesson"]]


def island_arguments(checkpoint, seed, target):
    require(seed in DEV_SEEDS, "only the two public development screens are allowed")
    return ["--checkpoint", checkpoint, "--founders", 4, "--natural-supplies", "--no-mutations",
            "--ticks", SCREEN_TICKS, "--seed", seed, "--habitat", "island", "--out", target]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def f32(values):
    require(all(math.isfinite(v) for v in values), "non-finite parameter")
    return struct.pack(f"<{len(values)}f", *values)


def changed(old, new):
    require(len(old) == len(new) > 0, "parameter shape changed")
    return sum(x != y for x, y in zip(memoryview(old).cast("I"), memoryview(new).cast("I")))


def weights(directory, receipt):
    actor = read_json(directory / "actor-checkpoint.json")
    value = read_json(directory / "value-checkpoint.json")
    width = value["feature_count"] + 1
    require(len(actor["weights"]) == 32768 and width == 2049 and len(value["parameters"]) == 3 * width
            and bytes(actor["source_foundation_digest"]).hex() == receipt["new_asset_digest"]
            and actor["optimizer_step"] == receipt["actor_optimizer_step"]
            and value["optimizer_step"] == receipt["value_optimizer_step"], "checkpoint identity mismatch")
    # The second and third thirds are Adam moments. Count learned coefficients
    # and bias only, even if an optimizer advanced all of its moment slots.
    return f32(actor["weights"]), f32(value["parameters"][:width])


def founder(directory, seed, profile, stdout):
    r = read_json(directory / "cpu-cycle.json")
    require(stdout["mode"] == "construction_only_zero_updates_v1" and stdout["founder_seed"] == seed
            and stdout["source_sha256"]["cpu-cycle.json"] == sha256(directory / "cpu-cycle.json"),
            "founder command does not match its receipt")
    require(r["mode"] == "native_cpu_untrained_founder" and r["complete"] and r["fixture"]
            and r["seed"] == r["founder_seed_base"] == seed and r["sensor_profile"] == profile
            and not r["training_enabled"] and not r["teacher_present"] and not r["semantic_prior_enabled"]
            and r["world_steps"] == r["training_rows"] == r["actor_optimizer_step"] == r["value_optimizer_step"]
            == r["actor_optimizer_updates"] == r["value_optimizer_updates"] == 0, "not a fresh procedural founder")
    for name in ("actor-checkpoint.json", "value-checkpoint.json", "trained.alife-foundation", "training-handoff.json"):
        require(sha256(directory / name) == r["native_output_sha256"][name], "changed construction evidence")
    actor, critic = weights(directory, r)
    return dict(profile=profile, asset_sha256=sha256(directory / "trained.alife-foundation"),
                actor_sha256=digest(actor), critic_sha256=digest(critic))


def check_founders(founders):
    require(founders["v1"]["asset_sha256"] != founders["v3"]["asset_sha256"]
            and all(founders["v1"][k] == founders["v3"][k] for k in ("actor_sha256", "critic_sha256")),
            "unmatched founder bits or identical sensor assets")


def audit_cycle(directory, previous, proof, row, profile, native, *, probes=None):
    r = read_json(directory / "cycle.json")
    prior = previous or proof
    old = read_json(prior / ("cycle.json" if previous else "cpu-cycle.json"))
    if previous:
        validate_receipt(r, old, row, row["seed"])
    else:
        validate_feeding_food(r)
    n = row["decisions"]
    require(r["policy_version"] == row["policy"] and r["seed"] == row["seed"] and r["lesson"] == row["lesson"]
            and r["sampling_temperature"] == row["temperature"] and r["founder_seed_base"] == old["founder_seed_base"]
            and r["training_ticks"] == r["trained_replay_rows"] == r["requested_training_ticks"] == n
            and r["bootstrap_replay_rows"] == 1 and r["captured_replay_rows"] == n + 1
            and r["terminal_death_tick"] is None and r["next_cohort_tick_captured"] and r["next_cohort_optimizer_rebound"],
            "wrong collection or continuation")
    require(r["biological_objective_version"] == 2 and not r["objective_state_reset"]
            and r["semantic_prior"]["backend"] == "off" and r["semantic_prior"]["delivered_frames"] == 0
            and r["teacher_cue_tokens"] == ([] if row["lesson"] == "feeding" else [8, 1])
            and not r["speech_target_rows"] and not r["curriculum_reward_rows"] and r["curriculum_reward_total"] == 0
            and r["acquisition_rehearsal"] is None and r["archived_success_replay"] is None,
            "unexpected reward, guidance or replay override")
    initial = sha256(directory / "initial.alife-foundation")
    trained = sha256(directory / "trained.alife-foundation")
    require(initial == sha256(prior / "trained.alife-foundation") and initial != trained
            and old["new_asset_digest"] == r["old_asset_digest"] != r["new_asset_digest"], "broken asset lineage")
    a, v = weights(directory, r)
    a0, v0 = weights(prior, old)
    actor_changes, critic_changes = changed(a0, a), changed(v0, v)
    require(memoryview(a).cast("f") != memoryview(a0).cast("f") and memoryview(v).cast("f") != memoryview(v0).cast("f"),
            "no numeric change to learned actor or critic coefficients")
    for head in ("actor", "value"):
        step, updates = f"{head}_optimizer_step", f"{head}_optimizer_updates"
        require(r[updates] > 0 and r[step] == old[step] + r[updates], f"{head} optimizer discontinuity")
    scene = read_json(directory / "scenario.json")
    require(scene.pop("sensor_profile") == profile, "wrong scene profile")
    probe = transfer.Probe() if "arm" in row or probes is not None else None
    replay = inspect_cycle(directory, r, profile, native, observe=probe)
    if "arm" in row:
        need = scene["food_need_initialization"]
        require(need["condition"] == "newborn_v1" and need["before"] == need["prepared"]
                and not r["teacher_cue_frames"] and not scene["teacher_cue_tokens"]
                and r["held_food_setup"] is None and r["reachable_food_setup"] is None,
                "cue-free transfer requires an ordinary unassisted newborn")
        replay["trained"]["probe"] = probe.report(r, replay)
    elif probes is not None:
        probes[f"{directory.parent.name}-{row['policy']:02d}"] = probe.report(r, replay)
    return dict(**row, profile=profile, scene=scene, initial_sha256=initial, trained_sha256=trained,
                cycle_sha256=sha256(directory / "cycle.json"), actor_checkpoint_sha256=sha256(directory / "actor-checkpoint.json"),
                critic_checkpoint_sha256=sha256(directory / "value-checkpoint.json"),
                changed_actor=actor_changes, changed_critic=critic_changes, actor_sha256=digest(a), critic_sha256=digest(v),
                actor_step=r["actor_optimizer_step"], critic_step=r["value_optimizer_step"],
                actor_updates=r["actor_optimizer_updates"], critic_updates=r["value_optimizer_updates"],
                cue_frames=r["teacher_cue_frames"], setup_credited_train_meals=r["trained_held_food_consumption_events"],
                replay=replay)


def audit_checkpoint(directory, lane, trial, row, checkpoint, frontier, inspection, exported):
    def source_file(parent, relative):
        path = (parent / relative).resolve(strict=True)
        require(path.is_relative_to(parent.resolve()), "private source escapes the cycle")
        return path

    profile, _, profile_id = PROFILES[lane]
    raw = checkpoint.read_bytes()
    require(raw[:16] == b"ALIFE-CURRENT-1\n" and int.from_bytes(raw[16:24], "little") == len(raw) - 56
            and hashlib.sha256(raw[56:]).digest() == raw[24:56], "damaged Current envelope")
    pin = digest(raw)
    cp = json.loads(raw[56:])
    handoff, life = cp["handoff"], cp["life"]
    compiler = handoff["compiler_inputs"]
    asset = compiler["n2048_candidate_asset"]
    cycle = read_json(directory / "cycle.json")
    require(cp["seeds"] == trial["exclusions"] and cp["seed"] == row["seed"]
            and cp["founder_seed_base"] == trial["founder"] and handoff["policy_version"] == row["policy"]
            and handoff["origin"] == "NativeGpu" and compiler["sensor_profile"] == asset["manifest"]["sensor_profile"] == profile
            and bytes(asset["digest"]).hex() == cycle["new_asset_digest"]
            and f32(asset["weights"]) == f32(handoff["actor"]["weights"]), "wrong checkpoint or sensor")
    for head in ("actor", "value"):
        saved = read_json(directory / f"{head}-checkpoint.json")
        require(saved == handoff[head], f"lost {head} optimizer state")
        for key in (("weights", "first_moment", "second_moment") if head == "actor" else ("parameters",)):
            require(f32(saved[key]) == f32(handoff[head][key]), f"changed {key} bits")
    world = json.loads(life["world_json"])
    # The durable pointer includes an authority block, unlike the canonical
    # save serialized into Current. Check both generation files it names.
    pointer = read_json(directory / "world.json")
    authority = pointer.pop("gpu_checkpoint_authority")
    save = source_file(directory, authority["save"]["file_name"])
    journal = source_file(directory, authority["journal"]["file_name"])
    private = world["world"]["organism_records"][0]["genome"]["n2048_foundation_candidate"]
    # The source life was collected with the pre-update policy. The next
    # cohort's global actor belongs to the handoff, never to that past life.
    require(world == pointer == read_json(save) and json.loads(life["sleep_journal_json"]) == read_json(journal)
            and frontier["native_serial_continuity_validated"]
            and world["world"]["tick"] == frontier["final_private_world_tick"] == cycle["causal_collection"]["control_end_world_tick"]
            and world["creatures"][0]["gpu_brain"]["sensor_profile"]["profile_id"] == profile_id
            and private["manifest"]["sensor_profile"] == profile and bytes(private["digest"]).hex() == cycle["old_asset_digest"]
            and digest(life["world_json"].encode()) == frontier["canonical_private_world_sha256"]
            and digest(life["sleep_journal_json"].encode()) == frontier["canonical_sleep_journal_sha256"],
            "missing, stale or mismatched final private life")
    require(life["assets_base64"] and life["assets_base64"].keys() == frontier["private_assets"].keys(),
            "private asset inventory mismatch")
    for name, data in life["assets_base64"].items():
        require(digest(base64.b64decode(data, validate=True)) == frontier["private_assets"][name]["sha256"]
                == sha256(source_file(directory / "world-assets", name)),
                "private asset mismatch")
    export = read_json(exported / "actor-export.json")
    exclusions = trial["exclusions"]
    require(inspection["seeds"] == dict(exclusions, excluded_range_count=len(exclusions["excluded_ranges"]))
            and all(receipt["seed"] == row["seed"] and receipt["founder_seed_base"] == trial["founder"]
                    and receipt["policy_version"] == row["policy"] and not receipt["neural_execution"]
                    for receipt in (frontier, inspection, export)), "handoff seed, policy or exclusion mismatch")
    require(not inspection["external_dependencies"] and inspection["policy_version"] == row["policy"]
            and inspection["asset_sha256"] == frontier["asset_sha256"] == export["asset_sha256"]
            == sha256(exported / "actor.alife-foundation") == sha256(directory / "trained.alife-foundation")
            and export["source_current_sha256"] == pin and export["sensor_profile"] == profile
            and export["all_actor_weight_bits_verified"] and export["source_unchanged"]
            and export["weight_bits_sha256"] == digest(f32(handoff["actor"]["weights"])), "failed native reload")
    return dict(path=str(checkpoint), sha256=pin, policy=row["policy"], profile=profile,
                actor_sha256=export["weight_bits_sha256"], private_tick=world["world"]["tick"],
                private_world_sha256=frontier["canonical_private_world_sha256"], private_assets=len(life["assets_base64"]))


def screen(report, checkpoint, seed):
    require(type(report["schema_version"]) is int and report["schema_version"] == 1
            and type(report["seed"]) is int and type(report["policy_version"]) is int,
            "unexpected Island schema or identity")
    grades = grade_island(report, checkpoint["sha256"], seed, SCREEN_TICKS)
    require(report["sensor_profile"] == checkpoint["profile"] and report["policy_version"] == checkpoint["policy"]
            and report["eat_interaction_protocol"] == EAT_INTERACTION_PROTOCOL, "wrong Island policy or protocol")
    lives = list(report["individuals"].values())
    require(all(sum(p["eat_failure_counts"].values()) == p["failed_eat_attempts"] for p in lives),
            "unclassified Island failures")
    reasons = Counter()
    for life in lives:
        reasons.update(life["eat_failure_counts"])
    return dict(seed=seed, ticks=report["ticks_executed"], meals=sum(p["meals"] for p in lives),
                pickups=sum(p["eat_pickups"] for p in lives), failures=sum(p["failed_eat_attempts"] for p in lives),
                failure_reasons=dict(reasons), actions=report["survival_and_physiology"]["action_counts"],
                hungry_route_ticks=sum(p["hungry_ticks_with_reachable_food"] for p in lives),
                founders_fed=sum(p["generation"] == 1 and p["meals"] > 0 for p in lives),
                scores={k: float(v) for k, v in grades.items()})


def separate(output, *inputs):
    """Match the native guard in both directions, including junctions and symlinks."""
    output = output.resolve()
    for path in inputs:
        path = path.resolve()
        require(not output.is_relative_to(path) and not path.is_relative_to(output),
                f"output {output} overlaps input {path}")


def training_revision(source, *, clean=False):
    """Use the trainer's working directory for the same Git lookup that it makes."""
    result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=source, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    revision = result.stdout.strip()
    require(result.returncode == 0 and len(revision) in (40, 64)
            and all(c in "0123456789abcdef" for c in revision),
            "native training needs a Git checkout matching the binaries. Supply --source before running")
    if clean:
        status = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"],
                                cwd=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        require(status.returncode == 0 and not status.stdout, "screen requires a clean training checkout")
    return revision


def require_lab_output(root):
    require(os.name == "nt" and (root.drive.upper() == "D:" or root.is_relative_to(Path(r"E:\Dev"))),
            "choose a local lab directory on D: or E:\\Dev")


class Trial:
    """During audit replay the command journal without executing anything."""

    def __init__(self, root, binaries, source=None, *, frozen=None):
        self.root = root
        self.live = binaries is not None
        self.source = source
        self.files = {}
        self.commands = set()
        programs = (EVALUATOR,) if frozen else PROGRAMS
        if self.live:
            require_lab_output(root)
            separate(root, binaries, source or Path.cwd())
            sources = [binaries / f"{name}.exe" for name in programs]
            require(all(p.is_file() for p in sources), "missing native care, handoff or evaluator binaries")
            self.revision = training_revision(self.source, clean=frozen is not None)
            if frozen:
                require(self.revision == frozen.revision, "source does not match the frozen training revision")
            root.mkdir()
            (root / "bin").mkdir()
            (root / "logs").mkdir()
            for binary in sources:
                shutil.copyfile(binary, root / "bin" / binary.name)
        else:
            self.revision = read_json(root / "training-source.json")["revision"]
        self.record(root / "training-source.json", dict(revision=self.revision))
        self.pins = {name: sha256(root / "bin" / f"{name}.exe") for name in programs}
        self.record(root / "executables.json", self.pins)
        if frozen:
            require(self.revision == frozen.revision and self.pins[EVALUATOR] == frozen.pins[EVALUATOR],
                    "screen source or evaluator differs from training")
            self.record(root / "screen-inputs.json", dict(archive=str(frozen.root), files=frozen.files))

    def record(self, path, data):
        if self.live:
            path.parent.mkdir(parents=True, exist_ok=True)
            plain_path(path.parent)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, indent=2, allow_nan=False)
                stream.write("\n")
        else:
            require(json.dumps(read_journal(path), sort_keys=True, allow_nan=False)
                    == json.dumps(data, sort_keys=True, allow_nan=False), f"archived evidence changed at {path}")
        self.files[path.relative_to(self.root).as_posix()] = sha256(path)

    def call(self, label, program, *arguments, overlap_rejection=False):
        require(label not in self.commands and program in self.pins, "unexpected or duplicate command")
        require(not overlap_rejection or (not self.live and program == EVALUATOR), "cannot launch a rejected command")
        base = self.root / "logs" / label
        exe = self.root / "bin" / f"{program}.exe"
        command = [str(exe), *map(str, arguments)]
        out, err = base.with_suffix(".out"), base.with_suffix(".err")
        if self.live:
            if program == EVALUATOR:
                report = Path(arguments[-1])
                plain_path(exe, directory=False)
                plain_path(base.parent)
                if os.path.lexists(report.parent):
                    plain_path(report.parent)
                require(not any(os.path.lexists(p) for p in (report, out, err, base.with_suffix(".json"))),
                        "screen attempt already exists")
            started = time.monotonic()
            require(sha256(exe) == self.pins[program], "executable changed")
            with out.open("xb") as stdout, err.open("xb") as stderr:
                result = subprocess.run(command, cwd=self.source, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                        env={**os.environ, **ENV}, creationflags=subprocess.CREATE_NO_WINDOW)
            self.record(base.with_suffix(".json"), dict(command=command, sha256=self.pins[program], env=ENV,
                        seconds=time.monotonic() - started, exit=result.returncode, stdout=sha256(out), stderr=sha256(err)))
        record = base.with_suffix(".json")
        log = read_journal(record)
        if program == EVALUATOR and not overlap_rejection:
            require(set(log) == {"command", "sha256", "env", "exit", "seconds", "stdout", "stderr"},
                    "unexpected screen command fields")
        require(log["command"] == command and log["env"] == ENV and log["sha256"] == self.pins[program]
                and type(log["exit"]) is int and log["exit"] == (1 if overlap_rejection else 0)
                and (overlap_rejection or (type(log["seconds"]) in (int, float)
                                           and math.isfinite(log["seconds"]) and log["seconds"] >= 0))
                and log["stdout"] == sha256(out) and log["stderr"] == sha256(err),
                f"failed or changed command, see {err}")
        if overlap_rejection:
            require(not out.stat().st_size and err.read_text("utf-8").strip() == OVERLAP_ERROR,
                    "previous evaluation was not rejected before execution")
        self.files[record.relative_to(self.root).as_posix()] = sha256(record)
        self.commands.add(label)
        return out

    def check_logs(self, interrupted=()):
        expected = {f"{label}.{suffix}" for label in self.commands for suffix in ("json", "out", "err")}
        expected.update(interrupted)
        require({p.name for p in (self.root / "logs").iterdir()} == expected, "unexpected or missing command logs")


def stopped_process(pid, streams):
    """Windows kill(pid, 0) can terminate a process. Only wait on a read-only handle."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if handle:
        try:
            if kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0) != 0:
                return False
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    elif ctypes.get_last_error() != 87:  # invalid PID, not access denied
        return False
    # The guard waits for Python. Also exclude surviving native writers
    # holding either inherited log handle by denying write sharing.
    kernel.CreateFileW.restype = ctypes.c_void_p
    for path in streams:
        stream = kernel.CreateFileW(str(path), 0, 1, None, 3, 0, None)  # FILE_SHARE_READ, OPEN_EXISTING
        if stream == ctypes.c_void_p(-1).value:
            return False
        kernel.CloseHandle(ctypes.c_void_p(stream))
    return True


def training_guard(raw, lab, root, source, binaries, previous):
    receipt = journal_json(raw)
    begin, end, pid = receipt["begin_ns"], receipt["end_ns"], receipt["pid"]
    require(all(type(receipt[k]) is int for k in ("pending_ns", "begin_ns", "end_ns", "pid", "exit_code"))
            and receipt["exit_code"] == 75 and 0 < pid < 2**32
            and 0 < receipt["pending_ns"] <= begin < end <= time.time_ns()
            and type(receipt["elapsed_seconds"]) in (int, float) and receipt["elapsed_seconds"] >= 0
            and abs(receipt["elapsed_seconds"] - (end - begin) / 1e9) < 1,
            "need a completed exit-75 training guard receipt")
    cmd, cwd = receipt["cmd"], Path(receipt["directory"])
    require(isinstance(cmd, list) and len(cmd) >= 10 and all(isinstance(s, str) for s in cmd)
            and "-B" in cmd[:3] and Path(cmd[0]).stem.lower() in ("python", "python3", "py"),
            "unexpected training guard launcher")
    i = cmd.index("-B") + 1
    require(cmd[1:i] in (["-B"], ["-3.14", "-B"]) and cwd.is_absolute()
            and cwd / cmd[i] == cwd / "scripts" / "run_sensor_feeding_pair.py"
            and cmd[i + 1] == ("transfer-resume" if previous else "transfer-train"),
            "wrong guarded runner or mode")
    flags = {"--output": str(root), "--source": str(source), "--bin-dir": str(binaries)}
    if previous:
        flags.update({"--lab-root": str(lab), "--interruption": previous})
    args = cmd[i + 2:]
    require(len(args) == 2 * len(flags) and dict(zip(args[::2], args[1::2])) == flags,
            "guard covers different training inputs")
    return begin, end, pid


def interrupted_collection(folder, profile, row, prior, peer, samples):
    """A new native process must reproduce every previously published sample byte."""
    require(not any((folder / p).exists() for p in (
        "failure.json", "stall.json", "runtime-performance-failed.json", "next-lineage",
        "critic-residual-update.json", "trained.alife-foundation", "actor-checkpoint.json",
        "value-checkpoint.json", "provisional-cycle.json", "cycle.json", "adaptation.json", "warmup.json")),
        "failed, completed or already updated training cannot be retried")
    require(sha256(folder / "initial.alife-foundation") == sha256(prior / "trained.alife-foundation"),
            "interrupted collection has a different predecessor")
    phase = (folder / "phase.txt").read_text(encoding="utf-8")
    collecting = re.fullmatch(r"collecting world_tick=\d+ waking_records=(\d+)", phase)
    require(phase in ("source-written", "runtime-admitted", "first-capture", "replay-writer-ready", "collection-complete")
            or collecting, "not in collection")
    inputs = [folder / "initial.alife-foundation"]
    if (folder / "scenario.json").exists() or phase != "source-written":
        inputs.append(folder / "scenario.json")
        scene = read_journal(folder / "scenario.json")
        require(scene.pop("sensor_profile") == profile and scene["world_seed"] == row["seed"]
                and scene["founder_seed_base"] == transfer.FIRST and scene["lesson"] == row["lesson"]
                and not scene["teacher_cue_tokens"] and scene["food_need_initialization"]["condition"] == "newborn_v1"
                and (peer is None or scene == peer), "interrupted collection has a different scene")
    replay = folder / "replay"
    records = sorted(replay.iterdir()) if replay.exists() else []
    if records and records[-1].name == f"replay-{len(records) - 1:012d}.pending":
        records.pop()  # Native publishes a completed record by rename. Keep the pending bytes as evidence.
    require(len(records) <= row["decisions"] + 1 and (not collecting or int(collecting[1]) <= len(records))
            and (phase != "collection-complete" or len(records) == row["decisions"] + 1),
            "interrupted replay does not match collection progress")
    manifest = None
    if (folder / "replay-manifest.json").exists():
        inputs.append(folder / "replay-manifest.json")
        manifest = read_journal(folder / "replay-manifest.json")
        require(phase == "collection-complete" and len(manifest) == len(records) == row["decisions"] + 1,
                "inconsistent interrupted replay manifest")
    for i, path in enumerate(records):
        require(path.name == f"replay-{i:012d}.bin.zst", "out-of-order interrupted replay")
        raw = decompress(path.read_bytes())
        require(replay_revision(raw, row["policy"]) == transfer.REVISION, "wrong partial replay revision")
        patch, temp, *_ = decode(raw)
        base, header = patch["pre_action"]["perception"]["base"], patch["header"]
        require(header["phase"] == "Sealed" and header["world_tick"] == base["tick"]
                and header["sensor_profile"]["profile"] == base["sensor_profile"] == profile
                and temp == row["temperature"], "wrong partial replay phase, profile or dose")
        if manifest is not None:
            ref = manifest[i]
            require(ref["record_index"] == i and ref["tick"] == header["world_tick"]
                    and ref["encoded_bytes"] == path.stat().st_size and isinstance(ref["digest"], list)
                    and len(ref["digest"]) == 32 and all(type(v) is int and 0 <= v <= 255 for v in ref["digest"]),
                    "partial manifest differs from sealed sample")
    for path in inputs + records:
        key, pin = path.relative_to(folder), sha256(path)
        require(samples.setdefault(key, pin) == pin, f"interrupted attempts differ at {key}")


class VerifiedStop(Exception):
    """Read-only prefix audit finished before dispatch."""


class RestartTransfer(Trial):
    """Replay the fixed plan until the first unsealed command. Never move its files."""

    def __init__(self, root, request=None):
        self.request = request  # None during a normal frozen audit
        self.stops = root / "training-stops"
        self.previous, self.last_end = None, 0
        self.outputs, self.old_logs, self.targets, self.failed = set(), set(), {}, set()
        self.locations = None
        super().__init__(root, None)

    @staticmethod
    def tree(path):
        return {path, *path.rglob("*")} if path.is_dir() else {path}

    def _prefix(self):
        paths = {self.root / name for name in self.files}
        paths.update(self.root / "bin" / f"{name}.exe" for name in self.pins)
        paths.update(self.root / "logs" / f"{label}.{suffix}" for label in self.commands for suffix in ("out", "err"))
        for folder in self.outputs:
            paths.update(self.tree(folder))
        return paths | self.failed

    def _stop(self, label, command, pending, parent=None):
        marker = self.stops / f"{label}.json"
        saved = read_journal(marker) if marker.exists() else None
        if saved is None:
            require(self.request is not None, f"missing successful command or guard evidence at {label}")
            a = self.request
            lab, source, binaries, receipt = a.lab_root, a.source, a.bin_dir, a.interruption
            raw = receipt.read_bytes().decode("utf-8")
        else:
            lab, source, binaries, receipt = (Path(saved[k]) for k in ("lab", "source", "binaries", "receipt_path"))
            raw = saved["receipt"]
        require(lab.is_absolute() and source.is_absolute() and binaries.is_absolute()
                and self.root.is_relative_to(lab) and receipt.is_relative_to(lab)
                and not receipt.is_relative_to(self.root), "guard or study outside the declared lab")
        locations = lab, source, binaries
        require(self.locations in (None, locations), "changed recovery locations")
        self.locations = locations
        begin, end, pid = training_guard(raw, lab, self.root, source, binaries, self.previous)
        require(begin > self.last_end, "stale or overlapping training guard")
        if self.previous is None:
            require(begin <= (self.root / "plan.json").stat().st_mtime_ns <= end,
                    "guard did not cover publication of this training protocol")
        prefix = self._prefix()
        if saved is None:
            claimed = prefix | pending
            parents = {p for path in claimed for p in path.parents if p != self.root and p.is_relative_to(self.root)}
            if parent and parent != self.root and parent.exists():
                parents.add(parent)
            require(set(self.root.rglob("*")) == claimed | parents, "unexpected, missing or out-of-order training output")
            streams = [p for p in pending if p.parent == self.root / "logs" and p.suffix in (".out", ".err")]
            require(stopped_process(pid, streams), "guarded process or native writer still live or inaccessible")
        require(all(begin <= p.stat().st_mtime_ns <= end for p in pending if p.is_file())
                and begin <= max(p.stat().st_mtime_ns for p in prefix | pending if p.is_file()) <= end,
                "training writes outside the guard window")

        def inventory(paths):
            return {p.relative_to(self.root).as_posix(): None if p.is_dir() else sha256(p) for p in paths}

        event = dict(schema=1, attempt=label, command=command, source=str(source), binaries=str(binaries),
                     lab=str(lab), receipt_path=str(receipt), receipt=raw, artifacts=inventory(pending),
                     prefix_sha256=digest(json.dumps(inventory(prefix), sort_keys=True).encode()))
        if saved is None:
            require(training_revision(source, clean=True) == self.revision
                    and all(sha256(plain_path(binaries / f"{name}.exe", directory=False)) == pin
                            for name, pin in self.pins.items()),
                    "changed training source or original executables")
            if self.request.mode == "transfer-check":
                raise VerifiedStop(f"Verified {len(self.commands)} commands through the stop at {label}. No writes.")
            self.live, self.source = True, source
        # Exclusive creation claims this attempt. A second writer cannot launch it.
        super().record(marker, event)
        self.previous, self.last_end = str(receipt), end
        self.failed.update(pending)
        self.old_logs.update(p.name for p in pending if p.parent == self.root / "logs")

    def record(self, path, data):
        # A guard may stop Python after a verified native command and before
        # publication. Only regenerate missing derived files, never replace one.
        if not self.live and (path.name.endswith("-evidence.json") or path.name in (
                "founders.json", "training-seed-exclusions.json", "frozen.json")):
            key = path.relative_to(self.root).as_posix()
            if path.name.endswith("-evidence.json"):
                dose = data["replay"]["trained"]["probe"]
                budget = transfer.protocol(PROFILES, DEV_SEEDS, SCREEN_TICKS)["ppo"]["epoch_budget"]
                require(0 < dose["completed_epochs"] <= budget and dose["actor_updates"] == dose["critic_updates"] > 0,
                        "unexpected optimizer budget in training prefix")
            if key.startswith("explore/") and (path.name == "founders.json" or path.name.endswith("-evidence.json")):
                control = read_journal(self.root / "control" / path.relative_to(self.root / "explore"))
                if path.name == "founders.json":
                    require(control == data, "different founders across training arms")
                else:
                    fields = ["scene"]
                    if path.name == "00-evidence.json":
                        fields += ["initial_sha256", "actor_sha256", "critic_sha256", "actor_step", "critic_step"]
                    require(all(control[k] == data[k] for k in fields), "mismatched control prefix")
            label = "publish-" + key.replace("/", "-")
            if not path.exists() or (self.stops / f"{label}.json").exists():
                self._stop(label, [key, digest(json.dumps(data, sort_keys=True).encode())], set(), path.parent)
        super().record(path, data)

    def call(self, label, program, *arguments, **kwargs):
        args = list(arguments)
        samples = {}
        mode = args[0]
        target_at = {"--cycle": 1, "--resume-cycle": 2, "--initialize-founder": 2,
                     "--import-current": -1, "--export-current-actor": -1}.get(mode)
        original = args[target_at] if target_at is not None else None
        training = mode in ("--cycle", "--resume-cycle")
        attempt = 1
        while True:
            suffix = "" if attempt == 1 else f"-attempt-{attempt:02d}"
            job = label + suffix
            if training:
                args[target_at] = original.with_name(original.name + suffix)
                self.targets[original] = args[target_at]
            target = args[target_at] if original else None
            log = self.root / "logs" / f"{job}.json"
            files = {p for p in (log, log.with_suffix(".out"), log.with_suffix(".err")) if p.exists()}
            if self.live:
                require(not files and (target is None or not target.exists()), "attempt output already exists")
                if mode == "--initialize-founder":
                    target.parent.mkdir(exist_ok=True)
                break
            historical = (self.stops / f"{job}.json").exists()
            if not historical and log in files:
                entry = read_journal(log)
                require(set(entry) == {"command", "sha256", "env", "exit", "seconds", "stdout", "stderr"},
                        "invalid training command log")
                if entry["exit"] == 0:
                    break  # Trial checks exact argv, inputs, hashes and exit. Never retry bad success.
                require(entry["exit"] == 1 and target and target.is_dir() and training,
                        "ordinary native failure is not a guard interruption")
            exe = self.root / "bin" / f"{program}.exe"
            command = [str(exe), *map(str, args)]
            require(not any(p.suffix != ".json" and p.stat().st_size for p in files),
                    "native output or diagnostics require investigation")
            interrupted_files(files, log, command, self.pins[program], ENV)
            if target and target.exists() and (training or not historical):
                require(training and log.with_suffix(".out") in files and log.with_suffix(".err") in files,
                        "unverified native output cannot be replaced")
                arm, lane, number, _ = label.split("-")
                row = transfer.protocol(PROFILES, DEV_SEEDS, SCREEN_TICKS)["arms"][arm]["schedule"][int(number)]
                prior = args[1] if mode == "--resume-cycle" else target.parent / "construction-only"
                peer = None
                if lane == "v3" or arm == "explore":
                    peer = read_journal(self.root / "control" / "v1" / f"{number}-evidence.json")["scene"]
                interrupted_collection(target, PROFILES[lane][0], row, prior, peer, samples)
                files.update(self.tree(target))
            self._stop(job, command, files, target.parent if target else None)
            attempt += 1
        out = super().call(job, program, *args, **kwargs)
        if training:
            require(not any((target / p).exists() for p in ("failure.json", "stall.json", "runtime-performance-failed.json",
                                                           "adaptation.json", "warmup.json", "provisional-cycle.json")),
                    "failed or ambiguous native training output")
        if target:
            for relative, pin in samples.items():
                require(sha256(target / relative) == pin, f"recreated cycle changed {relative}. Stop before advancing")
            self.outputs.add(target)
        return out

    def check_logs(self, interrupted=()):
        super().check_logs(self.old_logs | set(interrupted))
        require({p for p in self.stops.iterdir()} == {self.root / f for f in self.files
                                                     if (self.root / f).parent == self.stops},
                "unexpected training interruption history")


def restart_transfer(args):
    for name in ("lab_root", "output", "source", "bin_dir", "interruption"):
        setattr(args, name, plain_path(getattr(args, name), directory=name != "interruption"))
    root = args.output
    require_lab_output(root)
    separate(root, args.source, args.bin_dir.parent)
    require(root != args.lab_root and root.is_relative_to(args.lab_root) and args.interruption.is_relative_to(args.lab_root)
            and not any((root / f).exists() for f in ("frozen.json", "results.json", "island")),
            "need an interrupted training-only study inside the lab")
    check_archive(root)
    try:
        transfer_evidence(RestartTransfer(root, args))
    except VerifiedStop as stop:
        print(stop)


def freeze(trial, lane, directory, row, plan):
    tag = f"{lane}-{row['policy']:02d}"
    folder = trial.root / lane / f"policy-{row['policy']:02d}"
    checkpoint = folder / "Current.alife-checkpoint"
    seeds = folder / "training-seed-exclusions.json"
    exported = folder / "reloaded"
    trial.record(seeds, plan["exclusions"])
    handoff = "export_native_training_handoff"
    frontier = trial.call(tag + "-frontier", handoff, "--inspect-native-frontier", directory, "--expected-policy", row["policy"])
    imported = trial.call(tag + "-import", handoff, "--import-current", directory, seeds, checkpoint)
    pin = sha256(checkpoint)
    inspected = trial.call(tag + "-inspect", handoff, "--inspect-current", checkpoint)
    export_log = trial.call(tag + "-export", handoff, "--export-current-actor", checkpoint, exported)
    require(read_json(imported) == read_json(inspected) and read_json(export_log) == read_json(exported / "actor-export.json"),
            "handoff command does not match the checkpoint or actor export")
    require(pin == sha256(checkpoint), "inspection modified Current")
    return audit_checkpoint(directory, lane, plan, row, checkpoint, read_json(frontier), read_json(inspected), exported)


def training_evidence(trial, plan, *, probes=None, targets=None):
    """Execute or replay the planned journal through every frozen handoff."""
    trial.record(trial.root / "plan.json", plan)
    proofs, previous, founders, snapshots = {}, {}, {}, {}
    for lane, (profile, cli, _) in PROFILES.items():
        proof = trial.root / lane / "construction-only"
        if trial.live:
            proof.parent.mkdir()
        proofs[lane] = proof
        stdout = trial.call(lane + "-founder", "train_cpu_care", "--initialize-founder", "--output", proof,
                            "--seed", plan["founder"], "--sensor-profile", cli)
        founders[lane] = founder(proof, plan["founder"], profile, read_json(stdout))
    check_founders(founders)
    trial.record(trial.root / "founders.json", founders)
    training = []
    for row in plan["schedule"]:
        i = row["policy"]
        pair = {}
        for lane, (profile, _, _) in PROFILES.items():
            tag = f"{lane}-{i:02d}"
            directory = trial.root / lane / f"{i:02d}-{row['seed']}-{row['lesson']}"
            cmd = arguments(row, lane, previous.get(lane), directory)
            stdout = trial.call(tag + "-train", "train_n2048_care", *cmd)
            if targets is not None:
                directory = targets.get(directory, directory)
            require(read_json(stdout) == read_json(directory / "cycle.json"), "trainer stdout differs from cycle")
            native = trial.call(tag + "-replay", "train_n2048_care", "--inspect-cycle", directory)
            summary = audit_cycle(directory, previous.get(lane), proofs[lane], row, profile, read_json(native),
                                  probes=probes)
            require(summary["replay"]["source_revision"] == trial.revision, "training source revision changed")
            trial.record(trial.root / lane / f"{i:02d}-evidence.json", summary)
            pair[lane] = summary
            previous[lane] = directory
            if i in plan["snapshots"]:
                snapshots[tag] = freeze(trial, lane, directory, row, plan)
        require(pair["v1"]["scene"] == pair["v3"]["scene"], "unmatched initial scene")
        training.append({**row, "trained": {lane: result["replay"]["trained"] for lane, result in pair.items()}})
    trial.record(trial.root / "frozen.json", snapshots)
    return training, snapshots


def transfer_evidence(trial):
    plan = transfer.protocol(PROFILES, DEV_SEEDS, SCREEN_TICKS)
    require(trial.revision == plan["revision"] and trial.pins == plan["executables"],
            "transfer requires the pinned native revision and binaries")
    trial.record(trial.root / "plan.json", plan)
    training, snapshots = [], {}
    for name, arm in plan["arms"].items():
        targets = trial.targets if isinstance(trial, RestartTransfer) else None
        rows, checkpoints = training_evidence(transfer.Arm(trial, name), arm, targets=targets)
        training.extend(rows)
        snapshots.update({f"{name}-{tag}": cp for tag, cp in checkpoints.items()})
    transfer.check_pair(trial.root, plan)
    trial.record(trial.root / "frozen.json", snapshots)
    trial.check_logs()
    return plan, training, snapshots


def verify_unscreened(trial, snapshots):
    """Allow only a completed training journal or the original pre-dispatch path rejection."""
    require(not trial.live and not (trial.root / "results.json").exists() and not (trial.root / "island").exists(),
            "expected a training-only archive")
    for checkpoint in snapshots.values():
        require(not any(Path(checkpoint["path"]).parent.glob("island-*.json")), "prior Island output in archive")
    tag = next(iter(snapshots))
    label = f"{tag}-island-{DEV_SEEDS[0]}"
    if (trial.root / "logs" / f"{label}.json").exists():
        path = Path(snapshots[tag]["path"])
        rejected = path.parent / f"island-{DEV_SEEDS[0]}.json"
        trial.call(label, EVALUATOR, *island_arguments(path, DEV_SEEDS[0], rejected), overlap_rejection=True)
    trial.check_logs()


def public_screens(trial, plan, training, snapshots, *, archive=None, recovery=None):
    reports = trial.root / "island"
    inputs = [Path(cp["path"]).resolve().parent for cp in snapshots.values()]
    inputs.extend(trial.root / name for name in ("bin", *PROFILES))
    if archive:
        inputs.append(archive)
    separate(reports, *inputs)
    require(not trial.live or not reports.exists(), "Island reports require a fresh directory")
    for checkpoint in snapshots.values():
        require(sha256(Path(checkpoint["path"])) == checkpoint["sha256"], "checkpoint changed before screen")
    results, adapter = {}, None
    for tag, checkpoint in snapshots.items():
        path = Path(checkpoint["path"])
        results[tag] = []
        for seed in plan["public_seeds"]:
            job = label = f"{tag}-island-{seed}"
            if recovery and not trial.live:
                label = recovery.select(trial, job, lambda out: island_arguments(path, seed, out))
                if label is None:  # Explicit read-only interruption preflight.
                    return
            output = reports / f"{label}.json"
            separate(output, *inputs)
            require(sha256(path) == checkpoint["sha256"], "checkpoint changed before screen")
            stdout = trial.call(label, EVALUATOR, *island_arguments(path, seed, output))
            report = read_journal(output) if recovery else read_json(output)
            if plan.get("kind") == transfer.KIND:
                germline = report["germline_v11"]
                require(germline["restored"] is False and germline["source"] == "canonical_default",
                        "unexpected inherited wiring in fresh study")
            require(sha256(stdout) == sha256(output) and report["checkpoint_path"] == str(path),
                    "Island report differs from the executed screen")
            hardware = {k: v for k, v in report["hardware"].items() if k != "generation"}
            if adapter is None:
                adapter = hardware
            require(hardware and hardware == adapter, "different Island adapters")
            results[tag].append(dict(report_sha256=sha256(output), **screen(report, checkpoint, seed)))
            if job != label:
                results[tag][-1]["attempt"] = label
            require(sha256(path) == checkpoint["sha256"], "screen changed Current")
    trial.check_logs(recovery.old_logs if recovery else ())
    summary = dict(training=training, public_screens=results, hardware=adapter,
                   scope="Public feeding diagnostics only. No promotion or qualification.")
    if plan.get("kind") == transfer.KIND:
        summary["explore_minus_control"] = transfer.differences(results, plan, PROFILES)
    if recovery:
        recovery.finish(trial, summary)
    trial.record(trial.root / "results.json", summary)


def experiment(trial, plan):
    public_screens(trial, plan, *training_evidence(trial, plan))


def from_frozen(archive, output, source=None, *, resume=False, interruption=None, probe=False):
    require(not resume or (output and source and interruption), "missing screen recovery inputs")
    require(not probe or not (output or source or interruption), "probe only reads a frozen training archive")
    check_archive(archive)
    recovery = None
    if output:
        separate(output, archive)
        if source:
            require(resume or not os.path.lexists(output), "screen requires a new destination")
            separate(source, archive, output)
    saved = read_journal(archive / "plan.json")
    recovery_history = (archive / "training-stops").exists()
    require(not recovery_history or saved.get("kind") == transfer.KIND, "unexpected training recovery history")
    frozen = RestartTransfer(archive) if recovery_history else Trial(archive, None)
    probes = {} if probe else None
    if saved.get("kind") == transfer.KIND:
        require(not probe, "transfer already records probes in each training evidence file")
        plan, training, snapshots = transfer_evidence(frozen)
    else:
        plan = design(saved["founder"])
        training, snapshots = (training_evidence(frozen, plan, probes=probes) if probe
                               else training_evidence(frozen, plan))
    verify_unscreened(frozen, snapshots)
    if probe:
        print(json.dumps(probes, indent=2, allow_nan=False))
        return
    if output is None:
        print(f"Verified {len(training) * len(PROFILES)} training cycles and {len(snapshots)} frozen checkpoints "
              f"at {frozen.revision}. No screens executed.")
        return
    if resume:
        require_lab_output(output)
        require(training_revision(source, clean=True) == frozen.revision, "source does not match frozen training")
    if resume or not source:
        recovery = ScreenRecovery(output, archive, EVALUATOR, ENV, source=source, interruption=interruption)
    trial = Trial(output, archive / "bin" if source and not resume else None, source, frozen=frozen)
    public_screens(trial, plan, training, snapshots, archive=archive, recovery=recovery)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "screen", "resume", "audit", "transfer-plan", "transfer-train",
                                         "transfer-check", "transfer-resume"))
    parser.add_argument("--lab-root", type=Path, help="lab containing the stopped training and its guard receipt")
    parser.add_argument("--first-seed", type=int)
    parser.add_argument("--source", type=Path, help="matching Git checkout, required clean for screen or resume")
    parser.add_argument("--bin-dir", type=Path, help="four owned native .exe files, copied before running")
    parser.add_argument("--frozen", type=Path, help="read-only training archive for screen, resume or audit")
    parser.add_argument("--output", type=Path, help="new for run or screen, existing for resume or audit")
    parser.add_argument("--interruption", type=Path, help="guard .run.json for resume or read-only prefix audit")
    parser.add_argument("--probe", action="store_true", help="print transfer diagnostics for the original frozen pair")
    args = parser.parse_args(argv)
    if args.probe and not (args.mode == "audit" and args.frozen and not args.output):
        parser.error("--probe requires audit --frozen without --output")
    if args.mode not in ("plan", "transfer-plan") and sys.version_info < (3, 14):
        parser.error("use Python 3.14 or newer for the standard-library Zstandard reader")
    if args.mode in ("transfer-check", "transfer-resume"):
        if (args.first_seed is not None or args.frozen
                or not (args.source and args.bin_dir and args.output and args.interruption and args.lab_root)):
            parser.error("training recovery requires --source --bin-dir --output --lab-root --interruption, no overrides")
        return restart_transfer(args)
    if args.lab_root:
        parser.error("--lab-root is only valid for transfer-check and transfer-resume")
    if args.mode in ("transfer-plan", "transfer-train"):
        if args.first_seed is not None or args.frozen or args.interruption:
            parser.error("transfer fixes all seeds and starts fresh")
        if args.mode == "transfer-plan":
            if args.output or args.bin_dir or args.source:
                parser.error("transfer-plan takes no inputs")
            print(json.dumps(transfer.protocol(PROFILES, DEV_SEEDS, SCREEN_TICKS), indent=2))
            return
        if not (args.output and args.bin_dir and args.source):
            parser.error("transfer-train requires --output, --bin-dir and --source")
        source, binaries = plain_path(args.source), plain_path(args.bin_dir)
        plain_path(args.output.parent)
        output = args.output.absolute()
        separate(output, source, binaries.parent)
        require(not os.path.lexists(output) and training_revision(source, clean=True) == transfer.REVISION,
                "transfer requires a new output and clean pinned training source")
        transfer_evidence(Trial(output, binaries, source))
        return
    if (args.mode == "run") != bool(args.bin_dir):
        parser.error("only run takes --bin-dir and it is required")
    if args.source and args.mode not in ("run", "screen", "resume"):
        parser.error("--source is only valid for run, screen or resume")
    if args.mode in ("audit", "screen", "resume") and args.first_seed is not None:
        parser.error("archived training fixes all seeds")
    if args.mode in ("screen", "resume") and not (args.frozen and args.output and args.source):
        parser.error("screen and resume require --frozen, --output and --source")
    if args.mode == "resume" and not args.interruption:
        parser.error("resume requires --interruption from the foreground guard")
    if args.interruption and not (args.mode in ("resume", "audit") and args.output and args.frozen):
        parser.error("--interruption is only valid for a detached resume or prefix audit")
    if args.frozen:
        if args.mode not in ("screen", "resume", "audit"):
            parser.error("--frozen is only valid for screen, resume or audit")
        if args.mode == "screen":
            plain_path(args.output.parent)
        output = args.output and (args.output.absolute() if args.mode == "screen" else plain_path(args.output))
        return from_frozen(plain_path(args.frozen), output, args.source and plain_path(args.source),
                           resume=args.mode == "resume", interruption=args.interruption, probe=args.probe)
    if args.mode != "plan" and not args.output:
        parser.error("run or ordinary audit requires --output")
    seed = args.first_seed if args.first_seed is not None else 862701
    if args.mode == "audit":
        seed = read_json(args.output / "plan.json")["founder"]
    plan = design(seed)
    if args.mode == "plan":
        print(json.dumps(plan, indent=2))
    else:
        experiment(Trial(args.output.resolve(), args.bin_dir, args.source), plan)


if __name__ == "__main__":
    main()
