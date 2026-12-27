"""Matched fresh V1/V3 feeding experiment.

Plan and audit are read-only. Run trains and evaluates. Screen verifies an
already frozen study and runs only its evaluator, in a separate new directory.
Resume extends only a verified detached screen after a documented guard stop.
Transfer-plan and transfer-train select the fixed cue-free temperature study.
The latter stops after freezing all four arms for a detached screen.
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time

from care_host import read_json, sha256
from n2048_scoring import DEV_SEEDS, EAT_INTERACTION_PROTOCOL, SCREEN_TICKS, grade_island
from run_mixed_care_serial import validate_feeding_food, validate_receipt
from sensor_feeding_replay import inspect_cycle, require
from sensor_screen_recovery import ScreenRecovery, check_archive, plain_path, read_journal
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


def training_evidence(trial, plan, *, probes=None):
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
        rows, checkpoints = training_evidence(transfer.Arm(trial, name), arm)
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
    frozen = Trial(archive, None)
    saved = read_journal(archive / "plan.json")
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
    parser.add_argument("mode", choices=("plan", "run", "screen", "resume", "audit", "transfer-plan", "transfer-train"))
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
