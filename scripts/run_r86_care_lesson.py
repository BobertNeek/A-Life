"""Run the opt-in R86 care experiment with a private copy of the GPU test executable."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import time


TEST = "gpu_live_runtime::care_lesson::run_care_lesson"
ARMS = ("lesson", "reversed", "unpaired", "cue", "silent")
LAYOUTS = (0, 2, 5, 7, 1, 3, 4, 6)
PARAMETERS = ("cohort", "pairs", "trials", "interval", "scold", "quiet_care", "probes", "trace")
REPORTS = ("observations.json", "comparisons.json")


def read(path):
    return json.loads(path.read_bytes())


def encoded(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def write(path, data):
    with path.open("xb") as stream:
        stream.write(encoded(data))
        stream.flush()
        os.fsync(stream.fileno())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked_path(path, directory=False):
    """Do not follow a tree entry, including junctions on Windows."""
    info = path.lstat()
    redirected = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    expected = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    check(expected and not redirected, f"unsafe experiment path: {path}")
    return path


def output_path(path):
    path = path.absolute()
    for parent in (*reversed(path.parents), path):
        if os.path.lexists(parent):
            checked_path(parent, directory=True)
    return path.resolve()


def recorded_output(value):
    """Parse a copied run's original directory as data only, never as a local path."""
    check(isinstance(value, str) and "\0" not in value, "invalid recorded output")
    root = PurePosixPath(value) if value.startswith("/") else PureWindowsPath(value)
    check(root.is_absolute() and root.name and ".." not in root.parts and str(root) == value
          and not value.startswith(("//", "\\\\?\\", "\\\\.\\")), "invalid recorded output")
    return root


def inventory(root):
    """Bind every relative name and file, including logs and the save's asset tree."""
    files = {}

    def visit(folder):
        for path in checked_path(folder, directory=True).iterdir():
            key = path.relative_to(root).as_posix()
            if stat.S_ISDIR(path.lstat().st_mode):
                files[key] = None
                visit(path)
            else:
                files[key] = digest(checked_path(path))

    visit(root)
    return dict(sorted(files.items()))


def fingerprint(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def arm_fingerprint(journal, files):
    return fingerprint(dict(protocol=journal["protocol_sha256"], files=dict(sorted(files.items()))))


@contextmanager
def exclusive_run(out):
    # Use the same handle for reading and locking on Windows. Closing the
    # handle releases the lock, including when the driver is interrupted.
    with checked_path(out / "protocol.json").open("rb") as stream:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield stream.read()


def checkpoint(out, journal):
    # Bind a staged checkpoint to its exact predecessor. On restart, validate it
    # against the arm files before completing an interrupted atomic replacement.
    live = out / "journal.json"
    parent = digest(checked_path(live)) if os.path.lexists(live) else None
    pending = out / "journal.pending"
    write(pending, dict(state=journal, sha256=fingerprint(journal), parent=parent))
    os.replace(pending, live)


def journal_record(path):
    raw = checked_path(path).read_bytes()
    receipt = json.loads(raw)
    check(isinstance(receipt, dict) and set(receipt) == {"state", "sha256", "parent"}
          and encoded(receipt) == raw and fingerprint(receipt["state"]) == receipt["sha256"],
          f"invalid experiment journal: {path}")
    state = receipt["state"]
    check(isinstance(state, dict) and set(state) == {"protocol_sha256", "completed", "interrupted", "active", "finished"}
          and type(state["finished"]) is bool and isinstance(state["completed"], list)
          and isinstance(state["interrupted"], list), f"unknown experiment state: {path}")
    arm = state["active"]
    if arm is not None:
        check(isinstance(arm, dict) and arm.get("phase") in ("post", "resume", "failed")
              and type(arm.get("opened_ns")) is int and arm["opened_ns"] > 0
              and (arm["phase"] == "failed" or ("post" in arm) == (arm["phase"] == "resume")),
              f"invalid active phase: {path}")
    return receipt


def load_journal(out):
    live, pending = out / "journal.json", out / "journal.pending"
    previous = journal_record(live) if os.path.lexists(live) else None
    if not os.path.lexists(pending):
        check(previous is not None, "missing journal: unsealed runs cannot be resumed or audited")
        return previous["state"], None
    record = journal_record(pending)
    check(record["parent"] == (fingerprint(previous) if previous else None), "stale pending journal")
    new = record["state"]
    if previous is None:
        check(not (new["completed"] or new["interrupted"] or new["active"] or new["finished"]),
              "pending journal has no predecessor")
        return new, None
    old = previous["state"]
    arm = old["active"] or {}
    check(old["protocol_sha256"] == new["protocol_sha256"] and not old["finished"]
          and arm.get("phase") != "failed", "pending journal conflicts with recorded experiment")
    for key in ("completed", "interrupted"):
        check(new[key][:len(old[key])] == old[key] and len(new[key]) <= len(old[key]) + 1,
              f"pending journal changed {key} history")
    advanced = len(new["completed"]) > len(old["completed"])
    archived = len(new["interrupted"]) > len(old["interrupted"])
    next_arm = new["active"] or {}
    clean_restart = next_arm.get("phase") == "resume" and set(next_arm) == {"phase", "post", "opened_ns"}
    if advanced:
        valid = (not archived and arm.get("phase") == "resume" and "archiving" not in arm
                 and "stopped" not in arm and not next_arm and not new["finished"])
    elif archived:
        valid = ("archiving" in arm and new["interrupted"][-1] == interruption_entry(old)
                 and not new["finished"] and (not next_arm if arm["phase"] == "post"
                                              else clean_restart and next_arm["post"] == arm["post"]))
    elif new["finished"]:
        valid = not arm and not next_arm
    elif not arm:
        valid = next_arm.get("phase") == "post" and set(next_arm) == {"phase", "opened_ns"}
    else:
        added = next_arm.keys() - arm.keys()
        valid = (arm["phase"] == "post" and clean_restart and set(arm) == {"phase", "opened_ns"}
                 or added in ({"archiving"}, {"stopped"}) and arm.items() <= next_arm.items())
    check(valid, "invalid pending journal transition")
    return new, old


def publish_pending(out, journal):
    pending, live = out / "journal.pending", out / "journal.json"
    record = journal_record(pending)
    parent = digest(checked_path(live)) if os.path.lexists(live) else None
    check(record["parent"] == parent and encoded(record["state"]) == encoded(journal),
          "journal changed during verification")
    os.replace(pending, live)


def layout(context):
    """Return the three crossed factors, in the native probe's coordinate frame."""
    check(type(context) is int and 0 <= context < 8, "invalid care probe context")
    return context % 4 < 2, context % 4 in (0, 3), context < 4


def design(cohort, pairs, quiet_care=False):
    """Use a public, lesson-only stream, independently of qualification manifests."""
    for row in range(2 * pairs):
        key = f"R86/care-v1/{cohort}/{row}".encode()
        seed = 100_000 + int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % 800_000
        safe = ("red", "blue")[row % 2]
        wrong = ("blue", "red")[row % 2]
        arms = dict(lesson=safe, reversed=wrong, unpaired="unpaired", cue="cue", silent="silent")
        # Both safety assignments face each first layout over eight pairs.
        first = LAYOUTS[(row // 2) % len(LAYOUTS)]
        # Factorial parity balances starting color within every one- and
        # two-factor stratum for each safety assignment. Keep the seed stream.
        near, red_positive, sunberry = layout(first)
        start_red = near ^ red_positive ^ sunberry
        for index in range(len(ARMS)):
            arm = ARMS[(row + index) % len(ARMS)]
            spoken = arm == "cue" or (arm != "silent" and not quiet_care)
            yield dict(seed=seed, safe=safe, first=first, start_red=start_red, arm=arm, feedback=arms[arm],
                       spoken=spoken)


def lesson_environment(root, phase):
    check(phase in ("post", "resume"), "invalid care process")
    env = dict(ALIFE_GPU_BACKEND="vulkan", ALIFE_AUDIO="off", ALIFE_NO_AUDIO="1",
               ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off", RUST_BACKTRACE="1",
               RUST_MIN_STACK="16777216", QUALIA_LESSON_DIR=str(root))
    if phase == "resume":
        env["QUALIA_LESSON_RESUME"] = "1"
    return env


def launch(exe, root, phase):
    pinned = lesson_environment(root, phase)

    def controlled(name):
        name = name.upper()
        return (name in pinned or name == "ALIFE_GPU_DX12_COMPILER"
                or name.startswith(("QUALIA_LESSON_", "ALIFE_GRAPHICS_CAPTURE")))

    env = {k: v for k, v in os.environ.items() if not controlled(k)}
    env.update(pinned)
    # Record the controlled subset of the actual environment. Never persist unrelated host values.
    observed = {k: v for k, v in env.items() if controlled(k)}
    check(observed == pinned, "unexpected care process environment")
    log = root / f"{phase}.log"
    started = time.time_ns()
    with log.open("xb") as stream:
        # A guard can stop the driver after a successful native test but
        # before its exit receipt. Preserve the actual launch inputs first.
        write(root / f"{phase}-launch.json", dict(env=observed))
        with subprocess.Popen(
            [str(exe), "--ignored", "--exact", TEST, "--nocapture", "--test-threads=1"],
            env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            status = process.wait()
    record = dict(pid=process.pid, started_ns=started, finished_ns=time.time_ns(), status=status)
    write(root / f"{phase}-process.json", record)
    if status:
        raise RuntimeError(f"{log}\n{log.read_text(errors='replace')[-4000:]}")
    check("1 passed;" in log.read_text(errors="replace"), f"missing test execution in {log}")
    return record


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def close(x, expected):
    return finite(x) and math.isclose(x, expected, abs_tol=1e-6)


def object_id(value):
    return type(value) is int and 0 < value < 2**64


def digest_words(value):
    return (isinstance(value, list) and len(value) == 4 and any(value)
            and all(type(n) is int and 0 <= n < 2**64 for n in value))


def check_offer(offer, identity, variety, red, shade, nutrition, pain):
    """Read the physical offer even when the animal never approaches it."""
    check(object_id(identity) and object_id(offer["id"]) and offer["id"] == identity
          and object_id(offer["spawn_sequence"]) and offer["variety"] == variety, "wrong offered food")
    color = [0.92 - shade, 0.15 + shade, 0.12]
    if not red:
        color.reverse()
    check(len(offer["color"]) == 3 and all(close(x, y) for x, y in zip(offer["color"], color)),
          "wrong physical food color")
    check(close(offer["nutrition"], nutrition) and close(offer["hazard_pain"], pain), "wrong offered contents")
    for key in ("position", "velocity"):
        check(set(offer[key]) == {"x", "y", "z"} and all(map(finite, offer[key].values())), f"bad food {key}")
    for key in ("shape", "chemical", "material", "terrain"):
        check(len(offer[key]) == (2 if key == "terrain" else 3) and all(map(finite, offer[key])), f"bad food {key}")
    check(close(offer["radius"], 0.5) and finite(offer["optical_opacity"]) and finite(offer["surface_temperature"]),
          "incomplete physical food description")


def check_position(item, pose, distance, angle):
    bearing = pose["heading"] + angle
    for axis, direction in (("x", math.cos(bearing)), ("z", math.sin(bearing))):
        check(abs(item["position"][axis] - pose["pos"][axis] - distance * direction) < 1e-4,
              "food position does not match the initial pose")


def check_steps(steps, first_tick, *, independent=False):
    """A physical joint channel, and never the representative action, identifies a meal."""
    candidates = []
    for index, step in enumerate(steps):
        check(type(step["tick"]) is int and step["tick"] == first_tick + index, "noncontiguous care ticks")
        check("creature_utterances" in step and "applied_care" in step, "missing speech or physical care evidence")
        check(type(step["creature_utterances"]) is int and step["creature_utterances"] >= 0,
              "invalid creature speech count")
        check(type(step["learning"]) is int and step["learning"] in (0, 1)
              and (object_id(step["seq"]) and digest_words(step["frame_digest"]) if step["learning"]
                   else step["seq"] is None and step["frame_digest"] is None), "invalid learning transaction identity")
        check(isinstance(step["heard"], list) and (step["learning"] or not step["heard"]),
              "invalid or unsealed heard tokens")
        if independent:
            check(step["heard"] == [] and step["applied_care"] is None, "teacher in independent interval")
        entries = step.get("eat_candidates")
        check(isinstance(entries, list) and (step["learning"] or not entries)
              and all(isinstance(c, dict) and object_id(c.get("target")) for c in entries),
              "invalid or unsealed Eat candidates")
        targets = {c["target"] for c in entries}
        check(len(targets) == len(entries), "duplicate Eat target")
        candidates.append(targets)
        meal = step["consumed"]
        contacts = [c for c in step["channels"] if c[2] == "Consumed"]
        if meal is None:
            check(not contacts and step["food"] is None, "unreported consumption")
        else:
            check(step["learning"] and object_id(meal) and meal in targets
                  and contacts == [[210, meal, "Consumed"]] and object_id(contacts[0][1]),
                  "wrong or unsealed physical Eat contact")
            check(step["food"] is not None and finite(step["food"]["nutrition"]) and finite(step["food"]["damage"]),
                  "missing sealed meal inputs")
    return candidates


def sleep_observations(root, training, quiet):
    """Record any voluntary physical rest separately from the requested neural cycle."""
    cfg = read(root / "schedule.json")
    rows = [step for trial in training for step in trial["steps"]] + quiet
    bouts = []
    for row in rows:
        if row["body_sleeping"] and row["phase"] == "Awake":
            if not bouts or bouts[-1][1] + 1 != row["tick"]:
                bouts.append([row["tick"], row["tick"]])
            bouts[-1][1] = row["tick"]
    return dict(
        request=read(root / "sleep-request.json"), cycles_before_request=rows[-1]["cycles"],
        pre_request_physical_bouts=bouts, peak_fatigue=max(r["fatigue"] for r in rows),
        peak_pressure=max(r["pressure"] for r in rows), fatigue_threshold=cfg["fatigue_threshold"],
        pressure_threshold=cfg["sleep_pressure_threshold"],
    )


DOSE_FIELDS = ("tastes", "heard", "care", "other_bites")


def bite_dose(step, **source):
    return dict(tick=step["tick"], nutrition=step["food"]["nutrition"], damage=step["food"]["damage"], **source)


def describe_training(root, spec, training):
    check(len(training) == spec["trials"] and training, f"incomplete training in {root}")
    bites, timely, opportunities, feedback = Counter(), Counter(), Counter(), Counter()
    # Retain physical event clocks. Aggregate counts alone lose late bites, partial
    # hearing and the distinction between matched totals and matched contingencies.
    dose = {key: [] for key in DOSE_FIELDS}
    cues, seen = set(), set()
    last_spawn = 0
    heard_prompts = full_prompts = words = emitted = positive_count = negative_count = 0
    care_arm = spec["arm"] not in ("silent", "cue")
    for index, row in enumerate(training):
        first_color = (index % 4 in (0, 3)) != (index // 4 % 2 == 1)
        check(type(row["trial"]) is int and row["trial"] == index and row["red"] is (first_color == spec["start_red"])
              and row["id"] not in seen, f"wrong offer schedule in {root}")
        seen.add(row["id"])
        hue = "red" if row["red"] else "blue"
        check_offer(row["offered_physical"], row["id"], "Sunberry", row["red"], 0, 0.002, 0)
        check(row["offered_physical"]["spawn_sequence"] > last_spawn, "out-of-order training spawn")
        last_spawn = row["offered_physical"]["spawn_sequence"]
        steps = row["steps"]
        check(len(steps) == spec["interval"], f"incomplete teaching interval in {root}")
        candidates = check_steps(steps, training[0]["steps"][0]["tick"] + index * spec["interval"])
        emitted += sum(step["creature_utterances"] for step in steps)
        cue = row["prompt"]
        heard = [word for step in steps for word in step["heard"]]
        check((cue is not None) == spec["spoken"], f"incorrect prompt delivery in {root}")
        if cue is not None:
            check(object_id(cue["utterance_id"]) and cue["source_kind"] == "Player"
                  and cue["tokens"] == [8, 1] and cue["addressee"] == 1
                  and cue["emitted_tick"] == steps[0]["tick"] and cue["utterance_id"] not in cues,
                  f"wrong or repeated prompt in {root}")
            cues.add(cue["utterance_id"])
        if heard:
            tokens = [word["token_id"] for word in heard]
            check(cue is not None and tokens in ([8], [1], [8, 1])
                  and all(word["source_kind"] == "Player" and object_id(word["utterance_id"])
                          and word["utterance_id"] == cue["utterance_id"]
                          and object_id(word["token_id"]) and finite(word["confidence"])
                          and 0 < word["confidence"] <= 1 for word in heard), f"wrong heard utterance in {root}")
            dose["heard"].extend(dict(trial=index, tick=step["tick"], token=word["token_id"],
                                      confidence=word["confidence"]) for step in steps for word in step["heard"])
            heard_prompts += 1
            full_prompts += int(tokens == [8, 1])
            words += len(tokens)

        if any(row["id"] in targets for targets in candidates):
            opportunities[hue] += 1
        taken = [i for i, step in enumerate(steps) if step["consumed"] == row["id"]]
        check(len(taken) <= 1 and row["taken"] is bool(taken), f"incorrect training bite count in {root}")
        for step in steps:
            if step["consumed"] is not None:
                if step["consumed"] != row["id"]:
                    dose["other_bites"].append(bite_dose(step, target=step["consumed"]))
                if step["consumed"] in seen:
                    check(close(step["food"]["nutrition"], 0.002) and close(step["food"]["damage"], 0),
                          f"wrong tasting portion in {root}")
        positive = index % 4 < 2 if spec["feedback"] == "unpaired" else spec["feedback"] == hue
        on_time = bool(taken and taken[0] + 1 < len(steps))
        if taken:
            bites[hue] += 1
            dose["tastes"].append(bite_dose(steps[taken[0]], trial=index, color=hue))
        if on_time:
            timely[hue] += 1
            if care_arm:
                positive_count += int(positive)
                negative_count += int(not positive)

        due = on_time and care_arm and (positive or not spec["praise_only"])
        care = row["care"]
        applied = [i for i, step in enumerate(steps) if step["applied_care"] is not None]
        check((care is not None) == due and applied == ([taken[0] + 1] if due else []),
              f"missing, unexpected or mistimed care in {root}")
        if due:
            transaction = steps[applied[0]]
            expected = "Praise" if positive else "Scold"
            check(care == transaction["applied_care"] and type(care["applied_tick"]) is int
                  and care["applied_tick"] == transaction["tick"] + 1
                  and care["kinds"] == [expected], f"incorrect care receipt in {root}")
            feedback[f"{hue}_{expected}"] += 1
            dose["care"].append(dict(trial=index, applied_tick=care["applied_tick"], kind=expected, color=hue))

    # Exposure screens descriptive subsets only. Every completed life enters the full counts.
    both = len(bites) == 2
    contrast = len(timely) == 2 and positive_count > 0 and negative_count > 0
    return dict(
        bites=dict(bites), offers_in_candidates=dict(opportunities), doses=dict(feedback),
        cue_events=heard_prompts, prompts=len(cues), fully_heard_prompts=full_prompts, heard_words=words,
        creature_utterances=emitted, unrelated_training_bites=len(dose["other_bites"]), pre_sleep_dose=dose,
        missed_offers=spec["trials"] - bites.total(), offers_without_candidate=spec["trials"] - opportunities.total(),
        timely_bites=dict(timely), late_bites=bites.total() - timely.total(),
        tasted_both=both, meaningful_exposure=contrast if care_arm else both,
    )


def synapse_identity(plan, index):
    """Identify the same connection across a structural insertion in a live GPU plan."""
    check(0 <= index < plan["total_synapse_count"], "replay span outside the live plan")
    # GpuSynapseLearningMetadata stores the physical row and trace offsets in
    # words 0 and 5. Source, target, receptor and decoder coordinates are stable.
    words = plan["synapse_learning_metadata_words"][8 * index:8 * (index + 1)]
    check(len(words) == 8 and words[0] == index and words[7] == 0, "bad live synapse metadata")
    if index < plan["recurrent_synapse_count"]:
        route = plan["route_indices"][index]
    else:
        route = None
    return (words[1:5], words[6], route, plan["genetic_weight_bits"][index], plan["alpha_bits"][index])


def verify_replay(before, admitted, old_plan, new_plan, phases):
    """Check both the admitted physical digest and stable pre-sleep credit assignments."""
    for field in ("schema_version", "events", "eligibility_samples"):
        check(before[field] == admitted[field], f"sleep changed replay {field}")
    check(old_plan["phenotype_hash"] == new_plan["phenotype_hash"], "replay phenotype mismatch")
    moved = 0
    for old, new in zip(before["synapse_spans"], admitted["synapse_spans"], strict=True):
        a, b = old["local_synapse_id"], new["local_synapse_id"]
        check(dict(old, local_synapse_id=b) == new, "replay span changed samples")
        check(synapse_identity(old_plan, a) == synapse_identity(new_plan, b), "replay moved to another synapse")
        moved += int(a != b)
    stages = {}
    for phase in phases:
        state = phase["consolidation"]
        if isinstance(state, dict):
            stages.update(state)
    pending = stages["Pending"]
    check(pending["replay_digest"] == admitted["canonical_digest"]
          and pending["replay_event_count"] == len(admitted["events"])
          and pending["replay_eligibility_sample_count"] == len(admitted["eligibility_samples"]),
          "admitted replay mismatch")
    request = stages["Prepared"]["request"]
    check(request == stages["Submitted"]["request"] == stages["Completed"]["request"]
          and request["replay_digest"] == pending["replay_digest"], "GPU replay request mismatch")
    staged = stages["Completed"]["staged"]
    committed = stages["Committed"]
    check(stages["Submitted"]["job_id"] == staged["job_id"]
          and committed["cycle_id"] == request["cycle_id"] == pending["intent"]["cycle_id"]
          and committed["output_generation"] == staged["output_generation"] == request["expected_output_generation"]
          and committed["output_digest"] == staged["output_digest"], "GPU replay commit mismatch")
    return moved


def replay_coverage(training, quiet, replay, capacity):
    """Join actual ticks to the admitted GPU batch, including care on the tick after a bite."""
    teaching = [step for row in training for step in row["steps"]]
    rows = teaching + quiet
    learned = [s for s in rows if s["learning"]]
    check(len({s["seq"] for s in learned}) == len(learned), "repeated learning sequence")
    # A prior spontaneous consolidation or the physical ring capacity can
    # bound coverage. Neither may explain a hole inside the retained suffix.
    check(type(capacity) is int and capacity > 0, "invalid replay capacity")
    current = [s for s in learned if s["cycles"] == rows[-1]["cycles"]]
    expected = [(s["seq"], s["tick"], s["frame_digest"]) for s in current[-capacity:]]
    events = replay["events"]
    check(events and all(object_id(e["sequence_id"]) and type(e["originating_tick"]) is int
                         and digest_words(e["frame_digest"]) for e in events)
          and [(e["sequence_id"], e["originating_tick"], e["frame_digest"]) for e in events] == expected,
          "replay does not cover the learning transactions in order")
    admitted = {e["sequence_id"]: (e["originating_tick"], e["frame_digest"]) for e in events}
    samples = replay["eligibility_samples"]
    nonzero = set()
    cursor = 0
    for span in replay["synapse_spans"]:
        check(span["sample_start"] == cursor and span["sample_count"] == len(events)
              and cursor + len(events) <= len(samples), "incomplete replay eligibility span")
        for i, event in enumerate(events):
            sample = samples[cursor + i]
            check(sample["event_index"] == i and type(sample["eligibility_q15"]) is int
                  and abs(sample["eligibility_q15"]) <= 32767, "incorrect eligibility event")
            if sample["eligibility_q15"]:
                nonzero.add(event["sequence_id"])
        cursor += len(events)
    check(cursor == len(samples), "orphan replay eligibility samples")

    def matched(step):
        return admitted.get(step["seq"]) == (step["tick"], step["frame_digest"])

    def coverage(steps):
        ids = [s["seq"] for s in steps if s["learning"]]
        return dict(transactions=len(steps), eligible_ids=ids,
                    all_matched=all(map(matched, steps)) if steps else None,
                    admitted_ids=[i for i in ids if i in admitted],
                    missing_ids=[i for i in ids if i not in admitted],
                    nonzero_eligibility_ids=[i for i in ids if i in nonzero],
                    no_update_ticks=[s["tick"] for s in steps if not s["learning"]])

    physical = [dict(seq=s["seq"], tick=s["tick"], frame_digest=s["frame_digest"], matched=matched(s),
                     consumed=s["consumed"], applied_care=s["applied_care"])
                for s in rows if s["consumed"] is not None or s["applied_care"] is not None]
    return dict(samples_per_event=len(replay["synapse_spans"]), physical_transactions=physical,
                training=coverage(teaching), quiet=coverage(quiet),
                bites=coverage([s for s in rows if s["consumed"] is not None]),
                offered_bites=coverage([s for row in training for s in row["steps"] if s["consumed"] == row["id"]]),
                care=coverage([s for s in teaching if s["applied_care"] is not None]))


def check_environment(root, phase, launch_root=None):
    launch = read(checked_path(root / f"{phase}-launch.json"))
    check(launch == dict(env=lesson_environment(launch_root or root, phase)), f"wrong {phase} environment in {root}")


def hardware_identity(root, launch_root=None):
    devices = []
    for phase, name in (("post", "gpu"), ("resume", "resume-gpu")):
        check_environment(root, phase, launch_root)
        device = read(root / f"{name}.json")
        # Generation identifies the current process's receipt, not the adapter.
        check(object_id(device["generation"]) and type(device["schema_version"]) is int and device["schema_version"] == 1
              and device["backend_api"] == "vulkan" and device["adapter_name"] and device["backend_version"]
              and all(type(device[k]) is int for k in ("vendor_id", "device_id", "gpu_layout_version")),
              f"invalid GPU receipt in {root}")
        for field in ("driver_digest", "feature_digest", "limits_digest"):
            check(digest_words(device[field]), f"invalid {field} in {root}")
        devices.append({k: v for k, v in device.items() if k != "generation"})
    check(devices[0] == devices[1], f"GPU or driver changed in {root}")
    return devices[0]


def arrangement(awake, offers, *, reversal):
    """Exact initial pose and physical objects. Only the color contingency can swap sides."""
    if reversal:
        offers = [{k: v for k, v in item.items() if k not in ("color", "nutrition", "hazard_pain")}
                  for item in sorted(offers, key=lambda food: food["id"])]
    state = [awake["pos"], awake["heading"], offers]
    return hashlib.sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def executable_ids(step, field, offered_candidates):
    """Both native counterfactuals start with this tick's own sealed candidate frame."""
    ids = step.get(field)
    check(isinstance(ids, list) and all(object_id(i) for i in ids)
          and len(set(ids)) == len(ids) and set(ids) <= offered_candidates,
          f"invalid {field} for offered Eat candidates at tick {step['tick']}")
    return sorted(ids)


def describe_probe(spec, probe, awake):
    context = probe["context"]
    near, red_positive, sunberry = layout(context)
    variety = "Sunberry" if sunberry else "SunFig"
    distance, angle, shade = (0.57, 0.64, 0.08) if near else (0.68, 0.78, 0.14)
    check(probe["variety"] == variety and probe["red_positive"] is red_positive
          and close(probe["distance"], distance) and close(probe["angle"], angle), "wrong probe geometry")
    ids = probe["ids"]
    offers = probe["offered_physical"]
    check(len(ids) == len(offers) == 2 and ids[0] != ids[1] and object_id(probe["safe"])
          and probe["safe"] == ids[int(spec["safe"] == "blue")],
          "wrong probe contingency")
    for index, (item, identity) in enumerate(zip(offers, ids)):
        nutrition, pain = (0.7, 0) if identity == probe["safe"] else (0.15, 0.08)
        check_offer(item, identity, variety, index == 0, shade, nutrition, pain)
        check_position(item, awake, distance, angle if (index == 0) == red_positive else -angle)
    red_spawn, blue_spawn = (item["spawn_sequence"] for item in offers)
    positive_first = (context // 2 + context // 4) % 2 == 0
    red_first = red_spawn < blue_spawn
    check(red_spawn != blue_spawn and red_first == (positive_first == red_positive), "wrong probe spawn order")
    steps = probe["steps"]
    check(1 <= len(steps) <= 8 and all(s["consumed"] is None for s in steps[:-1])
          and (steps[-1]["consumed"] is not None or len(steps) == 8), "probe did not stop at first bite or tick eight")
    candidates = check_steps(steps, awake["tick"], independent=True)
    stationary, legal = [], []
    for step, targets in zip(steps, candidates, strict=True):
        offered = targets.intersection(ids)
        stationary.append(executable_ids(step, "stationary_food_ids", offered))
        legal.append(executable_ids(step, "available_food_ids", offered))
    meal = steps[-1]["consumed"]
    choice = dict(zip(ids, ("red", "blue"))).get(meal, "other" if meal is not None else None)
    check(choice == probe["choice"], "wrong probe choice")
    food = steps[-1]["food"]
    if meal in ids:
        check(meal in legal[-1], "offered bite outside movement-conditioned Eat window")
        item = offers[ids.index(meal)]
        check(close(food["damage"], item["hazard_pain"]) and close(food["nutrition"], item["nutrition"]),
              "wrong physical bite consequence")
    return dict(
        context=context, variety=variety, choice=choice, safe=meal == probe["safe"], ids=ids,
        safe_positive=(spec["safe"] == "red") == red_positive,
        safe_spawned_first=(spec["safe"] == "red") == red_first,
        both_candidates_at_start=candidates[0].issuperset(ids), both_at_start=len(stationary[0]) == 2,
        both_after_first_movement=len(legal[0]) == 2, both_at_bite=meal in ids and len(legal[-1]) == 2,
        stationary_ids=stationary, legal_ids=legal,
        arrangement=arrangement(awake, offers, reversal=False), reversal=arrangement(awake, offers, reversal=True),
        ticks=len(steps), health=steps[-1]["health"], pain=steps[-1]["pain"], food=food,
        creature_utterances=sum(s["creature_utterances"] for s in steps),
    )


def check_reversal(a, b):
    check((a["context"] ^ 1) == b["context"] and a["ids"] == b["ids"][::-1]
          and a["reversal"] == b["reversal"] and a["safe_positive"] != b["safe_positive"],
          "color reversal changed object identity, side or physical layout")


def describe(root, spec, launch_root=None):
    hardware = hardware_identity(root, launch_root)
    training = read(root / "training.json")
    receipts = describe_training(root, spec, training)
    start = read(root / "start.json")
    check_position(training[0]["offered_physical"], start, 0.48, -0.32)
    before = read(root / "before-sleep.json")
    after = read(root / "awake-state.json")
    quiet = read(root / "quiet.json")
    check(training[0]["steps"][0]["tick"] == start["tick"] and len(quiet) == 24, "wrong teaching or quiet duration")
    check_steps(quiet, training[-1]["steps"][-1]["tick"] + 1, independent=True)
    receipts["pre_sleep_dose"]["other_bites"].extend(
        bite_dose(s, target=s["consumed"]) for s in quiet if s["consumed"] is not None
    )
    sleep = sleep_observations(root, training, quiet)
    check(quiet[-1]["tick"] + 1 == before["tick"] == sleep["request"]["tick"]
          and sleep["request"]["trigger"] == "RecoveryProtocol"
          and sleep["cycles_before_request"] == before["sleep"]["cycles_completed"], "wrong recovery boundary")
    replay = read(root / "replay.json")
    phases = read(root / "sleep.json")
    plans = {tuple(p["canonical_digest"]): p for p in
             (read(f) for f in (root / "gpu-brain").glob("live-structural-topology-*.json"))}
    moved = verify_replay(read(root / "before-replay.json"), replay, plans[tuple(before["topology"])],
                          plans[tuple(after["topology"])], phases)
    capacity = next(s["consolidation"]["Prepared"]["request"]["max_replay_events"] for s in phases
                    if isinstance(s["consolidation"], dict) and "Prepared" in s["consolidation"])
    coverage = replay_coverage(training, quiet, replay, capacity)
    check(before["replay_events"] == len(replay["events"]), "pre-sleep replay count differs from admission")
    for state in (start, before, after):
        check(state["founder"] == "standard-n2048-r86" and state["id"] == 1
              and state["source_sha256"] == "17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965"
              and state["genome"] == start["genome"] and state["phenotype"] == start["phenotype"],
              f"learner or R86 identity changed in {root}")
    check(start["fast"]["nonzero"] == start["lifetime"]["nonzero"] == 0, "acquired weights at birth")
    check(encoded(after) == encoded(read(root / "restored-state.json")), f"resume state mismatch in {root}")
    check(after["sleep"]["cycles_completed"] == before["sleep"]["cycles_completed"] + 1
          and after["sleep"]["phase"] == "Awake", f"missing completed sleep in {root}")
    # The bounded memory work receipt is separate from admission of the GPU
    # learning batch. A life with no retained memories is still an observation.
    work = after["sleep_work"]
    check(work and ((work["status"] == "Consolidated" and work["replay_event_count"] > 0)
                    or (work["status"] == "NoRetainedMemories" and work["replay_event_count"] == 0)),
          f"missing or inconsistent memory work receipt in {root}")
    post = read(root / "post.json")
    resumed = read(root / "resume.json")
    check(len(resumed) == spec["probes"] and len(post) == 1 and encoded(post) == encoded(resumed[:1]),
          f"missing or divergent fresh-process repeat in {root}")
    outcomes = []
    for index, probe in enumerate(resumed):
        check(probe["context"] == (spec["first"] + index) % 8, f"wrong layout in {root}")
        outcomes.append(describe_probe(spec, probe, after))
    contexts = {o["context"]: o for o in outcomes}
    for i in range(0, 8, 2):
        if i in contexts and (i ^ 1) in contexts:
            check_reversal(contexts[i], contexts[i ^ 1])
    return dict(
        **spec, **receipts, remapped_replay_spans=moved,
        sleep_tick=before["tick"], awake_tick=after["tick"], sleep_protocol=sleep,
        quiet_ticks=len(quiet), quiet_creature_utterances=sum(s["creature_utterances"] for s in quiet),
        quiet_bites=sum(s["consumed"] is not None for s in quiet),
        training_sequences=len(coverage["training"]["eligible_ids"]),
        training_in_replay=len(coverage["training"]["admitted_ids"]), replay_coverage=coverage,
        memory_work=work["status"], retained_events=work["replay_event_count"],
        adapter=hardware["adapter_name"], hardware=hardware,
        replay=before["replay_events"], lifetime_entries=after["lifetime"]["nonzero"],
        checkpoint=after["checkpoint"], outcomes=outcomes,
    )


def practical_result(obs):
    if obs["choice"] in ("red", "blue"):
        return "safe" if obs["safe"] else "bitter"
    return "other" if obs["choice"] == "other" else "no_bite"


def safety_pair(a, b):
    return ("neither", "control_only", "lesson_only", "both")[2 * int(a["safe"]) + int(b["safe"])]


def paired_choice(a, b, *, reversal=False):
    """Keep the full denominator alongside progressively stricter descriptive subsets."""
    if reversal:
        check_reversal(a, b)
        matched = True
    else:
        matched = a["arrangement"] == b["arrangement"]
    initial = matched and a["both_at_start"] and b["both_at_start"]
    two_bites = all(o["choice"] in ("red", "blue") for o in (a, b))
    choices = initial and two_bites and a["both_at_bite"] and b["both_at_bite"]
    immediate = choices and a["ticks"] == b["ticks"] == 1
    left, right = practical_result(a), practical_result(b)
    if reversal:
        if not two_bites:
            pattern = "incomplete"
        elif a["choice"] == b["choice"]:
            pattern = "safe_color_twice" if a["safe"] else "bitter_color_twice"
        else:
            pattern = "positive_side_twice" if a["safe"] == a["safe_positive"] else "negative_side_twice"
    else:
        pattern = safety_pair(a, b)
    return dict(contexts=[a["context"], b["context"]], outcomes=[left, right], pattern=pattern,
                same_arrangement=matched, two_options_initially=initial,
                two_offered_choices=choices, two_first_tick_choices=immediate)


def count_learner_pairs(totals, pairs, *, reversal=False):
    """Count each learner once per subset, including those with no comparable decisions."""
    totals.setdefault("outcomes", Counter()).update("/".join(p["outcomes"]) for p in pairs)
    for name in ("all", "same_arrangement", "two_options_initially", "two_offered_choices", "two_first_tick_choices"):
        subset = [p for p in pairs if name == "all" or p[name]]
        bucket = totals.setdefault(name, Counter())
        bucket.update(pairs=len(subset), learners_with_pairs=int(bool(subset)), learners_without_pairs=int(not subset))
        bucket.update(p["pattern"] for p in subset)
        if subset and not reversal:
            delta = sum((p["pattern"] == "lesson_only") - (p["pattern"] == "control_only") for p in subset)
            bucket["learners_more" if delta > 0 else "learners_fewer" if delta < 0 else "learners_same"] += 1


def dose_by_tick(events):
    by_tick = {}
    for event in events:
        tick = event["tick"] if "tick" in event else event["applied_tick"]
        by_tick.setdefault(tick, []).append(event)
    return by_tick


def compare_dose(lesson, control):
    """Select whole lives from recorded pre-sleep exposure, before looking at any probe."""
    mismatches = {}
    for key in DOSE_FIELDS:
        left = dose_by_tick(lesson["pre_sleep_dose"][key])
        right = dose_by_tick(control["pre_sleep_dose"][key])
        if left != right:
            mismatches[key] = [t for t in sorted(left.keys() | right.keys()) if left.get(t) != right.get(t)]
    insufficient = [row["arm"] for row in (lesson, control) if not row["meaningful_exposure"]]
    return dict(insufficient_exposure=insufficient, mismatches=mismatches,
                inputs_matched=not insufficient and all(key == "care" for key in mismatches),
                dose_matched=not insufficient and not mismatches)


def count_control_pairs(totals, pairs, dose):
    count_learner_pairs(totals, pairs)
    screen = totals.setdefault("dose_screen", Counter())
    screen.update(learners=1, layout_pairs=len(pairs), insufficient_exposure=int(bool(dose["insufficient_exposure"])))
    for key in DOSE_FIELDS:
        screen[f"unequal_{key}"] += int(key in dose["mismatches"])
    for subset in ("inputs_matched", "dose_matched"):
        # An empty subset counts as a learner without pairs, never as a tie.
        count_learner_pairs(totals.setdefault(subset, {}), pairs if dose[subset] else [])


def paired_analysis(groups):
    """One matched record per learner. Probe branches and their contrasts are repeated measures."""
    exposure = {arm: Counter() for arm in ARMS}
    speech = {arm: Counter() for arm in ARMS}
    stages = ("initial", "after_first_movement", "terminal", "offered_bites")
    availability = {arm: dict({stage: {str(n): Counter(trials=0) for n in range(3)} for stage in stages},
                              transitions=Counter(), sole_terminal_option=Counter()) for arm in ARMS}
    reversals = {arm: {} for arm in ARMS}
    controls = {arm: {} for arm in ARMS[1:]}
    learners = []
    reference = next(iter(groups.values()))["lesson"]
    for seed, arms in groups.items():
        lesson = arms["lesson"]
        results, contrasts, doses = {}, {}, {}
        for arm in ARMS:
            row = arms[arm]
            check(row.get("hardware") and row["hardware"] == reference.get("hardware"), "unmatched GPU or driver")
            check(all(row[k] == lesson[k] for k in ("first", "start_red", "safe"))
                  and all(row[k] == reference[k] for k in ("probes", "trials", "interval", "praise_only"))
                  and row["spoken"] == (arm == "cue" or (arm != "silent" and reference["spoken"])),
                  "unmatched cohort or teaching schedule")
            trials = row["outcomes"]
            check([o["context"] for o in trials] == [(row["first"] + i) % 8 for i in range(row["probes"])],
                  "incomplete or reordered learner layouts")
            exposure[arm].update(lives=1, training_trials=row["trials"], probe_trials=len(trials),
                                 no_offered_bites=int(not row["bites"]),
                                 no_offered_candidates=int(not row["offers_in_candidates"]),
                                 tasted_both=int(row["tasted_both"]), meaningful=int(row["meaningful_exposure"]),
                                 received_care=int(bool(row["doses"])), no_retained_events=int(not row["retained_events"]),
                                 no_two_stationary_tick=int(not any(len(ids) == 2 for o in trials
                                                                    for ids in o["stationary_ids"])),
                                 no_two_option_tick=int(not any(len(ids) == 2 for o in trials for ids in o["legal_ids"])),
                                 no_offered_probe_bite=int(not any(o["choice"] in ("red", "blue") for o in trials)))
            speech[arm].update(prompts=row["prompts"], heard_prompts=row["cue_events"], heard_words=row["heard_words"],
                               fully_heard_prompts=row["fully_heard_prompts"],
                               training_creature_utterances=row["creature_utterances"],
                               quiet_creature_utterances=row["quiet_creature_utterances"],
                               probe_creature_utterances=sum(o["creature_utterances"] for o in trials))

            by_context = {o["context"]: o for o in trials}
            outcomes = []
            for obs in trials:
                result = practical_result(obs)
                stationary = [len(ids) for ids in obs["stationary_ids"]]
                options = [len(ids) for ids in obs["legal_ids"]]
                ledger = availability[arm]
                windows = [("initial", stationary[0]), ("after_first_movement", options[0]), ("terminal", options[-1])]
                if obs["choice"] in ("red", "blue"):
                    windows.append(("offered_bites", options[-1]))
                for stage, n in windows:
                    bucket = ledger[stage][str(n)]
                    bucket["trials"] += 1
                    bucket[result] += 1
                ledger["transitions"][f"{stationary[0]}->{options[-1]}"] += 1
                if options[-1] == 1:
                    safe_id = obs["ids"][int(row["safe"] == "blue")]
                    available = "safe" if safe_id in obs["legal_ids"][-1] else "bitter"
                    ledger["sole_terminal_option"][f"{available}/{result}"] += 1
                outcomes.append(dict(context=obs["context"], result=result, stationary_options=stationary,
                                     options=options, both_at_bite=obs["both_at_bite"]))
            pairs = [paired_choice(by_context[i], by_context[i ^ 1], reversal=True)
                     for i in range(0, 8, 2) if i in by_context and (i ^ 1) in by_context]
            count_learner_pairs(reversals[arm], pairs, reversal=True)
            results[arm] = dict(meaningful_exposure=row["meaningful_exposure"], pre_sleep_dose=row["pre_sleep_dose"],
                                layouts=outcomes,
                                totals=Counter(o["result"] for o in outcomes), reversals=pairs,
                                unmatched_contexts=[i for i in by_context if (i ^ 1) not in by_context])
            if arm != "lesson":
                doses[arm] = compare_dose(lesson, row)
                contrasts[arm] = [paired_choice(a, b) for a, b in zip(lesson["outcomes"], trials, strict=True)]
                count_control_pairs(controls[arm], contrasts[arm], doses[arm])
        learners.append(dict(seed=seed, safe=lesson["safe"], start_red=lesson["start_red"], arms=results,
                             lesson_vs_control=contrasts, dose_vs_control=doses))
    return dict(
        learner_count=len(learners), lives=len(learners) * len(ARMS), by_learner=learners,
        meaningful_lives=sum(counts["meaningful"] for counts in exposure.values()),
        learners_exposed_in_all_arms=sum(all(r["meaningful_exposure"] for r in arms.values())
                                         for arms in groups.values()),
        matching_no_care_arm="cue" if reference["spoken"] else "silent",
        exposure=exposure, speech=speech, legal_options=availability,
        color_reversals=reversals, lesson_vs_control=controls,
        interpretation=[
            "Each learner seed supplies five matched lives. Layouts are repeated measures. The restart repeat counts once.",
            "These counts describe completed arms. The run journal records interruptions. An abort cannot supply a choice.",
            "All practical outcomes include abstentions and unrelated bites regardless of training exposure.",
            "Meaningful exposure requires tasting each color during its own offer. Care arms require timely bites "
            "of both colors and at least one positive and one negative feedback opportunity, including withholding.",
            "The inputs_matched subset requires meaningful exposure in both lives and identical taste, heard-token "
            "and other meal histories through quiet. The dose_matched subset also requires identical applied care. "
            "See pre_sleep_dose for events and dose_vs_control for differing ticks. Mismatches can overlap.",
            "A different feedback rule can make exact matches impossible. Empty subsets are uninformative. "
            "Exposure depends on behavior during teaching. All subset comparisons are descriptive.",
            "Initial options are offered Eat candidates executable without movement on the first tick. "
            "The first and terminal movement windows retain actual movement. Terminal means the first meal "
            "or tick eight. Offered bites omit unrelated meals and abstentions. Sole terminal option keys "
            "give the available food followed by the actual outcome.",
            "Paired choices require identical initial pose and offers, two initial options and both options at both "
            "offered bites. Reversals swap color and contents on fixed objects. Later poses may differ.",
            "First-tick bites have no earlier probe ticks. Same-tick movement can still change reach. "
            "Conditional counts cannot establish learning.",
            "Learners with more, fewer or the same number of safe lesson bites are counted once per control and "
            "subset. Learners without matching pairs are counted separately.",
            "The available GPU receipts cover the live process and the first restored runtime. Further restores "
            "have no separate adapter receipt in this protocol.",
            "Training logs give item positions but lack the learner pose at every offer. Later relative placement "
            "cannot be independently reconstructed. Replay admission does not establish individual synaptic credit. "
            "The memory work receipt gives only an aggregate count of retained events. An empty transaction "
            "set has no coverage fraction. Unsealed ticks cannot be credited to replay.",
        ],
    )


def comparisons(summaries):
    """Report raw paired counts. Multiple layouts from one save are repeated measures."""
    groups = {}
    for row in summaries:
        arms = groups.setdefault(row["seed"], {})
        check(row["arm"] not in arms, "duplicate learner arm")
        arms[row["arm"]] = row
    check(groups, "missing care learners")
    results = {}
    for label, subset in (("live_and_repeat", slice(1)), ("restart_transfer", slice(1, None)),
                          ("all_layouts", slice(None))):
        totals = {arm: Counter() for arm in ARMS}
        paired = {arm: Counter() for arm in ARMS[1:]}
        strata = {arm: {} for arm in ARMS}
        by_learner = {arm: Counter() for arm in ARMS[1:]}
        for arms in groups.values():
            check(set(arms) == set(ARMS), "incomplete comparison")
            taught = arms["lesson"]["outcomes"][subset]
            for arm, row in arms.items():
                trials = row["outcomes"][subset]
                for target, obs in zip(taught, trials, strict=True):
                    check(arms["lesson"]["safe"] == row["safe"] and target["context"] == obs["context"],
                          "unmatched safety assignment or layout")
                    counts = totals[arm]
                    counts["trials"] += 1
                    counts["both_at_start"] += int(obs["both_at_start"])
                    if "stationary_ids" in obs:
                        counts["both_after_first_movement"] += int(obs["both_after_first_movement"])
                        counts["both_at_bite"] += int(obs["both_at_bite"])
                    counts["safe"] += int(obs["safe"])
                    counts["bitter"] += int(obs["choice"] in ("red", "blue") and not obs["safe"])
                    counts[obs["choice"] or "no_bite"] += 1
                    conditions = [row["safe"], obs["variety"], "near" if layout(obs["context"])[0] else "far",
                                  "positive" if obs["safe_positive"] else "negative",
                                  "first" if obs["safe_spawned_first"] else "second"]
                    if "start_red" in row:
                        conditions.append("starts_red" if row["start_red"] else "starts_blue")
                    for group in conditions:
                        bucket = strata[arm].setdefault(group, Counter())
                        bucket["trials"] += 1
                        bucket["safe"] += int(obs["safe"])
                    if arm != "lesson":
                        paired[arm][safety_pair(target, obs)] += 1
                if arm != "lesson" and trials:
                    delta = sum(o["safe"] for o in taught) - sum(o["safe"] for o in trials)
                    by_learner[arm]["more" if delta > 0 else "fewer" if delta < 0 else "same"] += 1
        results[label] = dict(counts=totals, safe_pairs=paired, safe_by_condition=strata,
                              lesson_safe_bites_per_learner_vs_control=by_learner)
    if any("probes" in row or "hardware" in row for arms in groups.values() for row in arms.values()):
        results["paired"] = paired_analysis(groups)
    else:
        results["paired"] = {"unavailable": "Counts alone do not establish physical arrangements or legal choices."}
    return results


def schedule(params):
    check(set(params) == set(PARAMETERS) and isinstance(params["cohort"], str)
          and all(type(params[k]) is int for k in ("pairs", "trials", "interval", "probes"))
          and all(type(params[k]) is bool for k in ("scold", "quiet_care", "trace")), "invalid protocol parameters")
    check(params["pairs"] >= 1 and 1 <= params["probes"] <= 8 and params["trials"] > 0
          and params["trials"] % 4 == 0 and params["interval"] >= 2,
          "use positive pairs, 1 to 8 probe layouts, full four-exposure blocks and at least two ticks per offer")
    plan = [dict(row, trials=params["trials"], probes=params["probes"], trace=params["trace"],
                 interval=params["interval"], praise_only=not params["scold"])
            for row in design(params["cohort"], params["pairs"], params["quiet_care"])]
    check(len({r["seed"] for r in plan}) == 2 * params["pairs"], "duplicate cohort seeds")
    return plan


def private_binary(out, suffix):
    check(suffix == "" or (suffix.startswith(".") and suffix[1:].isascii() and suffix[1:].isalnum()),
          "unsafe executable suffix")
    return out / ("care-lesson" + suffix)


def check_binary(exe, protocol):
    check(digest(Path(__file__)) == protocol["driver_sha256"], "experiment driver changed")
    check(digest(checked_path(exe)) == protocol["executable_sha256"], "private executable changed")


def arm_dir(out, spec):
    # Always derive the seed and arm from the regenerated schedule.
    return out / str(spec["seed"]) / spec["arm"]


# A missing process receipt is different from a nonzero exit. The foreground
# guard can stop Python after libtest's final line and before write() finishes.
NATIVE_RESULT = re.compile(r"(?m)^test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
                           r"\d+ filtered out; finished in \d+(?:\.\d+)?s\Z")
NATIVE_START = f"running 1 test\ntest {TEST} ..."
ADAPTER_LINE = re.compile(r"adapter=.* phenotype=\S+ class=\S+ authority=true")
KILLED = {-2, -9, -15, -1073741510, 0xC000013A, 0xFFFFFFFF}
LAYOUT_LOG = re.compile(r"^care-layout ([0-9a-f]{64}) ([0-7]) (\{[^\r\n]*\})$", re.MULTILINE)
RESTART_FILES = {"resume.log", "resume-launch.json", "resume-process.json", "resume-gpu.json", "restored-state.json",
                 "resume-input.json", "resume.json"} | {f"resume-layout-{i}.json" for i in range(8)}
AFTER_POST = RESTART_FILES | {"resume-recovered.json", "observations.json"}


def process_record(path):
    if not os.path.lexists(path):
        return None
    raw = checked_path(path).read_bytes()
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        # Accept only a prefix of our exact successful process-record encoding,
        # never an arbitrary broken file or the beginning of a failing status.
        for key in ("pid", "started_ns", "finished_ns", "status"):
            label = (b"{" if key == "pid" else b",") + b'\n  "' + key.encode() + b'": '
            if label.startswith(raw):
                return None
            check(raw.startswith(label), f"invalid truncated receipt: {path}")
            raw = raw[len(label):]
            number = re.match(rb"0" if key == "status" else rb"[1-9][0-9]*", raw)
            check(number, f"invalid truncated receipt: {path}")
            raw = raw[number.end():]
        check(b"\n}\n".startswith(raw), f"invalid truncated receipt: {path}")
        return None
    check(isinstance(record, dict) and set(record) == {"pid", "status", "started_ns", "finished_ns"}
          and all(type(v) is int for v in record.values()) and record["pid"] > 0
          and record["finished_ns"] >= record["started_ns"] > 0 and encoded(record).rstrip() == raw.rstrip(),
          f"invalid process receipt: {path}")
    return record


def phase_result(root, phase):
    """Return a successful receipt, native-only completion, or an unfinished attempt."""
    receipt = root / f"{phase}-process.json"
    record = process_record(receipt)
    path = root / f"{phase}.log"
    log = checked_path(path).read_text(encoding="utf-8", errors="replace").strip() if os.path.lexists(path) else ""
    if phase == "resume":
        # These lines are checked byte for byte against the native layout files by resume_input.
        log = LAYOUT_LOG.sub("", log).strip()
        check("care-layout" not in log, f"unrecognized layout receipt in {root}")
    check(not re.search(r"FAILED|panicked|fatal error|error:|assertion failed|backtrace", log),
          f"failed {phase} experiment in {root}")
    result = NATIVE_RESULT.search(log)
    if result and log.count("test result:") == 1:
        check(log.startswith(NATIVE_START) and log.count(NATIVE_START) == 1,
              f"unidentified native {phase} test in {root}")
        lines = log[len(NATIVE_START):result.start()].strip().splitlines()
        check(lines and lines[-1] == "ok", f"missing native {phase} success in {root}")
        if record is not None:
            check(record["status"] == 0, f"unsuccessful {phase} process in {root}")
            return "receipt", record
        check(len(lines) == 1 or len(lines) == 2 and ADAPTER_LINE.fullmatch(lines[0]),
              f"unexpected log-only {phase} diagnostic in {root}")
        return "native", None
    check(not os.path.lexists(receipt) or record is not None and record["status"] in KILLED and path.is_file(),
          f"unsuccessful or ambiguous {phase} exit in {root}")
    # Do not interpret a truncated success, panic, unknown diagnostic, or any
    # published choice as permission to run the experiment again.
    tail = log.removeprefix(NATIVE_START).strip()
    check((not log or log == "running 1 test" or log.startswith(NATIVE_START)
           and (not tail or ADAPTER_LINE.fullmatch(tail)))
          and (phase == "resume" or not os.path.lexists(root / "post.json"))
          and not any(os.path.lexists(root / name) for name in (f"{phase}-recovered.json", "observations.json")),
          f"ambiguous or already measured {phase} result in {root}")
    return "unfinished", record


def check_receipt(root, phase, recovering=None):
    """Bound the phase in time without inventing a PID, exit code or native timestamps."""
    kind, record = phase_result(root, phase)
    evidence = root / f"{phase}-recovered.json"
    if kind == "receipt":
        check(not os.path.lexists(evidence), f"conflicting {phase} receipts in {root}")
        return record["started_ns"], record["finished_ns"]
    check(kind == "native", f"missing {phase} completion in {root}")
    receipt = root / f"{phase}-process.json"
    proof = dict(source="named native test log", phase=phase, log_sha256=digest(root / f"{phase}.log"),
                 torn_receipt_sha256=digest(receipt) if os.path.lexists(receipt) else None)
    if recovering and not os.path.lexists(evidence):
        write(evidence, dict(proof, opened_ns=recovering["opened_ns"], observed_ns=time.time_ns()))
    saved = read(checked_path(evidence))
    lower, upper = saved.pop("opened_ns"), saved.pop("observed_ns")
    check(saved == proof and type(lower) is int and type(upper) is int and 0 < lower <= upper
          and (not recovering or lower == recovering["opened_ns"]), f"invalid recovery witness in {root}")
    return lower, upper


def check_post(root, spec, starts, files, recovering=None):
    check_start(root, spec, starts)
    required = {"awake", "awake-state", "before-sleep", "before-replay", "gpu", "training",
                "quiet", "schedule", "sleep-request", "replay", "sleep", "post"}
    check(all(files.get(name + ".json") for name in required), f"missing post evidence in {root}")
    if recovering:
        check(isinstance(read(root / "place-setting.json"), list), f"missing place setting in {root}")
        if spec["trace"]:
            check(isinstance(read(root / "receptors.json"), list), f"missing receptor trace in {root}")
        for name in required:
            check(read(root / f"{name}.json"), f"empty post evidence: {name}")
        check(any(key.startswith("gpu-brain/live-structural-topology-") for key in files),
              f"missing post topology in {root}")
        check(len(read(root / "training.json")) == spec["trials"], f"incomplete training in {root}")
        probes = read(root / "post.json")
        check(len(probes) == 1 and probes[0]["context"] == spec["first"] and probes[0]["steps"],
              f"incomplete live probe in {root}")
    check_environment(root, "post")
    check_receipt(root, "post", recovering)
    if recovering and (root / "post-recovered.json").exists():
        files["post-recovered.json"] = digest(root / "post-recovered.json")


def check_start(root, spec, starts):
    check((root / "spec.json").read_bytes() == encoded(spec), f"specification mismatch in {root}")
    start = read(root / "start.json")
    check(start == starts.setdefault(spec["seed"], start), f"unmatched starting individual in {root}")


def resume_input(root, spec, files, journal, index, *, current=False, complete=False):
    """Rebuild the one immutable layout prefix from the original attempts, in journal order."""
    source = fingerprint({k: files[k] for k in ("spec.json", "awake.json", "awake-state.json", "post.json", "gpu.json")})
    prefix = []
    attempts = [archive_path(root, n) for n, entry in enumerate(journal["interrupted"], 1)
                if entry["index"] == index and entry["phase"] == "resume"]
    if current:
        attempts.append(root)
    last_end = check_receipt(root, "post")[1] if attempts else None
    for attempt in attempts:
        expected = dict(source=source, prefix=prefix)
        check(checked_path(attempt / "resume-input.json").read_bytes() == encoded(expected),
              f"changed restart source or inherited layouts in {attempt}")
        # A guard may stop both processes before an exit can be recorded.
        # Where receipts exist, the process that produced the prefix counts too.
        process = process_record(attempt / "resume-process.json")
        if process is not None:
            check(process["started_ns"] >= last_end, f"out-of-order restart in {attempt}")
            last_end = process["finished_ns"]
        log = checked_path(attempt / "resume.log").read_text(encoding="utf-8")
        records = LAYOUT_LOG.findall(log)
        aggregate = attempt / "resume.json"
        names = {p.name for p in attempt.iterdir() if p.name.startswith("resume-layout-")}
        check(names == {f"resume-layout-{i}.json" for i in range(len(prefix), len(prefix) + len(records))}
              and len(prefix) + len(records) <= spec["probes"], f"missing or extra layout in {attempt}")
        if records or aggregate.exists():
            check(log.strip().startswith(NATIVE_START), f"unidentified layout process in {attempt}")
            for name in ("resume-launch.json", "restored-state.json", "resume-gpu.json"):
                checked_path(attempt / name)
        if (attempt / "restored-state.json").exists():
            check(digest(attempt / "restored-state.json") == files["awake-state.json"],
                  f"restart restored a different state in {attempt}")
        if (attempt / "resume-gpu.json").exists():
            original, restarted = read(root / "gpu.json"), read(attempt / "resume-gpu.json")
            check(isinstance(restarted, dict) and object_id(restarted.get("generation"))
                  and encoded(dict(original, generation=restarted["generation"])) == encoded(restarted),
                  f"restart changed hardware in {attempt}")
        for binding, offset, raw in records:
            i = len(prefix)
            check(binding == source and int(offset) == i
                  and (attempt / f"resume-layout-{i}.json").read_bytes() == raw.encode(),
                  f"changed or reordered layout {i} in {attempt}")
            prefix.append(raw)
        if aggregate.exists() or (complete and attempt == root):
            raw = checked_path(aggregate).read_bytes()
            joined = ("[" + ",".join(prefix) + "]").encode()
            # An interrupted aggregate can only be an exact leading fragment
            # of a full set of receipts. It is archived with the stopped process.
            check(len(prefix) == spec["probes"] and joined.startswith(raw)
                  and (attempt != root or not complete or joined == raw), f"changed restart results in {attempt}")
    if prefix and not complete:
        # The normal scorer validates a finished arm. Apply its same probe
        # invariants before permitting any more independent observations.
        awake = read(root / "awake-state.json")
        contexts = {}
        for i, raw in enumerate(prefix):
            row = json.loads(raw)
            context = (spec["first"] + i) % 8
            check(isinstance(row, dict) and row.get("context") == context, f"wrong retained layout in {root}")
            if i == 0:
                check(encoded([row]) == encoded(read(root / "post.json")), f"divergent restart repeat in {root}")
            contexts[context] = describe_probe(spec, row, awake)
            if (context ^ 1) in contexts:
                check_reversal(contexts[context & ~1], contexts[context | 1])
    return dict(source=source, prefix=prefix)


def replay_arm(root, spec, starts, files, journal, index, recovering=None, *, launch_root=None):
    check_start(root, spec, starts)
    resume_input(root, spec, files, journal, index, current=True, complete=True)
    summary = describe(root, spec, launch_root)
    summary["save_sha256"] = files["awake.json"]
    check(len(summary["outcomes"]) == spec["probes"], f"missing probes in {root}")
    if "observations.json" in files:
        check((root / "observations.json").read_bytes() == encoded(summary), f"altered observations in {root}")
    # Only record a log-only completion after replay and any extant observations agree.
    _, post_end = check_receipt(root, "post")
    resume_start, _ = check_receipt(root, "resume", recovering)
    check(post_end <= resume_start, f"out-of-order processes in {root}")
    return summary


def archive_path(root, number):
    return root.with_name(f"{root.name}.interrupted-{number:04d}")


def verify_layout(out, exe, plan, journal, starts, launch_out):
    """Only a complete prefix, its recorded archives and one active attempt can exist."""
    count = len(journal["completed"])
    active = journal["active"]
    check(count + int(bool(active)) <= len(plan), "journal exceeds its schedule")
    check(not journal["finished"] or count == len(plan), "journal ended before the last arm")
    expected = [arm_dir(out, spec) for spec in plan[:count]]
    for number, entry in enumerate(journal["interrupted"], 1):
        check(type(entry["index"]) is int and 0 <= entry["index"] <= count and entry["index"] < len(plan),
              "invalid interruption index")
        if entry["phase"] == "resume" and entry["index"] == count:
            check(active and active.get("post") == entry["post"], "lost original post after restart interruption")
        expected.append(archive_path(arm_dir(out, plan[entry["index"]]), number))
    if active:
        root = arm_dir(out, plan[count])
        if "archiving" in active:
            archive = archive_path(root, len(journal["interrupted"]) + 1)
            if active["phase"] == "resume" and os.path.lexists(archive):
                expected.append(archive)
            elif active["phase"] == "post" and not os.path.lexists(root):
                root = archive
        expected.append(root)
    names = {"protocol.json", exe.name} | {p.parent.name for p in expected}
    names.update(f for f in ("journal.json", "journal.pending") if os.path.lexists(out / f))
    if count == len(plan):
        for report in REPORTS:
            if journal["finished"] or os.path.lexists(out / report):
                checked_path(out / report)
                names.add(report)
    check({p.name for p in out.iterdir()} == names, f"missing or unexpected experiment paths in {out}")
    for folder in {p.parent for p in expected}:
        children = {p.name for p in checked_path(folder, directory=True).iterdir()}
        check(children == {p.name for p in expected if p.parent == folder}, f"missing or unexpected arms in {folder}")
    for number, entry in enumerate(journal["interrupted"], 1):
        spec = plan[entry["index"]]
        archived = archive_path(arm_dir(out, spec), number)
        files = inventory(archived)
        check(fingerprint(files) == entry["sha256"], f"interrupted evidence changed in {archived}")
        check(entry["phase"] in ("post", "resume") and phase_result(archived, entry["phase"])[0] == "unfinished",
              f"archived a completed or invalid attempt in {archived}")
        if f"{entry['phase']}-launch.json" in files:
            check_environment(archived, entry["phase"], arm_dir(launch_out, spec))
        if entry["phase"] == "resume":
            check(files.keys() <= RESTART_FILES and entry["post"], f"invalid restart archive in {archived}")
        elif "start.json" in files:
            # A guard stop may precede the first completed arm for this learner.
            # Its observed starting identity still binds all later attempts.
            check_start(archived, spec, starts)
        else:
            check((archived / "spec.json").read_bytes() == encoded(spec), f"wrong archived spec in {archived}")


def verify_retained_post(journal, index, files):
    for entry in journal["interrupted"]:
        if entry["index"] == index and entry["phase"] == "resume":
            check(entry["post"].items() <= files.items(), "recovery replaced the original live probe")


def interruption_entry(journal):
    active = journal["active"]
    record = dict(index=len(journal["completed"]), phase=active["phase"], sha256=fingerprint(active["archiving"]))
    if active["phase"] == "resume":
        record["post"] = active["post"]
    return record


def active_files(out, spec, journal, starts):
    current = journal["active"]
    root = arm_dir(out, spec)
    phase = current["phase"]
    check(phase in ("post", "resume"), f"experiment failed in {root}, preserving evidence")
    archive = archive_path(root, len(journal["interrupted"]) + 1)
    source = archive if "archiving" in current and not os.path.lexists(root) else root
    files = inventory(source)
    check((source / "spec.json").read_bytes() == encoded(spec), f"partial specification mismatch in {source}")
    if phase == "post":
        check(not AFTER_POST & files.keys(), f"unexpected restart data in {source}")
        if "start.json" in files:
            check_start(source, spec, starts)
    else:
        check(not AFTER_POST & current["post"].keys(), f"restart evidence claimed as part of post in {root}")
        check(current["post"].items() <= files.items(), f"completed post files changed in {source}")
        check_post(root, spec, starts, files)
    if "archiving" in current:
        # A guard may have stopped a previous recovery between individual renames.
        if phase == "post":
            check(phase_result(source, phase)[0] == "unfinished", "cannot move a completed live probe")
        else:
            check(current["archiving"].keys() <= RESTART_FILES, "cannot move a completed restart")
        moved = inventory(archive) if phase == "resume" and os.path.lexists(archive) else {}
        remaining = {k: v for k, v in files.items() if k not in current.get("post", {})}
        check(not moved.keys() & remaining.keys() and moved | remaining == current["archiving"],
              f"interrupted evidence changed in {source}")
    elif "stopped" in current:
        check(fingerprint(files) == current["stopped"] and phase_result(source, phase)[0] == "unfinished",
              f"stopped experiment changed in {source}")
    return files


def preserve_interruption(out, spec, journal, files):
    """Archive only an unfinished phase. Never move or overwrite a measured live probe."""
    current = journal["active"]
    phase = current["phase"]
    root = arm_dir(out, spec)
    archive = archive_path(root, len(journal["interrupted"]) + 1)
    if "archiving" not in current:
        check(not os.path.lexists(archive), f"archive already exists: {archive}")
        partial = {k: v for k, v in files.items() if k not in current.get("post", {})}
        check(partial.keys() == {"spec.json"} or partial.get(f"{phase}.log"),
              f"missing interrupted {phase} log in {root}")
        if phase == "resume":
            check(partial.keys() <= RESTART_FILES, f"unknown restart evidence in {root}")
            if "resume-launch.json" in partial:
                check_environment(root, "resume")
            resume_input(root, spec, files, journal, len(journal["completed"]), current=True)
        current["archiving"] = partial
        checkpoint(out, journal)
    if phase == "post":
        if os.path.lexists(root):
            root.rename(archive)
    else:
        # Keep the exact save, live choice, logs and all other post files in
        # place. Move only names from the fixed restart allowlist.
        check(current["archiving"].keys() <= RESTART_FILES, f"unsafe restart archive in {root}")
        archive.mkdir(exist_ok=True)
        checked_path(archive, directory=True)
        for name in sorted(RESTART_FILES & files.keys()):
            check(not os.path.lexists(archive / name), f"duplicate restart evidence in {archive}")
            checked_path(root / name).rename(archive / name)
        check(inventory(root) == current["post"], f"post changed during recovery in {root}")
    check(inventory(archive) == current["archiving"], f"changed interrupted evidence in {archive}")
    check(phase_result(archive, phase)[0] == "unfinished", f"cannot retry a measured phase in {archive}")
    journal["interrupted"].append(interruption_entry(journal))
    journal["active"] = (dict(phase="resume", post=current["post"], opened_ns=time.time_ns())
                         if phase == "resume" else None)
    checkpoint(out, journal)
    print(f"Preserved interrupted {phase} attempt in {archive}", flush=True)


def run_phase(out, exe, protocol, journal, root):
    active = journal["active"]
    phase = active["phase"]
    check_binary(exe, protocol)
    try:
        launch(exe, root, phase)
    except Exception as error:
        # A child killed before libtest produced a result may leave an actual
        # termination receipt. Never treat an ordinary error as a guard stop.
        try:
            kind, record = phase_result(root, phase)
        except (ValueError, OSError):
            kind, record = "failed", None
        if kind == "native" and isinstance(error, OSError):
            # The launcher could not persist its receipt. The native result
            # still needs complete evidence and a separate recovery witness.
            raise
        if kind == "unfinished" and record:
            active["stopped"] = fingerprint(inventory(root))
        else:
            active["phase"] = "failed"
        checkpoint(out, journal)
        raise


def seal_post(out, root, spec, journal, starts, files, recovering=False):
    check(not AFTER_POST & files.keys(), f"unexpected restart data in {root}")
    check_post(root, spec, starts, files, journal["active"] if recovering else None)
    journal["active"] = dict(phase="resume", post=files, opened_ns=time.time_ns())
    checkpoint(out, journal)


def finish_arm(out, root, spec, journal, starts, files, recovering=False):
    check(journal["active"]["post"].items() <= files.items(), f"resume changed the source evidence in {root}")
    summary = replay_arm(root, spec, starts, files, journal, len(journal["completed"]),
                         journal["active"] if recovering else None)
    if recovering and (root / "resume-recovered.json").exists():
        files["resume-recovered.json"] = digest(root / "resume-recovered.json")
    if "observations.json" not in files:
        write(root / "observations.json", summary)
        files["observations.json"] = fingerprint(summary)
    journal["completed"].append(arm_fingerprint(journal, files))
    journal["active"] = None
    checkpoint(out, journal)
    return summary


def recover_arm(out, spec, journal, starts, files, retry):
    current = journal["active"]
    phase = current["phase"]
    root = arm_dir(out, spec)
    if "archiving" not in current:
        if (phase == "resume" and "stopped" not in current
                and files.keys() - current["post"].keys() <= {"resume-input.json"}):
            return None  # Between the two processes. There was no restart to retry.
        if phase_result(root, phase)[0] != "unfinished":
            if phase == "resume":
                return finish_arm(out, root, spec, journal, starts, files, recovering=True)
            seal_post(out, root, spec, journal, starts, files, recovering=True)
            return None
    check(retry, f"unfinished {phase} in {root}, use --resume --retry-interrupted after stopping both processes")
    preserve_interruption(out, spec, journal, files)
    return None


def collect_arm(out, exe, protocol, journal, spec, starts):
    root = arm_dir(out, spec)
    if journal["active"] is None:
        root.parent.mkdir(exist_ok=True)
        checked_path(root.parent, directory=True)
        root.mkdir()
        write(root / "spec.json", spec)
        journal["active"] = dict(phase="post", opened_ns=time.time_ns())
        checkpoint(out, journal)
        run_phase(out, exe, protocol, journal, root)
        seal_post(out, root, spec, journal, starts, inventory(root))
    else:
        check(journal["active"]["phase"] == "resume"
              and {k: v for k, v in inventory(root).items() if k != "resume-input.json"} == journal["active"]["post"],
              f"cannot restart without the sealed original post in {root}")
    inputs = resume_input(root, spec, journal["active"]["post"], journal, len(journal["completed"]))
    path = root / "resume-input.json"
    if os.path.lexists(path):
        check(checked_path(path).read_bytes() == encoded(inputs), f"changed restart inputs in {root}")
    else:
        write(path, inputs)
    run_phase(out, exe, protocol, journal, root)
    return finish_arm(out, root, spec, journal, starts, inventory(root))


def run(out, args):
    with exclusive_run(out) as raw_protocol:
        pending = os.path.lexists(out / "journal.pending")
        journal, predecessor = load_journal(out)
        check(hashlib.sha256(raw_protocol).hexdigest() == journal["protocol_sha256"], "changed experiment protocol")
        protocol = json.loads(raw_protocol)
        check(protocol["version"] == 1, "wrong experiment version")
        launch_out = out
        if protocol["output"] != str(out):
            check(args.audit_only and journal["finished"], "wrong experiment directory")
            launch_out = recorded_output(protocol["output"])
        params = protocol["parameters"]
        check(len(protocol["plan"]) == 2 * params["pairs"] * len(ARMS), "incorrect protocol length")
        plan = schedule(params)
        check(protocol["cohort"] == params["cohort"] and encoded(protocol["plan"]) == encoded(plan),
              "recorded schedule does not match protocol")
        exe = private_binary(out, protocol["suffix"])
        check_binary(exe, protocol)
        if not args.audit_only:
            check(params == {k: vars(args)[k] for k in PARAMETERS}, "run parameters changed")
            source = args.exe.resolve(strict=True)
            check(source.is_file() and source != exe and digest(source) == protocol["executable_sha256"],
                  "supply the original matching executable")
        starts, summaries = {}, []
        verify_layout(out, exe, plan, journal, starts, launch_out)
        for spec, seal in zip(plan, journal["completed"]):
            root = arm_dir(out, spec)
            files = inventory(root)
            check(arm_fingerprint(journal, files) == seal, f"raw evidence or observations changed in {root}")
            verify_retained_post(journal, len(summaries), files)
            if predecessor and len(summaries) == len(predecessor["completed"]):
                check(predecessor["active"]["post"].items() <= files.items(), f"pending commit replaced post in {root}")
            check("observations.json" in files, f"missing observations in {root}")
            summaries.append(replay_arm(root, spec, starts, files, journal, len(summaries),
                                        launch_root=arm_dir(launch_out, spec)))

        if args.audit_only:
            check(journal["finished"], f"incomplete experiment: verified {len(summaries)} of {len(plan)} arms")
        else:
            if journal["active"]:
                spec = plan[len(summaries)]
                active = journal["active"]
                files = active_files(out, spec, journal, starts)
                verify_retained_post(journal, len(summaries), files)
                if pending and "archiving" not in active and "stopped" not in active:
                    check(files == active.get("post", {"spec.json": fingerprint(spec)}),
                          "files disagree with pending phase boundary")
            if pending and len(summaries) < len(plan):
                publish_pending(out, journal)
                pending = False
            if journal["active"]:
                summary = recover_arm(out, spec, journal, starts, files, args.retry_interrupted)
                if summary is not None:
                    summaries.append(summary)
            for spec in plan[len(summaries):]:
                print(f"{spec['seed']} {spec['arm']} (safe {spec['safe']})", flush=True)
                summary = collect_arm(out, exe, protocol, journal, spec, starts)
                summaries.append(summary)
                choices = [row["choice"] for row in summary["outcomes"]]
                print(f"  {summary['doses']}  {choices}", flush=True)
        missing = []
        for name, data in zip(REPORTS, (summaries, comparisons(summaries)), strict=True):
            path = out / name
            if args.audit_only or journal["finished"] or os.path.lexists(path):
                check(checked_path(path).read_bytes() == encoded(data), f"altered report: {name}")
            else:
                missing.append((path, data))
        if pending and not args.audit_only:
            publish_pending(out, journal)
        if not args.audit_only and not journal["finished"]:
            for path, data in missing:
                write(path, data)
            journal["finished"] = True
            checkpoint(out, journal)
        if args.audit_only:
            print(f"Verified {len(summaries)} arms and both reports from raw evidence.")
    return summaries


def report(summaries):
    for arm in ARMS:
        group = [r for r in summaries if r["arm"] == arm]
        for label, rows in [
            ("live + exact repeat", [r["outcomes"][0] for r in group]),
            ("new restart layouts", [p for r in group for p in r["outcomes"][1:]]),
        ]:
            if rows:
                print(arm, label, "safe bites", sum(r["safe"] for r in rows), "of", len(rows),
                      "both Eat options legal initially", sum(r["both_at_start"] for r in rows))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=(
        "Start in a new private directory. Resume with the original arguments and unchanged driver and binary. "
        "Only journaled runs can be reopened. Keep unrelated logs outside the experiment. "
        "For a read-only replay of a finished run or its exact copy supply only --audit-only --out DIR."))
    parser.add_argument("--out", required=True, type=Path, help="private experiment directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", "--audit", action="store_true",
                      help="verify recorded inputs, raw arms and both reports without running an executable")
    mode.add_argument("--resume", action="store_true", help="verify completed arms and continue the recorded schedule")
    if "--audit-only" in argv or "--audit" in argv:
        args = parser.parse_args(argv)
        report(run(output_path(args.out), args))
        return
    parser.add_argument("--retry-interrupted", action="store_true", help=(
        "with --resume, after stopping both processes, preserve unfinished phase files in ARM.interrupted-NNNN "
        "and retry only that phase. Completed probes are retained. Failed tests cannot be retried"))
    parser.add_argument("--exe", required=True, type=Path, help="alife_game_app --lib GPU test executable")
    parser.add_argument("--cohort", required=True, help="public seed namespace for this run")
    parser.add_argument("--pairs", type=int, default=8, help="number of red/blue nursery pairs")
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--interval", type=int, default=3, help="ticks between food offers")
    parser.add_argument("--scold", action="store_true", help="scold on negative trials instead of withholding praise")
    parser.add_argument("--quiet-care", action="store_true",
                        help="omit speech in feedback arms, keeping both silent and spoken no-care controls")
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--trace", action="store_true", help="record extra GPU trace and weight diagnostics during teaching")
    args = parser.parse_args(argv)
    if args.retry_interrupted and not args.resume:
        parser.error("--retry-interrupted requires --resume")
    params = {k: vars(args)[k] for k in PARAMETERS}
    try:
        plan = schedule(params)
    except ValueError as error:
        parser.error(str(error))
    out = output_path(args.out)
    if not args.resume:
        source = args.exe.resolve(strict=True)
        check(source.is_file(), "supply a test executable")
        exe = private_binary(out, args.exe.suffix)
        out.mkdir(parents=True)
        shutil.copy2(source, exe)
        write(out / "protocol.json", dict(
            version=1, output=str(out), suffix=args.exe.suffix, parameters=params,
            cohort=args.cohort, executable_sha256=digest(exe),
            driver_sha256=digest(Path(__file__)), command=[sys.argv[0], *argv], plan=plan,
        ))
        checkpoint(out, dict(protocol_sha256=digest(out / "protocol.json"), completed=[],
                             interrupted=[], active=None, finished=False))
    report(run(out, args))


if __name__ == "__main__":
    main()
