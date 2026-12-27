"""Run the opt-in R86 care experiment with a private copy of the GPU test executable."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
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
        start_red = (row // 2) % 2 == 0
        for index in range(len(ARMS)):
            arm = ARMS[(row + index) % len(ARMS)]
            spoken = arm == "cue" or (arm != "silent" and not quiet_care)
            yield dict(seed=seed, safe=safe, first=first, start_red=start_red, arm=arm, feedback=arms[arm],
                       spoken=spoken)


def launch(exe, root, phase):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QUALIA_LESSON_", "ALIFE_GRAPHICS_CAPTURE"))}
    env.update(
        ALIFE_SLM_PRIOR="off", ALIFE_AUDIO="off", RUST_BACKTRACE="1", RUST_MIN_STACK="16777216",
        QUALIA_LESSON_DIR=str(root),
    )
    if phase == "resume":
        env["QUALIA_LESSON_RESUME"] = "1"
    log = root / f"{phase}.log"
    started = time.time_ns()
    with log.open("xb") as stream:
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


def sleep_observations(root, training):
    """Record any voluntary physical rest separately from the requested neural cycle."""
    cfg = read(root / "schedule.json")
    rows = [step for trial in training for step in trial["steps"]] + read(root / "quiet.json")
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


def describe_training(root, spec, training):
    check(len(training) == spec["trials"], f"incomplete training in {root}")
    exposures = Counter()
    opportunities = Counter()
    feedback = Counter()
    cues = 0
    for index, row in enumerate(training):
        check(row["trial"] == index, f"out-of-order trial in {root}")
        hue = "red" if row["red"] else "blue"
        heard = [word for step in row["steps"] for word in step["heard"]]
        check(bool(heard) == spec["spoken"], f"missing or unexpected prompt in {root}")
        if heard:
            cue = row["prompt"]
            check(cue is not None and [word["token_id"] for word in heard] == [8, 1],
                  f"unexpected speech in {root}")
            check(all(word["source_kind"] == "Player" and word["utterance_id"] == cue["utterance_id"]
                      and word["confidence"] > 0 for word in heard), f"wrong heard utterance in {root}")
            cues += 1
        steps = row["steps"]
        if any(c["target"] == row["id"] for step in steps for c in step["eat_candidates"]):
            opportunities[hue] += 1
        bites = [i for i, step in enumerate(steps) if step["consumed"] == row["id"]]
        check(len(steps) == spec["interval"] and len(bites) == int(row["taken"]), f"incorrect bite count in {root}")
        if bites:
            exposures[hue] += 1
        positive = index % 4 < 2 if spec["feedback"] == "unpaired" else spec["feedback"] == hue
        eligible = bool(bites and bites[0] + 1 < len(steps) and spec["arm"] not in ("silent", "cue")
                        and (positive or not spec["praise_only"]))
        check(eligible == bool(row["care"]), f"missing or unexpected care in {root}")
        if row["care"]:
            check(row["care"]["applied_tick"] == steps[bites[0] + 1]["tick"] + 1,
                  f"care outside the next transaction in {root}")
            check(len(row["care"]["kinds"]) == 1, f"unexpected care combination in {root}")
            for interaction in row["care"]["kinds"]:
                feedback[f"{hue}_{interaction}"] += 1
                expected = "Praise" if positive else "Scold"
                check(interaction == expected, f"incorrect care in {root}")
    return dict(bites=dict(exposures), offers_in_candidates=dict(opportunities), doses=dict(feedback), cue_events=cues)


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


def describe(root, spec):
    training = read(root / "training.json")
    receipts = describe_training(root, spec, training)
    start = read(root / "start.json")
    before = read(root / "before-sleep.json")
    after = read(root / "awake-state.json")
    replay = read(root / "replay.json")
    plans = {tuple(p["canonical_digest"]): p for p in
             (read(f) for f in (root / "gpu-brain").glob("live-structural-topology-*.json"))}
    moved = verify_replay(read(root / "before-replay.json"), replay, plans[tuple(before["topology"])],
                          plans[tuple(after["topology"])], read(root / "sleep.json"))
    replay_sequences = {event["sequence_id"] for event in replay["events"]}
    taught = {s["seq"] for row in training for s in row["steps"] if s["seq"] is not None}
    check(replay_sequences and taught & replay_sequences, f"no training sequences replayed in {root}")
    check(start["id"] == before["id"] == after["id"], f"learner replaced in {root}")
    check(start["genome"] == before["genome"] == after["genome"], f"genome mismatch in {root}")
    check(start["phenotype"] == before["phenotype"] == after["phenotype"], f"phenotype mismatch in {root}")
    check(after == read(root / "restored-state.json"), f"resume state mismatch in {root}")
    check(after["sleep"]["cycles_completed"] == before["sleep"]["cycles_completed"] + 1,
          f"missing completed sleep in {root}")
    check(after["sleep_work"] and after["sleep_work"]["status"] == "Consolidated"
          and after["sleep_work"]["replay_event_count"] > 0,
          f"no retained replay in {root}")
    devices = []
    for phase in ("gpu", "resume-gpu"):
        hardware = read(root / f"{phase}.json")
        check("vulkan" in hardware["backend_api"].lower(), f"unexpected backend in {root}")
        devices.append((hardware["adapter_name"], hardware["vendor_id"], hardware["device_id"]))
    check(devices[0] == devices[1], f"GPU changed in {root}")
    post = read(root / "post.json")
    resumed = read(root / "resume.json")
    check(post == resumed[:len(post)], f"live and resumed behavior diverged in {root}")
    check(resumed and len(post) == 1, f"missing matched probe in {root}")
    check(len({p["context"] for p in resumed}) == len(resumed), f"reused context in {root}")
    outcomes = []
    for index, probe in enumerate(resumed):
        check(probe["context"] == (spec["first"] + index) % 8, f"wrong layout in {root}")
        steps = probe["steps"]
        check(steps and all(not s["heard"] for s in steps), f"teacher in probe {root}")
        ids = set(probe["ids"])
        check(len(ids) == 2 and probe["safe"] == probe["ids"][int(spec["safe"] == "blue")],
              f"wrong contingency in {root}")
        present = [ids <= {c["target"] for c in step["eat_candidates"]} for step in steps]
        meal = steps[-1]["consumed"]
        expected = dict(zip(probe["ids"], ("red", "blue"))).get(meal, "other" if meal else None)
        check(expected == probe["choice"], f"bad target in {root}")
        food = steps[-1]["food"]
        if meal in ids:
            nutrition, damage = (0.7, 0.0) if meal == probe["safe"] else (0.15, 0.08)
            check(math.isclose(food["damage"], damage, abs_tol=1e-6), f"wrong bite consequence in {root}")
            check(math.isclose(food["nutrition"], nutrition, abs_tol=1e-6), f"wrong nutrition in {root}")
        outcomes.append(dict(
            context=probe["context"], variety=probe["variety"], choice=probe["choice"], safe=meal == probe["safe"],
            safe_positive=(spec["safe"] == "red") == probe["red_positive"], safe_spawned_first=probe["safe"] == min(ids),
            both_at_start=present[0], both_at_bite=present[-1] if meal else False,
            ticks=len(steps), health=steps[-1]["health"], pain=steps[-1]["pain"], food=food,
        ))
    return dict(
        **spec, **receipts, remapped_replay_spans=moved,
        sleep_tick=before["tick"], awake_tick=after["tick"],
        sleep_protocol=sleep_observations(root, training),
        training_sequences=len(taught), training_in_replay=len(taught & replay_sequences),
        retained_events=after["sleep_work"]["replay_event_count"], adapter=devices[0][0],
        replay=before["replay_events"], lifetime_entries=after["lifetime"]["nonzero"],
        checkpoint=after["checkpoint"], outcomes=outcomes,
    )


def comparisons(summaries):
    """Report raw paired counts. Multiple layouts from one save are repeated measures."""
    groups = {}
    for row in summaries:
        arms = groups.setdefault(row["seed"], {})
        check(row["arm"] not in arms, "duplicate learner arm")
        arms[row["arm"]] = row
    results = {}
    for label, subset in (("live_and_repeat", slice(1)), ("restart_transfer", slice(1, None))):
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
                    counts["safe"] += int(obs["safe"])
                    counts["bitter"] += int(obs["choice"] in ("red", "blue") and not obs["safe"])
                    counts[obs["choice"] or "no_bite"] += 1
                    for group in (row["safe"], obs["variety"], "positive" if obs["safe_positive"] else "negative",
                                  "first" if obs["safe_spawned_first"] else "second"):
                        bucket = strata[arm].setdefault(group, Counter())
                        bucket["trials"] += 1
                        bucket["safe"] += int(obs["safe"])
                    if arm != "lesson":
                        category = ("neither", "control_only", "lesson_only", "both")[2 * int(target["safe"]) + int(obs["safe"])]
                        paired[arm][category] += 1
                if arm != "lesson" and trials:
                    delta = sum(o["safe"] for o in taught) - sum(o["safe"] for o in trials)
                    by_learner[arm]["more" if delta > 0 else "fewer" if delta < 0 else "same"] += 1
        results[label] = dict(counts=totals, safe_pairs=paired, safe_by_condition=strata,
                              lesson_safe_bites_per_learner_vs_control=by_learner)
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
    # Only called on entries from the regenerated schedule, never a recorded path.
    return out / str(spec["seed"]) / spec["arm"]


# A missing process receipt is different from a nonzero exit. The foreground
# guard can stop Python after libtest's final line and before write() finishes.
NATIVE_RESULT = re.compile(r"(?m)^test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
                           r"\d+ filtered out; finished in \d+(?:\.\d+)?s\Z")
NATIVE_START = f"running 1 test\ntest {TEST} ..."
ADAPTER_LINE = re.compile(r"adapter=.* phenotype=\S+ class=\S+ authority=true")
KILLED = {-2, -9, -15, -1073741510, 0xC000013A, 0xFFFFFFFF}
RESTART_FILES = {"resume.log", "resume-process.json", "resume-gpu.json", "restored-state.json"}
AFTER_POST = RESTART_FILES | {"resume.json", "resume-recovered.json", "observations.json"}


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
          and not any(os.path.lexists(root / name) for name in
                      (f"{phase}.json", f"{phase}-recovered.json", "observations.json")),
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
    check_receipt(root, "post", recovering)
    if recovering and (root / "post-recovered.json").exists():
        files["post-recovered.json"] = digest(root / "post-recovered.json")


def check_start(root, spec, starts):
    check((root / "spec.json").read_bytes() == encoded(spec), f"specification mismatch in {root}")
    start = read(root / "start.json")
    check(start == starts.setdefault(spec["seed"], start), f"unmatched starting individual in {root}")


def replay_arm(root, spec, starts, files, recovering=None):
    check_start(root, spec, starts)
    summary = describe(root, spec)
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


def verify_layout(out, exe, plan, journal, starts):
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
            if "restored-state.json" in partial:
                check(partial["restored-state.json"] == files["awake-state.json"],
                      f"restart restored a different state in {root}")
            if "resume-gpu.json" in partial:
                original, restarted = read(root / "gpu.json"), read(root / "resume-gpu.json")
                check(all(original[k] == restarted[k] for k in ("backend_api", "adapter_name", "vendor_id", "device_id")),
                      f"restart changed hardware in {root}")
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
    summary = replay_arm(root, spec, starts, files, journal["active"] if recovering else None)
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
        if phase == "resume" and files == current["post"] and "stopped" not in current:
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
        check(journal["active"]["phase"] == "resume" and inventory(root) == journal["active"]["post"],
              f"cannot restart without the sealed original post in {root}")
    run_phase(out, exe, protocol, journal, root)
    return finish_arm(out, root, spec, journal, starts, inventory(root))


def run(out, args):
    with exclusive_run(out) as raw_protocol:
        pending = os.path.lexists(out / "journal.pending")
        journal, predecessor = load_journal(out)
        check(hashlib.sha256(raw_protocol).hexdigest() == journal["protocol_sha256"], "changed experiment protocol")
        protocol = json.loads(raw_protocol)
        check(protocol["version"] == 1 and protocol["output"] == str(out), "wrong experiment directory or version")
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
        verify_layout(out, exe, plan, journal, starts)
        for spec, seal in zip(plan, journal["completed"]):
            root = arm_dir(out, spec)
            files = inventory(root)
            check(arm_fingerprint(journal, files) == seal, f"raw evidence or observations changed in {root}")
            verify_retained_post(journal, len(summaries), files)
            if predecessor and len(summaries) == len(predecessor["completed"]):
                check(predecessor["active"]["post"].items() <= files.items(), f"pending commit replaced post in {root}")
            check("observations.json" in files, f"missing observations in {root}")
            summaries.append(replay_arm(root, spec, starts, files))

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
                      "first-frame pairs", sum(r["both_at_start"] for r in rows))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, epilog=(
        "Start in a new private directory. Resume with the original arguments and unchanged driver and binary. "
        "Only journaled runs can be reopened. Keep unrelated logs outside the experiment. "
        "For a read-only replay of a finished run supply only --audit-only --out DIR."))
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
