"""Run the opt-in R86 care experiment with a private copy of the GPU test executable."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


TEST = "gpu_live_runtime::care_lesson::run_care_lesson"
ARMS = ("lesson", "reversed", "unpaired", "cue", "silent")
LAYOUTS = (0, 2, 5, 7, 1, 3, 4, 6)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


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


def run(exe, out, plan, probes):
    summaries = []
    starts = {}
    for spec in plan:
        root = out / str(spec["seed"]) / spec["arm"]
        root.mkdir(parents=True)
        write(root / "spec.json", spec)
        print(f"{spec['seed']} {spec['arm']} (safe {spec['safe']})", flush=True)
        launch(exe, root, "post")
        start = read(root / "start.json")
        check(start == starts.setdefault(spec["seed"], start), f"unmatched starting individual in {root}")
        save_hash = digest(root / "awake.json")
        launch(exe, root, "resume")
        check(digest(root / "awake.json") == save_hash, f"resume changed the source save in {root}")
        summary = describe(root, spec)
        summary["save_sha256"] = save_hash
        check(len(summary["outcomes"]) == probes, f"missing probes in {root}")
        summaries.append(summary)
        write(root / "observations.json", summary)
        choices = [row["choice"] for row in summary["outcomes"]]
        print(f"  {summary['doses']}  {choices}", flush=True)
    write(out / "observations.json", summaries)
    write(out / "comparisons.json", comparisons(summaries))
    for arm in ARMS:
        group = [r for r in summaries if r["arm"] == arm]
        for label, rows in [
            ("live + exact repeat", [r["outcomes"][0] for r in group]),
            ("new restart layouts", [p for r in group for p in r["outcomes"][1:]]),
        ]:
            if rows:
                print(arm, label, "safe bites", sum(r["safe"] for r in rows), "of", len(rows),
                      "first-frame pairs", sum(r["both_at_start"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path, help="alife_game_app --lib GPU test executable")
    parser.add_argument("--out", required=True, type=Path, help="new experiment directory")
    parser.add_argument("--cohort", required=True, help="public seed namespace for this run")
    parser.add_argument("--pairs", type=int, default=8, help="number of red/blue nursery pairs")
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--interval", type=int, default=3, help="ticks between food offers")
    parser.add_argument("--scold", action="store_true", help="scold on negative trials instead of withholding praise")
    parser.add_argument("--quiet-care", action="store_true",
                        help="omit speech in feedback arms, keeping both silent and spoken no-care controls")
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--trace", action="store_true", help="record extra GPU trace and weight diagnostics during teaching")
    args = parser.parse_args()
    if not (args.pairs >= 1 and 1 <= args.probes <= 8 and args.trials > 0 and args.trials % 4 == 0 and args.interval >= 2):
        parser.error("use positive pairs, 1 to 8 probe layouts, full four-exposure blocks and at least two ticks per offer")
    plan = [dict(row, trials=args.trials, probes=args.probes, trace=args.trace,
                 interval=args.interval, praise_only=not args.scold)
            for row in design(args.cohort, args.pairs, args.quiet_care)]
    check(len({r["seed"] for r in plan}) == 2 * args.pairs, "duplicate cohort seeds")
    out = args.out.resolve()
    out.mkdir(parents=True)
    exe = out / ("care-lesson" + args.exe.suffix)
    shutil.copy2(args.exe.resolve(strict=True), exe)
    write(out / "protocol.json", dict(
        cohort=args.cohort, executable_sha256=digest(exe),
        driver_sha256=digest(Path(__file__)), command=sys.argv, plan=plan,
    ))
    run(exe, out, plan, args.probes)


if __name__ == "__main__":
    main()
