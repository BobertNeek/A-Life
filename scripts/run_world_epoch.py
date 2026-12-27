"""Run named, unscored New Game colonies serially on the required gameplay GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SLEEP_ARMS = ("matched-control", "rest-onset-v1")
LEGACY = "qualia.world_epoch.snapshot.v1"
BOUND = "qualia.world_epoch.snapshot.v2"


def unique_object(pairs: list) -> dict:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key in world evidence")
    return record


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def digest(binary: Path) -> str:
    with binary.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recovery_input(cohort: Path, seed: int, until: int) -> list[str]:
    """Choose only a published checkpoint. Never enter the failed live work directory."""
    directory = cohort / f"seed-{seed}"
    checkpoints = [p for p in directory.iterdir() if p.name.isascii() and p.name.isdigit() and p.is_dir()
                   and (p / "receipt.json").is_file()] if directory.is_dir() else []
    latest = max(checkpoints, key=lambda p: int(p.name), default=None)
    command = read(cohort / "plan.json")["commands"][str(seed)]
    if latest is not None and int(latest.name) > 0:
        source = latest
    elif command[1] == "resume":
        source = Path(command[2])
    elif command[1:3] == ["new", str(seed)]:
        return ["new", str(seed)]
    else:
        raise ValueError(f"unrecognized starting point for seed {seed}")
    receipt = read(source / "receipt.json")
    if not (receipt["snapshot_reopened"] and receipt["summary"]["seed"] == seed
            and receipt["summary"]["tick"] == int(source.name) < until and not receipt["summary"]["extinct"]):
        raise ValueError(f"invalid or terminal checkpoint for seed {seed}")
    return ["resume", str(source.resolve())]


def verify_protocol(run: dict, expected: str) -> None:
    hold = expected != "ordinary"
    schema = "qualia.world_epoch.run.v2" if hold else "qualia.world_epoch.run.v1"
    if (expected not in ("ordinary", *SLEEP_ARMS)
            or run.get("protocol", "ordinary") != expected
            or run.get("schema") != schema or run.get("hold_completed", False) is not hold):
        raise ValueError("wrong sleep protocol or checkpoint policy")


def snapshot_run(snapshot: Path) -> dict:
    local, shared = snapshot / "run.json", snapshot.parent / "run.json"
    if not local.exists():
        return read(shared)
    raw = local.read_bytes()
    if shared.exists() and shared.read_bytes() != raw:
        raise ValueError("snapshot and parent run records disagree")
    return json.loads(raw, object_pairs_hook=unique_object)


def valid_digest(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def verify_publication(run: dict, receipt: dict, observations: dict) -> dict:
    """Check segment identity and inventory. Native reopen verifies the actual file digests."""
    protocol = run.get("protocol", "ordinary")
    verify_protocol(run, protocol)
    start, tick, parent = run["start_tick"], observations["tick"], run["continuation_of"]
    if not (type(start) is int and type(tick) is int and 0 <= start <= tick <= run["until_tick"]
            and run["seed"] == observations["seed"] == receipt["summary"]["seed"] and receipt["summary"]["tick"] == tick):
        raise ValueError("wrong observation boundary")
    if parent is None:
        if start:
            raise ValueError("missing continuation")
        previous = None
    else:
        if not (isinstance(parent, dict) and isinstance(parent.get("snapshot"), str) and parent["snapshot"]
                and valid_digest(parent.get("receipt_blake3"))):
            raise ValueError("invalid continuation")
        previous = parent["receipt_blake3"]
    if receipt["schema"] == LEGACY and "snapshot_schema" not in run and "execution" not in observations:
        evidence = "legacy-declaration"
    elif (receipt["schema"] == run.get("snapshot_schema") == BOUND
          and "protocol" in run and "hold_completed" in run
          and valid_digest(receipt.get("run_blake3")) and valid_digest(receipt.get("save_blake3"))):
        expected = dict(protocol=run["protocol"], hold_completed=run["hold_completed"], start_tick=start,
                        continuation_receipt_blake3=previous, run_blake3=receipt["run_blake3"],
                        save_blake3=receipt["save_blake3"])
        if json.dumps(observations.get("execution"), sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("snapshot execution binding mismatch")
        evidence = "bound-segment"
    else:
        raise ValueError("incomplete snapshot execution binding")
    lives = observations.get("lives")
    if not isinstance(lives, dict) or any(
        not isinstance(life, dict) or "death_tick" not in life for life in lives.values()
    ):
        raise ValueError("invalid life inventory")
    deaths = [life["death_tick"] for life in lives.values()]
    if any(t is not None and (type(t) is not int or not 0 <= t <= tick) for t in deaths):
        raise ValueError("invalid retirement tick")
    living = deaths.count(None)
    retired = sum(t is not None and t > start for t in deaths)
    manifests = receipt["archive_manifests_this_run"]
    if not (type(manifests) is int and manifests == living + 2 * retired
            and type(receipt["exact_residents"]) is int and receipt["exact_residents"] == living):
        raise ValueError("archive inventory mismatch")
    return dict(snapshot_schema=receipt["schema"], protocol_evidence=evidence, execution=observations.get("execution"),
                archive_manifests_this_run=manifests, deaths_this_run=retired)


def verify_archive(run: dict, observations: dict, archive: dict, candidates: dict) -> tuple[set[int], list[int]]:
    """Match a terminal segment's admissions to the actual observed life intervals."""
    start, tick = run["start_tick"], observations["tick"]
    if not (isinstance(archive, dict) and type(archive.get("start_tick")) is int and archive["start_tick"] == start
            and isinstance(archive.get("admissions"), dict) and type(archive.get("verified_deaths")) is int):
        raise ValueError("invalid archive segment")
    admissions = archive["admissions"]
    expected, living = set(), set()
    for key, life in observations["lives"].items():
        identity, birth, death = life.get("id"), life.get("birth_tick"), life["death_tick"]
        if not (type(identity) is int and identity > 0 and key == str(identity)
                and type(birth) is int and 0 <= birth <= tick
                and (death is None or type(death) is int and birth <= death <= tick)
                and valid_digest(life.get("birth_manifest"))):
            raise ValueError("invalid life identity or birth/death boundary")
        if death is not None and death <= start:
            continue
        expected.add(key)
        if death is None:
            living.add(identity)
        # A restore writes a new admission for each resident already alive at
        # the cut. Their original birth tick and manifest remain in lives.
        backfilled = run["continuation_of"] is not None and birth <= start
        if not valid_digest(admissions.get(key)) or (not backfilled and admissions[key] != life["birth_manifest"]):
            raise ValueError(f"wrong archive admission for organism {key}")
    if (admissions.keys() != expected or len({value.lower() for value in admissions.values()}) != len(expected)
            or archive["verified_deaths"] != len(expected) - len(living)):
        raise ValueError("archive admissions or retirements differ from observed lives")
    ids = []
    if not isinstance(candidates, dict) or not isinstance(candidates.get("living_adults"), list):
        raise ValueError("invalid candidate inventory")
    for adult in candidates["living_adults"]:
        identity = adult.get("organism_id") if isinstance(adult, dict) else None
        if not (type(identity) is int and identity in living and identity not in ids
                and adult.get("birth_manifest_in_this_run") == admissions[str(identity)]):
            raise ValueError("candidate has the wrong admission record for this archive")
        ids.append(identity)
    return living, ids


def reopen(binary: Path, checkpoint: Path, env: dict, flags: int) -> None:
    """Verify the copied assets, committed save and journal using the production loader."""
    raw = subprocess.check_output([binary, "verify", checkpoint], env=env, creationflags=flags)
    if json.loads(raw) != read(checkpoint / "receipt.json"):
        raise ValueError(f"published receipt changed at {checkpoint}")


def verify(directory: Path, seed: int, until: int, protocol: str = "ordinary") -> dict:
    run = read(directory / "run.json")
    verify_protocol(run, protocol)
    outcome = read(directory / "result.json")
    tick = outcome["tick"]
    checkpoint = directory / f"{tick:08d}"
    if snapshot_run(checkpoint) != run:
        raise ValueError("run record changed during verification")
    receipt = read(checkpoint / "receipt.json")
    candidates = read(checkpoint / "candidates.json")
    observations = read(checkpoint / "observations.json")
    publication = verify_publication(run, receipt, observations)
    living, ids = verify_archive(run, observations, read(directory / "archive.json"), candidates)
    if not (run["seed"] == outcome["seed"] == observations["seed"] == candidates["seed"] == seed
            and run["until_tick"] == until and run["start_tick"] < tick <= until
            and (tick == until or outcome["extinct"])
            and tick == candidates["tick"] == observations["tick"]
            and receipt["snapshot_reopened"] and receipt["summary"] == outcome
            and run["selection"] == "CertifiedStandard2048" and run["activity_policy"] == "production_v2"
            and run.get("hatch_limit") == 24 and run.get("island") == "nursery-grove-v5"
            and run["authority"] == "Gameplay" and run["organ_aging"] and run["spontaneous_mutations"]
            and not any(run[k] for k in ("teacher", "player_input", "promotion"))
            and run["benchmark_score"] is None):
        raise ValueError("wrong session, horizon or snapshot")
    if not (len(living) == outcome["alive"] == receipt["exact_residents"]
            and len(observations["lives"]) == 4 + outcome["hatches"] == len(living) + outcome["deaths"]
            and outcome["eggs_laid"] == outcome["eggs"] + outcome["hatches"] + outcome["unhatched_losses"]
            and isinstance(outcome.get("candidates"), list) and all(type(i) is int for i in outcome["candidates"])
            and sorted(ids) == sorted(outcome["candidates"])
            and not candidates["promotion_performed"] and candidates["review_only"]
            and (checkpoint / "save.json").is_file() and (checkpoint / "assets").is_dir()):
        raise ValueError("population, candidate, archive or egg accounting mismatch")
    return {"status": "extinct" if outcome["extinct"] else "observed", "outcome": outcome,
            "protocol_evidence": publication["protocol_evidence"],
            "snapshot": str(checkpoint), "archive": str(directory / run["archive"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new cohort directory")
    parser.add_argument("--until", type=int, default=18000, help="absolute ending world tick")
    parser.add_argument("--every", type=int, default=3000, help="exact snapshot interval")
    parser.add_argument("--sleep-arm", choices=SLEEP_ARMS,
                        help="paired experiment only, both arms hold time during completed sleep publication")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--seeds", nargs="+", type=int, help="named research seeds, never blind qualification seeds")
    start.add_argument("--resume", type=Path, help="previous cohort directory with verified outcomes")
    start.add_argument("--recover", type=Path, help="start failed attempts from the last published milestone")
    parser.add_argument("--above-normal", action="store_true", help="Windows process priority for the observer")
    parser.add_argument("--reclaim-work", action="store_true",
                        help="reclaim superseded private writes after verified milestones in this new output only")
    args = parser.parse_args()
    if args.above_normal and os.name != "nt":
        parser.error("--above-normal requires Windows")
    if args.every < 1 or args.until < 1:
        parser.error("positive interval and tick required")
    protocol = args.sleep_arm or "ordinary"
    parent = args.resume or args.recover
    if parent and read(parent / "plan.json").get("protocol", "ordinary") != protocol:
        parser.error("a continuation must keep the original sleep protocol")
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    previous = read(args.resume / "cohort.json")["worlds"] if args.resume else None
    seeds = [int(seed) for seed in previous] if previous is not None else (args.seeds or [21419, 53047, 240910])
    if args.recover:
        attempts = read(args.recover / "cohort.json")["worlds"]
        seeds = [int(seed) for seed, result in attempts.items() if result["status"] == "failed"]
        if not seeds:
            parser.error("no failed attempts to recover")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 1:
        parser.error("choose unique positive seeds")
    commands = {}
    for seed in seeds:
        source = ["new", str(seed)]
        if args.recover:
            source = recovery_input(args.recover, seed, args.until)
        if previous is not None:
            entry = previous[str(seed)]
            if entry["status"] != "observed" or entry["outcome"]["tick"] >= args.until:
                parser.error(f"cannot continue seed {seed} to tick {args.until}")
            source = ["resume", entry["snapshot"]]
        commands[seed] = [str(binary), *source, str(output / f"seed-{seed}"), str(args.until), str(args.every)]
        if args.sleep_arm:
            commands[seed] += ["--sleep-arm", args.sleep_arm]
        if args.reclaim_work:
            commands[seed].append("--reclaim-work")
    output.mkdir(parents=True)
    sha = digest(binary)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if args.above_normal:
        flags |= subprocess.ABOVE_NORMAL_PRIORITY_CLASS
    write(output / "plan.json", {"executable_sha256": sha, "commands": commands, "protocol": protocol,
                                 "wrapper_sha256": digest(Path(__file__)),
                                 "priority": "AboveNormal" if args.above_normal else "inherited",
                                 "recovery_of": str(args.recover.resolve()) if args.recover else None})
    worlds = {}
    env = {**os.environ, "ALIFE_SLM_PRIOR": "off", "ALIFE_NO_AUDIO": "1"}
    for seed, command in commands.items():
        print(f"Starting seed {seed} through tick {args.until}", flush=True)
        try:
            if digest(binary) != sha:
                raise ValueError("executable changed during cohort")
            with (output / f"seed-{seed}.log").open("xb") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, env=env, creationflags=flags)
            if digest(binary) != sha:
                raise ValueError("executable changed during run")
            result = verify(output / f"seed-{seed}", seed, args.until, protocol)
            reopen(binary, Path(result["snapshot"]), env, flags)
            worlds[seed] = result
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            worlds[seed] = {"status": "failed", "error": str(error)}
        print(json.dumps(worlds[seed]), flush=True)
    write(output / "cohort.json", {"executable_sha256": sha, "protocol": protocol, "worlds": worlds})
    return int(any(w["status"] == "failed" for w in worlds.values()))


if __name__ == "__main__":
    sys.exit(main())
