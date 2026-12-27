"""Check the first committed tick after two fresh-process reloads of a live GPU world.

Both resumes consume the same saved scheduling sample as uninterrupted play.
Only GPU duration measured during the final tick and its derived checksums
can differ in the save. The next pressure sample includes this duration.
Production v2 authenticates the sample but ignores hardware pressure when
selecting work. Each run's archive must attest its own admissions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from run_world_epoch import BOUND, SLEEP_ARMS, digest, read, reopen, verify, verify_publication, write


def comparable_save(snapshot: Path) -> tuple[dict, dict]:
    """Call after world_epoch verify has checked the original files and digests."""
    save = read(snapshot / "save.json")
    authority = save["gpu_checkpoint_authority"]
    journal = read(snapshot / authority["journal"]["file_name"])
    if journal.pop("exact_base_manifest_digest") != authority["save"]["digest"]:
        raise ValueError("journal belongs to a different save")
    journal.pop("journal_digest")
    authority["journal_contents"] = journal
    authority.pop("authority_digest")
    for item in ("save", "journal"):
        for field in ("file_name", "digest", "size_bytes"):
            authority[item].pop(field)
    samples = {}
    for creature in save["creatures"]:
        throttle = creature["gpu_brain"]["throttle_replay"]
        samples[creature["organism_id"]] = throttle.pop("next_completed_gpu_time_ns")
        throttle.pop("sequence_digest")
    return save, samples


def changed_fields(before: dict, after: dict) -> list[str]:
    return sorted(k for k in before.keys() | after.keys()
                  if k not in before or k not in after or before[k] != after[k])


def comparable_candidates(snapshot: Path) -> dict:
    # A resumed archive records new admissions for existing residents. The
    # original birth history remains in observations and must still match.
    candidates = read(snapshot / "candidates.json")
    admissions = read(snapshot.parent / "archive.json")["admissions"]
    for candidate in candidates["living_adults"]:
        if candidate.pop("birth_manifest_in_this_run") != admissions[str(candidate["organism_id"])]:
            raise ValueError("candidate has the wrong admission record for this archive")
    return candidates


def comparable_observations(snapshot: Path, receipt: dict) -> str:
    # Native reopen checked the whole file. An uninterrupted segment and a
    # restore intentionally differ in their execution metadata alone.
    if receipt.get("schema") != BOUND:
        return receipt["observations_blake3"]
    observed = read(snapshot / "observations.json")
    verify_publication(read(snapshot / "run.json"), receipt, observed)
    del observed["execution"]
    return json.dumps(observed, sort_keys=True, allow_nan=False)


def compare(before: Path, after: Path) -> dict:
    a, source_samples = comparable_save(before)
    b, resumed_samples = comparable_save(after)
    diff = changed_fields(a, b)
    brains = {c["organism_id"]: c["gpu_brain"] for c in b["creatures"]}
    neural = {}
    for creature in a["creatures"]:
        identity = creature["organism_id"]
        fields = changed_fields(creature["gpu_brain"], brains.get(identity, {}))
        if fields:
            neural[identity] = fields
    left, right = [read(p / "receipt.json") for p in (before, after)]
    receipts = [] if left["summary"] == right["summary"] else ["summary"]
    if comparable_observations(before, left) != comparable_observations(after, right):
        receipts.append("observations")
    if comparable_candidates(before) != comparable_candidates(after):
        receipts.append("candidates")
    return {"matches": not (diff or receipts), "changed_save_fields": diff,
            "changed_neural_fields": neural, "changed_receipt_fields": receipts,
            "identical_save_bytes": left["save_blake3"] == right["save_blake3"],
            "next_gpu_ns": [source_samples, resumed_samples]}


def run_identity(run: dict, start: int, boundary: int, cut: Path) -> dict:
    run = run.copy()
    parent = run.pop("continuation_of")
    if run.pop("start_tick") != start or run["snapshot_every"] != boundary:
        raise ValueError("wrong starting tick or interval")
    if start == 0:
        if parent is not None:
            raise ValueError("expected an uninterrupted new world")
    elif start != boundary or not parent or Path(parent["snapshot"]).resolve() != cut.resolve():
        raise ValueError("unexpected parent snapshot")
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--seed", type=int, default=240910)
    parser.add_argument("--boundary", type=int, default=3000, help="save here and compare one tick later")
    parser.add_argument("--sleep-arm", choices=SLEEP_ARMS, help="use the same experimental arm for all three runs")
    parser.add_argument("--above-normal", action="store_true", help="Windows process priority")
    args = parser.parse_args()
    if min(args.boundary, args.seed) < 1 or (args.above_normal and os.name != "nt"):
        parser.error("use a positive seed and tick, and --above-normal only on Windows")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if args.above_normal:
        flags |= subprocess.ABOVE_NORMAL_PRIORITY_CLASS
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    sha = digest(binary)
    protocol = args.sleep_arm or "ordinary"
    until = args.boundary + 1
    cut = output / "continuous" / f"{args.boundary:08d}"
    env = {**os.environ, "ALIFE_SLM_PRIOR": "off", "ALIFE_NO_AUDIO": "1"}
    write(output / "plan.json", {"executable_sha256": sha, "binary": str(binary),
                                 "protocol": protocol,
                                 "wrapper_sha256": digest(Path(__file__)), "seed": args.seed,
                                 "boundary": args.boundary, "until": until, "above_normal": args.above_normal})

    def launch(label: str, resume: bool) -> tuple[Path, dict]:
        folder = output / label
        source = ["resume", str(cut)] if resume else ["new", str(args.seed)]
        if digest(binary) != sha or (resume and digest(cut / "receipt.json") != cut_digest):
            raise ValueError("binary or checkpoint changed")
        print(f"Running {label} through tick {until}", flush=True)
        command = [binary, *source, folder, str(until), str(args.boundary)]
        if args.sleep_arm:
            command.extend(["--sleep-arm", args.sleep_arm])
        with (output / f"{label}.log").open("xb") as log:
            subprocess.run(command, check=True, env=env, creationflags=flags, stdout=log, stderr=subprocess.STDOUT)
        result = verify(folder, args.seed, until, protocol)
        outcome = result["outcome"]
        if (result["status"] != "observed" or outcome["post_seal_failures"]
                or outcome["premature_drive_ticks"]):
            raise ValueError(f"invalid observation at {folder}")
        checkpoint = Path(result["snapshot"])
        reopen(binary, checkpoint, env, flags)
        run = read(checkpoint / "run.json")
        if run != read(folder / "run.json"):
            raise ValueError("wrong run manifest")
        return checkpoint, run_identity(run, args.boundary if resume else 0, args.boundary, cut)

    hot, identity = launch("continuous", False)
    reopen(binary, cut, env, flags)
    cut_digest = digest(cut / "receipt.json")
    cold_a, first = launch("cold-a", True)
    cold_b, second = launch("cold-b", True)
    if not (identity == first == second and sha == digest(binary)
            and cut_digest == digest(cut / "receipt.json")):
        raise ValueError("unmatched world, binary, hardware, revision or simulation policy")
    checks = {"continuous_vs_reload": compare(hot, cold_a),
              "two_reloads": compare(cold_a, cold_b)}
    write(output / "first-tick.json", checks)
    print(json.dumps(checks, indent=2))
    return int(not all(row["matches"] for row in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
