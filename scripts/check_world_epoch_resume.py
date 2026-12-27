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
import struct
import subprocess
import sys

from run_world_epoch import (BOUND, SLEEP_ARMS, digest, read, reopen, snapshot_run, unique_object, verify,
                             verify_archive, verify_publication, write)


def receipt_blake3(data: bytes) -> str:
    """Unkeyed BLAKE3-256 for small receipts. hashlib does not provide BLAKE3."""
    iv = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
    permutation = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
    chunk_start, chunk_end, parent, root = 1, 2, 4, 8
    mask = 0xFFFFFFFF

    def compress(cv, words, counter, size, flags):
        state = [*cv, *iv[:4], counter & mask, counter >> 32, size, flags]

        def rotate(word, bits):
            return (word >> bits) | ((word << (32 - bits)) & mask)

        def mix(a, b, c, d, x, y):
            state[a] = (state[a] + state[b] + x) & mask
            state[d] = rotate(state[d] ^ state[a], 16)
            state[c] = (state[c] + state[d]) & mask
            state[b] = rotate(state[b] ^ state[c], 12)
            state[a] = (state[a] + state[b] + y) & mask
            state[d] = rotate(state[d] ^ state[a], 8)
            state[c] = (state[c] + state[d]) & mask
            state[b] = rotate(state[b] ^ state[c], 7)

        for _ in range(7):
            for i in range(4):
                mix(i, i + 4, i + 8, i + 12, words[2 * i], words[2 * i + 1])
            for i in range(4):
                mix(i, 4 + (i + 1) % 4, 8 + (i + 2) % 4, 12 + (i + 3) % 4, words[8 + 2 * i], words[9 + 2 * i])
            words = [words[i] for i in permutation]
        return tuple(state[i] ^ state[i + 8] for i in range(8))

    def subtree(chunk, data, flags):
        if len(data) > 1024:
            # The left child is the largest complete subtree below the root.
            split = 1 << ((len(data) - 1).bit_length() - 1)
            left = subtree(chunk, data[:split], 0)
            right = subtree(chunk + split // 1024, data[split:], 0)
            return compress(iv, left + right, 0, 64, parent | flags)
        cv = iv
        for offset in range(0, max(1, len(data)), 64):
            block = data[offset:offset + 64]
            mode = chunk_start if offset == 0 else 0
            if offset + 64 >= len(data):
                mode |= chunk_end | flags
            cv = compress(cv, struct.unpack("<16I", block.ljust(64, b"\0")), chunk, len(block), mode)
        return cv

    return struct.pack("<8I", *subtree(0, data, root)).hex()


def verify_parent(run: dict, cut: Path | None) -> None:
    # Open only the caller-selected cut, never a path supplied by a run record.
    parent = run["continuation_of"]
    if not (cut is not None and isinstance(parent, dict) and isinstance(parent.get("snapshot"), str)
            and Path(parent["snapshot"]) == cut.absolute()):
        raise ValueError("unexpected parent snapshot")
    raw = (cut / "receipt.json").read_bytes()
    if parent.get("receipt_blake3") != receipt_blake3(raw):
        raise ValueError("wrong parent receipt digest")
    receipt = json.loads(raw, object_pairs_hook=unique_object)
    summary = receipt.get("summary") if isinstance(receipt, dict) else None
    if not (isinstance(summary, dict) and type(summary.get("tick")) is int and summary["tick"] == run["start_tick"]
            and type(summary.get("seed")) is int and summary["seed"] == run["seed"]):
        raise ValueError("wrong parent seed or tick")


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


def comparison_evidence(snapshot: Path, cut: Path | None) -> tuple[dict, str, dict]:
    """Verify the segment and its own archive before dropping segment-local fields."""
    run = snapshot_run(snapshot)
    receipt = read(snapshot / "receipt.json")
    observed = read(snapshot / "observations.json")
    verify_publication(run, receipt, observed)
    if run["continuation_of"] is not None:
        verify_parent(run, cut)
    candidates = read(snapshot / "candidates.json")
    verify_archive(run, observed, read(snapshot.parent / "archive.json"), candidates)
    for candidate in candidates["living_adults"]:
        del candidate["birth_manifest_in_this_run"]
    if receipt["schema"] == BOUND:
        del observed["execution"]
        return receipt, json.dumps(observed, sort_keys=True, allow_nan=False), candidates
    return receipt, receipt["observations_blake3"], candidates


def compare(before: Path, after: Path, *, cut: Path | None = None) -> dict:
    left, left_obs, left_candidates = comparison_evidence(before, cut)
    right, right_obs, right_candidates = comparison_evidence(after, cut)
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
    receipts = [] if left["summary"] == right["summary"] else ["summary"]
    if left_obs != right_obs:
        receipts.append("observations")
    if left_candidates != right_candidates:
        receipts.append("candidates")
    return {"matches": not (diff or receipts), "changed_save_fields": diff,
            "changed_neural_fields": neural, "changed_receipt_fields": receipts,
            "identical_save_bytes": left["save_blake3"] == right["save_blake3"],
            "next_gpu_ns": [source_samples, resumed_samples]}


def run_identity(run: dict, start: int, boundary: int, cut: Path) -> dict:
    parent = run["continuation_of"]
    if (type(run["start_tick"]) is not int or run["start_tick"] != start
            or type(run["snapshot_every"]) is not int or run["snapshot_every"] != boundary):
        raise ValueError("wrong starting tick or interval")
    if start == 0:
        if parent is not None:
            raise ValueError("expected an uninterrupted new world")
    elif start != boundary:
        raise ValueError("unexpected parent snapshot")
    else:
        verify_parent(run, cut)
    return {key: value for key, value in run.items() if key not in ("continuation_of", "start_tick")}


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
        run = snapshot_run(checkpoint)
        return checkpoint, run_identity(run, args.boundary if resume else 0, args.boundary, cut)

    hot, identity = launch("continuous", False)
    reopen(binary, cut, env, flags)
    cut_digest = digest(cut / "receipt.json")
    cold_a, first = launch("cold-a", True)
    cold_b, second = launch("cold-b", True)
    if not (identity == first == second and sha == digest(binary)
            and cut_digest == digest(cut / "receipt.json")):
        raise ValueError("unmatched world, binary, hardware, revision or simulation policy")
    checks = {"continuous_vs_reload": compare(hot, cold_a, cut=cut),
              "two_reloads": compare(cold_a, cold_b, cut=cut)}
    write(output / "first-tick.json", checks)
    print(json.dumps(checks, indent=2))
    return int(not all(row["matches"] for row in checks.values()))


if __name__ == "__main__":
    sys.exit(main())
