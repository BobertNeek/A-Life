"""Read-only diagnostics for native single-learner food replays (Python 3.14).

Use the trainer's --inspect-cycle for native decoding and manifest BLAKE3
validation. This independent view joins its commands to the sealed frame,
GPU sampling distribution, joint execution and measured body transition.
"""

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import struct

from care_host import read_json


EAT, GRAB = 210, 211
EAT_RADIUS = 1.25  # alife_world/src/headless.rs, body centre to target
PATCH = b'{"header":{"abi_version":'


def decompress(data):
    from compression import zstd

    raw = bytearray()
    with zstd.ZstdFile(io.BytesIO(data)) as source:
        while chunk := source.read(1 << 20):
            raw.extend(chunk)
            require(len(raw) <= 268_435_456, "oversize replay")
    return raw


def require(condition, message):
    if not condition:
        raise ValueError(message)


def varint(value):
    if value < 251:
        return bytes([value])
    for tag, size in enumerate((2, 4, 8), 251):
        if value < 1 << (8 * size):
            return bytes([tag]) + value.to_bytes(size, "little")
    raise ValueError("oversized replay integer")


def replay_revision(raw, policy):
    """Read schema 2 and the leading fields of Rust's FoundationReplaySource."""
    require(raw.startswith(varint(2)), "unsupported replay schema")
    size = raw[1] if len(raw) > 1 else 0
    require(size in (40, 64) and len(raw) >= size + 3, "missing replay revision")
    revision = raw[2:2 + size].decode("ascii")
    require(all(c in "0123456789abcdef" for c in revision), "invalid replay revision")
    require(raw.startswith(varint(policy), 2 + size), "replay policy mismatch")
    return revision


def decode(raw):
    return decode_with_logits(raw)[:-1]


def decode_with_logits(raw):
    """Only read GpuTrainingRolloutReceipt and the adjacent replay_patch_json.

    Locate the receipt by its complete frame identity. Require a unique match,
    the exact standard-bincode boundary and agreement with neural evidence.
    No guessing offsets from an approximate match on a float.
    """
    offset = raw.index(PATCH)
    require(raw.count(PATCH) == 1, "ambiguous replay patch")
    # The vector length is a standard-varint u64. The JSON ends before the
    # opaque continuity records, which can contain arbitrary non-UTF8 bytes.
    lengths = []
    for size in (2, 4):
        length = int.from_bytes(raw[offset - size:offset], "little")
        if (varint(length) == raw[offset - size - 1:offset]
                and raw[offset + length - 1:offset + length] == b"}"):
            lengths.append(length)
    require(len(lengths) == 1, "unsupported replay patch framing")
    patch = json.loads(raw[offset:offset + lengths[0]])
    frame = patch["pre_action"]["perception"]
    base = frame["base"]
    ev = patch["decision"]["evidence"]["NeuralClosedLoopGpu"]
    require(frame["frame_digest"] == ev["frame_digest"] and base["base_digest"] == ev["base_digest"],
            "detached neural evidence")
    identity = (base["organism_id"], base["tick"], ev["dispatch_generation"], *ev["frame_digest"])
    start = b"".join(map(varint, identity))
    require(raw.count(start, 0, offset) == 1, "missing or ambiguous GPU receipt")
    pos = raw.index(start) + len(start)

    def unsigned():
        nonlocal pos
        tag = raw[pos]
        pos += 1
        if tag < 251:
            return tag
        require(tag <= 253, "unsupported bincode integer")
        width = 1 << (tag - 250)
        pos += width
        return int.from_bytes(raw[pos - width:pos], "little")

    def floats(n):
        nonlocal pos
        values = struct.unpack_from(f"<{n}f", raw, pos)
        pos += n * 4
        return values

    for _ in range(3):  # weight generation, sampling seed, counter
        unsigned()
    temperature, = floats(1)
    require(math.isfinite(temperature) and temperature > 0 and unsigned() == 0, "invalid on-policy sampling")
    candidates = base["candidates"]
    count = unsigned()
    require(0 < count == len(candidates) <= 32, "candidate count")
    logits = floats(count)
    length = unsigned()
    inputs = pos
    pos += length * 4
    stride = unsigned()
    require(stride >= 24 and length == stride * count, "decoder stride")
    for i, candidate in enumerate(candidates):
        p = inputs + i * stride * 4
        require(i == candidate["candidate_index"] and
                raw[p:p + 96] == struct.pack("<24f", *candidate["features"]), "decoder feature mismatch")
    mask, *motors = [unsigned() for _ in range(7)]
    require(mask == sum(1 << i for i, v in enumerate(logits) if math.isfinite(v)), "invalid sampling mask")
    require(unsigned() == count, "forced slot count")
    forced = [unsigned() for _ in range(count)]
    rep, *channels = [unsigned() for _ in range(7)]
    factors = floats(7)
    require(unsigned() == 0 and unsigned() == 1, "missing on-policy likelihood")
    joint, policy = floats(2)
    require(joint == policy and abs(sum(factors) - joint) < 1e-4, "invalid joint likelihood")
    require(unsigned() == lengths[0] and pos == offset, "detached GPU receipt")
    require(rep == ev["candidate_index"] and candidates[rep]["action_id"] == ev["action_id"]
            and struct.pack("<f", logits[rep]) == struct.pack("<f", ev["logit"])
            and channels[forced[rep]] == rep, "selected candidate mismatch")
    ranked = sorted((i for i in range(count) if mask & (1 << i)), key=lambda i: -logits[i])
    best = logits[ranked[0]]
    scores = {i: (logits[i] - best) / temperature for i in ranked}
    normalizer = math.log(sum(math.exp(v) for v in scores.values()))
    require(abs(scores[rep] - normalizer - factors[0]) < 1e-4, "representative likelihood mismatch")
    return patch, temperature, ranked, {i: math.exp(v - normalizer) for i, v in scores.items()}, motors[2], logits


def xyz(position):
    return tuple(position[k] for k in "xyz")


def interactions(patch, row, trained, food):
    """Match actual bundled commands to their own channel, not aggregate success."""
    outcome = patch["outcome"]
    before, after = (outcome["measured_physiology"][k] for k in ("before", "after"))
    b, a = before["body"], after["body"]
    bd, ad = before["homeostasis"]["drives"], after["homeostasis"]["drives"]
    for cmd in patch["decision"]["selected_bundle"]["channels"]:
        if cmd["primitive"] not in (EAT, GRAB):
            continue
        matches = [c for c in outcome["joint"]["channel_outcomes"] if c["channel"] == cmd["channel"]]
        require(cmd["channel"] == "Manipulation" and len(matches) == 1, "missing manipulation outcome")
        obs = matches[0]
        ev, physical = obs["execution_evidence"], obs["physical"]
        target = (cmd["target"] or {}).get("entity")
        require(ev["primitive"] == cmd["primitive"] and ev["command_target"] == target, "wrong execution evidence")
        consumed = (cmd["primitive"] == EAT and ev["succeeded"] and physical["target_entity"] == target
                    and physical["contact"] == "Consumed")
        benefit = ((a["energy"] > b["energy"] or ad["hunger"] < bd["hunger"])
                   and a["health"] >= b["health"] and a["injury"] <= b["injury"] and ad["pain"] <= bd["pain"])
        yield dict(row=row, tick=patch["header"]["world_tick"], trained=trained, action=cmd["primitive"],
                   target=target, food=target == food, succeeded=ev["succeeded"], contact=physical["contact"],
                   consumed=consumed, nourished=consumed and target == food and benefit,
                   energy_delta=a["energy"] - b["energy"], hunger_delta=ad["hunger"] - bd["hunger"],
                   nutrition=ev["body_inputs"]["nutrition"])


def check_native(native, trace, count):
    targeting = native["eat_targeting"]
    require(native["manifest_complete"] and native["cycle_completed"] and native["records"] == count
            and targeting["representative_only_records"] == 0, "incomplete native replay")
    actual = Counter((e["target"], e["trained"]) for e in trace if e["action"] == EAT)
    expected = Counter()
    for entry in targeting["selected_commands_by_target"]:
        counts = entry["counts"]
        require(counts["unclassified_commands"] == 0, "unclassified Eat")
        for key, trained in (("trained_commands", True), ("bootstrap_commands", False)):
            if counts[key]:
                expected[entry["target_entity"], trained] += counts[key]
    require(actual == expected and sum(e["consumed"] for e in trace) == native["consumed_events"],
            "independent and native Eat evidence disagree")


def inspect_cycle(directory, receipt, profile, native=None, *, observe=None):
    scene = read_json(directory / "scenario.json")
    manifest = read_json(directory / "replay-manifest.json")
    require(scene["sensor_profile"] == profile and scene["world_seed"] == receipt["seed"]
            and scene["lesson"] == receipt["lesson"], "wrong food scene")
    subject = None
    if native is None:
        foods = [o for o in read_json(directory / "world.json")["world"]["objects"] if o["kind"] == "Food"]
        require(len(foods) == 1 and not foods[0]["consumed"] and foods[0]["carried_by"] is None,
                "archive requires one free food")
        food = foods[0]["id"]
    else:
        # A successful meal may have removed the target from the final world.
        subject = receipt["held_food_setup"] or receipt["reachable_food_setup"] or receipt["feeding_food"]["food_outcome"]
        food = subject["target"]
    require(len(manifest) == receipt["captured_replay_rows"] == receipt["trained_replay_rows"] + 1,
            "missing bootstrap or manifest entries")
    # For the archived no-acquisition control only, a stationary target can
    # also be located when it is outside the visual field. Account for the
    # one recorded relocation. Never extrapolate a carried object's position.
    fixed = tuple(scene["food_position"]) if native is None else None
    loose = receipt["held_food_setup"] is None
    relocation = (receipt.get("food_relocation") or {}).get("relocation")
    trace, rows = [], []
    seal = hashlib.sha256()
    revision = None
    for i, ref in enumerate(manifest):
        data = (directory / "replay" / f"replay-{i:012d}.bin.zst").read_bytes()
        require(ref["record_index"] == i and ref["encoded_bytes"] == len(data), "manifest mismatch")
        seal.update(hashlib.sha256(data).digest())
        raw = decompress(data)
        source = replay_revision(raw, receipt["policy_version"])
        require(revision is None or revision == source, "mixed training revisions within cycle")
        revision = source
        patch, temp, ranked, probabilities, manipulation, logits = decode_with_logits(raw)
        header, pre, decision = patch["header"], patch["pre_action"], patch["decision"]
        base = pre["perception"]["base"]
        require(header["phase"] == "Sealed" and header["world_tick"] == ref["tick"] == base["tick"]
                and header["sensor_profile"]["profile"] == base["sensor_profile"] == profile
                and header["organism_id"] == base["organism_id"] == decision["organism_id"] == patch["outcome"]["organism_id"]
                and header["sequence_id"] == decision["sequence_id"] == patch["outcome"]["sequence_id"]
                and (subject is None or header["organism_id"] == subject["organism"])
                and decision["selected_action"]["teacher_lesson"] is None and temp == receipt["sampling_temperature"],
                "wrong replay phase, identity, temperature or teacher")
        trained = i < receipt["trained_replay_rows"]
        candidates = base["candidates"]
        targets = [j for j, c in enumerate(candidates) if c["action_id"] == EAT and c["target"]["entity"] == food]
        require(len(targets) <= 1, "ambiguous food action")
        index = targets[0] if targets else None
        best = candidates[ranked[0]]
        if fixed is not None and relocation and relocation["row"] == i:
            fixed = xyz(relocation["to_position"])
        target = fixed
        if targets:
            candidate = candidates[index]
            slot = candidate["observation"]["ObjectSlot"]
            require(any(s["slot_index"] == slot for s in base["grounded_object_slots"]), "unbound food slot")
            target = xyz(candidate["target"]["position"])
            require(fixed is None or math.dist(fixed, target) < 1e-4, "archived target moved")
        origin = xyz(base["body"]["pose"]["translation"])
        distance = math.dist(origin, target) if target else None
        end = origin
        for obs in patch["outcome"]["joint"]["channel_outcomes"]:
            if obs["channel"] == "Locomotion":
                end = tuple(a + b for a, b in zip(origin, xyz(obs["physical"]["displacement"])))
        # The engine resolves locomotion before manipulation. A carried
        # object can move with the hands, so never infer that distance.
        after_move = math.dist(end, target) if loose and target else None
        if trained and observe is not None:
            observe(patch, food, index, distance, after_move, ranked, probabilities, logits, manipulation)
        rank = ranked.index(index) + 1 if index in ranked else None
        # A fixed-frame distribution check only. No commands are generated.
        softened = [p ** (temp / 2.5) for p in probabilities.values()]
        p25 = probabilities.get(index, 0) ** (temp / 2.5) / sum(softened)
        rows.append(dict(visible=bool(targets), rank=rank, probability=probabilities.get(index, 0), p25=p25,
                         approach=bool(targets) and best["action_id"] == 101 and best["target"]["entity"] == food,
                         distance=distance, after_move=after_move, manipulation=bool(manipulation)))
        for event in interactions(patch, i, trained, food):
            event.update(food_distance=distance, food_rank=rank, food_distance_after_move=after_move)
            trace.append(event)
            if event["food"] and event["succeeded"]:
                loose = False

    require(sum(e["consumed"] for e in trace) == receipt["consumed_events"], "consumption count mismatch")
    if native is not None:
        check_native(native, trace, len(manifest))
    else:
        require(not any(e["succeeded"] and e["food"] for e in trace), "archive requires stationary food")
    meals = [e["row"] for e in trace if e["nourished"]]
    if receipt["lesson"] in ("feeding", "relocated_food"):
        evidence = receipt.get("feeding_food") or receipt["food_relocation"]
        require(evidence["food_outcome"]["target"] == food and evidence["nourished_meal_rows"] == meals,
                "measured meal rows disagree with native ownership evidence")
    elif receipt["lesson"] in ("eat_held_food", "eat_reachable_food"):
        setup = receipt["held_food_setup"] or receipt["reachable_food_setup"]
        require(setup["target"] == food and setup["sampling_seed"] == receipt["seed"]
                and receipt["held_food_consumption_events"] <= len(meals)
                and receipt["trained_held_food_consumption_events"] <= sum(e["trained"] and e["nourished"] for e in trace),
                "invalid prepared-food credit")
    return dict(manifest_sha256=hashlib.sha256((directory / "replay-manifest.json").read_bytes()).hexdigest(),
                ordered_replay_sha256=seal.hexdigest(), source_revision=revision, food=food, attempts=trace,
                trained=summarize(rows[:-1], [e for e in trace if e["trained"]]),
                bootstrap=summarize(rows[-1:], [e for e in trace if not e["trained"]]),
                captured=summarize(rows, trace))


def summarize(rows, trace):
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    distances = [r["distance"] for r in rows if r["distance"] is not None]
    after = [r["after_move"] for r in rows if r["after_move"] is not None]
    eat = [e for e in trace if e["action"] == EAT]
    return dict(rows=len(rows), food_candidates=sum(r["visible"] for r in rows), finite_food_logits=len(ranks),
                manipulation_masks=sum(r["manipulation"] for r in rows),
                rank_counts=dict(sorted(Counter(map(str, ranks)).items())), median_rank=statistics.median(ranks) if ranks else None,
                top_approach=sum(r["approach"] for r in rows), representative_probability_sum=sum(r["probability"] for r in rows),
                fixed_frame_probability_sum_at_2_5=sum(r["p25"] for r in rows),
                minimum_distance=min(distances, default=None), minimum_after_move=min(after, default=None),
                visible_in_radius=sum(r["visible"] and r["distance"] <= EAT_RADIUS for r in rows),
                eats=len(eat), food_eats=sum(e["food"] for e in eat), rejected=sum(not e["succeeded"] for e in eat),
                consumed=sum(e["consumed"] for e in eat), nourished=sum(e["nourished"] for e in eat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read the original single-food no-acquisition control without executing binaries")
    parser.add_argument("cycles", type=Path, nargs="+", help="original native-*/cycles directories")
    args = parser.parse_args()
    for parent in args.cycles:
        for folder in sorted(parent.iterdir()):
            cycle = read_json(folder / "cycle.json")
            sensor = read_json(folder / "scenario.json")["sensor_profile"]
            print(json.dumps(dict(directory=str(folder), **inspect_cycle(folder, cycle, sensor)), allow_nan=False))
