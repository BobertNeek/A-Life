"""Measure native habitat behavior and changes in the focal creature's active saved weight banks."""

import argparse
import base64
import gzip
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

from run_qualia_lifelong import digest, read, save

HEADER = b"ALIFE-CURRENT-1\n"


def brain(path, actor):
    if path.suffix == ".alife-checkpoint":
        with path.open("rb") as stream:
            if stream.read(len(HEADER)) != HEADER:
                raise ValueError("unknown checkpoint format")
            size = struct.unpack("<Q", stream.read(8))[0]
            expected = stream.read(32)
            data = stream.read()
        if len(data) != size or hashlib.sha256(data).digest() != expected:
            raise ValueError("corrupt Current")
        saved = json.loads(data)["life"]
        world = json.loads(saved["world_json"])

        def asset(rel):
            return json.loads(
                base64.b64decode(saved["assets_base64"][rel], validate=True)
            )
    else:
        world = read(path)

        def asset(rel):
            return read(path.parent / "world-assets" / rel)

    focal = next((x for x in world["creatures"] if x["organism_id"] == actor), None)
    objects = world["world"]["objects"]
    snapshot = {
        "tick": world["world"]["tick"],
        "organism": actor,
        "object_labels": {o["id"]: o["label"] for o in objects},
        "holding": [o["label"] for o in objects if o["carried_by"] == actor],
    }
    if focal is None:
        return dict(snapshot, absent=True)
    record = next(
        c for c in world["world"]["organism_records"] if c["organism_id"] == actor
    )
    body = record["biochemistry"]["body"]
    snapshot["physiology"] = {
        "age": snapshot["tick"] - record["birth_tick"],
        "health": body["health"],
        "energy": body["energy"],
        "organs": {
            o["kind"]: {
                k: o[k] for k in ("integrity", "energy", "repair_capacity", "damage")
            }
            for o in body["organs"]
        },
    }
    g = focal["gpu_brain"]
    entries = {x["asset_id"]: x for x in world["assets"]["entries"]}
    banks = {}
    for kind in ("fast", "lifetime"):
        ref = g[kind + "_weights"]
        entry = entries[ref["asset_id"]]
        if ref["digest"] != entry["digest"]:
            raise ValueError("weight bank digest reference differs")
        v = asset(entry["relative_path"])
        bits = v[f"bank_{v['active_bank']}_bits"]
        if (
            v["active_bank"] != g["active_weight_bank"]
            or len(bits) != v["synapse_count"]
            or v["phenotype_hash"] != g["phenotype_hash"]
        ):
            raise ValueError("unexpected active bank identity or size")
        banks[kind] = bits
    memory = g["memory"]["summary"]
    records = None
    for entry in entries.values():
        if "/memory-active-" not in entry["relative_path"]:
            continue
        v = asset(entry["relative_path"])
        if (
            v["organism_id_raw"] == actor
            and v["active_bank_digest"] == memory["active_digest"]
        ):
            records = {r["memory_id_raw"]: r for r in v["records"]}
            break
    if records is None or len(records) != memory["record_count"]:
        raise ValueError("memory bank differs from focal manifest")
    return dict(
        snapshot,
        genome=focal["genome_id"],
        phenotype=g["phenotype_hash"],
        fast=banks["fast"],
        lifetime=banks["lifetime"],
        memory=memory,
        records=records,
        consolidated_tick=focal["learning"]["last_consolidated_tick"],
    )


def bank_delta(a, b):
    if len(a) != len(b):
        raise ValueError("weight layout changed")
    vals = lambda bits: struct.unpack(
        "<" + "f" * len(bits), struct.pack("<" + "I" * len(bits), *bits)
    )
    left = vals(a)
    right = vals(b)
    changes = [abs(y - x) for x, y in zip(left, right) if x != y]
    if not all(math.isfinite(d) for d in changes):
        raise ValueError("nonfinite neural update")
    return {
        "synapses": len(a),
        "changed": len(changes),
        "l1": sum(changes),
        "max_abs": max(changes, default=0.0),
    }


def compare_brains(old, new):
    if (old["genome"], old["organism"], old["phenotype"]) != (
        new["genome"],
        new["organism"],
        new["phenotype"],
    ):
        raise ValueError("focal lineage or neural layout changed")
    a = old["records"]
    b = new["records"]
    return {
        "fast": bank_delta(old["fast"], new["fast"]),
        "lifetime": bank_delta(old["lifetime"], new["lifetime"]),
        "record_count": [len(a), len(b)],
        "retained_ids": len(a.keys() & b.keys()),
        "new_ids": len(b.keys() - a.keys()),
        "lost_ids": len(a.keys() - b.keys()),
        "changed_retained_records": sum(a[k] != b[k] for k in a.keys() & b.keys()),
        "merges": new["memory"]["merge_count"] - old["memory"]["merge_count"],
        "evictions": new["memory"]["eviction_count"] - old["memory"]["eviction_count"],
        "compactions": new["memory"]["compaction_count"]
        - old["memory"]["compaction_count"],
        "consolidated_tick": [old["consolidated_tick"], new["consolidated_tick"]],
    }


def observe(path, proof, actor, prop_ids):
    pop = proof["specification"]["population"]
    counts = Counter()
    targets = Counter()
    credits = Counter()
    choices = []
    heard = {}
    seen_ids = set()
    recall_ticks = 0
    fast_ticks = 0
    learn_ticks = 0
    max_update = 0.0
    sleep_ticks = 0
    cycles = set()
    uttered = {}
    gate_ticks = 0
    first_paid = {}
    initial = None
    final = None
    recall_examples = []
    peers = set()
    last_present = None
    last_living = None
    last_living_body = None
    teacher_emissions = 0
    last_recall_tick = {}
    body_contacts = Counter()
    holds = Counter()
    encounters = set()
    digest_path = hashlib.sha256()
    offspring = set()
    with gzip.open(path, "rt", encoding="utf-8") as src:
        for line in src:
            r = json.loads(line)
            if pop:
                tick = r["tick"]
                before = next((c for c in r["before"] if c["id"] == actor), {})
                after = next((c for c in r["after"] if c["id"] == actor), {})
                for c in r["after"]:
                    if c["id"] != actor:
                        peers.add(c["id"])
                focal = [
                    x
                    for x in r["events"]
                    if x["header"]["organism_id"] == actor
                    and x["header"]["world_tick"] == tick
                ]
                events = [ch for event in focal for ch in event["channels"]]
                counts["paid_decisions"] += len(focal)
                names = prop_ids
                objects = r["props_after"]
                tokens = [k for ev in focal for k in (ev["heard"] or [])]
                teacher_emissions += len(r.get("teacher_emissions") or [])
                for ev in focal:
                    for other in ev.get("social") or []:
                        if (
                            isinstance(other, dict)
                            and other.get("agent_id") is not None
                        ):
                            encounters.add(other["agent_id"])
                for c in r["after"]:
                    if c["birth"] > proof["start"] and c["id"] != actor:
                        offspring.add(c["id"])
            else:
                before, after = r["before"], r["after"]
                tick = before["tick"]
                events = r["channels"]
                counts["paid_decisions"] += int(r["paid"])
                names = prop_ids | {
                    o["id"]: o["slot"]
                    for o in before.get("objects", [])
                    if o.get("id") is not None
                }
                objects = after.get("objects", [])
                for obj in after["actual_contacts"]:
                    body_contacts[names.get(obj, str(obj))] += 1
                tokens = r["heard"] or []
                c = r.get("cognition") or {}
                learning = c.get("learning")
                if learning:
                    learn_ticks += 1
                    fast_ticks += int(bool(learning["fast_weights_changed"]))
                    max_update = max(max_update, learning["max_abs_delta"])
                mem = c.get("memory_update")
                if mem:
                    kind = mem["kind"]
                    credits[kind if isinstance(kind, str) else next(iter(kind))] += 1
                sources = {
                    x[field]
                    for x in c.get("memory_sources") or []
                    for field in ("best_target_source", "best_family_source")
                    if x[field] is not None
                }
                if sources:
                    recall_ticks += 1
                    seen_ids.update(sources)
                    last_recall_tick.update({source: tick for source in sources})
                    if len(recall_examples) < 4:
                        recall_examples.append([tick, sorted(sources)])
                sleep_ticks += int(bool(after.get("sleeping")))
                structure = r.get("sleep_structure") or {}
                if structure:
                    cycles.add(structure["state"]["last_consolidated_cycle_id"])

            def body(b):
                return {
                    k: b[k]
                    for k in (
                        "alive",
                        "energy",
                        "health",
                        "injury",
                        "hunger",
                        "fatigue",
                    )
                    if k in b
                }

            initial = initial or body(before)
            final = body(after) or None
            if before.get("alive"):
                last_living = tick
                last_living_body = body(before)
            if after.get("alive"):
                last_living = tick + 1
                last_living_body = body(after)
            if after:
                last_present = tick + 1
            for k in filter(None, tokens):
                heard.setdefault(
                    str(k["utterance_id"]), {"source": k["source_kind"], "tokens": {}}
                )["tokens"][k["sequence_position"]] = k["token_id"]
            for obj in objects:
                if obj.get("carrier") == actor:
                    holds[names.get(obj["id"], str(obj["id"]))] += 1
            for u in r.get("utterances", []):
                if u.get("source_kind") == "Creature" and u.get("speaker_id") == actor:
                    uttered[str(u["utterance_id"])] = u["tokens"]
            digest_path.update(
                json.dumps(
                    [tick, after.get("at", after.get("pose")), events],
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
            )
            for ch in events:
                if not ch["succeeded"] or ch["energy"] <= 0:
                    continue
                action = ch["action"]
                label = names.get(ch["target"]) or str(ch["target"])
                targets[(action, label)] += 1
                if ch.get("contact") == "Consumed":
                    counts["paid_consumptions"] += 1
                if action in (4, 211) or ch.get("nutrition", 0) > 0:
                    first_paid.setdefault(str((action, label)), tick)
                if ch.get("nutrition", 0) > 0:
                    counts["nutritious_meals"] += 1
                    if label in ("red crop", "green crop", "probe red", "probe green"):
                        choices.append([tick, label])
                if ch.get("repair", 0) > 0:
                    counts["paid_repair"] += 1
            gate_ticks += int(
                any(
                    g.get("activation") is not None
                    for g in r.get("pressure_gates") or []
                )
            )
    return {
        "native_mode": "population" if pop else "single",
        "body_before": initial,
        "body_after": final,
        "counts": dict(counts),
        "paid_actions": [
            {"action": k[0], "target": k[1], "n": v} for k, v in targets.most_common()
        ],
        "crop_meals": choices,
        "first_paid": first_paid,
        "heard": dict(heard),
        "creature_utterances": uttered,
        "learning_receipts": None if pop else learn_ticks,
        "receipts_with_fast_change": None if pop else fast_ticks,
        "max_receipt_delta": None if pop else max_update,
        "memory_update_kinds": dict(credits),
        "recall_decisions": None if pop else recall_ticks,
        "recalled_memory_ids": sorted(seen_ids),
        "recall_examples": recall_examples,
        "sleep_observed_ticks": None if pop else sleep_ticks,
        "observed_consolidation_cycles": sorted(cycles),
        "peer_ids": sorted(peers),
        "gate_activation_ticks": gate_ticks,
        "reported_peer_ids": sorted(encounters),
        "additional_birth_ids": sorted(offspring),
        "teacher_emissions": teacher_emissions,
        "custody_ticks": dict(holds),
        "contact_ticks": dict(body_contacts),
        "last_living_tick": last_living,
        "last_living_body": last_living_body,
        "last_present_tick": last_present,
        "last_recall_tick": last_recall_tick,
        "trajectory_digest": digest_path.hexdigest(),
    }


def compare_traces(root, left, right):
    def intervals(keys):
        for key in keys:
            folder = root / key
            proof = read(folder / "sealed.json")
            with gzip.open(folder / proof["trace"], "rt", encoding="utf-8") as stream:
                yield from map(json.loads, stream)

    first = {}
    counts = Counter()
    total = 0
    for a, b in zip(intervals(left), intervals(right), strict=False):
        if a["before"]["tick"] != b["before"]["tick"]:
            raise ValueError("mismatched comparison clock")

        def signature(r):
            return {
                "choices_and_execution": [
                    (c["channel"], c["action"], c["target"], c["succeeded"])
                    for c in r["channels"]
                ],
                "body_pose": r["after"]["pose"],
                "energy": r["after"]["energy"],
                "nutrition": [
                    (c["target"], c["nutrition"])
                    for c in r["channels"]
                    if c["nutrition"] > 0
                ],
            }

        total += 1
        x, y = signature(a), signature(b)
        for k in x:
            if x[k] != y[k]:
                counts[k] += 1
                first.setdefault(k, a["before"]["tick"])
    return {"ticks": total, "different_ticks": counts, "first_difference": first}


def matched(root, rows, actor):
    def terminal_history(keys):
        manifest = (root / keys[0]).parent.with_suffix(".json")
        if manifest.is_file():
            history = read(manifest)
            if history["terminal"] != "horizon":
                return {"status": history["terminal"], "end_tick": history["end"]}
        return None

    pairs = {}
    for seed in (11, 29):
        for name, a, b in [
            ("reversal-forage", ["sham/forage"], ["reversal/forage"]),
            ("reversal-probe", ["sham/morning"], ["reversal/morning"]),
            ("first-meal", ["camp"], ["lean-camp"]),
            ("repeat-control", ["unbroken/quiet-1"], ["repeat-unbroken/quiet-1"]),
            (
                "taste-probe",
                ["rich-taste/delayed-choice"],
                ["lean-taste/delayed-choice"],
            ),
            (
                "extra-reopen",
                ["unbroken/quiet-1"],
                ["extra-reopen/quiet-1", "extra-reopen/quiet-2"],
            ),
        ]:
            left = [f"{seed}/{p}" for p in a]
            right = [f"{seed}/{p}" for p in b]
            terminal = [terminal_history(left), terminal_history(right)]
            available_left = [k for k in left if k in rows]
            available_right = [k for k in right if k in rows]
            if any(
                len(actual) < len(plan) and outcome is None
                for actual, plan, outcome in (
                    (available_left, left, terminal[0]),
                    (available_right, right, terminal[1]),
                )
            ):
                continue  # At least one required phase is still pending.
            pair_key = f"{seed}/{name}"
            result = {
                "left": left,
                "right": right,
                "terminal_histories": terminal,
                "endpoint_state": None,
            }
            pairs[pair_key] = result
            if not available_left or not available_right:
                result.update(status="ended_before_probe", ticks=0)
                continue

            def last(keys):
                folder = root / keys[-1]
                return brain(folder / read(folder / "sealed.json")["endpoint"], actor)

            l, r = last(available_left), last(available_right)
            starts = [
                read(root / keys[0] / "sealed.json")["start"]
                for keys in (available_left, available_right)
            ]
            result.update(
                end_ticks=[l["tick"], r["tick"]],
                focal_present=[not l.get("absent"), not r.get("absent")],
            )
            result["ending_alive"] = [
                read(root / keys[-1] / "sealed.json")["alive"]
                for keys in (available_left, available_right)
            ]
            if starts[0] != starts[1]:
                result.update(status="different_opening_clocks", ticks=0)
                continue
            result.update(compare_traces(root, available_left, available_right))
            if l.get("absent") or r.get("absent"):
                result["status"] = "focal_absent_at_close"
            elif l["tick"] != r["tick"]:
                result["status"] = "unequal_horizons"
            else:
                result.update(
                    status="matched",
                    end_tick=l["tick"],
                    endpoint_state=compare_brains(l, r),
                )
                if False in result["ending_alive"]:
                    result["status"] = "focal_dead_at_close"
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--actor", type=int, default=3)
    args = ap.parse_args()
    root = args.run
    start = args.checkpoint
    paths = {digest(start): start}
    rows = {}
    todo = list(root.glob("*/*/sealed.json")) + list(root.glob("*/*/*/sealed.json"))
    while todo:
        pending = []
        for p in todo:
            row = read(p)
            if row["source"] not in paths:
                pending.append(p)
                continue
            endpoint = p.parent / row["endpoint"]
            trace = p.parent / row["trace"]
            if (
                digest(endpoint) != row["sha256"]
                or digest(trace) != row["trace_sha256"]
            ):
                raise ValueError(f"invalid published bytes at {p}")
            k = p.parent.relative_to(root).as_posix()
            paths[row["sha256"]] = endpoint
            cache = p.parent / "measurements.json"
            pins = [
                row["source"],
                row["sha256"],
                row["trace_sha256"],
                digest(Path(__file__)),
                args.actor,
            ]
            if cache.exists() and read(cache).get("pins") == pins:
                rows[k] = read(cache)
                continue
            old = brain(paths[row["source"]], args.actor)
            new = brain(endpoint, args.actor)
            if [old["tick"], new["tick"]] != [row["start"], row["end"]]:
                raise ValueError("saved biological clock mismatch")
            is_pop = row["specification"]["population"]
            props = (
                read(endpoint.parent.parent / "population.receipt.json")["props"]
                if is_pop
                else []
            )
            measures = observe(
                trace,
                row,
                args.actor,
                old["object_labels"] | new["object_labels"] | {i: k for k, i in props},
            )
            measures["holding_at_close"] = new["holding"]
            ids = set(measures["recalled_memory_ids"])
            measures["recalled_ids_existing_at_open"] = sorted(
                ids & old["records"].keys()
            )
            state = None if new.get("absent") else compare_brains(old, new)
            rows[k] = {
                "pins": pins,
                "world_ticks": new["tick"] - old["tick"],
                "state": state,
                "opening_physiology": old["physiology"],
                "closing_physiology": new.get("physiology"),
                "behavior": measures,
            }
            save(cache, rows[k])
        if len(pending) == len(todo):
            raise ValueError("missing parent in phase chain")
        todo = pending
    save(root / "measurements.json", rows)
    save(root / "matched.json", matched(root, rows, args.actor))
    print("Measured", len(rows), "native phases")


if __name__ == "__main__":
    main()
