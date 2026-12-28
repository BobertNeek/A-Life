"""Read the finalized candidate contexts in a verified environment panel. No simulator calls."""
import argparse
from collections import Counter, defaultdict
import json
from math import dist, isfinite
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def contexts(block, size, receipts):
    """Yield target and family input counts, confidence and pre-weight decoder samples."""
    values = block["values"]
    require(block["context_kind"] == "EpisodicCandidateV1" and len(values) == 16 * size, "context shape")
    audit = {i: (t, f) for i, t, f in receipts}
    require(not receipts or (len(receipts) == size and set(audit) == set(range(size))), "receipt indices")
    for i in range(size):
        row = values[16*i:16*i+16]
        require(all(isfinite(x) for x in row), "nonfinite context")
        counts = row[14:]
        require(not receipts or audit[i] == tuple(counts), "receipt disagreement")
        samples = []
        for n, confidence, lanes in zip(counts, row[12:14], (row[:8], row[8:12])):
            require(n in range(5) and 0 <= confidence <= 1 and (n > 0) == (confidence > 0), "source support")
            require(all(abs(x) <= 1 for x in lanes) and (n or not any(lanes)), "unsupported values")
            samples.extend(x * confidence for x in lanes)
        yield dict(sources=list(map(int, counts)), confidence=row[12:14], samples=samples)


def update_kind(memory):
    if memory is None:
        return "missing"
    kind = memory["kind"]
    if isinstance(kind, str):
        require(kind in ("IgnoredLowInformation", "IgnoredLowerRetention"), "unknown skip")
        return kind
    require(len(kind) == 1 and next(iter(kind)) in ("Inserted", "Merged", "Evicted"), "unknown write")
    return next(iter(kind))


def followup(prior, tick, prop, tracked, pose):
    if prior is None or tick <= prior["tick"]:
        return None
    return dict(exposure=prior["tick"], same_entity=prop["id"] == prior["entity"],
                same_track=tracked == prior["track"] if prior["track"] is not None else None,
                object_m=dist(prop["pos"], prior["pos"]), learner_m=dist(pose, prior["learner"]),
                representative_update=prior["update"])


def scan(rows, boundary):
    from analyze_environment_learning import APPROACH, PLAY, SITES, exposed, isolated, motion, offered
    totals = defaultdict(Counter)
    first = {}
    history = boundary.copy()
    for r in rows:
        phase, tick, d = r["phase"], r["tick"], r["decision"]
        s = totals[phase]
        a, b = r["before"], r["after"]
        drop = a["learner"]["drives"]["temperature_stress"] - b["learner"]["drives"]["temperature_stress"]
        nest = exposed(a, "nest") and exposed(b, "nest")
        if not d:
            s["nest_no_decision"] += int(nest)
            continue
        m = d["memory"]
        kind = update_kind(m)
        if m:
            require(m["sealed_sequence_id"] == d["seq"] and m["organism_id_raw"] == 1
                    and m["input_generation"] == d["bank"] and m["output_generation"] == d["bank"] + 1,
                    "wrong update binding")
        s["decisions"] += 1
        s["empty_receipts"] += not d["recall"]
        contexts_now = list(contexts(d["context"], len(d["offers"]), d["recall"]))
        s["empty_receipts_nonempty_context"] += not d["recall"] and any(any(c["sources"]) for c in contexts_now)
        if m and m["runtime_approximate"]:
            s["runtime_updates"] += 1
        if not a["nest"]:
            continue
        ids = {a[k]["id"]: k for k in SITES}
        primary = d["choice"]["target_entity"]
        toy = a["toy"]["id"]
        play = toy in offered(d, PLAY) and any(
            x["action"] == PLAY and x["target"] == toy and x["ok"] and x["play"] > 0
            and x["physical"]["target_entity"] == toy and x["physical"]["contact"] == "Touch"
            for x in d["actions"])
        pending = {}
        for label, seen, site in (("nest_stress_drop", nest and drop > 0, "nest"), ("play", play, "toy")):
            if seen:
                scope = site if ids.get(primary) == site else "other_or_none"
                if label == "play" and scope == "toy":
                    scope = "representative_play" if d["choice"]["action_id"] == PLAY else "same_toy_other_action"
                s[f"{label}/{scope}/{kind}"] += 1
                prop = a[site]
                track = next((d["slots"][src["ObjectSlot"]]["tracked_object_id"]
                              for _, _, entity, src in d["offers"]
                              if entity == prop["id"] and isinstance(src, dict)), None)
                pending[site] = dict(tick=tick, entity=prop["id"], track=track, pos=prop["pos"],
                                     learner=a["learner"]["pos"], update=[scope, kind])
                first.setdefault(f"{phase}/{label}", dict(tick=tick, action=d["choice"]["action_id"],
                                 scope=scope, update=m["kind"] if m else None, stress_drop=drop,
                                 boredom_drop=a["learner"]["drives"]["extension"][0]
                                 - b["learner"]["drives"]["extension"][0], valence=d["value"]))
        solo = r["lead"] is None and isolated(a, d) and all(x["learner"]["alive"] for x in (a, b))
        both = set(ids) <= offered(d, APPROACH) and all(not a[k]["carried"] and not a[k]["consumed"] for k in SITES)
        for i, (index, action, target, source) in enumerate(d["offers"]):
            require(i == index, "candidate ordering")
            if target not in ids or action not in (APPROACH, PLAY) or not isinstance(source, dict):
                continue
            site = ids[target]
            slot_index = source["ObjectSlot"]
            require(0 <= slot_index < len(d["slots"]), "slot bounds")
            slot = d["slots"][slot_index]
            tracked = slot["tracked_object_id"]
            require(slot["slot_index"] == slot_index and tracked > 0, "unbound slot")
            if m and primary == target:
                require(m["bucket"]["tracked_object_id_raw"] == tracked, "update target")
            c = contexts_now[i]
            prefix = f"{site}/{action}/"
            s[prefix+"offers"] += 1
            s[prefix+"target_sources"] += c["sources"][0]
            s[prefix+"family_sources"] += c["sources"][1]
            s[prefix+"nonzero_input"] += any(c["samples"])
            choice = (action == APPROACH and both and solo
                      and any(x["action"] == action and x["target"] == target and motion(x)
                              and x["physical"]["target_entity"] == target for x in d["actions"])
                      and closer(a, b, site))
            selected = primary == target and d["choice"]["action_id"] == action
            prior = followup(history.get(site), tick, a[site], tracked, a["learner"]["pos"])
            for event, present in (("offer", True), ("after_exposure", prior is not None and solo), ("input", any(c["samples"])),
                                   ("choice", choice), ("play", action == PLAY and target == toy and play)):
                if present:
                    first.setdefault(f"{phase}/{prefix}{event}", dict(
                        tick=tick, bank=d["bank"], entity=target, tracked=tracked, slot=slot_index,
                        bearing=slot["bearing"], distance=slot["distance"], selected=selected,
                        solo=solo, both=both, prior=prior, update=kind if selected else None, **c))
        for site, exposure in pending.items():
            history.setdefault(site, exposure)
            if phase != "live":
                boundary.setdefault(site, exposure)
    return dict(totals=dict(totals), first=first)


def closer(before, after, site):
    pos = before[site]["pos"]
    return dist(after["learner"]["pos"], pos) < dist(before["learner"]["pos"], pos)


def analyze(root):
    from analyze_environment_learning import audit, trace
    from run_environment_learning import read
    report = audit(root)
    modes = read(root / "protocol.json")["design"]["modes"]
    for i, life in enumerate(report["lives"]):
        boundary = {}
        for mode in modes:
            if mode != "learn" and "learn" in life["blocked"]:
                continue
            _, rows = trace(root / f"{i:03}", mode)
            yield dict(life=i, mode=mode, blocked=life["blocked"].get(mode), **scan(rows, boundary if mode == "learn" else boundary.copy()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    for observation in analyze(parser.parse_args().panel):
        print(json.dumps(observation, allow_nan=False, sort_keys=True))
