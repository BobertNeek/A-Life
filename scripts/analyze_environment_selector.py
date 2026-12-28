"""Same-dispatch selector readout for the instrumented environmental study.

No decisions are replayed into an animal. Pre and post scores are paired only
within one measured frame and one eligibility set. The pre-context ranking is a
local arithmetic sensitivity check. It cannot replace a live naive control.
"""
from collections import Counter
import argparse
import json
from math import isfinite
from pathlib import Path
from struct import pack, unpack

from analyze_environment_learning import APPROACH, PLAY, audit, check, isolated, offered, read, trace

TAG = "QUALIA_ENV_CONTEXT "
MOTOR = {"Move": 0, "Look": 1, "Interact": 2, "Write": 2, "Vocalize": 3, "Hold": 4, "Rest": 4, "Inspect": 4}
SCOPE = {"global": None, "move": 0, "manipulation": 2}


def f32(x):
    return unpack("<f", pack("<f", x))[0]


def word(x):
    check(type(x) is int and 0 <= x < 2**32, "invalid score word")
    v = unpack("<f", pack("<I", x))[0]
    check(isfinite(v), "nonfinite score")
    return v


def rank(choices):
    """Match the registered shader's gap, ties and collision support, including ties at the top."""
    if not choices:
        return None
    values = sorted((s for s, _, _ in choices), reverse=True)
    best = values[0]
    gap = f32(best - values[1]) if len(values) > 1 else 0.
    if not gap:
        clear = [s for s, p, _ in choices if p == 0.]
        gap = f32(best - max(clear)) if clear else 0.
    return min((-f32(s - f32(f32(2 * p) * gap)), p, i) for s, p, i in choices)[2]


def inspect(scores, offers, actual, slots):
    check(len(scores) == len(offers) and len(slots) >= 3, "incomplete scores or motor slots")
    by_index = {}
    for i, (row, offer) in enumerate(zip(scores, offers)):
        check(row[:3] == offer[:3] and row[0] == i and len(row) == 9, "score/offer mismatch")
        p = word(row[8])
        check(0 <= p <= 1, "invalid blockage support")
        if None in row[4:8]:
            check(row[4:8] == [None] * 4, "partial GPU readout")
            continue
        raw, final, before, after = map(word, row[4:8])
        check(abs((before - raw) - (after - final)) < 2e-6 * max(1., abs(raw), abs(final)),
              "exploration changed across readout")
        by_index[i] = (row[3], before, after, p, final - raw)
    check(actual in by_index, "missing actual winner")
    selected = {}
    for scope, slot in SCOPE.items():
        group = {i: c for i, c in by_index.items() if slot is None or MOTOR.get(c[0]) == slot}
        observed = actual if slot is None else slots[slot]
        if observed is None:
            selected[scope] = {"unknown": "no observed slot"}
            continue
        check(observed in group, "observed motor slot does not match candidate kind")
        picks = [rank([(c[b], c[3], i) for i, c in group.items()]) for b in (1, 2)]
        if slot is not None:
            for b, glob in enumerate(selected["global"]["ranks"]):
                if glob in group:
                    picks[b] = glob
        reliable = observed == picks[1] and (slot is None or selected["global"]["matches"])
        selected[scope] = {"observed": observed, "ranks": picks, "matches": reliable,
                           "sensitive": (picks[0] != picks[1]) if reliable else None}
    return by_index, selected


def readouts(path):
    evidence = {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if TAG not in line:
                continue
            check(line.count(TAG) == 1, "overlapping selector traces")
            item = json.loads(line.split(TAG, 1)[1])
            s = item["selector"]
            key = (s["tick"], s["id"])
            check(key not in evidence and s["id"] in (1, 2), "duplicate or foreign selector evidence")
            evidence[key] = item
    return evidence


def one(row, subject, data):
    key = (row["tick"], subject)
    check(key in data, "sealed decision without selector readout")
    item = data.pop(key)
    s = item["selector"]
    d = row["decision" if subject == 1 else "demonstrator"]
    check(item["phase"] == row["phase"] and item["seq"] == d["seq"] and s["frame"] == d["frame"],
          "selector phase, sequence or frame differs from sealed outcome")
    check(s["phenotype"] is not None and type(s["generation"]) is int, "missing device identity")
    offers = d["offers"]
    vals, winners = inspect(s["scores"], offers, s["global"], s["slots"])
    sites = {row["before"][name]["id"]: name for name in ("nest", "toy") if row["before"].get(name)}
    available = set(sites) & offered(d, APPROACH)
    independent = subject == 1 and row["lead"] is None and isolated(row["before"], d)
    def site(i):
        _, a, t, origin = offers[i]
        if not isinstance(origin, dict) or "ObjectSlot" not in origin or a not in (APPROACH, PLAY):
            return None
        return sites.get(t)
    counts = Counter(frames=1)
    counts["any_score_changed"] += any(c[4] != 0 for c in vals.values())
    counts["two_independent"] += independent and len(available) == 2
    for i, c in vals.items():
        if site(i):
            a = offers[i][1]
            label = site(i) + ("_approach" if a == APPROACH else "_play")
            counts[label + "_valid"] += 1
            counts[label + "_changes"] += c[4] != 0
    events = {}
    for name, w in winners.items():
        if "unknown" in w:
            counts[name + "_missing"] += 1
            continue
        if not w["matches"]:
            counts[name + "_disagrees"] += 1
            events[name] = w
            continue
        counts[name + "_verified"] += 1
        if not w["sensitive"]:
            continue
        counts[name + "_sensitive"] += 1
        pair = [site(i) for i in w["ranks"]]
        counts[name + "_site_related"] += any(pair)
        counts[name + "_independent_two_site_flip"] += (independent and len(available) == 2
                and set(pair) == {"nest", "toy"} and all(offers[i][1] == APPROACH for i in w["ranks"]))
        events[name] = dict(w, sites=pair, alternatives=[offers[i][:3] for i in w["ranks"]])
    return counts, events


def analyze(root, event_file=None):
    report = audit(root)
    check(report == read(root / "report.json"), "original panel did not reverify")
    plan = read(root / "protocol.json")
    out = []
    for index, life in enumerate(report["lives"]):
        folder = root / f"{index:03}"
        for mode in plan["design"]["modes"]:
            if "learn" in life["blocked"] and mode != "learn":
                continue
            _, rows = trace(folder, mode)
            data = readouts(folder / (mode + ".log"))
            groups = {}
            for row in rows:
                for subject, source in ((1, "decision"), (2, "demonstrator")):
                    if not row.get(source):
                        continue
                    counts, events = one(row, subject, data)
                    groups.setdefault((subject, row["phase"]), Counter()).update(counts)
                    if events and event_file:
                        event_file.write(json.dumps(dict(life=index, mode=mode, phase=row["phase"],
                            actor=subject, tick=row["tick"], seq=row[source]["seq"], events=events)) + "\n")
            check(not data, "unmatched GPU readouts")
            for (subject, phase), counts in groups.items():
                out.append(dict(life=index, mode=mode, actor=subject, phase=phase, counts=dict(counts)))
    check(out, "no observed selector dispatches")
    return dict(binary=plan["binary"], counts=out,
                scope="One-frame score sensitivity only. Actual choices use the post-context dispatch. "
                      "Includes all context channels and preserves the observed exploration state and blockage evidence.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--events", type=Path)
    args = parser.parse_args()
    if args.events:
        with args.events.open("x", encoding="utf-8") as f:
            result = analyze(args.root, f)
    else:
        result = analyze(args.root)
    print(json.dumps(result, indent=2))
