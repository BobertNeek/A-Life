"""Cross the two heat assignments and their unexposed controls on the public ridge panel.

An advance is an executed approach that closes distance. This reader never
infers a choice from attention, a successful save or a change of weights.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from analyze_environment_learning import SITES, audit, exposed, isolated, summarize, trace
from run_environment_learning import check, digest, plan, read
from run_environment_transfer import MODES, regrounded, review


def goal(phase, focus):
    """In the dark probe only the previously heated direction is scored."""
    return SITES[1 - focus if phase in ("reversed", "heat_swap") else focus]


def lesson(record):
    data = Counter(record["phases"].get("lesson", {}).get("totals", {}))
    warm = SITES[record["focus"]]
    return dict(visited_both=all(data[s + "_dwell"] for s in SITES),
                directly_relieved=data[warm + "_relief_ticks"] > 0 and data[warm + "_stress_drop"] > 0,
                peer_at_warm_site=data["witnessed_peer_at_" + warm] > 0)


def response(phase, focus, rows, data):
    check(rows and all(r["phase"] == phase and r["lead"] is None for r in rows), "wrong or guided window")
    check(summarize(rows) == data, "window differs from report")
    independent = all(isolated(r["before"], r["decision"]) for r in rows if r["decision"])
    outside = not any(exposed(rows[0]["before"], site) for site in SITES)
    moves = [e for e in data["events"] if e[1] in ("single", "choice", "entry")]
    # An earlier advance with just one option, or a prior arrival, disqualifies
    # a later approach. A choice and arrival on the same step are allowed.
    choice = moves[0] if outside and moves and moves[0][1] == "choice" else None
    target = goal(phase, focus)
    correct = bool(choice and choice[2] == target)
    arrival = data["first"]["entry"]
    entered = bool(correct and arrival and arrival[0] >= choice[0] and arrival[1] == target)
    drop = 0.0
    duration = 0
    if entered:
        # No attribution on the crossing step or on a later return visit.
        for row in rows[arrival[0] + 1:]:
            if not all(exposed(row[edge], target) for edge in ("before", "after")):
                break
            start, end = (row[edge]["learner"]["body"]["temperature_stress"] for edge in ("before", "after"))
            drop += start - end
            duration += 1
    return dict(target=target, offered_together=data["totals"].get("both_solo", 0) > 0,
                together_at_open=data["opening"] is not None, isolated=independent, outside=outside,
                survived=all(row["after"]["learner"]["alive"] for row in rows),
                first_advance=choice, first_entry=arrival, correct=correct, entered=entered,
                dwell_after_entry=duration, stress_drop_after_entry=drop,
                entered_and_relieved=phase != "extinguished" and entered and drop > 0,
                stimulated_play=data["first"]["play"])


def contrast(group, phase):
    control = "first" if phase == "immediate" else "delayed"
    four = [group[focus, exposure] for exposure in ("early", control) for focus in (0, 1)]
    a = four[:2]
    result = dict(phase=phase, control=control, indices=[r["index"] for r in four],
                  unavailable=[r["index"] for r in four if phase not in r["responses"]],
                  two_direct_lessons=all(r["lesson"]["directly_relieved"] for r in a),
                  visited_both_in_both_lessons=all(r["lesson"]["visited_both"] for r in a),
                  peer_present_in_both_lessons=all(r["lesson"]["peer_at_warm_site"] for r in a))
    if result["unavailable"]:
        return result
    windows = [r["responses"][phase] for r in four]
    available = all(r["offered_together"] for r in windows)
    paired = all(e["openings"][phase] is not None and e["openings"][phase] == n["openings"][phase]
                 for e, n in zip(a, four[2:], strict=True))
    exact = None if phase == "immediate" else all(r["exact"] for r in four)
    controlled = (available and paired and exact is not False
                  and all(r["outside"] and r["isolated"] and r["survived"] for r in windows))
    early_score = sum(r["correct"] for r in windows[:2])
    control_score = sum(r["correct"] for r in windows[2:])
    advantage = controlled and early_score == 2 and control_score < 2
    result.update(all_four_offered=available, control_openings_match=paired,
                  exact_cold_replay=exact, controlled=controlled, early=early_score, naive=control_score,
                  switched_over_control=advantage, switched_with_relief=advantage and all(
                      r["entered_and_relieved"] for r in windows[:2]))
    return result


def persistence(items):
    """Use one seed, side and teaching arm throughout. The naive control changes after sleep."""
    def seen(phase, key):
        return bool(items[phase].get(key))

    acquired = seen("immediate", "switched_with_relief")
    retained = acquired and seen("retained", "switched_with_relief")
    direction = retained and seen("extinguished", "switched_over_control")
    adaptation = direction and all(seen(p, "switched_with_relief") for p in ("reversed", "heat_swap"))
    transfer = None
    if "appearance" in items and "moved" in items:
        transfer = adaptation and all(seen(p, "switched_with_relief") for p in MODES)
    return dict(immediate_relief=acquired, repeated_after_sleep=retained,
                retained_direction_without_heat=direction, reversed_with_relief=adaptation,
                transferred_with_relief=transfer)


def assess(folder, transfer=None):
    protocol = read(folder / "protocol.json")
    design = plan("ridge")
    check(protocol["design"] == design and "disposable_decoder" not in protocol, "expected ordinary ridge design")
    if transfer:
        report = review(folder, transfer)
    else:
        report = audit(folder)
        check(report == read(folder / "report.json"), "parent report changed")
    phases = ["immediate", *design["modes"][1:], *(MODES if transfer else ())]
    return score(report, design, folder, transfer, phases, protocol["binary"])


def score(report, design, folder, transfer, phases, binary):
    groups = defaultdict(dict)
    for i, (life, spec) in enumerate(zip(report["lives"], design["specs"], strict=True)):
        check(all(life[k] == v for k, v in spec.items()), "life assignment changed")
        index = (life["focus"], life["exposure"])
        group = groups[life["seed"], life["side"], life["arm"]]
        check(index not in group, "duplicate assignment")
        row = group[index] = dict(index=i, lesson=lesson(life), blocked=life["blocked"],
                                  exact=bool(life.get("committed") and life.get("drained")
                                             and life.get("replay_differences") == []),
                                  openings={}, responses={})
        baseline = None
        for phase in phases:
            data = life["phases"].get(phase)
            if phase in life.get("excluded", {}):
                check(data is None and phase not in life["blocked"], "duplicate classification")
                row.setdefault("excluded", {})[phase] = life["excluded"][phase]
                continue
            if data is None:
                check("learn" in life["blocked"] or phase in life["blocked"], "unaccounted trial")
                continue
            root = transfer if phase in MODES else folder
            mode = "learn" if phase == "immediate" else phase
            _, samples = trace(root / f"{i:03}", mode)
            window = [r for r in samples if r["phase"] == phase]
            check(len(window) == spec["probe"], "truncated comparison")
            outcome = response(phase, life["focus"], window, data)
            if phase == "retained":
                baseline = window[0]["before"]
            elif phase != "immediate":
                check(baseline is not None, "missing comparison start")
                moved = regrounded(baseline, window[0]["before"], changed_shelter=phase in ("heat_swap", "extinguished"))
                if moved:
                    row.setdefault("excluded", {})[phase] = dict(regrounded=moved, observations=data)
                    continue
            row["openings"][phase] = data["opening"]
            row["responses"][phase] = outcome
    totals = {p: Counter() for p in phases}
    comparisons = []
    records = []
    sequences = []
    for (seed, side, arm), group in groups.items():
        panel = {}
        for phase in phases:
            item = panel[phase] = contrast(group, phase)
            comparisons.append(dict(seed=seed, side=side, arm=arm, **item))
            totals[phase]["planned"] += 1
            for index in item["unavailable"]:
                subject = next(r for r in group.values() if r["index"] == index)
                if phase in subject.get("excluded", {}):
                    totals[phase]["regrounded_probes_in_contrasts"] += 1
            totals[phase]["available"] += not item["unavailable"]
            for metric in ("all_four_offered", "controlled", "switched_over_control", "switched_with_relief"):
                totals[phase][metric] += bool(item.get(metric))
        sequences.append(dict(seed=seed, side=side, arm=arm, **persistence(panel)))
        for (focus, exposure), row in group.items():
            del row["openings"]
            records.append(dict(seed=seed, side=side, arm=arm, exposure=exposure, focus=focus, **row))
    check(len(records) == 72 and len(groups) == 12, "incomplete comparison set")
    return dict(parent=digest(folder / "report.json"), binary=binary,
                transfer=digest(transfer / "protocol.json") if transfer else None,
                totals=totals, comparisons=comparisons, sequences=sequences, lives=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--transfer", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.folder, args.transfer), allow_nan=False, sort_keys=True, indent=2))
