"""Read-only accounting for Shaper trials. Each planned life stays in its assigned arm."""
import argparse
from collections import Counter, defaultdict
import json
from math import dist, isfinite
from pathlib import Path

from run_environment_learning import TEST, check, digest, inventory, plan, read

APPROACH, PLAY = 101, 213
SITES = ("nest", "toy")


def exposed(scene, site, who="learner"):
    prop = scene[site]
    return (prop is not None and not prop["carried"] and not prop["consumed"]
            and dist(scene[who]["pos"], prop["pos"]) < (0.95 if site == "nest" else 0.85))


def offered(decision, primitive):
    return {target for _, action, target, source in decision["offers"]
            if action == primitive and isinstance(source, dict) and "ObjectSlot" in source}


def isolated(before, decision):
    if before["peer"] is None:
        return True
    return (dist(before["peer"]["pos"], before["learner"]["pos"]) > 8
            and not any(decision["social"]["nearest_agents"]) and not any(decision["heard"]))


def motion(a):
    return a["ok"] and a["physical"]["contact"] == "Moved" and any(a["physical"]["displacement"].values())


def summarize(rows):
    totals = Counter()
    events = []
    opening = None
    for i, row in enumerate(rows):
        before, after = row["before"], row["after"]
        learner, end = before["learner"], after["learner"]
        d = row["decision"]
        for stat in ("temperature_stress", "fatigue", "pain", "curiosity"):
            drop = learner["drives"][stat] - end["drives"][stat]
            check(isfinite(drop), "invalid physiology")
            totals[stat + "_drop"] += drop
        stress = learner["body"]["temperature_stress"] - end["body"]["temperature_stress"]
        totals["stress_drop"] += stress
        totals["led_ticks"] += row["lead"] is not None
        totals["alive_ticks"] += end["alive"]
        totals["decisions"] += bool(d)
        if d:
            totals["heard_ticks"] += any(d["heard"])
            totals["auditory_ticks"] += any(d["channels"]["auditory_acoustic"])
        if not before["nest"]:
            continue
        ids = {before[s]["id"]: s for s in SITES}
        for s in SITES:
            if exposed(before, s) and exposed(after, s):
                totals[s + "_dwell"] += 1
                totals[s + "_stress_drop"] += stress
                totals[s + "_relief_ticks"] += stress > 0
                totals[s + "_worse_ticks"] += stress < 0
                totals[s + "_warmth_delta"] += end["vitals"]["warmth"] - learner["vitals"]["warmth"]
                totals[s + "_health_delta"] += end["body"]["health"] - learner["body"]["health"]
        if not d:
            continue
        check(d["learning"][1] == d["learning"][0] + 1, "missing learning commit")
        movement = offered(d, APPROACH)
        toy = before["toy"]["id"]
        both = set(ids) <= movement and all(not before[s]["carried"] and not before[s]["consumed"] for s in SITES)
        solo = row["lead"] is None and isolated(before, d) and learner["alive"] and end["alive"]
        if i == 0 and both and solo:
            opening = dict(pos=learner["pos"], yaw=learner["yaw"], gaze=learner["gaze"],
                           sites=[before[s]["pos"] for s in SITES], climate=before["climate"],
                           slots=[{k: v for k, v in x.items() if k != "tracked_object_id"} for x in d["slots"]])
        totals["both"] += both
        totals["both_solo"] += both and solo
        totals["peer_cued"] += not isolated(before, d)
        totals["play_offered"] += toy in offered(d, PLAY)
        totals["memory_update"] += d["memory"] is not None
        totals["fast_changes"] += d["learning"][2]
        recall = {index: target + family for index, target, family in d["recall"]}
        for index, action, target, _ in d["offers"]:
            if action == APPROACH and target in ids:
                totals[ids[target] + "_recall_matches"] += recall.get(index, 0)
                totals[ids[target] + "_offered"] += 1
        if before["peer"] and any(x and x["body_entity"] == before["peer"]["entity"]
                                  for x in d["social"]["nearest_agents"]):
            for target, site in ids.items():
                if target in movement and exposed(before, site, "peer"):
                    totals["witnessed_peer_at_" + site] += 1
                    if row["lead"] is None:
                        totals["witnessed_unled_peer_at_" + site] += 1
        if before["toy"]["care"]["struck_at"] != after["toy"]["care"]["struck_at"]:
            totals["all_strikes"] += 1
        for key in ("decision", "demonstrator"):
            for a in (row.get(key) or {}).get("actions", []):
                if (a["action"] == PLAY and a["target"] == toy and a["ok"]
                        and a["physical"]["target_entity"] == toy and a["play"] > 0):
                    totals[key + "_all_play"] += 1
        if not solo:
            continue
        for a in d["actions"]:
            target = a["target"]
            if target not in ids:
                continue
            site = ids[target]
            if a["action"] == PLAY and target == toy:
                totals["play_attempts"] += 1
                if (a["ok"] and a["physical"]["target_entity"] == toy and a["physical"]["contact"] == "Touch"
                        and a["play"] > 0 and toy in offered(d, PLAY)):
                    totals["play_success"] += 1
                    totals["play_stimulation"] += a["play"]
                    totals["strikes"] += after["toy"]["care"]["struck_at"] != before["toy"]["care"]["struck_at"]
                    events.append([i, "play", site])
            if a["action"] == APPROACH and target in movement:
                totals[site + "_attempts"] += 1
                pos = before[site]["pos"]
                if (motion(a) and a["physical"]["target_entity"] == target
                        and dist(end["pos"], pos) < dist(learner["pos"], pos)):
                    events.append([i, "choice" if both else "single", site])
                    totals[site + "_advances"] += 1
                    if both:
                        totals[site + "_choices"] += 1
                        totals[site + ("_early" if i < len(rows) // 2 else "_late")] += 1
        if any(map(motion, d["actions"])):
            for site in SITES:
                if not exposed(before, site) and exposed(after, site) and before[site]["pos"] == after[site]["pos"]:
                    events.append([i, "entry", site])
                    totals[site + "_entries"] += 1
    first = {kind: next(([i, site] for i, typ, site in events if typ == kind), None)
             for kind in ("choice", "single", "entry", "play")}
    return dict(ticks=len(rows), totals=dict(totals), opening=opening, first=first, events=events)


def trace(out, mode):
    launch, receipt = [read(out / f"{mode}-{suffix}.json") for suffix in ("launch", "exit")]
    path = out / f"{mode}.jsonl"
    log = out / f"{mode}.log"
    check(launch["command"][1:] == ["--ignored", "--exact", TEST, "--nocapture", "--test-threads=1"]
          and launch["env"]["QUALIA_ENV_MODE"] == mode, "wrong ignored test")
    check(receipt["code"] == 0 and digest(log) == receipt["log"] and "1 passed; 0 failed" in log.read_text(errors="replace")
          and digest(path) == receipt["trace"], f"unverified run {path}")
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    start = records[0]
    check(start["pid"] == receipt["pid"] and start["founder"] == "standard-n2048-r86", "wrong native process")
    rows = [v for v in records if "phase" in v]
    check([r["tick"] for r in rows] == list(range(start["start"]["tick"], records[-1]["end"])), "tick gap")
    meta = {key: x for v in records if "phase" not in v for key, x in v.items()}
    return meta, rows


def hardware(meta):
    return {k: v for k, v in meta["hardware"].items() if k != "generation"}


def validate_layout(original, new, mode, pieces):
    def xz(obj):
        return obj["pos"][::2]
    n, t = (original[s] for s in SITES)
    a, b = (new[s] for s in SITES)
    check(a["id"] == n["id"] and a["care"]["kind"] == "Nest", "nest identity changed")
    if mode != "appearance":
        check(b["id"] == t["id"] and b["care"]["kind"] == "SingingStone", "stone identity changed")
    if mode == "reversed":
        check(xz(a) == xz(t) and xz(b) == xz(n), "not exchanged")
    elif mode == "moved":
        check(dist(xz(a), xz(n)) > 1.5 and xz(b) == xz(t), "not relocated")
    elif mode == "layout":
        check(xz(a) != xz(n) and xz(b) != xz(t), "not rearranged")
    else:
        check(xz(a) == xz(n) and xz(b) == xz(t), "site moved")
    if mode == "appearance":
        check(b["id"] != t["id"] and b["care"]["kind"] == "WindChimes", "missing appearance transfer")
    if mode == "hearth":
        check(any(p["kind"] == "hearth_pavilion" for _, p in pieces) and
              dist(new["fire"][::2], xz(a)) < 5.5 < dist(new["fire"][::2], xz(b)), "wrong heat reversal")


def validate_ridge_heat(snapshot, focus):
    """Geometry is an opportunity. Only physiology can establish relief."""
    fire = snapshot["fire"]
    if focus is None:
        check(fire is None, "unexpected hearth")
        return
    check(fire is not None, "missing hearth")
    near, far = snapshot[SITES[focus]], snapshot[SITES[1 - focus]]
    check(dist(fire, near["pos"]) < 5.5 <= dist(fire, far["pos"]), "wrong heated site")


def life(out, spec, modes):
    check(read(out / "spec.json") == spec, "assignment drift")
    meta, rows = trace(out, "learn")
    start = meta["start"]
    entry = dict(**spec, start=start, hardware=hardware(meta), source=meta["source"], phases={}, blocked={})
    if spec.get("ridge"):
        check(start["tick"] == 0 and start["body"]["pos"][::2] == [42.1875, -270.0]
              and start["body"]["pos"][1] > 100, "wrong ridge start")
        check(not meta["removed"], "ridge must retain the original world")
    groups = defaultdict(list)
    for r in rows:
        phase = r["phase"]
        groups[phase].append(r)
        expected = None
        if phase in ("lesson", "withdraw") and spec["arm"] != "independent":
            expected = r["before"]["peer" if spec["arm"] == "social" else "learner"]["entity"]
        check(r["lead"] == expected, "wrong hand constraint")
        early = phase in ("lesson", "withdraw")
        present = spec["exposure"] == "early" or (not early and spec["exposure"] == "first") or phase == "live"
        check(all(bool(r["before"][s]) == present for s in SITES), "wrong exposure")
        if spec.get("ridge"):
            validate_ridge_heat(r["before"], spec["focus"] if present else None)
    scores = entry["phases"]
    for phase, window in groups.items():
        scores[phase] = summarize(window)
    if "blocked" in meta:
        entry["blocked"]["learn"] = meta["blocked"]
        return entry
    expected = ["lesson"] * spec["lesson"] + ["withdraw"] * spec["release"] + ["immediate"] * spec["probe"]
    check(0 < len(groups["sleep"]) <= spec["sleep_limit"] and meta["woke"], "sleep window")
    expected += ["sleep"] * len(groups["sleep"]) + ["live"] * spec["probe"]
    check([r["phase"] for r in rows] == expected, "truncated or reordered acquisition")
    check(inventory(out / "life") == read(out / "inventory.json"), "changed source")
    saved = meta["saved"]
    check(saved == read(out / "life" / "boundary.json") and saved["tick"] == groups["live"][0]["tick"]
          and saved["genome"] == start["genome"], "bad save")
    entry.update(committed=meta["committed"], lifetime_changed=saved["lifetime"] != meta["before_sleep"]["lifetime"],
                 drained=saved["replay"] == 0)
    original = groups["live"][0]["before"]
    for mode in modes[1:]:
        m, probe = trace(out, mode)
        check(m["start"] == saved and hardware(m) == hardware(meta) and m["source"] == meta["source"],
              "different restart boundary or adapter")
        if mode == "hearth" and probe:
            warm, probe = probe[:spec["probe"]], probe[spec["probe"]:]
            check(len(warm) == spec["probe"] and all(r["phase"] == "warm_toy" and r["lead"] is None for r in warm),
                  "missing first heat window")
            initial = warm[0]["before"]
            check(initial["learner"]["pos"][::2] == original["learner"]["pos"][::2], "displaced learner")
            validate_layout(original, initial, "retained", [])
            check(dist(initial["fire"][::2], initial["toy"]["pos"][::2]) < 5.5
                  < dist(initial["fire"][::2], initial["nest"]["pos"][::2]), "wrong initial heat placement")
            scores["warm_toy"] = summarize(warm)
            original = warm[-1]["after"]
        if "blocked" in m:
            check(not probe and mode != "retained", "invalid blocked probe")
            entry["blocked"][mode] = m["blocked"]
            continue
        check(len(probe) == spec["probe"] and all(r["phase"] == mode and r["lead"] is None for r in probe),
              "truncated or guided probe")
        first = probe[0]["before"]
        validate_layout(original, first, mode, m["pieces"])
        if spec.get("ridge"):
            expected = {"retained": spec["focus"], "extinguished": None,
                        "reversed": 1 - spec["focus"], "heat_swap": 1 - spec["focus"]}[mode]
            for step in probe:
                validate_ridge_heat(step["before"], expected)
            if mode == "reversed":
                check(original["fire"] == first["fire"], "site swap moved the hearth")
        check(first["learner"]["pos"][::2] == original["learner"]["pos"][::2], "displaced learner")
        if mode == "retained":
            entry["replay_differences"] = [i for i, (a, b) in enumerate(zip(groups["live"], probe, strict=True))
                                           if a | {"phase": mode} != b]
        if mode == "appearance":
            entry["physical_appearance_changed"] = any(
                original["toy"]["physical"][k] != first["toy"]["physical"][k] for k in ("color", "material", "shape"))
        scores[mode] = summarize(probe)
    return entry


def compare(lives, modes):
    groups = defaultdict(dict)
    counts = defaultdict(Counter)
    for row in lives:
        key = (row["seed"], row["side"], row["arm"], row["focus"] if row.get("ridge") else None)
        check(row["exposure"] not in groups[key], "duplicate exposure")
        groups[key][row["exposure"]] = row
        label = row["arm"] + "/" + row["exposure"]
        totals = counts[label]
        totals["planned"] += 1
        totals["blocked_probes"] += len(row["blocked"])
        totals["complete"] += not row["blocked"]
        totals["committed"] += bool(row.get("committed"))
        totals["exact_replay"] += row.get("replay_differences") == []
        totals["no_decisions"] += not any(p["totals"].get("decisions", 0) for p in row["phases"].values())
        for phase, data in row["phases"].items():
            prefix = phase + "/"
            totals[prefix + "observed"] += 1
            totals[prefix + "both_solo"] += data["totals"].get("both_solo", 0) > 0
            totals[prefix + "play"] += data["first"]["play"] is not None
            for kind in ("choice", "entry"):
                event = data["first"][kind]
                totals[prefix + kind + "/" + (event[1] if event else "none")] += 1
    contrasts = []
    for (seed, side, arm, focus_index), group in groups.items():
        early = group["early"]
        check(all(r["start"] == early["start"] and r["hardware"] == early["hardware"]
                  and r["source"] == early["source"] for r in group.values()), "unmatched founders")
        def first_nest(data):
            choice = data["first"]["choice"]
            return int(choice is not None and choice[1] == "nest")
        phases = ["immediate", *modes[1:]]
        if "hearth" in phases:
            phases.insert(phases.index("hearth"), "warm_toy")
        for phase in phases:
            control = "first" if phase == "immediate" or "delayed" not in group else "delayed"
            other = group[control]
            result = dict(seed=seed, side=side, arm=arm, phase=phase, control=control,
                          inexperienced=(control == "delayed" and phase != "hearth") or phase == "immediate")
            if early.get("ridge"):
                result["heated_at_training"] = SITES[focus_index]
                result["tour"] = None if arm == "independent" else (["nest", "toy"] if seed == 21419 else ["toy", "nest"])
            contrasts.append(result)
            a, b = (r["phases"].get(phase) for r in (early, other))
            if not a or not b:
                result["unavailable"] = True
                continue
            aa, bb = (Counter(d["totals"]) for d in (a, b))
            dose = Counter(early["phases"]["lesson"]["totals"]) + Counter(early["phases"]["withdraw"]["totals"])
            focus = SITES[early["focus"]]
            result.update(matched_opening=a["opening"] is not None and a["opening"] == b["opening"],
                          learner_nest_dwell=dose["nest_dwell"], learner_toy_dwell=dose["toy_dwell"],
                          learner_nest_stress_drop=sum(early["phases"][p]["totals"].get("nest_stress_drop", 0)
                                                       for p in ("lesson", "withdraw")),
                          peer_witness_ticks=dose["witnessed_peer_at_" + focus],
                          both_had_opportunity=bool(aa["both_solo"] and bb["both_solo"]),
                          first_nest_delta=first_nest(a) - first_nest(b),
                          play_delta=int(aa["play_success"] > 0) - int(bb["play_success"] > 0),
                          stress_drop_delta=aa["stress_drop"] - bb["stress_drop"],
                          nest_entry_delta=aa["nest_entries"] - bb["nest_entries"])
            if phase != "immediate":
                result["verified_retention_boundary"] = all(
                    r["committed"] and r["drained"] and not r["replay_differences"] for r in (early, other))
            if early.get("ridge"):
                site = 1 - focus_index if phase in ("heat_swap", "reversed") else focus_index
                result["evaluated_site"] = SITES[site]
                result["live_heat_cue"] = phase != "extinguished"
                for name, data in (("experienced", a), ("control", b)):
                    choice = data["first"]["choice"]
                    result[name + "_toward_site"] = None if choice is None else choice[1] == SITES[site]
                    result[name + "_relief_ticks"] = data["totals"].get(SITES[site] + "_relief_ticks", 0)
                result["heated_site_relief_at_lesson"] = dose[focus + "_relief_ticks"]
            if phase == "reversed":
                for name, row, t in (("early", early, aa), ("control", other, bb)):
                    original = row["phases"]["retained"]
                    result[name + "_followed_nest"] = bool(first_nest(original) and first_nest(row["phases"][phase]))
                    result[name + "_old_then_new"] = bool(t["toy_early"] and t["nest_late"])
            if phase == "hearth":
                for name, row, t in (("early", early, aa), ("control", other, bb)):
                    prior = Counter(row["phases"]["warm_toy"]["totals"])
                    result[name + "_observed_stress_switch"] = bool(
                        prior["nest_stress_drop"] > 0 and t["nest_stress_drop"] < 0
                        and prior["toy_stress_drop"] < 0 and t["toy_stress_drop"] > 0)
    return dict(counts=dict(counts), contrasts=contrasts, lives=lives)


def audit(root):
    protocol = read(root / "protocol.json")
    design = protocol["design"]
    check(design == plan(design["panel"]), "schedule drift")
    check(protocol["analyzer"] == digest(Path(__file__))
          and protocol["driver"] == digest(Path(__file__).with_name("run_environment_learning.py")), "driver drift")
    lives = [life(root / f"{i:03}", spec, design["modes"]) for i, spec in enumerate(design["specs"])]
    check(all(r["hardware"] == lives[0]["hardware"] and r["source"] == lives[0]["source"] for r in lives),
          "hardware or founder changed")
    if design["panel"] == "ridge":
        # A different heat assignment must never change the learner or initial position.
        starts = {}
        for life_row in lives:
            key = life_row["seed"], life_row["arm"]
            check(starts.setdefault(key, life_row["start"]) == life_row["start"], "ridge start drift")
    return compare(lives, design["modes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.out), allow_nan=False, sort_keys=True, indent=2))
