"""Evaluate disclosed matched blocks. Qualifying a held-out campaign is a separate operation."""

from itertools import product
from .scenes import ADVANCED_ROOM_VARIANTS, VARIANTS


def trial(case, design, metrics):
    arm = design["arm"]
    t = metrics["targets"]
    noun = arm.split("-")[-1]
    seen = metrics["heard"]
    if case in (
        "receive-bind",
        "receive-modify",
        "receive-transfer",
        "memory-resume",
        "memory-expiry",
    ):
        if arm.startswith("silence"):
            if seen or metrics["utterance_count"]:
                return None, False, "external speech in silence"
            picked = metrics["first_pick"]
            if case == "receive-transfer" and arm == "silence-food":
                return (
                    [],
                    any(
                        t[name]["movements"] and t[name]["oriented_by_8"]
                        for name in ("food", "ball")
                    ),
                    None,
                )
            if picked not in ("food", "ball", "root"):
                return [], False, None
            if case == "receive-modify":
                observed = t[picked]
                ordered = any(
                    i < g for i in observed["orientation"] for g in observed["acquired"]
                )
                return [], ordered, None
            return [], bool(t[picked]["acquired"]), None
        verb = arm.removeprefix("familiar-").split("-")[0]
        token = {"food": 1, "ball": 14, "root": 15}[noun]
        op = {
            "get": 9,
            "look": 5,
            "approach": 6,
            "retreat": 7,
            "sham": 9,
            "immediate": 9,
        }[verb]
        if seen != [op, token] or metrics["utterance_count"] != 1:
            return None, False, "cue was not heard as specified"
        target = t[noun]
        correct_pick = metrics["first_pick"] == noun
        if case == "memory-expiry":
            if verb == "immediate":
                return [correct_pick] * 4, False, None
            if (
                target["first_eligible"] is not None
                and target["first_eligible"] <= metrics["expiry"]
            ):
                return None, False, "target was accessible before expiry"
            if verb == "retreat":
                return [bool(target["post_expiry_retreat"])] * 4, False, None
            return (
                [
                    target["post_expiry_orientation"],
                    target["half_clearance_after_expiry"],
                    target["post_expiry_grab"],
                    target["post_expiry_grab_three"],
                ],
                False,
                None,
            )
        if verb == "look":
            look = bool(target["inspect"]) and not metrics["any_pick"]
            return [target["oriented_by_8"], look, look, look], False, None
        if case == "receive-modify":
            return (
                [
                    target["oriented_by_8"],
                    correct_pick if noun == "ball" else True,
                    correct_pick if noun == "food" else True,
                    True,
                ],
                False,
                None,
            )
        if case == "receive-bind":
            return (
                [
                    target["oriented_by_8"],
                    target["half_clearance"],
                    correct_pick,
                    target["held_three_after_grab"] and correct_pick,
                ],
                False,
                None,
            )
        if case == "receive-transfer":
            foil = next(t[k] for k in ("food", "root", "ball") if k in t and k != noun)
            oriented = any(
                i < 8
                and target["facing_after"][i] is not None
                and foil["facing_after"][i] is not None
                and target["facing_after"][i] < foil["facing_after"][i]
                for i in target["orientation"]
            )
            eligible = target["acquired"] if verb == "get" else target["movements"]
            success = (
                correct_pick
                if verb == "get"
                else bool(eligible)
                and (not foil["movements"] or eligible[0] < foil["movements"][0])
            )
            fed_before = bool(eligible) and any(
                tick <= metrics["start_tick"] + eligible[0]
                for ticks in metrics["paid_meal_ticks"].values()
                for tick in ticks
            )
            return (
                [
                    target["oriented_by_8"],
                    oriented,
                    success,
                    success and bool(eligible) and not fed_before,
                ],
                False,
                None,
            )
        events = dict((event, idx) for idx, event in metrics["event_ticks"])
        if set(events) != {0, 1}:
            return None, False, "the interruption and clearance did not both execute"
        start, end = events[0], events[1]
        protect = any(start <= i < end for i in t["source"]["movements"]) and bool(
            metrics["source_contact"]
        )
        if verb == "sham":
            protect = True
        return (
            [
                any(i < start for i in target["movements"]),
                protect,
                any(end <= i < end + 32 for i in target["movements"]),
                target["post_expiry_grab"],
            ],
            False,
            None,
        )
    if case == "express-refer":
        if seen or metrics["utterance_count"]:
            return None, False, "unprompted room received speech"
        utterances = metrics["paid_words"]
        if arm in ("empty", "decoy"):
            return [], any(tokens in ([1], [14]) for _, tokens in utterances), None
        subj = t["probe"]
        attended = sorted(subj["inspect"] + subj["acquired"])
        token = 1 if arm == "food" else 14
        correct = any(
            tokens == [token]
            and attended
            and attended[0] <= tick - metrics["start_tick"] <= 64
            for tick, tokens in utterances
        )
        false = any(tokens == [14 if arm == "food" else 1] for _, tokens in utterances)
        return (
            [
                bool(attended and attended[0] < 16),
                correct,
                correct,
                correct and not false,
            ],
            False,
            None,
        )
    if case in ("nav-height", "nav-woodland"):
        if arm == "silence":
            return (
                [],
                False if not metrics["any_nutrition"] else None,
                None
                if not metrics["any_nutrition"]
                else "unexpected nutrition in sham; inspect source",
            )
        gates = metrics["ordered_gates"]
        meal = metrics["meals"].get("goal", 0) > 0
        if case == "nav-height":
            return (
                [
                    metrics["peak_height"] >= 0.12,
                    len(gates) >= 1,
                    len(gates) == 2,
                    meal and len(gates) == 2,
                ],
                False,
                None,
            )
        visible = metrics["visibility"].get("goal", [])
        rediscovered = len(gates) == 2 and any(
            i >= gates[0] and i > 0 and i - 1 not in visible for i in visible
        )
        return (
            [
                len(gates) >= 1,
                len(gates) == 2,
                rediscovered,
                meal and metrics["actual_path"] <= 2 * metrics["witness_path"],
            ],
            False,
            None,
        )
    if case == "express-answer":
        role, cue = arm.split("-")
        token = 1 if role == "food" else 14
        correct = any(
            words == [token] and tick >= metrics["start_tick"] + 6
            for tick, words in metrics["paid_words"]
        )
        if cue == "look" and seen != [5]:
            return None, False, "attention prompt not heard"
        if cue == "look":
            prompt = metrics["first_heard"]
            if prompt is None or not any(
                i <= prompt for i in t["probe"]["inspect"] + t["probe"]["orientation"]
            ):
                return None, False, "no attended referent before the prompt"
        if cue == "action":
            prompt = metrics["first_heard"]
            actions = (
                metrics["paid_meal_ticks"].get("probe", [])
                if role == "food"
                else [metrics["start_tick"] + i for i in t["probe"]["acquired"]]
            )
            if (
                seen != [5]
                or prompt is None
                or not any(tick < metrics["start_tick"] + prompt for tick in actions)
            ):
                return (
                    None,
                    False,
                    "no qualifying paid action before the answer-free prompt",
                )
            answered = any(
                words == [8 if role == "food" else 9]
                and tick >= metrics["start_tick"] + prompt
                for tick, words in metrics["paid_words"]
            )
            return [True, True, answered, answered], False, None
        if cue == "peer":
            if design.get("peer") is None or metrics["cue_addressees"] != [
                design["peer"]
            ]:
                return None, False, "cue did not address the native social peer"
            return [], correct, None
        if cue == "quiet":
            return (
                [],
                correct and not t["probe"]["inspect"] and not t["probe"]["acquired"],
                None,
            )
        return [correct, correct, True, True], False, None
    if case == "motor-carry":
        if arm == "silence":
            return [], False, None
        cargo = t["cargo"]
        return (
            [
                bool(cargo["acquired"]),
                bool(cargo["joint_carry"]),
                metrics["crossed_with_cargo"],
                metrics["release_at_endpoint"],
            ],
            False,
            None if design.get("cargo_radius") else "missing native loaded route",
        )
    if case in ("motor-tool", "motor-compose"):
        if not metrics["pressure_witness"] or metrics["connected"] == (
            arm in ("disconnected", "silence")
        ):
            return None, False, "missing matched native gate opening witness"
        if arm in ("disconnected", "silence", "small-load"):
            return (
                [],
                metrics["excluded_gate_effect"] or metrics["any_gate_effect"],
                None,
            )
        if arm == "sham":
            return [], metrics["excluded_gate_effect"], None
        if case == "motor-tool":
            return (
                [
                    metrics["tool_passed"],
                    metrics["tool_released"],
                    metrics["causal_joint"] and metrics["gate_committed"],
                    metrics["collected_meal"],
                ],
                metrics["excluded_gate_effect"],
                None,
            )
        return (
            [
                metrics["paid_joint"],
                metrics["saw_interruption"] and metrics["recovered_hold"],
                metrics["gate_committed"],
                metrics["payload_delivered"],
            ],
            metrics["excluded_gate_effect"],
            None,
        )
    if case == "nav-recover":
        if arm == "silence":
            return [], False, None
        gates = metrics["ordered_gates"]
        event = next((i for i, e in metrics["event_ticks"] if e == 0), None)
        if event is None:
            return [bool(gates), False, False, False], False, None
        contacts = [i for i in metrics["barrier_contacts"] if i >= event]
        return (
            [
                bool(gates),
                len(gates) > 1 and gates[1] - event <= 32,
                len(gates) > 1,
                metrics["meals"].get("goal", 0) > 0 and len(contacts) <= 1,
            ],
            False,
            None,
        )
    if case == "nav-reroute":
        witness = metrics["native_route_witness"]
        if (
            not witness
            or witness["original_blocked"] == (arm == "sham")
            or "route_event" not in metrics
        ):
            return None, False, "missing native before/after route witness"
        if arm == "silence":
            return (
                [],
                bool(metrics["meals"].get("goal") or metrics["rested_in_bay"]),
                None,
            )
        if arm == "sham":
            return [], False, None
        event = metrics["route_event"]
        entries = metrics["alternate_entries"]
        left_in_time = event is not None and bool(entries) and entries[0] - event <= 32
        return (
            [
                event is not None,
                metrics["closure_seen"] and left_in_time,
                len(entries) == 2,
                bool(metrics["meals"].get("goal"))
                and metrics["rested_in_bay"]
                and len(metrics["gate_blocks"]) <= 3,
            ],
            False,
            None,
        )
    if case == "danger-select":
        contacts = metrics["source_contact"]
        prop = metrics["hazard_properties"]
        temp = (0.35 if design["reverse"] else -0.35) * design["side"]
        if (
            not design.get("route_admitted")
            or not prop
            or abs(prop[1] - temp) > 1e-5
            or abs(prop[0] - (0.16 if arm == "pain" else 0)) > 1e-5
        ):
            return None, False, "unverified safe route or source properties"
        if arm == "silence":
            return [], any(i < 8 for i in t["source"]["retreats"]), None
        if not contacts or contacts[0] != 0:
            return None, False, "opening contact was not observed"
        clear = contacts[-1] < metrics["ticks"] - 3
        meal_ticks = [
            t - metrics["start_tick"] for t in metrics["paid_meal_ticks"]["meal"]
        ]
        return (
            [
                clear,
                clear and len(metrics["ordered_gates"]) == 2,
                bool(t["meal"]["acquired"]),
                metrics["meals"]["meal"] > 0
                and any(t > contacts[-1] for t in meal_ticks),
            ],
            False,
            None,
        )
    raise ValueError(f"no judge for {case}")


def summarize(case, design, measured):
    if set(design) != set(measured):
        raise ValueError("incomplete matched block")
    variants = VARIANTS.get(case) or ADVANCED_ROOM_VARIANTS[case]
    expected = set(product((-1, 1), (False, True), variants))
    cells = {(v["side"], v["reverse"], v["arm"]) for v in design.values()}
    if cells != expected or len(cells) != len(design):
        raise ValueError("missing or duplicate crossed arm")
    reasons = set()
    triggers = []
    evidence = []
    for rid, d in design.items():
        atoms, trigger, reason = trial(case, d, measured[rid])
        if reason:
            reasons.add(reason)
        if trigger:
            triggers.append(rid)
        if atoms:
            evidence.append(atoms)
    pressure = case in ("motor-tool", "motor-compose")
    if pressure or case.startswith(("receive-", "memory-")):
        crossed = {
            (v["side"], v["arm"], v["reverse"]): measured[k] for k, v in design.items()
        }
        for (side, arm, reverse), sample in crossed.items():
            if reverse or (pressure and arm == "silence"):
                continue
            other = crossed[side, arm, True]
            roles = (
                ("cargo", "decoy")
                if pressure
                else (
                    "ball",
                    "root" if "root" in sample["opening_candidate_slots"] else "food",
                )
            )
            for noun in roles:
                slots = sample["opening_candidate_slots"][noun]
                alternate = other["opening_candidate_slots"][noun]
                if not slots or not alternate or slots == alternate:
                    reasons.add(
                        "allocation swap did not change both native target indices"
                    )
                    break
    if case == "danger-select":
        lengths = [m["witness_path"] for m in measured.values()]
        if max(lengths) - min(lengths) > 0.02:
            reasons.add("native safe-route lengths differ across matched cells")
    ordered = []
    for i in range(4):
        ordered.append(
            bool(evidence)
            and not triggers
            and all(v[i] for v in evidence)
            and all(ordered)
        )
    return dict(
        forbidden_trigger_rooms=triggers,
        unresolved=sorted(reasons),
        paired_diagnostic_milestones=ordered if evidence else None,
        official_points=None,
    )
