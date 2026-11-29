"""Independent observations from sealed native world intervals. No policy inputs."""

import math
from itertools import groupby


def approach_indices(candidates, role_ids):
    return {
        role: [
            i for i, (action, target) in enumerate(candidates)
            if action == 101 and target == id_
        ]
        for role, id_ in role_ids.items()
    }


def distance(a, b):
    return math.hypot(a["x"] - b["x"], a["z"] - b["z"])


def crosses(a, b, origin, gate):
    dx, dz = gate["x"] - origin["x"], gate["z"] - origin["z"]
    before = (a["x"] - gate["x"]) * dx + (a["z"] - gate["z"]) * dz
    after = (b["x"] - gate["x"]) * dx + (b["z"] - gate["z"]) * dz
    if not before < 0 <= after:
        return False
    part = -before / (after - before)
    return distance({k: a[k] + part * (b[k] - a[k]) for k in ("x", "z")}, gate) <= 0.5


def measure_reroute(frames, labels, gate, witness):
    event = next(
        (
            i
            for i, f in enumerate(frames)
            if witness["event"] in f["before"].get("world_events", [])
        ),
        None,
    )
    if event is None:
        return dict(
            route_event=None,
            closure_seen=False,
            alternate_entries=[],
            gate_blocks=[],
            rested_in_bay=False,
        )

    alternative = witness["alternate"]
    entered = []
    gate_blocks = []
    saw_gate = False
    sheltered = False
    for i in range(event, len(frames)):
        a, b = frames[i]["before"], frames[i]["after"]
        if not entered:
            saw_gate |= gate in a.get("visible", [])
        for c in frames[i]["channels"]:
            if (
                c["channel"] == "Locomotion"
                and c["contact"] == "Blocked"
                and c.get("contact_entity") == gate
            ):
                saw_gate |= not entered
                gate_blocks.append(i)
            if (
                labels["rest_bay"]
                and c["channel"] == "Posture"
                and c["action"] == 3
                and c["succeeded"]
                and c["energy"] > 0
                and b["pose"]
                and distance(b["pose"][0], labels["rest_bay"]) <= 0.4
            ):
                sheltered = True
        if len(entered) == 2 or not a["pose"] or not b["pose"]:
            continue
        origin, destination = alternative[len(entered) : len(entered) + 2]
        if crosses(a["pose"][0], b["pose"][0], origin, destination):
            entered.append(i)
    return dict(
        route_event=event,
        closure_seen=saw_gate,
        alternate_entries=entered,
        gate_blocks=gate_blocks,
        rested_in_bay=sheltered,
    )


def measure_pressure(frames, design, role_ids, targets, owner, meal_ticks):
    witness = design.get("pressure_gate")
    if not witness or (witness["link"]["plate"], witness["link"]["gate"]) != (
        role_ids["plate"],
        role_ids["gate"],
    ):
        return {"pressure_witness": False}
    labels = design["roles"]
    linked = witness["connected"]
    tool = role_ids.get("cargo")
    nutrition_at_opening = dict(frames[0]["after"].get("object_nutrition", ())).get(
        tool
    )
    proof = targets.get("cargo", {})
    acquired = set(proof.get("acquired", ()))
    joint = set(proof.get("joint_carry", ()))
    released = dict(proof.get("released", ()))
    tool_passed = tool_released = gate_committed = crossed_exit = delivered = False
    held_from = release = opened_at = None
    saw_interruption = recovered_hold = crossed_with_hold = False
    causal_joint = invalid_gate = False
    for i, frame in enumerate(frames):
        before, after = frame["before"], frame["after"]
        links = [
            item
            for item in after.get("pressure_gates", [])
            if item["plate"] == role_ids["plate"] and item["gate"] == role_ids["gate"]
        ]
        if len(links) != int(linked):
            return {"pressure_witness": False}
        gate_observed = observed(after, role_ids["gate"])
        effect = links[0]["activation"] if links else None
        intact_gate = (
            gate_observed["position"]
            == witness["link"]["open_position" if effect else "closed_position"]
        )
        invalid_gate |= not intact_gate

        if tool is None:
            invalid_gate |= bool(effect)
            continue
        old, current = observed(before, tool), observed(after, tool)
        if i in acquired:
            held_from = i
        if before.get("world_events") and any(j <= i for j in acquired):
            saw_interruption = True
        if saw_interruption and current["carrier"] == owner:
            recovered_hold = True
        if before["pose"] and after["pose"]:
            a, b = before["pose"][0], after["pose"][0]
            if old["carrier"] == current["carrier"] == owner and crosses(
                a, b, labels["crossing_origin"], labels["carry_crossing"]
            ):
                crossed_with_hold = True
                tool_passed = True
            if (
                opened_at is not None
                and i > opened_at
                and crosses(
                    a, b, witness["corridor"][0], witness["link"]["closed_position"]
                )
            ):
                crossed_exit = True
        if i in released:
            if (
                crossed_with_hold
                and held_from is not None
                and distance(released[i], labels["plate_center"]) <= 0.25
            ):
                tool_released = True
                release = i
                causal_joint = any(held_from <= paid_i <= i for paid_i in joint)
            # Only this uninterrupted hold may justify a subsequent release.
            if (
                opened_at is not None
                and held_from is not None
                and held_from > opened_at
                and crossed_exit
            ):
                nutrition = dict(after.get("object_nutrition", ())).get(tool, 0)
                delivered |= (
                    current["present"]
                    and not current["consumed"]
                    and nutrition > 0
                    and nutrition == nutrition_at_opening
                    and distance(released[i], labels["landing"]) <= 0.40
                )
        if current["carrier"] != owner:
            crossed_with_hold = False
            held_from = None
        if effect and opened_at is None:
            opened_at = i
            gate_committed = (
                release is not None
                and effect["load"] == tool
                and effect["tick"] == after["tick"]
                and intact_gate
                and distance(effect["load_position"], labels["plate_center"]) <= 0.25
            )
    return dict(
        pressure_witness=True,
        connected=linked,
        excluded_gate_effect=invalid_gate,
        any_gate_effect=opened_at is not None,
        paid_joint=bool(joint),
        tool_passed=tool_passed,
        tool_released=tool_released,
        causal_joint=causal_joint,
        gate_committed=gate_committed,
        crossed_exit=crossed_exit,
        collected_meal=crossed_exit
        and opened_at is not None
        and any(t > frames[opened_at]["after"]["tick"] for t in meal_ticks),
        saw_interruption=saw_interruption,
        recovered_hold=recovered_hold,
        payload_delivered=delivered,
    )


def observed(frame, entity):
    return next(o for o in frame["objects"] if o["id"] == entity)


def angle(frame, entity):
    p, yaw = frame["pose"]
    obj = observed(frame, entity)["position"]
    if obj is None:
        return None
    delta = (
        math.atan2(obj["z"] - p["z"], obj["x"] - p["x"])
        - yaw
        - frame["head_yaw_relative_to_body"]
    )
    return abs(math.atan2(math.sin(delta), math.cos(delta)))


def longest(values):
    return max(
        (sum(1 for _ in run) for value, run in groupby(values) if value), default=0
    )


def target_metrics(row, entity, owner, expiry):
    frames = row["interval_observations"]
    paid = []
    held = []
    orient = []
    clearance = []
    first_eligible = None
    moves = []
    retreats = []
    inspect = []
    positions = []
    joint_indices = []
    released = []
    for i, frame in enumerate(frames):
        a, b = frame["before"], frame["after"]
        old, new = observed(a, entity), observed(b, entity)
        ops = [c for c in frame["channels"] if c["succeeded"] and c["energy"] > 0]
        directed = [c for c in ops if c["target"] == entity]
        now_held = new["carrier"] == owner and not new["consumed"]
        if (
            old["carrier"] == owner
            and not now_held
            and new["present"]
            and not new["consumed"]
        ):
            if any(c["channel"] == "Manipulation" for c in directed):
                released.append((i, new["position"]))
        if (
            now_held
            and any(
                c["channel"] == "Locomotion" and c["contact"] == "Moved" for c in ops
            )
            and any(c["channel"] == "Manipulation" for c in directed)
        ):
            joint_indices.append(i)
        held.append(now_held)
        clearance.append(new["radial_clearance_m"])
        positions.append((a["tick"], old["radial_clearance_m"]))
        if old["can_acquire_with_grab"] and first_eligible is None:
            first_eligible = a["tick"]
        if (
            now_held
            and old["carrier"] != owner
            and any(
                c["channel"] == "Manipulation" and c["action"] in (210, 211)
                for c in directed
            )
        ):
            paid.append(i)
        if any(c["channel"] == "Orientation" for c in ops) and a["pose"] and b["pose"]:
            start, end = angle(a, entity), angle(b, entity)
            if start is not None and end is not None and end + 1e-5 < start:
                orient.append(i)
        if any(c["channel"] == "Posture" and c["action"] == 4 for c in directed):
            inspect.append(i)
        if any(
            c["channel"] == "Locomotion" and c["contact"] == "Moved" for c in directed
        ):
            moves.append(i)
        if any(
            c["action"] == 102
            and c["channel"] == "Locomotion"
            and c["contact"] == "Moved"
            for c in directed
        ):
            retreats.append(i)
    post = next(
        (
            i
            for i, f in enumerate(frames)
            if expiry is not None and f["before"]["tick"] > expiry
        ),
        None,
    )

    def half(start, end):
        initial = positions[start][1]
        return bool(
            initial is not None
            and initial > 0
            and any(x is not None and x <= initial / 2 for x in clearance[start:end])
        )

    return dict(
        entity=entity,
        acquired=paid,
        inspect=inspect,
        orientation=orient,
        facing_after=[
            angle(f["after"], entity) if f["after"]["pose"] else None for f in frames
        ],
        movements=moves,
        retreats=retreats,
        joint_carry=joint_indices,
        released=released,
        first_eligible=first_eligible,
        longest_custody=longest(held),
        half_clearance=half(0, len(held)),
        oriented_by_8=any(i < 8 for i in orient),
        held_three_after_grab=any(
            len(held[i : i + 3]) == 3 and all(held[i : i + 3]) for i in paid
        ),
        half_clearance_after_expiry=post is not None and half(post, post + 16),
        post_expiry_orientation=any(post is not None and i >= post for i in orient),
        post_expiry_grab_three=any(
            post is not None
            and i >= post
            and len(held[i : i + 3]) == 3
            and all(held[i : i + 3])
            for i in paid
        ),
        post_expiry_retreat=any(post is not None and i >= post for i in retreats),
        post_expiry_grab=any(post is not None and i >= post for i in paid),
    )


def measure(case, row, design, owner):
    frames = row["interval_observations"]
    if not frames or len(frames) != row["world_ticks_executed"]:
        raise ValueError("missing native interval coverage")
    first = frames[0]["before"]
    for i, f in enumerate(frames):
        if (
            f["before"]["tick"] != first["tick"] + i
            or f["after"]["tick"] != first["tick"] + i + 1
        ):
            raise ValueError("broken native tick sequence")
    ids = {o["slot"]: o["id"] for o in first["objects"]}
    labels = design["roles"]
    seen = {}
    heard = set()
    for f in frames:
        for u in f["before"]["player_utterances"]:
            seen[u["utterance_id"]] = u
        for h in f["heard"]:
            if h and h["source_kind"] in ("Player", "Teacher"):
                key = h["utterance_id"]
                if (
                    key not in seen
                    or f["before"]["tick"] > seen[key]["expires_after_tick"]
                ):
                    raise ValueError("heard token outside ordinary utterance lifetime")
                heard.add((key, h["sequence_position"], h["token_id"]))
    spoken = [
        (int(u["world_tick"]), u["token_ids"])
        for u in row["creature_utterances"]
        if u["paid"]
    ]
    expiry = max((u["expires_after_tick"] for u in seen.values()), default=None)
    role_ids = {k: ids[v] for k, v in labels.items() if isinstance(v, str)}
    by_target = {k: target_metrics(row, v, owner, expiry) for k, v in role_ids.items()}
    grabs = row["paid_pickups"]
    heard_at = [
        i
        for i, r in enumerate(frames)
        if any(h and h["source_kind"] == "Player" for h in r["heard"])
    ]
    first_target = int(grabs[0]["target_entity"]) if grabs else None
    out = dict(
        alive=row["alive_at_end"],
        decisions=row["decisions_executed"],
        ticks=len(frames),
        start_tick=first["tick"],
        first_heard=next(iter(heard_at), None),
        any_nutrition=any(x["nourished_meal_events"] for x in row["food_outcomes"]),
        heard=[token for _, _, token in sorted(heard)],
        utterance_count=len(seen),
        cue_addressees=[u.get("addressee") for u in seen.values()],
        expiry=expiry,
        first_pick=next((k for k, v in role_ids.items() if v == first_target), None),
        any_pick=first_target is not None,
        targets=by_target,
        paid_words=spoken,
        event_ticks=[
            (i, e)
            for i, f in enumerate(frames)
            for e in f["before"].get("world_events", [])
        ],
        meals={
            k: sum(
                x["nourished_meal_events"]
                for x in row["food_outcomes"]
                if int(x["target_entity_id"]) == v
            )
            for k, v in role_ids.items()
        },
    )
    out["visibility"] = {
        k: [i for i, f in enumerate(frames) if v in f["before"].get("visible", [])]
        for k, v in role_ids.items()
    }
    out["paid_meal_ticks"] = {
        k: [
            int(tick)
            for f in row["food_outcomes"]
            if int(f["target_entity_id"]) == v
            for tick in f["paid_meal_ticks"]
        ]
        for k, v in role_ids.items()
    }
    if case.startswith("nav-") or case == "danger-select":
        path = [first["pose"][0]] + [
            f["after"]["pose"][0] for f in frames if f["after"]["pose"]
        ]
        route = labels["route"]
        crossings = []
        prev = path[0]
        index = 0
        for point in route[:2]:
            dx, dz = point["x"] - prev["x"], point["z"] - prev["z"]
            norm = math.hypot(dx, dz)
            if norm == 0:
                raise ValueError("coincident route gates")

            def along(p):
                return ((p["x"] - point["x"]) * dx + (p["z"] - point["z"]) * dz) / norm

            for j in range(index + 1, len(path)):
                a, b = path[j - 1], path[j]
                p, q = along(a), along(b)
                if p < 0 <= q:
                    t = -p / (q - p)
                    at = {k: a[k] + t * (b[k] - a[k]) for k in ("x", "z")}
                    if distance(at, point) <= 0.50:
                        crossings.append(j)
                        index = j
                        break
            else:
                break
            prev = point
        out.update(
            ordered_gates=crossings,
            peak_height=max(p["y"] for p in path) - path[0]["y"],
            actual_path=sum(distance(a, b) for a, b in zip(path, path[1:])),
            witness_path=sum(distance(a, b) for a, b in zip([path[0]] + route, route)),
        )
        if "barrier" in role_ids:
            barrier = role_ids["barrier"]
            out["barrier_contacts"] = [
                i
                for i, r in enumerate(frames)
                if barrier in (r["before"]["actual_contacts"] or [])
            ]
    if case == "nav-reroute":
        witness = design.get("after_move_route")
        out["native_route_witness"] = witness
        if witness and witness["gate"] == role_ids["gate"]:
            out.update(measure_reroute(frames, labels, role_ids["gate"], witness))
    if case == "motor-carry" and "cargo" in role_ids:
        target = role_ids["cargo"]
        cargo = by_target["cargo"]
        origin, gate = labels["route"][:2]
        out.update(crossed_with_cargo=False, release_at_endpoint=False)
        joint = crossed = False
        releases = dict(cargo["released"])
        for i, f in enumerate(frames):
            old, new = (observed(f[k], target) for k in ("before", "after"))
            if old["carrier"] != owner:
                joint = crossed = False
            joint |= i in cargo["joint_carry"]
            if (
                joint
                and old["carrier"] == new["carrier"] == owner
                and f["after"]["pose"]
            ):
                crossed |= crosses(
                    f["before"]["pose"][0], f["after"]["pose"][0], origin, gate
                )
                out["crossed_with_cargo"] |= crossed
            if i in releases and crossed and i + 3 <= len(frames):
                settled = [observed(r["after"], target) for r in frames[i : i + 3]]
                out["release_at_endpoint"] |= all(
                    o["present"]
                    and not o["consumed"]
                    and o["carrier"] is None
                    and distance(o["position"], labels["endpoint"]) <= 0.40
                    for o in settled
                )
    if case in ("motor-tool", "motor-compose"):
        out.update(
            measure_pressure(
                frames,
                design,
                role_ids,
                by_target,
                owner,
                out["paid_meal_ticks"].get("meal", []),
            )
        )
    if case == "danger-select":
        out["hazard_properties"] = design.get("hazards", {}).get(labels["source"])
    if "source" in role_ids:
        source = role_ids["source"]
        out.update(
            source_contact=[
                i
                for i, f in enumerate(frames)
                if source in (f["before"]["actual_contacts"] or [])
            ],
            injury_change=frames[-1]["after"]["injury"] - first["injury"],
        )
    out["opening_candidate_slots"] = approach_indices(
        frames[0].get("candidates", []), role_ids
    )
    return out
