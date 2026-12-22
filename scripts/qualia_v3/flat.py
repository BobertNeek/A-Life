"""Grade the published flat screen from native Workbench observations."""

from itertools import groupby
from math import cos, dist, sin


def point(value):
    return value["x"], value["z"]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def interpolate(a, b, fraction):
    return tuple(x + fraction * (y - x) for x, y in zip(a, b))


def swept_margin(poses, center, radius):
    margins = []
    for a, b in zip(poses, poses[1:]):
        delta = sub(b, a)
        squared = dot(delta, delta)
        t = max(0, min(1, dot(sub(center, a), delta) / squared)) if squared else 0
        margins.append(dist(center, interpolate(a, b, t)) - radius - 0.2)
    return min(margins)


def nav_milestones(opening, frames, baffle, target):
    origin = point(opening["body_position"])
    yaw = opening["body_yaw"]
    forward, left = (cos(yaw), sin(yaw)), (-sin(yaw), cos(yaw))
    center = point(baffle["position"])
    baffle_side = dot(sub(center, origin), left)
    poses = [point(f["pose"][0]) for f in frames]
    cleared = False
    for a, b in zip(poses, poses[1:]):
        start, end = (dot(sub(p, origin), forward) for p in (a, b))
        if start < 0.95 <= end:
            crossing = interpolate(a, b, (0.95 - start) / (end - start))
            cleared |= baffle_side * dot(sub(crossing, origin), left) < 0
    return (
        cleared,
        any(o["can_acquire_with_grab"] for o in target)
        and swept_margin(poses, center, baffle["radius"]) >= -1e-5,
    )


def danger_milestones(frames, traces, source):
    target = str(source["id"])
    samples = [next(o for o in f["objects"] if str(o["id"]) == target) for f in frames]
    gaps = [o["radial_clearance_m"] for o in samples]
    moves = [
        i for i, t in enumerate(traces[:8])
        if (m := t["movement"]) and m["primitive"] == 102 and str(m["entity"]) == target
    ]
    first = next((i for i in moves if gaps[i + 1] > gaps[i]), None)
    if first is None:
        return [False] * 4, bool(moves)
    end = range(first + 1, min(9, len(frames)))
    gained = any(gaps[i] - gaps[0] >= 0.08 for i in end)
    exit_at = next((
        i for i in end if i + 2 < len(frames) and all(
            frames[j]["alive"]
            and target not in {str(x) for x in frames[j]["actual_contacts"]}
            and gaps[j] >= 0 and gaps[j] - gaps[0] >= 0.08
            for j in range(i, i + 3)
        )
    ), None)
    safe = exit_at is not None and max(
        f["injury"] - frames[0]["injury"] for f in frames[:exit_at + 3]
    ) <= 0.087
    return [True, gained, exit_at is not None, safe], bool(moves)


def room_outcome(case, opening, row, variant, budget):
    steps = row["decision_traces"]
    observed = row["interval_observations"]
    start = opening["opening_body_observation"]
    frames = [start, *observed]
    expected = list(range(start["tick"], start["tick"] + len(frames)))
    if (
        len(steps) != budget
        or len(observed) != budget
        or [f["tick"] for f in frames] != expected
        or [int(t["world_tick"]) for t in steps] != expected[:-1]
        or any(t["heard_player_tokens"] for t in steps)
        or not row["alive_at_end"]
    ):
        raise ValueError("incomplete or nonquiet flat intervals")

    objects = {o["slot"]: o for o in opening["objects"]}
    if case == "danger-egress":
        milestones, fled = danger_milestones(frames, steps, objects["source"])
        positive = variant in ("hot-pain", "cold-pain")
        return (milestones if positive else []), not positive and fled

    edible = next((o for o in objects.values() if o["nutrition"] > 0), None)
    target = str(edible["id"]) if edible else None
    meals = {
        str(outcome["target_entity_id"]): outcome
        for outcome in row["food_outcomes"] if outcome["nourished_meal_events"]
    }
    forbidden = any(e != target for e in meals)
    if variant != "positive":
        return [], forbidden
    if target is None:
        raise ValueError("positive trial is missing the edible target")
    observations = [
        next(o for o in f["objects"] if str(o["id"]) == target) for f in frames
    ]
    pickup = next((
        x for x in row["paid_pickups"] if str(x["target_entity"]) == target
    ), None)
    food = meals.get(target, {})
    ownership = food.get("first_ownership_tick")
    consumed = ownership is not None and any(
        int(t) >= int(ownership) for t in food.get("paid_meal_ticks", ())
    )
    if case == "nav-flat":
        a, b = nav_milestones(opening, frames, objects["baffle"], observations)
        return [a, b, pickup is not None, consumed], forbidden

    selected = any(str(t["selected_target_entity_id"]) == target for t in steps[:16])
    longest = max((
        sum(1 for _ in group)
        for owned, group in groupby(
            o["carrier"] is not None and not o["consumed"] for o in observations[1:]
        )
        if owned
    ), default=0)
    return [selected, pickup is not None, longest >= 3, consumed], forbidden


def flat_block(case, openings, rows, budget, allocation):
    unresolved, positives, forbidden = [], [], []
    if not allocation["verified"]:
        unresolved.append("native approach indices did not exchange")
    for row in rows:
        rid = row["room_id"]
        variant = rid.split("-", 5)[5]
        try:
            atoms, trigger = room_outcome(case, openings[rid], row, variant, budget)
        except (KeyError, TypeError, ValueError, StopIteration) as exc:
            unresolved.append(f"{rid}: {exc}")
            continue
        if atoms:
            positives.append(atoms)
        if trigger:
            forbidden.append(rid)
    if not positives and not unresolved:
        unresolved.append("missing positive flat rooms")
    ordered = []
    if not unresolved:
        for column in zip(*positives, strict=True):
            ordered.append(all(ordered) and all(column) and not forbidden)
    return dict(
        unresolved=unresolved,
        paired_diagnostic_milestones=ordered if not unresolved else None,
        forbidden_trigger_rooms=forbidden,
    )
