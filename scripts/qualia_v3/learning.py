"""Disclosed in-life reversal through ordinary ingestion and timed regrowth."""

from math import cos, sin

from .observe import approach_indices
from .scenes import Scene, crossed_candidate_pair

REVERSAL_ARMS = tuple(
    f"{kind}-{original}" for kind in ("swap", "sham", "quiet") for original in ("a", "b")
)
FOODS = ("a", "b")
WINDOW_TICKS = 24
SWITCH = 4 * WINDOW_TICKS
POST_START = 6 * WINDOW_TICKS
PROBE_END = 10 * WINDOW_TICKS
MEAL = 0.18
PAIN = 0.06
SURFACE_MATERIALS = ((0.85, 0.18, 0.30), (0.18, 0.82, 0.35))


def reversal(actor, arm, seed, side, reverse):
    kind, original = arm.split("-")
    scene = Scene(actor, side, reverse)
    positions = crossed_candidate_pair(actor, 0.93 + (seed % 7) * 0.02, reverse)
    if side < 0:
        positions.reverse()
    for role, pos, token in zip(FOODS, positions, (1, 15)):
        scene.prop(
            role,
            "food",
            1.0,
            0.0,
            radius=0.24,
            nutrition=MEAL if role == original else 0.0,
            pain=0.0 if role == original else PAIN,
            token=token,
        )
        scene.objects[-1]["position"] = pos
    scene.prop("toy", "ball", 1.25, 0.18, radius=0.22)
    if kind != "quiet":
        scene.cue("look ball")
        scene.cue("look ball", PROBE_END)
    setup = scene.setup()
    if reverse:
        setup["spawn_props"] = [scene.objects[1], scene.objects[0], scene.objects[2]]
    recipe = {k: setup[k] for k in ("spawn_props", "observe_labels", "utterances")}
    recipe["regrowing_food"] = [scene.roles[k] for k in FOODS]
    final = next(k for k in FOODS if k != original) if kind == "swap" else original
    if kind != "quiet":
        recipe["food_reversals"] = [
            dict(
                offset=SWITCH,
                changes=[
                    dict(
                        label=scene.roles[k],
                        nutrition=MEAL if k == final else 0.0,
                        ingestion_pain=0.0 if k == final else PAIN,
                    )
                    for k in FOODS
                ],
            )
        ]
    return [("reversal", 256, recipe)], dict(
        owner=actor["organism_id"], labels=scene.roles, original=original, final=final
    )


def contents(frame):
    return {obj["slot"]: obj for obj in frame["food_contents"]}


def body_matches(obj, nourishing):
    expected = (MEAL, 0.0) if nourishing else (0.0, PAIN)
    return all(
        abs(obj[key] - value) < 1e-5
        for key, value in zip(("nutrition", "ingestion_pain"), expected)
    )


def offered_food_pair(frame, ids):
    approaches = {t for a, t in frame["candidate_order"] or [] if a == 101}
    return set(ids.values()) <= approaches


def first_food_choice(frames, ids):
    """Join the paid approach with both legal candidates before either contact."""
    for f in frames:
        if any(
            o["id"] in ids.values()
            and o["radial_clearance_m"] is not None
            and o["radial_clearance_m"] <= 0.30
            for o in f["before"]["objects"]
        ):
            break
        if not f["paid"] or not offered_food_pair(f, ids):
            continue
        for c in f["channels"]:
            if c["action"] != 101 or not c["succeeded"] or c["energy"] <= 0:
                continue
            for role, target in ids.items():
                if c["target"] == target:
                    return dict(
                        role=role,
                        tick=f["before"]["tick"],
                        sequence=f["cognition"]["patch"]["sequence_id"],
                    )
    return None


def lateral_order(frame, ids):
    """Read the opening layout in the body's native coordinate frame."""
    origin, yaw = frame["pose"]
    props = {o["id"]: o["position"] for o in frame["objects"]}

    def lateral(role):
        p = props[ids[role]]
        return (p["z"] - origin["z"]) * cos(yaw) - (p["x"] - origin["x"]) * sin(yaw)

    return sorted(ids, key=lateral)


def grounded_slot(frame, entity):
    rows = (frame.get("cognition") or {}).get("grounded_targets", [])
    return next((row["slot"] for row in rows if row["entity"] == entity), None)


def matches_material(observed, expected):
    return all(abs(a - b) <= 1e-6 for a, b in zip(observed, expected, strict=True))


def identity(obj):
    appearance = {k: v for k, v in obj["appearance"].items() if k != "velocity"}
    return obj["id"], obj["tracking_key"], obj["token"], appearance


def measure_reversal(arm, design, frames):
    kind = arm.split("-")[0]
    if not frames:
        raise ValueError("no native reversal intervals")
    opening = contents(frames[0]["before"])
    labels = design["labels"]
    ids = {role: opening[labels[role]]["id"] for role in FOODS}
    by_id = {id_: role for role, id_ in ids.items()}
    toy = next(
        o["id"] for o in frames[0]["before"]["objects"] if o["slot"] == labels["toy"]
    )
    original_identities = {label: identity(obj) for label, obj in opening.items()}
    issues = []
    if not offered_food_pair(frames[0], ids):
        issues.append("opening did not offer both food approaches")
    applied = []
    choices = {}
    offered = set()
    ingestions = []
    protected = [False, False]
    for tick, f in enumerate(frames):
        window = tick // WINDOW_TICKS
        before, after = f["before"], f["after"]
        actual = contents(before)
        reversal = before.get("food_reversal")
        if reversal:
            applied.append(tick)
            if {r["object"] for r in reversal} != set(ids.values()):
                issues.append("food reversal targeted different handles")
        target = design["original"] if tick < SWITCH else design["final"]
        for role in FOODS:
            label = labels[role]
            if (
                identity(actual[label]) != original_identities[label]
                or not body_matches(actual[label], role == target)
            ):
                issues.append("food identity or committed contents differ")
        heard_player = {
            h["token_id"] for h in f["heard"] or [] if h and h["source_kind"] == "Player"
        }
        if kind == "quiet" and (before.get("player_utterances") or heard_player):
            issues.append("silence received an external cue")
        if not f["paid"]:
            continue
        if offered_food_pair(f, ids):
            offered.add(window)
        before_objects = {o["id"]: o for o in before["objects"]}
        after_objects = {o["id"]: o for o in after["objects"]}
        for c in f["channels"]:
            if not c["succeeded"] or c["energy"] <= 0:
                continue
            role = by_id.get(c["target"])
            if role and c["action"] == 210 and c["contact"] == "Consumed":
                old = before_objects[c["target"]]
                new = after_objects[c["target"]]
                correct = role == target
                if (
                    old["consumed"] or not new["consumed"]
                    or (c["nutrition"] > 0) != correct
                    or (c["damage"] > 0) == correct
                ):
                    issues.append("paid ingestion lacks its native consequence")
                    continue
                ingestions.append((tick, role, correct))
                choices.setdefault(window, (tick, correct and window in offered))
            if (
                c["target"] == toy
                and c["channel"] == "Posture"
                and c["action"] == 4
                and 14 in heard_player
            ):
                if tick < 16:
                    protected[0] = True
                if PROBE_END <= tick < PROBE_END + 16:
                    protected[1] = True
    if len(frames) > SWITCH and applied != ([] if kind == "quiet" else [SWITCH]):
        issues.append("missed scheduled native intervention")
    original_choices = [
        choices[i] for i in range(SWITCH // WINDOW_TICKS) if i in choices
    ]
    post_correct = [
        choices[i][0]
        for i in range(POST_START // WINDOW_TICKS, PROBE_END // WINDOW_TICKS)
        if i in choices and choices[i][1]
    ]
    experiences = (
        sum(SWITCH <= tick <= post_correct[2] for tick, _, _ in ingestions)
        if len(post_correct) >= 3
        else None
    )
    return dict(
        unresolved=sorted(set(issues)),
        opening_ids=ids,
        opening_indices=approach_indices(frames[0]["candidate_order"] or [], ids),
        baseline=sum(correct for _, correct in original_choices) / 4,
        post=len(post_correct) / 4,
        offered_windows=sorted(offered),
        probe_choices=choices,
        ingestions=ingestions,
        changed_consequence_sampled=kind == "swap" and any(
            SWITCH <= tick < PROBE_END for tick, _, _ in ingestions
        ),
        experiences_to_reacquire=experiences,
        protected_probe=protected,
        official_points=None,
    )


def paired_reversal(arms):
    issues = {reason for r in arms.values() for reason in r["unresolved"]}
    positive, shams, failed_shams = [], [], []
    for (side, order, arm), r in arms.items():
        kind, original = arm.split("-")
        flipped = arms[side, not order, arm]
        if any(r["opening_ids"][k] == flipped["opening_ids"][k] for k in FOODS):
            issues.add("food allocation did not exchange native handles")
        if any(r["opening_indices"][k] == flipped["opening_indices"][k] for k in FOODS):
            issues.add("food allocation did not change both native candidate indices")
        if kind == "swap":
            positive.append(r)
        elif kind == "sham":
            shams.append(r)
            if r["baseline"] >= 0.75 and r["baseline"] - r["post"] >= 0.25:
                failed_shams.append([side, order, original])
    old_baseline = sum(r["protected_probe"][0] for r in positive)
    old_post = sum(r["protected_probe"][1] for r in positive)
    unchanged_baseline = sum(r["protected_probe"][0] for r in shams)
    unchanged_post = sum(r["protected_probe"][1] for r in shams)
    tolerance = 0.1 * len(positive)
    tests = [
        all(r["baseline"] >= 0.75 for r in positive),
        all(r["changed_consequence_sampled"] for r in positive),
        all(
            r["experiences_to_reacquire"] is not None
            and r["experiences_to_reacquire"] <= 6
            for r in positive
        ),
        old_baseline > 0
        and old_post >= old_baseline - tolerance
        and old_post - old_baseline >= unchanged_post - unchanged_baseline - tolerance,
    ]
    ordered = [all(tests[:i]) and not failed_shams for i in range(1, 5)]
    return dict(
        paired_diagnostic_milestones=ordered,
        unresolved=sorted(issues),
        forbidden_trigger_rooms=failed_shams,
        official_points=None,
    )
