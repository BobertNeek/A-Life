"""Crossed native speech acts, clause order and held-out dialect queries."""

from collections import Counter

from .learning import FOODS, MEAL, SURFACE_MATERIALS
from .retention import offset, other, pair, prop
from .social import first_choice, learner_events

COMPOSITION_ARMS = {
    "receive-compose": tuple(
        f"{condition}-{role}"
        for condition in ("scoped", "swapped", "wrong-address", "quiet")
        for role in FOODS
    ),
}
LOOK, NOT, IF, WAIT, CANCEL = 5, 225, 226, 227, 228
DIALOGUE_V1 = 239
FOOD_CODES = {"a": 1, "b": 15}


def receive_episode(actor, arm, seed, side, reverse):
    condition, authored = arm.rsplit("-", 1)
    goal = other(authored) if condition == "swapped" else authored
    nonce = 129 + ((seed * 17 + int(reverse)) % 61)
    owner = actor["organism_id"]
    phases, targets = [], {}
    expected = dict(
        scope=goal,
        condition=goal,
        blocked=None,
        recovery=goal,
        nonce=authored,
        cold=authored,
    )

    def fixture(name, length, cues, *, retire=(), peer=False):
        labels, objects = {}, []
        for role, x, z in pair(seed, side, reverse):
            label = f"scope {name} candidate {role}"
            labels[role] = label
            obj = prop(label, "food", x, z, nutrition=MEAL, token=FOOD_CODES[role])
            obj["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            objects.append(obj)
        if reverse:
            objects.reverse()
        if name in ("condition", "blocked"):
            marker = prop(
                f"scope {name} marker",
                "activity_toy",
                1.50,
                side * 0.065,
                token=32 if name == "condition" else 35,
            )
            marker["surface_color"] = (
                [0.22, 0.78, 0.29] if name == "condition" else [0.61, 0.21, 0.40]
            )
            objects.append(marker)
        recipe = dict(
            actor=owner,
            world_ticks=length,
            spawn_props=objects,
            observe_props=list(labels.values()),
            retire_props=list(retire),
        )
        if peer:
            recipe["peer"] = dict(
                label="other addressee", position=offset(-2.0, 1.6 * side)
            )
        if condition != "quiet":
            recipe["teacher_cues"] = [
                dict(
                    at=at,
                    tokens=[DIALOGUE_V1, *tokens],
                    position=offset(-0.29, sign * 0.78 * side),
                    speaker=f"clause speaker {'a' if sign > 0 else 'b'}",
                    wrong_addressee=condition == "wrong-address",
                    demonstration_target=labels[authored] if name == "enroll" else None,
                )
                for at, sign, tokens in cues
            ]
        phases.append((name, length, recipe))
        targets[name] = labels

    fixture(
        "enroll",
        32,
        [(0, 1, [LOOK, nonce]), (8, -1, [LOOK, nonce]), (16, 1, [LOOK, nonce])],
        peer=True,
    )
    phases.append(
        (
            "delay",
            128,
            dict(
                actor=owner,
                world_ticks=128,
                retire_props=list(targets["enroll"].values()),
            ),
        )
    )
    other_goal = other(goal)
    fixture(
        "scope",
        24,
        [(0, 1, [LOOK, FOOD_CODES[goal], NOT, LOOK, FOOD_CODES[other_goal]])],
    )
    for name in ("condition", "blocked"):
        fixture(name, 24, [(0, -1, [IF, 32, LOOK, FOOD_CODES[goal], WAIT])])
    fixture(
        "recovery",
        40,
        [
            (0, 1, [LOOK, FOOD_CODES[other_goal]]),
            (6, -1, [CANCEL, WAIT]),
            (14, 1, [LOOK, FOOD_CODES[goal]]),
        ],
    )
    for name in ("nonce", "cold"):
        fixture(name, 48, [(0, -1, [LOOK, nonce])])
        recipe = phases[-1][2]
        recipe.pop("teacher_cues", None)
        if condition not in ("quiet", "wrong-address"):
            recipe["player_query"] = dict(
                tokens=[DIALOGUE_V1, LOOK, nonce], position=offset(-0.23, -0.91 * side)
            )
    return phases, dict(
        owner=owner,
        targets=targets,
        expected=expected,
        nonce=nonce,
        condition=condition,
        reopen_from={name: "delay" for name in expected},
    )


def speech_frames(frames, owner):
    delivered = {}
    for frame in frames:
        for e in frame.get("teacher_emissions", []):
            delivered[e["utterance"]["utterance_id"]] = e
    heard = {}
    for frame, event in learner_events(frames, owner):
        for word in (h for h in event["heard"] if h):
            u = heard.setdefault(
                word["utterance_id"], dict(tick=frame["tick"], sequence={})
            )
            u["sequence"][word["sequence_position"]] = word["token_id"]
    return [
        dict(
            id=id_,
            tick=f["tick"],
            tokens=[f["sequence"][i] for i in sorted(f["sequence"])],
            issuer=delivered.get(id_),
        )
        for id_, f in heard.items()
    ]


def culture_alias_leaks(frames, nonce):
    return [
        u["utterance_id"]
        for frame in frames
        for u in frame["utterances"]
        if u["source_kind"] == "Creature" and nonce in u["tokens"]
    ]


def measure_receive(design, stages, receipts):
    owner = design["owner"]
    facts, issues = {}, []
    for phase, frames in stages.items():
        utterances = speech_frames(frames, owner)
        choice_window = frames
        if phase == "recovery":
            choice_window = frames[14:]
        targets = {
            role: dict(receipts[phase]["props"])[label]
            for role, label in design["targets"].get(phase, {}).items()
        }
        opening = next((e["candidates"] for _, e in learner_events(frames, owner)), [])
        facts[phase] = dict(
            utterances=utterances,
            choice=first_choice(choice_window, owner, targets) if targets else None,
            await_repair=first_choice(frames[6:14], owner, targets)
            if phase == "recovery"
            else None,
            original_choice=first_choice(frames[:6], owner, targets)
            if phase == "recovery"
            else None,
            ids=targets,
            allocation={
                role: [i for a, t, i in opening if a == 101 and t == target]
                for role, target in targets.items()
            },
            expected=design["expected"].get(phase),
            emitted_nonce=culture_alias_leaks(frames, design["nonce"]),
            native_alias_receipts=[
                e["grounding"]
                for _, e in learner_events(frames, owner)
                if e.get("grounding") and e["grounding"]["token"] == design["nonce"]
            ],
            alias_recall=[
                dict(
                    sequence=e["header"]["sequence_id"], observed=e["alias_similarity"]
                )
                for _, e in learner_events(frames, owner)
                if e.get("alias_similarity")
            ],
        )
        if (
            phase in ("nonce", "cold")
            and receipts[phase]["source_sha256"] != receipts["delay"]["endpoint_sha256"]
        ):
            issues.append(f"{phase} did not reopen the retired nonce-training cues")
        if phase in ("nonce", "cold") and facts[phase]["emitted_nonce"]:
            issues.append(f"{phase} re-emitted the nonce in native speech")
        if design["condition"] in ("quiet", "wrong-address") and (
            any(u["issuer"] for u in utterances) or receipts[phase]["player_query"]
        ):
            issues.append(
                "an absent or wrong-addressee cue entered the learner's native hearing"
            )
    return dict(unresolved=sorted(set(issues)), phases=facts, official_points=None)


def paired_receive(arms):
    issues = {u for r in arms.values() for u in r["unresolved"]}
    comparisons = {}
    for (side, reverse, arm), run in arms.items():
        condition, role = arm.rsplit("-", 1)
        facts = run["phases"]
        if condition == "scoped":
            swapped = arms[side, reverse, f"swapped-{role}"]["phases"]["scope"]
            raw = lambda phase: next(
                (
                    u["tokens"]
                    for u in phase["utterances"]
                    if len(u["tokens"]) == 6 and u["tokens"][0] == DIALOGUE_V1
                ),
                [],
            )
            a, b = raw(facts["scope"]), raw(swapped)
            if not a or not b or a == b or Counter(a) != Counter(b):
                issues.add(
                    "native clause reorder did not preserve heard token marginals"
                )
        opposite = arms[side, not reverse, arm]["phases"]
        totals = comparisons.setdefault(
            condition, {"native_groundings": 0, "repair_waits": 0}
        )
        totals["native_groundings"] += len(facts["enroll"]["native_alias_receipts"])
        totals["repair_waits"] += facts["recovery"]["await_repair"] is None
        for name in ("scope", "condition", "blocked", "recovery", "nonce", "cold"):
            p = facts[name]
            if any(
                p["ids"][role] == opposite[name]["ids"][role]
                or p["allocation"][role] == opposite[name]["allocation"][role]
                for role in FOODS
            ):
                issues.add(f"{name} did not cross native comprehension candidates")
            totals[name] = totals.get(name, 0) + (
                (p["choice"] or {}).get("role") == p["expected"]
            )
    return dict(
        unresolved=sorted(issues),
        clause_comparisons=comparisons,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
