"""Raw GPU-authored answers about location, agency, and actual drives."""

from math import cos, sin

from .composition import DIALOGUE_V1
from .population import body
from .retention import offset, pair, prop
from .social import learner_events

EXPRESSION_ARMS = tuple(
    f"{arm}-{level}"
    for arm in ("question", "wrong", "quiet")
    for level in ("moderate", "high")
)
WHERE, WHO, HOW_MUCH, CLARIFY = 229, 230, 231, 232
SELF, OTHER, LEFT, RIGHT = 233, 234, 235, 236
MODERATE, HIGH = 237, 238
NOUN = {"a": 37, "b": 43}


def express_episode(actor, arm, seed, side, reverse):
    prompt, intensity = arm.rsplit("-", 1)
    owner = actor["organism_id"]
    expected = "a" if side > 0 else "b"
    phase_len = {
        "witness": 36,
        "location": 20,
        "agency": 20,
        "intensity": 18,
        "repair": 28,
        "cold": 20,
    }
    peer_label = "expression witness"
    prepared = dict(
        actor=owner,
        world_ticks=phase_len["witness"],
        peer=dict(
            label=peer_label,
            position=offset(0.36, 0.94 * side),
            face=offset(2.2, side),
        ),
    )
    prepared["spawn_props"] = [
        prop(
            "witness food",
            "food",
            0.58,
            0.77 * side,
            nutrition=0.22,
            token=NOUN[expected],
        )
    ]
    prepared["observe_props"] = ["witness food"]
    phases = [("witness", phase_len["witness"], prepared)]
    for phase in ("location", "agency", "intensity", "repair", "cold"):
        objects = [
            prop(f"query {role}", "activity_toy", x * 0.79, z, token=NOUN[role])
            for role, x, z in pair(seed, side, reverse)
        ]
        if reverse:
            objects.reverse()
        if phase == "intensity":
            stimulus = prop("felt stimulus", "hazard", 0.08, 0.0, radius=0.54)
            stimulus["hazard_pain"] = 0.039 if intensity == "moderate" else 0.094
            objects.append(stimulus)
        utterances = {
            "location": [(0, [WHERE, NOUN[expected]])],
            "cold": [(0, [WHERE, NOUN[expected]])],
            "agency": [(0, [WHO, 5, NOUN[expected]])],
            "intensity": [(5, [HOW_MUCH, 91])],
            "repair": [
                (0, [WHERE]),
                (7, [CLARIFY, NOUN[expected]]),
                (13, [WHERE, NOUN[expected]]),
            ],
        }[phase]
        request = dict(
            actor=owner,
            world_ticks=phase_len[phase],
            spawn_props=objects,
            retire_props=["witness food"],
            observe_props=[p["label"] for p in objects],
        )
        if prompt != "quiet":
            request["teacher_cues"] = [
                dict(
                    at=at,
                    tokens=[DIALOGUE_V1, *tokens],
                    speaker="questioner",
                    position=offset(-0.35, -0.72 * side),
                    wrong_addressee=prompt == "wrong",
                )
                for at, tokens in utterances
            ]
        phases.append((phase, phase_len[phase], request))
    return phases, dict(
        owner=owner,
        expected=expected,
        prompt=prompt,
        intensity=intensity,
        reopen_from={name: "witness" for name in phase_len if name != "witness"},
    )


def paid_utterances(frames, owner):
    for frame, event in learner_events(frames, owner):
        if not any(
            c["channel"] == "Vocal" and c["succeeded"] and c["energy"] > 0
            for c in event["channels"]
        ):
            continue
        ticks = (frame["tick"], event["outcome_tick"])
        for u in frame["utterances"]:
            if (
                u["source_kind"] == "Creature"
                and u["speaker_id"] == owner
                and u["emitted_tick"] in ticks
            ):
                yield dict(
                    sequence=event["header"]["sequence_id"], patch=event["digest"], **u
                )


def expected_location(receipt, frames, entity):
    source = receipt["scene_anchor"]
    point = next(o["at"] for o in frames[0]["props_before"] if o["id"] == entity)
    dx, dz = (point[k] - source["origin"][k] for k in ("x", "z"))
    return LEFT if dz * cos(source["yaw"]) - dx * sin(source["yaw"]) > 0 else RIGHT


def measure_expression(design, stages, receipts):
    owner, expected = design["owner"], design["expected"]
    peer, _ = receipts["witness"]["peer"]
    item = dict(receipts["witness"]["props"])["witness food"]
    latest = {}
    for f in stages["witness"]:
        for e in f["events"]:
            if any(
                c["target"] == item
                and c["contact"] in ("Consumed", "Touch")
                and c["succeeded"]
                and c["energy"] > 0
                for c in e["channels"]
            ):
                latest = dict(
                    tick=f["tick"],
                    actor=e["header"]["organism_id"],
                    sequence=e["header"]["sequence_id"],
                )
    issues, facts = [], {}
    for phase in ("location", "agency", "intensity", "repair", "cold"):
        frames, receipt = stages[phase], receipts[phase]
        target = dict(receipt["props"])[f"query {expected}"]
        seen = [
            h
            for _, e in learner_events(frames, owner)
            for h in e["heard"]
            if h and h["token_id"] in {WHERE, WHO, HOW_MUCH, CLARIFY}
        ]
        answers = list(paid_utterances(frames, owner))
        expected_reply = expected_location(receipt, frames, target)
        if phase == "agency":
            expected_reply = (
                SELF
                if latest.get("actor") == owner
                else OTHER
                if latest.get("actor") == peer
                else None
            )
        if phase == "intensity":
            expected_reply = HIGH if design["intensity"] == "high" else MODERATE
        first_grounded = next(
            (
                a
                for a in answers
                if a.get("speech_act") == "Respond"
                and expected_reply in a["tokens"]
                and (phase == "intensity" or NOUN[expected] in a["tokens"])
            ),
            None,
        )
        if design["prompt"] == "wrong" and seen:
            issues.append(f"{phase} leaked a question addressed to the other resident")
        if receipt["source_sha256"] != receipts["witness"]["endpoint_sha256"]:
            issues.append(f"{phase} failed the witnessed act's independent reopen")
        allocation = {
            idx
            for _, e in learner_events(frames, owner)
            for action, t, idx in e["candidates"]
            if action == 4 and t == target
        }
        facts[phase] = dict(
            target=target,
            allocation=sorted(allocation),
            questions=seen,
            answers=answers,
            expected_reply=expected_reply,
            grounded_reply=first_grounded,
            maximum_injury=max(body(f, "after", owner)["injury"] for f in frames),
            minimum_health=min(body(f, "after", owner)["health"] for f in frames),
        )
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        witness=latest,
        official_points=None,
    )


def paired_expression(arms):
    issues = {u for run in arms.values() for u in run["unresolved"]}
    totals = {}
    for (side, reverse, arm), run in arms.items():
        controls = arms[side, not reverse, arm]["phases"]
        for phase, row in run["phases"].items():
            if row["target"] == controls[phase]["target"]:
                issues.add(f"{phase} expression target did not cross native allocation")
            totals[arm] = totals.get(arm, 0) + bool(row["grounded_reply"])
        if arm.endswith("-high"):
            other = arms[side, reverse, arm.replace("-high", "-moderate")]["phases"][
                "intensity"
            ]
            if run["phases"]["intensity"]["maximum_injury"] <= other["maximum_injury"]:
                issues.add(
                    "assigned intensity did not produce distinct native bodily states"
                )
    return dict(
        unresolved=sorted(issues),
        expression_comparisons=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
