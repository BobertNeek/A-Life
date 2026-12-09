"""Embodied peers acquire and transmit conventions through ordinary senses."""

from math import dist

from .expression import paid_utterances
from .learning import FOODS, MEAL, SURFACE_MATERIALS
from .population import NURSERY_BODY_TRAITS, body, position
from .retention import offset, other, pair, prop
from .social import first_choice, learner_events, seen_food_event

PEER_CASE_ARMS = {
    "social-peer": tuple(
        f"{arm}-{role}"
        for arm in ("informed", "independent", "quiet")
        for role in FOODS
    ),
    "social-culture": tuple(
        f"{arm}-{role}"
        for arm in ("social", "fostered", "unrelated", "genetic-only")
        for role in FOODS
    ),
}


def peer_episode(actor, case, arm, seed, side, reverse):
    history, goal = arm.rsplit("-", 1)
    culture = case == "social-culture"
    owner = actor["organism_id"]
    dialect = 129 + (seed * 7 + FOODS.index(goal) * 13) % 63
    peer_label, successor = "first peer learner", "second peer learner"
    phases, labels, forks = [], {}, {}

    def alternatives(name, close, quiet=False):
        labels[name], scene = {}, []
        for role, x, z in pair(seed, side, reverse):
            label = f"peer {name} target {role}"
            labels[name][role] = label
            food = prop(
                label,
                "food",
                x * close if not quiet else -8.0,
                z,
                nutrition=MEAL,
                token=36 + 7 * FOODS.index(role),
            )
            food["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            scene.append(food)
        return scene[::-1] if reverse else scene

    for index in range(3):
        name = f"individual-practice-{index}"
        target = goal if history not in ("independent", "unrelated") else other(goal)
        props = alternatives(name, 0.58, quiet=history in ("quiet", "genetic-only"))
        for p in props:
            if p["label"] != labels[name][target]:
                p["nutrition"] = 0.0
        recipe = dict(
            actor=owner,
            world_ticks=40,
            spawn_props=props,
            observe_props=list(labels[name].values()),
        )
        if index:
            recipe["retire_props"] = list(
                labels[f"individual-practice-{index - 1}"].values()
            )
        if culture and history != "genetic-only":
            recipe["teacher_cues"] = [
                dict(
                    at=0,
                    tokens=[5, dialect],
                    position=offset(0.44, 0.21 * side),
                    demonstration_target=labels[name][target],
                )
            ]
        phases.append((name, 40, recipe))

    objects = alternatives("live-peer", 0.78, quiet=history == "quiet")
    learner = dict(
        label=peer_label, position=offset(-0.46, 0.98 * side), face=offset(1.9, 0.0)
    )
    if history in ("fostered", "unrelated"):
        learner["founder"] = dict(
            seed=1_933 + seed * 13 + side, standing_variation=NURSERY_BODY_TRAITS
        )
    phases.append(
        (
            "live-peer",
            64,
            dict(
                actor=owner,
                world_ticks=64,
                peer=learner,
                spawn_props=objects,
                observe_props=list(labels["live-peer"].values()),
                retire_props=list(labels["individual-practice-2"].values()),
            ),
        )
    )
    if culture:
        objects = alternatives("second-peer", 0.91)
        new_peer = dict(
            label=successor, position=offset(-0.48, 0.98 * side), face=offset(1.9, 0.0)
        )
        if history in ("fostered", "unrelated"):
            new_peer["founder"] = dict(
                seed=2_011 + seed * 19 - side, standing_variation=NURSERY_BODY_TRAITS
            )
        phases.append(
            (
                "second-peer",
                64,
                dict(
                    actor=owner,
                    world_ticks=64,
                    peer=new_peer,
                    scene_peer=peer_label,
                    separate_focal=True,
                    spawn_props=objects,
                    observe_props=list(labels["second-peer"].values()),
                    retire_props=list(labels["live-peer"].values()),
                ),
            )
        )
    classroom = "second-peer" if culture else "live-peer"
    for name in ("probe", "cold"):
        objects = alternatives(name, 1.06)
        request = dict(
            actor=owner,
            world_ticks=56,
            scene_peer=successor if culture else peer_label,
            separate_focal=True,
            spawn_props=objects,
            observe_props=list(labels[name].values()),
            retire_props=list(labels[classroom].values()),
        )
        if culture:
            request["separate_residents"] = [peer_label]
        phases.append((name, 56, request))
        forks[name] = classroom
    return phases, dict(
        owner=owner,
        dialect=dialect,
        goal=goal,
        case=case,
        history=history,
        labels=labels,
        reopen_from=forks,
    )


def measure_peer(design, stages, receipts):
    owner = design["owner"]
    first, first_entity = receipts["live-peer"]["peer"]
    populations = {"live-peer": (owner, first)}
    if design["case"] == "social-culture":
        final, final_entity = receipts["second-peer"]["peer"]
        populations["second-peer"] = (first, final)
    else:
        final, final_entity = first, first_entity
    issues, transfers, probes = [], {}, {}
    for name, (model, learner) in populations.items():
        frames = stages[name]
        props = dict(receipts[name]["props"])
        model_entity = body(frames[0], "before", model)["entity"]
        if (
            any(f["teacher_emissions"] for f in frames)
            or receipts[name]["player_query"]
        ):
            issues.append("external cue issued in a peer-only native interval")
        utters = list(paid_utterances(frames, model))
        ids = {u["utterance_id"]: u for u in utters}
        learner_heard = [
            h for _, e in learner_events(frames, learner) for h in e["heard"] if h
        ]
        grounded = [
            e["grounding"]
            for _, e in learner_events(frames, learner)
            if e.get("grounding") and e["grounding"]["utterance_id"] in ids
        ]
        demos = [
            d
            for label in design["labels"][name].values()
            for d in seen_food_event(frames, props[label], model, learner, model_entity)
        ]
        if any(h["source_kind"] == "Teacher" for h in learner_heard):
            issues.append("external teacher heard in a peer-only native interval")
        if (receipts[name].get("prior") or {}).get("requests", 0):
            issues.append("live peer interval requested external priors")
        transfers[name] = dict(
            model=model,
            learner=learner,
            native_utterances=utters,
            addressed_acts=[u for u in utters if u["addressee"] == learner],
            paid_native_speech_heard=[
                h for h in learner_heard if h["utterance_id"] in ids
            ],
            convention_groundings=[
                g for g in grounded if g["token"] == design["dialect"]
            ],
            observed_native_demonstrations=demos,
            fresh_learner_tick=body(frames[0], "before", learner)["birth"],
        )
    removed_ids = {owner, first} - {final}
    for name in ("probe", "cold"):
        frames, receipt = stages[name], receipts[name]
        ancestors = receipts[design["reopen_from"][name]]
        if (
            receipt["source_sha256"] != ancestors["endpoint_sha256"]
            or receipt["scene_anchor"]["entity"] != final_entity
        ):
            issues.append(f"{name} did not reopen the final ordinary peer")
        if any(f["teacher_emissions"] for f in frames):
            issues.append(f"{name} contained unauthorized external teaching")
        nearest = min(
            dist(
                position(body(f, "before", final)), position(body(f, "before", source))
            )
            for f in frames
            for source in removed_ids
        )
        if nearest <= 6.0:
            issues.append(f"{name} source remained in hearing range")
        targets = {
            r: dict(receipt["props"])[label]
            for r, label in design["labels"][name].items()
        }
        options = {
            r: sorted(
                {
                    i
                    for _, e in learner_events(frames, final)
                    for a, t, i in e["candidates"]
                    if t == entity and a == 101
                }
            )
            for r, entity in targets.items()
        }
        probes[name] = dict(
            first_choice=first_choice(frames, final, targets),
            targets=targets,
            allocation=options,
            nearest_source_m=nearest,
        )
    return dict(
        unresolved=sorted(set(issues)),
        transfers=transfers,
        probes=probes,
        goal=design["goal"],
        official_points=None,
    )


def paired_peer(arms):
    issues = {i for run in arms.values() for i in run["unresolved"]}
    totals = {}
    for (side, reverse, arm), run in arms.items():
        condition, _ = arm.rsplit("-", 1)
        t = totals.setdefault(
            condition,
            {"perceived_acts": 0, "dialect_groundings": 0, "correct_probe": 0},
        )
        for result in run["transfers"].values():
            t["perceived_acts"] += len(result["paid_native_speech_heard"])
            t["dialect_groundings"] += len(result["convention_groundings"])
        for name, result in run["probes"].items():
            control = arms[side, not reverse, arm]["probes"][name]
            if any(
                result["targets"][role] == control["targets"][role] for role in FOODS
            ):
                issues.add("peer-test target identity did not cross allocation")
            t["correct_probe"] += (result["first_choice"] or {}).get("role") == run[
                "goal"
            ]
    return dict(
        unresolved=sorted(issues),
        independent_rearing_comparisons=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
