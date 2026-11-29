"""Grounded teaching and subsequent unassisted native choices."""

from .learning import FOODS, MEAL, SURFACE_MATERIALS
from .population import body, paid
from .retention import offset, other, pair, prop

SOCIAL_ARMS = {
    "social-teacher": tuple(
        f"{condition}-{goal}"
        for condition in ("helpful", "uninformative", "assisted", "quiet")
        for goal in FOODS
    ),
    "social-observe": tuple(
        f"{condition}-{goal}"
        for condition in ("seen", "occluded", "yoked", "quiet")
        for goal in FOODS
    ),
}


def social_teacher(actor, arm, seed, side, reverse):
    condition, goal = arm.rsplit("-", 1)
    owner = actor["organism_id"]
    nonce = 129 + (seed * 13 % 61)

    def alternatives(stage, close):
        labels = {}
        props = []
        for i, (role, x, z) in enumerate(pair(seed, side, reverse)):
            label = f"nursery {stage} {role}"
            labels[role] = label
            obj = prop(label, "food", x * close, z * close, nutrition=MEAL)
            obj["surface_material"] = SURFACE_MATERIALS[i]
            obj["surface_color"] = [0.42, 0.39, 0.31]
            props.append(obj)
        return props[::-1] if reverse else props, labels

    teaching, training = alternatives("lesson", 0.81)
    cues = []
    for i, at in enumerate((0, 8, 16)):
        demonstration = (
            goal if condition == "helpful" else goal if i % 2 else other(goal)
        )
        distance = 0.78 * (1.0 if demonstration == "a" else -1.0)
        cues.append(
            dict(
                at=at,
                tokens=[5, nonce],
                demonstration_target=training[demonstration],
                position=offset(0.79, distance * side),
            )
        )
    recipe = dict(
        actor=owner,
        world_ticks=38,
        spawn_props=teaching,
        observe_props=list(training.values()),
    )
    if condition in ("helpful", "uninformative"):
        recipe["teacher_cues"] = cues
    phases = [
        ("lesson", 38, recipe),
        (
            "retire",
            128,
            dict(actor=owner, world_ticks=128, retire_props=list(training.values())),
        ),
    ]
    targets = {"lesson": training}
    for name in ("probe", "cold"):
        shown, labels = alternatives(name, 1.16)
        probe = dict(
            actor=owner,
            world_ticks=64,
            spawn_props=shown,
            observe_props=list(labels.values()),
        )
        if condition != "quiet":
            probe["player_query"] = dict(
                tokens=[5, nonce], position=offset(0.42, -0.31 * side)
            )
        if condition == "assisted":
            probe["teacher_cues"] = [
                dict(
                    at=0,
                    tokens=[5, nonce],
                    demonstration_target=labels[goal],
                    position=offset(0.8, 0.55 * side),
                )
            ]
        phases.append((name, 64, probe))
        targets[name] = labels
    return phases, dict(
        owner=owner,
        goal=goal,
        nonce=nonce,
        targets=targets,
        condition=condition,
        reopen_from={"probe": "retire", "cold": "retire"},
    )


def learner_events(frames, owner):
    for frame in frames:
        for event in frame["events"]:
            if paid(event, owner, frame["tick"]):
                yield frame, event


def first_choice(frames, owner, ids):
    by_entity = {entity: role for role, entity in ids.items()}
    for frame, event in learner_events(frames, owner):
        present = {entity for act, entity, _ in event["candidates"] if act == 101}
        if not by_entity.keys() <= present:
            continue
        c = next(
            (
                c
                for c in event["channels"]
                if c["target"] in by_entity
                and c["energy"] > 0
                and c["succeeded"]
                and c["action"] in (4, 101)
            ),
            None,
        )
        if c:
            return dict(
                role=by_entity[c["target"]],
                world_tick=frame["tick"],
                sequence=event["header"]["sequence_id"],
                channel=c,
            )
    return None


def measure_teacher(design, stages, receipts):
    owner = design["owner"]
    issues, facts = [], {}
    for name, frames in stages.items():
        ids = {
            role: dict(receipts[name]["props"])[label]
            for role, label in design["targets"].get(name, {}).items()
        }
        heard = [h for _, e in learner_events(frames, owner) for h in e["heard"] if h]
        emissions = [e for f in frames for e in f.get("teacher_emissions", [])]
        teacher = {e["utterance"]["utterance_id"]: e for e in emissions}
        grounding = [
            e.get("grounding")
            for _, e in learner_events(frames, owner)
            if e.get("grounding") and e["grounding"]["utterance_id"] in teacher
        ]
        demonstrated = [
            g
            for g in grounding
            if teacher[g["utterance_id"]]["gesture"]
            and teacher[g["utterance_id"]]["gesture"][1] == g["target_entity"]
        ]
        opening = next(
            (event["candidates"] for _, event in learner_events(frames, owner)), []
        )
        facts[name] = dict(
            first_choice=first_choice(frames, owner, ids) if ids else None,
            ids=ids,
            allocation={
                role: [
                    i for act, target, i in opening if target == entity and act == 101
                ]
                for role, entity in ids.items()
            },
            nursery_emissions=emissions,
            acquired_grounding=grounding,
            demonstrated_grounding=demonstrated,
            teacher_heard=[h for h in heard if h["source_kind"] == "Teacher"],
            alias_recall=[
                dict(
                    sequence=e["header"]["sequence_id"], observed=e["alias_similarity"]
                )
                for _, e in learner_events(frames, owner)
                if e.get("alias_similarity")
            ],
            nonce_player_queries=[
                h
                for h in heard
                if h["source_kind"] == "Player" and h["token_id"] == design["nonce"]
            ],
        )
        if name in ("probe", "cold"):
            if receipts[name]["source_sha256"] != receipts["retire"]["endpoint_sha256"]:
                issues.append(
                    "teacher-free probe did not share the original post-lesson world"
                )
            if design["condition"] != "assisted" and (
                emissions or facts[name]["teacher_heard"]
            ):
                issues.append("teacher activity crossed into independent learner probe")
            if not all(facts[name]["allocation"].values()):
                issues.append(f"{name} opening lacked both native course alternatives")
            if body(frames[0], "before", owner) is None:
                issues.append("learner did not survive to probe opening")
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        target=design["goal"],
        official_points=None,
    )


def paired_teacher(arms):
    issues = {u for r in arms.values() for u in r["unresolved"]}
    result = {}
    for (side, reverse, arm), r in arms.items():
        kind = arm.rsplit("-", 1)[0]
        totals = result.setdefault(
            kind, dict(lessons=0, native_groundings=0, learned_choice=0, cold_choice=0)
        )
        totals["lessons"] += len(r["phases"]["lesson"]["nursery_emissions"])
        totals["native_groundings"] += len(
            r["phases"]["lesson"]["demonstrated_grounding"]
        )
        for name, label in (("probe", "learned_choice"), ("cold", "cold_choice")):
            probe = r["phases"][name]
            opposite = arms[side, not reverse, arm]["phases"][name]
            if any(
                probe["ids"][role] == opposite["ids"][role]
                or probe["allocation"][role] == opposite["allocation"][role]
                for role in FOODS
            ):
                issues.add(f"{name} failed the native nursery candidate crossing")
            totals[label] += (probe["first_choice"] or {}).get("role") == r["target"]
    return dict(
        unresolved=sorted(issues),
        teacher_comparisons=result,
        paired_diagnostic_milestones=None,
        official_points=None,
    )


def social_observe(actor, arm, seed, side, reverse):
    condition, goal = arm.rsplit("-", 1)
    owner = actor["organism_id"]
    learner = "observation learner"
    source_label, screen_label = "observed food", "matched observation screen"
    lesson = prop(
        source_label,
        "food",
        0.50 if condition != "quiet" else -9.0,
        0.04 * side,
        nutrition=MEAL,
    )
    shown = other(goal) if condition == "yoked" else goal
    lesson["surface_material"] = SURFACE_MATERIALS[FOODS.index(shown)]
    # Both screens block physical movement. Only the occluded arm blocks sight.
    screen = prop(screen_label, "obstacle", -0.17, 0.79 * side, radius=0.32)
    phases = [
        (
            "demonstration",
            48,
            dict(
                actor=owner,
                world_ticks=48,
                peer=dict(
                    label=learner,
                    position=offset(-0.83, 1.58 * side),
                    face=offset(0.55, 0.05 * side),
                ),
                spawn_props=[screen, lesson] if reverse else [lesson, screen],
                observe_props=[source_label],
                transparent_props=[screen_label] if condition != "occluded" else [],
            ),
        )
    ]
    labels = {}
    for name in ("probe", "cold"):
        objects = []
        labels[name] = {}
        for role, x, z in pair(seed, side, reverse):
            label = f"{name} observation exemplar {role}"
            labels[name][role] = label
            item = prop(label, "food", x, z, nutrition=MEAL)
            item["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            item["surface_color"] = [0.49, 0.41, 0.30]
            objects.append(item)
        if reverse:
            objects.reverse()
        phases.append(
            (
                name,
                64,
                dict(
                    actor=owner,
                    world_ticks=64,
                    scene_peer=learner,
                    separate_focal=True,
                    retire_props=[source_label, screen_label],
                    spawn_props=objects,
                    observe_props=list(labels[name].values()),
                ),
            )
        )
    return phases, dict(
        owner=owner,
        goal=goal,
        shown=shown,
        demonstrations=source_label,
        condition=condition,
        targets=labels,
        reopen_from={"probe": "demonstration", "cold": "demonstration"},
    )


def seen_food_event(frames, source, demonstrator, viewer, demonstrator_entity):
    for index, frame in enumerate(frames[:-1]):
        tick = frame["tick"]
        before = next((o for o in frame["props_before"] if o["id"] == source), None)
        after = next((o for o in frame["props_after"] if o["id"] == source), None)
        if not before or before["consumed"] or not after:
            continue
        consumed = after["consumed"]
        example = next(
            (
                e
                for e in frame["events"]
                if paid(e, demonstrator, tick)
                and any(
                    c["target"] == source
                    and c["succeeded"]
                    and c["energy"] > 0
                    and (
                        c["contact"] == "Consumed"
                        if consumed
                        else c["contact"] == "Touch"
                    )
                    for c in e["channels"]
                )
            ),
            None,
        )
        watcher = next((e for e in frame["events"] if paid(e, viewer, tick)), None)
        if example is None:
            continue
        visible = (
            {entity for action, entity, _ in watcher["candidates"] if action == 4}
            if watcher
            else set()
        )
        next_seen = next(
            (e for e in frames[index + 1]["events"] if paid(e, viewer, tick + 1)), None
        )
        yield dict(
            tick=tick,
            demonstrator=example["header"],
            observer=watcher and watcher["header"],
            effect="consumed" if consumed else "touched",
            body_and_target_visible={source, demonstrator_entity} <= visible,
            outcome_seen=bool(
                consumed
                and next_seen
                and {source, demonstrator_entity} <= visible
                and all(entity != source for _, entity, _ in next_seen["candidates"])
            ),
        )


def measure_observation(design, stages, receipts):
    owner = design["owner"]
    viewer, viewer_entity = receipts["demonstration"]["peer"]
    demo = stages["demonstration"]
    source = dict(receipts["demonstration"]["props"])[design["demonstrations"]]
    demonstrator = body(demo[0], "before", owner)["entity"]
    details = list(seen_food_event(demo, source, owner, viewer, demonstrator))
    practice = [
        e["header"]
        for _, e in learner_events(demo, viewer)
        if any(
            c["target"] == source
            and c["succeeded"]
            and c["energy"] > 0
            and c["contact"] in ("Touch", "Consumed")
            for c in e["channels"]
        )
    ]
    issues, facts = [], {}
    for name in ("probe", "cold"):
        ids = {
            role: dict(receipts[name]["props"])[label]
            for role, label in design["targets"][name].items()
        }
        if receipts[name]["scene_anchor"]["entity"] != viewer_entity:
            issues.append("probe did not restore the native observing individual")
        if (
            receipts[name]["source_sha256"]
            != receipts["demonstration"]["endpoint_sha256"]
        ):
            issues.append("probe did not use the sealed demonstration outcome")
        opening = next((e for _, e in learner_events(stages[name], viewer)), None)
        facts[name] = dict(
            ids=ids,
            choice=first_choice(stages[name], viewer, ids),
            allocation={
                role: [
                    i
                    for action, candidate, i in opening["candidates"]
                    if action == 101 and entity == candidate
                ]
                for role, entity in ids.items()
            }
            if opening
            else {},
            heard_demonstrator=[
                h
                for _, e in learner_events(stages[name], viewer)
                for h in e["heard"]
                if h and h["speaker_id"] == owner
            ],
        )
        if not all(facts[name]["allocation"].get(role) for role in FOODS):
            issues.append(f"{name} lacked both native exemplar choices")
    if practice:
        issues.append("observer had direct practice during the demonstration interval")
    return dict(
        unresolved=sorted(set(issues)),
        demonstrations=details,
        paid_direct_practice=practice,
        phases=facts,
        target=design["goal"],
        official_points=None,
    )


def paired_observation(arms):
    issues = {u for r in arms.values() for u in r["unresolved"]}
    totals = {}
    for (side, reverse, arm), r in arms.items():
        kind = arm.rsplit("-", 1)[0]
        t = totals.setdefault(
            kind,
            dict(
                paid_demonstrations=0,
                physically_seen=0,
                correct_probe=0,
                correct_cold=0,
            ),
        )
        t["paid_demonstrations"] += sum(
            d["effect"] == "consumed" for d in r["demonstrations"]
        )
        t["physically_seen"] += sum(d["outcome_seen"] for d in r["demonstrations"])
        for phase in ("probe", "cold"):
            facts, other_order = (
                r["phases"][phase],
                arms[side, not reverse, arm]["phases"][phase],
            )
            if any(
                facts["ids"].get(role) == other_order["ids"].get(role)
                or facts["allocation"].get(role) == other_order["allocation"].get(role)
                for role in FOODS
            ):
                issues.add(f"{phase} did not cross native observer allocations")
            t[f"correct_{phase}"] += (facts["choice"] or {}).get("role") == r["target"]
    return dict(
        unresolved=sorted(issues),
        observation_comparisons=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
