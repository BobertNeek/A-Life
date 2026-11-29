"""Measure a same-life N2048 rebuild and research capacity continuation."""

from math import dist, remainder, tau
from struct import pack, unpack

from .learning import MEAL, SURFACE_MATERIALS
from .population import body, paid, position
from .retention import pair, prop

EXPANSION_ARMS = ("unchanged", "rebuild", "expanded")
DYNAMICS_DECISIONS = 32
POSITION_TOLERANCE_M = 0.02
YAW_TOLERANCE_RAD = 0.04
PHYSIOLOGY_TOLERANCE = 0.002
ACTIVATION_TOLERANCE = 0.03
NOVEL_MATERIALS = ((0.26, 0.35, 0.92), (0.89, 0.72, 0.15))
RETAINED_PHASES = ("retained", "cold", "continued")
NOVEL_PHASES = ("novel-before", "novel-exposure-a", "novel-exposure-b", "novel-after")


def novel_foods(name, seed, side, reverse):
    probe = name in ("novel-before", "novel-after")
    positive = (seed // 2 + (side < 0)) % 2
    # Hold the probe geometry out of training. During exposure, each material
    # appears on both sides and in both native allocation orders.
    crossed = name == "novel-exposure-b"
    distance = 1.14 if probe else 0.66
    foods = []
    for i, material in enumerate(NOVEL_MATERIALS):
        reward = i == positive
        sign = 1 if (i == 0) != crossed else -1
        scale = 1.0 + (-0.08 if reverse != crossed else 0.08) * sign
        food = prop(
            f"{name} material {i}",
            "food",
            distance * scale,
            0.32 * side * sign * scale,
            nutrition=MEAL if reward else 0.0,
        )
        food["surface_material"] = material
        foods.append(food)
    meal, foil = foods[positive]["label"], foods[1 - positive]["label"]
    if reverse != crossed:
        foods.reverse()
    return foods, (meal, foil)


def expansion_episode(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    props = []
    for index, (role, x, z) in enumerate(pair(seed, side, reverse)):
        item = prop(
            f"expansion {role}",
            "food",
            x,
            z,
            nutrition=MEAL if index == 0 else 0,
        )
        item["surface_material"] = SURFACE_MATERIALS[index]
        props.append(item)
    if reverse:
        props.reverse()
    ticks = 96
    retained = dict(
        actor=owner,
        world_ticks=ticks,
        spawn_props=props,
        observe_props=[item["label"] for item in props],
        observe_neural_work=True,
    )
    phases = []
    source = "source"
    if arm == "rebuild":
        phases.append(
            ("rebuild", 0, dict(actor=owner, world_ticks=0, rebuild_control=True))
        )
        source = "rebuild"
    immediate, cold = retained.copy(), retained.copy()
    if arm == "expanded":
        immediate.update(verify_growth_anchors=True, activate_research_growth=True)
        cold.update(growth_anchor_reopen="retained", activate_research_growth=True)
    phases.extend([("retained", ticks, immediate), ("cold", ticks, cold)])
    later_ticks = 48
    later_props = [dict(item, label=item["label"] + " continued") for item in props]
    continued = dict(
        actor=owner,
        world_ticks=later_ticks,
        spawn_props=later_props,
        observe_props=[item["label"] for item in later_props],
        observe_neural_work=True,
        retire_props=[item["label"] for item in props],
    )
    continuation_source = "retained"
    if arm == "expanded":
        continued.update(
            growth_anchor_reopen="retained",
            growth_endpoint_reopen="retained",
            activate_research_growth=True,
        )
        continuation_source = source
    phases.append(("continued", later_ticks, continued))
    phase_sources = dict(retained=source, cold=source, continued=continuation_source)
    novel_labels = {}
    previous, retired = "continued", continued["observe_props"]
    for name in NOVEL_PHASES:
        objects, novel_labels[name] = novel_foods(name, seed, side, reverse)
        count = 96 if name in NOVEL_PHASES[1:3] else 48
        recipe = dict(
            actor=owner,
            world_ticks=count,
            spawn_props=objects,
            observe_props=[item["label"] for item in objects],
            observe_neural_work=True,
            retire_props=retired,
        )
        phase_sources[name] = previous
        if arm == "expanded":
            recipe.update(
                growth_anchor_reopen="retained",
                growth_endpoint_reopen=previous,
                activate_research_growth=True,
            )
            phase_sources[name] = source
        phases.append((name, count, recipe))
        # The pretest is a separate fork. Its reward cannot enter training.
        if name != "novel-before":
            previous, retired = name, recipe["observe_props"]
    return phases, dict(
        arm=arm,
        owner=owner,
        meal="expansion a",
        foil="expansion b",
        novel_labels=novel_labels,
        continued_from=dict(
            continued="retained",
            **dict(
                zip(
                    NOVEL_PHASES,
                    ("continued", "continued", "novel-exposure-a", "novel-exposure-b"),
                )
            ),
        ),
        reopen_from=phase_sources,
    )


def measure_expansion(design, stages, receipts):
    owner = design["owner"]
    expanded = design["arm"] == "expanded"
    opening = receipts["retained"]
    issues = []
    if receipts["cold"]["source_sha256"] != opening["source_sha256"]:
        issues.append("independent probe changed the starting world checkpoint")
    if design["arm"] == "rebuild":
        rebuilt = receipts["rebuild"]
        if (
            rebuilt["opening_tick"] != rebuilt["end_tick"]
            or rebuilt["opened_creatures"] != rebuilt["closed_creatures"]
            or opening["source_sha256"] != rebuilt["endpoint_sha256"]
        ):
            issues.append("same-size rebuild changed checkpoint identity or state")
    results = {}
    for name in (*RETAINED_PHASES, *NOVEL_PHASES):
        receipt = receipts[name]
        novel_labels = design["novel_labels"].get(name)
        labels = novel_labels or tuple(
            design[role] + (" continued" if name == "continued" else "")
            for role in ("meal", "foil")
        )
        ids = [dict(receipt["props"])[label] for label in labels]
        target, foil = ids
        audit = receipt.get("growth_anchor_audit")
        decisions, meal_ticks, foil_ticks, target_slots = [], [], [], set()
        first_choice = None
        added_neurons = set()
        extra = None
        for frame in stages[name]:
            tick = frame["tick"]
            resident = body(frame, "after", owner)
            if resident is None:
                issues.append(f"{name} lost the same resident body at tick {tick}")
                break
            works = [
                work
                for work in (frame["neural_work"] or [])
                if work["organism_id_raw"] == owner and work["tick"] == tick
            ]
            events = [event for event in frame["events"] if paid(event, owner, tick)]
            if not events:
                continue
            if (
                len(works) != 1
                or len(events) != 1
                or works[0]["class_id_raw"] != (4 if expanded else 3)
            ):
                issues.append(
                    f"{name} lacks one same-life GPU work receipt at tick {tick}"
                )
                continue
            event, work = events[0], works[0]
            target_slots.update(
                slot for _, entity, slot in event["candidates"] if entity == target
            )
            actions = [
                (c["channel"], c["action"], c["target"], c["succeeded"])
                for c in event["channels"]
                if c["energy"] > 0
            ]
            available = {p["id"] for p in frame["props_before"] if not p["consumed"]}
            remaining = {p["id"] for p in frame["props_after"] if not p["consumed"]}
            contacted = available - remaining
            consumed = {
                entity for _, _, entity, succeeded in actions if succeeded
            } & contacted
            if target in consumed:
                meal_ticks.append(tick)
            if foil in consumed:
                foil_ticks.append(tick)
            options = {
                entity for action, entity, _ in event["candidates"] if action == 101
            }
            if first_choice is None and set(ids) <= options and set(ids) <= available:
                first_choice = next(
                    (
                        labels[ids.index(entity)]
                        for _, action, entity, success in actions
                        if action == 101 and entity in ids and success
                    ),
                    None,
                )
            anchors = frame.get("activation_anchors")
            if novel_labels and anchors and audit:
                if extra is None:
                    extra = set(range(len(anchors))) - set(
                        audit["neural_mapping"]["source_to_target_neurons"]
                    )
                added_neurons.update(i for i in extra if anchors[i] & 0x7FFFFFFF)
            decisions.append(
                dict(
                    tick=tick,
                    sequence=event["header"]["sequence_id"],
                    actions=actions,
                    body=resident,
                    work=work["counters"],
                    neural_cost_q24=work["neural_cost_q24"],
                    activation_anchors=anchors,
                )
            )
        if expanded:
            endpoint = receipt.get("growth_endpoint") or {}
            if (
                not audit
                or audit["old_class"] != 3
                or audit["new_class"] != 4
                or not audit["activates_larger_class"]
                or audit["organism"] != owner
                or audit["new_snapshot"] != audit["migrated_snapshot"]
                or audit["reopened_neural_asset"] != (name != "retained")
                or endpoint.get("tick") != receipt["end_tick"]
                or endpoint.get("class") != 4
                or endpoint.get("organism") != owner
            ):
                issues.append(f"{name} lacks an exact active larger-class readback")
        if name in design["continued_from"]:
            prior = receipts[design["continued_from"][name]]
            if expanded:
                closed = prior["growth_endpoint"]
                opened = receipt["reopened_growth_endpoint"] or {}
                if any(
                    opened.get(k) != closed[k]
                    for k in ("tick", "organism", "readback_digest", "world_digest")
                ):
                    issues.append(
                        f"{name} differs from its sealed world or GPU boundary"
                    )
            elif receipt["source_sha256"] != prior["endpoint_sha256"]:
                issues.append(f"{name} failed to reopen its paid endpoint")
        results[name] = dict(
            decisions=decisions,
            meal_ticks=meal_ticks,
            props=receipt["props"],
            meal_candidate_indices=sorted(target_slots),
            foil_contact_ticks=foil_ticks,
            first_qualified_approach=first_choice,
            target_label=labels[0],
            observed_active_added_neurons=len(added_neurons),
            anchor_audit=audit,
            post_stage_endpoint=receipt.get("growth_endpoint"),
            starting_creatures=receipt["opened_creatures"],
        )
    if (
        expanded
        and results["retained"]["anchor_audit"]
        and results["cold"]["anchor_audit"]
    ):
        if (
            results["retained"]["anchor_audit"]["migrated_snapshot"]
            != results["cold"]["anchor_audit"]["migrated_snapshot"]
        ):
            issues.append("cold neural asset changed old-anchor state")
    return dict(unresolved=sorted(set(issues)), phases=results, official_points=None)


def compare_dynamics(a, b):
    continuous = 0
    for left, right in zip(a, b):
        x, y = left["body"], right["body"]
        if (
            left["tick"] != right["tick"]
            or left["sequence"] != right["sequence"]
            or left["actions"] != right["actions"]
            or x["birth"] != y["birth"]
            or dist(position(x), position(y)) > POSITION_TOLERANCE_M
            or abs(remainder(x["yaw"] - y["yaw"], tau)) > YAW_TOLERANCE_RAD
            or any(
                abs(x[k] - y[k]) > PHYSIOLOGY_TOLERANCE
                for k in ("energy", "health", "hunger", "fatigue")
            )
        ):
            break
        continuous += 1
    return continuous


def activation_values(words):
    return unpack(f"<{len(words)}f", pack(f"<{len(words)}I", *words))


def compare_activation_anchors(a, b, growth=None):
    count, largest = 0, None
    prefix_within_tolerance = True
    for left, right in zip(a, b):
        source, target = left["activation_anchors"], right["activation_anchors"]
        if source is None or target is None or left["tick"] != right["tick"]:
            break
        indices = growth if growth is not None else range(len(target))
        if len(indices) != len(source) or any(i >= len(target) for i in indices):
            raise ValueError(
                "GPU activation readback does not fit its retained anchor map"
            )
        values = activation_values(target)
        delta = max(
            abs(old - values[i]) for old, i in zip(activation_values(source), indices)
        )
        largest = delta if largest is None else max(largest, delta)
        prefix_within_tolerance &= delta <= ACTIVATION_TOLERANCE
        count += prefix_within_tolerance
    return dict(
        paid_decisions_within_tolerance=count,
        maximum_absolute_delta=largest,
        tolerance=ACTIVATION_TOLERANCE,
    )


def paired_expansion(arms):
    issues = {issue for result in arms.values() for issue in result["unresolved"]}
    comparisons, novel = [], []
    for side, reverse in sorted({(s, r) for s, r, _ in arms}):
        base, sham, larger = [
            arms[side, reverse, arm]["phases"] for arm in EXPANSION_ARMS
        ]
        opposite = arms[side, not reverse, "expanded"]["phases"]["retained"]
        active = larger["retained"]
        if dict(active["props"])["expansion a"] == dict(opposite["props"])[
            "expansion a"
        ] or (active["meal_candidate_indices"] == opposite["meal_candidate_indices"]):
            issues.add(
                "retained food did not cross its native entity and candidate allocation"
            )
        for phase in RETAINED_PHASES:
            a, b, c = (result[phase] for result in (base, sham, larger))
            if phase != "continued" and (
                a["starting_creatures"] != b["starting_creatures"]
                or a["starting_creatures"] != c["starting_creatures"]
            ):
                issues.add("controls did not begin from the same retained-life state")
            comparisons.append(
                dict(
                    side=side,
                    reverse=reverse,
                    phase=phase,
                    consecutive_matching_sham_decisions=compare_dynamics(
                        a["decisions"], b["decisions"]
                    ),
                    consecutive_matching_larger_decisions=compare_dynamics(
                        a["decisions"], c["decisions"]
                    ),
                    sham_activations=compare_activation_anchors(
                        a["decisions"], b["decisions"]
                    ),
                    larger_activations=compare_activation_anchors(
                        a["decisions"],
                        c["decisions"],
                        c["anchor_audit"]["neural_mapping"]["source_to_target_neurons"],
                    ),
                    target_decisions=DYNAMICS_DECISIONS,
                    retained_meals=[len(result["meal_ticks"]) for result in (a, b, c)],
                    gpu_cost_q24=[
                        sum(d["neural_cost_q24"] for d in result["decisions"])
                        for result in (a, b, c)
                    ],
                )
            )
        rows = {}
        for arm, result in zip(EXPANSION_ARMS, (base, sham, larger)):
            rows[arm] = {}
            for phase in NOVEL_PHASES:
                row = result[phase]
                overall_work = sum(d["neural_cost_q24"] for d in row["decisions"])
                rows[arm][phase] = dict(
                    paid_decisions=len(row["decisions"]),
                    gpu_cost_q24=overall_work,
                    active_synapse_visits=sum(
                        d["work"]["synapse_ops"] for d in row["decisions"]
                    ),
                    meals=len(row["meal_ticks"]),
                    foil_contacts=len(row["foil_contact_ticks"]),
                    qualified_choice=(
                        None
                        if row["first_qualified_approach"] is None
                        else row["first_qualified_approach"] == row["target_label"]
                    ),
                    observed_active_added_neurons=row["observed_active_added_neurons"],
                )
        novel.append(dict(side=side, reverse=reverse, arms=rows))
    return dict(
        unresolved=sorted(issues),
        comparisons=comparisons,
        novel_skill=novel,
        official_points=None,
    )
