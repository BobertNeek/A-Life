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
    return phases, dict(
        arm=arm,
        owner=owner,
        meal="expansion a",
        foil="expansion b",
        reopen_from=dict(retained=source, cold=source, continued=continuation_source),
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
    for name in ("retained", "cold", "continued"):
        receipt = receipts[name]
        label = design["meal"] + (" continued" if name == "continued" else "")
        target = dict(receipt["props"])[label]
        audit = receipt.get("growth_anchor_audit")
        decisions, meal_ticks, target_slots = [], [], set()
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
            present = any(
                p["id"] == target and not p["consumed"] for p in frame["props_before"]
            )
            remains = any(
                p["id"] == target and not p["consumed"] for p in frame["props_after"]
            )
            if (
                present
                and not remains
                and any(
                    entity == target and succeeded
                    for _, _, entity, succeeded in actions
                )
            ):
                meal_ticks.append(tick)
            decisions.append(
                dict(
                    tick=tick,
                    sequence=event["header"]["sequence_id"],
                    actions=actions,
                    body=resident,
                    work=work["counters"],
                    neural_cost_q24=work["neural_cost_q24"],
                    activation_anchors=frame.get("activation_anchors"),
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
        if name == "continued":
            retained = receipts["retained"]
            if expanded:
                closed = retained["growth_endpoint"]
                opened = receipt["reopened_growth_endpoint"] or {}
                if any(
                    opened.get(k) != closed[k]
                    for k in ("tick", "organism", "readback_digest", "world_digest")
                ):
                    issues.append(
                        "cold continuation differs from the post-growth world or GPU boundary"
                    )
            elif receipt["source_sha256"] != retained["endpoint_sha256"]:
                issues.append("cold control failed to reopen its paid endpoint")
        results[name] = dict(
            decisions=decisions,
            meal_ticks=meal_ticks,
            props=receipt["props"],
            meal_candidate_indices=sorted(target_slots),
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
    comparisons = []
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
        for phase in ("retained", "cold", "continued"):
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
    return dict(
        unresolved=sorted(issues), comparisons=comparisons, official_points=None
    )
