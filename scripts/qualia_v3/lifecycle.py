"""Disclosed newborn recombination trials with genetic and live save evidence."""

from .learning import FOODS, SURFACE_MATERIALS
from .population import NURSERY_BODY_TRAITS, paid
from .retention import offset, pair, prop

CROSS_ARMS = ("cross", "incompatible", "unbred")


def cross_episode(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    label = "cross parent"
    assembly = dict(
        actor=owner,
        world_ticks=1,
        peer=dict(
            label=label,
            position=offset(1.25, 0.18 * side),
            face=offset(2.8, 0.24 * side),
            founder=dict(
                seed=seed * 23 + side + 10,
                distinct_dependency=arm == "incompatible",
                standing_variation=NURSERY_BODY_TRAITS,
            ),
        ),
    )
    birth = dict(actor=owner, world_ticks=1)
    if arm != "unbred":
        birth["managed_cross"] = dict(peer_label=label, peer_is_first=reverse)
    phases = [("parents", 1, assembly), ("birth", 1, birth)]
    targets = {}
    for name in ("probe", "cold"):
        props = []
        for role, x, z in pair(seed, side, reverse):
            food = prop(f"cross {role}", "food", x * 0.68, z * 0.84, nutrition=0.25)
            food["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            props.append(food)
            targets[role] = food["label"]
        if reverse:
            props.reverse()
        phases.append(
            (
                name,
                32,
                dict(
                    actor=owner,
                    world_ticks=32,
                    spawn_props=props,
                    observe_props=list(targets.values()),
                    scene_peer="@offspring" if arm == "cross" else label,
                ),
            )
        )
    return phases, dict(
        owner=owner,
        arm=arm,
        targets=targets,
        reopen_from={"probe": "birth", "cold": "birth"},
    )


def measure_cross(design, stages, receipts):
    arm, issues = design["arm"], []
    cross = receipts["birth"]["managed_cross"]
    outcome = cross["outcome"] if cross else {}
    child = outcome.get("organism")
    expected = {
        "cross": bool(child),
        "incompatible": bool(outcome.get("rejected")),
        "unbred": not cross,
    }
    if not expected[arm]:
        issues.append("unexpected native breeding outcome")
    opening = {c["id"]: c for c in receipts["birth"]["opened_creatures"]}
    closing = {c["id"]: c for c in receipts["birth"]["closed_creatures"]}
    if set(closing) - set(opening) != ({child} if child else set()):
        issues.append("population change did not match the native breeding transaction")
    if child and (
        len(set(outcome["parents"])) != 2
        or not closing[child]["gpu_checkpoint_present"]
    ):
        issues.append(
            "offspring lacked distinct parental genetics or a live GPU checkpoint"
        )
    results = {}
    for name in ("probe", "cold"):
        if name not in receipts:
            continue
        receipt = receipts[name]
        if receipt["source_sha256"] != receipts["birth"]["endpoint_sha256"] or (
            {c["id"]: c for c in receipt["opened_creatures"]} != closing
        ):
            issues.append(
                f"{name} did not open exact admitted genotypes and dependencies"
            )
        target_ids = {
            role: dict(receipt["props"])[label]
            for role, label in design["targets"].items()
        }
        options, actions = {}, []
        for f in stages[name]:
            for e in f["events"]:
                if not child or not paid(e, child, f["tick"]):
                    continue
                if not options:
                    options = {
                        r: [
                            index
                            for a, t, index in e["candidates"]
                            if a == 101 and t == id_
                        ]
                        for r, id_ in target_ids.items()
                    }
                for c in e["channels"]:
                    if c["succeeded"] and c["energy"] > 0:
                        actions.append(
                            dict(
                                tick=f["tick"], sequence=e["header"]["sequence_id"], **c
                            )
                        )
            if f["teacher_emissions"]:
                issues.append(
                    "teacher emitted during the independent live newborn probe"
                )
        if child and not actions:
            issues.append(f"{name} lacked paid newborn sensorimotor evidence")
        results[name] = dict(
            targets=target_ids, candidate_indices=options, paid_actions=actions
        )
    return dict(
        unresolved=sorted(set(issues)),
        cross=cross,
        probes=results,
        child=closing.get(child),
        official_points=None,
    )


def paired_cross(arms):
    issues = {i for result in arms.values() for i in result["unresolved"]}
    births, rejections = [], 0
    for (side, reverse, arm), result in arms.items():
        if arm == "incompatible":
            rejections += bool(
                (result["cross"] or {}).get("outcome", {}).get("rejected")
            )
        if arm != "cross" or not result["child"]:
            continue
        other = arms[side, not reverse, arm]
        if other["cross"] and result["cross"]["parents"] != list(
            reversed(other["cross"]["parents"])
        ):
            issues.add("the native managed request kept the same parental role order")
        for name, probe in result["probes"].items():
            control = other["probes"].get(name)
            if control is None:
                issues.add("paired allocation did not independently admit the newborn")
                continue
            if any(
                probe["targets"][role] == control["targets"][role]
                for role in probe["targets"]
            ):
                issues.add("offspring probe targets did not cross native allocation")
        births.append(result["child"]["genome"])
    return dict(
        unresolved=sorted(issues),
        derived_births=births,
        rejections=rejections,
        distinct_derived_genomes=len(set(births)),
        paired_diagnostic_milestones=None,
        official_points=None,
    )
