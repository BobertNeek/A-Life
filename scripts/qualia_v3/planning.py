"""Unseen two-turn geometry with native bounded counterfactual evidence."""

from math import cos, sin

from .prediction import projected_options
from .retention import Episode, pair, prop

TRANSFER_ARMS = ("lookahead", "one-step", "low-visibility", "quiet")


def planning_transfer(actor, arm, seed, side, reverse):
    trial = Episode(actor, seed, side, reverse)
    trial.skill("old", "navigation", "source")
    marker_labels = {"a": "junction landmark a", "b": "junction landmark b"}
    objects = []
    for role, x, z in pair(seed, side, reverse):
        marker = prop(
            marker_labels[role], "activity_toy", x * 1.05, z * 1.68, radius=0.20
        )
        marker["surface_color"] = [0.42, 0.44, 0.47]
        objects.append(marker)
    if reverse:
        objects.reverse()
    trial.add(
        "unseen",
        256,
        source="old-navigation",
        nav=dict(
            kind="two_turn_maze"
            if arm == "low-visibility"
            else "two_turn_visible_maze",
            rotation_radians=(0.09 if seed == 11 else -0.14) * (-1 if reverse else 1),
            mirror=side < 0,
            prey_speed_per_tick=0.0,
        ),
        props=objects if arm != "quiet" else [],
        observe=marker_labels.values() if arm != "quiet" else [],
        observe_predictions=True,
        enable_candidate_lookahead=arm != "one-step",
    )
    trial.design.update(
        markers=marker_labels if arm != "quiet" else {}, side=side, arm=arm
    )
    return trial.phases, trial.design


def local_position(frame, setup):
    p, _ = frame["pose"]
    origin, yaw = setup["origin"], setup["geometry_yaw"]
    x, z = p["x"] - origin["x"], p["z"] - origin["z"]
    sign = -1 if setup["spec"]["mirror"] else 1
    return x * cos(yaw) + z * sin(yaw), sign * (z * cos(yaw) - x * sin(yaw))


def measure_transfer_plan(design, stages, receipts):
    if not stages.get("unseen"):
        return dict(
            unresolved=["missing native planning interval"], official_points=None
        )
    frames = stages["unseen"]
    receipt = receipts["unseen"]
    setup, outcome = receipt["navigation_task_setup"], receipt["navigation_task_result"]
    witness = setup.get("route_witness")
    issues = []
    if design["arm"] != "low-visibility" and (
        not witness or witness["verified_segments"] != len(witness["lane_centres"]) - 1
    ):
        issues.append("physical route witness failed the ordinary clearance check")
    ids = {obj["slot"]: obj["id"] for obj in frames[0]["before"]["objects"]}
    target_ids = {role: ids[label] for role, label in design["markers"].items()}
    crossing = None
    before_choice = None
    for f in frames:
        if not f["paid"]:
            continue
        options = projected_options(f, target_ids)
        if target_ids and set(options) == set(target_ids.values()):
            before_choice = dict(
                tick=f["before"]["tick"],
                sequence=f["cognition"]["patch"],
                alternatives=options,
            )
        a, b = local_position(f["before"], setup), local_position(f["after"], setup)
        if a[0] < 1.15 <= b[0] and any(
            c["channel"] == "Locomotion"
            and c["energy"] > 0
            and c["succeeded"]
            and c["contact"] == "Moved"
            for c in f["channels"]
        ):
            lane = a[1] + (b[1] - a[1]) * (1.15 - a[0]) / (b[0] - a[0])
            crossing = dict(
                tick=f["before"]["tick"],
                lateral=lane,
                sequence=f["cognition"]["patch"],
                feasible=lane > 0.35,
            )
            break
    raw = (before_choice or {}).get("alternatives", {})
    valid = [
        alternative["host"]["continuation"]
        for alternative in raw.values()
        if alternative["host"].get("continuation")
        and alternative["device"]
        and alternative["device"]["schema_version"] == 1
        and alternative["device"]["forecast_available"]
    ]
    if design["arm"] == "lookahead" and len(valid) < 2:
        issues.append(
            "fewer than two grounded counterfactuals reached the native decoder"
        )
    if design["arm"] == "one-step" and valid:
        issues.append("a second step entered the one-step comparison")
    distinct = bool(
        len(valid) == 2
        and (
            valid[0]["prediction"]["predicted_successor"]
            != valid[1]["prediction"]["predicted_successor"]
        )
    )
    return dict(
        unresolved=issues,
        crossing=crossing,
        prechoice=before_choice,
        ids=target_ids,
        native_route=outcome,
        verified_witness=witness,
        projected_alternatives=len(valid),
        settled_alternatives_distinct=distinct,
        route_ratio=outcome["path_length"] / witness["length_m"] if witness else None,
        official_points=None,
    )


def paired_transfer_plan(arms):
    issues = {item for r in arms.values() for item in r["unresolved"]}
    measures = {}
    for (side, reverse, arm), result in arms.items():
        if "native_route" not in result:
            continue
        swapped = arms[side, not reverse, arm]
        if (
            result["ids"]
            and "ids" in swapped
            and any(
                result["ids"][role] == swapped["ids"][role] for role in result["ids"]
            )
        ):
            issues.add("landmark identity did not cross native allocation")
        t = measures.setdefault(
            arm,
            dict(
                valid_first_crossings=0,
                traversed=0,
                resolved_second_junctions=0,
                distinct_rollouts=0,
            ),
        )
        t["valid_first_crossings"] += (result["crossing"] or {}).get("feasible", False)
        t["traversed"] += result["native_route"]["traversed"]
        t["resolved_second_junctions"] += (
            result["native_route"]["maze_gates_completed"] == 2
        )
        t["distinct_rollouts"] += result["settled_alternatives_distinct"]
    return dict(
        unresolved=sorted(issues),
        transfer_comparisons=measures,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
