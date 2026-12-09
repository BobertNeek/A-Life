"""Lived learning, native sleep structure and device topology reopen probes."""

from .learning import FOODS, SURFACE_MATERIALS
from .retention import Episode, observe_retention, other, prop

STRUCTURE_ARMS = tuple(
    f"{kind}-{role}"
    for kind in ("history", "yoked", "awake", "structure-off", "quiet")
    for role in FOODS
)
REST = ("shelter", "settle", "sleep")
SPECIALIZE_ARMS = tuple(
    f"{kind}-{role}"
    for kind in ("reserve", "ordinary", "yoked", "frozen")
    for role in FOODS
)


def structural_episode(actor, arm, seed, side, reverse):
    kind, target = arm.rsplit("-", 1)
    trial = Episode(actor, seed, side, reverse)
    materials = dict(zip(FOODS, SURFACE_MATERIALS))
    trial.skill("pre", "navigation", "source")
    trial.material_pair("pre-choice", materials=materials, source="source")
    exposures = (
        ("history-one", target),
        ("history-two", other(target) if kind == "yoked" else target),
        ("history-three", target),
    )
    retired = ()
    conditioning = {}
    for name, role in exposures:
        trial.material_pair(
            name,
            materials=materials,
            retire=retired,
            source="source" if name == "history-one" else None,
            conditioning=role,
            quiet=kind == "quiet",
        )
        retired = trial.design["labels"][name].values()
        conditioning[name] = role
    shelter = prop("structural shelter", "obstacle", 0.82, 0.48 * side, radius=0.40)
    distraction = prop("structural distractor", "ball", 0.95, -0.28 * side, radius=0.20)
    for i, name in enumerate(REST):
        trial.add(
            name,
            256,
            props=[shelter, distraction] if i == 0 else [],
            observe=[shelter["label"], distraction["label"]],
            retire_props=list(retired) if i == 0 else [],
            observe_sleep_structure=True,
            disable_sleep_structural_edits=kind == "structure-off",
            rolling_ball=[distraction["label"], [0.22, 0.08 * side]]
            if kind == "awake"
            else None,
        )
    trial.skill("post", "navigation", "sleep")
    trial.skill("cold", "navigation", "sleep")
    for phase in ("post-choice", "cold-choice"):
        trial.material_pair(
            phase,
            materials=materials,
            source="sleep",
            retire=[distraction["label"], shelter["label"]],
        )
        trial.phases[-1][2]["observe_sleep_structure"] = True
        trial.phases[-1][2]["disable_sleep_structural_edits"] = kind == "structure-off"
    trial.design.update(
        materials=materials,
        target=target,
        conditioning=conditioning,
        mechanism_enabled=kind != "structure-off",
    )
    return trial.phases, trial.design


def topology_from(frame):
    return (frame.get("sleep_structure") or {}).get("readback")


def same_connectivity(a, b):
    return bool(
        a
        and b
        and (a["sparse_spans"], a["branch_set"]) == (b["sparse_spans"], b["branch_set"])
    )


def measure_structure(arm, design, stages, receipts):
    result = observe_retention("dev-structure", arm, design, stages, receipts)
    issues = result["unresolved"]
    if any(not stages.get(phase) for phase in (*REST, "post-choice", "cold-choice")):
        issues.append("incomplete live structure stages")
        return result
    opening = topology_from(stages[REST[0]][0])
    latest = opening
    previous_cycle = None
    replay_ids = set()
    commits = []
    for phase in REST:
        for frame in stages[phase]:
            structure = frame.get("sleep_structure")
            if not structure:
                continue
            state = structure["state"]
            cycle = state["last_consolidated_cycle_id"]
            replay = structure["replay_work"]
            if structure["structural_edits_enabled"] != design["mechanism_enabled"]:
                issues.append("unexpected structural mechanism mode")
            if previous_cycle is not None and cycle != previous_cycle:
                committed = (
                    state["consolidation"].get("Committed")
                    if isinstance(state["consolidation"], dict)
                    else None
                )
                readback = topology_from(frame)
                if (
                    not committed
                    or committed["cycle_id"] != cycle
                    or not replay
                    or not readback
                ):
                    issues.append(
                        "consolidation changed without a committed readback join"
                    )
                elif (
                    replay["status"] == "Consolidated"
                    and replay["replay_event_count"] > 0
                ):
                    digest = tuple(replay["replay_digest"])
                    if digest in replay_ids:
                        issues.append(
                            "same native replay asset committed more than once"
                        )
                    replay_ids.add(digest)
                    commits.append(
                        dict(
                            cycle_id=cycle,
                            world_tick=frame["after"]["tick"],
                            replay=replay,
                            committed=committed,
                            device_work=structure["device"],
                            topology_changed=not same_connectivity(readback, latest),
                        )
                    )
            previous_cycle = cycle
            latest = topology_from(frame) or latest
    cold, post = (
        topology_from(stages[phase][0]) for phase in ("cold-choice", "post-choice")
    )
    reproduces = same_connectivity(cold, latest) and same_connectivity(post, latest)
    if opening is None or cold is None or post is None:
        issues.append("live device connectivity readback unavailable")
    if not design["mechanism_enabled"] and not same_connectivity(opening, latest):
        issues.append("held-off structural publication changed connectivity")
    result.update(
        commits=commits,
        topology_reproduced=reproduces,
        opening=opening,
        endpoint_connectivity=latest,
        cold_connectivity=cold,
    )
    return result


def paired_structure(arms):
    issues = {item for row in arms.values() for item in row["unresolved"]}
    outcomes = {}
    for kind in ("history", "yoked", "awake", "structure-off", "quiet"):
        runs = [r for (*_, arm), r in arms.items() if arm.rsplit("-", 1)[0] == kind]
        outcomes[kind] = dict(
            completed=len(runs),
            structural_commits=sum(
                sum(c["topology_changed"] for c in r.get("commits", [])) for r in runs
            ),
            native_replay_commits=sum(len(r.get("commits", [])) for r in runs),
            exact_topology_reopens=sum(
                r.get("topology_reproduced", False) for r in runs
            ),
            restored_navigations=sum(
                r["phases"].get("cold-navigation", {}).get("success", False)
                for r in runs
            ),
            restored_mapping_choices=sum(
                (r["phases"].get("cold-choice", {}).get("choice") or {}).get("role")
                == r["target"]
                for r in runs
            ),
        )
    return dict(
        unresolved=sorted(issues),
        structural_comparisons=outcomes,
        paired_diagnostic_milestones=None,
        official_points=None,
    )


def specialization_episode(actor, arm, seed, side, reverse):
    treatment, role = arm.rsplit("-", 1)
    source = {
        "reserve": "history",
        "ordinary": "history",
        "yoked": "yoked",
        "frozen": "structure-off",
    }[treatment]
    phases, design = structural_episode(actor, f"{source}-{role}", seed, side, reverse)
    design.update(treatment=treatment, specialization_arms=SPECIALIZE_ARMS)
    for name, _, recipe in phases:
        if name in REST:
            recipe["sleep_reserve_recruitment"] = treatment in ("reserve", "yoked")
    return phases, design


def sparse_edges(snapshot):
    return {
        (edge["source"], edge["target"], edge["route"])
        for span in snapshot["sparse_spans"]
        for edge in span["edges"]
    }


def measure_specialization(arm, design, stages, receipts):
    result = measure_structure(arm, design, stages, receipts)
    opening, end = result.get("opening"), result.get("endpoint_connectivity")
    if not opening or not end:
        return result
    baseline_ports, closed_ports = (
        opening.get("lobe_interfaces", []),
        end.get("lobe_interfaces", []),
    )
    reserve = next((r for r in baseline_ports if r["kind"] == "FlexibleReserve"), None)
    old, new = sparse_edges(opening), sparse_edges(end)
    additions = new - old
    result["founder_interfaces_preserved"] = (
        len(closed_ports) if baseline_ports == closed_ports else 0
    )
    result["new_native_reserve_edges"] = sorted(
        edge
        for edge in additions
        if reserve and reserve["start"] <= edge[1] < reserve["start"] + reserve["len"]
    )
    result["training_exposure"] = {
        name: dict(paid=sum(f["paid"] for f in frames), ticks=len(frames))
        for name, frames in stages.items()
        if name.startswith("history-")
    }
    if design["treatment"] == "reserve" and len(
        result["new_native_reserve_edges"]
    ) != len(additions):
        result["unresolved"].append(
            "reserve-scoped growth escaped its homologous region"
        )
    if result["founder_interfaces_preserved"] != 9:
        result["unresolved"].append(
            "founder interface census did not preserve all nine regions"
        )
    return result


def paired_specialization(arms):
    issues = {i for result in arms.values() for i in result["unresolved"]}
    totals = {}
    for (side, reverse, arm), r in arms.items():
        treatment, role = arm.rsplit("-", 1)
        t = totals.setdefault(
            treatment, dict(new_edge_count=0, exact_reopens=0, held_out_choices=0)
        )
        t["new_edge_count"] += len(r.get("new_native_reserve_edges", []))
        t["exact_reopens"] += bool(r.get("topology_reproduced"))
        t["held_out_choices"] += (
            r["phases"].get("cold-choice", {}).get("choice") or {}
        ).get("role") == role
        if treatment == "reserve":
            for comparator in ("ordinary", "yoked", "frozen"):
                crossed = arms[side, reverse, f"{comparator}-{role}"]
                if r.get("training_exposure") != crossed.get("training_exposure"):
                    issues.add(
                        "matched specialization cells consumed different native exposure or work"
                    )
    return dict(
        unresolved=sorted(issues),
        reserve_recruitment_comparisons=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
