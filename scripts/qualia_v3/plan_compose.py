"""Two competing goals, a native peer and a gate that responds to paid acts."""

from .learning import FOODS
from .population import paid
from .retention import offset, prop

COMPOSE_ARMS = ("lookahead", "yoked", "no-lookahead", "no-link")


def compose_episode(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    setup = dict(
        actor=owner,
        world_ticks=1,
        peer=dict(
            label="junction peer",
            position=offset(0.36, 1.1 * side),
            face=offset(2.8, 0.24 * side),
        ),
    )
    panel = "visible junction panel"
    objects = [prop(panel, "activity_toy", 0.94, 0.08 * side, radius=0.23)]
    lanes, links = {}, []
    sign = -1 if side < 0 else 1
    loads = []
    for i, role in enumerate(FOODS):
        lane = (0.58 if i == 0 else -0.58) * sign
        toy, food = f"junction load {role}", f"junction goal {role}"
        plate, gate = f"junction plate {role}", f"junction gate {role}"
        lanes[role] = dict(toy=toy, food=food, plate=plate, gate=gate)
        objects += [
            prop(toy, "ball", 0.61 + 0.03 * (seed % 3), lane, radius=0.25),
            prop(plate, "pressure_plate", 1.12, lane, radius=0.21),
            prop(food, "food", 2.60 + i * 0.05, lane, nutrition=0.23),
        ]
        loads.append(
            dict(
                plate=plate,
                gate=gate,
                opens_at=offset(1.91, -lane),
                minimum_load_radius=0.22,
                delay_ticks=3,
            )
        )
        objects.append(prop(gate, "obstacle", 1.92 + 0.28 * i, lane, radius=0.32))
    if arm != "no-link":
        # Either independently chosen load relocates a physical barrier into
        # the other lane, opening one approach while invalidating another.
        links.extend(loads)
    if reverse:
        objects.reverse()
    budget = 112
    challenge = dict(
        actor=owner,
        world_ticks=budget,
        spawn_props=objects,
        observe_props=[obj["label"] for obj in objects],
        pressure_links=links,
        observe_planning=True,
        enable_lookahead=arm != "no-lookahead",
        inspection_panels=[
            [panel, [0.51, 0.52, 0.52] if arm == "yoked" else [0.69, 0.24, 0.30]]
        ],
    )
    return [
        ("peer", 1, setup),
        ("junction", budget, challenge),
        ("cold", budget, challenge),
    ], dict(
        owner=owner,
        arm=arm,
        panel=panel,
        lanes=lanes,
        reopen_from={"junction": "peer", "cold": "peer"},
    )


def paid_on(frame, organism, action_ids=None, target=None):
    for event in frame["events"]:
        if not paid(event, organism, frame["tick"]):
            continue
        for c in event["channels"]:
            if c["energy"] <= 0 or not c["succeeded"]:
                continue
            if (action_ids is None or c["action"] in action_ids) and (
                target is None or target == c["target"]
            ):
                yield dict(
                    tick=frame["tick"], sequence=event["header"]["sequence_id"], **c
                )


def continuations(event, targets):
    audit = event.get("planning") or {}
    upload = {row["index"]: row for row in audit.get("uploaded", [])}
    rows = {}
    for row in (audit.get("native") or {}).get("candidates", []):
        index = row["candidate_index"]
        action, target, _ = event["candidates"][index]
        device = upload.get(index)
        if (
            action == 101
            and target in targets
            and row.get("continuation")
            and device
            and device["available"]
        ):
            rows[target] = dict(host=row, device=device)
    return rows


def observe_compose(design, stages, receipts):
    owner = design["owner"]
    peer, _ = receipts["peer"]["peer"]
    metrics, issues = {}, []
    for name in ("junction", "cold"):
        frames, receipt = stages[name], receipts[name]
        ids = dict(receipt["props"])
        toys = [ids[lane["toy"]] for lane in design["lanes"].values()]
        foods = [ids[lane["food"]] for lane in design["lanes"].values()]
        gates = {ids[lane["gate"]] for lane in design["lanes"].values()}
        panel = ids[design["panel"]]
        if receipt["source_sha256"] != receipts["peer"]["endpoint_sha256"]:
            issues.append(f"{name} did not reopen the same native independent peer")
        move = next(
            (
                link["activation"]
                for f in frames
                for link in f["pressure_gates"]
                if link["gate"] in gates and link["activation"]
            ),
            None,
        )
        movement = move["tick"] if move else float("inf")
        before = [f for f in frames if f["tick"] < movement]
        forecast = next(
            (
                dict(tick=f["tick"], sequence=e["header"]["sequence_id"], options=rows)
                for f in before
                for e in f["events"]
                if paid(e, owner, f["tick"])
                and len(rows := continuations(e, toys)) == 2
            ),
            None,
        )
        peer_acts = [
            a
            for f in before
            for a in paid_on(f, peer)
            if a["target"] in toys and a["channel"] == "Manipulation"
        ]
        enabling = [
            a
            for a in peer_acts
            if move and a["target"] == move["load"] and 1 <= movement - a["tick"] <= 4
        ]
        inspections = [
            a
            for f in frames
            for a in paid_on(f, owner, (4,), panel)
            if a["tick"] >= movement
        ]
        meals = [
            a for f in frames for a in paid_on(f, owner, (201,)) if a["target"] in foods
        ]
        revisions = [
            a
            for f in frames
            for a in paid_on(f, owner, (101,))
            if a["tick"] >= movement
            and inspections
            and a["tick"] > inspections[0]["tick"]
            and a["target"] in foods
        ]
        if design["arm"] == "no-lookahead" and forecast:
            issues.append("a depth-two alternative reached the ablated GPU frame")
        if design["arm"] == "no-link" and move:
            issues.append("gate moved with the native linkage disconnected")
        metrics[name] = dict(
            forecast=forecast,
            gate_activation=move,
            peer_acts=peer_acts,
            peer_enabling_acts=enabling,
            paid_panel_observations=inspections,
            subsequent_goal_approaches=revisions,
            meals=meals,
            goals_completed=len({m["target"] for m in meals}),
            roles=ids,
            work=sum(sum(a["energy"] for a in paid_on(f, owner)) for f in frames),
        )
    return dict(unresolved=sorted(set(issues)), phases=metrics, official_points=None)


def paired_compose(arms):
    issues = {issue for run in arms.values() for issue in run["unresolved"]}
    totals = {}
    for (side, reverse, arm), run in arms.items():
        tally = totals.setdefault(
            arm,
            dict(
                peer_gate_events=0,
                prior_rollouts=0,
                two_goal_finishes=0,
                energy_spent=0,
            ),
        )
        for name, row in run["phases"].items():
            other = arms[side, not reverse, arm]["phases"][name]
            if row["roles"]["junction load a"] == other["roles"]["junction load a"]:
                issues.add("junction load did not cross native allocation")
            tally["peer_gate_events"] += bool(row["peer_enabling_acts"])
            tally["prior_rollouts"] += bool(row["forecast"])
            tally["two_goal_finishes"] += row["goals_completed"] == 2
            tally["energy_spent"] += row["work"]
    return dict(
        unresolved=sorted(issues),
        native_compositions=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
