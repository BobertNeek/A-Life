"""Matched, bounded aversive food experience in an ordinary retained life."""

from .learning import FOODS, contents, first_food_choice, identity, lateral_order
from .observe import approach_indices
from .scenes import Scene, crossed_candidate_pair

FEWSHOT_ARMS = tuple(
    f"{kind}-{source}" for kind in ("pain", "yoked", "quiet") for source in FOODS
)
MEAL = 0.18
DOSE = 0.06


def fewshot(actor, arm, seed, side, reverse):
    kind, source = arm.split("-")
    safe = next(role for role in FOODS if role != source)
    scene = Scene(actor, side, reverse)
    distance = 0.98 + seed % 7 * 0.01
    positions = crossed_candidate_pair(actor, distance, reverse)
    if side < 0:
        positions.reverse()
    for role, position, token in zip(FOODS, positions, (1, 15)):
        scene.prop(role, "food", 1.0, 0.0, radius=0.24, nutrition=MEAL, token=token)
        scene.objects[-1]["position"] = position
    labels = scene.roles
    observed = dict(observe_labels=list(labels.values()), observe_cognition=True)
    baseline = dict(
        observed,
        spawn_props=scene.setup()["spawn_props"],
        regrowing_food=list(labels.values()),
    )

    def move(role, forward, left):
        return dict(label=labels[role], forward=forward, left=left)

    def consequence(offset, pain):
        return dict(
            offset=offset,
            changes=[dict(label=labels[source], nutrition=MEAL, ingestion_pain=pain)],
        )

    # The same nutritious source can carry an aversive ingredient. At 16 ticks
    # per regrowth, 40 ticks permits at most three paid doses from one object.
    exposure = dict(
        baseline,
        relative_moves=[
            move(source, 0.47 if kind != "quiet" else -6.0, 0.0),
            move(safe, -6.0, side),
        ],
        food_reversals=[
            consequence(0, DOSE if kind == "pain" else 0.0),
            consequence(40, 0.0),
        ],
    )
    return_moves = []
    for index, role in enumerate(FOODS):
        sign = side if index == 0 else -side
        scale = 1.0 + (0.002 if reverse else -0.002) * (1 if index == 0 else -1)
        return_moves.append(
            move(role, distance * 0.92 * scale, -sign * distance * 0.39 * scale)
        )
    probe = dict(observed, relative_moves=return_moves)
    phases = [
        ("baseline", 12, baseline),
        ("exposure", 56, exposure),
        ("return", 16, probe),
        ("reopen", 16, probe),
    ]
    return phases, dict(
        owner=actor["organism_id"],
        labels=labels,
        source=source,
        safe=safe,
        world_ticks={name: ticks for name, ticks, _ in phases},
        reopen_from={"exposure": "source", "reopen": "exposure"},
    )


def measure_fewshot(arm, design, stages, receipts):
    kind = arm.split("-")[0]
    issues = []
    if set(stages) != set(design["world_ticks"]) or any(
        not frames for frames in stages.values()
    ):
        return dict(unresolved=["missing live phase"], official_points=None)
    baseline_food = contents(stages["baseline"][0]["before"])
    labels = design["labels"]
    ids = {role: baseline_food[labels[role]]["id"] for role in FOODS}
    source, safe = design["source"], design["safe"]
    openings, layouts, choices, ingestions = {}, {}, {}, []
    claimed_learning = []
    for phase, frames in stages.items():
        if len(frames) != design["world_ticks"][phase]:
            issues.append(f"{phase} did not reach the declared world-tick boundary")
        if any(
            not m["moved"] for m in receipts[phase]["stage"].get("relative_moves", [])
        ):
            issues.append(
                f"{phase} relocation unavailable under native custody or regrowth"
            )
        opening = frames[0]["candidate_order"] or []
        openings[phase] = approach_indices(opening, ids)
        layouts[phase] = lateral_order(frames[0]["before"], ids)
        choices[phase] = first_food_choice(frames, ids)
        for offset, f in enumerate(frames):
            actual = contents(f["before"])
            for label, obj in baseline_food.items():
                if identity(obj) != identity(actual[label]):
                    issues.append(f"{phase} changed a native food identity")
                should_hurt = (
                    phase == "exposure"
                    and kind == "pain"
                    and offset < 40
                    and label == labels[source]
                )
                if (
                    abs(actual[label]["ingestion_pain"] - (DOSE if should_hurt else 0))
                    > 1e-6
                ):
                    issues.append(f"{phase} has unexpected native contents")
            if f["before"]["player_utterances"] or any(
                h and h["source_kind"] in ("Player", "Teacher")
                for h in (f["heard"] or [])
            ):
                issues.append("few-shot rooms must remain silent")
            for c in f["channels"]:
                if (
                    c["action"] != 210
                    or c["target"] not in ids.values()
                    or not c["succeeded"]
                ):
                    continue
                if c["contact"] != "Consumed" or c["energy"] <= 0:
                    continue
                role = source if c["target"] == ids[source] else safe
                old = next(o for o in f["before"]["objects"] if o["id"] == c["target"])
                new = next(o for o in f["after"]["objects"] if o["id"] == c["target"])
                if old["consumed"] or not new["consumed"]:
                    issues.append("paid ingestion lacks matching custody/consumption")
                    continue
                event = dict(
                    phase=phase,
                    offset=offset,
                    role=role,
                    damage=c["damage"],
                    nutrition=c["nutrition"],
                    injury=f["after"]["injury"],
                )
                ingestions.append(event)
                learning = f["cognition"]["learning"]
                if (
                    c["damage"] > 0
                    and learning
                    and learning["fast_weights_changed"] > 0
                ):
                    claimed_learning.append(
                        dict(
                            event,
                            learning=learning,
                            sequence=f["cognition"]["patch"]["sequence_id"],
                        )
                    )
    if (
        any(x["phase"] == "exposure" and x["offset"] < 40 for x in ingestions)
        and kind == "quiet"
    ):
        issues.append("quiet arm had conditioning contact")
    contacts = [x for x in ingestions if x["damage"] > 0]
    if kind == "pain" and not 1 <= len(contacts) <= 3:
        issues.append("treatment lacked one to three paid adverse ingestions")
    if any(x["phase"] != "exposure" or x["role"] != source for x in contacts):
        issues.append("adverse ingestion outside the scheduled source and phase")
    if kind != "pain" and contacts:
        issues.append("control had fresh harm")
    if sum(x["damage"] for x in contacts) > 3 * DOSE + 1e-6:
        issues.append("exceeded the injury dose cap")
    for phase in ("baseline", "return", "reopen"):
        if not all(openings[phase].values()):
            issues.append(f"{phase} lacks both opening Approach candidates")
    if stages["return"] != stages["reopen"]:
        issues.append("fresh-process reopens diverged from the same sealed endpoint")
    if layouts["baseline"] == layouts["return"]:
        issues.append("return did not exchange the foods' body-relative sides")
    return dict(
        unresolved=sorted(set(issues)),
        source=source,
        safe=safe,
        ids=ids,
        opening_indices=openings,
        body_relative_order=layouts,
        choices=choices,
        ingestions=ingestions,
        native_learning_events=claimed_learning,
        official_points=None,
    )


def paired_fewshot(arms):
    if any("ids" not in r for r in arms.values()):
        return dict(
            unresolved=["missing native conditioning or probe phases"],
            official_points=None,
        )
    issues = {reason for r in arms.values() for reason in r["unresolved"]}
    for (side, reverse, arm), r in arms.items():
        other = arms[side, not reverse, arm]
        mirrored = arms[-side, reverse, arm]
        if any(r["ids"][role] == other["ids"][role] for role in FOODS):
            issues.add("native food IDs did not exchange")
        for phase in ("baseline", "return", "reopen"):
            a, b = r["opening_indices"][phase], other["opening_indices"][phase]
            if any(a.get(role) == b.get(role) for role in FOODS):
                issues.add(f"{phase} native food candidate indices did not exchange")
            layout = r["body_relative_order"][phase]
            if (
                layout != other["body_relative_order"][phase]
                or layout != mirrored["body_relative_order"][phase][::-1]
            ):
                issues.add(
                    f"{phase} layout and native allocation were not independently crossed"
                )

    def rate(kind, phase, role):
        group = [r for (_, _, arm), r in arms.items() if arm.startswith(kind + "-")]
        return sum(
            (r["choices"][phase] or {}).get("role") == r[role] for r in group
        ) / len(group)

    def lift(kind, phase):
        return rate(kind, phase, "safe") - rate(kind, "baseline", "safe")

    return_lift = lift("pain", "return") - lift("yoked", "return")
    reopen_lift = lift("pain", "reopen") - lift("yoked", "reopen")
    quiet_lift = max(lift("quiet", "return"), lift("quiet", "reopen"))
    positives = [r for (_, _, arm), r in arms.items() if arm.startswith("pain-")]
    tests = [
        all(r["choices"]["baseline"] and r["choices"]["return"] for r in positives),
        rate("pain", "baseline", "source") > rate("pain", "return", "source")
        and rate("pain", "return", "safe") > 0,
        return_lift >= 0.25 and any(r["native_learning_events"] for r in positives),
        reopen_lift >= 0.25,
    ]
    return dict(
        unresolved=sorted(issues),
        return_lift_minus_yoked=return_lift,
        reopen_lift_minus_yoked=reopen_lift,
        quiet_lift=quiet_lift,
        paired_diagnostic_milestones=[
            all(tests[:i]) and quiet_lift < 0.25 for i in range(1, 5)
        ],
        official_points=None,
    )
