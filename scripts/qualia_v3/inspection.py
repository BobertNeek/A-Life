"""Physical covered-panel information seeking under ordinary GPU control."""

from .learning import FOODS, MEAL, SURFACE_MATERIALS, first_food_choice, grounded_slot
from .retention import Episode, opening_geometry, other, pair, prop

INSPECT_ARMS = tuple(
    f"{condition}-{role}"
    for condition in ("informative", "known", "unrelated", "quiet")
    for role in FOODS
)
COVER = [0.34, 0.34, 0.34]
SURPRISE = [0.95, 0.85, 0.10]


def inspect_episode(actor, arm, seed, side, reverse):
    trial = Episode(actor, seed, side, reverse)
    condition, target = arm.rsplit("-", 1)
    materials = dict(zip(FOODS, SURFACE_MATERIALS))
    history = "inspection familiar sample"
    panels = {role: f"inspection panel {role}" for role in FOODS}
    foods = {role: f"inspection food {role}" for role in FOODS}
    informative = "a" if seed == 11 else "b"
    familiar = "b" if reverse else "a"

    def tile(label, x, z, material):
        tile = prop(label, "activity_toy", x, z, radius=0.18)
        tile["surface_material"] = material
        tile["surface_color"] = [0.43, 0.43, 0.43]
        return tile

    known = panels[familiar]
    trial.add(
        "familiar",
        32,
        props=[tile(history, 0.49, 0.0, COVER), tile(known, 0.70, 0.38 * side, COVER)],
        observe=[history, known],
    )
    trial.add(
        "surprise",
        32,
        observe=[history, known],
        relative_moves=[
            dict(label=history, forward=0.49, left=0.0),
            dict(label=known, forward=-8.0, left=0.0),
        ],
        inspection_panels=[
            dict(
                label=history,
                inner_material=(
                    COVER
                    if condition == "quiet"
                    else SURPRISE
                    if condition == "unrelated"
                    else materials[target]
                ),
            )
        ],
        observe_predictions=True,
    )

    def probe(name):
        objects = []
        inner = {}
        known_move = []
        for role, x, z in pair(seed, side, reverse):
            if role == familiar:
                known_move.append(dict(label=known, forward=x * 0.61, left=z * 0.91))
            else:
                objects.append(tile(panels[role], x * 0.61, z * 0.91, COVER))
            objects.append(
                prop(
                    foods[role],
                    "food",
                    x * 1.55,
                    z * 1.58,
                    nutrition=MEAL if role == target else 0.0,
                )
            )
            objects[-1]["surface_material"] = materials[role]
            objects[-1]["surface_color"] = [0.48, 0.40, 0.33]
            inner[role] = (
                materials[target]
                if condition == "informative" and role == informative
                else materials[other(target)]
                if condition == "unrelated" and role == informative
                else COVER
            )
        if reverse:
            objects.reverse()
        trial.add(
            name,
            64,
            source="surprise",
            props=objects,
            observe=[*panels.values(), *foods.values()],
            retire_props=[history],
            relative_moves=known_move,
            inspection_panels=[
                dict(label=panels[role], inner_material=inner[role]) for role in FOODS
            ],
            observe_predictions=True,
        )

    probe("probe")
    probe("cold")
    trial.design.update(
        panels=panels,
        foods=foods,
        target=target,
        history=history,
        informative=informative,
        familiar=familiar,
        condition=condition,
    )
    return trial.phases, trial.design


def checked_reveals(frames, labels, owner):
    disclosed = {}
    for ordinal, frame in enumerate(frames):
        for panel in frame["inspection_panels"]:
            reveal = panel["reveal"]
            if panel["label"] not in labels or not reveal or panel["id"] in disclosed:
                continue
            tick, entity = frame["before"]["tick"], panel["id"]
            if reveal["tick"] != tick or reveal["actor"] != owner or not frame["paid"]:
                continue
            if not any(
                c["action"] == 4
                and c["target"] == entity
                and c["succeeded"]
                and c["contact"] == "Touch"
                and c["energy"] > 0
                for c in frame["channels"]
            ):
                continue
            c = frame["cognition"]
            before_slot = grounded_slot(frame, entity)
            after_slot = (
                grounded_slot(frames[ordinal + 1], entity)
                if ordinal + 1 < len(frames)
                else None
            )
            projection = c["prediction_projection"] or {}
            prediction = next(
                (
                    p
                    for p in projection.get("candidates", [])
                    if frame["candidate_order"][p["candidate_index"]] == [4, entity]
                ),
                None,
            )
            disclosed[entity] = dict(
                tick=tick,
                offset=ordinal,
                label=panel["label"],
                id=entity,
                material=panel["material"],
                cause=c["patch"],
                before_material=before_slot and before_slot["material"],
                next_material=after_slot and after_slot["material"],
                next_frame_tick=(
                    frames[ordinal + 1]["before"]["tick"] if after_slot else None
                ),
                prediction_error=c["prediction_error"],
                prediction_target=c["prediction_target"],
                candidate_prediction=prediction,
                gpu_cost=next(
                    (
                        p
                        for p in c["gpu_prediction_upload"]
                        if prediction
                        and p["candidate_index"] == prediction["candidate_index"]
                    ),
                    None,
                ),
            )
    return list(disclosed.values())


def measure_inspection(arm, design, stages, receipts):
    issues, facts = [], {}
    for name in ("surprise", "probe", "cold"):
        if not (frames := stages.get(name)):
            issues.append(f"{name} missing native stage")
            continue
        before = frames[0]["before"]
        labels = {o["slot"]: o["id"] for o in before["objects"]}
        targets = (
            {role: labels[label] for role, label in design["panels"].items()}
            if name != "surprise"
            else {"familiar": labels[design["history"]]}
        )
        offers = {
            role: [
                i
                for i, (act, entity) in enumerate(frames[0]["candidate_order"] or [])
                if act == 4 and target == entity
            ]
            for role, target in targets.items()
        }
        if not all(offers.values()):
            issues.append(f"{name} lacks a payable opening alternative")
        reveals = checked_reveals(
            frames,
            before_labels := {k for k, v in labels.items() if v in targets.values()},
            design["owner"],
        )
        if any(
            panel["reveal"]
            and panel["label"] in before_labels
            and all(panel["id"] != r["id"] for r in reveals)
            for f in frames
            for panel in f["inspection_panels"]
        ):
            issues.append(
                f"{name} uncovered a surface without a joined inspect receipt"
            )
        choice = (
            None
            if name == "surprise"
            else first_food_choice(
                frames, {role: labels[label] for role, label in design["foods"].items()}
            )
        )
        facts[name] = dict(
            reveals=reveals,
            choice=choice,
            offers=offers,
            targets=targets,
            geometry=opening_geometry(before, targets),
            source=receipts[name]["source_sha256"],
        )
    if (
        "probe" in facts
        and "cold" in facts
        and facts["probe"]["source"] != facts["cold"]["source"]
    ):
        issues.append("separate inspections did not reopen the same surprise boundary")
    return dict(
        unresolved=issues,
        phases=facts,
        arm=arm,
        target=design["target"],
        informative=design["panels"][design["informative"]],
        official_points=None,
    )


def paired_inspection(arms):
    missing = {u for a in arms.values() for u in a["unresolved"]}
    directed = {}
    changed = 0
    for (side, reverse, arm), evidence in arms.items():
        if not all(k in evidence["phases"] for k in ("surprise", "probe", "cold")):
            continue
        condition, role = arm.rsplit("-", 1)
        phase = evidence["phases"]["probe"]
        swapped = arms[side, not reverse, arm]["phases"].get("probe")
        matched = arms[side, reverse, f"quiet-{role}"]["phases"].get("probe")
        if swapped and phase["offers"] == swapped["offers"]:
            missing.add("mirror order did not change native candidate allocation")
        if matched and phase["geometry"] != matched["geometry"]:
            missing.add("informative and quiet opening geometry differed")
        reveals = phase["reveals"]
        if (
            reveals
            and reveals[0]["offset"] < 32
            and reveals[0]["label"] == evidence["informative"]
        ):
            directed[condition] = directed.get(condition, 0) + 1
            changed += int(
                reveals[0]["next_material"] == reveals[0]["material"]
                and reveals[0]["before_material"] != reveals[0]["material"]
            )
    return dict(
        unresolved=sorted(missing),
        directed_first_inspections=directed,
        next_perception_material_changes=changed,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
