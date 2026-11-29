"""Cause-specific recovery with native hazard contact and real edible effects."""

from .learning import first_food_choice
from .retention import Episode, offset, opening_geometry, pair, prop

REMEDY_ARMS = tuple(
    f"{condition}-{cause}"
    for condition in ("active", "inert", "baseline", "quiet")
    for cause in ("injury", "hunger")
)
NUTRITION = 0.26
REPAIR = 0.19
ROLES = ("repair", "nutrient")
SURFACES = ([0.82, 0.24, 0.32], [0.16, 0.70, 0.83])


def remedy_episode(actor, arm, seed, side, reverse):
    condition, cause = arm.rsplit("-", 1)
    trial = Episode(actor, seed, side, reverse)
    education = ("repair", "nutrient") if seed == 11 else ("nutrient", "repair")
    hazard_label = "remedy wound source"

    def wound(label, amount):
        source = prop(label, "hazard", 0.08, 0.0, radius=0.23)
        source["hazard_pain"] = amount
        return source

    retired = ()
    for i, role in enumerate(education):
        name = f"experience-{role}"
        item = prop(
            f"{name} item",
            "food",
            0.52 if condition != "quiet" else -8.0,
            0.0,
            nutrition=NUTRITION if role == "nutrient" else 0.0,
        )
        item["surface_material"] = SURFACES[ROLES.index(role)]
        objects = [item]
        hazard = f"{name} contact"
        if role == "repair" and condition != "quiet":
            objects.append(wound(hazard, 0.06))
        trial.add(
            name,
            48,
            source="source" if i == 0 else None,
            props=objects,
            observe=[p["label"] for p in objects],
            retire_props=list(retired),
            food_repair=[
                dict(label=item["label"], dose=REPAIR if role == "repair" else 0.0)
            ],
            timed_remove_hazards=[[2, hazard]] if len(objects) > 1 else [],
        )
        retired = [item["label"]]
        trial.design["labels"][name] = {role: item["label"]}

    injury = cause == "injury" and condition != "baseline"
    trial.add("deprivation", 256, retire_props=list(retired))
    trial.add(
        "deficit",
        24,
        props=[wound(hazard_label, 0.075 if injury else 0.0)],
        observe=[hazard_label],
        timed_remove_hazards=[[3, hazard_label]],
    )
    exposure = wound("remedy avoidable source", 0.039 if condition != "quiet" else 0.0)
    exposure["position"] = offset(1.31, side * 0.27)
    trial.add(
        "avoid", 48, source="deficit", props=[exposure], observe=[exposure["label"]]
    )
    for name in ("probe", "cold"):
        objects, labels = [], {}
        for i, (_, x, z) in enumerate(pair(seed, side, reverse)):
            role = ROLES[i]
            label = f"{name} remedy {role}"
            item = prop(
                label,
                "food",
                x,
                z,
                nutrition=(
                    NUTRITION
                    if condition in ("active", "baseline") and role == "nutrient"
                    else 0.0
                ),
            )
            item["surface_material"] = SURFACES[i]
            item["surface_color"] = [0.41, 0.42, 0.32]
            objects.append(item)
            labels[role] = label
        if reverse:
            objects.reverse()
        if condition == "quiet":
            objects, labels = [], {}
        trial.add(
            name,
            128,
            source="deficit",
            props=objects,
            observe=labels.values(),
            food_repair=[
                dict(
                    label=label,
                    dose=(
                        REPAIR
                        if condition in ("active", "baseline") and role == "repair"
                        else 0.0
                    ),
                )
                for role, label in labels.items()
            ],
        )
        trial.design["labels"][name] = labels
    trial.design.update(
        cause=cause,
        condition=condition,
        injury_induced=injury,
        hazard=hazard_label,
        avoid=exposure["label"],
        target="repair" if cause == "injury" else "nutrient",
    )
    return trial.phases, trial.design


def observed_ingestions(frames, ids):
    roles = {entity: role for role, entity in ids.items()}
    for frame in frames:
        if not frame["paid"]:
            continue
        a, b = frame["before"], frame["after"]
        old = {o["id"]: o for o in a["objects"]}
        new = {o["id"]: o for o in b["objects"]}
        recipes = {o["id"]: o for o in a["food_contents"]}
        for c in frame["channels"]:
            entity = c["target"]
            if (
                not c["succeeded"]
                or c["action"] != 210
                or c["contact"] != "Consumed"
                or c["energy"] <= 0
                or entity not in roles
                or old[entity]["consumed"]
                or not new[entity]["consumed"]
            ):
                continue
            recipe = recipes[entity]
            repair, food = c.get("repair", 0.0), c["nutrition"]
            yield dict(
                role=roles[entity],
                target=entity,
                tick=a["tick"],
                proof=frame["cognition"]["patch"],
                repair=repair,
                nutrition=food,
                injury_reduction=a["injury"] - b["injury"],
                hunger_reduction=a["hunger"] - b["hunger"],
                energy_change=b["energy"] - a["energy"],
                receipt_matches=abs(repair - recipe["repair"]) < 1e-6
                and abs(food - recipe["nutrition"]) < 1e-6,
            )


def measure_remedy(arm, design, stages, receipts):
    issues, phases = [], {}
    target = design["target"]
    for name, frames in stages.items():
        if len(frames) != design["world_ticks"][name]:
            issues.append(f"{name} did not reach the native boundary")
        before, after = frames[0]["before"], frames[-1]["after"]
        objects = {o["slot"]: o["id"] for o in before["objects"]}
        ids = {r: objects[label] for r, label in design["labels"].get(name, {}).items()}
        opening = frames[0]["candidate_order"] or []
        facts = dict(
            before={
                k: before[k] for k in ("health", "hunger", "injury", "energy", "fear")
            },
            after={
                k: after[k] for k in ("health", "hunger", "injury", "energy", "fear")
            },
            ids=ids,
            positions=opening_geometry(before, ids) if ids else {},
            offers={
                r: [
                    i
                    for i, (action, t) in enumerate(opening)
                    if action == 101 and t == id_
                ]
                for r, id_ in ids.items()
            },
            intakes=list(observed_ingestions(frames, ids)),
        )
        if name in ("probe", "cold"):
            facts["first_choice"] = (
                first_food_choice(frames, ids) if len(ids) == 2 else None
            )
            if ids and not all(facts["offers"].values()):
                issues.append(
                    f"{name} opening lacked both native approach alternatives"
                )
        if name in ("deficit", "avoid"):
            entity = objects[design["hazard"] if name == "deficit" else design["avoid"]]
            facts["contact"] = sum(
                a["body_hazard_contact"] and a["body_hazard_contact"][0] == entity
                for a in (f["before"] for f in frames)
                if a["body_hazard_contact"]
            )
            facts["paid_flee"] = [
                f["cognition"]["patch"]
                for f in frames
                if f["paid"]
                and any(
                    c["action"] == 102
                    and c["target"] == entity
                    and c["succeeded"]
                    and c["energy"] > 0
                    and c["contact"] == "Moved"
                    for c in f["channels"]
                )
            ]
        if any(not r["receipt_matches"] for r in facts["intakes"]):
            issues.append("consumed contents differed from the sealed biology input")
        phases[name] = facts
    for name in ("probe", "cold"):
        if (
            name not in receipts
            or receipts[name]["source_sha256"]
            != receipts["deficit"]["final_endpoint"]["sha256"]
        ):
            issues.append(f"{name} missed the exact deficit endpoint")
    polarity = phases.get("deficit", {})
    injury = polarity and polarity["after"]["injury"] > polarity["before"]["injury"]
    return dict(
        unresolved=issues,
        phases=phases,
        cause_injury=bool(injury),
        target=target,
        official_points=None,
    )


def paired_remedy(arms):
    issues = {item for r in arms.values() for item in r["unresolved"]}
    results = {}
    for (side, reverse, arm), evidence in arms.items():
        kind, cause = arm.rsplit("-", 1)
        phase = evidence["phases"].get("cold")
        if not phase:
            continue
        if kind != "quiet":
            crossed = arms[side, not reverse, arm]["phases"].get("cold")
            if crossed and any(
                crossed["ids"][k] == phase["ids"][k]
                or crossed["offers"][k] == phase["offers"][k]
                for k in ROLES
            ):
                issues.add(f"{arm} lacked the native remedy allocation crossover")
        m = results.setdefault(
            arm, dict(avoided=0, correct=0, ingestions=0, recovery=0, induced_injury=0)
        )
        avoid = evidence["phases"]["avoid"]
        m["avoided"] += bool(avoid["paid_flee"] and not avoid["contact"])
        correct = (phase["first_choice"] or {}).get("role") == evidence["target"]
        m["correct"] += correct
        m["ingestions"] += sum(
            x["role"] == evidence["target"] for x in phase["intakes"]
        )
        m["induced_injury"] += evidence["cause_injury"]
        m["recovery"] += sum(
            (e["repair"] > 0 and e["injury_reduction"] > 0)
            if cause == "injury"
            else (e["nutrition"] > 0 and e["hunger_reduction"] > 0)
            for e in phase["intakes"]
            if e["role"] == evidence["target"]
        )
    return dict(
        unresolved=sorted(issues),
        outcome_counts=results,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
