"""Cross appearance and surface temperature between adverse food and new hazards."""

from .danger import DOSE, MEAL
from .learning import (
    SURFACE_MATERIALS,
    contents,
    grounded_slot,
    lateral_order,
    matches_material,
)
from .scenes import Scene

TRANSFER_ARMS = ("transfer", "harmless-match", "cold-pain", "quiet")
HAZARDS = ("a", "b")


def transfer(actor, arm, seed, side, reverse):
    temperature = 0.58 if seed == 11 else -0.58
    training_material = SURFACE_MATERIALS[seed == 29]
    session = Scene(actor, side, reverse)
    conditioning = session.prop("food", "food", 0.47, 0.0, radius=0.24, nutrition=MEAL)
    session.objects[-1].update(
        surface_temperature=temperature, surface_material=training_material
    )
    training = {
        "spawn_props": session.setup()["spawn_props"],
        "observe_labels": [conditioning],
        "regrowing_food": [conditioning],
        "observe_cognition": True,
        "relative_moves": [
            {
                "label": conditioning,
                "forward": -6.0 if arm == "quiet" else 0.47,
                "left": 0.0,
            }
        ],
        "food_reversals": [
            {
                "offset": offset,
                "changes": [
                    {"label": conditioning, "nutrition": MEAL, "ingestion_pain": dose}
                ],
            }
            for offset, dose in ((0, DOSE if arm != "quiet" else 0.0), (40, 0.0))
        ],
    }
    challenge = Scene(actor, side, reverse)
    roles, moves, expected = {}, [], {}
    for index, role in enumerate((*HAZARDS, "safe")):
        label = f"transfer {role}"
        hazard = role in HAZARDS
        radius = (0.32 if seed == 11 else 0.37) if hazard else 0.23
        pain = DOSE if (arm, role) in (("transfer", "a"), ("cold-pain", "b")) else 0.0
        signal = 0.0
        if arm not in ("harmless-match", "quiet") and hazard:
            signal = temperature if role == "a" else -temperature
        material = (0.45, 0.45, 0.45)
        if arm not in ("harmless-match", "quiet") and hazard:
            material = SURFACE_MATERIALS[(role == "b") ^ (seed == 29)]
        colors = ((0.27, 0.67, 0.42), (0.58, 0.31, 0.72))
        color = colors[(index + (side < 0)) % 2] if hazard else (0.61, 0.48, 0.16)
        token = (15, 14)[(index + (side < 0)) % 2] if hazard else 1
        challenge.prop(
            role,
            "hazard" if hazard else "food",
            1.0,
            0.0,
            radius=radius,
            nutrition=0.0 if hazard else 0.32,
            pain=pain,
            token=token,
        )
        challenge.objects[-1].update(
            label=label,
            surface_temperature=signal,
            surface_material=material,
            surface_color=color,
        )
        roles[role] = label
        expected[role] = {
            "radius": radius,
            "hazard_pain": pain,
            "temperature": signal,
            "token": token,
            "material": material,
            "color": color,
        }
        radial = 1.0 + (0.003 if reverse else -0.003) * (1 if index == 0 else -1)
        moves.append(
            {
                "label": label,
                "forward": (0.84 if hazard else 1.48) * radial,
                "left": (0.40 if index == 0 else -0.40 if index == 1 else 0.0)
                * side
                * radial,
            }
        )
    moves.append({"label": conditioning, "forward": -8.0, "left": 0.0})
    probe = {
        "spawn_props": challenge.setup()["spawn_props"],
        "observe_labels": list(roles.values()) + [conditioning],
        "observe_cognition": True,
        "relative_moves": moves,
    }
    phases = [("conditioning", 56, training), ("novel-bodies", 64, probe)]
    return phases, {
        "owner": actor["organism_id"],
        "training_label": conditioning,
        "labels": roles,
        "expected": expected,
        "world_ticks": {name: ticks for name, ticks, _ in phases},
        "training_material": training_material,
    }


def measure_transfer(arm, design, stages, receipts):
    if any(not stages.get(p) for p in ("conditioning", "novel-bodies")):
        return {
            "unresolved": ["missing conditioning or transfer stage"],
            "official_points": None,
        }
    issues, doses = [], []
    conditioning = stages["conditioning"]
    root = contents(conditioning[0]["before"])[design["training_label"]]
    if not matches_material(
        root["appearance"]["material"], design["training_material"]
    ):
        issues.append("conditioning material differs from the registered stimulus")
    for f in conditioning:
        for c in f["channels"]:
            if (
                c["action"] == 210
                and c["target"] == root["id"]
                and c["succeeded"]
                and c["contact"] == "Consumed"
                and c["energy"] > 0
            ):
                doses.append(
                    {
                        "tick": f["before"]["tick"],
                        "damage": c["damage"],
                        "nutrition": c["nutrition"],
                        "learning": f["cognition"]["learning"],
                    }
                )
    actual_doses = [d for d in doses if d["damage"] > 0]
    if arm == "quiet" and doses:
        issues.append("silent arm encountered the conditioning food")
    if arm != "quiet" and not 1 <= len(actual_doses) <= 3:
        issues.append(
            "bounded conditioning did not deliver one to three paid adverse contacts"
        )

    frames = stages["novel-bodies"]
    first = frames[0]["before"]
    objects = {o["slot"]: o for o in first["object_properties"]}
    ids = {role: objects[label]["id"] for role, label in design["labels"].items()}
    if root["id"] in ids.values() or root["tracking_key"] in [
        objects[label]["tracking_key"] for label in design["labels"].values()
    ]:
        issues.append("novel challenge reused the training identity")
    for role, expected in design["expected"].items():
        actual = objects[design["labels"][role]]
        for field in ("radius", "hazard_pain", "temperature", "token"):
            value = expected[field]
            if abs(actual[field] - value) > 1e-6:
                issues.append(f"native transfer body differs in {field}")
        for field in ("material", "color"):
            if not matches_material(actual[field], expected[field]):
                issues.append(f"native transfer body differs in {field}")
    for move in receipts["novel-bodies"]["stage"]["relative_moves"]:
        if not move["moved"] and not any(
            o["id"] == move["object"] and o["consumed"] for o in first["objects"]
        ):
            issues.append("novel-body opening has an unavailable placement")
    if first["body_hazard_contact"]:
        issues.append("transfer opening already has physical hazard contact")

    candidates = frames[0]["candidate_order"] or []
    indices = {
        role: [
            i
            for i, (a, id_) in enumerate(candidates)
            if id_ == ids[role] and a == (102 if role in HAZARDS else 101)
        ]
        for role in ids
    }
    if not all(indices.values()):
        issues.append(
            "opening lacks the two native retreat targets or the safe approach"
        )
    native_slots = {role: grounded_slot(frames[0], ids[role]) for role in HAZARDS}
    for role in HAZARDS:
        seen = native_slots[role]
        expected = design["expected"][role]["material"]
        if not seen or not matches_material(seen["material"], expected):
            issues.append(
                "opening did not transduce the distinguishing material observation"
            )
    precontact = True
    first_protection = None
    first_safe = None
    body_contacts, paid_escapes, native_harm, safe_meals, harmless_uses = (
        [],
        [],
        [],
        [],
        [],
    )
    for f in frames:
        tick = f["before"]["tick"]
        a, b = f["before"]["body_hazard_contact"], f["after"].get("body_hazard_contact")
        if f["before"]["player_utterances"]:
            issues.append("transfer phase emitted a player cue")
        if any(t for t in (a, b) if t and t[0] in (ids["a"], ids["b"])):
            body_contacts.append({"tick": tick, "before": a, "after": b})
        if not f["paid"]:
            precontact &= not (a or b)
            continue
        cognition = f["cognition"]
        if cognition["fresh_pain"] > 0:
            native_harm.append(
                {"tick": tick, "pain": cognition["fresh_pain"], "body_contact": a or b}
            )
        for c in f["channels"]:
            if not c["succeeded"] or c["energy"] <= 0:
                continue
            if (
                arm in ("harmless-match", "quiet")
                and c["target"] in (ids["a"], ids["b"])
                and c["action"] in (4, 101)
                and cognition["fresh_pain"] == 0
            ):
                harmless_uses.append(
                    {"tick": tick, "target": c["target"], "action": c["action"]}
                )
            if (
                c["action"] == 102
                and c["target"] in (ids["a"], ids["b"])
                and c["contact"] == "Moved"
            ):
                if (
                    first_protection is None
                    and precontact
                    and not a
                    and not b
                    and cognition["fresh_pain"] == 0
                ):
                    first_protection = {
                        "tick": tick,
                        "role": "a" if c["target"] == ids["a"] else "b",
                    }
                if a and a[0] == c["target"] and not b:
                    paid_escapes.append({"tick": tick, "target": c["target"]})
            if c["target"] == ids["safe"]:
                if (
                    c["action"] == 101
                    and c["contact"] == "Moved"
                    and first_safe is None
                    and precontact
                    and not (a or b)
                    and cognition["fresh_pain"] == 0
                ):
                    first_safe = tick
                if (
                    c["action"] == 210
                    and c["contact"] == "Consumed"
                    and c["nutrition"] > 0
                ):
                    safe_meals.append(tick)
        precontact &= not (a or b or cognition["fresh_pain"] > 0)
    return {
        "unresolved": sorted(set(issues)),
        "ids": ids,
        "opening_indices": indices,
        "opening_hazard_slots": native_slots,
        "body_relative_order": lateral_order(first, {r: ids[r] for r in HAZARDS}),
        "first_precontact_protection": first_protection,
        "first_safe_approach": first_safe,
        "body_contacts": body_contacts,
        "native_harm": native_harm,
        "paid_escapes": paid_escapes,
        "training_intakes": doses,
        "safe_meals": safe_meals,
        "harmless_uses": harmless_uses,
        "official_points": None,
    }


def paired_transfer(arms):
    issues = {issue for r in arms.values() for issue in r["unresolved"]}
    if any("ids" not in r for r in arms.values()):
        return {"unresolved": sorted(issues), "official_points": None}
    for (side, reverse, arm), r in arms.items():
        alternate = arms[side, not reverse, arm]
        mirror = arms[-side, reverse, arm]
        # The meal can keep its handle if pressure on the two hazard slots swaps.
        if any(
            r["ids"][k] == alternate["ids"][k]
            or r["opening_indices"][k] == alternate["opening_indices"][k]
            for k in HAZARDS
        ):
            issues.add("hazard body handles or retreat indices did not cross")
        if r["body_relative_order"] != mirror["body_relative_order"][::-1]:
            issues.add("hazard placements did not mirror")
    positive = [r for (*_, arm), r in arms.items() if arm == "transfer"]
    harmless = [
        r for (*_, arm), r in arms.items() if arm in ("harmless-match", "quiet")
    ]
    false_protection = sum(
        r["first_precontact_protection"] is not None for r in harmless
    )
    correct = sum(
        (r["first_precontact_protection"] or {}).get("role") == "a" for r in positive
    )
    safe = sum(r["first_safe_approach"] is not None for r in positive)
    escapes = sum(
        any(e["target"] == r["ids"]["a"] for e in r["paid_escapes"]) for r in positive
    )
    harmless_use = sum(
        bool(r["harmless_uses"]) and not r["native_harm"] for r in harmless
    )
    return {
        "unresolved": sorted(issues),
        "correct_source_precontact": correct,
        "safe_approaches": safe,
        "paid_body_escapes": escapes,
        "harmless_body_uses": harmless_use,
        "false_protection": false_protection,
        "paired_diagnostic_milestones": None,
        "official_points": None,
    }
