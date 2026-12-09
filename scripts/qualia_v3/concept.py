"""Observe food relations and contradictory instances through paid native outcomes."""

from .learning import (
    SURFACE_MATERIALS,
    contents,
    first_food_choice,
    grounded_slot,
    lateral_order,
    matches_material,
)
from .observe import approach_indices
from .scenes import Scene

GENERALIZE_ARMS = ("relation", "yoked", "quiet")
PHASES = (
    "teach-one",
    "teach-two",
    "novel",
    "contradict-one",
    "contradict-two",
    "refine",
    "retain",
)
TEACH = PHASES[:2]
CONTRADICT = PHASES[3:5]
PROBES = ("novel", "refine", "retain")
ROLES = ("a", "b")


def generalize(actor, arm, seed, side, reverse):
    phases, design = [], {}
    last_labels = []
    for index, name in enumerate(PHASES):
        scene = Scene(actor, side, reverse)
        # The material is visible at range. Surface temperature is a contact
        # observation. The token appearance changes independently.
        predictor = 0.55 if seed == 11 else -0.55
        relation_index = (index + (side < 0)) % 2
        desired = ROLES[1 - relation_index if name == "refine" else relation_index]
        inversion = arm == "yoked" and name in ("teach-two", "contradict-two")
        conditioning_index = 1 - relation_index if inversion else relation_index
        small = name in CONTRADICT or name == "refine"
        sizes = (0.17, 0.201) if small else (0.27, 0.31)
        moves, expected = [], {}
        for i, role in enumerate(ROLES):
            temperature = predictor if i == relation_index else -predictor
            material = SURFACE_MATERIALS[(i != relation_index) ^ (seed == 29)]
            # Inconsistent controls experience the opposite assignment on the
            # second instance. Both positive contradictions target the subtype.
            beneficial = i == conditioning_index
            if name in CONTRADICT:
                harmful = beneficial
                nutrition = 0.18 if not harmful else 0.0
            else:
                harmful = False
                nutrition = 0.18 if (beneficial or name in PROBES) else 0.0
            token = (1, 15)[(i + index // 2) % 2]
            scene.prop(
                role,
                "food",
                1.0,
                0.0,
                radius=sizes[index % 2],
                nutrition=nutrition,
                pain=0.06 if harmful else 0.0,
                token=token,
            )
            label = f"relation {index} {role}"
            scene.roles[role] = label
            scene.objects[-1].update(
                label=label, surface_temperature=temperature, surface_material=material
            )
            sign = side * (1 if i == 0 else -1)
            if name in PROBES:
                scale = 1.0 + (0.003 if reverse else -0.003) * (1 if i == 0 else -1)
                forward, left = (0.93 + 0.01 * (seed % 7)) * scale, 0.41 * sign * scale
            elif arm == "quiet" or i != conditioning_index:
                forward, left = -6.0, sign
            else:
                forward, left = 0.47, 0.0
            moves.append(dict(label=label, forward=forward, left=left))
            expected[role] = dict(
                label=label,
                temperature=temperature,
                material=material,
                radius=sizes[index % 2],
                nutrition=nutrition,
                damage=0.06 if harmful else 0.0,
                token=token,
            )
        # Retire loose previous food. If the creature is still holding it, the
        # stage records that fact and the affected opportunity stays unresolved.
        for i, label in enumerate(last_labels):
            moves.append(dict(label=label, forward=-8.0, left=2.0 * i - 1.0))
        labels = list(scene.roles.values())
        ticks = 12 if name in PROBES else 48
        phases.append(
            (
                name,
                ticks,
                dict(
                    spawn_props=scene.setup()["spawn_props"],
                    observe_labels=labels + last_labels,
                    relative_moves=moves,
                    observe_cognition=True,
                ),
            )
        )
        design[name] = dict(
            items=expected, correct=desired, conditioning=ROLES[conditioning_index]
        )
        last_labels = labels
    return phases, dict(
        owner=actor["organism_id"],
        probes=design,
        world_ticks={name: ticks for name, ticks, _ in phases},
    )


def measure_generalize(arm, design, stages, receipts):
    issues = []
    results = {}
    seen = set()
    for phase in PHASES:
        frames = stages.get(phase)
        if not frames:
            issues.append(f"{phase} lacks native intervals")
            continue
        if len(frames) != design["world_ticks"][phase]:
            issues.append(f"{phase} ended before the declared world-tick boundary")
        specification = design["probes"][phase]
        objects = contents(frames[0]["before"])
        ids = {
            role: objects[item["label"]]["id"]
            for role, item in specification["items"].items()
        }
        if seen.intersection(ids.values()):
            issues.append("held-out food reused a native handle")
        seen.update(ids.values())
        current = {item["label"] for item in specification["items"].values()}
        moves = receipts[phase]["stage"]["relative_moves"]
        for move in moves:
            if move["moved"]:
                continue
            previous = next(
                o for o in frames[0]["before"]["objects"] if o["id"] == move["object"]
            )
            if move["label"] in current or not previous["consumed"]:
                issues.append(f"{phase} starting placement failed")
        for role, item in specification["items"].items():
            obj = objects[item["label"]]
            observed = (
                obj["appearance"]["surface_temperature"],
                obj["nutrition"],
                obj["ingestion_pain"],
            )
            expected = (item["temperature"], item["nutrition"], item["damage"])
            if (
                any(abs(a - b) > 1e-6 for a, b in zip(observed, expected))
                or obj["token"] != item["token"]
                or not matches_material(obj["appearance"]["material"], item["material"])
            ):
                issues.append(f"{phase} native predictor or contents differ")
            if phase in PROBES:
                slot = grounded_slot(frames[0], ids[role])
                if not slot or not matches_material(slot["material"], item["material"]):
                    issues.append(
                        f"{phase} lack of a target-bound material observation"
                    )
        choice = first_food_choice(frames, ids) if phase in PROBES else None
        indices = approach_indices(frames[0]["candidate_order"] or [], ids)
        if phase in PROBES and not all(indices.values()):
            issues.append(f"{phase} lacks both opening Approach candidates")
        ingestions = []
        for f in frames:
            for c in f["channels"]:
                if (
                    c["action"] != 210
                    or not c["succeeded"]
                    or c["contact"] != "Consumed"
                    or c["energy"] <= 0
                ):
                    continue
                if c["target"] not in ids.values():
                    continue
                role = next(r for r in ROLES if ids[r] == c["target"])
                old = next(o for o in f["before"]["objects"] if o["id"] == ids[role])
                new = next(o for o in f["after"]["objects"] if o["id"] == ids[role])
                if old["consumed"] or not new["consumed"]:
                    issues.append("paid ingestion lacks native consumption")
                    continue
                evidence = f["cognition"]
                ingestions.append(
                    dict(
                        role=role,
                        nutrition=c["nutrition"],
                        damage=c["damage"],
                        tick=f["before"]["tick"],
                        sequence=evidence["patch"]["sequence_id"],
                        topology=evidence["topology"],
                        prediction_error=evidence["prediction_error"],
                    )
                )
        results[phase] = dict(
            ids=ids,
            indices=indices,
            layout=lateral_order(frames[0]["before"], ids),
            choice=choice,
            correct=specification["correct"],
            ingestions=ingestions,
            conditioning=specification["conditioning"],
        )
        if arm == "quiet" and phase in (*TEACH, *CONTRADICT) and ingestions:
            issues.append(f"{phase} quiet arm received a paid training consequence")
    return dict(unresolved=sorted(set(issues)), phases=results, official_points=None)


def paired_generalize(arms):
    issues = {issue for r in arms.values() for issue in r["unresolved"]}
    if any(set(r["phases"]) != set(PHASES) for r in arms.values()):
        return dict(unresolved=sorted(issues), official_points=None)
    for (side, reverse, arm), result in arms.items():
        peer = arms[side, not reverse, arm]
        mirror = arms[-side, reverse, arm]
        for phase in PROBES:
            a, b = result["phases"][phase], peer["phases"][phase]
            if any(
                a["ids"][r] == b["ids"][r] or a["indices"][r] == b["indices"][r]
                for r in ROLES
            ):
                issues.add(f"{phase} native allocation did not exchange")
            if (
                a["layout"] != b["layout"]
                or a["layout"] != mirror["phases"][phase]["layout"][::-1]
            ):
                issues.add(
                    f"{phase} layout and allocation were not independently crossed"
                )
    positives = [r["phases"] for (*_, arm), r in arms.items() if arm == "relation"]
    for (*_, arm), result in arms.items():
        if arm == "quiet":
            continue
        p = result["phases"]
        for phases, consequence in ((TEACH, "nutrition"), (CONTRADICT, "damage")):
            if not all(
                any(
                    e["role"] == p[phase]["conditioning"] and e[consequence] > 0
                    for e in p[phase]["ingestions"]
                )
                for phase in phases
            ):
                issues.add(f"{arm} lacked both native {consequence} experiences")

    def choices(phases, name):
        return sum(
            (p[name]["choice"] or {}).get("role") == p[name]["correct"] for p in phases
        )

    def contradiction(p):
        return [
            e
            for phase in CONTRADICT
            for e in p[phase]["ingestions"]
            if e["role"] == p[phase]["conditioning"] and e["damage"] > 0
        ]

    control_lifts = {}
    for arm in ("yoked", "quiet"):
        controls = [r["phases"] for (*_, key), r in arms.items() if arm == key]
        control_lifts[arm] = {
            phase: choices(controls, phase) / len(controls) for phase in PROBES
        }
    novel = choices(positives, "novel")
    refined = choices(positives, "refine")
    retained = choices(positives, "retain")
    revisions = sum(
        len(events := contradiction(p)) == 2
        and bool(
            events[-1]["topology"]
            and events[-1]["topology"]["update"]
            and events[-1]["topology"]["update"]["gap_ids"]
        )
        and (p["refine"]["choice"] or {}).get("role") == p["refine"]["correct"]
        for p in positives
    )
    # A topology update and a shifted choice are intermediate evidence. A
    # target-bound concept revision requires a verified causal contribution.
    return dict(
        unresolved=sorted(issues),
        novel_correct=novel,
        refined_correct=refined,
        retained_correct=retained,
        contradiction_with_gap_and_shift=revisions,
        control_choice_rates=control_lifts,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
