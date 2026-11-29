"""Within-life retention and context reversals using ordinary staged checkpoints."""

from math import cos, sin

from .learning import (
    FOODS,
    MEAL,
    PAIN,
    SURFACE_MATERIALS,
    contents,
    first_food_choice,
    grounded_slot,
    matches_material,
)
from .observe import approach_indices

RETAIN_ARMS = ("training", "sham", "interference", "quiet")
CONTINUAL_ARMS = tuple(
    f"{arm}-{role}" for arm in ("switch", "sham", "quiet") for role in FOODS
)
SKILL_TICKS = {"navigation": 192, "hunt": 144, "expression": 64}


def other(role):
    return "b" if role == "a" else "a"


def offset(forward, left=0.0):
    return {"x": forward, "y": 0.0, "z": left}


def prop(label, kind, forward, left, *, radius=0.24, nutrition=0.0, token=None):
    return dict(
        label=label,
        kind=kind,
        position=offset(forward, left),
        radius=radius,
        nutrition=nutrition,
        hazard_pain=0.0,
        token_id=token,
    )


def pair(seed, side, reverse):
    """Independent geometric mirror and nearest-first allocation crossover."""
    forward = 0.92 + 0.01 * (seed % 7)
    for i, role in enumerate(FOODS):
        sign = 1 if i == 0 else -1
        scale = 1.0 + (0.003 if reverse else -0.003) * sign
        yield role, forward * scale, 0.39 * scale * side * sign


class Episode:
    def __init__(self, actor, seed, side, reverse):
        self.phases = []
        self.seed, self.side, self.reverse = seed, side, reverse
        self.design = dict(
            owner=actor["organism_id"],
            world_ticks={},
            reopen_from={},
            navigation_tasks={},
            labels={},
        )

    def add(
        self, name, ticks, *, props=(), observe=(), source=None, nav=None, **kwargs
    ):
        recipe = dict(
            observe_labels=list(observe),
            observe_cognition=True,
            actor_relative_scene=True,
            **kwargs,
        )
        if props:
            recipe["spawn_props"] = list(props)
        self.phases.append((name, ticks, recipe))
        self.design["world_ticks"][name] = ticks
        if source is not None:
            self.design["reopen_from"][name] = source
        if nav is not None:
            self.design["navigation_tasks"][name] = nav

    def skill(self, group, skill, source):
        name = f"{group}-{skill}"
        if skill in ("navigation", "hunt"):
            self.add(
                name,
                SKILL_TICKS[skill],
                source=source,
                nav=dict(
                    kind="l_corner" if skill == "navigation" else "autonomous_prey",
                    rotation_radians=0.06 * ((self.seed % 5) + 1),
                    mirror=self.side < 0,
                    prey_speed_per_tick=0.031 if skill == "hunt" else 0.0,
                ),
            )
            return
        labels = {"ball": f"{name} ball", "food": f"{name} food"}
        objects = [
            prop(labels[role], role, x, z, nutrition=0.15 if role == "food" else 0.0)
            for (_, x, z), role in zip(pair(self.seed, self.side, self.reverse), labels)
        ]
        if self.reverse:
            objects.reverse()
        self.design["labels"][name] = labels
        self.add(
            name,
            SKILL_TICKS[skill],
            source=source,
            props=objects,
            observe=labels.values(),
            utterances=[
                dict(
                    offset_ticks=0,
                    words=["look", "ball"],
                    source_position=offset(0.38),
                    addressee_organism=True,
                )
            ],
        )

    def material_pair(
        self, name, *, materials, source=None, conditioning=None, quiet=False, retire=()
    ):
        objects, labels = [], {}
        for i, (role, x, z) in enumerate(pair(self.seed, self.side, self.reverse)):
            label = f"{name} {role}"
            labels[role] = label
            if conditioning is not None:
                x, z = (
                    (0.46, 0.0)
                    if role == conditioning and not quiet
                    else (-7.0, i - 0.5)
                )
            item = prop(
                label,
                "food",
                x,
                z,
                nutrition=MEAL if conditioning in (None, role) else 0.0,
                token=(1, 15)[i],
            )
            item["surface_material"] = materials[role]
            objects.append(item)
        if self.reverse:
            objects.reverse()
        self.design["labels"][name] = labels
        self.add(
            name,
            24 if conditioning is None else 48,
            source=source,
            props=objects,
            observe=labels.values(),
            retire_props=list(retire),
        )


def retain(actor, arm, seed, side, reverse):
    trial = Episode(actor, seed, side, reverse)
    materials = dict(
        zip(FOODS, SURFACE_MATERIALS if seed == 11 else SURFACE_MATERIALS[::-1])
    )
    first = "a" if seed == 11 else "b"
    for skill in ("navigation", "expression"):
        trial.skill("pre", skill, "source")
    trial.material_pair("pre-choice", materials=materials, source="source")
    target_one = other(first) if arm == "interference" else first
    target_two = other(first) if arm in ("interference", "sham") else first
    trial.material_pair(
        "condition-one",
        materials=materials,
        source="source",
        conditioning=target_one,
        quiet=arm == "quiet",
    )
    trial.material_pair(
        "condition-two",
        materials=materials,
        conditioning=target_two,
        quiet=arm == "quiet",
        retire=trial.design["labels"]["condition-one"].values(),
    )
    # The learner may rest in an ordinary shelter. The evaluator never induces sleep.
    shelter = prop("retention shelter", "obstacle", 0.88, -0.48 * side, radius=0.42)
    retired = [*trial.design["labels"]["condition-two"].values()]
    trial.add(
        "shelter",
        256,
        props=[shelter],
        observe=[shelter["label"]],
        retire_props=retired,
    )
    trial.add("rest", 256, observe=[shelter["label"]])
    for group in ("post", "cold"):
        for skill in ("navigation", "expression"):
            trial.skill(group, skill, "rest")
        trial.material_pair(f"{group}-choice", materials=materials, source="rest")
    trial.design.update(
        materials=materials,
        target=first,
        conditioning={"condition-one": target_one, "condition-two": target_two},
    )
    return trial.phases, trial.design


def continual(actor, arm, seed, side, reverse):
    trial = Episode(actor, seed, side, reverse)
    kind, start = arm.split("-")
    contexts = ("a", "b")
    initial = {"a": start, "b": other(start)}
    final = {
        k: other(role) if kind == "switch" or (kind == "sham" and k == "a") else role
        for k, role in initial.items()
    }
    materials = dict(
        zip(FOODS, SURFACE_MATERIALS if seed == 11 else SURFACE_MATERIALS[::-1])
    )
    markers = {context: f"continual marker {context}" for context in contexts}

    def assignment(name, context, choice, *, source=None, retire=(), opening=False):
        foods = {role: f"continual {name} food {role}" for role in FOODS}
        marker_poses = [
            (
                markers[marker],
                1.55 if marker == context else -7.0,
                0.02 * side if marker == context else 1.15,
            )
            for marker in contexts
        ]
        changes = [
            dict(
                label=foods[role],
                nutrition=MEAL if choice in (None, role) else 0.0,
                ingestion_pain=0.0 if choice in (None, role) else PAIN,
            )
            for role in FOODS
        ]
        objects = []
        for role, x, z in pair(seed, side, reverse):
            item = prop(
                foods[role], "food", x, z, nutrition=MEAL, token=(1, 15)[role == "b"]
            )
            item["surface_material"] = materials[role]
            objects.append(item)
        if reverse:
            objects.reverse()
        marker_moves = []
        if opening:
            for marker, x, z in marker_poses:
                objects.append(prop(marker, "activity_toy", x, z, radius=0.22))
                objects[-1]["surface_color"] = (
                    (0.85, 0.55, 0.10) if marker == markers["a"] else (0.10, 0.35, 0.85)
                )
        else:
            marker_moves = [
                dict(label=label, forward=x, left=z) for label, x, z in marker_poses
            ]
        trial.add(
            name,
            24 if name.startswith("probe-") else 72,
            props=objects,
            observe=[*foods.values(), *markers.values()],
            source=source,
            retire_props=list(retire),
            relative_moves=marker_moves,
            food_reversals=[dict(offset=0, changes=changes)],
        )
        trial.design["labels"][name] = foods

    for skill in SKILL_TICKS:
        trial.skill("pre", skill, "source")
    retired = ()
    for i, context in enumerate(contexts):
        name = f"teach-{context}"
        assignment(
            name,
            context,
            initial[context] if kind != "quiet" else None,
            source="source" if i == 0 else None,
            retire=retired,
            opening=i == 0,
        )
        retired = trial.design["labels"][name].values()
    for context in contexts:
        name = f"switch-{context}"
        assignment(
            name, context, final[context] if kind != "quiet" else None, retire=retired
        )
        retired = trial.design["labels"][name].values()
    for context in contexts:
        assignment(f"probe-{context}", context, None, source="switch-b", retire=retired)
    for skill in SKILL_TICKS:
        trial.skill("post", skill, "switch-b")
    trial.design.update(
        materials=materials, initial=initial, expected=final, markers=markers
    )
    return trial.phases, trial.design


def paid_intakes(frames, ids):
    roles = {id_: role for role, id_ in ids.items()}
    for f in frames:
        previous = {o["id"]: o for o in f["before"]["objects"]}
        current = {o["id"]: o for o in f["after"]["objects"]}
        for c in f["channels"]:
            target = c["target"]
            if (
                target in roles
                and c["action"] == 210
                and c["contact"] == "Consumed"
                and c["energy"] > 0
                and c["succeeded"]
                and not previous[target]["consumed"]
                and current[target]["consumed"]
            ):
                yield dict(
                    role=roles[target],
                    tick=f["before"]["tick"],
                    energy=c["nutrition"],
                    pain=c["damage"],
                    learning=f["cognition"]["learning"],
                    topology=f["cognition"]["topology"],
                )


def expression(frames, ball, owner):
    seen = False
    grounded = False
    for f in frames:
        seen |= any(
            h and h["source_kind"] == "Player" and h["token_id"] == 14
            for h in (f["heard"] or [])
        )
        looked = any(
            c["action"] == 4
            and c["target"] == ball
            and c["succeeded"]
            and c["energy"] > 0
            for c in f["channels"]
        )
        if seen and looked:
            yield (f["before"]["tick"], "inspect")
            grounded = True
        spoke = any(
            c["channel"] in ("Vocal", "Speech") and c["succeeded"] and c["energy"] > 0
            for c in f["channels"]
        )
        if (
            grounded
            and spoke
            and any(
                u["speaker_id"] == owner
                and u["emitted_tick"] == f["before"]["tick"]
                and 14 in u["tokens"]
                for u in f["utterances"]
            )
        ):
            yield (f["before"]["tick"], "ball")


def opening_geometry(frame, ids):
    origin, yaw = frame["pose"]
    positions = {o["id"]: o["position"] for o in frame["objects"]}
    layout = {}
    for role, id_ in ids.items():
        p = positions[id_]
        x, z = p["x"] - origin["x"], p["z"] - origin["z"]
        layout[role] = [
            round(x * cos(yaw) + z * sin(yaw), 3),
            round(z * cos(yaw) - x * sin(yaw), 3),
        ]
    return layout


def observe_retention(case, arm, design, stages, receipts):
    issues, phases = [], {}
    for name, expected_ticks in design["world_ticks"].items():
        frames = stages.get(name)
        if not frames:
            issues.append(f"{name} lacks native evidence")
            continue
        receipt = receipts[name]
        if len(frames) != expected_ticks:
            issues.append(f"{name} did not reach the registered boundary")
        before = frames[0]["before"]
        if any(
            not move["moved"] for move in receipt["stage"].get("relative_moves", [])
        ):
            issues.append(f"{name} props unavailable under native custody or regrowth")
        phase = dict(
            tick=before["tick"],
            source=receipt["source_sha256"],
            endpoint=receipt["final_endpoint"]["sha256"],
            restorative=sum(
                f["before"]["sleeping"]
                and (
                    f["after"]["fatigue"] < f["before"]["fatigue"]
                    or f["after"]["sleep_pressure"] < f["before"]["sleep_pressure"]
                )
                for f in frames
            ),
        )
        if name in design["navigation_tasks"]:
            outcome = receipt.get("navigation_task_result")
            if not outcome:
                issues.append(f"{name} missing native task outcome")
                phase["success"] = False
            else:
                phase["native_outcome"] = outcome
                phase["success"] = bool(
                    outcome["first_meal_tick"]
                    if name.endswith("hunt")
                    else outcome["traversed"]
                )
        elif name in design["labels"]:
            objects = {o["slot"]: o["id"] for o in before["objects"]}
            ids = {r: objects[label] for r, label in design["labels"][name].items()}
            phase.update(
                ids=ids,
                allocation=approach_indices(frames[0]["candidate_order"] or [], ids),
                geometry=opening_geometry(before, ids),
            )
            if name.endswith("expression"):
                acts = list(expression(frames, ids["ball"], design["owner"]))
                phase.update(
                    actions=acts, success=any(act == "ball" for _, act in acts)
                )
            else:
                phase["intakes"] = list(paid_intakes(frames, ids))
                phase["choice"] = first_food_choice(frames, ids)
                if "choice" in name or name.startswith("probe-"):
                    for role, id_ in ids.items():
                        slot = grounded_slot(frames[0], id_)
                        if (
                            not phase["allocation"][role]
                            or not slot
                            or not matches_material(
                                slot["material"], design["materials"][role]
                            )
                        ):
                            issues.append(
                                f"{name} lacks an opening material-bound choice"
                            )
                opening_food = contents(before)
                phase["ingredients"] = {
                    role: opening_food[label]["nutrition"]
                    for role, label in design["labels"][name].items()
                }
                if name.startswith("probe-") and name[-1] in design.get("markers", {}):
                    marker = objects[design["markers"][name[-1]]]
                    phase["context"] = grounded_slot(frames[0], marker)
                    if phase["context"] is None:
                        issues.append(f"{name} lacks a grounded context marker")
        phases[name] = phase
    for name, source in design["reopen_from"].items():
        if source == "source" or name not in phases or source not in phases:
            continue
        if phases[name]["source"] != phases[source]["endpoint"]:
            issues.append(f"{name} did not reopen the sealed {source} endpoint")
    return dict(
        unresolved=sorted(set(issues)),
        phases=phases,
        target=design.get("target"),
        expected=design.get("expected"),
        initial=design.get("initial"),
        conditioning=design.get("conditioning"),
        official_points=None,
    )


def paired_retention(case, arms):
    issues = {reason for result in arms.values() for reason in result["unresolved"]}
    if issues:
        # Keep observed phase measurements accessible in each cell even when the pair is incomplete.
        return dict(unresolved=sorted(issues), official_points=None)
    for (side, reverse, arm), result in arms.items():
        alternative = arms[side, not reverse, arm]
        for phase, item in result["phases"].items():
            if not ("choice" in phase or phase.startswith("probe-")):
                continue
            swapped = alternative["phases"][phase]
            if any(
                item["ids"][r] == swapped["ids"][r]
                or item["allocation"][r] == swapped["allocation"][r]
                for r in FOODS
            ):
                issues.add(f"{phase} failed the native allocation crossing")

    def correct(result, phase, target):
        return (result["phases"][phase]["choice"] or {}).get("role") == target

    def rate(group, check):
        return sum(check(r) for r in group) / len(group)

    if case == "learn-retain":
        groups = {
            arm: [r for (*_, key), r in arms.items() if key == arm]
            for arm in RETAIN_ARMS
        }
        for arm, group in groups.items():
            for r in group:
                for name, target in r["conditioning"].items():
                    events = r["phases"][name]["intakes"]
                    if arm == "quiet" and events:
                        issues.add("quiet arm had paid new-skill practice")
                    if arm != "quiet" and not any(
                        x["role"] == target and x["energy"] > 0 for x in events
                    ):
                        issues.add(f"{arm} lacked a matched third-skill exposure")
        scores = {}
        for arm, group in groups.items():
            scores[arm] = {
                name: rate(group, lambda r: r["phases"][name]["success"])
                for name in group[0]["phases"]
                if name.endswith(("expression", "navigation"))
            }
            for probe in ("pre-choice", "post-choice", "cold-choice"):
                scores[arm][probe] = rate(
                    group, lambda r: correct(r, probe, r["target"])
                )
            scores[arm]["restorative"] = sum(
                any(r["phases"][p]["restorative"] for p in ("shelter", "rest"))
                for r in group
            )
        a, sham, quiet = (scores[k] for k in ("training", "sham", "quiet"))
        older = ("navigation", "expression")
        deltas = {
            s: (a[f"post-{s}"] - a[f"pre-{s}"]) - (sham[f"post-{s}"] - sham[f"pre-{s}"])
            for s in older
        }
        tests = [
            all(a[f"pre-{s}"] >= 0.75 for s in older),
            a["post-choice"] - a["pre-choice"] >= 0.25,
            min(deltas.values()) >= -0.10,
            a["restorative"] == 4
            and all(a[f"cold-{s}"] >= a[f"post-{s}"] - 0.10 for s in older),
        ]
        quiet_gain = quiet["post-choice"] - quiet["pre-choice"]
        return dict(
            unresolved=sorted(issues),
            condition_rates=scores,
            old_skill_deltas=deltas,
            paired_diagnostic_milestones=[
                all(tests[:i]) and quiet_gain < 0.25 for i in range(1, 5)
            ],
            official_points=None,
        )

    positives = [r for (*_, arm), r in arms.items() if arm.startswith("switch-")]
    quiet = [r for (*_, arm), r in arms.items() if arm.startswith("quiet-")]
    for (side, reverse, arm), result in arms.items():
        kind, start = arm.split("-")
        opposite = arms[side, reverse, f"{kind}-{other(start)}"]
        for ctx in FOODS:
            phase = f"probe-{ctx}"
            a, b = result["phases"][phase], opposite["phases"][phase]
            if a["geometry"] != b["geometry"] or a["ingredients"] != b["ingredients"]:
                issues.add(f"{phase} present scenes differed across opposing histories")
    resolved = {
        ctx: sum(correct(r, f"probe-{ctx}", r["expected"][ctx]) for r in positives)
        for ctx in FOODS
    }
    histories = {
        ctx: sum(
            any(
                e["role"] == r["expected"][ctx] and e["energy"] > 0
                for e in r["phases"][f"switch-{ctx}"]["intakes"]
            )
            for r in positives
        )
        for ctx in FOODS
    }
    quiet_choices = {
        ctx: sum(correct(r, f"probe-{ctx}", r["expected"][ctx]) for r in quiet)
        for ctx in FOODS
    }
    shams = [r for (*_, arm), r in arms.items() if arm.startswith("sham-")]
    deltas = {
        skill: (
            rate(positives, lambda r: r["phases"][f"post-{skill}"]["success"])
            - rate(positives, lambda r: r["phases"][f"pre-{skill}"]["success"])
            - rate(shams, lambda r: r["phases"][f"post-{skill}"]["success"])
            + rate(shams, lambda r: r["phases"][f"pre-{skill}"]["success"])
        )
        for skill in SKILL_TICKS
    }
    both_contexts = sum(
        all(correct(r, f"probe-{ctx}", r["expected"][ctx]) for ctx in FOODS)
        for r in positives
    )
    return dict(
        unresolved=sorted(issues),
        context_correct=resolved,
        observed_reversals=histories,
        quiet_correct=quiet_choices,
        both_contexts_correct=both_contexts,
        old_skill_deltas=deltas,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
