"""Compound habitat protocol for the native Qualia single-life and population stage runners."""


def point(x, z=0):
    return {"x": x, "y": 0.0, "z": z}


def prop(label, kind, x, z, radius=0.24, nutrition=0.0, token=None, **extra):
    return dict(
        label=label,
        kind=kind,
        position=point(x, z),
        radius=radius,
        nutrition=nutrition,
        hazard_pain=0.0,
        token_id=token,
        **extra,
    )


def cue(words, offset):
    return {
        "words": words.split(),
        "offset_ticks": offset,
        "source_position": point(0.4, 0.08),
        "addressee_organism": True,
    }


MATERIALS = [[0.85, 0.18, 0.30], [0.18, 0.82, 0.35]]
LABELS = [
    "red crop",
    "green crop",
    "field ball",
    "running prey",
    "pressure pad",
    "field gate",
    "thorn",
    "shelter",
]


def stage(labels, **changes):
    return dict(
        actor_relative_scene=True,
        observe_labels=labels,
        observe_cognition=True,
        observe_recall_sources=True,
        observe_predictions=True,
        observe_sleep_structure=True,
        **changes,
    )


def single_phases(seed, history):
    side = 1 if seed == 11 else -1
    crops = [
        prop(
            k,
            "food",
            0.50 if i == 0 else 0.77,
            side * (-0.19 if i == 0 else 0.37),
            nutrition=0.24 if i == 0 else 0.045,
            token=(1, 15)[i],
            surface_material=MATERIALS[i],
        )
        for i, k in enumerate(LABELS[:2])
    ]
    objects = crops + [
        prop("field ball", "ball", 0.85, -0.51 * side, 0.33, token=14),
        prop("running prey", "food", 2.1, 0.62 * side, nutrition=0.4),
        prop("pressure pad", "pressure_plate", 2.4, -0.2 * side, 0.40),
        prop("field gate", "obstacle", 3.35, -0.2 * side, 0.48),
        prop("thorn", "hazard", 2.75, 1.15 * side, 0.26),
        prop("shelter", "obstacle", -1.8, -0.8 * side, 0.52),
    ]
    objects[-2]["hazard_pain"] = 0.045
    if side < 0:
        objects.reverse()
    camp = stage(
        LABELS,
        spawn_props=objects,
        regrowing_food=LABELS[:2],
        critter={"label": "running prey", "seed": seed, "speed_per_tick": 0.032},
        pressure_links=[
            {
                "plate": "pressure pad",
                "gate": "field gate",
                "opens_at": point(3.35, 3 * side),
                "minimum_load_radius": 0.25,
                "delay_ticks": 3,
            }
        ],
        utterances=[cue("look ball", 0), cue("get food", 16), cue("get ball", 64)],
    )
    # Same initial saved life serves both matched histories. Only experienced food
    # consequences differ until the identical quiet, recall and social probes.
    changes = [
        {
            "label": k,
            "nutrition": (0.24 if i == (1 if history == "reversal" else 0) else 0.045),
            "ingestion_pain": 0.0,
        }
        for i, k in enumerate(LABELS[:2])
    ]
    encounter = stage(
        LABELS,
        food_reversals=[{"offset": 0, "changes": changes}],
        utterances=[
            cue("look food", 8),
            cue("approach ball", 64),
            cue("get ball", 128),
        ],
    )
    # Fresh equivalent samples give both histories the same test choice at the body's
    # current position. They are new world objects with the practiced surface materials.
    probe_labels = ["probe red", "probe green"]
    probes = [
        prop(
            k,
            "food",
            0.79,
            (0.39 if i == 0 else -0.39) * side,
            nutrition=0.16,
            token=(1, 15)[i],
            surface_material=MATERIALS[i],
        )
        for i, k in enumerate(probe_labels)
    ]
    if side < 0:
        probes.reverse()
    probe = stage(
        probe_labels + ["field ball", "field gate", "thorn", "shelter"],
        spawn_props=probes,
        utterances=[cue("get food", 48), cue("look ball", 96)],
    )
    repair_label = "trail remedy"
    trail = stage(
        [repair_label, "trail panel", "field ball", "thorn", "shelter"],
        spawn_props=[
            prop(repair_label, "food", 1.15, -0.32 * side, token=15),
            prop("trail panel", "activity_toy", 0.81, 0.38 * side),
        ],
        food_repair=[{"label": repair_label, "dose": 0.19}],
        inspection_panels=[{"label": "trail panel", "inner_material": MATERIALS[1]}],
        utterances=[
            cue("approach food", 12),
            cue("retreat obstacle", 84),
            cue("look ball", 180),
        ],
    )
    return [
        ("camp", 192, camp),
        ("forage", 192, encounter),
        ("quiet", 256, stage(LABELS)),
        ("unprompted", 256, stage(LABELS)),
        ("morning", 160, probe),
        ("trail", 256, trail),
    ]


def population_phases(seed, actor):
    side = 1 if seed == 11 else -1
    p = [
        prop("lesson root", "food", 0.8, -0.27 * side, nutrition=0.22, token=15),
        prop("lesson ball", "ball", 0.8, 0.27 * side, 0.28, token=14),
    ]
    peer = {
        "label": "camp companion",
        "position": point(-0.5, 0.85 * side),
        "face": point(1, 0),
    }
    base = {
        "actor": actor,
        "observe_props": ["lesson root", "lesson ball"],
        "private_inventory": True,
        "observe_planning": True,
        "observe_neural_work": True,
    }
    return [
        (
            "peer-lesson",
            128,
            dict(
                base,
                world_ticks=128,
                spawn_props=p,
                peer=peer,
                teacher_cues=[
                    {
                        "at": t,
                        "tokens": [5, 15],
                        "demonstration_target": "lesson root",
                        "position": point(0.45, -0.24 * side),
                    }
                    for t in (0, 24, 60)
                ],
            ),
        ),
        (
            "peer-recall",
            192,
            dict(
                base,
                world_ticks=192,
                player_query={"tokens": [5, 15], "position": point(0.4)},
                scene_peer="camp companion",
            ),
        ),
        (
            "common-garden",
            256,
            {
                "actor": actor,
                "world_ticks": 256,
                "lineage_monitor": True,
                "observe_props": [
                    "lesson root",
                    "lesson ball",
                    "field ball",
                    "thorn",
                    "field gate",
                ],
                "observe_planning": True,
                "observe_neural_work": True,
            },
        ),
    ]


def taste_phases(seed, rich):
    """Change the payoff of the first reachable crop, then run a delayed choice."""
    phases = {
        name: (ticks, recipe) for name, ticks, recipe in single_phases(seed, "sham")
    }
    ticks, camp = phases["camp"]
    if not rich:
        next(p for p in camp["spawn_props"] if p["label"] == "red crop")[
            "nutrition"
        ] = 0.045
    # After the opening, both histories have the same two standing crop values.
    _, quiet = phases["quiet"]
    quiet["food_reversals"] = [
        {
            "offset": 0,
            "changes": [
                {"label": label, "nutrition": 0.16, "ingestion_pain": 0.0}
                for label in LABELS[:2]
            ],
        }
    ]
    return [
        ("camp" if rich else "lean-camp", ticks, camp),
        ("equalized-quiet", 256, quiet),
        ("delayed-choice", *phases["morning"]),
    ]


def long_habitat(seed, actor):
    """Ten active minutes, starting with the same compound course and living peer."""
    phases = [(p, False) for p in single_phases(seed, "reversal")[1:]]
    phases.extend((p, True) for p in population_phases(seed, actor))
    crops = ["red crop", "green crop"]
    for (_, _, recipe), population in phases:
        if population:
            recipe["observe_props"] = crops + recipe["observe_props"]
    elapsed = 192 + sum(p[1] for p, _ in phases)
    for visit in range(1, 1 + (12_000 - elapsed + 255) // 256):
        ticks = min(256, 12_000 - elapsed)
        elapsed += ticks
        recipe = {
            "actor": actor,
            "world_ticks": ticks,
            "lineage_monitor": True,
            "observe_props": [
                *crops,
                "field ball",
                "lesson root",
                "lesson ball",
                "field gate",
                "thorn",
            ],
        }
        crop = f"seasonal food {visit - (visit - 1) % 6}"
        recipe["observe_props"].append(crop)
        if visit % 6 == 1:
            # Seasonal fresh food is available to either resident. They choose whether to eat.
            recipe.update(
                spawn_props=[
                    prop(
                        crop,
                        "food",
                        0.75,
                        0.25 if seed == 11 else -0.25,
                        nutrition=0.3,
                        token=1,
                    )
                ],
            )
        if visit % 6 == 3:
            recipe["lineage_monitor"] = False
            recipe["player_query"] = {"tokens": [9, 14], "position": point(0.4)}
        phases.append(((f"garden-{visit:02d}", ticks, recipe), True))
    return phases
