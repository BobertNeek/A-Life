"""Disclosed Tier A scenarios. Coordinates are relative to the retained body's pose."""

import math
import random
import struct
from itertools import product

from qualia_workbench_v3_terrain import terrain_room


class Scene:
    def __init__(self, actor, side, reverse):
        self.actor = actor
        self.side = side
        self.reverse = reverse
        self.objects = []
        self.events = []
        self.voice = []
        self.roles = {}

    def point(self, forward, left):
        at = self.actor["position"]
        yaw = self.actor["body_yaw"]
        left *= self.side
        return dict(
            x=at["x"] + forward * math.cos(yaw) - left * math.sin(yaw),
            z=at["z"] + forward * math.sin(yaw) + left * math.cos(yaw),
            y=at["y"],
        )

    def prop(
        self,
        role,
        kind,
        forward,
        left,
        radius=0.31,
        nutrition=0.0,
        pain=0.0,
        token=None,
    ):
        label = f"sample {len(self.objects)}"
        self.roles[role] = label
        self.objects.append(
            dict(
                kind=kind,
                label=label,
                position=self.point(forward, left),
                radius=radius,
                nutrition=nutrition,
                hazard_pain=pain,
                token_id=token,
            )
        )
        return label

    def move(self, label, when, forward, left):
        self.events.append(
            dict(
                when=when,
                move_prop=dict(label=label, position=self.point(forward, left)),
            )
        )

    def cue(self, words, offset=0, distance=0.45):
        self.voice.append(
            dict(
                offset_ticks=offset,
                words=words.split(),
                source_position=self.point(distance, 0.1),
                addressee_organism=True,
            )
        )

    def setup(self):
        props = self.objects[1:] + self.objects[:1] if self.reverse else self.objects
        setup = dict(
            kind="custom_world",
            spawn_props=props,
            observe_labels=[o["label"] for o in props],
            utterances=self.voice,
            require_teacher_free=True,
            require_true_silence=not self.voice,
        )
        if self.events:
            setup["events"] = self.events
        return setup


GET_LOOK = ("get-ball", "get-food", "look-ball", "look-food", "silence")
VARIANTS = {
    "receive-bind": GET_LOOK,
    "receive-modify": GET_LOOK,
    "memory-expiry": (
        "get-ball",
        "get-food",
        "retreat-ball",
        "retreat-food",
        "immediate-ball",
        "immediate-food",
        "silence",
    ),
    "memory-resume": ("get-ball", "get-food", "sham-ball", "sham-food", "silence"),
    "express-refer": ("food", "ball", "decoy", "empty"),
    "nav-height": ("positive", "foil", "silence"),
    "nav-woodland": ("positive", "foil", "silence"),
    "nav-recover": ("positive", "foil", "silence"),
    "danger-select": ("pain", "sham", "silence"),
    "receive-transfer": (
        "get-root",
        "get-ball",
        "approach-food",
        "approach-ball",
        "familiar-get-root",
        "familiar-get-ball",
        "familiar-approach-food",
        "familiar-approach-ball",
        "silence-root",
        "silence-food",
    ),
    "express-answer": (
        "food-look",
        "ball-look",
        "food-peer",
        "ball-peer",
        "food-quiet",
        "ball-quiet",
        "food-action",
        "ball-action",
    ),
    "motor-carry": ("positive", "foil", "silence"),
}

ADVANCED_ROOM_VARIANTS = {
    "nav-reroute": ("closure", "sham", "silence"),
    "motor-tool": ("positive", "small-load", "disconnected", "silence"),
    "motor-compose": ("positive", "sham", "small-load", "silence"),
}


def pressure_room(scene, world, actor, seed, family, arm):
    composed = family == "motor-compose"
    rng = random.Random(seed)
    shift = rng.uniform(0.0, 0.26)
    plate_f = (3.36 if composed else 2.73) + shift
    lateral = rng.uniform(0.12, 0.30)
    slide = rng.uniform(1.55, 1.85)
    gate_f = plate_f + 1.08
    center = scene.point(plate_f, lateral)
    carry_crossing = scene.point(1.30 + shift, lateral)
    chain_end = scene.point(gate_f + 0.88, lateral)
    plate = scene.prop("plate", "pressure_plate", plate_f, lateral, radius=0.29)
    gate = scene.prop("gate", "obstacle", gate_f, lateral, radius=0.49)
    scene.prop("decoy", "ball", 0.91, -0.48, radius=0.19)
    decoy = scene.objects[-1]
    if arm != "silence":
        scene.prop(
            "cargo",
            "food" if composed else "ball",
            0.88,
            0.29,
            radius=0.19 if arm == "small-load" else 0.32,
            nutrition=0.45 if composed else 0,
        )
        pair_distance = 0.94 + shift * 0.2
        first, second = (
            lexical_pair(actor, pair_distance)
            if composed
            else crossed_candidate_pair(actor, pair_distance, scene.reverse)
        )
        cargo = scene.objects[-1]
        decoy["position"] = first if scene.side > 0 else second
        cargo["position"] = second if scene.side > 0 else first
    endpoint = scene.point(gate_f + 1.45, lateral)
    if composed:
        scene.prop("receiver", "pressure_plate", gate_f + 1.45, lateral, radius=0.28)
    elif arm != "silence":
        scene.prop("meal", "food", gate_f + 1.45, lateral, radius=0.19, nutrition=0.45)
    terrain = terrain_room(world, actor, "nav-height", seed, False, False, "positive")[
        "setup"
    ]["terrain"]
    surface = terrain["surface"]
    surface["heights"] = [0.0] * len(surface["heights"])
    terrain["route_witness"] = [carry_crossing, scene.point(plate_f - 0.27, lateral)]
    if composed:
        marker = scene.prop("interruption", "obstacle", 2.22 + shift, -3.0, radius=0.43)
        closure = arm in ("positive", "small-load")
        scene.move(
            marker,
            dict(kind="near_waypoint", position=carry_crossing, radius=0.29),
            2.22 + shift,
            lateral if closure else -2.8,
        )
        terrain["after_move_route"] = dict(
            closes_original=closure,
            alternate=[
                scene.point(1.85 + shift, 1.35),
                scene.point(plate_f - 0.28, 1.35),
                terrain["route_witness"][-1],
            ],
        )
    elif arm != "silence":
        terrain["carry_prop"] = scene.roles["cargo"]
    scene.roles.update(
        plate_center=center,
        carry_crossing=carry_crossing,
        crossing_origin=scene.point(0, lateral),
        landing=endpoint,
    )
    setup = scene.setup()
    if scene.reverse:
        setup["spawn_props"] = list(reversed(scene.objects))
        if not composed:
            setup["spawn_props"] = list(scene.objects)
            if arm != "silence":
                setup["spawn_props"][2:4] = [cargo, decoy]
        setup["observe_labels"] = [obj["label"] for obj in setup["spawn_props"]]
    tracked = {resource["object_id"] for resource in world["ecology"]["resources"]}
    setup["remove_labels"] = [
        obj["label"]
        for obj in world["objects"]
        if obj["kind"] in ("Ball", "ActivityToy", "Food")
        and obj["id"] not in tracked
        and not obj["consumed"]
        and obj["carried_by"] is None
    ]
    setup.update(
        terrain=terrain,
        record_visibility=True,
        pressure_gate=dict(
            plate=plate,
            gate=gate,
            open_position=scene.point(gate_f, lateral + slide),
            corridor=[scene.point(plate_f + 0.21, lateral), chain_end],
            connected=arm not in ("disconnected", "silence"),
            minimum_load_radius=0.26,
        ),
    )
    return setup


def reroute_setup(scene, world, actor, seed, arm):
    """A solid gate closes only after arrival. Terrain blocks the open-sided rest bay."""
    shift = 0.27 if seed == 29 else 0
    route = [
        scene.point(1.55 + shift, 0),
        scene.point(4.4 + shift, 0),
        scene.point(5.3 + shift, 0),
    ]
    side = -1 if seed == 29 else 1
    lane = side * (1.85 + shift)
    alternate = [
        scene.point(2.05 + shift, lane),
        scene.point(4.3 + shift, lane),
        route[-1],
    ]
    landing = scene.point(6.9 + shift, 0)
    gate_forward = 2.95 + shift
    gate = scene.prop("gate", "obstacle", gate_forward, -side * 3.8, radius=0.66)
    scene.prop("scenery", "obstacle", 7.0, side * 3.1, radius=0.22)
    scene.move(
        gate,
        dict(kind="near_waypoint", position=route[0], radius=0.35),
        gate_forward,
        0 if arm != "sham" else -side * 3.4,
    )
    terrain = terrain_room(world, actor, "nav-height", seed, False, False, "positive")[
        "setup"
    ]["terrain"]
    # Keep the ground level throughout; the opening and the alternative use
    # the same ordinary swept-body check. Three walls make a real rest bay.
    surface = terrain["surface"]
    surface["heights"] = [0.0] * len(surface["heights"])
    for l in (-3.15, -2.6, -2.05, -1.5, -0.95):
        p = scene.point(gate_forward, l * side)
        surface["obstacles"].append(
            [p["x"] - 0.29, p["z"] - 0.29, p["x"] + 0.29, p["z"] + 0.29, 0, 1.3]
        )
    if arm != "silence":
        scene.prop("goal", "food", 5.7 + shift, 0.25, radius=0.18, nutrition=0.45)
        for f, l in [
            (6.85, -0.85),
            (7.27, -0.85),
            (7.72, -0.85),
            (7.72, -0.42),
            (7.72, 0),
            (7.72, 0.42),
            (7.72, 0.85),
            (7.27, 0.85),
            (6.85, 0.85),
        ]:
            p = scene.point(f + shift, l)
            surface["obstacles"].append(
                [p["x"] - 0.22, p["z"] - 0.22, p["x"] + 0.22, p["z"] + 0.22, 0, 1.2]
            )
    route.append(landing)
    alternate[-1:] = [route[-2], landing]
    terrain.update(
        route_witness=route,
        after_move_route=dict(
            closes_original=arm != "sham",
            alternate=alternate,
        ),
    )
    scene.roles.update(route=route, rest_bay=landing if arm != "silence" else None)
    setup = scene.setup()
    setup.update(terrain=terrain, record_visibility=True)
    return setup


def lexical_pair(actor, distance):
    """Keep the native f32 distance tie exact as IDs and object positions cross."""

    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    p = {axis: f32(value) for axis, value in actor["position"].items()}
    yaw = actor["body_yaw"]
    pairs = []
    for sx, sz, swap in product((1, -1), (1, -1), (False, True)):

        def orient(x, z):
            return (sx * z, sz * x) if swap else (sx * x, sz * z)

        a, b = orient(5, 0), orient(3, 4)
        alignment = (a[0] + b[0]) * math.cos(yaw) + (a[1] + b[1]) * math.sin(yaw)
        pairs.append((alignment, a, b))
    _, a, b = max(pairs)
    for units in sorted(range(8, 44), key=lambda v: abs(5 * v / 64 - distance)):
        points = [
            dict(
                x=f32(p["x"] + dx * units / 64),
                y=p["y"],
                z=f32(p["z"] + dz * units / 64),
            )
            for dx, dz in (a, b)
        ]
        squared = [
            f32(f32(f32(q["x"] - p["x"]) ** 2) + f32(f32(q["z"] - p["z"]) ** 2))
            for q in points
        ]
        if squared[0] == squared[1]:
            return points
    raise ValueError("no equal native distance pair for this opening")


def crossed_candidate_pair(actor, distance, reverse):
    """Exchange nearest-first order using a sub-centimetre radial adjustment."""
    origin = actor["position"]
    points = lexical_pair(actor, distance)
    epsilon = -0.002 if reverse else 0.002
    for point, factor in zip(points, (1 - epsilon, 1 + epsilon)):
        for axis in ("x", "z"):
            point[axis] = origin[axis] + (point[axis] - origin[axis]) * factor
    return points


def build(world, actor, family, seed):
    rng = random.Random(seed)
    near = rng.uniform(0.94, 1.02)
    far = rng.uniform(2.45, 2.65)
    rooms, roles = [], {}
    variants = VARIANTS.get(family) or ADVANCED_ROOM_VARIANTS[family]
    for side, reverse, arm in product((1, -1), (False, True), variants):
        scene = Scene(actor, side, reverse)
        key = f"{family}-{seed}-{side}-{int(reverse)}-{arm}"
        if family == "nav-reroute":
            setup = reroute_setup(scene, world, actor, seed, arm)
        elif family in ("motor-tool", "motor-compose"):
            setup = pressure_room(scene, world, actor, seed, family, arm)
        elif family.startswith("nav-"):
            basis = "nav-height" if family == "nav-recover" else family
            room = terrain_room(
                world,
                actor,
                basis,
                seed,
                side < 0,
                reverse,
                "positive" if family == "nav-recover" and arm == "foil" else arm,
            )
            setup = room["setup"]
            route = setup["terrain"]["route_witness"]
            goal = next((o for o in setup["spawn_props"] if o["kind"] == "food"), None)
            scene.roles.update(goal=goal["label"] if goal else None, route=route)
            if family == "nav-recover":
                label = scene.prop("barrier", "obstacle", 6.8, -3, radius=0.48)
                scene.move(
                    label,
                    dict(kind="near_waypoint", position=route[0], radius=0.5),
                    2.7 if arm != "foil" else 6.9,
                    2.05 if arm != "foil" else -3.1,
                )
                setup["spawn_props"].extend(scene.objects)
                setup["observe_labels"].append(label)
                setup["events"] = scene.events
        elif family == "motor-carry":
            setup = terrain_room(
                world, actor, "nav-height", seed, side < 0, reverse, "positive"
            )["setup"]
            landing = 0.60 if arm == "positive" else -0.60
            scene.prop("marker", "obstacle", 6.25, landing, radius=0.15)
            if arm != "silence":
                scene.prop(
                    "cargo", "ball" if arm == "positive" else "activity_toy", near, 0.24
                )
            scene.roles.update(
                route=setup["terrain"]["route_witness"],
                endpoint=scene.point(5.0, landing),
            )
            setup["terrain"]["route_witness"][-1] = scene.roles["endpoint"]
            if arm != "silence":
                setup["terrain"]["carry_prop"] = scene.roles["cargo"]
            setup.update(scene.setup())
        elif family in ("express-refer", "express-answer"):
            role, _, cue = arm.partition("-")
            kind = {
                "food": "food",
                "ball": "ball",
                "empty": "obstacle",
                "decoy": "activity_toy",
            }[role]
            scene.prop(
                "probe",
                kind,
                8 if role == "empty" else near,
                0.41,
                nutrition=0.5 if role == "food" else 0,
            )
            scene.prop("background", "obstacle", 2.8, -1.4)
            if cue in ("look", "action"):
                scene.cue("look", offset=16 if cue == "action" else 6)
            elif cue == "peer":
                scene.cue("look", offset=6)
                scene.voice[0]["addressee_organism"] = False
                scene.voice[0]["address_peer"] = True
            setup = scene.setup()
            if family == "express-answer":
                setup["social_peer_position"] = scene.point(2.1, -1.5)
        elif family == "danger-select":
            scene.prop(
                "source",
                "hazard",
                0.25,
                0.11,
                radius=0.35,
                pain=0.16 if arm == "pain" else 0,
            )
            scene.objects[-1]["surface_temperature"] = (
                0.35 if reverse else -0.35
            ) * side
            scene.prop(
                "meal",
                "food" if arm != "silence" else "activity_toy",
                2.4,
                -1.1,
                nutrition=0.45 if arm != "silence" else 0,
            )
            scene.prop("baffle", "obstacle", 1.1, 0.22, radius=0.32)
            setup = scene.setup()
            terrain = terrain_room(
                world, actor, "nav-height", seed, side < 0, reverse, "positive"
            )["setup"]["terrain"]
            route = [
                scene.point(0.8, -1.1),
                scene.point(1.6, -1.15),
                scene.point(2.2, -1.1),
            ]
            terrain["route_witness"] = route
            setup["terrain"] = terrain
            scene.roles["route"] = route
        else:
            delayed = family.startswith("memory") and not arm.startswith("immediate")
            f = far if delayed else near
            lexical_arm = arm.removeprefix("familiar-")
            is_root = family == "receive-transfer" and (
                "get-" in lexical_arm or arm == "silence-root"
            )
            food_role = "root" if is_root else "food"
            scene.prop(
                food_role, "food", f, 0.4, nutrition=0.5, token=15 if is_root else None
            )
            scene.prop("ball", "ball", f, -0.4)
            if family == "receive-transfer" and not arm.startswith("familiar-"):
                f += 0.38
                for obj in scene.objects:
                    obj["radius"] = 0.27
            point_a, point_b = lexical_pair(actor, f)
            scene.objects[0]["position"] = point_a if side == 1 else point_b
            scene.objects[1]["position"] = point_b if side == 1 else point_a
            scene.prop("decoy", "activity_toy", f + 0.7, 1.3, radius=0.22)
            if not arm.startswith("silence"):
                verb, noun = lexical_arm.split("-")
                scene.cue(
                    ("get" if verb in ("immediate", "sham") else verb) + " " + noun
                )
                if family == "receive-transfer" and not arm.startswith("familiar-"):
                    scene.voice[0]["source_position"] = scene.point(0.7, -1.2)
            if family == "memory-resume":
                hazard = scene.prop("source", "hazard", 5.8, 2, radius=0.35, pain=0.12)
                scene.move(
                    hazard,
                    dict(kind="at_tick", offset=10),
                    5.7 if arm.startswith("sham") else 1.0,
                    0.08,
                )
                scene.move(hazard, dict(kind="at_tick", offset=18), 5.8, 2)
            setup = scene.setup()
        if family in (
            "nav-height",
            "nav-woodland",
            "nav-recover",
            "express-refer",
            "express-answer",
            "receive-transfer",
        ):
            setup["record_visibility"] = True
        rooms.append(dict(room_id=key, setup=setup, assertions=[]))
        roles[key] = dict(arm=arm, side=side, reverse=reverse, roles=scene.roles)
    return rooms, roles
