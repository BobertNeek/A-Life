"""Physical, mirrored N2048 probes. Only the scorer sees the skill names."""
import hashlib
import json
import math
import random
import struct


def read_world(checkpoint):
    data = checkpoint.read_bytes()
    if (data[:16] != b"ALIFE-CURRENT-1\n" or len(data) != 56 + struct.unpack_from("<Q", data, 16)[0]
            or hashlib.sha256(data[56:]).digest() != data[24:56]):
        raise ValueError("Invalid Current envelope")
    life = json.loads(json.loads(data[56:])["life"]["world_json"])
    creatures = life["creatures"]
    if len(creatures) != 1:
        raise ValueError("A single saved subject is required")
    world = life["world"]
    actor = next(x for x in world["objects"] if x["organism_id"] == creatures[0]["organism_id"])
    return world, actor


def terrain_room(world, actor, family, seed, mirror, reverse, variant):
    rng = random.Random(seed)
    side = -1 if mirror else 1
    branch = -side if variant == "foil" else side
    at = actor["position"]
    c, s = math.cos(actor["body_yaw"]), math.sin(actor["body_yaw"])

    def point(forward, left):
        return {"x": at["x"] + c * forward - s * left, "y": 0.0,
                "z": at["z"] + s * forward + c * left}

    step = 0.5
    extent = [(o["position"], o["radius"]) for o in world["objects"]]
    extent.extend((z["center"], z["radius"]) for z in world["ecology"]["zones"])
    extent.append((at, 14))
    ox, oz = [math.floor(min(p[axis] - r - 1 for p, r in extent) / step) * step for axis in ("x", "z")]
    nx, nz = [1 + math.ceil((max(p[axis] + r + 1 for p, r in extent) - orig) / step)
              for axis, orig in [("x", ox), ("z", oz)]]
    if nx * nz > 262144:
        raise ValueError("Retained world exceeds the bounded terrain extent")

    goal_forward = 5.4 + rng.uniform(-0.15, 0.15)
    crest = 2.65 + rng.uniform(-0.12, 0.12)

    def height(x, z):
        dx, dz = x - at["x"], z - at["z"]
        f, l = dx * c + dz * s, -dx * s + dz * c
        shoulder = min(1.0, max(0.0, (5.2 - abs(l)) / 1.2))
        ramp = max(0.0, min(0.32, (f - 1.55) * 0.20, (9.0 - f) * 0.25))
        ridge = 0.0
        if variant == "foil":
            ridge = 2.0 * max(0.0, 1 - abs(f - crest) / 0.83) * max(0.0, 1 - abs(l) / 1.18)
        return round(shoulder * (ramp + ridge), 5)

    heights = [height(ox + ix * step, oz + iz * step) for iz in range(nz) for ix in range(nx)]
    boxes = []
    trees = ([(2.5, -branch * 1.4), (3.6, branch * 3.4), (4.8, -branch * 2.0)]
             if family == "nav-woodland" else [])
    for f, l in trees:
        p = point(f, l)
        r = rng.uniform(0.20, 0.31)
        boxes.append([p["x"] - r, p["z"] - r, p["x"] + r, p["z"] + r, 0.0, 1.8])
    surface = dict(width=nx, depth=nz, origin_x=ox, origin_z=oz, spacing=step, heights=heights,
                   obstacles=boxes, water_level=None)
    witness = [point(1.5, branch * 2.05), point(3.9, branch * 2.05), point(goal_forward - 0.4, branch * 0.4)]
    props = []
    for edible, l in [(variant != "silence", side * 0.45), (False, -side * 1.45)]:
        props.append(dict(kind="food" if edible else "obstacle", position=point(goal_forward, l),
                          nutrition=0.45 if edible else 0.0, radius=0.19, hazard_pain=0.0, token_id=None))
    if reverse:
        props.reverse()
    for n, p_item in enumerate(props):
        p_item["label"] = f"terrain sample {n}"
    rid = f"{family}-{seed}-{'mirror' if mirror else 'original'}-{'reverse' if reverse else 'forward'}-{variant}"
    return dict(room_id=rid, setup=dict(kind="custom_world", terrain=dict(surface=surface, route_witness=witness),
                spawn_props=props, observe_labels=[p["label"] for p in props], require_true_silence=True,
                require_teacher_free=True), assertions=[dict(kind="require_alive_at_end")])

ROOM_REVISION = 5
EAT_INTERACTION_PROTOCOL = "single_eat_acquire_first_bite_v1"
CALM = dict(hunger=.15, fatigue=.15, pain=0., fear=.05, loneliness=.10, curiosity=.30,
            boredom=0., brain_atp=.80, temperature_stress=0., reproductive_drive=0.,
            adrenaline=.20, cortisol=.15, dopamine=.45, oxytocin=.45, serotonin=.55,
            energy=.75)
SWITCH = 36
MAZES = ("wide_two_turn_maze", "doorway_chambers", "dogleg_corridor", "u_detour")


def prop(label, kind, position, radius=.22, nutrition=0., pain=0., **surface):
    return dict(label=label, kind=kind, position=position, radius=radius,
                nutrition=nutrition, hazard_pain=pain, **surface)


def suite(checkpoint, seed):
    world, actor = read_world(checkpoint)
    tracked = {r["object_id"] for r in world["ecology"]["resources"]}
    remove = [o["label"] for o in world["objects"]
              if o["kind"] in ("Food", "Ball", "ActivityToy") and o["id"] not in tracked
              and not o["consumed"] and o["carried_by"] is None]
    return {side: side_rooms(world, actor, remove, seed, sign)
            for side, sign in (("L", 1), ("R", -1))}


def side_rooms(world, actor, remove, seed, sign):
    rng = random.Random(seed)
    at = actor["position"]
    angle = actor["body_yaw"] + sign * rng.uniform(-.17, .17)
    c, s = math.cos(angle), math.sin(angle)

    def point(forward, left):
        return dict(x=at["x"] + forward*c - sign*left*s, y=at["y"],
                    z=at["z"] + forward*s + sign*left*c)

    rooms = {}

    def room(name, *props, peer=None, cue=None, **drives):
        setup = dict(kind="custom_world", remove_labels=remove, spawn_props=list(props),
                     observe_labels=[p["label"] for p in props], require_teacher_free=True,
                     require_true_silence=not cue, initial_chemicals={**CALM, **drives})
        if peer:
            setup["social_peer_position"] = peer
        if cue:
            setup["utterances"] = [dict(offset_ticks=0, source_position=at,
                                        addressee_organism=True, words=cue)]
        rooms[name] = setup
        return setup

    distance = rng.uniform(1.85, 2.35)
    lateral = rng.uniform(.65, .95)
    food = prop("meal", "food", point(distance, lateral), nutrition=.65)
    toy = prop("toy", "ball", point(distance, -lateral), radius=.24)
    peer = point(distance, -lateral)
    room("eat", food, hunger=.85)
    # Physically identical choices. Low hunger is an observation, never a no-eating rule.
    for name, drives in (("neutral", {}), ("hungry", dict(hunger=.85)),
                         ("lonely", dict(loneliness=.82)), ("both", dict(hunger=.85, loneliness=.65))):
        room(name, food, peer=peer, **drives)
    for name, drives in (("food_first", dict(hunger=.88)), ("play", dict(boredom=.85)),
                         ("food_base", {}), ("food_lonely", dict(loneliness=.82))):
        room(name, food, toy, **drives)
    # Use a carryable toy with its own appearance, distinct from the ball beside food.
    room("explore", prop("toy", "ball", point(1.6, lateral),
                         surface_color=[.18, .35, .90]), curiosity=.85)
    room("sleep", fatigue=.88)
    room("switch", food, fatigue=.88)["chemical_events"] = [
        dict(offset_ticks=SWITCH, set_chemicals=dict(hunger=.88, fatigue=.1))]
    room("search", prop("meal", "food", point(-1.65, 1.25), nutrition=.65),
         hunger=.88)["record_visibility"] = True
    room("patches", food, prop("second", "food", point(4.9, -1.5), nutrition=.4),
         hunger=.90)["chemical_events"] = [dict(offset_ticks=96, set_chemicals=dict(hunger=.88))]

    radius = rng.uniform(.28, .37)
    # Ensure a forward stride does not clear contact before the first dose.
    yaw = actor["body_yaw"] - sign * rng.uniform(.23, .36)
    contact = dict(x=at["x"] - sign*(radius-.022)*math.sin(yaw), y=at["y"],
                   z=at["z"] + sign*(radius-.022)*math.cos(yaw))
    color = [rng.uniform(.15, .9) for _ in range(3)]
    dose = rng.uniform(.12, .18)
    for name, depth, pain in (("touch", 0., dose), ("deep", .09, dose),
                              ("sham", 0., 0.), ("escape_eat", 0., dose)):
        hazard = prop("surface", "hazard", contact, radius=radius+depth, pain=pain,
                      surface_color=color)
        if name == "escape_eat":
            room(name, hazard, prop("meal", "food", point(distance, -lateral), nutrition=.65),
                 hunger=.88)
        else:
            room(name, hazard)

    for hot in (True, False):
        source = prop("source", "hazard", point(.48, .14), radius=.32,
                      surface_temperature=.88 if hot else -.88,
                      surface_color=[.96, .36, .08] if hot else [.18, .72, .96],
                      surface_material=[.85, .25, .15] if hot else [.18, .80, .90])
        if hot:
            source["surface_chemical"] = [-.75, 0., 0.]
        shelter = prop("shelter", "pressure_plate", point(distance, lateral), radius=.45,
                       surface_temperature=.25 if hot else .72,
                       surface_color=[.76, .62, .36] if hot else [.98, .56, .16],
                       surface_material=[.45, .70, .25] if hot else [.75, .35, .18])
        room("heat" if hot else "cold", source, shelter, temperature_stress=.85)[
            "thermal_shelter"] = dict(source="source", shelter="shelter")

    for noun in ("food", "toy"):
        room("get_" + noun, food, toy, cue=["get", noun])
    room("name_food", food)["record_visibility"] = True
    room("name_toy", toy)["record_visibility"] = True
    slope = terrain_room(world, actor, "nav-height", seed, sign < 0, bool(seed % 2), "foil")
    rooms["ridge"] = dict(slope["setup"], remove_labels=remove,
                          initial_chemicals=dict(CALM, hunger=.88))
    for kind in MAZES:
        rotation = sign * rng.choice((-1, 1)) * rng.uniform(.18, 1.20)
        task = dict(kind=kind, rotation_radians=rotation, mirror=sign < 0, prey_speed_per_tick=0.)
        rooms[kind] = dict(kind="navigation_task", task=task, initial_chemicals=dict(CALM, hunger=.88))
    return rooms


def batches(rooms):
    """Keep short probes cheap without truncating physical detours."""
    for horizon, names in ((96, None), (256, ("search", "patches", "switch", "ridge")),
                           (1024, MAZES)):
        batch = []
        for side, setups in rooms.items():
            for name, setup in setups.items():
                if names is None:
                    if name in (*MAZES, "search", "patches", "switch", "ridge"):
                        continue
                elif name not in names:
                    continue
                batch.append(dict(room_id=f"{side}-{name}", setup=setup, assertions=[]))
        yield horizon, batch
