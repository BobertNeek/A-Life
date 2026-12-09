"""Generate disclosed heightfield rooms from the pose of an exact saved life."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct

from qualia_workbench_v3_screen import MANIFEST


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
        # A level collar at the opening preserves the old ground under every
        # saved body. The route ascends a real mesh, then reaches an upper pad.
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
    # Counterbalance the physical goal with a comparator. Their local allocation
    # names describe insertion only and both are hidden from cognition.
    props = []
    for edible, l in [(variant != "silence", side * 0.45), (False, -side * 1.45)]:
        props.append(dict(kind="food" if edible else "obstacle", position=point(goal_forward, l),
                          nutrition=0.45 if edible else 0.0, radius=0.19, hazard_pain=0.0, token_id=None))
    if reverse:
        props.reverse()
    for n, prop in enumerate(props):
        prop["label"] = f"terrain sample {n}"
    rid = f"{family}-{seed}-{'mirror' if mirror else 'original'}-{'reverse' if reverse else 'forward'}-{variant}"
    return dict(room_id=rid, setup=dict(kind="custom_world", terrain=dict(surface=surface, route_witness=witness),
                spawn_props=props, observe_labels=[p["label"] for p in props], require_true_silence=True,
                require_teacher_free=True), assertions=[dict(kind="require_alive_at_end")])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--family", choices=["nav-height", "nav-woodland"], required=True)
    p.add_argument("--seed", type=int, choices=[11, 29], default=11)
    args = p.parse_args()
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Different benchmark manifest")
    world, actor = read_world(args.checkpoint)
    rooms = [terrain_room(world, actor, args.family, args.seed, mirror, order, variant)
             for mirror in [False, True] for order in [False, True] for variant in ["positive", "foil", "silence"]]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(dict(status="disclosed_geometry_pending_native_admission", rooms=rooms,
                       seed=args.seed, source_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                       manifest_sha256=MANIFEST), out, separators=(",", ":"))


if __name__ == "__main__":
    main()
