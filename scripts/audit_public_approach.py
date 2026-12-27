"""Audit the fixed 862741 public Island approach screen from native receipts only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import struct

try:
    from blake3 import blake3
except ImportError:
    raise SystemExit("The receipt audit requires blake3 (python -m pip install blake3==1.0.12)")

SCHEMA = "qualia.public_island_approach.v1"
R86 = "certified-r86"
CERTIFIED = "17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965"
ASSET = "5fc93201f796626588e8eadea2a821adcf0a9fefb893e5b9e5b75cb857dabd7a"
# The v1 observer hashes the LF bytes of public_approach/layout.rs into each receipt.
LAYOUT_RULES = "7f40abbea0c92d46f850f56db487eaf82a8f3f558e25f32bd3f5621b732ca3f1"
PROFILES = ["GroundedTerrainVisionV1", "GroundedTerrainMotionV3"]
ARMS = [R86, "v1-01", "v3-01", "v1-11", "v3-11"]
SEEDS, LAYOUTS = (21419, 53047), (101, 102)
IDS, ROUTES = [1, 2, 3, 4], ("food", "distractor")
MASK = 2**64 - 1
FAILURES = {"missing_target", "target_consumed", "food_out_of_reach", "nonfood_out_of_reach",
            "food_solid_obstruction", "nonfood_solid_obstruction", "reachable_nonfood", "capability_unavailable",
            "held_by_player", "held_by_other", "grip_path_obstructed", "hand_placement_blocked", "other"}
CELLS = {f"{arm}-{seed}-{layout}-{mirror}-{ticks}.json": (arm, seed, layout, mirror, ticks)
         for arm, seed, layout, mirror, ticks in product(ARMS, SEEDS, LAYOUTS, (0, 1), (2400, 18000))
         if ticks == 2400 or arm == R86}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def number(x):
    require(type(x) in (int, float) and math.isfinite(x), f"invalid number {x!r}")
    return x


def uint(x, low=0, high=MASK):
    require(type(x) is int and low <= x <= high, f"expected integer in [{low}, {high}], got {x!r}")
    return x


def digest(x):
    require(re.fullmatch("[0-9a-f]{64}", x) and x != "0" * 64, "invalid hex digest")
    return x


def words(x, size=4):
    require(type(x) is list and len(x) == size and any(x), "invalid digest")
    return [uint(n, 0, 255 if size == 32 else MASK) for n in x]


def expect(obj, **fields):
    for key, value in fields.items():
        require(type(obj[key]) is type(value) and obj[key] == value, f"wrong {key}, expected {value!r}")


def read(path, native=False):
    require(not path.is_symlink() and path.is_file(), "expected regular file")
    raw = path.read_bytes()
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=number,
                     parse_float=lambda v: number(float(v)))
    if not native:
        return obj, sha256(raw).hexdigest()
    # Rust hashes the compact object before adding one field. Never reprint its floats.
    pin = digest(obj["receipt_blake3"])
    field = b',"receipt_blake3":"' + pin.encode("ascii") + b'"'
    require(raw.count(b'"receipt_blake3":') == raw.count(field) == 1
            and blake3(raw.replace(field, b"", 1)).hexdigest() == pin, "bad native receipt_blake3")
    return obj


def aligned(seen, key, value):
    require(seen.setdefault(key, value) == value, f"unaligned {key}")


def inventory(p, actor, tick, sealed):
    expect(p, organism=actor, tick=tick, next_sequence=sealed + 1, has_retained_sampler=False,
           pending_eligibility=False)
    words(p["snapshot_digest"])
    if not tick:
        expect(p, learning_key=False, replay_events=0, fast_state_words=0, lifetime_state_words=0,
               language_groundings=0, memory_entries=0)


def provenance(r, seen, pins, arm, seed):
    expect(r["conditions"], authority="Gameplay", training_sampler=False, prior=False, teacher=False,
           sampling="ordinary bounded exploration keyed by organism, tick and action identity",
           supplies="natural", mutations=False, age_death=True, hatch_limit=24, breeds="RivalLineages",
           juveniles=4, clock_offset=0)
    h = r["hardware"].copy()
    uint(h.pop("generation"), 1)
    expect(h, schema_version=1, gpu_layout_version=4)
    require(h["backend_api"] in ("vulkan", "dx12", "metal", "gl", "webgpu") and h["backend_version"].strip()
            and h["adapter_name"].strip() and uint(h["vendor_id"], 1) != 0x1414 and uint(h["device_id"], 1)
            and not re.search("swiftshader|llvmpipe|softpipe|lavapipe|cpu|software|warp|basic render|"
                              "fallback|noop|mock", h["adapter_name"], re.I), "expected a physical GPU")
    for key in ("driver_digest", "feature_digest", "limits_digest"):
        words(h[key])
    aligned(seen, "hardware", h)
    for key in ("runtime_profile", "activity_policy"):
        aligned(seen, key, words(r[key]))
    expect(r, layout_rules_blake3=LAYOUT_RULES)
    digest(r["admission_blake3"])
    s = r["subject"].copy()
    members = s.pop("residents")
    profile = int(arm.startswith("v3"))
    policy = None if arm == R86 else int(arm[-2:])
    expect(s, source=R86 if arm == R86 else "current", checkpoint_sha256=pins[arm], policy_version=policy,
           sensor_profile=PROFILES[profile], sensor_profile_raw=(3, 5)[profile], tier="Standard2048",
           weight_count=32768)
    digest(s["compiler_blake3"])
    digest(s["wiring_blake3"])
    asset = bytes(words(s["asset_digest"], 32)).hex()
    if s["compiler_policy"] is not None:
        expect(s["compiler_policy"], schema=1, policy_version=11973 if arm == R86 else policy)
        words(s["compiler_policy"]["birth_foundation_digest"], 32)
    if arm == R86:
        expect(s, current=None, germline_source="embedded_certified_r86")
        require(s["compiler_policy"] and asset == ASSET, "wrong embedded asset")
    else:
        expect(s["current"], founder_seed_base=862741, seed=862741 + policy, policy_version=policy,
               compiler_blake3=s["compiler_blake3"])
        require(s["germline_source"] in ("checkpoint_live_structural_topology", "inherited_neural_wiring"),
                "wrong Current source")
    aligned(seen, ("subject", arm), s)
    for actor, m in zip(IDS, members, strict=True):
        salt = 0x4845415254480001 if actor <= 2 else 0x4252414D424C0002
        mixed = ((seed ^ salt) * 0x9E3779B97F4A7C15) & MASK
        lineage = ((mixed << 17 | mixed >> 47) & MASK) or salt
        expect(m, id=actor, conception_seed=16 * seed + actor, lineage_id=lineage,
               breed="Hearthkin" if actor <= 2 else "Bramblekin")
        inventory(m["private"], actor, 0, 0)
        for key in ("genome_blake3", "compiler_blake3", "birth_checkpoint_blake3"):
            digest(m[key])
        words(m["phenotype_hash"])
        words(m["asset_digest"], 32)
        aligned(seen, ("sensor_layout_seed", arm), uint(m["sensor_layout_seed"]))
        if arm == R86:
            expect(m, sensor_layout_seed=15621054365286695212)
        aligned(seen, ("chemistry", seed, actor), digest(m["chemistry_blake3"]))
        aligned(seen, ("founder", arm, seed, actor),
                {k: v for k, v in m.items() if k not in ("birth_checkpoint_blake3", "private")})
    return profile


def vec(point):
    return tuple(number(point[k]) for k in "xyz")


def close(a, b, tolerance=0.001):
    require(math.isclose(number(a), b, abs_tol=tolerance), f"measurement {a} differs from {b}")


def climate(c, ticks):
    day, within = divmod(9600 + ticks, 19200)
    expect(c, day=day + 1, tick_of_day=within, start_offset=0)
    require(c["weather"] in ("Clear", "Breeze", "Rain", "Mist"), "unknown weather")


def opening(r, seen, layout, mirror, seed, profile):
    o = r["opening"]
    expect(o, geometry_blake3=digest(r["opening_blake3"]), edible_foods=476)
    expect(o["guards"], both_mirrors=True, profiles=PROFILES, food_in_reach=0)
    close(o["guards"]["max_range_difference"], 0.08, 1e-7)
    climate(o["climate"], 0)
    aligned(seen, ("climate", seed), o["climate"])
    aligned(seen, ("opening", layout, mirror), {k: v for k, v in o.items() if k != "climate"})
    expect(o["terrain"], version=2, digest=10209319968907438224)
    aligned(seen, "object_count", uint(o["object_count"], 477))
    draw, anchor = uint(o["draw"], 0, 2047), uint(o["anchor"], 1)
    cx, _, cz = vec(o["center"])
    close(o["nursery_distance"], math.hypot(cx - 95, cz - 185))
    require(o["nursery_distance"] >= 35.85, "nursery anchor")
    aligned(seen, ("pair", layout), dict(draw=draw, anchor=anchor, center=o["center"],
                                         pair_blake3=digest(o["pair_blake3"])))
    # Reconstruct the native draw in the horizontal plane. Terrain height comes from the receipt.
    d = sha256(SCHEMA.encode() + struct.pack("<QI", layout, draw)).digest()
    stations = o["stations"]
    objects = {anchor}
    for actor, s, life in zip(IDS, stations, r["founders"], strict=True):
        side = -1 if (actor - 1) % 2 == mirror else 1
        expect(s, id=actor, food_side=side)
        expect(life, id=actor)
        objects.add(uint(s["body"], 1))
        at = vec(s["position"])
        x, _, z = at
        radial = d[4] / 255 * math.tau + (actor - 1) * math.pi / 2
        yaw = radial + (d[4 + actor] / 255 - 0.5) * 0.70
        depth = 2.35 + 0.45 * d[8 + actor] / 255
        close(x, cx + 3.85 * math.cos(radial))
        close(z, cz + 3.85 * math.sin(radial))
        close(math.remainder(number(s["yaw"]) - yaw, math.tau), 0)
        aligned(seen, ("pose", layout, actor), (s["body"], at, s["yaw"]))
        peers = [(t["id"], math.dist(at, vec(t["position"]))) for t in stations if t["id"] != actor]
        for (peer, distance), (other, actual) in zip(s["peer_distances"], peers, strict=True):
            require(uint(peer) == other, "wrong peer")
            close(distance, actual)
        a, b = s["food"], s["distractor"]
        expect(a, kind="Food", care=None)
        expect(a["island_food"], variety="LanternPear", stage="Fresh")
        uint(a["island_food"]["bites_left"], 1)
        require(number(a["nutrition"]) > 0 and b["island_food"] is None and number(b["nutrition"]) == 0
                and ((b["kind"] == "Ball" and b["care"] in (None, "Ball", "BellWheel"))
                     or (b["kind"] == "Token" and b["care"] == "Doll")), "wrong alternatives")
        other, distance = s["nearest_other_food"]
        require(uint(other, 1) != a["id"] and number(distance) > max(a["range"], b["range"])
                and abs(a["range"] - b["range"]) <= 0.08001, "unmatched distances")
        require(len(s["slots_v1_v3"]) == 2, "missing profile")
        for pair in s["slots_v1_v3"]:
            require(len(pair) == 2 and uint(pair[0], 0, 15) != uint(pair[1], 0, 15), "invalid cue slots")
        first = life["first_decision"]
        expect(first, tick=1)
        words(first["base"])
        words(first["frame"])
        for key, sign, slot, cue in zip(ROUTES, (side, -side), s["slots_v1_v3"][profile],
                                        first["pair_cues"], strict=True):
            goal = s[key]
            objects.add(uint(goal["id"], 1))
            pos = vec(goal["position"])
            u, _, v = pos
            aligned(seen, ("object", actor, key), (goal["id"], goal["kind"], goal["care"]))
            aligned(seen, ("side", layout, actor, sign), (pos, goal["reachable_from"]))
            close(u, x + depth * math.cos(yaw) - sign * 1.25 * math.sin(yaw))
            close(v, z + depth * math.sin(yaw) + sign * 1.25 * math.cos(yaw))
            close(goal["range"], math.dist(at, pos))
            sx, _, sz = vec(goal["reachable_from"])
            planar = math.hypot(u - x, v - z)
            close(sx, u + (x - u) * 0.6 / planar)
            close(sz, v + (z - v) * 0.6 / planar)
            expect(cue, slot=slot)
            require(number(goal["radius"]) > 0 and 0 < number(cue["confidence"]) <= 1
                    and len(cue["chemical"]) == 3 and all(-1 <= number(x) <= 1 for x in cue["chemical"]),
                    "invalid target or cue")
            close(cue["distance"], goal["range"] / 8)
            left, forward = cue["bearing"]
            close(left, sign * 1.25 / planar)
            close(forward, depth / planar)
    require(len(objects) == 13, "reused anchor, body or object")


def first_tick(events):
    return events[0]["tick"] if events else None


def count_route(life, goal, key, pickups, bites, preparations, failed, group):
    route = life[key]
    target = goal["id"]
    grabs = [e for e in pickups if e["object"] == target]
    meals = [e for e in bites if e["object"] == target]
    unavailable = route["first_unavailable_tick"]
    for field, tick in route.items():
        if field.endswith("_tick") and tick is not None:
            uint(tick, 1, life["observed_ticks"])
    sites = [e for e in grabs if e["previous_owner"] is None and e["from"] == goal["position"]
             and (unavailable is None or e["tick"] <= unavailable)]
    expect(route, first_acquisition_tick=first_tick(grabs), first_site_acquisition_tick=first_tick(sites),
           first_bite_tick=first_tick(meals),
           eat_attempts=failed[target] + len(meals) + sum(e["object"] == target for e in preparations))
    exposed = uint(route["exposed_ticks"], 1, min(life["sealed"], unavailable or life["sealed"]))
    require(unavailable or exposed == life["sealed"], "incomplete route window")
    uint(route["offered_ticks"], 1, exposed)
    approaches = uint(route["approach_commands"], 0, exposed)
    steps = uint(route["closing_approach_steps"], 0, approaches)
    reach = route["first_reach_tick"]
    require(bool(steps) == (route["first_targeted_closing_tick"] is not None)
            and (not reach or not unavailable or reach <= unavailable)
            and (not sites or reach is not None and reach <= first_tick(sites)), "inconsistent route")
    counts = dict(founders=1, reached=int(reach is not None), targeted_closers=int(steps > 0),
                  approach_commands=approaches, closing_approach_steps=steps,
                  site_acquirers=int(bool(sites)), acquirers=int(bool(grabs)), acquisitions=len(grabs),
                  grab_attempts=uint(route["grab_attempts"]), eat_attempts=route["eat_attempts"],
                  failed_eat_attempts=failed[target], consumed_bites=len(meals),
                  nourishing_bites=sum(e["nutrition"] > 0 for e in meals),
                  nourished_founders=int(any(e["nutrition"] > 0 for e in meals)),
                  nutrition=sum(e["nutrition"] for e in meals))
    group[key].update(counts)
    if key == "distractor":
        group["distractors_by_kind"][goal["care"] or goal["kind"]].update(counts)


def interactions(life, events, end):
    birth, death, sealed = life["birth_tick"], life["death_tick"], life["sealed"]
    by_kind = defaultdict(list)
    last = birth, 0
    for e in events:
        kind, tick = e["kind"], uint(e["tick"], birth, end)
        if kind in ("acquired", "bite", "preparation"):
            seq = uint(e["seq"], 1, sealed)
            require(0 <= seq - last[1] <= tick - last[0] and (seq == last[1]) == (tick == last[0])
                    and sealed - seq <= end - tick,
                    "event sequence mismatch")
            last = tick, seq
            if kind != "preparation" or e["object"] is not None:
                uint(e["object"], 1)
            if kind == "acquired":
                require(str(uint(e["primitive"], 1)) in life["joint_commands"], "missing acquisition command")
                for key in ("from", "to", "observer", "step"):
                    vec(e[key])
                if e["previous_owner"] is not None:
                    uint(e["previous_owner"], 1)
        elif kind == "death":
            expect(e, tick=death, body=life["end"])
            require(type(e["sealed"]) is bool, "missing terminal seal status")
        elif kind == "hatch":
            expect(e, tick=birth)
            uint(e["lineage"], 1)
        else:
            raise ValueError(f"unexpected event {kind}")
        by_kind[kind].append(e)
    require(len(by_kind["death"]) == int(death is not None) and len(by_kind["hatch"]) == int(birth > 0),
            "unmatched death or hatch")
    pickups, bites, preps = (by_kind[k] for k in ("acquired", "bite", "preparation"))
    eats = {e["seq"] for e in bites + preps}
    require(len(eats) == len(bites) + len(preps), "duplicate EAT")
    reasons, failed = Counter(), Counter()
    tick, seq = birth, 0
    for f in life["failures"]:
        start = uint(f["first_tick"], tick + 1, end)
        tick = uint(f["last_tick"], start, end)
        lo = uint(f["first_sequence"], seq + 1, sealed)
        seq = uint(f["last_sequence"], lo, sealed)
        require(seq - lo == tick - start and lo <= start - birth and sealed - seq <= end - tick
                and f["reason"] in FAILURES
                and not any(i in eats for i in range(lo, seq + 1)), "invalid failed EAT run")
        if f["target"] is not None:
            uint(f["target"], 1)
        reasons[f["reason"]] += tick - start + 1
        failed[f["target"]] += tick - start + 1
    for counts in (life["failed_by_reason"], life["joint_commands"]):
        for value in counts.values():
            uint(value, 1, sealed)
    expect(life, failed_by_reason=dict(reasons), failed_eat_attempts=reasons.total(),
           acquisitions=len(pickups), eat_pickups=sum(e["primitive"] == 210 for e in pickups),
           preparations=len(preps), consumed_bites=len(bites), eat_attempts=reasons.total() + len(eats),
           grab_attempts=life["joint_commands"].get("211", 0), first_bite_tick=first_tick(bites),
           last_bite_tick=bites[-1]["tick"] if bites else None)
    require(life["joint_commands"].get("210", 0) == life["eat_attempts"] <= sealed, "wrong EAT total")
    uint(life["failed_grabs"], 0, life["grab_attempts"])
    return pickups, bites, preps, failed, reasons


def lifetime(life, station, events, ticks, toys, group):
    birth, death, sealed = life["birth_tick"], life["death_tick"], uint(life["sealed"])
    uint(birth, 0 if station else 1, 0 if station else ticks)
    end = ticks if death is None else uint(death, birth + 1, ticks)
    expect(life, alive=death is None, right_censored=death is None, observed_ticks=end - birth)
    require(sealed <= end - birth and (sealed > 0) == (life["first_decision"] is not None), "wrong seal count")
    cause = life["death_cause"]
    require(cause is None if death is None else cause in ("Starvation", "Injury", "OldAge", "Unknown"),
            "wrong death cause")
    for key in ("hungry_ticks", "sleep_ticks", "moving_ticks"):
        uint(life[key], 0, end - birth)
    uint(life["sleep_bouts"], 0, life["sleep_ticks"])
    pickups, bites, preps, failed, reasons = interactions(life, events, end)
    for e in bites:
        require(e["object"] not in toys and number(e["nutrition"]) >= 0, "nonphysical bite")
        number(e["energy_input"])
        vec(e["step"])
        close(e["energy_change"], e["after"]["energy"] - e["before"]["energy"], 1e-5)
        close(e["hunger_relief"], e["before"]["hunger"] - e["after"]["hunger"], 1e-5)
    for key in ("nutrition", "energy_change", "hunger_relief"):
        close(life[key if key == "nutrition" else "bite_interval_" + key], sum(e[key] for e in bites), 1e-5)
    fed = [e for e in bites if e["nutrition"] > 0]
    sleep = life["slept_after_feeding_tick"]
    if sleep is not None:
        require(fed and life["sleep_ticks"] and first_tick(fed) < uint(sleep, 1, end), "invalid sleep after feeding")
    expect(life, nourishing_bites=len(fed), first_nutrition_tick=first_tick(fed),
           nourishing_food_ids=sorted({e["object"] for e in fed}),
           second_distinct_food_tick=next((e["tick"] for e in fed if e["object"] != fed[0]["object"]), None),
           fed_after_sleep_tick=next((e["tick"] for e in fed if sleep and e["tick"] > sleep), None))
    if not station:
        return
    for key in ROUTES:
        count_route(life, station[key], key, pickups, bites, preps, failed, group)
    require(sum(life[k]["grab_attempts"] for k in ROUTES) <= life["grab_attempts"], "wrong targeted GRAB count")
    require(sum(life[k]["approach_commands"] for k in ROUTES) <= life["joint_commands"].get("101", 0),
            "wrong targeted APPROACH count")
    group["founders"].update({key: life[key] for key in (
        "observed_ticks", "hungry_ticks", "sleep_ticks", "acquisitions", "eat_pickups", "grab_attempts",
        "failed_grabs", "eat_attempts", "failed_eat_attempts", "preparations", "consumed_bites", "nourishing_bites",
        "nutrition", "bite_interval_energy_change", "bite_interval_hunger_relief")})
    group["founders"].update(total=1, alive=int(death is None), acquirers=int(bool(pickups)),
                             nourished=int(bool(fed)),
                             second_distinct_food=int(life["second_distinct_food_tick"] is not None),
                             fed_after_sleep=int(life["fed_after_sleep_tick"] is not None))
    group["failed_by_reason"].update(reasons)
    if death is not None:
        group["deaths"][cause] += 1


def closure(r, group):
    c, stations = r["closure"], r["opening"]["stations"]
    ticks = uint(r["ticks_executed"], 1, r["ticks_requested"])
    climate(c["final_climate"], ticks)
    for sig in (r["initial_world"], c["final_world"]):
        expect(sig, schema_version=8)
        words(sig["words"])
    require(r["initial_world"] != c["final_world"], "unchanged world signature after progression")
    digest(c["history_blake3"])
    digest(c["behavior_blake3"])
    lives = r["founders"] + c["offspring"]
    ids = [uint(life["id"], 1) for life in lives]
    require(ids == sorted(set(ids)), "duplicate or unordered lives")
    require(type(r["events"]) is list, "invalid event list")
    events = {actor: [] for actor in ids}
    for e in r["events"]:
        events[uint(e["id"], 1)].append(e)
    toys = {s["distractor"]["id"] for s in stations}
    for actor, life in zip(ids, lives):
        lifetime(life, stations[actor - 1] if actor <= 4 else None, events[actor], ticks, toys, group)
    alive = [life for life in lives if life["alive"]]
    for life, p in zip(alive, c["live_inventory"], strict=True):
        inventory(p, life["id"], ticks, life["sealed"])
    n = sum(life["sealed"] for life in lives)
    pending = uint(c["eggs_pending"])
    extinct = not alive and not pending
    expect(c, pending_eligibility=0, pending_publication=False, learning_receipts=n, sealed=n,
           terminal_rows=len(lives) - len(alive), eggs_hatched=len(c["offspring"]),
           eggs_laid=pending + len(c["offspring"]), extinct_at_tick=ticks if extinct else None)
    require(len(alive) <= 24 and (extinct or ticks == r["ticks_requested"]), "invalid live population or horizon")
    levels = c["throttle_levels"]
    require(levels.keys() <= {"0", "1", "2"} and sum(uint(x, 1) for x in levels.values()) == n,
            "dispatch count differs from seal count")
    group["throttle_levels"].update(levels)
    group["worlds"].update(total=1, ticks_executed=ticks, extinctions=int(extinct), sealed=n,
                            hatches=len(c["offspring"]), eggs_pending=pending, conceptions=uint(c["conceptions"]))


def audit(frozen, reports):
    manifest, frozen_sha = read(frozen)
    require(set(manifest) == set(ARMS[1:]), "wrong frozen arms")
    pins = {R86: CERTIFIED}
    for arm, item in manifest.items():
        expect(item, policy=int(arm[-2:]), profile=PROFILES[int(arm.startswith("v3"))])
        pins[arm] = digest(item["sha256"])
    require(len(set(pins.values())) == len(pins), "duplicate frozen checkpoint")
    present = {p.name for p in reports.iterdir() if p.suffix.lower() == ".json"}
    require(present == CELLS.keys(),
            f"missing {sorted(CELLS.keys() - present)}, extra {sorted(present - CELLS.keys())}")
    seen, groups, receipts, traces = {}, {}, {}, {}
    for name, (arm, seed, layout, mirror, ticks) in CELLS.items():
        try:
            r = read(reports / name, native=True)
            expect(r, schema=SCHEMA, seed=seed, layout_seed=layout, mirror=bool(mirror), ticks_requested=ticks)
            profile = provenance(r, seen, pins, arm, seed)
            opening(r, seen, layout, mirror, seed, profile)
            aligned(seen, ("initial_world", arm, seed, layout, mirror), r["initial_world"])
            key = arm, mirror, ticks
            if key not in groups:
                groups[key] = dict(arm=arm, mirror=mirror, ticks_requested=ticks, worlds=Counter(),
                                   founders=Counter(), food=Counter(), distractor=Counter(),
                                   distractors_by_kind=defaultdict(Counter), failed_by_reason=Counter(),
                                   deaths=Counter(), throttle_levels=Counter())
            closure(r, groups[key])
            receipts[name] = r["receipt_blake3"]
            traces[key, layout, seed] = r["closure"]["behavior_blake3"]
        except (ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    require(len(set(receipts.values())) == 48 and len({seen["pair", l]["pair_blake3"] for l in LAYOUTS}) == 2
            and len({seen["opening", l, m]["geometry_blake3"] for l in LAYOUTS for m in (0, 1)}) == 4,
            "duplicate receipt or opening geometry")
    for key, group in groups.items():
        group["layouts_with_identical_behavior_across_seeds"] = [
            l for l in LAYOUTS if traces[key, l, SEEDS[0]] == traces[key, l, SEEDS[1]]]
    return dict(schema="qualia.public_island_approach.audit.v1", frozen_sha256=frozen_sha,
                hardware=seen["hardware"], runtime_profile=seen["runtime_profile"],
                activity_policy=seen["activity_policy"], layout_rules_blake3=LAYOUT_RULES,
                subjects={arm: seen["subject", arm] for arm in ARMS},
                anchors={str(l): dict(seen["pair", l], geometry_blake3_by_mirror={
                    str(m): seen["opening", l, m]["geometry_blake3"] for m in (0, 1)}) for l in LAYOUTS},
                groups=list(groups.values()), receipts=receipts,
                limits=["Two layouts, two biology seeds. Four founders share each world.",
                        "Mirrors swap the same pairs. Long R86 observations reuse short conditions.",
                        "Behavior can repeat across seeds. Living founders are right-censored.",
                        "Routes follow assigned objects. Founder totals include other objects. Hatches are separate."])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--frozen", "--reports", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require(args.out.suffix.lower() == ".json", "output must be a new JSON file")
        result = json.dumps(audit(args.frozen, args.reports), indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
