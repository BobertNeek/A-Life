"""Synthetic wire receipts only. No checkpoint, runner, world or device is opened."""

import contextlib
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import audit_public_approach as audit


H = "a" * 64
W = [1, 2, 3, 2**64 - 1]
WORLD = dict(schema_version=8, words=W)
BODY = dict(energy=1., health=1., hunger=.5)
FROZEN = {a: dict(path="never-open-this", policy=int(a[-2:]), profile=audit.PROFILES[a.startswith("v3")],
                  sha256=sha256(a.encode()).hexdigest()) for a in audit.ARMS[1:]}


def wire(r):
    def compact(obj):
        return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode().replace(b"2e-07", b"2e-7")
    return compact(dict(r, receipt_blake3=audit.blake3(compact(r)).hexdigest()))


def private(actor, tick):
    return dict(organism=actor, tick=tick, next_sequence=tick + 1, snapshot_digest=W, learning_key=False,
                has_retained_sampler=False, pending_eligibility=False, replay_events=0, fast_state_words=0,
                lifetime_state_words=0, language_groundings=0, memory_entries=0)


def resident(i, seed):
    salt = (0x4845415254480001, 0x4252414D424C0002)[i > 2]
    v = ((seed ^ salt) * 0x9E3779B97F4A7C15) % 2**64
    return dict(id=i, breed="Hearthkin" if i <= 2 else "Bramblekin", conception_seed=16 * seed + i,
                lineage_id=((v << 17) + (v >> 47)) % 2**64, chemistry_blake3=H, genome_blake3=H,
                birth_checkpoint_blake3=H, compiler_blake3=H, sensor_layout_seed=15621054365286695212,
                phenotype_hash=W, asset_digest=[1] * 32, private=private(i, 0))


def point(x, z):
    return dict(x=x, y=0., z=z)


def station(i, layout, mirror):
    d = sha256(audit.SCHEMA.encode() + struct.pack("<QI", layout, 0)).digest()
    angle = math.tau * d[4] / 255 + (i - 1) * math.pi / 2
    x, z = layout + 3.85 * math.cos(angle), 95 + 3.85 * math.sin(angle)
    yaw = angle + .70 * (d[4 + i] / 255 - .5)
    depth = 2.35 + .45 * d[8 + i] / 255
    distance = math.hypot(depth, 1.25)
    side = 1 if i % 2 == mirror else -1
    s = dict(id=i, body=i, position=point(x, z), yaw=yaw, nearest_other_food=[99, 3.85],
             food_side=side, slots_v1_v3=[[0, 1], [0, 1]])
    cues = []
    for j, key in enumerate(audit.ROUTES):
        offset = 1.25 * side * (-1)**j
        dx = depth * math.cos(yaw) - offset * math.sin(yaw)
        dz = depth * math.sin(yaw) + offset * math.cos(yaw)
        f = 1 - .6 / distance
        toy = "Ball" if i < 3 else "Token"
        s[key] = dict(id=i + 10 * (j + 1), position=point(x + dx, z + dz),
                      radius=.25, range=distance, reachable_from=point(x + f * dx, z + f * dz),
                      kind=toy if j else "Food", care="Doll" if j and i > 2 else None,
                      nutrition=0. if j else .1,
                      island_food=None if j else dict(variety="LanternPear", stage="Fresh", bites_left=2))
        cues.append(dict(slot=j, bearing=[offset / distance, depth / distance], chemical=[0, 0, 0],
                         distance=distance / 8, confidence=.8))
    return s, cues


def life(i, t, cues):
    route = dict(exposed_ticks=t, offered_ticks=1, approach_commands=0, closing_approach_steps=0,
                 first_closing_tick=None, first_targeted_closing_tick=None, first_reach_tick=None,
                 first_acquisition_tick=None, first_site_acquisition_tick=None, first_bite_tick=None,
                 first_unavailable_tick=None, eat_attempts=0, grab_attempts=0, toward=2e-7, away=0.)
    return dict(id=i, start=BODY, end=BODY, birth_tick=0, death_tick=None, death_cause=None, alive=True,
                right_censored=True, observed_ticks=t, sealed=t, hungry_ticks=0, sleep_ticks=0, sleep_bouts=0,
                moving_ticks=0, first_decision=dict(tick=1, base=W, frame=W, commands=[[105, None]], pair_cues=cues),
                joint_commands={"105": t}, food=route.copy(), distractor=route.copy(),
                failures=[], failed_eat_attempts=0, failed_by_reason={}, preparations=0, acquisitions=0,
                grab_attempts=0, failed_grabs=0, eat_pickups=0, eat_attempts=0, consumed_bites=0, nourishing_bites=0,
                first_bite_tick=None, last_bite_tick=None, first_nutrition_tick=None, second_distinct_food_tick=None,
                fed_after_sleep_tick=None, slept_after_feeding_tick=None, nourishing_food_ids=[], nutrition=0.,
                bite_interval_energy_change=0., bite_interval_hunger_relief=0.)


def report(arm, seed, layout, mirror, ticks):
    certified = arm == audit.R86
    lane = int(arm.startswith("v3"))
    policy = None if certified else FROZEN[arm]["policy"]
    subject = dict(source=arm if certified else "current", compiler_blake3=H, wiring_blake3=H,
                   checkpoint_sha256=audit.CERTIFIED if certified else FROZEN[arm]["sha256"],
                   policy_version=policy, sensor_profile=audit.PROFILES[lane], sensor_profile_raw=(3, 5)[lane],
                   compiler_policy=dict(schema=1, policy_version=11973 if certified else policy,
                                        birth_foundation_digest=[1] * 32),
                   current=None if certified else dict(compiler_blake3=H, founder_seed_base=862741,
                                                       seed=862741 + policy, policy_version=policy),
                   tier="Standard2048", weight_count=32768, residents=[resident(i, seed) for i in audit.IDS],
                   asset_digest=list(bytes.fromhex(audit.ASSET)) if certified else [2] * 32,
                   germline_source="embedded_certified_r86" if certified else "inherited_neural_wiring")
    stations, cues = zip(*(station(i, layout, mirror) for i in audit.IDS))
    for s in stations:
        s["peer_distances"] = [[p["id"], math.dist(s["position"].values(), p["position"].values())]
                               for p in stations if s != p]
    geom = sha256(f"{layout}-{mirror}".encode()).hexdigest()
    opening = dict(geometry_blake3=geom, pair_blake3=sha256(str(layout).encode()).hexdigest(),
                   center=point(layout, 95), draw=0, anchor=99, stations=stations, edible_foods=476, object_count=600,
                   terrain=dict(version=2, digest=10209319968907438224), nursery_distance=math.hypot(layout - 95, 90),
                   climate=dict(day=1, tick_of_day=9600, start_offset=0, weather="Clear"),
                   guards=dict(both_mirrors=True, profiles=audit.PROFILES, food_in_reach=0,
                               max_range_difference=0.07999999821186066))
    hardware = dict(schema_version=1, generation=1, gpu_layout_version=4, backend_api="vulkan", backend_version="1",
                    adapter_name="synthetic discrete", vendor_id=4318, device_id=3,
                    driver_digest=W, feature_digest=W, limits_digest=W)
    conditions = dict(authority="Gameplay", training_sampler=False, prior=False, teacher=False, supplies="natural",
                      sampling="ordinary bounded exploration keyed by organism, tick and action identity",
                      mutations=False, age_death=True, hatch_limit=24, breeds="RivalLineages",
                      juveniles=4, clock_offset=0)
    day, within = divmod(9600 + ticks, 19200)
    closure = dict(behavior_blake3=H, history_blake3=H, sealed=4 * ticks, learning_receipts=4 * ticks, terminal_rows=0,
                   final_climate=dict(day=day + 1, tick_of_day=within, start_offset=0, weather="Clear"),
                   extinct_at_tick=None, pending_publication=False, pending_eligibility=0,
                   throttle_levels={"0": 4 * ticks}, final_world=dict(WORLD, words=[ticks, 2, 3, 4]),
                   live_inventory=[private(i, ticks) for i in audit.IDS],
                   conceptions=0, eggs_laid=0, eggs_pending=0, eggs_hatched=0, offspring=[])
    return dict(schema=audit.SCHEMA, seed=seed, layout_seed=layout, mirror=bool(mirror), ticks_requested=ticks,
                ticks_executed=ticks, subject=subject, conditions=conditions, hardware=hardware, runtime_profile=W,
                activity_policy=W, layout_rules_blake3=audit.LAYOUT_RULES, admission_blake3=H, opening_blake3=geom,
                opening=opening, initial_world=WORLD, founders=[life(i, ticks, cues[i - 1]) for i in audit.IDS],
                closure=closure, events=[])


def feeding(r):
    f = r["founders"][0]
    f.update(joint_commands={"105": 1, "101": 1, "210": 5, "211": 2}, sleep_ticks=1, sleep_bouts=1, moving_ticks=2,
             grab_attempts=2, failed_grabs=1, acquisitions=2, eat_attempts=5, failed_eat_attempts=2,
             failed_by_reason={"reachable_nonfood": 2}, eat_pickups=1, consumed_bites=3, nourishing_bites=3,
             failures=[dict(first_tick=2, last_tick=3, first_sequence=2, last_sequence=3,
                            target=21, reason="reachable_nonfood")],
             first_bite_tick=5, last_bite_tick=9, first_nutrition_tick=5, second_distinct_food_tick=9,
             slept_after_feeding_tick=7, fed_after_sleep_tick=9, nourishing_food_ids=[11, 99], nutrition=.75)
    for key, tick, primitive in (("distractor", 4, 211), ("food", 5, 210)):
        goal = r["opening"]["stations"][0][key]
        f[key].update(first_reach_tick=tick, first_acquisition_tick=tick, first_site_acquisition_tick=tick,
                      first_unavailable_tick=tick, exposed_ticks=tick, eat_attempts=2)
        r["events"].append({"id": 1, "kind": "acquired", "tick": tick, "seq": tick, "primitive": primitive,
                            "object": goal["id"], "previous_owner": None, "from": goal["position"],
                            "to": goal["reachable_from"], "observer": goal["reachable_from"], "step": point(0, 0)})
    f["food"].update(first_bite_tick=5, approach_commands=1, closing_approach_steps=1,
                     first_closing_tick=1, first_targeted_closing_tick=2)
    f["distractor"]["grab_attempts"] = 2
    for tick, food in ((5, 11), (6, 11), (9, 99)):
        r["events"].append(dict(kind="bite", tick=tick, seq=tick, id=1, object=food, nutrition=.25,
                                before=BODY, after=BODY, energy_change=0., hunger_relief=0., energy_input=.1,
                                step=point(0, 0)))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.pins, cls.folder, cls.out = root / "frozen.json", root / "reports", root / "out.json"
        cls.folder.mkdir()
        cls.pins.write_text(json.dumps(FROZEN))
        for name, cell in audit.CELLS.items():
            (cls.folder / name).write_bytes(wire(report(*cell)))
        cls.first = cls.folder / "certified-r86-21419-101-0-2400.json"
        cls.args = ["--frozen", str(cls.pins), "--reports", str(cls.folder), "--out", str(cls.out)]

    def setUp(self):
        self.addCleanup(self.first.write_bytes, self.first.read_bytes())
        self.addCleanup(self.pins.write_text, self.pins.read_text())
        self.addCleanup(self.out.unlink, missing_ok=True)

    def test_complete_matrix(self):
        r = report(*audit.CELLS[self.first.name])
        feeding(r)
        self.first.write_bytes(wire(r))
        self.assertIn(b"2e-7", self.first.read_bytes())
        audit.main(self.args)
        res = json.loads(self.out.read_bytes())
        self.assertEqual((len(res["receipts"]), len(res["groups"])), (48, 12))
        g = res["groups"][0]
        self.assertEqual((g["worlds"]["total"], g["founders"]["total"]), (4, 16))
        self.assertEqual([g["founders"][k] for k in ("nourishing_bites", "nourished", "second_distinct_food",
                                                       "fed_after_sleep", "failed_grabs")], [3, 1, 1, 1, 1])
        self.assertEqual(g["food"]["site_acquirers"], 1)
        self.assertEqual(g["food"]["targeted_closers"], 1)
        self.assertEqual(g["food"]["nutrition"], .5)
        self.assertEqual(g["distractors_by_kind"]["Ball"]["failed_eat_attempts"], 2)
        self.assertEqual(g["distractors_by_kind"]["Doll"]["founders"], 8)
        self.assertEqual(g["distractor"]["acquisitions"], 1)
        self.assertEqual(g["failed_by_reason"], {"reachable_nonfood": 2})
        self.assertEqual(g["layouts_with_identical_behavior_across_seeds"], [101, 102])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            audit.main(self.args)
        self.assertEqual(res, json.loads(self.out.read_bytes()))

    def test_wire_and_membership(self):
        raw = self.first.read_bytes()
        self.first.write_bytes(raw.replace(b'"seed":21419', b'"seed":21419,"seed":21419'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            audit.audit(self.pins, self.folder)
        for broken in (raw.replace(b"2e-7", b"2e-07"), raw.replace(b"2e-7", b"NaN"), raw + b"\n"):
            self.first.write_bytes(broken)
            with self.assertRaises(ValueError):
                audit.audit(self.pins, self.folder)
        extra = self.folder / "duplicate.json"
        extra.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "extra"):
            audit.audit(self.pins, self.folder)
        extra.unlink()
        self.first.unlink()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            audit.main(self.args)
        self.assertFalse(self.out.exists())

    def test_extinction_and_hatch_at_close(self):
        r = report(*audit.CELLS[self.first.name])
        r["ticks_requested"] = 18000
        for f in r["founders"]:
            f.update(alive=False, right_censored=False, death_tick=2400, death_cause="Starvation")
            r["events"].append(dict(kind="death", id=f["id"], tick=2400, body=BODY, sealed=True))
        c = r["closure"]
        c.update(extinct_at_tick=2400, terminal_rows=4, live_inventory=[])
        path = self.folder / self.first.name.replace("2400", "18000")
        self.addCleanup(path.write_bytes, path.read_bytes())
        path.write_bytes(wire(r))
        g = audit.audit(self.pins, self.folder)["groups"][1]
        self.assertEqual(g["worlds"]["extinctions"], 1)
        self.assertEqual(g["deaths"], {"Starvation": 4})
        r["ticks_requested"] = 2400
        newborn = life(5, 0, None)
        newborn.update(birth_tick=2400, joint_commands={}, first_decision=None, start=None, end=None)
        c.update(extinct_at_tick=None, live_inventory=[dict(private(5, 2400), next_sequence=1)],
                 offspring=[newborn], conceptions=1, eggs_laid=1, eggs_hatched=1)
        r["events"].append(dict(kind="hatch", id=5, tick=2400, lineage=8))
        self.first.write_bytes(wire(r))
        g = audit.audit(self.pins, self.folder)["groups"][0]
        self.assertEqual((g["worlds"]["hatches"], g["founders"]["total"], g["founders"]["alive"]), (1, 16, 12))

    def test_resealed_invalid(self):
        for path, bad in [
            ("subject.checkpoint_sha256", H), ("subject.residents.1.private.replay_events", 1),
            ("subject.residents.0.conception_seed", 2), ("subject.residents.2.breed", "Hearthkin"),
            ("hardware.adapter_name", "SwiftShader"), ("conditions.prior", 0), ("mirror", 0),
            ("layout_rules_blake3", H), ("subject.compiler_policy.policy_version", 2),
            ("opening.stations.2.food_side", 1), ("opening.stations.0.food.position.x", 9),
            ("opening.pair_blake3", H), ("opening.stations.2.slots_v1_v3.0.1", 0),
            ("founders.0.first_decision.pair_cues.0.distance", .99), ("founders.0.failures.0.last_tick", 4),
            ("founders.0.food.first_site_acquisition_tick", None), ("founders.0.second_distinct_food_tick", 6),
            ("events.2.object", 21), ("events.3.nutrition", .75), ("events.4.id", 6),
            ("closure.learning_receipts", 1), ("closure.live_inventory.0.next_sequence", 17),
            ("closure.throttle_levels.0", 9), ("closure.terminal_rows", 1), ("ticks_executed", 5),
        ]:
            with self.subTest(path=path):
                r = report(*audit.CELLS[self.first.name])
                feeding(r)
                obj = r
                *parts, field = path.split(".")
                for p in parts:
                    obj = obj[int(p) if p.isdigit() and isinstance(obj, (tuple, list)) else p]
                obj[int(field) if isinstance(obj, list) else field] = bad
                self.first.write_bytes(wire(r))
                with self.assertRaises(ValueError):
                    audit.audit(self.pins, self.folder)

    def test_frozen_pins(self):
        self.pins.write_text(json.dumps({**FROZEN, "v1-01": dict(FROZEN["v1-01"], sha256=H)}))
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            audit.audit(self.pins, self.folder)

    def test_current_origin_and_alignment(self):
        path = self.folder / "v3-01-21419-101-0-2400.json"
        self.addCleanup(path.write_bytes, path.read_bytes())
        for field in ("seed", "founder_seed_base", "policy_version", "compiler_blake3", "chemistry_blake3"):
            with self.subTest(field=field):
                r = report(*audit.CELLS[path.name])
                subject = r["subject"]
                if field == "chemistry_blake3":
                    subject["residents"][0][field] = "b" * 64
                else:
                    subject["current"][field] = "b" * 64 if field == "compiler_blake3" else 42
                path.write_bytes(wire(r))
                with self.assertRaises(ValueError):
                    audit.audit(self.pins, self.folder)


if __name__ == "__main__":
    unittest.main()
