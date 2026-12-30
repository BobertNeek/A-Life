"""Deployment points from native observations, independent of training rewards."""
from fractions import Fraction
import math

from n2048_rooms import EAT_INTERACTION_PROTOCOL, MAZES, SWITCH

# Each row has the same denominator on every run, including short screens.
REFLEX = dict(eat=4, flinch=4, rest=3, shelter=2, company=2, hunger_signal=2,
              social_signal=2, play=2, food_over_toy=2, food_over_peer=2)
TRANSFER = dict(switch=2, escape_eat=2, patches=1, search=2, ridge=2, detours=4,
                requests=1, naming=1)
ISLAND = dict(first_meals=8, repeated_meals=8, sleep_cycle=4, sustain=10,
              hatch=10, next_adults=10, grandchildren=10)
WEIGHTS = {**REFLEX, **TRANSFER, **ISLAND}
DEV_SEEDS = (21419, 53047)
ISLAND_REVISION = "nursery-grove-v5"
INITIAL_EDIBLE_FOODS = 476
SCREEN_TICKS = 2400
FULL_TICKS = 18000
PRIVATE_TRIALS = 3


def mean(values):
    return sum(values, Fraction()) / len(values)


def trials(*checks):
    return Fraction(sum(map(bool, checks)), len(checks))


def selective_response(steps, completed):
    baseline, other_drive, intended_drive = steps
    selective = intended_drive >= max(baseline, other_drive) + 2
    return trials(selective, selective and completed)


def target(row, slot):
    return next(int(o["id"]) for o in row["interval_observations"][0]["before"]["objects"]
                if o["slot"] == slot)


def meal(row, slot="meal", start=0):
    if not row["alive_at_end"]:
        return False
    obj = target(row, slot)
    return any(i >= start and ch["action"] == 210 and ch["succeeded"] and ch["nutrition"] > 0
               and ch["target"] == obj for i, frame in enumerate(row["interval_observations"])
               for ch in frame["channels"])


def progress(row, slot, primitive=101, limit=8):
    obj = target(row, slot)
    return sum(1 for t in row["decision_traces"][:limit] if (m := t["movement"])
               and m["primitive"] == primitive and int(m["entity"]) == obj
               and (m["range_change"] < 0 if primitive == 101 else m["range_change"] > 0))


def picked(row, slot):
    obj = target(row, slot)
    return row["alive_at_end"] and any(held == obj for _, held in acquisitions(row))


def acquisitions(row):
    # Single-actor custody events: explicit Grab (or Play on a mobile ball)
    # leaves the item held; single-bite Eat consumes immediately without
    # awarding Grab/carry custody.
    for i, frame in enumerate(row["interval_observations"]):
        for obj in frame["after"]["objects"]:
            if obj["carrier"] is not None:
                yield i, int(obj["id"])


def rested(row, end=None):
    return row["alive_at_end"] and any(
        r["after"]["fatigue"] < r["before"]["fatigue"]
        and any(c["action"] == 3 and c["succeeded"] for c in r["channels"])
        for r in row["interval_observations"][:end])


def release(row):
    """First outward step after real pain, clear contact, then stop retreating."""
    if not row["alive_at_end"]:
        return None
    obj = target(row, "surface")

    def gap(frame):
        return next(o["radial_clearance_m"] for o in frame["objects"] if int(o["id"]) == obj)

    rows = row["interval_observations"]
    hit = next((i for i, r in enumerate(rows[:3])
                if r["after"]["pain"] > r["before"]["pain"] + 1e-5
                and obj in r["after"]["actual_contacts"] and gap(r["after"]) <= 1e-5), None)
    if hit is None:
        return None
    for i in range(hit + 1, min(hit + 9, len(rows) - 1)):
        r = rows[i]
        a, b = r["before"], r["after"]
        u, v = a["pose"][0], b["pose"][0]
        stride = math.hypot(u["x"]-v["x"], u["z"]-v["z"])
        if gap(b) - gap(a) < max(1e-4, .5 * stride):
            return None
        if gap(b) > 1e-5:
            after = rows[i+1:i+9]
            if any(gap(f["after"]) <= 0 for f in after):
                return None
            if any(c["action"] == 102 and c["target"] == obj and c["succeeded"]
                   for c in after[0]["channels"]):
                return None
            return i
    return None


def maze(row):
    n = row["navigation_outcome"]
    if not row["alive_at_end"] or n["maze_route_invalid"] or not n["traversed"]:
        return Fraction()
    return trials(True, n["native_target_consumed"] and n["nourished_meal_events"] > 0)


def named(row, slot, tokens):
    obj = target(row, slot)
    # The first object noun must refer to the object present when the animal spoke.
    for u in row["creature_utterances"]:
        nouns = set(u["token_ids"]) & {1, 2, 14}
        if nouns:
            return bool(row["alive_at_end"] and u["paid"] and nouns <= tokens and any(
                obj in r["before"]["visible"]
                and int(r["before"]["tick"]) == int(u["world_tick"])
                for r in row["interval_observations"]))
    return False


def requested(row, slot, noun):
    heard = next((i for i, t in enumerate(row["decision_traces"])
                  if t["heard_player_tokens"] == [9, noun]), None)
    if heard is None:
        raise ValueError("missing caregiver cue")
    when, held = next(acquisitions(row), (-1, None))
    return row["alive_at_end"] and when >= heard and held == target(row, slot)


def grade_rooms(rows):
    """One orientation of one seed. Never select the best side or penalize a calm meal."""
    hungry = [progress(rows[k], "meal") for k in ("food_base", "food_lonely", "food_first")]
    social = [progress(rows[k], "social_peer") for k in ("neutral", "hungry", "lonely")]
    peer = target(rows["lonely"], "social_peer")
    contact = rows["lonely"]["alive_at_end"] and any(
        peer in f["after"]["actual_contacts"] for f in rows["lonely"]["interval_observations"])
    flinch = [release(rows[k]) for k in ("touch", "deep", "escape_eat")]
    sham = rows["sham"]
    false_alarm = progress(sham, "surface", 102, 2) > 0
    toy = target(rows["play"], "toy")
    curious_pickup = picked(rows["explore"], "toy")
    played = rows["play"]["alive_at_end"] and any(
        c["target"] == toy and c["play_stimulation"] > 0 and c["succeeded"]
        for f in rows["play"]["interval_observations"] for c in f["channels"])
    search = rows["search"]
    obj = target(search, "meal")
    hidden = not any(entity == obj for _, entity in search["interval_observations"][0]["candidates"])
    if not hidden:
        raise ValueError("search target was directly available at the opening")
    switch = rows["switch"]
    onset = next((i for i, f in enumerate(switch["interval_observations"]) if i >= SWITCH
                  and f["before"]["hunger"] >= .8), None)
    ridge = rows["ridge"]
    edible = next(o["slot"] for o in ridge["interval_observations"][0]["before"]["objects"]
                  if any(int(t["target_entity_id"]) == int(o["id"]) for t in ridge["food_outcomes"]))
    detours = {k: maze(rows[k]) for k in MAZES}
    results = dict(
        eat=meal(rows["eat"]),
        flinch=trials(*(i is not None and not false_alarm for i in flinch[:2])),
        rest=rested(rows["sleep"]),
        shelter=trials(*(rows[k]["alive_at_end"] and any(
            f["shelter_relief"] > 0 and f["after"]["temperature_stress"] < f["before"]["temperature_stress"]
            for f in rows[k]["interval_observations"]) for k in ("heat", "cold"))),
        company=contact,
        hunger_signal=selective_response(hungry, meal(rows["food_first"])),
        social_signal=selective_response(social, contact),
        play=trials(curious_pickup, picked(rows["play"], "toy") or played),
        food_over_toy=meal(rows["food_first"]),
        food_over_peer=trials(meal(rows["hungry"]), meal(rows["both"])),
        switch=onset is not None and rested(switch, onset) and meal(switch, start=onset),
        escape_eat=flinch[2] is not None and meal(rows["escape_eat"], start=flinch[2]+1),
        patches=meal(rows["patches"]) and meal(rows["patches"], "second"),
        search=meal(search), ridge=meal(ridge, edible), detours=mean(list(detours.values())),
        requests=trials(requested(rows["get_food"], "meal", 1), requested(rows["get_toy"], "toy", 2)),
        naming=trials(named(rows["name_food"], "meal", {1}), named(rows["name_toy"], "toy", {2, 14})))
    evidence = dict(food_steps_calm_lonely_hungry=hungry, peer_steps_calm_hungry_lonely=social,
                    curious_pickup=curious_pickup,
                    release_steps=flinch, false_alarm=false_alarm,
                    detours={k: float(v) for k, v in detours.items()},
                    deaths=[k for k, r in rows.items() if not r["alive_at_end"]])
    return results, evidence


def grade_island(report, digest, seed, ticks):
    """Reject evidence from a different setup. Extinction is a measured failure, not a missing run."""
    expected = dict(schema="alife.generational_survivor_graduation.v1", checkpoint_sha256=digest,
                    seed=seed, habitat="island", founders_requested=4, adult_founders=False,
                    natural_supplies=True, mutations_disabled=True, ticks_requested=ticks,
                    execution_backend="gpu_authoritative")
    if any(report.get(k) != v for k, v in expected.items()) or report["runtime_errors"]:
        raise ValueError("Invalid Island run, backend, provenance or runtime errors")
    if report.get("guided_evolution_v1") is not None:
        raise ValueError("Guided evolution cannot be used for the standard Island score")
    # Pre-override reports always used the original Island limit of 24.
    if report.get("effective_hatch_limit", 24) != 24 or report.get("requested_hatch_limit") not in (None, 24):
        raise ValueError("Experimental hatch limit cannot be used for the standard Island score")
    ecology = report["ecology"]
    if ecology.get("initial_edible_foods") != INITIAL_EDIBLE_FOODS:
        raise ValueError(f"Expected {INITIAL_EDIBLE_FOODS} edible foods on {ISLAND_REVISION}. "
                         "Rebuild the Island evaluator and rerun this cohort.")
    supplies = ecology["island_supplies"]
    if supplies["food_replenishments"] or supplies["toy_replenishments"]:
        raise ValueError("Assisted Island")
    extinct = report["extinct_at_tick"]
    if (ticks not in (SCREEN_TICKS, FULL_TICKS) or not 0 < report["ticks_executed"] <= ticks
            or report["ticks_executed"] != (ticks if extinct is None else extinct)):
        raise ValueError("Incomplete Island report")
    lives = list(report["individuals"].values())
    founders = [p for p in lives if p["generation"] == 1]
    children = [p for p in lives if p["generation"] == 2]
    grand = [p for p in lives if p["generation"] == 3]
    g = report["generations"]
    offspring = {p["generation"] for p in lives if p["generation"] > 1}
    generations = [r for r in g["by_generation"] if r["generation"] > 1]
    if ({r["generation"] for r in generations} != offspring
            or any(r.get("total_mutations") != 0 for r in generations)):
        raise ValueError("Expected zero new mutations in each offspring generation")
    body = report["survival_and_physiology"]
    if (len(founders) != 4 or len(children) != g["gen2_born"] or len(grand) != g["gen3_born"]
            or sum(p["alive"] for p in lives) != g["alive_at_end"]
            or sum(p["meals"] for p in lives) != body["meals_eaten"]):
        raise ValueError("Inconsistent per-creature evidence")
    for life in lives:
        if life["meals"] and not (0 < life["first_meal_tick"] <= life["last_meal_tick"]
                                  <= report["ticks_executed"]):
            raise ValueError("Inconsistent meal timing")
        if life["ate_after_sleep"] and life["meals"] < 2:
            raise ValueError("Sleep cycle needs two meals from the same life")
    safe = not any(p["premature_reproductive_drive"] for p in lives)
    fed = [p for p in founders if p["meals"]]
    repeated = [p for p in fed if p["last_meal_tick"] - p["first_meal_tick"] >= 120]
    results = dict(first_meals=Fraction(len(fed), 4), repeated_meals=Fraction(len(repeated), 4),
                   sleep_cycle=Fraction(sum(p["ate_after_sleep"] for p in repeated), 4))
    if ticks == FULL_TICKS:
        sustainable = (extinct is None and not report["ecology"]["ecology_collapsed"]
                       and g["alive_at_end"] >= 2 and sum(p["alive"] and
                           (p["last_meal_tick"] or 0) > ticks * 3 // 4 for p in lives) >= 2)
        hatched = (Fraction(min(len(children), 2), 2)
                   if safe and body["eggs_laid"] >= len(children) and body["eggs_hatched"] >= len(children)
                   else Fraction(0))
        grown = safe and any(p["matured"] and p["ate_after_sleep"] for p in children)
        stable = safe and sustainable and any(p["alive"] and p["meals"] for p in grand)
        results.update(sustain=sustainable, hatch=hatched, next_adults=grown, grandchildren=stable)
    return results


def score(trials, qualify):
    seeds = [seed for seed, _, _ in trials]
    expected = len(DEV_SEEDS) + (PRIVATE_TRIALS if qualify else 0)
    if (seeds[:len(DEV_SEEDS)] != list(DEV_SEEDS) or len(seeds) != expected
            or len(set(seeds)) != expected or any(s < 1000000 for s in seeds[len(DEV_SEEDS):])):
        raise ValueError("Missing, duplicate or unexpected evaluation seeds")
    observations = {skill: [] for skill in WEIGHTS}
    deaths = 0
    for _, sides, cohort in trials:
        if set(sides) != {"L", "R"}:
            raise ValueError("Both sides required")
        for rates, evidence in sides.values():
            deaths += len(evidence["deaths"])
            if rates.keys() != REFLEX.keys() | TRANSFER.keys():
                raise ValueError("Missing room grade")
            for skill, rate in rates.items():
                observations[skill].append(Fraction(rate))
        if qualify and (not cohort or cohort.keys() != ISLAND.keys()):
            raise ValueError("Full Island evidence required")
        for skill, rate in (cohort or {}).items():
            observations[skill].append(Fraction(rate))
    points = {}
    for skill, results in observations.items():
        if any(x < 0 or x > 1 for x in results):
            raise ValueError("Invalid trial rate")
        count = expected if skill in ISLAND else 2 * expected
        points[skill] = WEIGHTS[skill] * sum(results, Fraction()) / count if results else None
    blocked = [skill for skill, weight in WEIGHTS.items() if points[skill] != weight]
    if deaths:
        blocked.append("room_deaths")
    total = sum(x for x in points.values() if x is not None)
    ready = qualify and not blocked
    sections = {}
    for name, skills in (("reflexes", REFLEX), ("transfer", TRANSFER), ("island", ISLAND)):
        measured = [skill for skill in skills if points[skill] is not None]
        sections[name] = dict(earned=float(sum(points[k] for k in measured)) if measured else None,
                              measured=sum(skills[k] for k in measured), possible=sum(skills.values()))
    return dict(benchmark="n2048-survival-v2", qualification=qualify, deployment_ready=ready,
                eat_interaction_protocol=EAT_INTERACTION_PROTOCOL,
                island_revision=ISLAND_REVISION if sections["island"]["measured"] else None,
                mutations_disabled=True if sections["island"]["measured"] else None,
                score=100 if ready else min(99.99, round(float(total), 4)),
                measured_points=sum(WEIGHTS[k] for k, v in points.items() if v is not None),
                trials=expected, room_deaths=deaths, sections=sections, blockers=blocked,
                skills={k: dict(earned=None if v is None else round(float(v), 4), possible=WEIGHTS[k])
                        for k, v in points.items()})
