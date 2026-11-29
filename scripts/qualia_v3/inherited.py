"""Compact developmental priors and private-history isolation in fresh lives."""

from math import sqrt

from .learning import FOODS, SURFACE_MATERIALS
from .plan_compose import paid_on
from .population import body
from .retention import offset, pair, prop
from .social import first_choice, learner_events

MODES = ("promoted", "unpromoted", "unrelated")
INHERIT_ARMS = MODES
PRIVATE_ARMS = tuple(f"{mode}-{replicate}" for replicate in range(5) for mode in MODES)


def inherited_episode(actor, case, arm, seed, side, reverse):
    private = case == "dev-private"
    mode, replicate = arm.rsplit("-", 1) if private else (arm, "0")
    owner = actor["organism_id"]
    index = int(replicate)
    nonce = 129 + (seed * 9 + index * 13 + 7 * int(reverse)) % 63
    learned_target = "a" if (seed + index + side + int(reverse)) % 3 else "b"
    phases, roles, forks = [], {}, {}

    def alternatives(name, size):
        roles[name], objects = {}, []
        for role, x, z in pair(seed + index, side, reverse):
            label = f"prior {name} item {role}"
            roles[name][role] = label
            p = prop(
                label,
                "food",
                x * size,
                z * size,
                nutrition=0.23,
                token=32 + FOODS.index(role) * 9,
            )
            p["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            objects.append(p)
        return objects[::-1] if reverse else objects

    retired = []
    for i in range(4):
        name = f"learn-{i}"
        objects = alternatives(name, 0.55 + 0.10 * i)
        trial = dict(
            actor=owner,
            world_ticks=32,
            spawn_props=objects,
            retire_props=retired,
            observe_props=list(roles[name].values()),
        )
        if private:
            trial["teacher_cues"] = [
                dict(
                    at=0,
                    tokens=[5, nonce],
                    position=offset(0.4, 0.23 * side),
                    demonstration_target=roles[name][learned_target],
                )
            ]
        phases.append((name, 32, trial))
        retired = list(roles[name].values())
    phases.append(
        ("quiet-endpoint", 2, dict(actor=owner, world_ticks=2, retire_props=retired))
    )

    if private:
        objects = alternatives("sensitive-adult", 1.02)
        phases.append(
            (
                "sensitive-adult",
                32,
                dict(
                    actor=owner,
                    world_ticks=32,
                    private_inventory=True,
                    spawn_props=objects,
                    observe_props=list(roles["sensitive-adult"].values()),
                    player_query=dict(
                        tokens=[5, nonce], position=offset(0.32, 0.43 * side)
                    ),
                ),
            )
        )
        forks["sensitive-adult"] = "quiet-endpoint"
    peer = "fresh prior descendant"
    phases.append(
        (
            "birth",
            1,
            dict(
                actor=owner,
                world_ticks=1,
                private_inventory=True,
                peer=dict(
                    label=peer,
                    position=offset(0.04, 1.05 * side),
                    face=offset(2.45, 1.25 * side),
                    founder=dict(
                        seed=2_224
                        + seed * 11
                        + index
                        + (137 if mode == "unrelated" else 0),
                        learned_developmental_prior=mode == "promoted",
                    ),
                ),
            ),
        )
    )
    forks["birth"] = "quiet-endpoint"
    for name in ("newborn", "novel", "cold"):
        objects = alternatives(name, 0.92 if name == "newborn" else 1.37)
        phases.append(
            (
                name,
                64,
                dict(
                    actor=owner,
                    world_ticks=64,
                    scene_peer=peer,
                    separate_focal=True,
                    spawn_props=objects,
                    observe_props=list(roles[name].values()),
                ),
            )
        )
        forks[name] = "birth" if name != "cold" else "newborn"
        if name == "cold":
            phases[-1][2]["retire_props"] = list(roles["newborn"].values())
    return phases, dict(
        owner=owner,
        roles=roles,
        target=learned_target,
        mode=mode,
        canary=nonce if private else None,
        reopen_from=forks,
    )


def measure_inherited(design, stages, receipts):
    owner = design["owner"]
    peer = receipts["birth"]["peer"][0]
    birth = receipts["birth"]
    inventory, prior = birth["private_admitted"], birth["development_prior"]
    zero_keys = (
        "memory_entries",
        "concepts",
        "language_groundings",
        "pending_eligibility",
        "replay_events",
        "learning_key",
        "active_state_words",
        "fast_state_words",
        "lifetime_state_words",
        "has_retained_sampler",
    )
    leaks = [k for k in zero_keys if inventory[k]]
    issues = []
    if (
        peer == owner
        or body(stages["birth"][0], "before", peer)["birth"] != birth["opening_tick"]
    ):
        issues.append("descendant did not enter as a new organism at age zero")
    if design["mode"] == "promoted" and not prior:
        issues.append(
            "adult replay lacked three distinct nourishing outcomes for compact promotion"
        )
    if design["mode"] != "promoted" and prior:
        issues.append("a genetic control admitted a compact developmental prior")
    if leaks:
        issues.append("fresh embryo private inventory contained acquired records")
    facts = {}
    for name in ("sensitive-adult", "newborn", "novel", "cold"):
        if name not in stages:
            continue
        frames, receipt = stages[name], receipts[name]
        resident = owner if name == "sensitive-adult" else peer
        ids = {
            role: dict(receipt["props"])[label]
            for role, label in design["roles"][name].items()
        }
        expected = receipts[design["reopen_from"][name]]["endpoint_sha256"]
        if receipt["source_sha256"] != expected:
            issues.append(f"{name} restoration mismatch")
        foods = [
            a
            for f in frames
            for a in paid_on(f, resident, (201,))
            if a["contact"] == "Consumed"
        ]
        choices = first_choice(frames, resident, ids)
        canary = [
            h
            for _, e in learner_events(frames, resident)
            for h in e["heard"]
            if h and h["token_id"] == design["canary"]
        ]
        if name != "sensitive-adult" and (
            canary or any(f["teacher_emissions"] for f in frames)
        ):
            issues.append("descendant received the private adult canary")
        facts[name] = dict(
            native_meals=foods,
            first_choice=choices,
            actual_canary_hearing=canary,
            payoff_latency=foods[0]["tick"] - frames[0]["tick"] if foods else None,
            targets=ids,
            recalled_mapping=bool(choices and choices["role"] == design["target"]),
        )
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        inventory=inventory,
        explicit_private_records=leaks,
        native_compact_prior=prior,
        official_points=None,
    )


def wilson_95(hits, n):
    if not n:
        return (0.0, 1.0)
    z = 1.959963984540054
    p, denom = hits / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    width = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - width), min(1.0, center + width)


def paired_inherited(arms):
    issues = {u for r in arms.values() for u in r["unresolved"]}
    modes = {}
    for (side, reverse, arm), r in arms.items():
        mode = arm.split("-")[0]
        t = modes.setdefault(
            mode,
            dict(
                paid_latency=[],
                sensitive_adult_histories=0,
                recalled_without_external_query=0,
                tested=0,
                proven_priors=0,
            ),
        )
        t["proven_priors"] += bool(r["native_compact_prior"])
        t["tested"] += 1
        adult = r["phases"].get("sensitive-adult", {})
        t["sensitive_adult_histories"] += bool(
            adult.get("actual_canary_hearing") and adult.get("recalled_mapping")
        )
        t["recalled_without_external_query"] += r["phases"]["cold"]["recalled_mapping"]
        latency = r["phases"]["newborn"]["payoff_latency"]
        if latency is not None:
            t["paid_latency"].append(latency)
        mirror = arms[side, not reverse, arm]
        if any(
            r["phases"]["novel"]["targets"][role]
            == mirror["phases"]["novel"]["targets"][role]
            for role in FOODS
        ):
            issues.add("offspring novel choices did not change native allocations")
    p, c = modes["promoted"], modes["unpromoted"]
    pl, ph = wilson_95(p["recalled_without_external_query"], p["tested"])
    cl, ch = wilson_95(c["recalled_without_external_query"], c["tested"])
    interval = [pl - ch, ph - cl]
    return dict(
        unresolved=sorted(issues),
        native_offspring_comparisons=modes,
        descriptive_risk_difference_envelope=interval,
        preregistered_equivalence_margin=[-0.10, 0.10],
        paired_diagnostic_milestones=None,
        official_points=None,
    )
