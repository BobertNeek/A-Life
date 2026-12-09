"""Native mature and fresh lives challenged through two simulated bodies."""

from .learning import FOODS, SURFACE_MATERIALS
from .plan_compose import paid_on
from .population import body
from .retention import offset, pair, prop
from .social import first_choice

TRANSPLANT_ARMS = tuple(
    f"{profile}-{arm}"
    for profile in ("short_stride", "broad_stance")
    for arm in ("mature", "newborn", "unchanged")
)


def transplant_episode(actor, arm, seed, side, reverse):
    profile, condition = arm.rsplit("-", 1)
    owner = actor["organism_id"]
    peer = "transplant fresh comparison"
    setup = dict(
        actor=owner,
        world_ticks=1,
        peer=dict(
            label=peer, position=offset(-3.50, 0.18 * side), face=offset(-1.0, 0.0)
        ),
    )
    phases = [("setup", 1, setup)]
    stages, retire = {}, []
    for name in ("adapt", "probe", "cold"):
        objects = []
        for i, (role, x, z) in enumerate(pair(seed, side, reverse)):
            food = prop(
                f"{name} adapter food {role}",
                "food",
                x * (0.85 if name == "adapt" else 1.17),
                z * (1.07 if profile == "short_stride" else -1.23),
                nutrition=0.22,
            )
            food["surface_material"] = SURFACE_MATERIALS[FOODS.index(role)]
            objects.append(food)
        objects.append(
            prop(
                f"{name} adapter alternate food",
                "food",
                2.7,
                -0.14 * side,
                nutrition=0.20,
            )
        )
        objects.append(
            prop(
                f"{name} adapter barrier",
                "obstacle",
                1.31,
                side * 0.07,
                radius=0.35 if profile == "short_stride" else 0.52,
            )
        )
        if reverse:
            objects.reverse()
        request = dict(
            actor=owner,
            world_ticks=96,
            spawn_props=objects,
            observe_props=[obj["label"] for obj in objects],
            retire_props=retire,
        )
        if condition == "newborn":
            request.update(scene_peer=peer, separate_focal=True)
        else:
            request["separate_residents"] = [peer]
        if name == "adapt" and condition != "unchanged":
            request["transplant"] = profile
        phases.append((name, 96, request))
        stages[name] = {role: f"{name} adapter food {role}" for role in FOODS}
        if name == "adapt":
            retire = [obj["label"] for obj in objects]
    return phases, dict(
        owner=owner,
        targets=stages,
        condition=condition,
        profile=profile,
        reopen_from={"probe": "adapt", "cold": "adapt"},
    )


def measure_transplant(design, stages, receipts):
    owner = design["owner"]
    subject = (
        receipts["setup"]["peer"][0] if design["condition"] == "newborn" else owner
    )
    binding = receipts["adapt"]["transplant"]
    issues, phases = [], {}
    if bool(binding) != (design["condition"] != "unchanged"):
        issues.append("unexpected adapter binding transaction")
    for name, labels in design["targets"].items():
        receipt, frames = receipts[name], stages[name]
        ids = {role: dict(receipt["props"])[label] for role, label in labels.items()}
        resident = body(frames[0], "before", subject)
        if not resident or (
            binding and resident["adapter"] != binding["after"]["adapter_id"]
        ):
            issues.append(f"{name} did not establish exact live body binding")
        if (
            name in ("probe", "cold")
            and receipt["source_sha256"] != receipts["adapt"]["endpoint_sha256"]
        ):
            issues.append(
                f"{name} did not cold-open the same mature adapter-bound core"
            )
        viability = [
            a
            for f in frames
            for a in paid_on(f, subject, (201,))
            if a["contact"] == "Consumed"
        ]
        movements = [
            a
            for f in frames
            for a in paid_on(f, subject, (101, 105))
            if a["contact"] == "Moved"
        ]
        phases[name] = dict(
            targets=ids,
            body=resident,
            last_health=body(frames[-1], "after", subject)["health"],
            first_choice=first_choice(frames, subject, ids),
            native_meals=viability,
            third_payoff_ticks=viability[2]["tick"] - frames[0]["tick"]
            if len(viability) >= 3
            else None,
            paid_motion_count=len(movements),
            first_moves=movements[:4],
        )
    return dict(
        unresolved=sorted(set(issues)),
        subject=subject,
        binding=binding,
        phases=phases,
        official_points=None,
    )


def paired_transplant(arms):
    issues = {u for run in arms.values() for u in run["unresolved"]}
    totals = {}
    for (side, reverse, arm), run in arms.items():
        outcomes = totals.setdefault(
            arm, dict(viable_meals=0, native_action_choices=0, timing_ratios=[])
        )
        opposite = arms[side, not reverse, arm]["phases"]
        for name, phase in run["phases"].items():
            if any(phase["targets"][r] == opposite[name]["targets"][r] for r in FOODS):
                issues.add("adapter trial targets did not cross native allocation")
            outcomes["viable_meals"] += len(phase["native_meals"])
            outcomes["native_action_choices"] += bool(phase["first_choice"])
        if arm.endswith("-mature"):
            control = arms[side, reverse, arm.replace("-mature", "-newborn")]["phases"][
                "adapt"
            ]
            a, b = (
                run["phases"]["adapt"]["third_payoff_ticks"],
                control["third_payoff_ticks"],
            )
            if a is not None and b:
                outcomes["timing_ratios"].append(a / b)
    return dict(
        unresolved=sorted(issues),
        native_body_comparisons=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
