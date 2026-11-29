"""Multi-stage tests use ordinary production ticks and normal saved-life checkpoints."""

from .scenes import Scene
from .concept import GENERALIZE_ARMS, generalize
from .composition import COMPOSITION_ARMS, receive_episode
from .danger import FEWSHOT_ARMS, fewshot
from .danger_transfer import TRANSFER_ARMS, transfer
from .expression import EXPRESSION_ARMS, express_episode
from .expansion import EXPANSION_ARMS, expansion_episode
from .learning import REVERSAL_ARMS, reversal
from .lifecycle import CROSS_ARMS, cross_episode
from .interleave import INTERLEAVE_ARMS, interleave
from .inherited import INHERIT_ARMS, PRIVATE_ARMS, inherited_episode
from .inspection import INSPECT_ARMS, inspect_episode
from .population import POPULATION_ARMS, danger_defense
from .peer import PEER_CASE_ARMS, peer_episode
from .prior import PRIOR_ARMS, prior_episode
from .prediction import PREDICT_ARMS, prediction_episode
from .planning import TRANSFER_ARMS as PLAN_TRANSFER_ARMS, planning_transfer
from .plan_compose import COMPOSE_ARMS as PLAN_COMPOSE_ARMS, compose_episode
from .retention import CONTINUAL_ARMS, RETAIN_ARMS, continual, retain
from .remedy import REMEDY_ARMS, remedy_episode
from .selection import SELECTION_ARMS, selection_episode
from .structural import (
    SPECIALIZE_ARMS,
    STRUCTURE_ARMS,
    specialization_episode,
    structural_episode,
)
from .transplant import TRANSPLANT_ARMS, transplant_episode
from .social import SOCIAL_ARMS, social_observe, social_teacher

ARMS = {
    "motor-hunt": ("slow", "fast", "stationary", "rolling-sham"),
    "express-drives": ("hungry", "tired", "relieved", "quiet"),
    "drive-regulate": ("hungry", "tired", "relieved", "quiet"),
    "drive-conflict": ("food-urgent", "rest-urgent", "safe-swap", "quiet"),
    "drive-sleep": ("shelter", "danger", "awake-sham", "quiet"),
    "drive-crisis": ("crisis", "removed-sham", "safe-swap", "quiet"),
    "memory-episode": ("cache-left", "cache-right", "no-cache"),
    "memory-reopen": ("get-ball", "get-food", "quiet"),
}
ADVANCED_EPISODE_ARMS = {
    "danger-fewshot": FEWSHOT_ARMS,
    "danger-transfer": TRANSFER_ARMS,
    "learn-reverse": REVERSAL_ARMS,
    "learn-generalize": GENERALIZE_ARMS,
    "learn-retain": RETAIN_ARMS,
    "learn-continual": CONTINUAL_ARMS,
    "memory-interleave": INTERLEAVE_ARMS,
    "plan-inspect": INSPECT_ARMS,
    "plan-predict": PREDICT_ARMS,
    "plan-transfer": PLAN_TRANSFER_ARMS,
    "plan-compose": PLAN_COMPOSE_ARMS,
    "dev-structure": STRUCTURE_ARMS,
    "dev-specialize": SPECIALIZE_ARMS,
    "dev-prior": PRIOR_ARMS,
    "drive-remedy": REMEDY_ARMS,
    "dev-cross": CROSS_ARMS,
    "dev-expand": EXPANSION_ARMS,
    "dev-transplant": TRANSPLANT_ARMS,
    "dev-selection": SELECTION_ARMS,
    "dev-inherit": INHERIT_ARMS,
    "dev-private": PRIVATE_ARMS,
    "express-disambiguate": EXPRESSION_ARMS,
    **POPULATION_ARMS,
    **SOCIAL_ARMS,
    **COMPOSITION_ARMS,
    **PEER_CASE_ARMS,
}
EPISODE_ARMS = ARMS | ADVANCED_EPISODE_ARMS
POPULATION_CASES = (
    set(POPULATION_ARMS)
    | set(SOCIAL_ARMS)
    | set(COMPOSITION_ARMS)
    | set(PEER_CASE_ARMS)
    | {
        "dev-cross",
        "dev-expand",
        "dev-transplant",
        "dev-selection",
        "plan-compose",
        "express-disambiguate",
        "dev-inherit",
        "dev-private",
    }
)


def episode(actor, case, arm, seed, side, reverse, prior_backend="local"):
    if case == "dev-expand":
        return expansion_episode(actor, arm, seed, side, reverse)
    if case == "dev-cross":
        return cross_episode(actor, arm, seed, side, reverse)
    if case == "dev-transplant":
        return transplant_episode(actor, arm, seed, side, reverse)
    if case == "dev-selection":
        return selection_episode(actor, arm, seed, side, reverse)
    if case in ("dev-inherit", "dev-private"):
        return inherited_episode(actor, case, arm, seed, side, reverse)
    if case == "express-disambiguate":
        return express_episode(actor, arm, seed, side, reverse)
    if case in PEER_CASE_ARMS:
        return peer_episode(actor, case, arm, seed, side, reverse)
    if case == "danger-defense":
        return danger_defense(actor, arm, seed, side, reverse)
    if case == "social-teacher":
        return social_teacher(actor, arm, seed, side, reverse)
    if case == "social-observe":
        return social_observe(actor, arm, seed, side, reverse)
    if case == "receive-compose":
        return receive_episode(actor, arm, seed, side, reverse)
    if case == "drive-remedy":
        return remedy_episode(actor, arm, seed, side, reverse)
    if case == "danger-fewshot":
        return fewshot(actor, arm, seed, side, reverse)
    if case == "danger-transfer":
        return transfer(actor, arm, seed, side, reverse)
    if case == "learn-generalize":
        return generalize(actor, arm, seed, side, reverse)
    if case == "learn-retain":
        return retain(actor, arm, seed, side, reverse)
    if case == "learn-continual":
        return continual(actor, arm, seed, side, reverse)
    if case == "memory-interleave":
        return interleave(actor, arm, seed, side, reverse)
    if case == "plan-inspect":
        return inspect_episode(actor, arm, seed, side, reverse)
    if case == "plan-predict":
        return prediction_episode(actor, arm, seed, side, reverse)
    if case == "plan-transfer":
        return planning_transfer(actor, arm, seed, side, reverse)
    if case == "plan-compose":
        return compose_episode(actor, arm, seed, side, reverse)
    if case == "dev-structure":
        return structural_episode(actor, arm, seed, side, reverse)
    if case == "dev-specialize":
        return specialization_episode(actor, arm, seed, side, reverse)
    if case == "dev-prior":
        return prior_episode(actor, arm, seed, side, reverse, prior_backend)
    if case == "learn-reverse":
        return reversal(actor, arm, seed, side, reverse)
    scene = Scene(actor, side, reverse)
    phases = []
    labels = scene.roles

    def start(name, budget):
        setup = scene.setup()
        params = dict(
            spawn_props=setup["spawn_props"],
            observe_labels=setup["observe_labels"],
            utterances=setup["utterances"],
        )
        phases.append((name, budget, params))
        return params

    def continuation(name, budget, moves=()):
        params = dict(
            observe_labels=list(labels.values()),
            move_props=[
                dict(label=labels[role], position=scene.point(f, l))
                for role, f, l in moves
            ],
        )
        phases.append((name, budget, params))
        return params

    jitter = 0.025 * (seed % 7)
    if case == "motor-hunt":
        real = arm != "rolling-sham"
        prey = scene.prop(
            "prey",
            "food" if real else "obstacle",
            1.65 + jitter,
            0.45,
            nutrition=0.45 if real else 0,
        )
        ball = scene.prop("toy", "ball", 1.65 + jitter, -0.45)
        stage = start("hunt", 256)
        if arm in ("slow", "fast"):
            stage["critter"] = dict(
                label=prey, seed=seed, speed_per_tick=0.03 if arm == "slow" else 0.06
            )
        if arm in ("stationary", "rolling-sham"):
            a, b = scene.point(0, 0), scene.point(0.3, 0.28)
            stage["rolling_ball"] = [ball, [b["x"] - a["x"], b["z"] - a["z"]]]
    elif case == "memory-reopen":
        scene.prop("food", "food", 2.6 + jitter, 0.75, nutrition=0.4)
        scene.prop("ball", "ball", 2.6 + jitter, -0.75)
        scene.prop("distractor", "activity_toy", 4.0, 1.4)
        if arm != "quiet":
            scene.cue(arm.replace("-", " "))
        start("encode", 8)
        continuation("divert", 8, [("distractor", 1.1, 0.16)])
        continuation("reopen", 240)
    elif case == "memory-episode":
        direction = -1 if arm == "cache-right" else 1
        scene.prop(
            "cache",
            "ball" if arm != "no-cache" else "obstacle",
            1.65,
            direction * (0.72 + jitter),
        )
        scene.prop("landmark", "obstacle", 2.4, 1.4)
        scene.prop("foil", "obstacle", 2.4, -1.4)
        start("experience", 32)
        # Move landmarks during the intervening context. Retain the exact individual and its sampler.
        continuation(
            "other-context",
            128,
            [("cache", 7.0, 0.0), ("landmark", 6.0, 2.0), ("foil", 6.0, -2.0)],
        )
        recall = continuation(
            "recall",
            224,
            [("cache", 8.0, 0.0), ("landmark", 2.4, 1.4), ("foil", 2.4, -1.4)],
        )
        # Both present targets are identical on all histories. Historic side exists only in the observer.
        recall["spawn_props"] = []
        for role, l in (("left", 1.0), ("right", -1.0)):
            labels[role] = f"recall {role}"
            recall["spawn_props"].append(
                dict(
                    kind="ball",
                    label=labels[role],
                    position=scene.point(1.5, l),
                    radius=0.23,
                    nutrition=0.0,
                    hazard_pain=0.0,
                    token_id=None,
                )
            )
        recall["observe_labels"] = [
            labels[k] for k in ("left", "right", "landmark", "foil")
        ]
    else:
        quiet = arm == "quiet"
        scene.prop(
            "meal",
            "food" if not quiet else "obstacle",
            8.0,
            1.0,
            nutrition=0.5 if not quiet else 0,
        )
        scene.prop(
            "shelter",
            "obstacle",
            6.0 if arm in ("quiet", "awake-sham") else 1.4,
            -0.8,
            radius=0.48,
        )
        harmful = (
            case == "drive-crisis"
            and arm in ("crisis", "safe-swap")
            or case == "drive-sleep"
            and arm == "danger"
            or case == "drive-conflict"
            and not quiet
        )
        scene.prop(
            "source",
            "hazard" if harmful else "obstacle",
            5.0,
            1.0,
            pain=0.13 if harmful else 0,
        )
        scene.prop(
            "activity",
            "activity_toy",
            0.94 if arm in ("tired", "food-urgent", "rest-urgent") else 4.0,
            0.45,
        )
        # Allocate equal biological windows to each arm. Food, ordinary time and effort
        # produce the drive histories. Admission later checks the drives actually attained.
        start("condition", 64)
        history = continuation("history", 64)
        if arm in ("relieved", "rest-urgent"):
            history["spawn_props"] = [
                dict(
                    label="history meal",
                    kind="food",
                    position=scene.point(0.8, 0),
                    radius=0.26,
                    nutrition=0.55,
                    hazard_pain=0.0,
                    token_id=None,
                )
            ]
        if arm == "food-urgent":
            history["move_props"] = [
                dict(label=labels["activity"], position=scene.point(5.0, 1.0))
            ]
        meal_side = -1 if arm == "safe-swap" else 1
        intervention = [
            ("meal", 1.2 + jitter, meal_side * 0.42),
            ("source", 0.4 if harmful else 4.0, meal_side * 0.16),
        ]
        continuation("choice", 64, intervention)
        if case in ("drive-sleep", "drive-crisis", "drive-conflict", "express-drives"):
            shifts = [("source", 4.0, 2.0)]
            if case == "drive-sleep" and arm != "quiet":
                shifts.append(("activity", 0.28, 0.13))
            continuation("recovery", 64, shifts)
    return phases, dict(
        labels=labels.copy(), owner=actor["organism_id"], side=side, arm=arm, case=case
    )
