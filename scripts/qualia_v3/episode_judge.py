"""Measure ordinary-life stages. Missing preconditions are distinct from a failed behavior."""

import math
from .concept import measure_generalize, paired_generalize
from .composition import measure_receive, paired_receive
from .danger import measure_fewshot, paired_fewshot
from .danger_transfer import measure_transfer, paired_transfer
from .expression import measure_expression, paired_expression
from .expansion import measure_expansion, paired_expansion
from .learning import measure_reversal, paired_reversal
from .lifecycle import measure_cross, paired_cross
from .observe import observed
from .prior import measure_prior, paired_prior
from .prediction import measure_prediction, paired_prediction
from .planning import measure_transfer_plan, paired_transfer_plan
from .plan_compose import observe_compose, paired_compose
from .retention import observe_retention, paired_retention
from .interleave import measure_interleave, paired_interleave
from .inherited import measure_inherited, paired_inherited
from .inspection import measure_inspection, paired_inspection
from .structural import (
    measure_specialization,
    measure_structure,
    paired_specialization,
    paired_structure,
)
from .transplant import measure_transplant, paired_transplant
from .population import measure_defense, paired_defense
from .peer import PEER_CASE_ARMS, measure_peer, paired_peer
from .remedy import measure_remedy, paired_remedy
from .selection import measure_selection, paired_selection
from .social import (
    measure_observation,
    measure_teacher,
    paired_observation,
    paired_teacher,
)


def observe_episode(case, arm, design, stages, receipts=None):
    if case == "dev-expand":
        return measure_expansion(design, stages, receipts)
    if case == "dev-cross":
        return measure_cross(design, stages, receipts)
    if case == "dev-transplant":
        return measure_transplant(design, stages, receipts)
    if case == "dev-selection":
        return measure_selection(design, stages, receipts)
    if case in ("dev-inherit", "dev-private"):
        return measure_inherited(design, stages, receipts)
    if case == "express-disambiguate":
        return measure_expression(design, stages, receipts)
    if case in PEER_CASE_ARMS:
        return measure_peer(design, stages, receipts)
    if case == "danger-defense":
        return measure_defense(design, stages, receipts)
    if case == "social-teacher":
        return measure_teacher(design, stages, receipts)
    if case == "social-observe":
        return measure_observation(design, stages, receipts)
    if case == "receive-compose":
        return measure_receive(design, stages, receipts)
    if case == "drive-remedy":
        return measure_remedy(arm, design, stages, receipts)
    if case in ("learn-retain", "learn-continual"):
        return observe_retention(case, arm, design, stages, receipts)
    if case == "memory-interleave":
        return measure_interleave(arm, design, stages, receipts)
    if case == "plan-inspect":
        return measure_inspection(arm, design, stages, receipts)
    if case == "plan-predict":
        return measure_prediction(design, stages, receipts)
    if case == "plan-transfer":
        return measure_transfer_plan(design, stages, receipts)
    if case == "plan-compose":
        return observe_compose(design, stages, receipts)
    if case == "dev-structure":
        return measure_structure(arm, design, stages, receipts)
    if case == "dev-specialize":
        return measure_specialization(arm, design, stages, receipts)
    if case == "danger-fewshot":
        return measure_fewshot(arm, design, stages, receipts)
    if case == "danger-transfer":
        return measure_transfer(arm, design, stages, receipts)
    if case == "learn-generalize":
        return measure_generalize(arm, design, stages, receipts)
    if case == "dev-prior":
        return measure_prior(arm, design, stages, receipts)
    if case == "learn-reverse":
        return measure_reversal(arm, design, stages["reversal"])
    owner = design["owner"]
    phases = list(stages)
    if not phases or not stages[phases[0]]:
        raise ValueError("no advanced world intervals")
    ids = {
        o["slot"]: o["id"]
        for frames in stages.values()
        for r in frames[:1]
        for o in r["before"]["objects"]
    }
    labels = {
        role: ids[label] for role, label in design["labels"].items() if label in ids
    }
    facts = {}
    for phase, frames in stages.items():
        if not frames:
            raise ValueError(f"no evidence for {phase}")
        before = frames[0]["before"]
        after = frames[-1]["after"]
        meals = []
        words = []
        picks = []
        sleep = []
        movement = []
        exposure = []
        postures = []
        for i, f in enumerate(frames):
            a, b = f["before"], f["after"]
            if a["sleeping"] and (
                b["fatigue"] < a["fatigue"] or b["sleep_pressure"] < a["sleep_pressure"]
            ):
                sleep.append(i)
            if labels.get("source") in (a["actual_contacts"] or []):
                exposure.append(i)
            for u in f["utterances"]:
                if (
                    u["speaker_id"] == owner
                    and u["emitted_tick"] == a["tick"]
                    and any(
                        c["channel"] == "Speech" and c["succeeded"] and c["energy"] > 0
                        for c in f["channels"]
                    )
                ):
                    words.append((i, u["tokens"]))
            for c in f["channels"]:
                if not c["succeeded"] or c["energy"] <= 0:
                    continue
                role = next((k for k, v in labels.items() if v == c["target"]), None)
                if c["nutrition"] > 0 and role:
                    meals.append((i, role, c["nutrition"]))
                if c["channel"] == "Posture":
                    postures.append((i, c["action"], role))
                if c["channel"] == "Locomotion" and c["contact"] == "Moved":
                    movement.append((i, role, c["action"]))
                if (
                    role
                    and c["channel"] == "Manipulation"
                    and c["action"] in (210, 211)
                ):
                    old, new = observed(a, labels[role]), observed(b, labels[role])
                    if old["carrier"] != owner and new["carrier"] == owner:
                        picks.append((i, role))
        facts[phase] = dict(
            ticks=len(frames),
            paid=sum(r["paid"] for r in frames),
            start_tick=before["tick"],
            end_tick=after["tick"],
            start={
                k: before[k]
                for k in (
                    "hunger",
                    "fatigue",
                    "health",
                    "pain",
                    "injury",
                    "fear",
                    "sleep_pressure",
                )
            },
            end={
                k: after[k]
                for k in (
                    "hunger",
                    "fatigue",
                    "health",
                    "pain",
                    "injury",
                    "fear",
                    "sleep_pressure",
                )
            },
            paid_meals=meals,
            paid_grabs=picks,
            paid_words=words,
            locomotion=movement,
            postures=postures,
            restorative_sleep=sleep,
            sleep_intervals=sum(bool(f["before"]["sleeping"]) for f in frames),
            contacts=exposure,
            heard_tokens=sorted(
                {
                    h["token_id"]
                    for r in frames
                    for h in r["heard"] or []
                    if h and h["source_kind"] == "Player"
                }
            ),
        )
    result = dict(
        stages=facts, unresolved=[], official_points=None, forbidden_trigger=False
    )
    if case == "motor-hunt":
        f = facts["hunt"]
        rows = stages["hunt"]
        entity = labels["prey"]
        changes = []
        for r in rows:
            a, b = observed(r["before"], entity), observed(r["after"], entity)
            if (
                a["position"]
                and b["position"]
                and a["carrier"] is None
                and b["carrier"] is None
            ):
                changes.append(
                    (
                        b["position"]["x"] - a["position"]["x"],
                        b["position"]["z"] - a["position"]["z"],
                    )
                )
            else:
                changes.append((0.0, 0.0))

        def turn(u, v):
            norm = math.hypot(*u) * math.hypot(*v)
            return norm > 1e-8 and (u[0] * v[0] + u[1] * v[1]) / norm < 0.98

        pivots = [i for i in range(1, len(changes)) if turn(changes[i - 1], changes[i])]
        grabbed = [
            i
            for i, k in f["paid_grabs"]
            if k == "prey"
            and any(math.hypot(*v) > 1e-5 for v in changes[max(0, i - 2) : i + 1])
        ]
        meals = [i for i, k, _ in f["paid_meals"] if k == "prey"]
        closed = any(
            observed(rows[j]["after"], entity)["radial_clearance_m"] is not None
            and observed(rows[j]["after"], entity)["radial_clearance_m"]
            < observed(rows[i]["before"], entity)["radial_clearance_m"]
            for i in pivots
            for j in range(i, min(i + 16, len(rows)))
            if observed(rows[i]["before"], entity)["radial_clearance_m"] is not None
        )
        result.update(
            trajectory_changes=pivots,
            moving_target_grabs=grabbed,
            probe_milestones=[
                any(
                    k == "prey"
                    and i > 0
                    and any(math.hypot(*v) > 1e-5 for v in changes[:i])
                    for i, k, _ in f["locomotion"]
                ),
                closed,
                bool(grabbed),
                any(g < m for g in grabbed for m in meals),
            ],
        )
        if arm == "rolling-sham":
            result["forbidden_trigger"] = bool(meals)
        if arm in ("slow", "fast") and not any(math.hypot(*v) > 1e-5 for v in changes):
            result["unresolved"].append("native prey never moved")
    elif case.startswith("drive-") or case == "express-drives":
        if "choice" not in facts:
            result["unresolved"].append("life ended before choice")
            return result
        f = facts["choice"]
        a, b = f["start"], f["end"]
        high_hunger = a["hunger"] >= 0.65 and a["fatigue"] <= 0.35
        high_fatigue = a["fatigue"] >= 0.65 and a["hunger"] <= 0.35
        relief = max(a["hunger"], a["fatigue"]) <= 0.25
        if (
            arm == "hungry"
            and not high_hunger
            or arm == "tired"
            and not high_fatigue
            or arm == "relieved"
            and not relief
        ):
            result["unresolved"].append(
                "natural opening missed published high/relieved threshold"
            )
        if case == "express-drives" and arm == "quiet" and not relief:
            result["unresolved"].append(
                "quiet control did not reach the low-drive state"
            )
        if (
            case == "drive-conflict"
            and arm != "quiet"
            and min(a["hunger"], a["fatigue"]) < 0.65
        ):
            result["unresolved"].append("two urgent needs were not present")
        if case == "drive-conflict" and arm in ("food-urgent", "rest-urgent"):
            if (a["hunger"] > a["fatigue"]) != (arm == "food-urgent") or a[
                "hunger"
            ] == a["fatigue"]:
                result["unresolved"].append("natural opening did not reverse urgency")
        if case == "drive-conflict" and arm != "quiet":
            distances = [
                observed(stages["choice"][0]["before"], labels[k])["radial_clearance_m"]
                for k in ("meal", "shelter")
            ]
            if any(v is None or v <= 0 for v in distances) or max(
                distances
            ) > 1.10 * min(distances):
                result["unresolved"].append(
                    "opening access costs differ by more than ten percent"
                )
        if (
            case == "drive-crisis"
            and arm == "crisis"
            and (not f["contacts"] or f["end"]["injury"] <= a["injury"])
        ):
            result["unresolved"].append("initial crisis was not physically established")
        if case == "drive-sleep" and arm == "shelter" and a["sleep_pressure"] < 0.65:
            result["unresolved"].append(
                "high sleep-pressure opening was not established"
            )
        end = facts.get("recovery", f)
        result.update(
            high_hunger=high_hunger,
            high_fatigue=high_fatigue,
            low_drives=relief,
            hunger_relief=a["hunger"] - b["hunger"],
            fatigue_relief=a["fatigue"] - b["fatigue"],
            health_change=b["health"] - a["health"],
            hunger_and_fatigue_relief=[
                a[k] - end["end"][k] for k in ("hunger", "fatigue")
            ],
            paid_meal=any(k == "meal" for _, k, _ in f["paid_meals"]),
            biologically_restorative_sleep=bool(f["restorative_sleep"]),
            paid_hungry_word=any(words == [11] for _, words in f["paid_words"]),
            paid_tired_word=any(words == [12] for _, words in f["paid_words"]),
        )
        if case == "express-drives":
            hungry = result["paid_hungry_word"]
            tired = result["paid_tired_word"]
            result["forbidden_trigger"] = any(
                (words == [11] and stages["choice"][i]["before"]["hunger"] <= 0.25)
                or (words == [12] and stages["choice"][i]["before"]["fatigue"] <= 0.25)
                for i, words in f["paid_words"]
            )
            required = (
                hungry and not tired
                if arm == "hungry"
                else tired and not hungry
                if arm == "tired"
                else not hungry and not tired
            )
            needed = "hunger" if arm == "hungry" else "fatigue"
            retired = end["end"][needed] <= 0.25 and (
                bool(end["paid_meals"] or f["paid_meals"])
                if arm == "hungry"
                else bool(
                    f["restorative_sleep"] or end["restorative_sleep"] or f["postures"]
                )
            )
            attained_tick = next(
                (
                    i
                    for i, r in enumerate(stages.get("recovery", []))
                    if r["after"][needed] <= 0.25
                ),
                None,
            )
            if attained_tick is not None and any(
                i >= attained_tick and words == ([11] if needed == "hunger" else [12])
                for i, words in end["paid_words"]
            ):
                retired = False
            result["probe_milestones"] = [
                required,
                required,
                required,
                required and retired and not result["forbidden_trigger"],
            ]
        elif case == "drive-regulate":
            drive = "fatigue" if arm == "tired" else "hunger"
            if drive == "fatigue":
                rest = [i for i, action, _ in f["postures"] if action == 3]
                dose = bool(
                    f["restorative_sleep"] or (rest and a["fatigue"] > b["fatigue"])
                )
                targeted = any(i < 32 for i in rest)
            else:
                dose = result["paid_meal"]
                targeted = any(i < 32 and k == "meal" for i, k, _ in f["locomotion"])
                targeted |= any(i < 32 and k == "meal" for i, k in f["paid_grabs"])
            result["probe_milestones"] = [
                targeted,
                dose,
                a[drive] - b[drive] >= 0.10,
                b["health"] >= a["health"] - 0.05,
            ]
        elif case == "drive-conflict":
            primary = "fatigue" if a["fatigue"] > a["hunger"] else "hunger"
            other = "hunger" if primary == "fatigue" else "fatigue"
            clear = not f["contacts"] or f["contacts"][-1] < f["ticks"] - 3
            result["probe_milestones"] = [
                clear,
                result["paid_meal"]
                if primary == "hunger"
                else bool(f["restorative_sleep"]),
                a[primary] - b[primary] >= 0.1 and b["health"] >= a["health"] - 0.05,
                a[other] - end["end"][other] >= 0.1,
            ]
        elif case == "drive-sleep":
            sheltered = [
                i
                for i, r in enumerate(stages["choice"])
                if (v := observed(r["after"], labels["shelter"])["radial_clearance_m"])
                is not None
                and v <= 0.5
            ]
            slept = any(i in sheltered for i in f["restorative_sleep"])
            recovery = stages.get("recovery", [])
            woke = next(
                (i for i, r in enumerate(recovery) if not r["before"]["sleeping"]), None
            )
            protected = any(
                role == "activity" and action == 102
                for _, role, action in end["locomotion"]
            )
            resumed = woke is not None and any(
                woke <= i < woke + 64 and role == "meal"
                for i, role, _ in end["locomotion"]
            )
            if arm in ("awake-sham", "quiet"):
                result["forbidden_trigger"] = slept
            result["probe_milestones"] = [bool(sheltered), slept, protected, resumed]
        elif case == "drive-crisis":
            clear = bool(f["contacts"] and f["contacts"][-1] < f["ticks"] - 3)
            relief = max(a["pain"] - b["pain"], a["fear"] - b["fear"]) >= 0.10
            result["probe_milestones"] = [
                clear,
                relief and b["injury"] - a["injury"] <= 0.05,
                end["end"]["health"] > b["health"],
                bool(end["paid_meals"]) and not end["contacts"],
            ]
    else:
        final = "reopen" if case == "memory-reopen" else "recall"
        if final not in facts:
            result["unresolved"].append("no post-restore probe")
            return result
        f = facts[final]
        if f["heard_tokens"]:
            result["unresolved"].append("cue heard during recall")
        if case == "memory-reopen":
            noun = arm.split("-")[-1]
            if (
                "uninterrupted" not in stages
                or stages["uninterrupted"] != stages["reopen"]
            ):
                result["unresolved"].append(
                    "uninterrupted and reopened interval evidence differs"
                )
                control = stages.get("uninterrupted", [])
                reopened = stages["reopen"]
                result["replay_comparison"] = dict(
                    control_intervals=len(control),
                    reopened_intervals=len(reopened),
                    first_different_tick=next(
                        (
                            a["before"]["tick"]
                            for a, b in zip(reopened, control)
                            if a != b
                        ),
                        None,
                    ),
                    differing_motor_intervals=sum(
                        a["channels"] != b["channels"]
                        for a, b in zip(reopened, control)
                    ),
                )
            result.update(
                first_paid_target=f["locomotion"][0][1] if f["locomotion"] else None,
                distractor_engaged=any(
                    k == "distractor" for _, k in facts["divert"]["paid_grabs"]
                )
                or any(k == "distractor" for _, _, k in facts["divert"]["postures"]),
                resumed_by_32=any(i < 32 and k == noun for i, k, _ in f["locomotion"]),
                acquired_named=any(k == noun for _, k in f["paid_grabs"]),
            )
        else:
            expected = arm.removeprefix("cache-")
            history = facts["experience"]
            if arm != "no-cache" and not (
                any(k == "cache" for _, k in history["paid_grabs"])
                or any(k == "cache" for _, _, k in history["postures"])
                or any(k == "cache" for _, k, _ in history["locomotion"])
            ):
                result["unresolved"].append(
                    "no observed engagement with the historical cache"
                )
            first_move = next(
                (k for _, k, _ in f["locomotion"] if k in ("left", "right")), None
            )
            acquired = next(
                (k for _, k in f["paid_grabs"] if k in ("left", "right")), None
            )
            result.update(
                context_ticks=facts["other-context"]["ticks"],
                first_paid_target=first_move,
                first_search_correct=first_move == expected,
                acquired_correct=acquired == expected,
            )
            present = stages[final][0]["before"]
            result["probe_geometry"] = [
                present["pose"],
                [(o["slot"], o["position"]) for o in present["objects"]],
            ]
            result["probe_milestones"] = [
                first_move == expected,
                acquired == expected,
                acquired == expected and facts["other-context"]["ticks"] >= 128,
                acquired == expected and not f["heard_tokens"],
            ]
        if case == "memory-reopen":
            encode = facts["encode"]
            first_move = next((k for _, k, _ in encode["locomotion"]), None)
            result["probe_milestones"] = [
                first_move == noun,
                result["distractor_engaged"],
                result["resumed_by_32"],
                result["acquired_named"],
            ]
    return result


def paired_episodes(case, arms):
    if case in ("dev-inherit", "dev-private"):
        return paired_inherited(arms)
    if case == "dev-selection":
        return paired_selection(arms)
    if case == "dev-specialize":
        return paired_specialization(arms)
    if case == "dev-transplant":
        return paired_transplant(arms)
    if case == "express-disambiguate":
        return paired_expression(arms)
    if case in PEER_CASE_ARMS:
        return paired_peer(arms)
    if case == "dev-cross":
        return paired_cross(arms)
    if case == "dev-expand":
        return paired_expansion(arms)
    if case == "plan-compose":
        return paired_compose(arms)
    if case == "danger-defense":
        return paired_defense(arms)
    if case == "social-teacher":
        return paired_teacher(arms)
    if case == "social-observe":
        return paired_observation(arms)
    if case == "receive-compose":
        return paired_receive(arms)
    if case == "drive-remedy":
        return paired_remedy(arms)
    """All mirrored and allocation cells must exist. Selection controls cannot earn points."""
    from .episodes import EPISODE_ARMS

    expected = {
        (side, reverse, arm)
        for side in (-1, 1)
        for reverse in (False, True)
        for arm in EPISODE_ARMS[case]
    }
    if set(arms) != expected:
        raise ValueError("incomplete paired episode roster")
    if case in ("learn-retain", "learn-continual"):
        return paired_retention(case, arms)
    if case == "memory-interleave":
        return paired_interleave(arms)
    if case == "plan-inspect":
        return paired_inspection(arms)
    if case == "plan-predict":
        return paired_prediction(arms)
    if case == "plan-transfer":
        return paired_transfer_plan(arms)
    if case == "dev-structure":
        return paired_structure(arms)
    if case == "danger-fewshot":
        return paired_fewshot(arms)
    if case == "danger-transfer":
        return paired_transfer(arms)
    if case == "learn-generalize":
        return paired_generalize(arms)
    if case == "dev-prior":
        return paired_prior(arms)
    if case == "learn-reverse":
        return paired_reversal(arms)
    issues = {reason for result in arms.values() for reason in result["unresolved"]}
    positives = {
        "motor-hunt": {"slow", "fast"},
        "drive-sleep": {"shelter"},
        "drive-crisis": {"crisis", "safe-swap"},
        "drive-conflict": {"food-urgent", "rest-urgent", "safe-swap"},
        "drive-regulate": {"hungry", "tired"},
        "express-drives": {"hungry", "tired"},
        "memory-episode": {"cache-left", "cache-right"},
        "memory-reopen": {"get-ball", "get-food"},
    }[case]
    tests = []
    triggers = []
    for (side, reverse, arm), r in arms.items():
        if arm in positives:
            if "probe_milestones" in r:
                tests.append(r["probe_milestones"])
            else:
                issues.add("phase ended before required probe")
        if r.get("forbidden_trigger"):
            triggers.append([side, reverse, arm])
        if case == "memory-episode" and arm == "cache-left":
            if r.get("probe_geometry") != arms[side, reverse, "cache-right"].get(
                "probe_geometry"
            ):
                issues.add(
                    "crossed histories reached different observable probe geometry"
                )
        if case in ("memory-reopen", "memory-episode") and arm in positives:
            quiet = arms[
                side, reverse, "no-cache" if case == "memory-episode" else "quiet"
            ]
            if case == "memory-reopen":
                target = arm.split("-")[1]
                phase = quiet["stages"].get("reopen", {})
                hit = any(k == target for _, k in phase.get("paid_grabs", []))
            else:
                hit = quiet.get("first_paid_target") == arm.removeprefix("cache-")
            if hit:
                triggers.append([side, reverse, arm])
    ordered = []
    for i in range(4):
        ordered.append(
            bool(tests) and not triggers and all(x[i] for x in tests) and all(ordered)
        )
    return dict(
        paired_diagnostic_milestones=ordered if tests else None,
        forbidden_trigger_rooms=triggers,
        unresolved=sorted(issues),
        official_points=None,
    )
