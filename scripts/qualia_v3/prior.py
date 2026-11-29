"""Paired replay with the local provider or a frozen development bank."""

from .observe import approach_indices
from .scenes import Scene, crossed_candidate_pair

PRIOR_ARMS = ("off", "on", "quiet")
PHASES = ("food", "locomotion", "semantic")


def prior_episode(actor, arm, seed, side, reverse, prior_backend="local"):
    phases, targets = [], {}
    for phase in PHASES:
        scene = Scene(actor, side, reverse)
        target = scene.prop("food", "food", 0.73, 0.37, radius=0.23, nutrition=0.38)
        scene.prop("toy", "ball", 0.73, -0.37, radius=0.23)
        distance = {"food": 0.82, "locomotion": 2.31, "semantic": 1.05}[phase]
        positions = crossed_candidate_pair(actor, distance + 0.01 * (seed % 7), reverse)
        if side < 0:
            positions.reverse()
        for obj, position in zip(scene.objects, positions):
            obj["position"] = position
        if phase == "locomotion":
            scene.prop("baffle", "obstacle", 1.22, -0.68, radius=0.30)
        if phase == "semantic" and arm != "quiet":
            # Both prior modes hear the same player utterance. The ball cannot
            # nourish. Any cue association must survive the ordinary outcome.
            scene.cue("eat ball")
        setup = scene.setup()
        recipe = {k: setup[k] for k in ("spawn_props", "observe_labels", "utterances")}
        recipe["observe_cognition"] = True
        if prior_backend == "recorded":
            recipe["recorded_semantic_prior"] = arm != "off"
        else:
            recipe["local_semantic_prior"] = arm != "off"
        if phase == "semantic" and prior_backend == "local":
            recipe["real_time_cadence"] = True
        phases.append((phase, 256, recipe))
        targets[phase] = dict(food=target, toy=scene.roles["toy"])
    return phases, dict(
        owner=actor["organism_id"],
        targets=targets,
        reopen_from={phase: "source" for phase in PHASES},
        prior_backend=prior_backend,
    )


def measure_prior(arm, design, stages, receipts):
    issues, facts = [], {}
    backend = design.get("prior_backend", "local")
    for phase in PHASES:
        frames = stages.get(phase)
        if not frames:
            issues.append(f"{phase} missing native stage")
            continue
        receipt = receipts[phase]
        metrics = receipt.get("prior_metrics") or {}
        enabled = arm != "off"
        if enabled and (
            metrics.get("backend") != backend or receipt.get("prior_mode") != backend
        ):
            issues.append(f"requested {backend} provider did not open")
        if (
            enabled
            and backend == "recorded"
            and (not metrics.get("recorded_bank_digest") or metrics.get("requests", 0))
        ):
            issues.append(
                "recorded stage lacks a validated bank or made a live request"
            )
        if not enabled and (
            not receipt["prior_remained_off"] or metrics.get("requests", 0)
        ):
            issues.append("the off arm had prior service activity")
        first = frames[0]["before"]
        opening = {o["slot"]: o for o in first["objects"]}
        ids = {
            key: opening[label]["id"] for key, label in design["targets"][phase].items()
        }
        roles = {id_: role for role, id_ in ids.items()}
        indices = approach_indices(frames[0]["candidate_order"] or [], ids)
        paid = [f for f in frames if f["paid"]]
        if phase != "semantic" and not all(indices.values()):
            issues.append(f"{phase} lacks both native opening alternatives")
        inputs = {row["sequence"]: row for row in metrics.get("decision_inputs", [])}
        heard, approaches, meals, rejected_affordances, encoded = [], [], [], [], []
        min_food_clearance = opening[design["targets"][phase]["food"]][
            "radial_clearance_m"
        ]
        for f in frames:
            after = {o["id"]: o for o in f["after"]["objects"]}
            clearance = after[ids["food"]]["radial_clearance_m"]
            if clearance is not None:
                min_food_clearance = min(min_food_clearance, clearance)
            if not f["paid"]:
                continue
            cognition = f["cognition"]
            sequence = cognition["patch"]["sequence_id"]
            tick = f["before"]["tick"]
            input_ = inputs.get(sequence)
            if input_ and input_["status"] == "delivered":
                if (
                    input_["frame_digest"] != cognition["frame_digest"]
                    or input_["tick"] != tick
                    or input_["organism"] != design["owner"]
                ):
                    issues.append(
                        "prior delivery did not match the sealed native decision"
                    )
                elif input_["nonzero_encoded_prior_lanes"] > 0:
                    encoded.append(
                        dict(
                            tick=tick,
                            sequence=sequence,
                            output=input_["output_digest"],
                            lanes=input_["nonzero_encoded_prior_lanes"],
                            gain=input_["gain"],
                        )
                    )
            if any(h and h["source_kind"] == "Player" for h in f["heard"] or []):
                heard.append(tick)
            before = {o["id"]: o for o in f["before"]["objects"]}
            for c in f["channels"]:
                role = roles.get(c["target"])
                if c["energy"] <= 0 or role is None:
                    continue
                if c["action"] == 101 and c["succeeded"] and c["contact"] == "Moved":
                    approaches.append((tick, role))
                if (
                    c["action"] == 210
                    and role == "food"
                    and c["contact"] == "Consumed"
                    and c["succeeded"]
                    and c["nutrition"] > 0
                    and not before[c["target"]]["consumed"]
                    and after[c["target"]]["consumed"]
                ):
                    meals.append(tick)
                if c["action"] == 210 and role == "toy" and not c["succeeded"]:
                    rejected_affordances.append(dict(tick=tick, sequence=sequence))
        if phase == "semantic":
            if arm == "quiet" and heard:
                issues.append("quiet semantic arm heard a player cue")
            if arm != "quiet" and not heard:
                issues.append("semantic opening lacked audible cue provenance")
            if arm == "on" and backend == "local" and not metrics.get("requests"):
                issues.append(
                    "semantic probe did not reach an eligible live service request"
                )
            if arm == "on" and backend == "recorded" and not metrics.get("cache_hits"):
                issues.append("semantic probe had no usable exact-context bank match")
        reached = min_food_clearance <= 0.60 and any(
            role == "food" for _, role in approaches
        )
        facts[phase] = dict(
            ids=ids,
            indices=indices,
            opening=first,
            input_sha256=receipt["source_sha256"],
            sampler=receipt["sampling_before"],
            hardware=receipt["hardware"],
            paid=len(paid),
            heard_ticks=heard,
            approaches=approaches,
            meals=meals,
            reached=reached,
            min_food_clearance=min_food_clearance,
            rejected_affordances=rejected_affordances,
            provider_backend=metrics.get("backend"),
            provider=metrics.get("provider_identity"),
            model=metrics.get("model"),
            model_sha256=metrics.get("model_sha256"),
            recorded_bank_digest=metrics.get("recorded_bank_digest"),
            cache_hits=metrics.get("cache_hits", 0),
            requests=metrics.get("requests", 0),
            replies=metrics.get("validated_provider_replies", 0),
            provider_failures=metrics.get("provider_failures", []),
            encoded_deliveries=encoded,
        )
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        prior_backend=backend,
        official_points=None,
    )


def paired_prior(arms):
    issues = {issue for a in arms.values() for issue in a["unresolved"]}
    backends = {a.get("prior_backend", "local") for a in arms.values()}
    if len(backends) != 1:
        issues.add("mixed live and recorded prior cells")
    if backends == {"recorded"}:
        banks = {
            trial.get("recorded_bank_digest")
            for (*_, arm), result in arms.items()
            if arm != "off"
            for trial in result["phases"].values()
        }
        if len(banks) != 1 or None in banks:
            issues.add("recorded prior cells did not share one validated bank")
    if any(set(a["phases"]) != set(PHASES) for a in arms.values()):
        return dict(unresolved=sorted(issues), official_points=None)
    modes = {arm: [] for arm in PRIOR_ARMS}
    for (side, reverse, arm), result in arms.items():
        phases = result["phases"]
        modes[arm].append(phases)
        for phase, trial in phases.items():
            flipped = arms[side, not reverse, arm]["phases"][phase]
            if any(trial["ids"][r] == flipped["ids"][r] for r in trial["ids"]):
                issues.add(f"{phase} did not exchange native handles")
            if phase != "semantic" and any(
                trial["indices"][r] == flipped["indices"][r] for r in trial["ids"]
            ):
                issues.add(f"{phase} did not exchange candidate allocation")
            if arm == "on":
                off = arms[side, reverse, "off"]["phases"][phase]
                for key in ("opening", "input_sha256", "sampler", "hardware"):
                    if trial[key] != off[key]:
                        issues.add(f"{phase} prior modes differ at opening in {key}")

    def core(group):
        return (
            sum(bool(p["food"]["meals"]) for p in group),
            sum(p["locomotion"]["reached"] for p in group),
        )

    off_food, off_motion = core(modes["off"])
    on_food, on_motion = core(modes["on"])
    delta = (off_food + off_motion - on_food - on_motion) / (2 * len(modes["off"]))
    # Keep input delivery and actual behavioral effects distinct. A failed
    # affordance followed by a meal alone cannot identify a rejected hint.
    return dict(
        unresolved=sorted(issues),
        prior_backend=next(iter(backends)) if len(backends) == 1 else None,
        off_core_food=off_food,
        off_core_locomotion=off_motion,
        on_core_food=on_food,
        on_core_locomotion=on_motion,
        off_minus_on_core_fraction=delta,
        semantic_requests=sum(p["semantic"]["requests"] for p in modes["on"]),
        semantic_cache_hits=sum(
            p["semantic"].get("cache_hits", 0) for p in modes["on"]
        ),
        semantic_encoded_deliveries=sum(
            len(p["semantic"]["encoded_deliveries"]) for p in modes["on"]
        ),
        paired_diagnostic_milestones=None,
        official_points=None,
    )
