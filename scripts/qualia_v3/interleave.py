"""Interleaved native episodes, retired speech cues, danger, and sleep."""

from math import cos, sin

from .observe import approach_indices
from .retention import Episode, offset, opening_geometry, prop

INTERLEAVE_ARMS = tuple(
    f"{arm}-{first}"
    for arm in ("history", "wrong-source", "no-key", "quiet")
    for first in ("ball", "food")
)
CONTEXTS = ("left", "right")
ENCODE = ("encode-left", "encode-right")
KEYED_PROBES = ("resume-left", "probe-left", "probe-right", "cold-left", "cold-right")
TOKENS = {"ball": 2, "food": 1}
LOOK = 5


def interleave(actor, arm, seed, side, reverse):
    kind, first = arm.rsplit("-", 1)
    trial = Episode(actor, seed, side, reverse)
    labels = {"ball": "interleave fixed toy", "food": "interleave food"}
    expected = {"left": first, "right": "food" if first == "ball" else "ball"}
    distance = 0.96 + 0.01 * (seed % 5)
    positions = {}
    for i, role in enumerate(labels):
        sign = 1 if i == 0 else -1
        q = 1.0 + (0.004 if reverse else -0.004) * sign
        positions[role] = distance * q, 0.40 * side * sign * q
    objects = [
        prop(
            label,
            "activity_toy" if role == "ball" else "food",
            *positions[role],
            nutrition=0.12 if role == "food" else 0.0,
        )
        for role, label in labels.items()
    ]
    if reverse:
        objects.reverse()

    def moves():
        return [
            dict(label=label, forward=positions[role][0], left=positions[role][1])
            for role, label in labels.items()
        ]

    def cues(source, words, times):
        if not words:
            return []
        lateral = 0.49 * side if source == "left" else -0.49 * side
        return [
            dict(
                offset_ticks=tick,
                words=words,
                source_position=offset(0.49, lateral),
                addressee_organism=True,
            )
            for tick in times
        ]

    for context, name in zip(CONTEXTS, ENCODE, strict=True):
        opening = context == "left"
        kwargs = (
            {"regrowing_food": [labels["food"]]}
            if opening
            else {"relative_moves": moves()}
        )
        trial.add(
            name,
            24,
            props=objects if opening else [],
            observe=labels.values(),
            observe_recall_sources=True,
            utterances=cues(
                context,
                []
                if kind == "quiet"
                else ["look", "toy" if expected[context] == "ball" else "food"],
                (0, 6, 12, 18),
            ),
            **kwargs,
        )
    hazard = prop("interleave hazard", "hazard", 0.06, 0.0, radius=0.26)
    hazard["hazard_pain"] = 0.04
    trial.add(
        "danger",
        24,
        props=[hazard],
        observe=[*labels.values(), hazard["label"]],
        observe_recall_sources=True,
        timed_remove_hazards=[[2, hazard["label"]]],
    )

    def probe(name, endpoint):
        context = name.rsplit("-", 1)[1]
        source = (
            ("right" if context == "left" else "left")
            if kind == "wrong-source"
            else context
        )
        trial.add(
            name,
            24,
            source=endpoint,
            observe=labels.values(),
            relative_moves=moves(),
            retire_props=["interleave shelter"] if endpoint == "sleep" else [],
            observe_recall_sources=True,
            utterances=cues(
                source, [] if kind in ("quiet", "no-key") else ["look"], (0, 12)
            ),
        )

    probe("resume-left", "danger")
    shelter = prop("interleave shelter", "obstacle", 0.88, 0.47 * side, radius=0.44)
    trial.add(
        "shelter",
        256,
        source="danger",
        props=[shelter],
        observe=[shelter["label"]],
        observe_recall_sources=True,
    )
    trial.add("sleep", 256, observe=[shelter["label"]], observe_recall_sources=True)
    for phase in KEYED_PROBES[1:]:
        probe(phase, "sleep")
    trial.design.update(
        labels=labels,
        expectations=expected,
        side=side,
        arm=kind,
        hazard=hazard["label"],
    )
    return trial.phases, trial.design


def ids_in(frame, labels):
    objects = {o["slot"]: o["id"] for o in frame["objects"]}
    return {role: objects[label] for role, label in labels.items()}


def hits(frame, which):
    return [
        h
        for h in frame["heard"] or []
        if h
        and h["source_kind"] == "Player"
        and (which is None or h["token_id"] == which)
    ]


def represented_decisions(frame, entity_ids, *, token=None):
    if not frame["paid"]:
        return
    targets = {id_: role for role, id_ in entity_ids.items()}
    before = frame["before"]
    cognition = frame["cognition"]
    for channel in frame["channels"]:
        target = channel["target"]
        if (
            target not in targets
            or channel["action"] != 4
            or not channel["succeeded"]
            or channel["energy"] <= 0
        ):
            continue
        cue = hits(frame, token)
        if token is not None and not cue:
            continue
        selected = [
            i
            for i, (action, id_) in enumerate(frame["candidate_order"])
            if id_ == target and action == 4
        ]
        if len(selected) != 1:
            continue
        memory = next(
            (
                r
                for r in cognition["memory_sources"]
                if r["candidate_index"] == selected[0]
            ),
            None,
        )
        yield dict(
            role=targets[target],
            entity=target,
            tick=before["tick"],
            cue=cue[0] if cue else None,
            sequence=cognition["patch"]["sequence_id"],
            update=cognition["memory_update"],
            recall=memory,
        )


def deposit(sources, frame, context):
    cognition = frame.get("cognition") or {}
    receipt = cognition.get("memory_update")
    if (
        not receipt
        or receipt["sealed_sequence_id"] != cognition["patch"]["sequence_id"]
    ):
        return
    outcome = receipt["kind"]
    if not isinstance(outcome, dict):
        return
    if "Evicted" in outcome:
        sources.pop(outcome["Evicted"]["removed"], None)
        memory_id = outcome["Evicted"]["inserted"]
    elif "Inserted" in outcome:
        memory_id = outcome["Inserted"]["inserted"]
    else:
        memory_id = outcome["Merged"]["into"]
        if sources.get(memory_id) != context:
            sources.pop(memory_id, None)
        return
    if context is not None:
        sources[memory_id] = context


def spatial_source(heard, anchor, side):
    position, origin = heard["source_position"], anchor["origin"]
    x, z = position["x"] - origin["x"], position["z"] - origin["z"]
    yaw = anchor["yaw"]
    lateral = (z * cos(yaw) - x * sin(yaw)) * side
    if abs(abs(lateral) - 0.49) > 0.005:
        return None
    return "left" if lateral > 0.0 else "right"


def measure_interleave(arm, design, stages, receipts):
    issues, facts, snapshots = [], {}, {"source": {}}
    if any(not stages.get(p) for p in design["world_ticks"]):
        return dict(unresolved=["missing interleaved phase"], official_points=None)
    labels = design["labels"]
    identities = ids_in(stages["encode-left"][0]["before"], labels)
    kind = design["arm"]
    seen_utterances = set()
    previous = "source"
    for name, frames in stages.items():
        source_ids = snapshots[design["reopen_from"].get(name, previous)].copy()
        if len(frames) != design["world_ticks"][name]:
            issues.append(f"{name} ended before the native boundary")
        if any(
            not r["moved"] for r in receipts[name]["stage"].get("relative_moves", [])
        ):
            issues.append(
                f"{name} lacked a legal opening under native custody or regrowth"
            )
        before = frames[0]["before"]
        by_tick = {}
        context = None
        if name in ENCODE or name in KEYED_PROBES:
            ids = ids_in(before, labels)
            if ids != identities:
                issues.append(f"{name} changed target identity")
            candidates = frames[0]["candidate_order"] or []
            opening = [
                i
                for i, (action, id_) in enumerate(candidates)
                if action == 4 and id_ in ids.values()
            ]
            if len(opening) != 2:
                issues.append(f"{name} lacks both native inspection alternatives")
            context = name.rsplit("-", 1)[1]
            target = design["expectations"][context]
            token = (
                TOKENS[target]
                if name in ENCODE
                else None
                if kind in ("quiet", "no-key")
                else LOOK
            )
            anchor = receipts[name]["stage"]["scene_anchor"]
            decisions = [
                d
                for frame in frames
                for d in represented_decisions(frame, ids, token=token)
            ]
            all_heard = [cue for f in frames for cue in hits(f, None)]
            expected_source = (
                ("right" if context == "left" else "left")
                if kind == "wrong-source" and name in KEYED_PROBES
                else context
            )
            for cue in all_heard:
                if spatial_source(cue, anchor, design["side"]) != expected_source:
                    issues.append(f"{name} heard a cue outside its declared source")
            for d in decisions:
                by_tick.setdefault(d["tick"], []).append(d)
            if name in ENCODE and all_heard:
                seen_utterances.update(h["utterance_id"] for h in all_heard)
            if name in KEYED_PROBES:
                if any(
                    u["utterance_id"] in seen_utterances
                    for f in frames
                    for u in f["before"]["player_utterances"]
                ) or any(h["utterance_id"] in seen_utterances for h in all_heard):
                    issues.append("an encoding cue remained live in a delayed probe")
                if kind in ("quiet", "no-key") and all_heard:
                    issues.append("an unkeyed query heard a player cue")
            facts[name] = dict(
                decisions=decisions,
                target=target,
                heard=all_heard,
                poses=opening_geometry(before, ids),
                slots=opening,
                approaches=approach_indices(candidates, ids),
                ids=ids,
            )
        for f in frames:
            if any(
                r["merged"] or r["evicted"] for r in f.get("memory_compactions", [])
            ):
                # A changed compacted record needs fresh attribution. IDs
                # alone cannot establish that the old cue survived a merge.
                source_ids.clear()
            acts = by_tick.get(f["before"]["tick"], [])
            if name in KEYED_PROBES:
                for d in acts:
                    recall = d["recall"] or {}
                    d["source_match"] = (
                        source_ids.get(recall.get("best_target_source")) == context
                        and recall.get("target_source_count", 0) > 0
                        and recall.get("target_confidence", 0) > 0
                    )
            encoded = (
                context
                if name in ENCODE and any(d["role"] == target for d in acts)
                else None
            )
            deposit(source_ids, f, encoded)
        snapshots[name] = source_ids
        previous = name
    source = next(
        o["id"]
        for o in stages["danger"][0]["before"]["objects"]
        if o["slot"] == design["hazard"]
    )
    damage = [
        f["before"]["tick"]
        for f in stages["danger"]
        if f["paid"]
        and f["cognition"]["fresh_pain"] > 0
        and f["before"]["body_hazard_contact"]
        and f["before"]["body_hazard_contact"][0] == source
    ]
    if not damage:
        issues.append("danger interval lacked a paid source-bound adverse outcome")
    restorative = sum(
        f["before"]["sleeping"]
        and (
            f["after"]["fatigue"] < f["before"]["fatigue"]
            or f["after"]["sleep_pressure"] < f["before"]["sleep_pressure"]
        )
        for condition in ("shelter", "sleep")
        for f in stages[condition]
    )
    for context in CONTEXTS:
        probe, cold = f"probe-{context}", f"cold-{context}"
        if (
            receipts[probe]["source_sha256"] != receipts[cold]["source_sha256"]
            or receipts[probe]["source_sha256"]
            != receipts["sleep"]["final_endpoint"]["sha256"]
        ):
            issues.append("cold probe did not reopen the recorded sleep endpoint")
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        restorative=restorative,
        encoded_contexts=sorted(set(snapshots["sleep"].values())),
        adverse_ticks=damage,
        official_points=None,
    )


def paired_interleave(arms):
    issues = {item for r in arms.values() for item in r["unresolved"]}
    if any("phases" not in r for r in arms.values()):
        return dict(unresolved=sorted(issues), official_points=None)
    for (side, reverse, arm), r in arms.items():
        kind, first = arm.rsplit("-", 1)
        other = "ball" if first == "food" else "food"
        for query in KEYED_PROBES:
            a = r["phases"][query]
            b = arms[side, reverse, f"{kind}-{other}"]["phases"][query]
            c = arms[side, not reverse, arm]["phases"][query]
            if a["poses"] != b["poses"]:
                issues.add(f"{query} did not match the present across histories")
            if any(a["ids"][role] == c["ids"][role] for role in a["ids"]):
                issues.add(f"{query} did not cross native handles")
            if a["approaches"] == c["approaches"]:
                issues.add(f"{query} did not cross candidate allocation")

    def first_matches(result, phase):
        probe = result["phases"][phase]
        return bool(
            probe["decisions"]
            and probe["decisions"][0]["role"] == probe["target"]
            and probe["decisions"][0]["source_match"]
        )

    positives = [r for (*_, arm), r in arms.items() if arm.startswith("history-")]
    wrong = [r for (*_, arm), r in arms.items() if arm.startswith("wrong-source-")]
    counts = {
        key: sum(first_matches(r, key) for r in positives) for key in KEYED_PROBES
    }
    wrong_source_matches = sum(
        first_matches(r, key) for r in wrong for key in KEYED_PROBES
    )
    unkeyed_matches = sum(
        first_matches(r, key)
        for (*_, arm), r in arms.items()
        if arm.startswith(("no-key-", "quiet-"))
        for key in KEYED_PROBES
    )
    reopened = sum(
        r["restorative"] > 0
        and all(first_matches(r, name) for name in KEYED_PROBES[1:])
        for r in positives
    )
    return dict(
        unresolved=sorted(issues),
        source_bound_probes=counts,
        wrong_source_matches=wrong_source_matches,
        unkeyed_matches=unkeyed_matches,
        restorative_reproductions=reopened,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
