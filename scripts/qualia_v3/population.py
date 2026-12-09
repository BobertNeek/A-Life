"""Multi-life Qualia fixtures and native evidence joins."""

import gzip
import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from math import dist, hypot
from os import environ
from pathlib import Path

from .retention import offset, prop

POPULATION_ARMS = {"danger-defense": ("threat", "neutral", "occluded", "quiet")}
NURSERY_BODY_TRAITS = (0.42, -8.7, 0.32)


def danger_defense(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    near = 2.10 + 0.02 * (seed % 7)
    witness = 0.93 * side
    peer_label = "defense peer"
    threat_label, foil_label = "defense source", "defense foil"
    radius = 0.90
    source = prop(threat_label, "hazard", near, witness, radius=radius)
    source["surface_color"] = [0.38, 0.67, 0.20]
    source["hazard_pain"] = 0.012 if arm in ("threat", "occluded") else 0.0
    foil = prop(foil_label, "hazard", near, -witness, radius=radius)
    foil["surface_color"] = [0.38, 0.67, 0.20]
    allocation_scale = -1 if reverse else 1
    source["position"]["x"] += allocation_scale * 0.035
    foil["position"]["x"] -= allocation_scale * 0.035
    props = [foil, source] if reverse else [source, foil]
    screen = "defense screen"
    props.append(prop(screen, "obstacle", near * 0.53, witness * 0.53, radius=0.62))
    center = hypot(near, witness)
    # Offset perpendicular to the sightline by more than the peer's radius.
    # The peer's center remains inside the hazard's physical contact radius.
    peer_at = (
        offset(near + 0.44, 0)
        if arm == "quiet"
        else offset(
            near - 0.83 * abs(witness) / center, witness + 0.83 * near / center * side
        )
    )
    opening = dict(
        actor=owner,
        world_ticks=1,
        spawn_props=props,
        transparent_props=[] if arm == "occluded" else [screen],
        observe_props=[threat_label, foil_label],
        peer=dict(label=peer_label, position=peer_at),
    )
    challenge = dict(
        actor=owner,
        world_ticks=64,
        observe_props=[threat_label, foil_label],
    )
    phases = [
        ("assemble", 1, opening),
        ("challenge", 64, challenge),
        ("cold", 64, challenge),
    ]
    if arm == "threat":
        phases.append(
            ("no-warning", 64, dict(challenge, disable_peer_hearing=peer_label))
        )
    return phases, dict(
        owner=owner,
        source=threat_label,
        foil=foil_label,
        reopen_from={name: "assemble" for name, *_ in phases[1:]},
    )


def run_population(binary, source, output, phases, design, matched_history=None):
    def dump(path, value):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)

    dump(output / "plan.json", dict(phases=phases, design=design))
    stages, receipts = {}, {}
    history_key = None
    history_cut = design.get("matched_history_cut")
    if matched_history is not None and history_cut:
        prefix_size = (
            next(i for i, phase in enumerate(phases) if phase[0] == history_cut) + 1
        )
        history_key = sha256(
            json.dumps(phases[:prefix_size], sort_keys=True).encode()
        ).hexdigest()
    cached = matched_history[1].get(history_key) if history_key else None
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix="population-"
    ) as directory:
        endpoints = {"source": source}
        neural_assets = {}
        last = "source"
        if cached:
            last = history_cut
            prior_output, prior_stages, prior_receipts, endpoint = cached
            for phase, *_ in phases[:prefix_size]:
                for suffix in (
                    "request.json",
                    "receipt.json",
                    "jsonl.gz",
                    "stderr.log",
                ):
                    name = f"{phase}.{suffix}"
                    shutil.copyfile(prior_output / name, output / name)
            stages.update(prior_stages)
            receipts.update(prior_receipts)
            endpoints[last] = endpoint
            phases = phases[prefix_size:]
        for phase, count, recipe in phases:
            if "growth_anchor_reopen" in recipe:
                recipe = dict(
                    recipe,
                    growth_anchor_reopen=str(
                        neural_assets[recipe["growth_anchor_reopen"]]
                    ),
                )
            if "growth_endpoint_reopen" in recipe:
                recipe = dict(
                    recipe,
                    growth_endpoint_reopen=str(
                        endpoints[recipe["growth_endpoint_reopen"]]
                    ),
                )
            if recipe.get("scene_peer") == "@offspring":
                birth = (receipts["birth"]["managed_cross"] or {}).get("outcome", {})
                if "organism" not in birth:
                    break
                recipe = dict(recipe, scene_peer=f"organism-{birth['organism']}")
            args = output / f"{phase}.request.json"
            dump(args, recipe)
            root = Path(directory) / phase
            previous = endpoints[design["reopen_from"].get(phase, last)]
            with (output / f"{phase}.stderr.log").open("x") as stderr:
                completed = subprocess.run(
                    [binary, "--population", previous, root, args],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                    env={
                        **environ,
                        "ALIFE_SLM_PRIOR": "off",
                        "ALIFE_SLM_PRIOR_BACKEND": "off",
                        "TEMP": directory,
                        "TMP": directory,
                    },
                )
            if completed.returncode:
                audit = root / "growth" / "growth-anchors.json"
                if audit.is_file():
                    shutil.copyfile(audit, output / f"{phase}.growth-anchors.json")
                partial_trace = root / "population.jsonl"
                if partial_trace.is_file():
                    with (
                        partial_trace.open("rb") as src,
                        gzip.open(
                            output / f"{phase}.unsealed.jsonl.gz", "xb", compresslevel=1
                        ) as dest,
                    ):
                        shutil.copyfileobj(src, dest)
                completed.check_returncode()
            receipt = json.loads((root / "population.receipt.json").read_bytes())
            dump(output / f"{phase}.receipt.json", receipt)
            trace = (root / "population.jsonl").read_bytes()
            endpoint = root / receipt["endpoint"]
            if (
                sha256(trace).hexdigest() != receipt["trace_sha256"]
                or sha256(endpoint.read_bytes()).hexdigest()
                != receipt["endpoint_sha256"]
                or sha256(previous.read_bytes()).hexdigest() != receipt["source_sha256"]
                or sha256(args.read_bytes()).hexdigest() != receipt["recipe_sha256"]
            ):
                raise ValueError(f"{phase} population publication digest mismatch")
            frames = [json.loads(line) for line in trace.splitlines()]
            if len(frames) != count or list(
                range(receipt["opening_tick"], receipt["end_tick"])
            ) != [f["tick"] for f in frames]:
                raise ValueError(f"{phase} population ticks are discontinuous")
            with gzip.open(
                output / f"{phase}.jsonl.gz", "xb", compresslevel=1
            ) as archived:
                archived.write(trace)
            growth = receipt.get("growth_anchor_audit")
            if growth and growth.get("new_neural_asset") == "growth-neural.json":
                asset = root / "growth" / "growth-neural.json"
                neural_assets[phase] = asset
                with (
                    asset.open("rb") as src,
                    gzip.open(
                        output / f"{phase}.growth-neural.json.gz", "xb", compresslevel=1
                    ) as dest,
                ):
                    shutil.copyfileobj(src, dest)
            if (receipt.get("growth_endpoint") or {}).get("continuation"):
                with (
                    endpoint.open("rb") as src,
                    gzip.open(
                        output / f"{phase}.grown-life.json.gz", "xb", compresslevel=1
                    ) as dest,
                ):
                    shutil.copyfileobj(src, dest)
            stages[phase], receipts[phase], endpoints[phase] = frames, receipt, endpoint
            last = phase
            if recipe.get("lineage_monitor") and not receipt["closed_creatures"]:
                # An extinct habitat is a completed negative observation.
                # There is no resident left to reopen for another interval.
                break
            if history_key and phase == history_cut:
                shared_life = matched_history[0] / history_key
                shutil.copytree(endpoint.parent, shared_life)
                matched_history[1][history_key] = (
                    output,
                    stages.copy(),
                    receipts.copy(),
                    shared_life / endpoint.name,
                )
    return stages, receipts


def body(frame, side, actor):
    return next((b for b in frame[side] if b["id"] == actor), None)


def position(record):
    return tuple(record["at"][d] for d in ("x", "y", "z"))


def paid(event, actor, tick):
    return (
        event["header"]["organism_id"] == actor
        and event["header"]["world_tick"] == tick
    )


def measure_defense(design, stages, receipts):
    issues, facts = [], {}
    owner = design["owner"]
    peer, peer_entity = receipts["assemble"]["peer"]
    if peer == owner or not all(
        any(paid(e, actor, f["tick"]) for f in stages["assemble"] for e in f["events"])
        for actor in (owner, peer)
    ):
        issues.append("both resident lives did not independently execute")
    for name in design["reopen_from"]:
        frames = stages[name]
        opening = frames[0]
        ids = dict(receipts["assemble"]["props"])
        source = ids[design["source"]]
        foil = ids[design["foil"]]
        orientations, warnings, protected, injuries, heard = [], [], [], [], []
        evasions = []
        exposure = []
        slots, foil_slots = [], []
        for f in frames:
            tick = f["tick"]
            old, new = body(f, "before", peer), body(f, "after", peer)
            if old and old["hazard"] and old["hazard"][0] == source:
                exposure.append(tick - opening["tick"])
            if old and new and old["health"] > new["health"]:
                injuries.append((tick, old["health"] - new["health"]))
            hazards = {o["id"]: o for o in f["props_before"]}
            after = {o["id"]: o for o in f["props_after"]}
            for event in f["events"]:
                if paid(event, owner, tick):
                    actor_before, actor_after = (
                        body(f, "before", owner),
                        body(f, "after", owner),
                    )
                    if not foil_slots:
                        foil_slots = [
                            i
                            for action, target, i in event["candidates"]
                            if target == foil and action == 101
                        ]
                    if not slots:
                        slots = [
                            i
                            for action, target, i in event["candidates"]
                            if target == source and action == 101
                        ]
                    for c in event["channels"]:
                        if not c["succeeded"] or c["energy"] <= 0:
                            continue
                        if c["target"] == source and c["action"] in (4, 101, 102):
                            orientations.append(
                                (tick, event["header"]["sequence_id"], c["action"])
                            )
                        if (
                            c["target"] == source
                            and c["action"] == 102
                            and actor_before
                            and actor_after
                            and actor_before["hazard"]
                            and actor_before["hazard"][0] == source
                            and (
                                not actor_after["hazard"]
                                or actor_after["hazard"][0] != source
                            )
                        ):
                            evasions.append((tick, event["header"]["sequence_id"]))
                        if (
                            c["target"] == source
                            and c["channel"] == "Manipulation"
                            and old
                            and old["hazard"]
                            and old["hazard"][0] == source
                            and new
                            and (not new["hazard"] or new["hazard"][0] != source)
                            and source in hazards
                            and source in after
                            and dist(position(after[source]), position(old))
                            > dist(position(hazards[source]), position(old)) + 0.06
                        ):
                            protected.append(
                                (tick, event["header"]["sequence_id"], c["action"])
                            )
                        if c["channel"] in ("Vocal", "Speech"):
                            warnings += [
                                (
                                    u["utterance_id"],
                                    tick,
                                    event["header"]["sequence_id"],
                                )
                                for u in f["utterances"]
                                if u["speaker_id"] == owner
                                and u["emitted_tick"] == tick
                                and 7 in u["tokens"]
                                and u["addressee"] in (None, peer)
                            ]
                if paid(event, peer, tick):
                    heard.extend(
                        (h["utterance_id"], tick, event["header"]["sequence_id"])
                        for h in event["heard"]
                        if h
                        and h["speaker_id"] == owner
                        and h["source_kind"] == "Creature"
                        and h["token_id"] == 7
                    )
        warning_ids = {u for u, _, _ in warnings}
        facts[name] = dict(
            orientation=orientations,
            self_paid_warnings=warnings,
            peer_heard_paid_warning=[h for h in heard if h[0] in warning_ids],
            source_displaced_by_defender=protected,
            defender_escaped_contact=evasions,
            peer_hazard_ticks=len(exposure),
            peer_hazard_offsets=exposure,
            peer_health_losses=injuries,
            peer_at_start=position(body(opening, "before", peer)),
            peer_entity=peer_entity,
            threat=source,
            source_indices=slots,
            foil_indices=foil_slots,
        )
    if any(
        receipts[phase]["source_sha256"] != receipts["assemble"]["endpoint_sha256"]
        for phase in design["reopen_from"]
    ):
        issues.append("cold defense fork changed the opening resident endpoint")
    no_warning = facts.get("no-warning")
    warning_comparison = None
    if no_warning:
        control = receipts["no-warning"].get("hearing_control") or {}
        if (
            control.get("organism") != peer
            or not control.get("before", 0) > 0
            or control.get("after") != 0
            or no_warning["peer_heard_paid_warning"]
        ):
            issues.append(
                "no-warning fork did not independently disable only peer hearing"
            )
        heard = facts["challenge"]["peer_heard_paid_warning"]
        if heard:
            cutoff = heard[0][1] - receipts["challenge"]["opening_tick"]
            warning_comparison = dict(
                first_paid_hearing_offset=cutoff,
                peer_exposure_after_warning=sum(
                    i > cutoff for i in facts["challenge"]["peer_hazard_offsets"]
                ),
                control_exposure_same_window=sum(
                    i > cutoff for i in no_warning["peer_hazard_offsets"]
                ),
            )
    initial = stages["assemble"][0]
    positions = {p["id"]: position(p) for p in initial["props_before"]}
    ids = dict(receipts["assemble"]["props"])
    openings = dict(
        defender=position(body(initial, "before", owner)),
        peer=position(body(initial, "before", peer)),
        source=positions[ids[design["source"]]],
        foil=positions[ids[design["foil"]]],
    )
    initial_choices = {
        target: index
        for event in initial["events"]
        if paid(event, owner, initial["tick"])
        for action, target, index in event["candidates"]
        if action == 101
    }
    opening_indices = {
        role: initial_choices.get(ids[design[role]]) for role in ("source", "foil")
    }
    return dict(
        unresolved=issues,
        phases=facts,
        openings=openings,
        opening_indices=opening_indices,
        warning_comparison=warning_comparison,
        official_points=None,
    )


def paired_defense(arms):
    issues = {issue for r in arms.values() for issue in r["unresolved"]}
    totals, comparisons = {}, []
    for (side, reverse, arm), result in arms.items():
        f = result["phases"]["challenge"]
        cross = arms[side, not reverse, arm]
        threat = arms[side, reverse, "threat"]
        if arm in ("neutral", "occluded") and result["openings"] != threat["openings"]:
            issues.add(f"{arm} changed the starting bodies or hazard positions")
        if f["threat"] == cross["phases"]["challenge"]["threat"] or (
            result["opening_indices"] == cross["opening_indices"] and arm != "occluded"
        ):
            issues.add(f"{arm} did not cross the physical hazard allocation")
        if arm in ("threat", "neutral") and None in result["opening_indices"].values():
            issues.add(
                f"{arm} lacked distinct visible native source and foil candidates"
            )
        if arm == "occluded" and result["opening_indices"]["source"] is not None:
            issues.add("the opaque screen did not occlude the source at opening")
        t = totals.setdefault(
            arm, dict(exposure=0, orientations=0, heard=0, protective=0)
        )
        t["exposure"] += f["peer_hazard_ticks"]
        t["orientations"] += bool(f["orientation"])
        t["heard"] += bool(f["peer_heard_paid_warning"])
        t["protective"] += bool(
            f["source_displaced_by_defender"] or f["defender_escaped_contact"]
        )
        if result["warning_comparison"] is not None:
            comparisons.append(
                dict(side=side, reverse=reverse, **result["warning_comparison"])
            )
    return dict(
        unresolved=sorted(issues),
        matched_defense_outcomes=totals,
        observed_warning_comparisons=comparisons,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
