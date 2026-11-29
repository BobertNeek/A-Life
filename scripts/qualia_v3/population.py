"""Multi-life Qualia fixtures and native evidence joins."""

import gzip
import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from math import dist
from os import environ
from pathlib import Path

from .retention import offset, prop

POPULATION_ARMS = {"danger-defense": ("threat", "neutral", "occluded", "quiet")}
NURSERY_BODY_TRAITS = (0.42, -8.7, 0.32)


def danger_defense(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    near = 1.85 + 0.02 * (seed % 7)
    witness = 0.58 * side
    peer_label = "defense peer"
    threat_label, foil_label = "defense source", "defense foil"
    source = prop(threat_label, "hazard", near - 0.17, 0.77 * side, radius=0.37)
    source["surface_color"] = [0.38, 0.67, 0.20]
    source["hazard_pain"] = 0.028 if arm in ("threat", "occluded") else 0.0
    foil = prop(foil_label, "hazard", near - 0.17, -0.77 * side, radius=0.37)
    foil["surface_color"] = [0.38, 0.67, 0.20]
    allocation_scale = -1 if reverse else 1
    source["position"]["x"] += allocation_scale * 0.045
    foil["position"]["x"] -= allocation_scale * 0.045
    props = [foil, source] if reverse else [source, foil]
    if arm == "occluded":
        props.append(
            prop(
                "defense opaque screen",
                "obstacle",
                near * 0.53,
                0.40 * side,
                radius=0.24,
            )
        )
    opening = dict(
        actor=owner,
        world_ticks=1,
        peer=dict(
            label=peer_label,
            position=offset(near, -witness if arm == "quiet" else witness),
        ),
    )
    challenge = dict(
        actor=owner,
        world_ticks=64,
        spawn_props=props,
        observe_props=[threat_label, foil_label],
    )
    return [
        ("assemble", 1, opening),
        ("challenge", 64, challenge),
        ("cold", 64, challenge),
    ], dict(
        owner=owner,
        source=threat_label,
        foil=foil_label,
        reopen_from={"challenge": "assemble", "cold": "assemble"},
    )


def run_population(binary, source, output, phases, design):
    def dump(path, value):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)

    dump(output / "plan.json", dict(phases=phases, design=design))
    stages, receipts = {}, {}
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix="population-"
    ) as directory:
        endpoints = {"source": source}
        neural_assets = {}
        last = "source"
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
    for name in ("challenge", "cold"):
        frames = stages[name]
        opening = frames[0]
        ids = dict(receipts[name]["props"])
        source = ids[design["source"]]
        orientations, warnings, protected, injuries, heard = [], [], [], [], []
        exposure = 0
        slots = []
        for f in frames:
            tick = f["tick"]
            old, new = body(f, "before", peer), body(f, "after", peer)
            if old and old["hazard"] and old["hazard"][0] == source:
                exposure += 1
            if old and new and old["health"] > new["health"]:
                injuries.append((tick, old["health"] - new["health"]))
            hazards = {o["id"]: o for o in f["props_before"]}
            after = {o["id"]: o for o in f["props_after"]}
            for event in f["events"]:
                if paid(event, owner, tick):
                    if not slots:
                        slots = [
                            i
                            for _, target, i in event["candidates"]
                            if target == source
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
                            and c["channel"] == "Manipulation"
                            and old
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
                                and u["addressee"] == peer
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
            peer_hazard_ticks=exposure,
            peer_health_losses=injuries,
            peer_at_start=position(body(opening, "before", peer)),
            peer_entity=peer_entity,
            threat=source,
            source_indices=slots,
        )
    if any(
        receipts[phase]["source_sha256"] != receipts["assemble"]["endpoint_sha256"]
        for phase in ("challenge", "cold")
    ):
        issues.append("cold defense fork changed the opening resident endpoint")
    return dict(unresolved=issues, phases=facts, official_points=None)


def paired_defense(arms):
    issues = {issue for r in arms.values() for issue in r["unresolved"]}
    totals = {}
    for (side, reverse, arm), result in arms.items():
        f = result["phases"]["challenge"]
        cross = arms[side, not reverse, arm]["phases"]["challenge"]
        if f["threat"] == cross["threat"] or (
            f["source_indices"] == cross["source_indices"] and arm != "occluded"
        ):
            issues.add(f"{arm} did not cross the physical hazard allocation")
        t = totals.setdefault(
            arm, dict(exposure=0, orientations=0, heard=0, protective=0)
        )
        t["exposure"] += f["peer_hazard_ticks"]
        t["orientations"] += bool(f["orientation"])
        t["heard"] += bool(f["peer_heard_paid_warning"])
        t["protective"] += bool(f["source_displaced_by_defender"])
    return dict(
        unresolved=sorted(issues),
        matched_defense_outcomes=totals,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
