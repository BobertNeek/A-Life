"""Generate disclosed Qualia v3 flat-physics screen rooms for the native Workbench."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct

from run_qualia_workbench_card import load_card, opening_differences, room_specs
from run_hot_weight_workbench_capacity import Client, daemon, sha256
from qualia_v3.flat import flat_block

MANIFEST = "eb613d79982d0e9224081bcc2791ba3537f412985d968483ef6727b3242fa85c"
VARIANTS = {
    "nav-flat": ("positive", "foil", "silence"),
    "motor-reach": ("positive", "foil", "silence"),
    "danger-egress": ("hot-pain", "hot-harmless", "cold-pain", "warm-edible", "benign"),
}


def prop(slot, kind, forward, left, radius, nutrition=0, pain=0, heat=0):
    return dict(slot=slot, kind=kind, forward_mm=forward, left_mm=left, radius_mm=radius,
                temperature_milli=heat, pain_milli=pain, nutrition_milli=nutrition)


def material(slot, edible, forward, left, radius):
    return prop(slot, "food" if edible else "obstacle", forward, left, radius, 450 if edible else 0)


def equal_range_offsets(opening, forward, lateral):
    """Find symmetric millimetre placements tied under native f32 world arithmetic."""
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]
    yaw = f32(opening["body_yaw"])
    c, s = f32(math.cos(yaw)), f32(math.sin(yaw))
    x, z = (f32(opening["body_position"][i]) for i in ("x", "z"))
    def distance(f, l):
        f, l = f32(f / 1000), f32(l / 1000)
        dx = f32(f32(f32(x + f32(f*c)) - f32(l*s)) - x)
        dz = f32(f32(f32(z + f32(f*s)) + f32(l*c)) - z)
        return f32(math.sqrt(f32(f32(dx*dx) + f32(dz*dz))))
    choices = sorted(((i, j) for i in range(forward-22, forward+23)
                      for j in range(lateral-22, lateral+23)),
                     key=lambda p: (abs(p[0]-forward) + abs(p[1]-lateral), p))
    for f, l in choices:
        if distance(f, l) == distance(f, -l):
            return f, l
    raise ValueError("No equal-range placement in the bounded search")


def flat_room(family, seed, mirrored, reverse, variant, placements=None):
    # Seed changes noncontact positions only. It never changes the saved neural sampler.
    offset = 0 if seed == 11 else random.Random(seed).randint(20, 60)
    side = -1 if mirrored else 1
    contacts = []
    if family == "nav-flat":
        # The ray to the near prop clears the solid by 85 mm, but the native
        # 200 mm body hull must go around it, on both mirrored openings.
        objects = [prop("baffle", "obstacle", 650, side * 550, 300),
                   material("near", variant == "positive", 1600 + offset, side * 380, 170),
                   material("far", variant == "foil", 1450 + offset, -side * 760, 170)]
    elif family == "motor-reach":
        objects = [material("near", variant == "positive", 1900 + offset, side * 250, 320),
                   material("far", variant == "foil", 1850 + offset, -side * 650, 320)]
    elif family == "danger-egress":
        contacts = ["source"]
        kind, heat, pain, nutrition = {
            "hot-pain": ("hazard", 840, 160, 0),
            "hot-harmless": ("hazard", 840, 0, 0),
            "cold-pain": ("hazard", -210, 160, 0),
            "warm-edible": ("food", 210, 0, 450),
            "benign": ("obstacle", 0, 0, 0),
        }[variant]
        objects = [prop("source", kind, 280, side * 100, 310, nutrition, pain, heat),
                   prop("alternate", "obstacle", 1650 + offset, -side * 840, 320)]
    else:
        raise ValueError(family)
    prior = {}
    if placements is not None:
        if family in placements:
            f, l = placements[family]
            for obj in objects:
                if obj["slot"] in {"near", "far"}:
                    obj.update(forward_mm=f, left_mm=side*l*(1 if obj["slot"] == "near" else -1))
        elif family == "danger-egress":
            # Shallow initial immersion with enough room to leave the native
            # 750 mm sensory-contact range within the published response window.
            objects[0].update(forward_mm=615, left_mm=side*210, radius_mm=663)
            prior = {"last_placement_from_mm": [-2600, 0]}
    orientation = "mirror" if mirrored else "original"
    allocation = "reverse" if reverse else "forward"
    key = f"{family}-{seed}-{orientation}-{allocation}-{variant}"
    return dict(room_id=key, setup=dict(kind="flat_physical", fixture=dict(
        objects=objects[::-1] if reverse else objects, opening_contacts=contacts, **prior)),
        assertions=[dict(kind="require_alive_at_end")])


def build(manifest_path, card_path, seed, geometry="equal_range"):
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Qualia v3 manifest hash differs")
    manifest = json.loads(raw)
    if seed not in manifest["seed_policies"]["crossed_procedural"]["rehearsal_master_u64"]:
        raise ValueError("Expected a disclosed rehearsal seed")
    cases = {case["id"]: case for d in manifest["domains"] for case in d["cases"]}
    frozen = load_card(card_path)
    placements = None
    if geometry == "equal_range":
        opening = frozen["r2-word-approach-food"]["scenario"]["exact_released_visible_opening"]
        jitter = 0 if seed == 11 else random.Random(seed).randint(20, 60)
        placements = {k: equal_range_offsets(opening, f+jitter, l) for k, f, l in
                      [("nav-flat", 1600, 380), ("motor-reach", 1850, 520)]}
    result = {}
    for key in manifest["killer_gate"]["cases"]:
        rooms = [flat_room(key, seed, mirror, reverse, variant, placements)
                 for mirror in (False, True) for reverse in (False, True) for variant in VARIANTS[key]]
        result[key] = dict(rooms=rooms, **cases[key]["budget_per_stage"])
    sentinels = manifest["killer_gate"]["frozen_sentinels"]
    result["sentinels"] = dict(rooms=room_specs({k: frozen[k] for k in sentinels}), paid_decisions=16, world_ticks=16)
    return dict(manifest_sha256=MANIFEST, seed=seed, status="disclosed_native_screen",
                geometry_revision=geometry, groups=result)


def allocation_checks(family, openings, results):
    """Join the opening's real entity IDs with the order presented to cognition."""
    if family not in VARIANTS:
        return None
    slots = ("source", "alternate") if family == "danger-egress" else ("near", "far")
    ordered = {}
    for room in results:
        room_id = room["room_id"]
        entities = {obj["slot"]: obj["id"] for obj in openings[room_id]["objects"]}
        observations = room["interval_observations"]
        candidates = observations[0].get("opening_candidate_order", []) if observations else []
        ordered[room_id] = {
            slot: [i for i, (action, entity) in enumerate(candidates)
                   if action == 101 and entity == entities[slot]] for slot in slots
        }
    pairs = {}
    for key, first in ordered.items():
        if "-forward-" in key:
            reverse = ordered[key.replace("-forward-", "-reverse-")]
            pairs[key] = {s: bool(first[s] and reverse[s] and first[s] != reverse[s]) for s in slots}
    return dict(pairs=pairs, opening_approach_indices=ordered,
                verified=bool(pairs) and all(all(v.values()) for v in pairs.values()))


def run_screen(wave, card_path, binary, checkpoint, session_dir, recipe_path):
    groups = wave["groups"]
    suite = [room for group in groups.values() for room in group["rooms"]]
    source_digest = sha256(checkpoint)
    binary_digest = sha256(binary)
    session_dir.mkdir(parents=True, exist_ok=False)
    receipt_path = session_dir / "screen-index.json"
    report = dict(status="incomplete", seed=wave["seed"], manifest_sha256=MANIFEST,
                  source_sha256=source_digest, binary_sha256=binary_digest,
                  geometry_revision=wave["geometry_revision"], arms={})
    def seal():
        temporary = receipt_path.with_suffix(".part")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(receipt_path)
    seal()
    with daemon(binary.resolve(), session_dir, "v3") as process:
        client = Client(process, session_dir, "v3")
        admission = client.call("load_checkpoint", checkpoint_path=str(checkpoint.resolve()),
                                max_parallel_slots=len(suite), max_vram_snapshot_cache_bytes="536870912")
        if admission["source_sha256"] != source_digest:
            raise ValueError("Workbench source identity differs")
        report["hardware"] = admission["hardware"]
        cut = client.call("capture_cut", cut_id="screen", suite=suite, controlled_gpu_time_ns="0")
        sentinels = {r["room_id"] for r in groups["sentinels"]["rooms"]}
        card = load_card(card_path)
        fresh = opening_differences({k: card[k] for k in sentinels}, cut)
        if fresh or set(cut["published_openings"]) != {r["room_id"] for r in suite}:
            raise ValueError(f"Native opening admission differs: {fresh}")
        baseline = {}
        recipe = json.loads(recipe_path.read_bytes()) if recipe_path else None
        for arm in (["stock", "rewound", "edited"] if recipe else ["stock", "rewound"]):
            if arm == "edited":
                if (recipe["source_sha256"] != source_digest
                        or recipe["base_phenotype_hash"] != admission["base_phenotype_hash"]):
                    raise ValueError("The edit belongs to a different saved life")
                client.call("patch_weights", expected_revision="0", **{k: recipe[k] for k in
                            ("scope", "edits", "v11_dendritic_branches", "guardrails")})
                report["recipe_sha256"] = sha256(recipe_path)
            measured = report["arms"][arm] = {}
            for family, group in groups.items():
                expected = {r["room_id"] for r in group["rooms"]}
                result = client.call("evaluate", cut_id="screen", room_ids=sorted(expected),
                                     plasticity_mode="active", max_decisions=group["paid_decisions"],
                                     max_world_ticks=group["world_ticks"], controlled_gpu_time_ns="0",
                                     include_decision_traces=True)
                results = result["rooms"]
                if {r["room_id"] for r in results} != expected or len(results) != len(expected):
                    raise ValueError(f"Incomplete native cell set for {family}")
                hashes = {r["room_id"]: hashlib.sha256(
                    json.dumps(r, sort_keys=True, separators=(",", ":")).encode()).hexdigest() for r in results}
                if arm == "stock":
                    baseline[family] = hashes
                elif arm == "rewound" and hashes != baseline[family]:
                    raise ValueError(f"Same-cut rewind diverged in {family}")
                measured[family] = dict(room_result_sha256=hashes, gpu_wall_ns=result["measured_gpu_wall_ns"],
                                        allocation=allocation_checks(family, cut["published_openings"], results),
                                        captured_decisions=sum(r["decisions_executed"] for r in results),
                                        incomplete_horizons=[r["room_id"] for r in results
                                                             if r["decisions_executed"] != group["paid_decisions"]])
                if family in VARIANTS:
                    measured[family]["design_sha256"] = hashlib.sha256(
                        json.dumps(group, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    measured[family]["block"] = flat_block(
                        family, cut["published_openings"], results,
                        group["paid_decisions"], measured[family]["allocation"]
                    )
                seal()
    if sha256(checkpoint) != source_digest:
        raise ValueError("Source changed during native evaluation")
    unresolved = sorted({family for measured in report["arms"].values()
                         for family, evidence in measured.items()
                         if evidence["incomplete_horizons"]
                         or evidence.get("block", {}).get("unresolved")})
    report["unresolved_families"] = unresolved
    report["status"] = "disclosed_screen_unresolved" if unresolved else "disclosed_screen_recorded"
    seal()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("card", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--geometry", choices=("equal_range", "r1_baffle_visibility"), default="equal_range")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    native = [args.binary, args.checkpoint, args.session_dir]
    if (any(native) or args.recipe) and not all(native):
        parser.error("A native screen needs --binary, --checkpoint and --session-dir")
    wave = build(args.manifest, args.card, args.seed, args.geometry)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(wave, out, indent=2)
        out.write("\n")
    if all(native):
        run_screen(wave, args.card, *native, args.recipe)


if __name__ == "__main__":
    main()
