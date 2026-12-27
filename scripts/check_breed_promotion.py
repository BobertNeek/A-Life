"""Select one sealed adult and compare the resulting breed to a fresh certified control.

Opt-in, public development measurements only. No optimization or tier admission.
"""
import argparse
import hashlib
import json
import os
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

import breed_comparison_resume as recovery
import n2048_rooms as rooms
import n2048_scoring as survival
from run_world_epoch import snapshot_run, unique_object, verify_publication

SCRIPTS = Path(__file__).resolve().parent
PARENT = "17ecdfcb365ebe75505839e132d3645245eecaf9c89ca34e731c4edc82b8c965"
FROZEN = "8544f30571929b83198c206dd6a94ac97feac7db055784647f1014fae59e3129"
DESIGNS = "9c0f3da62ce637a95e4130d7d25ef36450946c6981696fb00cbb61b2c9bf76c2"
CARD = "2852ecb5412e344dd614063535e67c6fbac4e5f68c6e389c1db25c40611b565e"
DEV = (11, 29)
ROUNDS = 3
ORDINARY_TRIGGERS = ("FatigueThreshold", "SeizureHyperactivity", "CatatoniaEnergyHypoplasia")
HOLDS = [
    "Independent blind comparison required by the locked v2 promotion policy",
    "Long Gardens requires a supported native breed stage with continuous lifetime evidence",
    "Official v3 qualification requires an independent operator and pinned activation registry",
    "N2048 private survival qualification has not run",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def same_json(left, right):
    # In particular, a numeric zero is not a JSON false.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def pin(paths):
    return {str(p): sha(p) for p in paths}


def check_pins(pins):
    require(all(sha(Path(p)) == digest for p, digest in pins.items()), "Comparison inputs changed")


def member(report, organism_id):
    rows = [r for r in report["residents"] if r["organism_id"] == organism_id]
    require(len(rows) == 1, "Missing or duplicate selected adult")
    return rows[0]


def reviewed_member(exe, snapshot, organism_id, *, recovery=False):
    snapshot = Path(snapshot)
    candidate = json.loads(subprocess.check_output([exe, "inspect-epoch", snapshot]))
    epoch = candidate["world_epoch"]
    run = snapshot_run(snapshot)
    receipt = read(snapshot / "receipt.json")
    publication = verify_publication(run, receipt, read(snapshot / "observations.json"))
    require(same_json(epoch["publication"], publication)
            and receipt["run_blake3"] == epoch["run_blake3"]
            and receipt["save_blake3"] == epoch["save_blake3"] == candidate["save_blake3"]
            and run.get("protocol", "ordinary") == epoch["run"]["declared_protocol"]
            and run["start_tick"] == epoch["run"]["start_tick"]
            and epoch["run"]["resumed"] is (run["continuation_of"] is not None),
            "World Epoch inspection differs from the supplied publication")
    require(organism_id in epoch["reviewed_ids"], "ID absent from the World Epoch shortlist")
    row = member(candidate, organism_id)
    evidence = row["learning_evidence"]
    if recovery:
        require(evidence["fast_only"] and evidence["gpu_cycles_completed"] == 0,
                "Recovery diagnosis requires fast weights and no committed GPU cycle")
    else:
        require(epoch["native_snapshot_verified"] is True,
                "Build breed_promotion with world-epoch to verify the colony publication")
        require(epoch["run"]["declared_protocol"] == "ordinary" and candidate["test_fixture"] is False,
                "Experimental snapshots are outside the ordinary protocol. Use --save for private evidence.")
        require(all(r["gpu_last_trigger"] in ORDINARY_TRIGGERS
                    or (r["gpu_last_trigger"] is None and r["gpu_cycles_completed"] == 0)
                    for r in candidate["residents"]),
                "Ambiguous or non-ordinary sleep history. Use --save for private evidence.")
        # An observed unchanged bank is evidence against selection. Missing
        # birth weights are common for hatchlings and remain unknown.
        birth, admission = evidence["birth"], evidence["admission"]
        restored = epoch["run"]["resumed"] and row["birth_tick"] <= epoch["run"]["start_tick"]
        require(birth["tick"] == row["birth_tick"] and birth["manifest"] and admission["manifest"]
                and admission["on_resume"] is restored and (restored or birth["manifest"] == admission["manifest"]),
                "Missing or inconsistent birth and admission evidence")
        observed = evidence["birth_anchor"] is not None
        require(row["eligible"] and evidence["birth_bank_observed"] is observed
                and evidence["lifetime_changed_from_birth"] is (True if observed else None),
                "The shortlisted adult lacks committed lifetime change at this tick")
    epoch["selected_evidence"] = evidence
    return candidate


def diagnose(args):
    require(args.snapshot and args.organism_id and not any(x is not None for x in (
        args.name, args.assets, args.breed, args.selection, args.verification_seed)), "Use only --snapshot and --organism-id for diagnosis")
    def check():
        return reviewed_member(args.exe, args.snapshot, args.organism_id, recovery=True)
    before = check()
    sys.path.insert(0, str(args.lab))
    import lab_gpu_access
    require(Path(lab_gpu_access.ROOT).resolve() == args.lab, "Wrong local GPU queue")
    args.output.mkdir(parents=True)
    with lab_gpu_access.lab_gpu():
        report = json.loads(subprocess.check_output([
            args.exe, "diagnose-recovery", args.snapshot / "save.json", args.snapshot / "assets", str(args.organism_id)]))
    require(report["schema"] == "qualia.breed.recovery-diagnostic.v1" and report["assisted"]
            and not report["promotable"] and not report["exported"]
            and report["organism_id"] == args.organism_id and report["source_anchor"] == before["source_anchor"]
            and check() == before, "Unexpected recovery result or changed original")
    report["world_epoch"] = before["world_epoch"]
    write(args.output / "recovery-diagnostic.json", report)
    print(json.dumps(report, indent=2))


def inspect_source(args):
    if args.snapshot:
        return reviewed_member(args.exe, args.snapshot, args.organism_id)
    return json.loads(subprocess.check_output([args.exe, "inspect", args.save, args.assets]))


def recheck_source(args, original, pins):
    check_pins(pins)
    require(same_json(original, inspect_source(args)), "Original source changed")
    check_pins(pins)


def validate_selection(receipt, source, manifest, organism_id, verification_seed):
    """Compare native export and cold admission with a separate opening of the supplied source."""
    actor = member(source, organism_id)
    expected = {
        "schema": "qualia.breed.selection.v1", "mode": "durable-learned-founder",
        "source_kind": source_kind(source), "uninterrupted_history_verified": False,
        "source_seed": source["world_seed"], "source_tick": source["tick"], "source_anchor": source["source_anchor"],
        "source_save_blake3": source["save_blake3"], "source_authority_generation": source["authority_generation"],
        "journal_blake3": source["journal_blake3"], "journal_entries_after_base": source["journal_entries_after_base"],
        "source_weight_generation": actor["active_weight_generation"], "test_fixture": source["test_fixture"],
        "discarded_nonzero_fast_weights": actor["nonzero_fast_weights"], "origin": manifest["origin"],
        **{key: actor[key] for key in ("organism_id", "genome_id", "genome_blake3", "lifetime_blake3",
                                        "fast_blake3", "nonzero_lifetime_weights", "gpu_cycles_completed",
                                        "gpu_last_trigger")},
    }
    origin = manifest["origin"]
    require(actor["eligible"] and actor["alive"] and actor["adult"] and actor["nonzero_lifetime_weights"] > 0
            and actor["gpu_last_trigger"] not in ("ForcedRequest", "RecoveryProtocol")
            and origin["source_checkpoint_blake3"] == actor["checkpoint_blake3"]
            and origin["last_consolidated_cycle_id"] == actor["last_consolidated_cycle_id"] > 0
            and origin["completed_sleep_cycles"] == actor["gpu_cycles_completed"] > 0
            and same_json({k: receipt[k] for k in expected}, expected)
            and same_json(receipt.get("world_epoch"), source.get("world_epoch")),
            "Selected breed differs from the supplied adult or publication")
    birth = receipt["verified_birth"]
    expected_birth = {
        "world_seed": verification_seed, "birth_tick": 0, "sealed_tick": 1, "cold_admission_verified": True,
        "genetic_rebuild_nonzero_lifetime": 0,
        "nonzero_lifetime_after_durable_admission": actor["nonzero_lifetime_weights"],
        "lifetime_blake3": actor["lifetime_blake3"], "genome_blake3": actor["genome_blake3"],
    }
    require(verification_seed > 0 and verification_seed != source["world_seed"]
            and type(birth["organism_id"]) is int and birth["organism_id"] > 0
            and same_json({k: birth[k] for k in expected_birth}, expected_birth), "Cold admission identity mismatch")


def source_kind(receipt):
    if receipt["test_fixture"]:
        return "test-fixture"
    if "world_epoch" not in receipt:
        return "standalone-save"
    epoch = receipt["world_epoch"]
    if epoch["run"]["resumed"]:
        return "epoch-continuation"
    if epoch["publication"]["protocol_evidence"] == "legacy-declaration":
        return "legacy-epoch"
    require(epoch["publication"]["protocol_evidence"] == "bound-segment", "Unknown epoch provenance")
    return "epoch-publication"


def source_files(args):
    require((args.snapshot is None) == (args.assets is not None), "Use --snapshot or --save with --assets")
    files = [args.exe]
    if args.snapshot:
        args.save = args.snapshot / "save.json"
        args.assets = args.snapshot / "assets"
        files.extend(args.snapshot / name for name in ("receipt.json", "candidates.json", "observations.json"))
        files.extend(p for p in (args.snapshot / "run.json", args.snapshot.parent / "run.json") if p.exists())
    files.append(args.save)
    if args.breed:
        files.extend([args.breed, args.selection])
    return files


def select(args):
    require(args.organism_id and args.verification_seed and args.verification_seed > 0,
            "Supply --organism-id and a fresh --verification-seed")
    require((args.breed and args.selection and not args.select_only and not args.name)
            or (not args.breed and not args.selection and args.name),
            "Use --name for a new export or --breed and --selection for a fresh recheck")
    pins = pin(source_files(args))
    before = inspect_source(args)
    require(before["world_seed"] != args.verification_seed, "Verification must use a different world")
    require(args.select_only or args.smoke or before["test_fixture"] is False, "Fixtures are for smoke only")
    name = read(args.breed)["name"] if args.breed else args.name
    sys.path.insert(0, str(args.lab))
    import lab_gpu_access
    require(Path(lab_gpu_access.ROOT).resolve() == args.lab, "Wrong local GPU queue")
    args.output.mkdir(parents=True)
    manifest = args.breed or args.output / "breed-selected" / "breed.json"
    selection = args.selection or args.output / "selection.json"
    with TemporaryDirectory(dir=args.output) as scratch:
        pending = Path(scratch) / "breed"
        with lab_gpu_access.lab_gpu():
            receipt = json.loads(subprocess.check_output([
                args.exe, "select", args.save, args.assets, str(args.organism_id),
                name, pending, str(args.verification_seed)]))
        if args.snapshot:
            receipt["world_epoch"] = before["world_epoch"]
            receipt["source_kind"] = source_kind(before)
        recheck_source(args, before, pins)
        fresh = pending / "breed.json"
        validate_selection(receipt, before, read(fresh), args.organism_id, args.verification_seed)
        # Derive the file list from our disposable export, never paths in the
        # supplied receipt. Check the existing catalog against it byte for byte.
        catalog = {}
        for file in pending.rglob("*"):
            if file.is_file():
                target = manifest if file == fresh else manifest.parent / file.relative_to(pending)
                require(target.resolve().is_relative_to(manifest.parent), "Asset outside the selected catalog")
                catalog[str(target)] = sha(file)
        if args.breed:
            require(sha(fresh) == pins[str(manifest)] and same_json(receipt, read(selection)),
                    "Existing breed or receipt differs from a fresh selection")
        else:
            pending.rename(manifest.parent)
            write(selection, receipt)
            pins.update(pin([selection]))
            require(same_json(read(selection), receipt), "Written receipt changed")
        check_pins(catalog)
        pins = {**catalog, **pins}
    check_pins(pins)
    return manifest, receipt, before, pins


def settings(args):
    paths = ("exe", "lab", "snapshot", "save", "assets", "breed", "selection", "output")
    return dict(paths={k: str(getattr(args, k)) if getattr(args, k) else None for k in paths},
                organism_id=args.organism_id, verification_seed=args.verification_seed, slots=args.slots,
                python=sys.version, interpreter=sys.executable)


def resume_selection(args, inputs):
    """Reopen the source, never select again or adopt a replacement receipt."""
    files = source_files(args)
    saved = inputs["continuation"]
    require(same_json(settings(args), saved["settings"]), "Comparison settings changed")
    for name in saved["catalog"]:
        relative = Path(name)
        require(not relative.anchor and ".." not in relative.parts, "Unsafe catalog path")
        asset = args.breed.parent / relative
        require(asset.resolve(strict=True) == asset, "Catalog alias changed")
        files.append(asset)
    pins = {str(path): inputs["sha256"][str(path)] for path in files}
    check_pins(pins)  # Before starting even the native read-only inspection.
    receipt = read(args.selection)
    require(same_json(receipt, inputs["selection"]), "Changed original selection")
    before = inspect_source(args)
    require(recovery.fingerprint(before) == saved["inspection_sha256"], "Original source changed")
    validate_selection(receipt, before, read(args.breed), args.organism_id, args.verification_seed)
    check_pins(pins)
    return args.breed, receipt, before, pins


def bind(subject, role, candidate_sha, selection):
    require(subject["role"] == role and subject["parent_sha256"] == PARENT,
            "Subject or control mismatch")
    if role == "parent":
        require(subject["source_sha256"] == PARENT and subject["nonzero_lifetime_weights"] == 0
                and subject["selected_adult"] is None,
                "Expected a fresh certified genetic control")
        return
    require(role == "candidate" and subject["source_sha256"] == candidate_sha != PARENT
            and subject["source_blake3"] == selection["breed_manifest_blake3"]
            and subject["selected_adult"] == {k: selection[k] for k in ("organism_id", "source_tick")}
            and subject["genome_blake3"] == selection["genome_blake3"]
            and subject["lifetime_blake3"] == selection["lifetime_blake3"]
            and subject["nonzero_lifetime_weights"] == selection["nonzero_lifetime_weights"] > 0,
            "GPU birth did not match the selected adult's genome and consolidated bank")


def order(round_index, position):
    return ("parent", "candidate") if (round_index + position) % 2 == 0 else ("candidate", "parent")


def hardware(receipt):
    name = receipt["adapter_name"].lower()
    require(receipt["vendor_id"] == 0x10DE and receipt["backend_api"].lower() == "vulkan"
            and not any(k in name for k in ("llvmpipe", "lavapipe", "swiftshader", "software", "cpu")),
            "The public lab panel requires a physical NVIDIA Vulkan adapter")
    return {k: receipt[k] for k in (
        "backend_api", "adapter_name", "vendor_id", "device_id", "driver_digest", "feature_digest",
        "limits_digest", "gpu_layout_version", "backend_version")}


def checked_rows(packet, cut, ids, horizon):
    rows = packet["rooms"]
    require(packet["cut_id"] == cut and packet["revision"] == "0" and packet["plasticity_mode"] == "active"
            and len(rows) == len(ids) == len(set(ids))
            and {r["room_id"] for r in rows} == set(ids), "Wrong cut, revision, plasticity or room coverage")
    for row in rows:
        n = row["decisions_executed"]
        require(0 < n <= horizon and n == row["world_ticks_executed"] == len(row["decision_traces"])
                and (not row["alive_at_end"] or n == horizon), "Incomplete room observation")
    return rows


def open_lab(root, expected=None):
    """Read the locked contract and verify only public files. Never enumerate held designs."""
    stage = root / "runs/stage7-scorecard-v2"
    designs = stage / "designs"
    guard = root / "runs/stage10-rl-crucible"
    card = root / "frozen-card.json"
    v2 = root / "active-scorecard-v2.json"
    manifests = designs / "manifest.json"
    parent = root / "source/R86/Current.alife-checkpoint"
    paths = [root / "working-base.json", parent, card, v2, manifests, root / "lab_gpu_access.py",
             stage / "g4_scorecard_runner.py", stage / "calibrated_judge.py",
             guard / "self_antigen_gate.py", guard / "command_rooms.py"]
    paths += [SCRIPTS / name for name in (
        "check_breed_promotion.py", "n2048_rooms.py", "n2048_scoring.py",
        "run_qualia_workbench_card.py", "qualia_v3/judge.py", "qualia_v3/observe.py",
        "qualia_workbench_v3_terrain.py", "qualia_workbench_v3_screen.py", "qualia_v3/flat.py",
        "run_hot_weight_workbench_capacity.py", "run_world_epoch.py", "breed_comparison_resume.py")]
    if expected is not None:
        check_pins({str(p): expected[str(p)] for p in paths})
    base = read(paths[0])
    require(base["name"] == "R86" and base["sha256"] == sha(parent) == PARENT
            and (root / base["checkpoint"]).resolve() == parent.resolve(), "Certified parent changed")
    require(sha(card) == FROZEN and sha(v2) == CARD and sha(manifests) == DESIGNS,
            "The locked lab contract changed. Review the new protocol before measuring.")
    rules = read(v2)
    manifest = read(manifests)
    require(tuple(rules["dev_seeds"]) == tuple(manifest["dev_seeds"]) == DEV
            and rules["designs_manifest_sha256"] == DESIGNS
            and rules["promotion_policy"]["require_frozen_core_guard"]
            and rules["promotion_policy"]["require_blind_improvement_or_parity"],
            "Locked public development split or gate changed")
    require(rooms.ROOM_REVISION == 5 and tuple(survival.DEV_SEEDS) == (21419, 53047)
            and survival.FULL_TICKS == 18000 and survival.ISLAND_REVISION == "nursery-grove-v5"
            and rooms.EAT_INTERACTION_PROTOCOL == "single_eat_acquire_first_bite_v1",
            "Review the updated survival protocol")
    os.environ.update(ALIFE_LAB_DIR=str(root), ALIFE_STAGE7_DIR=str(stage), ALIFE_DESIGNS_DIR=str(designs),
                      ALIFE_CARD_PATH=str(card), ALIFE_VNEXT_SCRIPTS=str(SCRIPTS))
    sys.path[:0] = [str(root), str(stage), str(guard), str(SCRIPTS)]
    import self_antigen_gate as antigen
    import g4_scorecard_runner as g4
    import lab_gpu_access
    require(Path(lab_gpu_access.ROOT).resolve() == root and tuple(g4.DEV_SEEDS) == DEV
            and all(seed in DEV for _, seed in antigen.RETENTION_SUITES), "Lab or retention split changed")
    expected = {case for track in rules["tracks"].values() for case in track["suites"]}
    require(set(g4.ALL_SUITES) == (expected - {"long-gardens-v2"}) | {"nav-height"},
            "Public suite contract changed")
    for case in g4.ALL_SUITES:
        for seed in DEV:
            entry = manifest["suites"][case][str(seed)]
            path = designs / case / f"{seed}.json"
            require(entry["split"] == "dev" and entry["path"] == f"{case}/{seed}.json"
                    and sha(path) == entry["sha256"], "Development design mismatch")
            doc = read(path)
            ids = {r["room_id"] for r in doc["suite"]}
            require(len(ids) == len(doc["suite"]) == entry["rooms"] and ids == set(doc["bindings"]),
                    "Incomplete development layout")
            paths.append(path)

    def fresh_gate():
        gate = antigen.SelfAntigenGate(card_path=card, designs_dir=designs)
        require(len(gate.cases) == len(gate.frozen_specs) == 29 and len(gate.retention) == 40
                and len(gate.successors) == 23 and len(gate.retention_by_id) == 63,
                "Incomplete frozen or anti-drift panel")
        return gate

    fresh_gate()
    return parent, designs, rules["frozen_core_guard_min_score"], g4, fresh_gate, lab_gpu_access, paths


def panel_slots(loaded, slots):
    require(loaded["schema"] == "qualia.breed.panel.v1" and loaded["revision"] == "0"
            and loaded["world_tick"] == loaded["subject"]["birth_tick"] == 3074
            and loaded["subject"]["organism_id"] == 3 and loaded["sampler"]["counter"] == 0,
            "Expected the fresh published receiver")
    admitted = loaded["admitted_wave_slots"]
    require(type(admitted) is int and 0 < admitted <= slots, "Invalid GPU slot admission")
    return admitted


@contextmanager
def panel(exe, parent, source, slots, g4):
    # Same request framing and chunking as the lab. The receiver is born once
    # on process start. No load_checkpoint, patch, training or export operation.
    with subprocess.Popen([exe, "panel", parent, source, str(slots)], text=True, encoding="utf-8",
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            packet = json.loads(proc.stdout.readline())
            require(packet.get("id") == "birth" and packet["ok"], "Missing native birth receipt")
            loaded = packet["result"]
            client = g4.WorkbenchClient(proc)
            client.slots = panel_slots(loaded, slots)
            yield client, loaded
            client.call("shutdown")
            require(proc.wait(timeout=120) == 0, "Native comparison failed at shutdown")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def probe(client, name, suite, horizon):
    cut = client.call("capture_cut", cut_id=name, suite=suite, biochemical_atp=True, controlled_gpu_time_ns="0")
    require(cut["biochemical_atp"] and cut["captured_at_revision"] == "0", "Wrong birth cut")
    ids = [r["room_id"] for r in suite]
    packet = client.call("evaluate", cut_id=name, room_ids=ids, max_decisions=horizon,
                         max_world_ticks=horizon * 8, plasticity_mode="active",
                         include_decision_traces=True, controlled_gpu_time_ns="0")
    return checked_rows(packet, name, ids, horizon)


def survival_rooms(client, parent, seed, smoke, expected_layout=None):
    # R86 supplies coordinates for both arms. The client already holds the
    # selected receiver, and the room generator has no access to its weights.
    layouts = rooms.suite(parent, seed)
    batches = list(rooms.batches(layouts))
    if expected_layout is not None:
        require(recovery.fingerprint(batches) == expected_layout, "Public room layouts changed")
    require(sum(len(b) for _, b in batches) == 58, "Wrong mirrored public room count")
    if smoke:
        # Actual fresh-situation behavior at the published short horizon.
        # Six observations cannot stand in for a completed public benchmark.
        horizon, first = batches[0]
        focused = [r for r in first if r["room_id"][2:] in ("food_base", "touch", "get_food")]
        require(len(focused) == 6 and horizon == 96, "Unexpected short room layouts")
        rows = {r["room_id"]: r for r in probe(client, "smoke", focused, horizon)}
        return {side: {"meal": survival.meal(rows[f"{side}-food_base"]),
                       "release_step": survival.release(rows[f"{side}-touch"]),
                       "requested_food": survival.requested(rows[f"{side}-get_food"], "meal", 1)}
                for side in ("L", "R")}
    results = {}
    for horizon, batch in batches:
        for row in probe(client, f"survival-{horizon}", batch, horizon):
            results[row["room_id"]] = row
    require(len(results) == 58, "Missing survival trials")
    return {side: survival.grade_rooms({k: results[f"{side}-{k}"] for k in items})
            for side, items in layouts.items()}


def tier_zero(client, gate, floor, smoke):
    if smoke:
        gate.capture(client)
        result = {}
        for cut, name in (("sa_frozen_r0", gate.frozen_specs[0]["room_id"]),
                          ("sa_ret_r0", gate.current_rooms[0]["scoped_id"])):
            packet = client.call("evaluate", cut_id=cut, room_ids=[name], max_decisions=1, max_world_ticks=8,
                                 plasticity_mode="active", include_decision_traces=True, controlled_gpu_time_ns="0")
            result[cut] = checked_rows(packet, cut, [name], 1)[0]["room_id"]
        result["opening_diffs"] = len(gate._frozen_odiffs)
    else:
        result = gate.evaluate(client, frozen_floor=floor)
        require(result["total_rooms"] == 92 and set(result["retention_by_room"]) == set(gate.retention_by_id),
                "Incomplete frozen and retention coverage")
    client.call("clear_cuts")
    return result


def suite_summary(designs, case, seed, block):
    ids = set(read(designs / case / f"{seed}.json")["bindings"])
    require(ids == set(block["outcomes"]) and len(ids) == block["summary"]["rooms"], "Missing capability rows")
    return block["summary"]


def capability(client, loaded, g4, designs, exe, source, seed, output, smoke, record=write):
    require(seed in DEV, "Only public capability layouts are accepted")
    if smoke:
        spec = read(designs / "danger-select" / f"{seed}.json")["suite"][0]
        return {"danger-select": probe(client, "danger-smoke", [spec], 1)[0]["room_id"]}
    result = {}
    for case in g4.ALL_SUITES:
        name, blocks, _ = g4.eval_one_suite(exe, source, case, [seed], designs, client.slots, output, SCRIPTS,
                                             shared_client=client, shared_loaded=loaded)
        require(name == case and set(blocks) == {str(seed)}, "Wrong development suite or layout")
        block = blocks[str(seed)]
        result[case] = suite_summary(designs, case, seed, block)
        record(output / f"{case}.json", block)
    return result


def room_record(sides, exact):
    record = {}
    for side, (rates, observations) in sides.items():
        record[side] = dict(rates={k: float(v) for k, v in rates.items()}, observations=observations)
        if exact:
            # The scorer aggregates fractions. A float round trip can change a grade.
            record[side]["ratios"] = {k: str(Fraction(v)) for k, v in rates.items()}
    return record


def restore_rooms(folder, designs, cases, seed, arm, first):
    if first:
        arm["tier_zero"] = read(folder / "tier-zero.json")
    arm["capability"][str(seed)] = {
        case: suite_summary(designs, case, seed, read(folder / f"{case}.json")) for case in cases}
    record = read(folder / "rooms.json")
    sides = {side: ({k: Fraction(v) for k, v in data["ratios"].items()}, data["observations"])
             for side, data in record.items()}
    require(set(sides) == {"L", "R"} and same_json(record, room_record(sides, True)),
            "Inconsistent exact room observations")
    return sides


def lost_observations(before, after):
    """Surface individual regressions even if another room made up the points."""
    require(before.keys() == after.keys(), "Unmatched capability outcomes")
    drops = {}
    for room, old in before.items():
        new = after[room]
        require(old["condition"] == new["condition"], "Unmatched capability conditions")
        if old["unresolved"] or new["unresolved"]:
            continue  # Already a public issue. An error cannot establish a behavioral loss.
        a, b = old["atoms"], new["atoms"]
        require(a is not None and b is not None and len(a) == len(b), "Unmatched judge observations")
        lost = [i for i, (was, now) in enumerate(zip(a, b), 1) if was and not now]
        forbidden = bool(new["forbidden"] and not old["forbidden"])
        if lost or forbidden:
            drops[room] = {"lost_atoms": lost, "new_forbidden_response": forbidden}
    return drops


def island(exe, parent, source, role, seed, smoke, selection, candidate_sha, adapter, capture=None):
    ticks = 2 if smoke else survival.FULL_TICKS
    command = [exe, "island", parent, source, str(seed), str(ticks)]
    if capture is None:
        data = json.loads(subprocess.check_output(command))
    else:
        # Preserve native stdout even if the entire process tree is stopped.
        with capture.open("xb") as out:
            subprocess.run(command, stdout=out, check=True)
        data = read(capture)
    return check_island(data, role, seed, smoke, selection, candidate_sha, adapter)


def check_island(data, role, seed, smoke, selection, candidate_sha, adapter):
    ticks = 2 if smoke else survival.FULL_TICKS
    require(data["schema"] == "qualia.breed.island.v1" and len(data["subjects"]) == 4
            and len({s["organism_id"] for s in data["subjects"]}) == 4, "Missing Island founders")
    for subject in data["subjects"]:
        bind(subject, role, candidate_sha, selection)
        require(subject["birth_tick"] == 0, "Non-juvenile Island start")
    report = data["report"]
    digest = PARENT if role == "parent" else candidate_sha
    require(same_json(hardware(report["hardware"]), adapter) and report["checkpoint_sha256"] == digest
            and report["seed"] == seed and report["ticks_requested"] == ticks
            and report["eat_interaction_protocol"] == rooms.EAT_INTERACTION_PROTOCOL
            and report["execution_backend"] == "gpu_authoritative"
            and report["natural_supplies"] and report["mutations_disabled"] and not report["adult_founders"]
            and report["effective_hatch_limit"] == 24 and not report["runtime_errors"]
            and report["ecology"]["initial_edible_foods"] == survival.INITIAL_EDIBLE_FOODS
            and sum(p["generation"] == 1 for p in report["individuals"].values()) == 4,
            "Invalid or mismatched Island evidence")
    if smoke:
        require(report["ticks_executed"] == 2, "Incomplete Island smoke")
        return data, None
    return data, survival.grade_island(report, digest, seed, ticks)


def compare(rounds):
    """List raw paired regressions. No cross-protocol composite or admission threshold."""
    require(len(rounds) == ROUNDS, "Missing matched rounds")
    problems = []
    pairs = {}
    regressions = []

    def record(name, parent, candidate):
        pairs.setdefault(name, []).append((parent, candidate))

    for number, arms in enumerate(rounds, 1):
        require(set(arms) == {"parent", "candidate"}, "Missing control or breed")
        before, after = arms["parent"], arms["candidate"]
        for role, arm in arms.items():
            gate = arm["tier_zero"]
            if not gate["passed"]:
                problems.append(f"Round {number} {role} failed the frozen or retention gate")
            if gate["frozen_ungraded"] or gate["frozen_opening_diffs"] or gate["retention_errors"]:
                problems.append(f"Round {number} {role} has unresolved Tier-0 evidence")
            require(set(arm["capability"]) == set(map(str, DEV)), "Missing public development layouts")
            for suites in arm["capability"].values():
                for case, result in suites.items():
                    if result["unresolved_count"] or result["forbidden_count"]:
                        problems.append(f"Round {number} {role} {case} has unresolved or forbidden outcomes")
            score = arm["survival"]
            require(score["benchmark"] == "n2048-survival-v2" and score["measured_points"] == 100
                    and not score["qualification"] and not score["deployment_ready"]
                    and set(score["skills"]) == set(survival.WEIGHTS), "Unusable public survival grade")
            if score["blockers"]:
                problems.append(f"Round {number} {role} has public survival blockers")
        for seed in map(str, DEV):
            a, b = before["capability"][seed], after["capability"][seed]
            require(a.keys() == b.keys() and len(a) == 14, "Missing matched public suites")
            for case in a:
                if not a[case]["unresolved_count"] and not b[case]["unresolved_count"]:
                    record(f"capability/{seed}/{case}", a[case]["calibrated_v2_pct"], b[case]["calibrated_v2_pct"])
        a, b = before["tier_zero"], after["tier_zero"]
        if not any(g["frozen_ungraded"] or g["frozen_opening_diffs"] for g in (a, b)):
            record("frozen", a["frozen_score"], b["frozen_score"])
            for name in sorted(set(b["frozen_imperfect_rooms"]) - set(a["frozen_imperfect_rooms"])):
                regressions.append({"round": number, "frozen": name})
        require(a["retention_by_room"].keys() == b["retention_by_room"].keys()
                and len(a["retention_by_room"]) == 63, "Missing matched retention probes")
        if not a["retention_errors"] and not b["retention_errors"]:
            for name, value in a["retention_by_room"].items():
                record(f"retention/{name}", value, b["retention_by_room"][name])
        a, b = before["survival"], after["survival"]
        record("survival/total", a["score"], b["score"])
        for skill in survival.WEIGHTS:
            record(f"survival/{skill}", a["skills"][skill]["earned"], b["skills"][skill]["earned"])
    comparisons = {}
    for name, observations in pairs.items():
        if len(observations) != ROUNDS:
            continue
        p, c = map(mean, zip(*observations))
        comparisons[name] = {"parent": p, "candidate": c, "delta": c - p}
    return {"public_issues": problems, "paired_means": comparisons, "new_frozen_misses": regressions,
            "observed_drops": sorted(k for k, v in comparisons.items() if v["delta"] < 0)}


@contextmanager
def room_pass(args, directory, replay, parent, source, g4, access):
    if replay:
        loaded = read(directory / "admission.json")
        yield None, loaded, panel_slots(loaded, args.slots)
    else:
        directory.mkdir(parents=True)
        with access.lab_gpu(), panel(args.exe, parent, source, args.slots, g4) as (client, loaded):
            yield client, loaded, client.slots


def match_panel(loaded, slots, role, candidate_sha, selection, fixed, journal):
    bind(loaded["subject"], role, candidate_sha, selection)
    if role == "candidate":
        require(loaded["topology_blake3"] == selection["topology_blake3"],
                "The evaluated GPU graph differs from the selected adult")
    current = (hardware(loaded["hardware"]), loaded["sampler"], slots)
    if fixed is None:
        if journal:
            journal.pin_panel(current)
        return current
    require(same_json(fixed, current), "Adapter, sampler or slot count changed between runs")
    return fixed


def measure(args, manifest, selection, inspected_source, original_pins, journal=None):
    check_pins(original_pins)
    expected = journal.inputs["sha256"] if journal and journal.inputs else None
    lab = open_lab(args.lab, expected) if expected else open_lab(args.lab)
    parent, designs, floor, g4, fresh_gate, access, files = lab
    if journal:
        files = [*files, Path(sys.executable)]
    pins = {**pin(files), **original_pins}
    candidate_sha = pins[str(manifest)]
    require(candidate_sha != PARENT and (args.smoke or selection["test_fixture"] is False),
            "Expected a distinct, eligible selection")
    kind = source_kind(selection)
    scope = "smoke" if args.smoke else ("reviewed-epoch" if kind == "epoch-publication" else "private")
    provenance = {"source_kind": kind, "evidence_scope": scope, "source_seed": selection["source_seed"],
                  "source_tick": selection["source_tick"], "organism_id": selection["organism_id"],
                  "source_save_blake3": selection["source_save_blake3"], "last_trigger": selection["gpu_last_trigger"],
                  "uninterrupted_history_verified": False, "world_epoch": selection.get("world_epoch")}
    inputs = args.output / "inputs.json"
    record = {"sha256": pins, "candidate_sha256": candidate_sha, "selection": selection,
              "provenance": provenance, "slots": args.slots, "smoke": args.smoke}
    pairs = list(zip(survival.DEV_SEEDS, DEV, strict=True))
    if journal:
        catalog = sorted(Path(p).relative_to(manifest.parent).as_posix() for p in original_pins
                         if Path(p).is_relative_to(manifest.parent) and Path(p) != manifest)
        layouts = {str(seed): recovery.fingerprint(list(rooms.batches(rooms.suite(parent, seed))))
                   for seed, _ in pairs}
        record["continuation"] = dict(settings=settings(args), catalog=catalog,
                                      inspection_sha256=recovery.fingerprint(inspected_source),
                                      suites=list(g4.ALL_SUITES), layouts=layouts, ticks=survival.FULL_TICKS,
                                      schedule=[[n + 1, seed, dev, role] for n in range(ROUNDS)
                                                for i, (seed, dev) in enumerate(pairs) for role in order(n, i)])
    if not journal or journal.inputs is None:
        write(inputs, record)
    if journal:
        journal.prepare(record)
    pins = {**pins, **pin([inputs])}

    def stage(kind, target):
        if journal:
            return journal.stage(kind, target, lambda: check_pins(pins))
        return nullcontext((target, False))

    def record_room(path, data):
        write(path, data)
        if journal:
            journal.observe(path)

    def publish(kind, target, value):
        with stage(kind, target) as (path, replay):
            if replay:
                require(same_json(read(path), value), "Recomputed comparison summary changed")
            else:
                write(path, value)

    results = []
    losses = []
    fixed = journal.state["panel"] if journal else None
    for index in range(1 if args.smoke else ROUNDS):
        arms = {role: {"capability": {}} for role in ("parent", "candidate")}
        trials = {role: [] for role in arms}
        for position, (seed, dev) in enumerate(pairs):
            if args.smoke and position:
                break
            opening = None
            for role in order(index, position):
                output = args.output / f"round-{index+1}" / str(seed) / role
                source = manifest if role == "candidate" else "parent"
                arm = arms[role]
                with stage("rooms", output) as (directory, replay):
                    if journal and not replay:
                        check_pins(pins)
                    with room_pass(args, directory, replay, parent, source, g4, access) as (client, loaded, slots):
                        fixed = match_panel(loaded, slots, role, candidate_sha, selection, fixed, journal)
                        if replay:
                            sides = restore_rooms(directory, designs, g4.ALL_SUITES, dev, arm, position == 0)
                        else:
                            record_room(directory / "admission.json", loaded)
                            if position == 0:
                                arm["tier_zero"] = tier_zero(client, fresh_gate(), floor, args.smoke)
                                record_room(directory / "tier-zero.json", arm["tier_zero"])
                            arm["capability"][str(dev)] = capability(client, loaded, g4, designs, args.exe, source,
                                                                     dev, directory, args.smoke, record_room)
                            sides = survival_rooms(client, parent, seed, args.smoke,
                                                   layouts[str(seed)] if journal else None)
                    if not replay:
                        write(directory / "rooms.json", sides if args.smoke else room_record(sides, bool(journal)))
                with stage("island", output / "island.json") as (path, replay):
                    if replay:
                        data, grades = check_island(read(path), role, seed, False, selection, candidate_sha, fixed[0])
                    else:
                        if journal:
                            check_pins(pins)
                        with access.lab_gpu():
                            data, grades = island(args.exe, parent, source, role, seed, args.smoke, selection,
                                                  candidate_sha, fixed[0], path if journal else None)
                        if not journal:
                            write(path, data)
                            check_pins(pins)
                    if opening is None:
                        opening = data["opening_blake3"]
                    require(isinstance(opening, str) and opening and opening == data["opening_blake3"],
                            "Unmatched Island openings")
                trials[role].append((seed, sides, grades))
            if not args.smoke:
                folder = args.output / f"round-{index+1}" / str(seed)
                for case in g4.ALL_SUITES:
                    drops = lost_observations(*(read(folder / role / f"{case}.json")["outcomes"]
                                                for role in ("parent", "candidate")))
                    if drops:
                        losses.append({"round": index+1, "development_seed": dev, "suite": case, "rooms": drops})
        if not args.smoke:
            for role, arm in arms.items():
                arm["survival"] = survival.score(trials[role], qualify=False)
        publish("summary", args.output / f"round-{index+1}" / "summary.json", arms)
        results.append(arms)
    report = {"schema": "qualia.breed.public-comparison.v1", "tier_expansion": "held", "official": False,
              "provenance": provenance,
              "candidate_sha256": candidate_sha, "parent_sha256": PARENT, "hardware": fixed[0],
              "smoke": args.smoke, "rounds": len(results), "holds": HOLDS}
    if not args.smoke:
        report.update(compare(results))
        report["capability_room_losses"] = losses
    recheck_source(args, inspected_source, pins)
    publish("report", args.output / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--lab", type=Path, default=Path(r"D:\Qualia-Local-Lab-20261128"))
    parser.add_argument("--output", type=Path, required=True, help="New directory, or the original one with --resume")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--save", type=Path, help="Standalone production save for private comparison, requires --assets")
    src.add_argument("--snapshot", type=Path, help="Reviewed World Epoch snapshot, selection requires world-epoch")
    parser.add_argument("--breed", type=Path, help="Recheck a previous breed.json against the supplied source")
    parser.add_argument("--selection", type=Path, help="The selection.json receipt for an existing breed")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--organism-id", type=int)
    parser.add_argument("--name")
    parser.add_argument("--verification-seed", type=int)
    parser.add_argument("--slots", type=int, default=32)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--select-only", action="store_true", help="Export and verify cold birth only")
    modes.add_argument("--smoke", action="store_true", help="Unscored native admission and execution checks")
    modes.add_argument("--diagnose-recovery", action="store_true", help="Assisted sleep in a disposable copy, no breed")
    modes.add_argument("--resumable", action="store_true", help="Seal each full panel and Island for guard recovery")
    modes.add_argument("--resume", type=Path, metavar="GUARD_RECEIPT",
                       help="Continue a --resumable comparison stopped by the foreground guard (exit 75)")
    args = parser.parse_args()
    if args.resumable or args.resume:
        if not (args.breed and args.selection and args.organism_id and args.verification_seed and not args.name):
            parser.error("Guard recovery requires --breed, --selection, --organism-id and --verification-seed")
        if args.resume:
            recovery.plain(args.output, True)
            recovery.plain(args.resume, False)
    args.exe = args.exe.resolve(strict=True)
    args.lab = args.lab.resolve(strict=True)
    args.output = args.output.resolve()
    for field in ("snapshot", "save", "assets", "breed", "selection"):
        path = getattr(args, field)
        if path is not None:
            setattr(args, field, path.resolve(strict=True))
    require(1 <= args.slots <= 64, "Expected 1 to 64 slots")
    require(not any(k.startswith("ALIFE_GRAPHICS_CAPTURE") for k in os.environ),
            "Remove graphics capture overrides for a matched run")
    os.environ.update(ALIFE_SLM_PRIOR="off", ALIFE_SLM_PRIOR_BACKEND="off", ALIFE_AUDIO="off",
                      ALIFE_DISABLE_AUDIO="1", PYTHONDONTWRITEBYTECODE="1")
    if not args.select_only:
        os.environ["ALIFE_GPU_BACKEND"] = "vulkan"
    if args.diagnose_recovery:
        diagnose(args)
        return
    if not args.resume:
        manifest, receipt, source, pins = select(args)
    if args.select_only:
        print(json.dumps(receipt, indent=2))
        return
    with recovery.session(args) as journal:
        if args.resume:
            manifest, receipt, source, pins = resume_selection(args, journal.inputs)
        result = measure(args, manifest, receipt, source, pins, journal)
    print(json.dumps({k: v for k, v in result.items() if k != "paired_means"}, indent=2))
    if not args.smoke:
        # A completed public measurement is still on hold. Never let a
        # caller use a successful exit as authorization to advance a tier.
        raise SystemExit(3)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
