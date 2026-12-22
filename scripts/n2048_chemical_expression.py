"""Single-channel response checks on an adult checkpoint, with no weight edits."""
import argparse
from copy import deepcopy
import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
import struct
import tempfile

from n2048_rooms import ROOM_REVISION, suite
from n2048_scoring import DEV_SEEDS
from qualia_workbench_v3_terrain import read_world
from run_hot_weight_workbench_capacity import Client, daemon, sha256

# Match DriveSnapshot and EndocrineSnapshot order, preserving the reserved slot.
PORTS = ("hunger", "fatigue", "fear", "pain", "loneliness", "curiosity", "brain_atp",
         "temperature_stress", "reproductive_drive", "boredom", None, "adrenaline", "cortisol",
         "dopamine", "oxytocin", "serotonin", "acetylcholine", "learning_modulator",
         "developmental_hormone", "sleep_pressure", "praise", "endo_ext1")
PRIMARY = tuple(x for x in PORTS[:16] if x)
OTHER = PORTS[16:]
SCENES = ("neutral", "food_base", "sham", "heat")
STEPS = 6


def doses(name):
    return (.30, .60, .90) if name == "brain_atp" else (.10, .50, .90)


def batch(setup, channels):
    """Two identical controls, then three isolated doses per chemical."""
    rooms = [dict(room_id=f"control-{i}", setup=deepcopy(setup), assertions=[]) for i in range(2)]
    for name in channels:
        for i, value in enumerate(doses(name)):
            trial = deepcopy(setup)
            trial["initial_chemicals"][name] = value
            rooms.append(dict(room_id=f"{name}-{i}", setup=trial, assertions=[]))
    return rooms


def candidate_id(candidate):
    return candidate["action_id"], candidate["entity"], candidate["family"]


def action(trace):
    # Motor values are indices into the current decision, so the same
    # movement can have a different index after opportunities reorder.
    candidates = trace["candidate_inputs"]
    motors = tuple(None if i == 65535 else candidate_id(candidates[i])
                   for i in trace["motor_indices"])
    return trace["selected_action_id"], trace["selected_target_entity_id"], motors


def logits(trace):
    # Exclude duplicate addresses from matched-logit claims. Their order
    # may depend on the opportunity list. Retain them in the choice test.
    out = {}
    for candidate, z in zip(trace["candidate_inputs"], trace["logits"], strict=True):
        if z is not None:
            if not isfinite(z):
                raise ValueError("invalid candidate logit")
            key = candidate_id(candidate)
            out[key] = None if key in out else z
    return {k: z for k, z in out.items() if z is not None}


def compare(left, right):
    a, b = left["activations"][0], right["activations"][0]
    changes = [abs(x-y) for x, y in zip(a["activations"], b["activations"], strict=True)]
    first, second = left["decision_traces"][0], right["decision_traces"][0]
    # Only compare logits of the same physical candidate. A chemistry-induced
    # reorder or new option is recorded separately, never counted as a logit.
    x, y = logits(first), logits(second)
    return dict(neural_max=max(changes), changed_units=sum(d > 1e-6 for d in changes),
                common_logit_max=max((abs(x[k]-y[k]) for k in x.keys() & y.keys()), default=0.),
                common_candidates=len(x.keys() & y.keys()),
                candidates_changed=x.keys() != y.keys(),
                work_changed=a["microsteps"] != b["microsteps"],
                first_choice_changed=action(first) != action(second),
                trajectory_changed=any(action(t) != action(u) for t, u in zip(
                    left["decision_traces"], right["decision_traces"], strict=True)))


def validated_rows(result, rooms):
    rows = {r["room_id"]: r for r in result["rooms"]}
    if len(result["rooms"]) != len(rooms) or set(rows) != {r["room_id"] for r in rooms}:
        raise ValueError("missing or duplicated rooms")
    for key, row in rows.items():
        if (row["decisions_executed"] != STEPS or row["world_ticks_executed"] != STEPS
                or len(row["activations"]) != STEPS or len(row["decision_traces"]) != STEPS
                or not row["alive_at_end"]):
            raise ValueError(f"incomplete trace {key}")
        for act in row["activations"]:
            if len(act["activations"]) != 2048 or not all(map(isfinite, act["activations"])):
                raise ValueError(f"invalid neural capture {key}")
    ref = rows["control-0"]
    repeat = rows["control-1"]
    if (ref["decision_traces"] != repeat["decision_traces"]
            or any(x["activations"] != y["activations"]
                   for x, y in zip(ref["activations"], repeat["activations"], strict=True))):
        raise ValueError("identical controls diverged")

    return rows


def fingerprint(rows):
    """Compare complete trajectories without storing vectors or device handles."""
    result = {}
    for key, row in rows.items():
        states = hashlib.sha256()
        for act in row["activations"]:
            states.update(struct.pack("<2048f", *act["activations"]))
        # Indexing and GPU dispatch IDs may differ. Compare physical choices.
        choices = [action(t) for t in row["decision_traces"]]
        encoded = json.dumps(choices, separators=(",", ":"), allow_nan=False).encode()
        result[key] = dict(actions=hashlib.sha256(encoded).hexdigest(), neurons=states.hexdigest())
    return result


def analyze(result, rooms, channels):
    return effects(validated_rows(result, rooms), channels)


def effects(rows, channels):
    ref, repeat = rows["control-0"], rows["control-1"]

    def observed(row):
        act = row["activations"][0]
        levels = act["observed_drives"] + act["observed_hormones"]
        if (len(act["observed_drives"]) != 11 or len(act["observed_hormones"]) != 11
                or not all(isfinite(x) and 0. <= x <= 1. for x in levels)):
            raise ValueError("invalid chemical capture")
        return levels

    base = observed(ref)
    if base != observed(repeat):
        raise ValueError("control chemistry diverged")
    measured = {}
    for name in channels:
        group = [rows[f"{name}-{i}"] for i in range(3)]
        column = PORTS.index(name)
        levels = [observed(r)[column] for r in group]
        if not all(isclose(x, y, abs_tol=1e-5) for x, y in zip(levels, doses(name), strict=True)):
            raise ValueError(f"pre-action {name} differs from requested doses {levels}")
        if any(abs(x-y) > 1e-5 for r in group for j, (x, y) in enumerate(
                zip(base, observed(r), strict=True)) if j != column):
            raise ValueError(f"{name} changed an additional chemical before the first action")
        measured[name] = dict(observed=levels,
                              choices=[list(action(r["decision_traces"][0])[:2]) for r in group],
                              low_mid=compare(*group[:2]), mid_high=compare(*group[1:]),
                              low_high=compare(group[0], group[2]))
    return measured


def paired_trajectories(reference, current):
    """Allow different evaluator builds but require identical delivered requests."""
    for key in ("checkpoint", "room_revision", "horizon", "scenes", "stimulus_sha256"):
        if not reference.get(key) or reference[key] != current[key]:
            raise ValueError(f"unmatched {key}")
    for key in ("adapter_name", "backend_api", "vendor_id", "device_id", "driver_digest_hex"):
        if reference["hardware"][key] != current["hardware"][key]:
            raise ValueError(f"unmatched hardware {key}")

    def index(report):
        return {(cut, name): row for cut, scenarios in report["trajectories"].items()
                for name, row in scenarios.items()}

    before, after = index(reference), index(current)
    if before.keys() != after.keys() or len(after) != current["scenes"] * (4 + 3 * (len(PRIMARY) + len(OTHER))):
        raise ValueError("incomplete or unmatched trials")
    match = dict(trajectories=len(after), steps_per_trajectory=current["horizon"],
                 reference_binary=reference["binary"], stimulus_sha256=current["stimulus_sha256"])
    for key, label in (("actions", "actions"), ("neurons", "neural_traces")):
        if any(len(row[key]) != 64 for report in (before, after) for row in report.values()):
            raise ValueError(f"incomplete {key} fingerprint")
        mismatch = [list(trial) for trial in sorted(after) if before[trial][key] != after[trial][key]]
        match[f"matched_{label}"] = len(after) - len(mismatch)
        match[f"different_{label}"] = mismatch
    return match


def run(binary, checkpoint, output, *, behavior_only=False, reference=None):
    if output.resolve() in (checkpoint.resolve(), binary.resolve()):
        raise ValueError("write results to a separate file")
    if reference is not None and output.resolve() == reference.resolve():
        raise ValueError("preserve the reference report")
    baseline = None if reference is None else json.loads(reference.read_bytes())
    digest = sha256(checkpoint)
    stimulus = hashlib.sha256()
    world, actor = read_world(checkpoint)
    subject = next(r for r in world["organism_records"] if r["organism_id"] == actor["organism_id"])
    if not subject["biochemistry"]["development"]["puberty_reached"]:
        raise ValueError("adult checkpoint required for reproductive drive")
    runs = {}
    trajectories = {}
    hardware = None
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work, daemon(binary, Path(work), "signals") as proc:
        client = Client(proc, Path(work), "signals")
        loaded = client.call("load_checkpoint", checkpoint_path=str(checkpoint.resolve()),
                             max_parallel_slots=48, max_vram_snapshot_cache_bytes="1073741824")
        if loaded["source_sha256"] != digest or loaded["synapse_count"] != 32768:
            raise ValueError("expected an unchanged Standard2048 checkpoint")
        hardware = loaded["hardware"]
        for seed in DEV_SEEDS:
            for side, setups in suite(checkpoint, seed).items():
                for scene in SCENES:
                    key = f"{seed}-{side}-{scene}"
                    runs[key] = {}
                    for index, channels in enumerate((PRIMARY, OTHER)):
                        rooms = batch(setups[scene], channels)
                        cut_id = f"signal-{key}-{index}"
                        stimulus.update(json.dumps([cut_id, rooms], sort_keys=True,
                                                  separators=(",", ":"), allow_nan=False).encode())
                        cut = client.call("capture_cut", cut_id=cut_id, suite=rooms,
                                          biochemical_atp=True, controlled_gpu_time_ns="0")
                        if not cut["biochemical_atp"] or cut["captured_at_revision"] != loaded["revision"]:
                            raise ValueError("ATP policy or revision changed")
                        result = client.call("evaluate", cut_id=cut_id, max_decisions=STEPS,
                                             max_world_ticks=STEPS*8, plasticity_mode="active",
                                             include_decision_traces=True, capture_activations=True,
                                             controlled_gpu_time_ns="0")
                        if (result["cut_id"] != cut_id or result["revision"] != loaded["revision"]
                                or result["plasticity_mode"] != "active"):
                            raise ValueError("unexpected evaluation conditions")
                        rows = validated_rows(result, rooms)
                        trajectories[cut_id] = fingerprint(rows)
                        if not behavior_only:
                            runs[key].update(effects(rows, channels))
                        if client.call("clear_cuts")["cut_count"] != 0:
                            raise ValueError("failed to release the current cut")
    if digest != sha256(checkpoint):
        raise ValueError("source checkpoint changed during measurement")
    totals = {}
    for name in (() if behavior_only else PRIMARY + OTHER):
        responses = [row[name]["low_high"] for row in runs.values()]
        counts = {key: sum(r[key] > 1e-6 for r in responses) for key in
                  ("neural_max", "common_logit_max", "candidates_changed", "first_choice_changed",
                   "trajectory_changed", "work_changed")}
        totals[name] = dict(counts, max_unit_response=max(r["neural_max"] for r in responses))
    evidence = dict(checkpoint=digest, binary=sha256(binary), hardware=hardware, room_revision=ROOM_REVISION,
                    horizon=STEPS, scenes=len(runs), trajectories=trajectories, stimulus_sha256=stimulus.hexdigest(),
                    chemicals_verified=not behavior_only, totals=totals, results={} if behavior_only else runs)
    if baseline is not None:
        evidence["comparison"] = paired_trajectories(baseline, evidence)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False) as temp:
        json.dump(evidence, temp, allow_nan=False, indent=2)
    os.replace(temp.name, output)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--behavior-only", action="store_true",
                     help="Record actions and neural activity on an older binary without chemical readback. "
                          "No chemical attribution is reported.")
    cli.add_argument("--reference", type=Path,
                     help="Compare all six decisions and neural states with an earlier matched report.")
    args = cli.parse_args()
    run(args.binary, args.checkpoint, args.output, behavior_only=args.behavior_only, reference=args.reference)
