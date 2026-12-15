#!/usr/bin/env python3
"""Offline validator and read-only inspector for A-Life N2048 recipes and checkpoints.

Usage:
  python -B inspect_recipe.py inspect <checkpoint.alife-checkpoint> [--receptors]
  python -B inspect_recipe.py validate <recipe.json> [--base <checkpoint.alife-checkpoint>] [--template]
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path
import struct
import sys

NEURON_COUNT = 2048
MAX_SYNAPSES = 32768
MAX_BRANCHES = 512
MAX_BRANCHES_PER_TARGET = 16
MAX_BRANCH_INPUTS = 32
MAX_SPARSE_EDGES = 1024
MAX_ROUTE = 65535

ALLOWED_PATCH_KEYS = {
    "expected_revision",
    "scope",
    "guardrails",
    "edits",
    "v11_dendritic_branches",
    "v11_sparse_edges",
    "vnext_config",
}
ALLOWED_SCOPES = {
    "action_candidate_only",
    "decoder_all",
    "recurrent_only",
    "recurrent_and_decoder",
}
ALLOWED_GUARDRAIL_KEYS = {
    "max_edited_synapses",
    "max_edited_fraction",
    "max_relative_l2_delta",
    "max_abs_weight",
}
ALLOWED_VNEXT_KEYS = {
    "gated_only_dendritic_atp",
    "max_ponder_microsteps",
    "ponder_conflict_margin",
    "silent_inner_speech",
    "inner_speech_gain",
    "kv_scratchpad_enabled",
    "kv_decay",
    "kv_write_gain",
    "kv_read_gain",
    "kv_write_gate_neuron",
    "kv_reset_gate_neuron",
    "consequence_rollout_enabled",
    "consequence_rollout_gain",
    "semantic_role_summary_enabled",
    "semantic_role_gain",
    "lexical_mirror_enabled",
    "lexical_mirror_gain",
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint_assets(path: Path) -> tuple[dict, dict, dict]:
    raw = path.read_bytes()
    if len(raw) <= 56:
        raise ValueError(f"{path} is too small to be a framed .alife-checkpoint")
    doc = json.loads(raw[56:])
    assets = doc["life"]["assets_base64"]

    def pick(prefix: str) -> dict:
        key = next((k for k in assets if k.startswith(f"gpu-brain/{prefix}-")), None)
        if key is None:
            raise KeyError(f"Missing gpu-brain/{prefix}-* asset in {path}")
        return json.loads(base64.b64decode(assets[key]))

    return pick("phenotype"), pick("live-structural-topology"), pick("v11-exact-cognitive")


def cmd_inspect(path: Path, show_receptors: bool) -> int:
    digest = sha256_file(path)
    pheno, topo, v11 = load_checkpoint_assets(path)
    branches = (v11.get("dendritic_branches") or {}).get("branches") or []
    v11_ckpt = topo.get("v11_checkpoint") or {}
    sparse = v11_ckpt.get("vnext_sparse_edges") or []
    vnext = v11_ckpt.get("vnext_config") or {}
    per_target = Counter(b["target"] for b in branches)
    work_units = len(branches) + sum(len(b.get("inputs") or []) for b in branches)
    occupied_1450_1600 = sorted(
        {b["target"] for b in branches if 1450 <= b["target"] < 1600}
        | {q["source"] for b in branches for q in b.get("inputs") or [] if 1450 <= q["source"] < 1600}
    )

    print(f"Checkpoint : {path}")
    print(f"SHA-256    : {digest}")
    print(
        f"Synapses   : {len(pheno.get('synapses') or [])} "
        f"(recurrent={topo.get('recurrent_synapse_count')}, decoder={topo.get('decoder_synapse_count')})"
    )
    print(
        f"Branches   : {len(branches)}/{MAX_BRANCHES} "
        f"(work_units={work_units}, max_per_target={max(per_target.values(), default=0)}/{MAX_BRANCHES_PER_TARGET})"
    )
    if per_target:
        top = ", ".join(f"n{t}:{c}" for t, c in per_target.most_common(8))
        print(f"Busiest    : {top}")
    print(f"SparseEdge : {len(sparse)}/{MAX_SPARSE_EDGES}")
    if vnext:
        active_flags = [k for k, v in sorted(vnext.items()) if v is True]
        print(
            f"vNext      : ponder={vnext.get('max_ponder_microsteps')}, "
            f"kv_decay={vnext.get('kv_decay')}, flags={active_flags}"
        )
    print(
        f"1450..1599 : {len(occupied_1450_1600)} cells referenced by branches "
        f"({150 - len(occupied_1450_1600)} branch-free)"
    )

    if show_receptors:
        enc = pheno.get("sensor_encoder") or {}
        assignments = enc.get("assignments") or []
        by_group = Counter(a.get("source_group") for a in assignments)
        print(f"Receptors  : {len(assignments)} assignments, by source_group={dict(sorted(by_group.items()))}")
    return 0


def unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def check_object(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}")


def check_list(value, path, maximum, minimum=0):
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise ValueError(f"{path} must be an array of length {minimum}..{maximum}")


def uint(value, path, maximum=0xFFFFFFFF):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"{path} must be an integer in 0..{maximum}")
    return value


def decimal_u64(value, path):
    if (not isinstance(value, str) or not 1 <= len(value) <= 20
            or not value.isascii() or not value.isdecimal()
            or (len(value) > 1 and value.startswith("0")) or int(value) >= 2**64):
        raise ValueError(f"{path} must be a canonical decimal u64 string")


def f32(value, path):
    if type(value) in (float, int):
        try:
            rounded = struct.unpack("<f", struct.pack("<f", value))[0]
            if math.isfinite(rounded):
                return rounded
        except (OverflowError, struct.error):
            pass
    raise ValueError(f"{path} must be a finite f32")


def weight(bits, path):
    value = struct.unpack("<f", struct.pack("<I", uint(bits, path)))[0]
    if not math.isfinite(value):
        raise ValueError(f"{path} encodes a non-finite weight")
    return value


def extract_patch_payload(doc: dict, template: bool = False) -> dict:
    if not isinstance(doc, dict):
        raise ValueError("recipe must be an object")
    if "patch" in doc and "recipe" in doc:
        raise ValueError("wrapper cannot contain both 'patch' and 'recipe'")
    if "patch" in doc:
        if not template:
            check_object(doc, "wrapper", {"patch"})
        doc = doc["patch"]
    elif "recipe" in doc:
        check_object(doc, "wrapper", {"recipe"}, {"written_path"})
        doc = doc["recipe"]
    if not isinstance(doc, dict):
        raise ValueError("patch or recipe must be an object")

    if "schema" in doc:
        hashes = {"source_sha256", "base_phenotype_hash", "target_phenotype_hash"}
        required = hashes | {"schema", "revision", "policy_version", "scope",
                             "guardrails", "edits", "v11_dendritic_branches"}
        check_object(doc, "HotWeightRecipeV1", required, {"v11_sparse_edges", "vnext_config"})
        if type(doc["schema"]) is not int or doc["schema"] != 1:
            raise ValueError("expected recipe schema 1")
        for key in hashes:
            if not isinstance(doc[key], str) or not re.fullmatch("[0-9a-fA-F]{64}", doc[key]):
                raise ValueError(f"{key} must contain 64 hex digits")
        for key in ("revision", "policy_version"):
            decimal_u64(doc[key], key)
        for key in ("guardrails", "v11_dendritic_branches", "v11_sparse_edges", "vnext_config"):
            if key in doc and doc[key] is None:
                raise ValueError(f"exported {key} cannot be null")
    else:
        required = {"scope", "edits"} if template else {"expected_revision", "scope", "edits"}
        check_object(doc, "patch_weights", required, ALLOWED_PATCH_KEYS)
        if "expected_revision" in doc:
            decimal_u64(doc["expected_revision"], "expected_revision")
    if not isinstance(doc["scope"], str) or doc["scope"] not in ALLOWED_SCOPES:
        raise ValueError(f"invalid scope, expected one of {sorted(ALLOWED_SCOPES)}")
    return doc


def in_scope(synapse, scope):
    kind = synapse["kind"]
    if kind == "Recurrent":
        return scope in ("recurrent_only", "recurrent_and_decoder")
    head = kind["Decoder"]["head"]
    return scope in ("decoder_all", "recurrent_and_decoder") or (
        scope == "action_candidate_only" and head == "ActionCandidate"
    )


def base_weight(synapse):
    if "genetic_weight" in synapse:
        return f32(synapse["genetic_weight"], "base genetic_weight")
    return weight(synapse["genetic_weight_bits"], "base genetic_weight_bits")


def check_base_edit(pheno, scope, index, old_bits, new):
    synapses = pheno["synapses"]
    if index >= len(synapses):
        raise ValueError(f"synapse {index} is missing from the base")
    synapse = synapses[index]
    if struct.pack("<f", base_weight(synapse)) != struct.pack("<I", old_bits):
        raise ValueError(f"synapse {index}: old_bits differ from base")
    if not in_scope(synapse, scope):
        raise ValueError(f"synapse {index} is outside {scope}")
    projection = pheno["projections"][synapse["route_index"]]["projection_type"]
    if projection == "LateralInhibition" and new >= 0:
        raise ValueError(f"synapse {index} requires a strictly negative weight")
    if synapse["kind"] == "Recurrent" and new < 0:
        v3 = pheno["foundation_abi_selection"]["abi_selection"] == "N2048ExperimentalGraphV3"
        if projection == "Homeostatic" or (projection == "MotorProposal" and not v3):
            raise ValueError(f"synapse {index} requires a nonnegative weight")


def validate_edits(patch, pheno, warnings):
    edits, scope = patch["edits"], patch["scope"]
    check_list(edits, "edits", MAX_SYNAPSES)
    limits = patch.get("guardrails")
    if limits is None:
        limits = {}
    check_object(limits, "guardrails", (), ALLOWED_GUARDRAIL_KEYS)
    limits = {k: v for k, v in limits.items() if v is not None}
    for key, value in limits.items():
        if key == "max_edited_synapses":
            if len(edits) > uint(value, key, 2**64 - 1):
                raise ValueError("edits exceed max_edited_synapses")
        else:
            limits[key] = f32(value, key)
            if limits[key] < 0 or (key == "max_edited_fraction" and limits[key] > 1):
                raise ValueError(f"invalid guardrail {key}")

    previous = -1
    delta_squared = 0.0
    for i, edit in enumerate(edits):
        path = f"edits[{i}]"
        check_object(edit, path, {"index", "old_bits", "new_bits"})
        index = uint(edit["index"], f"{path}.index", MAX_SYNAPSES - 1)
        if index <= previous:
            raise ValueError(f"{path}.index must be strictly ascending")
        previous = index
        old = weight(edit["old_bits"], f"{path}.old_bits")
        new = weight(edit["new_bits"], f"{path}.new_bits")
        if edit["old_bits"] == edit["new_bits"]:
            raise ValueError(f"{path}: old_bits == new_bits")
        if abs(new) > limits.get("max_abs_weight", math.inf):
            raise ValueError(f"{path} exceeds max_abs_weight")
        if pheno is not None:
            check_base_edit(pheno, scope, index, edit["old_bits"], new)
        delta_squared += (new - old) ** 2

    if edits and pheno is None:
        warnings.append("No --base: old bits, scope membership, sign and scoped limits unchecked")
    elif edits and ("max_edited_fraction" in limits or "max_relative_l2_delta" in limits):
        scoped = [s for s in pheno["synapses"] if in_scope(s, scope)]
        if len(edits) / len(scoped) > limits.get("max_edited_fraction", 1):
            raise ValueError("edits exceed max_edited_fraction within scope")
        if "max_relative_l2_delta" in limits:
            norm = math.sqrt(sum(base_weight(s) ** 2 for s in scoped))
            if math.sqrt(delta_squared) > limits["max_relative_l2_delta"] * norm:
                raise ValueError("edits exceed max_relative_l2_delta within scope")


def validate_branches(obj, capacity, warnings):
    if obj is None:
        return []
    check_object(obj, "v11_dendritic_branches", {"branches"})
    branches = obj["branches"]
    check_list(branches, "branches", capacity)
    counts = Counter()
    previous = -1
    unreferenced = 0
    for i, branch in enumerate(branches):
        path = f"branches[{i}]"
        check_object(branch, path, {"target", "threshold", "output_gain", "inputs"})
        target = uint(branch["target"], f"{path}.target", NEURON_COUNT - 1)
        if target < previous:
            raise ValueError(f"{path} is not sorted by target")
        previous = target
        counts[target] += 1
        if counts[target] > MAX_BRANCHES_PER_TARGET:
            raise ValueError(f"target {target} exceeds {MAX_BRANCHES_PER_TARGET} branches")
        for key in ("threshold", "output_gain"):
            f32(branch[key], f"{path}.{key}")
        check_list(branch["inputs"], f"{path}.inputs", MAX_BRANCH_INPUTS, 1)
        sources = set()
        for j, item in enumerate(branch["inputs"]):
            loc = f"{path}.inputs[{j}]"
            check_object(item, loc, {"source", "weight"})
            sources.add(uint(item["source"], f"{loc}.source", NEURON_COUNT - 1))
            f32(item["weight"], f"{loc}.weight")
        if 0 not in sources and any(s < 272 for s in sources):
            unreferenced += 1
    near_cap = {t: n for t, n in counts.items() if n >= MAX_BRANCHES_PER_TARGET - 2}
    if near_cap:
        warnings.append(f"Targets near 16-branch cap: {near_cap}")
    if unreferenced:
        warnings.append(f"{unreferenced} branches read ports 1..271 without neuron 0 reference")
    return branches


def validate_sparse(edges):
    if edges is None:
        return
    check_list(edges, "v11_sparse_edges", MAX_SPARSE_EDGES)
    for i, edge in enumerate(edges):
        path = f"v11_sparse_edges[{i}]"
        check_object(edge, path, {"source", "target", "weight"}, {"route"})
        for key in ("source", "target"):
            uint(edge[key], f"{path}.{key}", NEURON_COUNT - 1)
        uint(edge.get("route", 0), f"{path}.route", MAX_ROUTE)
        f32(edge["weight"], f"{path}.weight")


def validate_vnext(config, warnings):
    if config is None:
        return
    check_object(config, "vnext_config", (), ALLOWED_VNEXT_KEYS)
    missing = ALLOWED_VNEXT_KEYS - config.keys()
    if missing:
        warnings.append(f"Partial vnext_config: {len(missing)} omitted fields revert to defaults, not base")
    for key, value in config.items():
        path = f"vnext_config.{key}"
        if key == "max_ponder_microsteps":
            if uint(value, path, 8) < 4:
                raise ValueError(f"{path} must be in 4..8")
        elif key in ("kv_write_gate_neuron", "kv_reset_gate_neuron"):
            uint(value, path, NEURON_COUNT - 1 if config.get("kv_scratchpad_enabled") else 0xFFFFFFFF)
        elif key.endswith("_enabled") or key in ("gated_only_dendritic_atp", "silent_inner_speech"):
            if type(value) is not bool:
                raise ValueError(f"{path} must be a boolean")
        else:
            number = f32(value, path)
            if key == "ponder_conflict_margin" and number < 0:
                raise ValueError(f"{path} must be nonnegative")
            if key == "kv_decay" and not 0 <= number <= 1:
                raise ValueError(f"{path} must be in 0..1")


def cmd_validate(recipe_path: Path, base_path: Path | None, template: bool = False) -> int:
    patch = extract_patch_payload(
        json.loads(recipe_path.read_bytes(), object_pairs_hook=unique_object),
        template=template,
    )
    warnings = []
    if template and "schema" not in patch and "expected_revision" not in patch:
        warnings.append("Template mode: expected_revision omitted; inject live session revision before patch_weights")
    pheno = base_branches = None
    capacity = MAX_BRANCHES
    if base_path is not None:
        pheno, _, v11 = load_checkpoint_assets(base_path)
        if pheno["brain_class_id"] != 3 or pheno["neuron_count"] != NEURON_COUNT:
            raise ValueError("expected an N2048 base checkpoint")
        if "schema" in patch:
            if patch["source_sha256"].lower() != sha256_file(base_path):
                raise ValueError("source_sha256 does not match --base")
            base_hash = "".join(f"{word:016x}" for word in pheno["phenotype_hash"])
            if patch["base_phenotype_hash"].lower() != base_hash:
                raise ValueError("base_phenotype_hash does not match --base")
        capacity = pheno["cognitive_architecture"]["parameters"]["dendritic_branch_capacity"]
        base_branches = v11["dendritic_branches"]["branches"]

    validate_edits(patch, pheno, warnings)
    obj = patch.get("v11_dendritic_branches")
    branches = validate_branches(obj, capacity, warnings)
    sparse = patch.get("v11_sparse_edges")
    validate_sparse(sparse)
    config = patch.get("vnext_config")
    validate_vnext(config, warnings)
    effective_revision = patch.get("expected_revision", "0" if template and "schema" not in patch else None)
    if not patch["edits"] and effective_revision == "0" and sparse is None and config is None:
        if obj is None or branches == base_branches:
            raise ValueError("patch leaves revision 0 unchanged")
    if base_branches is not None and not patch["edits"] and (obj is None or branches == base_branches):
        if sparse is not None or config is not None:
            warnings.append("export_checkpoint requires genetic or branch changes for cold export")

    work = sum(1 + len(b["inputs"]) for b in branches)
    print(f"Recipe     : {recipe_path}")
    print(f"Scope      : {patch['scope']} | edits={len(patch['edits'])} | "
          f"branches={len(branches)}/{capacity} (wu={work}) | sparse={len(sparse or [])}/{MAX_SPARSE_EDGES}")
    for warning in warnings:
        print(f"WARN       : {warning}")
    mode = "template checks passed" if template else "offline structural checks passed"
    print("OK         : " + mode + (" with base" if pheno else " without base"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="Inspect a .alife-checkpoint read-only")
    p_ins.add_argument("checkpoint", type=Path)
    p_ins.add_argument("--receptors", action="store_true")
    p_val = sub.add_parser("validate", help="Validate a patch_weights recipe JSON offline")
    p_val.add_argument("recipe", type=Path)
    p_val.add_argument("--base", type=Path, default=None, help="Check weights, scope, sign, guardrails and export identity against this checkpoint")
    p_val.add_argument("--template", action="store_true", help="Allow lab recipe templates (omitted expected_revision and outer metadata beside 'patch')")
    args = parser.parse_args()
    try:
        if args.cmd == "inspect":
            return cmd_inspect(args.checkpoint.resolve(strict=True), args.receptors)
        return cmd_validate(
            args.recipe.resolve(strict=True),
            args.base.resolve(strict=True) if args.base else None,
            template=args.template,
        )
    except (OSError, ValueError, KeyError, IndexError, TypeError, RecursionError) as error:
        print(f"ERROR      : {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
