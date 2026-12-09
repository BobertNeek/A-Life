#!/usr/bin/env python3
"""Check the static Qualia v3 manifest without importing or running the game."""

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import sys


DEFAULT_MANIFEST = Path(__file__).with_name("qualia-capability-v3.json")
TIER_A = "A_runnable_now"
TIER_B = "B_near_term_engine_hook"
TIER_C = "C_long_horizon_future_brain"
INACTIVE = "unimplemented_engine_capability"
DOMAINS = (
    "foundation", "receptive", "expressive", "woodland", "motor", "homeostasis",
    "danger", "memory", "retention", "planning", "social", "development",
)
AXES = (
    "grounded_choice", "layout_and_sequence", "unseen_transfer",
    "interference_or_multiple_goals",
)
LEVELS = tuple(f"L{level}" for level in range(1, 5))
ESTIMATES = ("min", "expected", "max")
ARCHITECTURE = {
    f"AOA-{series}-{number:03d}"
    for series, count in (("EVAL", 20), ("DEF", 4), ("RES", 5))
    for number in range(1, count + 1)
}


class InvalidManifest(ValueError):
    """A malformed or internally inconsistent design manifest."""


def require(condition, message):
    if not condition:
        raise InvalidManifest(message)


def object_from_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def invalid_number(value):
    raise InvalidManifest(f"nonfinite JSON constant {value}")


def fields(value, names, label):
    require(isinstance(value, dict), f"{label}: expected object")
    expected = set(names.split())
    require(set(value) == expected, f"{label}: field mismatch {sorted(set(value) ^ expected)}")


def sequence(value, label):
    require(isinstance(value, list) and value, f"{label}: expected nonempty list")
    return value


def string(value, label):
    require(isinstance(value, str) and value.strip(), f"{label}: expected nonempty text")


def identifier(value, label):
    string(value, label)
    require(re.fullmatch(r"[a-z][a-z0-9-]*", value), f"{label}: invalid ID {value!r}")
    return value


def numeric(value, label):
    require(type(value) in (int, Decimal), f"{label}: expected a JSON number")
    require(Decimal(value).is_finite() and Decimal(value) >= 0, f"{label}: invalid number")
    return Decimal(value)


def whole(value, lo, hi, label):
    require(type(value) is int and lo <= value <= hi, f"{label}: integer outside [{lo}, {hi}]")


def unique_text(values, label):
    entries = sequence(values, label)
    for value in entries:
        string(value, label)
    require(len(entries) == len(set(entries)), f"{label}: duplicate entries")
    return set(entries)


def validate_policies(manifest):
    pins = manifest["source_pins"]
    fields(pins, "main frozen_v1 research_catalog v2_draft", "source_pins")
    for label, pin in pins.items():
        require(isinstance(pin, str) and re.fullmatch(r"[0-9a-f]{40}", pin), f"invalid {label} pin")

    scoring = manifest["scoring"]
    fields(scoring, "scale incomplete normalize_missing aggregation primary_prior comparison_prior "
           "r44_ceiling_exclusive frozen_v1_formula frozen_v1_r44_points_exact active_scale "
           "master_inactive_status master_inactive_contribution", "scoring")
    require(
        scoring["scale"] == "fixed_points_of_100" and scoring["incomplete"] == "unranked"
        and scoring["normalize_missing"] is False
        and scoring["aggregation"] == "mean_over_complete_independent_seed_blocks"
        and (scoring["primary_prior"], scoring["comparison_prior"]) == ("off", "on")
        and scoring["frozen_v1_formula"] == "sum(native_frozen_rational_atom_points)/10"
        and scoring["frozen_v1_r44_points_exact"] == [59, 6]
        and scoring["active_scale"] == "fixed_tier_a_points_to_100"
        and scoring["master_inactive_status"] == INACTIVE
        and numeric(scoring["master_inactive_contribution"], "inactive contribution") == 0
        and numeric(scoring["r44_ceiling_exclusive"], "ceiling") == 25,
        "invalid scoring policy",
    )
    policies = manifest["seed_policies"]
    fields(policies, "frozen_v1 crossed_procedural", "seed_policies")
    frozen = policies["frozen_v1"]
    fields(frozen, "split fresh_base native_cases point_bearing_cases silence_controls", "frozen seed policy")
    require(frozen["split"] == "disclosed_anchor" and frozen["fresh_base"] is True
            and frozen["native_cases"] == 29 and frozen["point_bearing_cases"] == 27
            and frozen["silence_controls"] == 2,
            "invalid frozen seed policy")
    crossed = policies["crossed_procedural"]
    fields(crossed, "rehearsal_master_u64 blind_minimum_seeds holdout_algorithm layouts "
           "candidate_insertions required_arms runtime_candidate_permutation_must_be_observed "
           "match_candidate_and_fresh_base blind_commit_before_execution", "crossed seed policy")
    rehearsal = sequence(crossed["rehearsal_master_u64"], "rehearsal seeds")
    for seed in rehearsal:
        whole(seed, 1, 2**64 - 1, "rehearsal seed")
    require(len(rehearsal) >= 2 and len(set(rehearsal)) == len(rehearsal), "invalid rehearsal set")
    whole(crossed["blind_minimum_seeds"], 8, 2**32 - 1, "blind seed count")
    require(
        crossed["holdout_algorithm"] == "hmac_sha256_u64be_v1"
        and crossed["layouts"] == ["original", "mirrored"]
        and crossed["candidate_insertions"] == ["forward", "reverse"]
        and crossed["required_arms"] == ["positive", "foil", "silence"]
        and crossed["runtime_candidate_permutation_must_be_observed"] is True
        and crossed["match_candidate_and_fresh_base"] is True
        and crossed["blind_commit_before_execution"] is True,
        "invalid crossed seed policy",
    )


def validate_case(case, frozen, seen_ids):
    common = "id title level tier weight seed_policy axes paired_controls architecture r44 activation_status"
    fields(case, common + (" frozen_cases" if frozen else " budget_per_stage atoms"), "case")
    case_id = identifier(case["id"], "case")
    require(case_id not in seen_ids, f"duplicate ID {case_id}")
    seen_ids.add(case_id)
    string(case["title"], case_id)
    require(case["level"] in LEVELS, f"{case_id}: invalid L1–L4 rung")
    require(case["tier"] in (TIER_A, TIER_B, TIER_C), f"{case_id}: invalid tier")
    valid_statuses = ("existing_native_profile", "requires_native_runner_adapter")
    if case["tier"] != TIER_A:
        valid_statuses = (INACTIVE,)
    require(case["activation_status"] in valid_statuses, f"{case_id}: invalid activation status")
    require(case["seed_policy"] == ("frozen_v1" if frozen else "crossed_procedural"),
            f"{case_id}: wrong seed policy")
    require(case["axes"] == (["frozen_replay"] if frozen else list(AXES[:LEVELS.index(case["level"]) + 1])),
            f"{case_id}: difficulty axes must accumulate in L1–L4 order")

    controls = case["paired_controls"]
    fields(controls, "positive foil silence", f"{case_id}: paired controls")
    for value in controls.values():
        string(value, case_id)
    require(len(set(controls.values())) == 3, f"{case_id}: duplicated control arms")

    codes = case["architecture"]
    require(isinstance(codes, list), f"{case_id}: architecture must be an array")
    if codes:
        require(unique_text(codes, case_id) <= ARCHITECTURE, f"{case_id}: unknown architecture ID")
    weight = numeric(case["weight"], case_id)
    projection = case["r44"]
    fields(projection, "min expected max rationale", f"{case_id}: R44 projection")
    low, expected, high = [numeric(projection[key], case_id) for key in ESTIMATES]
    string(projection["rationale"], case_id)
    require(weight > 0 and 0 <= low <= expected <= high <= weight,
            f"{case_id}: invalid weight or R44 projection")

    if frozen:
        require(case["tier"] == TIER_A, f"{case_id}: frozen replay must be Tier A")
        return
    budget = case["budget_per_stage"]
    fields(budget, "paid_decisions world_ticks", f"{case_id}: stage budget")
    whole(budget["paid_decisions"], 1, 4096, case_id)
    whole(budget["world_ticks"], budget["paid_decisions"], 65536, case_id)
    atoms = sequence(case["atoms"], f"{case_id}: atoms")
    require(len(atoms) == 4, f"{case_id}: expected four milestones")
    for index, atom in enumerate(atoms, start=1):
        fields(atom, "id credit criterion", f"{case_id}: milestone")
        atom_id = identifier(atom["id"], case_id)
        require(atom_id == f"{case_id}-a{index}" and atom_id not in seen_ids,
                f"{case_id}: invalid milestone order or duplicate ID")
        seen_ids.add(atom_id)
        require(numeric(atom["credit"], atom_id) == Decimal("0.25"), f"{atom_id}: wrong credit")
        string(atom["criterion"], atom_id)
    require(len({atom["criterion"] for atom in atoms}) == 4, f"{case_id}: duplicate milestones")


def validate(manifest):
    fields(manifest, "schema status total_weight source_pins scoring seed_policies killer_gate domains",
           "manifest")
    require(manifest["schema"] == "qualia.capability-benchmark.v3"
            and manifest["status"] == "design_unqualified", "unsupported manifest identity or status")
    require(numeric(manifest["total_weight"], "total weight") == 100, "total weight must be 100.0")
    validate_policies(manifest)
    domains = sequence(manifest["domains"], "domains")
    seen_ids = set(DOMAINS)
    domain_ids, all_cases, frozen_cases, coverage = [], {}, set(), set()
    tier_weights = Counter()
    estimates = {tier: Counter() for tier in (TIER_A, TIER_B, TIER_C)}
    for domain in domains:
        fields(domain, "id title weight cases", "domain")
        domain_id = identifier(domain["id"], "domain")
        domain_ids.append(domain_id)
        string(domain["title"], domain_id)
        frozen = domain_id == "foundation"
        rung_weights = {level: Decimal(0) for level in LEVELS}
        cases = sequence(domain["cases"], domain_id)
        for case in cases:
            validate_case(case, frozen, seen_ids)
            all_cases[case["id"]] = case
            coverage.update(case["architecture"])
            rung_weights[case["level"]] += case["weight"]
            tier_weights[case["tier"]] += case["weight"]
            for key in ESTIMATES:
                estimates[case["tier"]][key] += Fraction(case["r44"][key])
            if frozen:
                names = unique_text(case["frozen_cases"], case["id"])
                require(not (names & frozen_cases), "duplicate frozen v1 case")
                frozen_cases.update(names)

        weights = list(rung_weights.values())
        require(0 < weights[0] <= weights[1] <= weights[2] <= weights[3],
                f"{domain_id}: L1–L4 must all exist with nondecreasing point weights")
        require([LEVELS.index(case["level"]) for case in cases]
                == sorted(LEVELS.index(case["level"]) for case in cases), f"{domain_id}: unordered rungs")
        weight = numeric(domain["weight"], domain_id)
        require(sum(weights) == weight, f"{domain_id}: case weight sum differs from domain weight")
        if frozen:
            require(weight == 10 and len(frozen_cases) == 29, "frozen v1 anchor must be 10.0 / 29 cases")
            for key in ESTIMATES:
                rounded_anchor = sum(case["r44"][key] for case in cases)
                require(rounded_anchor == Decimal("9.833"), "R44 anchor differs from rounded frozen receipt")
                estimates[TIER_A][key] += Fraction(59, 6) - Fraction(rounded_anchor)

    require(tuple(domain_ids) == DOMAINS, "wrong domain set, order or duplicate domain")
    require(sum(tier_weights.values()) == 100, "domain and case weights must each total 100.0")
    for tier, lower, upper in ((TIER_A, 48, 52), (TIER_B, 26, 30), (TIER_C, 20, 24)):
        require(lower <= tier_weights[tier] <= upper, f"{tier}: weight outside [{lower}, {upper}]")
    require(coverage == ARCHITECTURE, f"missing architecture coverage: {sorted(ARCHITECTURE - coverage)}")
    launch_master = estimates[TIER_A]
    all_qualified = {key: sum(values[key] for values in estimates.values()) for key in ESTIMATES}
    active = {key: launch_master[key] * 100 / Fraction(tier_weights[TIER_A]) for key in ESTIMATES}
    require(launch_master["max"] < 25, "R44 optimistic launch Master projection is not below 25.0")
    require(all_qualified["max"] < 25, "R44 optimistic all-qualified Master projection is not below 25.0")
    require(active["max"] < 25, "R44 optimistic Active projection is not below 25.0")

    gate = manifest["killer_gate"]
    fields(gate, "status cases frozen_sentinels rehearsal_seed_u64 max_candidate_slots "
           "target_elapsed_seconds", "killer gate")
    screen_cases = unique_text(gate["cases"], "screen cases")
    require(all(cid in all_cases and all_cases[cid]["tier"] == TIER_A
                and all_cases[cid]["seed_policy"] == "crossed_procedural"
                and all_cases[cid]["level"] == "L1" for cid in screen_cases),
            "killer gate must use non-anchor Tier A L1 cases")
    sentinels = unique_text(gate["frozen_sentinels"], "frozen sentinels")
    require(sentinels <= frozen_cases
            and {"r2-word-silence", "r2-word-mirror-silence"} <= sentinels,
            "killer gate must bind genuine frozen sentinels and both silence controls")
    require(gate["status"] == "disclosed_screen_only" and gate["max_candidate_slots"] == 5
            and gate["rehearsal_seed_u64"] in manifest["seed_policies"]["crossed_procedural"]["rehearsal_master_u64"],
            "invalid killer-gate authority or seed")
    whole(gate["target_elapsed_seconds"], 1, 900, "killer-gate runtime target")
    return len(domains), len(all_cases), tier_weights, launch_master, active, all_qualified


def print_projection(label, estimates):
    low, expected, high = (
        Decimal(estimates[key].numerator) / Decimal(estimates[key].denominator) for key in ESTIMATES
    )
    print(f"{label}: min {low:.3f}, expected {expected:.3f}, optimistic {high:.3f} < 25.0.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?", default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        data = json.loads(args.manifest.read_text(encoding="utf-8"), parse_float=Decimal,
                          parse_constant=invalid_number, object_pairs_hook=object_from_pairs)
        domains, cases, weights, master, active, all_qualified = validate(data)
    except (OSError, ValueError, ArithmeticError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"OK: {domains} domains, {cases} cases, 100.0 points "
          f"(Tier A {weights[TIER_A]:.1f}, Tier B {weights[TIER_B]:.1f}, Tier C {weights[TIER_C]:.1f}).")
    print("OK: L1-L4 ladders, paired controls, and all 29 AOA-EVAL/DEF/RES IDs.")
    print_projection("R44 launch Master / 100", master)
    print_projection("R44 Active / 100", active)
    print_projection("R44 all-qualified Master / 100", all_qualified)
    print("Static validation only. Native cohorts and measured v3 scores are pending.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
