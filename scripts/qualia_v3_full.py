"""Inventory the whole 100-point Qualia v3 rubric and score advanced observation packets."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from qualia_v3.advanced import CASES, CELLS, is_digest, report_case, requirements, sha
from qualia_v3.episodes import ADVANCED_EPISODE_ARMS
from qualia_v3.scenes import ADVANCED_ROOM_VARIANTS
from qualia_v3_bench import roster
from run_qualia_v3_cases import CARD, MANIFEST, save


def full_roster():
    manifest = json.loads(CARD.read_bytes())
    cases = {
        case["id"]: case for domain in manifest["domains"] for case in domain["cases"]
    }
    tier_a = roster()
    if set(CASES) != {
        key for key, case in cases.items() if not case["tier"].startswith("A_")
    }:
        raise ValueError("advanced scorers do not match the pinned Tier B/C inventory")
    return cases, tier_a


def full_inventory():
    cases, tier_a = full_roster()
    rehearsal = set(ADVANCED_ROOM_VARIANTS) | set(ADVANCED_EPISODE_ARMS)
    rendered = {"dev-compute"}
    coverage = {}
    for name, case in cases.items():
        record = {"tier": case["tier"], "weight": case["weight"]}
        if name in CASES:
            record.update(
                mode="advanced_native_packet",
                native_producer_required=CASES[name][0],
                producer_admitted_by_default=False,
                budget_per_stage=case["budget_per_stage"],
                controls=case["paired_controls"],
                atoms=case["atoms"],
                required_measurements=sorted(requirements(name)),
            )
            if name in rehearsal:
                record["local_rehearsal"] = f"qualia_v3_bench.py run --cases {name}"
            if name in rendered:
                record["local_rehearsal"] = "run_qualia_v3_compute.py"
        elif name in tier_a:
            record["mode"] = "qualia_v3_bench.py run"
        else:
            record["mode"] = case["activation_status"]
        coverage[name] = record
    by_tier = {
        tier: str(
            sum(
                Fraction(str(c["weight"]))
                for c in cases.values()
                if c["tier"].startswith(tier)
            )
        )
        for tier in ("A", "B", "C")
    }
    return {
        "rubric_sha256": MANIFEST,
        "total_rubric_points": 100,
        "rubric_cases": len(cases),
        "tier_weights": by_tier,
        "advanced_scorer_cases": len(CASES),
        "advanced_scorer_points": str(
            sum(Fraction(str(cases[k]["weight"])) for k in CASES)
        ),
        "advanced_disclosed_runners": sorted(rehearsal | rendered),
        "advanced_disclosed_rubric_weight": str(
            sum(Fraction(str(cases[k]["weight"])) for k in rehearsal | rendered)
        ),
        "advanced_cases_without_disclosed_runners": sorted(CASES.keys() - rehearsal - rendered),
        "required_advanced_cells_per_seed": CELLS,
        "cases": coverage,
    }


def activation_report(registry, cases):
    """Calculate the ceiling from the independently pinned campaign's case list."""
    if (
        not isinstance(registry, dict)
        or registry.get("schema") != "qualia.v3.activation.v1"
        or registry.get("rubric_sha256") != MANIFEST
        or not isinstance(registry.get("campaign_id"), str)
        or not registry["campaign_id"].strip()
        or not is_digest(registry.get("holdout_commitment_sha256"))
        or registry.get("holdout_algorithm") != "hmac_sha256_u64be_v1"
        or type(registry.get("blind_master_seed_count")) is not int
        or registry["blind_master_seed_count"] < 8
        or not isinstance(registry.get("cases"), dict)
        or set(registry["cases"]) != set(cases)
    ):
        raise ValueError(
            "invalid activation registry, rubric, campaign, holdout or roster"
        )
    active = {}
    inactive = {}
    for name, case in cases.items():
        item = registry["cases"][name]
        if isinstance(item, dict) and item.get("status") == "qualified":
            if any(
                not is_digest(item.get(key))
                for key in (
                    "qualification_receipt_sha256",
                    "runner_sha256",
                    "generator_sha256",
                )
            ):
                raise ValueError(
                    f"{name}: active case requires qualification, runner and generator pins"
                )
            active[name] = case["weight"]
        elif item == {"status": "unimplemented_engine_capability"} and name in CASES:
            inactive[name] = case["weight"]
        else:
            raise ValueError(f"{name}: inconsistent case activation")
    total = sum(Fraction(str(weight)) for weight in active.values())
    return {
        "campaign_id": registry["campaign_id"],
        "master_denominator": 100,
        "master_ceiling": str(total),
        "inactive_weight": str(100 - total),
        "active_cases": active,
        "unimplemented_cases": inactive,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    inventory = commands.add_parser(
        "inventory", help="write the complete case and prerequisite inventory"
    )
    inventory.add_argument("output", type=Path)
    ceiling = commands.add_parser(
        "ceiling", help="verify a public campaign pin and calculate its active weight"
    )
    ceiling.add_argument("registry", type=Path)
    ceiling.add_argument("registry_sha256")
    ceiling.add_argument("output", type=Path)
    evaluate = commands.add_parser(
        "score", help="check and score independently pinned native Tier B/C packets"
    )
    evaluate.add_argument("packets", type=Path)
    evaluate.add_argument("registry", type=Path)
    evaluate.add_argument("candidate_sha256")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("--seeds", nargs="+", type=int, default=[11, 29])
    evaluate.add_argument(
        "--cases", nargs="+", choices=sorted(CASES), default=list(CASES)
    )
    args = parser.parse_args()
    if args.mode == "inventory":
        save(args.output, full_inventory())
        return
    if args.mode == "ceiling":
        raw = args.registry.read_bytes()
        if sha(raw) != args.registry_sha256:
            parser.error("registry bytes differ from the independent campaign pin")
        cases, _ = full_roster()
        save(args.output, activation_report(json.loads(raw), cases))
        return
    if not 0 < len(set(args.seeds)) == len(args.seeds) or any(
        not 0 <= seed < 2**64 for seed in args.seeds
    ):
        parser.error("seeds must be distinct unsigned 64-bit integers")
    if len(set(args.cases)) != len(args.cases):
        parser.error("case IDs must be distinct")
    if not is_digest(args.candidate_sha256):
        parser.error("candidate_sha256 must be a lowercase SHA-256")
    registry = json.loads(args.registry.read_bytes())
    if (
        not isinstance(registry, dict)
        or registry.get("schema") != "qualia.native-producers.v1"
        or registry.get("rubric_sha256") != MANIFEST
        or registry.get("candidate_sha256") != args.candidate_sha256
        or not isinstance(registry.get("cases"), dict)
        or set(registry["cases"]) - CASES.keys()
    ):
        parser.error(
            "operator registry schema, case roster, candidate or rubric mismatch"
        )
    cases, _ = full_roster()
    results = {
        case: report_case(
            args.packets.resolve(),
            cases[case],
            case,
            args.seeds,
            registry["cases"],
            args.candidate_sha256,
            MANIFEST,
        )
        for case in args.cases
    }
    resolved = [r for r in results.values() if r["disclosed_probe_points"] is not None]
    save(
        args.output,
        {
            "candidate_sha256": args.candidate_sha256,
            "rubric_sha256": MANIFEST,
            "seeds": args.seeds,
            "producers": {
                case: registry["cases"][case].get("producer")
                for case in results
                if isinstance(registry["cases"].get(case), dict)
            },
            "advanced_points_graded": str(
                sum(Fraction(str(r["weight"])) for r in resolved)
            ),
            "advanced_points_earned_on_graded_cases": str(
                sum(Fraction(r["disclosed_probe_points"]) for r in resolved)
            ),
            "master_score": None,
            "cases": results,
        },
    )


if __name__ == "__main__":
    main()
