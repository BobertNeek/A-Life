"""Build a fixed-weight disclosed scorecard and compare matched candidates."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from qualia_v3.advanced import CASES, is_digest, sha
from qualia_v3_full import full_roster
from qualia_workbench_v3_screen import VARIANTS as FLAT
from run_hot_weight_workbench_capacity import sha256
from run_qualia_v3_cases import CARD, MANIFEST, save
from run_qualia_workbench_card import CARD_SHA256, load_card


SCHEMA = "qualia.v3.disclosed-scorecard.v1"
PUBLIC_SEEDS = (11, 29)


def read(path):
    return json.loads(path.read_bytes())


def read_evidence(path):
    data = path.read_bytes()
    return json.loads(data), dict(path=str(path.resolve()), sha256=sha(data))


def weight(case):
    return Fraction(str(case["weight"]))


def hardware_protocol(hardware):
    # The device generation is assigned during restore and varies by process.
    return {k: v for k, v in hardware.items() if k != "generation"}


def fraction(value):
    if isinstance(value, list) and len(value) == 2 and all(type(x) is int for x in value):
        return Fraction(*value)
    if type(value) is int or isinstance(value, (Fraction, str)):
        return Fraction(value)
    raise ValueError("expected an exact rational point value")


def points_in_range(value, cap):
    result = fraction(value)
    if not 0 <= result <= cap:
        raise ValueError(f"points {result} out of range for weight {cap}")
    return result


def score_out_of_100(earned, graded):
    return str(Fraction(100) * earned / graded) if graded else None


def grade_blocks(blocks, pins, cap, milestones_key):
    """Grade only complete declared cohorts. An observed failed milestone earns zero."""
    if not pins:
        raise ValueError("missing declared seed blocks")
    if set(blocks) - set(pins):
        raise ValueError("observed undeclared seed blocks")
    earned = 0
    issues = {}
    for seed in pins:
        block = blocks.get(seed)
        if block is None:
            issues[seed] = ["missing matched seed block"]
            continue
        unresolved = block["unresolved"]
        if not isinstance(unresolved, list):
            raise ValueError(f"{seed}: unresolved observations must be a list")
        if unresolved:
            issues[seed] = unresolved
            continue
        atoms = block.get(milestones_key)
        if atoms is None and milestones_key == "paired_diagnostic_milestones":
            issues[seed] = ["diagnostic observations require a scored native packet"]
            continue
        if (
            not isinstance(atoms, list) or len(atoms) != 4
            or any(type(atom) is not bool for atom in atoms)
            or atoms != sorted(atoms, reverse=True)
        ):
            raise ValueError(f"{seed}: invalid ordered milestones")
        earned += sum(atoms)
    return (None if issues else cap * Fraction(earned, 4 * len(pins))), issues


class Scorecard:
    def __init__(self, candidate):
        if not is_digest(candidate):
            raise ValueError("candidate must be a lowercase SHA-256 digest")
        self.candidate = candidate
        self.roster, tier_a = full_roster()
        self.saved_life = set(tier_a) | (set(CASES) - {"dev-compute"})
        self.cases = {}

    def add(self, case, evidence, points, issues, protocol, seeds=()):
        cap = weight(self.roster[case])
        if points is not None:
            points = points_in_range(points, cap)
        record = dict(
            weight=str(cap),
            earned_points=None if points is None else str(points),
            unresolved=issues,
            evidence=evidence if isinstance(evidence, list) else [evidence],
            comparison_protocol=protocol,
            seeds=sorted(int(seed) for seed in seeds),
        )
        prior = self.cases.get(case)
        if prior is not None:
            if prior["earned_points"] is not None and points is not None:
                raise ValueError(f"{case}: multiple graded inputs; choose one evaluator")
            if prior["earned_points"] is not None:
                return
            if points is None:
                prior["unresolved"].update(issues)
                prior["evidence"].extend(record["evidence"])
                return
        self.cases[case] = record

    def validate(self, receipt, candidate_key, rubric_key):
        if receipt.get(candidate_key) != self.candidate or receipt.get(rubric_key) != MANIFEST:
            raise ValueError("input candidate or pinned Qualia v3 rubric differs")

    def bench(self, path):
        receipt, evidence = read_evidence(path)
        self.validate(receipt, "source_sha256", "rubric_sha256")
        if receipt["mode"] != "run":
            raise ValueError("bench input must be a run index")
        for name, run in receipt["cases"].items():
            if name not in self.saved_life:
                raise ValueError(f"unexpected saved-life test {name}")
            cap = weight(self.roster[name])
            designs = run["design_sha256"]
            if weight(run) != cap or not all(is_digest(d) for d in designs.values()):
                raise ValueError(f"{name}: wrong case weight or design digest")
            expected = {str(s) for s in receipt.get("seeds", designs)}
            if not expected or set(designs) != expected or not expected <= {"11", "29"}:
                raise ValueError(f"{name}: unexpected rehearsal seeds")
            grade = run["rehearsal"]
            points, issues = grade_blocks(
                grade["blocks"], designs, cap, "paired_diagnostic_milestones"
            )
            claimed = grade["disclosed_probe_points"]
            if claimed != (None if points is None else str(points)):
                raise ValueError(f"{name}: bench points disagree with its blocks")
            protocol = None
            binary = run.get("binary_sha256")
            if binary is None:
                root = path.parent / name / "run"
                for candidate in (root / "pins.json", root / "results.json"):
                    if candidate.is_file():
                        trace = read(candidate)
                        if (
                            trace.get("source_sha256") == self.candidate
                            and trace.get("rubric_sha256", trace.get("manifest_sha256")) == MANIFEST
                            and is_digest(trace.get("binary_sha256"))
                        ):
                            binary = trace["binary_sha256"]
                            break
            if is_digest(binary):
                protocol = dict(
                    evaluator="saved-life",
                    designs=designs,
                    binary_sha256=binary,
                    prior_bank_sha256=run.get("recorded_prior_bank_sha256"),
                )
            self.add(name, evidence, points, issues, protocol, designs)

    def flat(self, paths):
        cohorts = {}
        for path in paths:
            receipt, evidence = read_evidence(path)
            self.validate(receipt, "source_sha256", "manifest_sha256")
            seed = receipt["seed"]
            if seed not in PUBLIC_SEEDS or seed in cohorts:
                raise ValueError("expected one flat screen per public rehearsal seed")
            cohorts[seed] = (receipt, evidence)
        for name in FLAT:
            blocks, protocol, evidence = {}, {}, []
            for seed, (receipt, ref) in sorted(cohorts.items()):
                evidence.append(ref)
                stock = receipt["arms"].get("stock", {}).get(name, {})
                repeat = receipt["arms"].get("rewound", {}).get(name, {})
                if (
                    not is_digest(stock.get("design_sha256"))
                    or not is_digest(receipt.get("binary_sha256"))
                    or not stock.get("room_result_sha256")
                    or "block" not in stock
                    or any(stock[field] != repeat.get(field) for field in (
                        "design_sha256", "room_result_sha256", "block"
                    ))
                ):
                    blocks[str(seed)] = {"unresolved": ["missing scored flat block or exact rewind"]}
                    continue
                blocks[str(seed)] = stock["block"]
                protocol[str(seed)] = dict(
                    design_sha256=stock["design_sha256"],
                    binary_sha256=receipt["binary_sha256"],
                    hardware=hardware_protocol(receipt["hardware"]),
                )
            seeds = list(blocks)
            cap = weight(self.roster[name])
            points, issues = grade_blocks(blocks, seeds, cap, "paired_diagnostic_milestones")
            self.add(name, evidence, points, issues, dict(evaluator="flat", blocks=protocol), seeds)

    def frozen(self, path, card_path):
        receipt, evidence = read_evidence(path)
        # The frozen evaluator carries its own immutable rubric and always supplies its base arm.
        if receipt.get("source_sha256") != self.candidate or receipt.get("card_sha256") != CARD_SHA256:
            raise ValueError("frozen candidate or card digest differs")
        if receipt.get("opening_differences") != []:
            raise ValueError("frozen openings differ from the pinned card")
        card = load_card(card_path)
        base = receipt["arms"].get("A", {})
        repeat = receipt["arms"].get("A-repeat", {})
        pinned_cases = {k for row in self.roster.values() for k in row.get("frozen_cases", [])}
        if set(card) != pinned_cases or set(base) - pinned_cases or set(repeat) - pinned_cases:
            raise ValueError("frozen case inventory differs")
        protocol = None
        if is_digest(receipt.get("binary_sha256")):
            protocol = dict(
                evaluator="frozen",
                card_sha256=CARD_SHA256,
                binary_sha256=receipt["binary_sha256"],
                biochemical_atp=receipt["biochemical_atp"],
                hardware=hardware_protocol(receipt["hardware"]),
            )
        for name, group in self.roster.items():
            if "frozen_cases" not in group:
                continue
            earned, cap = Fraction(), Fraction()
            issues = {}
            for case in group["frozen_cases"]:
                entry = card[case]
                cap += sum(fraction(v) for v in entry["atoms"].values()) / 10
                if case not in base or case not in repeat:
                    issues[case] = ["missing frozen case or exact rewind"]
                    continue
                a = base[case]
                atoms = a["atoms"]
                if (
                    repeat[case] != a or a["case"] != case or a["decisions"] != entry["decisions"]
                    or set(atoms) != set(entry["atoms"])
                    or any(type(value) is not bool for value in atoms.values())
                ):
                    raise ValueError(f"{case}: invalid frozen score or rewind")
                points = sum((fraction(entry["atoms"][key]) for key, passed in atoms.items() if passed), Fraction())
                if fraction(a["earned"]) != points:
                    raise ValueError(f"{case}: frozen points disagree with its atoms")
                earned += points / 10
            if cap != weight(group):
                raise ValueError(f"{name}: frozen atom weights differ from the v3 rubric")
            self.add(name, evidence, None if issues else earned, issues, protocol)

    def advanced(self, path):
        receipt, evidence = read_evidence(path)
        self.validate(receipt, "candidate_sha256", "rubric_sha256")
        seeds = [str(seed) for seed in receipt["seeds"]]
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("native packet report needs distinct seeds")
        for name, grade in receipt["cases"].items():
            if name not in CASES:
                raise ValueError(f"unexpected advanced native case {name}")
            cap = weight(self.roster[name])
            if weight(grade) != cap:
                raise ValueError(f"{name}: native packet weight differs")
            if any(
                not b["unresolved"] and not is_digest(b.get("packet_sha256"))
                for b in grade["blocks"].values()
            ):
                raise ValueError(f"{name}: scored seed block is missing its packet digest")
            points, issues = grade_blocks(grade["blocks"], seeds, cap, "milestones")
            if grade["disclosed_probe_points"] != (None if points is None else str(points)):
                raise ValueError(f"{name}: packet points disagree with its blocks")
            producer = receipt.get("producers", {}).get(name)
            protocol = None
            if producer and all(is_digest(producer.get(k)) for k in ("binary_sha256", "projection_sha256")):
                protocol = dict(evaluator="native-packet", producer=producer, seeds=sorted(seeds))
            self.add(name, evidence, points, issues, protocol, seeds)

    def report(self):
        for name in self.roster.keys() - self.cases.keys():
            action = (
                "requires a scored rendered native packet" if name == "dev-compute"
                else "no evaluator receipt provided"
            )
            self.add(name, [], None, {"case": [action]}, None)
        total = sum(weight(case) for case in self.roster.values())
        graded = {k: v for k, v in self.cases.items() if v["earned_points"] is not None}
        measured = sum(weight(row) for row in graded.values())
        points = sum(fraction(row["earned_points"]) for row in graded.values())
        full = measured == total and all(
            not row["seeds"] or tuple(row["seeds"]) == PUBLIC_SEEDS
            for row in graded.values()
        )
        return dict(
            schema=SCHEMA,
            authority="disclosed",
            candidate_sha256=self.candidate,
            rubric_sha256=MANIFEST,
            rubric_weight=str(total),
            graded_weight=str(measured),
            earned_points=str(points),
            score_out_of_100=score_out_of_100(points, measured),
            complete=full,
            ungraded_cases=sorted(self.cases.keys() - graded.keys()),
            cases={k: self.cases[k] for k in self.roster},
        )


def write_scorecard(path, result):
    save(path, result)
    score = result["score_out_of_100"]
    if score is None:
        print("No graded results yet.")
    else:
        coverage = float(fraction(result["graded_weight"]))
        print(f"Development score {float(fraction(score)):g}/100 ({coverage:g} points graded)")


def compare(incumbent, candidate):
    roster, _ = full_roster()
    for report in (incumbent, candidate):
        if (
            report.get("schema") != SCHEMA or report.get("rubric_sha256") != MANIFEST
            or set(report.get("cases", {})) != set(roster)
            or not is_digest(report.get("candidate_sha256"))
        ):
            raise ValueError("comparison requires scorecards for the same pinned rubric")
    matched, excluded = {}, {}
    for case, entry in roster.items():
        cap = weight(entry)
        a, b = incumbent["cases"][case], candidate["cases"][case]
        if weight(a) != cap or weight(b) != cap:
            raise ValueError(f"{case}: scorecard weight differs")
        if a["earned_points"] is None or b["earned_points"] is None:
            excluded[case] = "one or both results are ungraded"
        elif (
            not a["comparison_protocol"] or a["comparison_protocol"] != b["comparison_protocol"]
            or a["seeds"] != b["seeds"]
        ):
            excluded[case] = "comparison inputs or seeds differ or are unpinned"
        else:
            old = points_in_range(a["earned_points"], cap)
            new = points_in_range(b["earned_points"], cap)
            matched[case] = dict(weight=str(cap), incumbent=str(old), candidate=str(new), delta=str(new - old))
    graded = sum(weight(row) for row in matched.values())
    old = sum(fraction(row["incumbent"]) for row in matched.values())
    new = sum(fraction(row["candidate"]) for row in matched.values())
    return dict(
        rubric_sha256=MANIFEST,
        incumbent_sha256=incumbent["candidate_sha256"],
        candidate_sha256=candidate["candidate_sha256"],
        matched_weight=str(graded),
        incumbent_points_on_matched_cases=str(old),
        candidate_points_on_matched_cases=str(new),
        incumbent_score_out_of_100=score_out_of_100(old, graded),
        candidate_score_out_of_100=score_out_of_100(new, graded),
        delta_points=str(new - old) if matched else None,
        matched_cases=matched,
        excluded_cases=excluded,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("build", help="assemble a scorecard from native evaluator outputs")
    build.add_argument("checkpoint", type=Path, help="exact Current evaluated by the inputs")
    build.add_argument("output", type=Path)
    build.add_argument("--bench", action="append", type=Path, default=[], help="disclosed run index.json")
    build.add_argument("--flat", action="append", type=Path, default=[], help="scored flat screen-index.json")
    build.add_argument("--frozen", type=Path, help="frozen Workbench detached-card.json")
    build.add_argument("--frozen-card", type=Path, help="published frozen card used by the evaluator")
    build.add_argument("--advanced", action="append", type=Path, default=[], help="scored native packet report")
    diff = modes.add_parser("compare", help="compare points on identically measured cases")
    diff.add_argument("incumbent", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if sha256(CARD) != MANIFEST:
            raise ValueError("pinned v3 rubric bytes differ")
        if args.mode == "compare":
            result = compare(read(args.incumbent), read(args.candidate))
            save(args.output, result)
            if result["candidate_score_out_of_100"] is None:
                print("No comparable graded cases.")
            else:
                old = float(fraction(result["incumbent_score_out_of_100"]))
                new = float(fraction(result["candidate_score_out_of_100"]))
                graded = float(fraction(result["matched_weight"]))
                print(f"Development score {old:g}/100 to {new:g}/100 ({graded:g} matched points graded)")
            return
        if bool(args.frozen) != bool(args.frozen_card):
            raise ValueError("--frozen and --frozen-card must be supplied together")
        card = Scorecard(sha256(args.checkpoint))
        for path in args.bench:
            card.bench(path)
        if args.flat:
            card.flat(args.flat)
        if args.frozen:
            card.frozen(args.frozen, args.frozen_card)
        for path in args.advanced:
            card.advanced(path)
        result = card.report()
        if sha256(args.checkpoint) != result["candidate_sha256"]:
            raise ValueError("candidate checkpoint changed")
        write_scorecard(args.output, result)
    except (KeyError, OSError, TypeError, ValueError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
