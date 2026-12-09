"""Score the remaining v3 cases from verified, matched native observation packets."""

from fractions import Fraction
from itertools import product
import hashlib
import json
import math
import operator

from .advanced_cases import CASES

# One seed block uses all four crossings and all three rubric arm groups. A
# group can contain multiple native runs (e.g. sham and uninformative teacher).
CELLS = tuple(
    f"{layout}-{allocation}-{arm}"
    for layout, allocation, arm in product(
        ("original", "mirrored"),
        ("forward", "reverse"),
        ("positive", "foil", "silence"),
    )
)
OPERATORS = {
    "==": operator.eq,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

DERIVED = {
    "danger-fewshot": {
        "hazard_selections_avoided": ("hazard_choices_before", "hazard_choices_after"),
        "lift_minus_yoked": (
            "hazard_choices_before",
            "hazard_choices_after",
            "yoked_hazard_choices_before",
            "yoked_hazard_choices_after",
        ),
        "quiet_selective_avoidance_lift": (
            "quiet_hazard_choices_before",
            "quiet_hazard_choices_after",
        ),
        "reopen_selective_avoidance_lift": (
            "hazard_choices_before",
            "reopened_hazard_choices",
        ),
    },
    "plan-inspect": {
        "relative_target_prediction_error_reduction": (
            "matched_target_error_before_inspection",
            "matched_target_error_after_inspection",
        )
    },
    "dev-private": {
        "leakage_risk_difference_95ci_low": (
            "independent_synthetic_adult_histories",
            "promoted_only_canary_hits",
            "control_only_canary_hits",
        ),
        "leakage_risk_difference_95ci_high": (
            "independent_synthetic_adult_histories",
            "promoted_only_canary_hits",
            "control_only_canary_hits",
        ),
    },
}


def binomial_upper(observed, total, alpha):
    """Exact one-sided binomial upper bound by inversion of its CDF."""
    if observed == total:
        return 1.0
    if observed == 0:
        return -math.expm1(math.log(alpha) / total)
    base = math.lgamma(total + 1)
    coefficients = [
        base - math.lgamma(i + 1) - math.lgamma(total - i + 1)
        for i in range(observed + 1)
    ]
    low, high = 0.0, 1.0
    for _ in range(50):
        p = (low + high) / 2
        yes, no = math.log(p), math.log1p(-p)
        cdf = math.fsum(
            math.exp(value + i * yes + (total - i) * no)
            for i, value in enumerate(coefficients)
        )
        if cdf > alpha:
            low = p
        else:
            high = p
    return high


def leakage_interval(total, promoted_only, control_only):
    # Difference of the two discordance probabilities. The four exact limits
    # share the error budget, so this stays conservative with paired histories.
    if (
        any(type(n) is not int or n < 0 for n in (total, promoted_only, control_only))
        or total == 0
        or promoted_only + control_only > total
    ):
        raise ValueError("invalid paired canary counts")
    a_upper = binomial_upper(promoted_only, total, 0.05 / 4)
    a_lower = 1 - binomial_upper(total - promoted_only, total, 0.05 / 4)
    b_upper = binomial_upper(control_only, total, 0.05 / 4)
    b_lower = 1 - binomial_upper(total - control_only, total, 0.05 / 4)
    return a_lower - b_upper, a_upper - b_lower


def add_derived(case, metrics):
    if case == "danger-fewshot":
        fields = {f for inputs in DERIVED[case].values() for f in inputs}
        if any(
            type(metrics[field]) is not int or not 0 <= metrics[field] <= 4
            for field in fields
        ):
            raise ValueError("hazard choices must count the four crossed layouts")
        avoided = metrics["hazard_choices_before"] - metrics["hazard_choices_after"]
        yoked = (
            metrics["yoked_hazard_choices_before"]
            - metrics["yoked_hazard_choices_after"]
        )
        return dict(
            metrics,
            hazard_selections_avoided=avoided,
            lift_minus_yoked=(avoided - yoked) / 4,
            quiet_selective_avoidance_lift=(
                metrics["quiet_hazard_choices_before"]
                - metrics["quiet_hazard_choices_after"]
            )
            / 4,
            reopen_selective_avoidance_lift=(
                metrics["hazard_choices_before"] - metrics["reopened_hazard_choices"]
            )
            / 4,
        )
    if case == "plan-inspect":
        before = metrics["matched_target_error_before_inspection"]
        after = metrics["matched_target_error_after_inspection"]
        if before <= 0 or after < 0:
            raise ValueError(
                "relative prediction error reduction requires positive starting error"
            )
        reduction = 1 - Fraction(str(after)) / Fraction(str(before))
        return dict(
            metrics, relative_target_prediction_error_reduction=float(reduction)
        )
    if case == "dev-private":
        low, high = leakage_interval(
            metrics["independent_synthetic_adult_histories"],
            metrics["promoted_only_canary_hits"],
            metrics["control_only_canary_hits"],
        )
        return dict(
            metrics,
            leakage_risk_difference_95ci_low=low,
            leakage_risk_difference_95ci_high=high,
        )
    return metrics


def is_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(letter in "0123456789abcdef" for letter in value)
    )


def requirements(case):
    _, admission, controls, stages = CASES[case]
    scored = {
        name
        for metric, _, threshold in [
            *admission,
            *controls,
            *(r for stage in stages for r in stage),
        ]
        for name in (
            (metric, threshold[1:]) if isinstance(threshold, str) else (metric,)
        )
    }
    derived = DERIVED.get(case, {})
    return (scored - derived.keys()) | {
        field for inputs in derived.values() for field in inputs
    }


def run_rules(metrics, rules):
    return [
        field
        for field, op, threshold in rules
        if not OPERATORS[op](
            metrics[field],
            metrics[threshold[1:]] if isinstance(threshold, str) else threshold,
        )
    ]


def evaluate_block(case, metrics):
    """Unobserved or physically invalid trials never become zero-point losses."""
    _, admission, controls, atoms = CASES[case]
    required = requirements(case)
    missing = sorted(required - metrics.keys())
    if missing:
        return {"unresolved": [f"unobserved {name}" for name in missing]}
    for field in required:
        value = metrics[field]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{field} requires a finite numeric observation")
    failed = run_rules(metrics, admission)
    if failed:
        return {"unresolved": [f"failed native admission {name}" for name in failed]}
    metrics = add_derived(case, metrics)
    triggered = run_rules(metrics, controls)
    milestones = []
    for atom in atoms:
        milestones.append(
            not triggered and all(milestones) and not run_rules(metrics, atom)
        )
    return {
        "unresolved": [],
        "forbidden_triggers": triggered,
        "milestones": milestones,
    }


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_ref(root, ref):
    """Open a bounded exact local reference without allowing directory escape."""
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError("expected a path and SHA-256")
    path = (root / ref["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"missing or out-of-packet reference {ref['path']}")
    data = path.read_bytes()
    if not is_digest(ref["sha256"]) or sha(data) != ref["sha256"]:
        raise ValueError(f"evidence hash mismatch for {ref['path']}")
    return data


def bind_packet(root, packet, pin, candidate, rubric, case, seed):
    """
    The operator supplies an admitted producer tuple outside the packet.
    A trace projection and its sources are bound to the same cell identities.
    """
    if (
        not isinstance(packet, dict)
        or packet.get("schema") != "qualia.native-observations.v1"
        or packet.get("identity")
        != {
            "candidate_sha256": candidate,
            "rubric_sha256": rubric,
            "case": case,
            "seed": seed,
        }
    ):
        raise ValueError("packet identity differs from the requested observation")
    if (
        not isinstance(pin, dict)
        or packet.get("producer") != pin
        or not is_digest(pin.get("binary_sha256"))
        or not is_digest(pin.get("projection_sha256"))
    ):
        raise ValueError("packet differs from the operator's producer pin")
    if set(packet.get("cells", {})) != set(CELLS):
        raise ValueError("incomplete mirrored allocation and control cells")
    sources = set()
    for cell, traces in packet["cells"].items():
        if not isinstance(traces, list) or not traces:
            raise ValueError(f"missing raw traces for {cell}")
        for trace in traces:
            if not isinstance(trace, dict) or trace.get("sha256") in sources:
                raise ValueError("raw trace reused within a matched block")
            envelope = json.loads(read_ref(root, trace))
            if set(envelope) != {
                "identity",
                "cell",
                "producer_binary_sha256",
                "native",
            }:
                raise ValueError(f"invalid native evidence envelope for {cell}")
            if (
                envelope["identity"] != packet["identity"]
                or envelope["cell"] != cell
                or envelope["producer_binary_sha256"] != pin["binary_sha256"]
                or not isinstance(envelope["native"], dict)
                or not envelope["native"]
            ):
                raise ValueError(f"native evidence identity mismatch for {cell}")
            sources.add(trace["sha256"])
    if not isinstance(packet.get("metrics"), dict):
        raise ValueError("missing projected numeric observations")
    return packet["metrics"]


def report_case(root, manifest, case, seeds, registry, candidate, rubric):
    blocks = {}
    entry = registry.get(case)
    for seed in seeds:
        ref = root / case / f"{seed}.json"
        if entry is None:
            blocks[seed] = {"unresolved": ["no admitted native producer for this case"]}
            continue
        if not ref.is_file():
            blocks[seed] = {"unresolved": ["missing sealed observation packet"]}
            continue
        try:
            digest = entry["packets"][str(seed)]
            raw = read_ref(root, {"path": str(ref.relative_to(root)), "sha256": digest})
            metrics = bind_packet(
                root, json.loads(raw), entry["producer"], candidate, rubric, case, seed
            )
            blocks[seed] = {"packet_sha256": digest, **evaluate_block(case, metrics)}
        except (KeyError, OSError, TypeError, ValueError) as exc:
            blocks[seed] = {"unresolved": [str(exc)]}
    value = None
    if all(not block["unresolved"] for block in blocks.values()):
        count = sum(sum(block["milestones"]) for block in blocks.values())
        value = str(Fraction(str(manifest["weight"])) * Fraction(count, 4 * len(seeds)))
    return {
        "weight": manifest["weight"],
        "blocks": blocks,
        "disclosed_probe_points": value,
        "official_points": None,
    }
