"""Public rehearsal results retain the original weights and missing observations."""

from fractions import Fraction
import json
from itertools import product
from .episode_judge import paired_episodes
from .episodes import EPISODE_ARMS


def case_result(root, case, weight, seeds):
    blocks = {}
    for seed in seeds:
        if case in EPISODE_ARMS:
            arms = {}
            for side, rev, arm in product((1, -1), (False, True), EPISODE_ARMS[case]):
                f = root / f"{case}-{seed}-{side}-{int(rev)}-{arm}" / "behavior.json"
                if f.is_file():
                    arms[side, rev, arm] = json.loads(f.read_bytes())
            if len(arms) != 4 * len(EPISODE_ARMS[case]):
                blocks[seed] = dict(unresolved=["incomplete matched episode cells"])
                continue
            blocks[seed] = paired_episodes(case, arms)
        else:
            f = root / f"{case}-{seed}" / "behavior.json"
            blocks[seed] = (
                json.loads(f.read_bytes())["block"]
                if f.is_file()
                else dict(unresolved=["missing native block"])
            )
    value = None
    if all(
        not b["unresolved"] and b.get("paired_diagnostic_milestones") is not None
        for b in blocks.values()
    ):
        earned = sum(
            Fraction(sum(b["paired_diagnostic_milestones"]), 4) for b in blocks.values()
        ) / len(blocks)
        value = str(earned * Fraction(str(weight)))
    return dict(
        weight=weight, blocks=blocks, disclosed_probe_points=value, official_points=None
    )
