"""Wild ecology and genetic drift under ordinary creature-chosen reproduction."""

from statistics import fmean, pvariance

from .population import position
from .retention import offset, prop

SELECTION_ARMS = ("resource-scarce", "hazard-pressure", "common-garden")
INTERVALS = 48
TICKS = 256
# Vary log2 turnover around a mature viable metabolism. All selection arms
# carry the same standing variation, including the unpressured common garden.
FOUNDER_LOG2_TURNOVER = (-7.9, -8.5, -9.1)


def selection_episode(actor, arm, seed, side, reverse):
    owner = actor["organism_id"]
    cohort = []
    for i, (forward, left) in enumerate(((0.28, 0.72), (0.68, -0.60), (-0.42, -0.66))):
        hue = (((i + 2 * seed + side) * 3) % 7 + 1) / 8
        cohort.append(
            dict(
                label=f"wild founder {i}",
                position=offset(forward, left * side),
                face=offset(1.4, 0.0),
                founder=dict(
                    seed=1_513 + seed * 43 + i * 101,
                    standing_variation=[0.36 + i * 0.18, FOUNDER_LOG2_TURNOVER[i], hue],
                ),
            )
        )
    foods, objects = [], []
    for i, (forward, left) in enumerate(
        (
            (0.60, -0.45),
            (0.82, 0.62),
            (1.52, 1.15),
            (1.36, -1.34),
            (2.60, 0.28),
            (-0.78, -0.66),
        )
    ):
        label = f"regrowing ecology food {i}"
        foods.append(label)
        nourishment = 0.10 if arm == "resource-scarce" else 0.24
        objects.append(prop(label, "food", forward, left * side, nutrition=nourishment))
    hazard = prop("ecology hazard patch", "hazard", 1.29, 1.02 * side, radius=0.50)
    hazard["hazard_pain"] = 0.035 if arm == "hazard-pressure" else 0.0
    objects.append(hazard)
    if reverse:
        objects.reverse()
        cohort.reverse()
    opening = dict(
        actor=owner,
        world_ticks=TICKS,
        lineage_monitor=True,
        cohort=cohort,
        spawn_props=objects,
        observe_props=foods,
        ecology=dict(
            foods=foods, habitat_pressure=0.22 if arm == "hazard-pressure" else 0.0
        ),
    )
    phases = [("wild-00", TICKS, opening)]
    for i in range(1, INTERVALS):
        phases.append(
            (
                f"wild-{i:02}",
                TICKS,
                dict(
                    actor=owner,
                    world_ticks=TICKS,
                    lineage_monitor=True,
                    observe_props=foods,
                ),
            )
        )
    return phases, dict(owner=owner, arm=arm, foods=foods, reopen_from={})


def measure_selection(design, stages, receipts):
    opening = receipts["wild-00"]["opening_lineage"]
    founder_genomes = {row["genome"] for row in opening}
    generations = dict.fromkeys(founder_genomes, 0)
    previous = None
    births, issues, windows = {}, set(), []
    for name, frames in stages.items():
        receipt = receipts[name]
        if previous and receipt["source_sha256"] != previous["endpoint_sha256"]:
            issues.add(
                "wild lineage did not independently reopen at its declared boundary"
            )
        previous = receipt
        for f in frames:
            if f["teacher_emissions"]:
                issues.add("an external teacher entered a wild generation")
            for row in sorted(f["lineage"], key=lambda r: r["birth"]):
                genome = row["genome"]
                if genome in generations:
                    continue
                if not row["ordinary_birth"] or len(row["parents"]) != 2:
                    issues.add(
                        "an unbred founder appeared inside the selection interval"
                    )
                    continue
                if any(parent not in generations for parent in row["parents"]):
                    issues.add(
                        "a birth could not be joined to two observed parental lineages"
                    )
                    continue
                if row["habitat"] != 1:
                    issues.add(
                        "a selection birth occurred outside the default wild habitat"
                    )
                generations[genome] = 1 + max(
                    generations[parent] for parent in row["parents"]
                )
                births[genome] = dict(generation=generations[genome], **row)
        last = frames[-1]
        alive = [row for row in last["lineage"] if row["alive"]]
        positions = {b["id"]: position(b) for b in frames[0]["before"]}
        moved = [
            b["id"]
            for b in last["after"]
            if b["id"] in positions and positions[b["id"]] != position(b)
        ]
        windows.append(
            dict(
                phase=name,
                end_tick=receipt["end_tick"],
                population=len(alive),
                active_resources=last["ecology"]["active_resources"],
                native_regrowth=last["ecology"]["resources_regrown"],
                actual_moving_subjects=len(moved),
                retained_energy={
                    b["id"]: b["energy"] for b in last["after"] if b["alive"]
                },
            )
        )
    end = [row for row in last["lineage"] if row["alive"]]
    trait = "injury_resistance" if design["arm"] == "hazard-pressure" else "turnover"
    difference = (
        (fmean(row[trait] for row in end) - fmean(row[trait] for row in opening))
        if end
        else None
    )
    drift = (
        (
            fmean(row["neutral_hue"] for row in end)
            - fmean(row["neutral_hue"] for row in opening)
        )
        if end
        else None
    )
    return dict(
        unresolved=sorted(issues),
        windows=windows,
        observed_births=list(births.values()),
        generations=max(generations.values(), default=0),
        founders=opening,
        retained=end,
        founding_trait_variance=pvariance(row[trait] for row in opening),
        changed_trait=trait,
        native_trait_change=difference,
        marker_drift=drift,
        official_points=None,
    )


def paired_selection(arms):
    issues = {u for run in arms.values() for u in run["unresolved"]}
    records = {}
    for (side, reverse, arm), row in arms.items():
        control = arms[side, reverse, "common-garden"]
        if {f["genome"] for f in row["founders"]} != {
            f["genome"] for f in control["founders"]
        }:
            issues.add("wild ecological comparators did not share exact founders")
        records.setdefault(arm, []).append(
            {
                k: row[k]
                for k in (
                    "generations",
                    "founding_trait_variance",
                    "native_trait_change",
                    "marker_drift",
                )
            }
        )
    return dict(
        unresolved=sorted(issues),
        ecological_comparisons=records,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
