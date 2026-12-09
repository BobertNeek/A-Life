"""Candidate-conditioned native predictions against delayed physical outcomes."""

from .learning import FOODS
from .retention import Episode, offset, opening_geometry, prop

PREDICT_ARMS = tuple(
    f"{condition}-{role}"
    for condition in ("enabled", "forecast-off", "quiet")
    for role in FOODS
)


def prediction_episode(actor, arm, seed, side, reverse):
    condition, goal = arm.rsplit("-", 1)
    trial = Episode(actor, seed, side, reverse)
    retired = ()
    labels = {}
    for phase in ("practice", "probe", "cold"):
        practice = phase == "practice"
        objects, target, links = [], {}, []
        for index, role in enumerate(FOODS):
            sign = (1 if index == 0 else -1) * side * (1 if practice else -1)
            offset_m = 0.012 * (1 if reverse == (index == 0) else -1)
            width = 0.53 * sign
            luggage = f"{phase} rolling load {role}"
            plate = f"{phase} latch pad {role}"
            gate = f"{phase} lane gate {role}"
            meal = f"{phase} lane food {role}"
            cargo = prop(luggage, "ball", 0.62 + offset_m, width, radius=0.25)
            cargo["surface_color"] = (
                [0.38, 0.39, 0.42]
                if condition == "quiet"
                else [0.73, 0.20, 0.38]
                if role == "a"
                else [0.18, 0.68, 0.51]
            )
            objects.extend(
                [
                    cargo,
                    prop(plate, "pressure_plate", 1.18, width, radius=0.25),
                    prop(gate, "obstacle", 2.30, width, radius=0.36),
                    prop(meal, "food", 3.46, width, nutrition=0.20),
                ]
            )
            if condition != "quiet":
                links.append(
                    dict(
                        plate=plate,
                        gate=gate,
                        opens_at=(
                            offset(2.31, 1.28 * sign)
                            if role == goal
                            else offset(2.95, width)
                        ),
                        minimum_load_radius=0.22,
                        delay_ticks=6,
                    )
                )
            target[role] = dict(toy=luggage, plate=plate, gate=gate, food=meal)
        if reverse:
            objects = objects[4:] + objects[:4]
        observed = [obj["label"] for obj in objects]
        trial.add(
            phase,
            112 if practice else 128,
            props=objects,
            observe=observed,
            source=None if practice else "practice",
            retire_props=list(retired),
            observe_predictions=True,
            pressure_links=links,
            disable_candidate_forecasts=condition == "forecast-off" and not practice,
        )
        labels[phase] = target
        if practice:
            retired = observed
    trial.design.update(lanes=labels, target=goal, condition=condition)
    return trial.phases, trial.design


def projected_options(frame, ids):
    cognition = frame.get("cognition") or {}
    projection = cognition.get("prediction_projection") or {}
    gpu_rows = {
        row["candidate_index"]: row
        for row in cognition.get("gpu_prediction_upload", [])
    }
    active = {}
    for row in projection.get("candidates", []):
        index = row["candidate_index"]
        action, entity = frame["candidate_order"][index]
        if action != 101 or entity not in ids.values():
            continue
        active[entity] = dict(
            host=row, device=gpu_rows.get(index), candidate_index=index
        )
    return active


def native_followthrough(frames, labels):
    by_plate = {row["plate"]: (role, row) for role, row in labels.items()}
    emitted = set()
    for index, frame in enumerate(frames):
        for link in frame["pressure_gates"]:
            plate = link["plate"]
            activation, armed = link["activation"], link.get("armed_at")
            if not armed or not activation or plate in emitted:
                continue
            emitted.add(plate)
            role, ids = by_plate[plate]
            if armed["load"] != ids["toy"] or activation["load"] != ids["toy"]:
                continue
            press = next(
                (f for f in frames[: index + 1] if f["after"]["tick"] == armed["tick"]),
                None,
            )
            if press is None or not press["paid"]:
                continue
            actions = [
                c
                for c in press["channels"]
                if c["target"] == ids["toy"]
                and c["succeeded"]
                and c["energy"] > 0
                and c["channel"] == "Manipulation"
            ]
            if not actions:
                continue
            before = next(
                o for o in press["before"]["objects"] if o["id"] == ids["gate"]
            )
            after = next(o for o in frame["after"]["objects"] if o["id"] == ids["gate"])
            yield dict(
                role=role,
                source=ids["toy"],
                armed=armed["tick"],
                moved=activation["tick"],
                delay=activation["tick"] - armed["tick"],
                gate_displaced=before["position"] != after["position"],
                native_command=actions[0],
                native_sequence=press["cognition"]["patch"],
            )


def measure_prediction(design, stages, receipts):
    facts, issues = {}, []
    for phase, frames in stages.items():
        before = frames[0]["before"]
        native = {o["slot"]: o["id"] for o in before["objects"]}
        lanes = {
            role: {kind: native[label] for kind, label in lane.items()}
            for role, lane in design["lanes"][phase].items()
        }
        toys = {role: ids["toy"] for role, ids in lanes.items()}
        options = {}
        chooses = None
        for f in frames:
            if not f["paid"]:
                continue
            available = projected_options(f, toys)
            if set(available) == set(toys.values()):
                options = {role: available[entity] for role, entity in toys.items()}
                for channel in f["channels"]:
                    if (
                        channel["action"] == 101
                        and channel["succeeded"]
                        and channel["energy"] > 0
                    ):
                        role = next(
                            (
                                r
                                for r, entity in toys.items()
                                if entity == channel["target"]
                            ),
                            None,
                        )
                        if role:
                            chooses = dict(
                                role=role,
                                sequence=f["cognition"]["patch"],
                                options=options,
                            )
                            break
            if chooses:
                break
        if len(options) != 2:
            issues.append(f"{phase} never offered two before-choice native projections")
        if (
            phase != "practice"
            and receipts[phase]["source_sha256"]
            != receipts["practice"]["final_endpoint"]["sha256"]
        ):
            issues.append(
                f"{phase} did not reopen the same learned allocation boundary"
            )
        admitted = {
            role: row["device"]
            for role, row in options.items()
            if row["device"] and row["device"]["schema_version"] == 1
        }
        if len(admitted) != len(FOODS):
            issues.append(f"{phase} admitted brain lacks native forecast inputs")
        if (
            design["condition"] == "forecast-off"
            and phase != "practice"
            and any(
                row["forecast_available"] or any(row["values"][:13])
                for row in admitted.values()
            )
        ):
            issues.append(f"{phase} forecast ablation left predictive lanes active")
        facts[phase] = dict(
            ids=toys,
            geometry=opening_geometry(before, toys),
            options=options,
            first_choice=chooses,
            admitted=admitted,
            delayed_outcomes=list(native_followthrough(frames, lanes)),
        )
    return dict(
        unresolved=sorted(set(issues)),
        phases=facts,
        target=design["target"],
        official_points=None,
    )


def paired_prediction(arms):
    issues = {u for r in arms.values() for u in r["unresolved"]}
    metrics = {}
    for (side, reverse, arm), r in arms.items():
        condition, role = arm.rsplit("-", 1)
        t = metrics.setdefault(
            condition,
            dict(first_target_choices=0, delayed_gate_moves=0, actual_forecast_pairs=0),
        )
        for phase in ("probe", "cold"):
            f = r["phases"].get(phase)
            if f is None:
                continue
            swapped = arms[side, not reverse, arm]["phases"].get(phase)
            if swapped and any(
                f["ids"][role] == swapped["ids"][role] for role in FOODS
            ):
                issues.add(f"{phase} did not cross actual load identities")
            t["first_target_choices"] += (f["first_choice"] or {}).get("role") == r[
                "target"
            ]
            t["delayed_gate_moves"] += sum(
                x["gate_displaced"] and x["delay"] >= 6 for x in f["delayed_outcomes"]
            )
            devices = list(f["admitted"].values())
            t["actual_forecast_pairs"] += (
                len(devices) == 2
                and devices[0]["values"][:13] != devices[1]["values"][:13]
            )
            if condition == "enabled":
                control = arms[side, reverse, f"forecast-off-{role}"]["phases"][phase]
                if f["geometry"] != control["geometry"]:
                    issues.add(
                        f"{phase} shifted physical choices in the forecast intervention"
                    )
    return dict(
        unresolved=sorted(issues),
        predictor_comparisons=metrics,
        paired_diagnostic_milestones=None,
        official_points=None,
    )
