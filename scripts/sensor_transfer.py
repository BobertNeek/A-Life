"""Fixed, cue-free training contrast for the matched native sensor runner."""

import math
from collections import Counter

from care_host import read_json
from sensor_feeding_replay import EAT, EAT_RADIUS, require, xyz


KIND = "sensor_feeding_temperature_v1"
FIRST = 862781
REVISION = "d77e87ef4e8b7c18a74a517a26fb050c117da58c"
PINS = {
    "train_cpu_care": "605d046c44db335e59b007d953ab88dc843ba8f26d3bb162fe8d2cc95e86bdd0",
    "train_n2048_care": "1e71176205518f2f004bbc5ed692bf4e04139acf4d4d7c40886a47a61c077e5f",
    "export_native_training_handoff": "23c37bed719b1a38be5fcd8bc6129fbb92b17949733b2e6ae1bbc5a7f9d8d4ab",
    "generational_survivor_eval": "5bd0a9ef4a964b0ae91a8f250d5ec3456c8e20fbd1f0262318c3ad3c0fcb611e",
}


def protocol(profiles, public_seeds, ticks):
    seeds = range(FIRST, FIRST + 7)
    require(set(seeds).isdisjoint(public_seeds), "training overlaps assessment")
    common = dict(founder=FIRST, profiles=[p[0] for p in profiles.values()], snapshots=[6],
                  public_seeds=list(public_seeds), public_ticks=ticks,
                  exclusions=dict(historical_freshness="unknown", pending_range=None,
                                  excluded_ranges=sorted([[s, s] for s in public_seeds] + [[seeds[0], seeds[-1]]])))
    arms = {}
    for arm, dose in (("control", 1.0), ("explore", 2.5)):
        rows = [dict(arm=arm, policy=i, seed=seed, lesson="feeding", decisions=256,
                     stage="baseline" if i == 0 else "practice" if i <= 4 else "transfer",
                     temperature=dose if 1 <= i <= 4 else 1.0) for i, seed in enumerate(seeds)]
        arms[arm] = dict(**common, schedule=rows)
    return dict(schema=1, kind=KIND, revision=REVISION, executables=PINS, **common, arms=arms,
                ppo=dict(epoch_budget=2, target_kl=0.02, temperature="matches on-policy collection"),
                comparison="explore minus control within each sensor and public seed, no pooling or selection",
                primary="newborn founders fed, then repeated meals on the unchanged Island screen",
                mechanism="T1 transfer nourishment, loose-food closing and contact, motion input and Eat margin")


class Arm:
    """Keep one command journal and one set of owned executables for both arms."""

    def __init__(self, trial, name):
        self.root = trial.root / name
        self.revision, self.live, self.record = trial.revision, trial.live, trial.record
        self.trial, self.name = trial, name
        if self.live:
            self.root.mkdir()

    def call(self, label, *args):
        return self.trial.call(f"{self.name}-{label}", *args)


def check_pair(root, plan):
    def paired(file):
        return [read_json(root / arm / file) for arm in plan["arms"]]

    a, b = paired("founders.json")
    require(a == b, "different procedural founders across arms")
    for lane in a:
        for row in plan["arms"]["control"]["schedule"]:
            i = row["policy"]
            x, y = paired(f"{lane}/{i:02d}-evidence.json")
            require(x["scene"] == y["scene"], "different scenes across arms")
            for record in (x, y):
                dose = record["replay"]["trained"]["probe"]
                require(0 < dose["completed_epochs"] <= plan["ppo"]["epoch_budget"]
                        and dose["actor_updates"] == dose["critic_updates"] > 0, "unexpected optimizer budget")
            if i == 0:
                for key in ("initial_sha256", "actor_sha256", "critic_sha256", "actor_step", "critic_step"):
                    require(x[key] == y[key], f"unmatched pre-intervention {key}")


def differences(screens, plan, profiles):
    result = {}
    policy, = plan["snapshots"]
    for lane in profiles:
        control, explore = (screens[f"{arm}-{lane}-{policy:02d}"] for arm in ("control", "explore"))
        rows = []
        for seed, a, b in zip(plan["public_seeds"], control, explore, strict=True):
            require(seed == a["seed"] == b["seed"], "unpaired public reports")
            rows.append(dict(seed=seed, founders_fed=b["founders_fed"] - a["founders_fed"],
                             repeated_meals=b["scores"]["repeated_meals"] - a["scores"]["repeated_meals"]))
        result[lane] = rows
    return result


class Probe:
    """Summarize the same sealed decisions the trainer used. Never generate a command."""

    def __init__(self):
        self.rows = []

    def __call__(self, patch, food, index, distance, after_move, ranked, probabilities, logits, manipulation):
        base = patch["pre_action"]["perception"]["base"]
        candidates, decision = base["candidates"], patch["decision"]
        cmd = decision["selected_bundle"]["channels"]
        movement = [o for o in patch["outcome"]["joint"]["channel_outcomes"] if o["channel"] == "Locomotion"]
        require(len(movement) == sum(x["channel"] == "Locomotion" for x in cmd) <= 1,
                "ambiguous locomotion evidence")
        metres = math.hypot(*xyz(movement[0]["physical"]["displacement"])) if movement else 0.0
        moved = metres > 1e-6
        inspect = decision["selected_action"]["kind"] == "Inspect"
        top = ranked[0]
        hunger = base["homeostasis"]["drives"]["hunger"]
        row = Counter(rows=1, sensed_hunger_sum=hunger, moved=int(moved), metres=metres,
                      representative_inspect=int(inspect), moved_while_inspecting=int(moved and inspect),
                      representative_eat=int(decision["selected_action"]["action_id"] == EAT),
                      approach_food=sum(c["primitive"] == 101 and (c["target"] or {}).get("entity") == food for c in cmd),
                      manipulation_mask=int(bool(manipulation)), food_seen=int(index is not None),
                      rank1_inspect=int(candidates[top]["kind"] == "Inspect"),
                      rank1_eat=int(candidates[top]["action_id"] == EAT),
                      rank1_food_eat=int(top == index), sampled_below_top=int(
                          decision["evidence"]["NeuralClosedLoopGpu"]["candidate_index"] != top))
        # Gameplay uses bounded arbitration, not a softmax. T1 is a matched
        # reference distribution on this exact frame, never a play prediction.
        weights = {j: math.exp(logits[j] - logits[top]) for j in ranked}
        total = sum(weights.values())
        for name, dist in (("sample", probabilities), ("fixed_t1", {j: v / total for j, v in weights.items()})):
            row[name + "_p_rank1_sum"] = dist[top]
            row[name + "_p_inspect_sum"] = sum(dist[j] for j in ranked if candidates[j]["kind"] == "Inspect")
            row[name + "_p_eat_sum"] = sum(dist[j] for j in ranked if candidates[j]["action_id"] == EAT)
            row[name + "_p_food_eat_sum"] = dist.get(index, 0.0)
        if index is not None:
            c = candidates[index]
            slot, = [s for s in base["grounded_object_slots"] if s["slot_index"] == c["observation"]["ObjectSlot"]]
            velocity, proprio = slot["relative_velocity"], slot["proprioception"]
            require(c["features"][3:6] == velocity and c["features"][19:21] == proprio,
                    "food motion differs between slot and decoder")
            motion = math.hypot(*velocity)
            saturated = any(abs(v) >= 1 for v in velocity)
            row.update(food_motion_sum=motion, food_motion_nonzero=int(any(velocity)),
                       food_motion_at_limit=int(saturated), self_speed_sum=proprio[0],
                       visible_in_radius=int(distance <= EAT_RADIUS))
            # In ordinary Feeding, loose food is static up to acquisition.
            # Use the body velocity received on this frame, not the move it causes.
            speed = math.hypot(*xyz(base["body"]["velocity"]["linear"]))
            if after_move is not None and speed > 1e-6 and not saturated:
                row.update(moving_loose_samples=1, loose_motion_gain_sum=motion / speed)
        if index in probabilities:
            gap = logits[top] - logits[index]
            row.update(food_finite=1, food_gap_sum=gap, food_gap_above_two=int(gap > 2.0))
        if after_move is not None:
            row.update(loose_seen=1, closed_on_loose=int(distance - after_move > 1e-6),
                       loose_closure_metres=distance - after_move, loose_in_radius_after=int(after_move <= EAT_RADIUS))
        self.rows.append(row)

    def report(self, receipt, replay):
        require(len(self.rows) == receipt["trained_replay_rows"], "missing trained observations")
        first = next((a["row"] for a in replay["attempts"] if a["trained"] and a["consumed"]), None)

        # A consumed target can still have a visible candidate. Keep those
        # frames out of the opportunity denominator, including for locomotion.
        def totals(rows):
            result = Counter(rows=0, food_seen=0, food_finite=0, loose_seen=0, moving_loose_samples=0)
            for row in rows:
                result.update(row)
            return dict(result)

        before = self.rows if first is None else self.rows[:first + 1]
        draw = None
        if first is not None:
            meal = self.rows[first]
            draw = dict(row=first, rank1_inspect=bool(meal["rank1_inspect"]),
                        p_food_eat=meal["sample_p_food_eat_sum"], p_rank1=meal["sample_p_rank1_sum"],
                        fixed_t1_p_food_eat=meal["fixed_t1_p_food_eat_sum"])
        return dict(all_trained=totals(self.rows), through_first_consumption=totals(before),
                    visible_in_radius_before_or_at_meal=totals(r for r in before if r["visible_in_radius"]),
                    first_consumption_draw=draw, received_temperature=receipt["sampling_temperature"],
                    completed_epochs=receipt["completed_epochs"],
                    actor_updates=receipt["actor_optimizer_updates"], critic_updates=receipt["value_optimizer_updates"])
