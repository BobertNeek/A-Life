"""Host-only checks for the predeclared cue-free sensor experiment."""

import contextlib
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import run_sensor_feeding_pair as pair
import sensor_transfer as transfer


class TransferStudy(unittest.TestCase):
    def setUp(self):
        self.plan = transfer.protocol(pair.PROFILES, pair.DEV_SEEDS, pair.SCREEN_TICKS)

    def test_single_dose_contrast(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(pair.subprocess, "run") as launch:
            pair.main(["transfer-plan"])
            launch.assert_not_called()
        self.assertEqual(json.loads(out.getvalue()), self.plan)
        self.assertEqual(self.plan["exclusions"]["excluded_ranges"], [[21419, 21419], [53047, 53047], [862781, 862787]])
        self.assertEqual(set(self.plan["executables"]), set(pair.PROGRAMS))
        for arm, plan in self.plan["arms"].items():
            self.assertEqual(plan["founder"], 862781)
            self.assertEqual(plan["snapshots"], [6])
            rows = plan["schedule"]
            self.assertEqual([r["seed"] for r in rows], list(range(862781, 862788)))
            self.assertEqual([r["temperature"] for r in rows], [1] + [2.5 if arm == "explore" else 1] * 4 + [1, 1])
            for i, row in enumerate(rows):
                self.assertEqual((row["policy"], row["lesson"], row["decisions"]), (i, "feeding", 256))
                for lane, (_, flag, _) in pair.PROFILES.items():
                    command = pair.arguments(row, lane, "old" if i else None, "next")
                    expected = (["--resume-cycle", "old", "next", 256, "--preserve-final-private-life",
                                 "--sampling-temperature", row["temperature"]] if i else
                                ["--cycle", "next", 256, "--sensor-profile", flag])
                    self.assertEqual(command, expected + ["--seed", row["seed"], "--lesson", "feeding"])

    def test_no_overrides_or_unpinned_dispatch(self):
        with patch.object(pair, "Trial") as trial, contextlib.redirect_stderr(io.StringIO()):
            for args in (["transfer-plan", "--first-seed", "862741"], ["transfer-train", "--frozen", "existing"],
                         ["transfer-train", "--bin-dir", "bin", "--output", "new"], ["screen", "--probe"]):
                with self.assertRaises(SystemExit):
                    pair.main(args)
            trial.assert_not_called()
        for rev, pins in ((transfer.REVISION, {}), ("d" * 40, transfer.PINS)):
            t = Mock(revision=rev, pins=pins)
            with self.assertRaisesRegex(ValueError, "pinned"):
                pair.transfer_evidence(t)
            t.call.assert_not_called()

    def test_training_and_screen_are_separate_and_all_policies_are_bound(self):
        trial = Mock(live=False, root=Path("archive"), revision=transfer.REVISION, pins=transfer.PINS)
        trial.call.side_effect = lambda label, *args: Path(f"{label}.json")
        records = {}
        trial.record.side_effect = lambda path, data: records.update({path: data})
        founders = [dict(actor_sha256="same", critic_sha256="same", asset_sha256=k) for k in pair.PROFILES]
        baseline = dict(initial_sha256="same", actor_sha256="actor", critic_sha256="value", actor_step=2, critic_step=2)

        def cycle(directory, *args, **kwargs):
            probe = dict(completed_epochs=2, actor_updates=2, critic_updates=2)
            return dict(**baseline, scene=dict(seed=directory.name),
                        replay=dict(trained=dict(probe=probe), source_revision=trial.revision))

        def checkpoint(directory, lane, plan, row, path, *args):
            return dict(path=str(path), profile=pair.PROFILES[lane][0], policy=row["policy"], sha256="pin")

        with (patch.object(pair, "founder", side_effect=founders * 2),
              patch.object(pair, "audit_cycle", side_effect=cycle),
              patch.object(pair, "audit_checkpoint", side_effect=checkpoint),
              patch.object(pair, "read_json", return_value={}), patch.object(pair, "sha256", return_value="pin"),
              patch.object(transfer, "read_json", side_effect=records.__getitem__)):
            plan, rows, snapshots = pair.transfer_evidence(trial)
            self.assertEqual(len(rows), 14)
            self.assertEqual(list(snapshots), ["control-v1-06", "control-v3-06", "explore-v1-06", "explore-v3-06"])
            self.assertEqual(records[trial.root / "frozen.json"], snapshots)
            for name, cp in snapshots.items():
                arm, lane, _ = name.split("-")
                self.assertEqual(Path(cp["path"]), trial.root / arm / lane / "policy-06" / "Current.alife-checkpoint")
            calls = [c.args for c in trial.call.call_args_list]
            self.assertEqual(len(calls), len({c[0] for c in calls}))
            self.assertFalse(any(c[1] == pair.EVALUATOR for c in calls))
            for flag, n in (("--initialize-founder", 4), ("--cycle", 4), ("--resume-cycle", 24), ("--import-current", 4)):
                self.assertEqual(sum(c[2] == flag for c in calls), n)
            self.assertEqual(next(iter(records)), trial.root / "plan.json")
            for i, field in ((0, "actor_sha256"), (0, "critic_step"), (4, "scene")):
                evidence = records[trial.root / "explore/v1" / f"{i:02d}-evidence.json"]
                with patch.dict(evidence, {field: "changed"}), self.assertRaises(ValueError):
                    transfer.check_pair(trial.root, plan)
            # Outcomes and delivered PPO steps may diverge after exposure.
            with patch.dict(records[trial.root / "explore/v1/04-evidence.json"], actor_sha256="other", critic_step=8):
                transfer.check_pair(trial.root, plan)
            dose = records[trial.root / "control/v3/04-evidence.json"]["replay"]["trained"]["probe"]
            with patch.dict(dose, completed_epochs=3), self.assertRaisesRegex(ValueError, "budget"):
                transfer.check_pair(trial.root, plan)

    def test_paired_screen_differences_keep_seed_and_profile(self):
        reports = {f"{arm}-{lane}-06": [dict(seed=s, founders_fed=1, scores=dict(repeated_meals=0.0))
                                        for s in pair.DEV_SEEDS]
                   for arm in self.plan["arms"] for lane in pair.PROFILES}
        reports["explore-v3-06"][1].update(founders_fed=0)
        reports["control-v1-06"][0]["scores"]["repeated_meals"] = .25
        diff = transfer.differences(reports, self.plan, pair.PROFILES)
        self.assertEqual(diff["v1"][0]["repeated_meals"], -.25)
        self.assertEqual(diff["v3"][1], dict(seed=53047, founders_fed=-1, repeated_meals=0.0))
        reports["explore-v3-06"].reverse()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            transfer.differences(reports, self.plan, pair.PROFILES)

    def test_eight_detached_screens_only_on_fresh_founders(self):
        archive = Path("archive")
        checkpoints = {f"{arm}-{lane}-06": dict(path=str(archive / arm / lane / "Current"), sha256="pin")
                       for arm in self.plan["arms"] for lane in pair.PROFILES}
        trial = Mock(root=Path("screens"), live=False)
        reports = {}
        restored = False

        def evaluate(label, program, *args):
            self.assertEqual(program, pair.EVALUATOR)
            tag, seed = label.split("-island-")
            path = trial.root / "island" / (label + ".json")
            cp = checkpoints[tag]["path"]
            self.assertEqual(list(args), pair.island_arguments(Path(cp), int(seed), path))
            reports[path] = dict(checkpoint_path=cp, hardware={"device": "fixture"},
                                 germline_v11=dict(restored=restored, source="canonical_default"))
            return path

        trial.call.side_effect = evaluate
        with (patch.object(pair, "sha256", return_value="pin"),
              patch.object(pair, "read_json", side_effect=reports.__getitem__),
              patch.object(pair, "screen", side_effect=lambda r, cp, seed: dict(
                  seed=seed, founders_fed=0, scores=dict(repeated_meals=0.0)))):
            pair.public_screens(trial, self.plan, [], checkpoints, archive=archive)
            self.assertEqual(len(reports), 8)
            self.assertEqual(set(trial.record.call_args.args[1]["explore_minus_control"]), {"v1", "v3"})
            restored = True
            with self.assertRaisesRegex(ValueError, "inherited wiring"):
                pair.public_screens(trial, self.plan, [], checkpoints, archive=archive)


class ReceivedFrame(unittest.TestCase):
    def test_probe_separates_choices_motion_and_contact_window(self):
        velocity = [0.0, 0.0, .25]
        slot = dict(slot_index=0, relative_velocity=velocity, proprioception=[.2, 0])
        candidates = [dict(action_id=4, kind="Inspect"), dict(action_id=210, kind="Interact",
                      observation=dict(ObjectSlot=0), features=[0] * 3 + velocity + [0] * 13 + [.2, 0])]
        base = dict(homeostasis=dict(drives=dict(hunger=.3)), candidates=candidates, grounded_object_slots=[slot],
                    body=dict(velocity=dict(linear=dict(x=.05, y=0, z=0))))
        cmd = dict(channel="Locomotion", primitive=101, target=dict(entity=2))
        movement = dict(channel="Locomotion", physical=dict(displacement=dict(x=.05, y=0, z=0)))
        decision = dict(selected_bundle=dict(channels=[cmd]), selected_action=candidates[0],
                        evidence=dict(NeuralClosedLoopGpu=dict(candidate_index=0)))
        row = dict(pre_action=dict(perception=dict(base=base)), decision=decision,
                   outcome=dict(joint=dict(channel_outcomes=[movement])))
        p = 1 / (1 + math.exp(3 / 2.5))
        probe = transfer.Probe()
        args = (row, 2, 1, 1.2, 1.15, [0, 1], {0: 1 - p, 1: p}, [3, 0], 0)
        probe(*args)
        decision.update(selected_action=candidates[1], evidence=dict(NeuralClosedLoopGpu=dict(candidate_index=1)))
        probe(*args)
        probe(row, 2, None, None, None, [0], {0: 1.0}, [3, -math.inf], 0)
        receipt = dict(trained_replay_rows=3, sampling_temperature=2.5, completed_epochs=1,
                       actor_optimizer_updates=1, value_optimizer_updates=1)
        replay = dict(attempts=[dict(trained=True, consumed=True, row=1)])
        report = probe.report(receipt, replay)
        self.assertEqual(report["received_temperature"], 2.5)
        self.assertEqual(report["first_consumption_draw"]["row"], 1)
        self.assertAlmostEqual(report["first_consumption_draw"]["p_food_eat"], p)
        self.assertAlmostEqual(report["first_consumption_draw"]["p_rank1"], 1 - p)
        self.assertEqual(report["all_trained"]["rows"], 3)
        a = report["through_first_consumption"]
        self.assertEqual(a, report["visible_in_radius_before_or_at_meal"])
        self.assertEqual((a["moved"], a["moved_while_inspecting"], a["approach_food"]), (2, 1, 2))
        self.assertEqual((a["rank1_inspect"], a["rank1_food_eat"], a["representative_eat"]), (2, 0, 1))
        self.assertEqual((a["food_gap_above_two"], a["food_gap_sum"], a["manipulation_mask"]), (2, 6, 0))
        self.assertAlmostEqual(a["sample_p_food_eat_sum"], 2 * p)
        self.assertAlmostEqual(a["fixed_t1_p_food_eat_sum"], 2 / (1 + math.exp(3)))
        self.assertAlmostEqual(a["loose_motion_gain_sum"] / a["moving_loose_samples"], 5)
        slot["relative_velocity"] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, "motion differs"):
            probe(*args)


if __name__ == "__main__":
    unittest.main()
