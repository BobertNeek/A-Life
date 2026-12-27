"""Host-only checks. No native binaries, private seeds, graphics or training."""

import contextlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

import run_sensor_feeding_pair as pair
from sensor_feeding_replay import EAT, check_native, decode, interactions, replay_revision, varint


class MatchedPlan(unittest.TestCase):
    def test_blocks_and_seed_exclusions(self):
        plan = pair.design(862701)
        self.assertEqual(plan["snapshots"], [1, 11])
        rows = plan["schedule"]
        self.assertEqual([r["seed"] for r in rows], list(range(862701, 862713)))
        for stage in ("longer", "prepared", "transfer"):
            self.assertEqual(sum(r["decisions"] for r in rows if r["stage"] == stage), 512)
        self.assertEqual(plan["exclusions"]["excluded_ranges"], [[21419, 21419], [53047, 53047], [862701, 862712]])
        for bad in (0, 21410, 53047, 862605, 862610, 999999):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pair.design(bad)

    def test_fresh_then_sealed_only(self):
        rows = pair.design(862701)["schedule"]
        for lane, (_, cli, _) in pair.PROFILES.items():
            first = pair.arguments(rows[0], lane, None, "out")
            self.assertEqual(first, ["--cycle", "out", 256, "--sensor-profile", cli,
                                     "--seed", 862701, "--lesson", "feeding"])
        for row in rows[1:]:
            args = pair.arguments(row, "v3", "source", "next")
            self.assertEqual(args, pair.arguments(row, "v1", "source", "next"))
            self.assertEqual(args[:3], ["--resume-cycle", "source", "next"])
            self.assertIn("--preserve-final-private-life", args)
            self.assertNotIn("--sensor-profile", args)
        self.assertEqual(pair.island_arguments("cp", 21419, "out"),
                         ["--checkpoint", "cp", "--founders", 4, "--natural-supplies", "--no-mutations",
                          "--ticks", 2400, "--seed", 21419, "--habitat", "island", "--out", "out"])
        with self.assertRaises(ValueError):
            pair.island_arguments("cp", 862701, "out")

    def test_paired_bits_with_separate_assets(self):
        a = dict(actor_sha256="weights", critic_sha256="value", asset_sha256="vision")
        b = dict(a, asset_sha256="motion")
        pair.check_founders({"v1": a, "v3": b})
        for bad in (a, dict(b, actor_sha256="other"), dict(b, critic_sha256="other")):
            with self.assertRaises(ValueError):
                pair.check_founders({"v1": a, "v3": bad})
        self.assertEqual(pair.changed(pair.f32([0.0, 2.0]), pair.f32([-0.0, 2.0])), 1)
        with self.assertRaises(ValueError):
            pair.f32([math.nan])

    def test_critic_moments_are_not_coefficients(self):
        actor = dict(weights=[0.0] * 32768, optimizer_step=1, source_foundation_digest=[8])
        value = dict(feature_count=2048, parameters=[0.0] * 6147, optimizer_step=1)
        receipt = dict(new_asset_digest="08", actor_optimizer_step=1, value_optimizer_step=1)
        with patch.object(pair, "read_json", side_effect=[actor, value, actor, value]):
            _, before = pair.weights(Path("."), receipt)
            value["parameters"][2049] = 1.0
            _, after = pair.weights(Path("."), receipt)
        self.assertEqual(pair.changed(before, after), 0)

    def test_preflight_requires_trainer_git_checkout(self):
        rev = "da" * 20
        source = Path("pinned")
        with patch.object(pair.subprocess, "run", return_value=Mock(stdout=rev + "\n", returncode=0)) as launch:
            self.assertEqual(pair.training_revision(source), rev)
            self.assertEqual(launch.call_args.kwargs["cwd"], source)
            for rc, stdout in [(128, rev), (0, "not-a-revision"), (0, "z" * 40)]:
                launch.return_value = Mock(stdout=stdout, returncode=rc)
                with self.assertRaisesRegex(ValueError, "Git checkout"):
                    pair.training_revision(source)

    def test_replay_revision_and_policy_must_match(self):
        for n in (40, 64):
            raw = varint(2) + varint(n) + b"e" * n + varint(300)
            self.assertEqual(replay_revision(raw, 300), "e" * n)
            for broken in (b"", raw[:-1], raw[:4], raw.replace(b"e", b"x"), varint(1) + raw[1:]):
                with self.assertRaises(ValueError):
                    replay_revision(broken, 300)
            with self.assertRaises(ValueError):
                replay_revision(raw, 2)

    def test_read_only_journal_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(pair.subprocess, "run") as launch:
            t = object.__new__(pair.Trial)
            t.live = False
            path = Path(temp) / "evidence.json"
            path.write_text('{"seed": 123}', encoding="utf-8")
            with self.assertRaises(ValueError):
                t.record(path, {"seed": 124})
            self.assertEqual(json.loads(path.read_bytes()), {"seed": 123})
            launch.assert_not_called()

    def test_dispatch_freezes_both_profiles_before_any_screen(self):
        # Exercise the orchestration without a binary or any fabricated
        # on-disk training evidence. The independent verifiers have separate tests.
        trial = Mock(root=Path("unused"), live=False, revision="d" * 40)
        trial.call.side_effect = lambda label, *args: Path(f"{label}.json")
        founders = [dict(actor_sha256="same", critic_sha256="same", asset_sha256=lane) for lane in pair.PROFILES]
        summary = dict(scene={}, replay={"trained": {}, "source_revision": trial.revision})

        def evidence(path):
            if "-island-" not in path.name:
                return {}
            lane, policy = path.name.split("-")[:2]
            checkpoint = trial.root / lane / f"policy-{policy}" / "Current.alife-checkpoint"
            return {"hardware": {"device": "mock"}, "checkpoint_path": str(checkpoint)}

        def checked(directory, lane, plan, row, checkpoint, *args):
            return {"path": str(checkpoint), "sha256": "pin"}

        with (patch.object(pair, "founder", side_effect=founders),
              patch.object(pair, "read_json", side_effect=evidence),
              patch.object(pair, "sha256", return_value="pin"),
              patch.object(pair, "audit_cycle", return_value=summary),
              patch.object(pair, "audit_checkpoint", side_effect=checked),
              patch.object(pair, "screen", return_value={})):
            pair.experiment(trial, pair.design(862701))
        calls = [call.args for call in trial.call.call_args_list]
        self.assertEqual(len({c[0] for c in calls}), len(calls))
        for flag, count in (("--initialize-founder", 2), ("--cycle", 2), ("--resume-cycle", 22),
                            ("--inspect-cycle", 24), ("--import-current", 4), ("--export-current-actor", 4)):
            self.assertEqual(sum(c[2] == flag for c in calls), count)
        self.assertTrue(all(c[1] != "generational_survivor_eval" for c in calls[:-8]))
        self.assertEqual([c[0] for c in calls[-8:]],
                         [f"{lane}-{i:02d}-island-{seed}" for i in (1, 11)
                          for lane in pair.PROFILES for seed in pair.DEV_SEEDS])
        for label, program, *args in calls[-8:]:
            self.assertEqual(program, pair.EVALUATOR)
            self.assertEqual(args[-1], trial.root / "island" / f"{label}.json")
            for arm in pair.PROFILES:
                self.assertFalse(args[-1].is_relative_to(trial.root / arm))


class FrozenScreens(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "training"
        self.output = self.root / "separate"
        self.revision = "e" * 40
        self.plan = pair.design(862741)
        self.prepare(self.archive, pair.PROGRAMS)
        self.write(self.archive / "plan.json", self.plan)
        self.checkpoint = self.archive / "v1/policy-01/Current.alife-checkpoint"
        self.snapshots = {"v1-01": {"path": str(self.checkpoint)}}
        self.write(self.archive / "frozen.json", self.snapshots)

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def prepare(self, folder, programs):
        (folder / "logs").mkdir(parents=True)
        (folder / "bin").mkdir()
        pins = {}
        for program in programs:
            file = folder / "bin" / f"{program}.exe"
            file.write_bytes(b"test pin only")
            pins[program] = pair.sha256(file)
        self.write(folder / "executables.json", pins)
        self.write(folder / "training-source.json", dict(revision=self.revision))

    def test_no_frozen_manifest_shortcut_or_write_on_partial_training(self):
        source = self.root / "source"
        source.mkdir()
        with patch.object(pair.subprocess, "run") as launch:
            with self.assertRaises(FileNotFoundError):
                pair.from_frozen(self.archive, self.output, source)
            self.assertFalse(self.output.exists())
            self.assertFalse((self.archive / "v1").exists())
            launch.assert_not_called()

    def test_separation_and_fresh_destination_before_dispatch(self):
        for destination in (self.archive, self.root, self.archive / "v3", self.root / "training/../training/bin"):
            with self.subTest(output=destination), self.assertRaisesRegex(ValueError, "overlaps"):
                pair.from_frozen(self.archive, destination)
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "new destination"):
            pair.from_frozen(self.archive, self.output, self.root / "source")

    def test_exact_original_guard_is_the_only_tolerated_failed_command(self):
        label = "v1-01-island-21419"
        base = self.archive / "logs" / label
        exe = self.archive / "bin" / f"{pair.EVALUATOR}.exe"
        args = pair.island_arguments(self.checkpoint, 21419, self.checkpoint.parent / "island-21419.json")
        base.with_suffix(".out").write_bytes(b"")
        base.with_suffix(".err").write_text(pair.OVERLAP_ERROR + "\n", encoding="utf-8")
        log = dict(command=[str(exe), *map(str, args)], env=pair.ENV, exit=1, sha256=pair.sha256(exe),
                   stdout=pair.sha256(base.with_suffix(".out")), stderr=pair.sha256(base.with_suffix(".err")))

        def verify():
            self.write(base.with_suffix(".json"), log)
            pair.verify_unscreened(pair.Trial(self.archive, None), self.snapshots)

        with patch.object(pair.subprocess, "run") as launch:
            verify()
            log["exit"] = 0
            with self.assertRaises(ValueError):
                verify()
            log["exit"] = 1
            base.with_suffix(".err").write_text("post-dispatch error", encoding="utf-8")
            log["stderr"] = pair.sha256(base.with_suffix(".err"))
            with self.assertRaisesRegex(ValueError, "before execution"):
                verify()
            launch.assert_not_called()

    def test_read_only_audit_binds_the_source_commands_and_exact_evaluator(self):
        frozen = pair.Trial(self.archive, None)
        self.prepare(self.output, [pair.EVALUATOR])
        self.write(self.output / "screen-inputs.json", dict(archive=str(self.archive), files=frozen.files))
        with patch.object(pair.subprocess, "run") as launch:
            audit = pair.Trial(self.output, None, frozen=frozen)
            self.assertEqual(set(audit.pins), {pair.EVALUATOR})
            self.write(self.output / "training-source.json", {"revision": "a" * 40})
            with self.assertRaisesRegex(ValueError, "differs from training"):
                pair.Trial(self.output, None, frozen=frozen)
            self.write(self.output / "training-source.json", {"revision": self.revision})
            exe = self.output / "bin" / f"{pair.EVALUATOR}.exe"
            exe.write_bytes(b"replacement")
            self.write(self.output / "executables.json", {pair.EVALUATOR: pair.sha256(exe)})
            with self.assertRaisesRegex(ValueError, "differs from training"):
                pair.Trial(self.output, None, frozen=frozen)
            launch.assert_not_called()

    def test_screen_reuses_the_verified_pair_without_launching_a_trainer(self):
        source = self.root / "source"
        source.mkdir()
        frozen = pair.Trial(self.archive, None)
        target = Mock(root=self.output, live=True)
        snapshots = {f"{lane}-{i:02d}": {"path": str(self.archive / lane / f"policy-{i:02d}" / "Current.alife-checkpoint"),
                                         "sha256": "pin"}
                     for i in self.plan["snapshots"] for lane in pair.PROFILES}
        target.call.side_effect = lambda label, *args: Path(f"{label}.json")

        def read(path):
            if path.name == "plan.json":
                return self.plan
            return {"hardware": {"device": "mock"}, "checkpoint_path": snapshots[path.name[:5]]["path"]}

        with (patch.object(pair, "Trial", side_effect=[frozen, target]) as sessions,
              patch.object(pair, "training_evidence", return_value=([], snapshots)) as validate,
              patch.object(pair, "read_json", side_effect=read),
              patch.object(pair, "sha256", return_value="pin"),
              patch.object(pair, "screen", return_value={})):
            pair.from_frozen(self.archive, self.output, source)
        validate.assert_called_once_with(frozen, self.plan)
        self.assertFalse(frozen.live)
        sessions.assert_called_with(self.output, self.archive / "bin", source, frozen=frozen)
        self.assertEqual(len(target.call.call_args_list), 8)
        for call in target.call.call_args_list:
            label, program, *args = call.args
            self.assertEqual(program, pair.EVALUATOR)
            self.assertEqual(args[-1], self.output / "island" / f"{label}.json")
            self.assertEqual(str(args[1]), snapshots[label[:5]]["path"])
        self.assertEqual({c.args[0] for c in target.call.call_args_list},
                         {f"{tag}-island-{seed}" for tag in snapshots for seed in (21419, 53047)})

    def test_screen_rejects_dirty_sources_and_overrides(self):
        with patch.object(pair.subprocess, "run", side_effect=[Mock(returncode=0, stdout=self.revision),
                                                               Mock(returncode=0, stdout=b" M src/lib.rs")]):
            with self.assertRaisesRegex(ValueError, "clean training checkout"):
                pair.training_revision(self.root, clean=True)
        for opts in (["screen"], ["screen", "--bin-dir", "x"], ["screen", "--first-seed", "12"],
                     ["audit", "--source", "x"], ["run", "--bin-dir", "x"], ["audit", "--first-seed", "12"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pair.main([*opts, "--frozen", str(self.archive), "--output", str(self.output)])


def receipt(*, demonstrator=False, temperature=1.0):
    """Small wire-format fixture with two candidates, no actual training."""
    frame = [997, 998, 999, 1000]
    features = [0.0] * 24
    candidates = [dict(candidate_index=i, action_id=action, features=features) for i, action in enumerate((101, EAT))]
    base = dict(organism_id=1, tick=7, base_digest=[4], candidates=candidates)
    ev = dict(frame_digest=frame, base_digest=[4], dispatch_generation=3, candidate_index=0, action_id=101, logit=1.0)
    obj = dict(header=dict(abi_version=6), pre_action=dict(perception=dict(frame_digest=frame, base=base)),
               decision=dict(evidence=dict(NeuralClosedLoopGpu=ev)))
    body = json.dumps(obj, separators=(",", ":")).encode()
    def numbers(*values):
        return b"".join(map(varint, values))

    lp = -math.log1p(math.exp(-1.0 / temperature))
    return (numbers(1, 7, 3, *frame, 1, 12, 0) + struct.pack("<f", temperature) + numbers(int(demonstrator), 2)
            + struct.pack("<ff", 1.0, 0.0) + numbers(48) + bytes(48 * 4)
            + numbers(24, 3, 1, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, *([65535] * 5))
            + struct.pack("<7f", lp, *([0.0] * 6)) + numbers(0, 1) + struct.pack("<ff", lp, lp)
            + numbers(len(body)) + body)


class SealedEvidence(unittest.TestCase):
    def test_sampling_and_framing(self):
        for temperature in (1.0, 2.5):
            _, temp, ranked, probabilities, mask = decode(receipt(temperature=temperature))
            self.assertEqual((temp, ranked, mask), (temperature, [0, 1], 0))
            self.assertAlmostEqual(probabilities[1], 1 / (1 + math.exp(1 / temperature)))
        for bad in (receipt(demonstrator=True), receipt()[:-2], receipt().replace(b'"logit":1.0', b'"logit":0.5')):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_concurrent_attempt_requires_own_execution_and_real_benefit(self):
        def physiology(energy, injury=0):
            return dict(body=dict(energy=energy, health=1, injury=injury),
                        homeostasis=dict(drives=dict(pain=0, hunger=.3)))

        eat = dict(channel="Manipulation", primitive=EAT, target=dict(entity=2))
        execution = dict(primitive=EAT, command_target=2, succeeded=True, body_inputs=dict(nutrition=.3))
        contact = dict(channel="Manipulation", physical=dict(target_entity=2, contact="Consumed"), execution_evidence=execution)
        measured = dict(before=physiology(.4), after=physiology(.5))
        outcome = dict(success=False, measured_physiology=measured, joint=dict(channel_outcomes=[contact]))
        decision = dict(selected_action=dict(action_id=101), selected_bundle=dict(channels=[dict(primitive=101), eat]))
        sample = dict(header=dict(world_tick=8), decision=decision, outcome=outcome)
        event = next(interactions(sample, 8, False, 2))
        self.assertTrue(event["nourished"])
        self.assertFalse(event["trained"])
        counts = dict(unclassified_commands=0, trained_commands=0, bootstrap_commands=1)
        targets = [dict(target_entity=2, counts=counts)]
        native = dict(manifest_complete=True, cycle_completed=True, records=9, consumed_events=1,
                      eat_targeting=dict(representative_only_records=0, selected_commands_by_target=targets))
        check_native(native, [event], 9)
        with self.assertRaises(ValueError):
            check_native(native, [dict(event, trained=True)], 9)
        for effect in (physiology(.4), physiology(.5, .1)):
            measured["after"] = effect
            self.assertFalse(next(interactions(sample, 8, True, 2))["nourished"])
        measured["after"] = physiology(.5)
        self.assertFalse(next(interactions(sample, 8, True, 99))["nourished"])
        execution["succeeded"] = False
        self.assertFalse(next(interactions(sample, 8, True, 2))["consumed"])
        execution["command_target"] = 3
        with self.assertRaises(ValueError):
            list(interactions(sample, 8, True, 2))


if __name__ == "__main__":
    unittest.main()
