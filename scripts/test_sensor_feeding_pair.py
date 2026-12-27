"""Host-only checks. No native binaries, private seeds, graphics or training."""

import contextlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import run_sensor_feeding_pair as pair
from sensor_feeding_replay import EAT, check_native, decode, interactions, replay_revision, varint


class MatchedPlan(unittest.TestCase):
    def test_native_replays_require_the_standard_library_zstd_reader(self):
        with patch.object(pair, "sys", version_info=(3, 13)), patch.object(pair, "training_evidence") as read:
            for mode in ("run", "screen", "resume", "audit"):
                with self.subTest(mode=mode), contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        pair.main([mode])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("Python 3.14", stderr.getvalue())
            read.assert_not_called()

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


class FrozenStudy(unittest.TestCase):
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


class FrozenScreens(FrozenStudy):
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
                     ["resume", "--source", "x"], ["resume", "--interruption", "guard"],
                     ["resume", "--source", "x", "--interruption", "guard", "--first-seed", "42"],
                     ["screen", "--source", "x", "--interruption", "guard"],
                     ["audit", "--source", "x"], ["run", "--bin-dir", "x"], ["audit", "--first-seed", "12"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pair.main([*opts, "--frozen", str(self.archive), "--output", str(self.output)])


class GuardedRecovery(FrozenStudy):
    """Drive the real CLI, evidence reader, command journal and Island scorer with a fake subprocess."""

    first = "v1-01-island-21419"
    stop = "v1-01-island-53047"

    def setUp(self):
        super().setUp()
        self.source = self.root / "source"
        self.source.mkdir()
        self.guard = self.root / "screen.run.json"
        self.prepare(self.output, [pair.EVALUATOR])
        (self.output / "island").mkdir()
        self.snapshots = {}
        for i in self.plan["snapshots"]:
            for lane, profile in pair.PROFILES.items():
                tag = f"{lane}-{i:02d}"
                cp = self.archive / lane / f"policy-{i:02d}" / "Current.alife-checkpoint"
                cp.parent.mkdir(parents=True)
                cp.write_bytes(tag.encode())
                self.snapshots[tag] = dict(path=str(cp), sha256=pair.sha256(cp), policy=i, profile=profile[0])
        self.write(self.archive / "frozen.json", self.snapshots)
        frozen = pair.Trial(self.archive, None)
        self.evidence(frozen, self.plan)
        self.write(self.output / "screen-inputs.json", dict(archive=str(self.archive), files=frozen.files))
        # This suite replaces training_evidence, including the native Zstandard reader.
        # Isolate the CLI version check here so 3.13 can exercise recovery as well.
        self.enterContext(patch.object(pair, "sys", version_info=(3, 14)))
        self.enterContext(patch.object(pair, "require_lab_output"))
        self.revision_check = self.enterContext(patch.object(pair, "training_revision", return_value=self.revision))
        self.replay = self.enterContext(patch.object(pair, "training_evidence", side_effect=self.evidence))
        self.enterContext(patch.object(pair.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.launch = self.enterContext(patch.object(pair.subprocess, "run", side_effect=self.evaluate))
        trial = pair.Trial(self.output, None, self.source, frozen=frozen)
        trial.live = True
        self.fail = False
        trial.call(self.first, pair.EVALUATOR, *pair.island_arguments(self.checkpoint, 21419, self.report(self.first)))
        self.fail = True
        with self.assertRaisesRegex(ValueError, "failed or changed"):
            trial.call(self.stop, pair.EVALUATOR, *pair.island_arguments(self.checkpoint, 53047, self.report(self.stop)))
        self.fail = False
        self.launch.reset_mock()
        self.receipt(self.guard)

    def evidence(self, trial, plan):
        self.assertFalse(trial.live)
        trial.record(self.archive / "plan.json", plan)
        trial.record(self.archive / "frozen.json", self.snapshots)
        return [], self.snapshots

    def report(self, label):
        return self.output / "island" / f"{label}.json"

    def log(self, label, suffix="json"):
        return self.output / "logs" / f"{label}.{suffix}"

    def evaluate(self, cmd, *, cwd, env, stdout, **kwargs):
        self.assertEqual(Path(cmd[0]), self.output / "bin" / f"{pair.EVALUATOR}.exe")
        self.assertEqual(cwd, self.source)
        self.assertEqual({k: env[k] for k in pair.ENV}, pair.ENV)
        if self.fail:
            return Mock(returncode=1)
        path = Path(cmd[-1])
        cp = self.snapshots[path.name[:5]]
        seed = int(cmd[cmd.index("--seed") + 1])
        self.assertEqual(cmd[1:], list(map(str, pair.island_arguments(cp["path"], seed, path))))
        life = dict(generation=1, meals=0, alive=True, ate_after_sleep=False, premature_reproductive_drive=False,
                    eat_failure_counts={}, failed_eat_attempts=0, eat_pickups=0, hungry_ticks_with_reachable_food=1)
        report = dict(schema="alife.generational_survivor_graduation.v1", schema_version=1, seed=seed,
                      policy_version=cp["policy"], checkpoint_path=cp["path"], checkpoint_sha256=cp["sha256"],
                      sensor_profile=cp["profile"], eat_interaction_protocol=pair.EAT_INTERACTION_PROTOCOL,
                      hardware={"device": "fixture"}, execution_backend="gpu_authoritative", runtime_errors=[],
                      habitat="island", founders_requested=4, adult_founders=False, natural_supplies=True,
                      mutations_disabled=True, ticks_requested=2400, ticks_executed=2400, extinct_at_tick=None,
                      ecology=dict(initial_edible_foods=476, island_supplies=dict(food_replenishments=0, toy_replenishments=0)),
                      individuals={i: life for i in range(4)}, survival_and_physiology=dict(meals_eaten=0, action_counts={}),
                      generations=dict(by_generation=[], gen2_born=0, gen3_born=0, alive_at_end=4))
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as target:
            target.write(json.dumps(report, indent=2).encode())
        stdout.write(path.read_bytes())
        return Mock(returncode=0)

    def receipt(self, path, previous=None, end=None):
        begin = pair.read_json(previous)["end_ns"] + 1 if previous else time.time_ns() - 60_000_000_000
        end = end or time.time_ns() + 60_000_000_000
        cmd = ["python.exe", "-B", "scripts/run_sensor_feeding_pair.py", "resume" if previous else "screen",
               "--frozen", str(self.archive), "--output", str(self.output), "--source", str(self.source)]
        if previous:
            cmd += ["--interruption", str(previous)]
        self.write(path, dict(cmd=cmd, directory=str(self.root), pending_ns=begin, begin_ns=begin,
                              end_ns=end, elapsed_seconds=(end - begin) / 1e9, pid=50, exit_code=75))

    def invoke(self, mode="audit", guard=None):
        args = [mode, "--frozen", str(self.archive), "--output", str(self.output)]
        if mode in ("screen", "resume"):
            args += ["--source", str(self.source)]
        if guard:
            args += ["--interruption", str(guard)]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            pair.main(args)
        return output.getvalue()

    def state(self):
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.root.rglob("*") if p.is_file()}

    def test_uninterrupted_detached_screen_keeps_original_summary_and_audit(self):
        self.output = self.root / "fresh"
        self.invoke("screen")
        self.assertEqual(self.launch.call_count, 8)
        self.launch.reset_mock()
        summary = pair.read_json(self.output / "results.json")
        self.assertEqual(set(summary), {"training", "public_screens", "hardware", "scope"})
        self.assertFalse((self.output / "interruptions").exists())
        self.invoke()
        self.launch.assert_not_called()

    def test_prefix_preflight_seven_dispatches_then_independent_audit(self):
        original = self.state()
        self.assertIn("Verified 1 completed", self.invoke(guard=self.guard))
        self.launch.assert_not_called()
        self.revision_check.assert_not_called()
        self.assertEqual(original, self.state())
        self.invoke("resume", self.guard)
        self.assertEqual(self.replay.call_count, 2)
        self.revision_check.assert_called_once_with(self.source, clean=True)
        actual = [Path(call.args[0][-1]).stem for call in self.launch.call_args_list]
        expected = [f"{tag}-island-{seed}" for tag in self.snapshots for seed in pair.DEV_SEEDS]
        self.assertEqual(actual, [self.stop + "-attempt-02", *expected[2:]])
        state = self.state()
        self.assertEqual(original, {path: state[path] for path in original})
        summary = pair.read_json(self.output / "results.json")
        self.assertEqual(list(summary["interruptions"]), [self.stop])
        self.assertEqual(len(summary["screen_commands"]), 8)
        self.assertEqual(summary["public_screens"]["v1-01"][1]["attempt"], actual[0])
        self.guard.unlink()  # Offline audit uses the preserved receipt, never the original host.
        self.launch.reset_mock()
        self.revision_check.reset_mock()
        state = self.state()
        self.invoke()
        self.assertEqual(state, self.state())
        self.launch.assert_not_called()
        self.revision_check.assert_not_called()

    def test_missing_and_truncated_writes_require_a_matching_foreground_stop(self):
        command = self.log(self.stop)
        prefix = command.read_bytes()[:90]
        for suffix in ("json", "out", "err"):
            self.log(self.stop, suffix).unlink()
        with self.assertRaises(ValueError):
            self.invoke()
        self.invoke(guard=self.guard)
        command.write_bytes(prefix)
        self.report(self.stop).write_bytes(self.report(self.first).read_bytes()[:50])
        self.invoke(guard=self.guard)
        self.launch.assert_not_called()
        self.invoke("resume", self.guard)
        self.assertEqual(command.read_bytes(), prefix)
        self.invoke()

    def test_truncated_success_duplicate_exit_or_diagnostics_are_not_guard_stops(self):
        log = self.log(self.stop)
        original = log.read_bytes()
        for data in (original.replace(b'"exit": 1', b'"exit": 0').split(b'"stdout"')[0],
                     original.replace(b'"exit": 1', b'"exit": 0, "exit": 1'), b'{"wrong": '):
            log.write_bytes(data)
            with self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
        log.write_bytes(original)
        self.log(self.stop, "err").write_bytes(b"adapter error")
        with self.assertRaisesRegex(ValueError, "diagnostics"):
            self.invoke("resume", self.guard)
        self.launch.assert_not_called()

    def test_interruption_after_all_eight_never_reruns_or_overwrites_a_summary(self):
        self.receipt(self.guard, end=time.time_ns())
        self.invoke("resume", self.guard)
        summary = self.output / "results.json"
        original = summary.read_bytes()
        self.launch.reset_mock()
        late = self.root / "publish.run.json"
        self.receipt(late, previous=self.guard)
        summary.unlink()
        with self.assertRaises(FileNotFoundError):
            self.invoke()
        with self.assertRaises(ValueError):
            self.invoke("resume", self.guard)
        self.invoke("resume", late)
        self.assertEqual(summary.read_bytes(), original)
        self.invoke("resume", late)
        changed = pair.read_json(summary)
        changed["public_screens"]["v1-01"][0]["meals"] = False  # False compares equal to 0 in Python.
        self.write(summary, changed)
        for mode, guard in (("audit", None), ("resume", late)):
            with self.assertRaisesRegex(ValueError, "archived evidence changed"):
                self.invoke(mode, guard)
        self.assertIs(pair.read_json(summary)["public_screens"]["v1-01"][0]["meals"], False)
        self.launch.assert_not_called()

    def test_broken_success_and_unknown_outputs_never_trigger_retries(self):
        bad = self.log(self.stop)
        original = bad.read_bytes()
        for name, data in (("exit", 0), ("env", {}), ("command", []), ("stdout", "0" * 64)):
            self.write(bad, dict(json.loads(original), **{name: data}))
            with self.subTest(field=name), self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
        bad.write_bytes(original)
        for path, data in ((self.output / "extra.txt", b""), (self.log("v3-01-island-21419"), b""),
                           (self.report(self.stop), self.report(self.first).read_bytes()),
                           (self.output / "results.json", b"{}")):
            path.write_bytes(data)
            with self.subTest(file=path), self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
            path.unlink()
        self.log(self.first, "out").write_bytes(b"")
        with self.assertRaises(ValueError):
            self.invoke("resume", self.guard)
        self.assertFalse((self.output / "interruptions").exists())
        self.launch.assert_not_called()

    def test_reject_bad_schema_and_provenance_even_when_log_hashes_match(self):
        path = self.report(self.first)
        data = pair.read_json(path)
        log = self.log(self.first)
        for key, value in (("schema_version", True), ("schema", "wrong"), ("seed", 53047), ("policy_version", 11),
                           ("checkpoint_sha256", "0" * 64), ("execution_backend", "cpu"), ("sensor_profile", "v3")):
            self.write(path, dict(data, **{key: value}))
            self.log(self.first, "out").write_bytes(path.read_bytes())
            self.write(log, dict(pair.read_json(log), stdout=pair.sha256(path)))
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
        self.launch.assert_not_called()

    def test_unrelated_or_stale_guard_source_and_input_changes_block_resume(self):
        raw = pair.read_json(self.guard)
        for change in (dict(exit_code=1), dict(cmd=raw["cmd"][:-1] + [str(self.archive)]),
                       dict(cmd=raw["cmd"] + ["--first-seed", "11"]),
                       dict(begin_ns=1, pending_ns=1, end_ns=100, elapsed_seconds=0)):
            self.write(self.guard, dict(raw, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
        self.write(self.guard, raw)
        self.revision_check.return_value = "f" * 40
        with self.assertRaisesRegex(ValueError, "source does not match"):
            self.invoke("resume", self.guard)
        self.revision_check.return_value = self.revision
        for path in (self.output / "screen-inputs.json", self.output / "bin" / f"{pair.EVALUATOR}.exe",
                     self.archive / "frozen.json", self.checkpoint, Path(self.snapshots["v3-11"]["path"])):
            saved = path.read_bytes()
            path.write_bytes(b"{}")
            with self.subTest(pin=path), self.assertRaises(ValueError):
                self.invoke("resume", self.guard)
            path.write_bytes(saved)
        self.launch.assert_not_called()

    def test_reject_aliases_instead_of_following_them(self):
        alias = self.root / "other"
        for path in (self.log(self.first), self.checkpoint, self.guard):
            alias.hardlink_to(path)
            with self.subTest(file=path), self.assertRaisesRegex(ValueError, "alias"):
                self.invoke("resume", self.guard)
            alias.unlink()
        with self.assertRaisesRegex(ValueError, "traversal"):
            pair.plain_path(self.output / "logs/../island")
        self.launch.assert_not_called()

    def test_second_interruption_and_tamper_detection(self):
        self.receipt(self.guard, end=time.time_ns())
        self.fail = True
        with self.assertRaisesRegex(ValueError, "failed or changed"):
            self.invoke("resume", self.guard)
        self.fail = False
        second = self.root / "resume.run.json"
        self.receipt(second, previous=self.guard)
        self.launch.reset_mock()
        with self.assertRaises(ValueError):
            self.invoke("resume", self.guard)
        self.launch.assert_not_called()
        self.invoke("resume", second)
        self.assertEqual(Path(self.launch.call_args_list[0].args[0][-1]).stem, self.stop + "-attempt-03")
        self.launch.reset_mock()
        self.invoke()
        for path in (self.output / "results.json", self.output / "interruptions" / f"{self.stop}.json",
                     self.log(self.first), self.log(self.stop), self.log(self.stop + "-attempt-03")):
            saved = path.read_bytes()
            self.write(path, dict(json.loads(saved), extra=1))
            with self.subTest(file=path), self.assertRaises(ValueError):
                self.invoke()
            path.write_bytes(saved)
        self.launch.assert_not_called()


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
