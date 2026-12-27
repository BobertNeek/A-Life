"""Test World Epoch inventory and failure handling without starting a GPU."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_world_epoch as epoch


class EpochTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_only_matched_arms_share_the_completed_hold(self):
        epoch.verify_protocol(dict(schema="qualia.world_epoch.run.v1"), "ordinary")
        for arm in ("matched-control", "rest-onset-v1"):
            record = dict(schema="qualia.world_epoch.run.v2", protocol=arm, hold_completed=True)
            epoch.verify_protocol(record, arm)
            with self.assertRaises(ValueError):
                epoch.verify_protocol(record, "ordinary")
            with self.assertRaises(ValueError):
                epoch.verify_protocol(record, "rest-onset-v1" if arm == "matched-control" else "matched-control")
            for override in [dict(hold_completed=False), dict(hold_completed=None),
                             dict(protocol=None), dict(schema="qualia.world_epoch.run.v1")]:
                with self.assertRaises(ValueError):
                    epoch.verify_protocol({**record, **override}, arm)

    def test_terminal_snapshot_must_reopen_with_the_same_receipt(self):
        path = self.root / "receipt.json"
        epoch.write(path, {"snapshot_reopened": True, "tick": 15})
        with patch.object(subprocess, "check_output", return_value=path.read_bytes()) as loader:
            epoch.reopen("world_epoch", self.root, {}, 0)
        self.assertEqual(loader.call_args.args[0], ["world_epoch", "verify", self.root])
        with patch.object(subprocess, "check_output", return_value=b'{"snapshot_reopened":true,"tick":14}'):
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                epoch.reopen("world_epoch", self.root, {}, 0)

    def test_recovery_cannot_change_the_sleep_arm_at_tick_zero(self):
        binary = self.root / "world_epoch"
        binary.write_bytes(b"test only")
        failed = self.root / "failed"
        args = ["world_epoch", "--binary", str(binary), "--output", str(failed),
                "--seeds", "41", "--sleep-arm", "rest-onset-v1"]
        with patch("sys.argv", args), patch("builtins.print"), patch.object(
            subprocess, "run", side_effect=subprocess.CalledProcessError(1, "test")
        ) as invoke:
            self.assertEqual(epoch.main(), 1)
            self.assertEqual(invoke.call_args.args[0][-2:], ["--sleep-arm", "rest-onset-v1"])
        self.assertEqual(epoch.read(failed / "cohort.json")["protocol"], "rest-onset-v1")
        with patch("sys.argv", [*args[:4], str(self.root / "retry"), "--recover", str(failed)]), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            epoch.main()
        self.assertFalse((self.root / "retry").exists())

    def test_reclamation_is_explicit_and_does_not_change_the_sleep_arm_or_schedule(self):
        binary = self.root / "world_epoch"
        binary.write_bytes(b"test only")
        for reclaim in (False, True):
            destination = self.root / f"cohort-{reclaim}"
            args = ["run_world_epoch", "--binary", str(binary), "--output", str(destination),
                    "--seeds", "41", "--every", "1200", "--until", "5400", "--sleep-arm", "matched-control"]
            extra = ["--reclaim-work"] if reclaim else []
            with patch("sys.argv", args + extra), patch("builtins.print"), patch.object(
                subprocess, "run", side_effect=subprocess.CalledProcessError(1, "test")
            ) as invoke:
                self.assertEqual(epoch.main(), 1)
                expected = [str(binary.resolve()), "new", "41", str(destination.resolve() / "seed-41"),
                            "5400", "1200", "--sleep-arm", "matched-control", *extra]
                self.assertEqual(invoke.call_args.args[0], expected)
                self.assertEqual(epoch.read(destination / "plan.json")["commands"]["41"], expected)

    def test_batch_records_all_failures_and_never_reuses_output(self):
        binary = self.root / "world_epoch"
        binary.write_bytes(b"test only")
        destination = self.root / "cohort"
        args = ["run_world_epoch", "--binary", str(binary), "--output", str(destination)]
        with patch("sys.argv", args), patch("builtins.print"), patch.object(
            subprocess, "run", side_effect=subprocess.CalledProcessError(1, "test")
        ) as invoke:
            self.assertEqual(epoch.main(), 1)
            self.assertEqual(invoke.call_count, 3)
            with self.assertRaises(FileExistsError):
                epoch.main()
            self.assertEqual(invoke.call_count, 3)
        worlds = epoch.read(destination / "cohort.json")["worlds"]
        self.assertEqual(list(worlds), ["21419", "53047", "240910"])
        self.assertTrue(all(w["status"] == "failed" for w in worlds.values()))

    def test_unhatched_losses_and_old_deaths_are_not_births_or_new_retirements(self):
        root = self.root
        checkpoint = root / "00018000"
        (checkpoint / "assets").mkdir(parents=True)
        (checkpoint / "save.json").touch()
        run = dict(schema="qualia.world_epoch.run.v1", seed=41, start_tick=12000, until_tick=18000, selection="CertifiedStandard2048",
                   activity_policy="production_v2", authority="Gameplay", organ_aging=True,
                   spontaneous_mutations=True, teacher=False, player_input=False, promotion=False,
                   benchmark_score=None, archive="work/.active.lineage", hatch_limit=24, island="nursery-grove-v5")
        result = dict(seed=41, tick=18000, alive=3, deaths=2, hatches=1, eggs=3, eggs_laid=5,
                      unhatched_losses=1, candidates=[2], extinct=False)
        lives = {str(i): {"id": i, "death_tick": death}
                 for i, death in enumerate([6000, None, 15000, None, None], 1)}
        epoch.write(root / "run.json", run)
        epoch.write(root / "result.json", result)
        epoch.write(root / "archive.json", dict(verified_deaths=1, admissions={str(i): "" for i in range(2, 6)}))
        epoch.write(checkpoint / "receipt.json", dict(summary=result, snapshot_reopened=True,
                                                       exact_residents=3, archive_manifests_this_run=5))
        epoch.write(checkpoint / "observations.json", dict(seed=41, tick=18000, lives=lives))
        epoch.write(checkpoint / "candidates.json", dict(seed=41, tick=18000, living_adults=[{"organism_id": 2}],
                                                          promotion_performed=False, review_only=True))
        self.assertEqual(epoch.verify(root, 41, 18000)["status"], "observed")
        for invalid in (dict(spontaneous_mutations=False), dict(teacher=True), dict(authority="Training"),
                        dict(hatch_limit=48), dict(island="different")):
            (root / "run.json").write_text(json.dumps({**run, **invalid}), encoding="utf-8")
            with self.assertRaises(ValueError):
                epoch.verify(root, 41, 18000)
        (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
        lives["2"]["death_tick"], lives["3"]["death_tick"] = 15000, None
        (checkpoint / "observations.json").write_text(json.dumps(dict(seed=41, tick=18000, lives=lives)), encoding="utf-8")
        with self.assertRaises(ValueError):
            epoch.verify(root, 41, 18000)

    def test_recovery_restarts_seed_zero_boundary_and_resumes_only_verified_milestones(self):
        root = self.root
        directory = root / "seed-41"
        directory.mkdir()
        epoch.write(root / "plan.json", {"commands": {"41": ["world_epoch", "new", "41"]}})
        for name in ("00000000", ".00006000.partial", "work"):
            (directory / name).mkdir()
            epoch.write(directory / name / "receipt.json", {"snapshot_reopened": True})
        self.assertEqual(epoch.recovery_input(root, 41, 18000), ["new", "41"])
        snapshot = directory / "00003000"
        snapshot.mkdir()
        receipt = dict(snapshot_reopened=True, summary=dict(seed=41, tick=3000, extinct=False))
        epoch.write(snapshot / "receipt.json", receipt)
        expected = ["resume", str(snapshot.resolve())]
        self.assertEqual(epoch.recovery_input(root, 41, 18000), expected)
        # If the resumed process failed before its next checkpoint, continue
        # from the original source again, never a fresh juvenile world.
        retry = root / "retry"
        retry.mkdir()
        epoch.write(retry / "plan.json", {"commands": {"41": ["world_epoch", *expected]}})
        self.assertEqual(epoch.recovery_input(retry, 41, 18000), expected)
        with self.assertRaises(ValueError):
            epoch.recovery_input(root, 41, 3000)
        receipt["summary"]["seed"] = 42
        (snapshot / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaises(ValueError):
            epoch.recovery_input(root, 41, 18000)


if __name__ == "__main__":
    unittest.main()
