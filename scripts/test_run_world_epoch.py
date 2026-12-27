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

    def test_run_record_supports_both_layouts_and_rejects_disagreement(self):
        snapshot = self.root / "detached"
        snapshot.mkdir()
        epoch.write(snapshot / "run.json", {"seed": 41})
        self.assertEqual(epoch.snapshot_run(snapshot), {"seed": 41})
        epoch.write(self.root / "run.json", {"seed": 42})
        with self.assertRaisesRegex(ValueError, "disagree"):
            epoch.snapshot_run(snapshot)
        (snapshot / "run.json").unlink()
        self.assertEqual(epoch.snapshot_run(snapshot), {"seed": 42})

    def test_same_seed_run_swaps_and_incomplete_bindings_are_rejected(self):
        run = dict(schema="qualia.world_epoch.run.v2", seed=41, until_tick=100, start_tick=30,
                   continuation_of=dict(snapshot="unavailable", receipt_blake3="c"*64),
                   protocol="matched-control", hold_completed=True, snapshot_schema=epoch.BOUND)
        receipt = dict(schema=epoch.BOUND, run_blake3="a"*64, save_blake3="b"*64, summary=dict(seed=41, tick=50),
                       exact_residents=1, archive_manifests_this_run=3)
        execution = dict(protocol="matched-control", hold_completed=True, start_tick=30,
                         continuation_receipt_blake3="c"*64, run_blake3="a"*64, save_blake3="b"*64)
        observed = dict(seed=41, tick=50, execution=execution,
                        lives={str(i): {"death_tick": t} for i, t in enumerate([10, 30, 31, None])})
        self.assertEqual(epoch.verify_publication(run, receipt, observed)["deaths_this_run"], 1)
        ordinary = dict(run, protocol="ordinary", hold_completed=False, schema="qualia.world_epoch.run.v1")
        with self.assertRaises(ValueError):
            epoch.verify_publication(ordinary, dict(receipt, run_blake3="d"*64), observed)
        for change in (dict(protocol="rest-onset-v1"), dict(hold_completed=1), dict(start_tick=29),
                       dict(continuation_receipt_blake3="f"*64), dict(run_blake3="e"*64), dict(save_blake3="e"*64)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                epoch.verify_publication(run, receipt, dict(observed, execution={**execution, **change}))
        for doc, key in ((run, "snapshot_schema"), (observed, "execution"), (execution, "continuation_receipt_blake3")):
            with self.subTest(key=key), patch.dict(doc), self.assertRaises(ValueError):
                del doc[key]
                epoch.verify_publication(run, receipt, observed)
        receipt.update(schema=epoch.LEGACY)
        with self.assertRaises(ValueError):
            epoch.verify_publication(run, receipt, observed)
        del run["snapshot_schema"]
        with self.assertRaises(ValueError):
            epoch.verify_publication(run, receipt, dict(observed, execution=None))
        del observed["execution"]
        self.assertEqual(epoch.verify_publication(run, receipt, observed)["protocol_evidence"], "legacy-declaration")

    def test_legacy_inventory_at_opening_extinction_and_terminal_boundary(self):
        run = dict(schema="qualia.world_epoch.run.v1", seed=21419, until_tick=72000, start_tick=0, continuation_of=None)
        for tick, living, deaths in ((0, 4, 0), (8, 0, 4), (72000, 24, 24)):
            lives = {str(i): {"death_tick": None if i < living else tick} for i in range(living + deaths)}
            observations = dict(seed=21419, tick=tick, lives=lives)
            receipt = dict(schema=epoch.LEGACY, summary=dict(seed=21419, tick=tick), exact_residents=living,
                           archive_manifests_this_run=living + 2 * deaths)
            self.assertEqual(epoch.verify_publication(run, receipt, observations)["deaths_this_run"], deaths)
            receipt["archive_manifests_this_run"] = living if deaths else 0
            with self.assertRaisesRegex(ValueError, "inventory"):
                epoch.verify_publication(run, receipt, observations)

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

    def resumed_segment(self, *, bound=False):
        root = self.root
        checkpoint = root / "00018000"
        (checkpoint / "assets").mkdir(parents=True)
        (checkpoint / "save.json").touch()
        run = dict(schema="qualia.world_epoch.run.v1", seed=41, start_tick=12000, until_tick=18000,
                   selection="CertifiedStandard2048",
                   continuation_of=dict(snapshot="unavailable", receipt_blake3="c"*64),
                   activity_policy="production_v2", authority="Gameplay", organ_aging=True,
                   spontaneous_mutations=True, teacher=False, player_input=False, promotion=False,
                   benchmark_score=None, archive="work/.active.lineage", hatch_limit=24, island="nursery-grove-v5")
        result = dict(seed=41, tick=18000, alive=3, deaths=2, hatches=1, eggs=3, eggs_laid=5,
                      unhatched_losses=1, candidates=[2], extinct=False)
        lives = {str(i): dict(id=i, birth_tick=12001 if i == 5 else 0, death_tick=death, birth_manifest=str(i)*64)
                 for i, death in enumerate([6000, None, 15000, None, None], 1)}
        archive = dict(start_tick=12000, verified_deaths=1, admissions={"2": "a"*64, "3": "b"*64,
                                                                       "4": "c"*64, "5": "5"*64})
        receipt = dict(schema=epoch.LEGACY, summary=result, snapshot_reopened=True,
                       exact_residents=3, archive_manifests_this_run=5)
        observations = dict(seed=41, tick=18000, lives=lives)
        if bound:
            run.update(snapshot_schema=epoch.BOUND, protocol="ordinary", hold_completed=False)
            receipt.update(schema=epoch.BOUND, run_blake3="7"*64, save_blake3="8"*64)
            observations["execution"] = dict(start_tick=12000, protocol="ordinary", hold_completed=False,
                                             continuation_receipt_blake3="c"*64, run_blake3="7"*64, save_blake3="8"*64)
        epoch.write(root / "run.json", run)
        epoch.write(root / "result.json", result)
        epoch.write(root / "archive.json", archive)
        epoch.write(checkpoint / "receipt.json", receipt)
        epoch.write(checkpoint / "observations.json", observations)
        adult = dict(organism_id=2, birth_manifest_in_this_run="a"*64)
        epoch.write(checkpoint / "candidates.json", dict(seed=41, tick=18000, living_adults=[adult],
                                                          promotion_performed=False, review_only=True))
        return run, checkpoint, observations, archive

    def test_unhatched_losses_and_old_deaths_are_not_births_or_new_retirements(self):
        root = self.root
        run, checkpoint, observations, _ = self.resumed_segment()
        lives = observations["lives"]
        self.assertEqual(epoch.verify(root, 41, 18000)["status"], "observed")
        for invalid in (dict(spontaneous_mutations=False), dict(teacher=True), dict(authority="Training"),
                        dict(hatch_limit=48), dict(island="different")):
            (root / "run.json").write_text(json.dumps({**run, **invalid}), encoding="utf-8")
            with self.assertRaises(ValueError):
                epoch.verify(root, 41, 18000)
        (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
        lives["2"]["death_tick"], lives["3"]["death_tick"] = 15000, None
        (checkpoint / "observations.json").write_text(json.dumps(observations), encoding="utf-8")
        with self.assertRaises(ValueError):
            epoch.verify(root, 41, 18000)

    def test_archive_uses_exact_segment_identities_and_resume_boundary(self):
        _, checkpoint, observations, archive = self.resumed_segment(bound=True)
        lives = observations["lives"]
        # A death at the cut is historical. A resident born on the cut is
        # backfilled, while a later birth must carry its original manifest.
        lives["1"]["death_tick"] = 12000
        lives["3"]["death_tick"] = 12001
        lives["5"]["birth_tick"] = 12000
        admissions = archive["admissions"]
        admissions["5"] = "f"*64
        archive_path = self.root / "archive.json"
        archive_path.write_text(json.dumps(archive), encoding="utf-8")
        path = checkpoint / "observations.json"
        path.write_text(json.dumps(observations), encoding="utf-8")
        self.assertEqual(epoch.verify(self.root, 41, 18000)["protocol_evidence"], "bound-segment")
        for old, new in (("3", "1"), ("4", "99"), ("2", "02"), ("5", "0")):
            replaced = admissions.copy()
            replaced[new] = replaced.pop(old)
            with self.subTest(old=old, new=new), self.assertRaisesRegex(ValueError, "admission"):
                archive_path.write_text(json.dumps(dict(archive, admissions=replaced)), encoding="utf-8")
                epoch.verify(self.root, 41, 18000)
        archive_path.write_text(json.dumps(archive), encoding="utf-8")
        lives["5"]["birth_tick"] = 18000
        path.write_text(json.dumps(observations), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "admission"):
            epoch.verify(self.root, 41, 18000)
        admissions["5"] = lives["5"]["birth_manifest"]
        archive_path.write_text(json.dumps(archive), encoding="utf-8")
        self.assertEqual(epoch.verify(self.root, 41, 18000)["status"], "observed")
        lives["3"]["death_tick"] = None
        lives["5"].update(birth_tick=12001, death_tick=18000)
        path.write_text(json.dumps(observations), encoding="utf-8")
        self.assertEqual(epoch.verify(self.root, 41, 18000)["status"], "observed")

    def test_bad_archive_or_candidate_cannot_pass_by_matching_counts(self):
        _, checkpoint, _, archive = self.resumed_segment()
        path = self.root / "archive.json"
        admissions = archive["admissions"]
        for change in (dict(start_tick=0), dict(start_tick=12000.0), dict(verified_deaths=True),
                       dict(admissions=list(admissions)), dict(admissions=None),
                       *(dict(admissions={**admissions, "4": bad}) for bad in (None, [], "", "z"*64, "a"*64))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "archive"):
                path.write_text(json.dumps({**archive, **change}), encoding="utf-8")
                epoch.verify(self.root, 41, 18000)
        path.write_text(json.dumps(archive).replace('"2":', '"2": "stale", "2":'), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            epoch.verify(self.root, 41, 18000)
        path.write_text(json.dumps(archive), encoding="utf-8")
        sidecar = checkpoint / "candidates.json"
        candidates = epoch.read(sidecar)
        candidates["living_adults"][0]["birth_manifest_in_this_run"] = "2"*64
        sidecar.write_text(json.dumps(candidates), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "candidate"):
            epoch.verify(self.root, 41, 18000)

    def test_life_keys_birth_order_and_fresh_founder_digests_are_checked(self):
        run, checkpoint, observations, archive = self.resumed_segment(bound=True)
        for key, change in (("1", dict(id=True)), ("2", dict(id=3)), ("2", dict(birth_tick=18001)),
                            ("3", dict(birth_tick=15001)), ("4", dict(birth_tick=False)),
                            ("5", dict(birth_manifest="a"*64))):
            with self.subTest(change=change), patch.dict(observations["lives"][key], change):
                (checkpoint / "observations.json").write_text(json.dumps(observations), encoding="utf-8")
                with self.assertRaises(ValueError):
                    epoch.verify(self.root, 41, 18000)
        run.update(start_tick=0, continuation_of=None)
        archive.update(start_tick=0, verified_deaths=2)
        archive["admissions"] = {k: life["birth_manifest"] for k, life in observations["lives"].items()}
        candidates = dict(living_adults=[])
        self.assertEqual(epoch.verify_archive(run, observations, archive, candidates)[0], {2, 4, 5})
        archive["admissions"]["1"] = "a"*64
        with self.assertRaisesRegex(ValueError, "admission"):
            epoch.verify_archive(run, observations, archive, candidates)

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
