"""Keep resume acceptance sensitive to real changes in actions, learning and sleep."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_world_epoch_resume as runner
from check_world_epoch_resume import compare, run_identity


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left = Path(tmp.name) / "left" / "00000005"
        self.right = Path(tmp.name) / "right" / "00000005"
        self.left.mkdir(parents=True)
        self.right.mkdir(parents=True)
        self.snapshot(self.left, 100)

    @staticmethod
    def snapshot(folder, duration, *, learning=42, microsteps=3, messages=0, cycles=0, observations="same",
                 pending_credit=False):
        sample = str(duration)
        reference = {"digest": sample, "file_name": "data", "size_bytes": len(sample)}
        authority = {"generation": 1, "authority_digest": sample, "save": reference,
                     "journal": {**reference, "file_name": "sleep.json"}}
        scheduler = {"sequence_digest": sample, "next_completed_gpu_time_ns": duration,
                     "last_checkpoint": {"microsteps": microsteps, "completed_gpu_time_ns": 88}}
        creature = {"organism_id": 1, "gpu_brain": {"throttle_replay": scheduler, "fast_weights": learning}}
        data = {"gpu_checkpoint_authority": authority, "world": {"messages": messages}, "creatures": [creature]}
        journal = {"exact_base_manifest_digest": sample, "journal_digest": sample, "entries": list(range(cycles))}
        receipt = {"summary": {"alive": 1}, "observations_blake3": observations,
                   "candidates_blake3": "candidates", "save_blake3": sample}
        (folder.parent / "archive.json").write_text(json.dumps({"admissions": {"1": sample}}), encoding="utf-8")
        candidates = {"living_adults": [{"organism_id": 1, "birth_manifest_in_this_run": sample,
                                         "pending_credit": pending_credit}]}
        for name, payload in [("save", data), ("sleep", journal), ("receipt", receipt), ("candidates", candidates)]:
            (folder / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_only_following_gpu_duration_can_change(self):
        self.snapshot(self.right, 125)
        result = compare(self.left, self.right)
        self.assertTrue(result["matches"])
        self.assertFalse(result["identical_save_bytes"])
        self.assertEqual(result["next_gpu_ns"], [{1: 100}, {1: 125}])

    def test_only_verified_execution_tags_may_differ_between_segments(self):
        self.snapshot(self.right, 125)
        for folder, start in ((self.left, 0), (self.right, 4)):
            parent = dict(snapshot="unavailable", receipt_blake3="e"*64) if start else None
            run = dict(schema="qualia.world_epoch.run.v1", snapshot_schema=runner.BOUND, protocol="ordinary",
                       hold_completed=False, continuation_of=parent, start_tick=start, seed=11, until_tick=5)
            receipt = runner.read(folder / "receipt.json")
            receipt.update(schema=runner.BOUND, summary=dict(alive=1, tick=5, seed=11),
                           run_blake3=str(start)*64, save_blake3="a"*64,
                           observations_blake3=str(start), exact_residents=1, archive_manifests_this_run=1)
            stable = dict(seed=11, tick=5, lives={"1": dict(death_tick=None, bites=4)})
            stable["execution"] = dict(protocol="ordinary", hold_completed=False, start_tick=start,
                                       continuation_receipt_blake3=parent and parent["receipt_blake3"],
                                       run_blake3=receipt["run_blake3"], save_blake3=receipt["save_blake3"])
            for name, data in (("run", run), ("observations", stable), ("receipt", receipt)):
                (folder / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertTrue(compare(self.left, self.right)["matches"])
        stable["lives"]["1"]["bites"] += 1
        (self.right / "observations.json").write_text(json.dumps(stable), encoding="utf-8")
        self.assertFalse(compare(self.left, self.right)["matches"])
        stable["execution"]["start_tick"] = 0
        (self.right / "observations.json").write_text(json.dumps(stable), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "binding"):
            compare(self.left, self.right)

    def test_all_processes_and_checks_keep_the_chosen_protocol(self):
        root = self.left.parent.parent
        binary = root / "world_epoch"
        binary.write_bytes(b"test only")
        for arm in ("ordinary", "matched-control", "rest-onset-v1"):
            output = root / arm
            extra = [] if arm == "ordinary" else ["--sleep-arm", arm]
            argv = ["check", "--binary", str(binary), "--output", str(output), "--boundary", "4", *extra]

            def play(command, **kwargs):
                self.assertEqual(command[6:], extra)
                self.assertEqual(command[4:6], ["5", "4"])
                folder = command[3]
                last = folder / "00000005"
                last.mkdir(parents=True)
                self.snapshot(last, 60)
                cut = output / "continuous" / "00000004"
                parent = None
                if command[1] == "resume":
                    self.assertEqual(Path(command[2]), cut)
                    parent = {"snapshot": str(cut)}
                else:
                    cut.mkdir()
                    (cut / "receipt.json").write_text("{}", encoding="utf-8")
                record = dict(start_tick=4 if parent else 0, continuation_of=parent, snapshot_every=4, protocol=arm)
                for path in (last, folder):
                    (path / "run.json").write_text(json.dumps(record), encoding="utf-8")

            def verified(folder, seed, tick, protocol):
                self.assertEqual((seed, tick, protocol), (240910, 5, arm))
                return {"snapshot": str(folder / "00000005"), "status": "observed",
                        "outcome": {"post_seal_failures": 0, "premature_drive_ticks": 0}}

            with patch("sys.argv", argv), patch("builtins.print"), patch.object(
                runner.subprocess, "run", side_effect=play
            ) as launch, patch.object(runner, "verify", side_effect=verified), patch.object(runner, "reopen") as load:
                self.assertEqual(runner.main(), 0)
            self.assertEqual([call.args[0][1] for call in launch.call_args_list], ["new", "resume", "resume"])
            self.assertEqual(load.call_count, 4)
            self.assertEqual(runner.read(output / "plan.json")["protocol"], arm)

    def test_same_population_is_insufficient(self):
        for edit in (dict(learning=41), dict(microsteps=2), dict(messages=1),
                     dict(cycles=1), dict(observations="changed"), dict(pending_credit=True)):
            with self.subTest(edit=edit):
                self.snapshot(self.right, 109, **edit)
                self.assertFalse(compare(self.left, self.right)["matches"])

    def test_each_candidate_requires_its_own_admission(self):
        self.snapshot(self.right, 125)
        (self.right.parent / "archive.json").write_text('{"admissions":{"1":"100"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "admission"):
            compare(self.left, self.right)

    def test_only_the_chosen_boundary_can_supply_the_reload(self):
        initial = dict(start_tick=0, continuation_of=None, snapshot_every=4, hardware="a")
        resume = dict(initial, start_tick=4, continuation_of={"snapshot": str(self.left)})
        self.assertEqual(run_identity(initial, 0, 4, self.left), run_identity(resume, 4, 4, self.left))
        self.assertNotEqual(run_identity(initial, 0, 4, self.left),
                            run_identity(dict(resume, hardware="b"), 4, 4, self.left))
        with self.assertRaises(ValueError):
            run_identity(resume, 4, 4, self.right)
        with self.assertRaises(ValueError):
            run_identity(initial, 4, 4, self.left)


if __name__ == "__main__":
    unittest.main()
