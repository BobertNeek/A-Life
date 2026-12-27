"""Keep resume acceptance sensitive to real changes in actions, learning and sleep."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_world_epoch_resume as runner
from check_world_epoch_resume import compare, run_identity
from run_world_epoch import LEGACY


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left = Path(tmp.name) / "left" / "00000005"
        self.right = Path(tmp.name) / "right" / "00000005"
        self.left.mkdir(parents=True)
        self.right.mkdir(parents=True)
        self.cut = self.left.parent / "00000004"
        self.cut.mkdir()
        (self.cut / "receipt.json").write_bytes(b'{"summary":{"tick":4,"seed":11}}\n')
        self.parent = dict(snapshot=str(self.cut),
                           receipt_blake3=runner.receipt_blake3((self.cut / "receipt.json").read_bytes()))
        self.snapshot(self.left, 100)

    @staticmethod
    def snapshot(folder, duration, *, learning=42, microsteps=3, messages=0, cycles=0, observations="same",
                 pending_credit=False, parent=None, bound=False, arm="ordinary"):
        sample = str(duration)
        reference = {"digest": sample, "file_name": "data", "size_bytes": len(sample)}
        authority = {"generation": 1, "authority_digest": sample, "save": reference,
                     "journal": {**reference, "file_name": "sleep.json"}}
        scheduler = {"sequence_digest": sample, "next_completed_gpu_time_ns": duration,
                     "last_checkpoint": {"microsteps": microsteps, "completed_gpu_time_ns": 88}}
        creature = {"organism_id": 1, "gpu_brain": {"throttle_replay": scheduler, "fast_weights": learning}}
        data = {"gpu_checkpoint_authority": authority, "world": {"messages": messages}, "creatures": [creature]}
        journal = {"exact_base_manifest_digest": sample, "journal_digest": sample, "entries": list(range(cycles))}
        start = 4 if parent else 0
        held = arm != "ordinary"
        run = dict(schema=f"qualia.world_epoch.run.v{2 if held else 1}", seed=11, until_tick=5,
                   start_tick=start, continuation_of=parent, snapshot_every=4, protocol=arm, hold_completed=held)
        receipt = dict(schema=LEGACY, summary=dict(alive=1, seed=11, tick=5), exact_residents=1,
                       archive_manifests_this_run=1, observations_blake3=observations,
                       candidates_blake3="candidates", save_blake3=f"{duration:064x}")
        life = dict(id=1, birth_tick=0, birth_manifest="a"*64, death_tick=None, bites=4)
        observed = dict(seed=11, tick=5, lives={"1": life})
        if bound:
            run["snapshot_schema"] = runner.BOUND
            receipt.update(schema=runner.BOUND, run_blake3=runner.receipt_blake3(json.dumps(run).encode()))
            observed["execution"] = dict(protocol=arm, hold_completed=held, start_tick=start,
                                         continuation_receipt_blake3=parent and parent["receipt_blake3"],
                                         run_blake3=receipt["run_blake3"], save_blake3=receipt["save_blake3"])
        admission = f"{duration:064x}" if parent else life["birth_manifest"]
        archive = dict(admissions={"1": admission}, verified_deaths=0, start_tick=start)
        (folder.parent / "archive.json").write_text(json.dumps(archive), encoding="utf-8")
        candidates = {"living_adults": [{"organism_id": 1, "birth_manifest_in_this_run": admission,
                                         "pending_credit": pending_credit}]}
        for name, payload in [("save", data), ("sleep", journal), ("receipt", receipt), ("candidates", candidates),
                              ("run", run), ("observations", observed)]:
            (folder / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    def test_only_following_gpu_duration_can_change(self):
        self.snapshot(self.right, 125)
        result = compare(self.left, self.right)
        self.assertTrue(result["matches"])
        self.assertFalse(result["identical_save_bytes"])
        self.assertEqual(result["next_gpu_ns"], [{1: 100}, {1: 125}])

    def test_only_verified_execution_tags_may_differ_between_segments(self):
        self.snapshot(self.left, 100, bound=True)
        self.snapshot(self.right, 125, bound=True, parent=self.parent)
        self.assertTrue(compare(self.left, self.right, cut=self.cut)["matches"])
        stable = runner.read(self.right / "observations.json")
        stable["lives"]["1"]["bites"] += 1
        (self.right / "observations.json").write_text(json.dumps(stable), encoding="utf-8")
        self.assertFalse(compare(self.left, self.right, cut=self.cut)["matches"])
        stable["execution"]["start_tick"] = 0
        (self.right / "observations.json").write_text(json.dumps(stable), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "binding"):
            compare(self.left, self.right, cut=self.cut)

    def test_blake3_receipt_vectors_cover_block_and_tree_boundaries(self):
        # BLAKE3 test vectors use repeating bytes 0..250.
        vectors = {
            0: "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
            64: "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            1024: "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            1025: "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            2049: "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030",
        }
        for length, expected in vectors.items():
            with self.subTest(length=length):
                self.assertEqual(runner.receipt_blake3(bytes(i % 251 for i in range(length))), expected)

    def test_parent_digest_is_checked_before_normalizing_both_reloads(self):
        for bound in (False, True):
            self.snapshot(self.left, 100, bound=bound, parent=self.parent)
            self.snapshot(self.right, 125, bound=bound, parent=self.parent)
            self.assertTrue(compare(self.left, self.right, cut=self.cut)["matches"])
            # The substituted parent is internally consistent with the new run
            # and its execution tag, but did not supply the chosen cut.
            replaced = dict(self.parent, receipt_blake3="b"*64)
            self.snapshot(self.right, 125, bound=bound, parent=replaced)
            with self.subTest(bound=bound), self.assertRaisesRegex(ValueError, "parent receipt"):
                compare(self.left, self.right, cut=self.cut)
            with self.assertRaisesRegex(ValueError, "parent snapshot"):
                compare(self.left, self.right)

    def test_parent_must_match_exact_receipt_bytes_even_with_stale_sidecar(self):
        run = dict(seed=11, start_tick=4, snapshot_every=4, continuation_of=self.parent)
        for parent in (dict(snapshot=str(self.cut)), dict(self.parent, receipt_blake3=None),
                       dict(self.parent, receipt_blake3="0"*64), dict(self.parent, snapshot=str(self.right))):
            with self.subTest(parent=parent), self.assertRaisesRegex(ValueError, "parent"):
                run_identity(dict(run, continuation_of=parent), 4, 4, self.cut)
        path = self.cut / "receipt.json"
        (self.cut / "receipt.blake3").write_text(self.parent["receipt_blake3"], encoding="utf-8")
        original = runner.read(path)
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(runner.read(path), original)
        with self.assertRaisesRegex(ValueError, "parent receipt"):
            run_identity(run, 4, 4, self.cut)

    def test_matching_parent_digest_does_not_excuse_a_different_cut_tick_or_seed(self):
        path = self.cut / "receipt.json"
        for summary in (dict(seed=11, tick=3), dict(seed=12, tick=4)):
            raw = json.dumps(dict(summary=summary)).encode()
            path.write_bytes(raw)
            parent = dict(self.parent, receipt_blake3=runner.receipt_blake3(raw))
            run = dict(seed=11, start_tick=4, snapshot_every=4, continuation_of=parent)
            with self.subTest(summary=summary), self.assertRaisesRegex(ValueError, "parent seed or tick"):
                run_identity(run, 4, 4, self.cut)

    def test_early_shared_runs_remain_readable_but_stale_and_downgraded_records_fail(self):
        self.snapshot(self.right, 125)
        local, shared = self.right / "run.json", self.right.parent / "run.json"
        local.rename(shared)
        self.assertTrue(compare(self.left, self.right)["matches"])
        self.snapshot(self.right, 125, bound=True, parent=self.parent)
        with self.assertRaisesRegex(ValueError, "disagree"):
            compare(self.left, self.right, cut=self.cut)
        shared.unlink()
        path = self.right / "receipt.json"
        receipt = runner.read(path)
        for schema in (LEGACY, "unknown"):
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, "binding"):
                path.write_text(json.dumps(dict(receipt, schema=schema)), encoding="utf-8")
                compare(self.left, self.right, cut=self.cut)

    def test_all_processes_and_checks_keep_the_chosen_protocol(self):
        root = self.left.parent.parent
        binary = root / "world_epoch"
        binary.write_bytes(b"test only")
        for arm in ("ordinary", "matched-control", "rest-onset-v1"):
            output = root / arm
            extra = [] if arm == "ordinary" else ["--sleep-arm", arm]
            argv = ["check", "--binary", str(binary), "--output", str(output), "--boundary", "4", "--seed", "11", *extra]

            def play(command, **kwargs):
                self.assertEqual(command[6:], extra)
                self.assertEqual(command[4:6], ["5", "4"])
                folder = command[3]
                last = folder / "00000005"
                last.mkdir(parents=True)
                cut = output / "continuous" / "00000004"
                parent = None
                if command[1] == "resume":
                    self.assertEqual(Path(command[2]), cut)
                    parent = dict(snapshot=str(cut),
                                  receipt_blake3=runner.receipt_blake3((cut / "receipt.json").read_bytes()))
                else:
                    self.assertEqual(command[2], "11")
                    cut.mkdir()
                    (cut / "receipt.json").write_bytes((self.cut / "receipt.json").read_bytes())
                self.snapshot(last, 60, parent=parent, arm=arm, bound=True)
                (folder / "run.json").write_bytes((last / "run.json").read_bytes())

            def verified(folder, seed, tick, protocol):
                self.assertEqual((seed, tick, protocol), (11, 5, arm))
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
        self.snapshot(self.right, 125, parent=self.parent)
        path = self.right.parent / "archive.json"
        archive = runner.read(path)
        archive["admissions"]["1"] = "a"*64
        path.write_text(json.dumps(archive), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "admission"):
            compare(self.left, self.right, cut=self.cut)

    def test_only_the_chosen_boundary_can_supply_the_reload(self):
        initial = dict(seed=11, start_tick=0, continuation_of=None, snapshot_every=4, hardware="a")
        resume = dict(initial, start_tick=4, continuation_of=self.parent)
        self.assertEqual(run_identity(initial, 0, 4, self.cut), run_identity(resume, 4, 4, self.cut))
        self.assertNotEqual(run_identity(initial, 0, 4, self.cut),
                            run_identity(dict(resume, hardware="b"), 4, 4, self.cut))
        with self.assertRaises(ValueError):
            run_identity(resume, 4, 4, self.right)
        with self.assertRaises(ValueError):
            run_identity(initial, 4, 4, self.cut)


if __name__ == "__main__":
    unittest.main()
