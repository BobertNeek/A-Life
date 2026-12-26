"""Keep resume acceptance sensitive to real changes in actions, learning and sleep."""

import json
from pathlib import Path
import tempfile
import unittest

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
