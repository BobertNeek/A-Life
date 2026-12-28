"""Codec tests use numeric lanes only. No animal or simulator fixtures."""
import unittest

from analyze_environment_recall import contexts, followup, update_kind


def decode(values, receipts=(), size=1):
    return list(contexts(dict(context_kind="EpisodicCandidateV1", values=values), size, receipts))


class CandidateContextTests(unittest.TestCase):
    def test_runtime_without_audited_rows(self):
        row = [1] * 8 + [-1] * 4 + [0.25, 0.5, 1, 4]
        first, second = decode([0] * 16 + row, size=2)
        self.assertEqual(first["sources"], [0, 0])
        self.assertEqual(second["sources"], [1, 4])
        self.assertEqual(second["samples"], [0.25] * 8 + [-0.5] * 4)

    def test_audited_agreement(self):
        row = [0] * 13 + [0.5, 0, 1]
        self.assertEqual(decode(row, [[0, 0, 1]]), decode(row))
        self.assertFalse(any(decode(row)[0]["samples"]))
        with self.assertRaises(ValueError):
            decode(row, [[0, 1, 0]])
        with self.assertRaises(ValueError):
            decode(row, [[0, 0, 1], [0, 0, 1]])

    def test_invalid_context(self):
        for row in ([0] * 15, [0] * 15 + [1], [1] * 12 + [0] * 4, [0] * 12 + [1, 0, 5, 0],
                    [0] * 12 + [1, 0, 1.25, 0], [float("nan")] * 16):
            with self.subTest(row=row), self.assertRaises(ValueError):
                decode(row)

    def test_followup_identity_and_time(self):
        prior = dict(tick=8, entity=10, track=7, pos=[0, 0, 0], learner=[1, 0, 0], update=None)
        prop = dict(id=10, pos=[3, 0, 0])
        self.assertIsNone(followup(prior, 8, prop, 7, [1, 0, 0]))
        result = followup(prior, 9, prop, 7, [1, 0, 0])
        self.assertTrue(result["same_track"] and result["same_entity"])
        self.assertEqual(result["object_m"], 3)
        self.assertFalse(followup(prior, 9, dict(prop, id=11), 8, [1, 0, 0])["same_track"])
        self.assertIsNone(followup(dict(prior, track=None), 9, prop, 8, [1, 0, 0])["same_track"])

    def test_update_outcomes(self):
        self.assertEqual(update_kind(None), "missing")
        self.assertEqual(update_kind({"kind": "IgnoredLowInformation"}), "IgnoredLowInformation")
        self.assertEqual(update_kind({"kind": {"Merged": {"into": 2}}}), "Merged")
        with self.assertRaises(ValueError):
            update_kind({"kind": "Inserted"})


if __name__ == "__main__":
    unittest.main()
