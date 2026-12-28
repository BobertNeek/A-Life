"""Contract checks, never used as observations of gameplay."""
from copy import deepcopy
from pathlib import Path
from struct import pack, unpack
import json
import tempfile
import unittest

from analyze_environment_selector import inspect, one, rank, readouts, word, TAG


def w(x):
    return unpack("<I", pack("<f", x))[0]


def sample():
    offers = [[0, 101, 18, {"ObjectSlot": 0}], [1, 101, 21, {"ObjectSlot": 1}],
              [2, 213, 21, {"ObjectSlot": 1}], [3, 210, 4, None]]
    scores = [f[:3] + ["Move" if i < 2 else "Interact", *map(w, (a, b, a, b, 0.))]
              for i, (f, a, b) in enumerate(zip(offers, (1., .9, .2, .1), (.8, 1., .2, .1)))]
    row = dict(tick=80, phase="moved", lead=None, before=dict(peer=None, nest={"id": 18}, toy={"id": 21}),
               decision=dict(seq=55, frame=[10, 8], offers=offers))
    selector = dict(tick=80, id=1, frame=[10, 8], generation=6, phenotype=[1], slots=[1, None, 2, None, None],
                    scores=scores)
    selector["global"] = 1
    return row, {(80, 1): dict(seq=55, phase="moved", selector=selector)}


class TestReadout(unittest.TestCase):
    def test_gap_and_tie(self):
        self.assertEqual(rank([(4., 1., 0), (4., .75, 1), (1., 0., 2)]), 2)
        self.assertEqual(rank([(4., 1., 0), (4., .75, 1)]), 1)
        self.assertEqual(rank([(3., .5, 12), (3., .5, 3)]), 3)
        self.assertEqual(rank([(4., 0., 2), (4., 0., 1)]), 1)
        self.assertEqual(rank([(3., 1., 1)]), 1)

    def test_reversal_and_guidance(self):
        row, data = sample()
        count, event = one(row, 1, deepcopy(data))
        self.assertEqual(count["move_independent_two_site_flip"], 1)
        self.assertEqual(event["move"]["sites"], ["nest", "toy"])
        self.assertEqual(count["manipulation_verified"], 1)
        self.assertEqual(count["manipulation_sensitive"], 0)
        row["lead"] = 1
        count, _ = one(row, 1, data)
        self.assertEqual(count["move_independent_two_site_flip"], 0)
        self.assertEqual(count["move_sensitive"], 1)

    def test_no_effect_and_no_slot(self):
        row, data = sample()
        s = data[(80, 1)]["selector"]
        for x in s["scores"]:
            x[4] = x[6] = x[5]
        s["slots"][2] = None
        count, event = one(row, 1, data)
        self.assertEqual(count["any_score_changed"], 0)
        self.assertEqual(count["move_sensitive"], 0)
        self.assertEqual(count["manipulation_missing"], 1)
        self.assertFalse(event)

    def test_disagreement_stays_unknown(self):
        row, data = sample()
        data[(80, 1)]["selector"]["global"] = 0
        count, event = one(row, 1, data)
        self.assertEqual(count["global_disagrees"], 1)
        self.assertIsNone(event["move"]["sensitive"])
        self.assertEqual(count["move_sensitive"], 0)

    def test_global_supersedes_slot(self):
        row, data = sample()
        s = data[(80, 1)]["selector"]
        # A conflicting interaction changes the global margin and blockage penalty.
        for x, v, p in zip(s["scores"], (4., 2., 3.95, .1), (.9, 0., 1., 0.)):
            x[4:9] = list(map(w, (v, v, v, v, p)))
        s["global"] = s["slots"][0] = 0
        s["slots"][2] = 3
        count, _ = one(row, 1, data)
        self.assertEqual(count["global_verified"], 1)
        self.assertEqual(count["move_verified"], 1)
        self.assertEqual(count["manipulation_verified"], 1)

    def test_tampered_binding(self):
        for k, v in [("frame", [0]), ("generation", None), ("phenotype", None)]:
            row, data = sample()
            data[(80, 1)]["selector"][k] = v
            with self.assertRaises(ValueError):
                one(row, 1, data)
        for k, v in [("seq", 1), ("phase", "retained")]:
            row, data = sample()
            data[(80, 1)][k] = v
            with self.assertRaises(ValueError):
                one(row, 1, data)
        row, data = sample()
        row["decision"]["offers"][0][2] = 999
        with self.assertRaises(ValueError):
            one(row, 1, data)
        with self.assertRaises(ValueError):
            one(row, 1, {})

    def test_invalid_word_and_partial_score(self):
        for v in [-1, 2**32, True, w(float("inf")), w(float("nan"))]:
            with self.assertRaises(ValueError):
                word(v)
        for k, v in [(4, None), (6, w(99)), (8, w(1.2))]:
            row, data = sample()
            data[(80, 1)]["selector"]["scores"][2][k] = v
            with self.assertRaises(ValueError):
                one(row, 1, data)

    def test_duplicate_log(self):
        _, data = sample()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "learn.log"
            line = "test env ... " + TAG + json.dumps(data[(80, 1)]) + "\n"
            p.write_text(line)
            self.assertEqual(readouts(p), data)
            p.write_text(line * 2)
            with self.assertRaises(ValueError):
                readouts(p)


if __name__ == "__main__":
    unittest.main()
