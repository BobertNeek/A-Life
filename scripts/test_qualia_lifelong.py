import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import measure_qualia_lifelong as measure


class TerminalComparisonTest(unittest.TestCase):
    def comparison(self, absent):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {}
            for side, length in (("sham", 2), ("reversal", 1)):
                key = f"11/{side}/forage"
                folder = root / key
                folder.mkdir(parents=True)
                rows[key] = {}
                measure.save(
                    folder / "sealed.json",
                    {
                        "start": 100,
                        "end": 100 + length,
                        "alive": side == "sham",
                        "trace": "trace.gz",
                        "endpoint": "brain.json",
                    },
                )
                measure.save(
                    folder / "brain.json",
                    {"tick": 100 + length, "absent": absent and side == "reversal"},
                )
                measure.save(
                    folder.parent.with_suffix(".json"),
                    {
                        "end": 100 + length,
                        "terminal": "horizon" if side == "sham" else "focal_dead",
                    },
                )
                with gzip.open(folder / "trace.gz", "wt", encoding="utf-8") as trace:
                    for tick in range(100, 100 + length):
                        trace.write(
                            json.dumps(
                                {
                                    "before": {"tick": tick},
                                    "after": {"pose": {}, "energy": 1},
                                    "channels": [],
                                }
                            )
                            + "\n"
                        )
            with patch.object(
                measure, "brain", side_effect=lambda path, _actor: measure.read(path)
            ):
                return measure.matched(root, rows, 3)["11/reversal-forage"]

    def test_missing_focal_brain_preserves_paired_prefix(self):
        result = self.comparison(absent=True)
        self.assertEqual(result["status"], "focal_absent_at_close")
        self.assertEqual(result["ticks"], 1)
        self.assertIsNone(result["endpoint_state"])

    def test_different_end_clocks_keep_the_terminal_outcome(self):
        result = self.comparison(absent=False)
        self.assertEqual(result["status"], "unequal_horizons")
        self.assertEqual(result["end_ticks"], [102, 101])
        self.assertEqual(result["terminal_histories"][1]["status"], "focal_dead")
        self.assertEqual(result["different_ticks"], {})


if __name__ == "__main__":
    unittest.main()
