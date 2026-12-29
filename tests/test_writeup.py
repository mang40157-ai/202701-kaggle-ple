"""local/writeup.py: numbers come from the ledger, and an unfinished text is refused."""

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "local"))

try:
    import writeup
except ImportError:                 # matplotlib is a tool of the author's machine, not of the entry
    writeup = None


@unittest.skipIf(writeup is None, "matplotlib is not installed")
class WriteupTest(unittest.TestCase):
    def rows(self, **scores):
        return {t: {"task": t, "score": str(v), "input": "1000000", "cache": "0", "output": "100000", "outcome": "partial score",
                    "model": "google-cloud/gemma-4-26b", "judge": ""} for t, v in scores.items()}

    def test_configurations_are_compared_on_shared_tasks_only(self):
        table, shared = writeup.configurations({"a": self.rows(x=0.2, y=0.9), "b": self.rows(x=0.1)})
        self.assertEqual(shared, 1)
        self.assertIn("| a | 2 | 0.200 | 1.10M | $0.21 |", table)
        self.assertIn("| b | 1 | 0.100 |", table)

    def test_the_template_is_refused_until_every_slot_is_filled(self):
        text = (REPO / "docs" / "writeup.template.md").read_text(encoding="utf-8")
        self.assertTrue(any(p.startswith("to write") for p in writeup.problems(text, REPO)))
        self.assertLess(writeup.words(text), writeup.MAX_WORDS - 250)       # room for the results
        self.assertIn("2001 words, over the limit of 2000", writeup.problems("word " * 2001, REPO))


if __name__ == "__main__":
    unittest.main()
