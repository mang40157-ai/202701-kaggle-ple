"""parse_input tests on instruction-shaped text."""

import unittest

from ple_agent import parse

SAMPLE = """Design check for beam B-12.
The section shall not exceed 300 mm depth and must carry 45 kN*m.
Minimum cover is 40 mm per ACI 318-19 Table 20.5.1.3.
The slab live load is 2.4 kPa (50 psf) per ASCE 7-22.
Deliver the calculation report to /app/output/report.md and a table to /app/output/beam.csv.
"""


class ParseInputTest(unittest.TestCase):
    def setUp(self):
        self.result = parse.parse_input(SAMPLE)

    def test_quantities_are_extracted_with_units(self):
        values = {(round(q["value"], 3), q["unit"]) for q in self.result["quantities"]}
        self.assertIn((300.0, "mm"), values)
        self.assertIn((45.0, "kn*m"), values)
        self.assertIn((2.4, "kpa"), values)

    def test_constraint_sentences_are_kept(self):
        joined = " ".join(self.result["constraints"]).lower()
        self.assertIn("shall not exceed", joined)
        self.assertIn("minimum cover", joined)

    def test_citations_are_found(self):
        found = {(c["standard"], c["edition"]) for c in self.result["citations"]}
        self.assertIn(("ACI", "318-19"), found)
        self.assertIn(("ASCE", "7-22"), found)
        clauses = {c["clause"] for c in self.result["citations"]}
        self.assertIn("20.5.1.3", clauses)

    def test_deliverable_paths_are_found(self):
        self.assertIn("/app/output/report.md", self.result["deliverables"])
        self.assertIn("/app/output/beam.csv", self.result["deliverables"])

    def test_relative_deliverable_name_is_found(self):
        result = parse.parse_input(
            "Create a file named `hello.txt` in the current working directory (`/app`)"
            " whose entire content is the single line:\n\nHELLO\n"
        )
        self.assertIn("hello.txt", result["deliverables"])

    def test_missing_flags(self):
        empty = parse.parse_input("Just do the thing.")
        self.assertTrue(empty["missing"]["no_quantity_with_unit"])
        self.assertTrue(empty["missing"]["no_named_deliverable_path"])

    def test_unrecognised_unit_is_reported_not_guessed(self):
        result = parse.parse_input("The load is 12 furlongs.")
        self.assertTrue(result["unrecognized_units"])
        self.assertEqual(result["unrecognized_units"][0]["raw_unit"].split()[0], "furlongs")


if __name__ == "__main__":
    unittest.main()
