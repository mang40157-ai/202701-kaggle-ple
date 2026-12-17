"""check_constraints tests: unit equality, citations, equilibrium, explicit checks."""

import unittest

from ple_agent import constraints


class UnitEqualityTest(unittest.TestCase):
    def test_correct_conversion_passes(self):
        result = constraints.check_constraints(text="The load is 50 lbf = 222.4 N.")
        self.assertTrue(result["ok"], result["violations"])

    def test_rounded_conversion_passes(self):
        result = constraints.check_constraints(text="The load is 50 lbf = 222 N.")
        self.assertTrue(result["ok"], result["violations"])

    def test_wrong_conversion_fails(self):
        result = constraints.check_constraints(text="The load is 50 lbf = 250 N.")
        self.assertFalse(result["ok"])
        self.assertEqual(result["violations"][0]["kind"], "unit_conversion")
        self.assertAlmostEqual(result["violations"][0]["expected"], 222.411080763025)

    def test_dimension_mismatch_is_reported_but_does_not_block(self):
        result = constraints.check_constraints(text="The stress is 20 kN = 20 kPa.")
        self.assertTrue(result["ok"])
        self.assertFalse(result["blocking"])
        self.assertEqual(result["unverified"][0]["kind"], "unit_dimension")

    def test_metric_conversion_passes(self):
        result = constraints.check_constraints(text="Depth 300 mm = 0.3 m.")
        self.assertTrue(result["ok"], result["violations"])

    def test_absurd_conversion_fails(self):
        result = constraints.check_constraints(text="Depth 300 mm = 1 m.")
        self.assertFalse(result["ok"])


class CitationTest(unittest.TestCase):
    def test_matching_citation_passes(self):
        result = constraints.check_constraints(text="Cover follows ACI 318-19 20.5.1.3 at 20 mm.")
        self.assertTrue(result["ok"], result["violations"])

    def test_contradicted_citation_fails(self):
        result = constraints.check_constraints(text="Cover follows ACI 318-19 20.5.1.3 at 30 mm.")
        self.assertFalse(result["ok"])
        self.assertEqual(result["violations"][0]["kind"], "specification")

    def test_unknown_citation_is_unverified_not_passed(self):
        result = constraints.check_constraints(text="Cover follows ACI 318 99.9.9 at 30 mm.")
        self.assertTrue(result["ok"])
        self.assertTrue(result["unverified"])
        self.assertEqual(result["unverified"][0]["kind"], "specification")


class EquilibriumTest(unittest.TestCase):
    def test_closed_system_passes(self):
        result = constraints.check_constraints(equilibrium={"fx": 0.0, "fy": 0.0, "mz": 0.0, "tolerance": 1e-6})
        self.assertTrue(result["ok"])

    def test_open_system_fails(self):
        result = constraints.check_constraints(equilibrium={"fx": 2.5, "tolerance": 1e-3, "unit": "kN"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["violations"][0]["kind"], "equilibrium")


class ExplicitCheckTest(unittest.TestCase):
    def test_allowable_stress_check(self):
        checks = [{
            "name": "bending stress <= allowable",
            "lhs": {"value": 165, "unit": "MPa"},
            "relation": "<=",
            "rhs": {"value": 160, "unit": "MPa"},
        }]
        result = constraints.check_constraints(checks=checks)
        self.assertFalse(result["ok"])
        self.assertIn("bending stress", result["violations"][0]["detail"])

    def test_check_with_mixed_units(self):
        checks = [{
            "name": "deflection limit",
            "lhs": {"value": 0.4, "unit": "in"},
            "relation": "<=",
            "rhs": {"value": 12, "unit": "mm"},
        }]
        result = constraints.check_constraints(checks=checks)
        self.assertTrue(result["ok"], result["violations"])  # 0.4 in = 10.16 mm <= 12 mm

    def test_check_with_mixed_units_fails_when_over(self):
        checks = [{
            "name": "deflection limit",
            "lhs": {"value": 0.6, "unit": "in"},
            "relation": "<=",
            "rhs": {"value": 12, "unit": "mm"},
        }]
        result = constraints.check_constraints(checks=checks)
        self.assertFalse(result["ok"])  # 0.6 in = 15.24 mm > 12 mm


class RegressionTextShapes(unittest.TestCase):
    """Shapes a reviewer named as likely false positives (2026-12-17).

    A detector that blocks a correct draft makes a small model rewrite a right
    answer, so these must stay quiet.
    """

    def _blocking(self, text):
        return constraints.check_constraints(text=text)["blocking"]

    def test_two_variables_on_one_line(self):
        self.assertFalse(self._blocking("Span L = 6 m, E = 200 GPa."))

    def test_expression_chain(self):
        self.assertFalse(self._blocking("w = 6 kN/m, M = wL\u00b2/8 = 27 kN\u00b7m."))

    def test_rounded_inch_to_millimetre(self):
        self.assertFalse(self._blocking("1 in = 25 mm"))

    def test_rounded_metre_to_foot(self):
        self.assertFalse(self._blocking("1 m = 3.28 ft"))

    def test_sum_expression_with_unicode_minus(self):
        self.assertFalse(self._blocking("\u22125 kN + 5 kN = 0 N"))

    def test_wrong_metre_to_foot_still_fails(self):
        self.assertTrue(self._blocking("3 m = 12 ft"))


class SignatureTest(unittest.TestCase):
    def test_signature_is_stable_for_the_same_violation(self):
        first = constraints.check_constraints(text="A = 1 kN = 2 kPa.")
        second = constraints.check_constraints(text="A = 1 kN = 2 kPa.")
        self.assertEqual(constraints.violation_signature(first), constraints.violation_signature(second))


if __name__ == "__main__":
    unittest.main()
