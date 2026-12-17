"""Calculator tests: precedence, exact recomputation and refusals."""

import unittest

from ple_agent import calc


class CalculateTest(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(calc.calculate("1+2*3")["value"], 7.0)

    def test_exact_recomputation_is_reported(self):
        result = calc.calculate("10/4")
        self.assertEqual(result["value"], 2.5)
        self.assertTrue(result["exact_verified"])

    def test_variables(self):
        result = calc.calculate("(w*L^2)/8", {"w": 12.0, "L": 6.0})
        self.assertAlmostEqual(result["value"], 54.0)
        self.assertTrue(result["exact_verified"])

    def test_trigonometry_reports_no_exact_path(self):
        result = calc.calculate("sin(pi/2)")
        self.assertAlmostEqual(result["value"], 1.0)
        self.assertFalse(result["exact_verified"])

    def test_sqrt(self):
        self.assertAlmostEqual(calc.calculate("sqrt(2)")["value"], 2 ** 0.5)

    def test_code_execution_is_refused(self):
        for expression in ("__import__('os').system('ls')", "open('/etc/passwd').read()", "().__class__"):
            with self.assertRaises(calc.CalcError):
                calc.calculate(expression)

    def test_division_by_zero(self):
        with self.assertRaises(calc.CalcError) as caught:
            calc.calculate("1/0")
        self.assertEqual(caught.exception.code, "division_by_zero")

    def test_huge_exponent_is_refused(self):
        with self.assertRaises(calc.CalcError) as caught:
            calc.calculate("2^999")
        self.assertEqual(caught.exception.code, "exponent_too_large")

    def test_empty_expression(self):
        with self.assertRaises(calc.CalcError):
            calc.calculate("   ")

    def test_digits_rounding(self):
        result = calc.calculate("5000*0.006894757293168361", digits=4)
        self.assertEqual(result["value"], 34.4738)

    def test_engineering_expression(self):
        # 12 in x 12 in load of 50 psf, reported in kN
        result = calc.calculate("50*0.09290304*4.4482216152605/0.09290304")
        self.assertAlmostEqual(result["value"], 222.411080763025, places=9)
        self.assertTrue(result["exact_verified"])


if __name__ == "__main__":
    unittest.main()
