"""Unit table and conversion tests (deterministic core)."""

import math
import unittest

from ple_agent import units


class ConvertTest(unittest.TestCase):
    def assertClose(self, result, expected, tol=1e-9):
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["value"], expected, delta=max(abs(expected) * tol, 1e-12))

    def test_inch_to_millimetre_is_exact(self):
        result = units.convert(12, "in", "mm")
        self.assertClose(result, 304.8)
        self.assertTrue(result["exact"])

    def test_kip_to_kilonewton(self):
        self.assertClose(units.convert(1, "kip", "kN"), 4.4482216152605)

    def test_psi_to_mpa(self):
        self.assertClose(units.convert(5000, "psi", "MPa"), 34.473786465841804, tol=1e-9)

    def test_ksf_to_kpa(self):
        self.assertClose(units.convert(1, "ksf", "kPa"), 47.88025898033584)

    def test_square_foot_to_square_metre(self):
        self.assertClose(units.convert(1, "ft2", "m2"), 0.09290304)

    def test_line_load_plf_to_kn_per_m(self):
        self.assertClose(units.convert(100, "plf", "kN/m"), 1.4593902937206364)

    def test_moment_knm_to_kip_ft(self):
        self.assertClose(units.convert(1, "kN*m", "kip*ft"), 0.7375621492772655)

    def test_celsius_to_fahrenheit(self):
        self.assertClose(units.convert(20, "C", "F"), 68.0)

    def test_celsius_to_kelvin(self):
        self.assertClose(units.convert(0, "degC", "K"), 273.15)

    def test_temperature_difference(self):
        self.assertClose(units.convert(10, "delta_C", "delta_F"), 18.0)

    def test_compound_unit_spellings_agree(self):
        for spelling in ("kN*m", "kN m", "kN.m", "kN-m", "kN·m"):
            self.assertEqual(units.normalize_unit(spelling), "kn*m", spelling)

    def test_unknown_unit_names_alternatives(self):
        with self.assertRaises(units.UnitError) as caught:
            units.convert(1, "furlong", "m")
        self.assertEqual(caught.exception.code, "unknown_unit")
        self.assertTrue(caught.exception.as_dict()["suggestions"] is not None)

    def test_dimension_mismatch_is_refused(self):
        with self.assertRaises(units.UnitError) as caught:
            units.convert(1, "kN", "kPa")
        self.assertEqual(caught.exception.code, "dimension_mismatch")

    def test_below_absolute_zero_is_refused(self):
        with self.assertRaises(units.UnitError) as caught:
            units.convert(-400, "C", "K")
        self.assertEqual(caught.exception.code, "below_absolute_zero")

    def test_non_finite_is_refused(self):
        with self.assertRaises(units.UnitError):
            units.convert(float("nan"), "m", "mm")

    def test_ampere_and_va_units_exist(self):
        self.assertClose(units.convert(20, "A", "mA"), 20000)
        self.assertClose(units.convert(33, "VA/m2", "va/m2"), 33)

    def test_round_trip_is_stable(self):
        first = units.convert(37.5, "ft2", "m2")["value"]
        back = units.convert(first, "m2", "ft2")["value"]
        self.assertAlmostEqual(back, 37.5, places=9)


if __name__ == "__main__":
    unittest.main()
