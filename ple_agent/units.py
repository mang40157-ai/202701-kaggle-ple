"""Unit registry and exact unit conversion.

Everything here is deterministic: a fixed table of units, each with a dimension
vector and a factor to the SI base unit. No model output is trusted for a
conversion; a unit that is not in the table is an error, never a guess.

Dimension order: (length, mass, time, temperature, angle, electric current).
"""

from __future__ import annotations

import difflib
import math
import re

# dimension: (length, mass, time, temperature, angle, electric current)
DIMENSIONLESS = (0, 0, 0, 0, 0, 0)
LENGTH = (1, 0, 0, 0, 0, 0)
AREA = (2, 0, 0, 0, 0, 0)
VOLUME = (3, 0, 0, 0, 0, 0)
MASS = (0, 1, 0, 0, 0, 0)
TIME = (0, 0, 1, 0, 0, 0)
TEMPERATURE = (0, 0, 0, 1, 0, 0)
ANGLE = (0, 0, 0, 0, 1, 0)
CURRENT = (0, 0, 0, 0, 0, 1)
CHARGE = (0, 0, 1, 0, 0, 1)
FORCE = (1, 1, -2, 0, 0, 0)
PRESSURE = (-1, 1, -2, 0, 0, 0)
MOMENT = (2, 1, -2, 0, 0, 0)
ENERGY = (2, 1, -2, 0, 0, 0)
POWER = (2, 1, -3, 0, 0, 0)
VELOCITY = (1, 0, -1, 0, 0, 0)
ACCELERATION = (1, 0, -2, 0, 0, 0)
FLOW = (3, 0, -1, 0, 0, 0)
DENSITY = (-3, 1, 0, 0, 0, 0)
MOMENT_OF_INERTIA = (4, 1, 0, 0, 0, 0)
SECTION_MODULUS = (3, 0, 0, 0, 0, 0)
LINE_LOAD = (0, 1, -2, 0, 0, 0)
AREA_LOAD = (-1, 1, -2, 0, 0, 0)
THERMAL_EXPANSION = (0, 0, 0, -1, 0, 0)
CONDUCTIVITY = (1, 1, -3, -1, 0, 0)
HEAT_TRANSFER = (0, 1, -3, -1, 0, 0)
VOLTAGE = (2, 1, -3, 0, 0, -1)
RESISTANCE = (2, 1, -3, 0, 0, -2)

# canonical name -> (dimension, factor to SI base, factor is exact by definition)
_UNITS: dict[str, tuple[tuple[int, ...], float, bool]] = {
    # length
    "m": (LENGTH, 1.0, True),
    "mm": (LENGTH, 1e-3, True),
    "cm": (LENGTH, 1e-2, True),
    "km": (LENGTH, 1e3, True),
    "um": (LENGTH, 1e-6, True),
    "in": (LENGTH, 0.0254, True),
    "ft": (LENGTH, 0.3048, True),
    "yd": (LENGTH, 0.9144, True),
    "mi": (LENGTH, 1609.344, True),
    "mil": (LENGTH, 2.54e-5, True),
    # area
    "m2": (AREA, 1.0, True),
    "mm2": (AREA, 1e-6, True),
    "cm2": (AREA, 1e-4, True),
    "in2": (AREA, 0.00064516, True),
    "ft2": (AREA, 0.09290304, True),
    "yd2": (AREA, 0.83612736, True),
    # volume
    "m3": (VOLUME, 1.0, True),
    "l": (VOLUME, 1e-3, True),
    "ml": (VOLUME, 1e-6, True),
    "cm3": (VOLUME, 1e-6, True),
    "in3": (VOLUME, 1.6387064e-5, True),
    "ft3": (VOLUME, 0.028316846592, True),
    "gal_us": (VOLUME, 3.785411784e-3, True),
    "gal_uk": (VOLUME, 4.54609e-3, True),
    "bbl": (VOLUME, 0.158987294928, True),
    # mass
    "kg": (MASS, 1.0, True),
    "g": (MASS, 1e-3, True),
    "mg": (MASS, 1e-6, True),
    "t": (MASS, 1e3, True),
    "lb": (MASS, 0.45359237, True),
    "oz": (MASS, 0.028349523125, True),
    "slug": (MASS, 14.593902937206364, False),
    "ton_us": (MASS, 907.18474, True),
    "ton_uk": (MASS, 1016.0469088, True),
    # time
    "s": (TIME, 1.0, True),
    "min": (TIME, 60.0, True),
    "h": (TIME, 3600.0, True),
    "day": (TIME, 86400.0, True),
    "ms": (TIME, 1e-3, True),
    # angle
    "rad": (ANGLE, 1.0, True),
    "deg": (ANGLE, math.pi / 180.0, False),
    "grad": (ANGLE, math.pi / 200.0, False),
    # force
    "n": (FORCE, 1.0, True),
    "kn": (FORCE, 1e3, True),
    "mn": (FORCE, 1e6, True),
    "kgf": (FORCE, 9.80665, True),
    "tf": (FORCE, 9806.65, True),
    "lbf": (FORCE, 4.4482216152605, True),
    "kip": (FORCE, 4448.2216152605, True),
    # pressure, stress
    "pa": (PRESSURE, 1.0, True),
    "kpa": (PRESSURE, 1e3, True),
    "mpa": (PRESSURE, 1e6, True),
    "gpa": (PRESSURE, 1e9, True),
    "bar": (PRESSURE, 1e5, True),
    "mbar": (PRESSURE, 1e2, True),
    "atm": (PRESSURE, 101325.0, True),
    "torr": (PRESSURE, 101325.0 / 760.0, False),
    "psi": (PRESSURE, 6894.757293168361, True),
    "ksi": (PRESSURE, 6894757.293168361, True),
    "psf": (PRESSURE, 47.88025898033584, True),
    "ksf": (PRESSURE, 47880.25898033584, True),
    # moment, torque
    "n*m": (MOMENT, 1.0, True),
    "kn*m": (MOMENT, 1e3, True),
    "n*mm": (MOMENT, 1e-3, True),
    "kn*mm": (MOMENT, 1.0, True),
    "lbf*ft": (MOMENT, 1.3558179483314004, True),
    "lbf*in": (MOMENT, 0.1129848290276167, True),
    "kip*ft": (MOMENT, 1355.8179483314004, True),
    "kip*in": (MOMENT, 112.9848290276167, True),
    # energy
    "j": (ENERGY, 1.0, True),
    "kj": (ENERGY, 1e3, True),
    "mj": (ENERGY, 1e6, True),
    "kwh": (ENERGY, 3.6e6, True),
    "btu": (ENERGY, 1055.05585262, True),
    "ft*lbf": (ENERGY, 1.3558179483314004, True),
    "cal": (ENERGY, 4.184, True),
    "kcal": (ENERGY, 4184.0, True),
    # power
    "w": (POWER, 1.0, True),
    "kw": (POWER, 1e3, True),
    "mw": (POWER, 1e6, True),
    "hp": (POWER, 745.6998715822702, True),
    "btu/h": (POWER, 0.2930710701722222, False),
    # velocity
    "m/s": (VELOCITY, 1.0, True),
    "mm/s": (VELOCITY, 1e-3, True),
    "km/h": (VELOCITY, 1 / 3.6, True),
    "ft/s": (VELOCITY, 0.3048, True),
    "ft/min": (VELOCITY, 0.00508, True),
    "mph": (VELOCITY, 0.44704, True),
    "knot": (VELOCITY, 1852.0 / 3600.0, True),
    # acceleration
    "m/s2": (ACCELERATION, 1.0, True),
    "ft/s2": (ACCELERATION, 0.3048, True),
    "g0": (ACCELERATION, 9.80665, True),
    # volumetric flow
    "m3/s": (FLOW, 1.0, True),
    "m3/h": (FLOW, 1 / 3600.0, True),
    "l/s": (FLOW, 1e-3, True),
    "l/min": (FLOW, 1e-3 / 60.0, True),
    "gpm": (FLOW, 3.785411784e-3 / 60.0, True),
    "cfm": (FLOW, 0.028316846592 / 60.0, True),
    # density
    "kg/m3": (DENSITY, 1.0, True),
    "g/cm3": (DENSITY, 1e3, True),
    "lb/ft3": (DENSITY, 16.01846337396014, True),
    "lb/in3": (DENSITY, 27679.904710203122, True),
    "kn/m3": (DENSITY, 101.97162129779283, True),
    # second moment of area, section modulus
    "m4": (MOMENT_OF_INERTIA, 1.0, True),
    "mm4": (MOMENT_OF_INERTIA, 1e-12, True),
    "cm4": (MOMENT_OF_INERTIA, 1e-8, True),
    "in4": (MOMENT_OF_INERTIA, 4.162314256e-7, True),
    "m3_section": (SECTION_MODULUS, 1.0, True),
    "mm3": (SECTION_MODULUS, 1e-9, True),
    "cm3_section": (SECTION_MODULUS, 1e-6, True),
    "in3_section": (SECTION_MODULUS, 1.6387064e-5, True),
    # distributed loads
    "n/m": (LINE_LOAD, 1.0, True),
    "kn/m": (LINE_LOAD, 1e3, True),
    "kn/mm": (LINE_LOAD, 1e6, True),
    "lbf/ft": (LINE_LOAD, 14.593902937206364, True),
    "kip/ft": (LINE_LOAD, 14593.902937206364, True),
    "plf": (LINE_LOAD, 14.593902937206364, True),
    "klf": (LINE_LOAD, 14593.902937206364, True),
    "n/m2": (AREA_LOAD, 1.0, True),
    "kn/m2": (AREA_LOAD, 1e3, True),
    "kgf/m2": (AREA_LOAD, 9.80665, True),
    "lbf/ft2": (AREA_LOAD, 47.88025898033584, True),
    "kip/ft2": (AREA_LOAD, 47880.25898033584, True),
    "hpa": (PRESSURE, 1e2, True),
    # thermal
    "w/m/k": (CONDUCTIVITY, 1.0, True),
    "btu/h/ft/f": (CONDUCTIVITY, 1.7307346663701015, False),
    "w/m2/k": (HEAT_TRANSFER, 1.0, True),
    "btu/h/ft2/f": (HEAT_TRANSFER, 5.678263341113487, False),
    "/k": (THERMAL_EXPANSION, 1.0, True),
    "/c": (THERMAL_EXPANSION, 1.0, True),
    "/f": (THERMAL_EXPANSION, 1.8, True),
    # electrical
    "a": (CURRENT, 1.0, True),
    "ma": (CURRENT, 1e-3, True),
    "ka": (CURRENT, 1e3, True),
    "coulomb": (CHARGE, 1.0, True),
    "v": (VOLTAGE, 1.0, True),
    "kv": (VOLTAGE, 1e3, True),
    "ohm": (RESISTANCE, 1.0, True),
    "va": (POWER, 1.0, True),
    "kva": (POWER, 1e3, True),
    "va/m2": (AREA_LOAD, 1.0, True),
    # dimensionless counts
    "pcs": (DIMENSIONLESS, 1.0, True),
    "ea": (DIMENSIONLESS, 1.0, True),
    "unit": (DIMENSIONLESS, 1.0, True),
    "pct": (DIMENSIONLESS, 0.01, True),
    "amp": (CURRENT, 1.0, True), "amps": (CURRENT, 1.0, True), "ampere": (CURRENT, 1.0, True),
    "volt": (VOLTAGE, 1.0, True), "volts": (VOLTAGE, 1.0, True), "vdc": (VOLTAGE, 1.0, True),
    "kohm": (RESISTANCE, 1e3, True), "megohm": (RESISTANCE, 1e6, True),
    "%": (DIMENSIONLESS, 0.01, True),
    "ratio": (DIMENSIONLESS, 1.0, True),
}

# absolute temperature units are affine, handled separately
_TEMPERATURE_UNITS = {"k", "c", "f", "degc", "degf", "°c", "°f", "celsius", "fahrenheit", "kelvin"}
_DELTA_TEMPERATURE_UNITS = {"delta_c": ("k", 1.0), "delta_f": ("k", 5.0 / 9.0), "delta_k": ("k", 1.0)}

_ALIASES = {
    # spelling variants seen in engineering documents
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
    "centimeter": "cm", "centimeters": "cm", "centimetre": "cm",
    "kilometer": "km", "kilometers": "km", "kilometre": "km",
    "inch": "in", "inches": "in", '"': "in", "″": "in",
    "foot": "ft", "feet": "ft", "'": "ft", "′": "ft",
    "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi",
    "sqm": "m2", "sqft": "ft2", "sf": "ft2", "squarefoot": "ft2", "squaremeter": "m2",
    "sqin": "in2", "squareinch": "in2",
    "cubicmeter": "m3", "cubicfoot": "ft3", "cuft": "ft3", "cuf": "ft3",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l", "lt": "l",
    "kilogram": "kg", "kilograms": "kg", "kgs": "kg",
    "gram": "g", "grams": "g",
    "tonne": "t", "tonnes": "t", "metricton": "t",
    "pound": "lb", "pounds": "lb", "lbs": "lb",
    "second": "s", "seconds": "s", "sec": "s",
    "minute": "min", "minutes": "min", "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
    "newton": "n", "newtons": "n",
    "kilonewton": "kn", "kilonewtons": "kn",
    "meganewton": "mn", "meganewtons": "mn",
    "kilogramforce": "kgf", "kg-f": "kgf",
    "poundforce": "lbf", "poundsforce": "lbf",
    "kips": "kip", "kilopound": "kip",
    "pascal": "pa", "pascals": "pa",
    "kilopascal": "kpa", "kilopascals": "kpa",
    "megapascal": "mpa", "megapascals": "mpa",
    "gigapascal": "gpa", "gigapascals": "gpa",
    "psi_g": "psi", "psig": "psi",
    "joule": "j", "joules": "j", "kilojoule": "kj",
    "watt": "w", "watts": "w", "kilowatt": "kw", "kilowatts": "kw",
    "horsepower": "hp",
    "degree": "deg", "degrees": "deg", "°": "deg",
    "radian": "rad", "radians": "rad",
    "percent": "%",
}

# normalisation of the characters used to write compound units
_UNIT_TEXT_RE = re.compile(r"\s+")


def normalize_unit(text: str) -> str:
    """Returns the canonical key for a unit string, or "" when unknown."""
    if text is None:
        return ""
    unit = str(text).strip()
    unit = unit.replace("−", "-").replace("·", "*").replace("×", "*").replace("⋅", "*")
    unit = unit.replace("²", "2").replace("³", "3").replace("^", "")
    # "kN m" / "lbf ft" write a product with a space
    if " " in unit or "\t" in unit:
        parts = [part for part in _UNIT_TEXT_RE.split(unit.strip()) if part]
        if len(parts) == 2 and normalize_unit(parts[0]) and normalize_unit(parts[1]):
            unit = "*".join(parts)
    unit = unit.replace(" ", "")
    unit = _UNIT_TEXT_RE.sub("", unit)
    unit = unit.rstrip(".")
    lower = unit.lower()
    if lower in _TEMPERATURE_UNITS:
        return {"°c": "c", "degc": "c", "celsius": "c", "°f": "f", "degf": "f",
                "fahrenheit": "f", "kelvin": "k"}.get(lower, lower)
    if lower in _DELTA_TEMPERATURE_UNITS:
        return lower
    if lower in _UNITS:
        return lower
    if lower in _ALIASES:
        return _ALIASES[lower]
    # "kn m" / "kn.m" / "kN*m" / "n-m" all mean the same compound unit
    dashed = lower.replace("-", "*").replace(".", "*")
    for candidate in (dashed, dashed.replace("*", ""), dashed.replace("*", "-")):
        if candidate in _UNITS:
            return candidate
    return ""


def is_known(unit: str) -> bool:
    return bool(normalize_unit(unit))


def suggest(unit: str) -> list[str]:
    """Close matches for an unknown unit, so the agent can correct itself."""
    return difflib.get_close_matches(str(unit).lower(), list(_UNITS) + list(_ALIASES), n=5, cutoff=0.6)


class UnitError(ValueError):
    """Raised when a conversion cannot be carried out deterministically."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra

    def as_dict(self) -> dict:
        return {"ok": False, "error": self.code, "message": self.message, **self.extra}


def dimension_of(unit: str) -> tuple[int, ...] | None:
    key = normalize_unit(unit)
    if key in _UNITS:
        return _UNITS[key][0]
    if key in _TEMPERATURE_UNITS:
        return TEMPERATURE
    return None


def _to_kelvin(value: float, key: str) -> float:
    if key == "k":
        return value
    if key == "c":
        return value + 273.15
    if key == "f":
        return (value - 32.0) * 5.0 / 9.0 + 273.15
    raise UnitError("unknown_unit", f"unknown temperature unit: {key}")


def _from_kelvin(value: float, key: str) -> float:
    if key == "k":
        return value
    if key == "c":
        return value - 273.15
    if key == "f":
        return (value - 273.15) * 9.0 / 5.0 + 32.0
    raise UnitError("unknown_unit", f"unknown temperature unit: {key}")


def convert(value: float, from_unit: str, to_unit: str) -> dict:
    """Converts a value between units, exactly as far as the table allows.

    Raises UnitError with a machine-readable code when the conversion is not
    possible: unknown unit, dimension mismatch, or a non-finite value.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise UnitError("not_a_number", f"value is not a number: {value!r}") from None
    if not math.isfinite(number):
        raise UnitError("not_finite", "value must be a finite number")

    src, dst = normalize_unit(from_unit), normalize_unit(to_unit)
    if not src:
        raise UnitError("unknown_unit", f"unknown unit: {from_unit!r}", suggestions=suggest(from_unit))
    if not dst:
        raise UnitError("unknown_unit", f"unknown unit: {to_unit!r}", suggestions=suggest(to_unit))

    if src in _TEMPERATURE_UNITS or dst in _TEMPERATURE_UNITS:
        if src not in _TEMPERATURE_UNITS or dst not in _TEMPERATURE_UNITS:
            raise UnitError("affine_mismatch", "a temperature is being converted to or from a non-temperature unit")
        kelvin = _to_kelvin(number, src)
        if kelvin < 0:
            raise UnitError("below_absolute_zero", "result is below absolute zero")
        out = _from_kelvin(kelvin, dst)
        return {"ok": True, "value": out, "unit": dst, "exact": True, "kind": "absolute_temperature"}

    if src in _DELTA_TEMPERATURE_UNITS or dst in _DELTA_TEMPERATURE_UNITS:
        if src not in _DELTA_TEMPERATURE_UNITS or dst not in _DELTA_TEMPERATURE_UNITS:
            raise UnitError("affine_mismatch", "a temperature difference cannot be converted to a non-temperature unit")
        _, src_factor = _DELTA_TEMPERATURE_UNITS[src]
        _, dst_factor = _DELTA_TEMPERATURE_UNITS[dst]
        return {"ok": True, "value": number * src_factor / dst_factor, "unit": dst, "exact": True, "kind": "temperature_difference"}

    src_dim, src_factor, src_exact = _UNITS[src]
    dst_dim, dst_factor, dst_exact = _UNITS[dst]
    if src_dim != dst_dim:
        raise UnitError(
            "dimension_mismatch",
            f"{from_unit} and {to_unit} measure different quantities",
            from_dimension=list(src_dim),
            to_dimension=list(dst_dim),
        )
    out = number * src_factor / dst_factor
    if not math.isfinite(out):
        raise UnitError("not_finite", "conversion result is not finite")
    return {"ok": True, "value": out, "unit": dst, "exact": src_exact and dst_exact, "kind": "linear"}


def format_value(value: float, significant: int = 6) -> str:
    """Formats a number without exponent noise for small and large magnitudes."""
    if value == 0:
        return "0"
    magnitude = abs(value)
    if 1e-3 <= magnitude < 1e7:
        return f"{value:.{significant}g}"
    return f"{value:.{significant}e}"


def describe(unit: str) -> dict:
    """Machine-readable description of a unit, for tool output."""
    key = normalize_unit(unit)
    if not key:
        return {"unit": unit, "known": False, "suggestions": suggest(unit)}
    if key in _TEMPERATURE_UNITS:
        return {"unit": key, "known": True, "kind": "absolute_temperature"}
    if key in _DELTA_TEMPERATURE_UNITS:
        return {"unit": key, "known": True, "kind": "temperature_difference"}
    dim, factor, exact = _UNITS[key]
    return {"unit": key, "known": True, "dimension": list(dim), "si_factor": factor, "exact": exact}
