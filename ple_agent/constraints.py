"""Deterministic constraint checks.

Three families, each of which can fail an answer on its own:

* unit / dimension  - a written equality whose two sides do not agree after an
  exact conversion ("50 lbf = 222 N" fails), or a comparison across different
  dimensions;
* specification     - a cited clause value that contradicts the local reference
  table, or a citation the table cannot confirm (reported as `unverified`,
  never silently passed);
* sign / equilibrium - a force or moment sum that does not close within its
  tolerance, e.g. a reversed sign in a free-body diagram.

The checks return a flat list of violations plus a list of items the harness
could not verify. The reflection step feeds only the violations back.
"""

from __future__ import annotations

import re

from . import reference as reference_table
from . import units as unit_table

_TOKEN_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*([A-Za-z%°][A-Za-z0-9%°*/^·.\-]{0,14})")
_EQUALS_RE = re.compile(r"(?<![<>!=])=(?!=)|≈")
_CITATION_CONTEXT_RE = re.compile(
    r"\b(ACI|ASCE|AISC|NEC|NFPA|ASME|IBC)\s*[- ]?(\d{1,4}(?:-\d{1,4})?)\s*"
    r"(?:§\s*|Section\s+|Sec\.\s+|Table\s+|Chapter\s+)?([A-Z]?\d+(?:\.\d+)*(?:\([A-Za-z0-9]{1,3}\))*)",
    re.IGNORECASE,
)
_RELATIONS = ("<=", ">=", "==", "<", ">", "≤", "≥")
_RELATION_MAP = {"<=": "<=", "≤": "<=", ">=": ">=", "≥": ">=", "==": "==", "<": "<", ">": ">"}

# Violation kinds the harness may act on without a doubt. `unit_dimension` and
# `specification` findings are reported but never block: a line can put two
# different quantities next to one `=` legitimately ("L = 6 m, E = 200 GPa"),
# and a seed-table entry can be out of date. Blocking on those would make a
# small model rewrite a correct answer.
STRICT_KINDS = frozenset({"unit_conversion", "equilibrium", "constraint"})


def _tokens(text: str) -> list[dict]:
    found = []
    for match in _TOKEN_RE.finditer(text):
        unit = _longest_known_unit(match.group(2))
        if not unit:
            continue
        found.append({
            "value": float(match.group(1)),
            "unit": unit,
            "start": match.start(),
            "end": match.end(),
            "text": match.group(0).strip(),
        })
    return found


def _longest_known_unit(candidate: str) -> str:
    text = candidate.strip().rstrip(",;:)]}.")
    if not text:
        return ""
    if unit_table.is_known(text):
        return unit_table.normalize_unit(text)
    words = text.split()
    for size in range(min(len(words), 3), 0, -1):
        probe = " ".join(words[:size])
        if unit_table.is_known(probe):
            return unit_table.normalize_unit(probe)
    return ""


def _same_line(text: str, left: int, right: int) -> bool:
    return "\n" not in text[left:right]


def _normalise(text: str) -> str:
    """Unifies the minus signs and the approximation sign documents use."""
    return (text.replace("\u2212", "-").replace("\u2013", "-")
                .replace("\u2248", "=").replace("\uff1d", "="))


def _segment_start(text: str, position: int) -> int:
    start = 0
    for delimiter in (",", ";", "(", "\n"):
        index = text.rfind(delimiter, 0, position)
        if index >= 0:
            start = max(start, index + 1)
    return start


def _unit_equalities(text: str, tolerance: float) -> tuple[list[dict], list[dict], int]:
    """Checks `A unit = B unit` statements whose two sides stand alone.

    A statement is checked only when the left value is the only number in its
    segment and nothing but spaces sits between each value and the `=`. That
    keeps `w = 6 kN/m, M = wL^2/8 = 27 kN*m` and `ΣF = -5 kN + 5 kN = 0 N` out of
    the check, while `50 lbf = 250 N` still fails.
    """
    text = _normalise(text)
    tokens = _tokens(text)
    violations: list[dict] = []
    unverified: list[dict] = []
    checked = 0
    for sign in _EQUALS_RE.finditer(text):
        left = next((t for t in reversed(tokens) if t["end"] <= sign.start()), None)
        right = next((t for t in tokens if t["start"] >= sign.end()), None)
        if not left or not right:
            continue
        if not _same_line(text, left["end"], right["start"]):
            continue
        if text[left["end"]:sign.start()].strip() or text[sign.end():right["start"]].strip():
            continue
        if any(ch.isdigit() for ch in text[_segment_start(text, left["start"]):left["start"]]):
            continue
        try:
            converted = unit_table.convert(left["value"], left["unit"], right["unit"])
        except unit_table.UnitError as exc:
            if exc.code == "dimension_mismatch":
                unverified.append({
                    "kind": "unit_dimension",
                    "detail": f"{left['text']} and {right['text']} measure different quantities",
                    "left": {"value": left["value"], "unit": left["unit"]},
                    "right": {"value": right["value"], "unit": right["unit"]},
                })
            continue
        checked += 1
        allowed = max(abs(right["value"]) * tolerance, 1e-9)
        if abs(converted["value"] - right["value"]) > allowed:
            violations.append({
                "kind": "unit_conversion",
                "detail": (
                    f"{left['text']} = {right['text']} is wrong: "
                    f"{left['value']:g} {left['unit']} is {unit_table.format_value(converted['value'])} {right['unit']}"
                ),
                "left": {"value": left["value"], "unit": left["unit"]},
                "expected": converted["value"],
                "stated": right["value"],
            })
    return violations, unverified, checked


def _citation_checks(text: str) -> tuple[list[dict], list[dict], int]:
    violations: list[dict] = []
    unverified: list[dict] = []
    checked = 0
    for match in _CITATION_CONTEXT_RE.finditer(text):
        standard = match.group(1).upper()
        edition = match.group(2)
        clause = match.group(3)
        tail = text[match.end():match.end() + 160]
        value_match = _TOKEN_RE.search(tail)
        value = float(value_match.group(1)) if value_match else None
        unit = _longest_known_unit(value_match.group(2)) if value_match else ""
        status = reference_table.citation_status(f"{standard} {edition}", clause, value, unit or None)
        checked += 1
        if status["status"] == "mismatch":
            violations.append({
                "kind": "specification",
                "detail": (
                    f"{match.group(0)}: cited value does not match the local reference table "
                    f"({status.get('table_value')} {status.get('table_unit')} for '{status.get('quantity')}')"
                ),
                "citation": match.group(0),
                "cited": {"value": value, "unit": unit},
                "table": {"value": status.get("table_value"), "unit": status.get("table_unit")},
            })
        elif status["status"] == "unverified":
            unverified.append({"kind": "specification", "citation": match.group(0), "note": status["note"]})
        elif status["status"] == "needs_confirmation":
            unverified.append({
                "kind": "specification",
                "citation": match.group(0),
                "note": f"seed entry from {status.get('edition')}; confirm the edition the task adopts",
            })
    return violations, unverified, checked


def _explicit_checks(checks: list[dict] | None, tolerance: float) -> tuple[list[dict], list[dict], int]:
    violations: list[dict] = []
    unverified: list[dict] = []
    checked = 0
    for index, check in enumerate(checks or []):
        name = check.get("name") or f"check[{index}]"
        lhs = check.get("lhs") or {}
        rhs = check.get("rhs") or {}
        relation = _RELATION_MAP.get(str(check.get("relation", "==")).strip(), "==")
        try:
            left = unit_table.convert(float(lhs.get("value")), lhs.get("unit"), rhs.get("unit"))
            right_value = float(rhs.get("value"))
        except (unit_table.UnitError, TypeError, ValueError) as exc:
            message = exc.message if isinstance(exc, unit_table.UnitError) else "value or unit missing"
            unverified.append({"kind": "constraint", "name": name, "note": f"cannot evaluate: {message}"})
            continue
        checked += 1
        left_value = left["value"]
        scale = max(abs(right_value), abs(left_value), 1e-12)
        ok = {
            "<=": left_value <= right_value + scale * 1e-9,
            ">=": left_value >= right_value - scale * 1e-9,
            "<": left_value < right_value,
            ">": left_value > right_value,
            "==": abs(left_value - right_value) <= scale * tolerance,
        }[relation]
        if not ok:
            violations.append({
                "kind": "constraint",
                "name": name,
                "detail": (
                    f"{name}: {unit_table.format_value(left_value)} {rhs.get('unit')} "
                    f"{relation} {unit_table.format_value(right_value)} {rhs.get('unit')} is false"
                ),
                "lhs": {"value": left_value, "unit": rhs.get("unit")},
                "relation": relation,
                "rhs": {"value": right_value, "unit": rhs.get("unit")},
            })
    return violations, unverified, checked


def _equilibrium_checks(equilibrium: dict | None) -> tuple[list[dict], int]:
    if not equilibrium:
        return [], 0
    tolerance = float(equilibrium.get("tolerance", 1e-6))
    unit = equilibrium.get("unit", "")
    violations: list[dict] = []
    checked = 0
    labels = {"fx": "ΣFx", "fy": "ΣFy", "fz": "ΣFz", "mx": "ΣMx", "my": "ΣMy", "mz": "ΣMz"}
    for key, label in labels.items():
        if key not in equilibrium or equilibrium[key] is None:
            continue
        try:
            residual = float(equilibrium[key])
        except (TypeError, ValueError):
            continue
        checked += 1
        if abs(residual) > tolerance:
            violations.append({
                "kind": "equilibrium",
                "detail": f"{label} = {residual:g} {unit} does not close within {tolerance:g} {unit}",
                "component": key,
                "residual": residual,
                "tolerance": tolerance,
            })
    return violations, checked


def check_constraints(text: str = "", checks: list[dict] | None = None, equilibrium: dict | None = None,
                      tolerance: float = 5e-3, text_tolerance: float = 2e-2) -> dict:
    """Runs every deterministic check and returns violations and open items.

    `tolerance` applies to explicit comparisons the model asked for;
    `text_tolerance` is looser because a written statement is often rounded
    ("1 in = 25 mm" is 1.6% off and is not an error).
    """
    unit_violations, unit_unverified, unit_checked = _unit_equalities(text or "", text_tolerance)
    citation_violations, unverified, citation_checked = _citation_checks(text or "")
    explicit_violations, explicit_unverified, explicit_checked = _explicit_checks(checks, tolerance)
    equilibrium_violations, equilibrium_checked = _equilibrium_checks(equilibrium)

    violations = unit_violations + citation_violations + explicit_violations + equilibrium_violations
    return {
        "ok": not violations,
        "violations": violations,
        "blocking": [v for v in violations if v.get("kind") in STRICT_KINDS],
        "unverified": unit_unverified + unverified + explicit_unverified,
        "checked": {
            "unit_equalities": unit_checked,
            "citations": citation_checked,
            "constraint_checks": explicit_checked,
            "equilibrium": equilibrium_checked,
        },
    }


def violation_signature(result: dict, blocking_only: bool = True) -> str:
    """Stable key used to notice that a reflection round changed nothing."""
    items = result.get("blocking", []) if blocking_only else result.get("violations", [])
    parts = sorted(f"{v.get('kind')}:{v.get('detail', '')[:80]}" for v in items)
    return "|".join(parts)
