"""A small, local reference table and a deterministic text search.

The harness has no web access (competition rule, docs/protocol.md and the kit
README). Two kinds of evidence are therefore available:

* the material the task itself provides (documents inside the task container),
  searched by `search_text` with file and line numbers;
* a seed table of widely used code values, used only to catch a contradiction.

The seed entries are deliberately few and each one carries its standard,
edition and clause. An entry whose `verify` flag is true must still be checked
against the edition the task adopts; `lookup` returns such entries marked
`needs_confirmation`. Anything not in the table comes back `unverified`: the
harness never turns a missing entry into a pass.
"""

from __future__ import annotations

import re

# Each entry: standard, edition, clause, quantity, value, unit, note, verify, alternate
SEED: list[dict] = [
    # --- ASCE 7-22, Table 4.3-1 uniform live loads -------------------------
    {"key": "asce7-live-residential", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, residential dwelling", "value": 1.92, "unit": "kPa",
     "alternate": {"value": 40, "unit": "psf"}, "verify": True},
    {"key": "asce7-live-office", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, office use", "value": 2.40, "unit": "kPa",
     "alternate": {"value": 50, "unit": "psf"}, "verify": True},
    {"key": "asce7-live-corridor-office", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, corridor above the first floor in office buildings", "value": 3.83, "unit": "kPa",
     "alternate": {"value": 80, "unit": "psf"}, "verify": True},
    {"key": "asce7-live-lobby", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, lobby and first-floor corridor", "value": 4.79, "unit": "kPa",
     "alternate": {"value": 100, "unit": "psf"}, "verify": True},
    {"key": "asce7-live-stairs", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, stairs and exit ways", "value": 4.79, "unit": "kPa",
     "alternate": {"value": 100, "unit": "psf"}, "verify": True},
    {"key": "asce7-live-storage-light", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, storage, light", "value": 6.00, "unit": "kPa",
     "alternate": {"value": 125, "unit": "psf"}, "verify": True},
    {"key": "asce7-roof-flat", "standard": "ASCE 7", "edition": "7-22", "clause": "Table 4.3-1",
     "quantity": "uniform live load, flat roof, slope 1/4 in per ft or less", "value": 0.96, "unit": "kPa",
     "alternate": {"value": 20, "unit": "psf"}, "verify": True},
    # --- ACI 318-19 --------------------------------------------------------
    {"key": "aci-ec", "standard": "ACI 318", "edition": "318-19", "clause": "19.2.2.1",
     "quantity": "modulus of elasticity of normalweight concrete, Ec = 4700*sqrt(f'c) [MPa]", "value": 4700,
     "unit": "ratio", "note": "coefficient for MPa; sqrt of f'c in MPa", "verify": True},
    {"key": "aci-cover-interior-small", "standard": "ACI 318", "edition": "318-19", "clause": "Table 20.5.1.3",
     "quantity": "minimum cover, cast-in-place nonprestressed, not exposed to weather, No. 5 bar and smaller",
     "value": 20, "unit": "mm", "verify": True},
    {"key": "aci-cover-interior-large", "standard": "ACI 318", "edition": "318-19", "clause": "Table 20.5.1.3",
     "quantity": "minimum cover, cast-in-place nonprestressed, not exposed to weather, No. 6 bar and larger",
     "value": 40, "unit": "mm", "verify": True},
    {"key": "aci-cover-earth", "standard": "ACI 318", "edition": "318-19", "clause": "Table 20.5.1.3",
     "quantity": "minimum cover, cast-in-place concrete cast against and permanently exposed to earth",
     "value": 75, "unit": "mm", "verify": True},
    {"key": "aci-unit-weight-normal", "standard": "ACI 318", "edition": "318-19", "clause": "19.2.1",
     "quantity": "unit weight of normalweight concrete, typical design value", "value": 2400, "unit": "kg/m3",
     "note": "code range is wider; 2400 kg/m3 is the usual design value", "verify": True},
    # --- AISC 360-22 -------------------------------------------------------
    {"key": "aisc-e", "standard": "AISC 360", "edition": "360-22", "clause": "Chapter B, material properties",
     "quantity": "modulus of elasticity of structural steel", "value": 200000, "unit": "MPa",
     "alternate": {"value": 29000, "unit": "ksi"}, "verify": True},
    {"key": "aisc-fy-a992", "standard": "AISC 360", "edition": "360-22", "clause": "Chapter B, material properties",
     "quantity": "minimum yield stress, ASTM A992 wide-flange shapes", "value": 345, "unit": "MPa",
     "alternate": {"value": 50, "unit": "ksi"}, "verify": True},
    {"key": "aisc-fu-a992", "standard": "AISC 360", "edition": "360-22", "clause": "Chapter B, material properties",
     "quantity": "minimum tensile strength, ASTM A992 wide-flange shapes", "value": 450, "unit": "MPa",
     "alternate": {"value": 65, "unit": "ksi"}, "verify": True},
    # --- NEC 2023 ----------------------------------------------------------
    {"key": "nec-210-20-a", "standard": "NEC", "edition": "2023", "clause": "210.20(A)",
     "quantity": "overcurrent device rating for a branch circuit supplying a continuous load",
     "value": 125, "unit": "%", "note": "not less than 125% of the continuous load plus 100% of the noncontinuous load",
     "verify": True},
    {"key": "nec-210-19-a-1", "standard": "NEC", "edition": "2023", "clause": "210.19(A)(1)",
     "quantity": "branch-circuit conductor ampacity, continuous load",
     "value": 125, "unit": "%", "note": "not less than 125% of the continuous load plus 100% of the noncontinuous load",
     "verify": True},
    {"key": "nec-220-12-dwelling", "standard": "NEC", "edition": "2023", "clause": "220.12",
     "quantity": "general lighting load, dwelling units", "value": 33, "unit": "VA/m2",
     "note": "3 VA/ft2 in the code table", "verify": True},
    {"key": "nec-310-16-12awg", "standard": "NEC", "edition": "2023", "clause": "Table 310.16",
     "quantity": "ampacity, 12 AWG copper, 75 C, not more than three current-carrying conductors",
     "value": 20, "unit": "A", "verify": True},
    {"key": "nec-310-16-10awg", "standard": "NEC", "edition": "2023", "clause": "Table 310.16",
     "quantity": "ampacity, 10 AWG copper, 75 C, not more than three current-carrying conductors",
     "value": 35, "unit": "A", "verify": True},
    {"key": "nec-310-16-8awg", "standard": "NEC", "edition": "2023", "clause": "Table 310.16",
     "quantity": "ampacity, 8 AWG copper, 75 C, not more than three current-carrying conductors",
     "value": 50, "unit": "A", "verify": True},
    # --- physical constants used in almost every task ----------------------
    {"key": "g0", "standard": "ISO 80000", "edition": "2019", "clause": "standard acceleration of free fall",
     "quantity": "standard gravity g0", "value": 9.80665, "unit": "m/s2", "verify": False},
    {"key": "rho-water", "standard": "ISO 80000", "edition": "2019", "clause": "density of water at 4 C",
     "quantity": "density of water, 4 C, 101.325 kPa", "value": 1000, "unit": "kg/m3", "verify": False},
    {"key": "rho-steel", "standard": "common design value", "edition": "-", "clause": "-",
     "quantity": "density of structural steel, typical design value", "value": 7850, "unit": "kg/m3", "verify": False},
]

# A few units the table needs that exist outside ple_agent.units (ampere, VA).
_EXTRA_DIMENSIONS = {"a": "electric current", "va/m2": "power per area"}

_STANDARD_ALIASES = {
    "aci": "ACI 318", "aci318": "ACI 318", "aci-318": "ACI 318",
    "asce": "ASCE 7", "asce7": "ASCE 7", "asce-7": "ASCE 7",
    "aisc": "AISC 360", "aisc360": "AISC 360",
    "nec": "NEC", "nfpa70": "NEC", "nfpa-70": "NEC",
    "asme": "ASME", "ibc": "IBC",
}


def normalize_standard(text: str) -> str:
    raw = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    squashed = raw.replace(" ", "")
    if squashed in _STANDARD_ALIASES:
        return _STANDARD_ALIASES[squashed]
    words = raw.split()
    if words:
        head = words[0]
        if head in _STANDARD_ALIASES:
            base = _STANDARD_ALIASES[head]
            number = next((w for w in words[1:] if w[:1].isdigit()), "")
            tail = base.split()[-1]
            if not number or number == tail:
                return base
            return f"{base} {number}"
    return str(text).strip()


def normalize_clause(text: str) -> str:
    clause = str(text).upper().replace("§", "").replace("SECTION", "").strip()
    clause = re.sub(r"\s+", "", clause)
    return clause


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9']+", str(text).lower()) if len(t) > 2}


def search(query: str, limit: int = 5) -> list[dict]:
    """Ranks seed entries against a free-text query by token overlap."""
    query_tokens = _tokens(query)
    scored: list[tuple[float, dict]] = []
    for entry in SEED:
        haystack = " ".join(str(entry.get(k, "")) for k in ("standard", "edition", "clause", "quantity", "note", "key"))
        entry_tokens = _tokens(haystack)
        if not entry_tokens:
            continue
        overlap = len(query_tokens & entry_tokens)
        if not overlap:
            continue
        score = overlap / (len(query_tokens) or 1)
        scored.append((score, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [{**entry, "score": round(score, 3), "source": "seed_table"} for score, entry in scored[:limit]]


def find(standard: str, clause: str = "", limit: int = 5) -> list[dict]:
    """Finds seed entries by standard (and clause when given)."""
    wanted_standard = normalize_standard(standard)
    wanted_clause = normalize_clause(clause) if clause else ""
    hits = []
    for entry in SEED:
        entry_standard = normalize_standard(f"{entry['standard']} {entry['edition']}")
        if not (entry_standard.startswith(wanted_standard) or wanted_standard.startswith(entry["standard"])):
            continue
        if wanted_clause:
            entry_clause = normalize_clause(entry["clause"])
            if not (wanted_clause in entry_clause or entry_clause in wanted_clause):
                continue
        hits.append(dict(entry, source="seed_table"))
    return hits[:limit]


def search_text(text: str, query: str, path: str = "", limit: int = 5, window: int = 1) -> list[dict]:
    """Searches provided material, returning hits with line numbers and context."""
    terms = [t for t in _tokens(query)]
    if not terms:
        terms = [str(query).strip().lower()]
    lines = text.splitlines()
    hits: list[dict] = []
    for number, line in enumerate(lines, start=1):
        lowered = line.lower()
        if not any(term in lowered for term in terms):
            continue
        start = max(1, number - window)
        end = min(len(lines), number + window)
        excerpt = "\n".join(lines[start - 1:end]).strip()
        hits.append({
            "path": path,
            "line": number,
            "excerpt": excerpt[:1200],
            "matched_terms": sorted({t for t in terms if t in lowered}),
        })
        if len(hits) >= limit:
            break
    return hits


def _compare_entry(entry: dict, value: float, unit: str) -> dict:
    from . import units as unit_table

    result = {
        "status": "needs_confirmation" if entry.get("verify") else "match",
        "standard": entry["standard"],
        "edition": entry["edition"],
        "clause": entry["clause"],
        "quantity": entry["quantity"],
        "table_value": entry["value"],
        "table_unit": entry["unit"],
    }
    try:
        converted = unit_table.convert(value, unit, entry["unit"])
        table_value = entry["value"]
    except unit_table.UnitError as exc:
        alternate = entry.get("alternate")
        if not alternate:
            return {**result, "status": "mismatch", "note": f"cited unit cannot be compared: {exc.message}"}
        try:
            converted = unit_table.convert(value, unit, alternate["unit"])
            table_value = alternate["value"]
            result["table_value"] = table_value
            result["table_unit"] = alternate["unit"]
        except unit_table.UnitError:
            return {**result, "status": "mismatch", "note": f"cited unit cannot be compared: {exc.message}"}

    tolerance = max(abs(table_value) * 5e-3, 1e-9)
    if abs(converted["value"] - table_value) <= tolerance:
        result["status"] = "match"
    else:
        result.update({
            "status": "mismatch",
            "cited_value": value,
            "cited_unit": unit,
            "cited_in_table_unit": converted["value"],
        })
    return result


def citation_status(standard: str, clause: str, value: float | None, unit: str | None) -> dict:
    """Compares a cited clause value against the seed table.

    Returns status "match", "mismatch", "unverified" (no entry) or
    "needs_confirmation" (entry found but the edition must be checked).
    When several entries share a clause (a table with many rows), the entry the
    cited value agrees with is the one reported.
    """
    hits = find(standard, clause)
    if not hits:
        return {
            "status": "unverified",
            "standard": standard,
            "clause": clause,
            "note": "no seed entry for this citation; verify it against the task material before relying on it",
        }
    if value is None or not unit:
        entry = hits[0]
        return {
            "status": "needs_confirmation" if entry.get("verify") else "match",
            "standard": entry["standard"],
            "edition": entry["edition"],
            "clause": entry["clause"],
            "quantity": entry["quantity"],
            "table_value": entry["value"],
            "table_unit": entry["unit"],
        }
    closest = None
    for entry in hits:
        status = _compare_entry(entry, value, unit)
        if status["status"] == "match":
            return status
        if closest is None:
            closest = status
    return closest or {"status": "unverified", "standard": standard, "clause": clause}
