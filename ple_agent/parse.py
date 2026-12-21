"""Deterministic extraction of what a task asks for.

`parse_input` reads the instruction (and optionally a provided document) and
pulls out the quantities with units, the constraint sentences, the code
citations and the deliverable paths. It never decides engineering content: it
only makes the task's own words addressable, so the model plans on structure
instead of re-reading raw prose.
"""

from __future__ import annotations

import re

from . import units as unit_table

_NUMBER_UNIT_RE = re.compile(
    r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*"
    r"([a-zA-Z%°][a-zA-Z0-9%°*/^·.\- ]{0,14})"
)
_CONSTRAINT_RE = re.compile(
    r"(shall|must|should|not exceed|no more than|no less than|at least|at most|"
    r"minimum|maximum|max\.?|min\.?|≤|≥|<=|>=|limited to|within)",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(
    r"\b(ACI|ASCE|AISC|NEC|NFPA|ASME|IBC|ASTM|ASHRAE)\s*[- ]?(\d{1,4}(?:-\d{1,4})?)"
    r"(?:\s*(?:§\s*|Section\s+|Sec\.\s+|Table\s+|Chapter\s+)"
    r"([A-Z]?\d+(?:\.\d+)*(?:\([A-Za-z0-9]{1,3}\))*(?:\s*Table\s*[\d.\-]+)?))?",
    re.IGNORECASE,
)
_PATH_RE = re.compile(r"(?<![\w./])(/(?:[\w.\-]+/)*[\w.\-]+)")
_DELIVERABLE_LINE_RE = re.compile(
    r"(deliverable|write .*? to|save .*? as|submit|output/)", re.IGNORECASE
)
_REL_PATH_RE = re.compile(
    r"(?<![\w/])((?:[\w.\-]+/)*[\w.\-]+\.(?:txt|md|csv|json|yaml|yml|py|html|xml|docx|xlsx|pptx|pdf|dwg|dxf|ifc|svg|png))\b",
    re.IGNORECASE,
)
_DELIVERABLE_WORDS = re.compile(r"(deliverable|output|report|drawing|schedule|write .* to|save .* as)", re.IGNORECASE)
_FILE_EXTENSIONS = {
    ".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".py", ".html", ".xml",
    ".docx", ".xlsx", ".pptx", ".pdf", ".dwg", ".dxf", ".ifc", ".svg", ".png",
    ".zip", ".eml", ".idf", ".ply", ".cc", ".hh", ".ies", ".sec",
}


def _clean_unit(candidate: str) -> str:
    """Trims a unit candidate to the longest prefix that is a known unit."""
    text = candidate.strip().rstrip(",;:)]}.")
    if not text:
        return ""
    if unit_table.is_known(text):
        return unit_table.normalize_unit(text)
    parts = text.split()
    for size in range(len(parts), 0, -1):
        probe = " ".join(parts[:size])
        if unit_table.is_known(probe):
            return unit_table.normalize_unit(probe)
    return ""


def parse_input(text: str) -> dict:
    """Structures an instruction (or document text) deterministically."""
    text = text or ""
    quantities: list[dict] = []
    unrecognized: list[dict] = []
    for match in _NUMBER_UNIT_RE.finditer(text):
        raw_value, raw_unit = match.group(1), match.group(2)
        unit = _clean_unit(raw_unit)
        record = {"value": float(raw_value), "text": match.group(0).strip()[:60]}
        if unit:
            record["unit"] = unit
            quantities.append(record)
        elif raw_unit.strip() and len(raw_unit.strip()) <= 12:
            unrecognized.append({**record, "raw_unit": raw_unit.strip().rstrip(".,;:")[:20]})
        if len(quantities) >= 200:
            break

    constraints = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) > 400:
            continue
        if _CONSTRAINT_RE.search(stripped):
            constraints.append(stripped[:400])
        if len(constraints) >= 60:
            break

    citations = []
    for match in _CITATION_RE.finditer(text):
        standard, edition = match.group(1).upper(), match.group(2)
        clause = (match.group(3) or "").strip()
        citations.append({"standard": standard, "edition": edition, "clause": clause, "text": match.group(0)[:80]})
        if len(citations) >= 40:
            break

    deliverables = []
    preferred = []
    for line in text.splitlines():
        if not _DELIVERABLE_LINE_RE.search(line):
            continue
        for match in _PATH_RE.finditer(line):
            path = match.group(1).rstrip(".")
            extension = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
            if extension in _FILE_EXTENSIONS and path not in preferred:
                preferred.append(path)
    for match in _PATH_RE.finditer(text):
        path = match.group(1).rstrip(".")
        extension = "." + path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""
        if extension in _FILE_EXTENSIONS and path not in deliverables:
            deliverables.append(path)
    # 2026-12-21: frame-extension-method에서 입력 파일(/handover/instruction_to_engineer.md)이
    # 딜리버러블로 잘못 잡혔다. 'write ... to'·'deliverable' 문장 안의 경로를 우선한다.
    if preferred:
        deliverables = preferred + [p for p in deliverables if p not in preferred]
    if not deliverables:
        # a task often names a file relative to the workdir ("hello.txt", "memo.md")
        for match in _REL_PATH_RE.finditer(text):
            path = match.group(1)
            if path not in deliverables:
                deliverables.append(path)
    if not deliverables and _DELIVERABLE_WORDS.search(text):
        deliverables = []  # named only in prose; the model must pick the format

    return {
        "ok": True,
        "quantities": quantities[:60],
        "quantity_count": len(quantities),
        "unrecognized_units": unrecognized[:10],
        "constraints": constraints[:20],
        "constraint_count": len(constraints),
        "citations": citations[:15],
        "deliverables": deliverables[:20],
        "missing": {
            "no_quantity_with_unit": not quantities,
            "no_explicit_constraint_sentence": not constraints,
            "no_named_deliverable_path": not deliverables,
        },
    }
