"""The output contract: what the task says its deliverables must contain.

Many tasks ship blank templates or schemas with the exact JSON keys, sheets, columns and
drawing layers, and the others spell the columns out in the instruction. A deliverable that
misses one of them cannot be parsed and scores zero whatever its engineering is worth. A small
model often never opens the template folder, so the harness reads it before the first model
call, puts it in the task prompt, and compares every archive with it afterwards.

Nothing here knows a task: the contract is read from the task's own files and text each time.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

MARKER = "PLE_CONTRACT="

# Runs inside the task container with the standard library only.
_SCRIPT = r'''
import csv, io, json, os, re, zipfile
import xml.etree.ElementTree as ET

ROOT, ARCHIVE, COLUMNS = __ROOT__, __ARCHIVE__, __COLUMNS__
SKIP_DIRS = {"output", ".git", "node_modules", "__pycache__", "archive", "superseded", "obsolete"}
SKIP_SHEETS = {"readme", "instructions", "notes", "legend", "guide", "example", "lists"}
KINDS = (".json", ".xlsx", ".csv", ".dxf")

def norm(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

def stem(path):
    name = os.path.basename(path).lower()
    name = re.sub(r"\.schema\.json$", "", name)
    name = re.sub(r"\.[a-z0-9]+$", "", name)
    return "_".join(p for p in norm(name).split("_") if p not in ("template", "templates", "blank", "form"))

def is_template(path):
    parts = [p.lower() for p in os.path.relpath(path, ROOT).split(os.sep)]
    name = parts[-1]
    if not name.endswith(KINDS):
        return False
    return (any(re.fullmatch(r"(blank_)?templates?", p) for p in parts[:-1])
            or "template" in name or name.endswith(".schema.json"))

def sheets(data, max_rows=400):
    z = zipfile.ZipFile(io.BytesIO(data))
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    targets = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for s in ET.fromstring(z.read("xl/workbook.xml")).findall("m:sheets/m:sheet", ns):
        target = (targets.get(s.get(rel)) or "").lstrip("/")
        path = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for row in ET.fromstring(z.read(path)).findall("m:sheetData/m:row", ns)[:max_rows]:
            cells = []
            for c in row.findall("m:c", ns):
                v = c.find("m:v", ns)
                text = v.text if v is not None and v.text else ""
                if c.get("t") == "s" and text:
                    text = shared[int(text)]
                elif c.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in c.iter("{%s}t" % ns["m"]))
                if text.strip():
                    cells.append(text.strip())
            rows.append(cells)
        out[s.get("name")] = rows
    return out

def header(rows):
    """The first row that reads like column names: two or more short cells, none a number."""
    for cells in rows[:15]:
        if len(cells) >= 2 and all(len(c) <= 60 and not re.fullmatch(r"[-+.,\d%$ ]+", c) for c in cells):
            return cells
    return []

def pairs(data):
    lines = data.decode("utf-8", "replace").replace("\r", "").split("\n")
    return [(lines[i].strip(), lines[i + 1].strip()) for i in range(0, len(lines) - 1, 2)]

def layers(data):
    """(layers the file defines, layers that carry at least one entity)"""
    defined, used, section, kind = [], set(), "", ""
    ps = pairs(data)
    for i, (code, value) in enumerate(ps):
        if code == "0":
            kind = value
            if value == "SECTION" and i + 1 < len(ps):
                section = ps[i + 1][1]
        elif code == "2" and kind == "LAYER" and section == "TABLES":
            if value not in defined and norm(value) not in ("0", "", "defpoints"):
                defined.append(value)
        elif code == "8" and section in ("ENTITIES", "BLOCKS"):
            used.add(norm(value))
    return defined, used

def shape(value, depth=0):
    if isinstance(value, dict):
        keys = {k: v for k, v in value.items() if not str(k).startswith(("_", "$", "//"))}
        inner = list(keys.values())
        if (len(inner) >= 2 and all(isinstance(v, dict) and v for v in inner)
                and all(set(v) == set(inner[0]) for v in inner)):
            return {"<id>": shape(inner[0], depth + 1)}      # records keyed by an id of the project
        return {k: shape(v, depth + 1) for k, v in keys.items()} if depth < 3 else {}
    if isinstance(value, list):
        return [shape(value[0], depth + 1)] if value and isinstance(value[0], (dict, list)) else []
    return str(value)[:60] if isinstance(value, str) and value.strip() else type(value).__name__

def schema_columns(doc):
    """Required names of a JSON schema (rows of a table, or the object itself)."""
    if not isinstance(doc, dict):
        return None
    if isinstance(doc.get("items"), dict):
        return schema_columns(doc["items"])
    if isinstance(doc.get("columns"), list):
        names = [c.get("name") if isinstance(c, dict) else c for c in doc["columns"]]
        return [n for n in names if isinstance(n, str)]
    if isinstance(doc.get("properties"), dict):
        return [n for n in (doc.get("required") or list(doc["properties"])) if isinstance(n, str)]
    return None

def read(path):
    with open(path, "rb") as fh:
        data = fh.read()
    low = path.lower()
    if low.endswith(".json"):
        doc = json.loads(data.decode("utf-8-sig"))
        if low.endswith(".schema.json") or (isinstance(doc, dict) and "$schema" in doc):
            names = schema_columns(doc)
            return {"kind": "columns", "columns": names} if names else None
        return {"kind": "json", "shape": shape(doc)}
    if low.endswith(".xlsx"):
        found = {n: header(r) for n, r in sheets(data).items() if norm(n) not in SKIP_SHEETS}
        return {"kind": "xlsx", "sheets": found} if found else None
    if low.endswith(".csv"):
        head = header([[c.strip() for c in r if c.strip()] for r in csv.reader(io.StringIO(data.decode("utf-8-sig", "replace")))])
        return {"kind": "columns", "columns": head} if head else None
    defined = layers(data)[0]
    return {"kind": "dxf", "layers": defined} if defined else None

def templates():
    found = []
    for cur, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS)
        for name in sorted(files):
            path = os.path.join(cur, name)
            if is_template(path) and os.path.getsize(path) <= 5000000 and len(found) < 20:
                try:
                    entry = read(path)
                except Exception:
                    entry = None
                if entry:
                    found.append({"file": os.path.relpath(path, ROOT), "stem": stem(path),
                                  "ext": os.path.splitext(path)[1].lower(), **entry})
    return found

def absent(wanted, present):
    have = {norm(p) for p in present}
    return [w for w in wanted if norm(w) and norm(w) not in have]

def compare_json(want, got, where=""):
    out = []
    if isinstance(want, dict) and "<id>" in want:
        if isinstance(got, dict):
            for value in list(got.values())[:1]:
                out += compare_json(want["<id>"], value, where + "<id>.")
        return out
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return [(where.rstrip(".") or "the file") + " is not an object"]
        gone = absent(want, got)
        if gone:
            out.append(("missing key(s) " if not where else where.rstrip(".") + " lacks ") + ", ".join(gone[:15]))
        names = {norm(k): v for k, v in got.items()}
        for key, inner in want.items():
            if norm(key) in names and isinstance(inner, (dict, list)) and inner:
                out += compare_json(inner, names[norm(key)], where + str(key) + ".")
    elif isinstance(want, list) and want and isinstance(want[0], dict) and isinstance(got, list):
        items = [g for g in got if isinstance(g, dict)]
        if items and "<id>" not in want[0]:
            gone = [k for k in want[0] if all(absent([k], g) for g in items)]
            if gone:
                out.append(where.rstrip(".") + "[] items lack " + ", ".join(gone[:15]))
    return out

def table_columns(low, data):
    if low.endswith(".csv"):
        rows = [r for r in csv.reader(io.StringIO(data.decode("utf-8-sig", "replace"))) if any(c.strip() for c in r)]
        return rows[0] if rows else []
    if low.endswith(".xlsx"):
        return [c for rows in sheets(data).values() for r in rows[:15] for c in r]
    doc = json.loads(data.decode("utf-8-sig"))
    doc = doc[0] if isinstance(doc, list) and doc else doc
    return list(doc) if isinstance(doc, dict) else []

def check():
    problems, seen = [], set()
    z = zipfile.ZipFile(ARCHIVE)
    members = [n for n in z.namelist() if not n.endswith("/")]
    for t in templates():
        exts = (".csv", ".xlsx", ".json") if t["file"].lower().endswith(".schema.json") else (t["ext"],)
        for name in members:
            low = name.lower()
            if not low.endswith(exts) or stem(name) != t["stem"]:
                continue
            base, data, notes = os.path.basename(name), z.read(name), []
            seen.add(base.lower())
            try:
                if t["kind"] == "json":
                    notes = compare_json(t["shape"], json.loads(data.decode("utf-8-sig")))
                elif t["kind"] == "columns":
                    gone = absent(t["columns"], table_columns(low, data))
                    notes = ["missing column(s) " + ", ".join(gone[:15])] if gone else []
                elif t["kind"] == "xlsx":
                    got = {norm(n): r for n, r in sheets(data).items()}
                    gone = [n for n in t["sheets"] if norm(n) not in got]
                    if gone:
                        notes.append("missing sheet(s) " + ", ".join(gone[:12]))
                    for sheet, head in t["sheets"].items():
                        rows = got.get(norm(sheet))
                        short = absent(head, [c for r in rows[:15] for c in r]) if rows is not None else []
                        if short:
                            notes.append("sheet " + sheet + " lacks column(s) " + ", ".join(short[:12]))
                else:
                    gone = [l for l in t["layers"] if norm(l) not in layers(data)[1]]
                    if gone:
                        notes.append("nothing is drawn on layer(s) " + ", ".join(gone[:12]))
            except Exception as exc:
                notes = ["cannot be read (" + type(exc).__name__ + ")"]
            problems += [base + ": " + n + " — see " + t["file"] for n in notes[:4]]
    for wanted, columns in COLUMNS.items():
        for name in members:
            if os.path.basename(name).lower() == wanted.lower() and wanted.lower() not in seen:
                try:
                    gone = absent(columns, table_columns(wanted.lower(), z.read(name)))
                except Exception as exc:
                    problems.append(wanted + ": cannot be read (" + type(exc).__name__ + ")")
                    continue
                if gone:
                    problems.append(wanted + ": missing column(s) " + ", ".join(gone[:15]) + " — named in the instruction")
    return problems

try:
    result = check() if ARCHIVE else templates()
except Exception as exc:
    result = []
print("PLE_CONTRACT=" + json.dumps(result, ensure_ascii=False)[:39000])
'''

_MEMBER_RE = re.compile(r"`(?:[\w./-]*/)?([\w.-]+\.(?:csv|xlsx|json|dxf|md|pdf|docx|zip))`", re.I)
_CODE_RE = re.compile(r"```[a-z]*\n(.*?)```|`([^`]+)`", re.S)
_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def named_columns(instruction: str) -> dict[str, list[str]]:
    """Columns the instruction spells out for a CSV: the first code span with three or more
    comma-separated names between that file's mention and the next file's."""
    text = instruction or ""
    marks = [(m.start(), m.end(), m.group(1)) for m in _MEMBER_RE.finditer(text)]
    out: dict[str, list[str]] = {}
    for index, (_, end, name) in enumerate(marks):
        if not name.lower().endswith(".csv") or name in out:
            continue
        stop = marks[index + 1][0] if index + 1 < len(marks) else len(text)
        for span in _CODE_RE.finditer(text, end, stop):
            names = [n.strip() for n in re.split(r",\s*", (span.group(1) or span.group(2)).strip().rstrip(","))]
            if len(names) >= 3 and all(_NAME_RE.fullmatch(n) for n in names):
                out[name] = names
                break
    return out


def script(root: str, archive: str = "", columns: dict[str, list[str]] | None = None) -> str:
    source = (_SCRIPT.replace("__ROOT__", repr(root)).replace("__ARCHIVE__", repr(archive))
              .replace("__COLUMNS__", repr(columns or {})))
    return "python3 -c " + shlex.quote(source)


def parse(output: str) -> list[Any]:
    for line in str(output or "").splitlines():
        if line.startswith(MARKER):
            try:
                found = json.loads(line[len(MARKER):])
            except ValueError:
                return []
            return found if isinstance(found, list) else []
    return []


def describe(found: list[dict], columns: dict[str, list[str]], limit: int) -> str:
    """The contract as prompt text, whole entries only, within `limit` characters."""
    entries = []
    for t in found:
        if t["kind"] == "json":
            body = "JSON keys " + json.dumps(t["shape"], ensure_ascii=False, separators=(",", ":"))
        elif t["kind"] == "xlsx":
            body = "sheets " + "; ".join(f"{s} [{', '.join(h)}]" if h else s for s, h in t["sheets"].items())
        elif t["kind"] == "dxf":
            body = "layers " + ", ".join(t["layers"])
        else:
            body = "columns " + ", ".join(t["columns"])
        entries.append((f"- {t['file']}: {body}", f"- {t['file']}: long, open it before you write the file"))
    entries += [(f"- {name} (from the instruction): columns {', '.join(cols)}", "") for name, cols in columns.items()]
    lines, used = [], 0
    for full, short in entries:
        line = full if used + len(full) <= limit else short
        if line and used + len(line) <= limit:
            lines.append(line)
            used += len(line) + 1
    return "\n".join(lines)
