#!/usr/bin/env python3
"""Fills the Writeup's numbers from the dev ledger and refuses one that is not ready.

    python3 local/writeup.py ~/ple-work/batch/results.csv --kit ~/ple-work/ple --main gemma

Reads docs/writeup.template.md and writes docs/writeup.md. Measured slots are computed; a
{{WRITE: ...}} slot is a sentence only a person who read the logs can add, in the template.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import cost, latest, tokens  # noqa: E402
from run_dev_batch import REPO, dev_tasks, read_ledger  # noqa: E402

MAX_WORDS = 2000
OUTCOMES = ("no deliverable", "delivered, scored 0", "partial score")


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def configurations(runs: dict[str, dict[str, dict]]) -> tuple[str, int]:
    shared = set.intersection(*(set(r) for r in runs.values())) if runs else set()
    lines = ["| Configuration | Tasks run | Mean score, shared tasks | Tokens per task | Cost per task at list price |",
             "|:--|--:|--:|--:|--:|"]
    for label, rows in runs.items():
        used = [rows[t] for t in shared]
        score, spent, price = (mean([float(r["score"]) for r in used]), mean(map(tokens, used)), mean(map(cost, used)))
        lines.append(f"| {label} | {len(rows)} | {'-' if score is None else f'{score:.3f}'} | "
                     f"{'-' if spent is None else f'{spent:.2f}M'} | {'-' if price is None else f'${price:.2f}'} |")
    return "\n".join(lines), len(shared)


def outcomes(rows: dict[str, dict], tasks: list[dict]) -> str:
    lines = ["| Graded by | Tasks | Not run | No deliverable | Delivered, scored 0 | Partial score | Mean of those run |",
             "|:--|--:|--:|--:|--:|--:|--:|"]
    for grading, name in (("checks", "scripts"), ("checks-judge", "scripts and judge"), ("rubric", "LLM judge")):
        wanted = [t["task"] for t in tasks if t["grading"] == grading]
        got = [rows[t] for t in wanted if t in rows]
        counts = [sum(r["outcome"] == o for r in got) for o in OUTCOMES]
        score = mean([float(r["score"]) for r in got])
        lines.append(f"| {name} | {len(wanted)} | {len(wanted) - len(got)} | " + " | ".join(map(str, counts))
                     + f" | {'-' if score is None else f'{score:.3f}'} |")
    return "\n".join(lines)


def words(text: str) -> int:
    """What a word counter sees: table rules, image paths and markup are not words."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"^\|[\s:|-]+\|$", " ", text, flags=re.M)
    return len(re.findall(r"[^\s|*`#]+", text))


def problems(text: str, figures: Path) -> list[str]:
    found = [f"to write: {slot[:90]}" for slot in re.findall(r"\{\{(.*?)\}\}", text, re.S)]
    count = words(text)
    if count > MAX_WORDS:
        found.append(f"{count} words, over the limit of {MAX_WORDS}")
    if not re.search(r"Commit: `[0-9a-f]{40}`", text):
        found.append("no 40-character commit SHA at the top")
    names = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    if len(names) != 3:
        found.append(f"{len(names)} figures, three are required")
    found += [f"missing figure {n}" for n in names if not (figures / Path(n).name).is_file()]
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--main", required=True, help="label of the harness as submitted, on the first model")
    ap.add_argument("--second-model", help="name of the second local model, for the header")
    ap.add_argument("--sha", help="submitted commit (default: HEAD)")
    ap.add_argument("--figures", type=Path, default=REPO / "figures")
    args = ap.parse_args()
    runs = latest(read_ledger(args.ledger.expanduser()))
    if args.main not in runs:
        sys.exit(f"no measured run is labelled {args.main!r}; labels: {', '.join(runs) or 'none'}")
    tasks = dev_tasks(args.kit.expanduser())
    table, shared = configurations(runs)
    judges = sorted({r["judge"] for r in runs[args.main].values() if r["judge"]})
    slots = {
        "SHA": args.sha or subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                                          text=True, check=True).stdout.strip(),
        "N_RUN": str(len(runs[args.main])), "N_MISSING": str(len(tasks) - len(runs[args.main])),
        "N_SHARED": str(shared), "CONFIG_TABLE": table, "OUTCOME_TABLE": outcomes(runs[args.main], tasks),
        "JUDGE": "`" + "`, `".join(judges) + "`" if judges else "",
        "SECOND_MODEL": args.second_model or "",
    }
    text = (REPO / "docs" / "writeup.template.md").read_text(encoding="utf-8")
    for name, value in slots.items():
        if value:
            text = text.replace("{{" + name + "}}", value)
    (REPO / "docs" / "writeup.md").write_text(text, encoding="utf-8")
    left = problems(text, args.figures)
    print(f"docs/writeup.md: {words(text)} words of {MAX_WORDS}")
    print("\n".join(f"- {p}" for p in left) if left else "ready to paste into Kaggle")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
