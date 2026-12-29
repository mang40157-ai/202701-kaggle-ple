#!/usr/bin/env python3
"""Draws the Writeup's three figures from the ledger of local/run_dev_batch.py.

    python3 local/make_figures.py ~/ple-work/batch/results.csv --kit ~/ple-work/ple --out figures

Nothing here is typed in by hand: a task without a measured run is drawn as "not run", a
configuration without token counts gets no point on the cost plot, and configurations are
compared only on the tasks all of them ran.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_dev_batch import dev_tasks, read_ledger  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, GRID, ABSENT = "#191919", "#666666", "#e6e6e6", "#b8b8b8"
SERIES, MARKS = ("#257de0", "#f47230", "#00b894"), ("o", "s", "D")      # the first three validate for scatter
PRIZE_FLOOR = 0.138
# $ per million tokens: input, cached input, output (Kaggle staff, discussion 761530). A local
# model costs nothing to run; its cost here is what the same tokens cost at the listed price.
PRICES = {
    "gemini-4-carbon": (4.00, 0.20, 20.00), "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50), "gemini-4-argon": (4.00, 0.20, 20.00),
    "gemini-3.8-flash": (1.50, 0.15, 7.50), "gemma-4-26b": (0.15, 0.015, 0.60),
    "claude-opus-5-5": (4.00, 0.20, 20.00), "gpt-oss-120b": (0.09, 0.09, 0.36),
    "glm-5.2": (1.40, 0.14, 4.40), "llama-4-maverick": (0.35, 0.35, 1.15),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "savefig.facecolor": "white"})


def tokens(row: dict) -> float | None:
    return (float(row["input"] or 0) + float(row["output"] or 0)) / 1e6 or None


def cost(row: dict) -> float | None:
    price = PRICES.get(row["model"].split("/")[-1])
    total, cached, out = (float(row[k] or 0) for k in ("input", "cache", "output"))
    if price is None or total + out == 0:
        return None
    return ((total - cached) * price[0] + cached * price[1] + out * price[2]) / 1e6


def latest(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """label -> task -> its last measured row."""
    by: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["measured"] == "1":
            by.setdefault(row["label"], {})[row["task"]] = row
    return by


def clean(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def architecture(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set(xlim=(0, 100), ylim=(0, 46))
    ax.axis("off")

    def box(x, y, w, h, title, body, color=SERIES[0], fill="#eef5fd"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", lw=1.2, ec=color, fc=fill))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", weight="bold", size=9.5)
        ax.text(x + w / 2, y + (h - 4) / 2, body, ha="center", va="center", size=7.5, color=MUTED, linespacing=1.4)

    def arrow(a, b, both=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else "-|>", mutation_scale=11, lw=1.2, color=MUTED))

    box(1, 26, 17, 15, "Task", "instruction, 6 h limit,\nproject folder,\nMCP servers", MUTED, "#f6f6f6")
    box(23, 26, 17, 15, "Prepare", "survey files, parse\nunits and deliverables,\nno model call")
    box(45, 26, 22, 15, "Work loop", "model plans, calls tools;\nbudgets set by model family\n(profile.py)")
    box(72, 26, 27, 15, "Submission check", "members, formats, empty sheets\nor drawings, register rows,\ncodes no document contains")
    box(45, 3, 22, 15, "Tools", "exec · files · units · calculator\nview_image · MCP", SERIES[2], "#eafaf6")
    box(72, 3, 27, 15, "Finish", "write what is missing,\nsummary with open points,\nalways ends with done", MUTED, "#f6f6f6")
    arrow((18, 33.5), (23, 33.5)); arrow((40, 33.5), (45, 33.5)); arrow((67, 35.5), (72, 35.5))
    arrow((72, 31), (67, 31)); arrow((56, 26), (56, 18), both=True); arrow((85.5, 26), (85.5, 18))
    ax.text(69.5, 28.4, "fix", ha="center", size=8, color=MUTED)
    ax.text(86.8, 22, "passes", size=8, color=MUTED, va="center")
    fig.savefig(out / "fig1_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def score_vs_cost(runs: dict[str, dict[str, dict]], out: Path, budget: str) -> str:
    """`budget` is cost, or tokens (millions) when a local model has no listed price."""
    spent = cost if budget == "cost" else tokens
    priced = {label: rows for label, rows in runs.items() if any(spent(r) is not None for r in rows.values())}
    if not priced:
        return "fig2 skipped: no measured run has token counts"
    shared = set.intersection(*(set(rows) for rows in priced.values()))
    shared = {t for t in shared if all(spent(rows[t]) is not None for rows in priced.values())}
    if not shared:
        return "fig2 skipped: the configurations have no measured task in common"
    points = [(label, sum(spent(rows[t]) for t in shared) / len(shared),
               sum(float(rows[t]["score"]) for t in shared) / len(shared)) for label, rows in priced.items()]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    clean(ax)
    ax.grid(color=GRID, lw=0.8)
    ax.set_xscale("log")
    low, high = min(p[1] for p in points), max(p[1] for p in points)
    ax.set_xlim(low / 3, high * 4)
    ax.set_ylim(0, max(0.2, 1.25 * max(p[2] for p in points)))
    ax.axhline(PRIZE_FLOOR, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(low / 3 * 1.05, PRIZE_FLOOR + 0.004, "0.138: Stage 2 prize floor (hidden tasks)", size=8, color=MUTED)
    for label, x, y in points:
        ax.plot(x, y, "o", ms=10, color=SERIES[0], mec="white", mew=2, clip_on=False, zorder=3)
        ax.annotate(f"{label}  {y:.3f}", (x, y), xytext=(9, 0), textcoords="offset points", va="center")
    ticks = [m * 10.0 ** e for e in range(-4, 4) for m in (1, 2, 5) if low / 3 <= m * 10.0 ** e <= high * 4]
    ax.set_xticks(ticks, [f"${v:g}" if budget == "cost" else f"{v:g}M" for v in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    what = "cost per task at list price" if budget == "cost" else "tokens per task"
    ax.set_xlabel(f"mean {what}, log scale ({len(shared)} dev tasks every configuration ran)")
    ax.set_ylabel("mean dev score")
    fig.savefig(out / "fig2_score_vs_cost.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    left_out = sorted(set(runs) - set(priced))
    return (f"fig2: {len(points)} configurations on {len(shared)} shared tasks"
            + (f"; no {budget} for {', '.join(left_out)}" if left_out else ""))


def failures(runs: dict[str, dict[str, dict]], tasks: list[dict], labels: list[str], out: Path) -> str:
    labels = [label for label in labels if label in runs][:3]
    if not labels:
        return "fig3 skipped: no measured run"
    order = sorted(tasks, key=lambda t: (t["domain"], t["grading"], t["task"]))
    fig, ax = plt.subplots(figsize=(10, 0.29 * len(order) + 1.4))
    clean(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.axvline(PRIZE_FLOOR, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(PRIZE_FLOOR + 0.008, -1.15, "0.138", size=8, color=MUTED, va="center")
    for y, task in enumerate(order):
        rows = [(n, runs[label][task["task"]]) for n, label in enumerate(labels) if task["task"] in runs[label]]
        for n, row in rows:
            shift = (n - (len(labels) - 1) / 2) * 0.24
            ax.plot(float(row["score"]), y + shift, MARKS[n], ms=7, color=SERIES[n], mec="white", mew=1.2,
                    clip_on=False, zorder=3)
        note = next((r["cause"] or r["outcome"] for _, r in rows), "not run")
        ax.text(1.03, y, note[:58], size=8, va="center", color=MUTED if rows else ABSENT)
        if y and order[y - 1]["domain"] != task["domain"]:
            ax.axhline(y - 0.5, color=ABSENT, lw=0.8)
    ax.set_yticks(range(len(order)), [t["task"] for t in order], size=8)
    for tick, task in zip(ax.get_yticklabels(), order):
        tick.set_color(INK if any(task["task"] in runs[label] for label in labels) else ABSENT)
    for domain in dict.fromkeys(t["domain"] for t in order):
        first = next(i for i, t in enumerate(order) if t["domain"] == domain)
        ax.text(-0.36, first, domain, size=8.5, weight="bold", va="center", transform=ax.get_yaxis_transform())
    ax.set(xlim=(0, 1), ylim=(len(order) - 0.4, -0.6))
    ax.set_xlabel("dev score")
    if len(labels) > 1:
        handles = [plt.Line2D([], [], marker=MARKS[n], ls="", ms=7, color=SERIES[n], label=label)
                   for n, label in enumerate(labels)]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.25, 1.005), ncols=3, frameon=False)
    fig.savefig(out / "fig3_dev_failures.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    run = {t for label in labels for t in runs[label]}
    return f"fig3: {len(run)}/{len(order)} tasks run by {', '.join(labels)}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("ledger", type=Path)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--budget", choices=("cost", "tokens"), default="cost", help="horizontal axis of figure 2")
    ap.add_argument("--labels", help="up to three configurations for figure 3, comma-separated (default: the first three)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = latest(read_ledger(args.ledger.expanduser()))
    labels = args.labels.split(",") if args.labels else list(runs)
    architecture(args.out)
    print("fig1: architecture")
    print(score_vs_cost(runs, args.out, args.budget))
    print(failures(runs, dev_tasks(args.kit.expanduser()), labels, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
