#!/usr/bin/env python3
"""Runs the dev tasks one after another overnight and keeps one ledger of the results.

    python3 local/run_dev_batch.py --kit ~/ple-work/ple --env-file ~/ple-work/proxy.cfg \\
        --label gemma --model google-cloud/gemma-4-26b --tasks light --until 07:30

- Each run works on its own clone of the committed entry with `model_api` set to the model
  that runs locally, so submission.yaml here keeps naming the Stage 2 model.
- One `eval/run.py` call per task: a crash or a power cut loses one task, not the night.
  Started again, it skips what this commit and label already measured.
- It refuses to start next to another eval/run.py: two runs share one GPU and both time out.
- Before every task it unloads the local model and waits until Docker answers and memory is free.
  On 2026-12-21 a 17-task run filled memory and swap: Docker lost its context, and one task had
  used 2 h 36 min when its grading failed. A task over --limit-min is stopped, and an evaluator
  error gets one second run.
- The ledger (results.csv) feeds local/make_figures.py. Its `cause` column is yours to fill in
  after reading a log; it is never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parent.parent
FIELDS = ["label", "model", "commit", "task", "domain", "grading", "measured", "score", "outcome", "status",
          "seconds", "calls", "input", "cache", "output", "judge", "date", "run", "cause"]
TASK_ROOM_MIN = 75      # the 55-minute cap of the small profile, plus build and grading


def dev_tasks(kit: Path) -> list[dict]:
    """The dev set as the kit lists it. `heavy`: runs in a 17 GB world image with MCP servers."""
    tasks = []
    for block in (kit / "eval" / "dev_set.yaml").read_text(encoding="utf-8").split("- id: ")[1:]:
        def field(name):
            return re.search(rf"^  {name}: (.*)$", block, re.M).group(1).strip()
        tasks.append({"task": block.split("\n", 1)[0].strip(), "domain": field("domain").split()[0],
                      "grading": field("grading"), "heavy": ".apps_data" in field("deliverables")})
    return tasks


def choose(tasks: list[dict], wanted: str) -> list[dict]:
    if wanted == "all":
        return sorted(tasks, key=lambda t: t["heavy"])
    if wanted in ("light", "heavy"):
        return [t for t in tasks if t["heavy"] == (wanted == "heavy")]
    ids = [w.strip() for w in wanted.split(",") if w.strip()]
    unknown = sorted(set(ids) - {t["task"] for t in tasks})
    if unknown:
        sys.exit(f"not a dev task: {', '.join(unknown)}")
    return [t for i in ids for t in tasks if t["task"] == i]


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, text=True).stdout.strip()


def stage_entry(work: Path, commit: str, model: str, settings: list[str]) -> Path:
    entry = work / "entry"
    if not entry.is_dir():
        work.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", str(REPO), str(entry)], check=True)
        git(entry, "checkout", "-q", commit)
        manifest = entry / "submission.yaml"
        text, count = re.subn(r"^model_api:.*$", f"model_api: {model}", manifest.read_text(encoding="utf-8"), flags=re.M)
        if count != 1:
            sys.exit("submission.yaml has no model_api line")
        if model.startswith("openai-compatible/"):
            text += "model_base_url: https://llm.example.org/v1\n"      # --model-base-url replaces it
        for setting in settings:
            name, _, value = setting.partition("=")
            if not re.fullmatch(r"PLE_[A-Z_]+", name) or not re.fullmatch(r"[\w.-]+", value):
                sys.exit(f"--set takes PLE_NAME=value, not {setting!r}")
            text = re.sub(r"^env:\n", f'env:\n  {name}: "{value}"\n', text, count=1, flags=re.M)
        manifest.write_text(text, encoding="utf-8")
        git(entry, "-c", "user.name=local-run", "-c", "user.email=local-run@localhost",
            "commit", "-qam", f"local run on {model}", "--allow-empty")
    return entry


def read_ledger(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_ledger(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def outcome(measured: bool, score: float, files: int, message: bool) -> str:
    if not measured:
        return "not measured"
    if score <= 0:
        return "delivered, scored 0" if files or message else "no deliverable"
    return "partial score"


def judge_name(env_file: Path) -> str:
    """The model that really judges. The kit records its default judge's name even when JUDGE_BASE_URL
    sends the grading to a local server, and that name would end up in the Writeup."""
    match = re.search(r"^JUDGE_BASE_URL=(\S+)", env_file.read_text(encoding="utf-8"), re.M)
    url = urlsplit(match.group(1)) if match else None
    if not url or url.hostname not in ("localhost", "127.0.0.1", "host.docker.internal"):
        return ""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{url.port or 80}/v1/models", timeout=10) as reply:
            return json.load(reply)["data"][0]["id"] + " (local)"
    except Exception:
        return "a local model"


def collect(entry: Path, out: Path, task: dict, judge: str = "") -> dict:
    row = {"measured": 0, "score": 0.0, "status": "no results.json", "outcome": "not measured"}
    try:
        saved = json.loads((out / "results.json").read_text(encoding="utf-8"))
        result = next(t for t in saved["tasks"] if t["id"] == task["task"])
    except (OSError, ValueError, KeyError, StopIteration):
        return row
    folder = entry / "artifacts" / task["task"]
    message = folder / "final_message.md"
    text = message.read_text(encoding="utf-8", errors="replace") if message.is_file() else ""
    files = sum(1 for p in (folder / "files").rglob("*") if p.is_file()) if (folder / "files").is_dir() else 0
    # the harness logs its own statistics; the evaluator keeps that log beside the trial
    logs = [p.read_text(encoding="utf-8", errors="replace") for p in out.glob(f"{result.get('trial') or '-'}/agent/*.txt")]
    calls = re.findall(r"model calls: (\d+)", "\n".join(logs))
    tokens = result.get("tokens") or {}
    row.update(measured=int(bool(result.get("measured"))), score=result.get("score") or 0.0,
               status=str(result.get("status") or "")[:200], kind=str(result.get("kind") or ""), seconds=result.get("seconds") or "",
               calls=calls[-1] if calls else "", judge=(judge or saved.get("judge_model")) if task["grading"] != "checks" else "",
               **{k: tokens.get(k) or 0 for k in ("input", "cache", "output")})
    row["outcome"] = outcome(bool(row["measured"]), float(row["score"]), files, bool(text.strip()))
    return row


def other_run() -> str:
    found = subprocess.run(["pgrep", "-af", r"eval/run\.py"], capture_output=True, text=True).stdout.strip()
    return found.splitlines()[0] if found else ""


def unload_models(server: str) -> None:
    """Frees the memory the last task's model still holds, before Docker builds the next image."""
    try:
        with urllib.request.urlopen(f"{server}/api/ps", timeout=10) as reply:
            loaded = [m["name"] for m in json.load(reply).get("models") or []]
        for name in loaded:
            body = json.dumps({"model": name, "keep_alive": 0}).encode()
            urllib.request.urlopen(urllib.request.Request(
                f"{server}/api/generate", body, {"Content-Type": "application/json"}), timeout=60).read()
    except Exception as exc:
        print(f"note: models not unloaded ({type(exc).__name__})", flush=True)


def unhealthy(min_free_ram_gb: float) -> list[str]:
    found = []
    for command in (["docker", "info"], ["docker", "context", "inspect"]):
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=30)
            if done.returncode:
                found.append(f"{' '.join(command)}: {(done.stderr.strip().splitlines() or ['failed'])[-1][:160]}")
        except subprocess.TimeoutExpired:
            found.append(f"{' '.join(command)}: no answer in 30 s")
    try:
        free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 1e6
        if free < min_free_ram_gb:
            found.append(f"{free:.1f} GB of memory available, {min_free_ram_gb:g} wanted")
    except (OSError, AttributeError):
        pass
    return found


def wait_ready(args) -> list[str]:
    """Waits for a machine that can finish a task; what is still wrong after --wait-min, or []."""
    end = time.monotonic() + args.wait_min * 60
    while True:
        if args.ollama:
            unload_models(args.ollama)
        found = unhealthy(args.min_free_ram_gb)
        if not found or time.monotonic() >= end:
            return found
        print("waiting: " + "; ".join(found), flush=True)
        time.sleep(min(30, max(1, end - time.monotonic())))


def run_limited(command: list[str], cwd: Path, log, minutes: float) -> tuple[int, bool]:
    """(exit code, stopped at the limit). SIGTERM lets the kit remove its containers and key file."""
    process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=minutes * 60), False
    except subprocess.TimeoutExpired:
        stopped = True
    except KeyboardInterrupt:
        stopped = False
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    return 130, stopped


def preflight(args) -> None:
    problems = []
    if git(REPO, "status", "--porcelain"):
        problems.append("uncommitted changes: a result must belong to a commit")
    if shutil.disk_usage(args.root).free < args.min_free_gb * 1e9:
        problems.append(f"less than {args.min_free_gb} GB of free disk")
    if subprocess.run(["docker", "info"], capture_output=True).returncode:
        problems.append("Docker is not running")
    if other_run():
        problems.append(f"another run is using the GPU: {other_run()[:120]}")
    if args.probe:
        try:
            urllib.request.urlopen(args.probe, timeout=10).read()
        except Exception as exc:
            problems.append(f"the model server does not answer at {args.probe} ({type(exc).__name__})")
    if problems:
        sys.exit("not started:\n- " + "\n- ".join(problems))


def deadline(clock: str | None) -> dt.datetime | None:
    if not clock:
        return None
    hour, minute = (int(v) for v in clock.split(":"))
    now = dt.datetime.now()
    end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return end if end > now else end + dt.timedelta(days=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--kit", type=Path, required=True, help="clone of google-research/ple")
    ap.add_argument("--env-file", type=Path, required=True)
    ap.add_argument("--label", required=True, help="name of this configuration in the figures, e.g. gemma")
    ap.add_argument("--model", required=True, help="model_api of the local run")
    ap.add_argument("--model-base-url", help="for openai-compatible/<model>")
    ap.add_argument("--set", action="append", default=[], metavar="PLE_NAME=VALUE",
                    help="a harness setting for this label only (an ablation); repeat for more")
    ap.add_argument("--tasks", default="light", help="light (17, no MCP), heavy (12), all, or ids")
    ap.add_argument("--until", help="HH:MM; no task starts that could run past it")
    ap.add_argument("--root", type=Path, default=Path.home() / "ple-work" / "batch")
    ap.add_argument("--probe", default="http://localhost:4001/health", help="model server check ('' to skip)")
    ap.add_argument("--min-free-gb", type=int, default=40)
    ap.add_argument("--min-free-ram-gb", type=float, default=4)
    ap.add_argument("--limit-min", type=float, default=120, help="stop a task that runs longer than this")
    ap.add_argument("--wait-min", type=float, default=20, help="how long to wait for Docker and memory before a task")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434", help="server whose models are unloaded between tasks ('' for none)")
    ap.add_argument("--redo", action="store_true", help="run tasks again that this commit already measured")
    args = ap.parse_args()
    args.kit, args.env_file = args.kit.expanduser().resolve(), args.env_file.expanduser().resolve()
    args.root = args.root.expanduser().resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    preflight(args)

    commit = git(REPO, "rev-parse", "HEAD")
    work = args.root / f"{re.sub(r'[^A-Za-z0-9.]+', '-', args.label).strip('-')}-{commit[:7]}"
    entry = stage_entry(work, commit, args.model, args.set)
    ledger, end, judge = args.root / "results.csv", deadline(args.until), judge_name(args.env_file)
    queue = choose(dev_tasks(args.kit), args.tasks)
    print(f"{args.label} @ {commit[:7]} on {args.model}: {len(queue)} tasks", flush=True)

    for number, task in enumerate(queue, 1):
        rows = read_ledger(ledger)
        same = [r for r in rows if (r["label"], r["commit"], r["task"]) == (args.label, commit[:7], task["task"])]
        if same and same[-1]["measured"] == "1" and not args.redo:
            print(f"[{number}/{len(queue)}] {task['task']}: measured already ({same[-1]['score']})", flush=True)
            continue
        if end and dt.datetime.now() + dt.timedelta(minutes=TASK_ROOM_MIN) > end:
            print(f"stopped before {task['task']}: it could run past {args.until}", flush=True)
            break
        for second in (False, True):
            wrong = wait_ready(args)
            if wrong:
                print(f"stopped before {task['task']}: " + "; ".join(wrong) + ". Start the same command again to go on.", flush=True)
                return 1
            stamp = dt.datetime.now().strftime("%m%d-%H%M%S") + ("-again" if second else "")
            out = work / "runs" / f"{task['task']}-{stamp}"
            command = ["uv", "run", "python", "eval/run.py", str(entry), "--env-file", str(args.env_file),
                       "--tasks", task["task"], "--trials", "1", "--attempts", "1", "--out", str(out)]
            if args.model_base_url:
                command += ["--model-base-url", args.model_base_url]
            (work / "logs").mkdir(exist_ok=True)
            with (work / "logs" / f"{task['task']}-{stamp}.log").open("w", encoding="utf-8") as log:
                code, stopped = run_limited(command, args.kit, log, args.limit_min)
            if code == 130 and not stopped:
                return 130
            result = collect(entry, out, task, judge)
            if stopped:
                result["status"] = f"stopped at the {args.limit_min:g}-minute limit"
            if second or stopped or result.get("kind") != "evaluator":
                break
            print(f"[{number}/{len(queue)}] {task['task']}: {result['status']}; running it once more", flush=True)
        row = {"label": args.label, "model": args.model, "commit": commit[:7], "task": task["task"],
               "domain": task["domain"], "grading": task["grading"], "date": dt.date.today().isoformat(),
               "run": str(out.relative_to(args.root)), "cause": same[-1]["cause"] if same else "", **result}
        write_ledger(ledger, [r for r in rows if r not in same] + [row])
        print(f"[{number}/{len(queue)}] {task['task']}: {row['score']} · {row['outcome']} · "
              f"{row.get('seconds') or '?'} s · {row.get('calls') or '?'} calls", flush=True)

    done = [r for r in read_ledger(ledger) if r["label"] == args.label and r["commit"] == commit[:7] and r["measured"] == "1"]
    if done:
        total = sum(float(r["score"]) for r in done)
        print(f"{len(done)}/29 measured · mean of those {total / len(done):.4f} · "
              f"mean over 29 with the rest at 0: {total / 29:.4f}")
        print(f"to copy the outputs into the entry: cp -r {entry}/artifacts {REPO}/ && uv run python -m kit artifacts {REPO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
