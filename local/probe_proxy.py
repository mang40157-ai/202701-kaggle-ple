"""Asks the local model proxy what `kit check` will ask it.

Two questions, both aimed at the wiring rather than the answer:
  1. a plain chat completion (the model stage's probe, "Reply with the word OK")
  2. the same with one tool offered (what the harness sends for every task)

Reads `proxy.cfg` next to the repository for the address and key, so no value
is ever typed on a command line. Usage, from the competition folder:

    python3 202701-kaggle-ple/local/probe_proxy.py
"""

import json
import pathlib
import time
import urllib.error
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
MODEL = "gemma-4-26b"
TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command in the task container.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}


def settings() -> dict[str, str]:
    values = {}
    text = (REPO.parent / "proxy.cfg").read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip()
    return values


def ask(values: dict[str, str], body: dict) -> tuple[bool, str]:
    # the kit normalizes the base to end in /v1 (kit/models.py openai_base)
    base = values["MODEL_PROXY_URL"].rstrip("/")
    url = (base if base.endswith("/v1") else base + "/v1") + "/chat/completions"
    request = urllib.request.Request(
        url,
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + values["MODEL_PROXY_KEY"],
        },
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            message = json.loads(response.read())["choices"][0]["message"]
    except urllib.error.HTTPError as error:
        return False, f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}"
    except Exception as error:  # noqa: BLE001 - a probe reports what happened
        return False, f"{type(error).__name__}: {error}"
    elapsed = round(time.time() - started, 1)
    text = (message.get("content") or "").strip()
    calls = [c["function"]["name"] for c in message.get("tool_calls") or []]
    return True, f"{elapsed}s · content={text[:60]!r} · tool_calls={calls}"


def main() -> int:
    values = settings()
    plain = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with the word OK."}], "max_tokens": 512}
    print("1 plain:", *ask(values, plain))
    with_tools = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "List the files in /app."}],
        "tools": [TOOL],
        "tool_choice": "auto",
        "max_tokens": 512,
    }
    print("2 tools:", *ask(values, with_tools))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
