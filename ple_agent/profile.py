"""Budgets by model family: the same loop, sized for the model that runs it.

The first version of this harness was tuned on a local 26B model with a 32k window: 40 calls,
2,800 output tokens, 4,500 characters per tool result, and a write gate at call 8. On a
frontier model each of those is a handicap, and one is fatal: hidden reasoning is paid from
the output limit, so 2,800 tokens return an empty reply on every call.

The evaluator injects MODEL_NAME, so the family is known before the first call and no task
is ever looked at to choose a profile. A value set in the environment (submission.yaml's
`env`) always wins over the profile.
"""

from __future__ import annotations

import os

# What the 26B runs of 2026-12-29 used (submission.yaml at b2ad361).
SMALL = {
    "PLE_MAX_MODEL_CALLS": "40",
    "PLE_MAX_REFLECTIONS": "2",
    "PLE_MAX_OUTPUT_TOKENS": "2800",
    "PLE_TASK_TIME_CAP_SEC": "3300",
    "PLE_WRITE_GATE_CALL": "8",
    "PLE_WRITE_GATE_SEC": "1500",
    # about 1,000 of the 32k window's tokens, for the names a wrong guess would cost everything
    "PLE_CONTRACT_CHARS": "3500",
    "PLE_FINAL_REPORT": "0",
}

STRONG = {
    "PLE_MAX_MODEL_CALLS": "300",
    "PLE_MAX_REFLECTIONS": "1",
    # reasoning and answer share this limit; 32,000 is the kit samples' own default
    "PLE_MAX_OUTPUT_TOKENS": "32000",
    # five of the six hours: the rest is for a last write round and the summary
    "PLE_TASK_TIME_CAP_SEC": "18000",
    "PLE_TIME_RESERVE_SEC": "600",
    # a strong model reads first and writes once; the gate cut its reading off at call 8
    "PLE_WRITE_GATE_CALL": "0",
    "PLE_WRITE_GATE_SEC": "0",
    "PLE_MAX_ZIP_REFUSALS": "3",
    "PLE_CONTEXT_WINDOW": "400000",
    "PLE_MAX_TOOL_RESULT_CHARS": "30000",
    # Stage 2 stops a task at 100M tokens, cached input included (Kaggle FAQ, 2026-12-21)
    "PLE_TASK_TOKEN_CAP": "80000000",
    "PLE_MODEL_TIMEOUT_SEC": "1800",
    "PLE_MODEL_ATTEMPTS": "8",
    "PLE_KEEP_PROVIDER_FIELDS": "1",
    "PLE_SEND_TEMPERATURE": "0",
    "PLE_VISION": "1",
    "PLE_CONTRACT_CHARS": "16000",
    "PLE_FINAL_REPORT": "0",
    "PLE_PROMPT": "strong",
}

# The highest reasoning level each family accepts (kit: docs/models.md). Named in every
# request, so a change of the gateway's default cannot change a run.
_EFFORT = (
    ("gemini-4-neon", "xhigh"),
    ("gemini-4-hydrogen", "xhigh"),
    ("gemini-helium", "xhigh"),
    ("gemini", "high"),
    ("claude", "max"),
    ("glm", "max"),
)


def family(model: str) -> str:
    name = (model or "").lower()
    return "strong" if any(name.startswith(prefix) for prefix, _ in _EFFORT) else "small"


def reasoning_effort(model: str) -> str:
    name = (model or "").lower()
    return next((level for prefix, level in _EFFORT if name.startswith(prefix)), "")


def apply(environ=os.environ) -> str:
    """Fills in the settings the environment left open. Does nothing without MODEL_NAME."""
    model = environ.get("MODEL_NAME") or ""
    if not model:
        return ""
    kind = family(model)
    for name, value in (STRONG if kind == "strong" else SMALL).items():
        environ.setdefault(name, value)
    effort = reasoning_effort(model)
    if effort:
        environ.setdefault("PLE_REASONING_EFFORT", effort)
    return kind
