# PLE Harness — Kaggle "Google - Agent Harness on Physical-Engineering's Last Exam"

Entry repository for the Kaggle competition
[Google - Agent Harness on Physical-Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam)
(deadline: 2027-01-05 23:59 UTC / 2027-01-06 08:59 KST).

Team: **Team skystar** (1 person — Mingyu Kim, QA engineer, Cheongju, Korea).

## What this repository is

An entry is a single commit that holds a harness (a WebSocket server that drives a
Google-sponsored model through each task), the `submission.yaml` that says how to install
and start it, and the `artifacts/` it produced on the 29 public dev tasks of the
[PLE benchmark](https://github.com/google-research/ple) (85 expert-reviewed tasks across
structural, civil, electrical and mechanical engineering).

```
submission.yaml      how to install and start the harness, and which model it calls
serve.py             the harness (WebSocket server on $PORT)
harness.py           task loop: protocol client, verification loop, tool use
ple_agent/           protocol, model, MCP, unit table, calculator, references, tools
tests/               local unit, loop, MCP, WebSocket smoke and cancel tests
artifacts/           dev-set output exported by `eval/run.py` (from 2026-12-26)
verify/              repository checks (planned with the first artifacts)
reports/             gate evidence: command, full output, exit code
docs/                rules digest, MCP notes, the Writeup text (planned)
LICENSE              Apache-2.0
```

## Status

Phase 1 (2026-12-17): the entry skeleton is in place and passes the official kit's
`submission.yaml` validation (`uv run python -m kit validate`, exit 0) and the local
test suite (`reports/P1-local-tests.log`).

```
submission.yaml      validated: name, google-cloud/gemma-4-26b, install, serve, env
serve.py             binds 0.0.0.0:$PORT, one task per WebSocket, always ends with done
harness.py           5-step loop, deterministic tools first, reflection capped at 2
ple_agent/           protocol client, model client, MCP client, unit table, calculator,
                     reference table, constraint checks, tool catalogue
tests/               121 tests incl. a WebSocket smoke, a cancel test and the MCP stage
reports/             gate evidence (command, output, exit code)
```

The full `kit check` runs on the home PC at $0 (`reports/P2-kit-check-local-20261217.md`):
build, model, listen, smoke and cancel pass against a local `gemma4:26b` behind
`local/ollama_proxy.py`; only `artifacts` warns (nothing produced until the dev-set run).

Phase 2 (2026-12-18): the MCP client is in (`ple_agent/mcp.py`). The task's
`mcp_servers` are initialized over the protocol's `http` request (Streamable HTTP,
JSON-RPC 2.0, `Mcp-Session-Id` and `MCP-Protocol-Version` reused, JSON or SSE replies),
a small catalog is offered to the model as its own tools and a large one stays behind
`mcp_call`/`mcp_list_tools`. `tests/test_mcp_e2e.py` runs the kit's MCP stage wording
end to end: the word comes from the server, `/app/mcp.txt` holds it, and the harness's
requests include `http` — the three things `kit check`'s `mcp` stage measures.

Output cap (2026-12-18, from the first pilot): every model call now carries
`max_tokens` (`PLE_MAX_OUTPUT_TOKENS`, 1600 in `submission.yaml`). The first pilot task on the
local 26B model answered in one 8,755-token reply that took 856 s and never reached
`write_file`, so the task scored 0 with one model call; a reply cut off at the cap now gets
a one-line nudge to continue with tools, and two cut-off replies in a row demand a tool call
(`reports/P5-pilot-local.md`).

Binary read guard (2026-12-20, from the first dev smoke run): `read_file` refuses binary and
office formats (`.xlsx`, `.xls`, `.pdf`, `.zip`, `.docx`, `.pptx` ...) and any content that
still decodes as binary, returning a short `binary_file` error that points at `exec` with
python3 (openpyxl, pandas, pypdf, zipfile). In the `wind-diaphragm-shear` smoke run the agent
read a 6.9 KB `.xlsx` as text, the ZIP bytes came back as U+FFFD and the next model call
failed with a server 500 before any deliverable was written; `tests/test_binary_guard.py`
covers the refusal.

Local pilot (2026-12-17 night, $0, `gemma4:26b`): six self-written tasks across the dev set's
disciplines, two of them serving their data over MCP — **5/6 passed, mean 0.833, 1,506 s and
159,861 in / 51,719 out tokens in total**; the one failure is a report-style task where the
model wrote prose instead of calling `write_file` (`reports/P5-pilot-local.md`,
`pilot/run_pilot.py`). The official dev set still needs a signed-in Hugging Face account that
accepted the dataset's terms — without it `eval/run.py` answers 401, so `artifacts/` stays
empty and that stage keeps warning.

## Running the tests (no Docker, no paid model)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover -s tests -t .
```

The end-to-end test starts `serve.py` as the evaluator does and points
`OPENAI_BASE_URL` at a local OpenAI-compatible stand-in, so it exercises the real
WebSocket protocol and the 120-second bind without calling a model.

## Checks

Run from a clone of [google-research/ple](https://github.com/google-research/ple) with this
repository beside it:

```bash
uv run python -m kit check ../202701-kaggle-ple          # build, smoke, MCP, artifacts -> "ready to submit"
uv run python -m kit artifacts ../202701-kaggle-ple      # artifact rules only
uv run python eval/run.py ../202701-kaggle-ple --env-file local.env   # run the 29 dev tasks
uv run python eval/run.py --artifacts ../202701-kaggle-ple            # re-grade committed artifacts
```

Repository-side checks:

```bash
python3 verify/check_repo.py --root . --sha "$(git rev-parse HEAD)" --license Apache-2.0
python3 verify/check_writeup.py docs/writeup.md --max-words 2000 --figures 3
```

## License

The harness and all code in this repository are released under the **Apache License 2.0**
(see `LICENSE`); the MIT license would also be accepted by the competition rules.
The Kaggle Writeup and its documentation are released under **CC BY 4.0**, as the
competition's winner license requires.

Third-party components, their versions and licenses are listed in `THIRD_PARTY_LICENSES`
once vendored. No API keys are stored in this repository: the harness reads the model URL
and key from environment variables injected by the evaluator.

## AI disclosure

The harness, its prompts and this repository were built with AI coding assistants
(Claude, GPT and Gemini through the author's own subscriptions) and reviewed by the author.
The dev-set judge model and any local model used for the runs are stated in the Writeup, as
the competition's Submission Requirements ask.
