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
artifacts/           dev-set output exported by `eval/run.py`
local/               local model proxy, overnight dev batch, figures
reports/             gate evidence: command, full output, exit code
docs/                rules digest, MCP notes, the Writeup text (planned)
LICENSE              Apache-2.0
```

## How a task runs

`serve.py` opens one WebSocket per task; `harness.py` surveys the files, parses the instruction,
lets the model work with tools, checks the submission's form after every write, and always ends
with `done`. Budgets depend on the model family alone (`ple_agent/profile.py`): a reasoning model
gets 32,000 output tokens, 300 calls, five hours and a picture tool; a small open-weight model gets
40 calls, 2,800 output tokens and a write gate at call 8. A `PLE_*` value in `submission.yaml`
overrides the profile.

The harness holds no task ids, answers or task-specific repair (`tests/test_generality.py`). Earlier
commits did: `ff6546f` scored 0.770 on one dev task with a repair template written for it and 0.000
with the template switched off, which is why it was taken out.

## Dev runs

```bash
# one task after another on a local model, resumable, one ledger (results.csv)
python3 local/run_dev_batch.py --kit ../ple --env-file ../proxy.cfg --label gemma \
    --model google-cloud/gemma-4-26b --tasks light --until 07:30
python3 local/make_figures.py ~/ple-work/batch/results.csv --kit ../ple --out figures
```

An ablation is the same command with another label and a setting, for example
`--label "gemma, no check" --set PLE_SUBMISSION_CHECK=0` or `--set PLE_WRITE_GATE_CALL=0`.
`light` is the 17 tasks without MCP servers; the 12 others need images of about 17 GB.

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
