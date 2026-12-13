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
artifacts/           dev-set output exported by `eval/run.py` (unpacked directory)
verify/              repository checks (repo layout, writeup length and figures)
reports/             gate evidence: command, full output, exit code
docs/writeup.md      the Kaggle Writeup text (<= 2,000 words, 3 figures)
LICENSE              Apache-2.0
```

## Status

Pre-submission: harness and dev-set artifacts are being built from 2026-12-23 to
2027-01-05. The Kaggle Writeup links to the commit SHA of the submitted entry.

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
