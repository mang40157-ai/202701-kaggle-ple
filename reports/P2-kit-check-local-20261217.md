# `kit check` on the PC, $0 — two runs (2026-12-17)

The official kit's full check, run on the home PC instead of the evaluation server:
WSL Ubuntu (Python 3.14.4, uv 0.13.17), NVIDIA RTX 3060 12 GB, Docker Desktop 29.10.2
(WSL integration switched on at 22:34), Ollama 0.40.23 serving the model locally.

```bash
# kit checkout: google-research/ple @ 5cf736f, sibling folder `ple`
cd ple
uv run python -m kit check ../202701-kaggle-ple --env-file ../proxy.cfg --cancel-test
```

`proxy.cfg` (outside this entry, written by `local/setup_local_proxy.py`) holds
`MODEL_PROXY_URL` and `MODEL_PROXY_KEY`; the key is generated on the PC and never enters
this repository. The proxy is `local/ollama_proxy.py`, a standard-library
OpenAI-compatible endpoint in front of Ollama, so every model call costs nothing.

## Run 1 — `gemma4:e4b` (6.6 GB, entirely in VRAM), 22:28:47 → 22:59

| stage | result |
|---|---|
| submission.yaml | PASS — `ple-verified-harness: google-cloud/gemma-4-26b, egress none` |
| files | PASS — 34 files |
| build | PASS — bundle 115 MiB, 45 s, image `plebench-serve:f0dd9c40ba9c130d` |
| model | PASS — "Gemma 4 26B A4B answered in 10.5 s through the egress proxy" |
| listen | PASS — websocket accepted 2 s after start |
| smoke | PASS — `hello.txt` written, done in 3 s, 2 model requests, 3717 in / 209 out tokens |
| mcp | WARN — done after 31 requests, `/app/mcp.txt` absent (no MCP client yet, Phase 2) |
| cancel | PASS — done within 10 s of the cancel |
| artifacts | WARN — no `artifacts/` yet (`eval/run.py` writes it) |

## Run 2 — `gemma4:26b` (18 GB, the model `submission.yaml` names), 22:46:37 → 23:15

| stage | result |
|---|---|
| submission.yaml | PASS — same entry, `google-cloud/gemma-4-26b` |
| files | PASS — 34 files |
| build | PASS — bundle 115 MiB, 41 s, image `plebench-serve:079377f304eff671` |
| model | PASS — answered in 4.4 s through the egress proxy |
| listen | PASS — websocket accepted 2 s after start |
| smoke | PASS — `hello.txt` written, done in 11 s, 2 model requests, 3718 in / 131 out tokens |
| mcp | WARN — done after 12 requests, `/app/mcp.txt` absent |
| cancel | PASS — done within 10 s of the cancel |
| artifacts | WARN — no `artifacts/` yet |

Closing line of both runs: "the stages that ran pass, but a submission also holds the
harness's dev-set artifacts: run `uv run python eval/run.py <entry>` …".

## What the two warnings mean

- **mcp** — held-out tasks can expose an MCP server; the harness has no MCP client yet
  (Phase 2, 12/19–22). The kit warns rather than fails, and the model wrote no `mcp.txt`
  because it was never given the tool. This warning disappears with the MCP client.
- **artifacts** — `artifacts/` comes from the 29 dev tasks (`eval/run.py`), planned from
  12/26 once the pilot six pass. Until then the kit cannot report "ready to submit", by
  design, not because of a defect.

## Notes for the next run

- Preload the model before the check so the model stage does not pay the load time:
  `curl -s localhost:11434/api/generate -H "Content-Type: application/json" -d '{"model":"gemma4:26b","keep_alive":-1,"prompt":""}'`
  (18 GB of weights load in 40 s here, and the stage allows 150 s per call).
- The MCP stage is the long one (about 7 minutes on `e4b`, 12 model requests on `26b`);
  run the check in the background and read its log rather than waiting on one call.
- The proxies stay resident on the PC while the bridge is up: `local/ollama_proxy.py`
  on port 4000 (`e4b`) and 4001 (`26b`); stop them with `wsl --shutdown` when done.
