# Local runs on this PC ($0)

`kit check` and `eval/run.py` reach the entry's `google-cloud` model through
`MODEL_PROXY_URL` and `MODEL_PROXY_KEY`. The evaluation server answers that with
its own proxy in front of the Google-sponsored models (`kit/model_proxy/` in the
kit repository, which needs a Vertex AI project). On this PC the same two
settings point at a litellm proxy serving one model from Ollama, so a full
`kit check` costs nothing.

| Piece | Where | Port |
|---|---|---|
| Ollama (`gemma4:26b`, `gemma4:e4b`) | WSL Ubuntu, `/usr/local/bin/ollama` | 11434 |
| proxy, serves `gemma-4-26b` | WSL Ubuntu, `local/ollama_proxy.py` (stdlib) or litellm with `local/run/proxy.yaml` | 4000 |
| `kit check` settings | `proxy.cfg` next to this repository | — |

The model name `gemma-4-26b` in `submission.yaml` is what the proxy is asked
for; `local/setup_local_proxy.py` maps that name to an Ollama tag (`gemma4:26b`
by default, or a lighter one such as `gemma4:e4b` for a first pass). The real
evaluation still runs the entry against `google-cloud/gemma-4-26b`; this only
reproduces the wiring locally.

## Steps

```bash
# 1. one-time settings (writes proxy.cfg outside the entry, reuses the key)
python3 local/setup_local_proxy.py gemma4:e4b

# 2. the proxy, in the background (standard library only, starts at once)
python3 local/ollama_proxy.py gemma4:e4b 4000

#    or litellm, which is what the evaluation server uses (a heavier install)
#    uvx --python 3.12 --from "litellm[proxy]" litellm --config local/run/proxy.yaml --host 0.0.0.0 --port 4000

# 3. prove the wiring the way the check does, then run the checks
python3 local/probe_proxy.py
cd ../ple
uv run python -m kit check ../202701-kaggle-ple --env-file ../proxy.cfg --cancel-test
```

`local/run/` and `proxy.cfg` never go into git: the key is generated on this
machine and stays here. `local/ollama_proxy.py` answers only what the check and
the harness ask for (a chat turn with optional tools), and refuses a request
that does not carry the key.

Litellm's proxy extras pull ~60 packages (polars, protobuf, psycopg and more)
and, on this laptop, took longer to download than the 26B model itself; the
standard-library proxy above is the one to reach for first.
