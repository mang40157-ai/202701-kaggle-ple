"""Local Ollama proxy: the OpenAI response must keep Ollama's done_reason.

Run 6 (cooling-water-flush-plan) showed 18 of 37 replies as `finish=stop tools=none
text_chars=0 out=1600`: gemma4:26b spent the whole max_tokens budget on thinking and
Ollama answered done_reason="length", but the proxy turned every done reply into "stop".
"""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "local"))
_saved_argv = sys.argv
sys.argv = [sys.argv[0]]  # the proxy reads TAG/PORT from argv at import time
try:
    import ollama_proxy as proxy  # noqa: E402
finally:
    sys.argv = _saved_argv


class DoneReasonTest(unittest.TestCase):
    def test_length_is_forwarded(self):
        out = proxy.to_openai({
            "done": True, "done_reason": "length",
            "message": {"content": "", "thinking": "long chain"},
            "prompt_eval_count": 10, "eval_count": 1600,
        })
        self.assertEqual(out["choices"][0]["finish_reason"], "length")
        self.assertEqual(out["usage"]["completion_tokens"], 1600)

    def test_stop_stays_stop(self):
        out = proxy.to_openai({
            "done": True, "done_reason": "stop", "message": {"content": "answer"},
            "prompt_eval_count": 10, "eval_count": 3,
        })
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")

    def test_tool_calls_stay_tool_calls(self):
        out = proxy.to_openai({
            "done": True, "done_reason": "stop",
            "message": {"content": "", "tool_calls": [{"function": {"name": "exec", "arguments": {"command": "ls"}}}]},
        })
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")

    def test_length_wins_over_tool_calls(self):
        """P0-2: smoke call 6 was a tool call cut at the output cap; the proxy reported
        finish=tool_calls (length lost) so the harness executed the half-written heredoc."""
        out = proxy.to_openai({
            "done": True, "done_reason": "length",
            "message": {"content": "", "tool_calls": [
                {"function": {"name": "exec", "arguments": {"command": "python3 - <<'PY'\nimport openpyxl"}}},
            ]},
            "prompt_eval_count": 100, "eval_count": 1600,
        })
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "length")
        # the partial call stays visible so the harness can log what was cut
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "exec")
        self.assertEqual(out["usage"]["completion_tokens"], 1600)


class NumCtxEnvTest(unittest.TestCase):
    """P0-7d: the local proxy's context window can be raised for a smoke without changing the default."""

    def test_default_is_32768_and_env_raises_it(self):
        import importlib
        import os
        from unittest.mock import patch

        self.assertEqual(proxy.NUM_CTX, 32768)
        saved_argv = sys.argv
        sys.argv = [sys.argv[0]]
        try:
            with patch.dict(os.environ, {"PLE_PROXY_NUM_CTX": "49152"}):
                reloaded = importlib.reload(proxy)
            self.assertEqual(reloaded.NUM_CTX, 49152)
            importlib.reload(proxy)
            self.assertEqual(proxy.NUM_CTX, 32768)
        finally:
            sys.argv = saved_argv


if __name__ == "__main__":
    unittest.main()
