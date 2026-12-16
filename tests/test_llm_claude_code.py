"""The claude_code backend, with `claude -p` replaced by a fake (no account or network used)."""
import base64
import json
import subprocess
from pathlib import Path

import pytest

from vigil import llm

CFG = {"backend": "claude_code", "claude_code_cmd": "claude", "model": "claude-opus-5-5",
       "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0}


def _fake(reply: str, seen: dict, is_error=False):
    def run(cmd, input, cwd, **kw):
        seen.update(cmd=cmd, prompt=input, files=sorted(p.name for p in Path(cwd).iterdir()),
                    system=(Path(cwd) / "system.txt").read_text(encoding="utf-8"))
        out = {"result": reply, "is_error": is_error, "stop_reason": "end_turn",
               "usage": {"input_tokens": 100, "cache_read_input_tokens": 900, "output_tokens": 50},
               "modelUsage": {"claude-opus-5-5": {}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(out), "")
    return run


def test_text_request(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm.subprocess, "run", _fake("# Report", seen))
    r = llm.call_claude(CFG, [{"role": "user", "content": "Write it."}], system="SYS")
    assert r.text == "# Report" and r.input_tokens == 1000 and r.output_tokens == 50
    assert r.cost_usd == pytest.approx((1000 * 4 + 50 * 20) / 1e6)
    assert seen["prompt"] == "Write it." and seen["system"] == "SYS"
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""


def test_images_and_schema(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm.subprocess, "run", _fake('Here:\n```json\n{"mask_violation": true}\n```', seen))
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(b"jpg").decode()}}
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    r = llm.call_claude(CFG, [{"role": "user", "content": [img, img, {"type": "text", "text": "Q"}]}],
                        output_format=fmt)
    assert json.loads(r.text) == {"mask_violation": True}
    assert seen["files"] == ["frame_0.jpg", "frame_1.jpg", "system.txt"]
    assert "frame_0.jpg, frame_1.jpg" in seen["prompt"] and "JSON Schema" in seen["prompt"]
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == "Read"


def test_error_is_raised(monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run", _fake("Failed to authenticate", {}, is_error=True))
    with pytest.raises(RuntimeError, match="authenticate"):
        llm.call_claude(CFG, [{"role": "user", "content": "x"}])
