"""Calls Claude for the report and the VLM baseline.

Two backends, chosen by `llm.backend` in configs/vigil.yaml:
  api          the Anthropic SDK; needs `ant auth login` or ANTHROPIC_API_KEY, billed per token
  claude_code  the Claude Code command line (`claude -p`), signed in with a Claude account;
               uses the plan's usage limits instead of API billing
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import anthropic


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    model: str
    stop_reason: str | None
    cost_usd: float | None


def call_claude(
    llm_cfg: dict,
    messages: list,
    system: str | None = None,
    max_tokens: int = 16000,
    output_format: dict | None = None,
    client: anthropic.Anthropic | None = None,
) -> LLMResult:
    """One Messages API call. Credentials come from the environment
    (`ant auth login`, or ANTHROPIC_API_KEY)."""
    if llm_cfg.get("backend", "api") == "claude_code":
        return call_claude_code(llm_cfg, messages, system=system, output_format=output_format)
    client = client or anthropic.Anthropic()
    output_config: dict = {"effort": llm_cfg.get("effort", "medium")}
    if output_format is not None:
        output_config["format"] = output_format
    kwargs = dict(
        model=llm_cfg.get("model", "claude-opus-5-5"),
        max_tokens=max_tokens,
        messages=messages,
        output_config=output_config,
    )
    if system:
        kwargs["system"] = system

    t0 = time.perf_counter()
    if llm_cfg.get("use_fallbacks", True):
        # If the model declines, the API re-runs the request on a fallback model in the same call.
        resp = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
        )
    else:
        resp = client.messages.create(**kwargs)
    latency = time.perf_counter() - t0

    if resp.stop_reason == "refusal":
        detail = getattr(resp, "stop_details", None)
        raise RuntimeError(f"Model declined the request: {detail}")
    text = "".join(b.text for b in resp.content if b.type == "text")
    u = resp.usage
    pin, pout = llm_cfg.get("price_in_per_mtok"), llm_cfg.get("price_out_per_mtok")
    cost = (u.input_tokens * pin + u.output_tokens * pout) / 1e6 if pin is not None and pout is not None else None
    return LLMResult(text, u.input_tokens, u.output_tokens, latency, resp.model, resp.stop_reason, cost)


def _cost(llm_cfg: dict, tin: int, tout: int) -> float | None:
    pin, pout = llm_cfg.get("price_in_per_mtok"), llm_cfg.get("price_out_per_mtok")
    return (tin * pin + tout * pout) / 1e6 if pin is not None and pout is not None else None


def _claude_exe(llm_cfg: dict) -> str:
    exe = llm_cfg.get("claude_code_cmd") or os.environ.get("VIGIL_CLAUDE_CMD") or shutil.which("claude")
    if not exe:
        raise RuntimeError("llm.backend is claude_code but the `claude` command was not found. Install Claude "
                           "Code, run `claude` once and sign in with your Claude account, then retry.")
    return exe


def _parse_json(text: str) -> dict:
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        raise ValueError(f"No JSON object in model reply: {text[:200]!r}")
    return json.loads(text[a:b + 1])


def call_claude_code(llm_cfg: dict, messages: list, system: str | None = None,
                     output_format: dict | None = None) -> LLMResult:
    """One request through `claude -p`, using the Claude account Claude Code is signed in with.

    Only single-turn requests are supported (one user message), which is all Vigil sends.
    Images are written to a temporary folder and read with Claude Code's Read tool. A JSON
    schema becomes an instruction in the prompt, and the reply is parsed back to JSON text, so
    callers see the same `text` as with the API backend.
    """
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("claude_code backend takes exactly one user message")
    content = messages[0]["content"]
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content

    with tempfile.TemporaryDirectory(prefix="vigil_cc_") as tmp:
        tmpd, texts, images = Path(tmp), [], []
        for b in blocks:
            if b["type"] == "text":
                texts.append(b["text"])
            elif b["type"] == "image":
                name = f"frame_{len(images)}.jpg"
                (tmpd / name).write_bytes(base64.standard_b64decode(b["source"]["data"]))
                images.append(name)
        prompt = "\n\n".join(texts)
        if images:
            prompt = (f"Use the Read tool to look at these image files in the current folder, in order: "
                      f"{', '.join(images)}. Do not read anything else.\n\n" + prompt)
        if output_format is not None:
            prompt += ("\n\nReply with only one JSON object matching this JSON Schema, with no other text:\n"
                       + json.dumps(output_format["schema"]))
        sys_file = tmpd / "system.txt"
        sys_file.write_text(system or "You are a careful assistant.", encoding="utf-8")

        cmd = [_claude_exe(llm_cfg), "-p", "--output-format", "json",
               "--model", llm_cfg.get("model", "claude-opus-5-5"),
               "--effort", llm_cfg.get("effort", "medium"),
               "--system-prompt-file", str(sys_file),
               "--tools", "Read" if images else "",
               "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
               "--max-turns", str(2 + len(images))]
        if images:
            cmd += ["--allowedTools", "Read"]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                              cwd=tmpd, timeout=float(llm_cfg.get("claude_code_timeout_s", 600)))
        latency = time.perf_counter() - t0

    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude -p failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[:500]}")
    if out.get("is_error"):
        raise RuntimeError(f"claude -p error: {out.get('result')}")
    text = out.get("result") or ""
    if output_format is not None:
        text = json.dumps(_parse_json(text))
    u = out.get("usage") or {}
    tin = int(u.get("input_tokens", 0)) + int(u.get("cache_creation_input_tokens", 0)) + int(u.get("cache_read_input_tokens", 0))
    tout = int(u.get("output_tokens", 0))
    model = next(iter(out.get("modelUsage") or {}), llm_cfg.get("model", ""))
    return LLMResult(text, tin, tout, latency, model, out.get("stop_reason"), _cost(llm_cfg, tin, tout))
