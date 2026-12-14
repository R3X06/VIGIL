"""Thin wrapper around the Anthropic SDK shared by the report and VLM baseline."""
from __future__ import annotations

import time
from dataclasses import dataclass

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
