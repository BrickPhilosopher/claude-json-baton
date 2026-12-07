#!/usr/bin/env python3
"""Claude-Native 2-Slot JSON-Baton Pipeline for Anthropic's Messages API.

Drop-in, zero-dependency Python 3 client orchestration that replaces monolithic
multi-turn context accumulation with stateless stage handoffs carrying a compact
typed JSON State Baton (~120-300 tokens).

Key mechanics:
  1. Context Reset per Stage: Each stage runs in a fresh Messages API call with
     only [system, static_artifact, state_baton, stage_task], preventing
     quadratic token growth and attention dilution ("context rot").
  2. Deterministic Client-Side Fact Merge: Extracted `verified_facts` merge
     monotonically in Python so exact identifiers (IPs, SHAs, endpoints,
     function names, schemas) are never silently dropped across hops.
  3. Baton-Last Prompt Caching: Immutable content (`system` and the stage's
     `static_artifact`) is placed BEFORE the dynamic `state_baton` with
     Anthropic `cache_control: {"type": "ephemeral"}` breakpoints.
  4. Optional Overlapped Prefix Warm-Up: While Stage k decodes, a background
     worker pre-warms Stage k+1's immutable prefix (`max_tokens=1`), so Stage
     k+1 hits Anthropic's ephemeral prompt cache on handoff.

Requires Python 3.9+ standard library only (no third-party packages required).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


DEFAULT_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"

# Minimum token threshold for Anthropic prompt caching (~512 tokens; ~2,048 chars conservative floor)
DEFAULT_MIN_CACHE_CHARS = 1800

# Published base input/output USD per 1M tokens (Anthropic Messages API)
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "claude-haiku-5-5": {
        "input": 0.10,
        "output": 0.50,
        "cache_write_5m": 0.125,
        "cache_write_1h": 0.20,
        "cache_read": 0.01,
    },
    "claude-sonnet-5-5": {
        "input": 2.00,
        "output": 10.00,
        "cache_write_5m": 2.50,
        "cache_write_1h": 4.00,
        "cache_read": 0.20,
    },
    "claude-opus-5-5": {
        "input": 4.00,
        "output": 20.00,
        "cache_write_5m": 5.00,
        "cache_write_1h": 8.00,
        "cache_read": 0.40,
    },
}

DEFAULT_SYSTEM_PROMPT = (
    "You are a senior systems and security engineer operating in a stateless "
    "multi-stage JSON-baton pipeline. Analyze the stage artifact carefully, "
    "preserve every verified identifier (accounts, IPs, endpoints, commit SHAs, "
    "function names, file paths, schemas, hex constants) verbatim, and never "
    "drop verified facts from the incoming State Baton."
)

BATON_OUTPUT_INSTRUCTIONS = (
    "\n\nOUTPUT FORMAT (STRICT — NO PROSE BEFORE OR AFTER):\n"
    "Begin your response immediately with `{` and output ONLY a single flat "
    "JSON State Baton (<= 160 tokens total).\n"
    "Rules:\n"
    "- Keep every existing key/value pair from the incoming `verified_facts`.\n"
    "- Add every newly verified exact identifier discovered in this stage.\n"
    "- Values inside `verified_facts` MUST be flat strings, numbers, or booleans.\n"
    "- Schema:\n"
    '{"stage": <int>, "verified_facts": {"key": "exact_value"}, "summary": "<1 short sentence>"}'
)


@dataclasses.dataclass(frozen=True)
class StageSpec:
    """Definition of one pipeline stage."""

    stage_id: int
    name: str
    static_artifact: str
    task_instruction: str
    max_tokens: int = 1024
    emit_baton: bool = True


@dataclasses.dataclass
class StateBaton:
    """Typed, flat state handed off between stateless stages."""

    completed_stage: int = 0
    verified_facts: Dict[str, Any] = dataclasses.field(default_factory=dict)
    summary: str = "Start pipeline."

    def to_json(self) -> str:
        return json.dumps(
            {
                "completed_stage": self.completed_stage,
                "verified_facts": self.verified_facts,
                "summary": self.summary,
            },
            indent=2,
            sort_keys=True,
        )


@dataclasses.dataclass
class StageMetrics:
    """Telemetry returned for each stage execution."""

    stage_id: int
    name: str
    slot: str
    text: str
    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int
    wall_s: float
    ttft_s: float
    decode_s: float
    decode_tps: float
    baton_chars: int = 0
    warmup_ttft_s: Optional[float] = None

    @property
    def total_prompt_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    @property
    def cache_hit_pct(self) -> float:
        total = self.total_prompt_tokens
        return round(100.0 * self.cache_read_input_tokens / total, 1) if total > 0 else 0.0


def _is_valid_flat_value(val: Any) -> bool:
    if isinstance(val, (bool, int, float)):
        return True
    if isinstance(val, str):
        cleaned = val.strip()
        return bool(cleaned) and cleaned.lower() not in {"unknown", "n/a", "none", "null"}
    return False


def extract_and_merge_baton(
    model_output: str,
    prev_baton: StateBaton,
    stage_id: int,
) -> StateBaton:
    """Parse stage JSON output and monotonically merge `verified_facts` in client code.

    Because prior facts are copied in Python before applying new keys, an LLM
    omission in Stage k cannot erase a verified identifier established in Stage 1..k-1.
    """
    merged: Dict[str, Any] = dict(prev_baton.verified_facts)
    fenced = re.findall(
        r"```(?:baton|json)?\s*\n(.*?)```",
        model_output,
        flags=re.DOTALL | re.IGNORECASE,
    )
    candidates = list(reversed(fenced)) + [model_output]

    parsed: Optional[Dict[str, Any]] = None
    for block in candidates:
        stripped = block.strip()
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed = obj
                break
        except json.JSONDecodeError:
            pass
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(stripped[start : end + 1])
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except json.JSONDecodeError:
                continue

    summary = prev_baton.summary
    if parsed is not None:
        vf = parsed.get("verified_facts")
        if isinstance(vf, dict):
            for k, v in vf.items():
                if _is_valid_flat_value(v):
                    merged[str(k)] = v
        else:
            for k, v in parsed.items():
                if k not in ("stage", "completed_stage", "summary", "next_focus") and _is_valid_flat_value(v):
                    merged[str(k)] = v
        raw_summary = parsed.get("summary") or parsed.get("next_focus") or ""
        if isinstance(raw_summary, str) and raw_summary.strip():
            summary = raw_summary.strip()[:240]

    return StateBaton(
        completed_stage=stage_id,
        verified_facts=merged,
        summary=summary,
    )


def _cache_control_block(cache_ttl: Optional[str] = None) -> Dict[str, str]:
    ctrl: Dict[str, str] = {"type": "ephemeral"}
    if cache_ttl == "1h":
        ctrl["ttl"] = "1h"
    return ctrl


def build_baton_last_payload(
    *,
    model: str,
    system_prompt: str,
    static_artifact: str,
    dynamic_suffix: Optional[str],
    max_tokens: int,
    temperature: float = 0.0,
    stream: bool = True,
    tools: Optional[List[Dict[str, Any]]] = None,
    enable_cache_control: bool = True,
    cache_ttl: Optional[str] = None,
    min_cache_chars: int = DEFAULT_MIN_CACHE_CHARS,
) -> Dict[str, Any]:
    """Construct a Baton-Last Anthropic Messages API request body.

    Ordering invariant (matches Anthropic's prefix hash order: tools -> system -> messages):
      1. `tools`: optional static tool definitions (never mutated mid-pipeline).
      2. `system`: static system block (marked with ephemeral cache_control when eligible).
      3. `messages[0].content[0]`: immutable `static_artifact` (marked with ephemeral
         cache_control when eligible).
      4. `messages[0].content[1]`: dynamic `state_baton` + `task_instruction` (omitted
         during Stage k+1 warm-up so warm-up and live execution share a byte-identical prefix).
    """
    system_block: Dict[str, Any] = {"type": "text", "text": system_prompt}
    if enable_cache_control and len(system_prompt) >= min_cache_chars:
        system_block["cache_control"] = _cache_control_block(cache_ttl)

    artifact_block: Dict[str, Any] = {"type": "text", "text": static_artifact}
    if enable_cache_control and (len(system_prompt) + len(static_artifact)) >= min_cache_chars:
        artifact_block["cache_control"] = _cache_control_block(cache_ttl)

    user_blocks: List[Dict[str, Any]] = [artifact_block]
    if dynamic_suffix:
        user_blocks.append({"type": "text", "text": dynamic_suffix})

    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
        "system": [system_block],
        "messages": [{"role": "user", "content": user_blocks}],
    }
    if tools:
        payload["tools"] = tools
    return payload


def estimate_cost_usd(
    *,
    model: str,
    input_tokens: int,
    cache_creation_input_tokens: int,
    cache_read_input_tokens: int,
    output_tokens: int,
    cache_ttl: Optional[str] = None,
) -> float:
    """Calculate exact USD spend for Anthropic Messages API usage counters."""
    rates = MODEL_PRICING_USD_PER_1M.get(model, MODEL_PRICING_USD_PER_1M[DEFAULT_MODEL])
    write_rate = rates["cache_write_1h"] if cache_ttl == "1h" else rates["cache_write_5m"]
    cost = (
        (input_tokens / 1_000_000.0) * rates["input"]
        + (cache_creation_input_tokens / 1_000_000.0) * write_rate
        + (cache_read_input_tokens / 1_000_000.0) * rates["cache_read"]
        + (output_tokens / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


class AnthropicMessagesClient:
    """Zero-dependency streaming SSE client for Anthropic's `/v1/messages` API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: str = DEFAULT_API_URL,
        api_version: str = DEFAULT_API_VERSION,
        timeout_s: float = 180.0,
    ) -> None:
        parsed_url = urllib.parse.urlparse(api_url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise ValueError(f"Unsupported api_url (must be http:// or https://): {api_url!r}")
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.api_url = api_url
        self.api_version = api_version
        self.timeout_s = timeout_s

    def stream_message(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST to `/v1/messages` with `stream=True` and measure TTFT, decode tok/s, and cache usage."""
        req_payload = dict(payload)
        req_payload["stream"] = True
        body = json.dumps(req_payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.api_version,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        req = urllib.request.Request(self.api_url, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        first_tok_t: Optional[float] = None
        text_parts: List[str] = []

        input_tokens = 0
        cache_creation_input_tokens = 0
        cache_read_input_tokens = 0
        output_tokens = 0

        try:
            resp_ctx = urllib.request.urlopen(req, timeout=self.timeout_s)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = ""
            raise RuntimeError(f"Anthropic HTTP {exc.code} error: {err_body}") from None

        with resp_ctx as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                raw_data = line[5:].strip()
                if not raw_data or raw_data == "[DONE]":
                    continue
                try:
                    ev = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue

                ev_type = ev.get("type")
                if ev_type == "message_start":
                    usage = (ev.get("message") or {}).get("usage") or {}
                    input_tokens = int(usage.get("input_tokens") or 0)
                    cache_creation_input_tokens = int(usage.get("cache_creation_input_tokens") or 0)
                    cache_read_input_tokens = int(usage.get("cache_read_input_tokens") or 0)
                    output_tokens = int(usage.get("output_tokens") or output_tokens)
                elif ev_type == "content_block_delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        chunk = delta.get("text") or ""
                        if chunk:
                            if first_tok_t is None:
                                first_tok_t = time.perf_counter()
                            text_parts.append(chunk)
                elif ev_type == "message_delta":
                    usage = ev.get("usage") or {}
                    if "output_tokens" in usage:
                        output_tokens = int(usage["output_tokens"])
                elif ev_type == "error":
                    err = ev.get("error") or {}
                    raise RuntimeError(
                        f"Anthropic stream error ({err.get('type', 'unknown')}): {err.get('message', '')}"
                    )

        t_end = time.perf_counter()
        wall_s = t_end - t0
        ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
        decode_s = max(t_end - (first_tok_t if first_tok_t is not None else t0), 1e-6)
        text = "".join(text_parts)
        if output_tokens == 0 and text:
            output_tokens = max(1, len(text) // 4)
        decode_tps = (output_tokens / decode_s) if output_tokens > 0 else 0.0

        return {
            "text": text,
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": cache_creation_input_tokens,
            "cache_read_input_tokens": cache_read_input_tokens,
            "output_tokens": output_tokens,
            "wall_s": round(wall_s, 4),
            "ttft_s": round(ttft_s, 4),
            "decode_s": round(decode_s, 4),
            "decode_tps": round(decode_tps, 2),
        }


class ClaudeBatonPipeline:
    """Runs multi-stage agent pipelines under Monolithic or 2-Slot Baton regimes."""

    def __init__(
        self,
        client: AnthropicMessagesClient,
        *,
        model: str = DEFAULT_MODEL,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.0,
        cache_ttl: Optional[str] = None,
        min_cache_chars: int = DEFAULT_MIN_CACHE_CHARS,
    ) -> None:
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.cache_ttl = cache_ttl
        self.min_cache_chars = min_cache_chars

    def run_monolithic(
        self,
        stages: List[StageSpec],
        *,
        enable_cache_control: bool = False,
    ) -> Dict[str, Any]:
        """Baseline: accumulate every raw stage artifact and reply in one growing conversation."""
        messages: List[Dict[str, Any]] = []
        metrics: List[StageMetrics] = []
        outputs: Dict[int, str] = {}
        t0 = time.perf_counter()

        for st in stages:
            user_text = f"{st.static_artifact}\n\n--- STAGE {st.stage_id} TASK ---\n{st.task_instruction}"
            block: Dict[str, Any] = {"type": "text", "text": user_text}
            if enable_cache_control and len(user_text) >= self.min_cache_chars:
                block["cache_control"] = _cache_control_block(self.cache_ttl)
            messages.append({"role": "user", "content": [block]})

            system_block: Dict[str, Any] = {"type": "text", "text": self.system_prompt}
            if enable_cache_control and len(self.system_prompt) >= self.min_cache_chars:
                system_block["cache_control"] = _cache_control_block(self.cache_ttl)

            payload = {
                "model": self.model,
                "max_tokens": st.max_tokens,
                "temperature": self.temperature,
                "stream": True,
                "system": [system_block],
                "messages": list(messages),
            }
            res = self.client.stream_message(payload)
            messages.append({"role": "assistant", "content": res["text"]})
            outputs[st.stage_id] = res["text"]
            metrics.append(
                StageMetrics(
                    stage_id=st.stage_id,
                    name=st.name,
                    slot="slot_0",
                    text=res["text"],
                    input_tokens=res["input_tokens"],
                    cache_creation_input_tokens=res["cache_creation_input_tokens"],
                    cache_read_input_tokens=res["cache_read_input_tokens"],
                    output_tokens=res["output_tokens"],
                    wall_s=res["wall_s"],
                    ttft_s=res["ttft_s"],
                    decode_s=res["decode_s"],
                    decode_tps=res["decode_tps"],
                )
            )

        return self._summarize(
            arm="single_slot_monolithic",
            total_wall_s=round(time.perf_counter() - t0, 4),
            metrics=metrics,
            outputs=outputs,
            final_baton=None,
        )

    def run_baton(
        self,
        stages: List[StageSpec],
        *,
        pipelined_warmup: bool = True,
        enable_cache_control: bool = True,
        on_stage_complete: Optional[Callable[[StageSpec, StateBaton, StageMetrics], None]] = None,
    ) -> Dict[str, Any]:
        """2-Slot Ping-Pong JSON-Baton execution with optional Stage k+1 prefix cache warm-up."""
        arm = "claude_2slot_baton_pipelined" if pipelined_warmup else "claude_2slot_baton_fresh"
        baton = StateBaton()
        metrics: List[StageMetrics] = []
        outputs: Dict[int, str] = {}
        t0 = time.perf_counter()

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        warmup_future: Optional[concurrent.futures.Future] = None

        try:
            for idx, st in enumerate(stages):
                slot_label = f"slot_{idx % 2}"
                warmup_ttft: Optional[float] = None

                if warmup_future is not None:
                    try:
                        warm_res = warmup_future.result(timeout=30.0)
                        warmup_ttft = warm_res.get("ttft_s")
                    except Exception:
                        warmup_ttft = None
                    warmup_future = None

                # Launch overlapped Stage k+1 prefix warm-up only when next artifact is cache-eligible
                if pipelined_warmup and enable_cache_control and idx + 1 < len(stages):
                    nxt = stages[idx + 1]
                    if (len(self.system_prompt) + len(nxt.static_artifact)) >= self.min_cache_chars:
                        warm_payload = build_baton_last_payload(
                            model=self.model,
                            system_prompt=self.system_prompt,
                            static_artifact=nxt.static_artifact,
                            dynamic_suffix=None,
                            max_tokens=1,
                            temperature=self.temperature,
                            stream=True,
                            enable_cache_control=True,
                            cache_ttl=self.cache_ttl,
                            min_cache_chars=self.min_cache_chars,
                        )
                        warmup_future = pool.submit(self.client.stream_message, warm_payload)

                suffix = (
                    f"\n\n--- STATE BATON FROM PREVIOUS SLOT ---\n{baton.to_json()}\n\n"
                    f"--- STAGE {st.stage_id} TASK ---\n{st.task_instruction}"
                )
                if st.emit_baton:
                    suffix += BATON_OUTPUT_INSTRUCTIONS

                payload = build_baton_last_payload(
                    model=self.model,
                    system_prompt=self.system_prompt,
                    static_artifact=st.static_artifact,
                    dynamic_suffix=suffix,
                    max_tokens=st.max_tokens,
                    temperature=self.temperature,
                    stream=True,
                    enable_cache_control=enable_cache_control,
                    cache_ttl=self.cache_ttl,
                    min_cache_chars=self.min_cache_chars,
                )
                res = self.client.stream_message(payload)
                outputs[st.stage_id] = res["text"]

                if st.emit_baton:
                    baton = extract_and_merge_baton(res["text"], baton, st.stage_id)
                else:
                    baton = StateBaton(
                        completed_stage=st.stage_id,
                        verified_facts=dict(baton.verified_facts),
                        summary=f"Completed {st.name}.",
                    )

                stage_metric = StageMetrics(
                    stage_id=st.stage_id,
                    name=st.name,
                    slot=slot_label,
                    text=res["text"],
                    input_tokens=res["input_tokens"],
                    cache_creation_input_tokens=res["cache_creation_input_tokens"],
                    cache_read_input_tokens=res["cache_read_input_tokens"],
                    output_tokens=res["output_tokens"],
                    wall_s=res["wall_s"],
                    ttft_s=res["ttft_s"],
                    decode_s=res["decode_s"],
                    decode_tps=res["decode_tps"],
                    baton_chars=len(baton.to_json()),
                    warmup_ttft_s=warmup_ttft,
                )
                metrics.append(stage_metric)
                if on_stage_complete is not None:
                    on_stage_complete(st, baton, stage_metric)
        finally:
            if warmup_future is not None:
                try:
                    warmup_future.result(timeout=15.0)
                except Exception:
                    pass
            pool.shutdown(wait=True)

        return self._summarize(
            arm=arm,
            total_wall_s=round(time.perf_counter() - t0, 4),
            metrics=metrics,
            outputs=outputs,
            final_baton=baton,
        )

    def _summarize(
        self,
        *,
        arm: str,
        total_wall_s: float,
        metrics: List[StageMetrics],
        outputs: Dict[int, str],
        final_baton: Optional[StateBaton],
    ) -> Dict[str, Any]:
        total_in = sum(m.input_tokens for m in metrics)
        total_cw = sum(m.cache_creation_input_tokens for m in metrics)
        total_cr = sum(m.cache_read_input_tokens for m in metrics)
        total_out = sum(m.output_tokens for m in metrics)
        total_prompt = sum(m.total_prompt_tokens for m in metrics)
        handoff_metrics = [m for m in metrics if m.stage_id >= 2]
        handoff_ttft_s = (
            round(statistics.mean(m.ttft_s for m in handoff_metrics), 4)
            if handoff_metrics
            else (metrics[0].ttft_s if metrics else 0.0)
        )
        handoff_mean_prompt = (
            round(statistics.mean(m.total_prompt_tokens for m in handoff_metrics), 1)
            if handoff_metrics
            else 0.0
        )
        est_cost = estimate_cost_usd(
            model=self.model,
            input_tokens=total_in,
            cache_creation_input_tokens=total_cw,
            cache_read_input_tokens=total_cr,
            output_tokens=total_out,
            cache_ttl=self.cache_ttl,
        )
        return {
            "arm": arm,
            "model": self.model,
            "total_wall_s": total_wall_s,
            "total_prompt_tokens": total_prompt,
            "input_tokens": total_in,
            "cache_creation_input_tokens": total_cw,
            "cache_read_input_tokens": total_cr,
            "output_tokens": total_out,
            "peak_context_tokens": max((m.total_prompt_tokens + m.output_tokens for m in metrics), default=0),
            "handoff_mean_prompt_tokens": handoff_mean_prompt,
            "handoff_ttft_s": handoff_ttft_s,
            "estimated_cost_usd": est_cost,
            "stages": [dataclasses.asdict(m) for m in metrics],
            "outputs": outputs,
            "final_baton": dataclasses.asdict(final_baton) if final_baton else None,
        }


def run_demo_cli() -> int:
    """Minimal CLI showing live invocation against Anthropic's Messages API."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Set ANTHROPIC_API_KEY to run a live smoke test, or run `pytest test_claude_baton.py` offline.")
        return 1

    stages = [
        StageSpec(
            stage_id=1,
            name="gateway_log_triage",
            static_artifact="2026-12-06T11:02:14Z POST /api/v2/export user=svc-backup ip=198.51.100.42 status=200\n",
            task_instruction="Identify the suspicious endpoint, account, and source IP.",
            max_tokens=256,
            emit_baton=True,
        ),
        StageSpec(
            stage_id=2,
            name="final_receipt",
            static_artifact="Remediation policy: revoke service token and block source IP at edge WAF.\n",
            task_instruction="Emit a 2-line incident receipt citing every verified fact from the baton.",
            max_tokens=256,
            emit_baton=False,
        ),
    ]
    client = AnthropicMessagesClient(api_key=api_key)
    pipe = ClaudeBatonPipeline(client, model=os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL))
    result = pipe.run_baton(stages, pipelined_warmup=True)
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_demo_cli())
