#!/usr/bin/env python3
"""Offline unit + local HTTP SSE mock server tests for `claude_baton.py` and `claude_agent_sdk_example.py`.

Verifies:
  1. Baton-Last payload layout (`system` + `static_artifact` cached BEFORE dynamic `state_baton`).
  2. Byte-identical prefix match between overlapped Stage k+1 warm-up and Stage k+1 execution,
     proving real `cache_read_input_tokens` hits against a stateful Anthropic SSE mock server.
  3. Deterministic monotonic client-side `verified_facts` merge even when an LLM omits prior keys.
  4. Resilience to fenced markdown JSON, stray prose, and invalid placeholder values (`N/A`, `unknown`).
  5. ~4x prompt-token reduction on a 5-stage pipeline (monolithic vs 2-slot baton) + USD cost math.
  6. Claude Agent SDK adapter dry-run execution with mocked `query`/`ClaudeAgentOptions`/`AgentDefinition`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import http.server
import json
import socketserver
import threading
import time
import unittest
from typing import Any, Dict, List, Set, Tuple

from claude_agent_sdk_example import run_sdk_baton_pipeline
from claude_baton import (
    AnthropicMessagesClient,
    ClaudeBatonPipeline,
    StageSpec,
    StateBaton,
    build_baton_last_payload,
    estimate_cost_usd,
    extract_and_merge_baton,
)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_cached_prefix(payload: Dict[str, Any]) -> Tuple[str, str]:
    """Split an Anthropic request into (cached_prefix_text, uncached_tail_text) at the last cache_control."""
    segments: List[Tuple[str, bool]] = []
    for blk in payload.get("system") or []:
        segments.append((blk.get("text", ""), "cache_control" in blk))
    for msg in payload.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            segments.append((content, False))
        elif isinstance(content, list):
            for blk in content:
                segments.append((blk.get("text", ""), "cache_control" in blk))

    last_cached_idx = -1
    for i, (_, has_cc) in enumerate(segments):
        if has_cc:
            last_cached_idx = i

    if last_cached_idx == -1:
        return "", "".join(s for s, _ in segments)

    prefix = "\n---\n".join(s for s, _ in segments[: last_cached_idx + 1])
    tail = "\n---\n".join(s for s, _ in segments[last_cached_idx + 1 :])
    return prefix, tail


class MockAnthropicState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cached_hashes: Set[str] = set()
        self.requests: List[Dict[str, Any]] = []


def start_mock_anthropic_server() -> Tuple[socketserver.TCPServer, MockAnthropicState, str]:
    state = MockAnthropicState()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)

            prefix_text, tail_text = _extract_cached_prefix(payload)
            prefix_tokens = _approx_tokens(prefix_text) if prefix_text else 0
            tail_tokens = _approx_tokens(tail_text) if tail_text else 0

            with state.lock:
                state.requests.append(payload)
                if prefix_text:
                    h = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()
                    if h in state.cached_hashes:
                        cache_read = prefix_tokens
                        cache_write = 0
                    else:
                        state.cached_hashes.add(h)
                        cache_read = 0
                        cache_write = prefix_tokens
                else:
                    cache_read = 0
                    cache_write = 0

            # Determine stage from prompt content to emit realistic deterministic JSON batons
            full_text = prefix_text + "\n" + tail_text
            if payload.get("max_tokens") == 1:
                reply_text = "{"
                # Simulate small prefill latency on warm-up
                time.sleep(0.01)
            elif "STAGE 1 TASK" in full_text:
                reply_text = json.dumps(
                    {
                        "stage": 1,
                        "verified_facts": {"source_ip": "198.51.100.42", "endpoint": "/api/v2/export"},
                        "summary": "Isolated suspicious export traffic.",
                    }
                )
            elif "STAGE 2 TASK" in full_text:
                # Deliberately omit source_ip to prove client-side monotonic merge preserves it!
                reply_text = "```json\n" + json.dumps(
                    {
                        "stage": 2,
                        "verified_facts": {"vuln_fn": "handle_export", "commit_sha": "a1b2c3d4"},
                        "summary": "Located missing auth check in handle_export.",
                    }
                ) + "\n```"
            elif "STAGE 3 TASK" in full_text:
                reply_text = json.dumps(
                    {
                        "stage": 3,
                        "verified_facts": {"patch_file": "src/export.py", "c2_port": 8443},
                        "summary": "Mapped egress port and target patch file.",
                    }
                )
            elif "STAGE 4 TASK" in full_text:
                reply_text = json.dumps(
                    {
                        "stage": 4,
                        "verified_facts": {"test_case": "test_export_requires_admin"},
                        "summary": "Prepared regression test.",
                    }
                )
            else:
                reply_text = "RECEIPT: patched src/export.py::handle_export (a1b2c3d4) blocking 198.51.100.42:8443."

            # Simulate realistic latency penalty on uncached prefill vs fast cache hit
            if cache_read == 0 and (cache_write + tail_tokens) > 500:
                time.sleep(0.025)
            else:
                time.sleep(0.005)

            out_tokens = max(1, len(reply_text) // 4)
            events = [
                (
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_mock_01",
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": payload.get("model"),
                            "usage": {
                                "input_tokens": tail_tokens,
                                "cache_creation_input_tokens": cache_write,
                                "cache_read_input_tokens": cache_read,
                                "output_tokens": 1,
                            },
                        },
                    },
                ),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply_text}},
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "message_delta",
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": out_tokens}},
                ),
                ("message_stop", {"type": "message_stop"}),
            ]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev_name, ev_body in events:
                chunk = f"event: {ev_name}\ndata: {json.dumps(ev_body)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, f"http://127.0.0.1:{port}/v1/messages"


class TestClaudeBaton(unittest.TestCase):
    def _make_five_stages(self) -> List[StageSpec]:
        # Large static artifacts (~8k-16k chars each -> ~2k-4k tokens) to mimic multi-stage logs/source
        return [
            StageSpec(1, "log_triage", "LOG_LINE_01 " * 1400, "Find source_ip and endpoint.", 256, True),
            StageSpec(2, "code_audit", "CODE_LINE_02 " * 1000, "Find vulnerable function and SHA.", 256, True),
            StageSpec(3, "egress_audit", "PCAP_LINE_03 " * 1000, "Find patch_file and c2_port.", 256, True),
            StageSpec(4, "patch_stage", "TEST_LINE_04 " * 800, "Define regression test_case.", 256, True),
            StageSpec(5, "final_receipt", "POLICY_LINE_05 " * 400, "Emit final incident receipt.", 256, False),
        ]

    def test_baton_last_payload_ordering(self) -> None:
        payload = build_baton_last_payload(
            model="claude-sonnet-5-5",
            system_prompt="S" * 2000,
            static_artifact="A" * 4000,
            dynamic_suffix="STATE BATON + TASK",
            max_tokens=256,
            enable_cache_control=True,
        )
        self.assertIn("cache_control", payload["system"][0])
        user_blocks = payload["messages"][0]["content"]
        self.assertEqual(len(user_blocks), 2)
        self.assertEqual(user_blocks[0]["text"], "A" * 4000)
        self.assertEqual(user_blocks[0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(user_blocks[1]["text"], "STATE BATON + TASK")
        self.assertNotIn("cache_control", user_blocks[1])

    def test_monotonic_fact_merge_and_resilience(self) -> None:
        b0 = StateBaton(completed_stage=1, verified_facts={"source_ip": "198.51.100.42", "keep": "yes"})
        messy_reply = (
            "Here is the baton:\n```json\n"
            '{"stage": 2, "verified_facts": {"vuln_fn": "handle_export", "bad_na": "N/A", "bad_nested": [1, 2]}, "summary": "Audited."}\n'
            "```\nDone."
        )
        b1 = extract_and_merge_baton(messy_reply, b0, stage_id=2)
        self.assertEqual(b1.completed_stage, 2)
        self.assertEqual(b1.verified_facts["source_ip"], "198.51.100.42")
        self.assertEqual(b1.verified_facts["keep"], "yes")
        self.assertEqual(b1.verified_facts["vuln_fn"], "handle_export")
        self.assertNotIn("bad_na", b1.verified_facts)
        self.assertNotIn("bad_nested", b1.verified_facts)
        self.assertEqual(b1.summary, "Audited.")

    def test_end_to_end_sse_prefix_cache_and_token_reduction(self) -> None:
        server, state, url = start_mock_anthropic_server()
        try:
            client = AnthropicMessagesClient(api_key="test-key", api_url=url)
            pipe = ClaudeBatonPipeline(client, model="claude-sonnet-5-5")
            stages = self._make_five_stages()

            mono = pipe.run_monolithic(stages, enable_cache_control=False)
            state.cached_hashes.clear()
            state.requests.clear()

            pipelined = pipe.run_baton(stages, pipelined_warmup=True, enable_cache_control=True)

            # 1. Verify massive cumulative prompt token reduction (>2.5x even on 5 uniform stages)
            token_ratio = mono["total_prompt_tokens"] / pipelined["total_prompt_tokens"]
            self.assertGreater(token_ratio, 2.5)

            # 2. Verify Stage 2-4 hit the warm prefix cache built by Stage k+1 background warm-up!
            st2 = pipelined["stages"][1]
            st3 = pipelined["stages"][2]
            st4 = pipelined["stages"][3]
            self.assertGreater(st2["cache_read_input_tokens"], 2000)
            self.assertGreater(st3["cache_read_input_tokens"], 2000)
            self.assertGreater(st4["cache_read_input_tokens"], 1500)
            self.assertEqual(st2["cache_creation_input_tokens"], 0)

            # 3. Verify Stage 2's deliberate omission of `source_ip` was preserved by client-side merge!
            final_facts = pipelined["final_baton"]["verified_facts"]
            self.assertEqual(final_facts["source_ip"], "198.51.100.42")
            self.assertEqual(final_facts["endpoint"], "/api/v2/export")
            self.assertEqual(final_facts["vuln_fn"], "handle_export")
            self.assertEqual(final_facts["commit_sha"], "a1b2c3d4")
            self.assertEqual(final_facts["patch_file"], "src/export.py")
            self.assertEqual(final_facts["c2_port"], 8443)
            self.assertEqual(final_facts["test_case"], "test_export_requires_admin")

            # 4. Verify slot alternation (slot_0, slot_1, slot_0, slot_1, slot_0)
            slots = [s["slot"] for s in pipelined["stages"]]
            self.assertEqual(slots, ["slot_0", "slot_1", "slot_0", "slot_1", "slot_0"])
        finally:
            server.shutdown()
            server.server_close()

    def test_cost_math(self) -> None:
        # 243,343 uncached vs 60,920 uncached on claude-sonnet-5-5 ($2.00/M input)
        mono_usd = estimate_cost_usd(
            model="claude-sonnet-5-5",
            input_tokens=243_343,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            output_tokens=0,
        )
        baton_usd = estimate_cost_usd(
            model="claude-sonnet-5-5",
            input_tokens=60_920,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            output_tokens=0,
        )
        self.assertAlmostEqual(mono_usd, 0.486686, places=5)
        self.assertAlmostEqual(baton_usd, 0.12184, places=5)
        self.assertAlmostEqual(mono_usd / baton_usd, 3.994, places=2)

    def test_claude_agent_sdk_adapter_dry_run(self) -> None:
        @dataclasses.dataclass
        class FakeAgentDef:
            description: str
            prompt: str

        @dataclasses.dataclass
        class FakeOptions:
            allowed_tools: List[str]
            max_turns: int
            agents: Dict[str, Any]

        @dataclasses.dataclass
        class FakeTextBlock:
            text: str

        @dataclasses.dataclass
        class FakeAssistantMsg:
            content: List[Any]

        seen_prompts: List[str] = []

        async def fake_query(prompt: str, options: FakeOptions):
            seen_prompts.append(prompt)
            self.assertIn("Agent", options.allowed_tools)
            self.assertIn("stage-triage", options.agents)
            if "STAGE 1 TASK" in prompt:
                yield FakeAssistantMsg([FakeTextBlock('{"stage": 1, "verified_facts": {"ip": "203.0.113.19"}, "summary": "Triaged."}')])
            elif "STAGE 2 TASK" in prompt:
                yield FakeAssistantMsg([FakeTextBlock('{"stage": 2, "verified_facts": {"fn": "handle_export"}, "summary": "Audited."}')])
            else:
                yield FakeAssistantMsg([FakeTextBlock("PATCHED handle_export blocking 203.0.113.19")])

        stages = [
            StageSpec(1, "triage", "RAW LOG", "Extract IP.", emit_baton=True),
            StageSpec(2, "audit", "RAW CODE", "Extract fn.", emit_baton=True),
            StageSpec(3, "patch", "AUTH DECORATOR", "Patch it.", emit_baton=False),
        ]
        res = asyncio.run(
            run_sdk_baton_pipeline(
                stages,
                query_fn=fake_query,
                options_cls=FakeOptions,
                agent_def_cls=FakeAgentDef,
            )
        )
        self.assertEqual(len(seen_prompts), 3)
        self.assertIn("203.0.113.19", seen_prompts[2])
        self.assertIn("handle_export", seen_prompts[2])
        self.assertEqual(res["final_baton"].verified_facts, {"ip": "203.0.113.19", "fn": "handle_export"})

    def test_api_url_scheme_validation(self) -> None:
        with self.assertRaises(ValueError):
            AnthropicMessagesClient(api_key="test-key", api_url="file:///etc/passwd")
        with self.assertRaises(ValueError):
            AnthropicMessagesClient(api_key="test-key", api_url="ftp://example.com/v1/messages")
        client = AnthropicMessagesClient(api_key="test-key", api_url="https://api.anthropic.com/v1/messages")
        self.assertEqual(client.api_url, "https://api.anthropic.com/v1/messages")


if __name__ == "__main__":
    unittest.main(verbosity=2)
