#!/usr/bin/env python3
"""Claude Agent SDK Subagent Adapter for the 2-Slot JSON-Baton Pattern.

Shows how the same stateless JSON-baton orchestration maps directly onto
`claude-agent-sdk` (`ClaudeAgentOptions` + `AgentDefinition`):
  - Each stage runs inside an isolated subagent context (`stage-triage`,
    `stage-audit`, `stage-patch`) so raw logs, search chatter, and diffs
    never bloat the parent orchestrator's context window.
  - The thin Python orchestrator extracts and monotonically merges
    `verified_facts` between stages via `extract_and_merge_baton`.

Install when running live:
    pip install claude-agent-sdk
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

from claude_baton import BATON_OUTPUT_INSTRUCTIONS, StageSpec, StateBaton, extract_and_merge_baton


def build_stage_agent_definitions() -> Dict[str, Dict[str, Any]]:
    """Return reusable `AgentDefinition` configs (wire-compatible kwargs)."""
    return {
        "stage-triage": {
            "description": "Stateless log/capture triage subagent that returns a flat JSON State Baton.",
            "prompt": (
                "You are a stateless triage specialist. Inspect only the supplied artifact, "
                "preserve all incoming verified_facts verbatim, and return ONLY the flat JSON State Baton."
            ),
        },
        "stage-audit": {
            "description": "Stateless code and diff auditor that validates findings and extends the JSON State Baton.",
            "prompt": (
                "You are a stateless code auditor. Verify exact file paths, function names, and root causes "
                "against the incoming State Baton and return ONLY the updated flat JSON State Baton."
            ),
        },
        "stage-patch": {
            "description": "Stateless patch & verification writer consuming the merged JSON State Baton.",
            "prompt": (
                "You are a stateless implementation specialist. Produce the minimal verified patch or "
                "incident receipt strictly grounded in the incoming State Baton's verified_facts."
            ),
        },
    }


async def run_sdk_baton_pipeline(
    stages: List[StageSpec],
    *,
    query_fn: Optional[Callable[..., Any]] = None,
    options_cls: Optional[Any] = None,
    agent_def_cls: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run a multi-stage baton pipeline through `claude-agent-sdk` (or injected mock for tests)."""
    if query_fn is None or options_cls is None or agent_def_cls is None:
        from claude_agent_sdk import (  # type: ignore[import-not-found]
            AgentDefinition,
            ClaudeAgentOptions,
            query,
        )

        query_fn = query_fn or query
        options_cls = options_cls or ClaudeAgentOptions
        agent_def_cls = agent_def_cls or AgentDefinition

    raw_defs = build_stage_agent_definitions()
    agent_defs = {name: agent_def_cls(**cfg) for name, cfg in raw_defs.items()}

    stage_to_agent = {
        1: "stage-triage",
        2: "stage-audit",
    }

    baton = StateBaton()
    stage_outputs: Dict[int, str] = {}

    for st in stages:
        target_agent = stage_to_agent.get(st.stage_id, "stage-patch")
        options = options_cls(
            allowed_tools=["Read", "Grep", "Glob", "Agent"],
            max_turns=6,
            agents=agent_defs,
        )

        prompt_parts = [
            f"Delegate this isolated stage strictly to the `{target_agent}` subagent and return its output verbatim.",
            "",
            "--- STATIC STAGE ARTIFACT ---",
            st.static_artifact,
            "",
            "--- STATE BATON FROM PREVIOUS STAGE ---",
            baton.to_json(),
            "",
            f"--- STAGE {st.stage_id} TASK ---",
            st.task_instruction,
        ]
        if st.emit_baton:
            prompt_parts.append(BATON_OUTPUT_INSTRUCTIONS)
        prompt_text = "\n".join(prompt_parts)

        chunks: List[str] = []
        async for message in query_fn(prompt=prompt_text, options=options):
            content = getattr(message, "content", None)
            if isinstance(content, list):
                for block in content:
                    text = getattr(block, "text", None)
                    if isinstance(text, str) and text:
                        chunks.append(text)
            elif isinstance(message, dict) and isinstance(message.get("text"), str):
                chunks.append(message["text"])

        reply = "".join(chunks)
        stage_outputs[st.stage_id] = reply
        if st.emit_baton:
            baton = extract_and_merge_baton(reply, baton, st.stage_id)

    return {
        "final_baton": baton,
        "outputs": stage_outputs,
    }


if __name__ == "__main__":
    demo_stages = [
        StageSpec(
            stage_id=1,
            name="triage",
            static_artifact="2026-12-06 GET /internal/export 200 user=svc_sync ip=203.0.113.19",
            task_instruction="Extract endpoint, account, and source IP into verified_facts.",
            emit_baton=True,
        ),
        StageSpec(
            stage_id=2,
            name="audit",
            static_artifact="def handle_export(req): return stream_dump(req.args['table']) # missing auth check",
            task_instruction="Add vulnerable function name and root cause to verified_facts.",
            emit_baton=True,
        ),
        StageSpec(
            stage_id=3,
            name="patch",
            static_artifact="Auth decorator available: @require_role('admin')",
            task_instruction="Write the minimal patch and incident summary using verified_facts.",
            emit_baton=False,
        ),
    ]
    asyncio.run(run_sdk_baton_pipeline(demo_stages))
