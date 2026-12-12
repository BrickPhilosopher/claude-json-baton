# claude-json-baton

Zero-dependency Python 3 implementation of the **2-Slot JSON-Baton** multi-stage agent pattern for Anthropic's Messages API (`cache_control: {"type": "ephemeral"}`) and `claude-agent-sdk` subagents.

![Claude-Native 2-Slot JSON-Baton Architecture](assets/claude-baton-architecture.png)

## Why This Pattern Exists
Multi-stage agent workflows (log triage -> code/diff audit -> capture analysis -> patch -> verification) suffer from quadratic input growth and attention dilution when every raw artifact accumulates inside one thread.

**2-Slot JSON-Baton** fixes this purely on the client side:
1. **Fresh Context per Stage (`Slot A <-> Slot B`):** Each stage executes in a clean Messages API call (or isolated `AgentDefinition` subagent) seeing only its own `static_artifact` plus a compact typed JSON State Baton (`~120-300` tokens).
2. **Deterministic Client-Side Fact Merge:** `extract_and_merge_baton()` merges `verified_facts` monotonically in Python so exact identifiers (IPs, commit SHAs, file paths, function names) survive across hops even if a downstream model omits a prior key.
3. **Baton-Last `cache_control` Ordering:** Immutable blocks (`tools -> system -> static_artifact`) sit ahead of `cache_control: {"type": "ephemeral"}` breakpoints; the dynamic JSON baton and stage instruction go last.
4. **Optional Overlapped Stage `k+1` Warm-Up:** While Stage `k` decodes, a background worker pre-warms Stage `k+1`'s immutable prefix (`max_tokens=1`) so Stage `k+1` hits `cache_read_input_tokens` on handoff.

## Verified Empirical Baseline
Evaluated head-to-head (`T=0.0`, 3 deterministic 5-stage Cyber/RE/SWE pipelines, 15 stages total, **30 automated checks**):

| Regime | Cumulative Prompt Tokens | Mean Handoff Context (St 2-5) | Handoff TTFT (St 2-5) | Wall Time | Verified Pass |
|---|---:|---:|---:|---:|---:|
| **Single-Slot Monolithic** | `243,343` (`1.00x`) | `17,645 tok` (`1.00x`) | `726.2 ms` (`1.00x`) | `94.04 s` | `30/30` (`100%`) |
| **2-Slot JSON-Baton (Fresh)** | `61,215` (`3.98x` fewer) | `2,432 tok` (`7.26x` smaller) | `967.7 ms` (`0.75x`) | `87.54 s` (`1.07x`) | `30/30` (`100%`) |
| **2-Slot JSON-Baton (Pipelined Warm)** | **`60,920` (`4.00x` fewer)** | **`2,405 tok` (`7.34x` smaller)** | **`409.2 ms` (`2.37x` vs Fresh)** | **`73.18 s` (`1.28x`)** | **`30/30` (`100%`)** |

See [ONE-PAGE-TEARSHEET.md](ONE-PAGE-TEARSHEET.md) for the full architecture note and Anthropic prompt-caching economics breakdown.

## Honest Tradeoffs
- **Single-read warm-up cost:** Overlapped `max_tokens=1` pre-warming writes cache at `1.25x` and reads at `0.10x` (`1.35x` total on a one-shot block); enable `pipelined_warmup=True` when handoff TTFT matters or prefixes are reused across retries/fan-out, and use fresh baton (`pipelined_warmup=False`) for minimum single-read spend.
- **Schema discipline:** Monotonic fact merging preserves every key emitted into `verified_facts`, but facts omitted from the JSON schema (nuanced prose context) do not cross stage boundaries.
- **Offline vs. live validation:** The bundled `6/6` mock SSE test proves prefix byte-identity, cache hit routing, and monotonic merge offline; live Anthropic token/latency numbers depend on your workload and API tier.

## Repository Contents
- `claude_baton.py` — Zero-dependency Python 3.9+ streaming SSE client for `POST /v1/messages` (`anthropic-version: 2023-06-01`) + `ClaudeBatonPipeline` (`run_monolithic`, `run_baton(pipelined_warmup=False|True)`), monotonic baton merging, and cost accounting.
- `claude_agent_sdk_example.py` — `ClaudeAgentOptions` + `AgentDefinition` isolated subagent adapter keeping parent orchestrator context clean.
- `test_claude_baton.py` — Offline `unittest` suite (`6/6`) with a local stateful HTTP SSE mock server verifying byte-identical warm-up/execution prefix hashing, `cache_read_input_tokens` hits, monotonic fact retention, URL scheme validation, cost math, and SDK dry-run.
- `ONE-PAGE-TEARSHEET.md` — Concise 1-page architecture and Claude prompt-caching economics reference.

## Quick Verification (Offline, No API Key Required)
```bash
python3 -m unittest -v test_claude_baton.py
```

## Live Smoke Test (Anthropic Messages API)
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export CLAUDE_MODEL="claude-sonnet-5-5"
python3 claude_baton.py
```

## License
MIT
