# AgentForge AI Benchmark Report (`run_20261204_041703_ollama_mistral_full_5d46c4`)

> **Mode Notice:** `smoke_mode=True`, `is_mocked=False`, `ablation_mode=full`.

## 1. Executive Summary
- **Run ID:** `run_20261204_041703_ollama_mistral_full_5d46c4`
- **Model / Provider:** `mistral:latest` (`ollama`, temperature=`0.0`)
- **Cases Executed:** `3/3` completed (`0` agent/runtime failed, `0` rate-limited, `0` skipped)
- **Verified Objective Completion Rate:** `0.0%`
- **Agent Routing Accuracy:** `100.0%`
- **Latency (Avg / P50 / P95):** `283337.3733 ms` / `280642.33 ms` / `311900.68 ms`
- **Automated Judge Overall Quality (Estimate):** `1.0000`

## 2. Experimental Setup
- **Dataset Version:** `1.0.0`
- **Dataset SHA-256 Checksum:** `5acfcd522e9a9398927b44cfe50bb4b9b09b33295554d407e504a5d92d445987`
- **Git Commit:** `f0fd8bf`
- **Prompt Version Hash:** `prompts_1545f2147523`
- **Concurrency:** `1`
- **Timestamps:** `2026-12-04T04:17:03.726041+00:00` → `2026-12-04T04:34:08.345764+00:00`
- **Environment:** Python `3.12.3` on `Windows-11-10.0.26200-SP0`

## 3. Dataset Composition
- **By Category:** `{'career': 1, 'research': 1, 'interview': 1}`
- **By Difficulty:** `{'easy': 3}`

## 4. Model Configurations
- **Spec ID:** `ollama_mistral`
- **Provider / Model:** `ollama` / `mistral:latest`
- **Pricing Source / Date:** `local_ollama_zero_api_cost` (`2026-12-03`)
- **Model Size / Est. RAM:** `4.07 GiB` / `6.7 GB`
- **Native Tool-Calling Support:** `True`
- **Resource Notes:** `Local Ollama weights ~4.07 GiB; est. RAM/VRAM ~6.7 GB; capabilities=[completion, tools]`

## 5. Evaluation Methodology
- **Verified Objective Results:** Agent routing check, tool selection recall, MCP tool execution success, deterministic schema/citation checks, latency, and provider-reported tokens.
- **Automated Evaluation Estimates:** Automated LLM-judge and Phase 5 heuristic estimates; not independent verified ground truth.
- **Human Review Results:** `0` case(s) human-reviewed in this run.

## 6. Overall Metrics
| Metric Category | Metric | Measured Value |
|---|---|---|
| Objective | Deterministic Completion Rate | 0.0% |
| Objective | Agent Routing Accuracy | 100.0% |
| Objective | Deterministic Requirement Coverage | 50.0% |
| Objective | Tool Selection Accuracy | 0.0% |
| Objective | Tool Execution Success Rate | N/A |
| Judge Estimate | Phase 5 Evaluator Completion Rate | 0.0% |
| Judge Estimate | Avg Requirement Coverage | 1.0000 |
| Judge Estimate | Avg Relevance | 1.0000 |
| Judge Estimate | Avg Correctness Assessment (Unverified) | 1.0000 |
| Judge Estimate | Avg Groundedness | 1.0000 |
| Human Review | Reviewed Cases | 0 |

## 7. Agent-Wise Metrics
| Agent | Cases | Completed | Rate-Limited | Det. Completion | Routing Acc | Avg Latency (ms) | Total Tokens | Judge Req Coverage | Judge Groundedness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| career | 1 | 1 | 0 | 0.0% | 100.0% | 315373.8300 | 5025 | 1.0000 | 1.0000 |
| interview | 1 | 1 | 0 | 0.0% | 100.0% | 253995.9600 | 4313 | 1.0000 | Unavailable |
| research | 1 | 1 | 0 | 0.0% | 100.0% | 280642.3300 | 5043 | 1.0000 | 1.0000 |

![Agent Completion Chart](charts/agent_completion.png)

## 8. Latency Analysis
- **Average Latency:** `283337.3733 ms`
- **Median Latency (P50):** `280642.33 ms`
- **P95 Latency:** `311900.68 ms`
- **Avg LLM Calls / Task:** `5.0000`
- **Avg Tool Calls / Task:** `0.0000`

![Latency Chart](charts/latency_distribution.png)

![Tool Execution Chart](charts/tool_execution_success.png)

## 9. Token and Cost Analysis
- **Cases Reporting Tokens:** `3/3`
- **Average Input Tokens:** `3898.6700`
- **Average Output Tokens:** `895.0000`
- **Total Tokens:** `14381`
- **Total Cost (USD):** `0.0000` (source: `local_ollama_zero_api_cost`, date: `2026-12-03`)

![Token Consumption Chart](charts/token_consumption.png)

## 10. Failure Analysis
- **Agent/Runtime Failed Case IDs:** `[]`
- **Rate-Limited Case IDs (Provider Quota — Not Agent Failures):** `[]`
- **Skipped Case IDs:** `[]`
- **Error Categories:** `{}`

## 11. Model Comparison
- Single run recorded; run a second model/ablation and use `generate_comparison_report(...)` for side-by-side results.

## 12. Limitations
- Automated LLM-judge ratings remain model estimates rather than independent ground truth.
- Local Ollama inference uses local CPU/GPU memory (`~4.5–8 GB` depending on model) and runs sequentially (`concurrency=1`) to prevent memory/compute thrashing.
- Local models lacking native `tools` support (`gemma3:4b`, `llama3:latest`) cannot execute autonomous MCP tool loops and are evaluated honestly on completion without fabricated tool outputs.
- Research and resume benchmark cases use synthetic/public fixtures rather than private user files.

## 13. Conclusions
- Completed `3/3` cases cleanly under `full` configuration.
