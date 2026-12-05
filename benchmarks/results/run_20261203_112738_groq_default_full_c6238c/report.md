# AgentForge AI Benchmark Report (`run_20261203_112738_groq_default_full_c6238c`)

> **Mode Notice:** `smoke_mode=True`, `is_mocked=False`, `ablation_mode=full`.

## 1. Executive Summary
- **Run ID:** `run_20261203_112738_groq_default_full_c6238c`
- **Model / Provider:** `openai/gpt-oss-120b` (`groq`, temperature=`0.0`)
- **Cases Executed:** `2/3` completed (`1` failed, `0` skipped)
- **Verified Objective Completion Rate:** `50.0%`
- **Agent Routing Accuracy:** `50.0%`
- **Latency (Avg / P50 / P95):** `11341.215 ms` / `11341.22 ms` / `17260.33 ms`
- **Automated Judge Overall Quality (Estimate):** `0.9500`

## 2. Experimental Setup
- **Dataset Version:** `1.0.0`
- **Dataset SHA-256 Checksum:** `5acfcd522e9a9398927b44cfe50bb4b9b09b33295554d407e504a5d92d445987`
- **Git Commit:** `f0fd8bf`
- **Prompt Version Hash:** `prompts_1545f2147523`
- **Concurrency:** `1`
- **Timestamps:** `2026-12-03T11:27:38.461289+00:00` → `2026-12-03T11:29:05.075907+00:00`
- **Environment:** Python `3.12.3` on `Windows-11-10.0.26200-SP0`

## 3. Dataset Composition
- **By Category:** `{'career': 1, 'research': 1, 'interview': 1}`
- **By Difficulty:** `{'easy': 3}`

## 4. Model Configurations
- **Spec ID:** `groq_default`
- **Provider / Model:** `groq` / `openai/gpt-oss-120b`
- **Pricing Source / Date:** `unavailable` (`2026-12-03`)

## 5. Evaluation Methodology
- **Verified Objective Results:** Agent routing check, tool selection recall, MCP tool execution success, deterministic schema/citation checks, latency, and provider-reported tokens.
- **Automated Evaluation Estimates:** Automated LLM-judge and Phase 5 heuristic estimates; not independent verified ground truth.
- **Human Review Results:** `0` case(s) human-reviewed in this run.

## 6. Overall Metrics
| Metric Category | Metric | Measured Value |
|---|---|---|
| Objective | Deterministic Completion Rate | 50.0% |
| Objective | Agent Routing Accuracy | 50.0% |
| Objective | Deterministic Requirement Coverage | 75.0% |
| Objective | Tool Selection Accuracy | 100.0% |
| Objective | Tool Execution Success Rate | 100.0% |
| Judge Estimate | Phase 5 Evaluator Completion Rate | 50.0% |
| Judge Estimate | Avg Requirement Coverage | 0.8300 |
| Judge Estimate | Avg Relevance | 0.9500 |
| Judge Estimate | Avg Correctness Assessment (Unverified) | 0.9750 |
| Judge Estimate | Avg Groundedness | 1.0000 |
| Human Review | Reviewed Cases | 0 |

## 7. Agent-Wise Metrics
| Agent | Cases | Completed | Det. Completion | Routing Acc | Avg Latency (ms) | Total Tokens | Judge Req Coverage | Judge Groundedness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| career | 1 | 1 | 100.0% | 0.0% | 4764.4200 | 3215 | 0.6600 | 1.0000 |
| interview | 1 | 0 | N/A | N/A | Unavailable | Unavailable | Unavailable | Unavailable |
| research | 1 | 1 | 0.0% | 100.0% | 17918.0100 | 6598 | 1.0000 | 1.0000 |

![Agent Completion Chart](charts/agent_completion.png)

## 8. Latency Analysis
- **Average Latency:** `11341.215 ms`
- **Median Latency (P50):** `11341.22 ms`
- **P95 Latency:** `17260.33 ms`
- **Avg LLM Calls / Task:** `5.5000`
- **Avg Tool Calls / Task:** `0.5000`

![Latency Chart](charts/latency_distribution.png)

![Tool Execution Chart](charts/tool_execution_success.png)

## 9. Token and Cost Analysis
- **Cases Reporting Tokens:** `2/2`
- **Average Input Tokens:** `3065.0000`
- **Average Output Tokens:** `1841.5000`
- **Total Tokens:** `9813`
- **Total Cost (USD):** `Unavailable` (source: `unavailable`, date: `2026-12-03`)

![Token Consumption Chart](charts/token_consumption.png)

## 10. Failure Analysis
- **Failed Case IDs:** `['bench_interview_03']`
- **Skipped Case IDs:** `[]`
- **Error Categories:** `{'RateLimitError': 1}`

## 11. Model Comparison
- Single run recorded; run a second model/ablation and use `generate_comparison_report(...)` for side-by-side results.

## 12. Limitations
- Automated LLM-judge ratings remain model estimates rather than independent ground truth.
- Models without verified pricing rates report USD cost honestly as `Unavailable`.
- Research and resume benchmark cases use synthetic/public fixtures rather than private user files.

## 13. Conclusions
- Completed `2/3` cases cleanly under `full` configuration.
