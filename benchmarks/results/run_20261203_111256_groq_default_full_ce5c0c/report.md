# AgentForge AI Benchmark Report (`run_20261203_111256_groq_default_full_ce5c0c`)

> **Mode Notice:** `smoke_mode=True`, `is_mocked=False`, `ablation_mode=full`.

## 1. Executive Summary
- **Run ID:** `run_20261203_111256_groq_default_full_ce5c0c`
- **Model / Provider:** `openai/gpt-oss-120b` (`groq`, temperature=`0.0`)
- **Cases Executed:** `0/3` completed (`3` failed, `0` skipped)
- **Verified Objective Completion Rate:** `N/A`
- **Agent Routing Accuracy:** `N/A`
- **Latency (Avg / P50 / P95):** `Unavailable` / `Unavailable` / `Unavailable`
- **Automated Judge Overall Quality (Estimate):** `Unavailable`

## 2. Experimental Setup
- **Dataset Version:** `1.0.0`
- **Dataset SHA-256 Checksum:** `5acfcd522e9a9398927b44cfe50bb4b9b09b33295554d407e504a5d92d445987`
- **Git Commit:** `f0fd8bf`
- **Prompt Version Hash:** `prompts_1545f2147523`
- **Concurrency:** `1`
- **Timestamps:** `2026-12-03T11:12:56.171870+00:00` → `2026-12-03T11:13:19.181435+00:00`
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
| Objective | Deterministic Completion Rate | N/A |
| Objective | Agent Routing Accuracy | N/A |
| Objective | Deterministic Requirement Coverage | N/A |
| Objective | Tool Selection Accuracy | N/A |
| Objective | Tool Execution Success Rate | N/A |
| Judge Estimate | Phase 5 Evaluator Completion Rate | N/A |
| Judge Estimate | Avg Requirement Coverage | Unavailable |
| Judge Estimate | Avg Relevance | Unavailable |
| Judge Estimate | Avg Correctness Assessment (Unverified) | Unavailable |
| Judge Estimate | Avg Groundedness | Unavailable |
| Human Review | Reviewed Cases | 0 |

## 7. Agent-Wise Metrics
| Agent | Cases | Completed | Det. Completion | Routing Acc | Avg Latency (ms) | Total Tokens | Judge Req Coverage | Judge Groundedness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| career | 1 | 0 | N/A | N/A | Unavailable | Unavailable | Unavailable | Unavailable |
| interview | 1 | 0 | N/A | N/A | Unavailable | Unavailable | Unavailable | Unavailable |
| research | 1 | 0 | N/A | N/A | Unavailable | Unavailable | Unavailable | Unavailable |

## 8. Latency Analysis
- **Average Latency:** `Unavailable`
- **Median Latency (P50):** `Unavailable`
- **P95 Latency:** `Unavailable`
- **Avg LLM Calls / Task:** `Unavailable`
- **Avg Tool Calls / Task:** `Unavailable`

## 9. Token and Cost Analysis
- **Cases Reporting Tokens:** `0/0`
- **Average Input Tokens:** `Unavailable`
- **Average Output Tokens:** `Unavailable`
- **Total Tokens:** `Unavailable`
- **Total Cost (USD):** `Unavailable` (source: `unavailable`, date: `2026-12-03`)

## 10. Failure Analysis
- **Failed Case IDs:** `['bench_career_02', 'bench_research_02', 'bench_interview_03']`
- **Skipped Case IDs:** `[]`
- **Error Categories:** `{'APIConnectionError': 3}`

## 11. Model Comparison
- Single run recorded; run a second model/ablation and use `generate_comparison_report(...)` for side-by-side results.

## 12. Limitations
- Automated LLM-judge ratings remain model estimates rather than independent ground truth.
- Models without verified pricing rates report USD cost honestly as `Unavailable`.
- Research and resume benchmark cases use synthetic/public fixtures rather than private user files.

## 13. Conclusions
- Completed `0/3` cases cleanly under `full` configuration.
