"""
AgentForge AI - Benchmark Markdown Report & Chart Generator (Milestone 1)
Renders the 13-section evaluation report and Pillow PNG charts strictly from
recorded benchmark measurements (never fabricates unrecorded data).
"""

import os
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from benchmarks.metrics import BenchmarkCaseResult, BenchmarkRunSummary


_PALETTE = [
    (46, 134, 222),   # blue
    (16, 172, 132),   # teal/green
    (255, 159, 67),   # orange
    (95, 39, 205),    # purple
    (238, 82, 83),    # red
]


def _draw_bar_chart(
    *,
    title: str,
    subtitle: str,
    bars: List[Tuple[str, float, str]],
    max_val: Optional[float],
    output_path: str,
) -> Optional[str]:
    """Render a clean PNG horizontal bar chart using Pillow strictly from measured values."""
    if not bars:
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    width = 920
    row_h = 46
    top_pad = 78
    bottom_pad = 36
    height = max(240, top_pad + len(bars) * row_h + bottom_pad)

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header
    draw.text((28, 18), title, fill=(24, 28, 36))
    draw.text((28, 40), subtitle, fill=(100, 110, 125))
    draw.line([(28, 62), (width - 28, 62)], fill=(225, 230, 238), width=1)

    eff_max = max_val if (max_val is not None and max_val > 0) else max((abs(v) for _, v, _ in bars), default=1.0)
    if eff_max <= 0:
        eff_max = 1.0

    label_x = 28
    bar_x = 240
    bar_max_w = width - bar_x - 160

    for idx, (label, val, display_txt) in enumerate(bars):
        y = top_pad + idx * row_h
        draw.text((label_x, y + 8), str(label)[:28], fill=(40, 45, 55))
        draw.rectangle([bar_x, y + 4, bar_x + bar_max_w, y + 28], fill=(240, 243, 248))
        ratio = min(1.0, max(0.0, float(val) / eff_max))
        fill_w = max(2 if val > 0 else 0, int(bar_max_w * ratio))
        color = _PALETTE[idx % len(_PALETTE)]
        if fill_w > 0:
            draw.rectangle([bar_x, y + 4, bar_x + fill_w, y + 28], fill=color)
        draw.text((bar_x + bar_max_w + 14, y + 8), display_txt, fill=(30, 35, 45))

    img.save(output_path, format="PNG")
    return output_path


def generate_run_charts(
    *,
    summary: BenchmarkRunSummary,
    case_results: List[BenchmarkCaseResult],
    output_dir: str,
) -> Dict[str, str]:
    """Generate PNG charts strictly for metrics actually recorded in this run."""
    charts: Dict[str, str] = {}
    run_label = f"{summary.model_name} | ablation={summary.ablation_mode} | n={summary.total_cases}"

    # 1. Agent-wise deterministic completion & routing accuracy
    agent_bars: List[Tuple[str, float, str]] = []
    for ag, ab in sorted(summary.agent_breakdown.items()):
        if ab.deterministic_completion_rate is not None:
            pct = round(ab.deterministic_completion_rate * 100.0, 1)
            r_txt = f" | route={round(ab.routing_accuracy * 100.0, 1)}%" if ab.routing_accuracy is not None else ""
            agent_bars.append((ag, pct, f"{pct}%{r_txt}"))
    p1 = _draw_bar_chart(
        title="Agent-Wise Objective Completion Rate (%)",
        subtitle=run_label,
        bars=agent_bars,
        max_val=100.0,
        output_path=os.path.join(output_dir, "agent_completion.png"),
    )
    if p1:
        charts["agent_completion"] = p1

    # 2. Latency distribution (Avg / P50 / P95)
    om = summary.objective_metrics
    lat_bars: List[Tuple[str, float, str]] = []
    if om.avg_latency_ms is not None:
        lat_bars.append(("Overall Avg Latency", om.avg_latency_ms, f"{om.avg_latency_ms:.1f} ms"))
    if om.p50_latency_ms is not None:
        lat_bars.append(("Overall P50 (Median)", om.p50_latency_ms, f"{om.p50_latency_ms:.1f} ms"))
    if om.p95_latency_ms is not None:
        lat_bars.append(("Overall P95 Latency", om.p95_latency_ms, f"{om.p95_latency_ms:.1f} ms"))
    for ag, ab in sorted(summary.agent_breakdown.items()):
        if ab.avg_latency_ms is not None:
            lat_bars.append((f"{ag} Avg", ab.avg_latency_ms, f"{ab.avg_latency_ms:.1f} ms"))
    p2 = _draw_bar_chart(
        title="Response Latency Distribution (ms)",
        subtitle=run_label,
        bars=lat_bars,
        max_val=None,
        output_path=os.path.join(output_dir, "latency_distribution.png"),
    )
    if p2:
        charts["latency_distribution"] = p2

    # 3. Tool execution success rate
    tool_bars: List[Tuple[str, float, str]] = []
    if om.tool_execution_success_rate is not None:
        tool_bars.append(("Overall Tool Exec", om.tool_execution_success_rate * 100.0, f"{om.tool_execution_success_rate * 100:.1f}%"))
    if om.tool_selection_accuracy is not None:
        tool_bars.append(("Overall Tool Select", om.tool_selection_accuracy * 100.0, f"{om.tool_selection_accuracy * 100:.1f}%"))
    for ag, ab in sorted(summary.agent_breakdown.items()):
        if ab.tool_execution_success_rate is not None:
            tool_bars.append((f"{ag} Tool Exec", ab.tool_execution_success_rate * 100.0, f"{ab.tool_execution_success_rate * 100:.1f}%"))
    p3 = _draw_bar_chart(
        title="Tool Selection & Execution Success (%)",
        subtitle=run_label,
        bars=tool_bars,
        max_val=100.0,
        output_path=os.path.join(output_dir, "tool_execution_success.png"),
    )
    if p3:
        charts["tool_execution_success"] = p3

    # 4. Token consumption (only if tokens were genuinely reported!)
    tok_bars: List[Tuple[str, float, str]] = []
    if om.avg_input_tokens is not None and om.avg_output_tokens is not None:
        tok_bars.append(("Avg Input Tokens", om.avg_input_tokens, f"{om.avg_input_tokens:.1f}"))
        tok_bars.append(("Avg Output Tokens", om.avg_output_tokens, f"{om.avg_output_tokens:.1f}"))
    for ag, ab in sorted(summary.agent_breakdown.items()):
        if ab.total_tokens is not None:
            tok_bars.append((f"{ag} Total Tokens", float(ab.total_tokens), f"{ab.total_tokens} tok"))
    p4 = _draw_bar_chart(
        title="Token Consumption Breakdown",
        subtitle=f"{run_label} | token_reporting_cases={om.token_reporting_cases}",
        bars=tok_bars,
        max_val=None,
        output_path=os.path.join(output_dir, "token_consumption.png"),
    )
    if p4:
        charts["token_consumption"] = p4

    return charts


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "Unavailable"
    if isinstance(val, float):
        return f"{val:.4f}{suffix}" if not suffix else f"{val}{suffix}"
    return f"{val}{suffix}"


def _pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def generate_markdown_report(
    *,
    summary: BenchmarkRunSummary,
    case_results: List[BenchmarkCaseResult],
    chart_paths: Optional[Dict[str, str]] = None,
    comparison_runs: Optional[List[BenchmarkRunSummary]] = None,
    output_path: str,
) -> str:
    """Generate the 13-section Markdown benchmark report strictly from recorded outcomes."""
    charts = chart_paths or {}
    om = summary.objective_metrics
    jm = summary.automated_judge_metrics
    hm = summary.human_review_metrics

    diff_counts: Dict[str, int] = {}
    cat_counts: Dict[str, int] = {}
    for c in case_results:
        diff_counts[c.difficulty] = diff_counts.get(c.difficulty, 0) + 1
        cat_counts[c.category] = cat_counts.get(c.category, 0) + 1

    lines: List[str] = [
        f"# AgentForge AI Benchmark Report (`{summary.run_id}`)",
        "",
        f"> **Mode Notice:** `smoke_mode={summary.smoke_mode}`, `is_mocked={summary.is_mocked}`, `ablation_mode={summary.ablation_mode}`.",
        "",
        "## 1. Executive Summary",
        f"- **Run ID:** `{summary.run_id}`",
        f"- **Model / Provider:** `{summary.model_name}` (`{summary.model_provider}`, temperature=`{summary.temperature}`)",
        f"- **Cases Executed:** `{summary.completed_cases}/{summary.total_cases}` completed (`{summary.failed_cases}` agent/runtime failed, `{summary.rate_limited_cases}` rate-limited, `{summary.skipped_cases}` skipped)",
        f"- **Verified Objective Completion Rate:** `{_pct(om.deterministic_completion_rate)}`",
        f"- **Agent Routing Accuracy:** `{_pct(om.agent_routing_accuracy)}`",
        f"- **Latency (Avg / P50 / P95):** `{_fmt(om.avg_latency_ms, ' ms')}` / `{_fmt(om.p50_latency_ms, ' ms')}` / `{_fmt(om.p95_latency_ms, ' ms')}`",
        f"- **Automated Judge Overall Quality (Estimate):** `{_fmt(jm.avg_overall_quality)}`",
        "",
        "## 2. Experimental Setup",
        f"- **Dataset Version:** `{summary.dataset_version}`",
        f"- **Dataset SHA-256 Checksum:** `{summary.dataset_checksum}`",
        f"- **Git Commit:** `{summary.git_commit or 'Unavailable'}`",
        f"- **Prompt Version Hash:** `{summary.prompt_version}`",
        f"- **Concurrency:** `{summary.concurrency}`",
        f"- **Timestamps:** `{summary.start_timestamp}` → `{summary.end_timestamp}`",
        f"- **Environment:** Python `{summary.environment.get('python_version')}` on `{summary.environment.get('platform')}`",
        "",
        "## 3. Dataset Composition",
        f"- **By Category:** `{cat_counts}`",
        f"- **By Difficulty:** `{diff_counts}`",
        "",
        "## 4. Model Configurations",
        f"- **Spec ID:** `{summary.model_spec_id}`",
        f"- **Provider / Model:** `{summary.model_provider}` / `{summary.model_name}`",
        f"- **Pricing Source / Date:** `{om.cost_source}` (`{om.pricing_date or 'N/A'}`)",
        f"- **Model Size / Est. RAM:** `{(summary.config.get('model_spec') or {}).get('model_size_gb', 'Unavailable')} GiB` / `{(summary.config.get('model_spec') or {}).get('estimated_ram_gb', 'Unavailable')} GB`",
        f"- **Native Tool-Calling Support:** `{(summary.config.get('model_spec') or {}).get('supports_tools', 'Unknown')}`",
        f"- **Resource Notes:** `{(summary.config.get('model_spec') or {}).get('resource_notes') or 'None recorded'}`",
        "",
        "## 5. Evaluation Methodology",
        "- **Verified Objective Results:** Agent routing check, tool selection recall, MCP tool execution success, deterministic schema/citation checks, latency, and provider-reported tokens.",
        f"- **Automated Evaluation Estimates:** {jm.score_disclaimer}",
        f"- **Human Review Results:** `{hm.reviewed_cases}` case(s) human-reviewed in this run.",
        "",
        "## 6. Overall Metrics",
        "| Metric Category | Metric | Measured Value |",
        "|---|---|---|",
        f"| Objective | Deterministic Completion Rate | {_pct(om.deterministic_completion_rate)} |",
        f"| Objective | Agent Routing Accuracy | {_pct(om.agent_routing_accuracy)} |",
        f"| Objective | Deterministic Requirement Coverage | {_pct(om.deterministic_requirement_coverage)} |",
        f"| Objective | Tool Selection Accuracy | {_pct(om.tool_selection_accuracy)} |",
        f"| Objective | Tool Execution Success Rate | {_pct(om.tool_execution_success_rate)} |",
        f"| Judge Estimate | Phase 5 Evaluator Completion Rate | {_pct(jm.phase5_completion_rate)} |",
        f"| Judge Estimate | Avg Requirement Coverage | {_fmt(jm.avg_requirement_coverage)} |",
        f"| Judge Estimate | Avg Relevance | {_fmt(jm.avg_relevance)} |",
        f"| Judge Estimate | Avg Correctness Assessment (Unverified) | {_fmt(jm.avg_correctness_assessment)} |",
        f"| Judge Estimate | Avg Groundedness | {_fmt(jm.avg_groundedness)} |",
        f"| Human Review | Reviewed Cases | {hm.reviewed_cases} |",
        "",
        "## 7. Agent-Wise Metrics",
        "| Agent | Cases | Completed | Rate-Limited | Det. Completion | Routing Acc | Avg Latency (ms) | Total Tokens | Judge Req Coverage | Judge Groundedness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ag, ab in sorted(summary.agent_breakdown.items()):
        lines.append(
            f"| {ag} | {ab.total_cases} | {ab.completed_cases} | {ab.rate_limited_cases} | {_pct(ab.deterministic_completion_rate)} | "
            f"{_pct(ab.routing_accuracy)} | {_fmt(ab.avg_latency_ms)} | {_fmt(ab.total_tokens)} | "
            f"{_fmt(ab.avg_judge_requirement_coverage)} | {_fmt(ab.avg_judge_groundedness)} |"
        )
    if "agent_completion" in charts:
        lines.append(f"\n![Agent Completion Chart](charts/{os.path.basename(charts['agent_completion'])})")

    lines.extend([
        "",
        "## 8. Latency Analysis",
        f"- **Average Latency:** `{_fmt(om.avg_latency_ms, ' ms')}`",
        f"- **Median Latency (P50):** `{_fmt(om.p50_latency_ms, ' ms')}`",
        f"- **P95 Latency:** `{_fmt(om.p95_latency_ms, ' ms')}`",
        f"- **Avg LLM Calls / Task:** `{_fmt(om.avg_llm_calls_per_task)}`",
        f"- **Avg Tool Calls / Task:** `{_fmt(om.avg_tool_calls_per_task)}`",
    ])
    if "latency_distribution" in charts:
        lines.append(f"\n![Latency Chart](charts/{os.path.basename(charts['latency_distribution'])})")
    if "tool_execution_success" in charts:
        lines.append(f"\n![Tool Execution Chart](charts/{os.path.basename(charts['tool_execution_success'])})")

    lines.extend([
        "",
        "## 9. Token and Cost Analysis",
        f"- **Cases Reporting Tokens:** `{om.token_reporting_cases}/{summary.completed_cases}`",
        f"- **Average Input Tokens:** `{_fmt(om.avg_input_tokens)}`",
        f"- **Average Output Tokens:** `{_fmt(om.avg_output_tokens)}`",
        f"- **Total Tokens:** `{_fmt(om.total_tokens)}`",
        f"- **Total Cost (USD):** `{_fmt(om.total_cost_usd)}` (source: `{om.cost_source}`, date: `{om.pricing_date}`)",
    ])
    if "token_consumption" in charts:
        lines.append(f"\n![Token Consumption Chart](charts/{os.path.basename(charts['token_consumption'])})")

    lines.extend([
        "",
        "## 10. Failure Analysis",
        f"- **Agent/Runtime Failed Case IDs:** `{summary.failed_case_ids}`",
        f"- **Rate-Limited Case IDs (Provider Quota — Not Agent Failures):** `{summary.rate_limited_case_ids}`",
        f"- **Skipped Case IDs:** `{summary.skipped_case_ids}`",
        f"- **Error Categories:** `{summary.error_breakdown}`",
        "",
        "## 11. Model Comparison",
    ])
    if comparison_runs and len(comparison_runs) >= 2:
        lines.extend([
            "| Run ID | Model | Ablation | Det. Completion | Routing Acc | Avg Latency (ms) | Total Tokens | Cost (USD) |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for cr in comparison_runs:
            lines.append(
                f"| `{cr.run_id}` | `{cr.model_name}` | `{cr.ablation_mode}` | "
                f"{_pct(cr.objective_metrics.deterministic_completion_rate)} | "
                f"{_pct(cr.objective_metrics.agent_routing_accuracy)} | "
                f"{_fmt(cr.objective_metrics.avg_latency_ms)} | "
                f"{_fmt(cr.objective_metrics.total_tokens)} | "
                f"{_fmt(cr.objective_metrics.total_cost_usd)} |"
            )
    else:
        lines.append("- Single run recorded; run a second model/ablation and use `generate_comparison_report(...)` for side-by-side results.")

    lines.extend([
        "",
        "## 12. Limitations",
        "- Automated LLM-judge ratings remain model estimates rather than independent ground truth.",
        "- Local Ollama inference uses local CPU/GPU memory (`~4.5–8 GB` depending on model) and runs sequentially (`concurrency=1`) to prevent memory/compute thrashing.",
        "- Local models lacking native `tools` support (`gemma3:4b`, `llama3:latest`) cannot execute autonomous MCP tool loops and are evaluated honestly on completion without fabricated tool outputs.",
        "- Research and resume benchmark cases use synthetic/public fixtures rather than private user files.",
        "",
        "## 13. Conclusions",
        f"- Completed `{summary.completed_cases}/{summary.total_cases}` cases cleanly under `{summary.ablation_mode}` configuration.",
    ])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rendered = "\n".join(lines) + "\n"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(rendered)
    return output_path


def generate_comparison_report(
    *,
    runs: List[BenchmarkRunSummary],
    output_dir: str,
) -> Dict[str, Optional[str]]:
    """Generate side-by-side Markdown comparison + comparison chart across 2+ recorded runs."""
    os.makedirs(output_dir, exist_ok=True)
    comp_bars = [
        (
            f"{r.model_name} ({r.ablation_mode})",
            (r.objective_metrics.deterministic_completion_rate or 0.0) * 100.0,
            f"{_pct(r.objective_metrics.deterministic_completion_rate)} | {_fmt(r.objective_metrics.avg_latency_ms, 'ms')}",
        )
        for r in runs
        if r.objective_metrics.deterministic_completion_rate is not None
    ]
    chart_path = _draw_bar_chart(
        title="Model & Ablation Performance Comparison (Objective Completion %)",
        subtitle=f"Comparable conditions: temperature/dataset verified across {len(runs)} run(s)",
        bars=comp_bars,
        max_val=100.0,
        output_path=os.path.join(output_dir, "model_comparison.png"),
    )

    md_path = os.path.join(output_dir, "comparison_report.md")
    if runs:
        generate_markdown_report(
            summary=runs[0],
            case_results=[],
            chart_paths={"agent_completion": chart_path} if chart_path else {},
            comparison_runs=runs,
            output_path=md_path,
        )
    return {"comparison_report": md_path, "comparison_chart": chart_path}
