"""
AgentForge AI - Milestone 1: Streamlit Benchmarking & Performance Evaluation UI.

Keeps benchmark datasets, model discovery, safe smoke-test execution,
run summaries, historical comparisons, and Markdown/PNG report viewing in a
dedicated dashboard tab without cluttering the chat flow or exposing secrets.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_SECRET_SUBSTRINGS = ("api_key", "secret", "password", "token_value", "credential")
_ALLOWED_TOKEN_KEYS = {
    "total_tokens",
    "avg_input_tokens",
    "avg_output_tokens",
    "token_reporting_cases",
    "tokens_available",
    "input_tokens",
    "output_tokens",
}


def sanitize_benchmark_display(obj: Any) -> Any:
    """Recursively strip any accidental secret-like keys before rendering."""
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            key_lower = str(k).lower()
            if any(sub in key_lower for sub in _SECRET_SUBSTRINGS) and key_lower not in _ALLOWED_TOKEN_KEYS:
                cleaned[str(k)] = "[REDACTED]"
            else:
                cleaned[str(k)] = sanitize_benchmark_display(v)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_benchmark_display(item) for item in obj]
    return obj


def _format_optional_metric(value: Optional[float], *, fmt: str = "{:.2f}", suffix: str = "") -> str:
    if value is None:
        return "Unavailable"
    return f"{fmt.format(value)}{suffix}"


def _format_optional_int(value: Optional[int]) -> str:
    if value is None:
        return "Unavailable"
    return f"{int(value):,}"


def _format_latency_s(latency_ms: Optional[float]) -> str:
    if latency_ms is None:
        return "Unavailable"
    return f"{latency_ms / 1000.0:.2f}"


def _load_summary_json(run_dir: Path) -> Optional[Dict[str, Any]]:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return None
    try:
        with open(summary_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return sanitize_benchmark_display(data)
    except Exception:
        return None


def _list_run_directories(results_path: Path) -> List[Path]:
    if not results_path.is_dir():
        return []
    dirs = [
        p
        for p in results_path.iterdir()
        if p.is_dir() and (p / "summary.json").is_file()
    ]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs


def render_benchmark_dashboard(
    st_module: Any,
    *,
    datasets_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    runner_fn: Optional[Callable[..., Any]] = None,
) -> None:
    """Render the dedicated Milestone 1 Benchmarking dashboard."""
    from benchmarks.metrics import (
        DEFAULT_DATASETS_DIR,
        DEFAULT_RESULTS_DIR,
        load_benchmark_dataset,
        load_run_history,
    )
    from benchmarks.model_config import discover_available_models
    from benchmarks.runner import ABLATION_MODES, BenchmarkRunner

    ds_dir = str(datasets_dir or DEFAULT_DATASETS_DIR)
    res_dir = str(results_dir or DEFAULT_RESULTS_DIR)
    res_path = Path(res_dir)

    st_module.header("📈 AgentForge AI — Benchmarking & Performance Evaluation")
    st_module.caption(
        "Reproducible benchmark suite measuring objective execution, latency, token usage, "
        "cost availability, ablation impact, and automated judge scoring separately from production chat."
    )

    # 1. Dataset & Model Discovery Overview
    dataset_col, models_col = st_module.columns(2)

    with dataset_col:
        st_module.subheader("📚 Benchmark Dataset")
        try:
            cases, checksum = load_benchmark_dataset(ds_dir)
            cat_counts: Dict[str, int] = {}
            for case in cases:
                cat_counts[case.category] = cat_counts.get(case.category, 0) + 1
            st_module.metric("Total Public Cases", len(cases))
            st_module.caption(f"Checksum: `{checksum[:16]}...` | Path: `benchmarks/datasets/`")
            if cat_counts:
                cat_rows = [
                    {"Category": cat.title(), "Cases": count}
                    for cat, count in sorted(cat_counts.items())
                ]
                st_module.dataframe(cat_rows, use_container_width=True, hide_index=True)
        except Exception as exc:
            st_module.warning(f"Could not load benchmark dataset: {exc}")

    available_models = []
    with models_col:
        st_module.subheader("🤖 Local Ollama Models (Zero-Cost Policy)")
        try:
            available_models = discover_available_models(local_only=True)
            model_rows = []
            for spec in available_models:
                model_rows.append(
                    {
                        "Spec ID": spec.spec_id,
                        "Provider": spec.provider,
                        "Model": spec.model_name,
                        "Ready": "Yes" if spec.available else "No",
                        "Size (GiB)": spec.model_size_gb if spec.model_size_gb is not None else "N/A",
                        "Est. RAM (GB)": spec.estimated_ram_gb if spec.estimated_ram_gb is not None else "N/A",
                        "Tools": "Yes" if spec.supports_tools else ("No" if spec.supports_tools is False else "Unknown"),
                        "Cost Policy": "$0.00 Local" if spec.pricing_source == "local_ollama_zero_api_cost" else "Unavailable",
                    }
                )
            st_module.dataframe(model_rows, use_container_width=True, hide_index=True)
        except Exception as exc:
            st_module.warning(f"Could not inspect model configurations: {exc}")

    st_module.divider()

    # 2. Trigger Safe Smoke / Benchmark Execution
    with st_module.expander("▶️ Run Local Ollama Benchmark", expanded=False):
        st_module.info(
            "Zero-cost local Ollama policy active (`concurrency=1`, no paid API calls). Start with a 3-case smoke test (`--smoke`) or 10-case pilot (`--pilot`)."
        )
        configured_specs = [m.spec_id for m in available_models if m.available]
        all_spec_ids = [m.spec_id for m in available_models] or ["ollama_mistral", "ollama_gemma3_4b", "ollama_llama3"]
        default_specs = configured_specs or all_spec_ids

        run_col1, run_col2, run_col3 = st_module.columns(3)
        with run_col1:
            selected_spec = st_module.selectbox(
                "Local Ollama Model",
                options=default_specs,
                key="benchmark_selected_model_spec",
            )
        with run_col2:
            selected_ablation = st_module.selectbox(
                "Ablation Mode",
                options=list(ABLATION_MODES),
                key="benchmark_selected_ablation",
            )
        with run_col3:
            run_scope = st_module.selectbox(
                "Execution Scope",
                options=["Smoke Test (3 cases)", "Controlled Pilot (10 cases)", "Full Dataset (50 cases)"],
                index=0,
                key="benchmark_run_scope",
            )

        run_judge = st_module.checkbox(
            "Run independent local Ollama LLM-as-a-judge evaluation",
            value=True,
            key="benchmark_run_judge",
        )

        if st_module.button("Run Benchmark", type="primary", key="benchmark_trigger_btn"):
            is_smoke = run_scope.startswith("Smoke")
            is_pilot = run_scope.startswith("Controlled Pilot")
            limit_val = 10 if is_pilot else None
            with st_module.spinner("Executing local Ollama benchmark run..."):
                try:
                    if runner_fn is not None:
                        summary_obj = runner_fn(
                            model_spec_id=selected_spec,
                            ablation_mode=selected_ablation,
                            smoke=is_smoke,
                            pilot=is_pilot,
                            limit=limit_val,
                            local_only=True,
                            run_llm_judge=run_judge,
                        )
                    else:
                        runner = BenchmarkRunner(datasets_dir=ds_dir, results_dir=res_dir)
                        summary_obj = runner.run(
                            model_spec_id=selected_spec,
                            ablation_mode=selected_ablation,
                            concurrency=1,
                            smoke=is_smoke,
                            pilot=is_pilot,
                            limit=limit_val,
                            local_only=True,
                            run_llm_judge=run_judge,
                            generate_report=True,
                        )
                    run_id_str = (
                        summary_obj.get("run_id")
                        if isinstance(summary_obj, dict)
                        else getattr(summary_obj, "run_id", "completed")
                    )
                    st_module.success(f"Benchmark run completed: `{run_id_str}`")
                except Exception as exc:
                    st_module.error(f"Benchmark execution failed: {exc}")

    # 3. Recorded Runs Inspection
    run_dirs = _list_run_directories(res_path)
    history_records = load_run_history(res_dir)

    if not run_dirs:
        st_module.info(
            "No recorded benchmark runs found yet in `benchmarks/results/`. "
            "Run a 3-case smoke test (`python -m benchmarks.runner --smoke`) or click **Run Benchmark** above."
        )
        return

    run_labels = [d.name for d in run_dirs]
    selected_run_name = st_module.selectbox(
        "Select Recorded Benchmark Run",
        options=run_labels,
        index=0,
        key="benchmark_selected_run_dir",
    )
    selected_dir = res_path / selected_run_name
    summary = _load_summary_json(selected_dir)
    if not summary:
        st_module.warning(f"Could not read summary.json for `{selected_run_name}`.")
        return

    obj = summary.get("objective_metrics") or {}
    judge = summary.get("automated_judge_metrics") or {}
    human = summary.get("human_review_metrics") or {}

    st_module.subheader(f"📊 Run Overview: `{summary.get('run_id', selected_run_name)}`")
    meta_parts = [
        f"Model: `{summary.get('model_spec_id', 'unknown')}`",
        f"Ablation: `{summary.get('ablation_mode', 'full')}`",
        f"Smoke: `{summary.get('smoke_mode', False)}`",
        f"Mocked: `{summary.get('is_mocked', False)}`",
        f"Timestamp: `{summary.get('start_timestamp', 'N/A')}`",
    ]
    st_module.caption(" | ".join(meta_parts))

    total_cases = summary.get("total_cases", 0)
    completed_cases = summary.get("completed_cases", 0)
    failed_cases = summary.get("failed_cases", 0)
    rate_limited_cases = summary.get("rate_limited_cases", 0)
    skipped_cases = summary.get("skipped_cases", 0)

    # Row 1: Counts & Latency (Verified Objective Metrics)
    c1, c2, c3, c4 = st_module.columns(4)
    c1.metric(
        "Total / Completed",
        f"{completed_cases} / {total_cases}",
        delta=f"{failed_cases} failed, {rate_limited_cases} rate-limited, {skipped_cases} skipped",
    )
    c2.metric(
        "Objective Completion Rate",
        _format_optional_metric(obj.get("deterministic_completion_rate"), fmt="{:.1%}"),
    )
    c3.metric(
        "P50 / P95 Latency (s)",
        f"{_format_latency_s(obj.get('p50_latency_ms'))} / {_format_latency_s(obj.get('p95_latency_ms'))}",
    )
    c4.metric(
        "Routing / Tool Accuracy",
        f"{_format_optional_metric(obj.get('agent_routing_accuracy'), fmt='{:.1%}')} / "
        f"{_format_optional_metric(obj.get('tool_selection_accuracy'), fmt='{:.1%}')}",
    )

    # Row 2: Tokens, Cost & Independent Judge (Clearly Separated)
    c5, c6, c7, c8 = st_module.columns(4)
    c5.metric(
        "Total Tokens Recorded",
        _format_optional_int(obj.get("total_tokens")),
        delta=f"{obj.get('token_reporting_cases', 0)}/{total_cases} cases",
    )
    c6.metric(
        "Estimated Cost (USD)",
        _format_optional_metric(obj.get("total_cost_usd"), fmt="${:.6f}"),
        delta=f"{obj.get('cost_reporting_cases', 0)}/{total_cases} priced ({obj.get('cost_source', 'unavailable')})",
    )
    c7.metric(
        "Automated Judge Avg Quality",
        _format_optional_metric(judge.get("avg_overall_quality"), fmt="{:.1%}"),
        delta="Automated estimate (non-ground-truth)",
    )
    human_count = human.get("reviewed_cases", 0)
    c8.metric(
        "Human Review Coverage",
        f"{human_count} reviewed",
        delta=_format_optional_metric(human.get("human_completion_rate"), fmt="{:.1%}")
        if human_count
        else "No human reviews",
    )

    # 4. Agent-wise Breakdown & Chart
    by_agent = summary.get("agent_breakdown") or {}
    if by_agent:
        st_module.subheader("🧭 Agent-Wise Breakdown")
        agent_rows: List[Dict[str, Any]] = []
        for agent_name, stats in sorted(by_agent.items()):
            agent_rows.append(
                {
                    "Agent": agent_name,
                    "Total": stats.get("total_cases", 0),
                    "Completed": stats.get("completed_cases", 0),
                    "Failed": stats.get("failed_cases", 0),
                    "Rate-Limited": stats.get("rate_limited_cases", 0),
                    "Obj Completion Rate": _format_optional_metric(
                        stats.get("deterministic_completion_rate"), fmt="{:.1%}"
                    ),
                    "Routing Accuracy": _format_optional_metric(
                        stats.get("routing_accuracy"), fmt="{:.1%}"
                    ),
                    "Avg Latency (s)": _format_latency_s(stats.get("avg_latency_ms")),
                    "Judge Coverage": _format_optional_metric(
                        stats.get("avg_judge_requirement_coverage"), fmt="{:.1%}"
                    ),
                }
            )
        st_module.dataframe(agent_rows, use_container_width=True, hide_index=True)

        # Render Altair chart only if numeric data rows exist
        try:
            import altair as alt
            import pandas as pd

            chart_rows = [
                {
                    "Agent": agent_name,
                    "Objective Completion (%)": round(
                        (stats.get("deterministic_completion_rate") or 0.0) * 100.0, 2
                    ),
                    "Avg Latency (s)": round((stats.get("avg_latency_ms") or 0.0) / 1000.0, 3),
                }
                for agent_name, stats in sorted(by_agent.items())
                if stats.get("completed_cases", 0) > 0
            ]
            if chart_rows:
                df = pd.DataFrame(chart_rows)
                chart = (
                    alt.Chart(df)
                    .mark_bar()
                    .encode(
                        x=alt.X("Agent:N", title="Specialist Agent"),
                        y=alt.Y("Objective Completion (%):Q", scale=alt.Scale(domain=[0, 100])),
                        tooltip=["Agent", "Objective Completion (%)", "Avg Latency (s)"],
                    )
                    .properties(height=240, title="Objective Completion Rate by Agent")
                )
                st_module.altair_chart(chart, use_container_width=True)
        except Exception:
            pass

    # 5. Historical Comparison Table
    if history_records:
        st_module.subheader("🕒 Benchmark Run History")
        hist_rows = []
        for rec in reversed(history_records[-20:]):
            hist_rows.append(
                {
                    "Run ID": rec.get("run_id"),
                    "Timestamp (UTC)": rec.get("timestamp"),
                    "Model": rec.get("model_spec_id"),
                    "Ablation": rec.get("ablation_mode"),
                    "Smoke": rec.get("smoke_mode"),
                    "Completed": f"{rec.get('completed_cases', 0)}/{rec.get('total_cases', 0)}",
                    "Obj Rate": _format_optional_metric(
                        rec.get("deterministic_completion_rate"), fmt="{:.1%}"
                    ),
                    "Avg Latency (s)": _format_latency_s(rec.get("avg_latency_ms")),
                    "Tokens": _format_optional_int(rec.get("total_tokens")),
                    "Cost (USD)": _format_optional_metric(rec.get("total_cost_usd"), fmt="${:.6f}"),
                }
            )
        st_module.dataframe(hist_rows, use_container_width=True, hide_index=True)

    # 6. Generated Report & Charts Preview
    report_path = selected_dir / "report.md"
    charts_dir = selected_dir / "charts"
    with st_module.expander("📄 Markdown Report & Generated Charts", expanded=False):
        if charts_dir.is_dir():
            pngs = sorted(charts_dir.glob("*.png"))
            if pngs:
                chart_cols = st_module.columns(min(2, len(pngs)))
                for idx, png_file in enumerate(pngs):
                    with chart_cols[idx % len(chart_cols)]:
                        st_module.image(str(png_file), caption=png_file.name, use_container_width=True)
        if report_path.is_file():
            st_module.markdown(report_path.read_text(encoding="utf-8"))
        else:
            st_module.info("No `report.md` was generated for this run.")
