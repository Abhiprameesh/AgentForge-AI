"""
Milestone 1 Verification Tests: Real-World Benchmarking & Performance Evaluation.

Covers:
1. Benchmark dataset loading and Pydantic schema validation (50 cases: 15+15+10+10, unique IDs).
2. Dataset checksum & version determinism, plus zero leaked secrets/PII.
3. BenchmarkRunner end-to-end execution with mocked LLMs across all 4 ablation modes
   (`full`, `no_rag`, `no_eval_refinement`, `no_memory`).
4. Objective metric calculations (avg/P50/P95 latency, routing accuracy, tool accuracy, agent breakdown).
5. Failed API call handling (`run_status="failed"`, recorded in `error_breakdown`).
6. Token usage extraction when reported vs missing usage metadata (`None`, never `0`).
7. Pricing calculations when configured vs unavailable (`None` / `"unavailable"`, never `$0.00`).
8. BenchmarkJudgeOutput strict Pydantic validation & malformed judge JSON fallback.
9. Artifacts generation (`results.jsonl`, `summary.json`, `summary.csv`, `cases.csv`, 13-section
   `report.md`, Pillow PNG charts, and multi-run `comparison_report.md`).
10. Reproducibility metadata & non-overwriting run directories.
11. Append-only `history.jsonl` updates across sequential runs.
12. `frontend/benchmark_ui.py` rendering (empty state, populated dashboard, smoke trigger, secret redaction).
"""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock
import uuid
import uuid

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
import pytest

# Prevent network HuggingFace checks during tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "backend")
_FRONTEND_DIR = os.path.join(_REPO_ROOT, "frontend")
for p in (_REPO_ROOT, _BACKEND_DIR, _FRONTEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.evaluators import (
    BenchmarkJudgeOutput,
    IndependentBenchmarkEvaluator,
    compute_task_cost,
    evaluate_objective_case,
    _benchmark_task_analysis,
    validate_judge_evidence,
)
from benchmarks.metrics import (
    BENCHMARK_DATASET_VERSION,
    DEFAULT_DATASETS_DIR,
    BenchmarkCase,
    BenchmarkCaseResult,
    CaseJudgeMetrics,
    CaseObjectiveMetrics,
    HumanReviewRecord,
    aggregate_run_summary,
    compute_dataset_checksum,
    load_benchmark_dataset,
    load_run_history,
)
from benchmarks.model_config import discover_available_models, get_model_spec
from benchmarks.report_generator import (
    generate_comparison_report,
    generate_markdown_report,
    generate_run_charts,
)
from benchmarks.runner import ABLATION_MODES, BenchmarkRunner
from frontend.benchmark_ui import render_benchmark_dashboard, sanitize_benchmark_display


# ---------------------------------------------------------------------------
# Helpers / Mocks
# ---------------------------------------------------------------------------


def _prompt_to_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        parts = []
        for item in prompt:
            parts.append(str(getattr(item, "content", item)))
        return "\n".join(parts)
    return str(prompt)


class SmartFakeAgentLLM:
    """
    Deterministic fake LLM supporting LangGraph workflow execution, Phase 5 eval,
    tool-free final synthesis, and optional token usage callbacks.
    """

    def __init__(
        self,
        *,
        with_usage: bool = True,
        fail_on_substring: Optional[str] = None,
        model_name: str = "fake-benchmark-model",
    ):
        self.with_usage = with_usage
        self.fail_on_substring = fail_on_substring
        self.model_name = model_name
        self.calls: List[str] = []
        self.saw_no_rag_context = False

    def invoke(self, prompt: Any, config: Optional[Dict[str, Any]] = None, **kwargs: Any) -> AIMessage:
        text = _prompt_to_text(prompt)
        self.calls.append(text[:200])
        lower = text.lower()

        if self.fail_on_substring and self.fail_on_substring.lower() in lower:
            raise RuntimeError("Simulated upstream LLM outage (503)")

        # Track whether research RAG passages were withheld (no_rag ablation check)
        if "no local research passages" in lower or "research context: none" in lower:
            self.saw_no_rag_context = True

        # Route decision prompt (match only against User Request section, not agent list)
        if "classify the user's request" in lower or "return only one word" in lower:
            user_section = lower.split("user request:")[-1] if "user request:" in lower else lower
            if any(w in user_section for w in ("resume", "cv", "ats", "bullet")):
                content = "resume"
            elif any(w in user_section for w in ("paper", "rag", "transformer", "methodology", "benchmark", "research", "hallucination")):
                content = "research"
            elif any(w in user_section for w in ("interview", "mock", "system design", "star")):
                content = "interview"
            else:
                content = "career"
        # Phase 5 evaluation prompt
        elif "completion_assessment" in lower and "task_completeness" in lower:
            content = json.dumps(
                {
                    "task_completeness": 0.9,
                    "relevance": 0.9,
                    "factual_consistency": 0.85,
                    "evidence_grounding": 0.85,
                    "instruction_adherence": 0.9,
                    "overall_quality": 0.88,
                    "completion_assessment": "COMPLETED",
                    "addressed_requirements": ["All mandatory requirements addressed"],
                    "missing_requirements": [],
                    "verified_claims": ["Grounded response"],
                    "unsupported_claims": [],
                    "identified_issues": [],
                    "concise_feedback": "All mandatory items addressed.",
                }
            )
        # Normal specialist answer
        else:
            content = (
                "### Structured Analysis\n"
                "- Addressed all core requirements step-by-step.\n"
                "- Grounded recommendations based on provided context without inventing tools.\n"
                "- Provided concrete next steps, trade-offs, and actionable metrics."
            )

        usage = {"input_tokens": 120, "output_tokens": 60, "total_tokens": 180} if self.with_usage else None
        msg = AIMessage(content=content, usage_metadata=usage) if usage else AIMessage(content=content)

        # Fire telemetry callbacks cleanly via LangGraph config OR active RequestTraceContext
        cbs = []
        if isinstance(config, dict) and config.get("callbacks"):
            raw_cbs = config["callbacks"]
            cbs = raw_cbs if isinstance(raw_cbs, list) else (getattr(raw_cbs, "handlers", []) or [])
        else:
            try:
                from observability.tracing import get_current_trace_context
                ctx = get_current_trace_context()
                if ctx is not None:
                    cbs = ctx.get_langchain_callbacks() or []
            except Exception:
                cbs = []

        for cb in cbs:
            try:
                uid = uuid.uuid4()
                cb.on_llm_start(
                    {"name": self.model_name},
                    [text],
                    run_id=uid,
                    invocation_params={"model_name": self.model_name},
                )
                res = LLMResult(
                    generations=[[ChatGeneration(message=msg)]],
                    llm_output={"model_name": self.model_name},
                )
                cb.on_llm_end(res, run_id=uid)
            except Exception:
                pass
        return msg

    def bind_tools(self, tools: Any, **kwargs: Any) -> "SmartFakeAgentLLM":
        return self


class FakeJudgeLLM:
    """Fake independent judge returning either valid BenchmarkJudgeOutput JSON or garbage."""

    def __init__(self, *, malformed: bool = False):
        self.malformed = malformed
        self.model_name = "fake-judge-llm"

    def invoke(self, prompt: Any, **kwargs: Any) -> AIMessage:
        if self.malformed:
            return AIMessage(content="not valid json {{{ !!!")
        import re
        prompt_text = _prompt_to_text(prompt)
        match = re.search(r"Mandatory Requirements:\s*(\[[^\n]*\])", prompt_text)
        requirements = json.loads(match.group(1)) if match else []
        payload = {
            "requirement_coverage": 0.0,
            "relevance": 0.95,
            "correctness_assessment": 0.85,
            "groundedness": 0.9,
            "overall_quality": 0.0,
            "missing_requirements": requirements,
            "unsupported_claims": [],
            "explanation": "Comprehensive answer satisfying mandatory benchmark requirements.",
            "requirement_assessments": [
                {"requirement": req, "status": "unverifiable", "evidence": ""}
                for req in requirements
            ],
        }
        return AIMessage(content=json.dumps(payload))


class _DummyCtx:
    def __init__(self, parent: "DummyStreamlit"):
        self.parent = parent

    def __enter__(self) -> "DummyStreamlit":
        return self.parent

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.parent, name)


class DummyStreamlit:
    """Minimal Streamlit stub recording rendered headings, metrics, dataframes, and controls."""

    def __init__(self, *, trigger_button: bool = False):
        self.trigger_button = trigger_button
        self.headers: List[str] = []
        self.subheaders: List[str] = []
        self.metrics: List[Dict[str, Any]] = []
        self.dataframes: List[Any] = []
        self.infos: List[str] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.successes: List[str] = []
        self.markdowns: List[str] = []
        self.images: List[str] = []
        self.charts: List[Any] = []

    def header(self, text: str) -> None:
        self.headers.append(text)

    def subheader(self, text: str) -> None:
        self.subheaders.append(text)

    def caption(self, text: str) -> None:
        pass

    def divider(self) -> None:
        pass

    def metric(self, label: str, value: Any, delta: Any = None) -> None:
        self.metrics.append({"label": label, "value": value, "delta": delta})

    def dataframe(self, data: Any, **kwargs: Any) -> None:
        self.dataframes.append(data)

    def info(self, text: str) -> None:
        self.infos.append(text)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def success(self, text: str) -> None:
        self.successes.append(text)

    def markdown(self, text: str) -> None:
        self.markdowns.append(text)

    def image(self, src: str, **kwargs: Any) -> None:
        self.images.append(src)

    def altair_chart(self, chart: Any, **kwargs: Any) -> None:
        self.charts.append(chart)

    def columns(self, n: int) -> List[_DummyCtx]:
        return [_DummyCtx(self) for _ in range(n)]

    def expander(self, label: str, expanded: bool = False) -> _DummyCtx:
        return _DummyCtx(self)

    def spinner(self, label: str) -> _DummyCtx:
        return _DummyCtx(self)

    def selectbox(self, label: str, options: List[Any], index: int = 0, **kwargs: Any) -> Any:
        return options[index] if options else None

    def checkbox(self, label: str, value: bool = False, **kwargs: Any) -> bool:
        return value

    def button(self, label: str, **kwargs: Any) -> bool:
        return self.trigger_button


# ---------------------------------------------------------------------------
# 1 & 2. Dataset Loading, Schema Validation, Checksums & Privacy
# ---------------------------------------------------------------------------


def test_dataset_schema_counts_and_determinism():
    cases, checksum1 = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    cases2, checksum2 = load_benchmark_dataset(DEFAULT_DATASETS_DIR)

    assert len(cases) == 50
    assert checksum1 == checksum2
    assert len(checksum1) == 64
    assert checksum1 == compute_dataset_checksum(DEFAULT_DATASETS_DIR)
    assert BENCHMARK_DATASET_VERSION == "1.0.0"

    counts = {"career": 0, "research": 0, "resume": 0, "interview": 0}
    difficulties = set()
    ids = set()
    for c in cases:
        counts[c.category] += 1
        difficulties.add(c.difficulty)
        ids.add(c.case_id)
        assert c.expected_agent == c.category
        assert len(c.mandatory_requirements) >= 1
        assert len(c.evaluation_criteria) >= 1

    assert len(ids) == 50
    assert counts == {"career": 15, "research": 15, "resume": 10, "interview": 10}
    assert difficulties == {"easy", "medium", "hard"}


def test_dataset_contains_no_real_secrets_or_private_tokens():
    for fname in sorted(os.listdir(DEFAULT_DATASETS_DIR)):
        if not fname.endswith(".json"):
            continue
        raw = Path(DEFAULT_DATASETS_DIR, fname).read_text(encoding="utf-8")
        assert "gsk_" not in raw
        assert "AIza" not in raw
        assert "sk-lf-" not in raw
        assert "tvly-" not in raw


# ---------------------------------------------------------------------------
# 3, 4, 5, 6, 7. Runner Execution, Ablations, Failure Handling, Tokens & Cost
# ---------------------------------------------------------------------------


def test_runner_full_and_ablation_modes_and_immutable_artifacts(tmp_path):
    results_dir = str(tmp_path / "results")
    fake_llm = SmartFakeAgentLLM(with_usage=True)
    fake_judge = FakeJudgeLLM()

    runner = BenchmarkRunner(
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=results_dir,
        override_llm=fake_llm,
        override_judge_llm=fake_judge,
        is_mocked=True,
    )

    summaries = []
    for mode in ABLATION_MODES:
        summary = runner.run(
            model_spec_id="groq_llama33_70b",
            temperature=0.0,
            concurrency=1,
            ablation_mode=mode,
            categories=["research"],
            limit=2,
            run_llm_judge=True,
            generate_report=True,
        )
        summaries.append(summary)

        run_dir = Path(results_dir) / summary.run_id
        assert (run_dir / "results.jsonl").is_file()
        assert (run_dir / "summary.json").is_file()
        assert (run_dir / "summary.csv").is_file()
        assert (run_dir / "cases.csv").is_file()
        assert (run_dir / "report.md").is_file()
        charts_dir = run_dir / "charts"
        assert charts_dir.is_dir()
        assert any(charts_dir.glob("*.png"))

        # Check 13 sections exist in report.md
        report_text = (run_dir / "report.md").read_text(encoding="utf-8")
        assert "## 1. Executive Summary" in report_text
        assert "## 13. Conclusions" in report_text

        # Confirm distinct run directories (immutable history)
        assert summary.ablation_mode == mode
        assert summary.is_mocked is True
        assert summary.total_cases == 2
        assert summary.completed_cases == 2
        assert summary.failed_cases == 0
        assert summary.objective_metrics.p50_latency_ms is not None
        assert summary.objective_metrics.p95_latency_ms is not None
        assert summary.objective_metrics.agent_routing_accuracy == 1.0
        assert summary.objective_metrics.total_tokens is not None and summary.objective_metrics.total_tokens > 0
        assert summary.objective_metrics.total_cost_usd is not None and summary.objective_metrics.total_cost_usd > 0

    # Ensure 4 separate run directories + 4 lines appended in history.jsonl
    assert len({s.run_id for s in summaries}) == 4
    history = load_run_history(results_dir)
    assert len(history) == 4
    assert [h["ablation_mode"] for h in history] == list(ABLATION_MODES)

    # Check comparison report generator works across the saved runs
    comp_out = tmp_path / "comparison"
    comp_paths = generate_comparison_report(runs=summaries, output_dir=str(comp_out))
    assert comp_paths["comparison_report"] and Path(comp_paths["comparison_report"]).is_file()
    assert comp_paths["comparison_chart"] and Path(comp_paths["comparison_chart"]).is_file()


def test_runner_records_failed_api_calls_without_faking_completion(tmp_path):
    results_dir = str(tmp_path / "results_fail")
    failing_llm = SmartFakeAgentLLM(with_usage=False, fail_on_substring="bench_research_02" if False else "methodolog")
    # Note: bench_career_01 or research query triggers failure on keyword; match guaranteed substring:
    failing_llm = SmartFakeAgentLLM(with_usage=False, fail_on_substring="structured analysis")
    # Fail cleanly during specialist generation while still passing or failing router:
    failing_llm = SmartFakeAgentLLM(with_usage=False, fail_on_substring="rag")

    runner = BenchmarkRunner(
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=results_dir,
        override_llm=failing_llm,
        override_judge_llm=FakeJudgeLLM(),
        is_mocked=True,
    )
    summary = runner.run(
        model_spec_id="groq_default",
        ablation_mode="full",
        categories=["research"],
        limit=2,
        run_llm_judge=True,
        generate_report=True,
    )
    assert summary.total_cases == 2
    assert summary.failed_cases >= 1
    assert len(summary.error_breakdown) >= 1
    assert len(summary.failed_case_ids) == summary.failed_cases

    # Failed case must be persisted cleanly in results.jsonl
    rows = [
        json.loads(line)
        for line in (Path(results_dir) / summary.run_id / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r["run_status"] == "failed" for r in rows)


def test_missing_token_metadata_and_unpriced_model_never_fabricate_zeros():
    unpriced_spec = get_model_spec("openai/gpt-oss-120b")
    assert unpriced_spec.input_cost_per_1m is None
    assert unpriced_spec.output_cost_per_1m is None
    assert unpriced_spec.pricing_source == "unavailable"

    cost_when_missing_tokens, src1 = compute_task_cost(
        input_tokens=None, output_tokens=None, spec=get_model_spec("groq_llama33_70b")
    )
    assert cost_when_missing_tokens is None
    assert src1 == "unavailable"

    cost_when_unpriced, src2 = compute_task_cost(
        input_tokens=1000, output_tokens=500, spec=unpriced_spec
    )
    assert cost_when_unpriced is None
    assert src2 == "unavailable"

    cases, checksum = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    sample_case = cases[0]
    obj = evaluate_objective_case(
        case=sample_case,
        actual_agent=sample_case.expected_agent,
        response_text="Structured career roadmap with skills gap and timeline.",
        tool_history=[],
        retrieved_chunks=[],
        rag_status=None,
        resume_text="",
        latency_ms=250.0,
        llm_call_count=2,
        tokens_available=False,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        model_spec=unpriced_spec,
    )
    assert obj.tokens_available is False
    assert obj.total_tokens is None
    assert obj.cost_usd is None
    assert obj.cost_source == "unavailable"

    # Aggregation across unpriced / missing-token cases preserves None (never reports 0)
    res = BenchmarkCaseResult(
        run_id="r1",
        case_id=sample_case.case_id,
        category=sample_case.category,
        difficulty=sample_case.difficulty,
        expected_agent=sample_case.expected_agent,
        actual_agent=sample_case.expected_agent,
        run_status="completed",
        model_provider=unpriced_spec.provider,
        model_name=unpriced_spec.model_name,
        ablation_mode="full",
        objective=obj,
        automated_judge=CaseJudgeMetrics(benchmark_judge_status="not_run"),
    )
    summary = aggregate_run_summary(
        run_id="r1",
        dataset_checksum=checksum,
        git_commit="abc123",
        model_spec_id=unpriced_spec.spec_id,
        model_provider=unpriced_spec.provider,
        model_name=unpriced_spec.model_name,
        prompt_version="deadbeef",
        temperature=0.0,
        concurrency=1,
        ablation_mode="full",
        pricing_source=unpriced_spec.pricing_source,
        pricing_date=unpriced_spec.pricing_date,
        smoke_mode=True,
        is_mocked=True,
        start_timestamp="2026-12-03T00:00:00Z",
        end_timestamp="2026-12-03T00:00:01Z",
        environment={"python_version": "3.11"},
        config={},
        case_results=[res],
    )
    assert summary.objective_metrics.token_reporting_cases == 0
    assert summary.objective_metrics.total_tokens is None
    assert summary.objective_metrics.cost_reporting_cases == 0
    assert summary.objective_metrics.total_cost_usd is None
    assert summary.objective_metrics.cost_source == "unavailable"
    assert summary.human_review_metrics.reviewed_cases == 0
    assert summary.human_review_metrics.human_completion_rate is None


# ---------------------------------------------------------------------------
# 8. Strict BenchmarkJudgeOutput & Fallback Handling
# ---------------------------------------------------------------------------


def test_judge_output_strict_validation_and_malformed_json_fallback():
    valid = BenchmarkJudgeOutput(
        requirement_coverage=0.8,
        relevance=0.9,
        correctness_assessment=None,
        groundedness=1.0,
        overall_quality=0.85,
        missing_requirements=[],
        unsupported_claims=[],
        explanation="Solid answer.",
    )
    assert valid.correctness_assessment is None

    with pytest.raises(Exception):
        BenchmarkJudgeOutput(
            requirement_coverage=1.5,  # invalid > 1.0
            relevance=0.9,
            overall_quality=0.9,
            explanation="Invalid bounds",
        )

    with pytest.raises(Exception):
        BenchmarkJudgeOutput(
            requirement_coverage=0.9,
            relevance=0.9,
            overall_quality=0.9,
            explanation="Extra field forbidden",
            unexpected_extra="bad",
        )

    cases, _ = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    evaluator = IndependentBenchmarkEvaluator(judge_llm=FakeJudgeLLM(malformed=True))
    metrics = evaluator.evaluate(
        case=cases[0],
        response_text="Valid response text.",
        tool_history=[],
        retrieved_chunks=[],
        resume_text="",
        run_judge=True,
    )
    assert metrics.benchmark_judge_status == "unavailable_invalid_output"
    assert metrics.overall_quality is None
    assert metrics.correctness_verified is False


# ---------------------------------------------------------------------------
# 9. Model Discovery Safety (No Secret Exposure) & Human Review Aggregation
# ---------------------------------------------------------------------------


def test_model_discovery_never_exposes_secret_values(monkeypatch):
    # Verify model discovery strictly stays local-only by default and never exposes secret keys
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_test_key_999")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza_super_secret_test_key_999")
    local_specs = discover_available_models(temperature=0.0, local_only=True)
    assert all(s.provider == "ollama" for s in local_specs)
    all_specs = discover_available_models(temperature=0.0, local_only=False)
    serialized = json.dumps([s.to_safe_dict() for s in all_specs])
    assert "gsk_super_secret_test_key_999" not in serialized
    assert "AIza_super_secret_test_key_999" not in serialized


def test_human_review_metrics_kept_separate(tmp_path):
    cases, checksum = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    spec = get_model_spec("groq_llama33_70b")
    c0 = cases[0]
    res = BenchmarkCaseResult(
        run_id="r_human",
        case_id=c0.case_id,
        category=c0.category,
        difficulty=c0.difficulty,
        expected_agent=c0.expected_agent,
        actual_agent=c0.expected_agent,
        run_status="completed",
        model_provider=spec.provider,
        model_name=spec.model_name,
        ablation_mode="full",
        objective=evaluate_objective_case(
            case=c0,
            actual_agent=c0.expected_agent,
            response_text="Detailed career roadmap response.",
            tool_history=[],
            retrieved_chunks=[],
            rag_status=None,
            resume_text="",
            latency_ms=100.0,
            llm_call_count=1,
            tokens_available=True,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            model_spec=spec,
        ),
        automated_judge=CaseJudgeMetrics(benchmark_judge_status="success", overall_quality=0.8),
        human_review=HumanReviewRecord(
            reviewer_id="eng_1",
            reviewed_at=datetime.now(timezone.utc),
            task_completed=True,
            correctness_rating=0.95,
            groundedness_rating=1.0,
            notes="Verified accurate.",
        ),
    )
    summary = aggregate_run_summary(
        run_id="r_human",
        dataset_checksum=checksum,
        git_commit=None,
        model_spec_id=spec.spec_id,
        model_provider=spec.provider,
        model_name=spec.model_name,
        prompt_version="pv1",
        temperature=0.0,
        concurrency=1,
        ablation_mode="full",
        pricing_source=spec.pricing_source,
        pricing_date=spec.pricing_date,
        smoke_mode=True,
        is_mocked=True,
        start_timestamp="2026-12-03T00:00:00Z",
        end_timestamp="2026-12-03T00:00:01Z",
        environment={},
        config={},
        case_results=[res],
    )
    assert summary.human_review_metrics.reviewed_cases == 1
    assert summary.human_review_metrics.human_completion_rate == 1.0
    assert summary.human_review_metrics.avg_correctness_rating == 0.95


# ---------------------------------------------------------------------------
# 12. Streamlit Benchmark UI Rendering & Secret Sanitization
# ---------------------------------------------------------------------------


def test_benchmark_ui_empty_and_populated_and_redaction(tmp_path):
    empty_results = str(tmp_path / "empty_results")
    st_empty = DummyStreamlit(trigger_button=False)
    render_benchmark_dashboard(
        st_empty,
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=empty_results,
    )
    assert any("No recorded benchmark runs found" in msg for msg in st_empty.infos)
    assert len(st_empty.dataframes) >= 2  # dataset + model configs tables

    # Run a fast mocked smoke run and verify UI displays overview, charts, history, and trigger button
    pop_results = str(tmp_path / "pop_results")
    runner = BenchmarkRunner(
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=pop_results,
        override_llm=SmartFakeAgentLLM(with_usage=True),
        override_judge_llm=FakeJudgeLLM(),
        is_mocked=True,
    )
    runner.run(smoke=True, limit=2, run_llm_judge=True, generate_report=True)

    mock_trigger = MagicMock(return_value={"run_id": "ui_smoke_001"})
    st_pop = DummyStreamlit(trigger_button=True)
    render_benchmark_dashboard(
        st_pop,
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=pop_results,
        runner_fn=mock_trigger,
    )
    mock_trigger.assert_called_once()
    assert any("ui_smoke_001" in s for s in st_pop.successes)
    assert any("Agent-Wise Breakdown" in sh for sh in st_pop.subheaders)
    assert any("Benchmark Run History" in sh for sh in st_pop.subheaders)
    assert len(st_pop.images) >= 1
    assert any("Executive Summary" in md for md in st_pop.markdowns)

    # Secret redaction helper must mask keys while preserving token usage counts
    sanitized = sanitize_benchmark_display(
        {
            "groq_api_key": "gsk_secret",
            "total_tokens": 500,
            "nested": {"google_api_key": "AIza_secret"},
        }
    )
    assert sanitized["groq_api_key"] == "[REDACTED]"
    assert sanitized["nested"]["google_api_key"] == "[REDACTED]"
    assert sanitized["total_tokens"] == 500


# ---------------------------------------------------------------------------
# 13. Pilot Selection (10 Cases / 4 Agents) & Rate-Limit Failure Separation
# ---------------------------------------------------------------------------


def test_pilot_selection_rate_limit_separation_and_retry_after(tmp_path):
    from benchmarks.runner import PILOT_CASE_IDS, _select_pilot_cases
    from resilience.exceptions import extract_retry_after_seconds, is_retryable_exception

    cases, checksum = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    pilot_cases = _select_pilot_cases(cases, limit=10)
    assert [c.case_id for c in pilot_cases] == list(PILOT_CASE_IDS)
    assert len(pilot_cases) == 10
    assert {c.expected_agent for c in pilot_cases} == {"career", "research", "resume", "interview"}

    # Verify Retry-After HTTP headers, Groq reset headers, and body message fallback
    class _HdrErr(Exception):
        def __init__(self, msg: str, headers: Dict[str, str], status_code: int):
            super().__init__(msg)
            self.headers = headers
            self.status_code = status_code

    err_hdr = _HdrErr("Error 429", {"Retry-After": "4.5"}, 429)
    assert extract_retry_after_seconds(err_hdr) == 4.5
    assert is_retryable_exception(err_hdr) is True

    err_groq_msg = _HdrErr("Rate limit reached. Please try again in 350ms.", {}, 429)
    assert extract_retry_after_seconds(err_groq_msg) == 0.35

    err_perm = _HdrErr("Error 401: Unauthorized invalid API key", {}, 401)
    assert is_retryable_exception(err_perm) is False

    # Verify rate-limited runs are excluded from agent failure counts and agent quality rates
    spec = get_model_spec("groq_llama33_70b")
    assert spec.model_name == "llama-3.3-70b-versatile"
    assert spec.provider == "groq"

    rate_limited_llm = MagicMock()
    rate_limited_llm.invoke.side_effect = RuntimeError("Error code: 429 - Rate limit reached for model tokens per minute (TPM)")
    rate_limited_llm.bind_tools.return_value = rate_limited_llm

    runner = BenchmarkRunner(
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=str(tmp_path / "rl_results"),
        override_llm=rate_limited_llm,
        override_judge_llm=FakeJudgeLLM(),
        is_mocked=True,
    )
    summary = runner.run(
        model_spec_id="groq_llama33_70b",
        pilot=True,
        limit=2,
        run_llm_judge=True,
        generate_report=True,
    )
    assert summary.total_cases == 2
    assert summary.completed_cases == 0
    assert summary.failed_cases == 0
    assert summary.rate_limited_cases == 2
    assert len(summary.rate_limited_case_ids) == 2
    assert summary.failed_case_ids == []
    assert summary.objective_metrics.deterministic_completion_rate is None
    assert summary.automated_judge_metrics.avg_overall_quality is None
    report_txt = (Path(tmp_path / "rl_results") / summary.run_id / "report.md").read_text(encoding="utf-8")
    assert "Rate-Limited Case IDs" in report_txt


# ---------------------------------------------------------------------------
# 14. Zero-Cost Local Ollama Policy, Adapter Parsing & Unavailable Judge Fallback
# ---------------------------------------------------------------------------


def test_zero_cost_ollama_adapter_and_unavailable_judge_fallback(monkeypatch, tmp_path):
    from unittest.mock import patch
    from agent import LocalOllamaChatModel, create_ollama_chat_model
    from benchmarks.evaluators import IndependentBenchmarkEvaluator
    from benchmarks.model_config import ModelBenchmarkSpec
    from langchain_core.messages import HumanMessage
    from resilience.exceptions import NonRetryableError

    # 1. Local-only policy forbids cloud specs when live execution is requested
    with pytest.raises(ValueError):
        get_model_spec("groq_llama33_70b", local_only=True)

    # 2. Ollama adapter extracts real prompt/eval counts, tool calls, and rejects 404 permanently
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "mistral:latest",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_current_time", "arguments": {"timezone": "UTC"}}}
            ],
        },
        "prompt_eval_count": 42,
        "eval_count": 18,
    }
    resilient_ollama = create_ollama_chat_model(model_name="mistral:latest", supports_tools=True)
    assert resilient_ollama.fallback_model is None
    assert resilient_ollama.fallback_provider is None

    with patch("requests.post", return_value=mock_resp):
        msg = resilient_ollama.invoke([HumanMessage(content="What time is it?")])
    assert msg.usage_metadata == {"input_tokens": 42, "output_tokens": 18, "total_tokens": 60}
    assert len(msg.tool_calls) == 1 and msg.tool_calls[0]["name"] == "get_current_time"

    err_resp = MagicMock()
    err_resp.status_code = 404
    err_resp.text = "model not found"
    with patch("requests.post", return_value=err_resp):
        with pytest.raises(NonRetryableError):
            resilient_ollama.invoke([HumanMessage(content="Test 404")])

    # 3. When local Ollama judge is unavailable, report status='unavailable' cleanly without cloud fallback
    unavail_spec = ModelBenchmarkSpec(
        spec_id="ollama_mistral",
        provider="ollama",
        model_name="mistral:latest",
        available=False,
        local_only=True,
    )
    evaluator = IndependentBenchmarkEvaluator(judge_spec=unavail_spec, local_only=True)
    cases, _ = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    j_res = evaluator.evaluate(
        case=cases[0],
        response_text="Sample local answer.",
        tool_history=[],
        retrieved_chunks=[],
        resume_text="",
        run_judge=True,
    )
    assert j_res.benchmark_judge_status == "unavailable"
    assert j_res.overall_quality is None


def test_offline_guard_blocks_paid_hosts_and_allows_local_ollama():
    import requests
    import socket
    import urllib.request
    from benchmarks.offline_guard import assert_local_url, local_network_only
    with local_network_only():
        assert_local_url("http://127.0.0.1:11434/api/chat")
        with pytest.raises(RuntimeError, match="blocked outbound"):
            requests.get("https://api.groq.com/openai/v1/models")
        with pytest.raises(RuntimeError, match="blocked outbound"):
            requests.post("https://generativelanguage.googleapis.com/v1/models")
        with pytest.raises(RuntimeError, match="blocked outbound"):
            requests.get("https://api.tavily.com/search")
        with pytest.raises(RuntimeError, match="blocked outbound"):
            urllib.request.urlopen("https://api.groq.com/")
        with pytest.raises(RuntimeError, match="blocked outbound"):
            socket.create_connection(("generativelanguage.googleapis.com", 443))
        with pytest.raises(RuntimeError, match="blocked outbound"):
            socket.getaddrinfo("api.groq.com", 443)
        try:
            import httpx
            with pytest.raises(RuntimeError, match="blocked outbound"):
                httpx.get("https://api.tavily.com/search")
        except ImportError:
            pass


def test_judge_evidence_requires_verbatim_support_and_all_mandatory_items():
    from benchmarks.evaluators import BenchmarkJudgeOutput
    cases, _ = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    case = next(c for c in cases if c.case_id == "bench_research_02")
    quote = "RAG-Sequence uses the same retrieved document"
    assessments = [
        {"requirement": req, "status": "satisfied", "evidence": quote}
        for req in case.mandatory_requirements
    ]
    good = BenchmarkJudgeOutput(
        requirement_coverage=1.0, relevance=1.0, correctness_assessment=1.0,
        groundedness=1.0, overall_quality=1.0, missing_requirements=[],
        unsupported_claims=[], explanation="Supported.", requirement_assessments=assessments,
    )
    validate_judge_evidence(good, case=case, response_text=quote, tool_history=[], retrieved_chunks=[])
    with pytest.raises(ValueError, match="not present"):
        validate_judge_evidence(good, case=case, response_text="No evidence", tool_history=[], retrieved_chunks=[])


def test_benchmark_objective_uses_dataset_mandatory_requirements_not_query_fragments():
    cases, _ = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    career = next(c for c in cases if c.case_id == "bench_career_02")
    analysis = _benchmark_task_analysis(case=career, resume_text="", retrieved_chunks=[])
    assert [req.description for req in analysis.requirements] == career.mandatory_requirements
    assert analysis.requirements[0].expected_tool == "get_current_time"
    assert len(analysis.requirements) == 3


def test_local_offline_policy_rejects_injected_models_for_live_runner():
    runner = BenchmarkRunner(override_llm=SmartFakeAgentLLM(), is_mocked=False)
    with pytest.raises(RuntimeError, match="injected model overrides"):
        runner.run(model_spec_id="ollama_gemma3_4b", case_ids=["bench_career_02"], generate_report=False)


def test_benchmark_identity_is_deterministic_scoped_and_isolated(tmp_path, monkeypatch):
    from benchmarks.runner import BENCHMARK_IDENTITY_NAMESPACE, get_benchmark_user_id
    from security.identity import SQLiteIdentityRegistry, VerifiedExternalIdentity
    import workflow as wf_mod

    id_a1 = get_benchmark_user_id("bench_research_01")
    id_a2 = get_benchmark_user_id("bench_research_01")
    id_b = get_benchmark_user_id("bench_research_02")
    assert id_a1 == id_a2
    assert id_a1 != id_b
    assert uuid.UUID(id_a1).version == 5
    assert str(uuid.uuid5(BENCHMARK_IDENTITY_NAMESPACE, "agentforge-benchmark:bench_research_01")) == id_a1

    # Distinct from real application user identities generated by SQLiteIdentityRegistry
    reg = SQLiteIdentityRegistry(str(tmp_path / "app_identities.sqlite3"))
    real_user_id = reg.get_or_create(VerifiedExternalIdentity("https://idp.example.test", "real-user-1"))
    assert id_a1 != real_user_id

    observed_states = []
    observed_prompts = []
    orig_invoke = wf_mod.app_workflow.invoke

    def _spy_invoke(input_data, config=None, **kwargs):
        if isinstance(input_data, dict):
            observed_states.append(
                {
                    "authenticated_user_id": input_data.get("authenticated_user_id"),
                    "profile_root": os.environ.get("AGENTFORGE_PROFILE_ROOT"),
                    "ownership_db": os.environ.get("AGENTFORGE_OWNERSHIP_DB_PATH"),
                    "research_db": os.environ.get("AGENTFORGE_RESEARCH_DB_PATH"),
                    "upload_root": os.environ.get("AGENTFORGE_UPLOAD_ROOT"),
                }
            )
            # Fail-closed check: unverified user ID must still be rejected by isolated RAG/memory helpers
            with pytest.raises(ValueError):
                wf_mod.retrieve_agent_memory("research", "query", user_id="not-a-uuid")
            with pytest.raises(ValueError):
                wf_mod.retrieve_research_context_status("query", user_id="")
        return orig_invoke(input_data, config=config, **kwargs)

    class PromptSpyLLM(SmartFakeAgentLLM):
        def invoke(self, prompt, config=None, **kwargs):
            observed_prompts.append(_prompt_to_text(prompt))
            return super().invoke(prompt, config=config, **kwargs)

    monkeypatch.setattr(wf_mod.app_workflow, "invoke", _spy_invoke)
    sentinel_profile_root = str(tmp_path / "outer_profiles")
    monkeypatch.setenv("AGENTFORGE_PROFILE_ROOT", sentinel_profile_root)

    runner = BenchmarkRunner(
        datasets_dir=DEFAULT_DATASETS_DIR,
        results_dir=str(tmp_path / "bench_results"),
        override_llm=PromptSpyLLM(with_usage=True),
        override_judge_llm=FakeJudgeLLM(),
        is_mocked=True,
    )
    summary = runner.run(
        model_spec_id="groq_llama33_70b",
        case_ids=["bench_research_01"],
        generate_report=False,
    )
    assert summary.completed_cases == 1
    assert summary.failed_cases == 0
    assert len(observed_states) == 1
    assert observed_states[0]["authenticated_user_id"] == id_a1
    assert observed_states[0]["profile_root"] != sentinel_profile_root
    assert all(id_a1 not in prompt_text for prompt_text in observed_prompts)
    # Env var restored cleanly after benchmark execution exits
    assert os.environ.get("AGENTFORGE_PROFILE_ROOT") == sentinel_profile_root
