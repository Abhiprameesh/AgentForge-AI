"""
AgentForge AI - Benchmark Dataset Loader, Checksums & Separated Metrics (Milestone 1)
Strictly separates Verified Objective Results, Automated Evaluation Estimates, and
Human-Reviewed Results, and refuses to fabricate token usage or pricing.
"""

from datetime import datetime, timezone
import glob
import hashlib
import json
import os
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


BENCHMARK_DATASET_VERSION = "1.0.0"
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASETS_DIR = os.path.join(_REPO_ROOT, "benchmarks", "datasets")
DEFAULT_RESULTS_DIR = os.path.join(_REPO_ROOT, "benchmarks", "results")


class BenchmarkCase(BaseModel):
    """Single validated benchmark evaluation task."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=3, max_length=64)
    category: Literal["career", "research", "resume", "interview"]
    difficulty: Literal["easy", "medium", "hard"]
    query: str = Field(..., min_length=2, max_length=3000)
    expected_agent: Literal["career", "research", "resume", "interview"]
    expected_tools: List[str] = Field(default_factory=list)
    synthetic_context: Dict[str, Any] = Field(default_factory=dict)
    mandatory_requirements: List[str] = Field(..., min_length=1)
    optional_requirements: List[str] = Field(default_factory=list)
    evaluation_criteria: List[str] = Field(..., min_length=1)
    expected_response_characteristics: str = Field(..., min_length=5, max_length=500)


class CaseObjectiveMetrics(BaseModel):
    """Independently verifiable execution and instrumentation metrics for one case."""

    model_config = ConfigDict(extra="forbid")

    routing_correct: Optional[bool] = None
    expected_tools: List[str] = Field(default_factory=list)
    actual_tools_called: List[str] = Field(default_factory=list)
    tool_selection_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tool_execution_success_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    deterministic_passed: bool = False
    deterministic_requirement_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    response_latency_ms: float = Field(..., ge=0.0)
    llm_call_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    tokens_available: bool = False
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)
    total_tokens: Optional[int] = Field(default=None, ge=0)
    cost_usd: Optional[float] = Field(default=None, ge=0.0)
    cost_source: str = "unavailable"
    unsupported_citations_count: int = Field(default=0, ge=0)


class CaseJudgeMetrics(BaseModel):
    """Automated evaluation estimates (clearly separated from verified facts)."""

    model_config = ConfigDict(extra="forbid")

    phase5_completion_status: Optional[str] = None
    phase5_overall_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    benchmark_judge_status: str = "not_run"
    requirement_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    relevance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correctness_assessment: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correctness_verified: bool = False
    groundedness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_quality: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    missing_requirements: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    explanation: str = ""
    evaluator_model: Optional[str] = None
    judge_latency_ms: Optional[float] = Field(default=None, ge=0.0)
    judge_input_tokens: Optional[int] = Field(default=None, ge=0)
    judge_output_tokens: Optional[int] = Field(default=None, ge=0)
    judge_raw_output_redacted: Optional[str] = None
    requirement_assessments: List[Dict[str, str]] = Field(default_factory=list)
    resource_measurements: Dict[str, Any] = Field(default_factory=dict)


class HumanReviewRecord(BaseModel):
    """Optional human reviewer grading record kept separate from automated scores."""

    model_config = ConfigDict(extra="forbid")

    reviewer_id: str = Field(..., min_length=1, max_length=64)
    reviewed_at: datetime
    task_completed: Optional[bool] = None
    correctness_rating: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    groundedness_rating: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    notes: str = Field(default="", max_length=1000)


class BenchmarkCaseResult(BaseModel):
    """Complete JSONL-serializable outcome for a single benchmark task."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    case_id: str
    category: str
    difficulty: str
    expected_agent: str
    actual_agent: str
    router_output: Optional[str] = None
    final_response: str = ""
    phase5_evaluation: Dict[str, Any] = Field(default_factory=dict)
    resource_measurements: Dict[str, Any] = Field(default_factory=dict)
    run_status: Literal["completed", "failed", "rate_limited", "skipped"]
    model_provider: str
    model_name: str
    ablation_mode: str
    error_category: Optional[str] = None
    error_message: Optional[str] = None
    response_preview: str = ""
    tool_outputs_summary: List[Dict[str, Any]] = Field(default_factory=list)
    objective: CaseObjectiveMetrics
    automated_judge: CaseJudgeMetrics
    human_review: Optional[HumanReviewRecord] = None


class AgentBreakdown(BaseModel):
    """Per-agent aggregated benchmark metrics."""

    model_config = ConfigDict(extra="forbid")

    agent: str
    total_cases: int
    completed_cases: int
    failed_cases: int
    rate_limited_cases: int = 0
    skipped_cases: int
    deterministic_completion_rate: Optional[float] = None
    routing_accuracy: Optional[float] = None
    tool_selection_accuracy: Optional[float] = None
    tool_execution_success_rate: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    p50_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    total_tokens: Optional[int] = None
    avg_judge_requirement_coverage: Optional[float] = None
    avg_judge_relevance: Optional[float] = None
    avg_judge_groundedness: Optional[float] = None


class ObjectiveAggregateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deterministic_completion_rate: Optional[float] = None
    agent_routing_accuracy: Optional[float] = None
    deterministic_requirement_coverage: Optional[float] = None
    tool_selection_accuracy: Optional[float] = None
    tool_execution_success_rate: Optional[float] = None
    avg_latency_ms: Optional[float] = None
    p50_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None
    avg_llm_calls_per_task: Optional[float] = None
    avg_tool_calls_per_task: Optional[float] = None
    token_reporting_cases: int = 0
    avg_input_tokens: Optional[float] = None
    avg_output_tokens: Optional[float] = None
    total_tokens: Optional[int] = None
    cost_reporting_cases: int = 0
    avg_cost_per_task_usd: Optional[float] = None
    total_cost_usd: Optional[float] = None
    cost_source: str = "unavailable"
    pricing_date: Optional[str] = None


class JudgeAggregateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    score_disclaimer: str = (
        "Automated LLM-judge and Phase 5 heuristic estimates; not independent verified ground truth."
    )
    phase5_completion_rate: Optional[float] = None
    avg_requirement_coverage: Optional[float] = None
    avg_relevance: Optional[float] = None
    avg_correctness_assessment: Optional[float] = None
    avg_groundedness: Optional[float] = None
    avg_overall_quality: Optional[float] = None


class HumanAggregateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewed_cases: int = 0
    human_completion_rate: Optional[float] = None
    avg_correctness_rating: Optional[float] = None
    avg_groundedness_rating: Optional[float] = None


class BenchmarkRunSummary(BaseModel):
    """Complete immutable summary written to summary.json and indexed in history.jsonl."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    dataset_version: str
    dataset_checksum: str
    git_commit: Optional[str] = None
    model_spec_id: str
    model_provider: str
    model_name: str
    prompt_version: str
    temperature: float
    concurrency: int
    ablation_mode: str
    smoke_mode: bool = False
    is_mocked: bool = False
    start_timestamp: str
    end_timestamp: str
    environment: Dict[str, Any] = Field(default_factory=dict)
    config: Dict[str, Any] = Field(default_factory=dict)
    total_cases: int
    completed_cases: int
    failed_cases: int
    rate_limited_cases: int = 0
    skipped_cases: int
    failed_case_ids: List[str] = Field(default_factory=list)
    rate_limited_case_ids: List[str] = Field(default_factory=list)
    skipped_case_ids: List[str] = Field(default_factory=list)
    objective_metrics: ObjectiveAggregateMetrics
    automated_judge_metrics: JudgeAggregateMetrics
    human_review_metrics: HumanAggregateMetrics
    agent_breakdown: Dict[str, AgentBreakdown] = Field(default_factory=dict)
    error_breakdown: Dict[str, int] = Field(default_factory=dict)


def compute_dataset_checksum(datasets_dir: str = DEFAULT_DATASETS_DIR) -> str:
    """Compute a stable SHA-256 checksum across all sorted JSON dataset files."""
    if not os.path.isdir(datasets_dir):
        raise FileNotFoundError(f"Benchmark datasets directory not found: {datasets_dir}")
    hasher = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(datasets_dir, "*.json"))):
        hasher.update(os.path.basename(path).encode("utf-8"))
        with open(path, "rb") as f:
            hasher.update(f.read())
    return hasher.hexdigest()


def load_benchmark_dataset(
    datasets_dir: str = DEFAULT_DATASETS_DIR,
    *,
    categories: Optional[List[str]] = None,
) -> Tuple[List[BenchmarkCase], str]:
    """
    Load and strictly validate all benchmark tasks and return `(cases, dataset_checksum)`.
    Enforces unique `case_id` across all dataset files.
    """
    checksum = compute_dataset_checksum(datasets_dir)
    paths = sorted(glob.glob(os.path.join(datasets_dir, "*.json")))
    if not paths:
        raise FileNotFoundError(f"No JSON dataset files found in {datasets_dir}")

    cases: List[BenchmarkCase] = []
    seen_ids = set()
    allowed_cats = {c.strip().lower() for c in categories} if categories else None

    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)
        if not isinstance(raw_list, list):
            raise ValueError(f"Expected JSON array in {path}")
        for raw_case in raw_list:
            case = BenchmarkCase.model_validate(raw_case)
            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate benchmark case_id detected: {case.case_id}")
            seen_ids.add(case.case_id)
            if allowed_cats is None or case.category in allowed_cats:
                cases.append(case)

    return cases, checksum


def _mean_non_null(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    interp = ordered[lo] + frac * (ordered[hi] - ordered[lo])
    return round(interp, 2)


def _rate_from_bools(flags: List[Optional[bool]]) -> Optional[float]:
    valid = [f for f in flags if f is not None]
    if not valid:
        return None
    return round(sum(1 for f in valid if f) / len(valid), 4)


def aggregate_run_summary(
    *,
    run_id: str,
    dataset_checksum: str,
    git_commit: Optional[str],
    model_spec_id: str,
    model_provider: str,
    model_name: str,
    prompt_version: str,
    temperature: float,
    concurrency: int,
    ablation_mode: str,
    smoke_mode: bool,
    is_mocked: bool,
    start_timestamp: str,
    end_timestamp: str,
    environment: Dict[str, Any],
    config: Dict[str, Any],
    pricing_source: str,
    pricing_date: Optional[str],
    case_results: List[BenchmarkCaseResult],
) -> BenchmarkRunSummary:
    """Compute honest separated objective, judge, and human metrics across recorded cases."""
    completed = [c for c in case_results if c.run_status == "completed"]
    failed = [c for c in case_results if c.run_status == "failed"]
    rate_limited = [c for c in case_results if c.run_status == "rate_limited"]
    skipped = [c for c in case_results if c.run_status == "skipped"]

    latencies = [c.objective.response_latency_ms for c in completed]
    token_cases = [c for c in completed if c.objective.tokens_available]
    in_toks = [float(c.objective.input_tokens) for c in token_cases if c.objective.input_tokens is not None]
    out_toks = [float(c.objective.output_tokens) for c in token_cases if c.objective.output_tokens is not None]
    tot_toks = [int(c.objective.total_tokens) for c in token_cases if c.objective.total_tokens is not None]

    cost_cases = [c for c in completed if c.objective.cost_usd is not None]
    cost_vals = [float(c.objective.cost_usd) for c in cost_cases if c.objective.cost_usd is not None]

    obj_metrics = ObjectiveAggregateMetrics(
        deterministic_completion_rate=_rate_from_bools([c.objective.deterministic_passed for c in completed]),
        agent_routing_accuracy=_rate_from_bools([c.objective.routing_correct for c in completed]),
        deterministic_requirement_coverage=_mean_non_null([c.objective.deterministic_requirement_coverage for c in completed]),
        tool_selection_accuracy=_mean_non_null([c.objective.tool_selection_accuracy for c in completed]),
        tool_execution_success_rate=_mean_non_null([c.objective.tool_execution_success_rate for c in completed]),
        avg_latency_ms=_mean_non_null(latencies),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        avg_llm_calls_per_task=_mean_non_null([float(c.objective.llm_call_count) for c in completed]),
        avg_tool_calls_per_task=_mean_non_null([float(c.objective.tool_call_count) for c in completed]),
        token_reporting_cases=len(token_cases),
        avg_input_tokens=round(sum(in_toks) / len(in_toks), 2) if in_toks else None,
        avg_output_tokens=round(sum(out_toks) / len(out_toks), 2) if out_toks else None,
        total_tokens=sum(tot_toks) if tot_toks else None,
        cost_reporting_cases=len(cost_cases),
        avg_cost_per_task_usd=round(sum(cost_vals) / len(cost_vals), 8) if cost_vals else None,
        total_cost_usd=round(sum(cost_vals), 8) if cost_vals else None,
        cost_source=pricing_source if cost_cases else "unavailable",
        pricing_date=pricing_date,
    )

    p5_flags = [
        (c.automated_judge.phase5_completion_status == "COMPLETED")
        if c.automated_judge.phase5_completion_status is not None
        else None
        for c in completed
    ]
    judge_metrics = JudgeAggregateMetrics(
        phase5_completion_rate=_rate_from_bools(p5_flags),
        avg_requirement_coverage=_mean_non_null([c.automated_judge.requirement_coverage for c in completed]),
        avg_relevance=_mean_non_null([c.automated_judge.relevance for c in completed]),
        avg_correctness_assessment=_mean_non_null([c.automated_judge.correctness_assessment for c in completed]),
        avg_groundedness=_mean_non_null([c.automated_judge.groundedness for c in completed]),
        avg_overall_quality=_mean_non_null([c.automated_judge.overall_quality for c in completed]),
    )

    reviewed = [c.human_review for c in case_results if c.human_review is not None]
    human_metrics = HumanAggregateMetrics(
        reviewed_cases=len(reviewed),
        human_completion_rate=_rate_from_bools([r.task_completed for r in reviewed]),
        avg_correctness_rating=_mean_non_null([r.correctness_rating for r in reviewed]),
        avg_groundedness_rating=_mean_non_null([r.groundedness_rating for r in reviewed]),
    )

    breakdown: Dict[str, AgentBreakdown] = {}
    for agent_name in sorted({c.expected_agent for c in case_results}):
        subset = [c for c in case_results if c.expected_agent == agent_name]
        sub_comp = [c for c in subset if c.run_status == "completed"]
        sub_lats = [c.objective.response_latency_ms for c in sub_comp]
        sub_toks = [c.objective.total_tokens for c in sub_comp if c.objective.total_tokens is not None]
        breakdown[agent_name] = AgentBreakdown(
            agent=agent_name,
            total_cases=len(subset),
            completed_cases=len(sub_comp),
            failed_cases=sum(1 for c in subset if c.run_status == "failed"),
            rate_limited_cases=sum(1 for c in subset if c.run_status == "rate_limited"),
            skipped_cases=sum(1 for c in subset if c.run_status == "skipped"),
            deterministic_completion_rate=_rate_from_bools([c.objective.deterministic_passed for c in sub_comp]),
            routing_accuracy=_rate_from_bools([c.objective.routing_correct for c in sub_comp]),
            tool_selection_accuracy=_mean_non_null([c.objective.tool_selection_accuracy for c in sub_comp]),
            tool_execution_success_rate=_mean_non_null([c.objective.tool_execution_success_rate for c in sub_comp]),
            avg_latency_ms=_mean_non_null(sub_lats),
            p50_latency_ms=_percentile(sub_lats, 50.0),
            p95_latency_ms=_percentile(sub_lats, 95.0),
            total_tokens=sum(sub_toks) if sub_toks else None,
            avg_judge_requirement_coverage=_mean_non_null([c.automated_judge.requirement_coverage for c in sub_comp]),
            avg_judge_relevance=_mean_non_null([c.automated_judge.relevance for c in sub_comp]),
            avg_judge_groundedness=_mean_non_null([c.automated_judge.groundedness for c in sub_comp]),
        )

    errors: Dict[str, int] = {}
    for c in failed + rate_limited:
        key = c.error_category or "unknown_error"
        errors[key] = errors.get(key, 0) + 1

    return BenchmarkRunSummary(
        run_id=run_id,
        dataset_version=BENCHMARK_DATASET_VERSION,
        dataset_checksum=dataset_checksum,
        git_commit=git_commit,
        model_spec_id=model_spec_id,
        model_provider=model_provider,
        model_name=model_name,
        prompt_version=prompt_version,
        temperature=temperature,
        concurrency=concurrency,
        ablation_mode=ablation_mode,
        smoke_mode=smoke_mode,
        is_mocked=is_mocked,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        environment=environment,
        config=config,
        total_cases=len(case_results),
        completed_cases=len(completed),
        failed_cases=len(failed),
        rate_limited_cases=len(rate_limited),
        skipped_cases=len(skipped),
        failed_case_ids=[c.case_id for c in failed],
        rate_limited_case_ids=[c.case_id for c in rate_limited],
        skipped_case_ids=[c.case_id for c in skipped],
        objective_metrics=obj_metrics,
        automated_judge_metrics=judge_metrics,
        human_review_metrics=human_metrics,
        agent_breakdown=breakdown,
        error_breakdown=errors,
    )


def load_run_history(results_dir: str = DEFAULT_RESULTS_DIR) -> List[Dict[str, Any]]:
    """Read historical benchmark run summaries from append-only history.jsonl."""
    hist_path = os.path.join(results_dir, "history.jsonl")
    if not os.path.exists(hist_path):
        return []
    records: List[Dict[str, Any]] = []
    with open(hist_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except Exception:
                continue
    return records
