"""
AgentForge AI - Evaluation History, Aggregate Metrics & Benchmark Runner (Phase 5)
Tracks runtime evaluation outcomes thread-safely and executes reproducible
benchmark runs across the Phase 5 evaluation dataset without fabricating results.
"""

from collections import deque
import json
import os
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional

from pydantic import BaseModel, Field

from evaluation.schemas import CompletionStatus, EvaluationResult


class CaseBenchmarkResult(BaseModel):
    """Measured evaluation result for a single dataset benchmark case."""

    case_id: str
    agent: str
    completion_status: CompletionStatus
    completeness_score: Optional[float] = None
    relevance_score: Optional[float] = None
    groundedness_score: Optional[float] = None
    overall_score: Optional[float] = None
    refinement_attempts: int = 0
    refinement_improved: Optional[bool] = None
    evaluation_latency_ms: float = 0.0
    missing_requirements: List[str] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    """Aggregate report computed strictly from actual measured case outcomes."""

    total_cases: int = 0
    completed_count: int = 0
    partial_count: int = 0
    failed_count: int = 0
    inconclusive_count: int = 0
    average_completeness: Optional[float] = None
    average_relevance: Optional[float] = None
    average_groundedness: Optional[float] = None
    average_overall_score: Optional[float] = None
    refinement_triggered_count: int = 0
    refinement_success_count: int = 0
    refinement_success_rate: Optional[float] = None
    average_evaluation_latency_ms: Optional[float] = None
    total_benchmark_duration_ms: float = 0.0
    cases: List[CaseBenchmarkResult] = Field(default_factory=list)


def _mean_non_null(values: List[Optional[float]]) -> Optional[float]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


class EvaluationMetricsRecorder:
    """Thread-safe bounded recorder storing runtime evaluation history."""

    def __init__(self, max_history: int = 500):
        self._lock = threading.Lock()
        self._history: Deque[Dict[str, Any]] = deque(maxlen=max_history)

    def record(self, result: EvaluationResult, *, refinement_improved: Optional[bool] = None) -> None:
        entry = {
            "task_id": result.task_id,
            "request_id": result.request_id,
            "selected_agent": result.selected_agent,
            "task_type": result.task_type.value,
            "completion_status": result.completion_status.value,
            "completeness_score": result.completeness_score,
            "relevance_score": result.relevance_score,
            "correctness_score": result.correctness_score,
            "groundedness_score": result.groundedness_score,
            "tool_execution_score": result.tool_execution_score,
            "overall_score": result.overall_score,
            "refinement_attempt": result.refinement_attempt,
            "refinement_improved": refinement_improved,
            "evaluation_duration_ms": result.evaluation_duration_ms,
        }
        with self._lock:
            self._history.append(entry)

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        return items[-max(1, limit):]

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def summarize(self) -> BenchmarkSummary:
        with self._lock:
            entries = list(self._history)

        total = len(entries)
        completed = sum(1 for e in entries if e["completion_status"] == CompletionStatus.COMPLETED.value)
        partial = sum(1 for e in entries if e["completion_status"] == CompletionStatus.PARTIALLY_COMPLETED.value)
        failed = sum(1 for e in entries if e["completion_status"] == CompletionStatus.FAILED.value)
        inconclusive = sum(1 for e in entries if e["completion_status"] == CompletionStatus.INCONCLUSIVE.value)

        ref_triggered = sum(1 for e in entries if (e.get("refinement_attempt") or 0) > 0)
        ref_improved = sum(1 for e in entries if e.get("refinement_improved") is True)
        ref_rate = round(ref_improved / ref_triggered, 4) if ref_triggered > 0 else None

        return BenchmarkSummary(
            total_cases=total,
            completed_count=completed,
            partial_count=partial,
            failed_count=failed,
            inconclusive_count=inconclusive,
            average_completeness=_mean_non_null([e.get("completeness_score") for e in entries]),
            average_relevance=_mean_non_null([e.get("relevance_score") for e in entries]),
            average_groundedness=_mean_non_null([e.get("groundedness_score") for e in entries]),
            average_overall_score=_mean_non_null([e.get("overall_score") for e in entries]),
            refinement_triggered_count=ref_triggered,
            refinement_success_count=ref_improved,
            refinement_success_rate=ref_rate,
            average_evaluation_latency_ms=_mean_non_null([e.get("evaluation_duration_ms") for e in entries]),
        )


def load_evaluation_dataset(dataset_dir: str) -> List[Dict[str, Any]]:
    """Load all JSON case files from dataset_dir in sorted reproducible order."""
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Evaluation dataset directory not found: {dataset_dir}")

    cases: List[Dict[str, Any]] = []
    for filename in sorted(os.listdir(dataset_dir)):
        if not filename.endswith(".json"):
            continue
        full_path = os.path.join(dataset_dir, filename)
        with open(full_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):
            cases.extend(payload)
        elif isinstance(payload, dict) and isinstance(payload.get("cases"), list):
            cases.extend(payload["cases"])
    return cases


def run_benchmark(
    cases: List[Dict[str, Any]],
    runner_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> BenchmarkSummary:
    """
    Execute runner_fn across benchmark cases and compute honest aggregate metrics.
    runner_fn(case) returns a dict containing `evaluation` (dict or EvaluationResult)
    and optional `refinement_attempts`, `refinement_improved`.
    """
    start_all = time.perf_counter()
    case_results: List[CaseBenchmarkResult] = []
    triggered_count = 0
    improved_count = 0

    for idx, case in enumerate(cases):
        case_id = str(case.get("id") or f"case_{idx + 1}")
        agent = str(case.get("expected_agent") or "unknown")
        raw_out = runner_fn(case) or {}
        eval_obj = raw_out.get("evaluation") or {}
        if isinstance(eval_obj, EvaluationResult):
            eval_dict = eval_obj.model_dump(mode="json")
        elif hasattr(eval_obj, "model_dump"):
            eval_dict = eval_obj.model_dump(mode="json")
        elif isinstance(eval_obj, dict):
            eval_dict = eval_obj
        else:
            eval_dict = {}

        raw_status = eval_dict.get("completion_status") or CompletionStatus.INCONCLUSIVE.value
        status_raw = raw_status.value if hasattr(raw_status, "value") else str(raw_status)
        try:
            status = CompletionStatus(status_raw)
        except ValueError:
            status = CompletionStatus.INCONCLUSIVE

        attempts = int(
            raw_out.get("refinement_attempts")
            if raw_out.get("refinement_attempts") is not None
            else (eval_dict.get("refinement_attempt") or 0)
        )
        improved = raw_out.get("refinement_improved")
        if attempts > 0:
            triggered_count += 1
            if improved is True:
                improved_count += 1

        latency = float(eval_dict.get("evaluation_duration_ms") or raw_out.get("evaluation_duration_ms") or 0.0)
        case_results.append(
            CaseBenchmarkResult(
                case_id=case_id,
                agent=agent,
                completion_status=status,
                completeness_score=eval_dict.get("completeness_score"),
                relevance_score=eval_dict.get("relevance_score"),
                groundedness_score=eval_dict.get("groundedness_score"),
                overall_score=eval_dict.get("overall_score"),
                refinement_attempts=attempts,
                refinement_improved=improved,
                evaluation_latency_ms=round(latency, 2),
                missing_requirements=list(eval_dict.get("missing_requirements") or []),
            )
        )

    total_ms = round((time.perf_counter() - start_all) * 1000.0, 2)
    completed = sum(1 for c in case_results if c.completion_status == CompletionStatus.COMPLETED)
    partial = sum(1 for c in case_results if c.completion_status == CompletionStatus.PARTIALLY_COMPLETED)
    failed = sum(1 for c in case_results if c.completion_status == CompletionStatus.FAILED)
    inconclusive = sum(1 for c in case_results if c.completion_status == CompletionStatus.INCONCLUSIVE)

    return BenchmarkSummary(
        total_cases=len(case_results),
        completed_count=completed,
        partial_count=partial,
        failed_count=failed,
        inconclusive_count=inconclusive,
        average_completeness=_mean_non_null([c.completeness_score for c in case_results]),
        average_relevance=_mean_non_null([c.relevance_score for c in case_results]),
        average_groundedness=_mean_non_null([c.groundedness_score for c in case_results]),
        average_overall_score=_mean_non_null([c.overall_score for c in case_results]),
        refinement_triggered_count=triggered_count,
        refinement_success_count=improved_count,
        refinement_success_rate=round(improved_count / triggered_count, 4) if triggered_count > 0 else None,
        average_evaluation_latency_ms=_mean_non_null([c.evaluation_latency_ms for c in case_results]),
        total_benchmark_duration_ms=total_ms,
        cases=case_results,
    )


evaluation_metrics = EvaluationMetricsRecorder()
