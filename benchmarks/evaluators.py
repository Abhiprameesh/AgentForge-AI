"""
AgentForge AI - Independent Benchmark Evaluators (Milestone 1)
Combines deterministic objective checks, Phase 5 runtime evaluation reuse, and
an independent tool-free Benchmark LLM-as-a-Judge outputting structured scores.
"""

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from benchmarks.metrics import BenchmarkCase, CaseJudgeMetrics, CaseObjectiveMetrics
from benchmarks.model_config import ModelBenchmarkSpec, build_benchmark_llm
from evaluation.evaluator import run_deterministic_checks
from evaluation.schemas import RequirementPriority, TaskRequirement
from evaluation.task_analyzer import analyze_task
from resilience.timeout import run_sync_with_timeout
from security.audit_logger import redact_sensitive_text


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _benchmark_task_analysis(*, case: BenchmarkCase, resume_text: str,
                             retrieved_chunks: List[str]):
    """Reuse Phase 5 checks against the benchmark's authored mandatory requirements."""
    analysis = analyze_task(
        case.query,
        selected_agent=case.expected_agent,
        has_resume=bool(resume_text.strip()),
        has_research_chunks=bool(retrieved_chunks),
    )
    requirements = []
    for index, description in enumerate(case.mandatory_requirements):
        keywords = list(dict.fromkeys(re.findall(r"[a-zA-Z0-9_-]{4,}", description.lower())))[:8]
        explicit_tool_dependency = _requirement_tool_dependency(description, case.expected_tools)
        expected_tool = explicit_tool_dependency
        requirements.append(TaskRequirement(
            id=f"benchmark_req_{index + 1}",
            description=description,
            priority=RequirementPriority.MANDATORY,
            expected_tool=expected_tool,
            requires_evidence=bool(expected_tool or case.category == "research"),
            keywords=keywords,
        ))
    analysis.requirements = requirements
    analysis.is_ambiguous = False
    return analysis


class RequirementEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement: str = Field(..., min_length=1)
    status: str = Field(..., pattern="^(satisfied|partial|missing|unverifiable)$")
    evidence: str = Field(default="", max_length=4000)


class BenchmarkJudgeOutput(BaseModel):
    """
    Strict structured output schema for independent benchmark LLM grading.
    Never exposes chain-of-thought and does not act as verified ground truth.
    """

    model_config = ConfigDict(extra="forbid")

    requirement_coverage: float = Field(..., ge=0.0, le=1.0)
    relevance: float = Field(..., ge=0.0, le=1.0)
    correctness_assessment: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    groundedness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_quality: float = Field(..., ge=0.0, le=1.0)
    missing_requirements: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1, max_length=1200)
    requirement_assessments: List[RequirementEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def coverage_must_match_requirement_assessments(self):
        if self.requirement_assessments:
            n = len(self.requirement_assessments)
            derived = sum(a.status == "satisfied" for a in self.requirement_assessments) / n
            if abs(derived - self.requirement_coverage) > 0.001:
                raise ValueError("requirement_coverage does not match requirement_assessments")
            if derived < 1.0 and self.overall_quality > derived + 0.001:
                raise ValueError("overall_quality cannot exceed verified mandatory requirement coverage")
            required_missing = {a.requirement for a in self.requirement_assessments if a.status != "satisfied"}
            if not required_missing.issubset(set(self.missing_requirements)):
                raise ValueError("missing_requirements must include every non-satisfied mandatory requirement")
        return self


def validate_judge_evidence(output: "BenchmarkJudgeOutput", *, case: BenchmarkCase,
                            response_text: str, tool_history: List[Dict[str, Any]],
                            retrieved_chunks: List[str]) -> List[Dict[str, str]]:
    """Reject judge claims unless each mandatory item has an exact quote in supplied evidence."""
    assessments = output.requirement_assessments
    if len(assessments) != len(case.mandatory_requirements):
        raise ValueError("Judge must assess every mandatory requirement exactly once")
    expected = list(case.mandatory_requirements)
    if [a.requirement for a in assessments] != expected:
        raise ValueError("Judge requirement assessments must preserve the dataset requirement list")
    evidence_text = [response_text]
    evidence_text += [str(t.get("output_preview") or "") for t in tool_history]
    evidence_text += [str(c) for c in retrieved_chunks]
    successful = {str(t.get("tool_name") or "") for t in tool_history if t.get("status") == "success"}
    bounded: List[Dict[str, str]] = []
    for assessment in assessments:
        if assessment.status == "satisfied" and not assessment.evidence.strip():
            raise ValueError("A satisfied requirement needs a direct evidence quote")
        excerpt = _bound_evidence_excerpt(assessment.evidence, assessment.requirement, evidence_text) if assessment.evidence else ""
        required_tool = _requirement_tool_dependency(assessment.requirement, case.expected_tools)
        if assessment.status == "satisfied" and required_tool and required_tool not in successful:
            raise ValueError(f"Judge marked tool-dependent requirement satisfied without successful tool {required_tool}")
        bounded.append({"requirement": assessment.requirement, "status": assessment.status, "evidence": excerpt})
    return bounded


def _requirement_tool_dependency(requirement: str, expected_tools: List[str]) -> Optional[str]:
    """Return a dataset tool only when this authored requirement explicitly depends on it."""
    if not expected_tools:
        return None
    text = requirement.lower()
    for tool in expected_tools:
        if tool.lower() in text:
            return tool
    explicitly_tool_dependent = bool(re.search(
        r"\b(tool output|tool result|invoke|call the tool|use the tool|retrieve from the tool)\b",
        text,
    ))
    return expected_tools[0] if explicitly_tool_dependent else None


def _bound_evidence_excerpt(quote: str, requirement: str, sources: List[str], limit: int = 500) -> str:
    """Select a bounded, exact substring of the cited source, preferring requirement terms."""
    quote = str(quote or "")
    if not quote:
        return ""
    source = next((source for source in sources if quote in source), None)
    if source is None:
        raise ValueError("Judge evidence quote is not present in supplied response/tool/RAG evidence")
    if len(quote) <= limit:
        return quote
    terms = [term for term in re.findall(r"[a-z0-9_-]{4,}", requirement.lower())]
    step = max(1, limit // 8)
    best_start, best_score = 0, -1
    for start in range(0, len(quote) - limit + 1, step):
        excerpt = quote[start:start + limit].lower()
        score = sum(term in excerpt for term in terms)
        if score > best_score:
            best_start, best_score = start, score
    return quote[best_start:best_start + limit]


def _judge_usage(raw: Any) -> Tuple[Optional[int], Optional[int]]:
    usage = getattr(raw, "usage_metadata", None)
    if not isinstance(usage, dict):
        return None, None
    return usage.get("input_tokens"), usage.get("output_tokens")


def _redacted_judge_output(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    content = getattr(raw, "content", raw)
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=True, default=str)
    redacted = redact_sensitive_text(content)
    redacted = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", redacted)
    redacted = re.sub(
        r"(?i)(api[_-]?key|access[_-]?token|password|secret)(\s*[:=]\s*)[^\s,}\"]+",
        r"\1\2[REDACTED]", redacted,
    )
    return redacted[:12000]


def _extract_json(raw_text: str) -> Any:
    stripped = str(raw_text or "").strip()
    m = _JSON_FENCE_RE.search(stripped)
    candidate = m.group(1).strip() if m else stripped
    try:
        return json.loads(candidate)
    except Exception:
        lo, hi = candidate.find("{"), candidate.rfind("}")
        if lo != -1 and hi > lo:
            return json.loads(candidate[lo:hi + 1])
        raise ValueError("Judge response did not contain valid JSON.")


def compute_task_cost(
    *,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    spec: ModelBenchmarkSpec,
) -> Tuple[Optional[float], str]:
    """
    Calculate per-task USD cost ONLY when both token counts AND verified pricing rates
    are available. Otherwise return (None, 'unavailable').
    """
    if input_tokens is None or output_tokens is None:
        return None, "unavailable"
    if spec.input_cost_per_1m is None or spec.output_cost_per_1m is None:
        return None, "unavailable"
    cost = (input_tokens / 1_000_000.0) * spec.input_cost_per_1m + (
        output_tokens / 1_000_000.0
    ) * spec.output_cost_per_1m
    return round(cost, 8), spec.pricing_source


def evaluate_objective_case(
    *,
    case: BenchmarkCase,
    actual_agent: str,
    response_text: str,
    tool_history: List[Dict[str, Any]],
    retrieved_chunks: List[str],
    rag_status: Optional[str],
    resume_text: str,
    latency_ms: float,
    llm_call_count: int,
    tokens_available: bool,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    total_tokens: Optional[int],
    model_spec: ModelBenchmarkSpec,
) -> CaseObjectiveMetrics:
    """Compute strictly verifiable execution and deterministic checks for one case."""
    routing_correct = (actual_agent or "").strip().lower() == case.expected_agent

    actual_tools = [str(t.get("tool_name") or "") for t in tool_history if t.get("tool_name")]
    expected_set = set(case.expected_tools)
    actual_set = set(actual_tools)
    tool_sel_acc: Optional[float] = None
    if expected_set:
        tool_sel_acc = round(len(expected_set.intersection(actual_set)) / len(expected_set), 4)
    elif actual_set:
        # Unrequested extra tools are recorded honestly if executed on no-tool cases
        tool_sel_acc = 1.0

    tool_exec_rate: Optional[float] = None
    if tool_history:
        succeeded = sum(1 for t in tool_history if t.get("status") == "success")
        tool_exec_rate = round(succeeded / len(tool_history), 4)

    task_analysis = _benchmark_task_analysis(
        case=case, resume_text=resume_text, retrieved_chunks=retrieved_chunks,
    )
    det = run_deterministic_checks(
        task_analysis=task_analysis,
        response=response_text,
        selected_agent=case.expected_agent,
        tool_history=tool_history,
        retrieved_chunks=retrieved_chunks,
        rag_status=rag_status,
        resume_text=resume_text,
    )

    det_passed = (
        not det.is_empty
        and det.deterministic_status_cap is None
        and len(det.unsupported_citations) == 0
        and len(det.unaddressed_requirements) == 0
    )

    cost_usd, cost_source = compute_task_cost(
        input_tokens=input_tokens if tokens_available else None,
        output_tokens=output_tokens if tokens_available else None,
        spec=model_spec,
    )

    return CaseObjectiveMetrics(
        routing_correct=routing_correct,
        expected_tools=list(case.expected_tools),
        actual_tools_called=actual_tools,
        tool_selection_accuracy=tool_sel_acc,
        tool_execution_success_rate=tool_exec_rate,
        deterministic_passed=det_passed,
        deterministic_requirement_coverage=det.deterministic_completeness,
        response_latency_ms=round(max(0.0, latency_ms), 2),
        llm_call_count=max(0, int(llm_call_count)),
        tool_call_count=len(tool_history),
        tokens_available=tokens_available,
        input_tokens=input_tokens if tokens_available else None,
        output_tokens=output_tokens if tokens_available else None,
        total_tokens=total_tokens if tokens_available else None,
        cost_usd=cost_usd,
        cost_source=cost_source,
        unsupported_citations_count=len(det.unsupported_citations),
    )


class IndependentBenchmarkEvaluator:
    """
    Runs the independent Benchmark LLM-as-a-Judge strictly without agent tools.
    Falls back cleanly when disabled or on API/schema failure without crashing.
    """

    def __init__(
        self,
        *,
        judge_llm: Any = None,
        judge_spec: Optional[ModelBenchmarkSpec] = None,
        timeout_seconds: float = 35.0,
        local_only: bool = True,
    ):
        self._judge_llm = judge_llm
        self._judge_spec = judge_spec
        self._local_only = bool(local_only)
        self._timeout_seconds = (
            max(float(timeout_seconds), float(judge_spec.timeout_seconds))
            if judge_spec is not None and judge_spec.provider == "ollama"
            else float(timeout_seconds)
        )

    def _resolve_judge_llm(self) -> Tuple[Any, Optional[str]]:
        if self._judge_llm is not None:
            name = getattr(self._judge_llm, "model_name", None) or (
                self._judge_spec.model_name if self._judge_spec else type(self._judge_llm).__name__
            )
            return self._judge_llm, str(name)
        if self._judge_spec is not None and self._judge_spec.available:
            if self._local_only and self._judge_spec.provider != "ollama":
                return None, None
            try:
                return build_benchmark_llm(self._judge_spec, disable_fallback=True), self._judge_spec.model_name
            except Exception:
                return None, None
        return None, None

    @staticmethod
    def _build_prompt(
        *,
        case: BenchmarkCase,
        response_text: str,
        tool_history: List[Dict[str, Any]],
        retrieved_chunks: List[str],
        resume_text: str,
        actual_agent: Optional[str] = None,
        phase5_eval: Optional[Dict[str, Any]] = None,
    ) -> str:
        safe_tools = [
            {
                "tool_name": t.get("tool_name"),
                "status": t.get("status"),
                "output_preview": redact_sensitive_text(t.get("output_preview"))[:400],
            }
            for t in tool_history[:6]
        ]
        safe_chunks = [redact_sensitive_text(c)[:400] for c in retrieved_chunks[:4]]
        safe_resume = redact_sensitive_text(resume_text)[:500] if resume_text else "None provided."
        safe_resp = redact_sensitive_text(response_text)[:3000]

        return f"""You are an independent benchmark evaluator grading an AI assistant output.
Do NOT act as the agent. Do NOT invoke tools. Do NOT output private reasoning/chain-of-thought.
Evaluate strictly against the original user request, mandatory/optional requirements, criteria, and actual tool/evidence outputs.
If factual correctness or evidence groundedness cannot be established from the inputs, set that field to null (do not guess or substitute 0).
Assess each mandatory requirement semantically; a quote alone does not prove it is met. A satisfied item needs a verbatim evidence quote that directly supports it. Mark unsupported or unverifiable items accordingly. A tool-dependent item cannot be satisfied unless its expected tool succeeded. Coverage is the fraction of mandatory items marked satisfied, and overall_quality must not exceed that coverage.

Task Case ID: {case.case_id} ({case.category}, difficulty={case.difficulty})
Original User Query:
{case.query}

Mandatory Requirements:
{json.dumps(case.mandatory_requirements, ensure_ascii=True)}

Optional Requirements:
{json.dumps(case.optional_requirements, ensure_ascii=True)}

Evaluation Criteria:
{json.dumps(case.evaluation_criteria, ensure_ascii=True)}

Expected Response Characteristics:
{case.expected_response_characteristics}

Dataset expected tool behavior (separate from authored mandatory requirements):
{json.dumps(case.expected_tools, ensure_ascii=True)}
Only mark a mandatory item tool-dependent when its wording explicitly requires that tool or its output. Missing expected tool behavior remains a separate tool metric and must not invalidate unrelated mandatory items.

Verified Runtime Evidence:
- Expected specialist: {case.expected_agent}; actual specialist: {actual_agent or 'unavailable'}
- Phase 5 status/findings: {json.dumps(phase5_eval or {}, ensure_ascii=True)[:1500]}
- Executed Tool Outputs: {json.dumps(safe_tools, ensure_ascii=True)}
- Retrieved Research Passages: {json.dumps(safe_chunks, ensure_ascii=True)}
- Synthetic Resume Context: {safe_resume}

Candidate Response:
{safe_resp}

Return ONLY a valid JSON object matching this exact schema (no markdown fences):
{{
  "requirement_coverage": <float 0.0..1.0>,
  "relevance": <float 0.0..1.0>,
  "correctness_assessment": <float 0.0..1.0 or null>,
  "groundedness": <float 0.0..1.0 or null>,
  "overall_quality": <float 0.0..1.0>,
  "missing_requirements": ["..."],
  "unsupported_claims": ["..."],
  "requirement_assessments": [{{"requirement": "exact mandatory requirement", "status": "satisfied|partial|missing|unverifiable", "evidence": "verbatim supporting quote, at most 500 characters; empty when none"}}],
  "explanation": "Concise evidence-backed explanation (max 400 chars)."
}}"""

    def evaluate(
        self,
        *,
        case: BenchmarkCase,
        response_text: str,
        tool_history: List[Dict[str, Any]],
        retrieved_chunks: List[str],
        resume_text: str,
        phase5_eval: Optional[Dict[str, Any]] = None,
        actual_agent: Optional[str] = None,
        run_judge: bool = True,
    ) -> CaseJudgeMetrics:
        p5_status = phase5_eval.get("completion_status") if isinstance(phase5_eval, dict) else None
        p5_score = phase5_eval.get("overall_score") if isinstance(phase5_eval, dict) else None
        p5_verified = bool(phase5_eval.get("correctness_verified", False)) if isinstance(phase5_eval, dict) else False

        if not run_judge or not response_text.strip():
            return CaseJudgeMetrics(
                phase5_completion_status=p5_status,
                phase5_overall_score=p5_score,
                benchmark_judge_status="skipped_empty" if not response_text.strip() else "disabled",
                requirement_coverage=0.0 if not response_text.strip() else None,
                correctness_verified=False,
                explanation="Empty response." if not response_text.strip() else "Benchmark LLM judge disabled.",
            )

        judge_model, model_name = self._resolve_judge_llm()
        if judge_model is None:
            return CaseJudgeMetrics(
                phase5_completion_status=p5_status,
                phase5_overall_score=p5_score,
                benchmark_judge_status="unavailable",
                correctness_verified=False,
                explanation="No configured judge LLM available.",
            )

        prompt = self._build_prompt(
            case=case,
            response_text=response_text,
            tool_history=tool_history,
            retrieved_chunks=retrieved_chunks,
            resume_text=resume_text,
            actual_agent=actual_agent,
            phase5_eval=phase5_eval,
        )

        judge_started = time.perf_counter()
        raw = None
        judge_sampler = None
        judge_sampler_started = False
        judge_resources: Dict[str, Any] = {}
        try:
            if self._local_only and self._judge_spec is not None and self._judge_spec.provider == "ollama":
                from benchmarks.resources import ResourceSampler, local_resource_snapshot, ollama_runtime_info
                judge_resources["before_inference"] = local_resource_snapshot(include_gpu=True)
                judge_sampler = ResourceSampler()
                judge_sampler.start()
                judge_sampler_started = True
            raw = run_sync_with_timeout(
                lambda: judge_model.invoke(prompt),
                self._timeout_seconds,
                operation_name=f"benchmark_judge:{case.case_id}",
            )
            if judge_sampler is not None:
                judge_resources["during_inference"] = judge_sampler.stop()
                judge_sampler_started = False
                judge_resources["after_inference"] = local_resource_snapshot(include_gpu=True)
                judge_resources["ollama_runtime"] = ollama_runtime_info(self._judge_spec.model_name)
            content = getattr(raw, "content", raw)
            raw_redacted = _redacted_judge_output(raw)
            parsed = _extract_json(str(content or ""))
            validated = BenchmarkJudgeOutput.model_validate(parsed)
            bounded_assessments = validate_judge_evidence(
                validated, case=case, response_text=response_text,
                tool_history=tool_history, retrieved_chunks=retrieved_chunks,
            )
            judge_input_tokens, judge_output_tokens = _judge_usage(raw)
            return CaseJudgeMetrics(
                phase5_completion_status=p5_status,
                phase5_overall_score=p5_score,
                benchmark_judge_status="completed",
                requirement_coverage=round(validated.requirement_coverage, 4),
                relevance=round(validated.relevance, 4),
                correctness_assessment=round(validated.correctness_assessment, 4)
                if validated.correctness_assessment is not None
                else None,
                correctness_verified=p5_verified,
                groundedness=round(validated.groundedness, 4) if validated.groundedness is not None else None,
                overall_quality=round(validated.overall_quality, 4),
                missing_requirements=[redact_sensitive_text(a.requirement)[:250] for a in validated.requirement_assessments if a.status != "satisfied"][:10],
                unsupported_claims=[redact_sensitive_text(u)[:250] for u in validated.unsupported_claims[:10]],
                explanation=redact_sensitive_text(validated.explanation)[:1000],
                evaluator_model=model_name,
                judge_latency_ms=round((time.perf_counter() - judge_started) * 1000.0, 2),
                judge_input_tokens=judge_input_tokens,
                judge_output_tokens=judge_output_tokens,
                judge_raw_output_redacted=raw_redacted,
                requirement_assessments=bounded_assessments,
                resource_measurements=judge_resources,
            )
        except (ValidationError, ValueError, Exception) as exc:
            if judge_sampler is not None and judge_sampler_started:
                judge_resources["during_inference"] = judge_sampler.stop()
                judge_resources["after_inference"] = local_resource_snapshot(include_gpu=True)
                judge_resources["ollama_runtime"] = ollama_runtime_info(self._judge_spec.model_name)
            cat = getattr(exc, "failure_category", None) or type(exc).__name__
            is_rl = cat == "rate_limit_http_429" or "ratelimit" in type(exc).__name__.lower() or "429" in str(exc)
            return CaseJudgeMetrics(
                phase5_completion_status=p5_status,
                phase5_overall_score=p5_score,
                benchmark_judge_status=("rate_limited" if is_rl else
                                        "unavailable_invalid_output" if isinstance(exc, (ValidationError, ValueError)) else
                                        "evaluator_error"),
                correctness_verified=False,
                explanation=f"Judge evaluation {'rate-limited' if is_rl else 'failed cleanly'} ({cat}): {redact_sensitive_text(exc)[:200]}",
                evaluator_model=model_name,
                judge_latency_ms=round((time.perf_counter() - judge_started) * 1000.0, 2),
                judge_input_tokens=_judge_usage(raw)[0],
                judge_output_tokens=_judge_usage(raw)[1],
                judge_raw_output_redacted=_redacted_judge_output(raw),
                resource_measurements=judge_resources,
            )
