"""
AgentForge AI - Centralized Task Completion Evaluator (Phase 5)
Combines task requirement extraction, verifiable deterministic checks, and an
independent tool-free LLM-as-a-judge step under bounded timeouts and fail-safe degradation.
"""

from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from pydantic import ValidationError

from evaluation.metrics import evaluation_metrics
from evaluation.rubrics import AgentRubric, get_rubric_for_agent
from evaluation.schemas import (
    CompletionStatus,
    DeterministicCheckResult,
    EvaluationResult,
    LLMJudgeOutput,
    RequirementPriority,
    TaskAnalysis,
)
from evaluation.task_analyzer import analyze_task
from logging_config import get_logger
from observability.tracing import get_current_trace_context
from resilience.timeout import run_sync_with_timeout
from security.audit_logger import redact_sensitive_text


logger = get_logger("evaluation")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)
_ARXIV_RE = re.compile(r"\barxiv\s*[:#]?\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_CITATION_AUTHOR_YEAR_RE = re.compile(r"\b([A-Z][a-zA-Z-]{2,}\s+et\s+al\.?,?\s*\(?\d{4}\)?)\b")
_THINK_BLOCK_RE = re.compile(r"<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)

_COMPARE_CUES = ("compare", "comparison", "versus", "vs", "contrast", "trade-off", "tradeoff", "whereas", "while", "advantage", "disadvantage", "differ")
_RECOMMEND_CUES = ("recommend", "recommendation", "suggest", "prefer", "best choice", "choose", "ideal for", "opt for", "prioritize", "focus on", "advise", "should ")
_EXPLAIN_CUES = ("because", "since", "reason", "rationale", "due to", "therefore", "consequently", "this helps")
_ATS_RESUME_CUES = ("ats", "keyword", "phrasing", "formatting", "bullet", "impact", "metric", "skills", "experience", "project", "recommend", "suggest", "improve")


@dataclass(frozen=True)
class EvaluationConfig:
    """Centralized runtime settings for Phase 5 evaluation."""

    enabled: bool = True
    use_llm_judge: bool = True
    max_refinements: int = 1
    evaluator_timeout_seconds: float = 35.0
    evaluator_temperature: float = 0.0
    evaluator_model_override: Optional[str] = None


def get_evaluation_config() -> EvaluationConfig:
    """Read Phase 5 evaluation configuration cleanly from environment variables."""
    def _bool(name: str, default: bool) -> bool:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        return raw.strip().lower() in ("1", "true", "yes", "on")

    def _int(name: str, default: int, lo: int = 0, hi: int = 3) -> int:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            return min(hi, max(lo, int(raw.strip())))
        except ValueError:
            return default

    def _float(name: str, default: float, lo: float = 0.05, hi: float = 120.0) -> float:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            return min(hi, max(lo, float(raw.strip())))
        except ValueError:
            return default

    return EvaluationConfig(
        enabled=_bool("EVALUATION_ENABLED", True),
        use_llm_judge=_bool("EVALUATION_LLM_JUDGE_ENABLED", True),
        max_refinements=_int("EVALUATION_MAX_REFINEMENTS", 1, lo=0, hi=3),
        evaluator_timeout_seconds=_float("EVALUATION_TIMEOUT_SECONDS", 35.0),
        evaluator_temperature=_float("EVALUATION_TEMPERATURE", 0.0, lo=0.0, hi=1.0),
        evaluator_model_override=(os.getenv("EVALUATION_MODEL") or "").strip() or None,
    )


def _strip_private_reasoning_and_redact(text: Any, max_len: int = 1000) -> str:
    """Remove any accidental thinking/CoT tags and redact sensitive tokens."""
    if text is None:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", str(text))
    cleaned = redact_sensitive_text(cleaned).strip()
    return cleaned[:max_len]


def _parse_json_candidate(raw_text: str) -> Optional[Any]:
    """Extract and parse JSON from raw text or fenced markdown blocks."""
    if not raw_text or not raw_text.strip():
        return None
    stripped = raw_text.strip()
    fenced = _JSON_FENCE_RE.search(stripped)
    candidate = fenced.group(1).strip() if fenced else stripped
    try:
        return json.loads(candidate)
    except Exception:
        first_brace = candidate.find("{")
        last_brace = candidate.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            try:
                return json.loads(candidate[first_brace:last_brace + 1])
            except Exception:
                return None
        return None


def _extract_evidence_pool(
    *,
    retrieved_chunks: List[str],
    tool_history: List[Dict[str, Any]],
) -> Tuple[str, List[str], List[str], bool, List[str]]:
    """
    Build combined text of verified evidence alongside exact URL/arXiv/tool inventories
    directly from runtime tool executions and RAG chunks.
    """
    evidence_blobs: List[str] = []
    verified_urls: List[str] = []
    verified_arxiv: List[str] = []
    verified_notes: List[str] = []
    has_research_evidence = bool(retrieved_chunks)

    for idx, chunk in enumerate(retrieved_chunks or []):
        chunk_str = str(chunk or "")
        evidence_blobs.append(chunk_str)
        verified_urls.extend(_URL_RE.findall(chunk_str))
        verified_arxiv.extend(_ARXIV_RE.findall(chunk_str))
        if idx == 0:
            verified_notes.append(f"RAG retrieved {len(retrieved_chunks)} passage(s).")

    for item in tool_history or []:
        t_name = str(item.get("tool_name") or "")
        t_status = str(item.get("status") or "")
        if t_status == "success":
            summary = str(item.get("output_preview") or "")
            evidence_blobs.append(summary)
            verified_urls.extend(_URL_RE.findall(summary))
            verified_arxiv.extend(_ARXIV_RE.findall(summary))
            verified_notes.append(f"Tool '{t_name}' succeeded.")
            if t_name in ("web_search", "query_research_papers") and int(item.get("result_count") or 0) > 0:
                has_research_evidence = True

    combined = "\n".join(evidence_blobs).lower()
    return combined, verified_urls, verified_arxiv, has_research_evidence, verified_notes


def run_deterministic_checks(
    *,
    task_analysis: TaskAnalysis,
    response: str,
    selected_agent: str,
    tool_history: Optional[List[Dict[str, Any]]] = None,
    retrieved_chunks: Optional[List[str]] = None,
    rag_status: Optional[str] = None,
    resume_text: str = "",
) -> DeterministicCheckResult:
    """
    Execute programmatic checks grounded in actual graph state, tool results,
    and RAG/resume inputs—never taking unverified claims in `response` at face value.
    """
    text = str(response or "").strip()
    tool_records = list(tool_history or [])
    chunks = list(retrieved_chunks or [])
    agent = (selected_agent or "").strip().lower()

    issues: List[str] = []
    missing_sections: List[str] = []
    addressed: List[str] = []
    unaddressed: List[str] = []

    if not text:
        return DeterministicCheckResult(
            is_empty=True,
            unaddressed_requirements=[r.description for r in task_analysis.requirements],
            issues=["Agent response is empty or whitespace-only."],
            deterministic_completeness=0.0,
            deterministic_status_cap=CompletionStatus.FAILED,
        )

    lowered = text.lower()

    # Detect explicit runtime failure/timeout placeholders
    if (
        lowered.startswith("error:")
        or "exceeded the maximum execution time limit" in lowered
        or "document rejected by security policy" in lowered
    ):
        issues.append("Response reports a runtime timeout, security denial, or unhandled error.")
        return DeterministicCheckResult(
            is_empty=False,
            unaddressed_requirements=[r.description for r in task_analysis.requirements],
            issues=issues,
            deterministic_completeness=0.0,
            deterministic_status_cap=CompletionStatus.FAILED,
        )

    # 1. JSON / Schema output conformance when explicitly requested
    schema_conformance: Optional[bool] = None
    if task_analysis.expects_json_output:
        parsed = _parse_json_candidate(text)
        schema_conformance = parsed is not None
        if not schema_conformance:
            issues.append("Requested structured JSON output did not parse cleanly.")
            missing_sections.append("Valid JSON payload")

    # 2. Tool execution accounting using actual tool_history
    succeeded_tools = [t for t in tool_records if t.get("status") == "success"]
    failed_tools = [t for t in tool_records if t.get("status") == "error"]
    called_tool_names = {str(t.get("tool_name") or "") for t in tool_records}
    succeeded_names = {str(t.get("tool_name") or "") for t in succeeded_tools}

    expected_tool_called: Optional[bool] = None
    tool_execution_succeeded: Optional[bool] = None
    tool_failure_detected = bool(failed_tools)
    tool_execution_score: Optional[float] = None

    if tool_records:
        tool_execution_succeeded = len(failed_tools) == 0 and len(succeeded_tools) > 0
        tool_execution_score = round(len(succeeded_tools) / len(tool_records), 4)
        for ft in failed_tools:
            issues.append(
                f"Tool '{ft.get('tool_name', 'unknown')}' failed ({ft.get('failure_category') or 'error'})."
            )

    if task_analysis.expected_tools:
        # Consider RAG chunks acceptable evidence for local paper lookup even if query_research_papers tool wasn't invoked
        unresolved_expected: List[str] = []
        for exp_tool in task_analysis.expected_tools:
            if exp_tool in succeeded_names:
                continue
            if exp_tool == "query_research_papers" and chunks:
                continue
            if exp_tool == "web_search" and agent == "research" and chunks:
                continue
            if exp_tool in called_tool_names:
                # Called but failed
                unresolved_expected.append(exp_tool)
            else:
                unresolved_expected.append(exp_tool)

        expected_tool_called = len(unresolved_expected) == 0
        if unresolved_expected:
            if tool_execution_score is None:
                tool_execution_score = 0.0
            else:
                tool_execution_score = round(min(tool_execution_score, 0.5), 4)
            issues.append(
                f"Expected tool execution missing or unsuccessful: {', '.join(unresolved_expected)}."
            )

    # 3. Grounding, Citation & Anti-Fabrication checks
    combined_ev, verified_urls, verified_arxiv, has_ev, verified_notes = _extract_evidence_pool(
        retrieved_chunks=chunks,
        tool_history=tool_records,
    )

    citations_present: Optional[bool] = None
    unsupported_citations: List[str] = []
    has_grounded_rag: Optional[bool] = None
    rag_unavailable = str(rag_status or "").lower() in ("error", "unavailable")
    deterministic_groundedness: Optional[float] = None

    # Check inline citations/URLs/arXiv IDs against actual verified pool
    cited_urls = _URL_RE.findall(text)
    cited_arxiv = _ARXIV_RE.findall(text)
    cited_author_years = _CITATION_AUTHOR_YEAR_RE.findall(text)

    if cited_urls and not succeeded_names.intersection({"web_search"}):
        for url in cited_urls:
            if url not in verified_urls:
                unsupported_citations.append(f"URL not traced to tool/RAG output: {url[:120]}")

    for aid in cited_arxiv:
        if aid.lower() not in [x.lower() for x in verified_arxiv] and aid.lower() not in combined_ev:
            unsupported_citations.append(f"arXiv ID not verified in evidence: {aid}")

    for ay in cited_author_years:
        surname = ay.split()[0].lower()
        if combined_ev and surname not in combined_ev:
            unsupported_citations.append(f"Citation '{ay}' not found in retrieved evidence.")
        elif not combined_ev and agent == "research":
            unsupported_citations.append(f"Citation '{ay}' asserted without retrieved RAG/search evidence.")

    if rag_unavailable and not succeeded_names.intersection({"web_search"}):
        honest_disclosure = any(
            phrase in lowered
            for phrase in ("unavailable", "could not retrieve", "retrieval failed", "timed out", "temporarily unavailable", "no access")
        )
        if not honest_disclosure and (cited_author_years or cited_arxiv or "equation" in lowered or "table" in lowered):
            issues.append("RAG retrieval was unavailable, yet response appears to assert paper findings without disclosing unavailability.")
            unsupported_citations.append("Paper findings claimed during RAG outage.")

    if agent == "research":
        has_grounded_rag = bool(chunks) or bool(succeeded_names.intersection({"web_search", "query_research_papers"}))
        has_citation_markers = bool(
            cited_urls
            or cited_arxiv
            or cited_author_years
            or re.search(r"\b(section|chunk|source|passage|retrieved|table|equation)\b", lowered)
        )
        if has_ev:
            citations_present = has_citation_markers
            if not citations_present:
                issues.append("Research response lacks explicit citation/source references to retrieved passages.")
                missing_sections.append("Source or passage citations")

    # Compute deterministic groundedness only when evidence applies
    if unsupported_citations:
        issues.append(f"Detected {len(unsupported_citations)} unsupported citation/reference(s).")
        deterministic_groundedness = 0.25
    elif has_ev:
        deterministic_groundedness = 0.85 if citations_present is not False else 0.60

    # 4. Resume-specific deterministic checks
    resume_sections_present: Optional[bool] = None
    if agent == "resume":
        if not str(resume_text or "").strip():
            asked_upload = any(k in lowered for k in ("upload", "pdf", "attach", "sidebar"))
            resume_sections_present = asked_upload
            if not asked_upload:
                issues.append("No resume text was provided, yet response did not ask the user to upload their resume.")
                missing_sections.append("Upload resume prompt")
        else:
            cue_hits = sum(1 for cue in _ATS_RESUME_CUES if cue in lowered)
            resume_sections_present = cue_hits >= 2
            if not resume_sections_present:
                issues.append("Resume review lacks clear ATS, keyword, or actionable improvement coverage.")
                missing_sections.append("ATS and improvement feedback")
            if deterministic_groundedness is None:
                deterministic_groundedness = 0.80 if resume_sections_present else 0.50

    # 5. Interview-specific deterministic flow checks
    if agent == "interview":
        q_marks = text.count("?")
        if q_marks > 3:
            issues.append("Interview turn contains too many questions at once (should maintain one-question flow).")
            missing_sections.append("Single focused interview question")

    # 6. Requirement coverage checks (clause-aware, never single-word naive)
    if not task_analysis.is_ambiguous and task_analysis.requirements:
        for req in task_analysis.requirements:
            req_lower = req.description.lower()
            fulfilled = True

            if req.expected_tool and req.expected_tool not in succeeded_names:
                if not (req.expected_tool in ("query_research_papers", "web_search") and chunks):
                    fulfilled = False
            elif "compare" in req_lower:
                fulfilled = any(cue in lowered for cue in _COMPARE_CUES)
            elif "recommend" in req_lower:
                fulfilled = any(cue in lowered for cue in _RECOMMEND_CUES)
            elif "explain" in req_lower or "rationale" in req_lower:
                # Whether an explanation is semantically sound is not a deterministic
                # property. Keep this requirement out of lexical pass/fail heuristics;
                # the evidence-backed judge evaluates its content separately.
                fulfilled = True
            elif ("ask" in req_lower or "question" in req_lower) and "?" in text:
                fulfilled = True
            else:
                kws = [k for k in req.keywords if len(k) >= 4]
                if kws:
                    overlap = sum(1 for kw in kws if kw in lowered)
                    # Only treat as deterministically unaddressed on multi-step or very low lexical alignment
                    if len(text.split()) < 12 and overlap == 0:
                        fulfilled = False

            if fulfilled:
                addressed.append(req.description)
            else:
                unaddressed.append(req.description)

        total_reqs = len(task_analysis.requirements)
        det_comp = round(len(addressed) / total_reqs, 4) if total_reqs > 0 else 1.0
    else:
        det_comp = 1.0 if len(text.split()) >= 4 else 0.5
        addressed = [r.description for r in task_analysis.requirements]

    # Cap completion status conservatively based on verifiable deterministic findings
    status_cap: Optional[CompletionStatus] = None
    if unsupported_citations or unaddressed or tool_failure_detected or schema_conformance is False:
        if len(unaddressed) == len(task_analysis.requirements) and len(task_analysis.requirements) > 0:
            status_cap = CompletionStatus.FAILED
        elif expected_tool_called is False and len(task_analysis.requirements) <= 1:
            status_cap = CompletionStatus.PARTIALLY_COMPLETED
        else:
            status_cap = CompletionStatus.PARTIALLY_COMPLETED
    elif missing_sections:
        status_cap = CompletionStatus.PARTIALLY_COMPLETED

    if expected_tool_called is True and tool_records:
        verified_notes.append("All expected tool invocations executed.")

    return DeterministicCheckResult(
        is_empty=False,
        missing_sections=missing_sections,
        addressed_requirements=addressed,
        unaddressed_requirements=unaddressed,
        expected_tool_called=expected_tool_called,
        tool_execution_succeeded=tool_execution_succeeded,
        tool_failure_detected=tool_failure_detected,
        citations_present=citations_present,
        unsupported_citations=unsupported_citations,
        resume_sections_present=resume_sections_present,
        schema_conformance=schema_conformance,
        has_grounded_rag_evidence=has_grounded_rag,
        rag_unavailable=rag_unavailable,
        issues=issues,
        verified_evidence=verified_notes,
        tool_execution_score=tool_execution_score,
        deterministic_completeness=det_comp,
        deterministic_groundedness=deterministic_groundedness,
        deterministic_status_cap=status_cap,
    )


def _build_judge_prompt(
    *,
    task_analysis: TaskAnalysis,
    rubric: AgentRubric,
    response: str,
    det: DeterministicCheckResult,
    retrieved_chunks: List[str],
    tool_history: List[Dict[str, Any]],
    resume_text: str,
) -> str:
    """Build an explicit, sanitized LLM-as-a-judge prompt with no tools and no CoT request."""
    req_lines = [
        f"- [{r.priority.value}] ({r.id}) {r.description}"
        for r in task_analysis.requirements
    ] or ["- Assess alignment with original request."]

    tool_digest = [
        {
            "tool_name": t.get("tool_name"),
            "status": t.get("status"),
            "failure_category": t.get("failure_category"),
            "output_preview": _strip_private_reasoning_and_redact(t.get("output_preview"), max_len=350),
        }
        for t in (tool_history or [])[:8]
    ]

    chunk_digest = [
        _strip_private_reasoning_and_redact(c, max_len=350)
        for c in (retrieved_chunks or [])[:5]
    ]

    resume_digest = (
        f"Present ({len(resume_text)} chars). Snippet: {_strip_private_reasoning_and_redact(resume_text, max_len=500)}"
        if resume_text
        else "Not provided."
    )

    safe_request = _strip_private_reasoning_and_redact(task_analysis.original_request, max_len=1000)
    safe_response = _strip_private_reasoning_and_redact(response, max_len=2500)

    return f"""You are an independent Task Completion Evaluator auditing an AI specialist's output.
Do NOT act as the agent, do NOT invent facts or citations, and NEVER output chain-of-thought or reasoning traces.
Do not trust unsupported claims made inside the candidate response; compare strictly against the verified tool history and retrieved evidence below.
If factual correctness or evidence grounding cannot be established from the inputs, set that field to null instead of guessing or using zero.

{rubric.render_prompt_block()}

Original User Request:
{safe_request}

Task Classification: {task_analysis.task_type.value} (ambiguous={task_analysis.is_ambiguous})
Extracted Requirements:
{chr(10).join(req_lines)}

Verified Execution Evidence:
- Actual Tool Calls: {json.dumps(tool_digest, ensure_ascii=True)}
- Retrieved RAG Passages ({len(retrieved_chunks)}): {json.dumps(chunk_digest, ensure_ascii=True)}
- RAG Unavailable: {det.rag_unavailable}
- Resume Input Status: {resume_digest}
- Deterministic Findings: {json.dumps(det.issues, ensure_ascii=True)}

Candidate Specialist Response:
{safe_response}

Return ONLY a valid JSON object matching this exact schema (no markdown fences, no extra keys):
{{
  "task_completeness": <float 0.0..1.0>,
  "relevance": <float 0.0..1.0>,
  "factual_consistency": <float 0.0..1.0 or null>,
  "evidence_grounding": <float 0.0..1.0 or null>,
  "instruction_adherence": <float 0.0..1.0>,
  "overall_quality": <float 0.0..1.0>,
  "completion_assessment": "COMPLETED" | "PARTIALLY_COMPLETED" | "FAILED" | "INCONCLUSIVE",
  "addressed_requirements": ["..."],
  "missing_requirements": ["..."],
  "verified_claims": ["..."],
  "unsupported_claims": ["..."],
  "identified_issues": ["..."],
  "concise_feedback": "Specific, actionable refinement feedback (max 400 chars)."
}}"""


def _coerce_judge_response(raw_out: Any) -> LLMJudgeOutput:
    """Validate structured LLMJudgeOutput whether returned directly or as an AIMessage/dict."""
    if isinstance(raw_out, LLMJudgeOutput):
        return raw_out
    if isinstance(raw_out, dict):
        return LLMJudgeOutput.model_validate(raw_out)

    content = getattr(raw_out, "content", raw_out)
    parsed = _parse_json_candidate(str(content or ""))
    if parsed is None:
        raise ValueError("Evaluator LLM output did not contain valid JSON.")
    return LLMJudgeOutput.model_validate(parsed)


class TaskCompletionEvaluator:
    """Centralized evaluation engine combining deterministic checks and LLM-as-a-judge."""

    def __init__(self, *, judge_llm: Any = None):
        self._judge_llm = judge_llm

    def _get_judge_llm(self) -> Any:
        if self._judge_llm is not None:
            return self._judge_llm
        from agent import llm
        return llm

    def _detect_evaluator_model_name(self, judge_model: Any, cfg: EvaluationConfig) -> str:
        if cfg.evaluator_model_override:
            return cfg.evaluator_model_override
        primary = getattr(judge_model, "primary_model", judge_model)
        for attr in ("model_name", "model"):
            val = getattr(primary, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        prov = getattr(judge_model, "primary_provider", None)
        if isinstance(prov, str) and prov.strip():
            return prov.strip()
        return type(judge_model).__name__

    def run_llm_judge(
        self,
        *,
        task_analysis: TaskAnalysis,
        rubric: AgentRubric,
        response: str,
        det: DeterministicCheckResult,
        retrieved_chunks: List[str],
        tool_history: List[Dict[str, Any]],
        resume_text: str,
        cfg: EvaluationConfig,
    ) -> Tuple[Optional[LLMJudgeOutput], str, Optional[str], Optional[str]]:
        """
        Invoke independent tool-free LLM judge under bounded timeout.
        Returns `(judge_output, status, model_name, error_category)`.
        """
        judge_model = self._get_judge_llm()
        model_name = self._detect_evaluator_model_name(judge_model, cfg)
        prompt = _build_judge_prompt(
            task_analysis=task_analysis,
            rubric=rubric,
            response=response,
            det=det,
            retrieved_chunks=retrieved_chunks,
            tool_history=tool_history,
            resume_text=resume_text,
        )

        # Invoke strictly without tools; prefer un-bound prompt invocation
        def _call_judge():
            return judge_model.invoke(prompt)

        try:
            raw = run_sync_with_timeout(
                _call_judge,
                cfg.evaluator_timeout_seconds,
                operation_name="task_completion_evaluator",
            )
            parsed = _coerce_judge_response(raw)
            return parsed, "completed", model_name, None
        except (ValidationError, ValueError) as val_err:
            logger.warning(
                f"Invalid evaluator LLM output schema ({redact_sensitive_text(val_err)}).",
                extra={"failure_category": "evaluator_invalid_output"},
            )
            return None, "evaluator_error", model_name, "evaluator_invalid_output"
        except Exception as exc:
            err_cat = getattr(exc, "failure_category", None) or "evaluator_api_error"
            logger.warning(
                f"LLM evaluator execution failed gracefully ({err_cat}): {redact_sensitive_text(exc)}",
                extra={"failure_category": err_cat},
            )
            return None, "evaluator_error", model_name, err_cat

    def evaluate(
        self,
        *,
        user_input: str,
        response: str,
        selected_agent: str,
        request_id: str = "unknown",
        tool_history: Optional[List[Dict[str, Any]]] = None,
        retrieved_chunks: Optional[List[str]] = None,
        rag_status: Optional[str] = None,
        resume_text: str = "",
        refinement_attempt: int = 0,
        max_refinement_attempts: Optional[int] = None,
        previous_history: Optional[List[Dict[str, Any]]] = None,
        record_metrics: bool = True,
        force_llm_judge: Optional[bool] = None,
    ) -> EvaluationResult:
        """Execute full Phase 5 evaluation pipeline and return structured EvaluationResult."""
        start_perf = time.perf_counter()
        cfg = get_evaluation_config()
        max_refs = cfg.max_refinements if max_refinement_attempts is None else int(max_refinement_attempts)
        task_id = f"eval_{uuid.uuid4().hex[:12]}"
        agent = (selected_agent or "career").strip().lower()
        chunks = list(retrieved_chunks or [])
        tools = list(tool_history or [])
        history = list(previous_history or [])

        task_analysis = analyze_task(
            user_input,
            selected_agent=agent,
            has_resume=bool(str(resume_text or "").strip()),
            has_research_chunks=bool(chunks),
        )
        rubric = get_rubric_for_agent(agent)

        if not cfg.enabled:
            duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            return EvaluationResult(
                task_id=task_id,
                request_id=request_id,
                selected_agent=agent,
                task_type=task_analysis.task_type,
                completion_status=CompletionStatus.INCONCLUSIVE,
                score_label="evaluation_disabled",
                evaluation_summary="Task completion evaluation is disabled via configuration.",
                evaluator_status="disabled",
                evaluation_duration_ms=duration_ms,
                refinement_attempt=refinement_attempt,
                evaluation_history=history,
            )

        det = run_deterministic_checks(
            task_analysis=task_analysis,
            response=response,
            selected_agent=agent,
            tool_history=tools,
            retrieved_chunks=chunks,
            rag_status=rag_status,
            resume_text=resume_text,
        )

        # Skip LLM judge if response is empty or fatally failed deterministically
        should_run_llm = (force_llm_judge if force_llm_judge is not None else cfg.use_llm_judge) and not det.is_empty
        judge_out: Optional[LLMJudgeOutput] = None
        evaluator_status = "deterministic_only"
        evaluator_model: Optional[str] = None
        eval_err_cat: Optional[str] = None

        if should_run_llm:
            judge_out, evaluator_status, evaluator_model, eval_err_cat = self.run_llm_judge(
                task_analysis=task_analysis,
                rubric=rubric,
                response=response,
                det=det,
                retrieved_chunks=chunks,
                tool_history=tools,
                resume_text=resume_text,
                cfg=cfg,
            )

        # Synthesize scores cleanly without substituting 0.0 for missing measurements
        if judge_out is not None:
            comp_score = det.deterministic_completeness
            if comp_score is not None:
                completeness_score = round(min(comp_score, judge_out.task_completeness) if det.unaddressed_requirements else (0.3 * comp_score + 0.7 * judge_out.task_completeness), 4)
            else:
                completeness_score = round(judge_out.task_completeness, 4)

            relevance_score = round(judge_out.relevance, 4)
            correctness_score = round(judge_out.factual_consistency, 4) if judge_out.factual_consistency is not None else None

            if det.deterministic_groundedness is not None and judge_out.evidence_grounding is not None:
                groundedness_score = round(min(det.deterministic_groundedness, judge_out.evidence_grounding) if det.unsupported_citations else judge_out.evidence_grounding, 4)
            elif judge_out.evidence_grounding is not None:
                groundedness_score = round(judge_out.evidence_grounding, 4)
            else:
                groundedness_score = det.deterministic_groundedness
        else:
            completeness_score = det.deterministic_completeness
            relevance_score = None
            correctness_score = None
            groundedness_score = det.deterministic_groundedness

        tool_score = det.tool_execution_score
        overall_score = rubric.compute_weighted_overall(
            completeness=completeness_score,
            relevance=relevance_score,
            correctness=correctness_score,
            groundedness=groundedness_score,
            tool_score=tool_score,
        )

        # Correctness is only flagged verified when grounded in real tool outputs / RAG chunks without unsupported claims
        has_verifiable_basis = bool(chunks or any(t.get("status") == "success" for t in tools))
        correctness_verified = bool(
            has_verifiable_basis
            and not det.unsupported_citations
            and (judge_out is None or not judge_out.unsupported_claims)
            and correctness_score is not None
            and correctness_score >= 0.75
        )
        score_label = "verified_evidence_backed" if correctness_verified else "evaluator_estimate"

        # Merge missing requirements and issues cleanly (deduplicated, redacted)
        missing_reqs = list(
            dict.fromkeys(
                [_strip_private_reasoning_and_redact(m, 300) for m in (det.unaddressed_requirements + (judge_out.missing_requirements if judge_out else []) + det.missing_sections) if m]
            )
        )
        identified_issues = list(
            dict.fromkeys(
                [_strip_private_reasoning_and_redact(i, 300) for i in (det.issues + det.unsupported_citations + (judge_out.identified_issues if judge_out else []) + (judge_out.unsupported_claims if judge_out else [])) if i]
            )
        )
        if eval_err_cat:
            identified_issues.append(f"Evaluator notice: fallback to deterministic checks ({eval_err_cat}).")

        # Determine completion status conservatively
        if det.is_empty:
            final_status = CompletionStatus.FAILED
        elif task_analysis.is_ambiguous and not identified_issues:
            final_status = CompletionStatus.INCONCLUSIVE
        elif judge_out is not None:
            final_status = judge_out.completion_assessment
            if det.deterministic_status_cap is not None:
                order = {
                    CompletionStatus.FAILED: 0,
                    CompletionStatus.PARTIALLY_COMPLETED: 1,
                    CompletionStatus.INCONCLUSIVE: 2,
                    CompletionStatus.COMPLETED: 3,
                }
                if order[det.deterministic_status_cap] < order.get(final_status, 3):
                    final_status = det.deterministic_status_cap
            # Score floor check
            if final_status == CompletionStatus.COMPLETED and overall_score is not None and overall_score < rubric.pass_threshold:
                final_status = CompletionStatus.PARTIALLY_COMPLETED
        else:
            if det.deterministic_status_cap == CompletionStatus.FAILED:
                final_status = CompletionStatus.FAILED
            elif evaluator_status == "evaluator_error" and not det.verified_evidence and det.deterministic_status_cap is None:
                final_status = CompletionStatus.INCONCLUSIVE
            elif det.deterministic_status_cap is not None:
                final_status = det.deterministic_status_cap
            elif (completeness_score or 0.0) >= 0.8 and not identified_issues:
                final_status = CompletionStatus.COMPLETED
            else:
                final_status = CompletionStatus.INCONCLUSIVE

        # Bounded refinement trigger decision
        needs_refinement = (
            final_status in (CompletionStatus.FAILED, CompletionStatus.PARTIALLY_COMPLETED)
            and refinement_attempt < max_refs
            and not task_analysis.is_ambiguous
            and not (det.rag_unavailable and not tools)
        )

        # Build concise sanitized summary (no CoT, no secrets)
        if judge_out is not None and judge_out.concise_feedback:
            raw_summary = judge_out.concise_feedback
        elif identified_issues:
            raw_summary = "; ".join(identified_issues[:3])
        elif final_status == CompletionStatus.COMPLETED:
            raw_summary = "All identified task requirements were addressed cleanly."
        else:
            raw_summary = f"Task evaluation finished with status {final_status.value}."

        summary = _strip_private_reasoning_and_redact(raw_summary, max_len=1000)

        evidence_payload: Dict[str, Any] = {
            "requirements": [
                {
                    "id": r.id,
                    "description": r.description,
                    "priority": r.priority.value,
                    "expected_tool": r.expected_tool,
                }
                for r in task_analysis.requirements
            ],
            "tool_calls_count": len(tools),
            "tools_succeeded": [t.get("tool_name") for t in tools if t.get("status") == "success"],
            "tools_failed": [t.get("tool_name") for t in tools if t.get("status") == "error"],
            "rag_chunks_count": len(chunks),
            "rag_status": rag_status,
            "verified_evidence": det.verified_evidence,
            "unsupported_citations": det.unsupported_citations,
            "verified_claims": judge_out.verified_claims[:5] if judge_out else [],
            "unsupported_claims": judge_out.unsupported_claims[:5] if judge_out else [],
        }

        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        attempt_snapshot = {
            "attempt": refinement_attempt,
            "completion_status": final_status.value,
            "overall_score": overall_score,
            "completeness_score": completeness_score,
            "missing_requirements": missing_reqs,
        }
        updated_history = history + [attempt_snapshot]

        result = EvaluationResult(
            task_id=task_id,
            request_id=request_id,
            selected_agent=agent,
            task_type=task_analysis.task_type,
            completion_status=final_status,
            completeness_score=completeness_score,
            relevance_score=relevance_score,
            correctness_score=correctness_score,
            groundedness_score=groundedness_score,
            tool_execution_score=tool_score,
            overall_score=overall_score,
            score_label=score_label,
            correctness_verified=correctness_verified,
            missing_requirements=missing_reqs,
            identified_issues=identified_issues,
            evidence=evidence_payload,
            refinement_required=needs_refinement,
            evaluation_summary=summary,
            evaluator_model=evaluator_model,
            evaluator_status=evaluator_status,
            evaluation_duration_ms=duration_ms,
            refinement_attempt=refinement_attempt,
            evaluation_history=updated_history,
        )

        if record_metrics:
            improved: Optional[bool] = None
            if refinement_attempt > 0 and history:
                prev_status = history[-1].get("completion_status")
                prev_score = history[-1].get("overall_score") or 0.0
                improved = (
                    (final_status == CompletionStatus.COMPLETED and prev_status != CompletionStatus.COMPLETED.value)
                    or ((overall_score or 0.0) > float(prev_score))
                )
            evaluation_metrics.record(result, refinement_improved=improved)

        trace_ctx = get_current_trace_context()
        if trace_ctx is not None and hasattr(trace_ctx, "record_evaluation"):
            trace_ctx.record_evaluation(result, is_final=not needs_refinement)

        return result


task_evaluator = TaskCompletionEvaluator()
