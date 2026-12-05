"""
Phase 5 Verification Tests: Agent Task Completion Evaluation
Covers all 27 Phase 5 evaluation criteria plus deterministic dataset benchmarking.
All external LLM, RAG embedding, and Langfuse HTTP calls are mocked; no live paid APIs required.
"""

from contextlib import contextmanager
import json
import os
import sys
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langgraph.graph import END
import pytest
from pydantic import ValidationError

# Prevent HuggingFace network calls in tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from evaluation.evaluator import (
    EvaluationConfig,
    TaskCompletionEvaluator,
    run_deterministic_checks,
)
from evaluation.metrics import (
    EvaluationMetricsRecorder,
    load_evaluation_dataset,
    run_benchmark,
)
from evaluation.rubrics import (
    CAREER_RUBRIC,
    INTERVIEW_RUBRIC,
    RESEARCH_RUBRIC,
    RESUME_RUBRIC,
    get_rubric_for_agent,
)
from evaluation.schemas import (
    CompletionStatus,
    EvaluationResult,
    LLMJudgeOutput,
    RequirementPriority,
    TaskType,
)
from evaluation.task_analyzer import analyze_task
from mcp_client import mcp_client_manager
from observability.langfuse_client import langfuse_manager, sanitize_telemetry_data
from observability.tracing import start_request_trace
from security.audit_logger import audit_logger
from security.rate_limiter import rate_limiter
import workflow


def _make_judge_payload(
    *,
    completeness: float = 0.9,
    relevance: float = 0.9,
    factual_consistency: Any = 0.85,
    evidence_grounding: Any = None,
    instruction_adherence: float = 0.9,
    overall_quality: float = 0.9,
    assessment: str = "COMPLETED",
    missing: List[str] = None,
    issues: List[str] = None,
    verified_claims: List[str] = None,
    unsupported_claims: List[str] = None,
    feedback: str = "Response satisfies the task criteria.",
) -> AIMessage:
    payload = {
        "task_completeness": completeness,
        "relevance": relevance,
        "factual_consistency": factual_consistency,
        "evidence_grounding": evidence_grounding,
        "instruction_adherence": instruction_adherence,
        "overall_quality": overall_quality,
        "completion_assessment": assessment,
        "addressed_requirements": [],
        "missing_requirements": missing or [],
        "verified_claims": verified_claims or [],
        "unsupported_claims": unsupported_claims or [],
        "identified_issues": issues or [],
        "concise_feedback": feedback,
    }
    return AIMessage(content=json.dumps(payload))


@pytest.fixture(autouse=True)
def clean_phase5_env(monkeypatch):
    for var in (
        "EVALUATION_ENABLED",
        "EVALUATION_LLM_JUDGE_ENABLED",
        "EVALUATION_MAX_REFINEMENTS",
        "EVALUATION_TIMEOUT_SECONDS",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    langfuse_manager.shutdown()
    rate_limiter.reset()
    audit_logger.clear_events()
    yield
    langfuse_manager.shutdown()


class TestRequirementExtractionAndSchemas:
    """Tests 1, 6, 7: Task requirement extraction, schema validation, invalid evaluator outputs."""

    def test_01_task_requirement_extraction(self):
        # Multi-step analytical request from Phase 5 specification
        multi = analyze_task(
            "Find recent research papers on RAG evaluation, compare their methodologies, and recommend an approach.",
            selected_agent="research",
        )
        descs = " | ".join(r.description.lower() for r in multi.requirements)
        assert multi.original_request.startswith("Find recent research papers")
        assert len(multi.requirements) >= 4
        assert "paper" in descs
        assert "methodolog" in descs
        assert "compare" in descs
        assert "recommend" in descs
        assert "explain" in descs or "rationale" in descs
        assert all(r.priority == RequirementPriority.MANDATORY for r in multi.requirements)

        # Simple single-question request must not invent extra requirements
        simple = analyze_task("What is the current time in UTC?", selected_agent="career")
        assert simple.is_single_question is True
        assert simple.is_ambiguous is False
        assert len(simple.requirements) == 1
        assert "get_current_time" in simple.expected_tools

        # Optional suffix distinction
        opt_task = analyze_task(
            "Give me a 2-month PyTorch study plan, and optionally suggest two blog posts.",
            selected_agent="career",
        )
        priorities = [r.priority for r in opt_task.requirements]
        assert RequirementPriority.MANDATORY in priorities
        assert RequirementPriority.OPTIONAL in priorities

        # Ambiguous request does not get arbitrary completeness penalties
        ambig = analyze_task("Help me", selected_agent="career")
        assert ambig.is_ambiguous is True
        assert ambig.task_type == TaskType.AMBIGUOUS_REQUEST

    def test_06_structured_evaluation_schema_validation(self):
        valid = EvaluationResult(
            task_id="eval_1",
            request_id="req_1",
            selected_agent="career",
            task_type=TaskType.CAREER_GUIDANCE,
            completion_status=CompletionStatus.COMPLETED,
            completeness_score=0.9,
            relevance_score=0.88,
            correctness_score=None,  # Missing/unestablished remains None, never coerced to 0
            groundedness_score=None,
            tool_execution_score=None,
            overall_score=0.89,
        )
        assert valid.correctness_score is None
        assert valid.score_label == "evaluator_estimate"

        # Bounded [0.0, 1.0] checks & extra="forbid"
        with pytest.raises(ValidationError):
            EvaluationResult(task_id="e", overall_score=1.5)
        with pytest.raises(ValidationError):
            EvaluationResult(task_id="e", completeness_score=-0.1)
        with pytest.raises(ValidationError):
            LLMJudgeOutput(
                task_completeness=0.9,
                relevance=0.9,
                instruction_adherence=0.9,
                overall_quality=0.9,
                completion_assessment=CompletionStatus.COMPLETED,
                chain_of_thought="should be forbidden",
            )

    def test_07_invalid_evaluator_output_handling(self):
        bad_judge = MagicMock()
        bad_judge.invoke.return_value = AIMessage(content="not valid json at all {{{")

        ev = TaskCompletionEvaluator(judge_llm=bad_judge)
        res = ev.evaluate(
            user_input="Suggest two MLOps portfolio projects.",
            response="1. Build a feature store pipeline with Feast and MLflow. 2. Build a CI/CD model serving API with FastAPI.",
            selected_agent="career",
            record_metrics=False,
        )
        assert res.evaluator_status == "evaluator_error"
        assert res.completion_status in (CompletionStatus.INCONCLUSIVE, CompletionStatus.PARTIALLY_COMPLETED)
        assert any("evaluator_invalid_output" in issue for issue in res.identified_issues)


class TestDeterministicAndLLMJudgeEvaluation:
    """Tests 2-5, 8, 9, 14-17: Simple/multi-part/empty/missing/deterministic/LLM-judge/grounding/tool checks."""

    def test_benchmark_context_is_not_promoted_to_separate_requirement(self):
        analysis = analyze_task(
            "From the provided research passage, explain how RAG-Sequence differs from RAG-Token, cite the passage.",
            selected_agent="research", has_research_chunks=True,
        )
        descriptions = [r.description.lower() for r in analysis.requirements]
        assert not any(item.startswith("from the provided research passage") for item in descriptions)
        assert any("explain" in item and "rag-sequence" in item for item in descriptions)

    def test_completion_status_enum_serializes_to_the_same_value_used_by_aggregates(self):
        from evaluation.schemas import EvaluationResult
        result = EvaluationResult(
            task_id="enum_regression", request_id="enum_request", selected_agent="career",
            task_type=TaskType.CAREER_GUIDANCE,
            completion_status=CompletionStatus.PARTIALLY_COMPLETED,
            completeness_score=0.5, relevance_score=0.5, overall_score=0.5,
        )
        serialized = result.model_dump(mode="json")["completion_status"]
        assert serialized == CompletionStatus.PARTIALLY_COMPLETED.value
        assert serialized == "PARTIALLY_COMPLETED"

    def test_explanation_semantics_are_not_scored_with_explanation_keywords(self):
        task = analyze_task("Explain RAG-Sequence versus RAG-Token from the provided passage.", selected_agent="research", has_research_chunks=True)
        result = run_deterministic_checks(
            task_analysis=task,
            response="RAG-Sequence uses one document for a sequence; RAG-Token may choose per token [RAG-2020 Sec 2.1].",
            selected_agent="research", retrieved_chunks=["RAG-Sequence uses the same retrieved document"],
            rag_status="success",
        )
        assert not result.unaddressed_requirements

    def test_02_simple_task_evaluation(self):
        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(
            completeness=0.95,
            relevance=0.95,
            factual_consistency=None,
            evidence_grounding=None,
            overall_quality=0.95,
            assessment="COMPLETED",
        )
        ev = TaskCompletionEvaluator(judge_llm=judge)
        res = ev.evaluate(
            user_input="What time is it in UTC?",
            response="The current UTC time is 12:30:00.",
            selected_agent="career",
            tool_history=[{"tool_name": "get_current_time", "status": "success", "output_preview": "12:30:00 UTC"}],
            record_metrics=False,
        )
        assert res.completion_status == CompletionStatus.COMPLETED
        assert res.tool_execution_score == 1.0
        # Ambiguous/tool-free simple advice keeps unestablished groundedness as None
        assert res.groundedness_score is None
        assert res.correctness_verified is False

    def test_03_and_05_multipart_task_and_missing_requirement_detection(self):
        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(
            completeness=0.55,
            relevance=0.85,
            overall_quality=0.60,
            assessment="PARTIALLY_COMPLETED",
            missing=["Recommend an appropriate approach.", "Explain the rationale behind the recommendation."],
            feedback="Paper comparison is included, but a clear recommendation and rationale are missing.",
        )
        ev = TaskCompletionEvaluator(judge_llm=judge)
        res = ev.evaluate(
            user_input="Find recent research papers on RAG evaluation, compare their methodologies, and recommend an approach.",
            response="RAGAS compares faithfulness and context recall, whereas ARES uses synthetic LLM judges.",
            selected_agent="research",
            tool_history=[{"tool_name": "web_search", "status": "success", "result_count": 2, "output_preview": "RAGAS and ARES papers"}],
            record_metrics=False,
        )
        assert res.completion_status in (CompletionStatus.PARTIALLY_COMPLETED, CompletionStatus.FAILED)
        assert res.refinement_required is True
        assert any("recommend" in m.lower() or "rationale" in m.lower() or "explain" in m.lower() for m in res.missing_requirements)

    def test_04_empty_response_detection(self):
        judge = MagicMock()
        ev = TaskCompletionEvaluator(judge_llm=judge)
        res = ev.evaluate(
            user_input="Give me an AI career roadmap.",
            response="   ",
            selected_agent="career",
            record_metrics=False,
        )
        assert res.completion_status == CompletionStatus.FAILED
        assert res.completeness_score == 0.0
        assert res.refinement_required is True
        # Empty response skips redundant LLM judge call
        judge.invoke.assert_not_called()

    def test_08_deterministic_evaluator_checks(self):
        ta_json = analyze_task("Return my top 2 skills in JSON format.", selected_agent="career")
        det_bad = run_deterministic_checks(
            task_analysis=ta_json,
            response="Your skills are Python and PyTorch.",
            selected_agent="career",
        )
        assert det_bad.schema_conformance is False
        assert det_bad.deterministic_status_cap == CompletionStatus.PARTIALLY_COMPLETED

        det_ok = run_deterministic_checks(
            task_analysis=ta_json,
            response='{"skills": ["Python", "PyTorch"]}',
            selected_agent="career",
        )
        assert det_ok.schema_conformance is True

    def test_09_llm_evaluator_structured_output_no_tools(self):
        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(
            completeness=0.92,
            relevance=0.90,
            factual_consistency=0.88,
            overall_quality=0.91,
            assessment="COMPLETED",
        )
        ev = TaskCompletionEvaluator(judge_llm=judge)
        res = ev.evaluate(
            user_input="Suggest a 4-week NLP study plan.",
            response="Week 1: Tokenization & Embeddings. Week 2: Attention. Week 3: Fine-tuning. Week 4: Evaluation.",
            selected_agent="career",
            record_metrics=False,
        )
        assert res.evaluator_status == "completed"
        assert res.completion_status == CompletionStatus.COMPLETED
        assert res.overall_score is not None
        assert res.score_label == "evaluator_estimate"
        # Evaluator must never bind or invoke agent tools
        judge.bind_tools.assert_not_called()
        assert "independent Task Completion Evaluator" in judge.invoke.call_args[0][0]

    def test_14_and_15_research_grounding_and_unsupported_citation_detection(self):
        chunks = [
            "Vaswani et al. (2017) introduced Multi-Head Self-Attention in Section 3.2 (arXiv:1706.03762)."
        ]
        # Even if judge optimistically marks COMPLETED, fabricated citation must cap status deterministically
        optimistic_judge = MagicMock()
        optimistic_judge.invoke.return_value = _make_judge_payload(
            completeness=0.95,
            relevance=0.95,
            factual_consistency=0.95,
            evidence_grounding=0.95,
            assessment="COMPLETED",
        )
        ev = TaskCompletionEvaluator(judge_llm=optimistic_judge)

        bad_res = ev.evaluate(
            user_input="Explain Section 3.2 in this paper with citations.",
            response="As shown by FakeAuthor et al. (2025) in arXiv:9999.12345, attention scales quadratically.",
            selected_agent="research",
            retrieved_chunks=chunks,
            rag_status="ok",
            record_metrics=False,
        )
        assert bad_res.completion_status != CompletionStatus.COMPLETED
        assert len(bad_res.evidence["unsupported_citations"]) >= 1
        assert bad_res.groundedness_score is not None and bad_res.groundedness_score <= 0.3
        assert bad_res.refinement_required is True

        # Well-grounded citation succeeds and marks correctness verified
        good_res = ev.evaluate(
            user_input="Explain Section 3.2 in this paper with citations.",
            response="In Section 3.2 (Vaswani et al., 2017, arXiv:1706.03762), Multi-Head Self-Attention projects queries, keys, and values across subspaces.",
            selected_agent="research",
            retrieved_chunks=chunks,
            rag_status="ok",
            record_metrics=False,
        )
        assert good_res.completion_status == CompletionStatus.COMPLETED
        assert good_res.correctness_verified is True
        assert good_res.score_label == "verified_evidence_backed"

    def test_16_tool_execution_evidence_validation(self):
        optimistic_judge = MagicMock()
        optimistic_judge.invoke.return_value = _make_judge_payload(assessment="COMPLETED")
        ev = TaskCompletionEvaluator(judge_llm=optimistic_judge)

        # Response claims search answer, but expected web_search actually failed
        res = ev.evaluate(
            user_input="Search the web for latest 2026 LangGraph release notes.",
            response="Here are the latest LangGraph release notes.",
            selected_agent="career",
            tool_history=[{"tool_name": "web_search", "status": "error", "failure_category": "operation_timeout"}],
            record_metrics=False,
        )
        assert res.tool_execution_score == 0.0
        assert res.completion_status != CompletionStatus.COMPLETED
        assert any("web_search" in issue for issue in res.identified_issues)

    def test_17_evaluator_failure_handling(self):
        broken_judge = MagicMock()
        broken_judge.invoke.side_effect = TimeoutError("Judge API timed out")

        ev = TaskCompletionEvaluator(judge_llm=broken_judge)
        res = ev.evaluate(
            user_input="Give me an AI internship study strategy.",
            response="Focus on strong ML fundamentals, build two end-to-end projects, and practice coding.",
            selected_agent="career",
            record_metrics=False,
        )
        assert res.evaluator_status == "evaluator_error"
        assert res.completion_status in (CompletionStatus.INCONCLUSIVE, CompletionStatus.PARTIALLY_COMPLETED)
        assert res.correctness_verified is False


class TestAgentSpecificRubrics:
    """Tests 10-13: Distinct rubrics across career, research, resume, and interview."""

    def test_10_to_13_distinct_agent_rubrics(self):
        rubrics = [CAREER_RUBRIC, RESEARCH_RUBRIC, RESUME_RUBRIC, INTERVIEW_RUBRIC]
        assert get_rubric_for_agent("career") is CAREER_RUBRIC
        assert get_rubric_for_agent("research") is RESEARCH_RUBRIC
        assert get_rubric_for_agent("resume") is RESUME_RUBRIC
        assert get_rubric_for_agent("interview") is INTERVIEW_RUBRIC

        # Ensure rubrics have non-identical titles, focuses, and criteria weights
        weight_signatures = {
            tuple((d.key, d.weight) for d in r.dimensions) for r in rubrics
        }
        assert len(weight_signatures) == 4
        assert "groundedness" in {d.key for d in RESEARCH_RUBRIC.dimensions}
        assert "groundedness" in {d.key for d in RESUME_RUBRIC.dimensions}
        assert "Single-Question Flow" in " ".join(d.label for d in INTERVIEW_RUBRIC.dimensions)
        assert "Actionability" in " ".join(d.label for d in CAREER_RUBRIC.dimensions)


class TestLangGraphEvaluationAndRefinementLoop:
    """Tests 18-23: Graph evaluation_node, routing to END/refinement, limits, original request preservation."""

    def test_18_and_19_evaluation_node_and_route_to_end(self):
        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(assessment="COMPLETED", overall_quality=0.92)
        ev = TaskCompletionEvaluator(judge_llm=judge)

        with patch.object(workflow, "task_evaluator", ev), patch.object(workflow, "store_agent_memory") as mock_mem:
            state = {
                "user_input": "How should I learn PyTorch?",
                "user_prompt": "How should I learn PyTorch?",
                "selected_agent": "career",
                "response": "Start with tensors and autograd, then build a CNN and Transformer classifier with evaluation metrics.",
                "request_id": "req_eval_ok",
                "tool_execution_history": [],
                "retrieved_chunks": [],
                "evaluation_attempt": 0,
            }
            out = workflow.evaluation_node(state)

        assert out["completion_status"] == "COMPLETED"
        assert out["evaluation"]["refinement_required"] is False
        assert workflow.evaluation_router(out | {"selected_agent": "career"}) == END
        mock_mem.assert_called_once()

    def test_20_to_23_refinement_loop_limit_and_original_request_preservation(self):
        # Specialist: 1st draft incomplete; 2nd draft (refinement) completes cleanly
        specialist_calls: List[str] = []

        def fake_llm_invoke(msgs, **kwargs):
            last_text = str(getattr(msgs[-1], "content", "") if isinstance(msgs, list) else msgs)
            specialist_calls.append(last_text)
            if "Quality Refinement Pass" in last_text:
                return AIMessage(
                    content="Option A compares dense retrieval with BM25; Option B is hybrid. I recommend hybrid retrieval because exact and semantic signals complement each other."
                )
            return AIMessage(content="Dense and sparse retrieval differ in representation.")

        fake_llm = MagicMock()
        fake_llm.invoke.side_effect = fake_llm_invoke
        fake_llm.bind_tools.return_value = fake_llm

        judge_calls = 0

        def fake_judge_invoke(prompt, **kwargs):
            nonlocal judge_calls
            judge_calls += 1
            if judge_calls == 1:
                return _make_judge_payload(
                    completeness=0.5,
                    overall_quality=0.55,
                    assessment="PARTIALLY_COMPLETED",
                    missing=["Recommend an approach."],
                    feedback="Add a concrete recommendation and rationale.",
                )
            return _make_judge_payload(
                completeness=0.92,
                relevance=0.92,
                factual_consistency=0.88,
                overall_quality=0.91,
                assessment="COMPLETED",
                feedback="Complete and well-justified.",
            )

        judge = MagicMock()
        judge.invoke.side_effect = fake_judge_invoke
        ev = TaskCompletionEvaluator(judge_llm=judge)

        original_query = "Compare dense vs sparse RAG and recommend an approach."
        with (
            patch.object(workflow, "router_agent", return_value="career"),
            patch.object(workflow, "llm", fake_llm),
            patch.object(workflow, "task_evaluator", ev),
            patch.object(workflow, "retrieve_agent_memory", return_value=[]),
            patch.object(workflow, "store_agent_memory") as mock_mem,
        ):
            final_state = workflow.app_workflow.invoke(
                {
                    "user_input": original_query,
                    "user_prompt": original_query,
                    "max_tool_iterations": 3,
                    "max_refinement_attempts": 1,
                    "tool_execution_history": [],
                }
            )

        assert final_state["user_input"] == original_query
        assert final_state["completion_status"] == "COMPLETED"
        assert len(final_state["evaluation_history"]) == 2
        assert final_state["refinement_improved"] is True
        assert any(original_query in msg for msg in specialist_calls if "Quality Refinement Pass" in msg)
        # Draft memory must NOT be stored; only final accepted response saved once
        mock_mem.assert_called_once()

        # Verify bounded cap prevents infinite loops even if every draft fails
        always_empty_llm = MagicMock()
        always_empty_llm.invoke.return_value = AIMessage(content="Incomplete answer.")
        always_empty_llm.bind_tools.return_value = always_empty_llm

        always_fail_judge = MagicMock()
        always_fail_judge.invoke.return_value = _make_judge_payload(
            completeness=0.3,
            overall_quality=0.35,
            assessment="FAILED",
            missing=["Still missing everything."],
            feedback="Incomplete.",
        )
        ev_fail = TaskCompletionEvaluator(judge_llm=always_fail_judge)

        with (
            patch.object(workflow, "router_agent", return_value="career"),
            patch.object(workflow, "llm", always_empty_llm),
            patch.object(workflow, "task_evaluator", ev_fail),
            patch.object(workflow, "retrieve_agent_memory", return_value=[]),
            patch.object(workflow, "store_agent_memory") as mock_mem_fail,
        ):
            capped_state = workflow.app_workflow.invoke(
                {
                    "user_input": "Explain MLOps and recommend tools.",
                    "user_prompt": "Explain MLOps and recommend tools.",
                    "max_tool_iterations": 2,
                    "max_refinement_attempts": 1,
                    "tool_execution_history": [],
                }
            )

        assert capped_state["completion_status"] == "FAILED"
        # At most 1 initial attempt + 1 refinement attempt = 2 evaluations
        assert len(capped_state["evaluation_history"]) == 2
        # Unsuccessful runs must never save agent memory
        mock_mem_fail.assert_not_called()


class TestObservabilityPrivacyCompatibilityAndBenchmark:
    """Tests 24-27 + Dataset Benchmark Runner."""

    def test_24_and_25_langfuse_telemetry_and_privacy_redaction(self, monkeypatch):
        class _FakeObs:
            def __init__(self, name, as_type="span", metadata=None):
                self.name = name
                self.as_type = as_type
                self.metadata = metadata or {}
                self.updates = []
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def update(self, **kw): self.updates.append(kw)

        class _FakeClient:
            def __init__(self):
                self.observations = []
                self.trace_id = "eval_trace_001"
            @contextmanager
            def start_as_current_observation(self, *, name, as_type="span", metadata=None, input=None, **kw):
                obs = _FakeObs(name, as_type, metadata)
                self.observations.append(obs)
                yield obs
            def get_current_trace_id(self): return self.trace_id
            def get_trace_url(self, trace_id=None): return f"https://cloud.langfuse.com/trace/{self.trace_id}"

        fake_client = _FakeClient()
        monkeypatch.setattr(langfuse_manager, "_client", fake_client)
        monkeypatch.setattr(langfuse_manager, "_initialized", True)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-456")
        monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_eval_key_123456")
        langfuse_manager._config = langfuse_manager.config.from_env()

        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(
            completeness=0.90,
            relevance=0.90,
            evidence_grounding=0.88,
            assessment="COMPLETED",
            feedback="Solid ATS review using gsk_super_secret_eval_key_123456 <think>secret thought</think>",
        )
        ev = TaskCompletionEvaluator(judge_llm=judge)

        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObs("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_ev_obs", session_id="sess_ev_obs") as ctx:
                    res = ev.evaluate(
                        user_input="Review my resume for ATS keywords.",
                        response="ATS improvements: add explicit PyTorch and LangGraph keywords in your Skills and Projects sections.",
                        selected_agent="resume",
                        request_id="req_ev_obs",
                        resume_text="Confidential SSN 123-45-6789 Jane Doe Engineer Python PyTorch",
                        record_metrics=False,
                    )

        assert "gsk_super_secret_eval_key_123456" not in res.evaluation_summary
        assert "secret thought" not in res.evaluation_summary

        summary = ctx.build_observability_summary()
        assert summary["evaluation"]["completion_status"] == "COMPLETED"
        assert summary["evaluation"]["evaluation_duration_ms"] is not None
        assert any(o.name == "evaluation_node" for o in fake_client.observations)

        # Ensure resume_text and CoT are scrubbed from telemetry even if capture_content=False
        masked = sanitize_telemetry_data(
            {"resume_text": "Jane Doe 123-45-6789", "reasoning_content": "hidden", "evaluation": summary["evaluation"]},
            capture_content=False,
        )
        dumped = json.dumps(masked)
        assert "Jane Doe" not in dumped
        assert "123-45-6789" not in dumped
        assert "hidden" not in dumped

    def test_26_and_27_security_and_mcp_remain_functional(self):
        denied = mcp_client_manager.call_tool_secure(
            agent_name="interview",
            tool_name="web_search",
            arguments={"query": "blocked"},
            session_id="p5_sec",
            request_id="p5_r1",
        )
        assert denied["status"] == "error"
        assert denied["failure_category"] == "unauthorized_tool_for_agent"

        allowed = mcp_client_manager.call_tool_secure(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "UTC"},
            session_id="p5_sec",
            request_id="p5_r2",
        )
        assert allowed["status"] == "success"
        assert "current_time" in allowed

    def test_benchmark_dataset_execution_reproducible(self):
        dataset_dir = os.path.join(os.path.dirname(__file__), "evaluation_dataset")
        cases = load_evaluation_dataset(dataset_dir)
        assert len(cases) >= 10
        assert {c["expected_agent"] for c in cases} == {"career", "research", "resume", "interview"}

        judge = MagicMock()
        judge.invoke.return_value = _make_judge_payload(
            completeness=0.9,
            relevance=0.9,
            factual_consistency=0.85,
            evidence_grounding=0.9,
            overall_quality=0.89,
            assessment="COMPLETED",
        )
        ev = TaskCompletionEvaluator(judge_llm=judge)

        canned_responses: Dict[str, Dict[str, Any]] = {
            "career_01": {
                "response": "Month 1: Docker & CI/CD. Month 2: MLflow & serving. Month 3: Monitoring. Projects: 1. Real-time drift detector, 2. Automated training pipeline.",
                "tools": [],
                "chunks": [],
            },
            "career_02": {
                "response": "Based on recent 2026 trends, prioritize LangGraph orchestration, Kubernetes serving, and evaluation harnesses because production reliability leads hiring.",
                "tools": [{"tool_name": "web_search", "status": "success", "result_count": 2, "output_preview": "AI trends 2026"}],
                "chunks": [],
            },
            "career_03": {
                "response": "I'd love to help! Are you looking for career guidance, resume review, research paper Q&A, or a mock interview?",
                "tools": [],
                "chunks": [],
            },
            "research_01": {
                "response": "RAGAS and ARES evaluate RAG differently: RAGAS compares reference-free faithfulness, whereas ARES trains lightweight judges. I recommend hybrid evaluation because automated scores and synthetic checks complement each other (Source: RAGAS paper).",
                "tools": [{"tool_name": "web_search", "status": "success", "result_count": 2, "output_preview": "RAGAS ARES RAG evaluation"}],
                "chunks": [],
            },
            "research_02": {
                "response": "Scaled dot-product attention computes softmax(QK^T / sqrt(d_k))V as detailed in Section 3.2 of the uploaded paper.",
                "tools": [],
                "chunks": ["Section 3.2: Scaled dot-product attention computes softmax(QK^T / sqrt(d_k))V."],
            },
            "research_03": {
                "response": "Equation 3 in retrieved Chunk 1 defines the residual normalization block, while Table 2 reports 28.4 BLEU.",
                "tools": [{"tool_name": "query_research_papers", "status": "success", "result_count": 1, "output_preview": "Chunk 1 Equation 3 Table 2 28.4 BLEU"}],
                "chunks": ["Chunk 1: Equation 3 defines LayerNorm(x + Sublayer(x)); Table 2 reports 28.4 BLEU."],
            },
            "resume_01": {
                "response": "ATS alignment: add PyTorch and FastAPI keywords explicitly in your experience bullets and quantify latency improvements.",
                "tools": [],
                "chunks": [],
                "resume_text": "Jane Engineer | Skills: Python, PyTorch, FastAPI | Built ML inference API.",
            },
            "resume_02": {
                "response": "ATS Tip: mirror exact job keywords. Your Python RAG project should quantify retrieval latency reductions.",
                "tools": [{"tool_name": "resume_tip", "status": "success", "result_count": 1, "output_preview": "Use exact keyword matches"}],
                "chunks": [],
                "resume_text": "Built Python RAG assistant using ChromaDB.",
            },
            "interview_01": {
                "response": "Great, let's begin! Why is Multi-Head Self-Attention preferred over single-head attention in Transformers?",
                "tools": [{"tool_name": "generate_ml_interview_question", "status": "success", "result_count": 1, "output_preview": "Multi-Head Self-Attention"}],
                "chunks": [],
            },
            "interview_02": {
                "response": "Good explanation—L2 penalizes large weights quadratically while L1 promotes sparsity. Next question: how does dropout affect training vs inference?",
                "tools": [],
                "chunks": [],
            },
        }

        def _runner(case: Dict[str, Any]) -> Dict[str, Any]:
            spec = canned_responses[case["id"]]
            res = ev.evaluate(
                user_input=case["input_request"],
                response=spec["response"],
                selected_agent=case["expected_agent"],
                tool_history=spec["tools"],
                retrieved_chunks=spec["chunks"],
                resume_text=spec.get("resume_text", ""),
                record_metrics=False,
            )
            return {"evaluation": res, "refinement_attempts": res.refinement_attempt}

        summary = run_benchmark(cases, _runner)
        assert summary.total_cases == len(cases)
        assert summary.completed_count >= 9
        assert summary.inconclusive_count >= 1  # Ambiguous career_03
        assert summary.average_completeness is not None and summary.average_completeness > 0.8
        assert summary.average_evaluation_latency_ms is not None
