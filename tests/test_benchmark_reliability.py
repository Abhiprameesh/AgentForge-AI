"""Offline regressions for benchmark judge, routing, and resource safety."""
import time

import pytest
from langchain_core.messages import AIMessage

from benchmarks.evaluators import (
    BenchmarkJudgeOutput,
    IndependentBenchmarkEvaluator,
    _benchmark_task_analysis,
    validate_judge_evidence,
)
from benchmarks.metrics import DEFAULT_DATASETS_DIR, load_benchmark_dataset
from benchmarks.model_config import ModelBenchmarkSpec
from benchmarks.resources import ResourceSampler, preflight_memory_safety
from benchmarks.runner import BenchmarkRunner
from agents.router_agent import select_specialist


@pytest.fixture(scope="module")
def cases_by_id():
    cases, _ = load_benchmark_dataset(DEFAULT_DATASETS_DIR)
    return {case.case_id: case for case in cases}


def _judge_output(case, assessments, *, quality=None):
    coverage = sum(item["status"] == "satisfied" for item in assessments) / len(assessments)
    return BenchmarkJudgeOutput(
        requirement_coverage=coverage,
        relevance=coverage,
        correctness_assessment=None,
        groundedness=None,
        overall_quality=coverage if quality is None else quality,
        missing_requirements=[item["requirement"] for item in assessments if item["status"] != "satisfied"],
        unsupported_claims=[],
        explanation="Assessment tied to direct evidence.",
        requirement_assessments=assessments,
    )


def test_requirement_tool_dependency_is_authored_not_inferred_from_expected_tool(cases_by_id):
    career = cases_by_id["bench_career_02"]
    career_analysis = _benchmark_task_analysis(case=career, resume_text="", retrieved_chunks=[])
    assert [r.expected_tool for r in career_analysis.requirements] == ["get_current_time", "get_current_time", None]

    interview = cases_by_id["bench_interview_01"]
    interview_analysis = _benchmark_task_analysis(case=interview, resume_text="", retrieved_chunks=[])
    assert interview.expected_tools == ["generate_ml_interview_question"]
    assert [r.expected_tool for r in interview_analysis.requirements] == [None, None]


def test_explicit_tool_requirement_missing_failed_and_successful_calls(cases_by_id):
    case = cases_by_id["bench_career_02"]
    requirements = case.mandatory_requirements
    response = "I could not verify the UTC time. Please prepare by reviewing your ML projects."
    unsatisfied = [
        {"requirement": requirements[0], "status": "missing", "evidence": ""},
        {"requirement": requirements[1], "status": "missing", "evidence": ""},
        {"requirement": requirements[2], "status": "satisfied", "evidence": "reviewing your ML projects"},
    ]
    output = _judge_output(case, unsatisfied)
    # Missing expected tool and failed expected tool preserve unrelated prep requirement.
    validate_judge_evidence(output, case=case, response_text=response, tool_history=[], retrieved_chunks=[])
    failed_tool = [{"tool_name": "get_current_time", "status": "failed", "output_preview": "timeout"}]
    validate_judge_evidence(output, case=case, response_text=response, tool_history=failed_tool, retrieved_chunks=[])

    falsely_satisfied = [
        {"requirement": requirements[0], "status": "satisfied", "evidence": "reviewing your ML projects"},
        *unsatisfied[1:],
    ]
    with pytest.raises(ValueError, match="tool-dependent requirement"):
        validate_judge_evidence(_judge_output(case, falsely_satisfied), case=case,
                                response_text=response, tool_history=failed_tool, retrieved_chunks=[])

    successful_tool = [{"tool_name": "get_current_time", "status": "success", "output_preview": "14:51 UTC"}]
    success_response = "The current UTC time is 14:51 UTC; review your ML projects before the interview."
    satisfied = [
        {"requirement": requirements[0], "status": "satisfied", "evidence": "14:51 UTC"},
        {"requirement": requirements[1], "status": "satisfied", "evidence": "14:51 UTC"},
        {"requirement": requirements[2], "status": "satisfied", "evidence": "review your ML projects"},
    ]
    validate_judge_evidence(_judge_output(case, satisfied), case=case,
                            response_text=success_response, tool_history=successful_tool, retrieved_chunks=[])


def test_unrelated_authored_requirements_survive_missing_expected_tool(cases_by_id):
    case = cases_by_id["bench_interview_01"]
    response = (
        "I am conducting a mock interview for an ML Engineer role focused on RAG systems. "
        "Could you explain how you would evaluate retrieval quality in a RAG pipeline?"
    )
    assessments = [
        {"requirement": case.mandatory_requirements[0], "status": "satisfied",
         "evidence": "conducting a mock interview for an ML Engineer role focused on RAG systems"},
        {"requirement": case.mandatory_requirements[1], "status": "satisfied",
         "evidence": "Could you explain how you would evaluate retrieval quality in a RAG pipeline?"},
    ]
    # Expected tool is missing, but neither authored mandatory requirement requires it.
    bounded = validate_judge_evidence(_judge_output(case, assessments), case=case,
                                      response_text=response, tool_history=[], retrieved_chunks=[])
    assert len(bounded) == 2
    assert all(item["status"] == "satisfied" for item in bounded)


def test_long_judge_evidence_is_bounded_as_an_exact_supporting_excerpt(cases_by_id):
    case = cases_by_id["bench_research_02"]
    source = case.synthetic_context["research_chunks"][0]
    long_source = (source + " ") * 5
    long_quote = long_source[:1200]
    assessments = [
        {"requirement": case.mandatory_requirements[0], "status": "satisfied", "evidence": long_quote},
        {"requirement": case.mandatory_requirements[1], "status": "satisfied",
         "evidence": "[RAG-2020 Sec 2.1]"},
    ]
    bounded = validate_judge_evidence(_judge_output(case, assessments), case=case,
                                      response_text="", tool_history=[], retrieved_chunks=[long_source])
    assert len(bounded[0]["evidence"]) == 500
    assert bounded[0]["evidence"] in long_source


def test_judge_scores_must_be_covered_and_missing_items_listed(cases_by_id):
    case = cases_by_id["bench_interview_01"]
    assessments = [
        {"requirement": r, "status": "missing", "evidence": ""}
        for r in case.mandatory_requirements
    ]
    with pytest.raises(ValueError, match="overall_quality"):
        _judge_output(case, assessments, quality=1.0)
    payload = _judge_output(case, assessments).model_dump()
    payload["missing_requirements"] = []
    with pytest.raises(ValueError, match="missing_requirements"):
        BenchmarkJudgeOutput.model_validate(payload)


def test_invalid_judge_output_preserves_redacted_raw_and_actual_usage(cases_by_id):
    class InvalidJudge:
        model_name = "fake-local-judge"
        def invoke(self, prompt):
            return AIMessage(content='{"secret":"person@example.com", "requirement_coverage":1}',
                             usage_metadata={"input_tokens": 321, "output_tokens": 45, "total_tokens": 366})

    case = cases_by_id["bench_research_02"]
    metrics = IndependentBenchmarkEvaluator(judge_llm=InvalidJudge()).evaluate(
        case=case, response_text="A local response.", tool_history=[],
        retrieved_chunks=case.synthetic_context["research_chunks"], resume_text="",
    )
    assert metrics.benchmark_judge_status == "unavailable_invalid_output"
    assert metrics.overall_quality is None
    assert metrics.judge_raw_output_redacted
    assert "person@example.com" not in metrics.judge_raw_output_redacted
    assert metrics.judge_input_tokens == 321
    assert metrics.judge_output_tokens == 45
    assert metrics.judge_latency_ms is not None


@pytest.mark.parametrize("query,raw,expected", [
    ("I have an ML interview tomorrow; what is the current time in UTC to plan my prep?", "interview", "career"),
    ("Start a mock interview for an ML Engineer role on RAG systems.", "career", "interview"),
    ("From the provided research passage, explain RAG-Sequence versus RAG-Token.", "career", "research"),
    ("Please review my resume for ATS issues.", "career", "resume"),
    ("Help me", "interview", "career"),
    ("Explain attention", "research", "research"),
])
def test_router_uses_explicit_request_intent_and_safe_ambiguous_fallback(query, raw, expected):
    assert select_specialist(query, raw) == expected


def test_memory_preflight_pass_fail_and_unavailable(monkeypatch):
    import benchmarks.resources as resource_module
    assert preflight_memory_safety(min_available_ram_gb=2.0, available_bytes=3 * 1024**3)["status"] == "passed"
    with pytest.raises(RuntimeError, match="no benchmark cases were started"):
        preflight_memory_safety(min_available_ram_gb=2.0, available_bytes=1 * 1024**3)
    monkeypatch.setattr(resource_module, "local_resource_snapshot", lambda **kwargs: {"system_available_ram_bytes": None})
    with pytest.raises(RuntimeError, match="cannot read system available RAM"):
        preflight_memory_safety(min_available_ram_gb=2.0)


def test_memory_preflight_aborts_live_runner_before_llm_construction(monkeypatch, tmp_path):
    from benchmarks import resources, runner as runner_module
    spec = ModelBenchmarkSpec(spec_id="ollama_gemma3_4b", provider="ollama", model_name="gemma3:4b",
                              available=True, estimated_ram_gb=5.3, local_only=True)
    monkeypatch.setattr(runner_module, "get_model_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(resources, "local_resource_snapshot", lambda **kwargs: {
        "system_available_ram_bytes": 1 * 1024**3, "process_rss_bytes": 100,
    })
    monkeypatch.setattr(runner_module, "build_benchmark_llm", lambda *args, **kwargs: pytest.fail("inference setup must not start"))
    runner = BenchmarkRunner(results_dir=str(tmp_path / "results"), is_mocked=False)
    with pytest.raises(RuntimeError, match="no benchmark cases were started"):
        runner.run(model_spec_id="ollama_gemma3_4b", smoke=True, min_available_ram_gb=2.0)
    assert not (tmp_path / "results").exists()


def test_resource_sampler_reports_process_and_system_ram_separately(monkeypatch):
    import benchmarks.resources as resource_module
    values = iter([
        {"process_rss_bytes": 100, "system_available_ram_bytes": 500},
        {"process_rss_bytes": 150, "system_available_ram_bytes": 400},
        {"process_rss_bytes": 120, "system_available_ram_bytes": 450},
    ])
    monkeypatch.setattr(resource_module, "local_resource_snapshot", lambda **kwargs: next(values))
    sampler = ResourceSampler(interval_seconds=0.1)
    sampler.start()
    time.sleep(0.12)
    summary = sampler.stop()
    assert summary["min_system_available_ram_bytes"] == 400
    assert summary["peak_benchmark_process_rss_bytes"] == 150
    assert summary["gpu_usage_percent"] is None
