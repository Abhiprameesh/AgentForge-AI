"""
AgentForge AI - Evaluation Schemas (Phase 5)
Structured Pydantic v2 models and enums for task requirement decomposition,
deterministic checks, LLM-as-a-judge outputs, final evaluation results, and metrics.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CompletionStatus(str, Enum):
    """Structured outcome describing task completion status."""

    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"


class TaskType(str, Enum):
    """High-level task classification used for rubric selection and evaluation."""

    SIMPLE_QA = "simple_qa"
    CAREER_GUIDANCE = "career_guidance"
    RESEARCH_SYNTHESIS = "research_synthesis"
    RESUME_REVIEW = "resume_review"
    INTERVIEW_TURN = "interview_turn"
    TOOL_ASSISTED_TASK = "tool_assisted_task"
    AMBIGUOUS_REQUEST = "ambiguous_request"


class RequirementPriority(str, Enum):
    """Distinguishes essential user goals from optional enhancements."""

    MANDATORY = "mandatory"
    OPTIONAL = "optional"


class TaskRequirement(BaseModel):
    """Single atomic requirement extracted from the user request."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=32)
    description: str = Field(..., min_length=1, max_length=400)
    priority: RequirementPriority = RequirementPriority.MANDATORY
    expected_tool: Optional[str] = Field(default=None, max_length=64)
    requires_evidence: bool = False
    keywords: List[str] = Field(default_factory=list)


class TaskAnalysis(BaseModel):
    """Structured decomposition of the original user request."""

    model_config = ConfigDict(extra="forbid")

    original_request: str = Field(..., max_length=4000)
    task_type: TaskType = TaskType.SIMPLE_QA
    is_ambiguous: bool = False
    is_single_question: bool = False
    expects_json_output: bool = False
    expected_tools: List[str] = Field(default_factory=list)
    requires_rag_evidence: bool = False
    requires_resume_context: bool = False
    requirements: List[TaskRequirement] = Field(default_factory=list)
    clarifying_notes: List[str] = Field(default_factory=list)


class DeterministicCheckResult(BaseModel):
    """Verifiable programmatic checks over execution state, tools, and response."""

    model_config = ConfigDict(extra="forbid")

    is_empty: bool = False
    missing_sections: List[str] = Field(default_factory=list)
    addressed_requirements: List[str] = Field(default_factory=list)
    unaddressed_requirements: List[str] = Field(default_factory=list)
    expected_tool_called: Optional[bool] = None
    tool_execution_succeeded: Optional[bool] = None
    tool_failure_detected: bool = False
    citations_present: Optional[bool] = None
    unsupported_citations: List[str] = Field(default_factory=list)
    resume_sections_present: Optional[bool] = None
    schema_conformance: Optional[bool] = None
    has_grounded_rag_evidence: Optional[bool] = None
    rag_unavailable: bool = False
    issues: List[str] = Field(default_factory=list)
    verified_evidence: List[str] = Field(default_factory=list)
    tool_execution_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    deterministic_completeness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    deterministic_groundedness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    deterministic_status_cap: Optional[CompletionStatus] = None


class LLMJudgeOutput(BaseModel):
    """
    Strict structured output schema for the independent LLM evaluator.
    Excludes any chain-of-thought or private reasoning fields.
    """

    model_config = ConfigDict(extra="forbid")

    task_completeness: float = Field(..., ge=0.0, le=1.0)
    relevance: float = Field(..., ge=0.0, le=1.0)
    factual_consistency: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence_grounding: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    instruction_adherence: float = Field(..., ge=0.0, le=1.0)
    overall_quality: float = Field(..., ge=0.0, le=1.0)
    completion_assessment: CompletionStatus
    addressed_requirements: List[str] = Field(default_factory=list)
    missing_requirements: List[str] = Field(default_factory=list)
    verified_claims: List[str] = Field(default_factory=list)
    unsupported_claims: List[str] = Field(default_factory=list)
    identified_issues: List[str] = Field(default_factory=list)
    concise_feedback: str = Field(default="", max_length=1000)


class EvaluationResult(BaseModel):
    """
    Complete evaluation output attached to graph state, Langfuse telemetry,
    API responses, and Streamlit observability UI.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(..., min_length=1, max_length=64)
    request_id: str = Field(default="unknown", max_length=64)
    selected_agent: str = Field(default="unknown", max_length=32)
    task_type: TaskType = TaskType.SIMPLE_QA
    completion_status: CompletionStatus = CompletionStatus.INCONCLUSIVE
    completeness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    relevance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    correctness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    groundedness_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    tool_execution_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    overall_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    score_label: str = Field(default="evaluator_estimate", max_length=64)
    correctness_verified: bool = False
    missing_requirements: List[str] = Field(default_factory=list)
    identified_issues: List[str] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    refinement_required: bool = False
    evaluation_summary: str = Field(default="", max_length=1500)
    evaluator_model: Optional[str] = Field(default=None, max_length=128)
    evaluator_status: str = Field(default="completed", max_length=32)
    evaluation_duration_ms: Optional[float] = Field(default=None, ge=0.0)
    refinement_attempt: int = Field(default=0, ge=0)
    evaluation_history: List[Dict[str, Any]] = Field(default_factory=list)
