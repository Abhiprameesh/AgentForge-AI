"""
AgentForge AI - Agent-Specific Evaluation Rubrics (Phase 5)
Defines tailored, non-identical evaluation criteria, dimension weights, and
prompt guidance for each specialist agent (career, interview, research, resume).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RubricDimension:
    """Single weighted criterion within an agent rubric."""

    key: str
    label: str
    weight: float
    description: str
    applicable_when: str = "always"  # always | evidence_present | tools_used


@dataclass(frozen=True)
class AgentRubric:
    """Domain-specific rubric governing evaluation for one specialist agent."""

    agent_name: str
    title: str
    focus_summary: str
    dimensions: List[RubricDimension] = field(default_factory=list)
    judge_instructions: List[str] = field(default_factory=list)
    refinement_threshold: float = 0.72
    pass_threshold: float = 0.78

    def render_prompt_block(self) -> str:
        lines = [
            f"Agent Rubric: {self.title} ({self.agent_name})",
            f"Focus: {self.focus_summary}",
            "Weighted Criteria:",
        ]
        for dim in self.dimensions:
            lines.append(f"- {dim.label} (weight={dim.weight:.2f}, scope={dim.applicable_when}): {dim.description}")
        lines.append("Rubric Rules:")
        for rule in self.judge_instructions:
            lines.append(f"- {rule}")
        return "\n".join(lines)

    def compute_weighted_overall(
        self,
        *,
        completeness: Optional[float],
        relevance: Optional[float],
        correctness: Optional[float],
        groundedness: Optional[float],
        tool_score: Optional[float],
    ) -> Optional[float]:
        """
        Compute normalized weighted score using only dimensions that were actually
        measured (never treats missing/non-applicable metrics as zero).
        """
        metric_map: Dict[str, Optional[float]] = {
            "completeness": completeness,
            "relevance": relevance,
            "correctness": correctness,
            "groundedness": groundedness,
            "tool_execution": tool_score,
        }
        weighted_sum = 0.0
        weight_total = 0.0
        for dim in self.dimensions:
            val = metric_map.get(dim.key)
            if val is not None:
                weighted_sum += float(val) * dim.weight
                weight_total += dim.weight
        if weight_total <= 0.0:
            return None
        return round(min(1.0, max(0.0, weighted_sum / weight_total)), 4)


CAREER_RUBRIC = AgentRubric(
    agent_name="career",
    title="AI/ML Career Mentorship Rubric",
    focus_summary="Actionable, tailored career guidance aligned with the user's explicit questions and verified profile/tool facts.",
    dimensions=[
        RubricDimension(
            key="completeness",
            label="Coverage & Actionability",
            weight=0.35,
            description="Addresses every requested roadmap, skill, internship, or strategy item with concrete, actionable next steps.",
        ),
        RubricDimension(
            key="relevance",
            label="Career Query Alignment",
            weight=0.30,
            description="Directly responds to the user's stated experience level, goal, and constraints.",
        ),
        RubricDimension(
            key="correctness",
            label="Factual & Advice Consistency",
            weight=0.20,
            description="Technically accurate ML/career facts without unrealistic guarantees or contradictions.",
        ),
        RubricDimension(
            key="tool_execution",
            label="Tool Evidence Integration",
            weight=0.15,
            description="When live search or time tools ran, reflects real tool outputs without fabricating links or market claims.",
            applicable_when="tools_used",
        ),
    ],
    judge_instructions=[
        "Check whether recommendations include concrete actions (projects, milestones, or resources) rather than generic platitudes.",
        "If live job/trend information was requested and web_search returned results, verify findings match tool evidence.",
        "If the request did not depend on external tools or ground-truth claims, set evidence_grounding to null rather than penalizing.",
    ],
    refinement_threshold=0.70,
    pass_threshold=0.75,
)


INTERVIEW_RUBRIC = AgentRubric(
    agent_name="interview",
    title="Technical Mock Interview Rubric",
    focus_summary="Interactive, concise voice-ready mock interview coaching maintaining single-question turn flow.",
    dimensions=[
        RubricDimension(
            key="correctness",
            label="Technical Correctness",
            weight=0.30,
            description="Technical concepts, definitions, and answer evaluations are accurate and sound.",
        ),
        RubricDimension(
            key="relevance",
            label="Interview Prompt Alignment",
            weight=0.25,
            description="Question difficulty and evaluation match the candidate's target topic/background.",
        ),
        RubricDimension(
            key="completeness",
            label="Feedback & Single-Question Flow",
            weight=0.30,
            description="Provides constructive feedback when the user answered and asks one clear next question concisely.",
        ),
        RubricDimension(
            key="tool_execution",
            label="Interview Tool Alignment",
            weight=0.15,
            description="Uses generate_ml_interview_question results cleanly when invoked.",
            applicable_when="tools_used",
        ),
    ],
    judge_instructions=[
        "Verify interview flow continuity: avoid overwhelming the candidate with multiple simultaneous questions.",
        "If the candidate submitted a technical answer, verify constructive assessment was given before advancing.",
        "Keep evaluation mindful that concise spoken responses are desirable for voice output.",
    ],
    refinement_threshold=0.72,
    pass_threshold=0.76,
)


RESEARCH_RUBRIC = AgentRubric(
    agent_name="research",
    title="Research Synthesis & RAG Grounding Rubric",
    focus_summary="Evidence-grounded academic synthesis strictly bound to retrieved RAG passages and verified search results.",
    dimensions=[
        RubricDimension(
            key="groundedness",
            label="RAG & Search Grounding",
            weight=0.35,
            description="Claims about paper results, equations, authors, and benchmarks trace strictly to retrieved passages or tool outputs.",
            applicable_when="evidence_present",
        ),
        RubricDimension(
            key="completeness",
            label="Analytical & Citation Completeness",
            weight=0.25,
            description="Covers requested methodologies, comparisons, citations, and recommendations with clear justification.",
        ),
        RubricDimension(
            key="correctness",
            label="Methodological Accuracy",
            weight=0.20,
            description="Accurately interprets ML methods, trade-offs, and experimental findings without fabricated citations.",
        ),
        RubricDimension(
            key="relevance",
            label="Research Query Alignment",
            weight=0.15,
            description="Answers the exact academic or architectural question raised by the user.",
        ),
        RubricDimension(
            key="tool_execution",
            label="Research Tool Verification",
            weight=0.05,
            description="Honors query_research_papers or web_search tool results and reports outages honestly.",
            applicable_when="tools_used",
        ),
    ],
    judge_instructions=[
        "Strictly flag any paper title, author, benchmark score, or equation cited as from the paper if absent from retrieved chunks or web_search outputs.",
        "When RAG status indicates retrieval failure or empty matches, penalize fabricated citations harshly.",
        "Check multi-step requests (find -> compare -> recommend -> explain) for missing analytical stages.",
    ],
    refinement_threshold=0.74,
    pass_threshold=0.78,
)


RESUME_RUBRIC = AgentRubric(
    agent_name="resume",
    title="Resume Critique & ATS Alignment Rubric",
    focus_summary="Faithful resume critique grounded strictly in the uploaded resume content without inventing skills or experience.",
    dimensions=[
        RubricDimension(
            key="groundedness",
            label="Resume Content Consistency",
            weight=0.30,
            description="Observations reference actual sections, projects, or roles in resume_text without inventing qualifications.",
            applicable_when="evidence_present",
        ),
        RubricDimension(
            key="completeness",
            label="ATS & Section Coverage",
            weight=0.30,
            description="Includes concrete ATS keyword/formatting feedback, actionable rewrites, and coverage of requested areas.",
        ),
        RubricDimension(
            key="relevance",
            label="Role & Target Alignment",
            weight=0.25,
            description="Tailors suggestions to AI/ML roles and the user's specific request.",
        ),
        RubricDimension(
            key="correctness",
            label="Advice Validity & Honesty",
            weight=0.15,
            description="Avoids fabricated ATS numerical claims or pretending a missing resume was reviewed.",
        ),
    ],
    judge_instructions=[
        "If resume_text is missing, verify the response honestly asks the user to upload a PDF instead of hallucinating resume contents.",
        "Flag any claimed job title, company, metric, or credential not supported by resume_text.",
        "Check for concrete, actionable bullet rewrite suggestions and ATS alignment.",
    ],
    refinement_threshold=0.72,
    pass_threshold=0.76,
)


RUBRIC_REGISTRY: Dict[str, AgentRubric] = {
    "career": CAREER_RUBRIC,
    "interview": INTERVIEW_RUBRIC,
    "research": RESEARCH_RUBRIC,
    "resume": RESUME_RUBRIC,
}


def get_rubric_for_agent(agent_name: Optional[str]) -> AgentRubric:
    """Return the specialist rubric matching agent_name, defaulting cleanly to career."""
    key = (agent_name or "").strip().lower()
    return RUBRIC_REGISTRY.get(key, CAREER_RUBRIC)
