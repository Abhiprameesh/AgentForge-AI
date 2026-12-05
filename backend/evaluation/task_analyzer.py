"""
AgentForge AI - Task Requirement Extraction (Phase 5)
Decomposes incoming user requests into structured, auditable requirements while
preserving the original request, separating mandatory from optional criteria,
and avoiding invented requirements on simple or ambiguous prompts.
"""

import re
from typing import Dict, List, Optional, Tuple

from evaluation.schemas import (
    RequirementPriority,
    TaskAnalysis,
    TaskRequirement,
    TaskType,
)


_STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "on", "with", "by",
    "about", "is", "are", "was", "were", "be", "can", "you", "could", "would",
    "please", "me", "my", "i", "their", "this", "that", "how", "what", "which",
    "when", "where", "why", "also", "then", "any", "some", "using", "based",
}

_AMBIGUOUS_PHRASES = {
    "hi", "hello", "hey", "help", "help me", "test", "idk", "anything",
    "tell me something", "what do you think", "can you help", "assist me",
}

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+)?|;\s*|\s+and\s+(?:then\s+)?|\s+then\s+)",
    re.IGNORECASE,
)

_ACTION_START_RE = re.compile(
    r"^(what|how|when|where|who|can\s+you|could\s+you|would\s+you|do\s+you|"
    r"find|search|look up|retrieve|identify|extract|list|summarize|explain|"
    r"compare|contrast|evaluate|analyze|review|critique|recommend|suggest|"
    r"propose|justify|create|build|design|prepare|ask|conduct|check|tell|"
    r"give|provide)\b",
    re.IGNORECASE,
)

_OPTIONAL_PREFIX_RE = re.compile(
    r"\b(optionally|if\s+possible|if\s+helpful|if\s+relevant|bonus|extra)\b",
    re.IGNORECASE,
)

_TOOL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("get_current_time", re.compile(r"\b(current\s+time|time\s+in\s+[A-Za-z_]+|what\s+time|today'?s\s+date|current\s+date)\b", re.I)),
    ("query_research_papers", re.compile(r"\b(uploaded\s+paper|this\s+paper|research\s+paper|the\s+paper|equation\s+\d+|section\s+\d+|citation)\b", re.I)),
    ("web_search", re.compile(r"\b(latest|recent|search\s+(?:the\s+)?web|find\s+(?:recent\s+)?(?:research\s+)?papers?|current\s+(?:market|trends?|news|openings?|jobs?|frameworks?)|202[4-9])\b", re.I)),
    ("generate_ml_interview_question", re.compile(r"\b(interview\s+question|mock\s+interview|quiz\s+me)\b", re.I)),
    ("resume_tip", re.compile(r"\b(resume\s+tip|ats\s+tip)\b", re.I)),
    ("motivational_quote", re.compile(r"\b(motivational\s+quote|inspire\s+me|quote)\b", re.I)),
)


def _extract_keywords(text: str, limit: int = 6) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9_-]{3,}", text.lower())
    seen: List[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
        if len(seen) >= limit:
            break
    return seen


def _infer_task_type(text: str, selected_agent: str, expects_tools: List[str]) -> TaskType:
    lowered = text.lower()
    agent = (selected_agent or "").strip().lower()

    if agent == "research":
        return TaskType.RESEARCH_SYNTHESIS
    if agent == "resume":
        return TaskType.RESUME_REVIEW
    if agent == "interview":
        return TaskType.INTERVIEW_TURN
    if agent == "career":
        if any(w in lowered for w in ("roadmap", "career", "internship", "job", "skill", "project", "mentor")):
            return TaskType.CAREER_GUIDANCE
        if expects_tools:
            return TaskType.TOOL_ASSISTED_TASK
        return TaskType.CAREER_GUIDANCE
    if expects_tools:
        return TaskType.TOOL_ASSISTED_TASK
    return TaskType.SIMPLE_QA


def _detect_ambiguity(cleaned: str) -> bool:
    if not cleaned:
        return True
    lowered = cleaned.strip().lower().rstrip("?.!")
    if lowered in _AMBIGUOUS_PHRASES:
        return True
    words = re.findall(r"[a-zA-Z0-9]+", lowered)
    if len(words) <= 1 and not any(pat.search(lowered) for _, pat in _TOOL_PATTERNS):
        return True
    if len(words) == 2 and not _ACTION_START_RE.match(lowered) and not any(pat.search(lowered) for _, pat in _TOOL_PATTERNS):
        return True
    return False


def _detect_expected_tools(cleaned: str, selected_agent: str, has_research_chunks: bool) -> List[str]:
    found: List[str] = []
    for tool_name, pattern in _TOOL_PATTERNS:
        if pattern.search(cleaned):
            # Do not assign tools not permitted or meaningful for the request context
            if tool_name == "query_research_papers" and selected_agent not in ("research", "") and not has_research_chunks:
                continue
            found.append(tool_name)
    return found


def _expand_clause_requirements(
    clause: str,
    *,
    is_optional: bool,
    expected_tools: List[str],
    has_research_chunks: bool,
) -> List[Tuple[str, Optional[str], bool]]:
    """
    Convert a syntactic clause into concrete task requirement(s) without inventing
    unrelated constraints. Handles analytical workflows like research comparison + recommendation.
    """
    lower = clause.lower().strip()
    priority_hint = []
    results: List[Tuple[str, Optional[str], bool]] = []

    if re.search(r"\b(find|search|retrieve|look\s+up)\b", lower) and "paper" in lower:
        tool_hint = "web_search" if "web_search" in expected_tools else (
            "query_research_papers" if "query_research_papers" in expected_tools else None
        )
        results.append((f"Find relevant research papers ({clause.strip()}).", tool_hint, True))
        return results

    if re.search(r"\bcompare\b", lower) and ("methodolog" in lower or "approach" in lower or "paper" in lower):
        results.append(("Identify the methodologies of the relevant papers/approaches.", None, True))
        results.append(("Compare the methodologies across relevant dimensions.", None, True))
        return results

    if re.search(r"\b(recommend|suggest|propose)\b", lower) and not is_optional:
        clean_desc = clause.strip().rstrip(".") + "."
        clean_desc = clean_desc[0].upper() + clean_desc[1:] if len(clean_desc) > 1 else clean_desc
        results.append((clean_desc, None, False))
        return results

    clause_tool: Optional[str] = None
    for tool_name, pattern in _TOOL_PATTERNS:
        if pattern.search(lower) and tool_name in expected_tools:
            clause_tool = tool_name
            break

    requires_evidence = bool(clause_tool in ("web_search", "query_research_papers") or has_research_chunks)
    clean_desc = clause.strip().rstrip(".") + "."
    clean_desc = clean_desc[0].upper() + clean_desc[1:] if len(clean_desc) > 1 else clean_desc
    results.append((clean_desc, clause_tool, requires_evidence))
    return results


def analyze_task(
    user_input: str,
    *,
    selected_agent: str = "",
    has_resume: bool = False,
    has_research_chunks: bool = False,
) -> TaskAnalysis:
    """
    Deterministically decompose the user request into structured requirements.
    Preserves exact original_request and keeps simple or ambiguous queries minimal.
    """
    raw_request = str(user_input or "").strip()
    lowered = raw_request.lower()

    is_ambiguous = _detect_ambiguity(raw_request)
    expects_json = bool(re.search(r"\b(json|structured\s+output|valid\s+schema)\b", lowered))
    expected_tools = _detect_expected_tools(raw_request, (selected_agent or "").lower(), has_research_chunks)
    requires_rag = bool(
        (selected_agent or "").lower() == "research"
        and (has_research_chunks or "paper" in lowered or "query_research_papers" in expected_tools)
    )
    requires_resume = bool(
        (selected_agent or "").lower() == "resume"
        and (has_resume or "resume" in lowered or "ats" in lowered)
    )

    if is_ambiguous:
        return TaskAnalysis(
            original_request=raw_request,
            task_type=TaskType.AMBIGUOUS_REQUEST,
            is_ambiguous=True,
            is_single_question=False,
            expects_json_output=expects_json,
            expected_tools=expected_tools,
            requires_rag_evidence=requires_rag,
            requires_resume_context=requires_resume,
            requirements=[
                TaskRequirement(
                    id="req_1",
                    description="Respond helpfully and ask focused clarifying questions to understand the user's goal.",
                    priority=RequirementPriority.MANDATORY,
                    keywords=_extract_keywords(raw_request),
                )
            ],
            clarifying_notes=["Ambiguous or minimal request detected; do not assign arbitrary completeness penalties."],
        )

    # Split multi-clause sentences cleanly along action boundaries
    raw_parts: List[str] = []
    action_words = "find|search|look up|retrieve|identify|extract|list|summarize|explain|compare|contrast|evaluate|analyze|review|critique|recommend|suggest|propose|justify|create|build|design|prepare|ask|conduct|check|tell|give|provide"
    for raw_part in _CLAUSE_SPLIT_RE.split(raw_request):
        # Commas before an explicit request separate introductory context from
        # the actual requirement, even without the conjunction "and".
        subparts = re.split(rf",\s*(?=(?:{action_words})\b)", raw_part, flags=re.IGNORECASE)
        raw_parts.extend(p.strip(" .!?") for p in subparts if p and p.strip(" .!?"))

    # Merge fragments that are not independent action clauses back into previous clause
    merged_clauses: List[str] = []
    for part in raw_parts:
        is_optional = bool(_OPTIONAL_PREFIX_RE.search(part))
        starts_with_action = bool(_ACTION_START_RE.match(part))
        # Fragments before the first explicit request are context, not standalone
        # requirements. Preserve the original request separately on TaskAnalysis.
        if not merged_clauses and not starts_with_action and not is_optional:
            merged_clauses.append(part)
        elif merged_clauses and starts_with_action and not _ACTION_START_RE.match(merged_clauses[-1]):
            # A leading context fragment ("from the passage", "for my interview")
            # should inform the request, but never become its own task requirement.
            merged_clauses[-1] = part
        elif merged_clauses and not starts_with_action and not is_optional and len(part.split()) < 6:
            merged_clauses[-1] = f"{merged_clauses[-1]}, {part}"
        else:
            merged_clauses.append(part)

    if not merged_clauses:
        merged_clauses = [raw_request]

    # Single simple question check
    is_single_question = len(merged_clauses) == 1
    task_type = _infer_task_type(raw_request, selected_agent, expected_tools)

    requirements: List[TaskRequirement] = []
    seen_descriptions = set()

    for clause in merged_clauses:
        is_optional = bool(_OPTIONAL_PREFIX_RE.search(clause))
        expanded = _expand_clause_requirements(
            clause,
            is_optional=is_optional,
            expected_tools=expected_tools,
            has_research_chunks=has_research_chunks,
        )
        for desc, tool_hint, req_ev in expanded:
            norm = desc.lower()
            if norm in seen_descriptions:
                continue
            seen_descriptions.add(norm)
            req_id = f"req_{len(requirements) + 1}"
            requirements.append(
                TaskRequirement(
                    id=req_id,
                    description=desc,
                    priority=RequirementPriority.OPTIONAL if is_optional else RequirementPriority.MANDATORY,
                    expected_tool=tool_hint,
                    requires_evidence=req_ev,
                    keywords=_extract_keywords(desc + " " + clause),
                )
            )

    # Ensure explanation requirement isn't duplicated if user explicitly already included "explain"
    has_compare = any("compare" in r.description.lower() for r in requirements)
    has_recommend = any("recommend" in r.description.lower() for r in requirements)
    has_explain = any("explain" in r.description.lower() or "rationale" in r.description.lower() for r in requirements)
    if has_compare and has_recommend and not has_explain:
        requirements.append(
            TaskRequirement(
                id=f"req_{len(requirements) + 1}",
                description="Explain the recommendation based on the comparison.",
                priority=RequirementPriority.MANDATORY,
                keywords=["explain", "recommendation", "comparison"],
            )
        )

    return TaskAnalysis(
        original_request=raw_request,
        task_type=task_type,
        is_ambiguous=False,
        is_single_question=is_single_question,
        expects_json_output=expects_json,
        expected_tools=expected_tools,
        requires_rag_evidence=requires_rag,
        requires_resume_context=requires_resume,
        requirements=requirements,
        clarifying_notes=[],
    )
