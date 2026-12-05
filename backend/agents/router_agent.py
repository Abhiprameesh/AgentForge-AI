import re

from agent import llm


_VALID_AGENTS = {"resume", "research", "career", "interview"}
_RESUME_INTENT = re.compile(r"\b(resume|curriculum vitae|\bcv\b|cover letter)\b", re.I)
_RESEARCH_INTENT = re.compile(
    r"\b(research paper|provided (?:research )?passage|RAG[- ](?:Sequence|Token)|"
    r"literature review|cite the (?:paper|passage))\b", re.I,
)
_INTERVIEW_ACTION = re.compile(
    r"\b(mock interview|start (?:a |an )?(?:mock )?interview|begin (?:a |an )?(?:mock )?interview|"
    r"conduct (?:a |an )?interview|interview me|practice interview|ask me (?:an? )?interview question)\b", re.I,
)
_CAREER_ACTION = re.compile(
    r"\b(current time|what time is it|today'?s date|career (?:plan|advice|guidance)|"
    r"job search|internship|last-minute prep|plan my prep|career roadmap)\b", re.I,
)
_AMBIGUOUS = {"help", "help me", "hi", "hello", "hey", "anything", "i need help"}
_CLEAR_TASK_START = re.compile(
    r"^(explain|compare|summarize|review|ask|create|build|find|search|what|how|when|where|"
    r"can you|tell me|provide|give me)\b", re.I,
)


def select_specialist(user_input: str, router_output: str) -> str:
    """Resolve clear request intent before honoring the model's one-word suggestion."""
    query = str(user_input or "").strip()
    lowered = query.lower().strip(" ?.!")
    raw = str(router_output or "").strip().lower()

    # Context words (for example, mentioning an interview) do not determine intent.
    if _RESUME_INTENT.search(query):
        return "resume"
    if _INTERVIEW_ACTION.search(query):
        return "interview"
    if _RESEARCH_INTENT.search(query):
        return "research"
    if _CAREER_ACTION.search(query):
        return "career"
    if lowered in _AMBIGUOUS or (len(lowered.split()) <= 2 and not _CLEAR_TASK_START.search(query)):
        return "career"
    return raw if raw in _VALID_AGENTS else "career"

def router_agent(user_input):

    response = llm.invoke(
        f"""
        You are an AI Router Agent.

        Decide which specialized agent
        should handle the user request.

        Route by the action the user asks for, not by incidental context.
        A user mentioning an upcoming interview while asking for career prep,
        the current time/date, or planning belongs to career. Use interview only
        when they explicitly request a mock/practice interview, an interview
        question, or evaluation of an interview answer. Requests to explain or
        cite a supplied paper/passage belong to research. Resume review belongs
        to resume. For vague requests, choose career so the specialist can clarify.

        Available Agents:
        - resume
        - research
        - career
        - interview

        Return ONLY ONE WORD.

        User Request:
        {user_input}
        """
    )

    return response.content.strip().lower()
