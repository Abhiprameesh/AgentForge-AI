from agent import llm

from research_agent import (
    retrieve_research_context
)

from agent_memory import (
    store_agent_memory,
    retrieve_agent_memory
)

def research_agent(
    user_input,
    prompt=None,
    return_chunks=False,
    *,
    user_id: str,
):
    if prompt is None:
        prompt = user_input

    # RETRIEVE MEMORY using clean user query
    memories = retrieve_agent_memory(
        "research",
        user_input, user_id=user_id
    )

    memory_context = "\n".join(
        memories
    )

    # RETRIEVE RESEARCH CHUNKS using clean user query for high-accuracy RAG
    research_context = ""
    retrieved_chunks = []

    try:
        retrieved_chunks = retrieve_research_context(
            user_input, user_id=user_id
        )

        research_context = "\n".join(
            retrieved_chunks
        )

    except Exception:
        research_context = ""

    # LLM RESPONSE
    response = llm.invoke(
        f"""
        You are an AI Research Assistant.

        Previous Research Memories:
        {memory_context}

        Research Paper Context:
        {research_context}

        User Request:
        {prompt}

        Responsibilities:
        - summarize research papers
        - explain methodologies
        - explain architectures
        - simplify complex concepts
        - explain findings
        - answer research-related questions
        - help with AI/ML understanding

        Use previous memories if relevant.

        Use the research paper context heavily
        when answering research questions.

        Give detailed research-focused answers.
        """
    )

    # STORE MEMORY (clean user query to prevent recursive prompt bloating)
    important_memory = f"""
    User:
    {user_input}

    AI:
    {response.content}
    """

    store_agent_memory(
        "research",
        important_memory,
        user_id=user_id,
    )

    # RETURN FOR OBSERVABILITY
    if return_chunks:

        return (
            response.content,
            retrieved_chunks
        )

    return response.content
