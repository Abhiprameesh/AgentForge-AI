from dotenv import load_dotenv
import os
import sys
from langchain_core.messages import AIMessage

# Keep existing tool references for backward compatibility
from tools import (
    get_current_time,
    motivational_quote,
    resume_tip,
    generate_ml_interview_question,
    web_search,
    analyze_resume
)

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()

tools = [
    get_current_time,
    motivational_quote,
    resume_tip,
    generate_ml_interview_question,
    web_search,
    analyze_resume
]

groq_api_key = os.getenv("GROQ_API_KEY")

if groq_api_key:
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    try:
        from langchain_groq import ChatGroq

        # Official ChatGroq with native tool-calling, async, and streaming support
        llm = ChatGroq(
            model=groq_model,
            api_key=groq_api_key,
            temperature=0.7
        )
        print(f"Using ChatGroq model: {groq_model}", file=sys.stderr)
    except Exception as e:
        print(f"Warning: Failed to initialize ChatGroq ({e}). Falling back to requests adapter.", file=sys.stderr)
        import requests

        class GroqLLM:
            """Fallback requests-based Groq client compatible with LangGraph & LangChain"""
            def __init__(self, api_key: str, model: str = "openai/gpt-oss-120b", temperature: float = 0.7):
                self.api_key = api_key
                self.model = model
                self.temperature = temperature
                self.url = "https://api.groq.com/openai/v1/chat/completions"

            def invoke(self, prompt, **kwargs):
                messages = []
                if isinstance(prompt, str):
                    messages = [{"role": "user", "content": prompt}]
                elif isinstance(prompt, list):
                    for m in prompt:
                        if hasattr(m, "content"):
                            role = "user"
                            msg_type = getattr(m, "type", "")
                            cls_name = m.__class__.__name__
                            if msg_type == "system" or cls_name == "SystemMessage":
                                role = "system"
                            elif msg_type == "ai" or cls_name == "AIMessage":
                                role = "assistant"
                            messages.append({"role": role, "content": str(m.content)})
                        elif isinstance(m, dict):
                            messages.append(m)
                        else:
                            messages.append({"role": "user", "content": str(m)})
                else:
                    messages = [{"role": "user", "content": str(prompt)}]

                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature
                }
                res = requests.post(self.url, headers=headers, json=payload, timeout=60)
                if res.status_code != 200:
                    raise RuntimeError(f"Groq API Error ({res.status_code}): {res.text}")
                text = res.json()["choices"][0]["message"]["content"]
                return AIMessage(content=text)

            def bind_tools(self, tools, **kwargs):
                # When using fallback adapter, tool calls return self
                return self

        llm = GroqLLM(api_key=groq_api_key, model=groq_model, temperature=0.7)

else:
    from langchain_google_genai import ChatGoogleGenerativeAI

    class SafeChatGoogleGenerativeAI(ChatGoogleGenerativeAI):
        def invoke(self, *args, **kwargs):
            res = super().invoke(*args, **kwargs)
            if isinstance(res.content, list):
                text_parts = [
                    part["text"] if isinstance(part, dict) and "text" in part else str(part)
                    for part in res.content
                ]
                res.content = "".join(text_parts)
            return res

    model_name = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
    llm = SafeChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.7
    )
    print(f"Using Gemini model: {model_name}", file=sys.stderr)
