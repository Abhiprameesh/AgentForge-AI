from dotenv import load_dotenv
import os
import requests
from langchain_core.messages import AIMessage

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

# Support for Groq API
class GroqLLM:
    """Zero-dependency Groq client compatible with LangGraph & LangChain"""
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
        elif hasattr(prompt, "to_messages"):
            for m in prompt.to_messages():
                role = "system" if getattr(m, "type", "") == "system" else ("assistant" if getattr(m, "type", "") == "ai" else "user")
                messages.append({"role": role, "content": str(m.content)})
        elif hasattr(prompt, "content"):
            messages = [{"role": "user", "content": str(prompt.content)}]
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
        try:
            res = requests.post(self.url, headers=headers, json=payload, timeout=60)
            if res.status_code != 200:
                try:
                    err_json = res.json()
                    err_msg = err_json.get("error", {}).get("message", res.text)
                except Exception:
                    err_msg = res.text
                raise RuntimeError(f"Groq API Error ({res.status_code}): {err_msg}")
            text = res.json()["choices"][0]["message"]["content"]
            return AIMessage(content=text)
        except Exception as e:
            if "Groq API Error" in str(e):
                raise
            raise RuntimeError(f"Failed to communicate with Groq API: {str(e)}")


groq_api_key = os.getenv("GROQ_API_KEY")

if groq_api_key:
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    llm = GroqLLM(api_key=groq_api_key, model=groq_model, temperature=0.7)
    print(f"Using Groq model: {groq_model}")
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
    print(f"Using Gemini model: {model_name}")
