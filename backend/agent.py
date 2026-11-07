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
        content_str = str(prompt)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content_str}],
            "temperature": self.temperature
        }
        res = requests.post(self.url, headers=headers, json=payload, timeout=60)
        res.raise_for_status()
        text = res.json()["choices"][0]["message"]["content"]
        return AIMessage(content=text)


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
