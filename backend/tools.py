import datetime
import os
import sys

from dotenv import load_dotenv
from langchain_core.tools import tool
from pypdf import PdfReader
from tavily import TavilyClient

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

load_dotenv(os.path.join(current_dir, ".env"))
load_dotenv()

from resilience.exceptions import OperationTimeoutError
from resilience.timeout import get_timeout_config, run_sync_with_timeout
from security.audit_logger import redact_sensitive_text
from security.policy_engine import policy_engine
from security.validators import FilesystemSecurityError, sanitize_untrusted_text, validate_external_url

tavily_api_key = os.getenv("TAVILY_API_KEY")
try:
    tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None
except Exception:
    tavily = None


def _parse_pdf_pages(safe_path: str) -> str:
    reader = PdfReader(safe_path)
    resume_text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            resume_text += extracted + "\n"
    return resume_text.strip()


@tool
def analyze_resume(document_id: str) -> str:
    """
    Analyze the caller's server-owned resume document by opaque document ID.
    """
    try:
        from document_store import get_document_store
        from security.request_context import get_authenticated_user_id
        user_id = get_authenticated_user_id()
        if not user_id:
            return "Error: Verified user context is required to read uploaded documents."
        file_path = get_document_store().resolve(user_id, document_id)
        safe_path = policy_engine.validate_file_access(
            file_path,
            operation="analyze_resume",
            agent_name="resume",
            require_exists=True,
            check_pdf_signature=True,
        )

        timeout_sec = get_timeout_config().pdf_processing_timeout_seconds
        return run_sync_with_timeout(
            _parse_pdf_pages,
            timeout_sec,
            safe_path,
            operation_name="analyze_resume_pdf",
        )

    except FilesystemSecurityError as fse:
        return f"Error: {str(fse)}"
    except OperationTimeoutError as ote:
        return f"Error: {str(ote)}"
    except Exception as e:
        return f"Resume analysis error: {redact_sensitive_text(e)}"


@tool
def web_search(query: str) -> str:
    """Search the web for latest information."""
    if not tavily:
        return "Tavily search is not available. Please verify TAVILY_API_KEY in backend/.env."

    clean_query = str(query or "").strip()[:500]
    if not clean_query:
        return "Error: Search query must not be empty."

    try:
        response = tavily.search(
            query=clean_query,
            search_depth="basic",
            max_results=3
        )

        results = []
        for result in response.get("results", []):
            url = str(result.get("url", ""))
            if url:
                ok, _ = validate_external_url(url)
                if not ok:
                    continue
            results.append(
                f"Title: {sanitize_untrusted_text(result.get('title', 'Untitled'), 200)}\n"
                f"Content: {sanitize_untrusted_text(result.get('content', ''), 1500)}\n"
            )

        return "\n".join(results)
    except Exception as e:
        return f"Search error: {redact_sensitive_text(e)}"


@tool
def get_current_time() -> str:
    """Returns current date and time."""
    return str(datetime.datetime.now())


@tool
def motivational_quote() -> str:
    """Returns motivational quote."""
    return "Success comes from consistency and discipline."


@tool
def resume_tip() -> str:
    """Returns a resume improvement tip."""
    return "Use action verbs and measurable achievements."


@tool
def generate_ml_interview_question() -> str:
    """Returns an ML interview question."""
    return "Explain bias vs variance in machine learning."
