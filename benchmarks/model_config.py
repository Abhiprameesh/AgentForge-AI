"""
AgentForge AI - Benchmark Model & Provider Configuration (Milestone 1)
Zero-cost local Ollama discovery & inspection plus reproducible model/provider
inference settings, memory/resource estimates, pricing provenance, and prompt hashing.
"""

from dataclasses import asdict, dataclass
import hashlib
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from dotenv import load_dotenv

load_dotenv(os.path.join(_BACKEND_DIR, ".env"))
load_dotenv()

from agent import ResilientChatModel, SafeChatGoogleGenerativeAI, create_ollama_chat_model
from observability.tracing import MODEL_PRICING_PER_1M_TOKENS
from resilience.retry import RetryConfig
from resilience.timeout import get_timeout_config


PRICING_CONFIG_DATE = "2026-12-03"
PREFERRED_OLLAMA_MODELS = ("gemma3:4b", "mistral:latest", "llama3:latest")


@dataclass(frozen=True)
class ModelBenchmarkSpec:
    """Explicit reproducible specification of an evaluated LLM configuration."""

    spec_id: str
    provider: str
    model_name: str
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    timeout_seconds: float = 120.0
    seed: Optional[int] = 42
    available: bool = False
    availability_reason: str = ""
    input_cost_per_1m: Optional[float] = None
    output_cost_per_1m: Optional[float] = None
    pricing_source: str = "unavailable"
    pricing_date: str = PRICING_CONFIG_DATE
    local_only: bool = False
    model_size_gb: Optional[float] = None
    estimated_ram_gb: Optional[float] = None
    supports_tools: Optional[bool] = None
    resource_notes: str = ""

    def to_safe_dict(self) -> Dict[str, Any]:
        """Serialize settings cleanly without any API keys or credentials."""
        return asdict(self)


def _ollama_spec_id(model_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", model_name.strip().lower()).strip("_")
    cleaned = re.sub(r"_latest$", "", cleaned)
    return f"ollama_{cleaned}"


def _probe_local_ollama_models(base_url: Optional[str] = None) -> Tuple[bool, str, Dict[str, Dict[str, Any]]]:
    """
    Query local Ollama daemon (`/api/tags` and `/api/show`) cleanly without crashing
    when Ollama is stopped or unreachable. Returns `(reachable, status_reason, models_by_name)`.
    """
    url_root = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
    try:
        import requests

        tags_resp = requests.get(f"{url_root}/api/tags", timeout=3.0)
        if tags_resp.status_code != 200:
            return False, f"Ollama /api/tags HTTP {tags_resp.status_code}", {}
        models_raw = tags_resp.json().get("models") or []
        catalog: Dict[str, Dict[str, Any]] = {}
        for entry in models_raw:
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            size_bytes = entry.get("size")
            size_gb = round(float(size_bytes) / (1024.0 ** 3), 2) if isinstance(size_bytes, (int, float)) else None
            est_ram = round(size_gb * 1.45 + 0.8, 1) if size_gb is not None else None
            caps: List[str] = []
            try:
                show_resp = requests.post(f"{url_root}/api/show", json={"name": name}, timeout=3.0)
                if show_resp.status_code == 200:
                    caps = list(show_resp.json().get("capabilities") or [])
            except Exception:
                caps = []
            supports_tools = "tools" in caps if caps else None
            cap_desc = ", ".join(caps) if caps else "unknown"
            notes = (
                f"Local Ollama weights ~{size_gb} GiB; est. RAM/VRAM ~{est_ram} GB; "
                f"capabilities=[{cap_desc}]"
                if size_gb is not None
                else f"Local Ollama model; capabilities=[{cap_desc}]"
            )
            catalog[name] = {
                "size_gb": size_gb,
                "estimated_ram_gb": est_ram,
                "supports_tools": supports_tools,
                "resource_notes": notes,
            }
        return True, f"Ollama running at {url_root} ({len(catalog)} model(s))", catalog
    except Exception as exc:
        return False, f"Ollama unreachable at {url_root}: {type(exc).__name__}", {}


def _resolve_pricing(model_name: str, *, provider: str = "groq") -> Tuple[Optional[float], Optional[float], str]:
    """
    Resolve per-1M token USD pricing strictly from local zero-cost policy, explicit
    configured env overrides, or verified AgentForge pricing table entries.
    """
    if provider == "ollama":
        return 0.0, 0.0, "local_ollama_zero_api_cost"

    env_in = (os.getenv("BENCHMARK_INPUT_COST_PER_1M") or os.getenv("MODEL_INPUT_COST_PER_1M") or "").strip()
    env_out = (os.getenv("BENCHMARK_OUTPUT_COST_PER_1M") or os.getenv("MODEL_OUTPUT_COST_PER_1M") or "").strip()
    if env_in and env_out:
        try:
            in_rate = float(env_in)
            out_rate = float(env_out)
            if in_rate >= 0.0 and out_rate >= 0.0:
                return in_rate, out_rate, "explicit_env_override"
        except ValueError:
            pass

    normalized = str(model_name or "").strip().lower()
    if normalized in MODEL_PRICING_PER_1M_TOKENS:
        in_r, out_r = MODEL_PRICING_PER_1M_TOKENS[normalized]
        return float(in_r), float(out_r), "backend_observability_pricing_table"

    return None, None, "unavailable"


def compute_prompt_version() -> str:
    """
    Compute a deterministic hash over backend specialist & router prompt sources
    so prompt edits are transparently tracked across benchmark runs.
    """
    hasher = hashlib.sha256()
    prompt_files = (
        os.path.join(_BACKEND_DIR, "workflow.py"),
        os.path.join(_BACKEND_DIR, "agents", "router_agent.py"),
    )
    for path in prompt_files:
        if os.path.exists(path):
            with open(path, "rb") as f:
                hasher.update(f.read())
    return f"prompts_{hasher.hexdigest()[:12]}"


def _ollama_timeout_seconds() -> float:
    raw = (os.getenv("BENCHMARK_OLLAMA_TIMEOUT_SECONDS") or "").strip()
    if raw:
        try:
            return max(10.0, float(raw))
        except ValueError:
            pass
    return max(120.0, float(get_timeout_config().llm_timeout_seconds))


def discover_available_models(*, temperature: float = 0.0, local_only: bool = True) -> List[ModelBenchmarkSpec]:
    """
    Discover benchmark model configurations.
    Local Ollama models are listed first (preferred zero-cost models: gemma3:4b,
    mistral:latest, llama3:latest). Cloud specs are omitted when `local_only=True`.
    """
    ollama_reachable, ollama_status, ollama_catalog = _probe_local_ollama_models()
    ollama_timeout = _ollama_timeout_seconds()

    ordered_ollama_names: List[str] = list(PREFERRED_OLLAMA_MODELS)
    for extra_name in sorted(ollama_catalog.keys()):
        if extra_name not in ordered_ollama_names:
            ordered_ollama_names.append(extra_name)

    specs: List[ModelBenchmarkSpec] = []
    seen_ids = set()

    for m_name in ordered_ollama_names:
        spec_id = _ollama_spec_id(m_name)
        if spec_id in seen_ids:
            continue
        seen_ids.add(spec_id)
        info = ollama_catalog.get(m_name)
        avail = bool(ollama_reachable and info is not None)
        reason = (
            f"Local Ollama installed ({info['size_gb']} GiB)"
            if avail and info and info.get("size_gb") is not None
            else (f"Local Ollama model '{m_name}' not installed" if ollama_reachable else ollama_status)
        )
        in_r, out_r, p_src = _resolve_pricing(m_name, provider="ollama")
        specs.append(
            ModelBenchmarkSpec(
                spec_id=spec_id,
                provider="ollama",
                model_name=m_name,
                temperature=float(temperature),
                max_tokens=None,
                timeout_seconds=ollama_timeout,
                seed=42,
                available=avail,
                availability_reason=reason,
                input_cost_per_1m=in_r,
                output_cost_per_1m=out_r,
                pricing_source=p_src,
                pricing_date=PRICING_CONFIG_DATE,
                local_only=True,
                model_size_gb=info.get("size_gb") if info else None,
                estimated_ram_gb=info.get("estimated_ram_gb") if info else None,
                supports_tools=info.get("supports_tools") if info else None,
                resource_notes=(
                    info.get("resource_notes")
                    if info
                    else "Local Ollama CPU/GPU inference; zero external API cost."
                ),
            )
        )

    if local_only:
        return specs

    has_groq = bool((os.getenv("GROQ_API_KEY") or "").strip())
    has_google = bool((os.getenv("GOOGLE_API_KEY") or "").strip())
    timeout_sec = float(get_timeout_config().llm_timeout_seconds)

    groq_default_model = (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    gemini_default_model = (os.getenv("GEMINI_MODEL") or "gemini-3-flash-preview").strip()

    cloud_candidates = [
        ("groq_default", "groq", groq_default_model, has_groq, "GROQ_API_KEY configured" if has_groq else "GROQ_API_KEY not set"),
        ("groq_llama33_70b", "groq", "llama-3.3-70b-versatile", has_groq, "GROQ_API_KEY configured" if has_groq else "GROQ_API_KEY not set"),
        ("groq_llama31_8b", "groq", "llama-3.1-8b-instant", has_groq, "GROQ_API_KEY configured" if has_groq else "GROQ_API_KEY not set"),
        ("gemini_default", "gemini", gemini_default_model, has_google, "GOOGLE_API_KEY configured" if has_google else "GOOGLE_API_KEY not set"),
        ("gemini_25_flash", "gemini", "gemini-2.5-flash", has_google, "GOOGLE_API_KEY configured" if has_google else "GOOGLE_API_KEY not set"),
    ]

    for spec_id, provider, model_name, avail, reason in cloud_candidates:
        if spec_id in seen_ids:
            continue
        seen_ids.add(spec_id)
        in_r, out_r, p_src = _resolve_pricing(model_name, provider=provider)
        specs.append(
            ModelBenchmarkSpec(
                spec_id=spec_id,
                provider=provider,
                model_name=model_name,
                temperature=float(temperature),
                max_tokens=None,
                timeout_seconds=timeout_sec,
                seed=42 if provider == "groq" else None,
                available=avail,
                availability_reason=reason,
                input_cost_per_1m=in_r,
                output_cost_per_1m=out_r,
                pricing_source=p_src,
                pricing_date=PRICING_CONFIG_DATE,
                local_only=False,
            )
        )
    return specs


def get_model_spec(
    spec_id: Optional[str] = None,
    *,
    temperature: float = 0.0,
    local_only: Optional[bool] = None,
) -> ModelBenchmarkSpec:
    """
    Resolve a benchmark ModelBenchmarkSpec cleanly.
    When `spec_id` is omitted, prefers an installed local Ollama model (starting with
    tool-capable `mistral:latest`, then `gemma3:4b`, then `llama3:latest`) under zero-cost policy.
    """
    # Always inspect full catalog when explicit spec_id might name a non-local spec for unit tests,
    # unless local_only=True is strictly enforced.
    specs = discover_available_models(temperature=temperature, local_only=bool(local_only))
    if spec_id:
        target = spec_id.strip().lower()
        for sp in specs:
            if sp.spec_id.lower() == target or sp.model_name.lower() == target:
                return sp

        # Check full catalog if local_only wasn't explicitly locked
        if local_only is True:
            raise ValueError(
                f"Model '{spec_id}' is disabled or unavailable under strict local_only zero-cost policy. "
                f"Available local Ollama specs: {[s.spec_id for s in specs]}"
            )

        all_specs = discover_available_models(temperature=temperature, local_only=False)
        for sp in all_specs:
            if sp.spec_id.lower() == target or sp.model_name.lower() == target:
                return sp

        if target.startswith("ollama:") or target.startswith("ollama_"):
            m_name = spec_id.split(":", 1)[-1] if ":" in spec_id else spec_id.replace("ollama_", "", 1)
            return ModelBenchmarkSpec(
                spec_id=_ollama_spec_id(m_name),
                provider="ollama",
                model_name=m_name,
                temperature=float(temperature),
                timeout_seconds=_ollama_timeout_seconds(),
                seed=42,
                available=False,
                availability_reason=f"Custom Ollama model '{m_name}'",
                input_cost_per_1m=0.0,
                output_cost_per_1m=0.0,
                pricing_source="local_ollama_zero_api_cost",
                pricing_date=PRICING_CONFIG_DATE,
                local_only=True,
            )

        has_groq = bool((os.getenv("GROQ_API_KEY") or "").strip())
        has_google = bool((os.getenv("GOOGLE_API_KEY") or "").strip())
        provider = "gemini" if "gemini" in target else "groq"
        avail = has_google if provider == "gemini" else has_groq
        in_r, out_r, p_src = _resolve_pricing(spec_id, provider=provider)
        return ModelBenchmarkSpec(
            spec_id=spec_id,
            provider=provider,
            model_name=spec_id,
            temperature=float(temperature),
            timeout_seconds=float(get_timeout_config().llm_timeout_seconds),
            seed=42 if provider == "groq" else None,
            available=avail,
            availability_reason=f"{'GOOGLE' if provider == 'gemini' else 'GROQ'}_API_KEY {'configured' if avail else 'not set'}",
            input_cost_per_1m=in_r,
            output_cost_per_1m=out_r,
            pricing_source=p_src,
            pricing_date=PRICING_CONFIG_DATE,
            local_only=False,
        )

    # Default selection: strictly prefer installed local Ollama models (tool-capable first)
    ollama_avail = [s for s in specs if s.provider == "ollama" and s.available]
    if ollama_avail:
        tool_capable = [s for s in ollama_avail if s.supports_tools]
        return tool_capable[0] if tool_capable else ollama_avail[0]

    for sp in specs:
        if sp.available:
            return sp
    return specs[0]


def build_benchmark_llm(spec: ModelBenchmarkSpec, *, disable_fallback: bool = True) -> ResilientChatModel:
    """
    Construct a real LangChain chat model instance matching `spec` with Phase 4
    resilience controls (`max_retries=0` / bounded retries) and NO silent cloud fallback.
    """
    retry_cfg = RetryConfig.from_env()
    if spec.provider == "ollama":
        return create_ollama_chat_model(
            model_name=spec.model_name,
            temperature=spec.temperature,
            timeout_seconds=spec.timeout_seconds,
            seed=spec.seed,
            supports_tools=bool(spec.supports_tools),
            retry_config=retry_cfg,
        )

    if spec.local_only:
        raise RuntimeError(
            f"Refused to initialize paid cloud provider '{spec.provider}' while local_only zero-cost policy is active."
        )

    if spec.provider == "groq":
        groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        if not groq_key:
            raise RuntimeError("GROQ_API_KEY is required to run Groq benchmark model inference.")
        from langchain_groq import ChatGroq

        model_kwargs: Dict[str, Any] = {}
        if spec.seed is not None:
            model_kwargs["seed"] = spec.seed
        inner = ChatGroq(
            model=spec.model_name,
            api_key=groq_key,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            max_retries=0,
            request_timeout=spec.timeout_seconds,
            model_kwargs=model_kwargs,
        )
        return ResilientChatModel(
            primary_provider="groq",
            primary_model=inner,
            fallback_provider=None,
            fallback_model=None,
            retry_config=retry_cfg,
            timeout_seconds=spec.timeout_seconds,
        )

    if spec.provider == "gemini":
        google_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
        if not google_key:
            raise RuntimeError("GOOGLE_API_KEY is required to run Gemini benchmark model inference.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        raw = ChatGoogleGenerativeAI(
            model=spec.model_name,
            temperature=spec.temperature,
            max_output_tokens=spec.max_tokens,
            max_retries=0,
            timeout=spec.timeout_seconds,
        )
        return ResilientChatModel(
            primary_provider="gemini",
            primary_model=SafeChatGoogleGenerativeAI(raw),
            fallback_provider=None,
            fallback_model=None,
            retry_config=retry_cfg,
            timeout_seconds=spec.timeout_seconds,
        )

    raise ValueError(f"Unsupported benchmark provider: {spec.provider}")
