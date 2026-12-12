"""
AgentForge AI - Benchmark Runner & Ablation Harness (Milestone 1)
Executes AgentForge AI end-to-end across benchmark cases using real configured LLM
providers (or injected mocks for unit testing), isolated per-run SQLite checkpointing
and synthetic RAG/resume fixtures, saving immutable JSONL/JSON/CSV artifacts.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
import platform
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence
import uuid

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "backend")
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from benchmarks.evaluators import IndependentBenchmarkEvaluator, evaluate_objective_case
from benchmarks.metrics import (
    DEFAULT_DATASETS_DIR,
    DEFAULT_RESULTS_DIR,
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkRunSummary,
    CaseJudgeMetrics,
    CaseObjectiveMetrics,
    aggregate_run_summary,
    load_benchmark_dataset,
)
from benchmarks.model_config import (
    ModelBenchmarkSpec,
    build_benchmark_llm,
    compute_prompt_version,
    get_model_spec,
)
from benchmarks.report_generator import generate_markdown_report, generate_run_charts
from observability.tracing import start_request_trace
from security.audit_logger import redact_sensitive_text


ABLATION_MODES = ("full", "no_rag", "no_eval_refinement", "no_memory")


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _select_smoke_cases(cases: List[BenchmarkCase], limit: int = 3) -> List[BenchmarkCase]:
    """Select diverse representative zero-cost local cases (career, grounded research, interview)."""
    preferred_ids = ["bench_career_02", "bench_research_02", "bench_interview_01"]
    by_id = {c.case_id: c for c in cases}
    chosen: List[BenchmarkCase] = [by_id[cid] for cid in preferred_ids if cid in by_id]
    for c in cases:
        if len(chosen) >= limit:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen[: max(1, limit)]


PILOT_CASE_IDS = (
    "bench_career_02",
    "bench_career_03",
    "bench_career_12",
    "bench_research_02",
    "bench_research_05",
    "bench_research_09",
    "bench_resume_02",
    "bench_resume_09",
    "bench_interview_01",
    "bench_interview_08",
)


def _select_pilot_cases(cases: List[BenchmarkCase], limit: int = 10) -> List[BenchmarkCase]:
    """Select 10 balanced local-only representative cases covering all 4 specialists (3 career, 3 research, 2 resume, 2 interview)."""
    by_id = {c.case_id: c for c in cases}
    chosen: List[BenchmarkCase] = [by_id[cid] for cid in PILOT_CASE_IDS if cid in by_id]
    for c in cases:
        if len(chosen) >= limit:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen[: max(1, limit)]


def _is_rate_limit_exception(exc: BaseException) -> bool:
    """Detect provider HTTP 429 / TPM rate-limit failures cleanly to separate them from agent failures."""
    from resilience.exceptions import CircuitBreakerOpenError, classify_failure_category, extract_status_code

    if extract_status_code(exc) == 429:
        return True
    cat = str(getattr(exc, "failure_category", None) or classify_failure_category(exc) or "").lower()
    if "rate_limit" in cat or "429" in cat:
        return True
    cls_lower = type(exc).__name__.lower()
    if "ratelimit" in cls_lower:
        return True
    msg_lower = str(exc).lower()
    if "rate limit" in msg_lower or "rate_limit_exceeded" in msg_lower or "tokens per minute" in msg_lower or "error code: 429" in msg_lower:
        return True
    if isinstance(exc, CircuitBreakerOpenError):
        return True
    return False


BENCHMARK_IDENTITY_NAMESPACE = uuid.UUID("c4b7f8d2-91a4-4e3f-8b5a-3e6d1c8f90a2")


def get_benchmark_user_id(case_id: str = "default") -> str:
    """Generate a dedicated deterministic internal UUIDv5 for isolated benchmark execution."""
    return str(uuid.uuid5(BENCHMARK_IDENTITY_NAMESPACE, f"agentforge-benchmark:{case_id}"))


class BenchmarkRunner:
    """
    Reproducible real-world & ablation benchmark runner preserving production state.
    """

    def __init__(
        self,
        *,
        datasets_dir: str = DEFAULT_DATASETS_DIR,
        results_dir: str = DEFAULT_RESULTS_DIR,
        override_llm: Any = None,
        override_judge_llm: Any = None,
        is_mocked: bool = False,
    ):
        self.datasets_dir = datasets_dir
        self.results_dir = results_dir
        self._override_llm = override_llm
        self._override_judge_llm = override_judge_llm
        self._is_mocked = is_mocked
        self._case_rag_ctx = threading.local()

    @contextmanager
    def _isolated_execution_environment(
        self,
        *,
        model_spec: ModelBenchmarkSpec,
        ablation_mode: str,
        local_only: bool,
        temp_root_dir: str,
        checkpoint_db_path: str,
        approval_db_path: str,
    ) -> Iterator[None]:
        """
        Temporarily bind benchmark LLM, ablation switches, zero-cost local guards, and isolated
        temporary SQLite + profile/upload/Chroma/memory fixtures, restoring production state cleanly on exit.
        """
        import agent as agent_mod
        import agents.router_agent as router_mod
        import approval
        import chroma_store as chroma_store_mod
        import mcp_server as mcp_server_mod
        import research_agent as res_mod
        from security.ownership import validate_owner_id
        import tools as tools_mod
        import workflow as wf_mod

        orig_agent_llm = agent_mod.llm
        orig_wf_llm = wf_mod.llm
        orig_router_llm = router_mod.llm
        orig_eval_judge_llm = getattr(wf_mod.task_evaluator, "_judge_llm", None)
        orig_retrieve_mem = wf_mod.retrieve_agent_memory
        orig_store_mem = wf_mod.store_agent_memory
        orig_rag_status = wf_mod.retrieve_research_context_status
        orig_eval_env = os.environ.get("EVALUATION_ENABLED")
        orig_eval_timeout_env = os.environ.get("EVALUATION_TIMEOUT_SECONDS")
        orig_tavily = getattr(tools_mod, "tavily", None)
        orig_mcp_tavily_getter = mcp_server_mod._get_tavily_client
        orig_mcp_transport = getattr(wf_mod.mcp_client_manager, "transport", None)
        orig_checkpoint_db_setting = wf_mod.checkpoint_manager._explicit_db_path
        orig_approval_db_setting = approval.approval_store._explicit_db_path

        temp_storage_vars = {
            "AGENTFORGE_PROFILE_ROOT": os.path.join(temp_root_dir, "profiles"),
            "AGENTFORGE_OWNERSHIP_DB_PATH": os.path.join(temp_root_dir, "ownership.sqlite3"),
            "AGENTFORGE_IDENTITY_DB_PATH": os.path.join(temp_root_dir, "identities.sqlite3"),
            "AGENTFORGE_UPLOAD_ROOT": os.path.join(temp_root_dir, "uploads"),
            "AGENTFORGE_CHAT_MEMORY_DB_PATH": os.path.join(temp_root_dir, "chat_chroma"),
            "AGENTFORGE_AGENT_MEMORY_DB_PATH": os.path.join(temp_root_dir, "agent_chroma"),
            "AGENTFORGE_RESEARCH_DB_PATH": os.path.join(temp_root_dir, "research_chroma"),
        }
        orig_storage_env = {key: os.environ.get(key) for key in temp_storage_vars}

        bench_mem_lock = threading.Lock()
        bench_agent_memories: Dict[tuple[str, str], List[str]] = {}
        network_guard = None

        def _isolated_retrieve_mem(agent_type: str, _query: str, n_results: int = 3, *, user_id: str) -> List[str]:
            owner = validate_owner_id(user_id)
            if ablation_mode == "no_memory":
                return []
            with bench_mem_lock:
                return list(bench_agent_memories.get((owner, agent_type), []))[-n_results:]

        def _isolated_store_mem(agent_type: str, text: str, *, user_id: str) -> None:
            owner = validate_owner_id(user_id)
            if ablation_mode == "no_memory":
                return
            with bench_mem_lock:
                bench_agent_memories.setdefault((owner, agent_type), []).append(str(text))

        def _isolated_rag_status(query: str, n_results: int = 3, *, user_id: str) -> Dict[str, Any]:
            owner = validate_owner_id(user_id)
            if ablation_mode == "no_rag":
                return {"status": "empty", "chunks": [], "error": None}
            ctx_owner = getattr(self._case_rag_ctx, "owner_id", None)
            if ctx_owner != owner:
                return {"status": "empty", "chunks": [], "error": None}
            chunks = getattr(self._case_rag_ctx, "chunks", None)
            if isinstance(chunks, list) and len(chunks) > 0:
                return {"status": "success", "chunks": list(chunks)[:n_results], "error": None}
            return {"status": "empty", "chunks": [], "error": None}

        target_llm = (
            self._override_llm
            if self._override_llm is not None
            else build_benchmark_llm(model_spec, disable_fallback=True)
        )

        try:
            for env_key, env_val in temp_storage_vars.items():
                if env_key.endswith("_ROOT") or env_key.endswith("_chroma"):
                    os.makedirs(env_val, exist_ok=True)
                os.environ[env_key] = env_val
            approval.approval_store.initialize(db_path=approval_db_path, force=True)
            wf_mod.app_workflow.rebuild(db_path=checkpoint_db_path, force=True)
            agent_mod.llm = target_llm
            wf_mod.llm = target_llm
            router_mod.llm = target_llm
            wf_mod.task_evaluator._judge_llm = target_llm
            wf_mod.retrieve_agent_memory = _isolated_retrieve_mem
            wf_mod.store_agent_memory = _isolated_store_mem
            wf_mod.retrieve_research_context_status = _isolated_rag_status
            if local_only:
                from benchmarks.offline_guard import local_network_only
                network_guard = local_network_only()
                network_guard.__enter__()
                # Zero-cost guards: prevent external search calls through either
                # the legacy tool registry or the direct MCP server path.
                tools_mod.tavily = None
                mcp_server_mod._get_tavily_client = lambda: None
                wf_mod.mcp_client_manager.transport = "direct"
            if model_spec.provider == "ollama":
                os.environ["EVALUATION_TIMEOUT_SECONDS"] = str(max(120.0, float(model_spec.timeout_seconds)))
            if ablation_mode == "no_eval_refinement":
                os.environ["EVALUATION_ENABLED"] = "false"
            yield
        finally:
            if network_guard is not None:
                network_guard.__exit__(None, None, None)
            chroma_store_mod.close_clients_under(temp_root_dir)
            for env_key, orig_val in orig_storage_env.items():
                if orig_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = orig_val
            if orig_eval_env is None:
                os.environ.pop("EVALUATION_ENABLED", None)
            else:
                os.environ["EVALUATION_ENABLED"] = orig_eval_env
            if orig_eval_timeout_env is None:
                os.environ.pop("EVALUATION_TIMEOUT_SECONDS", None)
            else:
                os.environ["EVALUATION_TIMEOUT_SECONDS"] = orig_eval_timeout_env
            tools_mod.tavily = orig_tavily
            mcp_server_mod._get_tavily_client = orig_mcp_tavily_getter
            if orig_mcp_transport is not None:
                wf_mod.mcp_client_manager.transport = orig_mcp_transport
            agent_mod.llm = orig_agent_llm
            wf_mod.llm = orig_wf_llm
            router_mod.llm = orig_router_llm
            wf_mod.task_evaluator._judge_llm = orig_eval_judge_llm
            wf_mod.retrieve_agent_memory = orig_retrieve_mem
            wf_mod.store_agent_memory = orig_store_mem
            wf_mod.retrieve_research_context_status = orig_rag_status
            wf_mod.checkpoint_manager.close()
            approval.approval_store.close()
            # Restore the persistent production stores after the temporary benchmark DBs
            # close; otherwise the global workflow keeps a SqliteSaver backed by a closed
            # connection and later requests/tests fail with "Cannot operate on a closed database".
            wf_mod.checkpoint_manager._explicit_db_path = orig_checkpoint_db_setting
            approval.approval_store._explicit_db_path = orig_approval_db_setting
            wf_mod.app_workflow.rebuild(force=True)

    def _run_single_case(
        self,
        *,
        case: BenchmarkCase,
        run_id: str,
        model_spec: ModelBenchmarkSpec,
        ablation_mode: str,
        judge: IndependentBenchmarkEvaluator,
        run_llm_judge: bool,
    ) -> BenchmarkCaseResult:
        import workflow as wf_mod

        req_id = f"bench_{case.case_id}_{secrets.token_hex(4)}"
        session_id = f"{run_id}_{case.case_id}"
        thread_id = f"thr_{run_id}_{case.case_id}"
        benchmark_user_id = get_benchmark_user_id(case.case_id)
        synthetic = case.synthetic_context or {}
        resume_text = str(synthetic.get("resume_text") or "")
        synthetic_chunks = list(synthetic.get("research_chunks") or [])
        from benchmarks.resources import ResourceSampler, local_resource_snapshot, ollama_runtime_info
        resource_before = (
            local_resource_snapshot(include_gpu=True)
            if model_spec.provider == "ollama" and not self._is_mocked
            else {"status": "unavailable_for_mocked_or_nonlocal_execution"}
        )

        # Bind thread-local synthetic research chunks and expected owner cleanly for concurrent cases
        self._case_rag_ctx.chunks = synthetic_chunks
        self._case_rag_ctx.owner_id = benchmark_user_id

        sampler = ResourceSampler() if model_spec.provider == "ollama" and not self._is_mocked else None
        resource_during: Dict[str, Any] = {"status": "unavailable_for_mocked_or_nonlocal_execution"}
        sampler_started = False
        if sampler is not None:
            sampler.start()
            sampler_started = True
        start_perf = time.perf_counter()
        try:
            wf_mod.checkpoint_manager.register_thread_owner(thread_id, benchmark_user_id)
            with start_request_trace(request_id=req_id, session_id=session_id, user_id=benchmark_user_id) as trace_ctx:
                wf_input = {
                    "user_input": case.query,
                    "user_prompt": case.query,
                    "resume_text": resume_text,
                    "max_tool_iterations": 5,
                    "tool_execution_history": [],
                    "evaluation_attempt": 0,
                    "evaluation_history": [],
                    "session_id": session_id,
                    "request_id": req_id,
                    "thread_id": thread_id,
                    "authenticated_user_id": benchmark_user_id,
                }
                run_cfg = {
                    "configurable": {
                        "thread_id": thread_id,
                        "owner_user_id": benchmark_user_id,
                    },
                    "callbacks": trace_ctx.get_langchain_callbacks(),
                    "metadata": trace_ctx.get_langchain_metadata(),
                }
                wf_out = wf_mod.app_workflow.invoke(wf_input, config=run_cfg)

            latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            if sampler is not None:
                resource_during = sampler.stop()
                sampler_started = False
            resource_after = (
                local_resource_snapshot(include_gpu=True)
                if model_spec.provider == "ollama" and not self._is_mocked
                else {"status": "unavailable_for_mocked_or_nonlocal_execution"}
            )
            runtime_info = (
                ollama_runtime_info(model_spec.model_name)
                if model_spec.provider == "ollama" and not self._is_mocked else {}
            )
            obs = trace_ctx.build_observability_summary()

            actual_agent = str(wf_out.get("selected_agent") or "unknown").strip().lower()
            response_text = str(wf_out.get("response") or "")
            tool_history = list(wf_out.get("tool_execution_history") or [])
            retrieved_chunks = list(wf_out.get("retrieved_chunks") or [])
            rag_status = wf_out.get("rag_status")
            phase5_eval = wf_out.get("evaluation")

            obj = evaluate_objective_case(
                case=case,
                actual_agent=actual_agent,
                response_text=response_text,
                tool_history=tool_history,
                retrieved_chunks=retrieved_chunks,
                rag_status=rag_status,
                resume_text=resume_text,
                latency_ms=latency_ms,
                llm_call_count=int(obs.get("llm_call_count") or 0),
                tokens_available=bool(obs.get("tokens_available")),
                input_tokens=obs.get("prompt_tokens"),
                output_tokens=obs.get("completion_tokens"),
                total_tokens=obs.get("total_tokens"),
                model_spec=model_spec,
            )

            judge_metrics = judge.evaluate(
                case=case,
                response_text=response_text,
                tool_history=tool_history,
                retrieved_chunks=retrieved_chunks,
                resume_text=resume_text,
                phase5_eval=phase5_eval if isinstance(phase5_eval, dict) else None,
                actual_agent=actual_agent,
                run_judge=run_llm_judge,
            )

            return BenchmarkCaseResult(
                run_id=run_id,
                case_id=case.case_id,
                category=case.category,
                difficulty=case.difficulty,
                expected_agent=case.expected_agent,
                actual_agent=actual_agent,
                router_output=redact_sensitive_text(str(wf_out.get("router_output") or ""))[:300],
                final_response=redact_sensitive_text(response_text),
                phase5_evaluation=phase5_eval if isinstance(phase5_eval, dict) else {},
                resource_measurements={
                    "before_workflow": resource_before,
                    "during_workflow": resource_during,
                    "after_workflow": resource_after,
                    "ollama_runtime_after_workflow": runtime_info,
                    "workflow_latency_ms": latency_ms,
                },
                run_status="completed",
                model_provider=model_spec.provider,
                model_name=model_spec.model_name,
                ablation_mode=ablation_mode,
                response_preview=redact_sensitive_text(response_text)[:600],
                tool_outputs_summary=[
                    {"tool_name": t.get("tool_name"), "status": t.get("status")} for t in tool_history
                ],
                objective=obj,
                automated_judge=judge_metrics,
            )
        except Exception as exc:
            if sampler is not None and sampler_started:
                resource_during = sampler.stop()
            latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            is_rate_limited = _is_rate_limit_exception(exc)
            cat = "rate_limit_http_429" if is_rate_limited else (getattr(exc, "failure_category", None) or type(exc).__name__)
            status_val = "rate_limited" if is_rate_limited else "failed"
            judge_status = "skipped_rate_limited" if is_rate_limited else "skipped_due_to_failure"
            return BenchmarkCaseResult(
                run_id=run_id,
                case_id=case.case_id,
                category=case.category,
                difficulty=case.difficulty,
                expected_agent=case.expected_agent,
                actual_agent="rate_limited" if is_rate_limited else "error",
                run_status=status_val,
                model_provider=model_spec.provider,
                model_name=model_spec.model_name,
                ablation_mode=ablation_mode,
                error_category=str(cat),
                error_message=redact_sensitive_text(exc)[:300],
                objective=CaseObjectiveMetrics(
                    routing_correct=None if is_rate_limited else False,
                    expected_tools=list(case.expected_tools),
                    response_latency_ms=latency_ms,
                ),
                automated_judge=CaseJudgeMetrics(
                    benchmark_judge_status=judge_status,
                    explanation=f"{'Rate limit exhausted retries' if is_rate_limited else 'Task execution failed'}: {redact_sensitive_text(exc)[:200]}",
                ),
            )
        finally:
            self._case_rag_ctx.chunks = None
            self._case_rag_ctx.owner_id = None

    def run(
        self,
        *,
        model_spec_id: Optional[str] = None,
        judge_model_spec_id: Optional[str] = None,
        temperature: float = 0.0,
        concurrency: int = 1,
        ablation_mode: str = "full",
        categories: Optional[List[str]] = None,
        case_ids: Optional[List[str]] = None,
        limit: Optional[int] = None,
        smoke: bool = False,
        pilot: bool = False,
        case_delay_seconds: float = 0.0,
        local_only: Optional[bool] = None,
        min_available_ram_gb: Optional[float] = None,
        run_llm_judge: bool = True,
        generate_report: bool = True,
    ) -> BenchmarkRunSummary:
        """
        Execute benchmark cases and write immutable artifacts to `benchmarks/results/<run_id>/`.
        Defaults to strict zero-cost `local_only=True` for live execution unless overridden.
        """
        if ablation_mode not in ABLATION_MODES:
            raise ValueError(f"Unsupported ablation_mode '{ablation_mode}'. Choose from {ABLATION_MODES}.")

        # Live benchmark execution is always local. The only cloud-shaped model specs
        # accepted by tests are paired with explicitly mocked LLMs and never call a provider.
        if not self._is_mocked and local_only is False:
            raise RuntimeError("Strict zero-cost policy forbids disabling local_only for a live benchmark.")
        eff_local_only = not self._is_mocked
        eff_concurrency = 1 if eff_local_only else max(1, min(8, int(concurrency)))
        eff_case_delay = max(0.0, float(case_delay_seconds))
        spec = get_model_spec(model_spec_id, temperature=temperature, local_only=eff_local_only)
        if eff_local_only and spec.provider != "ollama":
            raise RuntimeError(
                f"Zero-cost local_only policy forbids cloud provider '{spec.provider}'. "
                "Select an installed Ollama model (e.g., ollama_mistral, ollama_gemma3_4b, ollama_llama3)."
            )
        if eff_local_only and (self._override_llm is not None or self._override_judge_llm is not None):
            raise RuntimeError("Live local benchmark runs cannot use injected model overrides.")
        memory_preflight = {"status": "skipped_for_mocked_execution"}
        if eff_local_only:
            from benchmarks.resources import preflight_memory_safety
            env_threshold = os.getenv("BENCHMARK_MIN_AVAILABLE_RAM_GB")
            if min_available_ram_gb is not None:
                memory_threshold = float(min_available_ram_gb)
                threshold_source = "command_argument"
            elif env_threshold:
                memory_threshold = float(env_threshold)
                threshold_source = "BENCHMARK_MIN_AVAILABLE_RAM_GB"
            else:
                memory_threshold = float(spec.estimated_ram_gb or 4.0)
                threshold_source = "model_catalog_estimated_ram_gb" if spec.estimated_ram_gb else "default_4_gb"
            memory_preflight = preflight_memory_safety(min_available_ram_gb=memory_threshold)
            memory_preflight["threshold_source"] = threshold_source
            memory_preflight["model_memory_estimate_gb"] = spec.estimated_ram_gb
            memory_preflight["model_memory_estimate_note"] = "Catalog estimate; distinct from measured Python RSS and Ollama resident model size."
        all_cases, dataset_checksum = load_benchmark_dataset(self.datasets_dir, categories=categories)

        if case_ids:
            wanted = {cid.strip() for cid in case_ids if cid.strip()}
            by_id = {c.case_id: c for c in all_cases}
            cases = [by_id[cid] for cid in case_ids if cid in by_id]
            if not cases:
                cases = [c for c in all_cases if c.case_id in wanted]
        elif smoke:
            cases = _select_smoke_cases(all_cases, limit=limit or 3)
        elif pilot:
            cases = _select_pilot_cases(all_cases, limit=limit or 10)
        elif limit is not None:
            cases = all_cases[: max(1, int(limit))]
        else:
            cases = all_cases

        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{ts_tag}_{spec.spec_id}_{ablation_mode}_{secrets.token_hex(3)}"
        run_dir = os.path.join(self.results_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        start_ts = datetime.now(timezone.utc).isoformat()
        prompt_ver = compute_prompt_version()
        git_commit = _get_git_commit()

        judge_spec: Optional[ModelBenchmarkSpec] = None
        if self._override_judge_llm is None and self._override_llm is None:
            if judge_model_spec_id:
                judge_spec = get_model_spec(judge_model_spec_id, temperature=0.0, local_only=eff_local_only)
            else:
                judge_spec = spec

        judge = IndependentBenchmarkEvaluator(
            judge_llm=self._override_judge_llm or self._override_llm,
            judge_spec=judge_spec,
            local_only=eff_local_only,
        )

        case_results: List[BenchmarkCaseResult] = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            cp_db = os.path.join(tmp_dir, "bench_checkpoints.db")
            ap_db = os.path.join(tmp_dir, "bench_approvals.db")

            with self._isolated_execution_environment(
                model_spec=spec,
                ablation_mode=ablation_mode,
                local_only=eff_local_only,
                temp_root_dir=tmp_dir,
                checkpoint_db_path=cp_db,
                approval_db_path=ap_db,
            ):
                if eff_concurrency == 1:
                    for idx, c in enumerate(cases):
                        if idx > 0 and eff_case_delay > 0:
                            time.sleep(eff_case_delay)
                        case_results.append(
                            self._run_single_case(
                                case=c,
                                run_id=run_id,
                                model_spec=spec,
                                ablation_mode=ablation_mode,
                                judge=judge,
                                run_llm_judge=run_llm_judge,
                            )
                        )
                else:
                    ordered_map: Dict[str, BenchmarkCaseResult] = {}
                    with ThreadPoolExecutor(max_workers=eff_concurrency) as pool:
                        fut_map = {
                            pool.submit(
                                self._run_single_case,
                                case=c,
                                run_id=run_id,
                                model_spec=spec,
                                ablation_mode=ablation_mode,
                                judge=judge,
                                run_llm_judge=run_llm_judge,
                            ): c.case_id
                            for c in cases
                        }
                        for fut in as_completed(fut_map):
                            cid = fut_map[fut]
                            ordered_map[cid] = fut.result()
                    case_results = [ordered_map[c.case_id] for c in cases]

        end_ts = datetime.now(timezone.utc).isoformat()
        from benchmarks.resources import local_resource_snapshot, ollama_runtime_info
        resource_meta = local_resource_snapshot()
        if spec.provider == "ollama":
            resource_meta.update(ollama_runtime_info(spec.model_name))
        env_meta = {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "hf_hub_offline": os.getenv("HF_HUB_OFFLINE", "unset"),
            "resource_measurements": resource_meta,
            "memory_preflight": memory_preflight,
            "resource_measurement_scope": "per-case Python-process and system RAM before/during/after workflow; Ollama resident model size and placement sampled after workflow; unavailable fields are null",
        }
        cfg_meta = {
            "model_spec": spec.to_safe_dict(),
            "ablation_mode": ablation_mode,
            "run_llm_judge": run_llm_judge,
            "smoke_mode": smoke,
            "pilot_mode": pilot,
            "case_delay_seconds": eff_case_delay,
            "dataset_total_available": len(all_cases),
            "min_available_ram_gb": memory_preflight.get("min_available_ram_gb"),
        }

        summary = aggregate_run_summary(
            run_id=run_id,
            dataset_checksum=dataset_checksum,
            git_commit=git_commit,
            model_spec_id=spec.spec_id,
            model_provider=spec.provider,
            model_name=spec.model_name,
            prompt_version=prompt_ver,
            temperature=spec.temperature,
            concurrency=eff_concurrency,
            ablation_mode=ablation_mode,
            smoke_mode=smoke,
            is_mocked=self._is_mocked,
            start_timestamp=start_ts,
            end_timestamp=end_ts,
            environment=env_meta,
            config=cfg_meta,
            pricing_source=spec.pricing_source,
            pricing_date=spec.pricing_date,
            case_results=case_results,
        )

        self._persist_run_artifacts(run_dir=run_dir, summary=summary, case_results=case_results)
        if generate_report:
            charts = generate_run_charts(summary=summary, case_results=case_results, output_dir=os.path.join(run_dir, "charts"))
            generate_markdown_report(
                summary=summary,
                case_results=case_results,
                chart_paths=charts,
                output_path=os.path.join(run_dir, "report.md"),
            )

        return summary

    def _persist_run_artifacts(
        self,
        *,
        run_dir: str,
        summary: BenchmarkRunSummary,
        case_results: List[BenchmarkCaseResult],
    ) -> None:
        # 1. Per-case JSONL
        with open(os.path.join(run_dir, "results.jsonl"), "w", encoding="utf-8") as f:
            for item in case_results:
                f.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=True) + "\n")

        # 2. Summary JSON
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            f.write(summary.model_dump_json(indent=2))

        # 3. Aggregate & Agent-wise CSV
        with open(os.path.join(run_dir, "summary.csv"), "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "scope", "total_cases", "completed_cases", "failed_cases", "rate_limited_cases", "skipped_cases",
                "deterministic_completion_rate", "routing_accuracy", "tool_execution_success_rate",
                "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "total_tokens",
                "avg_judge_requirement_coverage", "avg_judge_relevance", "avg_judge_groundedness",
            ])
            om = summary.objective_metrics
            jm = summary.automated_judge_metrics
            writer.writerow([
                "overall", summary.total_cases, summary.completed_cases, summary.failed_cases, summary.rate_limited_cases, summary.skipped_cases,
                om.deterministic_completion_rate, om.agent_routing_accuracy, om.tool_execution_success_rate,
                om.avg_latency_ms, om.p50_latency_ms, om.p95_latency_ms, om.total_tokens,
                jm.avg_requirement_coverage, jm.avg_relevance, jm.avg_groundedness,
            ])
            for agent_name, ab in summary.agent_breakdown.items():
                writer.writerow([
                    f"agent:{agent_name}", ab.total_cases, ab.completed_cases, ab.failed_cases, ab.rate_limited_cases, ab.skipped_cases,
                    ab.deterministic_completion_rate, ab.routing_accuracy, ab.tool_execution_success_rate,
                    ab.avg_latency_ms, ab.p50_latency_ms, ab.p95_latency_ms, ab.total_tokens,
                    ab.avg_judge_requirement_coverage, ab.avg_judge_relevance, ab.avg_judge_groundedness,
                ])

        # 4. Per-case CSV
        with open(os.path.join(run_dir, "cases.csv"), "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "case_id", "category", "difficulty", "expected_agent", "actual_agent", "run_status",
                "routing_correct", "deterministic_passed", "latency_ms", "llm_calls", "tool_calls",
                "total_tokens", "cost_usd", "judge_req_coverage", "judge_relevance", "judge_groundedness",
            ])
            for c in case_results:
                writer.writerow([
                    c.case_id, c.category, c.difficulty, c.expected_agent, c.actual_agent, c.run_status,
                    c.objective.routing_correct, c.objective.deterministic_passed, c.objective.response_latency_ms,
                    c.objective.llm_call_count, c.objective.tool_call_count, c.objective.total_tokens,
                    c.objective.cost_usd, c.automated_judge.requirement_coverage,
                    c.automated_judge.relevance, c.automated_judge.groundedness,
                ])

        # 5. Append-only history index (never overwrites prior runs)
        hist_path = os.path.join(self.results_dir, "history.jsonl")
        hist_entry = {
            "run_id": summary.run_id,
            "run_dir": os.path.relpath(run_dir, self.results_dir),
            "timestamp": summary.start_timestamp,
            "model_spec_id": summary.model_spec_id,
            "model_provider": summary.model_provider,
            "model_name": summary.model_name,
            "ablation_mode": summary.ablation_mode,
            "smoke_mode": summary.smoke_mode,
            "is_mocked": summary.is_mocked,
            "total_cases": summary.total_cases,
            "completed_cases": summary.completed_cases,
            "failed_cases": summary.failed_cases,
            "rate_limited_cases": summary.rate_limited_cases,
            "deterministic_completion_rate": summary.objective_metrics.deterministic_completion_rate,
            "routing_accuracy": summary.objective_metrics.agent_routing_accuracy,
            "avg_latency_ms": summary.objective_metrics.avg_latency_ms,
            "p50_latency_ms": summary.objective_metrics.p50_latency_ms,
            "p95_latency_ms": summary.objective_metrics.p95_latency_ms,
            "total_tokens": summary.objective_metrics.total_tokens,
            "total_cost_usd": summary.objective_metrics.total_cost_usd,
        }
        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(hist_entry, ensure_ascii=True) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run AgentForge AI Milestone 1 Benchmarks (Zero-Cost Local Ollama Default).")
    parser.add_argument("--model", default=None, help="Model spec id or name (e.g., ollama_gemma3_4b, ollama_mistral, ollama_llama3)")
    parser.add_argument("--judge-model", default=None, help="Optional separate local Ollama judge model spec id")
    parser.add_argument("--temperature", type=float, default=0.0, help="Inference temperature (default 0.0)")
    parser.add_argument("--concurrency", type=int, default=1, help="Worker concurrency (kept 1 in local_only mode)")
    parser.add_argument("--ablation", default="full", choices=list(ABLATION_MODES), help="Ablation configuration")
    parser.add_argument("--smoke", action="store_true", help="Run a small 3-case local smoke test instead of full dataset")
    parser.add_argument("--pilot", action="store_true", help="Run a controlled 10-case representative pilot across all 4 agents")
    parser.add_argument("--case-ids", default=None, help="Comma-separated exact case IDs to execute")
    parser.add_argument("--case-delay", type=float, default=0.0, help="Optional cooldown seconds between cases")
    parser.add_argument("--limit", type=int, default=None, help="Maximum cases to run")
    parser.add_argument("--no-judge", action="store_true", help="Skip independent LLM judge step")
    parser.add_argument("--min-available-ram-gb", type=float, default=None,
                        help="Minimum system available RAM required before live local inference (default: Ollama model RAM estimate)")
    args = parser.parse_args(argv)

    parsed_case_ids = [c.strip() for c in args.case_ids.split(",") if c.strip()] if args.case_ids else None
    runner = BenchmarkRunner()
    summary = runner.run(
        model_spec_id=args.model,
        judge_model_spec_id=args.judge_model,
        temperature=args.temperature,
        concurrency=args.concurrency,
        ablation_mode=args.ablation,
        case_ids=parsed_case_ids,
        limit=args.limit,
        smoke=args.smoke,
        pilot=args.pilot,
        case_delay_seconds=args.case_delay,
        local_only=True,
        run_llm_judge=not args.no_judge,
        min_available_ram_gb=args.min_available_ram_gb,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
