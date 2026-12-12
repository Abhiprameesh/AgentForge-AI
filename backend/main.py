from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict
import asyncio
import base64
from contextlib import asynccontextmanager
import glob
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import uuid

# Ensure ffmpeg is in PATH for Whisper on Windows
if not shutil.which("ffmpeg"):
    candidate_paths = glob.glob(
        os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\*\bin")
    )
    for p in candidate_paths:
        if os.path.exists(p) and p not in os.environ.get("PATH", ""):
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
            break

import whisper
import edge_tts

from logging_config import configure_logging, get_logger
from agent import llm
from approval.approval_manager import approval_manager
from approval.approval_policy import approval_policy_engine, hitl_enabled
from approval.approval_store import approval_store
from approval.exceptions import ApprovalError
from approval.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ApprovalStatus,
    PendingApprovalSummary,
    PendingApprovalsListResponse,
)
from checkpointing import ThreadOwnershipError, checkpoint_manager, generate_thread_id
from embedding_service import embedding_service
from research_agent import store_research_paper
from workflow import app_workflow

from vector_memory import store_memory, retrieve_memory

from profile_memory import (
    save_profile,
    load_profile
)
from mcp_client import mcp_client_manager
from observability.langfuse_client import langfuse_manager
from observability.tracing import start_request_trace
from resilience.circuit_breaker import circuit_breaker_registry
from resilience.exceptions import CircuitBreakerOpenError, OperationTimeoutError, classify_failure_category
from resilience.retry import aexecute_with_retry
from resilience.timeout import (
    compute_graph_deadline,
    get_timeout_config,
    run_async_with_timeout,
    run_sync_with_timeout,
)
from security.audit_logger import redact_sensitive_text
from security.authentication import require_permissions
from security.identity import AuthenticatedUser
from security.ownership import get_ownership_registry
from document_store import get_document_store
from security.request_context import authenticated_user_context
from security.policy_engine import policy_engine
from security.validators import FilesystemSecurityError, filesystem_guard


configure_logging()
logger = get_logger("main")


def _assert_thread_owner(thread_id: str, user_id: str) -> None:
    try:
        checkpoint_manager.assert_thread_owner(thread_id, user_id)
    except ThreadOwnershipError as exc:
        raise HTTPException(status_code=404, detail="Thread or approval not found.") from exc


def _analyze_owned_resume(document_id: str, user_id: str) -> str:
    from tools import analyze_resume
    with authenticated_user_context(user_id):
        return analyze_resume.invoke({"document_id": document_id})


def _register_owned_thread(request: Request, thread_id: str, user_id: str) -> None:
    checkpoint_manager.register_thread_owner(thread_id, user_id)
    get_ownership_registry(request.app).register_thread(thread_id, user_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure designated upload workspace exists
    _ = filesystem_guard.upload_dir

    # Pre-warm single shared embedding model cleanly without duplicating weights
    try:
        await asyncio.to_thread(embedding_service.get_model)
    except Exception as e:
        logger.warning(
            f"Shared embedding model pre-warm warning: {redact_sensitive_text(e)}",
            extra={"failure_category": "embedding_init_error"},
        )

    # Initialize Langfuse observability client (fail-open if unconfigured)
    try:
        langfuse_manager.initialize()
    except Exception as e:
        logger.warning(
            f"Langfuse initialization error: {redact_sensitive_text(e)}",
            extra={"failure_category": "observability_init_error"},
        )

    # Initialize MCP client and discover tools
    try:
        await mcp_client_manager.initialize()
        logger.info("MCP Client Manager initialized successfully.")
    except Exception as e:
        logger.warning(
            f"MCP Client Manager initialization error: {redact_sensitive_text(e)}",
            extra={"failure_category": "mcp_connection_error"},
        )

    # Initialize persistent Phase 6 SQLite checkpoint & approval stores
    try:
        checkpoint_manager.initialize()
        approval_store.initialize()
        logger.info("HITL SQLite checkpointing and approval stores initialized.")
    except Exception as e:
        logger.error(
            f"Phase 6 SQLite initialization error: {redact_sensitive_text(e)}",
            extra={"failure_category": "hitl_init_error"},
        )

    yield

    # Shutdown Phase 6 SQLite stores cleanly
    try:
        checkpoint_manager.close()
        approval_store.close()
    except Exception as e:
        logger.warning(
            f"Phase 6 SQLite close error: {redact_sensitive_text(e)}",
            extra={"failure_category": "hitl_close_error"},
        )

    # Shutdown MCP client connections cleanly
    try:
        await mcp_client_manager.close()
        logger.info("MCP Client Manager shut down cleanly.")
    except Exception as e:
        logger.warning(
            f"MCP Client Manager close error: {redact_sensitive_text(e)}",
            extra={"failure_category": "mcp_close_error"},
        )

    # Flush and shutdown Langfuse cleanly
    try:
        langfuse_manager.shutdown()
    except Exception as e:
        logger.warning(
            f"Langfuse shutdown error: {redact_sensitive_text(e)}",
            extra={"failure_category": "observability_shutdown_error"},
        )


app = FastAPI(title="AgentForge AI Backend", lifespan=lifespan)

# Load Whisper model globally to save time
logger.info("Loading Whisper model...")
try:
    whisper_model = whisper.load_model("base")
    logger.info("Whisper model loaded!")
except Exception as e:
    logger.warning(
        f"Failed to load whisper model. Audio transcription might fail: {redact_sensitive_text(e)}",
        extra={"failure_category": "whisper_init_error"},
    )
    whisper_model = None


# INPUT MODEL
class UserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str | None = None
    audio_data: str | None = None
    document_id: str | None = None
    doc_type: str = "Resume"
    session_id: str | None = None


async def _invoke_workflow_with_deadline(
    payload: object,
    *,
    run_config: dict,
    deadline_seconds: float,
) -> dict:
    """Invoke compiled LangGraph workflow with async-to-sync fallback under deadline."""
    try:
        return await run_async_with_timeout(
            app_workflow.ainvoke(payload, config=run_config),
            deadline_seconds,
            operation_name="langgraph_workflow",
        )
    except (NotImplementedError, TypeError):
        return await asyncio.to_thread(
            run_sync_with_timeout,
            app_workflow.invoke,
            deadline_seconds,
            payload,
            operation_name="langgraph_workflow_sync",
            config=run_config,
        )


def _extract_interrupt_payload(workflow_result: dict) -> dict | None:
    """Extract sanitized interrupt payload when LangGraph pauses for HITL approval."""
    interrupts = workflow_result.get("__interrupt__")
    if not interrupts or not isinstance(interrupts, (list, tuple)):
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return dict(val) if isinstance(val, dict) else {"value": str(val)}


@app.get("/health")
async def health_endpoint():
    return {
        "status": "ok",
        "hitl_enabled": hitl_enabled(),
        "auth_mode": approval_policy_engine.get_auth_mode_label(),
    }


@app.post("/documents")
async def upload_document_endpoint(
    file: UploadFile = File(...),
    user: AuthenticatedUser = Depends(require_permissions("documents:write")),
):
    content = await file.read(10 * 1024 * 1024 + 1)
    document_id = get_document_store().save(user.user_id, content, file.filename or "document.pdf")
    return {"document_id": document_id, "filename": os.path.basename(file.filename or "document.pdf")}


@app.delete("/documents/{document_id}")
async def delete_document_endpoint(
    document_id: str,
    user: AuthenticatedUser = Depends(require_permissions("documents:delete")),
):
    get_document_store().delete(user.user_id, document_id)
    return {"status": "deleted", "document_id": document_id}


@app.get("/approvals/pending", response_model=PendingApprovalsListResponse)
async def list_pending_approvals_endpoint(
    request: Request,
    thread_id: str | None = None,
    user: AuthenticatedUser = Depends(require_permissions("approvals:read")),
):
    if thread_id:
        _assert_thread_owner(thread_id, user.user_id)
    summaries = approval_manager.list_pending(thread_id=thread_id, owner_user_id=user.user_id)
    return PendingApprovalsListResponse(
        count=len(summaries),
        approvals=summaries,
        auth_mode=approval_policy_engine.get_auth_mode_label(),
    )


@app.get("/approvals/{approval_id}", response_model=PendingApprovalSummary)
async def get_approval_endpoint(
    approval_id: str,
    request: Request,
    user: AuthenticatedUser = Depends(require_permissions("approvals:read")),
):
    try:
        rec = approval_manager.get_approval(approval_id, refresh_expiry=False)
        _assert_thread_owner(rec.thread_id, user.user_id)
        if rec.owner_user_id != user.user_id:
            raise HTTPException(status_code=404, detail="Approval not found.")
        return approval_manager.to_public_summary(rec)
    except ApprovalError as exc:
        raise HTTPException(status_code=exc.http_status, detail=redact_sensitive_text(str(exc)))


@app.post("/approvals/{approval_id}/approve", response_model=ApprovalDecisionResponse)
async def approve_action_endpoint(
    approval_id: str,
    request: Request,
    decision_body: ApprovalDecisionRequest | None = None,
    user: AuthenticatedUser = Depends(require_permissions("approvals:decide")),
):
    req_id = str(uuid.uuid4())[:12]
    body = decision_body or ApprovalDecisionRequest()
    auth_header = request.headers.get("authorization")
    timeouts = get_timeout_config()

    with start_request_trace(request_id=req_id, session_id="hitl_approval", user_id=user.user_id) as trace_ctx:
        try:
            target = approval_manager.get_approval(approval_id, refresh_expiry=False)
            _assert_thread_owner(target.thread_id, user.user_id)
            if target.owner_user_id != user.user_id:
                raise HTTPException(status_code=404, detail="Approval not found.")
            if body.thread_id and body.thread_id != target.thread_id:
                _assert_thread_owner(body.thread_id, user.user_id)
                raise HTTPException(status_code=404, detail="Approval not found.")
            approved_rec = approval_manager.approve(
                approval_id,
                expected_thread_id=target.thread_id,
                reason=body.reason,
                authorization_header=auth_header,
                verified_principal_id=user.user_id,
            )
        except ApprovalError as exc:
            trace_ctx.record_error(exc.failure_category, exc)
            raise HTTPException(status_code=exc.http_status, detail=redact_sensitive_text(str(exc)))
        except HTTPException:
            raise

        run_config = {
            "configurable": {
                "thread_id": approved_rec.thread_id,
                "owner_user_id": user.user_id,
            },
            "callbacks": trace_ctx.get_langchain_callbacks(),
            "metadata": trace_ctx.get_langchain_metadata(),
        }
        deadline = compute_graph_deadline(max_tool_iterations=5, config=timeouts)

        try:
            resumed_state = await _invoke_workflow_with_deadline(
                Command(resume={"approval_id": approval_id, "decision": "APPROVED"}),
                run_config=run_config,
                deadline_seconds=deadline,
            )
        except Exception as exc:
            trace_ctx.record_error("approval_resume_error", exc)
            logger.error(
                f"Failed resuming thread '{approved_rec.thread_id}': {redact_sensitive_text(exc)}",
                extra={"failure_category": "approval_resume_error"},
            )
            raise HTTPException(status_code=500, detail="Failed resuming checkpointed workflow safely.")

        final_rec = approval_manager.get_approval(approval_id, refresh_expiry=False)
        resumed_response = str(resumed_state.get("response") or final_rec.execution_result_summary or "Action completed.")
        return ApprovalDecisionResponse(
            approval_id=final_rec.approval_id,
            thread_id=final_rec.thread_id,
            status=final_rec.status,
            action_name=final_rec.action_name,
            execution_id=final_rec.execution_id,
            response=resumed_response,
            message=final_rec.execution_result_summary or f"Approval {final_rec.status.value}.",
            observability=trace_ctx.build_observability_summary(),
        )


@app.post("/approvals/{approval_id}/reject", response_model=ApprovalDecisionResponse)
async def reject_action_endpoint(
    approval_id: str,
    request: Request,
    decision_body: ApprovalDecisionRequest | None = None,
    user: AuthenticatedUser = Depends(require_permissions("approvals:decide")),
):
    req_id = str(uuid.uuid4())[:12]
    body = decision_body or ApprovalDecisionRequest()
    auth_header = request.headers.get("authorization")
    timeouts = get_timeout_config()

    with start_request_trace(request_id=req_id, session_id="hitl_approval", user_id=user.user_id) as trace_ctx:
        try:
            target = approval_manager.get_approval(approval_id, refresh_expiry=False)
            _assert_thread_owner(target.thread_id, user.user_id)
            if target.owner_user_id != user.user_id:
                raise HTTPException(status_code=404, detail="Approval not found.")
            if body.thread_id and body.thread_id != target.thread_id:
                _assert_thread_owner(body.thread_id, user.user_id)
                raise HTTPException(status_code=404, detail="Approval not found.")
            rejected_rec = approval_manager.reject(
                approval_id,
                expected_thread_id=target.thread_id,
                reason=body.reason,
                authorization_header=auth_header,
                verified_principal_id=user.user_id,
            )
        except ApprovalError as exc:
            trace_ctx.record_error(exc.failure_category, exc)
            raise HTTPException(status_code=exc.http_status, detail=redact_sensitive_text(str(exc)))
        except HTTPException:
            raise

        run_config = {
            "configurable": {
                "thread_id": rejected_rec.thread_id,
                "owner_user_id": user.user_id,
            },
            "callbacks": trace_ctx.get_langchain_callbacks(),
            "metadata": trace_ctx.get_langchain_metadata(),
        }
        deadline = compute_graph_deadline(max_tool_iterations=2, config=timeouts)

        resumed_response = None
        try:
            resumed_state = await _invoke_workflow_with_deadline(
                Command(resume={"approval_id": approval_id, "decision": "REJECTED"}),
                run_config=run_config,
                deadline_seconds=deadline,
            )
            resumed_response = str(resumed_state.get("response") or "")
        except Exception as exc:
            logger.warning(f"Rejection workflow termination note: {redact_sensitive_text(exc)}")

        final_rec = approval_manager.get_approval(approval_id, refresh_expiry=False)
        return ApprovalDecisionResponse(
            approval_id=final_rec.approval_id,
            thread_id=final_rec.thread_id,
            status=final_rec.status,
            action_name=final_rec.action_name,
            execution_id=final_rec.execution_id,
            response=resumed_response or f"Action '{final_rec.action_name}' was rejected and not executed.",
            message=final_rec.decision_reason or "Action rejected.",
            observability=trace_ctx.build_observability_summary(),
        )


# RESET MEMORY ENDPOINT
@app.post("/reset-memory")
async def reset_memory_endpoint(
    request: Request,
    user: AuthenticatedUser = Depends(require_permissions("memory:reset")),
):
    request_id = str(uuid.uuid4())[:12]
    auth_header = request.headers.get("authorization")
    try:
        if not hitl_enabled():
            from approval.approval_manager import _default_reset_all_memory_executor

            return _default_reset_all_memory_executor({"owner_user_id": user.user_id})

        thread_id = generate_thread_id()
        _register_owned_thread(request, thread_id, user.user_id)
        timeouts = get_timeout_config()
        with start_request_trace(request_id=request_id, session_id="hitl_reset", user_id=user.user_id) as trace_ctx:
            wf_input = {
                "user_input": "Reset all persistent memory and uploaded files.",
                "user_prompt": "Reset all persistent memory and uploaded files.",
                "thread_id": thread_id,
                "request_id": request_id,
                "session_id": "reset_memory",
                "authenticated_user_id": user.user_id,
                "authorization_header": auth_header,
                "pending_action": {
                    "action_name": "reset_all_memory",
                    "action_arguments": {"scope": "all_collections_profile_uploads"},
                    "continue_to_agent_after_decision": False,
                },
            }
            run_config = {
                "configurable": {"thread_id": thread_id},
                "callbacks": trace_ctx.get_langchain_callbacks(),
                "metadata": trace_ctx.get_langchain_metadata(),
            }
            wf_result = await _invoke_workflow_with_deadline(
                wf_input,
                run_config=run_config,
                deadline_seconds=compute_graph_deadline(max_tool_iterations=1, config=timeouts),
            )
            interrupt_info = _extract_interrupt_payload(wf_result)
            if interrupt_info:
                approval_id = str(interrupt_info.get("approval_id") or "")
                pub_summary = (
                    approval_manager.to_public_summary(approval_manager.get_approval(approval_id)).model_dump(mode="json")
                    if approval_id
                    else interrupt_info
                )
                return JSONResponse(
                    status_code=202,
                    content={
                        "status": "PENDING_APPROVAL",
                        "approval_id": approval_id,
                        "thread_id": thread_id,
                        "action_name": "reset_all_memory",
                        "action_description": pub_summary.get("action_description"),
                        "approval": pub_summary,
                        "request_id": request_id,
                        "message": "Human approval required before resetting persistent memory, profiles, and uploaded documents.",
                        "observability": trace_ctx.build_observability_summary(),
                    },
                )
            return {
                "status": "success",
                "thread_id": thread_id,
                "message": wf_result.get("response", "Reset processed."),
            }
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": redact_sensitive_text(e)})


# CHAT ENDPOINT
@app.post("/chat")
async def chat(
    user_input: UserInput,
    request: Request,
    user: AuthenticatedUser = Depends(require_permissions("chat:write")),
):
    request_id = str(uuid.uuid4())[:12]
    session_id = get_ownership_registry(request.app).establish_session(user.user_id, user_input.session_id)
    thread_id = generate_thread_id()
    _register_owned_thread(request, thread_id, user.user_id)
    auth_header = request.headers.get("authorization")
    timeouts = get_timeout_config()

    with start_request_trace(request_id=request_id, session_id=session_id, user_id=user.user_id) as trace_ctx:
        try:
            # Handle Audio Input with bounded timeout
            if user_input.audio_data and whisper_model:
                t_start = time.perf_counter()
                with trace_ctx.observe("whisper_transcription", as_type="span") as t_span:
                    temp_audio_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
                            audio_bytes = base64.b64decode(user_input.audio_data)
                            temp_audio.write(audio_bytes)
                            temp_audio_path = temp_audio.name

                        result = await asyncio.to_thread(
                            run_sync_with_timeout,
                            whisper_model.transcribe,
                            timeouts.audio_transcription_timeout_seconds,
                            temp_audio_path,
                            operation_name="whisper_transcription",
                        )
                        user_input.message = result["text"].strip()

                        trace_ctx.transcription_duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        if t_span is not None:
                            try:
                                t_span.update(metadata={"duration_ms": trace_ctx.transcription_duration_ms, "status": "success"})
                            except Exception:
                                pass
                    except Exception as stt_err:
                        trace_ctx.transcription_duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        trace_ctx.record_error("whisper_transcription_error", stt_err, span=t_span)
                        raise
                    finally:
                        if temp_audio_path and os.path.exists(temp_audio_path):
                            try:
                                os.remove(temp_audio_path)
                            except Exception:
                                pass

            if not user_input.message:
                return {
                    "response": "Please provide a message or audio input.",
                    "request_id": request_id,
                    "audio_status": "skipped",
                    "observability": trace_ctx.build_observability_summary(),
                }

            document_path = (
                get_document_store().resolve(user.user_id, user_input.document_id)
                if user_input.document_id
                else None
            )

            # Only this authenticated user's profile is addressable.
            profile_data = load_profile(user.user_id)

            # Retrieve semantic memories (Offloaded to DB worker thread)
            relevant_memories = await asyncio.to_thread(
                retrieve_memory,
                user_input.message,
                user_id=user.user_id,
            )

            memory_context = "\n".join(relevant_memories) if relevant_memories else ""
            formatted_memory = f"""
            These are important memories from previous conversations:
            {memory_context}
            Use them only if relevant.
            """ if memory_context else ""

            # Document handling with strict filesystem security validation & PDF timeout
            resume_text = ""
            pending_profile_action = None

            if document_path:
                with trace_ctx.observe(
                    "document_ingest",
                    as_type="span",
                    metadata={"doc_type": user_input.doc_type},
                ) as doc_span:
                    try:
                        safe_doc_path = policy_engine.validate_file_access(
                            document_path,
                            operation="chat_document_ingest",
                            agent_name="system",
                            session_id=session_id,
                            request_id=request_id,
                            require_exists=True,
                            check_pdf_signature=True,
                        )
                    except FilesystemSecurityError as fse:
                        trace_ctx.selected_agent = "security_guard"
                        trace_ctx.execution_status = "security_denied"
                        trace_ctx.record_error("filesystem_security_violation", fse, span=doc_span)
                        return {
                            "response": f"Document rejected by security policy: {str(fse)}",
                            "selected_agent": "security_guard",
                            "retrieved_chunks": [],
                            "request_id": request_id,
                            "audio_status": "skipped",
                            "observability": trace_ctx.build_observability_summary(),
                        }

                    if user_input.doc_type == "Research Paper":
                        try:
                            await asyncio.to_thread(store_research_paper, safe_doc_path, user_id=user.user_id)
                        except Exception as e:
                            trace_ctx.record_error("research_ingestion_error", e, span=doc_span)
                            logger.warning(
                                f"store_research_paper error: {redact_sensitive_text(e)}",
                                extra={"failure_category": "research_ingestion_error"},
                            )
                    else:
                        from tools import analyze_resume

                        resume_text = await asyncio.to_thread(
                            _analyze_owned_resume,
                            user_input.document_id,
                            user.user_id,
                        )

                        # Dynamically extract career interest and skills only when a new resume is uploaded
                        pending_profile_action = None
                        current_resume_hash = hashlib.md5(resume_text.encode("utf-8")).hexdigest() if resume_text else ""
                        if resume_text and profile_data.get("resume_hash") != current_resume_hash:
                            had_existing_profile = bool(profile_data.get("resume_uploaded"))
                            try:
                                extraction_response = await asyncio.to_thread(
                                    llm.invoke,
                                    f"""
                                    You are an expert profile extractor.
                                    Analyze the following resume text and extract two key details in JSON format:
                                    1. "career_interest": A highly specific career focus (e.g. "Computer Vision Engineer", "MLOps Professional", "NLP Specialist") based on their projects/experience.
                                    2. "skills": A list of their top technical skills (maximum 10).

                                    Return ONLY a raw valid JSON object with the keys "career_interest" and "skills".
                                    Do not wrap in markdown or backticks.

                                    Resume Text:
                                    {resume_text}
                                    """
                                )
                                raw_content = extraction_response.content.strip()
                                if "```json" in raw_content:
                                    raw_content = raw_content.split("```json")[1].split("```")[0].strip()
                                elif "```" in raw_content:
                                    raw_content = raw_content.split("```")[1].split("```")[0].strip()
                                extracted_data = json.loads(raw_content)
                                candidate_career = extracted_data.get("career_interest", "AI Research Internships")
                                candidate_skills = extracted_data.get("skills", [])
                            except Exception:
                                candidate_career = "AI Research Internships"
                                candidate_skills = []

                            if had_existing_profile and approval_policy_engine.requires_approval("modify_user_profile"):
                                # Enforce HITL approval before overwriting an existing saved profile
                                pending_profile_action = {
                                    "action_name": "modify_user_profile",
                                    "action_arguments": {
                                        "career_interest": candidate_career,
                                        "skills": candidate_skills,
                                        "resume_hash": current_resume_hash,
                                        "resume_uploaded": True,
                                    },
                                    "continue_to_agent_after_decision": True,
                                }
                            else:
                                profile_data["resume_uploaded"] = True
                                profile_data["resume_hash"] = current_resume_hash
                                profile_data["career_interest"] = candidate_career
                                profile_data["skills"] = candidate_skills
                                save_profile(profile_data, user.user_id)
            else:
                pending_profile_action = None

            if not document_path or user_input.doc_type == "Research Paper":
                pending_profile_action = None

            # Run LangGraph workflow under deadline accounting for LLM & tool hops & checkpointing
            max_tool_iters = 5
            graph_deadline = compute_graph_deadline(max_tool_iterations=max_tool_iters, config=timeouts)
            workflow_input = {
                "user_input": user_input.message,
                "user_prompt": f"""
                User Profile:
                {profile_data}

                Previous Relevant Memories:
                {formatted_memory}

                Current User Message:
                {user_input.message}
                """,
                "resume_text": resume_text,
                "max_tool_iterations": max_tool_iters,
                "tool_execution_history": [],
                "evaluation_attempt": 0,
                "evaluation_history": [],
                "session_id": session_id,
                "authenticated_user_id": user.user_id,
                "request_id": request_id,
                "thread_id": thread_id,
                "authorization_header": auth_header,
                "pending_action": pending_profile_action,
            }

            run_config = {
                "configurable": {"thread_id": thread_id},
                "callbacks": trace_ctx.get_langchain_callbacks(),
                "metadata": trace_ctx.get_langchain_metadata(),
            }

            try:
                workflow_result = await _invoke_workflow_with_deadline(
                    workflow_input,
                    run_config=run_config,
                    deadline_seconds=graph_deadline,
                )
            except OperationTimeoutError as gto:
                trace_ctx.execution_status = "timeout"
                trace_ctx.record_error("graph_timeout", gto)
                return {
                    "response": (
                        "The request exceeded the maximum execution time limit and was cancelled safely. "
                        "Please try simplifying your query or retrying shortly."
                    ),
                    "selected_agent": trace_ctx.selected_agent,
                    "retrieved_chunks": [],
                    "audio_response": None,
                    "audio_status": "skipped",
                    "request_id": request_id,
                    "thread_id": thread_id,
                    "session_id": session_id,
                    "observability": trace_ctx.build_observability_summary(),
                }
            except Exception as wf_err:
                trace_ctx.record_error("graph_execution_error", wf_err)
                raise

            interrupt_info = _extract_interrupt_payload(workflow_result)
            if interrupt_info:
                approval_id = str(interrupt_info.get("approval_id") or "")
                pub_summary = (
                    approval_manager.to_public_summary(approval_manager.get_approval(approval_id)).model_dump(mode="json")
                    if approval_id
                    else interrupt_info
                )
                return {
                    "status": "PENDING_APPROVAL",
                    "approval_id": approval_id,
                    "thread_id": thread_id,
                    "session_id": session_id,
                    "approval": pub_summary,
                    "response": (
                        f"Human approval is required before executing '{pub_summary.get('action_name', 'consequential action')}'. "
                        f"{pub_summary.get('action_description', '')}"
                    ).strip(),
                    "selected_agent": "hitl_approval_gate",
                    "retrieved_chunks": workflow_result.get("retrieved_chunks", []),
                    "audio_response": None,
                    "audio_status": "skipped",
                    "transcribed_text": user_input.message if user_input.audio_data else None,
                    "request_id": request_id,
                    "evaluation": None,
                    "observability": trace_ctx.build_observability_summary(),
                }

            selected_agent = workflow_result.get("selected_agent", "Unknown")
            trace_ctx.selected_agent = selected_agent

            response_text = workflow_result.get("response", "")
            if not response_text and workflow_result.get("messages"):
                last_msg = workflow_result["messages"][-1]
                response_text = str(getattr(last_msg, "content", "") or "")

            # Store semantic memory only if response is non-empty and did not fail evaluation
            eval_summary_data = workflow_result.get("evaluation")
            if isinstance(eval_summary_data, dict) and trace_ctx.completion_status is None:
                trace_ctx.record_evaluation(
                    eval_summary_data,
                    is_final=True,
                    refinement_improved=workflow_result.get("refinement_improved"),
                )

            eval_status_val = str(
                workflow_result.get("completion_status")
                or (eval_summary_data.get("completion_status") if isinstance(eval_summary_data, dict) else "")
                or ""
            )

            if response_text.strip() and eval_status_val not in ("FAILED", "REJECTED", "EXPIRED", "TAMPERED"):
                important_memory = f"""
            User Query:
            {user_input.message}

            AI Response:
            {response_text}
            """
                await asyncio.to_thread(store_memory, important_memory, user_id=user.user_id)

            # Generate Audio Response with Edge-TTS (circuit breaker + retries + timeout)
            audio_response_b64 = None
            audio_status = "skipped"
            if user_input.audio_data or "interview" in selected_agent.lower():
                tts_start = time.perf_counter()
                tts_breaker = circuit_breaker_registry.get("edge_tts")
                with trace_ctx.observe("edge_tts_synthesis", as_type="span") as tts_span:
                    async def _synthesize_tts() -> str:
                        temp_mp3_path = None
                        try:
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_mp3:
                                temp_mp3_path = temp_mp3.name
                            communicate = edge_tts.Communicate(response_text, "en-US-AriaNeural")
                            await run_async_with_timeout(
                                communicate.save(temp_mp3_path),
                                timeouts.tts_timeout_seconds,
                                operation_name="edge_tts_synthesis",
                            )
                            with open(temp_mp3_path, "rb") as f:
                                return base64.b64encode(f.read()).decode("utf-8")
                        finally:
                            if temp_mp3_path and os.path.exists(temp_mp3_path):
                                try:
                                    os.remove(temp_mp3_path)
                                except Exception:
                                    pass

                    try:
                        audio_response_b64 = await tts_breaker.acall(
                            lambda: aexecute_with_retry(
                                _synthesize_tts,
                                operation_name="edge_tts_synthesis",
                                provider="edge_tts",
                            )
                        )
                        audio_status = "success"
                        trace_ctx.audio_status = audio_status
                        trace_ctx.tts_duration_ms = round((time.perf_counter() - tts_start) * 1000.0, 2)
                        if tts_span is not None:
                            try:
                                tts_span.update(metadata={"duration_ms": trace_ctx.tts_duration_ms, "status": "success"})
                            except Exception:
                                pass
                    except (CircuitBreakerOpenError, OperationTimeoutError, Exception) as tts_err:
                        # Text response MUST be preserved cleanly even when TTS fails
                        audio_response_b64 = None
                        audio_status = "failed"
                        trace_ctx.audio_status = audio_status
                        trace_ctx.tts_duration_ms = round((time.perf_counter() - tts_start) * 1000.0, 2)
                        err_cat = classify_failure_category(tts_err) if isinstance(tts_err, (CircuitBreakerOpenError, OperationTimeoutError)) else "tts_synthesis_error"
                        trace_ctx.record_error(err_cat, tts_err, span=tts_span)
                        logger.warning(
                            f"Edge-TTS synthesis failed ({err_cat}): {redact_sensitive_text(tts_err)}",
                            extra={"failure_category": err_cat, "duration_ms": trace_ctx.tts_duration_ms},
                        )
            else:
                trace_ctx.audio_status = audio_status

            if os.getenv("LANGFUSE_FLUSH_PER_REQUEST", "false").strip().lower() in ("true", "1", "yes"):
                langfuse_manager.flush()

            obs_summary = trace_ctx.build_observability_summary()
            if eval_summary_data is not None and obs_summary.get("evaluation") is None:
                obs_summary["evaluation"] = eval_summary_data
            return {
                "status": workflow_result.get("approval_status") or "COMPLETED",
                "response": response_text,
                "selected_agent": selected_agent,
                "retrieved_chunks": workflow_result.get("retrieved_chunks", []),
                "audio_response": audio_response_b64,
                "audio_status": audio_status,
                "transcribed_text": user_input.message if user_input.audio_data else None,
                "request_id": request_id,
                "thread_id": thread_id,
                "session_id": session_id,
                "approval": workflow_result.get("approval_summary"),
                "evaluation": eval_summary_data,
                "observability": obs_summary,
            }

        except HTTPException:
            raise

        except Exception as e:
            trace_ctx.execution_status = "error"
            cat = classify_failure_category(e)
            trace_ctx.record_error(cat, e)
            logger.error(
                f"Request failed ({cat}): {redact_sensitive_text(e)}",
                extra={"failure_category": cat},
            )
            return {
                "response": f"Error: {redact_sensitive_text(e)}",
                "selected_agent": trace_ctx.selected_agent,
                "audio_response": None,
                "audio_status": "failed",
                "request_id": request_id,
                "observability": trace_ctx.build_observability_summary(),
            }
