from fastapi import FastAPI
from pydantic import BaseModel
import base64
import tempfile
import os
import shutil
import glob
import hashlib
import json
import asyncio
from contextlib import asynccontextmanager
import sys

# Ensure ffmpeg is in PATH for Whisper on Windows
if not shutil.which("ffmpeg"):
    candidate_paths = [
        r"C:\Users\Abhinand Prameesh\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin"
    ]
    candidate_paths.extend(glob.glob(os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\*\bin")))
    for p in candidate_paths:
        if os.path.exists(p) and p not in os.environ.get("PATH", ""):
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
            break

import whisper
import edge_tts

from agent import llm
from research_agent import store_research_paper, client as res_client
from workflow import app_workflow

from vector_memory import (
    store_memory,
    retrieve_memory,
    client as chat_client
)

from agent_memory import client as agent_client

from profile_memory import (
    save_profile,
    load_profile
)
from mcp_client import mcp_client_manager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize MCP client and discover tools
    try:
        await mcp_client_manager.initialize()
        print("MCP Client Manager initialized successfully.", file=sys.stderr)
    except Exception as e:
        print(f"Warning: MCP Client Manager initialization error: {e}", file=sys.stderr)
    yield
    # Shutdown MCP client connections cleanly
    try:
        await mcp_client_manager.close()
        print("MCP Client Manager shut down cleanly.", file=sys.stderr)
    except Exception as e:
        print(f"Warning: MCP Client Manager close error: {e}", file=sys.stderr)

app = FastAPI(title="AgentForge AI Backend", lifespan=lifespan)

# Load Whisper model globally to save time
print("Loading Whisper model...")
try:
    whisper_model = whisper.load_model("base")
    print("Whisper model loaded!")
except Exception as e:
    print(f"Warning: Failed to load whisper model. Audio transcription might fail: {e}")
    whisper_model = None

# INPUT MODEL
class UserInput(BaseModel):
    message: str | None = None
    audio_data: str | None = None
    resume_path: str | None = None
    doc_type: str = "Resume"

# RESET MEMORY ENDPOINT
@app.post("/reset-memory")
async def reset_memory_endpoint():
    try:
        # Reset all 3 ChromaDB collections
        for client, name in [
            (chat_client, "chat_memory"),
            (agent_client, "agent_memory"),
            (res_client, "research_papers")
        ]:
            try:
                client.delete_collection(name)
            except Exception:
                pass
            client.get_or_create_collection(name)

        # Clear user profile
        save_profile({})

        # Remove uploaded document if present
        uploaded_doc = os.path.join(os.path.dirname(__file__), "uploaded_document.pdf")
        if os.path.exists(uploaded_doc):
            try:
                os.remove(uploaded_doc)
            except Exception:
                pass

        return {"status": "success", "message": "All memories, vectors, and profiles reset successfully."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# CHAT ENDPOINT
@app.post("/chat")
async def chat(user_input: UserInput):

    try:
        # Handle Audio Input
        if user_input.audio_data and whisper_model:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
                audio_bytes = base64.b64decode(user_input.audio_data)
                temp_audio.write(audio_bytes)
                temp_audio_path = temp_audio.name
            
            # Transcribe with Whisper (Offloaded to CPU worker thread)
            result = await asyncio.to_thread(whisper_model.transcribe, temp_audio_path)
            user_input.message = result["text"].strip()
            
            # Cleanup temp file
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
        
        if not user_input.message:
            return {"response": "Please provide a message or audio input."}

        # Load persistent user profile
        profile_data = load_profile()

        # Retrieve semantic memories (Offloaded to DB worker thread)
        relevant_memories = await asyncio.to_thread(
            retrieve_memory,
            user_input.message
        )

        memory_context = "\n".join(relevant_memories) if relevant_memories else ""
        formatted_memory = f"""
        These are important memories from previous conversations:
        {memory_context}
        Use them only if relevant.
        """ if memory_context else ""

        # Document handling
        resume_text = ""

        if user_input.resume_path and os.path.exists(user_input.resume_path):
            if user_input.doc_type == "Research Paper":
                # Store research paper embeddings only (deduplicated by hash)
                try:
                    await asyncio.to_thread(store_research_paper, user_input.resume_path)
                except Exception as e:
                    print(f"Warning: store_research_paper error: {e}")
            else:
                from tools import analyze_resume

                # Offload heavy PDF parsing to thread pool
                resume_text = await asyncio.to_thread(
                    analyze_resume.invoke,
                    {"file_path": user_input.resume_path}
                )

                # Dynamically extract career interest and skills only when a new resume is uploaded
                current_resume_hash = hashlib.md5(resume_text.encode("utf-8")).hexdigest() if resume_text else ""
                if resume_text and profile_data.get("resume_hash") != current_resume_hash:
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
                        profile_data["resume_uploaded"] = True
                        profile_data["resume_hash"] = current_resume_hash
                        profile_data["career_interest"] = extracted_data.get("career_interest", "AI Research Internships")
                        profile_data["skills"] = extracted_data.get("skills", [])
                        save_profile(profile_data)
                    except Exception as ex:
                        profile_data["resume_uploaded"] = True
                        profile_data["resume_hash"] = current_resume_hash
                        profile_data["career_interest"] = "AI Research Internships"
                        profile_data["skills"] = []
                        save_profile(profile_data)

        # Run LangGraph workflow with native async execution & fallback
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
            "max_tool_iterations": 5
        }

        try:
            workflow_result = await app_workflow.ainvoke(workflow_input)
        except Exception:
            # Fallback to threaded invocation if async execution encounters thread/loop issues
            workflow_result = await asyncio.to_thread(app_workflow.invoke, workflow_input)

        response_text = workflow_result.get("response", "")
        if not response_text and workflow_result.get("messages"):
            last_msg = workflow_result["messages"][-1]
            response_text = str(getattr(last_msg, "content", "") or "")

        # Store important semantic memory
        important_memory = f"""
        User Query:
        {user_input.message}

        AI Response:
        {response_text}
        """

        # Offload DB write
        await asyncio.to_thread(store_memory, important_memory)

        # Generate Audio Response with Edge-TTS
        audio_response_b64 = None
        if user_input.audio_data or "interview" in workflow_result.get("selected_agent", "").lower():
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_mp3:
                    temp_mp3_path = temp_mp3.name
                
                communicate = edge_tts.Communicate(response_text, "en-US-AriaNeural")
                await communicate.save(temp_mp3_path)
                
                with open(temp_mp3_path, "rb") as f:
                    audio_response_b64 = base64.b64encode(f.read()).decode("utf-8")
                
                if os.path.exists(temp_mp3_path):
                    os.remove(temp_mp3_path)
            except Exception as tts_err:
                print(f"Warning: Edge-TTS synthesis failed: {tts_err}")
                audio_response_b64 = None

        return {
            "response": response_text,
            "selected_agent": workflow_result.get("selected_agent", "Unknown"),
            "retrieved_chunks": workflow_result.get("retrieved_chunks", []),
            "audio_response": audio_response_b64,
            "transcribed_text": user_input.message if user_input.audio_data else None
        }

    except Exception as e:
        return {
            "response": f"Error: {str(e)}"
        }
