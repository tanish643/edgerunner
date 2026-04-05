# app.py - FastAPI Server & Voice Engine for Jetson Orin Nano
# Async endpoints with streaming, voice transcription, and file upload

import asyncio
import os
import shutil
import logging
import tempfile

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

from agent import agent_query, agent_query_stream, vision_rag, memory
from ingest import (
    ingest_file, refresh_collection,
    DOCUMENTS_DIR, LOADERS, DocumentWatcher,
)

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [APP] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Agentic AI Knowledge Device", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs("static", exist_ok=True)

# File watcher (auto-ingest new documents)
_watcher = DocumentWatcher()


@app.on_event("startup")
def on_startup():
    _watcher.start()
    logger.info("Document watcher started.")


@app.on_event("shutdown")
def on_shutdown():
    _watcher.stop()
    logger.info("Document watcher stopped.")


# Serve static UI
if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------------------------
# Whisper (lazy-loaded, CUDA)
# ---------------------------------------------------------------------------
_whisper_model = None


def get_whisper_model():
    """Load faster-whisper model, CUDA if available, else CPU."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        import torch
        if torch.cuda.is_available():
            logger.info("Loading Whisper model on CUDA ...")
            _whisper_model = WhisperModel("base", device="cuda", compute_type="float16")
        else:
            logger.info("Loading Whisper model on CPU ...")
            _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
        logger.info("Whisper model ready.")
    return _whisper_model


def transcribe_audio(file_path: str) -> str:
    """Transcribe an audio file to text using faster-whisper on CUDA."""
    model = get_whisper_model()
    segments, info = model.transcribe(file_path, beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments)
    logger.info(f"Transcribed {info.duration:.1f}s audio -> {len(text)} chars")
    return text


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    stream: bool = False


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    """Serve the UI."""
    if os.path.isfile("static/index.html"):
        return FileResponse("static/index.html")
    return {"status": "running", "message": "Agentic AI Knowledge Device API"}


@app.get("/health")
def health():
    """Health check."""
    return {"status": "running", "message": "Agentic AI Knowledge Device is live"}


@app.post("/query")
async def handle_query(request: QueryRequest):
    """
    Text query endpoint.
    - stream=false: returns full JSON response
    - stream=true: returns StreamingResponse with token-by-token output
    """
    if request.stream:
        async def token_generator():
            for token in agent_query_stream(request.query):
                yield token

        return StreamingResponse(
            token_generator(),
            media_type="text/plain",
        )

    # Non-streaming: run in thread to avoid blocking
    result = await asyncio.to_thread(agent_query, request.query)
    return {
        "status": "ok",
        "query": request.query,
        "route": result["route"],
        "intent": result["intent"],
        "answer": result["answer"],
        "sources": result["sources"],
        "suggestions": result["suggestions"],
    }


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a document or image.
    - Documents (PDF, DOCX, TXT): saved + ingested into ChromaDB
    - Images (PNG, JPG, JPEG): saved + processed via Vision RAG
    """
    filename = file.filename or "unknown"
    ext = os.path.splitext(filename)[1].lower()

    document_types = {".pdf", ".docx", ".txt"}
    image_types = {".png", ".jpg", ".jpeg"}
    allowed = document_types | image_types

    if ext not in allowed:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": f"Unsupported file type: {ext}"},
        )

    # Save file
    save_path = os.path.join(DOCUMENTS_DIR, filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    logger.info(f"Saved uploaded file: {save_path}")

    # Route by type
    if ext in image_types:
        # Vision RAG pipeline
        result = await asyncio.to_thread(vision_rag, save_path)
        return {
            "status": "ok",
            "type": "image",
            "filename": filename,
            "description": result.get("description", ""),
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "suggestions": result.get("suggestions", []),
        }
    else:
        # Document ingestion pipeline
        chunks_count = await asyncio.to_thread(ingest_file, save_path)
        refresh_collection()
        return {
            "status": "ok",
            "type": "document",
            "filename": filename,
            "chunks": chunks_count,
            "message": f"Ingested {filename} ({chunks_count} chunks)",
        }


@app.post("/audio")
async def handle_audio(file: UploadFile = File(...)):
    """
    Voice endpoint. Accepts .wav or .mp3, transcribes via faster-whisper
    on CUDA, then passes the text through the agent pipeline.
    Returns StreamingResponse with token-by-token output.
    """
    filename = file.filename or "audio.wav"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": f"Unsupported audio format: {ext}"},
        )

    # Save to temp file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    try:
        shutil.copyfileobj(file.file, tmp)
        tmp.close()

        # Transcribe on CUDA
        transcript = await asyncio.to_thread(transcribe_audio, tmp.name)

        if not transcript.strip():
            return JSONResponse(
                status_code=422,
                content={"status": "error", "message": "No speech detected in audio"},
            )

        logger.info(f"Voice query: {transcript[:80]}...")

        # Stream the agent response
        async def voice_stream():
            # First yield the transcript so client knows what was heard
            yield f"[Transcript]: {transcript}\n\n"
            for token in agent_query_stream(transcript):
                yield token

        return StreamingResponse(
            voice_stream(),
            media_type="text/plain",
        )

    finally:
        # Clean up temp file
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


@app.post("/clear-memory")
def clear_memory():
    """Clear the conversation memory buffer."""
    memory.clear()
    return {"status": "ok", "message": "Conversation memory cleared"}


@app.get("/stats")
def stats():
    """Return system statistics."""
    from ingest import get_collection as _get_col
    try:
        collection = _get_col()
        doc_count = collection.count()
    except Exception:
        doc_count = 0

    doc_files = [f for f in os.listdir(DOCUMENTS_DIR)
                 if os.path.splitext(f)[1].lower() in LOADERS]

    return {
        "status": "ok",
        "documents_folder": len(doc_files),
        "chromadb_chunks": doc_count,
        "memory_turns": len(memory.get_messages()),
    }


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )
