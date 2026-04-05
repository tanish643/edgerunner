# Agentic AI Knowledge Device

A fully offline, privacy-first AI assistant that ingests your documents, understands them semantically, and answers questions using Retrieval-Augmented Generation (RAG) with agentic reasoning. Runs entirely on your local machine — no cloud, no API keys, no data ever leaves your device.

## What It Does

- **Upload any document** (PDF, DOCX, TXT) and it gets automatically indexed
- **Ask questions** in natural language and get answers grounded in your documents
- **Agentic routing** — the AI classifies your intent and chooses the best strategy (general chat, document search, or deep analysis)
- **Vision RAG** — upload images and the AI describes them, then connects them to your documents
- **Voice input** — speak your questions via audio file upload, transcribed locally
- **Smart suggestions** — every answer includes follow-up questions to guide exploration
- **Conversation memory** — maintains context across your last 4 exchanges
- **Auto-ingestion** — drop files into the `documents/` folder and they're indexed automatically

## Architecture

```
User ──> Chat UI (localhost:8000)
              │
              ├── /query ──> Intent Classifier (LLM) ──> Route Decision
              │                   │            │            │
              │              General Chat  Doc Search  Deep Analysis
              │              (direct LLM)  (top 3 RAG) (top 10 CoT)
              │                   │            │            │
              │                   └──── LLM + Memory ──────┘
              │                              │
              │                     Answer + Sources + Suggestions
              │
              ├── /upload ──> Document? ──> PyMuPDF + OCR ──> Chunk ──> Embed ──> ChromaDB
              │               Image?   ──> LLaVA describe ──> Embed ──> Search ──> Synthesize
              │
              ├── /audio ──> Whisper (transcribe) ──> Agent Pipeline ──> Stream Response
              │
              └── File Watcher ──> Auto-ingest new documents dropped into folder
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Web Framework | FastAPI | Async API server with streaming |
| Frontend | HTML/CSS/JS | Dark-theme chat UI, zero dependencies |
| LLM | Llama 3 8B via Ollama | Local language model inference |
| Vision Model | LLaVA via Ollama | Image understanding |
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) | Semantic vector generation |
| Vector Database | ChromaDB (persistent) | Document chunk storage and retrieval |
| PDF Extraction | PyMuPDF (fitz) | Fast text extraction with OCR fallback |
| DOCX Extraction | python-docx | Word document parsing |
| OCR | pytesseract | Fallback for scanned/image PDFs |
| Text Splitting | LangChain RecursiveCharacterTextSplitter | Intelligent document chunking |
| Voice | faster-whisper | Speech-to-text transcription |
| File Watching | watchdog | Auto-detect new documents |

## Prerequisites

- **Python 3.11+**
- **Ollama** installed and running ([ollama.com](https://ollama.com))
- **Tesseract OCR** (optional, for scanned PDFs) — [install guide](https://github.com/tesseract-ocr/tesseract)

## Setup

### 1. Clone and install dependencies

```bash
cd ai-agent
python -m venv venv
source venv/bin/activate        # Linux/Mac
# or: venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### 2. Pull Ollama models

```bash
ollama pull llama3
ollama pull llava        # optional, for Vision RAG
```

### 3. Ingest your documents

Place PDF, DOCX, or TXT files in the `documents/` folder, then run:

```bash
python ingest.py
```

Or use watch mode to auto-ingest new files:

```bash
python ingest.py --watch
```

### 4. Start the server

```bash
python app.py
```

Open **http://localhost:8000** in your browser.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Chat UI |
| `/health` | GET | Health check |
| `/stats` | GET | System statistics (documents, chunks, memory) |
| `/query` | POST | Text query — accepts `{"query": "...", "stream": false}` |
| `/upload` | POST | Upload document (PDF/DOCX/TXT) or image (PNG/JPG) |
| `/audio` | POST | Upload audio file (.wav/.mp3) for voice query |
| `/clear-memory` | POST | Reset conversation memory |
| `/docs` | GET | Swagger API documentation |

### Example: Query via curl

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main topics in my documents?", "stream": false}'
```

### Example: Upload a document

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@my_report.pdf"
```

### Example: Voice query

```bash
curl -X POST http://localhost:8000/audio \
  -F "file=@question.wav"
```

## Project Structure

```
ai-agent/
├── app.py              # FastAPI server (endpoints, voice, streaming)
├── agent.py            # AI agent (intent classifier, RAG, vision, memory)
├── ingest.py           # Document ingestion (parse, chunk, embed, store)
├── requirements.txt    # Python dependencies
├── test_system.py      # Integration test suite
├── static/
│   └── index.html      # Chat UI
├── documents/          # Drop your files here
└── database/
    └── chromadb/       # Persistent vector storage
```

## Key Features Explained

### Agentic Intent Classification

Every query is classified by the LLM into one of three paths:

- **GENERAL_CHAT** — casual conversation, general knowledge (bypasses document search)
- **SEARCH_DOCS** — retrieves top 3 relevant chunks from your documents for focused answers
- **DEEP_ANALYSIS** — retrieves top 10 chunks with chain-of-thought reasoning for complex queries

A vector-distance safety net ensures document-relevant queries are never missed, even if the classifier labels them as general chat.

### Smart Fast Path

Simple greetings and short phrases (hi, hello, thanks, bye) skip the classifier and suggestion engine entirely, going straight to the LLM for a fast response.

### Vision RAG Pipeline

1. Image is sent to LLaVA for detailed description
2. Description is embedded and searched against your documents
3. A synthesized response connects what the AI sees in the image with your document knowledge

### Conversation Memory

A rolling buffer of the last 4 user/assistant exchanges is injected into every prompt, giving the AI conversational context without unbounded memory growth.

### File Watcher

When the server is running, the `documents/` folder is monitored. Drop a new file in and it gets automatically parsed, chunked, embedded, and stored — no manual ingestion needed.

## Hardware Notes

- **NVIDIA GPU (Jetson/RTX)**: Embedding model and Whisper run on CUDA automatically
- **CPU-only**: System auto-detects and falls back to CPU — fully functional, just slower
- **RAM**: 16GB recommended for Llama 3 8B via Ollama
- **Disk**: ~5GB for Ollama models + minimal for ChromaDB storage

## Running Tests

```bash
# Start the server first
python app.py

# In another terminal
python test_system.py
```

Tests cover: document RAG, general chat, multi-step analysis, file upload, and conversation memory.

## License

This project was built for educational purposes and hackathon demonstration.
