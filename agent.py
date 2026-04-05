# agent.py - Semantic Agent Router for Jetson Orin Nano
# LLM-based intent classification, Vision RAG, conversation memory, streaming

import json
import base64
import logging
import threading
from collections import deque

import requests
from ingest import get_embedding_model, get_collection, DEVICE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
OLLAMA_GENERATE = f"{OLLAMA_URL}/api/generate"
OLLAMA_CHAT = f"{OLLAMA_URL}/api/chat"
LLM_MODEL = "llama3"
VISION_MODEL = "llava"
EMBED_VIA_OLLAMA = "nomic-embed-text"

RELEVANCE_THRESHOLD = 1.4
STREAM_TIMEOUT = (10, 600)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [AGENT] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conversation Memory (rolling buffer, last 4 exchanges)
# ---------------------------------------------------------------------------
class ConversationMemory:
    """Thread-safe rolling memory of the last N user/assistant pairs."""

    def __init__(self, max_turns: int = 4):
        self._buffer: deque[dict] = deque(maxlen=max_turns * 2)
        self._lock = threading.Lock()

    def add_user(self, text: str) -> None:
        with self._lock:
            self._buffer.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        with self._lock:
            self._buffer.append({"role": "assistant", "content": text})

    def get_messages(self) -> list[dict]:
        with self._lock:
            return list(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()


memory = ConversationMemory(max_turns=4)


# ---------------------------------------------------------------------------
# Low-level Ollama helpers
# ---------------------------------------------------------------------------

def ollama_generate(prompt: str, model: str = LLM_MODEL, stream: bool = False) -> str:
    """Send a prompt to Ollama /api/generate and return the full response."""
    resp = requests.post(OLLAMA_GENERATE, json={
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {"num_ctx": 2048, "num_predict": 512},
    }, stream=stream, timeout=STREAM_TIMEOUT)
    resp.raise_for_status()

    if not stream:
        return resp.json().get("response", "")

    result = ""
    for line in resp.iter_lines():
        if line:
            chunk = json.loads(line)
            result += chunk.get("response", "")
            if chunk.get("done", False):
                break
    return result


def ollama_generate_stream(prompt: str, model: str = LLM_MODEL):
    """Yield tokens one-by-one from Ollama for streaming responses."""
    resp = requests.post(OLLAMA_GENERATE, json={
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"num_ctx": 2048, "num_predict": 512},
    }, stream=True, timeout=STREAM_TIMEOUT)
    resp.raise_for_status()

    for line in resp.iter_lines():
        if line:
            chunk = json.loads(line)
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done", False):
                return


def ollama_chat(messages: list[dict], model: str = LLM_MODEL, stream: bool = False) -> str:
    """Use Ollama /api/chat for multi-turn conversation."""
    resp = requests.post(OLLAMA_CHAT, json={
        "model": model,
        "messages": messages,
        "stream": stream,
        "options": {"num_ctx": 2048, "num_predict": 512},
    }, stream=stream, timeout=STREAM_TIMEOUT)
    resp.raise_for_status()

    if not stream:
        return resp.json().get("message", {}).get("content", "")

    result = ""
    for line in resp.iter_lines():
        if line:
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            result += token
            if chunk.get("done", False):
                break
    return result


def ollama_chat_stream(messages: list[dict], model: str = LLM_MODEL):
    """Yield tokens from Ollama /api/chat for streaming."""
    resp = requests.post(OLLAMA_CHAT, json={
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"num_ctx": 2048, "num_predict": 512},
    }, stream=True, timeout=STREAM_TIMEOUT)
    resp.raise_for_status()

    for line in resp.iter_lines():
        if line:
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
            if chunk.get("done", False):
                return


# ---------------------------------------------------------------------------
# Vector Retrieval (GPU-accelerated embedding)
# ---------------------------------------------------------------------------

def retrieve_chunks(query: str, top_k: int = 3) -> list[dict]:
    """Embed query on CUDA, retrieve top-K chunks from ChromaDB."""
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return []

    model = get_embedding_model()
    query_embedding = model.encode([query], device=DEVICE).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, count),
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "filename": results["metadatas"][0][i]["filename"],
            "distance": results["distances"][0][i],
        })
    return chunks


def build_context(chunks: list[dict], max_words: int = 200) -> str:
    """Build a trimmed context block from retrieved chunks."""
    return "\n\n---\n\n".join(
        f"[Source: {c['filename']}]\n{' '.join(c['text'].split()[:max_words])}"
        for c in chunks
    )


# ---------------------------------------------------------------------------
# Intent Classifier (LLM-based, not keyword)
# ---------------------------------------------------------------------------

CLASSIFY_PROMPT = """You are an intent classifier. Classify the user query into exactly one tag.
Reply with ONLY the tag, nothing else.

Tags:
[GENERAL_CHAT] - casual conversation, greetings, general knowledge questions unrelated to documents
[SEARCH_DOCS] - the user wants to find specific information that might be in their uploaded documents
[DEEP_ANALYSIS] - the user wants summarization, comparison, evaluation, or multi-step reasoning across documents

User query: {query}

Tag:"""


def classify_intent(query: str) -> str:
    """Use Ollama to classify the query intent. Returns one of three tags."""
    prompt = CLASSIFY_PROMPT.format(query=query)
    try:
        raw = ollama_generate(prompt, stream=False).strip().upper()
    except Exception as exc:
        logger.error(f"Intent classification failed: {exc}")
        # Fallback: check if documents are relevant
        chunks = retrieve_chunks(query, top_k=1)
        if chunks and chunks[0]["distance"] < RELEVANCE_THRESHOLD:
            return "SEARCH_DOCS"
        return "GENERAL_CHAT"

    if "DEEP_ANALYSIS" in raw:
        return "DEEP_ANALYSIS"
    elif "SEARCH_DOCS" in raw:
        return "SEARCH_DOCS"

    # Safety net: even if LLM says GENERAL_CHAT, check if documents are relevant
    chunks = retrieve_chunks(query, top_k=1)
    if chunks and chunks[0]["distance"] < RELEVANCE_THRESHOLD:
        logger.info(f"LLM said GENERAL_CHAT but docs are relevant (dist={chunks[0]['distance']:.3f}), upgrading to SEARCH_DOCS")
        return "SEARCH_DOCS"

    return "GENERAL_CHAT"


# ---------------------------------------------------------------------------
# Prompt Templates
# ---------------------------------------------------------------------------

RAG_PROMPT = """You are a helpful assistant. Answer the question using ONLY the provided context.
If the context does not contain the answer, say so honestly.

Context:
{context}

Conversation history:
{history}

Question: {query}

Answer:"""

DEEP_ANALYSIS_PROMPT = """You are an expert analyst performing deep, step-by-step reasoning.
Use the provided document context to give a thorough analysis.

Context:
{context}

Conversation history:
{history}

User request: {query}

Think step by step:
1. Identify the key information in the context.
2. Analyze relationships and patterns.
3. Synthesize a comprehensive answer.
4. Provide actionable insights.

Detailed Analysis:"""

GENERAL_PROMPT = """You are a helpful AI assistant. Answer the question clearly and concisely.

Conversation history:
{history}

Question: {query}

Answer:"""

SUGGESTION_PROMPT = """Based on the conversation, generate exactly 3 short follow-up questions the user should ask next.
Return ONLY a numbered list, nothing else.

User asked: {query}
Assistant answered: {answer_summary}

1.
2.
3."""


# ---------------------------------------------------------------------------
# Suggestion Engine (async via thread)
# ---------------------------------------------------------------------------

def generate_suggestions(query: str, answer: str) -> list[str]:
    """Generate 3 follow-up suggestions via Ollama."""
    summary = " ".join(answer.split()[:150])
    prompt = SUGGESTION_PROMPT.format(query=query, answer_summary=summary)

    try:
        raw = ollama_generate(prompt, stream=False)
    except Exception as exc:
        logger.warning(f"Suggestion generation failed: {exc}")
        return []

    suggestions = []
    for line in raw.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit():
            cleaned = line.lstrip("0123456789.)").strip(" -")
            if cleaned:
                suggestions.append(cleaned)
    return suggestions[:3]


def generate_suggestions_async(query: str, answer: str) -> list[str]:
    """Run suggestion generation in a background thread. Returns a Future-like wrapper."""
    from concurrent.futures import ThreadPoolExecutor
    _suggestion_pool = ThreadPoolExecutor(max_workers=1)
    future = _suggestion_pool.submit(generate_suggestions, query, answer)
    return future


# ---------------------------------------------------------------------------
# Vision RAG (Multimodal via LLaVA)
# ---------------------------------------------------------------------------

def vision_rag(image_path: str) -> dict:
    """
    1. Send image to LLaVA for detailed description
    2. Embed the description on CUDA
    3. Search ChromaDB for related documents
    4. Synthesize a combined response
    """
    # Step 1: Get image description from LLaVA
    logger.info(f"Vision RAG: describing image {image_path}")
    try:
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as exc:
        logger.error(f"Cannot read image {image_path}: {exc}")
        return {"answer": f"Error reading image: {exc}", "sources": [], "suggestions": []}

    try:
        resp = requests.post(OLLAMA_GENERATE, json={
            "model": VISION_MODEL,
            "prompt": "Describe this image in extreme detail.",
            "images": [image_b64],
            "stream": False,
            "options": {"num_ctx": 2048, "num_predict": 512},
        }, timeout=STREAM_TIMEOUT)
        resp.raise_for_status()
        description = resp.json().get("response", "")
    except Exception as exc:
        logger.error(f"LLaVA inference failed: {exc}")
        return {"answer": f"Vision model error: {exc}", "sources": [], "suggestions": []}

    if not description.strip():
        return {"answer": "Could not describe the image.", "sources": [], "suggestions": []}

    logger.info(f"LLaVA description: {description[:100]}...")

    # Step 2: Search ChromaDB with the description
    chunks = retrieve_chunks(description, top_k=5)
    sources = list(dict.fromkeys(c["filename"] for c in chunks))

    if chunks and chunks[0]["distance"] < RELEVANCE_THRESHOLD:
        context = build_context(chunks)
        prompt = f"""You were given an image with this description:
{description}

Related documents were found:
{context}

Synthesize a response connecting the image to the document content.

Response:"""
    else:
        prompt = f"""You were given an image with this description:
{description}

No closely related documents were found. Provide analysis based on the image alone.

Response:"""

    answer = ollama_generate(prompt, stream=True)
    suggestions = generate_suggestions("Describe this image", answer)

    return {
        "description": description,
        "answer": answer,
        "sources": sources,
        "suggestions": suggestions,
    }


# ---------------------------------------------------------------------------
# Main Agent Query (non-streaming, returns full dict)
# ---------------------------------------------------------------------------

def format_history() -> str:
    """Format conversation memory into a string for prompt injection."""
    messages = memory.get_messages()
    if not messages:
        return "(no prior conversation)"
    lines = []
    for msg in messages:
        role = "User" if msg["role"] == "user" else "AI"
        lines.append(f"{role}: {msg['content'][:200]}")
    return "\n".join(lines)


def _is_short_chat(query: str) -> bool:
    """Detect trivial short queries that don't need classification or RAG."""
    short_phrases = {
        "hi", "hello", "hey", "thanks", "thank you", "ok", "okay",
        "bye", "yes", "no", "sure", "good", "great", "help",
    }
    return query.strip().lower().rstrip("!?.") in short_phrases


def agent_query(query: str) -> dict:
    """
    Main entry point. Classifies intent, routes to appropriate pipeline,
    maintains conversation memory, and generates suggestions.
    """
    memory.add_user(query)
    history = format_history()

    # Fast path: skip classifier + suggestions for trivial queries
    if _is_short_chat(query):
        logger.info(f"Fast path (short chat): {query}")
        prompt = GENERAL_PROMPT.format(history=history, query=query)
        answer = ollama_generate(prompt, stream=True)
        memory.add_assistant(answer)
        return {
            "route": "general_chat",
            "intent": "GENERAL_CHAT",
            "answer": answer,
            "sources": [],
            "suggestions": [],
        }

    # Step 1: Classify intent via LLM
    intent = classify_intent(query)
    logger.info(f"Intent: {intent} | Query: {query[:60]}")

    # Step 2: Route to execution path
    if intent == "SEARCH_DOCS":
        chunks = retrieve_chunks(query, top_k=3)
        context = build_context(chunks)
        prompt = RAG_PROMPT.format(context=context, history=history, query=query)
        answer = ollama_generate(prompt, stream=True)
        sources = list(dict.fromkeys(c["filename"] for c in chunks))
        route = "search_docs"

    elif intent == "DEEP_ANALYSIS":
        chunks = retrieve_chunks(query, top_k=10)
        context = build_context(chunks, max_words=150)
        prompt = DEEP_ANALYSIS_PROMPT.format(context=context, history=history, query=query)
        answer = ollama_generate(prompt, stream=True)
        sources = list(dict.fromkeys(c["filename"] for c in chunks))
        route = "deep_analysis"

    else:  # GENERAL_CHAT
        prompt = GENERAL_PROMPT.format(history=history, query=query)
        answer = ollama_generate(prompt, stream=True)
        sources = []
        route = "general_chat"

    memory.add_assistant(answer)

    # Step 3: Fire suggestions asynchronously, then collect
    suggestion_future = generate_suggestions_async(query, answer)
    suggestions = suggestion_future.result(timeout=120)

    return {
        "route": route,
        "intent": intent,
        "answer": answer,
        "sources": sources,
        "suggestions": suggestions,
    }


# ---------------------------------------------------------------------------
# Streaming Agent Query (yields tokens for FastAPI StreamingResponse)
# ---------------------------------------------------------------------------

def agent_query_stream(query: str):
    """
    Generator that yields tokens as they arrive from Ollama.
    Also accumulates the full answer for memory and metadata.
    After all tokens, yields a JSON metadata line.
    """
    memory.add_user(query)
    history = format_history()

    # Fast path for trivial queries
    if _is_short_chat(query):
        logger.info(f"[STREAM] Fast path: {query}")
        prompt = GENERAL_PROMPT.format(history=history, query=query)
        full_answer = ""
        for token in ollama_generate_stream(prompt):
            full_answer += token
            yield token
        memory.add_assistant(full_answer)
        meta = json.dumps({"__meta__": True, "route": "general_chat", "intent": "GENERAL_CHAT", "sources": [], "suggestions": []})
        yield f"\n__META__{meta}"
        return

    intent = classify_intent(query)
    logger.info(f"[STREAM] Intent: {intent} | Query: {query[:60]}")

    if intent == "SEARCH_DOCS":
        chunks = retrieve_chunks(query, top_k=3)
        context = build_context(chunks)
        prompt = RAG_PROMPT.format(context=context, history=history, query=query)
        sources = list(dict.fromkeys(c["filename"] for c in chunks))
        route = "search_docs"

    elif intent == "DEEP_ANALYSIS":
        chunks = retrieve_chunks(query, top_k=10)
        context = build_context(chunks, max_words=150)
        prompt = DEEP_ANALYSIS_PROMPT.format(context=context, history=history, query=query)
        sources = list(dict.fromkeys(c["filename"] for c in chunks))
        route = "deep_analysis"

    else:
        prompt = GENERAL_PROMPT.format(history=history, query=query)
        sources = []
        route = "general_chat"

    # Stream tokens
    full_answer = ""
    for token in ollama_generate_stream(prompt):
        full_answer += token
        yield token

    memory.add_assistant(full_answer)

    # After stream completes, yield metadata as a special JSON line
    suggestions = generate_suggestions(query, full_answer)
    meta = json.dumps({
        "__meta__": True,
        "route": route,
        "intent": intent,
        "sources": sources,
        "suggestions": suggestions,
    })
    yield f"\n__META__{meta}"


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = agent_query("What are the main types of machine learning?")
    print(f"Route: {result['route']}")
    print(f"Intent: {result['intent']}")
    print(f"Sources: {result['sources']}")
    print(f"Answer: {result['answer'][:300]}...")
    print(f"Suggestions: {result['suggestions']}")
