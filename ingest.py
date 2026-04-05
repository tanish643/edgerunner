# ingest.py - Hyper-Ingestion Engine for Jetson Orin Nano
# GPU-accelerated document processing with OCR fallback

import os
import io
import logging
import fitz  # PyMuPDF
from PIL import Image
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import torch

# Auto-detect GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DOCUMENTS_DIR = "documents"
CHROMA_PATH = "./database/chromadb"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE_WORDS = 400
CHUNK_OVERLAP_WORDS = 80
# RecursiveCharacterTextSplitter works in characters; approximate conversion
CHARS_PER_WORD = 6
CHUNK_SIZE_CHARS = CHUNK_SIZE_WORDS * CHARS_PER_WORD
CHUNK_OVERLAP_CHARS = CHUNK_OVERLAP_WORDS * CHARS_PER_WORD

os.makedirs(DOCUMENTS_DIR, exist_ok=True)
os.makedirs(CHROMA_PATH, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [INGEST] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singletons (lazy-loaded, GPU-bound)
# ---------------------------------------------------------------------------
_embedding_model = None
_chromadb_collection: chromadb.Collection | None = None
_text_splitter: RecursiveCharacterTextSplitter | None = None


def get_embedding_model():
    """Load the embedding model once, pinned to CUDA."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model on {DEVICE} ...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)
        logger.info(f"Embedding model ready on {DEVICE}.")
    return _embedding_model


def get_collection() -> chromadb.Collection:
    """Return a cached ChromaDB persistent collection."""
    global _chromadb_collection
    if _chromadb_collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chromadb_collection = client.get_or_create_collection(name=COLLECTION_NAME)
        logger.info(f"ChromaDB collection '{COLLECTION_NAME}' ready ({_chromadb_collection.count()} docs).")
    return _chromadb_collection


def refresh_collection() -> None:
    """Force-refresh the cached collection handle (call after inserts)."""
    global _chromadb_collection
    _chromadb_collection = None


def get_splitter() -> RecursiveCharacterTextSplitter:
    """Return a cached text splitter."""
    global _text_splitter
    if _text_splitter is None:
        _text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE_CHARS,
            chunk_overlap=CHUNK_OVERLAP_CHARS,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    return _text_splitter


# ---------------------------------------------------------------------------
# Document Loaders
# ---------------------------------------------------------------------------

def load_pdf(file_path: str) -> str:
    """Extract text from PDF using PyMuPDF; fall back to OCR for image pages."""
    text_parts: list[str] = []
    try:
        doc = fitz.open(file_path)
    except Exception as exc:
        logger.error(f"Cannot open PDF {file_path}: {exc}")
        return ""

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text("text") or ""

        if len(page_text.strip()) == 0:
            # OCR fallback: render page to image, then tesseract
            try:
                import pytesseract
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                page_text = pytesseract.image_to_string(img) or ""
                if page_text.strip():
                    logger.info(f"  OCR extracted {len(page_text)} chars from page {page_num + 1}")
            except ImportError:
                logger.warning(f"  pytesseract not available, skipping OCR on page {page_num + 1}")
                page_text = ""
            except Exception as ocr_exc:
                logger.warning(f"  OCR failed on page {page_num + 1}: {ocr_exc}")
                page_text = ""

        text_parts.append(page_text)

    doc.close()
    return "\n".join(text_parts).strip()


def load_docx(file_path: str) -> str:
    """Extract text from a DOCX file."""
    try:
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text)
    except Exception as exc:
        logger.error(f"Cannot read DOCX {file_path}: {exc}")
        return ""


def load_txt(file_path: str) -> str:
    """Read a plain-text file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as exc:
        logger.error(f"Cannot read TXT {file_path}: {exc}")
        return ""


LOADERS: dict[str, callable] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
}


# ---------------------------------------------------------------------------
# Core Pipeline Functions
# ---------------------------------------------------------------------------

def load_single_document(file_path: str) -> dict | None:
    """Load a single file and return {'filename', 'text'} or None."""
    ext = os.path.splitext(file_path)[1].lower()
    loader = LOADERS.get(ext)
    if loader is None:
        logger.warning(f"Unsupported file type: {ext} ({file_path})")
        return None

    text = loader(file_path)
    if not text.strip():
        logger.warning(f"No text extracted from {file_path}")
        return None

    filename = os.path.basename(file_path)
    logger.info(f"Loaded: {filename} ({len(text)} chars)")
    return {"filename": filename, "text": text}


def load_all_documents(folder: str = DOCUMENTS_DIR) -> list[dict]:
    """Load every supported file in a folder."""
    documents = []
    for filename in sorted(os.listdir(folder)):
        ext = os.path.splitext(filename)[1].lower()
        if ext in LOADERS:
            doc = load_single_document(os.path.join(folder, filename))
            if doc is not None:
                documents.append(doc)
    return documents


def chunk_documents(documents: list[dict]) -> list[dict]:
    """Split documents into chunks with metadata."""
    splitter = get_splitter()
    all_chunks: list[dict] = []

    for doc in documents:
        texts = splitter.split_text(doc["text"])
        for idx, chunk_text in enumerate(texts):
            all_chunks.append({
                "filename": doc["filename"],
                "chunk_index": idx,
                "text": chunk_text,
            })

    return all_chunks


def generate_embeddings(chunks: list[dict]) -> list[list[float]]:
    """Generate embeddings on CUDA for a list of chunk dicts."""
    model = get_embedding_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, device=DEVICE)
    return embeddings.tolist()


def store_in_chromadb(chunks: list[dict], embeddings: list[list[float]]) -> int:
    """Upsert chunks + embeddings into ChromaDB. Returns count stored."""
    collection = get_collection()

    ids = [f"{c['filename']}_chunk{c['chunk_index']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [{"filename": c["filename"], "chunk_index": c["chunk_index"]} for c in chunks]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info(f"Stored {len(chunks)} chunks in ChromaDB (total: {collection.count()}).")
    return len(chunks)


# ---------------------------------------------------------------------------
# High-Level Ingest Functions
# ---------------------------------------------------------------------------

def ingest_file(file_path: str) -> int:
    """Full pipeline for a single file: load -> chunk -> embed -> store."""
    doc = load_single_document(file_path)
    if doc is None:
        return 0

    chunks = chunk_documents([doc])
    if not chunks:
        return 0

    embeddings = generate_embeddings(chunks)
    count = store_in_chromadb(chunks, embeddings)
    refresh_collection()
    return count


def ingest_folder(folder: str = DOCUMENTS_DIR) -> int:
    """Full pipeline for every file in a folder."""
    documents = load_all_documents(folder)
    if not documents:
        logger.info("No documents to ingest.")
        return 0

    chunks = chunk_documents(documents)
    logger.info(f"Chunked {len(documents)} documents into {len(chunks)} chunks.")

    embeddings = generate_embeddings(chunks)
    logger.info(f"Generated {len(embeddings)} embeddings (dim={len(embeddings[0])}).")

    count = store_in_chromadb(chunks, embeddings)
    refresh_collection()
    return count


# ---------------------------------------------------------------------------
# File Watcher (auto-ingest new documents)
# ---------------------------------------------------------------------------

class DocumentWatcher:
    """Watches the documents folder and auto-ingests new files."""

    def __init__(self, folder: str = DOCUMENTS_DIR):
        self.folder = folder
        self._observer = None

    def start(self):
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler

        watcher = self

        class _Handler(FileSystemEventHandler):
            def on_created(self, event):
                if event.is_directory:
                    return
                ext = os.path.splitext(event.src_path)[1].lower()
                if ext in LOADERS:
                    logger.info(f"[WATCHER] New file detected: {event.src_path}")
                    try:
                        count = ingest_file(event.src_path)
                        logger.info(f"[WATCHER] Ingested {count} chunks from {os.path.basename(event.src_path)}")
                    except Exception as exc:
                        logger.error(f"[WATCHER] Failed to ingest {event.src_path}: {exc}")

        self._observer = Observer()
        self._observer.schedule(_Handler(), self.folder, recursive=False)
        self._observer.daemon = True
        self._observer.start()
        logger.info(f"[WATCHER] Monitoring {self.folder}/ for new documents.")

    def stop(self):
        if self._observer:
            self._observer.stop()
            self._observer.join()
            logger.info("[WATCHER] Stopped.")


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        # Watch mode: ingest existing + watch for new files
        total = ingest_folder()
        print(f"Ingestion complete: {total} chunks stored.")
        watcher = DocumentWatcher()
        watcher.start()
        print(f"Watching {DOCUMENTS_DIR}/ for new files. Press Ctrl+C to stop.")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            watcher.stop()
    else:
        # One-shot mode: ingest all and exit
        total = ingest_folder()
        print(f"\nIngestion complete: {total} chunks stored.")
        coll = get_collection()
        print(f"ChromaDB collection '{COLLECTION_NAME}' now has {coll.count()} documents.")
