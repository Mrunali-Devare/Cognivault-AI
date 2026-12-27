"""Cognivault AI - Phase 3: PDF Document Ingestion.

This module ingests a local university PDF into a local SQLite database using:
- PyMuPDF (`import pymupdf`) for page-by-page text extraction
- Pure Python word-based chunking (~500 tokens with ~100-token overlap)
- Ollama's local embedding HTTP API (`http://127.0.0.1:11434/api/embed`)
- Python's built-in `sqlite3` module for persistent local storage

No ChromaDB, sentence-transformers, gRPC, PyTorch, or cloud APIs are used.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import struct
import sys
import time
from typing import Any
from urllib import error as url_error
from urllib import request as url_request
from urllib.parse import urlparse

import pymupdf

# ---------------------------------------------------------------------------
# Default Configuration Constants
# ---------------------------------------------------------------------------
DEFAULT_PDF_PATH = Path("data") / "source_document.pdf"
DEFAULT_DB_PATH = Path("data") / "cognivault.db"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

MIN_REQUIRED_PAGES = 40
DEFAULT_CHUNK_TOKENS = 500
DEFAULT_OVERLAP_TOKENS = 100
DEFAULT_BATCH_SIZE = 16
REQUEST_TIMEOUT_SECONDS = 120

# Approximate English token-to-word conversion used for dependency-free chunking.
# Rule of thumb: 1 word ~= 1.33 tokens  =>  0.75 words ~= 1 token.
# So 500 tokens ~= 375 words, and 100 tokens ~= 75 words.
WORDS_PER_TOKEN = 0.75
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


# ---------------------------------------------------------------------------
# Text & Token Helpers
# ---------------------------------------------------------------------------
def clean_page_text(text: str) -> str:
    """Normalize line breaks and repeated whitespace while keeping text readable."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of spaces/tabs on each line without destroying paragraphs.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to a single blank line.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def tokens_to_words(token_count: int) -> int:
    """Convert an approximate token count to a word count."""
    return max(1, round(token_count * WORDS_PER_TOKEN))


def estimate_tokens(text: str) -> int:
    """Estimate token count from whitespace-separated words (no tokenizer needed)."""
    word_count = len(text.split())
    if word_count == 0:
        return 0
    return max(1, round(word_count / WORDS_PER_TOKEN))


def chunk_text_with_overlap(
    text: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split a page's text into overlapping chunks of ~chunk_tokens tokens.

    Splitting within each page guarantees every chunk maps accurately to one
    exact original PDF page number.
    """
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be greater than 0.")
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be >= 0 and strictly less than chunk_tokens.")

    words = text.split()
    if not words:
        return []

    chunk_words = tokens_to_words(chunk_tokens)
    overlap_words = min(chunk_words - 1, round(overlap_tokens * WORDS_PER_TOKEN)) if overlap_tokens > 0 else 0
    step_words = chunk_words - overlap_words

    chunks: list[str] = []
    start = 0
    total_words = len(words)

    while start < total_words:
        end = min(start + chunk_words, total_words)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        # Stop once we reach the end so we do not emit a redundant trailing slice.
        if end >= total_words:
            break
        start += step_words

    return chunks


# ---------------------------------------------------------------------------
# Step 1: PDF Extraction (PyMuPDF)
# ---------------------------------------------------------------------------
def extract_pdf_pages(
    pdf_path: Path,
    min_pages: int = MIN_REQUIRED_PAGES,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract text page by page from a PDF using PyMuPDF.

    Returns:
        pages: List of dicts with {"page_number": int (1-indexed), "text": str}.
        stats: Real counts for total_pages, extracted_pages, empty_pages, error_pages.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at '{pdf_path}'. "
            "Place your source PDF at data/source_document.pdf or pass --pdf <path>."
        )
    if not pdf_path.is_file():
        raise ValueError(f"Expected a PDF file, but '{pdf_path}' is not a regular file.")

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    pages: list[dict[str, Any]] = []
    stats = {
        "total_pages": 0,
        "extracted_pages": 0,
        "empty_pages": 0,
        "error_pages": 0,
    }

    try:
        total_pages = doc.page_count
        stats["total_pages"] = total_pages

        if total_pages < min_pages:
            raise ValueError(
                f"PDF validation failed: '{pdf_path.name}' has only {total_pages} page(s), "
                f"but at least {min_pages} pages are required."
            )

        print(f"[1/4] Extracting text from '{pdf_path}' ({total_pages} pages)...")

        for page_index in range(total_pages):
            page_number = page_index + 1  # Preserve original 1-indexed PDF page number.
            try:
                page = doc.load_page(page_index)
                raw_text = page.get_text("text") or ""
                cleaned_text = clean_page_text(raw_text)
            except Exception as exc:
                stats["error_pages"] += 1
                print(f"  [WARN] Page {page_number}: extraction error ({exc}). Skipping.")
                continue

            if not cleaned_text:
                stats["empty_pages"] += 1
                print(f"  [INFO] Page {page_number}: empty or image-only page. Skipping.")
                continue

            pages.append({"page_number": page_number, "text": cleaned_text})
            stats["extracted_pages"] += 1

            # Print concise progress updates for long PDFs.
            if page_number % 25 == 0 or page_number == total_pages:
                print(f"  Progress: processed {page_number}/{total_pages} pages...")
    finally:
        doc.close()

    if stats["extracted_pages"] == 0:
        raise RuntimeError(
            f"No readable text could be extracted from '{pdf_path}'. "
            "If this PDF is scanned images only, OCR is required."
        )

    return pages, stats


# ---------------------------------------------------------------------------
# Step 2: Chunking
# ---------------------------------------------------------------------------
def build_chunks(
    pages: list[dict[str, Any]],
    document_name: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """Convert extracted pages into chunk records while preserving PDF page numbers."""
    print(
        f"[2/4] Splitting text into chunks (~{chunk_tokens} tokens, "
        f"~{overlap_tokens}-token overlap)..."
    )

    chunks: list[dict[str, Any]] = []
    global_chunk_index = 0

    for page in pages:
        page_number = page["page_number"]
        page_chunks = chunk_text_with_overlap(
            text=page["text"],
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        for text_chunk in page_chunks:
            chunks.append(
                {
                    "document_name": document_name,
                    "page_number": page_number,
                    "chunk_index": global_chunk_index,
                    "chunk_text": text_chunk,
                    "approx_token_count": estimate_tokens(text_chunk),
                }
            )
            global_chunk_index += 1

    print(f"  Generated {len(chunks)} chunks across {len(pages)} non-empty pages.")
    return chunks


# ---------------------------------------------------------------------------
# Step 3: Local Ollama Embeddings API
# ---------------------------------------------------------------------------
def _assert_local_ollama_url(ollama_url: str) -> str:
    """Ensure the Ollama endpoint strictly points to this local machine."""
    cleaned_url = ollama_url.rstrip("/")
    parsed = urlparse(cleaned_url)
    if parsed.scheme != "http" or (parsed.hostname or "").lower() not in LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-local Ollama URL '{ollama_url}'. "
            "Only localhost (127.0.0.1 / localhost / ::1) is allowed."
        )
    return cleaned_url


def _ollama_json_request(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Send a local GET or POST JSON request to Ollama using Python stdlib only."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    method = "POST" if payload is not None else "GET"

    req = url_request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with url_request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return json.loads(body)
    except url_error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code} at {url}: {detail}") from exc
    except url_error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to local Ollama server at {url}: {exc.reason}. "
            "Make sure Ollama is running (e.g. open Ollama or run 'ollama serve')."
        ) from exc


def _model_matches(requested_model: str, installed_models: list[str]) -> bool:
    """Match model names whether or not ':latest' tag is specified."""
    req = requested_model.strip().lower()
    for installed in installed_models:
        inst = installed.strip().lower()
        if inst == req:
            return True
        if ":" not in req and inst == f"{req}:latest":
            return True
    return False


def verify_ollama_model(embed_model: str, ollama_url: str = DEFAULT_OLLAMA_URL) -> list[str]:
    """Verify local Ollama is running and the requested embedding model is downloaded."""
    base_url = _assert_local_ollama_url(ollama_url)
    tags_data = _ollama_json_request(f"{base_url}/api/tags", payload=None, timeout=15)
    installed_models = [
        item.get("name", "") for item in tags_data.get("models", []) if item.get("name")
    ]

    if not _model_matches(embed_model, installed_models):
        installed_display = ", ".join(installed_models) if installed_models else "(none)"
        raise RuntimeError(
            f"Embedding model '{embed_model}' is not downloaded locally in Ollama.\n"
            f"  Currently installed models: {installed_display}\n"
            f"  To download it once for offline use, run:\n"
            f"    ollama pull {embed_model}\n"
            "  Then re-run: python ingest.py"
        )

    return installed_models


def generate_embeddings(
    texts: list[str],
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[list[float]]:
    """Generate embedding vectors via Ollama's local /api/embed endpoint."""
    if not texts:
        return []
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    base_url = _assert_local_ollama_url(ollama_url)
    embed_endpoint = f"{base_url}/api/embed"

    print(
        f"[3/4] Generating embeddings for {len(texts)} chunks "
        f"using local Ollama model '{embed_model}'..."
    )

    all_embeddings: list[list[float]] = []
    total = len(texts)

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        payload = {"model": embed_model, "input": batch}

        try:
            response = _ollama_json_request(embed_endpoint, payload=payload)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Embedding batch failed (chunks {start + 1}-{start + len(batch)} of {total}): {exc}"
            ) from exc

        batch_vectors = response.get("embeddings")
        if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"Unexpected response from {embed_endpoint}: "
                f"expected {len(batch)} embeddings, got "
                f"{len(batch_vectors) if isinstance(batch_vectors, list) else type(batch_vectors).__name__}."
            )

        for vector in batch_vectors:
            if not isinstance(vector, list) or not vector:
                raise RuntimeError("Received an empty or invalid embedding vector from Ollama.")
            all_embeddings.append([float(v) for v in vector])

        done = min(start + batch_size, total)
        print(f"  Progress: embedded {done}/{total} chunks...")

    return all_embeddings


# ---------------------------------------------------------------------------
# Step 4: SQLite Persistent Storage
# ---------------------------------------------------------------------------
def pack_embedding(vector: list[float]) -> bytes:
    """Pack a list of floats into compact little-endian float32 bytes for SQLite BLOB."""
    return struct.pack(f"<{len(vector)}f", *vector)


def init_database(conn: sqlite3.Connection) -> None:
    """Create the local SQLite schema if it does not already exist."""
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_name TEXT NOT NULL,
            source_path TEXT NOT NULL,
            total_pages INTEGER NOT NULL,
            extracted_pages INTEGER NOT NULL,
            chunk_tokens INTEGER NOT NULL,
            overlap_tokens INTEGER NOT NULL,
            embed_model TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(document_name, chunk_tokens, overlap_tokens, embed_model)
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            document_name TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            chunk_text TEXT NOT NULL,
            approx_token_count INTEGER NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_page_number ON chunks(page_number);
        """
    )


def store_in_sqlite(
    db_path: Path,
    document_name: str,
    source_path: Path,
    total_pages: int,
    extracted_pages: int,
    chunk_tokens: int,
    overlap_tokens: int,
    embed_model: str,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> int:
    """Save document metadata, chunks, page numbers, and embedding BLOBs to SQLite.

    Re-running ingestion with the same (document_name, chunk_tokens, overlap_tokens,
    embed_model) cleanly replaces the old entry without creating duplicate chunks.
    Different chunk sizes are stored separately so experiments stay isolated.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch between chunks ({len(chunks)}) and embeddings ({len(embeddings)})."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[4/4] Storing {len(embeddings)} chunks and embeddings in SQLite '{db_path}'...")

    created_at = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(str(db_path))
    try:
        init_database(conn)
        with conn:
            # Remove any previous run for this exact document + config combination.
            conn.execute(
                """
                DELETE FROM documents
                WHERE document_name = ?
                  AND chunk_tokens = ?
                  AND overlap_tokens = ?
                  AND embed_model = ?
                """,
                (document_name, chunk_tokens, overlap_tokens, embed_model),
            )

            cursor = conn.execute(
                """
                INSERT INTO documents (
                    document_name,
                    source_path,
                    total_pages,
                    extracted_pages,
                    chunk_tokens,
                    overlap_tokens,
                    embed_model,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_name,
                    str(source_path),
                    total_pages,
                    extracted_pages,
                    chunk_tokens,
                    overlap_tokens,
                    embed_model,
                    created_at,
                ),
            )
            document_id = cursor.lastrowid

            rows = [
                (
                    document_id,
                    chunk["document_name"],
                    chunk["page_number"],
                    chunk["chunk_index"],
                    chunk["chunk_text"],
                    chunk["approx_token_count"],
                    len(vector),
                    pack_embedding(vector),
                )
                for chunk, vector in zip(chunks, embeddings)
            ]

            conn.executemany(
                """
                INSERT INTO chunks (
                    document_id,
                    document_name,
                    page_number,
                    chunk_index,
                    chunk_text,
                    approx_token_count,
                    embedding_dim,
                    embedding
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

        stored_count = len(rows)
        return stored_count
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Summary Printer & Orchestrator
# ---------------------------------------------------------------------------
def print_summary(summary: dict[str, Any]) -> None:
    """Print an honest, measured ingestion summary."""
    print("\n" + "=" * 52)
    print("INGESTION SUMMARY")
    print("=" * 52)
    print(f"Document name               : {summary['document_name']}")
    print(f"SQLite database             : {summary['db_path']}")
    print(f"Embedding model             : {summary['embed_model']}")
    print(f"Chunk config                : ~{summary['chunk_tokens']} tokens / ~{summary['overlap_tokens']} overlap")
    print("-" * 52)
    print(f"Total PDF pages             : {summary['total_pages']}")
    print(f"Pages successfully extracted: {summary['extracted_pages']}")
    print(f"Empty pages skipped         : {summary['empty_pages']}")
    print(f"Page extraction errors      : {summary['error_pages']}")
    print(f"Total chunks generated      : {summary['total_chunks']}")
    print(f"Total embeddings stored     : {summary['total_embeddings_stored']}")
    if summary.get("embedding_dim"):
        print(f"Embedding vector dimension  : {summary['embedding_dim']}")
    print(f"Processing time             : {summary['processing_time_seconds']:.2f} seconds")
    if summary.get("dry_run"):
        print("Mode                        : DRY RUN (no embeddings generated, DB untouched)")
    print("=" * 52)


def ingest_document(
    pdf_path: Path = DEFAULT_PDF_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    min_pages: int = MIN_REQUIRED_PAGES,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the full PDF ingestion pipeline and return measured statistics."""
    start_time = time.perf_counter()
    document_name = pdf_path.name

    # Validate PDF and extract page text with preserved 1-indexed page numbers.
    pages, page_stats = extract_pdf_pages(pdf_path=pdf_path, min_pages=min_pages)

    # Split extracted text into overlapping chunks per page.
    chunks = build_chunks(
        pages=pages,
        document_name=document_name,
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
    )

    embeddings_stored = 0
    embedding_dim = 0

    if dry_run:
        print("[3/4] Dry run enabled: skipping Ollama embeddings.")
        print("[4/4] Dry run enabled: skipping SQLite write.")
    else:
        # Confirm Ollama is running locally and the embedding model is available.
        verify_ollama_model(embed_model=embed_model, ollama_url=ollama_url)

        texts = [chunk["chunk_text"] for chunk in chunks]
        embeddings = generate_embeddings(
            texts=texts,
            embed_model=embed_model,
            ollama_url=ollama_url,
            batch_size=batch_size,
        )
        embedding_dim = len(embeddings[0]) if embeddings else 0

        embeddings_stored = store_in_sqlite(
            db_path=db_path,
            document_name=document_name,
            source_path=pdf_path,
            total_pages=page_stats["total_pages"],
            extracted_pages=page_stats["extracted_pages"],
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
            embed_model=embed_model,
            chunks=chunks,
            embeddings=embeddings,
        )

    elapsed = time.perf_counter() - start_time
    summary = {
        "document_name": document_name,
        "db_path": str(db_path),
        "embed_model": embed_model,
        "chunk_tokens": chunk_tokens,
        "overlap_tokens": overlap_tokens,
        "total_pages": page_stats["total_pages"],
        "extracted_pages": page_stats["extracted_pages"],
        "empty_pages": page_stats["empty_pages"],
        "error_pages": page_stats["error_pages"],
        "total_chunks": len(chunks),
        "total_embeddings_stored": embeddings_stored,
        "embedding_dim": embedding_dim,
        "processing_time_seconds": elapsed,
        "dry_run": dry_run,
    }
    print_summary(summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse command-line options for running ingestion."""
    parser = argparse.ArgumentParser(
        description="Ingest a local PDF into SQLite using PyMuPDF and Ollama local embeddings."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF_PATH,
        help=f"Path to source PDF (default: {DEFAULT_PDF_PATH})",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to local SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"Locally downloaded Ollama embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=DEFAULT_CHUNK_TOKENS,
        help=f"Approximate chunk size in tokens (default: {DEFAULT_CHUNK_TOKENS})",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=DEFAULT_OVERLAP_TOKENS,
        help=f"Approximate overlap between chunks in tokens (default: {DEFAULT_OVERLAP_TOKENS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Number of chunks per Ollama embedding request (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate PDF extraction and chunking without calling Ollama or writing SQLite.",
    )
    return parser.parse_args()


def main() -> int:
    """Run ingestion from the command line and return an exit status code."""
    args = parse_args()
    try:
        ingest_document(
            pdf_path=args.pdf,
            db_path=args.db,
            embed_model=args.embed_model,
            ollama_url=args.ollama_url,
            chunk_tokens=args.chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            batch_size=args.batch_size,
            min_pages=MIN_REQUIRED_PAGES,
            dry_run=args.dry_run,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Ingestion interrupted by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
