"""Cognivault AI - Phase 4 Finalized Local RAG Pipeline.

Supports three configurable retrieval modes over local SQLite databases:
- `semantic` : local Ollama (`nomic-embed-text`) + pure Python cosine similarity
- `keyword`  : in-memory SQLite FTS5 BM25 (SQL LIKE fallback; skips embedding model)
- `hybrid`   : semantic + keyword combined via Reciprocal Rank Fusion (RRF)

Database separation:
- Baseline database (preserved untouched): `data/cognivault.db`
- Improved experimental database (default): `data/cognivault_experiment.db`

Safety guarantees:
- Opens SQLite databases strictly READ-ONLY (`?mode=ro`).
- Distinguishes pure abstention from contradictory answer + trailing abstention.
- Extracts citations independently and validates every cited page against retrieved pages.
- Reuses a local HTTP keep-alive connection for Ollama requests with explicit timeout handling.
- Zero ChromaDB, sentence-transformers, gRPC, PyTorch, or cloud APIs.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
from pathlib import Path
import re
import socket
import sqlite3
import struct
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

from ingest import (
    DEFAULT_DB_PATH as BASELINE_DB_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    REQUEST_TIMEOUT_SECONDS,
    _assert_local_ollama_url,
    _model_matches,
)

# ---------------------------------------------------------------------------
# Default RAG Constants
# ---------------------------------------------------------------------------
EXPERIMENT_DB_PATH = Path("data") / "cognivault_experiment.db"
# Improved experimental DB is default; baseline DB remains intact at BASELINE_DB_PATH.
DEFAULT_DB_PATH = EXPERIMENT_DB_PATH

DEFAULT_CHAT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.25  # Conservative gate; set 0.0 to disable.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_RETRIEVAL_MODE = "semantic"
VALID_RETRIEVAL_MODES = ("semantic", "keyword", "hybrid")
DEFAULT_RRF_K = 60  # Standard Reciprocal Rank Fusion smoothing constant.
DEFAULT_CANDIDATE_MULTIPLIER = 3

# Reused HTTP keep-alive connection per (host, port, thread) for lower overhead.
_HTTP_LOCAL = threading.local()


def _local_ollama_request(
    base_url: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Send a local GET/POST JSON request to Ollama using a reusable HTTP connection."""
    clean_base = _assert_local_ollama_url(base_url)
    parsed = urlparse(clean_base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    key = (host, port)

    method = "POST" if payload is not None else "GET"
    body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"} if payload is not None else {"Connection": "keep-alive"}

    if not hasattr(_HTTP_LOCAL, "conns"):
        _HTTP_LOCAL.conns = {}

    last_error: Exception | None = None
    # One automatic reconnect retry if a pooled keep-alive socket was closed by Ollama.
    for attempt in range(2):
        conn: http.client.HTTPConnection | None = _HTTP_LOCAL.conns.get(key)
        if conn is None:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
            _HTTP_LOCAL.conns[key] = conn
        else:
            conn.timeout = timeout
            if conn.sock is not None:
                conn.sock.settimeout(timeout)

        try:
            conn.request(method, path, body=body_bytes, headers=headers)
            response = conn.getresponse()
            raw = response.read().decode("utf-8", errors="replace")
            if response.status >= 400:
                raise RuntimeError(
                    f"Ollama HTTP {response.status} at {clean_base}{path}: {raw}"
                )
            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Ollama returned invalid JSON at {clean_base}{path}: {exc}"
                ) from exc
        except (TimeoutError, socket.timeout) as exc:
            _HTTP_LOCAL.conns.pop(key, None)
            try:
                conn.close()
            except OSError:
                pass
            raise RuntimeError(
                f"Ollama request timed out after {timeout}s at {clean_base}{path}."
            ) from exc
        except (http.client.HTTPException, ConnectionError, OSError) as exc:
            _HTTP_LOCAL.conns.pop(key, None)
            try:
                conn.close()
            except OSError:
                pass
            last_error = exc
            if attempt == 0:
                continue

    raise RuntimeError(
        f"Could not connect to local Ollama server at {clean_base}{path}: {last_error}. "
        "Make sure Ollama is running (e.g. open Ollama or run 'ollama serve')."
    ) from last_error


def verify_ollama_model(
    embed_model: str,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 15,
) -> list[str]:
    """Verify local Ollama is reachable and the requested model is downloaded."""
    tags_data = _local_ollama_request(ollama_url, "/api/tags", payload=None, timeout=timeout)
    installed_models = [
        item.get("name", "") for item in tags_data.get("models", []) if item.get("name")
    ]
    if not _model_matches(embed_model, installed_models):
        installed_display = ", ".join(installed_models) if installed_models else "(none)"
        raise RuntimeError(
            f"Ollama model '{embed_model}' is not downloaded locally.\n"
            f"  Currently installed models: {installed_display}\n"
            f"  To download it once for offline use, run:\n"
            f"    ollama pull {embed_model}"
        )
    return installed_models


def check_ollama_models(
    models: list[str],
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = 15,
) -> list[str]:
    """Verify multiple local Ollama models in a single /api/tags HTTP call."""
    tags_data = _local_ollama_request(ollama_url, "/api/tags", payload=None, timeout=timeout)
    installed_models = [
        item.get("name", "") for item in tags_data.get("models", []) if item.get("name")
    ]
    missing = [m for m in models if not _model_matches(m, installed_models)]
    if missing:
        installed_display = ", ".join(installed_models) if installed_models else "(none)"
        pulls = " && ".join(f"ollama pull {m}" for m in missing)
        raise RuntimeError(
            f"Missing local Ollama model(s): {', '.join(missing)}.\n"
            f"  Currently installed models: {installed_display}\n"
            f"  Download locally with: {pulls}"
        )
    return installed_models

# Standard English stop words excluded from keyword matching.
# Roman numerals (i-x) are explicitly preserved so "Semester I" != "Semester II".
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "have", "how", "in", "include", "included", "into", "is",
    "it", "may", "of", "on", "or", "should", "that", "the", "their", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "according", "give", "list", "tell", "me",
    "about", "explain", "describe", "expected",
}
ROMAN_NUMERALS = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}

ABSTENTION_MESSAGE = (
    "I could not find sufficient information to answer this question from the uploaded document."
)


# ---------------------------------------------------------------------------
# Validation & Embedding Helpers
# ---------------------------------------------------------------------------
def validate_question(question: str) -> str:
    """Validate and clean the user's question."""
    if not isinstance(question, str):
        raise ValueError("Question must be a string.")
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question cannot be empty. Please enter a valid question.")
    return cleaned


def unpack_embedding(blob: Any, expected_dim: int) -> list[float]:
    """Unpack a little-endian float32 SQLite BLOB into a validated Python float list."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError(f"Invalid embedding blob type: {type(blob).__name__}.")
    if not isinstance(expected_dim, int) or expected_dim <= 0:
        raise ValueError(f"Invalid embedding dimension metadata: {expected_dim!r}.")

    raw_bytes = bytes(blob)
    expected_bytes = expected_dim * 4
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"Corrupt embedding blob: expected {expected_bytes} bytes for dim={expected_dim}, "
            f"got {len(raw_bytes)} bytes."
        )

    vector = list(struct.unpack(f"<{expected_dim}f", raw_bytes))
    if not all(math.isfinite(val) for val in vector):
        raise ValueError("Embedding vector contains NaN or infinite values.")
    return vector


def validate_query_embedding(vector: Any) -> list[float]:
    """Validate an embedding vector returned by Ollama."""
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("Ollama returned an empty or invalid question embedding.")
    floats = [float(v) for v in vector]
    if not all(math.isfinite(val) for val in floats):
        raise RuntimeError("Question embedding contains NaN or infinite values.")
    if math.sqrt(sum(val * val for val in floats)) == 0.0:
        raise RuntimeError("Question embedding has zero magnitude.")
    return floats


def embed_question(
    question: str,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> list[float]:
    """Generate an embedding vector for a user question via local Ollama /api/embed."""
    payload = {"model": embed_model, "input": [question]}
    response = _local_ollama_request(ollama_url, "/api/embed", payload=payload, timeout=timeout)
    embeddings = response.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != 1:
        raise RuntimeError(
            f"Unexpected embedding response from {ollama_url}/api/embed: expected 1 embedding."
        )
    return validate_query_embedding(embeddings[0])


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors in pure Python."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Embedding dimension mismatch: query has {len(vec_a)}, "
            f"chunk has {len(vec_b)}."
        )

    dot_product = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        dot_product += a * b
        norm_a_sq += a * a
        norm_b_sq += b * b

    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        raise ValueError("Cannot compute cosine similarity with a zero-magnitude vector.")

    return dot_product / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))


# ---------------------------------------------------------------------------
# SQLite Loading & Retrieval
# ---------------------------------------------------------------------------
def _select_document_row(
    conn: sqlite3.Connection,
    embed_model: str,
    document_id: int | None = None,
    chunk_tokens: int | None = None,
) -> dict[str, Any]:
    """Locate the target indexed document row in `documents` matching ingest.py schema."""
    table_names = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if "documents" not in table_names or "chunks" not in table_names:
        raise RuntimeError(
            "SQLite database is missing required tables ('documents', 'chunks'). "
            "Run 'python ingest.py' first."
        )

    query = (
        "SELECT id, document_name, total_pages, extracted_pages, "
        "chunk_tokens, overlap_tokens, embed_model, created_at "
        "FROM documents WHERE 1=1"
    )
    params: list[Any] = []

    if document_id is not None:
        query += " AND id = ?"
        params.append(document_id)
    if chunk_tokens is not None:
        query += " AND chunk_tokens = ?"
        params.append(chunk_tokens)
    if document_id is None:
        query += " AND embed_model = ?"
        params.append(embed_model)

    query += " ORDER BY id DESC LIMIT 1"
    row = conn.execute(query, params).fetchone()

    if row is None:
        all_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if all_docs == 0:
            raise RuntimeError(
                "SQLite database is empty (no ingested documents found). "
                "Run 'python ingest.py' first."
            )
        raise RuntimeError(
            f"No indexed document found matching embed_model='{embed_model}'"
            f"{f', document_id={document_id}' if document_id is not None else ''}"
            f"{f', chunk_tokens={chunk_tokens}' if chunk_tokens is not None else ''}. "
            "Run 'python ingest.py' with matching settings."
        )

    return {
        "id": row[0],
        "document_name": row[1],
        "total_pages": row[2],
        "extracted_pages": row[3],
        "chunk_tokens": row[4],
        "overlap_tokens": row[5],
        "embed_model": row[6],
        "created_at": row[7],
    }


def load_chunks_from_sqlite(
    db_path: Path = DEFAULT_DB_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    document_id: int | None = None,
    chunk_tokens: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load stored chunks and unpacked embeddings from the local SQLite database."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"SQLite database not found at '{db_path}'. "
            "Run 'python ingest.py' first to create and populate it."
        )
    if not db_path.is_file():
        raise ValueError(f"Expected a database file, but '{db_path}' is not a regular file.")

    # Open strictly READ-ONLY so the baseline database and embeddings can never be mutated.
    read_only_uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(read_only_uri, uri=True)
    try:
        document_meta = _select_document_row(
            conn=conn,
            embed_model=embed_model,
            document_id=document_id,
            chunk_tokens=chunk_tokens,
        )

        rows = conn.execute(
            """
            SELECT id, document_name, page_number, chunk_index,
                   chunk_text, approx_token_count, embedding_dim, embedding
            FROM chunks
            WHERE document_id = ?
            ORDER BY chunk_index ASC
            """,
            (document_meta["id"],),
        ).fetchall()

        if not rows:
            raise RuntimeError(
                f"Document '{document_meta['document_name']}' (id={document_meta['id']}) "
                "has 0 stored chunks in SQLite. Re-run 'python ingest.py'."
            )

        chunks: list[dict[str, Any]] = []
        skipped_invalid = 0

        for row in rows:
            chunk_id, doc_name, page_number, chunk_index, chunk_text, approx_tokens, emb_dim, blob = row
            try:
                vector = unpack_embedding(blob, emb_dim)
            except ValueError as exc:
                skipped_invalid += 1
                print(
                    f"[WARN] Skipping invalid chunk embedding (id={chunk_id}, page={page_number}): {exc}",
                    file=sys.stderr,
                )
                continue

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_name": doc_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                    "approx_token_count": approx_tokens,
                    "embedding_dim": emb_dim,
                    "embedding": vector,
                }
            )

        if not chunks:
            raise RuntimeError(
                f"All {skipped_invalid} stored chunk embeddings were invalid. "
                "Re-run 'python ingest.py' to rebuild embeddings."
            )

        return document_meta, chunks
    finally:
        conn.close()


def retrieve_top_k_chunks(
    query_embedding: list[float],
    chunks: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Rank chunks by cosine similarity and return the top_k most relevant passages."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if not chunks:
        raise RuntimeError("No chunks available for retrieval.")

    query_dim = len(query_embedding)
    scored: list[dict[str, Any]] = []

    for chunk in chunks:
        chunk_dim = len(chunk["embedding"])
        if chunk_dim != query_dim:
            raise ValueError(
                f"Embedding dimension mismatch! Query embedding has {query_dim} dimensions, "
                f"but stored chunk (id={chunk['chunk_id']}, page={chunk['page_number']}) "
                f"has {chunk_dim} dimensions. Ensure ingestion and querying use the same model."
            )

        try:
            score = cosine_similarity(query_embedding, chunk["embedding"])
        except ValueError as exc:
            print(
                f"[WARN] Skipping chunk (id={chunk['chunk_id']}, page={chunk['page_number']}) "
                f"during similarity scoring: {exc}",
                file=sys.stderr,
            )
            continue

        scored.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_name": chunk["document_name"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "chunk_text": chunk["chunk_text"],
                "approx_token_count": chunk["approx_token_count"],
                "similarity_score": round(score, 6),
            }
        )

    if not scored:
        raise RuntimeError("Could not score any stored chunks against the question embedding.")

    scored.sort(key=lambda item: item["similarity_score"], reverse=True)
    top_results = scored[:top_k]

    for rank, item in enumerate(top_results, start=1):
        item["rank"] = rank

    return top_results


# ---------------------------------------------------------------------------
# Keyword Retrieval (In-Memory SQLite FTS5 + SQL LIKE Fallback) & RRF Fusion
# ---------------------------------------------------------------------------
def extract_keyword_terms(question: str) -> list[str]:
    """Extract informative lowercase terms while keeping Roman numerals (e.g. 'i')."""
    raw_tokens = re.findall(r"[a-zA-Z0-9]+", question.lower())
    return [
        tok
        for tok in raw_tokens
        if tok not in STOP_WORDS and (len(tok) > 1 or tok in ROMAN_NUMERALS)
    ]


def extract_keyword_phrases(terms: list[str]) -> list[str]:
    """Build adjacent 2-term phrases from the extracted content terms."""
    seen: set[str] = set()
    phrases: list[str] = []
    for idx in range(len(terms) - 1):
        phrase = f"{terms[idx]} {terms[idx + 1]}"
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def _deduplicate_terms(terms: list[str]) -> list[str]:
    """Preserve term order while removing duplicates."""
    seen: set[str] = set()
    unique: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            unique.append(term)
    return unique


def _fts5_supported() -> bool:
    """Return True if this Python's SQLite build includes FTS5."""
    test_conn = sqlite3.connect(":memory:")
    try:
        test_conn.execute("CREATE VIRTUAL TABLE _fts_check USING fts5(content)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        test_conn.close()


def _build_chunk_lookup(chunks: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Map chunk_id -> chunk metadata dict."""
    return {chunk["chunk_id"]: chunk for chunk in chunks}


def keyword_retrieve_fts5(
    question: str,
    chunks: list[dict[str, Any]],
    candidate_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank chunks using an in-memory SQLite FTS5 BM25 index (baseline DB untouched).

    Strategy (general-purpose, no document-specific rules):
    1. Search exact adjacent 2-term phrases and order matching phrases by document
       frequency ascending (rarest exact phrase first — standard IDF intuition).
    2. Backfill remaining slots with FTS5 BM25 matches on individual content terms.
    """
    ordered_terms = extract_keyword_terms(question)
    unique_terms = _deduplicate_terms(ordered_terms)
    phrases = extract_keyword_phrases(ordered_terms)
    lookup = _build_chunk_lookup(chunks)

    meta: dict[str, Any] = {
        "keyword_backend": "sqlite_fts5",
        "keyword_terms": unique_terms,
        "keyword_phrases": [],
    }
    if not unique_terms or not chunks:
        return [], meta

    mem = sqlite3.connect(":memory:")
    try:
        mem.execute(
            "CREATE VIRTUAL TABLE chunks_fts USING fts5("
            "chunk_id UNINDEXED, page_number UNINDEXED, chunk_text"
            ")"
        )
        mem.executemany(
            "INSERT INTO chunks_fts(chunk_id, page_number, chunk_text) VALUES (?, ?, ?)",
            [(c["chunk_id"], c["page_number"], c["chunk_text"]) for c in chunks],
        )

        # 1. Measure document frequency of each exact 2-term phrase.
        phrase_matches: list[tuple[int, str, list[tuple[int, float]]]] = []
        for phrase in phrases:
            fts_phrase = f'"{phrase}"'
            hits = mem.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score ASC
                """,
                (fts_phrase,),
            ).fetchall()
            if hits:
                phrase_matches.append((len(hits), phrase, hits))

        # Rarest exact phrase first (highest specificity / IDF).
        phrase_matches.sort(key=lambda item: item[0])
        meta["keyword_phrases"] = [
            {"phrase": phrase, "doc_frequency": df}
            for df, phrase, _ in phrase_matches
        ]

        results: list[dict[str, Any]] = []
        seen_ids: set[int] = set()

        for _, phrase, hits in phrase_matches:
            for chunk_id, bm25_raw in hits:
                if chunk_id in seen_ids or chunk_id not in lookup:
                    continue
                seen_ids.add(chunk_id)
                chunk = lookup[chunk_id]
                # Negate SQLite's bm25() so higher score = stronger match.
                results.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "document_name": chunk["document_name"],
                        "page_number": chunk["page_number"],
                        "chunk_index": chunk["chunk_index"],
                        "chunk_text": chunk["chunk_text"],
                        "approx_token_count": chunk["approx_token_count"],
                        "keyword_score": round(-float(bm25_raw), 6),
                        "matched_via": f'phrase:"{phrase}"',
                    }
                )
                if len(results) >= candidate_k:
                    break
            if len(results) >= candidate_k:
                break

        # 2. Backfill with individual content-term BM25 hits if slots remain.
        if len(results) < candidate_k:
            term_query = " OR ".join(f'"{t}"' for t in unique_terms)
            term_hits = mem.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) AS score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score ASC
                """,
                (term_query,),
            ).fetchall()
            for chunk_id, bm25_raw in term_hits:
                if chunk_id in seen_ids or chunk_id not in lookup:
                    continue
                seen_ids.add(chunk_id)
                chunk = lookup[chunk_id]
                results.append(
                    {
                        "chunk_id": chunk["chunk_id"],
                        "document_name": chunk["document_name"],
                        "page_number": chunk["page_number"],
                        "chunk_index": chunk["chunk_index"],
                        "chunk_text": chunk["chunk_text"],
                        "approx_token_count": chunk["approx_token_count"],
                        "keyword_score": round(-float(bm25_raw), 6),
                        "matched_via": "terms_bm25",
                    }
                )
                if len(results) >= candidate_k:
                    break

        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return results, meta
    finally:
        mem.close()


def keyword_retrieve_sql_like(
    question: str,
    chunks: list[dict[str, Any]],
    candidate_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fallback local SQL LIKE keyword search when SQLite FTS5 is unavailable."""
    ordered_terms = extract_keyword_terms(question)
    unique_terms = _deduplicate_terms(ordered_terms)
    phrases = extract_keyword_phrases(ordered_terms)
    lookup = _build_chunk_lookup(chunks)

    meta: dict[str, Any] = {
        "keyword_backend": "sql_like_fallback",
        "keyword_terms": unique_terms,
        "keyword_phrases": [],
    }
    if not unique_terms or not chunks:
        return [], meta

    mem = sqlite3.connect(":memory:")
    try:
        mem.execute(
            "CREATE TABLE chunks_kw (chunk_id INTEGER PRIMARY KEY, lower_text TEXT NOT NULL)"
        )
        mem.executemany(
            "INSERT INTO chunks_kw(chunk_id, lower_text) VALUES (?, ?)",
            [(c["chunk_id"], c["chunk_text"].lower()) for c in chunks],
        )

        scores: dict[int, float] = {}
        reasons: dict[int, str] = {}

        for phrase in phrases:
            rows = mem.execute(
                "SELECT chunk_id FROM chunks_kw WHERE lower_text LIKE ?",
                (f"%{phrase}%",),
            ).fetchall()
            if rows:
                df = len(rows)
                meta["keyword_phrases"].append({"phrase": phrase, "doc_frequency": df})
                idf_weight = math.log((len(chunks) + 1) / (df + 1)) + 1.0
                for (cid,) in rows:
                    scores[cid] = scores.get(cid, 0.0) + (2.0 * idf_weight)
                    reasons.setdefault(cid, f'phrase:"{phrase}"')

        for term in unique_terms:
            pattern = re.compile(rf"\b{re.escape(term)}\b")
            rows = mem.execute(
                "SELECT chunk_id, lower_text FROM chunks_kw WHERE lower_text LIKE ?",
                (f"%{term}%",),
            ).fetchall()
            matched_ids = [cid for cid, text in rows if pattern.search(text)]
            if matched_ids:
                idf_weight = math.log((len(chunks) + 1) / (len(matched_ids) + 1)) + 1.0
                for cid in matched_ids:
                    scores[cid] = scores.get(cid, 0.0) + idf_weight
                    reasons.setdefault(cid, "terms_like")

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:candidate_k]
        results: list[dict[str, Any]] = []
        for rank, (cid, kw_score) in enumerate(ranked, start=1):
            chunk = lookup[cid]
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "document_name": chunk["document_name"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    "chunk_text": chunk["chunk_text"],
                    "approx_token_count": chunk["approx_token_count"],
                    "keyword_score": round(kw_score, 6),
                    "matched_via": reasons.get(cid, "terms_like"),
                    "rank": rank,
                }
            )
        return results, meta
    finally:
        mem.close()


def retrieve_keyword_chunks(
    question: str,
    chunks: list[dict[str, Any]],
    candidate_k: int = DEFAULT_TOP_K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run local keyword retrieval using SQLite FTS5 if available, else SQL LIKE."""
    if candidate_k <= 0:
        raise ValueError("candidate_k must be greater than 0.")
    if _fts5_supported():
        return keyword_retrieve_fts5(question, chunks, candidate_k)
    return keyword_retrieve_sql_like(question, chunks, candidate_k)


def reciprocal_rank_fusion(
    semantic_results: list[dict[str, Any]],
    keyword_results: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """Combine semantic and keyword rankings using Reciprocal Rank Fusion (RRF).

    Formula for each chunk d:
        RRF(d) = 1 / (rrf_k + semantic_rank)  +  1 / (rrf_k + keyword_rank)
    (Each term is included only if chunk d appears in that ranking list.)
    """
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than 0.")

    fused: dict[int, dict[str, Any]] = {}

    for item in semantic_results:
        cid = item["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "document_name": item["document_name"],
                "page_number": item["page_number"],
                "chunk_index": item["chunk_index"],
                "chunk_text": item["chunk_text"],
                "approx_token_count": item["approx_token_count"],
                "similarity_score": item["similarity_score"],
                "keyword_score": None,
                "semantic_rank": item["rank"],
                "keyword_rank": None,
                "matched_via": None,
                "rrf_score": 0.0,
            },
        )
        entry["semantic_rank"] = item["rank"]
        entry["similarity_score"] = item["similarity_score"]
        entry["rrf_score"] += 1.0 / (rrf_k + item["rank"])

    for item in keyword_results:
        cid = item["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "document_name": item["document_name"],
                "page_number": item["page_number"],
                "chunk_index": item["chunk_index"],
                "chunk_text": item["chunk_text"],
                "approx_token_count": item["approx_token_count"],
                "similarity_score": None,
                "keyword_score": item["keyword_score"],
                "semantic_rank": None,
                "keyword_rank": item["rank"],
                "matched_via": item.get("matched_via"),
                "rrf_score": 0.0,
            },
        )
        entry["keyword_rank"] = item["rank"]
        entry["keyword_score"] = item["keyword_score"]
        entry["matched_via"] = item.get("matched_via")
        entry["rrf_score"] += 1.0 / (rrf_k + item["rank"])

    ranked = sorted(
        fused.values(),
        key=lambda e: (
            e["rrf_score"],
            e["similarity_score"] if e["similarity_score"] is not None else -1.0,
            -e["chunk_index"],
        ),
        reverse=True,
    )

    top_fused = ranked[:top_k]
    for rank, item in enumerate(top_fused, start=1):
        item["rank"] = rank
        item["rrf_score"] = round(item["rrf_score"], 6)

    return top_fused


# ---------------------------------------------------------------------------
# Prompting, Citations & Local LLM Generation
# ---------------------------------------------------------------------------
def build_grounded_prompt(question: str, sources: list[dict[str, Any]]) -> tuple[str, str]:
    """Construct strict system and user prompts grounded solely in retrieved chunks."""
    context_blocks: list[str] = []
    for src in sources:
        header = (
            f"[Source {src['rank']} | Document: {src['document_name']} | "
            f"PDF Page {src['page_number']}]"
        )
        context_blocks.append(f"{header}\n{src['chunk_text']}")

    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are Cognivault AI, a strict document-grounded university assistant. "
        "Follow these rules without exception:\n"
        "1. Answer ONLY using facts explicitly stated in the provided Context passages.\n"
        "2. Do NOT use any outside knowledge, memory, or assumptions.\n"
        "3. Do NOT invent facts, numbers, quotations, or PDF page numbers.\n"
        "4. Every factual statement must cite the exact supporting PDF page number(s) "
        "from the passage headers using the format (PDF Page X) or (PDF Pages X, Y).\n"
        "5. If the Context does not contain enough information to answer the question, "
        "reply with this EXACT sentence and nothing else:\n"
        f"{ABSTENTION_MESSAGE}"
    )

    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer (use only the Context above and cite exact PDF page numbers):"
    )

    return system_prompt, user_prompt


def generate_answer(
    question: str,
    sources: list[dict[str, Any]],
    chat_model: str = DEFAULT_CHAT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> str:
    """Generate a grounded answer from local Ollama /api/generate."""
    system_prompt, user_prompt = build_grounded_prompt(question, sources)
    payload = {
        "model": chat_model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }

    response = _local_ollama_request(ollama_url, "/api/generate", payload=payload, timeout=timeout)
    answer_text = response.get("response")
    if not isinstance(answer_text, str) or not answer_text.strip():
        raise RuntimeError(f"Ollama returned an empty answer from model '{chat_model}'.")
    return answer_text.strip()


def extract_all_mentioned_pages(answer_text: str) -> list[int]:
    """Extract every page number explicitly cited in the answer text."""
    mentioned: set[int] = set()
    # Matches "PDF Page 5", "PDF Pages 5, 12", "Page 5", "Pages 5 and 6", "p. 29".
    for match in re.finditer(
        r"(?:PDF\s+)?Pages?\s+([0-9,\s]+(?:and\s+[0-9]+)?)",
        answer_text,
        re.IGNORECASE,
    ):
        for num in re.findall(r"\d+", match.group(1)):
            page_num = int(num)
            if page_num >= 1:
                mentioned.add(page_num)
    return sorted(mentioned)


def extract_cited_pages(answer_text: str, allowed_pages: set[int]) -> list[int]:
    """Extract ONLY valid cited PDF page numbers that exist in retrieved sources."""
    return sorted(page for page in extract_all_mentioned_pages(answer_text) if page in allowed_pages)


def extract_and_validate_citations(
    answer_text: str,
    retrieved_pages: list[int] | set[int],
) -> dict[str, Any]:
    """Extract citations independently of abstention and validate against retrieved pages."""
    allowed = set(retrieved_pages)
    mentioned = extract_all_mentioned_pages(answer_text)
    valid_pages = sorted(p for p in mentioned if p in allowed)
    invalid_pages = sorted(p for p in mentioned if p not in allowed)
    return {
        "cited_pages": valid_pages,
        "invalid_cited_pages": invalid_pages,
        "citation_missing": len(valid_pages) == 0,
        "citation_valid": len(valid_pages) > 0 and len(invalid_pages) == 0,
    }


def _strip_abstention_phrase(text: str) -> str:
    """Remove ABSTENTION_MESSAGE (case-insensitive) from text for inspection."""
    pattern = re.compile(re.escape(ABSTENTION_MESSAGE).replace(r"\ ", r"\s+"), re.IGNORECASE)
    return pattern.sub("", text)


def _has_substantive_text(text: str) -> bool:
    """Return True if text contains substantive content beyond citations/punctuation."""
    # Remove parenthetical or bare PDF page references like "(PDF Page 29)".
    without_cites = re.sub(
        r"\(\s*(?:PDF\s+)?Pages?\s+[0-9,\s]+(?:and\s+[0-9]+)?\s*\)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    without_cites = re.sub(
        r"(?:PDF\s+)?Pages?\s+[0-9,\s]+(?:and\s+[0-9]+)?",
        "",
        without_cites,
        flags=re.IGNORECASE,
    )
    # Count remaining alphanumeric words (ignore stray punctuation).
    words = re.findall(r"[A-Za-z0-9]+", without_cites)
    return len(words) >= 3


def classify_response_abstention(answer_text: str) -> dict[str, Any]:
    """Distinguish answered, pure abstention, and contradictory answer+abstention.

    A response that gives a substantive answer supported by retrieved passages is NOT
    classified as a pure abstention simply because the 3B model appended an abstention
    sentence at the end. Instead, it is flagged `needs_review=True` and safely
    normalized while preserving the original `raw_answer`.
    """
    normalized_answer = " ".join(answer_text.lower().split())
    normalized_abstention = " ".join(ABSTENTION_MESSAGE.lower().split())
    contains_phrase = normalized_abstention in normalized_answer

    if not contains_phrase:
        return {
            "status": "answered",
            "abstained": False,
            "contains_abstention_phrase": False,
            "needs_review": False,
            "cleaned_answer": answer_text.strip(),
            "reason": "",
        }

    remainder = _strip_abstention_phrase(answer_text).strip()
    # Tidy dangling blank lines/trailing whitespace left after removing the sentence.
    remainder_clean = re.sub(r"\n{3,}", "\n\n", remainder).strip()

    if not _has_substantive_text(remainder_clean):
        return {
            "status": "pure_abstention",
            "abstained": True,
            "contains_abstention_phrase": True,
            "needs_review": False,
            "cleaned_answer": ABSTENTION_MESSAGE,
            "reason": "Insufficient evidence in retrieved passages.",
        }

    # Substantive answer PLUS an appended/embedded abstention sentence -> contradictory.
    return {
        "status": "contradictory_answer_and_abstention",
        "abstained": False,
        "contains_abstention_phrase": True,
        "needs_review": True,
        "cleaned_answer": remainder_clean,
        "reason": (
            "Model produced a substantive answer AND appended the abstention sentence; "
            "abstention sentence stripped from normalized answer and flagged for review."
        ),
    }


def is_abstention(answer_text: str) -> bool:
    """Return True ONLY for a pure abstention response (not answer + trailing phrase)."""
    return classify_response_abstention(answer_text)["abstained"]


# ---------------------------------------------------------------------------
# End-to-End Pipeline
# ---------------------------------------------------------------------------
def answer_question(
    question: str,
    db_path: Path = DEFAULT_DB_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    temperature: float = DEFAULT_TEMPERATURE,
    document_id: int | None = None,
    chunk_tokens: int | None = None,
    verify_models: bool = True,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    rrf_k: int = DEFAULT_RRF_K,
) -> dict[str, Any]:
    """Execute the full local RAG pipeline and return answer, sources, and real timings.

    Args:
        retrieval_mode: One of "semantic" (baseline), "keyword" (SQLite FTS5/LIKE),
            or "hybrid" (semantic + keyword combined with Reciprocal Rank Fusion).
    """
    total_start = time.perf_counter()

    # 1. Validate question text and retrieval mode.
    cleaned_question = validate_question(question)
    mode = retrieval_mode.strip().lower()
    if mode not in VALID_RETRIEVAL_MODES:
        raise ValueError(
            f"Invalid retrieval_mode '{retrieval_mode}'. "
            f"Choose one of: {', '.join(VALID_RETRIEVAL_MODES)}."
        )

    uses_semantic = mode in ("semantic", "hybrid")
    uses_keyword = mode in ("keyword", "hybrid")
    candidate_k = top_k if mode != "hybrid" else max(top_k * DEFAULT_CANDIDATE_MULTIPLIER, 12)

    # 2. Verify local Ollama is running and required models are downloaded (1 HTTP call).
    if verify_models:
        required_models = [chat_model]
        if uses_semantic:
            required_models.append(embed_model)
        check_ollama_models(required_models, ollama_url=ollama_url)

    # 3. Load document metadata and stored chunks strictly read-only from SQLite.
    retrieval_load_start = time.perf_counter()
    document_meta, chunks = load_chunks_from_sqlite(
        db_path=db_path,
        embed_model=embed_model,
        document_id=document_id,
        chunk_tokens=chunk_tokens,
    )
    load_elapsed = time.perf_counter() - retrieval_load_start

    # 4. Question embedding (only needed for semantic and hybrid modes).
    embedding_time = 0.0
    query_embedding: list[float] | None = None
    if uses_semantic:
        embed_start = time.perf_counter()
        query_embedding = embed_question(
            question=cleaned_question,
            embed_model=embed_model,
            ollama_url=ollama_url,
        )
        embedding_time = time.perf_counter() - embed_start

    # 5. Run selected retriever(s).
    semantic_time = 0.0
    semantic_candidates: list[dict[str, Any]] = []
    if uses_semantic and query_embedding is not None:
        sem_start = time.perf_counter()
        semantic_candidates = retrieve_top_k_chunks(
            query_embedding=query_embedding,
            chunks=chunks,
            top_k=candidate_k,
        )
        semantic_time = time.perf_counter() - sem_start

    keyword_time = 0.0
    keyword_candidates: list[dict[str, Any]] = []
    keyword_meta: dict[str, Any] = {
        "keyword_backend": None,
        "keyword_terms": [],
        "keyword_phrases": [],
    }
    if uses_keyword:
        kw_start = time.perf_counter()
        keyword_candidates, keyword_meta = retrieve_keyword_chunks(
            question=cleaned_question,
            chunks=chunks,
            candidate_k=candidate_k,
        )
        keyword_time = time.perf_counter() - kw_start

    fusion_time = 0.0
    hybrid_results: list[dict[str, Any]] = []
    if mode == "semantic":
        sources = semantic_candidates[:top_k]
    elif mode == "keyword":
        sources = keyword_candidates[:top_k]
    else:
        fus_start = time.perf_counter()
        hybrid_results = reciprocal_rank_fusion(
            semantic_results=semantic_candidates,
            keyword_results=keyword_candidates,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        fusion_time = time.perf_counter() - fus_start
        sources = hybrid_results

    retrieval_time = load_elapsed + semantic_time + keyword_time + fusion_time
    retrieved_pages = sorted({src["page_number"] for src in sources})
    best_semantic_score = (
        semantic_candidates[0]["similarity_score"] if semantic_candidates else 0.0
    )

    # 6. Generate grounded answer (or abstain when no evidence meets gating criteria).
    should_abstain_early = False
    early_reason = ""
    if not sources:
        should_abstain_early = True
        early_reason = "No matching chunks were retrieved."
    elif mode == "semantic" and min_similarity > 0.0 and best_semantic_score < min_similarity:
        should_abstain_early = True
        early_reason = (
            f"Top similarity score ({best_semantic_score:.4f}) is below threshold ({min_similarity:.4f})."
        )
    elif (
        mode == "hybrid"
        and min_similarity > 0.0
        and best_semantic_score < min_similarity
        and not keyword_candidates
    ):
        should_abstain_early = True
        early_reason = (
            f"Top semantic similarity ({best_semantic_score:.4f}) is below threshold "
            f"({min_similarity:.4f}) and no keyword matches were found."
        )

    review_reasons: list[str] = []
    if should_abstain_early:
        raw_answer = ABSTENTION_MESSAGE
        answer_text = ABSTENTION_MESSAGE
        generation_time = 0.0
        abstained = True
        abstention_status = "early_retrieval_abstention"
        contains_abstention_phrase = True
        abstention_reason = early_reason
        citation_info = {
            "cited_pages": [],
            "invalid_cited_pages": [],
            "citation_missing": False,
            "citation_valid": True,  # No citation required for pre-LLM abstention.
        }
        needs_review = False
    else:
        gen_start = time.perf_counter()
        raw_answer = generate_answer(
            question=cleaned_question,
            sources=sources,
            chat_model=chat_model,
            ollama_url=ollama_url,
            temperature=temperature,
        )
        generation_time = time.perf_counter() - gen_start

        # Classify abstention WITHOUT discarding inline citations.
        abs_info = classify_response_abstention(raw_answer)
        abstained = abs_info["abstained"]
        abstention_status = abs_info["status"]
        contains_abstention_phrase = abs_info["contains_abstention_phrase"]
        abstention_reason = abs_info["reason"]
        answer_text = abs_info["cleaned_answer"]

        # Extract and validate citations independently against retrieved_pages.
        citation_info = extract_and_validate_citations(raw_answer, retrieved_pages)
        if abstained:
            # Pure abstention does not require citations; still flag fabricated page numbers.
            citation_info["citation_missing"] = False
            citation_info["citation_valid"] = len(citation_info["invalid_cited_pages"]) == 0

        needs_review = abs_info["needs_review"]
        if abs_info["needs_review"]:
            review_reasons.append(abs_info["reason"])
        if citation_info["invalid_cited_pages"]:
            needs_review = True
            review_reasons.append(
                f"Invalid citation page(s) not in retrieved sources: {citation_info['invalid_cited_pages']}"
            )
        if not abstained and citation_info["citation_missing"]:
            review_reasons.append("Answer lacks inline citation to a retrieved PDF page.")

    total_time = time.perf_counter() - total_start

    return {
        "question": cleaned_question,
        "retrieval_mode": mode,
        "answer": answer_text,
        "raw_answer": raw_answer,
        "abstained": abstained,
        "abstention_status": abstention_status,
        "contains_abstention_phrase": contains_abstention_phrase,
        "abstention_reason": abstention_reason,
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "document_meta": document_meta,
        "retrieved_pages": retrieved_pages,
        "cited_pages": citation_info["cited_pages"],
        "invalid_cited_pages": citation_info["invalid_cited_pages"],
        "citation_valid": citation_info["citation_valid"],
        "citation_missing": citation_info["citation_missing"],
        "sources": sources,
        "retrieval_diagnostics": {
            "retrieval_mode": mode,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k if mode == "hybrid" else None,
            "keyword_backend": keyword_meta["keyword_backend"],
            "keyword_terms": keyword_meta["keyword_terms"],
            "keyword_phrases": keyword_meta["keyword_phrases"],
            "semantic_results": semantic_candidates[:top_k] if uses_semantic else [],
            "keyword_results": keyword_candidates[:top_k] if uses_keyword else [],
            "hybrid_results": hybrid_results,
        },
        "models": {
            "embed_model": embed_model,
            "chat_model": chat_model,
        },
        "timings": {
            "embedding_time_seconds": embedding_time,
            "semantic_retrieval_time_seconds": semantic_time,
            "keyword_retrieval_time_seconds": keyword_time,
            "fusion_time_seconds": fusion_time,
            "retrieval_time_seconds": retrieval_time,
            "generation_time_seconds": generation_time,
            "total_time_seconds": total_time,
        },
    }


def format_rag_result(result: dict[str, Any], preview_chars: int = 350) -> str:
    """Format a RAG response dictionary into readable terminal output."""
    timings = result["timings"]
    lines = [
        "=" * 70,
        f"QUESTION: {result['question']}",
        "=" * 70,
        "ANSWER:",
        result["answer"],
        "",
        f"Abstained      : {result['abstained']} ({result.get('abstention_status', '')})",
        f"Retrieved pages: {result['retrieved_pages']}",
        f"Cited pages    : {result['cited_pages']} (invalid: {result.get('invalid_cited_pages', [])}, valid: {result.get('citation_valid', False)})",
        f"Needs review   : {result.get('needs_review', False)}",
        "",
        "SOURCE PASSAGES:",
    ]

    for src in result["sources"]:
        snippet = src["chunk_text"].replace("\n", " ")
        if preview_chars > 0 and len(snippet) > preview_chars:
            snippet = snippet[:preview_chars].rstrip() + "..."
        score_parts = []
        if src.get("similarity_score") is not None:
            score_parts.append(f"Similarity: {src['similarity_score']:.4f}")
        if src.get("keyword_score") is not None:
            score_parts.append(f"Keyword: {src['keyword_score']:.4f}")
        if src.get("rrf_score") is not None:
            score_parts.append(f"RRF: {src['rrf_score']:.6f}")
        lines.append(
            f"  [Source {src['rank']}] {src['document_name']} | "
            f"PDF Page {src['page_number']} | "
            + " | ".join(score_parts)
        )
        lines.append(f"    {snippet}")

    lines.extend(
        [
            "",
            "RESPONSE TIMINGS:",
            f"  Embedding generation : {timings['embedding_time_seconds']:.3f} s",
            f"  Retrieval (DB+cosine): {timings['retrieval_time_seconds']:.3f} s",
            f"  Answer generation    : {timings['generation_time_seconds']:.3f} s",
            f"  Total response time  : {timings['total_time_seconds']:.3f} s",
            "=" * 70,
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for quick local testing of the RAG pipeline."""
    parser = argparse.ArgumentParser(
        description="Ask a question against the local SQLite PDF index using Ollama."
    )
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        required=True,
        help="Question to ask about the ingested PDF.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=(
            f"Path to local SQLite database (default: {DEFAULT_DB_PATH}; "
            f"baseline: {BASELINE_DB_PATH})."
        ),
    )
    parser.add_argument(
        "--use-baseline",
        action="store_true",
        help=f"Shortcut to query the preserved baseline database ({BASELINE_DB_PATH}).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"Local Ollama embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--chat-model",
        type=str,
        default=DEFAULT_CHAT_MODEL,
        help=f"Local Ollama chat model (default: {DEFAULT_CHAT_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama server URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
        help=f"Minimum cosine similarity threshold (default: {DEFAULT_MIN_SIMILARITY})",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_RETRIEVAL_MODES,
        default=DEFAULT_RETRIEVAL_MODE,
        help=f"Retrieval mode (default: {DEFAULT_RETRIEVAL_MODE})",
    )
    parser.add_argument(
        "--chunk-tokens",
        type=int,
        default=None,
        help="Optional chunk size filter (e.g. 500 or 1000) when multiple configs exist.",
    )
    return parser.parse_args()


def main() -> int:
    """Run one RAG query from the command line."""
    args = parse_args()
    db_path = BASELINE_DB_PATH if args.use_baseline else args.db
    try:
        result = answer_question(
            question=args.question,
            db_path=db_path,
            embed_model=args.embed_model,
            chat_model=args.chat_model,
            ollama_url=args.ollama_url,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            chunk_tokens=args.chunk_tokens,
            retrieval_mode=args.mode,
        )
        print(format_rag_result(result))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
