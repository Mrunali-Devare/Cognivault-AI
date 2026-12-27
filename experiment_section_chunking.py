"""Cognivault AI - EXPERIMENTAL Section-Aware Chunking Pipeline.

EXPERIMENTAL ONLY — does NOT modify, overwrite, or delete the baseline database
(`data/cognivault.db`), `ingest.py`, `rag.py`, or any baseline parameters.

Objective:
    Test whether splitting semester-wise course tables into separate chunks
    (so Semester I, II, III, IV, V, VI, VII, VIII are NOT merged into the same
    chunk) improves semantic retrieval for semester-specific questions.

Everything else stays identical to the baseline:
    - PDF: data/source_document.pdf
    - Extraction: PyMuPDF via ingest.extract_pdf_pages()
    - Chunking for all non-table pages: 500 tokens, 100 overlap
    - Embedding model: nomic-embed-text (local Ollama)
    - LLM: qwen2.5:3b-instruct (local Ollama)
    - Retrieval: semantic cosine similarity, Top-K=4, unchanged prompt
    - Database: data/cognivault_experiment.db (completely separate file)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

from ingest import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_PDF_PATH,
    MIN_REQUIRED_PAGES,
    chunk_text_with_overlap,
    estimate_tokens,
    extract_pdf_pages,
    generate_embeddings,
    pack_embedding,
    verify_ollama_model,
)
from rag import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    answer_question,
    embed_question,
    load_chunks_from_sqlite,
    retrieve_top_k_chunks,
)

# ---------------------------------------------------------------------------
# Experimental Constants (strictly separate from baseline DB)
# ---------------------------------------------------------------------------
BASELINE_DB_PATH = Path("data") / "cognivault.db"
EXPERIMENT_DB_PATH = Path("data") / "cognivault_experiment.db"
CHUNKING_STRATEGY = "section_aware_semester_split"

VALIDATION_QUESTION = "Which subjects are included in Semester I of the CSE curriculum?"

SEMESTER_HEADING_RE = re.compile(
    r"^\s*Semester\s*[-–—]?\s*(VIII|VII|VI|IV|V|III|II|I)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Section-Aware Semester Table Splitting
# ---------------------------------------------------------------------------
def _canonical_semester_label(heading_line: str) -> str:
    """Normalize heading like 'SEMESTER – I' -> 'Semester I' for metadata only."""
    match = SEMESTER_HEADING_RE.match(heading_line.strip())
    if not match:
        return heading_line.strip()
    return f"Semester {match.group(1).upper()}"


def is_semester_table_page(page_text: str) -> bool:
    """Return True if a page contains 2+ standalone semester course-table sections.

    Excludes Table of Contents pages so the TOC stays intact as one chunk.
    """
    lines = page_text.split("\n")
    headings = [line for line in lines if SEMESTER_HEADING_RE.match(line)]
    if len(headings) < 2:
        return False

    lower_text = page_text.lower()
    if "table of contents" in lower_text:
        return False

    table_indicators = ("course code", "course title", "credits")
    return sum(1 for marker in table_indicators if marker in lower_text) >= 2


def split_semester_table_sections(page_text: str) -> list[dict[str, str]]:
    """Split a semester-wise table page into verbatim per-semester sections.

    Preserves 100% of original text without summarizing or rewriting.
    If the preamble before the first semester heading is just a short running
    page header (<= 25 words), it stays attached to the first section so no
    tiny orphan header chunk is created.
    """
    lines = page_text.split("\n")
    heading_positions = [
        (idx, line.strip())
        for idx, line in enumerate(lines)
        if SEMESTER_HEADING_RE.match(line)
    ]

    if not heading_positions:
        return [{"semester_label": "", "text": page_text}]

    preamble_text = "\n".join(lines[: heading_positions[0][0]]).strip()
    preamble_words = len(preamble_text.split())
    sections: list[dict[str, str]] = []

    if preamble_text and preamble_words > 25:
        sections.append({"semester_label": "", "text": preamble_text})
        attach_preamble = False
    else:
        attach_preamble = bool(preamble_text)

    for i, (start_idx, heading_line) in enumerate(heading_positions):
        end_idx = (
            heading_positions[i + 1][0]
            if i + 1 < len(heading_positions)
            else len(lines)
        )
        section_text = "\n".join(lines[start_idx:end_idx]).strip()
        if i == 0 and attach_preamble:
            section_text = f"{preamble_text}\n{section_text}".strip()

        sections.append(
            {
                "semester_label": _canonical_semester_label(heading_line),
                "text": section_text,
            }
        )

    return sections


def detect_single_semester_label(page_text: str) -> str:
    """Detect a single semester label metadata tag for syllabus/divider pages."""
    if "table of contents" in page_text.lower():
        return ""
    matches = [
        _canonical_semester_label(line)
        for line in page_text.split("\n")
        if SEMESTER_HEADING_RE.match(line)
    ]
    unique = list(dict.fromkeys(matches))
    return unique[0] if len(unique) == 1 else ""


def build_experimental_chunks(
    pages: list[dict[str, Any]],
    document_name: str,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build chunks using semester-boundary splitting for table pages only.

    All other pages use the exact baseline `chunk_text_with_overlap()` settings
    (500 tokens, 100 overlap).
    """
    chunks: list[dict[str, Any]] = []
    split_log: list[dict[str, Any]] = []
    global_chunk_index = 0

    for page in pages:
        page_number = page["page_number"]
        page_text = page["text"]

        if is_semester_table_page(page_text):
            sections = split_semester_table_sections(page_text)
            split_log.append(
                {
                    "page_number": page_number,
                    "sections_created": len(sections),
                    "semester_labels": [s["semester_label"] for s in sections if s["semester_label"]],
                }
            )
            for section in sections:
                # If any individual semester section exceeds chunk_tokens, apply baseline chunker.
                if estimate_tokens(section["text"]) > chunk_tokens:
                    sub_chunks = chunk_text_with_overlap(
                        section["text"],
                        chunk_tokens=chunk_tokens,
                        overlap_tokens=overlap_tokens,
                    )
                else:
                    sub_chunks = [section["text"]]

                for text_chunk in sub_chunks:
                    chunks.append(
                        {
                            "document_name": document_name,
                            "page_number": page_number,
                            "chunk_index": global_chunk_index,
                            "chunk_text": text_chunk,
                            "approx_token_count": estimate_tokens(text_chunk),
                            "semester_label": section["semester_label"] or None,
                            "section_type": "semester_table" if section["semester_label"] else "preamble",
                        }
                    )
                    global_chunk_index += 1
        else:
            single_label = detect_single_semester_label(page_text)
            page_chunks = chunk_text_with_overlap(
                text=page_text,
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
                        "semester_label": single_label or None,
                        "section_type": "standard",
                    }
                )
                global_chunk_index += 1

    return chunks, split_log


# ---------------------------------------------------------------------------
# Experimental SQLite Storage (strictly isolated from baseline DB)
# ---------------------------------------------------------------------------
def _guard_not_baseline_db(db_path: Path) -> None:
    """Hard safety guard: refuse to write to the protected baseline database."""
    if db_path.resolve() == BASELINE_DB_PATH.resolve():
        raise ValueError(
            f"Safety guard blocked write to baseline database '{BASELINE_DB_PATH}'. "
            f"Use '{EXPERIMENT_DB_PATH}' instead."
        )


def init_experimental_database(conn: sqlite3.Connection) -> None:
    """Create schema compatible with rag.py plus experimental metadata columns."""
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
            chunking_strategy TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(document_name, chunk_tokens, overlap_tokens, embed_model, chunking_strategy)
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
            semester_label TEXT,
            section_type TEXT,
            FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_page_number ON chunks(page_number);
        CREATE INDEX IF NOT EXISTS idx_chunks_semester_label ON chunks(semester_label);
        """
    )


def store_experimental_sqlite(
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
    """Store experimental chunks and embeddings in data/cognivault_experiment.db."""
    _guard_not_baseline_db(db_path)
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk/embedding mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()

    conn = sqlite3.connect(str(db_path))
    try:
        init_experimental_database(conn)
        with conn:
            conn.execute(
                """
                DELETE FROM documents
                WHERE document_name = ?
                  AND chunk_tokens = ?
                  AND overlap_tokens = ?
                  AND embed_model = ?
                  AND chunking_strategy = ?
                """,
                (document_name, chunk_tokens, overlap_tokens, embed_model, CHUNKING_STRATEGY),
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
                    chunking_strategy,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_name,
                    str(source_path),
                    total_pages,
                    extracted_pages,
                    chunk_tokens,
                    overlap_tokens,
                    embed_model,
                    CHUNKING_STRATEGY,
                    created_at,
                ),
            )
            document_id = cursor.lastrowid

            rows = [
                (
                    document_id,
                    c["document_name"],
                    c["page_number"],
                    c["chunk_index"],
                    c["chunk_text"],
                    c["approx_token_count"],
                    len(vec),
                    pack_embedding(vec),
                    c.get("semester_label"),
                    c.get("section_type"),
                )
                for c, vec in zip(chunks, embeddings)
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
                    embedding,
                    semester_label,
                    section_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Experimental Ingestion & Validation
# ---------------------------------------------------------------------------
def run_experimental_ingestion(
    pdf_path: Path = DEFAULT_PDF_PATH,
    db_path: Path = EXPERIMENT_DB_PATH,
    embed_model: str = DEFAULT_EMBED_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ingest source_document.pdf with section-aware semester table splitting."""
    _guard_not_baseline_db(db_path)
    start_time = time.perf_counter()

    print("=" * 78)
    print("EXPERIMENTAL INGESTION: SECTION-AWARE SEMESTER TABLE CHUNKING")
    print("=" * 78)
    print(f"Baseline DB (protected) : {BASELINE_DB_PATH}")
    print(f"Experimental DB         : {db_path}")
    print(f"Strategy                : {CHUNKING_STRATEGY}")
    print(f"Non-table chunk config  : ~{chunk_tokens} tokens / ~{overlap_tokens} overlap")
    print(f"Embedding model         : {embed_model}\n")

    pages, page_stats = extract_pdf_pages(pdf_path=pdf_path, min_pages=MIN_REQUIRED_PAGES)
    chunks, split_log = build_experimental_chunks(
        pages=pages,
        document_name=pdf_path.name,
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
    )

    print("\n[EXPERIMENTAL SPLIT SUMMARY]")
    for entry in split_log:
        print(
            f"  PDF Page {entry['page_number']}: split into {entry['sections_created']} chunks -> "
            f"{entry['semester_labels']}"
        )

    sem1_table_chunks = [
        c for c in chunks
        if c.get("section_type") == "semester_table" and c.get("semester_label") == "Semester I"
    ]
    print(f"  Total experimental chunks : {len(chunks)}")
    print(f"  Isolated Semester I chunks: {len(sem1_table_chunks)}")
    for sc in sem1_table_chunks:
        has_other_sem = bool(
            re.search(r"\bSemester\s+(II|III|IV|V|VI|VII|VIII)\b", sc["chunk_text"], re.IGNORECASE)
        )
        print(
            f"    chunk_index={sc['chunk_index']} | PDF Page {sc['page_number']} | "
            f"approx_tokens={sc['approx_token_count']} | contains_other_semesters={has_other_sem}"
        )

    embeddings_stored = 0
    embedding_dim = 0
    if dry_run:
        print("\n[DRY RUN] Skipping Ollama embeddings and SQLite write.")
    else:
        verify_ollama_model(embed_model=embed_model, ollama_url=ollama_url)
        embeddings = generate_embeddings(
            texts=[c["chunk_text"] for c in chunks],
            embed_model=embed_model,
            ollama_url=ollama_url,
            batch_size=batch_size,
        )
        embedding_dim = len(embeddings[0]) if embeddings else 0
        embeddings_stored = store_experimental_sqlite(
            db_path=db_path,
            document_name=pdf_path.name,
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
        "db_path": str(db_path),
        "total_pages": page_stats["total_pages"],
        "extracted_pages": page_stats["extracted_pages"],
        "empty_pages": page_stats["empty_pages"],
        "error_pages": page_stats["error_pages"],
        "total_chunks": len(chunks),
        "total_embeddings_stored": embeddings_stored,
        "embedding_dim": embedding_dim,
        "split_log": split_log,
        "processing_time_seconds": elapsed,
        "dry_run": dry_run,
    }
    print("\n" + "=" * 78)
    print("EXPERIMENTAL INGESTION SUMMARY")
    print("=" * 78)
    print(f"Total PDF pages             : {summary['total_pages']}")
    print(f"Pages successfully extracted: {summary['extracted_pages']}")
    print(f"Empty pages skipped         : {summary['empty_pages']}")
    print(f"Extraction errors           : {summary['error_pages']}")
    print(f"Total chunks generated      : {summary['total_chunks']}")
    print(f"Total embeddings stored     : {summary['total_embeddings_stored']}")
    if embedding_dim:
        print(f"Embedding vector dimension  : {embedding_dim}")
    print(f"Processing time             : {elapsed:.2f} s")
    print("=" * 78)
    return summary


def run_experimental_validation(
    db_path: Path = EXPERIMENT_DB_PATH,
    question: str = VALIDATION_QUESTION,
    embed_model: str = DEFAULT_EMBED_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    top_k: int = DEFAULT_TOP_K,
) -> int:
    """Validate semantic retrieval against the experimental DB (unchanged rag.py)."""
    print("\n" + "=" * 78)
    print("EXPERIMENTAL VALIDATION: SEMANTIC RETRIEVAL (UNMODIFIED rag.py)")
    print("=" * 78)
    print(f"Experimental DB : {db_path}")
    print(f"Question        : {question}")
    print(f"Mode            : semantic | Top-K: {top_k} | Embed: {embed_model} | LLM: {chat_model}")

    # Load experimental labels strictly read-only for display.
    con = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    extra_meta = {
        row[0]: (row[1], row[2])
        for row in con.execute("SELECT id, semester_label, section_type FROM chunks").fetchall()
    }
    con.close()

    # 1. Full semantic ranking (all chunks) to get exact rank of Semester I table chunk.
    _, all_chunks = load_chunks_from_sqlite(db_path=db_path, embed_model=embed_model)
    q_emb = embed_question(question=question, embed_model=embed_model, ollama_url=ollama_url)
    full_ranked = retrieve_top_k_chunks(q_emb, all_chunks, top_k=len(all_chunks))

    sem1_ranks = [
        item for item in full_ranked
        if extra_meta.get(item["chunk_id"]) == ("Semester I", "semester_table")
    ]

    print(f"\n[EXPERIMENTAL] TOP 20 SEMANTIC RANKINGS (out of {len(full_ranked)} chunks):")
    for item in full_ranked[:20]:
        label, stype = extra_meta.get(item["chunk_id"], (None, None))
        tag = f" [{label} / {stype}]" if stype == "semester_table" else ""
        snip = " ".join(item["chunk_text"].split())[:90]
        print(
            f"  #{item['rank']:2d} | chunk_id={item['chunk_id']:3d} | "
            f"PDF Page {item['page_number']:3d} | sim={item['similarity_score']:.6f} | "
            f"{snip}{tag}"
        )

    print("\n[EXPERIMENTAL] SEMESTER I SUBJECT-TABLE CHUNK POSITION:")
    for item in sem1_ranks:
        print(
            f"  chunk_id={item['chunk_id']} | chunk_index={item['chunk_index']} | "
            f"PDF Page {item['page_number']} | "
            f"Rank: #{item['rank']} / {len(full_ranked)} | "
            f"Cosine Similarity: {item['similarity_score']:.6f}"
        )
        print("\nCOMPLETE TEXT OF SEMESTER I SUBJECT-TABLE CHUNK:")
        print("-" * 78)
        print(item["chunk_text"])
        print("-" * 78)

    # 2. Run unmodified rag.answer_question() end-to-end in semantic mode.
    result = answer_question(
        question=question,
        db_path=db_path,
        embed_model=embed_model,
        chat_model=chat_model,
        ollama_url=ollama_url,
        top_k=top_k,
        min_similarity=DEFAULT_MIN_SIMILARITY,
        temperature=DEFAULT_TEMPERATURE,
        retrieval_mode="semantic",
    )
    timings = result["timings"]

    print("\n[EXPERIMENTAL] END-TO-END RAG OUTPUT (SEMANTIC, TOP-K=4):")
    print("-" * 78)
    print("GENERATED ANSWER:")
    print(result["answer"])
    print("")
    print(f"Abstained       : {result['abstained']}")
    if result.get("abstention_reason"):
        print(f"Abstention note : {result['abstention_reason']}")
    print(f"Retrieved pages : {result['retrieved_pages']}")
    print(f"Cited pages     : {result['cited_pages']}")
    print("\nRESPONSE TIMINGS:")
    print(f"  Embedding time       : {timings['embedding_time_seconds']:.3f} s")
    print(f"  Retrieval time       : {timings['retrieval_time_seconds']:.3f} s")
    print(f"  Generation time      : {timings['generation_time_seconds']:.3f} s")
    print(f"  Total response time  : {timings['total_time_seconds']:.3f} s")
    print("=" * 78)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experimental section-aware semester-table chunking pipeline."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect semester splits and chunk counts without calling Ollama or writing SQLite.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip ingestion and run semantic validation on existing data/cognivault_experiment.db.",
    )
    parser.add_argument(
        "--ingest-only",
        action="store_true",
        help="Run experimental ingestion without running live semantic validation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if not args.validate_only:
            run_experimental_ingestion(dry_run=args.dry_run)
        if not args.dry_run and not args.ingest_only:
            return run_experimental_validation()
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
