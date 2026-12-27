"""Interactive, diagnostic, and retrieval-comparison script for Cognivault AI.

Usage:
    python tests/test_rag.py                          # Interactive mode (semantic baseline by default)
    python tests/test_rag.py --mode hybrid            # Interactive mode using hybrid search
    python tests/test_rag.py --mode keyword           # Interactive mode using SQLite keyword search
    python tests/test_rag.py --compare                # Compare semantic vs hybrid on Semester I question
    python tests/test_rag.py --diagnose               # Run diagnostic questions A and B
    python tests/test_rag.py --test                   # Run preserved grounded smoke test
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

# Ensure project root is importable when running `python tests/test_rag.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag import DEFAULT_RETRIEVAL_MODE, VALID_RETRIEVAL_MODES, answer_question

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cognivault.db"

GROUNDED_TEST_QUESTION = (
    "What are the main subjects covered in the first year?"
)

SEMESTER_I_QUESTION = "Which subjects are included in Semester I of the CSE curriculum?"

# Expected subject identifiers verified directly in data/source_document.pdf (PDF Page 29).
SEMESTER_I_EXPECTED_MARKERS = [
    "BSC-101",
    "Physics-I",
    "BSC-102",
    "Mathematics-I",
    "ESC-101",
    "Basic Electrical Engineering",
    "ESC-102",
    "Engineering Graphics",
    "HSMC-102",
    "Design Thinking",
    "AU-101",
    "IDEA Lab Workshop",
]

DIAGNOSTIC_QUESTIONS: list[dict[str, Any]] = [
    {
        "label": "A",
        "question": SEMESTER_I_QUESTION,
        "expected_pages": [29],
        "note": "PDF Page 29 (chunk_index=31) contains the Semester I subject table.",
    },
    {
        "label": "B",
        "question": "What technical abilities are expected from CSE graduates according to the curriculum?",
        "expected_pages": [22, 23],
        "note": (
            "PDF Pages 22-23 (chunk_index=24, 25) contain 'Desired Graduate Attributes "
            "for the CSE program' (CS1-CS9)."
        ),
    },
]


def _format_score_summary(src: dict[str, Any]) -> str:
    """Format whichever score(s) apply to a retrieved chunk."""
    parts: list[str] = []
    if src.get("similarity_score") is not None:
        parts.append(f"Cosine Similarity: {src['similarity_score']:.6f}")
    if src.get("keyword_score") is not None:
        parts.append(f"Keyword Score: {src['keyword_score']:.6f}")
    if src.get("rrf_score") is not None:
        parts.append(f"RRF Score: {src['rrf_score']:.6f}")
    if src.get("semantic_rank") is not None:
        parts.append(f"Semantic Rank: #{src['semantic_rank']}")
    if src.get("keyword_rank") is not None:
        parts.append(f"Keyword Rank: #{src['keyword_rank']}")
    if src.get("matched_via"):
        parts.append(f"Via: {src['matched_via']}")
    return " | ".join(parts)


def format_ranking_diagnostics(diag: dict[str, Any]) -> list[str]:
    """Render semantic, keyword, and final hybrid ranking tables concisely."""
    lines: list[str] = []
    mode = diag.get("retrieval_mode", "semantic")

    if diag.get("keyword_backend"):
        lines.append(f"Keyword backend : {diag['keyword_backend']}")
        lines.append(f"Keyword terms   : {diag['keyword_terms']}")
        lines.append(f"Matched phrases : {diag['keyword_phrases']}")
    if diag.get("rrf_k") is not None:
        lines.append(f"RRF constant k  : {diag['rrf_k']}")

    if diag.get("semantic_results"):
        lines.append("\nSEMANTIC RANKINGS (top-K):")
        for item in diag["semantic_results"]:
            lines.append(
                f"  #{item['rank']} | chunk_id={item['chunk_id']:3d} | "
                f"PDF Page {item['page_number']:3d} | "
                f"Cosine Similarity: {item['similarity_score']:.6f}"
            )

    if diag.get("keyword_results"):
        lines.append("\nKEYWORD RANKINGS (top-K):")
        for item in diag["keyword_results"]:
            lines.append(
                f"  #{item['rank']} | chunk_id={item['chunk_id']:3d} | "
                f"PDF Page {item['page_number']:3d} | "
                f"Keyword Score: {item['keyword_score']:.6f} | "
                f"Via: {item.get('matched_via')}"
            )

    if mode == "hybrid" and diag.get("hybrid_results"):
        lines.append("\nFINAL HYBRID RANKINGS (Reciprocal Rank Fusion, top-K):")
        for item in diag["hybrid_results"]:
            sem_r = f"#{item['semantic_rank']}" if item.get("semantic_rank") else "-"
            kw_r = f"#{item['keyword_rank']}" if item.get("keyword_rank") else "-"
            sim_s = f"{item['similarity_score']:.4f}" if item.get("similarity_score") is not None else "n/a"
            kw_s = f"{item['keyword_score']:.4f}" if item.get("keyword_score") is not None else "n/a"
            lines.append(
                f"  #{item['rank']} | chunk_id={item['chunk_id']:3d} | "
                f"PDF Page {item['page_number']:3d} | "
                f"RRF: {item['rrf_score']:.6f} | "
                f"SemRank: {sem_r} ({sim_s}) | KwRank: {kw_r} ({kw_s})"
            )

    return lines


def format_diagnostic_result(result: dict[str, Any]) -> str:
    """Format full, untruncated RAG diagnostics for retrieval quality inspection."""
    timings = result["timings"]
    sources = result["sources"]
    meta = result.get("document_meta", {})
    mode = result.get("retrieval_mode", "semantic")
    diag = result.get("retrieval_diagnostics", {})

    lines = [
        "=" * 78,
        f"USER QUESTION  : {result['question']}",
        f"RETRIEVAL MODE : {mode}",
        "=" * 78,
        "BASELINE CONFIG (unchanged):",
        (
            f"  Document: {meta.get('document_name', 'unknown')} | "
            f"Chunk tokens: {meta.get('chunk_tokens', 'n/a')} | "
            f"Overlap: {meta.get('overlap_tokens', 'n/a')} | "
            f"Top-K: {diag.get('top_k', len(sources))} | "
            f"Embed model: {result['models']['embed_model']} | "
            f"LLM: {result['models']['chat_model']}"
        ),
        "",
        "GENERATED ANSWER:",
        result["answer"],
        "",
        f"Abstained       : {result['abstained']}",
    ]

    if result.get("abstention_reason"):
        lines.append(f"Abstention note : {result['abstention_reason']}")

    lines.extend(
        [
            f"Retrieved pages : {result['retrieved_pages']}",
            f"Cited pages     : {result['cited_pages']}",
        ]
    )

    if diag:
        lines.append("")
        lines.extend(format_ranking_diagnostics(diag))

    lines.extend(
        [
            "",
            f"RETRIEVED CHUNKS ({len(sources)} total - COMPLETE TEXT, NO TRUNCATION):",
            "-" * 78,
        ]
    )

    for src in sources:
        lines.extend(
            [
                (
                    f"[Chunk {src['rank']}] "
                    f"PDF Page: {src['page_number']} | "
                    f"chunk_id: {src['chunk_id']} | "
                    f"chunk_index: {src['chunk_index']} | "
                    f"{_format_score_summary(src)}"
                ),
                "FULL TEXT:",
                src["chunk_text"],
                "-" * 78,
            ]
        )

    lines.extend(
        [
            "RESPONSE TIMINGS:",
            f"  Embedding time       : {timings['embedding_time_seconds']:.3f} s",
            f"  Semantic retrieval   : {timings.get('semantic_retrieval_time_seconds', 0.0):.3f} s",
            f"  Keyword retrieval    : {timings.get('keyword_retrieval_time_seconds', 0.0):.3f} s",
            f"  RRF fusion time      : {timings.get('fusion_time_seconds', 0.0):.3f} s",
            f"  Total retrieval time : {timings['retrieval_time_seconds']:.3f} s",
            f"  Generation time      : {timings['generation_time_seconds']:.3f} s",
            f"  Total response time  : {timings['total_time_seconds']:.3f} s",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def check_semester_i_markers(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify objectively whether actual Semester I subject text was retrieved."""
    found: dict[str, list[int]] = {}
    for marker in SEMESTER_I_EXPECTED_MARKERS:
        marker_low = marker.lower()
        pages = sorted(
            {src["page_number"] for src in sources if marker_low in src["chunk_text"].lower()}
        )
        if pages:
            found[marker] = pages

    missing = [m for m in SEMESTER_I_EXPECTED_MARKERS if m not in found]
    return {
        "found_count": len(found),
        "total_markers": len(SEMESTER_I_EXPECTED_MARKERS),
        "found": found,
        "missing": missing,
        "contains_subject_list": len(found) == len(SEMESTER_I_EXPECTED_MARKERS),
    }


def run_comparison_test(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Compare semantic-only vs hybrid retrieval on the exact same Semester I question."""
    print("Cognivault AI - Semantic vs. Hybrid Retrieval Comparison")
    print(f"Question: {SEMESTER_I_QUESTION}\n")

    results: dict[str, dict[str, Any]] = {}
    for mode in ("semantic", "hybrid"):
        print(f"\n>>> RUNNING MODE: {mode.upper()}")
        try:
            result = answer_question(
                question=SEMESTER_I_QUESTION,
                db_path=db_path,
                retrieval_mode=mode,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[COMPARISON ERROR ({mode})] {exc}", file=sys.stderr)
            return 1

        results[mode] = result
        print(format_diagnostic_result(result))

    print("\n" + "=" * 78)
    print("OBJECTIVE SEMESTER I SUBJECT-LIST CHECK (FROM ACTUAL RETRIEVED TEXT)")
    print("=" * 78)
    for mode in ("semantic", "hybrid"):
        check = check_semester_i_markers(results[mode]["sources"])
        timings = results[mode]["timings"]
        status = "YES (ALL MARKERS FOUND)" if check["contains_subject_list"] else "NO"
        print(f"\nMode: {mode.upper()}")
        print(f"  Retrieved pages              : {results[mode]['retrieved_pages']}")
        print(f"  Abstained                    : {results[mode]['abstained']}")
        print(f"  Subject markers found        : {check['found_count']}/{check['total_markers']}")
        print(f"  Full Semester I list present?: {status}")
        if check["found"]:
            print(f"  Pages containing markers     : {check['found']}")
        if check["missing"]:
            print(f"  Missing markers              : {check['missing']}")
        print(f"  Total response time          : {timings['total_time_seconds']:.3f} s")
    print("=" * 78)
    return 0


def run_grounded_test(
    db_path: Path = DEFAULT_DB_PATH,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> int:
    """Run the preserved live grounded RAG test and print full diagnostics."""
    try:
        result = answer_question(
            question=GROUNDED_TEST_QUESTION,
            db_path=db_path,
            retrieval_mode=retrieval_mode,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[TEST ERROR] {exc}", file=sys.stderr)
        return 1

    print(format_diagnostic_result(result))

    # Basic sanity assertions on structure and real output.
    assert result["answer"], "Answer should not be empty."
    assert len(result["sources"]) == 4, f"Expected 4 retrieved chunks, got {len(result['sources'])}."
    assert all(src["page_number"] >= 1 for src in result["sources"]), "Page numbers must be 1-indexed."
    assert result["timings"]["total_time_seconds"] > 0, "Total latency must be positive."

    print("\n[PASS] RAG grounded test completed successfully.")
    return 0


def run_diagnostics(
    db_path: Path = DEFAULT_DB_PATH,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> int:
    """Run diagnostic questions A and B and report real page-hit observations."""
    print(f"Cognivault AI - Retrieval Quality Diagnostics (mode={retrieval_mode})\n")

    for item in DIAGNOSTIC_QUESTIONS:
        print(f"\n>>> DIAGNOSTIC QUESTION {item['label']}")
        try:
            result = answer_question(
                question=item["question"],
                db_path=db_path,
                retrieval_mode=retrieval_mode,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"[DIAGNOSTIC ERROR] {exc}", file=sys.stderr)
            return 1

        print(format_diagnostic_result(result))

        expected = set(item["expected_pages"])
        retrieved = set(result["retrieved_pages"])
        matched = sorted(expected & retrieved)
        missing = sorted(expected - retrieved)

        print(f"GROUND-TRUTH CHECK (Question {item['label']}):")
        print(f"  Verified PDF page(s) in DB : {item['expected_pages']} ({item['note']})")
        print(f"  Actually retrieved page(s) : {result['retrieved_pages']}")
        print(f"  Expected page(s) HIT       : {matched if matched else 'NONE'}")
        print(f"  Expected page(s) MISSED    : {missing if missing else 'NONE'}")

    return 0


def run_interactive_session(
    db_path: Path = DEFAULT_DB_PATH,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
) -> int:
    """Prompt for multiple questions in one run with full diagnostic output."""
    print("Cognivault AI - Ask your PDF")
    print(f"Retrieval mode: {retrieval_mode}")
    print("Type your question and press Enter (type 'exit' to quit).\n")

    while True:
        try:
            question = input("Ask a question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Cognivault AI.")
            return 0

        if question.lower() == "exit":
            print("Goodbye!")
            return 0

        if not question:
            print("Please enter a non-empty question (or type 'exit' to quit).\n")
            continue

        try:
            result = answer_question(
                question=question,
                db_path=db_path,
                retrieval_mode=retrieval_mode,
            )
            print("\n" + format_diagnostic_result(result) + "\n")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"\n[ERROR] {exc}\n", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI flags."""
    parser = argparse.ArgumentParser(
        description="Interactive CLI, diagnostics, and comparison tests for Cognivault AI rag.py."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_RETRIEVAL_MODES,
        default=DEFAULT_RETRIEVAL_MODE,
        help=f"Retrieval mode for interactive/test/diagnose (default: {DEFAULT_RETRIEVAL_MODE}).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--compare",
        action="store_true",
        help="Compare semantic-only vs hybrid retrieval on the Semester I question.",
    )
    group.add_argument(
        "--diagnose",
        action="store_true",
        help="Run diagnostic questions A and B with full chunk text and ground-truth page checks.",
    )
    group.add_argument(
        "--test",
        action="store_true",
        help="Run the preserved single grounded smoke test instead of interactive mode.",
    )
    return parser.parse_args()


def main() -> int:
    """Entrypoint: interactive by default, --compare, --diagnose, or --test."""
    args = parse_args()
    if args.compare:
        return run_comparison_test()
    if args.diagnose:
        return run_diagnostics(retrieval_mode=args.mode)
    if args.test:
        return run_grounded_test(retrieval_mode=args.mode)
    return run_interactive_session(retrieval_mode=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())