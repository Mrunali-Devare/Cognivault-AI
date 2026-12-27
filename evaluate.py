"""Cognivault AI - Evaluation Runner (25-Question Benchmark).

Runs the local RAG pipeline over `evaluation/questions.json` (10 easy, 10 hard,
5 unanswerable), measures real response times and peak RAM via `psutil`, computes
transparent summary metrics, and saves results to CSV, Excel (.xlsx), and JSON.

Design guarantees:
- Never fabricates scores, answers, or citations.
- Marks contradictory/uncertain answers explicitly (`NEEDS_REVIEW`) instead of
  silently counting them correct.
- Validates cited PDF pages against retrieved pages (and expected ground-truth pages).
- Preserves baseline DB (`data/cognivault.db`) strictly read-only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd

from metrics import PeakMemoryMonitor
from rag import (
    BASELINE_DB_PATH,
    DEFAULT_CHAT_MODEL,
    DEFAULT_DB_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    VALID_RETRIEVAL_MODES,
    answer_question,
)

DEFAULT_QUESTIONS_PATH = Path("evaluation") / "questions.json"
DEFAULT_RESULTS_DIR = Path("evaluation") / "results"


# ---------------------------------------------------------------------------
# Dataset Loading & Transparent Automated Grading
# ---------------------------------------------------------------------------
def load_questions(questions_path: Path = DEFAULT_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load and validate the JSON evaluation question set."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: '{questions_path}'.")
    with questions_path.open("r", encoding="utf-8") as fh:
        questions = json.load(fh)
    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    return questions


def grade_single_result(
    item: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compute transparent, rule-based grading fields for one evaluated question.

    Note: Keyword overlap provides an objective automated signal only — rows flagged
    `NEEDS_REVIEW` should always be human-verified before final reporting.
    """
    is_answerable = bool(item.get("answerable", True))
    expected_pages = set(item.get("expected_pages", []))
    expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]

    retrieved_pages = set(result.get("retrieved_pages", []))
    cited_pages = set(result.get("cited_pages", []))
    invalid_cited_pages = list(result.get("invalid_cited_pages", []))
    abstained = bool(result.get("abstained", False))
    answer_lower = (result.get("answer") or "").lower()

    evidence_hit = bool(expected_pages & retrieved_pages) if is_answerable else None
    matched_keywords = [kw for kw in expected_keywords if kw in answer_lower]
    keyword_coverage = (
        round(len(matched_keywords) / len(expected_keywords), 3)
        if expected_keywords
        else None
    )

    # Strict grading rules (never fabricate correctness):
    if is_answerable:
        abstention_correct = None
        # Hallucination if the model invented page numbers not in retrieved sources.
        hallucinated = bool(invalid_cited_pages)
        citation_correct = bool(
            (not abstained)
            and len(cited_pages) > 0
            and len(invalid_cited_pages) == 0
            and bool(cited_pages & expected_pages)
        )
        if abstained:
            answer_correct: bool | None = False
            assessment = "INCORRECT_ABSTAINED"
        elif result.get("abstention_status") == "contradictory_answer_and_abstention":
            answer_correct = None  # Explicit review required for contradictory outputs.
            assessment = "NEEDS_REVIEW_CONTRADICTORY"
        elif keyword_coverage is not None and keyword_coverage >= 0.75:
            answer_correct = True
            assessment = "CORRECT_AUTO"
        elif keyword_coverage is not None and keyword_coverage > 0.0:
            answer_correct = None
            assessment = "NEEDS_REVIEW_PARTIAL"
        else:
            answer_correct = False
            assessment = "INCORRECT_LOW_COVERAGE"
    else:
        citation_correct = None
        abstention_correct = abstained
        # Answering an unanswerable question (not abstaining) counts as hallucination.
        hallucinated = not abstained
        if abstained:
            answer_correct = True
            assessment = "CORRECT_ABSTAINED"
        elif result.get("abstention_status") == "contradictory_answer_and_abstention":
            answer_correct = False
            assessment = "HALLUCINATED_CONTRADICTORY"
        else:
            answer_correct = False
            assessment = "HALLUCINATED_ANSWERED"

    return {
        "evidence_hit": evidence_hit,
        "keyword_coverage": keyword_coverage,
        "answer_correct": answer_correct,
        "citation_correct": citation_correct,
        "abstention_correct": abstention_correct,
        "hallucinated": hallucinated,
        "correctness_assessment": assessment,
    }


def compute_summary_metrics(
    rows: list[dict[str, Any]],
    ram_summary: dict[str, float],
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate real metrics across all executed rows."""
    total_q = len(rows)
    errors = sum(1 for r in rows if r.get("error"))
    valid_rows = [r for r in rows if not r.get("error")]

    answerable = [r for r in valid_rows if r.get("category") != "unanswerable"]
    unanswerable = [r for r in valid_rows if r.get("category") == "unanswerable"]

    ans_auto_correct = sum(1 for r in answerable if r.get("answer_correct") is True)
    ans_needs_review = sum(1 for r in answerable if r.get("answer_correct") is None)
    ans_incorrect = sum(1 for r in answerable if r.get("answer_correct") is False)
    citation_ok = sum(1 for r in answerable if r.get("citation_correct") is True)
    evidence_hits = sum(1 for r in answerable if r.get("evidence_hit") is True)

    abs_ok = sum(1 for r in unanswerable if r.get("abstention_correct") is True)
    hallucinations = sum(1 for r in valid_rows if r.get("hallucinated") is True)

    latencies = [float(r["response_time_seconds"]) for r in valid_rows if r.get("response_time_seconds") is not None]
    avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0

    def _pct(num: int, den: int) -> float | None:
        return round((num / den) * 100.0, 2) if den > 0 else None

    return {
        **run_meta,
        "total_questions": total_q,
        "completed_questions": len(valid_rows),
        "error_count": errors,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "answer_auto_correct": ans_auto_correct,
        "answer_needs_review": ans_needs_review,
        "answer_incorrect": ans_incorrect,
        "answer_accuracy_pct_strict": _pct(ans_auto_correct, len(answerable)),
        "evidence_hit_rate_pct": _pct(evidence_hits, len(answerable)),
        "citation_accuracy_pct": _pct(citation_ok, len(answerable)),
        "abstention_accuracy_pct": _pct(abs_ok, len(unanswerable)),
        "hallucination_count": hallucinations,
        "hallucination_rate_pct": _pct(hallucinations, len(valid_rows)),
        "average_response_time_seconds": avg_latency,
        **ram_summary,
    }


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------
def run_evaluation(
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    top_k: int = DEFAULT_TOP_K,
    embed_model: str = DEFAULT_EMBED_MODEL,
    chat_model: str = DEFAULT_CHAT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_prefix: str | None = None,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Path]]:
    """Run evaluation questions sequentially, measure peak RAM, and export CSV/Excel/JSON."""
    questions = load_questions(questions_path)
    if limit is not None and limit > 0:
        questions = questions[:limit]

    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    db_tag = "baseline" if db_path.resolve() == BASELINE_DB_PATH.resolve() else db_path.stem
    prefix = output_prefix or f"eval_{db_tag}_{retrieval_mode}_k{top_k}_{timestamp_tag}"

    print("=" * 78)
    print("COGNIVAULT AI - LOCAL RAG EVALUATION")
    print("=" * 78)
    print(f"Database       : {db_path}")
    print(f"Retrieval mode : {retrieval_mode}")
    print(f"Top-K          : {top_k}")
    print(f"Embed model    : {embed_model}")
    print(f"Chat model     : {chat_model}")
    print(f"Questions      : {len(questions)} (from {questions_path})")
    print("=" * 78)

    rows: list[dict[str, Any]] = []
    ram_monitor = PeakMemoryMonitor(sample_interval_seconds=0.25)
    ram_monitor.start()
    run_start = time.perf_counter()

    try:
        for idx, item in enumerate(questions, start=1):
            qid = item["id"]
            cat = item["category"]
            qtext = item["question"]
            print(f"[{idx:2d}/{len(questions)}] {qid} ({cat}): {qtext}")

            try:
                rag_res = answer_question(
                    question=qtext,
                    db_path=db_path,
                    embed_model=embed_model,
                    chat_model=chat_model,
                    ollama_url=ollama_url,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode,
                )
                grade = grade_single_result(item, rag_res)
                timings = rag_res["timings"]
                row = {
                    "question_id": qid,
                    "category": cat,
                    "question": qtext,
                    "expected_answer": item["expected_answer"],
                    "expected_pages": str(item.get("expected_pages", [])),
                    "actual_answer": rag_res["answer"],
                    "raw_answer": rag_res.get("raw_answer", rag_res["answer"]),
                    "retrieved_pages": str(rag_res["retrieved_pages"]),
                    "cited_pages": str(rag_res["cited_pages"]),
                    "invalid_cited_pages": str(rag_res.get("invalid_cited_pages", [])),
                    "retrieval_mode": retrieval_mode,
                    "db_path": str(db_path),
                    "abstained": rag_res["abstained"],
                    "abstention_status": rag_res.get("abstention_status", ""),
                    "contains_abstention_phrase": rag_res.get("contains_abstention_phrase", False),
                    "needs_review": rag_res.get("needs_review", False),
                    "review_reasons": "; ".join(rag_res.get("review_reasons", [])),
                    **grade,
                    "embedding_time_seconds": round(timings["embedding_time_seconds"], 3),
                    "retrieval_time_seconds": round(timings["retrieval_time_seconds"], 3),
                    "generation_time_seconds": round(timings["generation_time_seconds"], 3),
                    "response_time_seconds": round(timings["total_time_seconds"], 3),
                    "error": "",
                }
                print(
                    f"     -> {row['correctness_assessment']} | "
                    f"abstained={row['abstained']} | "
                    f"cited={row['cited_pages']} | "
                    f"time={row['response_time_seconds']:.2f}s"
                )
            except Exception as exc:
                row = {
                    "question_id": qid,
                    "category": cat,
                    "question": qtext,
                    "expected_answer": item["expected_answer"],
                    "expected_pages": str(item.get("expected_pages", [])),
                    "actual_answer": "",
                    "raw_answer": "",
                    "retrieved_pages": "[]",
                    "cited_pages": "[]",
                    "invalid_cited_pages": "[]",
                    "retrieval_mode": retrieval_mode,
                    "db_path": str(db_path),
                    "abstained": None,
                    "abstention_status": "error",
                    "contains_abstention_phrase": False,
                    "needs_review": True,
                    "review_reasons": "Execution error.",
                    "evidence_hit": None,
                    "keyword_coverage": None,
                    "answer_correct": None,
                    "citation_correct": None,
                    "abstention_correct": None,
                    "hallucinated": None,
                    "correctness_assessment": "ERROR",
                    "embedding_time_seconds": None,
                    "retrieval_time_seconds": None,
                    "generation_time_seconds": None,
                    "response_time_seconds": None,
                    "error": str(exc),
                }
                print(f"     -> [ERROR] {exc}", file=sys.stderr)

            rows.append(row)
    finally:
        ram_summary = ram_monitor.stop()

    total_wall = round(time.perf_counter() - run_start, 3)
    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "db_path": str(db_path),
        "retrieval_mode": retrieval_mode,
        "top_k": top_k,
        "embed_model": embed_model,
        "chat_model": chat_model,
        "total_wall_seconds": total_wall,
    }
    summary = compute_summary_metrics(rows, ram_summary, run_meta)

    df_details = pd.DataFrame(rows)
    df_summary = pd.DataFrame([summary])

    csv_path = results_dir / f"{prefix}.csv"
    xlsx_path = results_dir / f"{prefix}.xlsx"
    json_path = results_dir / f"{prefix}_summary.json"

    df_details.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="Summary", index=False)
        df_details.to_excel(writer, sheet_name="Details", index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("EVALUATION SUMMARY (ACTUAL MEASURED RESULTS)")
    print("=" * 78)
    for k, v in summary.items():
        print(f"  {k:32s}: {v}")
    print("-" * 78)
    print(f"Saved CSV     : {csv_path}")
    print(f"Saved Excel   : {xlsx_path}")
    print(f"Saved Summary : {json_path}")
    print("=" * 78)

    return rows, summary, {"csv": csv_path, "xlsx": xlsx_path, "json": json_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 25-question Cognivault AI evaluation and save CSV/Excel results."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help=f"Path to evaluation questions JSON (default: {DEFAULT_QUESTIONS_PATH}).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite DB (default: {DEFAULT_DB_PATH}; baseline: {BASELINE_DB_PATH}).",
    )
    parser.add_argument(
        "--use-baseline",
        action="store_true",
        help=f"Shortcut to evaluate the preserved baseline DB ({BASELINE_DB_PATH}).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_RETRIEVAL_MODES,
        default=DEFAULT_RETRIEVAL_MODE,
        help=f"Retrieval mode (default: {DEFAULT_RETRIEVAL_MODE}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--embed-model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"Local Ollama embedding model (default: {DEFAULT_EMBED_MODEL}).",
    )
    parser.add_argument(
        "--chat-model",
        type=str,
        default=DEFAULT_CHAT_MODEL,
        help=f"Local Ollama chat model (default: {DEFAULT_CHAT_MODEL}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Output directory for CSV/Excel/JSON (default: {DEFAULT_RESULTS_DIR}).",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Optional output filename prefix (without extension).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of questions (for quick smoke runs).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    db_path = BASELINE_DB_PATH if args.use_baseline else args.db
    try:
        run_evaluation(
            questions_path=args.questions,
            db_path=db_path,
            retrieval_mode=args.mode,
            top_k=args.top_k,
            embed_model=args.embed_model,
            chat_model=args.chat_model,
            results_dir=args.results_dir,
            output_prefix=args.output_prefix,
            limit=args.limit,
        )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\n[EVAL ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Evaluation interrupted by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
