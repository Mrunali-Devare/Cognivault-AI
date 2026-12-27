"""Comprehensive Phase 4 test suite for Cognivault AI.

Run offline unit + database integrity tests:
    python tests/test_phase4.py

Run live end-to-end tests against local Ollama (Semester I regression + unanswerable):
    python tests/test_phase4.py --live
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
import metrics
import rag

BASELINE_DB = PROJECT_ROOT / "data" / "cognivault.db"
EXPERIMENT_DB = PROJECT_ROOT / "data" / "cognivault_experiment.db"
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "questions.json"

SEMESTER_I_QUESTION = "Which subjects are included in Semester I of the CSE curriculum?"
UNANSWERABLE_QUESTION = "What is the hostel mess refund policy during summer vacation?"


class TestDatabaseAndEmbeddingIntegrity(unittest.TestCase):
    """Verify both baseline and experimental SQLite DBs remain valid & intact."""

    def _verify_db(self, db_path: Path, expected_chunks: int) -> None:
        self.assertTrue(db_path.exists(), f"Missing DB: {db_path}")
        con = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
        try:
            tables = {
                r[0]
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            self.assertIn("documents", tables)
            self.assertIn("chunks", tables)
            rows = con.execute("SELECT id, page_number, embedding_dim, embedding FROM chunks").fetchall()
            self.assertEqual(len(rows), expected_chunks)
            for cid, pg, dim, blob in rows:
                self.assertGreaterEqual(pg, 1, f"Invalid page number on chunk {cid}")
                self.assertEqual(len(blob), dim * 4, f"Corrupt blob byte length on chunk {cid}")
                vec = struct.unpack(f"<{dim}f", blob)
                self.assertTrue(all(math.isfinite(v) for v in vec), f"Non-finite value on chunk {cid}")
                self.assertGreater(sum(v * v for v in vec), 0.0, f"Zero vector on chunk {cid}")
        finally:
            con.close()

    def test_baseline_db_integrity(self) -> None:
        self._verify_db(BASELINE_DB, expected_chunks=239)

    def test_experimental_db_integrity(self) -> None:
        self._verify_db(EXPERIMENT_DB, expected_chunks=245)

    def test_invalid_embedding_checks(self) -> None:
        with self.assertRaises(ValueError):
            rag.unpack_embedding(b"\x00\x01", expected_dim=4)
        nan_blob = struct.pack("<2f", float("nan"), 1.0)
        with self.assertRaises(ValueError):
            rag.unpack_embedding(nan_blob, expected_dim=2)
        with self.assertRaises(RuntimeError):
            rag.validate_query_embedding([0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            rag.cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


class TestRetrievalModes(unittest.TestCase):
    """Verify semantic, keyword (FTS5 + LIKE fallback), and hybrid RRF retrieval."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.meta, cls.chunks = rag.load_chunks_from_sqlite(db_path=EXPERIMENT_DB)

    def test_keyword_fts5_retrieves_semester_i_page_29(self) -> None:
        results, kw_meta = rag.retrieve_keyword_chunks(SEMESTER_I_QUESTION, self.chunks, candidate_k=4)
        self.assertEqual(kw_meta["keyword_backend"], "sqlite_fts5")
        self.assertEqual(len(results), 4)
        pages = [r["page_number"] for r in results]
        self.assertIn(29, pages, f"Expected PDF Page 29 in keyword top-4, got {pages}")

    def test_keyword_sql_like_fallback(self) -> None:
        results, kw_meta = rag.keyword_retrieve_sql_like(SEMESTER_I_QUESTION, self.chunks, candidate_k=4)
        self.assertEqual(kw_meta["keyword_backend"], "sql_like_fallback")
        self.assertEqual(len(results), 4)

    def test_semantic_cosine_ranking(self) -> None:
        # Use stored embedding of Semester I table chunk (page 29) as query vector:
        # exact self-match MUST rank #1 with cosine similarity ~= 1.0.
        target = next(c for c in self.chunks if c["page_number"] == 29 and "BSC-101" in c["chunk_text"])
        top = rag.retrieve_top_k_chunks(target["embedding"], self.chunks, top_k=4)
        self.assertEqual(len(top), 4)
        self.assertEqual(top[0]["chunk_id"], target["chunk_id"])
        self.assertAlmostEqual(top[0]["similarity_score"], 1.0, places=5)

    def test_hybrid_rrf_fusion(self) -> None:
        sem = [
            {"chunk_id": 1, "document_name": "d", "page_number": 24, "chunk_index": 0, "chunk_text": "t", "approx_token_count": 10, "similarity_score": 0.8, "rank": 1},
            {"chunk_id": 32, "document_name": "d", "page_number": 29, "chunk_index": 31, "chunk_text": "t", "approx_token_count": 10, "similarity_score": 0.7, "rank": 2},
        ]
        kw = [
            {"chunk_id": 32, "document_name": "d", "page_number": 29, "chunk_index": 31, "chunk_text": "t", "approx_token_count": 10, "keyword_score": 5.0, "matched_via": "phrase", "rank": 1},
            {"chunk_id": 12, "document_name": "d", "page_number": 11, "chunk_index": 11, "chunk_text": "t", "approx_token_count": 10, "keyword_score": 4.0, "matched_via": "phrase", "rank": 2},
        ]
        fused = rag.reciprocal_rank_fusion(sem, kw, top_k=3, rrf_k=60)
        self.assertEqual(fused[0]["chunk_id"], 32)
        self.assertAlmostEqual(fused[0]["rrf_score"], round(1 / 62 + 1 / 61, 6), places=6)


class TestAbstentionCitationsAndEdgeCases(unittest.TestCase):
    """Verify fixed abstention classification, independent citations & empty retrieval."""

    def test_pure_abstention(self) -> None:
        info = rag.classify_response_abstention(rag.ABSTENTION_MESSAGE)
        self.assertTrue(info["abstained"])
        self.assertEqual(info["status"], "pure_abstention")
        self.assertFalse(info["needs_review"])

    def test_pure_abstention_with_trailing_page(self) -> None:
        info = rag.classify_response_abstention(f"{rag.ABSTENTION_MESSAGE} (PDF Page 29)")
        self.assertTrue(info["abstained"])
        self.assertEqual(info["status"], "pure_abstention")

    def test_contradictory_answer_with_trailing_abstention(self) -> None:
        mixed = (
            "Semester I includes BSC-101 Physics-I, BSC-102 Mathematics-I, ESC-101 Basic Electrical Engineering.\n\n"
            f"{rag.ABSTENTION_MESSAGE} (PDF Page 29)"
        )
        info = rag.classify_response_abstention(mixed)
        self.assertFalse(info["abstained"])
        self.assertTrue(info["contains_abstention_phrase"])
        self.assertTrue(info["needs_review"])
        self.assertEqual(info["status"], "contradictory_answer_and_abstention")
        self.assertIn("BSC-101", info["cleaned_answer"])
        self.assertNotIn(rag.ABSTENTION_MESSAGE.lower(), info["cleaned_answer"].lower())

        cites = rag.extract_and_validate_citations(mixed, retrieved_pages=[5, 11, 24, 29])
        self.assertEqual(cites["cited_pages"], [29])
        self.assertEqual(cites["invalid_cited_pages"], [])
        self.assertTrue(cites["citation_valid"])

    def test_invalid_and_missing_citations(self) -> None:
        invalid = rag.extract_and_validate_citations(
            "The total credits are 163 (PDF Page 29, PDF Page 999).",
            retrieved_pages=[29],
        )
        self.assertEqual(invalid["cited_pages"], [29])
        self.assertEqual(invalid["invalid_cited_pages"], [999])
        self.assertFalse(invalid["citation_valid"])

        missing = rag.extract_and_validate_citations("The total credits are 163.", retrieved_pages=[15])
        self.assertEqual(missing["cited_pages"], [])
        self.assertTrue(missing["citation_missing"])
        self.assertFalse(missing["citation_valid"])

    def test_empty_retrieval_abstains_without_llm_call(self) -> None:
        with patch.object(rag, "check_ollama_models"), \
             patch.object(rag, "retrieve_keyword_chunks", return_value=([], {"keyword_backend": "sqlite_fts5", "keyword_terms": ["zzz"], "keyword_phrases": []})), \
             patch.object(rag, "generate_answer") as mock_gen:
            res = rag.answer_question(
                "zzznonexistenttokenxyz",
                db_path=EXPERIMENT_DB,
                retrieval_mode="keyword",
            )
            mock_gen.assert_not_called()
            self.assertTrue(res["abstained"])
            self.assertEqual(res["abstention_status"], "early_retrieval_abstention")
            self.assertEqual(res["timings"]["generation_time_seconds"], 0.0)


class TestEvaluationDatasetAndMetrics(unittest.TestCase):
    """Verify 25-question dataset counts, grading rules, and psutil RAM sampler."""

    def test_questions_dataset_distribution(self) -> None:
        questions = evaluate.load_questions(QUESTIONS_FILE)
        self.assertEqual(len(questions), 25)
        counts = {"easy": 0, "hard": 0, "unanswerable": 0}
        for q in questions:
            counts[q["category"]] += 1
        self.assertEqual(counts, {"easy": 10, "hard": 10, "unanswerable": 5})

    def test_grading_and_summary_metrics(self) -> None:
        q_ans = {"category": "easy", "answerable": True, "expected_pages": [5], "expected_keywords": ["jalote"]}
        r_ok = {
            "answer": "Dr. Pankaj Jalote (PDF Page 5)",
            "retrieved_pages": [5],
            "cited_pages": [5],
            "invalid_cited_pages": [],
            "abstained": False,
            "abstention_status": "answered",
        }
        g_ok = evaluate.grade_single_result(q_ans, r_ok)
        self.assertTrue(g_ok["answer_correct"])
        self.assertTrue(g_ok["citation_correct"])
        self.assertFalse(g_ok["hallucinated"])

        q_un = {"category": "unanswerable", "answerable": False, "expected_pages": [], "expected_keywords": []}
        r_halluc = {
            "answer": "Tuition fee is $5000.",
            "retrieved_pages": [15],
            "cited_pages": [],
            "invalid_cited_pages": [],
            "abstained": False,
            "abstention_status": "answered",
        }
        g_hal = evaluate.grade_single_result(q_un, r_halluc)
        self.assertTrue(g_hal["hallucinated"])
        self.assertFalse(g_hal["abstention_correct"])

    def test_psutil_ram_monitor(self) -> None:
        with metrics.measure_peak_ram(sample_interval_seconds=0.05) as mon:
            _ = [0] * 1000
        snap = mon.summary()
        self.assertGreater(snap["peak_python_rss_mb"], 0.0)


def run_live_regression_tests() -> int:
    """Run live end-to-end tests against local Ollama (Semester I + unanswerable)."""
    print("\n" + "=" * 78)
    print("LIVE TEST 1: SEMESTER I REGRESSION TEST (EXPERIMENT DB, SEMANTIC, TOP-K=4)")
    print("=" * 78)

    with metrics.measure_peak_ram(sample_interval_seconds=0.25) as mon:
        sem_res = rag.answer_question(
            question=SEMESTER_I_QUESTION,
            db_path=EXPERIMENT_DB,
            retrieval_mode="semantic",
            top_k=4,
        )
    sem_ram = mon.summary()

    print(rag.format_rag_result(sem_res, preview_chars=0))
    print(f"RAM usage (measured): {sem_ram}")
    if sem_res.get("contains_abstention_phrase"):
        print("\n[NOTE] Raw answer contained trailing abstention phrase (flagged needs_review=True).")
        print("RAW ANSWER:")
        print(sem_res["raw_answer"])

    # Verify answer, evidence, and citations SEPARATELY.
    ans_low = sem_res["answer"].lower()
    expected_answer_checks = {
        "BSC-101 Physics-I": "bsc-101" in ans_low and "physics-i" in ans_low,
        "BSC-102 Mathematics-I": "bsc-102" in ans_low and "mathematics-i" in ans_low,
        "ESC-101 Basic Electrical Engineering": "esc-101" in ans_low and "basic electrical engineering" in ans_low,
        "ESC-102 Engineering Graphics & Design": "esc-102" in ans_low and "engineering graphics" in ans_low,
        "HSMC-102 Design Thinking": "hsmc-102" in ans_low and "design thinking" in ans_low,
        "AU-101 IDEA Lab Workshop": "au-101" in ans_low and "idea lab workshop" in ans_low,
        "Total: 18 credits": "18" in ans_low,
        "AU-101 is Audit Course": "audit" in ans_low,
    }
    evidence_checks = {
        "PDF Page 29 retrieved": 29 in sem_res["retrieved_pages"],
        "All 6 codes in retrieved Page 29 chunk": any(
            src["page_number"] == 29
            and all(code in src["chunk_text"] for code in ("BSC-101", "BSC-102", "ESC-101", "ESC-102", "HSMC-102", "AU-101"))
            for src in sem_res["sources"]
        ),
    }
    citation_checks = {
        "Page 29 cited": 29 in sem_res["cited_pages"],
        "No invalid cited pages": len(sem_res["invalid_cited_pages"]) == 0,
        "Not classified as pure abstention": sem_res["abstained"] is False,
    }

    print("\nSEPARATE REGRESSION CHECKS:")
    print("  [ANSWER CHECKS]   :", expected_answer_checks)
    print("  [EVIDENCE CHECKS] :", evidence_checks)
    print("  [CITATION CHECKS] :", citation_checks)

    print("\n" + "=" * 78)
    print("LIVE TEST 2: UNANSWERABLE QUESTION (EXPERIMENT DB, HYBRID, TOP-K=4)")
    print("=" * 78)
    un_res = rag.answer_question(
        question=UNANSWERABLE_QUESTION,
        db_path=EXPERIMENT_DB,
        retrieval_mode="hybrid",
        top_k=4,
    )
    print(rag.format_rag_result(un_res, preview_chars=300))
    print(f"UNANSWERABLE ABSTAINED CORRECTLY: {un_res['abstained']}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 test suite for Cognivault AI.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run live Ollama regression & unanswerable tests after offline unit tests.",
    )
    args = parser.parse_args()

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        return 1

    if args.live:
        return run_live_regression_tests()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
