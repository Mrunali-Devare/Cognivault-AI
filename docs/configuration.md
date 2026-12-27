# Cognivault AI — Phase 4 Configuration Documentation

## 1. Local-Only Stack

| Component | Implementation | Notes |
| :--- | :--- | :--- |
| PDF Extraction | PyMuPDF (`import pymupdf`) | Preserves 1-indexed original PDF page numbers |
| Storage | Python built-in `sqlite3` | Local `.db` files; opened strictly read-only (`?mode=ro`) in `rag.py` |
| Embeddings | Ollama `nomic-embed-text` (`768` dim) | Local `http://127.0.0.1:11434/api/embed`; skipped in `keyword` mode |
| Vector Search | Pure Python cosine similarity | Zero ChromaDB, `sentence-transformers`, PyTorch, or gRPC |
| Keyword Search | In-memory SQLite FTS5 BM25 | Automatic SQL `LIKE` fallback if FTS5 is unavailable; Roman numerals (`i`–`x`) preserved |
| Hybrid Search | Reciprocal Rank Fusion (`RRF_K = 60`) | Merges top `max(top_k * 3, 12)` semantic + keyword candidates |
| LLM Generation | Ollama `qwen2.5:3b-instruct` | `temperature=0.0`, `stream=False`, strict context-only prompt |
| Metrics | `psutil` (`metrics.py`) + `time.perf_counter()` | Real runtime RSS memory & per-stage latency |

## 2. Database Separation

| Role | Path | Strategy | Chunks | Embeddings |
| :--- | :--- | :--- | :---: | :---: |
| **Baseline (protected)** | `data/cognivault.db` | Fixed ~500-token chunks, ~100-token overlap | `239` | `239` (`768`-dim) |
| **Experimental (default)** | `data/cognivault_experiment.db` | Section-aware semester table split (Pages 29 & 30) + ~500/100 elsewhere | `245` | `245` (`768`-dim) |

- Query experimental DB (default): `python rag.py --mode semantic --question "..."`
- Query baseline DB explicitly: `python rag.py --use-baseline --mode semantic --question "..."`
- Switch modes: `--mode semantic`, `--mode keyword`, or `--mode hybrid`
- Adjust Top-K: `--top-k 4` (default `4`)

## 3. Abstention & Citation Handling

`rag.py` separates abstention classification from citation extraction:

- `answered`: substantive answer, no abstention phrase.
- `pure_abstention`: only the abstention sentence (plus optional whitespace/punctuation/page tag) -> `abstained=True`.
- `early_retrieval_abstention`: zero chunks (or below threshold in semantic/hybrid rules) -> `abstained=True`, LLM skipped.
- `contradictory_answer_and_abstention`: substantive answer **plus** trailing abstention sentence -> `abstained=False`, `contains_abstention_phrase=True`, `needs_review=True`; `raw_answer` is preserved while `answer` removes the stray trailing sentence.

Every cited page number in an LLM response is validated strictly against `retrieved_pages`:
- `cited_pages`: valid pages that exist in retrieved sources.
- `invalid_cited_pages`: fabricated/unretrieved page numbers (automatically sets `needs_review=True`).
- `citation_missing`: `True` when a non-abstained answer omits any valid citation.

## 4. Exact PowerShell Commands

```powershell
Set-Location "D:\Cognivault AI"
.\venv\Scripts\Activate.ps1

# 1. Offline unit + database integrity tests
python tests/test_phase4.py

# 2. Live Semester I regression + unanswerable test
python tests/test_phase4.py --live

# 3. Run full 25-question evaluation (exports CSV, Excel & JSON to evaluation/results/)
python evaluate.py --mode semantic --db data/cognivault_experiment.db
python evaluate.py --mode hybrid --db data/cognivault_experiment.db
python evaluate.py --use-baseline --mode semantic   # baseline comparison
```

## 5. Known Limitations

- **3B CPU latency:** `qwen2.5:3b-instruct` generation on CPU takes ~20–55 s per query; retrieval itself takes `< 0.15 s`.
- **3B prompt compliance:** The model occasionally omits inline `(PDF Page X)` citations, omits footnotes (e.g., `^ = Audit Course`), or appends the abstention sentence after a valid answer. `rag.py` flags these via `needs_review` and `citation_missing` rather than hiding them.
- **Automated grading:** Keyword-overlap grading in `evaluate.py` marks partial or contradictory answers as `NEEDS_REVIEW_*` for human verification rather than assuming correctness.
- **Single-variable scope:** `cognivault_experiment.db` isolates semester-table splitting; full 25-question benchmarking across both DBs is needed before drawing document-wide conclusions.
