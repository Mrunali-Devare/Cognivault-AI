# Architecture and Methodology

## 1. System overview
Cognivault AI is a local Retrieval-Augmented Generation application. Rather than asking a language model to answer from its parametric memory alone, the system retrieves relevant passages from an ingested curriculum document and supplies those passages as context for answer generation.

## 2. Processing pipeline
1. **Document ingestion:** the source curriculum PDF is read page by page; empty or image-only pages may be skipped by the current extraction pipeline.
2. **Text preparation and chunking:** extracted text is segmented into retrieval units. The baseline and experimental databases represent the two chunking/database configurations evaluated in this project.
3. **Embedding:** chunks are encoded with the local `nomic-embed-text` model through Ollama.
4. **Storage:** document text and associated metadata/embedding information are stored in local SQLite-backed project databases.
5. **Query embedding:** the user's question is embedded with the same embedding model.
6. **Retrieval:** semantic similarity is used to select the Top-K relevant chunks (K=4 in the recorded experiment).
7. **Grounded generation:** retrieved passages are passed to `qwen2.5:3b-instruct` to formulate an answer.
8. **Evidence and abstention:** the application returns citations/evidence where available and should abstain when the retrieved context does not support an answer.
9. **User interface:** Streamlit provides the interaction layer.

## 3. Evaluation methodology
The evaluation set contains 25 questions: 10 easy, 10 hard and 5 deliberately unanswerable. Each response is classified as automatically correct, needing review, or incorrect, and is assessed for evidence retrieval, citation quality and abstention behaviour.

## 4. Recorded results
| Metric | Baseline | Experimental |
|---|---:|---:|
| Strict answer accuracy | 50.0% | 75.0% |
| Evidence hit rate | 70.0% | 95.0% |
| Citation accuracy | 45.0% | 65.0% |
| Abstention accuracy | 100% | 100% |
| Hallucination rate | 0% | 0% |
| Average response time | 15.75 s | 27.605 s |

The experimental database improves strict answer accuracy by 25 percentage points, evidence hit rate by 25 points and citation accuracy by 20 points on this benchmark. Its average response time is approximately 75.3% higher. The correct conclusion is an answer-quality versus latency trade-off.

## 5. Limitations
- Only one source PDF and 25 evaluation questions were used.
- OCR/image-only content may not be represented if the extraction process skips it.
- A zero hallucination count on this benchmark does not prove hallucinations are impossible.
- Response time is sensitive to model warm-up, local hardware and background load.
- Analyst evaluation labels and the benchmark's coverage constrain the conclusions.

## 6. Reproducibility
Record the database path, retrieval mode, Top-K, embedding model, chat model, question-set version, timestamp and output filenames for every run. Preserve baseline and experimental databases separately.
