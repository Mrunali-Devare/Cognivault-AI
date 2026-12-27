# Tools, Time and Week-One Plan

## Tools and components
| Component | Purpose |
|---|---|
| Python | Application and evaluation logic |
| Streamlit | Local web interface |
| SQLite | Local persistence for document/chunk metadata and project data |
| Ollama | Local model runtime |
| nomic-embed-text | Local text embeddings |
| qwen2.5:3b-instruct | Local response generation |
| PDF extraction library used by the project | Extract curriculum text |
| pandas / openpyxl (if used in evaluation scripts) | Evaluation exports and analysis |

Confirm exact package versions from `requirements.txt` before final submission.

## Time estimate (planning estimate, not measured work log)
| Workstream | Estimated effort |
|---|---:|
| Environment setup and model preparation | 2–3 hours |
| PDF ingestion and chunking | 3–5 hours |
| Retrieval and answer generation | 4–6 hours |
| Streamlit interface and integration | 3–4 hours |
| Evaluation set and benchmark runs | 4–6 hours |
| Documentation, prospect research and packaging | 3–4 hours |
| **Total** | **19–28 hours** |

## Week-one plan
- **Day 1:** Confirm scope, inspect source PDF, create environment and verify local model runtime.
- **Day 2:** Implement PDF extraction, cleaning, chunking and SQLite persistence.
- **Day 3:** Implement embedding and semantic retrieval; inspect retrieved evidence for representative questions.
- **Day 4:** Integrate local generation, evidence display and abstention behaviour.
- **Day 5:** Build Streamlit interface and test end-to-end workflows.
- **Day 6:** Create the evaluation question set and run baseline/experimental benchmarks.
- **Day 7:** Analyse results, document limitations, prepare university prospect list and package the repository.

Replace estimates with actual logged hours if the assignment requires a factual time sheet.
