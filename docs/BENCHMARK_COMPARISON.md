# Cognivault AI — Benchmark Comparison Report

## 1. Objective
This experiment compares the original baseline SQLite knowledge database with the section-aware experimental database. Both were evaluated using the same 25-question test set, semantic retrieval, Top-K = 4, `nomic-embed-text` embeddings, and `qwen2.5:3b-instruct` local generation.

The intended variable is the database/chunking configuration: baseline versus section-aware experimental ingestion. The results should be interpreted as a comparison of these two database configurations under the same evaluation settings.

## 2. Results

| Metric | Baseline | Experimental |
|---|---:|---:|
| Strict answer accuracy | 50.0% | **75.0%** |
| Evidence hit rate | 70.0% | **95.0%** |
| Citation accuracy | 45.0% | **65.0%** |
| Abstention accuracy | 100% | 100% |
| Hallucination rate | 0% | 0% |
| Average response time | **15.75 s** | 27.605 s |
| Peak total measured memory | 197.84 MB | 198.52 MB |
| Automatically correct | 10 | **15** |
| Needs review | 3 | **1** |
| Incorrect | 7 | **4** |

Both runs completed all 25 questions with zero evaluation errors. Each run contained 20 answerable questions and 5 unanswerable questions.

## 3. Interpretation
The experimental database improved strict answer accuracy by 25 percentage points, evidence hit rate by 25 percentage points, and citation accuracy by 20 percentage points. It produced five more automatically correct answers and three fewer incorrect answers. The number of answers requiring manual review decreased from three to one.

Both configurations achieved 100% abstention accuracy on the five unanswerable questions and recorded zero detected hallucinations under the evaluation framework. These are results on this particular test set, not a guarantee of zero hallucinations in general.

The main trade-off is speed. Experimental average response time was 27.605 seconds versus 15.75 seconds for baseline, approximately 75.3% higher. Peak total measured memory was nearly unchanged (198.52 MB versus 197.84 MB).

## 4. Conclusion
For this 25-question evaluation, the section-aware experimental database is the stronger choice when answer quality, evidence retrieval, and citation quality are prioritised. The baseline is faster. The project should present this as an accuracy–latency trade-off and avoid claiming that the experimental configuration is universally superior.

## 5. Reproducibility details
- Test set: `evaluation/questions.json` (25 questions: 10 easy, 10 hard, 5 unanswerable)
- Retrieval mode: semantic
- Top-K: 4
- Embedding model: `nomic-embed-text`
- Chat model: `qwen2.5:3b-instruct`
- Baseline database: `data/cognivault.db`
- Experimental database: `data/cognivault_experiment.db`

### Baseline run
- Timestamp UTC: 2026-12-27T13:21:45.960671+00:00
- Total wall time: 393.856 seconds
- Average response time: 15.75 seconds
- CSV: `evaluation/results/eval_baseline_semantic_k4_20261227_131512.csv`
- Excel: `evaluation/results/eval_baseline_semantic_k4_20261227_131512.xlsx`
- Summary: `evaluation/results/eval_baseline_semantic_k4_20261227_131512_summary.json`

### Experimental run
- Timestamp UTC: 2026-12-27T13:14:35.676440+00:00
- Total wall time: 690.28 seconds
- Average response time: 27.605 seconds
- CSV: `evaluation/results/eval_cognivault_experiment_semantic_k4_20261227_130305.csv`
- Excel: `evaluation/results/eval_cognivault_experiment_semantic_k4_20261227_130305.xlsx`
- Summary: `evaluation/results/eval_cognivault_experiment_semantic_k4_20261227_130305_summary.json`

## 6. Limitations
1. The benchmark contains only 25 questions from one curriculum PDF.
2. The reported zero hallucination rate is limited to the labels and checks in this evaluation; it does not prove hallucinations are impossible.
3. Response times can vary with local machine load, model warm-up, and runtime conditions.
4. The measured memory figures are process-monitor estimates and should be labelled as measured/observed memory, not total system RAM consumption.
5. The two runs were performed sequentially, not as a controlled repeated-trial latency study.

## 7. Recommended next work
- Inspect the four experimental incorrect cases and the one review case.
- Preserve the experimental database as the quality-focused default, while documenting the baseline's speed advantage.
- If time permits, run one additional repeated benchmark to assess timing variability. Do not delay the remaining required documentation solely for this.
