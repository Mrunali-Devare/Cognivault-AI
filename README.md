# Cognivault AI – Local RAG Evaluation System

**An experimental Local Retrieval-Augmented Generation (RAG) system designed to improve question-answering accuracy, evidence retrieval, and citation reliability over academic curriculum documents.**

Cognivault AI is a Python-based RAG application that allows users to query academic documents using locally running language models. It combines document ingestion, semantic retrieval, answer generation, source-based citations, and an evaluation framework to measure retrieval and response quality.

The project also compares baseline and experimental configurations to understand how retrieval and document-processing improvements affect overall RAG performance.

---

## Key Features

- **Local AI Processing:** Uses Ollama to run language and embedding models locally.
- **Document Ingestion:** Extracts and processes content from PDF documents.
- **Semantic Search:** Retrieves relevant document chunks using vector embeddings.
- **Context-Aware Answers:** Generates responses using retrieved document evidence.
- **Source Citations:** Provides evidence references to support generated answers.
- **Abstention Handling:** Evaluates whether the system appropriately handles questions not answered by the source document.
- **Benchmark Evaluation:** Compares baseline and experimental configurations using a 25-question evaluation set.
- **Performance Analysis:** Measures answer accuracy, evidence retrieval, citation accuracy, latency, and memory usage.
- **Interactive Interface:** Provides a Streamlit-based application.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Language Model | Qwen 2.5 3B Instruct |
| Embedding Model | nomic-embed-text |
| Local Model Runtime | Ollama |
| Database | SQLite |
| Retrieval Method | Semantic Retrieval |
| Document Format | PDF |
| Testing | Pytest |

## System Architecture

The application follows a document-grounded RAG workflow:

1. **Document Ingestion:** Extract text from the source PDF.
2. **Text Processing:** Divide extracted content into manageable chunks.
3. **Embedding Generation:** Generate vector embeddings using the local embedding model.
4. **Storage:** Store document chunks and associated information in SQLite.
5. **Query Processing:** Accept a user's natural-language question.
6. **Semantic Retrieval:** Identify relevant document chunks.
7. **Answer Generation:** Pass retrieved context to the local language model.
8. **Evidence-Based Response:** Generate an answer supported by retrieved document content.

## Project Structure

```text
Cognivault-AI/
│
├── app.py
├── ingest.py
├── rag.py
├── evaluate.py
├── metrics.py
├── experiment_section_chunking.py
│
├── data/
│   └── Local source document and databases
│
├── docs/
│   ├── ARCHITECTURE_AND_METHODOLOGY.md
│   ├── BENCHMARK_COMPARISON.md
│   ├── DEMO_SCRIPT.md
│   ├── TOOLS_TIME_WEEK_ONE.md
│   └── configuration.md
│
├── evaluation/
│   ├── questions.json
│   └── results/
│
├── tests/
│   ├── test_phase4.py
│   └── test_rag.py
│
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or compatible version supported by the dependencies
- Ollama installed
- Git
- Sufficient local memory and storage for the selected models

### 1. Clone the Repository

```bash
git clone https://github.com/Mrunali-Devare/Cognivault-AI.git
cd Cognivault-AI
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Ollama Models

Make sure Ollama is installed and running.

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
```

## Source Document

The project uses the **AICTE Model Curriculum for Undergraduate Degree Courses in Computer Science and Engineering (Engineering & Technology), 2022** as its evaluation corpus.

The original PDF is not redistributed in this repository.

Official source:

[AICTE – Model Curriculum for UG CSE (2022)](https://www.aicte.gov.in/sites/default/files/Updated-AICTE%20-%20UG%20CSE.pdf)

For local execution, place your permitted copy of the source PDF at:

```text
data/source_document.pdf
```

## Running the Application

### 1. Ingest the Document

```bash
python ingest.py
```

This processes the source document and prepares the local database.

### 2. Launch the Streamlit Interface

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to interact with Cognivault AI.

## Evaluation Methodology

Cognivault AI includes a benchmark evaluation framework designed to assess RAG performance.

The evaluation uses 25 questions:

- 20 answerable questions
- 5 unanswerable questions

Both configurations were tested using:

| Parameter | Configuration |
|---|---|
| Retrieval Mode | Semantic |
| Top-K | 4 |
| Embedding Model | nomic-embed-text |
| Language Model | qwen2.5:3b-instruct |
| Evaluation Questions | 25 |

### Evaluation Metrics

The system measures:

- **Strict Answer Accuracy:** Percentage of answerable questions answered correctly.
- **Evidence Hit Rate:** Percentage of answerable questions for which relevant evidence was retrieved.
- **Citation Accuracy:** Correctness of the evidence references supporting answers.
- **Abstention Accuracy:** Ability to avoid answering questions unsupported by the source document.
- **Hallucination Count:** Number of responses identified as unsupported or hallucinated.
- **Average Response Time:** Average time required to generate responses.
- **Peak Memory Usage:** Peak total resident memory usage recorded during evaluation.

## Benchmark Results

The following results were obtained from the baseline and experimental configurations.

| Evaluation Metric | Baseline | Experimental |
|---|---:|---:|
| Strict Answer Accuracy | 50.0% | **75.0%** |
| Evidence Hit Rate | 70.0% | **95.0%** |
| Citation Accuracy | 45.0% | **65.0%** |
| Abstention Accuracy | 100.0% | 100.0% |
| Hallucination Count | 0 | 0 |
| Average Response Time | 15.75 s | 27.61 s |
| Peak Total RSS | 197.84 MB | 198.52 MB |

### Results Analysis

The experimental configuration demonstrated improvements over the baseline:

- Answer accuracy improved by **25 percentage points**.
- Evidence hit rate improved by **25 percentage points**.
- Citation accuracy improved by **20 percentage points**.
- Automatically correct answers increased from 10 to 15.
- Incorrect answers decreased from 7 to 4.
- Both configurations correctly handled all five unanswerable questions.

However, the experimental configuration introduced a latency trade-off:

- Baseline average response time: 15.75 seconds.
- Experimental average response time: 27.61 seconds.
- Approximate increase in average response time: 75%.

Peak memory usage remained almost unchanged.

**Conclusion:** The experimental configuration improved answer quality and evidence retrieval, but required additional response time. These results demonstrate a measurable accuracy-versus-latency trade-off in the evaluated setup.

*Note: These findings are based on a project-specific benchmark of 25 questions. They should not be interpreted as a guarantee of performance across other documents, models, hardware, or datasets.*

For detailed results, see:

[Benchmark Comparison](docs/BENCHMARK_COMPARISON.md)

## Running the Evaluation

To execute the evaluation pipeline:

```bash
python evaluate.py
```

Evaluation outputs are stored in:

```text
evaluation/results/
```

Refer to `docs/configuration.md` for configuration details before running additional experiments.

## Running Tests

Execute the project tests using:

```bash
pytest
```

## Documentation

Additional project documentation:

- [Architecture and Methodology](docs/ARCHITECTURE_AND_METHODOLOGY.md)
- [Benchmark Comparison](docs/BENCHMARK_COMPARISON.md)
- [Demo Script](docs/DEMO_SCRIPT.md)
- [Tools and Time Log](docs/TOOLS_TIME_WEEK_ONE.md)
- [Configuration Guide](docs/configuration.md)

## Limitations and Future Improvements

Potential areas for further development include:

- Improving citation precision and reliability.
- Reducing response latency.
- Evaluating additional embedding and language models.
- Expanding the evaluation dataset.
- Testing alternative chunking and retrieval strategies.
- Improving retrieval quality for complex multi-part questions.
- Evaluating performance across different academic documents.

## Important Notes

- Cognivault AI is an experimental academic project and is not an authoritative academic advising system.
- Generated answers should be verified against the original source document.
- The source PDF and local SQLite databases are intentionally excluded from the public repository.
- Do not commit confidential documents, credentials, or private datasets.

## License

No open-source licence is currently specified for this repository. Unless a licence is added, reuse, modification, and redistribution are not explicitly granted.

The original AICTE curriculum document remains subject to its own rights and terms.

---

**Developed as an exploration of local AI, Retrieval-Augmented Generation, semantic search, and systematic evaluation of question-answering systems.**
