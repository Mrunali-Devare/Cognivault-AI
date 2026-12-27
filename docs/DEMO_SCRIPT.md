# Three-Minute Cognivault AI Demo Script

## 0:00–0:20 — Introduction
“Cognivault AI is a locally running Retrieval-Augmented Generation assistant for a Computer Science and Engineering curriculum. It retrieves relevant document evidence and uses a local language model to generate grounded answers.”

## 0:20–0:50 — Show the application
Open the Streamlit application. Point out the question input, answer area, evidence/citation display and the local-model workflow. Mention that the application uses Ollama with `nomic-embed-text` and `qwen2.5:3b-instruct`.

## 0:50–1:30 — Answerable question
Ask: “What is the total number of credits proposed for the four-year B.Tech/B.E. in Computer Science and Engineering program?”
Show the generated answer and its supporting retrieved passage/citation. Explain that retrieval provides the evidence supplied to the model.

## 1:30–2:00 — More complex question
Ask: “What are the five micro specializations listed in the CSE Model Curriculum report?”
Show the answer and evidence. Explain that multi-part questions require retrieving the relevant section rather than relying on a generic model response.

## 2:00–2:25 — Unanswerable question
Ask: “What is the annual tuition fee and hostel fee structure for B.Tech CSE students?”
Show that the system abstains because this information is not established by the supplied curriculum document. Emphasise that refusing unsupported answers is an intentional reliability feature.

## 2:25–2:50 — Evaluation result
Show the benchmark comparison: strict answer accuracy improved from 50% in the baseline to 75% in the experimental configuration; evidence hit rate improved from 70% to 95%; citation accuracy improved from 45% to 65%. Explain that average response time increased from 15.75 to 27.605 seconds.

## 2:50–3:00 — Close
“Cognivault AI demonstrates a privacy-conscious local RAG workflow, evidence-based responses and abstention for unsupported questions. The benchmark shows improved answer quality with a measurable latency trade-off.”
