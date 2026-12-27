from __future__ import annotations

from pathlib import Path
import streamlit as st

from rag import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_DB_PATH,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TOP_K,
    answer_question,
    check_ollama_models,
)
from metrics import measure_peak_ram


# ---------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Cognivault AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
EXPERIMENT_DB = ROOT / "data" / "cognivault_experiment.db"
BASELINE_DB = ROOT / "data" / "cognivault.db"
CHAT_MODEL = DEFAULT_CHAT_MODEL
EMBED_MODEL = DEFAULT_EMBED_MODEL
OLLAMA_URL = DEFAULT_OLLAMA_URL

st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }
      .stApp { background: #0b0d12; color: #eef1f7; }
      [data-testid="stSidebar"] { background: #11151d; border-right: 1px solid #252c39; }
      .hero {
        padding: 1.35rem 1.5rem; border: 1px solid #293345;
        border-radius: 18px; background: linear-gradient(130deg,#171f2d,#10141d 65%,#171629);
        margin-bottom: 1.2rem;
      }
      .brand { font-family: 'Segoe UI', Arial, sans-serif; font-size: 2rem; font-weight: 700; letter-spacing: -1px; }
      .muted { color: #9aa6b8; }
      .pill {
        display:inline-block; padding: .25rem .65rem; border-radius: 999px;
        background:#172d28; border:1px solid #285848; color:#8fe0b9; font-size:.78rem;
      }
      .answer {
        background:#121925; border:1px solid #293548; border-radius:14px;
        padding:1.1rem 1.25rem; line-height:1.7;
      }
      .metric-label { color:#9aa6b8; font-size:.82rem; }
      div[data-testid="stMetric"] {
        background:#121925; border:1px solid #293548; padding:.8rem;
        border-radius:12px;
      }
      .small-note { color:#8995a8; font-size:.78rem; }
      .stButton>button[kind="primary"] {
        background:#8b78ff; border:0; color:white; font-weight:700;
      }
      .stTextArea textarea { background:#111722; color:#eef1f7; border-color:#303b4e; }
      div[data-testid="stExpander"] { border:1px solid #293548; border-radius:12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=30, show_spinner=False)
def get_model_status() -> tuple[bool, str]:
    """Check that Ollama and both configured local models are available."""
    try:
        installed = check_ollama_models(
            [CHAT_MODEL, EMBED_MODEL],
            ollama_url=OLLAMA_URL,
        )
        return True, ", ".join(installed)
    except Exception as exc:
        return False, str(exc)


def show_status(label: str, ok: bool, detail: str = "") -> None:
    icon = "🟢" if ok else "🔴"
    st.markdown(f"{icon} **{label}**")
    if detail:
        st.caption(detail)


# ---------------------------------------------------------------------
# Sidebar controls and status
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 Cognivault AI")
    st.caption("Local Document Intelligence")
    st.markdown('<span class="pill">🔒 Runs locally on your device</span>', unsafe_allow_html=True)
    st.divider()

    st.markdown("### Configuration")
    database_choice = st.selectbox(
        "Knowledge database",
        ["Experimental (section-aware)", "Baseline"],
        index=0,
    )
    selected_db = EXPERIMENT_DB if database_choice.startswith("Experimental") else BASELINE_DB

    retrieval_mode = st.selectbox(
        "Retrieval mode",
        ["semantic", "keyword", "hybrid"],
        index=0,
        help="Semantic uses local embeddings; keyword uses SQLite FTS; hybrid combines both.",
    )
    top_k = st.slider("Evidence chunks (Top-K)", min_value=1, max_value=10, value=DEFAULT_TOP_K)

    st.divider()
    st.markdown("### System status")
    db_ok = selected_db.is_file()
    show_status("Selected database", db_ok, selected_db.name)

    if st.button("Refresh model status", use_container_width=True):
        get_model_status.clear()

    model_ok, model_detail = get_model_status()
    show_status("Ollama + local models", model_ok, model_detail if model_ok else model_detail)

    st.divider()
    st.markdown("### Local models")
    st.caption(f"Answer generation: `{CHAT_MODEL}`")
    st.caption(f"Embeddings: `{EMBED_MODEL}`")
    st.caption(f"Ollama endpoint: `{OLLAMA_URL}`")
    st.markdown(
        '<p class="small-note">Your question is processed using the local Ollama service '
        'and the selected read-only SQLite database. No paid API or cloud inference is configured.</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Main workspace
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="brand">Cognivault AI</div>
      <div style="font-size:1.05rem;color:#c3cddd;margin-top:.2rem;">
        Your knowledge. Your data. Your intelligence.
      </div>
      <p class="muted" style="margin:.8rem 0 0 0;">
        Ask questions about the ingested AICTE Model Curriculum for UG Degree Course in CSE.
        Answers are grounded in retrieved PDF passages and include page references.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([3, 1])
with left:
    st.markdown("### Ask your document")
    st.caption("Enter a question. Cognivault retrieves relevant passages and generates a locally grounded answer.")
with right:
    st.markdown(
        f'<div style="text-align:right;padding-top:1rem"><span class="pill">LOCAL RAG · {retrieval_mode.upper()}</span></div>',
        unsafe_allow_html=True,
    )

examples = [
    "Which subjects are included in Semester I of the CSE curriculum?",
    "What is the total number of credits in the curriculum?",
    "What are the objectives of the CSE programme?",
    "What is the hostel mess refund policy during summer vacation?",
]
selected_example = st.selectbox("Try an example question", ["Choose an example…"] + examples)

with st.form("question_form", clear_on_submit=False):
    question = st.text_area(
        "Your question",
        value="" if selected_example == "Choose an example…" else selected_example,
        height=105,
        placeholder="For example: Which subjects are included in Semester I?",
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Ask Cognivault  →", type="primary", use_container_width=True)

if submitted:
    cleaned_question = question.strip()
    if not cleaned_question:
        st.warning("Please enter a question before submitting.")
    elif not db_ok:
        st.error(f"The selected database could not be found: {selected_db}")
    elif not model_ok:
        st.error("Ollama or one of the required local models is unavailable. Check the sidebar status and start Ollama.")
    else:
        try:
            with st.spinner("Searching your knowledge base and generating an answer locally…"):
                with measure_peak_ram() as memory_monitor:
                    result = answer_question(
                        question=cleaned_question,
                        db_path=selected_db,
                        embed_model=EMBED_MODEL,
                        chat_model=CHAT_MODEL,
                        ollama_url=OLLAMA_URL,
                        top_k=top_k,
                        retrieval_mode=retrieval_mode,
                        verify_models=False,
                    )
                memory = memory_monitor.summary()
            st.session_state["last_result"] = result
            st.session_state["last_memory"] = memory
            st.session_state["last_question"] = cleaned_question
        except Exception as exc:
            st.error(f"Unable to answer this question: {exc}")
            st.exception(exc)


# ---------------------------------------------------------------------
# Display most recent result
# ---------------------------------------------------------------------
result = st.session_state.get("last_result")
if result:
    st.divider()
    st.markdown("### Answer")

    if result.get("abstained"):
        st.warning("The assistant abstained: the document did not provide sufficient evidence.")
    else:
        st.markdown('<div class="answer">', unsafe_allow_html=True)
        st.markdown(result.get("answer") or "No answer text was returned.")
        st.markdown("</div>", unsafe_allow_html=True)

    if result.get("needs_review"):
        reasons = result.get("review_reasons") or []
        st.warning("This response has been flagged for review. Check the evidence and citations.")
        for reason in reasons:
            st.caption(f"• {reason}")
    elif not result.get("abstained"):
        st.success("Response generated. Review the cited passages below to verify the answer.")

    status_col1, status_col2, status_col3 = st.columns(3)
    status_col1.metric("Retrieval mode", result.get("retrieval_mode", "—").title())
    status_col2.metric("Abstention", "Yes" if result.get("abstained") else "No")
    status_col3.metric("Citation status", "Valid" if result.get("citation_valid") else "Review")

    timings = result.get("timings") or {}
    st.markdown("#### Performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Embedding", f"{timings.get('embedding_time_seconds', 0):.2f} s")
    m2.metric("Retrieval", f"{timings.get('retrieval_time_seconds', 0):.2f} s")
    m3.metric("Generation", f"{timings.get('generation_time_seconds', 0):.2f} s")
    m4.metric("Total", f"{timings.get('total_time_seconds', 0):.2f} s")

    memory = st.session_state.get("last_memory") or {}
    with st.expander("Memory usage (measured during this request)"):
        mem1, mem2, mem3 = st.columns(3)
        mem1.metric("Peak Python RSS", f"{memory.get('peak_python_rss_mb', 0):.1f} MB")
        mem2.metric("Peak Ollama RSS", f"{memory.get('peak_ollama_rss_mb', 0):.1f} MB")
        mem3.metric("Peak combined RSS", f"{memory.get('peak_total_rss_mb', 0):.1f} MB")
        st.caption("Ollama RSS may undercount model memory if Windows runs inference in a separate runner process.")

    # Citation and evidence details
    st.markdown("#### Citations")
    cited_pages = result.get("cited_pages") or []
    retrieved_pages = result.get("retrieved_pages") or []
    invalid_pages = result.get("invalid_cited_pages") or []

    c1, c2, c3 = st.columns(3)
    c1.metric("Pages cited", ", ".join(map(str, cited_pages)) if cited_pages else "None")
    c2.metric("Pages retrieved", ", ".join(map(str, retrieved_pages)) if retrieved_pages else "None")
    c3.metric("Invalid citations", ", ".join(map(str, invalid_pages)) if invalid_pages else "None")

    if result.get("citation_missing") and not result.get("abstained"):
        st.warning("No valid inline PDF page citation was detected in this answer.")
    if invalid_pages:
        st.error("The answer mentions page numbers that were not among the retrieved evidence pages.")

    sources = result.get("sources") or []
    with st.expander(f"Sources and evidence ({len(sources)} retrieved passages)", expanded=True):
        if not sources:
            st.info("No source passages were retrieved.")
        for source in sources:
            page = source.get("page_number", "?")
            rank = source.get("rank", "?")
            doc = source.get("document_name", "Source document")
            st.markdown(f"**Source {rank} · PDF Page {page} · {doc}**")
            score_parts = []
            for key, label in [
                ("similarity_score", "Similarity"),
                ("keyword_score", "Keyword score"),
                ("rrf_score", "RRF score"),
            ]:
                value = source.get(key)
                if value is not None:
                    score_parts.append(f"{label}: {value}")
            if score_parts:
                st.caption(" | ".join(score_parts))
            st.markdown(source.get("chunk_text", "Passage text unavailable."))
            st.divider()

    with st.expander("Retrieval diagnostics"):
        diagnostics = result.get("retrieval_diagnostics") or {}
        st.json(diagnostics)

    with st.expander("Raw model response (debugging)"):
        st.text(result.get("raw_answer", ""))

else:
    st.info("Your answer will appear here after you submit a question.")

st.divider()
st.markdown(
    '<div class="small-note" style="text-align:center;">Cognivault AI · Local document intelligence · '
    'Current knowledge source: AICTE CSE Model Curriculum PDF</div>',
    unsafe_allow_html=True,
)
