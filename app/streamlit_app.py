"""Interactive Streamlit showcase UI for the Financial Filing Agentic RAG."""

import sys
from pathlib import Path

import streamlit as st

from finrag.ingestion.pdf_loader import load_pdf_as_report

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.agent.graph import run_agent
from finrag.config import load_settings
from finrag.retrieval.hybrid import HybridRetriever
from finrag.retrieval.vector_store import FilingVectorStore
from finrag.tools.fact_store import load_reports

st.set_page_config(
    page_title="FinRAG — Agentic Financial Filing Analyst",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    """Load settings, processed SEC filings, ChromaDB, and HybridRetriever once."""
    settings = load_settings()
    filings_path = settings.processed_dir / "sec_filings.json"
    if not filings_path.is_file():
        return settings, None, None, None
    reports = load_reports(filings_path)
    vs = FilingVectorStore(settings=settings)
    retriever = HybridRetriever(reports, vs)
    return settings, reports, vs, retriever


settings, reports, vs, retriever = load_pipeline()
summary = settings.safe_summary()

# --- Sidebar: System Status & Preset Showcase Queries ---
with st.sidebar:
    st.header("System Configuration")
    st.markdown(
        f"- **LLM:** `{summary['llm_provider']}` (`{summary['active_chat_model']}`)"
    )
    st.markdown(
        f"- **Embeddings:** `{summary['embedding_provider']}` (`{summary['active_embedding_model']}`)"
    )
    st.markdown(f"- **Max CRAG Retries:** `{summary['max_crag_retries']}`")

    if reports and vs:
        tickers = sorted({r.ticker for r in reports if r.ticker})
        years = sorted({r.year for r in reports})
        st.divider()
        st.header("Indexed Corpus")
        st.markdown(f"- **Issuers:** `{', '.join(tickers)}`")
        st.markdown(f"- **Fiscal Years:** `{min(years)}–{max(years)}`")
        st.markdown(f"- **ChromaDB Chunks:** `{vs.count()}`")

    st.divider()
    st.header("Upload Custom PDF (e.g. HKEX)")
    uploaded_pdf = st.file_uploader("Annual Report PDF", type=["pdf"])
    if uploaded_pdf is not None:
        pdf_ticker = st.text_input("Ticker / Short Code", value="HKEX")
        pdf_year = st.number_input(
            "Fiscal Year", min_value=2000, max_value=2030, value=2025, step=1
        )
        max_pages = st.slider("Pages to parse (keeps laptop fast)", 5, 50, 15)

        if st.button("Ingest & Index PDF", use_container_width=True):
            with st.spinner(
                f"Converting {uploaded_pdf.name} to Markdown & indexing..."
            ):
                settings.raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
                saved_path = settings.raw_pdfs_dir / uploaded_pdf.name
                saved_path.write_bytes(uploaded_pdf.getvalue())

                pdf_report = load_pdf_as_report(
                    saved_path,
                    issuer=pdf_ticker.strip().upper(),
                    ticker=pdf_ticker.strip().upper(),
                    year=int(pdf_year),
                    page_numbers=list(range(int(max_pages))),
                )
                stats = vs.index_reports([pdf_report])
                uploaded_list = st.session_state.setdefault("uploaded_reports", [])
                # Replace if same report id already uploaded
                uploaded_list[:] = [r for r in uploaded_list if r.id != pdf_report.id]
                uploaded_list.append(pdf_report)
                st.success(
                    f"Indexed {len(pdf_report.passages)} chunks from {uploaded_pdf.name} "
                    f"(added={stats['added']}, skipped={stats['skipped']})"
                )

    st.divider()
    st.header("Try a Preset Query")
    presets = [
        "Compare HSBC and JPM ROE in 2025 and explain any context from HSBC's filing.",
        "What was JPM's revenue growth and net profit margin in 2025?",
        "Compare HSBC's pretax margin in 2024 vs 2025.",
        "What is HSBC's 2028 revenue guidance?",
    ]
    for idx, preset in enumerate(presets):
        if st.button(preset, key=f"preset_{idx}", use_container_width=True):
            st.session_state["question_input"] = preset

# --- Main Page ---
st.title("📊 Financial Filing Agentic RAG")
st.caption(
    "LangGraph Planner + Deterministic Decimal Calculator (IFRS & US-GAAP) "
    "+ Hybrid Retrieval (BM25 + ChromaDB RRF + FlashRank) + CRAG Self-Correction"
)

if reports is None or vs is None or vs.count() == 0:
    st.error(
        "No indexed filings found. Run `uv run finrag ingest` and `uv run finrag index` first."
    )
    st.stop()

question = st.text_input(
    "Ask a financial analyst question:",
    key="question_input",
    placeholder="e.g., Compare HSBC and JPM ROE in 2025...",
)

uploaded_reports = st.session_state.get("uploaded_reports", [])
active_reports = tuple(reports) + tuple(uploaded_reports)
active_retriever = (
    HybridRetriever(active_reports, vs) if uploaded_reports else retriever
)

if st.button("Run Agentic Analyst", type="primary") and question.strip():
    with st.spinner(
        "Running LangGraph Agent (Planning → Tools → CRAG Grading → Synthesis)..."
    ):
        state = run_agent(question.strip(), reports, retriever, settings=settings)

    resp = state["final_response"]
    metrics = state.get("metrics", [])
    passages = state.get("passages", [])
    trace = state.get("trace", [])

    # 1. Answer & Guardrail Badges
    st.subheader("Analyst Brief")
    col1, col2, col3 = st.columns(3)
    col1.metric("Status", "Abstained" if resp.abstained else "Grounded")
    col2.metric("Confidence", resp.confidence.upper())
    col3.metric("CRAG Retries", state.get("retry_count", 0))

    if resp.abstained:
        st.warning(resp.answer)
    else:
        st.success(resp.answer)

    if resp.invalid_citations:
        st.error(f"Flagged invalid citations removed: {resp.invalid_citations}")

    # 2. Deterministic Calculations + IFRS/US-GAAP Warnings
    if metrics:
        st.subheader("Deterministic Calculations (Python Decimal)")
        all_warnings = [w for m in metrics for w in m.warnings]
        for w in dict.fromkeys(all_warnings):
            st.warning(w)

        cols = st.columns(min(len(metrics), 3))
        for idx, m in enumerate(metrics):
            ticker_label = m.inputs[0].citation.ticker if m.inputs else ""
            with cols[idx % len(cols)]:
                st.metric(
                    label=f"{ticker_label} {m.year} — {m.metric.replace('_', ' ').title()}",
                    value=f"{m.value}%",
                )
                st.caption(f"Formula: `{m.formula}`")
                for inp in m.inputs:
                    url = inp.citation.source_url
                    link = f" ([SEC Filing]({url}))" if url else ""
                    st.markdown(
                        f"- **{inp.label}:** `{inp.value} {inp.unit}` — *{inp.citation.locator}*{link}"
                    )

    # 3. Live LangGraph Reasoning Trace
    with st.expander(f"LangGraph Reasoning Trace ({len(trace)} steps)", expanded=True):
        for step_num, step in enumerate(trace, start=1):
            st.markdown(f"**{step_num}.** {step}")

    # 4. Cited & Retrieved Passages
    if passages:
        with st.expander(f"Retrieved Passages ({len(passages)})"):
            cited_set = set(resp.cited_passage_ids)
            for p in passages:
                badge = " ✅ Cited" if p.passage_id in cited_set else ""
                st.markdown(
                    f"**`{p.passage_id}`**{badge} — "
                    f"{p.citation.ticker or p.citation.issuer} {p.citation.year} | "
                    f"*{p.citation.locator}*, p.{p.citation.page} (score: `{p.score:.4f}`)"
                )
                st.write(p.text)
                st.divider()
