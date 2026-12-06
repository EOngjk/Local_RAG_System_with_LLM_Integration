# Financial Filing Agentic RAG (`finrag`)

An auditable, **Agentic RAG** analyst for global annual reports (SEC EDGAR Form `20-F` / `10-K` and worldwide local PDF filings such as HKEX annual reports), built around two strict engineering principles:

1. **Deterministic Financial Math:** LLMs never perform financial arithmetic. Metrics (YoY growth, margins, ratios, peer comparisons) route to exact Python `Decimal` calculations over audited facts with explicit currency, accounting-standard (IFRS vs. US-GAAP), unit, and page citations.
2. **Evidence-Grounded Agentic Retrieval:** Qualitative and multi-hop questions use hybrid retrieval (BM25 + Dense RRF + metadata filtering + ONNX FlashRank reranking) inside a LangGraph workflow with Corrective RAG (CRAG) relevance grading, bounded query rewriting, and safe abstention.

> **Work in Progress:** Currently being built phase-by-phase on `feat/rag-v2-upgrade`.
> - [x] **Phase 0:** Unified `src/finrag/` architecture, sanitized repository, dual Gemini API / Ollama provider layer
> - [x] **Phase 1:** Dual ingestion (`HSBC` 20-F + `JPM` 10-K via SEC EDGAR + universal `PyMuPDF4LLM` PDF-to-Markdown loader) & expanded `Decimal` calculator
> - [ ] **Phase 2:** Production Hybrid Retrieval (ChromaDB + persisted BM25 + RRF + metadata pre-filtering + FlashRank) & retrieval benchmark
> - [ ] **Phase 3:** Grounded Gemini/Ollama generation with structured inline citations & abstention
> - [ ] **Phase 4:** LangGraph Agentic workflow (Planner + Tool Router + CRAG Grader/Rewriter + Citation Verifier)
> - [ ] **Phase 5:** End-to-end 30–40 case evaluation suite & Streamlit showcase dashboard

## Architecture

```mermaid
flowchart TD
    subgraph ING["1. Dual Ingestion Pipeline"]
        SEC["SEC EDGAR API (HSBC 20-F / JPM 10-K)"] --> XBRL["Audited XBRL Facts"]
        SEC --> HTML["Filing Narrative Sections"]
        PDF["Local Annual Report PDFs (e.g., HKEX)"] --> MD["PyMuPDF4LLM (PDF to Markdown)"]
        HTML --> CHK["Structure-Aware Chunker (issuer, year, section, page)"]
        MD --> CHK
        XBRL --> FS["Validated Fact Store (Decimal)"]
        CHK --> VDB["ChromaDB (Open-Source Vector DB)"]
        CHK --> BM["BM25 Index (rank-bm25)"]
    end

    subgraph AGT["2. Agentic RAG Workflow (LangGraph)"]
        Q["User Question"] --> PL["Planner Node (Gemini API / Ollama)"]
        PL -->|"Quantitative Sub-task"| CALC["Deterministic Decimal Calculator"]
        FS --> CALC
        PL -->|"Qualitative Sub-task"| RET["Hybrid Retriever (ChromaDB + BM25 RRF + Metadata Filter + FlashRank)"]
        VDB --> RET
        BM --> RET
        RET --> GR["CRAG Retrieval Grader"]
        GR -->|"Low Relevance (retry <= 2)"| RW["Query Rewriter"]
        RW --> RET
        GR -->|"Still Insufficient"| AB["Safe Abstention"]
        GR -->|"Relevant Evidence"| SYN["Grounded Synthesizer (Inline Citations)"]
        CALC --> SYN
        SYN --> VER["Citation & Number Verifier"]
        VER --> OUT["Cited Analyst Brief + Reasoning Trace"]
    end
```

### Module Layout

```text
src/finrag/
├── config.py          # Pydantic BaseSettings (.env driven: Gemini API primary + Ollama optional)
├── llm.py             # Cached LLM & Embedding factory (Gemini / Ollama / FastEmbed)
├── models.py          # Immutable domain contracts (AnnualReport, ReportFact, Citation, Answer)
├── router.py          # Fast deterministic offline baseline router
├── cli.py             # CLI entry point (ask, evaluate-search, sources, check-config)
├── ingestion/         # [Phase 1] SEC EDGAR (20-F/10-K) + PyMuPDF4LLM (PDF -> Markdown) + chunker
├── tools/             # Validated fact_store.py + deterministic Decimal calculator.py
├── retrieval/         # bm25.py (rank-bm25) + [Phase 2] ChromaDB hybrid RRF + FlashRank reranker
├── agent/             # [Phase 4] LangGraph Planner, Tool Executor, CRAG Grader & Verifier
└── eval/              # Retrieval metrics (Recall@k, MRR, NDCG@k) + [Phase 5] end-to-end RAG eval
```

## Quickstart

### 1. Configure environment

```powershell
Copy-Item .env.example .env
# Add your GEMINI_API_KEY (or set LLM_PROVIDER=ollama for local mode)
```

### 2. Install package (with `uv`)

```powershell
uv sync --python 3.11 --extra dev
```

### 3. Run offline synthetic demo & tests

The synthetic demo fixture (`data/demo/synthetic_annual_reports.json`) runs completely offline with no API keys required:

```powershell
uv run finrag ask "What was revenue growth in 2025?"
uv run finrag ask "Calculate net profit margin for 2025."
uv run finrag ask "What drove revenue growth and fee income in 2024?"
uv run finrag evaluate-search --top-k 3
uv run finrag check-config
uv run pytest -v
```

## Data Governance & Disclaimer

- **Public filings & redistribution:** Automated ingestion fetches public-domain SEC EDGAR filings (`20-F` / `10-K`, default peer set `HSBC` + `JPM`) locally at runtime; raw filings are excluded via `.gitignore`. For local PDFs downloaded from regional exchanges (e.g., [HKEXnews](https://www1.hkexnews.hk/search/titlesearch.xhtml?lang=en)), verify issuer and exchange reuse terms and never commit confidential or unlicensed documents.
- **Not investment advice:** This project is an analytical and citation-verification prototype. Always verify reported figures and citations against the original filing before relying on them.
