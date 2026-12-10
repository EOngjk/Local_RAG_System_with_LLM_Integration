# Financial Filing Agentic RAG (`finrag`)

An auditable, **Agentic RAG** financial analyst for global annual reports—supporting automated **SEC EDGAR** filings (**HSBC Form `20-F` / IFRS** & **JPMorgan Chase Form `10-K` / US-GAAP**) alongside universal **local PDF ingestion** (e.g., HKEX annual reports via `PyMuPDF4LLM`).

Built around two core production AI engineering principles:

1. **Deterministic Financial Math (Zero LLM Arithmetic):** Financial ratios (`revenue_growth`, `net_profit_margin`, `pretax_margin`, `roe`) and peer comparisons (`compare_peers`) route to exact Python `Decimal` calculations over audited XBRL facts—complete with formulas, unit/currency validation, clickable SEC filing citations, and automatic **IFRS vs. US-GAAP** cross-standard warnings.
2. **Controlled Agentic Retrieval (LangGraph + CRAG):** Complex and multi-part analyst questions flow through a 5-node **LangGraph** state machine (`plan → execute_tools → grade_retrieval → rewrite_query → synthesize`) backed by **Hybrid Retrieval** (`rank-bm25` + ChromaDB cosine search fused via Reciprocal Rank Fusion + ONNX `FlashRank` cross-encoder reranking), **Corrective RAG (CRAG)** relevance grading with bounded query rewriting, programmatic citation verification, and safe abstention.

### Project Milestones
- [x] **Phase 0:** Unified `src/finrag/` package, `pydantic-settings` dual Gemini API / Ollama config, `rank-bm25` baseline
- [x] **Phase 1:** Dual ingestion (`HSBC` 20-F + `JPM` 10-K via SEC EDGAR XBRL/HTML + `PyMuPDF4LLM` PDF-to-Markdown loader), structure-aware chunker, expanded `Decimal` calculator
- [x] **Phase 2:** Persistent ChromaDB vector store, Reciprocal Rank Fusion (RRF), metadata pre-filtering, and ONNX FlashRank cross-encoder reranking
- [x] **Phase 3:** Grounded LLM synthesis with Pydantic structured outputs (`GroundedResponse`), programmatic citation verification, and short-circuit abstention
- [x] **Phase 4:** 5-node LangGraph Agentic RAG workflow (Planner, Tool Executor, CRAG Grader, Query Rewriter loop, Synthesizer) + `finrag agent` CLI
- [x] **Phase 5:** Interactive Streamlit showcase UI (live trace, formula cards, custom PDF uploader) + 13-case 4-way retrieval benchmark

---

## Demo

### 1. Cross-Standard Peer Comparison & CRAG Guardrails (Indexed SEC EDGAR Corpus)
Comparing **HSBC (Form 20-F, IFRS)** vs. **JPMorgan Chase (Form 10-K, US-GAAP)** 2025 ROE—showing exact Python `Decimal` calculation cards (`11.67%` vs. `15.74%`), an automatic **IFRS vs. US-GAAP** cross-standard warning banner, and CRAG safely abstaining on missing narrative context after 2 bounded retries:

![Agentic RAG — Indexed SEC EDGAR Corpus Demo](demo/Agentic%20RAG%20-%20indexed%20Corpus.png)

### 2. Live Custom PDF Upload & Grounded Table Retrieval (`PyMuPDF4LLM`)
Uploading a custom financial PDF (`KO`) directly in Streamlit, converting 29 pages to structure-aware Markdown, indexing into ChromaDB, and retrieving an intact GAAP operating-segment revenue table with **HIGH** confidence and inline citation `[ko-2026-p23-c0]`:

![Agentic RAG — Live PDF Upload Demo](demo/Agentic%20RAG%20-%20pdf%20upload%20demo.png)

---

## Architecture

```mermaid
flowchart TD
    subgraph ING["1. Dual Ingestion & Indexing Pipeline"]
        SEC["SEC EDGAR API (HSBC 20-F IFRS / JPM 10-K US-GAAP)"] --> XBRL["Audited XBRL Facts (USD millions)"]
        SEC --> HTML["Filing Narrative HTML"]
        PDF["Local Annual Report PDFs (e.g., HKEX)"] --> MD["PyMuPDF4LLM (PDF to Markdown)"]
        HTML --> CHK["Structure-Aware Chunker (section headings + intact tables)"]
        MD --> CHK
        XBRL --> FS["Validated Fact Store (Decimal)"]
        CHK --> VDB["ChromaDB (Cosine Vector DB + Metadata Pre-Filter)"]
        CHK --> BM["BM25Plus Index (rank-bm25)"]
    end

    subgraph AGT["2. Controlled Agentic RAG Workflow (LangGraph)"]
        Q["User Question"] --> PL["1. plan (Gemini / Ollama)<br/>QueryPlan: metrics + search_query + filters"]
        PL --> TOOLS["2. execute_tools (Pure Python)<br/>calculator.py + compare_peers + HybridRetriever"]
        FS --> TOOLS
        VDB --> TOOLS
        BM --> TOOLS
        TOOLS --> GR["3. grade_retrieval (CRAG LLM)<br/>Rejects cover-page / boilerplate hits"]
        GR -->|"Irrelevant & retry < max_crag_retries"| RW["4. rewrite_query (LLM)<br/>Formal 10-K / 20-F terminology"]
        RW -->|"CRAG Loop"| TOOLS
        GR -->|"Relevant / Pure Math / Retries Exhausted"| SYN["5. synthesize (Phase 3 LLM)<br/>Pydantic GroundedResponse + Citation Verifier"]
        SYN --> OUT["Cited Analyst Brief + Formula Cards + Reasoning Trace"]
    end
```

---

## Repository Structure

```text
Local_RAG_System_with_LLM_Integration/
├── app/
│   └── streamlit_app.py             # Interactive showcase UI (presets, live trace, custom PDF upload)
├── data/
│   ├── demo/                        # Offline synthetic fixture for fast CI unit tests
│   └── eval/
│       └── retrieval_cases.json     # 13 labeled exact, paraphrased & multi-year benchmark cases
├── src/finrag/
│   ├── config.py                    # Pydantic BaseSettings (.env driven: Gemini primary + Ollama/FastEmbed)
│   ├── llm.py                       # @lru_cache LLM & Embedding factory (lazy SDK imports)
│   ├── models.py                    # Immutable (@dataclass(frozen=True)) domain contracts
│   ├── router.py                    # Fast deterministic offline baseline router
│   ├── cli.py                       # CLI: ingest, index, agent, benchmark, ask, evaluate-search, check-config, sources
│   ├── ingestion/
│   │   ├── chunker.py               # Structure-aware Markdown chunker (preserves headings & tables)
│   │   ├── pdf_loader.py            # Universal local PDF-to-Markdown loader (PyMuPDF4LLM)
│   │   └── sec_edgar.py             # SEC EDGAR fetcher for HSBC (20-F, IFRS) & JPM (10-K, US-GAAP)
│   ├── tools/
│   │   ├── fact_store.py            # Strict JSON loader (Decimal parsing, duplicate/schema validation)
│   │   └── calculator.py            # Deterministic Decimal math (revenue_growth, margins, roe, compare_peers)
│   ├── retrieval/
│   │   ├── bm25.py                  # rank-bm25 (BM25Plus) with year/issuer pre-filtering
│   │   ├── vector_store.py          # Persistent ChromaDB (cosine space + native `where` filtering)
│   │   ├── reranker.py              # Lightweight ONNX FlashRank cross-encoder (CPU, no PyTorch)
│   │   └── hybrid.py                # Reciprocal Rank Fusion (RRF) + optional FlashRank reranking
│   ├── generation/
│   │   └── synthesizer.py           # GroundedResponse structured output, citation verifier & abstention
│   ├── agent/
│   │   ├── state.py                 # LangGraph AgentState + Planner/Grader/Rewriter Pydantic schemas
│   │   ├── nodes.py                 # 5 agent nodes (plan, execute_tools, grade_retrieval, rewrite_query, synthesize)
│   │   └── graph.py                 # Compiled LangGraph StateGraph with bounded CRAG conditional edge
│   └── eval/
│       └── retrieval_eval.py        # Recall@k, MRR, Precision@k, NDCG@k + multi-retriever benchmark
├── tests/                           # 28 offline unit tests (test_core, test_phase1..test_phase4)
├── pyproject.toml                   # Modern packaging & exact laptop-friendly dependencies
└── .env.example                     # Configuration template (secrets excluded via .gitignore)
```

---

## Quickstart

### 1. Install dependencies (with `uv`)
```powershell
uv sync --python 3.11 --extra dev
```

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Set `GEMINI_API_KEY` (and `SEC_USER_AGENT="FinRAG-Portfolio/0.2 (your.email@example.com)"`) in `.env`.
- **Cloud API (default, laptop-friendly):** `LLM_PROVIDER=gemini`, `EMBEDDING_PROVIDER=gemini`
- **Local offline mode:** `LLM_PROVIDER=ollama`, `EMBEDDING_PROVIDER=ollama` (or `fastembed` for lightweight CPU ONNX embeddings without PyTorch)

Verify your active configuration (secrets are automatically redacted):
```powershell
uv run finrag check-config
```

### 3. Ingest Real Filings & Build the Vector Index
```powershell
# Download 3 years of HSBC (Form 20-F, IFRS) and JPM (Form 10-K, US-GAAP) from SEC EDGAR
uv run finrag ingest --tickers HSBC JPM --years 3

# Embed chunks in batches into persistent ChromaDB (data/index/chroma/)
uv run finrag index
```

### 4. Query the Agentic RAG (CLI or Streamlit UI)
```powershell
# Run the full LangGraph Agentic RAG via CLI
uv run finrag agent "Compare HSBC and JPM ROE in 2025 and explain any context from HSBC's filing."

# Launch the interactive Streamlit dashboard (with live trace & custom PDF upload)
uv run streamlit run app/streamlit_app.py
```

### 5. Run Offline Unit Tests & Retrieval Benchmark
```powershell
# 28 fast offline unit tests (no API keys or network required)
uv run python -m unittest discover -s tests -v

# 4-way retrieval benchmark (requires embedding provider)
uv run finrag benchmark --top-k 3

# Lint & format check
uv run ruff check src tests app
```

---

## Retrieval Benchmark (`uv run finrag benchmark --top-k 3`)

Evaluated on 13 exact, paraphrased, and multi-year queries in [retrieval_cases.json](data/eval/retrieval_cases.json):

| Retriever | Recall@3 | MRR | Precision@3 | NDCG@3 |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (`rank-bm25`) | 1.0000 | 0.9615 | 0.3846 | 0.9716 |
| Dense (`ChromaDB`) | 1.0000 | 1.0000 | 0.3846 | 1.0000 |
| Hybrid RRF (`BM25 + ChromaDB`) | 1.0000 | 0.9615 | 0.3846 | 0.9716 |
| **Hybrid RRF + FlashRank Rerank** | **1.0000** | **1.0000** | **0.3846** | **1.0000** |

> **Engineering Note:** On this compact 13-case synthetic paraphrase suite, Dense already reaches `1.0000`. **Hybrid RRF + FlashRank** matches `1.0000` while preserving two critical production advantages observed on the 600-chunk SEC corpus: (1) BM25 exact-token recall for accounting codes (`IFRS 9`, `CET1`, `ECL`, XBRL tags), and (2) cross-encoder filtering of high-cosine boilerplate (e.g., on live HSBC 20-F queries, Dense scored a front-matter snippet at `0.655` cosine similarity while FlashRank dropped it to `0.0032`, enabling the CRAG grader to reject boilerplate and prevent hallucinations).

---

## Known Limitations & Future Improvements

- **SEC HTML passage cap:** To keep local indexing fast on a laptop, `sec_edgar.py` caps ingestion at `max_pages_per_filing=60` / `max_passages_per_filing=200`. On 400+ page Form 20-F filings (e.g., HSBC), front-matter and Table of Contents sections can occupy early chunks—when that happens, the CRAG grader intentionally rejects boilerplate and abstains rather than hallucinating. *Next step:* extract targeted MD&A / Risk Factors sections (e.g., Item 5 / Item 7) directly.
- **Structured math on uploaded PDFs:** Local PDFs uploaded via Streamlit (`PyMuPDF4LLM`) are indexed for hybrid narrative/table retrieval, while deterministic `Decimal` calculations currently require audited SEC XBRL facts or validated JSON. *Next step:* add a human-in-the-loop table-to-fact extractor for local HKEX PDFs.
- **Benchmark scale:** The reproducible 13-case benchmark (`data/eval/retrieval_cases.json`) validates retrieval mechanics on synthetic exact, paraphrased, and multi-year queries rather than a large human-annotated filing corpus. *Next step:* expand with a 30–50 question real-filing faithfulness & citation-precision suite (e.g., FinanceBench-style evals).
- **Local vector storage:** Embedded ChromaDB (`data/index/chroma/`) is lightweight and ideal for single-machine demos (1k–100k chunks); multi-user production scale would swap `FilingVectorStore` to Qdrant, `pgvector`, or Milvus without changing the rest of the pipeline.

---

## Data Governance & Disclaimer

- **Public filings & redistribution:** `finrag ingest` fetches public-domain SEC EDGAR filings locally into `data/processed/` (excluded via `.gitignore`). For local PDFs uploaded from regional exchanges (e.g., [HKEXnews](https://www1.hkexnews.hk/search/titlesearch.xhtml?lang=en)), verify issuer and exchange reuse terms and never commit confidential or unlicensed documents.
- **Not investment advice:** This tool is an analytical and citation-verification prototype. Always verify reported figures, formulas, and citations against the original filing before relying on them.
