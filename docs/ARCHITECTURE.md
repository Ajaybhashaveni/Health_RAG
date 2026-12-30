# System Architecture — HealthRAG AI

## Overview

HealthRAG AI is a grounded Retrieval-Augmented Generation (RAG) system built for public Medicare and HHS-OIG reimbursement policy research.

```mermaid
flowchart TB
    subgraph Corpus["1. Corpus Restoration & Ingestion"]
        A["download_corpus.py<br/>7 HHS-OIG PDFs + SHA-256 manifest"] --> B["ingest.py<br/>pypdf + tiktoken (500 tokens, 50 overlap)"]
        B --> C["store.py<br/>all-MiniLM-L6-v2 + ChromaDB (cosine)"]
        B --> D["store.py<br/>BM25Okapi lexical index"]
    end

    subgraph Retrieval["2. Hybrid Retrieval & Reranking"]
        Q["User Question"] --> V["Validation & Injection Guard"]
        V --> C
        V --> D
        C --> RRF["Reciprocal Rank Fusion (k=60)"]
        D --> RRF
        RRF --> CE["CrossEncoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
        CE --> TH["Relevance Threshold & Deduplication"]
    end

    subgraph Generation["3. Grounded Generation & API"]
        TH --> LLM["rag.py<br/>Claude / Gemini / Groq + Retry + Fallback"]
        LLM --> CIT["Citation Validator ([file, page])"]
        CIT --> API["api.py (FastAPI)<br/>/, /health, /ready, /api/status, /api/documents, /retrieve, /ask"]
    end
```

## Key Design Decisions

1. **Hybrid Retrieval + Cross-Encoder Reranking:** Dense embeddings alone achieved 75.0% exact `(file, page)` Hit@5 due to repeated executive-summary snippets in OIG reports. Combining ChromaDB cosine search with `BM25Okapi` via Reciprocal Rank Fusion and `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking raised exact `(file, page)` Hit@5 to **95.0% (19/20)** and document-level Hit@5 to **100.0% (20/20)**.
2. **Idempotent Ingestion & Auto-Bootstrap:** `ingest.py` assigns deterministic IDs (`{source}::p{page}::c{chunk_index}`) and SHA-256 `content_hash` metadata, skipping unchanged chunks on re-run and pruning stale IDs. On a fresh clone or container start, `ensure_store_populated()` restores missing PDFs and rebuilds the ChromaDB index automatically.
3. **Provider-Agnostic LLM Layer:** `rag.py` abstracts Anthropic Claude, Google Gemini (`google-genai`), and Groq (`groq`) behind `LLMBackend`, supporting automatic provider selection, retries, timeouts, and explicit Retrieval-Only fallback in the UI when no API key is configured.
