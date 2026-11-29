<p align="center"><img src="frontend/public/favicon.svg" width="80" alt="CodeChat logo" /></p>

<h1 align="center">CodeChat</h1>
<p align="center"><strong>Chat with your codebase. Follow every answer back to its source.</strong></p>
<p align="center"><a href="https://codeatlas-sitn.onrender.com">Open the live demo</a> · <a href="#quick-start">Run locally</a> · <a href="#how-it-works">Architecture</a></p>

<p align="center">Developed by <strong>Sousheel Reddy Lachagari</strong> · MS CS · Rutgers</p>

## What is CodeChat?

CodeChat is a full-stack retrieval-augmented generation (RAG) application for exploring public GitHub repositories. Import a repository, ask a natural-language question, and inspect the code, documentation, or commit messages supporting the answer.

**Live website: https://codeatlas-sitn.onrender.com**

The interface is called CodeChat; the original `codeatlas-rag` repository name and Render hostname are retained so existing links keep working.

## Preview

![Verified chat answer with a revision-pinned README citation and source explorer](docs/images/evidence-preview.jpg)

*An actual earlier end-to-end test, captured before the CodeChat rename. The current website uses the new logo, developer footer, and optional Gemini-embedding control. This screenshot shows a real generated answer and its original source, not placeholder AI output.*

## Features

- **Public GitHub imports:** repository URL and optional branch, stage-based progress, file/chunk counts, and indexed commit SHA.
- **Code-aware chunks:** Tree-sitter for Python, JavaScript, TypeScript/TSX, and Java; documentation and line-based fallbacks for other text.
- **Embedding choice:** local text vectors by default, with an opt-in Gemini embedding switch during import.
- **Hybrid retrieval:** FAISS similarity search, BM25 keyword search, metadata filters, neighboring context, and heuristic reranking.
- **Grounded chat:** Gemini answers from retrieved repository context, with bounded conversation history.
- **Inspectable citations:** validated source IDs, exact source excerpts, line numbers, and GitHub links pinned to the indexed revision.
- **Source explorer:** syntax highlighting, file references, and expandable retrieval details.
- **Manual updates:** reindex, reuse compatible cached vectors, remove deleted chunks, and retain the previous index until replacement succeeds.
- **Graceful API failures:** if answer generation hits a quota or credential error, show clearly labeled local evidence instead.
- **One-service deployment:** React and FastAPI share one Render origin, with SQLite and local index storage.

## Embeddings versus answers

The checkbox controls **embedding**, not whether chat uses an LLM.

| Operation | Gemini embeddings OFF (default) | Gemini embeddings ON |
|---|---|---|
| Import and parse repository | Local | Local |
| Create search vectors | Local hashed bag-of-words features | Gemini embedding API |
| Embed search question | Local | Gemini embedding API |
| Search and rerank evidence | Local FAISS + BM25 | Local FAISS + BM25 |
| Generate a chat answer | Gemini using retrieved context | Gemini using retrieved context |

Local vectors are lightweight text features, **not neural semantic embeddings**. Exact identifiers, file paths, and error messages are useful search terms. With Gemini embeddings off, repository indexing consumes no Gemini quota. Answer generation still requires a key and available quota.

To switch embedding modes, select the desired option and import the repository again. The reindex action preserves the current mode. Incompatible index settings trigger a reimport request.

## How it works

```mermaid
flowchart TD
    A[Public GitHub URL] --> B[Resolve exact commit and download bounded archive]
    B --> C[Filter files and parse with Tree-sitter]
    C --> D[Exact source chunks and metadata]
    D --> E{Embedding mode}
    E -->|Default| F[Local hashed text vectors]
    E -->|Optional| G[Gemini embeddings]
    F --> H[FAISS index and SQLite cache]
    G --> H
    Q[Question and recent conversation] --> I[Hybrid vector and BM25 retrieval]
    H --> I
    I --> J[Filter, expand, deduplicate and rerank]
    J --> K[Bounded evidence context]
    K --> L[Gemini answer generation via LangChain]
    L --> M[Validate citation IDs]
    M --> N[Answer, exact snippets and revision-pinned links]
    L -->|Quota or credential error| O[Clearly labeled local evidence]
```

Repository content is treated as untrusted data. Imported code is never executed, dependencies are never installed, and archives are read without extracting symlinks or running checkout hooks. Exclusion rules are best effort, not guaranteed secret detection.

## Technology

| Layer | Tools |
|---|---|
| Interface | React, TypeScript, Vite, Lucide, Markdown and syntax highlighting |
| API | Python 3.12, FastAPI, Uvicorn |
| RAG workflow | LangChain prompts, runnable composition, structured answers |
| Parsing | Tree-sitter language grammars |
| Retrieval | FAISS, BM25, local hashing or optional Gemini embeddings |
| Models | Configurable Gemini generation and embedding model IDs |
| Storage | SQLite cache/history, JSON metadata, local FAISS files |
| Hosting | One Render native Python web service |

## Project structure

```text
frontend/                 React interface and assets
backend/app/
  ingestion.py            Safe bounded GitHub archive ingestion
  parsing.py              Tree-sitter and exact line-based chunking
  models.py               Source chunk metadata
  providers.py            Gemini integrations and local vectors
  indexing.py             Cache, index generations, jobs and updates
  retrieval.py            Hybrid search, expansion and reranking
  generation.py           Evidence prompts, Gemini answers and citations
  main.py                 API, access controls and frontend serving
  config.py               Environment settings
backend/tests/            Offline tests with fake providers
examples/tiny-repo/        Synthetic source repository
examples/codeatlas-update.yml  Optional monitored-repository update workflow
scripts/live_check.py     Explicit opt-in integration check
render.yaml               Single-service deployment configuration
```

## Quick start

Install **Python 3.12**, **Node.js 22.19+**, and [uv](https://docs.astral.sh/uv/). Run from the repository root.

### Windows PowerShell

```powershell
git clone https://github.com/lsousheel/codeatlas-rag.git
Set-Location codeatlas-rag
uv python install 3.12
uv sync --frozen
Copy-Item .env.example .env
notepad .env
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
git clone https://github.com/lsousheel/codeatlas-rag.git
cd codeatlas-rag
uv python install 3.12
uv sync --frozen
cp .env.example .env
# Edit .env and add your server-side Gemini API key.
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000**. Do not overwrite an existing `.env` when upgrading. Restart the backend after environment changes. For frontend development, run `npm run dev --prefix frontend` separately and open http://localhost:5173.

### Environment settings

See [.env.example](.env.example) for all size and resource limits.

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Server-side API key for answers and optional embeddings |
| `GEMINI_MODEL` | Answer model; default `gemini-3.5-flash-lite` |
| `EMBEDDING_MODEL` | Optional embedding model; default `gemini-embedding-001` |
| `PUBLIC_ACCESS` | `true` disables the password gate; the current Blueprint enables it |
| `APP_PASSWORD` | Private-mode password, at least 12 characters in production |
| `SESSION_SECRET` | Private-mode signing secret, at least 32 characters |
| `PUBLIC_ORIGIN` | Local URL, production HTTPS URL, or `auto` on Render |
| `UPDATE_SECRET` | Optional bearer secret for automated repository refresh |

Never put keys in `VITE_*` variables or commit `.env`. A free-tier-eligible model does not force free billing on a paid project. Check your project's tier and quotas in [Google AI Studio](https://aistudio.google.com/) and review [current pricing](https://ai.google.dev/gemini-api/docs/pricing). No automatic model or paid-service fallback is implemented.

## Deploy to Render

1. Fork this repository or use your own copy.
2. Create a Render Blueprint connected to it; select `render.yaml`.
3. Enter your `GEMINI_API_KEY`, an `APP_PASSWORD` if requested by the Blueprint, and `PUBLIC_ORIGIN=auto`.
4. Render installs Python dependencies, builds React, and starts FastAPI. `SESSION_SECRET` is generated by the Blueprint.
5. Open the assigned `.onrender.com` URL and import a repository.

The current Blueprint uses **one Free service** and `PUBLIC_ACCESS=true`. To make your deployment private, change that value to `false` and configure the password/session secret. No Docker, paid database, Redis, or background-worker service is required. Keep Uvicorn at **one worker** because active-index and job locks are in process.

## Public demo and free-tier limits

- This is a **shared portfolio demo**, not a multi-user isolated workspace. Visitors share the active index, chat history, and quota; another visitor can replace or clear the index.
- Render Free uses temporary storage. Restarts, redeploys, and spin-downs can erase indexes, caches, and history. Reimport when prompted.
- The default limits target small repositories: 400 files, 150 KB per file, 2 MB total text, and 10,000 chunks. Limits are configurable but raising them increases memory usage.
- Gemini answer generation and optional embedding calls have quotas. Local embedding avoids indexing API quota, but does not remove generation limits.
- The current public demo has a separate [health-check workflow](https://github.com/lsousheel/codeatlas-health-check) scheduled every ten minutes. It calls only `/healthz`, uses no Gemini quota, and is not an uptime or persistence guarantee. GitHub schedules can be delayed.
- The heuristic reranker and approximate symbol expansion are not a trained cross-encoder or complete call graph. Citation validation establishes source provenance, not correctness of every interpretation.

## Tests

```bash
uv run pytest -q
npm run build --prefix frontend
```

**53 offline tests passed** during the latest behavior update, and the production frontend build passed. Tests cover URL/path handling, exclusions and symlinks, source boundaries, retrieval/filter mapping, cache compatibility, index replacement, citations, access controls, local-only operation, optional Gemini generation, quota fallback, and switching embedding modes at the same revision.

The offline suite uses fake providers and consumes no API quota. `scripts/live_check.py` is an explicit integration script that downloads a tiny public repository; review its current settings before use. Earlier real Gemini and browser checks are recorded in [VALIDATION.md](VALIDATION.md).

## Example questions

- Where is authentication handled?
- How does caching work?
- Where is rate limiting implemented?
- What happens when this API endpoint receives a request?
- What does `handle_request` do, and which functions does it call?

For a safe sample, publish [examples/tiny-repo](examples/tiny-repo) to a small public GitHub repository and import its URL.

---

**Developed by Sousheel Reddy Lachagari · MS CS · Rutgers**
