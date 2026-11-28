# Current operation: local by default

Imports and retrieval now use local hashed bag-of-words vectors, FAISS, and BM25. These vectors are text features, not neural semantic embeddings. No Gemini credentials or quota are needed to import or search. The **Use Gemini** checkbox defaults off on every page load. With it off, results are explicitly labeled local evidence, with exact snippets and citations. With it on, only answer generation calls Gemini. Quota/credential failures return local evidence instead. Existing Gemini indexes must be reimported once because their vectors are incompatible; rebuilding locally does not consume API quota. Historical architecture details below describe the original Gemini-embedding version where applicable.

# CodeAtlas — Chat with your codebase

A personal RAG application: import a **public GitHub repository**, ask questions, and inspect exact source excerpts with revision-pinned citations. React + TypeScript + Vite, FastAPI, LangChain/Gemini, Tree-sitter, FAISS, BM25, and SQLite. One native Render Free web service serves both frontend and API. No Docker, local LLM, paid database, worker, or queue.

## Run locally

Requirements: Python 3.12, Node 22.19+ (or a compatible supported Node release), npm. `uv` is recommended for the locked Python environment. Git is only needed to manage this project; ingestion does not run Git or any repository scripts.

### Windows PowerShell

```powershell
# Install uv once if needed (official installer):
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# Open a new terminal if uv was just installed.
uv python install 3.12
uv sync --frozen
Copy-Item .env.example .env   # only if .env does not already exist
notepad .env
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### macOS / Linux

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv sync --frozen
cp -n .env.example .env
# Edit .env using your preferred editor.
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000** (use this hostname to match `PUBLIC_ORIGIN`). Add your key as `GEMINI_API_KEY` in `.env`. It is server-side and Git-ignored. Restart the backend after configuration changes. No secrets belong in `VITE_*` variables.

For UI development, run `npm run dev --prefix frontend` in another terminal and use http://localhost:5173. Vite proxies `/api` to the backend. `DEV_ORIGINS` controls allowed local origins. Production stays same-origin. Without an app password, local mode is intentionally open; bind only to loopback. Configure a password before exposing it elsewhere.

Without uv: create a Python 3.12 venv, install `requirements.txt` with pip, and run `python -m uvicorn ...`. `uv.lock` locks all Python dependencies including test tools; `requirements.txt` is a hashed production export; `frontend/package-lock.json` locks the UI dependencies.

## Gemini and the free API tier

The defaults are `GEMINI_MODEL=gemini-3.5-flash-lite` and `EMBEDDING_MODEL=gemini-embedding-001`, with 768-dimensional normalized vectors. Official documentation was checked on **2026-11-24**. A live check rejected the older 2.5 Flash-Lite model for new users, so the default was updated rather than retaining a retired model. Avoid moving `*-latest` aliases when reproducible behavior matters.

Create a key in [Google AI Studio](https://aistudio.google.com/api-keys) for a project whose tier is **Free**. Do not enable paid billing/upgrade that project. Free-tier-eligible model IDs do **not** force free billing on a paid project. Verify the project's tier in AI Studio; the application cannot determine or change your billing status. It never chooses another model automatically and does not enable search grounding or paid tools. If a model becomes unavailable, update its environment variable only after checking current pricing/availability.

Sources: [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing), [project-specific rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [LangChain Gemini chat](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai), [LangChain Gemini embeddings](https://docs.langchain.com/oss/python/integrations/text_embedding/google_generative_ai). Free-tier inputs may be used to improve Google's products; import only public code you are comfortable sending to the API.

Embedding batches default to eight chunks with a two-second pause. Tune `EMBEDDING_PAUSE` to your active RPM/TPM limits. A 429 stops work with an understandable message and preserves successfully cached vectors. Other transient API failures get at most three application attempts with bounded backoff. Missing credentials and unavailable models do not trigger fallback services.

## Deploy one Render Free service

1. Push this workspace to your own GitHub repository, keeping `.env`, `data`, `.venv`, and `node_modules` untracked.
2. In Render, create a **Blueprint** from the repository. `render.yaml` provisions exactly one native Python web service on `plan: free`.
3. Set `GEMINI_API_KEY`, a strong `APP_PASSWORD` of at least 12 characters, and `PUBLIC_ORIGIN` to the exact HTTPS service URL, e.g. `https://codeatlas-xxxx.onrender.com`. The Blueprint generates `SESSION_SECRET`. If configuring manually, use a random secret of at least 32 characters. Production refuses to start without these protections.
4. Deploy, check `/healthz`, sign in, and import a small repository. No disk/database/worker is required.

Build:

```bash
pip install -r requirements.txt && npm ci --prefix frontend && npm run build --prefix frontend
```

Start:

```bash
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 16 --timeout-keep-alive 5
```

Keep **one process/worker**: job locks and active-index ownership are in process. FastAPI synchronous routes and the indexing thread keep blocking work outside the asynchronous event loop. Node/npm are available in Render's native runtimes. See [Render FastAPI](https://render.com/docs/deploy-fastapi), [native runtimes](https://render.com/docs/native-runtimes), [Blueprint configuration](https://render.com/docs/blueprint-spec), and [free-service limitations](https://render.com/docs/free).

Render Free services sleep after inactivity and can take time to wake. Local storage is ephemeral: repositories, vectors, cache, and chat history may vanish on restart/redeploy. The app detects unavailable indexes and asks for reimport. Interrupted persisted jobs become `interrupted`; if all storage is gone, the app starts empty. No artificial keep-alive traffic is included. Browser job polling happens only while the app is open.

## Architecture: nine stages

| Stage | Implementation | Behavior |
|---|---|---|
| 1. Ingestion | `backend/app/ingestion.py` | Strict GitHub URLs, SHA resolution, bounded streamed tar download, source/docs and recent commit messages |
| 2. Parsing/chunking | `backend/app/parsing.py`, `models.py` | Python, JS, TS/TSX, Java grammars; non-overlapping exact full-line slices; symbol names and neighbors; Markdown headings and fallback lines |
| 3. Embeddings/indexing | `backend/app/providers.py`, `indexing.py` | LangChain Gemini document/query integrations, compatibility-keyed SQLite cache, normalized FAISS inner product, atomic index generations |
| 4. Retrieval | `backend/app/retrieval.py` | Vector and BM25 candidates, reciprocal rank fusion, repository/filter-preserving neighbor and symbol expansion |
| 5. Reranking | `rerank()` in `retrieval.py` | Separate transparent relevance heuristic, exact symbol/path bonuses, duplicate removal, per-file and context limits |
| 6. Prompt/workflow | `backend/app/generation.py` | LangChain Runnable sequence and ChatPromptTemplate, bounded history, untrusted evidence, insufficiency instructions |
| 7. Answer/citations | `generation.py` | Structured source IDs validated against evidence; links and exact snippets built in code, pinned to indexed SHA |
| 8. Interface/API | `frontend/src`, `backend/app/main.py` | Responsive chat/source panels, progress, history, filters, update/clear, signed expiring HttpOnly session and CSRF protection |
| 9. Updates | `indexing.py`, `ingestion.changes()` | Revision comparison, file hashes/diffs, exact-content rename detection, cached-vector reuse, complete replacement removing stale chunks |

The code uses flat, focused modules rather than deep packages to remain approachable. `examples/tiny-repo` is a synthetic source repository you can publish for UI testing. No imported code is executed. A GitHub archive is used instead of a Git checkout: no subprocesses, hooks, dependency installation, submodule traversal, or LFS materialization. Symlinks and hardlinks are skipped, and files are read directly from the tar stream without extraction.

Chunk metadata includes repository, revision, path, language/type, enclosing symbol, exact start/end lines, content hash, adjacent IDs and parser mode. Commit records have their own commit ID and **null** source lines. Oversized definitions are split into non-overlapping full-line chunks. Files containing a single line over the chunk budget are skipped (often minified code); parser errors/unsupported languages use line chunks. Class bodies and methods are partitioned rather than duplicated.

The embedding cache key includes model, dimension, document/query task types, chunking version/size and content hash. A changed configuration invalidates the active index. A new revision reuses unchanged embeddings but rebuilds the small FAISS index and metadata from current files. Queries hold an immutable snapshot; the active pointer changes only after both new files exist. Old snapshots remain usable for an in-flight request. No pickle deserialization or index upload exists. The index directory is trusted application state, not an import interface.

Hybrid retrieval takes up to 24 vector and 24 keyword candidates, adds `1/(60+rank)` per ranking, then expands at most six seeds to adjacent chunks and a bounded set of unique identifier matches. Reranking adds 0.04 for an exact symbol and 0.04 for an exact path. Expansion contributes 0.006 for adjacency and 0.008 for an approximate unique symbol reference. Final context is deduplicated by content hash, limited to three chunks per path, ten records, and `CONTEXT_CHARS` source characters. Metadata/prompt overhead is additional and bounded by record counts. This is a heuristic, **not** a trained semantic cross-encoder or a complete call graph.

History is bounded to four recent turns in the prompt (6,000 characters), and the previous two questions assist follow-up retrieval. All supporting evidence is retrieved again. Chat history is scoped to repository and revision, with 12 recent turns displayed and 24 retained globally. Generated code fences are removed; the syntax-highlighted source explorer renders exact retrieved text with line numbers. Markdown HTML, remote images and generated hyperlinks are disabled. Verified citation buttons open the source panel, which links to GitHub.

## Limits and security

| Setting | Default |
|---|---:|
| Compressed archive / expanded content | 20 MB / 60 MB |
| Archive entries | 10,000 |
| Included files / per-file bytes | 400 / 150 KB |
| Total accepted UTF-8 text | 2 MB |
| Chunks / chunk characters | 900 / 2,400 |
| Recent commit messages | 20 (at most 100 per request) |
| Download wall time / network timeout | 90s / 30s |
| Source context / output token cap | 16,000 chars / 1,800 tokens |
| Active indexing jobs / simultaneous chat requests | 1 / 1 |
| Request body / question length | 16 KB / 2,000 chars |

Most limits are environment variables listed in `.env.example`. Defaults target small learning repositories and roughly 512 MB hosting, not monorepos. A 900×768 float32 index itself is about 2.8 MB; Python packages, source text, tokenization, API clients, and a replacement generation add overhead. Hosted peak memory still needs measurement on your deployment. Large repositories fail clearly instead of silently pretending to index everything.

Exclusions omit binaries, dependency/build directories, `.env*`, common secret/key names and private-key headers. This is **best effort, not guaranteed secret detection**. Avoid public repositories that contain leaked secrets. GitHub's unauthenticated API rate limit applies, and renamed/moved repository redirects are not followed; use the canonical URL.

Sessions are signed, expiring, HttpOnly, SameSite Strict, and Secure in production. Login attempts are globally bounded (10 failures per five minutes); restart resets that in-memory throttle. Mutations require the configured Origin and a custom header; production has no CORS exceptions. Index/chat/history/status endpoints require authentication. `/healthz` stays public and reveals no data. Local data is not encrypted. There is no multi-user account isolation; the app is for one owner.

## Optional automatic update trigger

Manual updates need no CI. To opt in, configure a random `UPDATE_SECRET` on Render, then copy `examples/codeatlas-update.yml` into `.github/workflows/codeatlas-update.yml` **in the repository being monitored**. Set its GitHub Actions secrets `CODEATLAS_URL` (app origin) and `CODEATLAS_UPDATE_SECRET` (same bearer secret). Import that repository manually first. The workflow calls authenticated `POST /api/update`; it only refreshes the currently active repo/branch and returns 202, not completion. Poll the app to see the result. An absent secret disables this endpoint. No arbitrary third-party repository sends push events to this app automatically.

## Verification

```bash
uv run pytest -q
npm run build --prefix frontend
```

The default tests use fake embeddings and a fake structured model and consume no quota. They cover URL/path safety, symlinks, exclusions and size limits, Tree-sitter languages, exact lines/fallbacks, filter/result mapping, hybrid reranking, citation validation, revision links, update/deletion/cache behavior, failure preservation, missing credentials/quota, authentication/CSRF/body limits, and restart recovery.

For an opt-in live end-to-end test (uses your configured Gemini quota):

```bash
uv run python scripts/live_check.py
```

It uses the tiny public `octocat/Hello-World` repo, a temporary index directory, real embeddings, structured generation, and citation checks; it does not overwrite the application's active index. No fake-provider switch exists in the production UI/API.

See `VALIDATION.md` for checks performed during implementation. Deployment still requires your Render/GitHub account and production environment settings.

## Limitations and next improvements

No private OAuth, persistent hosted storage, streaming answers, complete static call graph, trained reranker, or multi-user accounts. Renames with edits appear as added/deleted files; exact-content renames are identified. Syntax colors in the source panel are line-oriented (multiline strings can have imperfect colors). Citation validation establishes provenance, not whether every generated claim correctly interprets its source. No current algorithm guarantees prompt-injection immunity. Potential improvements are language-specific import resolution, richer retrieval evaluation, browser automation tests for populated chats, and deployment memory profiling before raising limits.

## Public deployment

The current Render Blueprint sets `PUBLIC_ACCESS=true`, disabling the password gate. Visitors share the active repository, chat history, index controls, and Gemini quota. API keys remain server-side; request limits, CSRF checks, and the update-trigger secret remain enforced. Set `PUBLIC_ACCESS=false` with a strong APP_PASSWORD and SESSION_SECRET to restore private access.
