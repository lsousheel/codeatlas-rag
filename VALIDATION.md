# Implementation validation — 2026-11-24

- **49 offline backend tests passed** (`python -m pytest -q`). Fake vectors and a fake structured model; no Gemini quota used by pytest.
- **Frontend production build passed** (`npm run build --prefix frontend`): TypeScript checks and Vite compilation; split JS bundles below Vite's default warning threshold.
- **npm audit during install: zero vulnerabilities reported.**
- **Real GitHub ingestion passed** for `octocat/Hello-World`, revision `7fd1a60b01f91b314f59955a4e4d4e80d8edf11d`: one README and three commit messages.
- **Real Gemini embedding test passed**: `gemini-embedding-001` returned 768 dimensions for both document and query requests.
- **Real Gemini generation passed** with `gemini-3.5-flash-lite`. The original 2.5 Flash-Lite candidate returned an unavailable-for-new-users error, so the default was changed after verifying 3.5 Flash-Lite free-tier eligibility in official pricing.
- **Opt-in live end-to-end script passed**, including temporary-directory cleanup: GitHub → parsing → Gemini embeddings → FAISS/BM25 → LangChain structured answer → validated citation. One supported README citation returned. Script: `scripts/live_check.py`.
- **Browser check passed** at localhost: empty state, missing-key feedback, import progress/completion, real chat answer, citation/source panel, and the exact `README#L1-L1` link pinned to the indexed SHA. Mobile-width layout was inspected.
- **Secret hygiene checked**: `.env` and SQLite/index files are ignored by Git. The API key is not part of the frontend or tracked deliverables.

Not verified: actual Render deployment, production TLS/session behavior on Render, Render free-instance cold starts or memory under sustained indexing load, and the optional GitHub Actions update workflow in a monitored repository. These require the user's hosting account/repository setup. The app cannot attest to the supplied Gemini project's billing tier; verify Free status in AI Studio.

The browser demo uses real model output, not a fake answer. Automated offline tests remain separate from the explicitly invoked live integration check.
