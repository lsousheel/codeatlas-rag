"""Explicit opt-in integration test. Never included in the offline pytest suite."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import Settings
from app.providers import Gemini
from app.indexing import IndexStore
from app.generation import answer_question


def main():
    with tempfile.TemporaryDirectory(prefix="codeatlas-live-") as directory:
        cfg = Settings(data_dir=Path(directory))
        store = IndexStore(cfg, Gemini(cfg))
        store.job_lock.acquire()
        store.build("octocat/Hello-World", "master")
        if store.job["stage"] != "complete":
            raise RuntimeError(store.job.get("error", "Indexing failed"))
        result = answer_question(store, "What does the README say? Cite it.", {"document_type": "documentation"})
        assert result["citations"], "No grounded citations returned"
        assert all(c["revision"] in c["url"] and c["text"] for c in result["citations"])
        print({"status": "passed", "model": cfg.gemini_model, "files": store.active[0]["files"],
               "chunks": store.active[0]["chunk_count"], "citations": len(result["citations"]),
               "revision": store.active[0]["revision"]})


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # ProviderError contains sanitized text; don't dump SDK traces/credentials.
        from app.providers import ProviderError
        print(str(exc) if isinstance(exc, ProviderError) else "Live check failed: " + type(exc).__name__)
        sys.exit(1)
