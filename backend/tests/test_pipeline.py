import io
import json
import tarfile
import httpx
import pytest
from app.ingestion import repository_id, allowed_path, read_archive, changes
from app.parsing import chunk_file
from app.indexing import IndexStore, atomic_json
from app.generation import Answer, validate_answer, source_record, answer_question
from app.retrieval import retrieve
from app.providers import Gemini, ProviderError, safe_call


@pytest.mark.parametrize("url", ["http://github.com/a/b", "https://evil.com/a/b", "https://github.com@evil.com/a/b", "https://github.com/a/b/tree/main", "https://github.com/a/b?x=y", "https://github.com/a/..", "https://github.com:443/a/b", "file:///etc/passwd"])
def test_bad_urls(url):
    with pytest.raises(ValueError):
        repository_id(url)


def test_valid_url():
    assert repository_id("https://github.com/OpenAI/example.git/") == "OpenAI/example"
    assert allowed_path("README")


@pytest.mark.parametrize("path", ["../secret.py", "/etc/file.py", "src/../../a.py", "a\\b.py", ".env", ".env.local", "node_modules/a.js", ".git/config", "private_key.json", "credentials.json", "a.min.js", "venv/app.py", "C:/a.py", "key.pem"])
def test_exclusions(path):
    assert not allowed_path(path)


def archive(items):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content, symlink in items:
            info = tarfile.TarInfo("repo/" + name)
            if symlink:
                info.type, info.linkname = tarfile.SYMTYPE, "../../outside.py"
                tar.addfile(info)
            else:
                raw = content.encode()
                info.size = len(raw)
                tar.addfile(info, io.BytesIO(raw))
    buf.seek(0)
    return buf


def test_archive_paths_symlinks_binary_secrets(cfg):
    buf = archive([("good.py", "print('hi')\r\n", False), ("escape.py", "", True), ("../bad.py", "bad", False),
                   (".env", "API_KEY=secret", False), ("binary.py", "a\x00b", False), ("key.txt", "-----BEGIN PRIVATE KEY-----", False)])
    files, skipped = read_archive(buf, cfg, lambda *a, **kw: None)
    assert files == {"good.py": "print('hi')\r\n"}
    assert skipped == 5


def test_archive_limits(cfg):
    cfg.max_files = 1
    with pytest.raises(ValueError, match="limit"):
        read_archive(archive([("a.py", "a", False), ("b.py", "b", False)]), cfg, lambda *a, **kw: None)
    cfg.max_archive_bytes = 1
    with pytest.raises(ValueError, match="expansion"):
        read_archive(archive([("a.py", "aaa", False)]), cfg, lambda *a, **kw: None)


@pytest.mark.parametrize("path,text", [
    ("a.py", "# cafÃ©\r\nclass Store:\r\n    def get(self):\r\n        return 1\r\n"),
    ("a.ts", "export class Store {\n  get(): number {\n    return 1;\n  }\n}\n"),
    ("a.tsx", "export function View() {\n  return <div>Hello</div>;\n}\n"),
    ("a.js", "function get() {\n  return 1;\n}\n"),
    ("A.java", "class A {\n int get() {\n  return 1;\n }\n}\n"),
])
def test_tree_exact_lines(cfg, path, text):
    chunks = chunk_file("a/b", "a"*40, path, text, cfg)
    assert all(c.parsing == "tree-sitter" for c in chunks)
    assert "".join(c.text for c in chunks) == text
    assert any(c.symbol for c in chunks)
    for c in chunks:
        assert c.text == "".join(text.splitlines(keepends=True)[c.start_line-1:c.end_line])
    assert len({n for c in chunks for n in range(c.start_line, c.end_line+1)}) == len(text.splitlines())


def test_bounded_fallback(cfg):
    cfg.chunk_chars = 40
    text = "def broken(:\n" + "    hello world\n" * 12
    chunks = chunk_file("a/b", "a"*40, "broken.py", text, cfg)
    assert all(c.parsing == "fallback-lines" and len(c.text) <= 40 for c in chunks)
    assert "".join(c.text for c in chunks) == text
    assert chunk_file("a/b", "a"*40, "a.rs", "hello\n", cfg)[0].parsing == "fallback-lines"
    assert not chunk_file("a/b", "a"*40, "min.js", "a"*100, cfg)


def fake_fetch(monkeypatch, files, sha="a"*40):
    monkeypatch.setattr("app.indexing.fetch_repository", lambda *args: (sha, "main", files, [], 0))


def build(store, repo="a/b"):
    assert store.job_lock.acquire(False)
    store.build(repo, "main")
    assert store.job["stage"] == "complete", store.job


def test_updates_cache_persistence_and_deleted_files(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n", "old.py": "old = 1\n"})
    store = IndexStore(cfg, provider)
    build(store)
    original_calls = provider.calls
    old_active = store.active
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n", "new.py": "new = 1\n"}, "b"*40)
    build(store)
    assert provider.calls == 0
    assert store.active[0]["changes"]["deleted"] == ["old.py"]
    assert all(c.path != "old.py" and c.revision == "b"*40 for c in store.active[1])
    loaded = IndexStore(cfg, provider)
    assert loaded.active[2].ntotal == len(loaded.active[1])
    assert len(list(cfg.data_dir.glob("index-*"))) == 1
    assert old_active[2].ntotal > 0  # snapshots held by in-flight queries remain valid
    cfg.embedding_dimension = 32
    assert IndexStore(cfg, provider).active is None
    assert "configuration" in IndexStore(cfg, provider).notice
    fresh = IndexStore(cfg, provider)
    build(fresh)
    assert provider.calls == 0


def test_failure_keeps_previous(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"a.py": "x = 1\n"})
    store = IndexStore(cfg, provider)
    build(store)
    previous = store.active
    fake_fetch(monkeypatch, {"b.py": "y = 2\n"}, "b"*40)
    monkeypatch.setattr("app.indexing.LocalVectors.documents", lambda self, texts: (_ for _ in ()).throw(ProviderError("quota", 429)))
    store.job_lock.acquire()
    store.build("a/b", "main")
    assert store.job["stage"] == "failed"
    assert store.active is previous
    assert not store.job_lock.locked()


def test_filter_mapping_hybrid_expansion_rerank(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n", "cache.py": "def caching():\n    return 3\n", "README.md": "# auth\nAuthentication documentation\n"})
    store = IndexStore(cfg, provider)
    build(store)
    hits = retrieve(store.active, "authenticate auth.py", {"path": "auth.py", "language": "python", "document_type": "code", "symbol": "authenticate"}, provider, 1000)
    assert hits and hits[0]["chunk"].path == "auth.py"
    assert "exact symbol" in hits[0]["reasons"]
    assert "exact path" in hits[0]["reasons"]
    assert all(h["chunk"].symbol == "authenticate" for h in hits)
    assert sum(len(h["chunk"].text) for h in hits) <= 1000
    assert retrieve(store.active, "x", {"path": "nonexistent"}, provider, 1000) == []


def test_citations_and_fake_workflow(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"a b.py": "def authenticate():\n    return True\n"})
    store = IndexStore(cfg, provider)
    build(store)
    result = answer_question(store, "authenticate?", {})
    assert result["citations"][0]["text"] in "def authenticate():\n    return True\n"
    assert "/blob/" + "a"*40 + "/a%20b.py#L" in result["citations"][0]["url"]
    assert len(store.history("a/b", "a"*40)) == 1
    checked = validate_answer(Answer(explanation="Text [S1] [S999] ```py\ninvented\n```", source_ids=["S999"]), result["evidence"])
    assert len(checked["citations"]) == 1
    assert "invented" not in checked["answer"] and "[S999]" not in checked["answer"]
    assert not validate_answer(Answer(explanation="Guess", source_ids=["S999"]), result["evidence"])["citations"]
    chunk = store.active[1][0]
    chunk.document_type, chunk.commit, chunk.start_line, chunk.end_line = "commit", "c"*40, None, None
    record = source_record({"chunk": chunk, "score": 1, "reasons": []}, "S1")
    assert record["url"].endswith("/commit/" + "c"*40) and record["start_line"] is None


def test_recovery(cfg, provider):
    atomic_json(cfg.data_dir / "job.json", {"stage": "embedding"})
    store = IndexStore(cfg, provider)
    assert store.job["stage"] == "interrupted" and store.active is None
    with pytest.raises(ValueError, match="missing"):
        answer_question(store, "hello", {})


def test_missing_credentials_and_quota(cfg):
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        Gemini(cfg).query("test")
    with pytest.raises(ProviderError) as exc:
        safe_call(lambda: (_ for _ in ()).throw(Exception("429 quota exhausted APIKEY=do-not-return")))
    assert exc.value.status == 429 and "APIKEY" not in str(exc.value)


def test_rename_detection():
    assert changes({"a": "hash", "x": "old"}, {"b": "hash", "x": "new"}) == {"added": [], "deleted": [], "renamed": [{"from": "a", "to": "b"}], "modified": ["x"]}


def test_bounded_provider_retry(monkeypatch):
    attempts = []
    delays = []
    monkeypatch.setattr("app.providers.time.sleep", delays.append)
    def timeout():
        attempts.append(1)
        raise TimeoutError("sensitive request details")
    with pytest.raises(ProviderError, match="timed out"):
        safe_call(timeout)
    assert len(attempts) == 3 and delays == [1, 2]
    with pytest.raises(ProviderError, match="unavailable"):
        safe_call(lambda: (_ for _ in ()).throw(Exception("404 not found")))


def test_missing_index_files(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"a.py": "x = 1\n"})
    store = IndexStore(cfg, provider)
    build(store)
    next(cfg.data_dir.glob("index-*/vectors.faiss")).unlink()
    restarted = IndexStore(cfg, provider)
    assert restarted.active is None and "Import again" in restarted.notice


def test_fresh_install_notice(cfg, provider):
    store = IndexStore(cfg, provider)
    assert store.notice == "No index yet. Import a repository to begin."


@pytest.mark.parametrize("status,path,headers,message", [
    (404, "/repos/a/b", {}, "public repository"),
    (404, "/repos/a/b/commits/missing", {}, "branch or revision"),
    (403, "/repos/a/b", {"x-ratelimit-remaining": "0"}, "rate limit"),
    (429, "/repos/a/b", {}, "rate limit"),
    (403, "/repos/a/b", {}, "denied access"),
    (503, "/repos/a/b", {}, "temporarily unavailable"),
])
def test_import_http_failure_diagnostics(cfg, provider, monkeypatch, status, path, headers, message):
    fake_fetch(monkeypatch, {"a.py": "x = 1\n"})
    store = IndexStore(cfg, provider)
    build(store)
    previous = store.active
    def fail(*args):
        response = httpx.Response(status, headers=headers, text="sensitive response", request=httpx.Request("GET", "https://api.github.com" + path))
        response.raise_for_status()
    monkeypatch.setattr("app.indexing.fetch_repository", fail)
    store.job_lock.acquire()
    store.build("a/b", "missing")
    assert store.job["stage"] == "failed"
    assert message in store.job["error"]
    assert "sensitive" not in store.job["error"]
    assert store.active is previous
    assert not store.job_lock.locked()


@pytest.mark.parametrize("exc,message", [
    (httpx.ReadTimeout("sensitive details"), "timed out"),
    (httpx.ConnectError("sensitive details"), "network connection"),
    (tarfile.ReadError("sensitive details"), "unreadable"),
])
def test_import_transport_diagnostics(exc, message):
    from app.ingestion import import_error
    assert message in import_error(exc)
    assert "sensitive" not in import_error(exc)


def test_update_is_atomic_on_disk_failure(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"a.py": "x = 1\n"})
    store = IndexStore(cfg, provider)
    build(store)
    revision = store.active[0]["revision"]
    fake_fetch(monkeypatch, {"a.py": "x = 2\n"}, "b"*40)
    monkeypatch.setattr("app.indexing.faiss.write_index", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    store.job_lock.acquire()
    store.build("a/b", "main")
    assert IndexStore(cfg, provider).active[0]["revision"] == revision


def test_single_index_job_and_clear_lock(cfg, provider):
    store = IndexStore(cfg, provider)
    store.job_lock.acquire()
    with pytest.raises(ValueError, match="already running"):
        store.start("a/b", "main")
    with pytest.raises(ValueError, match="Wait"):
        store.clear()
    store.job_lock.release()


def test_sqlite_connections_close(cfg, provider):
    store = IndexStore(cfg, provider)
    # Windows will reject this if a SQLite connection remains open.
    (cfg.data_dir / "cache.sqlite").unlink()


def test_full_synthetic_repository(cfg, provider, monkeypatch):
    from pathlib import Path
    fixture = Path(__file__).resolve().parents[2] / "examples" / "tiny-repo"
    fake_fetch(monkeypatch, {p.name: p.read_text() for p in fixture.iterdir() if p.is_file()})
    store = IndexStore(cfg, provider)
    build(store)
    hits = retrieve(store.active, "rate_limit", {"symbol": "rate_limit"}, provider, cfg.context_chars)
    assert hits and "len(recent_requests) < 10" in "".join(h["chunk"].text for h in hits)


def test_local_default_never_calls_gemini(cfg, provider, monkeypatch):
    def forbidden(*args):
        raise AssertionError("Gemini called in local mode")
    for method in ("documents", "query", "model", "require_key"):
        monkeypatch.setattr(provider, method, forbidden)
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n"})
    store = IndexStore(cfg, provider)
    build(store)
    result = answer_question(store, "authenticate", {})
    assert result["mode"] == "local" and result["citations"]


def test_gemini_opt_in_and_quota_fallback(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n"})
    store = IndexStore(cfg, provider)
    build(store)
    result = answer_question(store, "authenticate", {}, True)
    assert result["mode"] == "gemini" and result["citations"]
    monkeypatch.setattr(provider, "model", lambda: (_ for _ in ()).throw(ProviderError("Gemini quota exhausted", 429)))
    result = answer_question(store, "authenticate", {}, True)
    assert result["mode"] == "local" and result["citations"] and "quota" in result["answer"]


def test_embedding_mode_switch_same_revision(cfg, provider, monkeypatch):
    fake_fetch(monkeypatch, {"auth.py": "def authenticate():\n    return True\n"})
    store = IndexStore(cfg, provider)
    build(store)
    assert provider.calls == 0
    store.job_lock.acquire()
    store.build("a/b", "main", True)
    assert store.job["stage"] == "complete"
    assert provider.calls > 0
    assert store.active[0]["gemini_embeddings"] is True
    assert IndexStore(cfg, provider).active[0]["gemini_embeddings"] is True
    store.job_lock.acquire()
    store.build("a/b", "main", False)
    assert store.active[0]["gemini_embeddings"] is False
