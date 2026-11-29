import json
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
import faiss
import numpy as np
from .models import Chunk, digest
from .providers import LocalVectors
from .ingestion import fetch_repository, changes, import_error
from .parsing import chunk_file

faiss.omp_set_num_threads(1)


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


class IndexStore:
    def __init__(self, cfg, provider):
        self.cfg, self.provider = cfg, provider
        self.root = cfg.data_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.job_lock = threading.Lock()
        self.chat_lock = threading.Lock()
        self.active = None
        self.notice = "No index yet. Import a repository to begin."
        self.job = {"stage": "idle"}
        job_file = self.root / "job.json"
        if job_file.exists():
            try:
                self.job = json.loads(job_file.read_text())
                if self.job["stage"] not in {"complete", "failed", "interrupted", "idle"}:
                    self.job.update(stage="interrupted", error="Indexing was interrupted by a restart. Retry the import.")
            except (ValueError, KeyError):
                self.job = {"stage": "interrupted", "error": "Job state was lost. Retry import."}
        with self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS chats (id INTEGER PRIMARY KEY, repo TEXT, revision TEXT, question TEXT, response TEXT)")
        self.load()

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.root / "cache.sqlite", timeout=15)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def load(self):
        if not (self.root / "active.json").exists():
            return
        try:
            name = json.loads((self.root / "active.json").read_text())["name"]
            if not isinstance(name, str) or not name.startswith("index-") or "/" in name or "\\" in name:
                raise ValueError("Invalid index pointer")
            directory = self.root / name
            meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            if meta["compatibility"] != self.cfg.compatibility(meta.get("gemini_embeddings", False)):
                self.notice = "Index configuration changed. Reimport to rebuild compatible embeddings."
                return
            # Only application-created local indexes; no upload endpoint or pickle.
            index = faiss.read_index(str(directory / "vectors.faiss"))
            chunks = [Chunk(**c) for c in meta.pop("chunks")]
            if index.ntotal != len(chunks) or index.d != self.cfg.embedding_dimension:
                raise ValueError("Index mapping mismatch")
            self.active = (meta, chunks, index)
            self.notice = ""
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            self.notice = "No usable index on disk. Import again; Render storage is temporary."

    def progress(self, stage, **kwargs):
        with self.lock:
            self.job.update(stage=stage, **kwargs)
            atomic_json(self.root / "job.json", self.job)

    def snapshot(self):
        with self.lock:
            return {"repository": self.active[0] if self.active else None,
                    "job": dict(self.job), "notice": self.notice}

    def vectors(self, chunks, gemini=False):
        signature = json.dumps(self.cfg.compatibility(gemini), sort_keys=True)
        keys = [digest(signature + c.content_hash) for c in chunks]
        vectors = {}
        with self.db() as db:
            for key in set(keys):
                row = db.execute("SELECT vector FROM embeddings WHERE key=?", (key,)).fetchone()
                if row:
                    vectors[key] = json.loads(row[0])
            missing = list(dict.fromkeys(k for k in keys if k not in vectors))
            self.progress("embedding", embedded=0, to_embed=len(missing), cached=len(keys)-len(missing))
            text_by_key = dict(zip(keys, [c.text for c in chunks]))
            for offset in range(0, len(missing), self.cfg.embedding_batch):
                batch = missing[offset:offset + self.cfg.embedding_batch]
                values = (self.provider if gemini else LocalVectors(self.cfg.embedding_dimension)).documents([text_by_key[k] for k in batch])
                array = np.asarray(values, dtype="float32")
                if array.shape != (len(batch), self.cfg.embedding_dimension) or not np.isfinite(array).all():
                    raise ValueError("Embedding dimensions/values do not match index configuration.")
                for key, vector in zip(batch, values):
                    vectors[key] = vector
                    db.execute("INSERT OR REPLACE INTO embeddings VALUES (?,?)", (key, json.dumps(vector)))
                db.commit()
                self.progress("embedding", embedded=min(offset + len(batch), len(missing)), to_embed=len(missing), cached=len(keys)-len(missing))
                if offset + len(batch) < len(missing):
                    if gemini:
                        time.sleep(self.cfg.embedding_pause)
            # Bound cache growth across imports; retain current keys plus recent spare capacity.
            db.execute("DELETE FROM embeddings WHERE rowid NOT IN (SELECT rowid FROM embeddings ORDER BY rowid DESC LIMIT ?)", (self.cfg.max_chunks * 3,))
        return np.asarray([vectors[k] for k in keys], dtype="float32")

    def build(self, repo, branch, gemini=False):
        directory = None
        try:
            self.progress("resolving", repo=repo, error=None, included=0, skipped=0)
            sha, ref, files, commits, skipped = fetch_repository(repo, branch, self.cfg, self.progress)
            old = self.active[0] if self.active and self.active[0]["repo"] == repo else None
            if old and old["revision"] == sha and old.get("gemini_embeddings", False) == gemini:
                self.progress("complete", message="Already up to date.")
                return
            self.progress("parsing")
            chunks, included = [], 0
            for path, text in sorted(files.items()):
                parsed = chunk_file(repo, sha, path, text, self.cfg)
                if parsed:
                    included += 1
                else:
                    skipped += 1
                chunks.extend(parsed)
                if len(chunks) + len(commits) > self.cfg.max_chunks:
                    raise ValueError("Chunk limit exceeded. Choose a smaller repository or raise MAX_CHUNKS.")
            chunks.extend(commits)
            if not chunks:
                raise ValueError("No supported text files or commits found.")
            self.progress("embedding", chunks=len(chunks), included=included, skipped=skipped)
            vectors = self.vectors(chunks, gemini)
            faiss.normalize_L2(vectors)
            index = faiss.IndexFlatIP(self.cfg.embedding_dimension)
            index.add(vectors)
            hashes = {p: digest(t) for p, t in files.items()}
            meta = {"repo": repo, "branch": ref, "revision": sha, "files": included, "skipped": skipped,
                    "chunk_count": len(chunks), "indexed_at": datetime.now(timezone.utc).isoformat(),
                    "file_hashes": hashes, "changes": changes(old["file_hashes"] if old else {}, hashes),
                    "compatibility": self.cfg.compatibility(gemini), "gemini_embeddings": gemini}
            self.progress("saving")
            directory = self.root / ("index-" + uuid.uuid4().hex)
            directory.mkdir()
            faiss.write_index(index, str(directory / "vectors.faiss"))
            atomic_json(directory / "metadata.json", {**meta, "chunks": [c.dict() for c in chunks]})
            with self.lock:
                atomic_json(self.root / "active.json", {"name": directory.name})
                self.active = (meta, chunks, index)
                self.notice = ""
            for other in self.root.glob("index-*"):
                if other != directory and other.is_dir():
                    shutil.rmtree(other)
            self.progress("complete", message="Repository ready.")
        except Exception as exc:
            from .providers import ProviderError
            logging.getLogger(__name__).exception("Repository import failed for %s", repo)
            error = import_error(exc) or (str(exc) if isinstance(exc, (ValueError, ProviderError)) else "Import failed unexpectedly. Check the server logs for details, then retry.")
            self.progress("failed", error=error, message=None)
        finally:
            self.job_lock.release()

    def start(self, repo, branch, gemini=False):
        if not self.job_lock.acquire(blocking=False):
            raise ValueError("An indexing job is already running.")
        with self.lock:
            self.job = {"stage": "queued", "repo": repo, "included": 0, "skipped": 0, "embedded": 0, "cached": 0, "to_embed": 0}
        self.progress("queued")
        threading.Thread(target=self.build, args=(repo, branch, gemini), daemon=True).start()

    def clear(self):
        if not self.job_lock.acquire(blocking=False):
            raise ValueError("Wait for indexing to finish before clearing.")
        try:
            with self.lock:
                self.active = None
                (self.root / "active.json").unlink(missing_ok=True)
                for directory in self.root.glob("index-*"):
                    if directory.is_dir():
                        shutil.rmtree(directory)
                with self.db() as db:
                    db.execute("DELETE FROM embeddings")
                    db.execute("DELETE FROM chats")
                self.notice = "Index and chat history cleared."
                self.job = {"stage": "idle"}
                atomic_json(self.root / "job.json", self.job)
        finally:
            self.job_lock.release()

    def history(self, repo, revision):
        with self.db() as db:
            rows = db.execute("SELECT question,response FROM chats WHERE repo=? AND revision=? ORDER BY id DESC LIMIT 12", (repo, revision)).fetchall()
        return [{"question": q, **json.loads(a)} for q, a in reversed(rows)]

    def save_chat(self, meta, question, answer):
        with self.db() as db:
            db.execute("INSERT INTO chats(repo,revision,question,response) VALUES (?,?,?,?)", (meta["repo"], meta["revision"], question, json.dumps(answer)))
            db.execute("DELETE FROM chats WHERE id NOT IN (SELECT id FROM chats ORDER BY id DESC LIMIT 24)")
