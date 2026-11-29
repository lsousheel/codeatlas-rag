"""Bounded GitHub REST/tar ingestion. No checkout or imported code execution.

Using a streamed archive rather than git clone makes download limits enforceable;
symlinks, hardlinks and submodules are never extracted, and LFS stays as pointers.
"""
import io
import re
import tarfile
import time
from pathlib import PurePosixPath
from urllib.parse import urlsplit, quote
import httpx
from .models import Chunk, digest


SKIP = {".git", "node_modules", "vendor", "venv", ".venv", "dist", "build", "coverage",
        "__pycache__", ".next", "target", ".idea", ".vscode", "secrets", "fixtures"}
EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".md", ".mdx", ".rst",
              ".txt", ".go", ".rs", ".c", ".h", ".cpp", ".cs", ".rb", ".php", ".sh",
              ".yaml", ".yml", ".toml", ".json", ".css", ".html", ".sql"}


def import_error(exc):
    """Actionable diagnostics without exposing response bodies or credentials."""
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        status = response.status_code
        if status == 429 or (status == 403 and response.headers.get("x-ratelimit-remaining") == "0"):
            return "GitHub's request rate limit was reached. Wait for the limit to reset, then retry the import."
        if status == 404:
            if "/commits/" in exc.request.url.path:
                return "GitHub could not find that branch or revision. Check the branch, or leave it blank to use the default."
            return "GitHub could not find this public repository. Check the full repository URL and make sure it is public."
        if status in {401, 403}:
            return "GitHub denied access to this repository. Make sure it is public, then retry later."
        if status >= 500:
            return "GitHub is temporarily unavailable. Retry the import shortly."
        return f"GitHub returned HTTP {status} during import. Check the repository and branch, then retry."
    if isinstance(exc, httpx.TimeoutException):
        return "The GitHub download timed out. Retry the import or choose a smaller repository."
    if isinstance(exc, httpx.RequestError):
        return "Could not connect to GitHub. Check the server's network connection and retry the import."
    if isinstance(exc, tarfile.TarError):
        return "GitHub returned an unreadable repository archive. Retry the import."
    return None


def repository_id(url):
    p = urlsplit(url.strip())
    if p.scheme != "https" or p.netloc.lower() != "github.com" or p.query or p.fragment:
        raise ValueError("Use an HTTPS github.com/owner/repository URL without query or fragment.")
    match = re.fullmatch(r"/([A-Za-z0-9][A-Za-z0-9-]{0,38})/([A-Za-z0-9_.-]{1,100})/?", p.path)
    if not match:
        raise ValueError("Expected https://github.com/owner/repository.")
    owner, repo = match.groups()
    repo = repo.removesuffix(".git")
    if not repo or repo in {".", ".."}:
        raise ValueError("Invalid repository name.")
    return f"{owner}/{repo}"


def allowed_path(path):
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or "\\" in path or ":" in path:
        return False
    lower = [s.lower() for s in p.parts]
    name = p.name.lower()
    return (not any(s in SKIP or s.startswith(".env") for s in lower)
            and not any(s in name for s in ("secret", "credential", "private", "lock", ".min.", ".generated."))
            and not name.startswith(("id_rsa", "id_ed25519"))
            and (p.suffix.lower() in EXTENSIONS or name in {"readme", "license", "licence", "changelog", "contributing", "makefile", "dockerfile"}))


def read_archive(archive, cfg, progress):
    files, skipped, total, expanded, entries = {}, 0, 0, 0, 0
    with tarfile.open(fileobj=archive, mode="r|gz") as tar:
        for member in tar:
            entries += 1
            expanded += member.size
            if expanded > cfg.max_archive_bytes or entries > 10000:
                raise ValueError("Archive expansion limit exceeded. Choose a smaller repository.")
            parts = PurePosixPath(member.name).parts
            path = "/".join(parts[1:])
            if not member.isfile() or not allowed_path(path) or member.size > cfg.max_file_bytes:
                skipped += 1
                continue
            raw = tar.extractfile(member).read(cfg.max_file_bytes + 1)
            if b"\x00" in raw or b"-----BEGIN " in raw or raw.startswith(b"version https://git-lfs"):
                skipped += 1
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                skipped += 1
                continue
            if len(files) >= cfg.max_files or total + len(raw) > cfg.max_text_bytes:
                raise ValueError("Source file/text limit exceeded. Choose a smaller repository or adjust limits.")
            files[path] = text
            total += len(raw)
            progress("reading", included=len(files), skipped=skipped)
    return files, skipped


def fetch_repository(repo, branch, cfg, progress):
    if branch and (len(branch) > 200 or any(ord(c) < 32 for c in branch)):
        raise ValueError("Invalid branch.")
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "CodeAtlas-personal-RAG"}
    with httpx.Client(timeout=30, headers=headers, follow_redirects=False) as client:
        base = f"https://api.github.com/repos/{repo}"
        info = client.get(base)
        info.raise_for_status()
        ref = branch or info.json()["default_branch"]
        revision = client.get(f"{base}/commits/{quote(ref, safe='')}")
        revision.raise_for_status()
        sha = revision.json()["sha"]
        if not re.fullmatch("[0-9a-f]{40}", sha):
            raise ValueError("GitHub returned an invalid revision.")
        progress("downloading", revision=sha)
        # Fixed host + validated repo + verified SHA: no arbitrary URL fetching.
        archive = io.BytesIO()
        started = time.monotonic()
        with client.stream("GET", f"https://codeload.github.com/{repo}/tar.gz/{sha}") as response:
            response.raise_for_status()
            for block in response.iter_bytes(65536):
                if archive.tell() + len(block) > cfg.max_download_bytes or time.monotonic() - started > 90:
                    raise ValueError("Download size/time limit exceeded.")
                archive.write(block)
        archive.seek(0)
        files, skipped = read_archive(archive, cfg, progress)
        archive.close()
        commits = client.get(f"{base}/commits", params={"sha": sha, "per_page": min(cfg.history_depth, 100)})
        commits.raise_for_status()
        records = []
        for item in commits.json()[:cfg.history_depth]:
            message = item["commit"]["message"][:cfg.chunk_chars]
            records.append(Chunk(digest(item["sha"]), repo, sha, "", "text", "commit", "",
                                 None, None, message, digest(message), commit=item["sha"]))
        return sha, ref, files, records, skipped


def changes(old, new):
    added, deleted = set(new) - set(old), set(old) - set(new)
    renamed = []
    for before in sorted(deleted.copy()):
        after = next((p for p in sorted(added) if new[p] == old[before]), None)
        if after:
            renamed.append({"from": before, "to": after})
            added.remove(after)
            deleted.remove(before)
    return {"added": sorted(added), "deleted": sorted(deleted), "renamed": renamed,
            "modified": sorted(p for p in set(old) & set(new) if old[p] != new[p])}
