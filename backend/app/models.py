from dataclasses import dataclass, asdict
import hashlib


@dataclass
class Chunk:
    id: str
    repo: str
    revision: str
    path: str
    language: str
    document_type: str
    symbol: str
    start_line: int | None
    end_line: int | None
    text: str
    content_hash: str
    commit: str | None = None
    previous: str | None = None
    next: str | None = None
    parsing: str = "lines"

    def dict(self):
        return asdict(self)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()
