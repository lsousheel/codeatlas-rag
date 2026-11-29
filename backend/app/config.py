from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768
    public_access: bool = False
    app_password: str = ""
    session_secret: str = ""
    production: bool = False
    public_origin: str = "http://localhost:8000"
    dev_origins: str = "http://localhost:5173"
    update_secret: str = ""
    data_dir: Path = Path("data")
    max_download_bytes: int = 20_000_000
    max_archive_bytes: int = 60_000_000
    max_files: int = 400
    max_file_bytes: int = 150_000
    max_text_bytes: int = 2_000_000
    max_chunks: int = 10000
    chunk_chars: int = 2400
    history_depth: int = 20
    embedding_batch: int = 8
    embedding_pause: float = 2.0
    context_chars: int = 16000
    max_output_tokens: int = 1800
    session_hours: int = 12

    def compatibility(self, gemini=False):
        if gemini:
            return {"model": self.embedding_model, "dimension": self.embedding_dimension,
                    "document_task": "RETRIEVAL_DOCUMENT", "query_task": "RETRIEVAL_QUERY",
                    "chunking": "tree-lines-v1", "chunk_chars": self.chunk_chars}
        return {"model": "local-hash-v1", "dimension": self.embedding_dimension,
                "document_task": "local-text", "query_task": "local-text",
                "chunking": "tree-lines-v1", "chunk_chars": self.chunk_chars}
