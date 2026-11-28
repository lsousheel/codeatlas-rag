import time
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from google import genai
from google.genai import types


class ProviderError(Exception):
    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


def safe_call(fn):
    for attempt in range(3):
        try:
            return fn()
        except ProviderError:
            raise
        except Exception as exc:
            # Never return provider exception text: it can contain URLs/credentials.
            message = str(exc).lower()
            if "429" in message or "quota" in message or "resource_exhausted" in message:
                raise ProviderError("Gemini quota exhausted. Wait for your quota reset, then retry; cached embeddings are retained.", 429) from None
            if any(s in message for s in ("401", "403", "api key", "permission")):
                raise ProviderError("Gemini credentials were rejected. Check the server API key.") from None
            if "404" in message or "not found" in message:
                raise ProviderError("Configured Gemini model is unavailable. Check model IDs; no fallback was used.") from None
            if attempt == 2:
                raise ProviderError("Gemini request failed or timed out. Please retry later.") from None
            time.sleep(2 ** attempt)


class Gemini:
    def __init__(self, cfg):
        self.cfg = cfg
        self._embeddings = None

    def require_key(self):
        if not self.cfg.gemini_api_key:
            raise ProviderError("Set GEMINI_API_KEY in the server environment before indexing or chatting.")

    def embeddings(self):
        self.require_key()
        if self._embeddings is None:
            integration = GoogleGenerativeAIEmbeddings(model=self.cfg.embedding_model,
                google_api_key=self.cfg.gemini_api_key, output_dimensionality=self.cfg.embedding_dimension,
                vertexai=False)
            # v4.5.2 declares request_options but does not forward it to the SDK.
            # Supply a bounded SDK transport while retaining LangChain embedding methods.
            integration.client.close()
            integration.client = genai.Client(api_key=self.cfg.gemini_api_key, vertexai=False,
                http_options=types.HttpOptions(timeout=30000, retry_options=types.HttpRetryOptions(attempts=1)))
            self._embeddings = integration
        return self._embeddings

    def documents(self, texts):
        return safe_call(lambda: self.embeddings().embed_documents(texts, batch_size=self.cfg.embedding_batch))

    def query(self, text):
        return safe_call(lambda: self.embeddings().embed_query(text))

    def model(self):
        self.require_key()
        return ChatGoogleGenerativeAI(model=self.cfg.gemini_model, api_key=self.cfg.gemini_api_key,
            vertexai=False, max_tokens=self.cfg.max_output_tokens, timeout=40, max_retries=0)


class LocalVectors:
    """Deterministic bag-of-words hash vectors; not neural semantic embeddings."""
    def __init__(self, dimension):
        self.dimension = dimension

    def query(self, text):
        import hashlib
        import math
        from collections import Counter
        from .retrieval import tokens
        vector = [0.0] * self.dimension
        for term, count in Counter(tokens(text)).items():
            raw = hashlib.sha256(term.encode()).digest()
            index = int.from_bytes(raw[:4], "little") % self.dimension
            vector[index] += (1 if raw[4] & 1 else -1) * (1 + math.log(count))
        return vector

    def documents(self, texts):
        return [self.query(text) for text in texts]
