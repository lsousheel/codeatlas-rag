import hashlib
import numpy as np
import pytest
from langchain_core.runnables import RunnableLambda
from app.config import Settings
from app.generation import Answer


class FakeProvider:
    calls = 0
    def require_key(self):
        pass

    def vector(self, text):
        # Stable offline vectors, not a production embedding fallback.
        raw = hashlib.sha256(text.encode()).digest()
        return (np.frombuffer(raw[:16], dtype=np.uint8).astype(float) / 255).tolist()

    def documents(self, texts):
        self.calls += len(texts)
        return [self.vector(t) for t in texts]

    def query(self, text):
        return self.vector(text)

    def model(self):
        class Model:
            def with_structured_output(self, schema):
                return RunnableLambda(lambda prompt: Answer(explanation="The implementation is shown in [S1].", source_ids=["S1"]))
        return Model()


@pytest.fixture
def cfg(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, embedding_dimension=16, embedding_pause=0)


@pytest.fixture
def provider():
    return FakeProvider()
