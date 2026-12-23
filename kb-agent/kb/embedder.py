import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    name: str
    calls: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbedder:
    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768,
                 batch_size: int = 50):
        from google import genai
        from google.genai import types

        self._types = types
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.name = f"{model}:{dim}"
        self.calls = 0
        self._client = genai.Client(
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
            )
        )

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            self.calls += 1
            response = self._client.models.embed_content(
                model=self.model,
                contents=texts[i:i + self.batch_size],
                config=self._types.EmbedContentConfig(
                    task_type=task, output_dimensionality=self.dim),
            )
            vectors += [_normalize(list(e.values)) for e in response.embeddings]
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i:i + 3].encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)


class Gemini2Embedder(GeminiEmbedder):
    def __init__(self, model: str = "gemini-embedding-2", dim: int = 768):
        super().__init__(model, dim, batch_size=1)

    @staticmethod
    def format_query(text: str) -> str:
        return f"task: search result | query: {text}"

    @staticmethod
    def format_document(text: str) -> str:
        return f"title: none | text: {text}"

    def _embed_plain(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            self.calls += 1
            response = self._client.models.embed_content(
                model=self.model,
                contents=text,
                config=self._types.EmbedContentConfig(output_dimensionality=self.dim),
            )
            vectors.append(_normalize(list(response.embeddings[0].values)))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_plain([self.format_document(t) for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed_plain([self.format_query(text)])[0]


class MiniLMEmbedder:
    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._ef = DefaultEmbeddingFunction()
        self.name = "all-MiniLM-L6-v2:384"
        self.calls = 0

    def _embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_normalize([float(x) for x in v]) for v in self._ef(texts)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]
