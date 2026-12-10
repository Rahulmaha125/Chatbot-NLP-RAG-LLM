"""Dense-vector retrieval over the chatbot's question-and-answer dataset."""

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Protocol, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel(Protocol):
    def encode(
        self,
        sentences: List[str],
        *,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> object: ...


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@dataclass(frozen=True)
class RetrievedAnswer:
    index: int
    question: str
    answer: str
    intent: str
    score: float


class AnswerRetriever:
    def __init__(
        self,
        questions: Sequence[str],
        answers: Sequence[str],
        intents: Sequence[str],
        model_name: str,
        index_path: Path,
        model: Optional[EmbeddingModel] = None,
    ):
        if not (len(questions) == len(answers) == len(intents)):
            raise ValueError("Questions, answers, and intents must have equal lengths.")
        if not questions:
            raise ValueError("Cannot create a retriever from an empty dataset.")

        self.questions = list(questions)
        self.answers = list(answers)
        self.intents = list(intents)
        self.model_name = model_name
        self.index_path = Path(index_path)
        self.model: EmbeddingModel = (
            model if model is not None else _load_embedding_model(model_name)
        )
        self._fingerprint = self._make_fingerprint()
        self.embeddings = self._load_index()
        if self.embeddings is None:
            documents = [
                f"Question: {question}\nAnswer: {answer}"
                for question, answer in zip(self.questions, self.answers)
            ]
            self.embeddings = self._encode(documents)
            self._save_index()

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedAnswer]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        query_embedding = self._encode([query])[0]
        scores = self.embeddings @ query_embedding
        indices = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedAnswer(
                index=int(index),
                question=self.questions[index],
                answer=self.answers[index],
                intent=self.intents[index],
                score=float(np.clip(scores[index], -1.0, 1.0)),
            )
            for index in indices
        ]

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(
            self.model.encode(
                list(texts),
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding model returned an invalid vector shape.")
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned non-finite values.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embedding model returned a zero-length vector.")
        return vectors / norms

    def _make_fingerprint(self) -> str:
        content = "\n".join(
            f"{question}\t{answer}\t{intent}"
            for question, answer, intent in zip(
                self.questions, self.answers, self.intents
            )
        )
        return hashlib.sha256(
            f"{self.model_name}\n{content}".encode("utf-8")
        ).hexdigest()

    def _load_index(self) -> Optional[np.ndarray]:
        if not self.index_path.exists():
            return None

        with np.load(self.index_path, allow_pickle=False) as cached:
            fingerprint = str(cached["fingerprint"].item())
            embeddings = np.asarray(cached["embeddings"], dtype=np.float32)

        if fingerprint != self._fingerprint:
            return None
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.questions):
            return None
        if not np.isfinite(embeddings).all():
            raise ValueError(f"Vector index contains invalid values: {self.index_path}")
        return embeddings

    def _save_index(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.index_path,
            fingerprint=np.asarray(self._fingerprint),
            embeddings=self.embeddings,
        )
