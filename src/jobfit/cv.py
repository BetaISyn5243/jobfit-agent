"""CV as numbered lines, plus the search behind the `search_cv` tool."""

import math

from langchain_core.embeddings import Embeddings

from .guard import content_tokens


def split_lines(cv_text: str) -> dict[int, str]:
    cleaned = (line.strip().lstrip("-*•").strip() for line in cv_text.splitlines())
    return dict(enumerate((line for line in cleaned if line), start=1))


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


class CVIndex:
    """Keyword overlap, plus cosine similarity when an embedding model is configured.

    A CV is under a few hundred lines, so an in-memory list beats a vector database.
    """

    def __init__(self, lines: dict[int, str], embeddings: Embeddings | None = None):
        self.lines = lines
        self.embeddings = embeddings
        self.vectors = (
            dict(zip(lines, embeddings.embed_documents(list(lines.values())), strict=True))
            if embeddings and lines
            else {}
        )

    def search(self, query: str, limit: int = 5) -> list[dict]:
        wanted = content_tokens(query)
        query_vector = self.embeddings.embed_query(query) if self.vectors else None
        scored = []
        for line_id, text in self.lines.items():
            score = len(wanted & content_tokens(text)) / len(wanted) if wanted else 0.0
            if query_vector:
                score += _cosine(query_vector, self.vectors[line_id])
            if score > 0:
                scored.append((score, line_id))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [{"line_id": i, "text": self.lines[i]} for _, i in scored[:limit]]
