"""Vector search engine supporting FAISS IndexFlatIP with automatic NumPy fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from shopsight.metrics import l2_normalize

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None


class VectorSearchEngine:
    """In-memory and serializable cosine-similarity search engine with metadata filtering."""

    def __init__(self) -> None:
        self.embeddings: np.ndarray | None = None
        self.metadata: pd.DataFrame | None = None
        self.index = None
        self.backend: str = "faiss" if faiss is not None else "numpy"

    def build(self, embeddings: np.ndarray, metadata_df: pd.DataFrame) -> "VectorSearchEngine":
        """Build the search index from embeddings and aligned product metadata."""
        normed = np.ascontiguousarray(l2_normalize(embeddings), dtype=np.float32)
        if normed.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got shape {normed.shape}.")
        if len(metadata_df) != normed.shape[0]:
            raise ValueError(
                f"Metadata row count ({len(metadata_df)}) does not match embeddings ({normed.shape[0]})."
            )

        self.embeddings = normed
        self.metadata = metadata_df.reset_index(drop=True).copy()

        if faiss is not None:
            index = faiss.IndexFlatIP(normed.shape[1])
            index.add(normed)
            self.index = index
            self.backend = "faiss"
        else:
            self.index = None
            self.backend = "numpy"
        return self

    def _matches_filters(self, row: pd.Series, filters: Mapping[str, object] | None) -> bool:
        if not filters:
            return True
        for col, expected in filters.items():
            if expected is None or expected == "":
                continue
            if col not in row:
                return False
            if str(row[col]).strip().lower() != str(expected).strip().lower():
                return False
        return True

    def search(
        self,
        query_emb: np.ndarray,
        top_k: int = 10,
        filters: Mapping[str, object] | None = None,
    ) -> list[dict[str, object]]:
        """Return top-k nearest items as dicts including similarity score and metadata."""
        if self.embeddings is None or self.metadata is None:
            raise RuntimeError("Index is not built yet. Call build() or load() first.")
        if top_k <= 0:
            return []

        q = np.ascontiguousarray(l2_normalize(np.asarray(query_emb).reshape(1, -1)), dtype=np.float32)
        n = self.embeddings.shape[0]
        candidate_k = n if filters else min(top_k, n)

        if self.index is not None and self.backend == "faiss":
            scores, indices = self.index.search(q, candidate_k)
            score_row = scores[0]
            idx_row = indices[0]
        else:
            sims = (q @ self.embeddings.T)[0]
            order = np.argsort(-sims)[:candidate_k]
            idx_row = order
            score_row = sims[order]

        results: list[dict[str, object]] = []
        for idx, score in zip(idx_row, score_row):
            if idx < 0:
                continue
            row = self.metadata.iloc[int(idx)]
            if not self._matches_filters(row, filters):
                continue
            item = row.to_dict()
            item["score"] = round(float(score), 6)
            item["rank"] = len(results) + 1
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def hybrid_search(
        self,
        image_emb: np.ndarray,
        text_emb: np.ndarray,
        alpha: float = 0.6,
        top_k: int = 10,
        filters: Mapping[str, object] | None = None,
    ) -> list[dict[str, object]]:
        """Search using weighted normalized fusion: alpha * image + (1 - alpha) * text."""
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
        img_n = l2_normalize(np.asarray(image_emb).reshape(-1))
        txt_n = l2_normalize(np.asarray(text_emb).reshape(-1))
        fused = l2_normalize(alpha * img_n + (1.0 - alpha) * txt_n)
        return self.search(fused, top_k=top_k, filters=filters)

    def save(self, out_dir: str | Path) -> None:
        """Persist embeddings, metadata, and optional FAISS index to out_dir."""
        if self.embeddings is None or self.metadata is None:
            raise RuntimeError("Nothing to save; build() or load() the engine first.")
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self.embeddings)
        self.metadata.to_csv(target / "metadata.csv", index=False)
        if self.index is not None and faiss is not None:
            faiss.write_index(self.index, str(target / "faiss.index"))

    @classmethod
    def load(cls, out_dir: str | Path) -> "VectorSearchEngine":
        """Load a previously saved VectorSearchEngine from out_dir."""
        target = Path(out_dir)
        embeddings = np.load(target / "embeddings.npy")
        metadata = pd.read_csv(target / "metadata.csv", dtype={"id": str})
        engine = cls()
        faiss_path = target / "faiss.index"
        if faiss is not None and faiss_path.exists():
            engine.embeddings = np.ascontiguousarray(l2_normalize(embeddings), dtype=np.float32)
            engine.metadata = metadata.reset_index(drop=True)
            engine.index = faiss.read_index(str(faiss_path))
            engine.backend = "faiss"
        else:
            engine.build(embeddings, metadata)
        return engine
