import os
import json
import faiss
import numpy as np
from typing import Dict, Any, List, Tuple, Optional


class FaissVectorStore:
    """
    Stores vectors in FAISS + metadata in meta.jsonl (one JSON per vector).
    Persistent across app runs.
    """

    def __init__(self, store_dir: str, dim: int):
        self.store_dir = store_dir
        self.dim = dim

        os.makedirs(self.store_dir, exist_ok=True)

        self.index_path = os.path.join(self.store_dir, "index.faiss")
        self.meta_path = os.path.join(self.store_dir, "meta.jsonl")

        self.index = self._load_or_create_index()
        self._meta_cache: Optional[List[Dict[str, Any]]] = None
        self._meta_count_cache: int = 0

    # ================= INDEX =================
    def _load_or_create_index(self):
        if os.path.exists(self.index_path):
            return faiss.read_index(self.index_path)

        # Inner Product works as cosine similarity when embeddings normalized
        return faiss.IndexFlatIP(self.dim)

    # ================= METADATA =================
    def _load_meta(self) -> List[Dict[str, Any]]:
        """
        Load meta.jsonl into memory (cached).
        """
        if not os.path.exists(self.meta_path):
            self._meta_cache = []
            self._meta_count_cache = 0
            return self._meta_cache

        with open(self.meta_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # reload only if file changed
        if self._meta_cache is None or len(lines) != self._meta_count_cache:
            meta = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                meta.append(json.loads(line))

            self._meta_cache = meta
            self._meta_count_cache = len(meta)

        return self._meta_cache

    # ================= ADD =================
    def add(self, vectors: np.ndarray, metadatas: List[Dict[str, Any]]) -> int:
        if vectors is None or len(vectors) == 0:
            return 0

        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)

        if vectors.shape[1] != self.dim:
            raise ValueError(f"Vector dim mismatch. Expected {self.dim}, got {vectors.shape[1]}")

        if len(metadatas) != vectors.shape[0]:
            raise ValueError("metadatas length must match vectors count")

        # add vectors
        self.index.add(vectors)

        # append metadata
        with open(self.meta_path, "a", encoding="utf-8") as f:
            for m in metadatas:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

        self.save()

        # invalidate cache
        self._meta_cache = None
        self._meta_count_cache = 0

        return vectors.shape[0]

    # ================= SEARCH (WITH DOC FILTER) =================
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        filter_meta: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Search vectors with optional metadata filtering.
        filter_meta example: {"stored_name": active_doc}
        """

        if self.index.ntotal == 0:
            return []

        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32)

        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        # retrieve more first (so filtering still returns k)
        k_raw = min(max(k * 10, 50), self.index.ntotal)

        scores, ids = self.index.search(query_vector, k_raw)
        meta = self._load_meta()

        results: List[Tuple[float, Dict[str, Any]]] = []

        for score, idx in zip(scores[0], ids[0]):
            if idx == -1 or idx < 0 or idx >= len(meta):
                continue

            m = meta[idx]

            # 🔎 metadata filtering (active document)
            if filter_meta:
                match = True
                for key, val in filter_meta.items():
                    if m.get(key) != val:
                        match = False
                        break
                if not match:
                    continue

            results.append((float(score), m))

            if len(results) >= k:
                break

        return results

    # ================= SAVE =================
    def save(self):
        faiss.write_index(self.index, self.index_path)

    # ================= COUNT =================
    def count(self) -> int:
        return self.index.ntotal