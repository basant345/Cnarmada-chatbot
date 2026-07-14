"""
FAISS-backed vector store with:
  - cosine similarity search (vectors are L2-normalized, index is FlatIP)
  - JSON-persisted metadata (source filename + page + chunk text) aligned
    by row index with the FAISS index
  - a manifest of already-indexed files (name -> mtime+size+chunk_count)
    so `ingest.py` can add ONLY new/changed reports without rebuilding
    the whole index (incremental indexing)

At this corpus scale (tens to low hundreds of reports, tens of thousands
of chunks) a flat index is both simpler and fast enough — no need for
IVF/HNSW approximate indexes.
"""
import json
import os
import threading

import faiss
import numpy as np

from config import Config
from rag.embeddings import embedding_dim

_lock = threading.Lock()


class VectorStore:
    def __init__(self):
        os.makedirs(Config.INDEX_DIR, exist_ok=True)
        self.dim = embedding_dim()
        self.index = None
        self.metadata = []   # list aligned with FAISS row order
        self.manifest = {}   # filename -> {"mtime": float, "size": int, "chunk_count": int}
        self._load()

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _load(self):
        if os.path.exists(Config.FAISS_INDEX_PATH):
            self.index = faiss.read_index(Config.FAISS_INDEX_PATH)
        else:
            self.index = faiss.IndexFlatIP(self.dim)

        if os.path.exists(Config.METADATA_PATH):
            with open(Config.METADATA_PATH, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        if os.path.exists(Config.MANIFEST_PATH):
            with open(Config.MANIFEST_PATH, "r", encoding="utf-8") as f:
                self.manifest = json.load(f)

    def save(self):
        with _lock:
            faiss.write_index(self.index, Config.FAISS_INDEX_PATH)
            with open(Config.METADATA_PATH, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, ensure_ascii=False)
            with open(Config.MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(self.manifest, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def add(self, chunk_records, embeddings):
        """
        chunk_records: list of {"text", "source", "page"}
        embeddings: list of raw embedding vectors (same length)
        """
        if not chunk_records:
            return
        vecs = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vecs)
        with _lock:
            self.index.add(vecs)
            self.metadata.extend(chunk_records)

    def remove_source(self, filename):
        """
        Remove all chunks belonging to `filename`. FAISS FlatIP doesn't
        support deletion by id directly, so we rebuild the index from
        the filtered metadata. Fine at this corpus scale.
        """
        keep_idx = [i for i, m in enumerate(self.metadata) if m["source"] != filename]
        if len(keep_idx) == len(self.metadata):
            return  # nothing to remove

        if keep_idx:
            all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
            new_vecs = all_vecs[keep_idx]
            new_index = faiss.IndexFlatIP(self.dim)
            new_index.add(new_vecs)
        else:
            new_index = faiss.IndexFlatIP(self.dim)

        with _lock:
            self.index = new_index
            self.metadata = [self.metadata[i] for i in keep_idx]
            self.manifest.pop(filename, None)

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def search(self, query_vec, top_k=None):
        top_k = top_k or Config.TOP_K
        if self.index.ntotal == 0:
            return []
        vec = np.array([query_vec], dtype="float32")
        faiss.normalize_L2(vec)
        scores, idxs = self.index.search(vec, min(top_k, self.index.ntotal))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            record = dict(self.metadata[idx])
            record["score"] = float(score)
            results.append(record)
        return results

    def is_up_to_date(self, filename, mtime, size):
        entry = self.manifest.get(filename)
        return entry is not None and entry["mtime"] == mtime and entry["size"] == size

    def mark_indexed(self, filename, mtime, size, chunk_count):
        self.manifest[filename] = {"mtime": mtime, "size": size, "chunk_count": chunk_count}

    def list_indexed_sources(self):
        return sorted(self.manifest.keys())

    def total_chunks(self):
        return self.index.ntotal if self.index else 0


_store = None


def get_store():
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
