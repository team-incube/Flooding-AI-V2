"""Hybrid search: cosine + BM25 candidate lists fused with reciprocal rank fusion."""

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import embed_client
from .loader import IndexLoadError

RRF_K = 60
CANDIDATE_FACTOR = 4
_WORD = re.compile(r"\w+")
_HANGUL = re.compile("[\uac00-\ud7a3\u3131-\u318e]")


def tokenize(text: str) -> list:
    out = []
    for tok in _WORD.findall(text.lower()):
        out.append(tok)
        if _HANGUL.search(tok):
            out.extend(tok[i : i + 2] for i in range(len(tok) - 1))
    return out


class BM25:
    def __init__(self, texts: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        counts = [Counter(tokenize(t)) for t in texts]
        self.len = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(texts) else 0.0
        self.postings = self._postings(counts)
        n = len(texts)
        self.idf = {
            t: math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            for t, (ids, _) in self.postings.items()
        }

    @staticmethod
    def _postings(counts: list) -> dict:
        """token -> (chunk ids int32, term frequencies float32)."""
        lists = {}
        for i, c in enumerate(counts):
            for tok, f in c.items():
                ids, tf = lists.setdefault(tok, ([], []))
                ids.append(i)
                tf.append(f)
        return {
            t: (np.array(ids, dtype=np.int32), np.array(tf, dtype=np.float32))
            for t, (ids, tf) in lists.items()
        }

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.len), dtype=np.float32)
        norm = 1 - self.b + self.b * self.len / (self.avg or 1.0)
        for tok in set(tokenize(query)):
            if tok not in self.postings:
                continue
            ids, tf = self.postings[tok]
            out[ids] += self.idf[tok] * tf * (self.k1 + 1) / (tf + self.k1 * norm[ids])
        return out


def _cosine(matrix: np.ndarray, q: np.ndarray, block: int = 8192) -> np.ndarray:
    """matrix is float16; upcast one block at a time to bound peak memory."""
    sims = np.empty(matrix.shape[0], dtype=np.float32)
    for i in range(0, matrix.shape[0], block):
        sims[i : i + block] = matrix[i : i + block].astype(np.float32) @ q
    return sims


@dataclass
class Hit:
    doc_slug: str
    chunk_i: int
    record_id: str
    score: float
    rrf: float


def query_group(doc) -> tuple:
    """Documents in one group share a query embedding."""
    mode = doc.manifest["embedding_mode"]
    return (mode, doc.manifest.get("embedding_model"), doc.config.get("query_task", ""))


def query_vectors(docs: list, question: str) -> dict:
    """docs: [Doc]. One query embedding per group, for routing and search alike."""
    out = {}
    for doc in docs:
        group = query_group(doc)
        if group not in out:
            out[group] = embed_client.embed(
                [question], group[0], doc.config, doc.manifest, query=True
            )[0]
    return out


def search(docs: list, question: str, top_k: int, queries: dict | None = None) -> list:
    """docs: [(Doc, Index, BM25)]. `queries` from query_vectors(); a missing group is embedded
    here, only once its index is ready and non-empty."""
    limit = top_k * CANDIDATE_FACTOR
    queries = dict(queries or {})
    fused = {}
    cosine = {}
    for doc, index, bm25 in docs:
        matrix = index.matrix
        if matrix is None:
            raise IndexLoadError(f"{doc.slug}: index is not ready")
        if matrix.shape[0] == 0:
            continue
        group = query_group(doc)
        if group not in queries:
            queries.update(query_vectors([doc], question))
        q = queries[group]
        if matrix.shape[1] != q.shape[0]:
            raise IndexLoadError(
                f"{doc.slug}: index dim {matrix.shape[1]} != query dim {q.shape[0]}"
                " (rebuild the cache or check EMBED_MODEL)"
            )
        sims = _cosine(matrix, q)
        bm = bm25.scores(question)
        dense = np.argsort(-sims, kind="stable")[:limit]
        sparse = [i for i in np.argsort(-bm, kind="stable")[:limit] if bm[i] > 0]
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking, start=1):
                key = (doc.slug, int(i))
                fused[key] = fused.get(key, 0.0) + 1 / (RRF_K + rank)
        for i in dense:
            cosine[(doc.slug, int(i))] = float(sims[i])
    by_slug = {d.slug: d for d, _, _ in docs}
    ordered = sorted(fused, key=fused.get, reverse=True)[:top_k]
    return [
        Hit(
            slug,
            i,
            by_slug[slug].chunks[i]["record_id"],
            cosine.get((slug, i), 0.0),
            fused[(slug, i)],
        )
        for slug, i in ordered
    ]
