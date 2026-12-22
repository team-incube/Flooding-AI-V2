"""Classifies a question as `search` or `aggregate`: by embedding when it is clearly a search,
otherwise with the answer LLM."""

import json

import numpy as np

from . import embed_client
from .llm import LLMError, strip_code_fence
from .retriever import query_group

# measured on obot-embed with the sample FAQ (2026-12-21): aggregate questions scored at most
# +0.006, clear searches up to +0.20; 0.05 skips about 40% of searches with a 0.044 safety gap.
# shortcut: one dataset with hand-written examples, 20 questions; re-measure on Claude-drafted
# examples and when the embedding model changes
SKIP_MARGIN = 0.05
_KEYS = ("search_examples", "aggregate_examples")
# (doc slug, key) -> normalized example embeddings. Check-then-set from threadpool handlers: two
# first requests may both embed the examples, which is harmless
_example_cache = {}

SYSTEM_PROMPT = (
    "You classify questions about a dataset.\n"
    "- aggregate: counts, sums, averages, max/min, sorting, ranking, "
    "or full lists of records matching conditions.\n"
    "- search: anything else, such as finding or describing specific records.\n"
    'Reply with JSON only: {"route": "search"} or {"route": "aggregate"}.'
)


def _examples(docs: list, key: str) -> list:
    out = []
    for d in docs:
        out += [str(s) for s in (d.routing or {}).get(key) or []]
    return out


def _example_vectors(doc, key: str) -> np.ndarray | None:
    if (doc.slug, key) not in _example_cache:
        texts = [str(s) for s in (doc.routing or {}).get(key) or []]
        mode = doc.manifest["embedding_mode"]
        vecs = (
            embed_client.embed(texts, mode, doc.config, doc.manifest, query=True) if texts else None
        )
        _example_cache[(doc.slug, key)] = vecs
    return _example_cache[(doc.slug, key)]


def clearly_search(docs: list, queries: dict) -> bool:
    """The question is far closer to some search example than to every aggregate example."""
    best = dict.fromkeys(_KEYS, -1.0)
    try:
        for doc in docs:
            q = queries.get(query_group(doc))
            for key in _KEYS:
                v = _example_vectors(doc, key)
                if q is not None and v is not None and v.shape[1] == q.shape[0]:
                    best[key] = max(best[key], float((v @ q).max()))
    except embed_client.EmbeddingError:  # the LLM still decides
        return False
    search, aggregate = best.values()
    return search > -1 and aggregate > -1 and search - aggregate >= SKIP_MARGIN


def route(llm, question: str, docs: list, queries: dict | None = None) -> str:
    """Anything unreadable falls back to `search`."""
    if queries and clearly_search(docs, queries):
        return "search"
    shots = ""
    for label, key in (("search", "search_examples"), ("aggregate", "aggregate_examples")):
        shots += "".join(f"Example ({label}): {s}\n" for s in _examples(docs, key))
    system = f"{SYSTEM_PROMPT}\n\n{shots}".rstrip()
    try:
        reply = llm.chat(system, [{"role": "user", "content": question}], json_mode=True)
        value = json.loads(strip_code_fence(reply))["route"]
    except (LLMError, ValueError, TypeError, KeyError):
        return "search"
    return "aggregate" if value == "aggregate" else "search"
