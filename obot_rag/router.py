"""Chat endpoints over the generated documents and bots. Indexes load when this is imported."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import embed_client, generator, llm, query_router, sql_agent, store
from .loader import IndexLoadError, load_bots, load_docs
from .retriever import BM25, query_vectors, search

_BASE = Path(__file__).parent

DOCS = load_docs(_BASE)
BOTS = load_bots(_BASE)
for _bot in BOTS.values():
    _missing = [s for s in _bot.documents if s not in DOCS]
    if _missing or not _bot.documents:
        raise IndexLoadError(
            f"bots/{_bot.slug}.md: unknown documents {', '.join(_missing) or '(none listed)'}"
        )
INDEXES = {slug: store.open_index(doc) for slug, doc in DOCS.items()}
BM25S = {slug: BM25([c["text"] for c in doc.chunks]) for slug, doc in DOCS.items()}
# shortcut: each bot database copies its documents' records (memory grows with bots);
# upgrade to one shared connection with a per-bot table allowlist if memory matters.
DBS = {("rag", slug): sql_agent.Database([doc]) for slug, doc in DOCS.items()}
DBS.update(
    {("bot", s): sql_agent.Database([DOCS[d] for d in b.documents]) for s, b in BOTS.items()}
)

router = APIRouter()


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=1000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    top_k: int | None = Field(default=None, ge=1, le=20)


def _require_ready(docs: list) -> None:
    for doc in docs:
        index = INDEXES[doc.slug]
        if index.ready.is_set():
            continue
        if index.missing_config:  # an unset variable needs a restart, not a retry
            raise HTTPException(503, index.error)
        wait = store.retry_in(index)
        if wait:  # index.error is logged by the build; the client only gets the wait
            raise HTTPException(503, f"obot index build failed; retrying in {wait}s")
        store.ensure_building(index, doc)
        raise HTTPException(503, "obot index is warming up")


def _sources(hits: list) -> list:
    return [
        {
            "document": DOCS[h.doc_slug].config.get("document"),
            "record_id": h.record_id,
            "score": h.score,
        }
        for h in hits
    ]


def _row_sources(docs: list, rows: list) -> list:
    """Records an SQL answer read, by `_id`; a bot's rows can't be tied to one document."""
    if len(docs) != 1:
        return []
    ids = dict.fromkeys(str(r["_id"]) for r in rows if r.get("_id") is not None)
    document = docs[0].config.get("document")
    return [{"document": document, "record_id": i, "score": None} for i in ids]


def _aggregate(model, key: tuple, docs: list, system: str, message: str, history: list):
    """SQL-backed answer, or None so the caller falls back to search."""
    result = sql_agent.query(model, message, DBS[key])  # returns None on SQLError
    if result is None:
        return None
    sql, rows = result
    text = generator.sql_answer(model, system, message, sql, rows, history)
    return {"answer": text, "sources": _row_sources(docs, rows)}


def _chat(key: tuple, docs: list, system: str, req: ChatRequest) -> dict:
    _require_ready(docs)
    try:
        model = llm.create(docs[0].config)  # bots use the first listed document's config
    except llm.LLMError as e:
        raise HTTPException(503, str(e)) from None
    history = [t.model_dump() for t in req.history]
    try:
        try:  # reused by routing and search; without it routing asks the LLM, as before
            queries = query_vectors(docs, req.message)
        except embed_client.EmbeddingError:
            queries = None  # aggregate answers need no embedding; search retries and reports it
        if query_router.route(model, req.message, docs, queries) == "aggregate":
            answer = _aggregate(model, key, docs, system, req.message, history)
            if answer is not None:
                return answer
        top_k = req.top_k or max(d.config["default_top_k"] for d in docs)
        trio = [(d, INDEXES[d.slug], BM25S[d.slug]) for d in docs]
        hits = search(trio, req.message, top_k, queries)
        text = generator.answer(model, system, req.message, hits, DOCS, history)
    except llm.LLMBusy:  # e.g. OBot's shared model is full: tell the caller to retry
        raise HTTPException(503, "answer LLM is busy", headers={"Retry-After": "5"}) from None
    except llm.LLMError:
        raise HTTPException(502, "answer LLM request failed") from None
    except embed_client.MissingEmbeddingConfig as e:  # names the variable, never its value
        raise HTTPException(503, str(e)) from None
    except embed_client.EmbeddingError:
        raise HTTPException(502, "embedding request failed") from None
    except IndexLoadError as e:  # query dim differs from the index (messages are key-free)
        raise HTTPException(503, str(e)) from None
    return {"answer": text, "sources": _sources(hits)}


@router.post("/obot/rag/{doc_slug}/chat")
def rag_chat(doc_slug: str, req: ChatRequest) -> dict:
    doc = DOCS.get(doc_slug)
    if doc is None:
        raise HTTPException(404, "unknown document")
    return _chat(("rag", doc_slug), [doc], doc.prompt, req)


@router.post("/obot/bots/{bot_slug}/chat")
def bot_chat(bot_slug: str, req: ChatRequest) -> dict:
    bot = BOTS.get(bot_slug)
    if bot is None:
        raise HTTPException(404, "unknown bot")
    docs = [DOCS[s] for s in bot.documents]
    return _chat(("bot", bot_slug), docs, bot.system_prompt, req)


@router.get("/obot/health")
def health() -> dict:
    modes = {d.manifest["embedding_mode"] for d in DOCS.values()}
    return {
        "status": "ok",
        "embedding_key": bool(modes) and all(embed_client.embedding_key_set(m) for m in modes),
        "llm": llm.provider_name(),
        "rags": sorted(DOCS),
        "bots": sorted(BOTS),
    }
