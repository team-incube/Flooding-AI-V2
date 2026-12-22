"""Embedding matrices per document: verified shards (obot) or a local cache (user)."""

import hashlib
import io
import logging
import math
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import embed_client
from .loader import Doc, IndexLoadError

BATCH = 64
RETRY_BASE_S = 30  # first wait after a failed build; doubles per consecutive failure
RETRY_MAX_S = 600
clock = time.monotonic  # module attribute so tests can move time
log = logging.getLogger("obot_rag")


@dataclass
class Index:
    matrix: np.ndarray | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    missing_config: bool = False  # error is an unset variable: no retry until restart
    thread: threading.Thread | None = None
    cache_path: Path | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    failures: int = 0  # consecutive failed builds
    retry_at: float = 0.0  # clock() before which no rebuild starts
    partial: list = field(default_factory=list)  # embedded batches kept across retries


def _open_obot(doc: Doc) -> np.ndarray:
    m = doc.manifest
    parts = []
    for s in m.get("shards", []):
        path = doc.path / s["file"]
        try:
            data = path.read_bytes()
        except OSError:
            raise IndexLoadError(f"{s['file']}: cannot read shard") from None
        if hashlib.sha256(data).hexdigest() != s["sha256"]:
            raise IndexLoadError(f"{s['file']}: sha256 mismatch")
        try:
            arr = np.load(io.BytesIO(data), allow_pickle=False)
        except ValueError:
            raise IndexLoadError(f"{s['file']}: not a valid .npy file") from None
        if arr.ndim != 2 or arr.shape[1] != m["dim"] or arr.shape[0] != s["rows"]:
            raise IndexLoadError(f"{s['file']}: shape {arr.shape} does not match manifest")
        parts.append(arr)
    rows = sum(len(p) for p in parts)
    if rows != m["chunk_count"] or rows != len(doc.chunks):
        raise IndexLoadError(
            f"{doc.slug}/manifest.json: {rows} embedding rows, chunk_count {m['chunk_count']}"
        )
    if not parts:
        return np.zeros((0, 0), dtype=np.float16)
    return np.vstack(parts).astype(np.float16, copy=False)


def _cache_path(doc: Doc) -> Path:
    embed_client.require_vars("user")
    model = os.environ["EMBED_MODEL"]
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    base = Path(os.getenv("OBOT_CACHE_DIR", ".obot_cache"))
    return base / doc.slug / f"{doc.manifest['content_hash']}-{safe}.f16.npy"


def _read_cache(path: Path, doc: Doc) -> np.ndarray | None:
    try:
        arr = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != doc.manifest["chunk_count"]:
        return None
    return arr.astype(np.float16, copy=False)


def _embed_remaining(index: Index, doc: Doc) -> np.ndarray:
    """Embed the batches not yet in index.partial; earlier batches survive a failure."""
    texts = [c["text"] for c in doc.chunks]
    for i in range(len(index.partial) * BATCH, len(texts), BATCH):
        batch = embed_client.embed(texts[i : i + BATCH], "user", doc.config, doc.manifest)
        if index.partial and batch.shape[1] != index.partial[0].shape[1]:
            index.partial = []  # kept batches came from another model: start over next time
            raise embed_client.EmbeddingError("embedding dim changed between batches")
        index.partial.append(batch)
    if not index.partial:
        return np.zeros((0, 0), np.float16)
    return np.vstack(index.partial).astype(np.float16)


def _fail(index: Index, doc: Doc, error: str) -> None:
    index.error = error
    index.failures += 1
    delay = min(RETRY_MAX_S, RETRY_BASE_S * 2 ** (index.failures - 1))
    index.retry_at = clock() + delay
    log.warning("obot_rag: %s: embedding index build failed: %s", doc.slug, error)


def retry_in(index: Index) -> int:
    """Whole seconds until a failed build may restart; 0 when it may start now."""
    return max(0, math.ceil(index.retry_at - clock())) if index.failures else 0


def _build(index: Index, doc: Doc) -> None:
    try:
        arr = _embed_remaining(index, doc)
        path = index.cache_path
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                np.save(f, arr, allow_pickle=False)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        index.matrix = arr
        index.error = None
        index.partial, index.failures = [], 0
        index.ready.set()
    except embed_client.MissingEmbeddingConfig as e:  # needs a restart: no retry, no log
        index.error = str(e)
        index.missing_config = True
    except embed_client.EmbeddingError as e:
        _fail(index, doc, str(e))
    except Exception as e:  # never surface str(e): it could carry paths or values
        _fail(index, doc, f"index build failed: {type(e).__name__}")


# shortcut: every process/worker builds its own user-mode index (N workers = N embedding
# runs until the cache exists); upgrade to a lock file around the build if that costs too much.
def ensure_building(index: Index, doc: Doc) -> None:
    # An unset variable (no cache_path, or missing_config) needs a restart, not a retry.
    with index.lock:
        if index.ready.is_set() or index.cache_path is None or index.missing_config:
            return
        if index.thread is not None and index.thread.is_alive():
            return
        if retry_in(index):
            return
        index.error = None
        index.thread = threading.Thread(target=_build, args=(index, doc), daemon=True)
        index.thread.start()


def open_index(doc: Doc) -> Index:
    index = Index()
    if doc.manifest["embedding_mode"] == "obot":
        index.matrix = _open_obot(doc)
        index.ready.set()
        return index
    try:
        index.cache_path = _cache_path(doc)
    except embed_client.MissingEmbeddingConfig as e:
        index.error = str(e)
        index.missing_config = True
        return index
    cached = _read_cache(index.cache_path, doc)
    if cached is not None:
        index.matrix = cached
        index.ready.set()
    else:
        ensure_building(index, doc)
    return index
