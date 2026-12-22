"""OpenAI-compatible embeddings client. Error messages never contain key values."""

import os
import threading

import httpx
import numpy as np

USER_VARS = ["EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL"]
TRANSPORT = None  # tests set an httpx.MockTransport


class EmbeddingError(Exception):
    pass


class MissingEmbeddingConfig(EmbeddingError):
    """A required variable is unset; retrying cannot help until the service restarts."""


_clients: dict = {}
_clients_lock = threading.Lock()


def make_client(timeout: float = 30.0) -> httpx.Client:
    """Shared client per (timeout, transport); never close it per request."""
    key = (timeout, id(TRANSPORT))  # the cached client keeps TRANSPORT alive, so the id is stable
    with _clients_lock:
        if key not in _clients:
            _clients[key] = httpx.Client(timeout=timeout, transport=TRANSPORT)
        return _clients[key]


def _settings(mode: str, config: dict, manifest: dict) -> tuple:
    if mode == "obot":
        base = (
            os.getenv("OBOT_EMBED_BASE_URL")
            or str(config.get("obot_base_url", "")).rstrip("/") + "/embed/v1"
        )
        return base, "OBOT_EMBED_KEY", manifest.get("embedding_model")
    return os.getenv("EMBED_BASE_URL"), "EMBED_API_KEY", os.getenv("EMBED_MODEL")


def embedding_key_set(mode: str) -> bool:
    return bool(os.getenv("OBOT_EMBED_KEY" if mode == "obot" else "EMBED_API_KEY"))


def missing_vars(mode: str) -> list:
    """Unset variables the mode needs, in documentation order."""
    names = ["OBOT_EMBED_KEY"] if mode == "obot" else USER_VARS
    return [n for n in names if not os.getenv(n)]


def require_vars(mode: str) -> None:
    missing = missing_vars(mode)
    if missing:
        raise MissingEmbeddingConfig(", ".join(missing) + " not set")


def embed(texts: list, mode: str, config: dict, manifest: dict, query: bool = False) -> np.ndarray:
    require_vars(mode)
    base, key_name, model = _settings(mode, config, manifest)
    key = os.getenv(key_name)
    if not model:
        raise MissingEmbeddingConfig("EMBED_MODEL not set")
    if query and mode == "obot":
        task = config.get("query_task", "")
        texts = [f"Instruct: {task}\nQuery:{t}" for t in texts]
    try:
        r = make_client().post(
            base.rstrip("/") + "/embeddings",
            json={"model": model, "input": texts},
            headers={"Authorization": f"Bearer {key}"},
        )
        r.raise_for_status()
        rows = sorted(r.json()["data"], key=lambda d: d["index"])
        out = np.asarray([d["embedding"] for d in rows], dtype=np.float32)
    except httpx.HTTPStatusError as e:
        raise EmbeddingError(f"embedding request failed: HTTP {e.response.status_code}") from None
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise EmbeddingError(f"embedding request failed: {type(e).__name__}") from None
    except (ValueError, KeyError, TypeError):
        raise EmbeddingError("embedding response is malformed") from None
    if out.ndim != 2 or len(out) != len(texts):
        raise EmbeddingError("embedding response has the wrong shape")
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)
