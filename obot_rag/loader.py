"""Reads the data files OBot generated: data/*/ documents and bots/*.md."""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

TEMPLATE_MAJOR = 1
_SHARD_NAME = re.compile(r"embeddings-\d{3}\.f16\.npy")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST_KEYS = (
    "embedding_mode",
    "embedding_model",
    "dim",
    "content_hash",
    "chunk_count",
    "shards",
)


class IndexLoadError(Exception):
    pass


@dataclass
class Doc:
    slug: str
    config: dict
    chunking: dict
    prompt: str
    routing: dict
    manifest: dict
    records: list
    chunks: list
    path: Path
    by_id: dict = field(init=False, repr=False)  # record lookup for answer context

    def __post_init__(self) -> None:
        self.by_id = {str(r.get("_id")): r for r in self.records}


@dataclass
class Bot:
    slug: str
    documents: list
    tone: str
    language: str
    system_prompt: str


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise IndexLoadError(f"cannot read {path.name}: {type(e).__name__}") from None


def _json(path: Path):
    try:
        return json.loads(_text(path))
    except ValueError:
        raise IndexLoadError(f"{path.name} is not valid JSON") from None


def _jsonl(path: Path) -> list:
    rows = []
    for n, line in enumerate(_text(path).splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise IndexLoadError(f"{path.name} line {n} is not valid JSON") from None
    return rows


def _check_major(version, name: str) -> None:
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        major = None
    if major != TEMPLATE_MAJOR:
        raise IndexLoadError(
            f"{name}: obot_template_version {version!r} != runtime major {TEMPLATE_MAJOR}"
        )


def validate_manifest(m: dict, slug: str) -> None:
    name = f"{slug}/manifest.json"
    if not isinstance(m, dict):
        raise IndexLoadError(f"{name}: must be a JSON object")
    missing = [k for k in _MANIFEST_KEYS if k not in m]
    if missing:
        raise IndexLoadError(f"{name}: missing keys {', '.join(missing)}")
    if m["embedding_mode"] not in ("obot", "user"):
        raise IndexLoadError(f"{name}: unknown embedding_mode")
    if not isinstance(m["content_hash"], str) or not _SHA256.fullmatch(m["content_hash"]):
        raise IndexLoadError(f"{name}: content_hash must be 64 hex characters")
    if not isinstance(m["chunk_count"], int) or not isinstance(m["shards"], list):
        raise IndexLoadError(f"{name}: chunk_count or shards has the wrong type")
    if m["embedding_mode"] == "obot":
        if not isinstance(m["embedding_model"], str) or not m["embedding_model"]:
            raise IndexLoadError(f"{name}: embedding_model must be a non-empty string")
        if not isinstance(m["dim"], int):
            raise IndexLoadError(f"{name}: dim must be an integer")
    for s in m["shards"]:
        ok = isinstance(s, dict) and {"file", "rows", "sha256"} <= set(s)
        if not ok or not isinstance(s["file"], str) or not _SHARD_NAME.fullmatch(s["file"]):
            raise IndexLoadError(f"{name}: bad shard entry")


def _check_config(config, name: str) -> None:
    if not isinstance(config, dict):
        raise IndexLoadError(f"{name}: must be a JSON object")
    k = config.get("default_top_k")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
        raise IndexLoadError(f"{name}: default_top_k must be an integer from 1 to 20")


def _check_rows(rows: list, name: str, keys: tuple = ()) -> None:
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not all(k in row for k in keys):
            need = f" with {', '.join(keys)}" if keys else ""
            raise IndexLoadError(f"{name}: entry {n} must be a JSON object{need}")


def _load_doc(d: Path) -> Doc:
    config = _json(d / "config.json")
    _check_config(config, f"{d.name}/config.json")
    manifest = _json(d / "manifest.json")
    validate_manifest(manifest, d.name)
    _check_major(config.get("obot_template_version"), f"{d.name}/config.json")
    _check_major(manifest.get("obot_template_version"), f"{d.name}/manifest.json")
    records = _jsonl(d / "records.jsonl")
    chunks = _jsonl(d / "chunks.jsonl")
    _check_rows(records, f"{d.name}/records.jsonl")
    _check_rows(chunks, f"{d.name}/chunks.jsonl", ("text", "record_id"))
    return Doc(
        slug=d.name,
        config=config,
        chunking=_json(d / "chunking.json"),
        prompt=_text(d / "prompt.md"),
        routing=_json(d / "routing.json"),
        manifest=manifest,
        records=records,
        chunks=chunks,
        path=d,
    )


def load_docs(base: Path) -> dict:
    root = Path(base) / "data"
    if not root.is_dir():
        return {}
    return {d.name: _load_doc(d) for d in sorted(root.iterdir()) if d.is_dir()}


def _header_line(line: str) -> tuple:
    key, value = line.split(":", 1)  # ValueError without ":" -> bad front-matter
    return key.strip(), value.strip()


def _load_bot(path: Path) -> Bot:
    lines = _text(path).split("\n")
    try:
        end = lines.index("---", 1)
        if lines[0] != "---":
            raise ValueError
        head = dict(_header_line(ln) for ln in lines[1:end])
        docs = [s.strip() for s in head["documents"].split(",") if s.strip()]
        if head["slug"] != path.stem:
            raise IndexLoadError(f"{path.name}: front-matter slug differs from file name")
        return Bot(
            slug=head["slug"],
            documents=docs,
            tone=head["tone"],
            language=head["language"],
            system_prompt="\n".join(lines[end + 1 :]).rstrip("\n"),
        )
    except (ValueError, KeyError):
        raise IndexLoadError(f"{path.name}: bad bot front-matter") from None


def load_bots(base: Path) -> dict:
    root = Path(base) / "bots"
    if not root.is_dir():
        return {}
    return {p.stem: _load_bot(p) for p in sorted(root.glob("*.md"))}
