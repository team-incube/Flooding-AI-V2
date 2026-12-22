"""Record chunker shared by the OBot server (index build) and the generated user service."""

import re

PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


def render_template(template: str, record: dict) -> str:
    # Regex substitution, not str.format: field names contain dots.
    def sub(m: re.Match) -> str:
        v = record.get(m.group(1))
        return "" if v is None else str(v)

    return PLACEHOLDER.sub(sub, template)


def _prefix(record_id: str, config: dict) -> str:
    return f"{config.get('id_field') or '_id'}: {record_id}\n"


def _split(text: str, prefix: str, max_chars: int, overlap: int) -> list[str]:
    """Overlapping windows; later pieces carry the id prefix and still fit max_chars."""
    if len(text) <= max_chars:
        return [text]
    # Bound the prefix and overlap so the step stays >= max_chars / 4 (chunk count is linear).
    prefix = prefix[: max_chars // 2]
    width = max_chars - len(prefix)
    step = width - min(overlap, width // 2)
    pieces = [text[:max_chars]]
    start = max(1, max_chars - overlap)
    while True:
        pieces.append(prefix + text[start : start + width])
        if start + width >= len(text):
            return pieces
        start += step


def chunk_record(record: dict, record_id: str, chunking: dict, config: dict) -> list[str]:
    strategy = chunking.get("strategy", "record")
    max_chars = chunking.get("max_chars", 1000)
    overlap = chunking.get("overlap", 0)
    prefix = _prefix(record_id, config)
    if strategy == "field_group":
        texts = []
        for field in config.get("text_fields") or []:
            value = record.get(field)
            if value is None or str(value).strip() == "":
                continue
            texts.extend(_split(f"{prefix}{field}: {value}", prefix, max_chars, overlap))
    else:
        text = render_template(chunking.get("record_template", ""), record)
        if strategy == "record_split":
            texts = _split(text, prefix, max_chars, overlap)
        else:
            texts = [text]
    return [t for t in texts if t.strip()]


def chunk_records(records: list[dict], chunking: dict, config: dict) -> list[dict]:
    out: list[dict] = []
    for record in records:
        rid = record["_id"]
        for text in chunk_record(record, rid, chunking, config):
            out.append({"i": len(out), "record_id": rid, "text": text})
    return out
