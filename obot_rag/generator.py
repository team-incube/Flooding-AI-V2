"""Builds the answer prompt from retrieved chunks (or SQL rows) and calls the LLM."""

import json

HISTORY_LIMIT = 10
FIELD_CHARS = 500  # appended display value
CELL_CHARS = 200  # one SQL cell
ROWS_CHARS = 8000  # all SQL rows as JSON
TRUNCATED = "…(truncated)"


def _ask(llm, system: str, history: list, prompt: str) -> str:
    messages = [*history[-HISTORY_LIMIT:], {"role": "user", "content": prompt}]
    return llm.chat(system, messages)


def _extra_fields(fields: list, record: dict, text: str) -> list:
    """Display fields whose `field: value` line the chunk text does not already show."""
    lines = set(text.splitlines())
    return [
        f"{f}: {str(record[f])[:FIELD_CHARS]}"
        for f in fields
        if record.get(f) not in (None, "") and f"{f}: {record[f]}" not in lines
    ]


def answer(llm, system: str, question: str, hits: list, docs: dict, history: list) -> str:
    blocks = []
    for h in hits:
        doc = docs[h.doc_slug]
        text = doc.chunks[h.chunk_i]["text"]
        record = doc.by_id.get(h.record_id, {})
        extra = _extra_fields(doc.config.get("display_fields") or [], record, text)
        blocks.append("\n".join([f"[document: {h.doc_slug} | id: {h.record_id}]", text, *extra]))
    context = "\n\n".join(blocks) or "(no records found)"
    return _ask(llm, system, history, f"Context:\n{context}\n\nQuestion: {question}")


def _rows_json(rows: list) -> str:
    short = [{k: v[:CELL_CHARS] if isinstance(v, str) else v for k, v in r.items()} for r in rows]
    data = json.dumps(short, ensure_ascii=False, default=str)
    return data if len(data) <= ROWS_CHARS else data[:ROWS_CHARS] + TRUNCATED


def sql_answer(llm, system: str, question: str, sql: str, rows: list, history: list) -> str:
    data = _rows_json(rows) if rows else "(no rows)"
    return _ask(llm, system, history, f"Context:\nSQL: {sql}\nRows: {data}\n\nQuestion: {question}")
