"""Anthropic Messages API."""

import os

from . import JSON_INSTRUCTION, MAX_TOKENS, LLMError, normalize_turns, post_json, strip_code_fence


class AnthropicClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.model = os.getenv("OBOT_LLM_MODEL") or "claude-sonnet-5-5"

    def chat(self, system: str, messages: list, json_mode: bool = False) -> str:
        if json_mode:
            system = f"{system}\n\n{JSON_INSTRUCTION}"
        data = post_json(
            "anthropic",
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            {
                "model": self.model,
                "system": system,
                "messages": normalize_turns(messages),
                "max_tokens": MAX_TOKENS,
            },
        )
        try:
            text = "".join(b["text"] for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError, AttributeError):
            raise LLMError("anthropic: response is malformed") from None
        return strip_code_fence(text) if json_mode else text
