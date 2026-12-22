"""OpenAI chat completions, plus the shared OpenAI-shaped call used by the OBot adapter."""

import os

from . import (
    JSON_INSTRUCTION,
    OPENAI_MAX_COMPLETION_TOKENS,
    LLMError,
    normalize_turns,
    post_json,
    strip_code_fence,
)


def chat_completion(
    provider, url, key, model, system, messages, json_mode, token_param, max_tokens
) -> str:
    """token_param names the output cap: OpenAI wants max_completion_tokens, vLLM max_tokens."""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *normalize_turns(messages)],
        token_param: max_tokens,
    }
    if json_mode:
        payload["messages"][0]["content"] = f"{system}\n\n{JSON_INSTRUCTION}"
        payload["response_format"] = {"type": "json_object"}
    data = post_json(provider, url, {"Authorization": f"Bearer {key}"}, payload)
    try:
        text = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"{provider}: response is malformed") from None
    return strip_code_fence(text) if json_mode else text


class OpenAIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.model = os.getenv("OBOT_LLM_MODEL") or "gpt-5-mini"

    def chat(self, system: str, messages: list, json_mode: bool = False) -> str:
        return chat_completion(
            "openai",
            "https://api.openai.com/v1/chat/completions",
            self.api_key,
            self.model,
            system,
            messages,
            json_mode,
            "max_completion_tokens",
            OPENAI_MAX_COMPLETION_TOKENS,
        )
