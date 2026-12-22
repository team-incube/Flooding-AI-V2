"""OBot-hosted LLM: OpenAI chat-completions shape at {obot_base_url}/llm/v1."""

import os

from . import MAX_TOKENS
from .openai import chat_completion


class OBotClient:
    def __init__(self, api_key: str, base_url: str):
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/llm/v1/chat/completions"
        self.model = os.getenv("OBOT_LLM_MODEL") or "gemma-4-26b-a4b-it"

    def chat(self, system: str, messages: list, json_mode: bool = False) -> str:
        return chat_completion(
            "obot",
            self.url,
            self.api_key,
            self.model,
            system,
            messages,
            json_mode,
            "max_tokens",
            MAX_TOKENS,
        )
