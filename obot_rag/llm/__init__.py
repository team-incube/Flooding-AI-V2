"""LLM adapters over raw httpx. Error messages carry provider and status only, never keys."""

import os
import re

import httpx

from .. import embed_client

JSON_INSTRUCTION = "Reply with a single JSON object only, without any other text."
MAX_TOKENS = 1024  # caps answer cost per call (Anthropic, OBot)
# OpenAI reasoning models count reasoning tokens here too, so they need headroom
OPENAI_MAX_COMPLETION_TOKENS = 4096


class LLMError(Exception):
    pass


class LLMBusy(LLMError):
    """The provider is overloaded or rate-limited (429, 503, 529): worth retrying shortly."""


BUSY_STATUSES = {429, 503, 529}


def strip_code_fence(text: str) -> str:
    """Remove a Markdown code fence wrapping the whole reply, if any."""
    match = re.fullmatch(r"\s*```[\w-]*\s*\n(.*?)\n?\s*```\s*", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()


def normalize_turns(messages: list) -> list:
    """Start with a user turn and alternate roles (Anthropic and vLLM/gemma reject others)."""
    out = []
    for m in messages:
        if not out and m["role"] == "assistant":
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": f"{out[-1]['content']}\n\n{m['content']}"}
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def post_json(provider: str, url: str, headers: dict, payload: dict) -> dict:
    try:
        r = embed_client.make_client(60.0).post(url, json=payload, headers=headers)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        error = LLMBusy if status in BUSY_STATUSES else LLMError
        raise error(f"{provider}: HTTP {status}") from None
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise LLMError(f"{provider}: request failed ({type(e).__name__})") from None
    except ValueError:
        raise LLMError(f"{provider}: response is not JSON") from None


_ORDER = (("ANTHROPIC_API_KEY", "claude"), ("OPENAI_API_KEY", "openai"), ("OBOT_LLM_KEY", "obot"))


def provider_name():
    return next((name for var, name in _ORDER if os.getenv(var)), None)


def create(config: dict):
    name = provider_name()
    if name is None:
        raise LLMError("no answer LLM key set")
    if name == "claude":
        from .anthropic import AnthropicClient

        return AnthropicClient(os.environ["ANTHROPIC_API_KEY"])
    if name == "openai":
        from .openai import OpenAIClient

        return OpenAIClient(os.environ["OPENAI_API_KEY"])
    from .obot import OBotClient

    return OBotClient(os.environ["OBOT_LLM_KEY"], str(config.get("obot_base_url", "")))
