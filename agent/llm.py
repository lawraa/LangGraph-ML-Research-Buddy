from __future__ import annotations

import os
from functools import lru_cache


def _provider() -> str:
    return os.environ.get("LLM_PROVIDER", "anthropic").strip().lower()


@lru_cache(maxsize=8)
def _build(provider: str, model: str, temperature: float, max_tokens: int):
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict = {"model": model, "temperature": temperature, "max_tokens": max_tokens}
        base = os.environ.get("OPENAI_BASE_URL")
        if base:
            kwargs["base_url"] = base
        return ChatOpenAI(**kwargs)
    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Set LLM_PROVIDER to 'anthropic' or 'openai'."
    )


def get_llm(temperature: float = 0.0, max_tokens: int = 4096):
    provider = _provider()
    if provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    elif provider == "openai":
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    else:
        raise ValueError(f"Unknown LLM_PROVIDER={provider!r}.")
    return _build(provider, model, temperature, max_tokens)


def required_api_key_env() -> str:
    """Return the name of the env var that must be set for the active provider."""
    return {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[_provider()]
