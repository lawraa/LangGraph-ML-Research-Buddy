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
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": model,
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        base = os.environ.get("OLLAMA_BASE_URL")
        if base:
            kwargs["base_url"] = base
        return ChatOllama(**kwargs)
    raise ValueError(
        f"Unknown LLM_PROVIDER={provider!r}. Set LLM_PROVIDER to 'anthropic', 'openai', or 'ollama'."
    )


def get_llm(temperature: float = 0.0, max_tokens: int = 4096):
    provider = _provider()
    if provider == "anthropic":
        model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    elif provider == "openai":
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    elif provider == "ollama":
        model = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
    else:
        raise ValueError(f"Unknown LLM_PROVIDER={provider!r}.")
    return _build(provider, model, temperature, max_tokens)


def required_api_key_env() -> str | None:
    """Return the env var that must be set for the active provider, or None if not needed."""
    return {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "ollama": None,  # local, no key required
    }[_provider()]
