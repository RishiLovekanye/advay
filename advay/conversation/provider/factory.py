"""Factory for creating a real configured LLM provider from environment variables."""

from __future__ import annotations

import os

from advay.conversation.provider.api_provider import GeminiAPIProvider, OpenAICompatibleProvider
from advay.conversation.provider.base import LanguageModelProvider


def create_llm_provider_from_env() -> LanguageModelProvider | None:
    """Return a configured real LLM provider, or None if no API key is configured.

    Never fabricates a mock LLM masquerading as a live provider.
    """
    choice = os.environ.get("ADVAY_LLM_PROVIDER", "auto").strip().lower()
    if choice in ("none", "off", "disabled"):
        return None

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    openai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    openai_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()

    if choice == "gemini":
        return GeminiAPIProvider(api_key=gemini_key, model=gemini_model) if gemini_key else None
    if choice in ("openai", "openai_compatible"):
        if not openai_key:
            return None
        return OpenAICompatibleProvider(
            api_key=openai_key, model=openai_model, base_url=openai_base
        )
    # auto
    if gemini_key:
        return GeminiAPIProvider(api_key=gemini_key, model=gemini_model)
    if openai_key:
        return OpenAICompatibleProvider(
            api_key=openai_key, model=openai_model, base_url=openai_base
        )
    return None
