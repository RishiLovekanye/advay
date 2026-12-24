"""Abstract provider interface for replaceable hosted LLM integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMProviderError(RuntimeError):
    """Normalized error raised when an external LLM provider request fails."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMMessage(BaseModel):
    """Single role-tagged message sent to a hosted language model."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalized response returned from any hosted LLM provider adapter."""

    text: str
    provider_name: str
    model_name: str
    usage: dict[str, int] = Field(default_factory=dict)
    raw_finish_reason: str | None = None


class LanguageModelProvider(ABC):
    """Replaceable contract for hosted LLM providers (Gemini, OpenAI-compatible, etc.)."""

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 600,
    ) -> LLMResponse: ...

    async def stream(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 600,
    ) -> AsyncIterator[str]:
        """Default streaming fallback yields the generated text in one chunk."""
        resp = await self.generate(
            messages, temperature=temperature, max_output_tokens=max_output_tokens
        )
        yield resp.text

    def metadata(self) -> dict[str, Any]:
        """Return safe non-secret provider metadata."""
        return {"provider": self.provider_name, "model": self.model_name}
