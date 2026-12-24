"""Real HTTP REST adapters for Gemini and OpenAI-compatible LLM APIs via httpx."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from advay.conversation.provider.base import (
    LanguageModelProvider,
    LLMMessage,
    LLMProviderError,
    LLMResponse,
)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class GeminiAPIProvider(LanguageModelProvider):
    """Hosted Gemini API adapter using header-based authentication (no key in URL)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        *,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key must be non-empty.")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 600,
    ) -> LLMResponse:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_parts:
            payload["system_instruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"{self._base_url}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        data = await _post_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._timeout,
            max_retries=self._max_retries,
            provider_label="gemini",
        )

        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMProviderError("Gemini API returned no candidates.")
        first = candidates[0]
        parts = ((first.get("content") or {}).get("parts")) or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            raise LLMProviderError("Gemini API returned empty text content.")

        usage_raw = data.get("usageMetadata") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("promptTokenCount", 0)),
            "completion_tokens": int(usage_raw.get("candidatesTokenCount", 0)),
            "total_tokens": int(usage_raw.get("totalTokenCount", 0)),
        }
        return LLMResponse(
            text=text,
            provider_name=self.provider_name,
            model_name=self._model,
            usage=usage,
            raw_finish_reason=first.get("finishReason"),
        )


class OpenAICompatibleProvider(LanguageModelProvider):
    """Adapter for OpenAI and OpenAI-compatible `/chat/completions` HTTP endpoints."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        *,
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 20.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key.strip():
            raise ValueError("API key must be non-empty.")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    @property
    def model_name(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 600,
    ) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }
        data = await _post_with_retry(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._timeout,
            max_retries=self._max_retries,
            provider_label="openai_compatible",
        )
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError("OpenAI-compatible API returned no choices.")
        first = choices[0]
        text = str(((first.get("message") or {}).get("content")) or "").strip()
        if not text:
            raise LLMProviderError("OpenAI-compatible API returned empty content.")

        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return LLMResponse(
            text=text,
            provider_name=self.provider_name,
            model_name=self._model,
            usage=usage,
            raw_finish_reason=first.get("finish_reason"),
        )


async def _post_with_retry(
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    max_retries: int,
    provider_label: str,
) -> dict[str, Any]:
    last_error: str = "Unknown provider error"
    last_status: int | None = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(max_retries + 1):
            try:
                response = await client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                last_error = f"{provider_label} network error: {type(exc).__name__}"
                if attempt < max_retries:
                    await asyncio.sleep(0.35 * (attempt + 1))
                    continue
                raise LLMProviderError(last_error) from exc

            if response.status_code == 200:
                try:
                    body = response.json()
                except ValueError as exc:
                    raise LLMProviderError(f"{provider_label} returned invalid JSON.") from exc
                if not isinstance(body, dict):
                    raise LLMProviderError(f"{provider_label} returned unexpected JSON shape.")
                return body

            last_status = response.status_code
            last_error = f"{provider_label} HTTP {response.status_code}"
            if response.status_code in _RETRYABLE_STATUS and attempt < max_retries:
                await asyncio.sleep(0.35 * (attempt + 1))
                continue
            raise LLMProviderError(last_error, status_code=last_status)

    raise LLMProviderError(last_error, status_code=last_status)
