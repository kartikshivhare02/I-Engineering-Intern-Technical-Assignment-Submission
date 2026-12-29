from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from src.config import Settings


class LLMError(RuntimeError):
    """User-friendly exception raised when an LLM request fails."""


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, tolerating optional markdown code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise LLMError("The LLM returned an empty response.")

    # Strip ```json ... ``` fences if present.
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract the outermost {...} object.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"Expected JSON from LLM but received non-JSON text: {raw_text[:200]}")
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"Failed to parse JSON from LLM response: {exc}") from exc

    if not isinstance(parsed, dict):
        raise LLMError("Expected a JSON object from the LLM response.")
    return parsed


class BaseLLMClient(ABC):
    """Minimal interface for LLM providers (also makes mocking in tests straightforward)."""

    provider_name: str = "custom"
    model_name: str = "custom"

    @abstractmethod
    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        """Return a plain text completion."""

    @abstractmethod
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return a parsed JSON object using native JSON mode where supported."""


_GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "reply": {"type": "STRING"},
        "source_quote": {"type": "STRING"},
        "is_supported": {"type": "BOOLEAN"},
        "policy_name": {"type": "STRING"},
        "page_number": {"type": "INTEGER", "nullable": True},
        "section": {"type": "STRING"},
    },
    "required": ["reply", "source_quote", "is_supported", "policy_name", "section"],
}


class GeminiRESTClient(BaseLLMClient):
    """Google Gemini REST client using httpx (zero extra SDK dependency)."""

    def __init__(self, api_key: str, model: str, timeout_s: float = 60.0) -> None:
        self.provider_name = "gemini"
        self.model_name = model
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._base_url = "https://generativelanguage.googleapis.com/v1beta/models"

    def _call(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if not self._api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to your .env file.")
        url = f"{self._base_url}/{self.model_name}:generateContent"
        generation_config: dict[str, Any] = {"temperature": 0.0}
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = _GEMINI_RESPONSE_SCHEMA

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }

        try:
            with httpx.Client(timeout=self._timeout_s) as client:
                resp = client.post(url, params={"key": self._api_key}, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach Gemini API: {exc}") from exc

        if resp.status_code != 200:
            raise LLMError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError("Gemini API returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise LLMError("Gemini API returned empty content.")
        return text

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._call(system_prompt, user_prompt, json_mode=False)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return extract_json_object(self._call(system_prompt, user_prompt, json_mode=True))


class OpenAICompatibleRESTClient(BaseLLMClient):
    """REST client for OpenAI, Groq, or any OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        model: str,
        base_url: str,
        timeout_s: float = 60.0,
    ) -> None:
        self.provider_name = provider_name
        self.model_name = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def _call(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if not self._api_key:
            raise LLMError(f"API key for '{self.provider_name}' is not set. Add it to your .env file.")
        url = f"{self._base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self._timeout_s) as client:
                resp = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach {self.provider_name} API: {exc}") from exc

        if resp.status_code != 200:
            raise LLMError(f"{self.provider_name} API error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"{self.provider_name} API returned no choices.")
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise LLMError(f"{self.provider_name} API returned empty content.")
        return str(content).strip()

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._call(system_prompt, user_prompt, json_mode=False)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return extract_json_object(self._call(system_prompt, user_prompt, json_mode=True))


class OllamaRESTClient(BaseLLMClient):
    """REST client for local Ollama server (no API key needed)."""

    def __init__(self, base_url: str, model: str, timeout_s: float = 60.0) -> None:
        self.provider_name = "ollama"
        self.model_name = model
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def _call(self, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        url = f"{self._base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"

        try:
            with httpx.Client(timeout=self._timeout_s) as client:
                resp = client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Could not connect to Ollama at {self._base_url}. Is 'ollama serve' running? ({exc})"
            ) from exc

        if resp.status_code != 200:
            raise LLMError(f"Ollama API error ({resp.status_code}): {resp.text[:300]}")

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        if not content:
            raise LLMError("Ollama returned empty content.")
        return str(content).strip()

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        return self._call(system_prompt, user_prompt, json_mode=False)

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return extract_json_object(self._call(system_prompt, user_prompt, json_mode=True))


def create_llm_client(settings: Settings) -> BaseLLMClient:
    """Instantiate the configured LLM client from environment settings."""
    provider = settings.resolve_provider()
    if provider == "gemini":
        return GeminiRESTClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout_s=settings.request_timeout_s,
        )
    if provider == "openai":
        return OpenAICompatibleRESTClient(
            provider_name="openai",
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_s=settings.request_timeout_s,
        )
    if provider == "groq":
        return OpenAICompatibleRESTClient(
            provider_name="groq",
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            base_url="https://api.groq.com/openai/v1",
            timeout_s=settings.request_timeout_s,
        )
    if provider == "ollama":
        return OllamaRESTClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_s=settings.request_timeout_s,
        )
    raise LLMError(
        "No LLM provider is configured. Copy .env.example to .env and set GEMINI_API_KEY, "
        "OPENAI_API_KEY, GROQ_API_KEY, or LLM_PROVIDER=ollama."
    )
