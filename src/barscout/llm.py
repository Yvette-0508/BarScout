"""Pluggable LLM / VLM providers.

Three constraints drove this design:

* **No vendor lock-in.** An open-source tool that only works with one API key
  excludes most of the people who would otherwise run it.
* **Must work with no key at all.** Every LLM call site has a deterministic
  fallback, so ``git clone && barscout search`` produces a real answer offline.
  The LLM improves parsing and vibe extraction; it is never load-bearing.
* **Local models are first-class.** Ollama is supported because the workload
  here — classify a review, describe a room — is well within a small local
  model, and running thousands of reviews through a paid API is the fastest way
  to abandon a side project.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from .config import settings

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """No provider is configured. Callers must degrade, never crash."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def complete_json(self, prompt: str, *, system: str | None = None) -> dict: ...


@runtime_checkable
class VisionProvider(Protocol):
    name: str

    def describe_image(
        self, image_bytes: bytes, prompt: str, *, media_type: str = "image/jpeg"
    ) -> dict: ...


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model response.

    Models wrap JSON in prose and code fences no matter how firmly you ask them
    not to, so parse defensively rather than trusting the format.
    """
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object in model response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


@dataclass
class AnthropicProvider:
    api_key: str
    model: str = "claude-sonnet-4-5"
    max_tokens: int = 2048
    name: str = "anthropic"

    def _post(self, messages: list[dict], system: str | None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if system:
            payload["system"] = system
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            timeout=60.0,
        )
        response.raise_for_status()
        blocks = response.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    def complete_json(self, prompt: str, *, system: str | None = None) -> dict:
        return _extract_json(self._post([{"role": "user", "content": prompt}], system))

    def describe_image(
        self, image_bytes: bytes, prompt: str, *, media_type: str = "image/jpeg"
    ) -> dict:
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.b64encode(image_bytes).decode(),
                },
            },
            {"type": "text", "text": prompt},
        ]
        return _extract_json(self._post([{"role": "user", "content": content}], None))


@dataclass
class OpenAIProvider:
    api_key: str
    model: str = "gpt-4o-mini"
    base_url: str = "https://api.openai.com/v1"
    name: str = "openai"

    def _post(self, messages: list[dict]) -> str:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "response_format": {"type": "json_object"},
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def complete_json(self, prompt: str, *, system: str | None = None) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return _extract_json(self._post(messages))

    def describe_image(
        self, image_bytes: bytes, prompt: str, *, media_type: str = "image/jpeg"
    ) -> dict:
        data_url = f"data:{media_type};base64,{base64.b64encode(image_bytes).decode()}"
        return _extract_json(
            self._post(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ]
            )
        )


@dataclass
class OllamaProvider:
    """Local models. The sane default for bulk review and photo classification."""

    model: str = "llama3.2-vision"
    base_url: str = "http://localhost:11434"
    name: str = "ollama"

    def _generate(self, prompt: str, images: list[str] | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
        if images:
            payload["images"] = images
        response = httpx.post(f"{self.base_url}/api/generate", json=payload, timeout=180.0)
        response.raise_for_status()
        return response.json().get("response", "")

    def complete_json(self, prompt: str, *, system: str | None = None) -> dict:
        full = f"{system}\n\n{prompt}" if system else prompt
        return _extract_json(self._generate(full))

    def describe_image(
        self, image_bytes: bytes, prompt: str, *, media_type: str = "image/jpeg"
    ) -> dict:
        return _extract_json(
            self._generate(prompt, images=[base64.b64encode(image_bytes).decode()])
        )


def get_llm() -> LLMProvider | None:
    """Return a text provider, or ``None`` when nothing is configured."""
    provider = (settings.llm_provider or "").lower()

    if provider in ("", "auto"):
        if settings.anthropic_api_key:
            provider = "anthropic"
        elif settings.openai_api_key:
            provider = "openai"
        elif settings.ollama_host:
            provider = "ollama"
        else:
            return None

    if provider == "anthropic" and settings.anthropic_api_key:
        return AnthropicProvider(settings.anthropic_api_key, model=settings.llm_model or "claude-sonnet-4-5")
    if provider == "openai" and settings.openai_api_key:
        return OpenAIProvider(settings.openai_api_key, model=settings.llm_model or "gpt-4o-mini")
    if provider == "ollama":
        return OllamaProvider(
            model=settings.llm_model or "llama3.2",
            base_url=settings.ollama_host or "http://localhost:11434",
        )
    log.warning("LLM provider %r requested but not configured; degrading", provider)
    return None


def get_vision() -> VisionProvider | None:
    """Return a vision-capable provider, or ``None``.

    Same providers, but the model may differ — vision calls are the expensive
    part of this pipeline, so the model is configured separately.
    """
    provider = get_llm()
    if provider is None:
        return None
    if settings.vision_model:
        if isinstance(provider, AnthropicProvider):
            return AnthropicProvider(provider.api_key, model=settings.vision_model)
        if isinstance(provider, OpenAIProvider):
            return OpenAIProvider(provider.api_key, model=settings.vision_model)
        if isinstance(provider, OllamaProvider):
            return OllamaProvider(model=settings.vision_model, base_url=provider.base_url)
    return provider if isinstance(provider, VisionProvider) else None
