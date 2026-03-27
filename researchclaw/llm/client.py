"""Lightweight OpenAI-compatible LLM client — stdlib only.

Features:
  - Model fallback chain (gpt-5.2 → gpt-5.1 → gpt-4.1 → gpt-4o)
  - Gemini REST API fallback (Ollama → primary chain → Gemini)
  - Groq API fallback (fires on Gemini 429/quota errors or when Gemini unavailable)
  - Auto-detect max_tokens vs max_completion_tokens per model
  - Cloudflare User-Agent bypass
  - Exponential backoff retry with jitter
  - JSON mode support
  - Streaming disabled (sync only)
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Models that require max_completion_tokens instead of max_tokens
_NEW_PARAM_MODELS = frozenset(
    {
        "o3",
        "o3-mini",
        "o4-mini",
        "gpt-5",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.4",
    }
)

_NO_TEMPERATURE_MODELS = frozenset(
    {
        "o3",
        "o3-mini",
        "o4-mini",
    }
)

_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class LLMResponse:
    """Parsed response from the LLM API."""

    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    truncated: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMConfig:
    """Configuration for the LLM client."""

    base_url: str
    api_key: str
    wire_api: str = "chat_completions"
    primary_model: str = "gpt-4o"
    fallback_models: list[str] = field(
        default_factory=lambda: ["gpt-4.1", "gpt-4o-mini"]
    )
    max_tokens: int = 4096
    temperature: float = 0.7
    max_retries: int = 3
    retry_base_delay: float = 2.0
    timeout_sec: int = 300
    user_agent: str = _DEFAULT_USER_AGENT
    # MetaClaw bridge: extra headers for proxy requests
    extra_headers: dict[str, str] = field(default_factory=dict)
    # MetaClaw bridge: fallback URL if primary (proxy) is unreachable
    fallback_url: str = ""
    fallback_api_key: str = ""
    # Gemini fallback: used when all OpenAI-compatible models fail
    gemini_api_key: str = ""
    gemini_fallback_model: str = "gemini-2.5-flash"
    # Groq fallback: used when Gemini is unavailable or hits quota limits
    # Compatible with OpenAI API format — https://api.groq.com/openai/v1
    groq_api_key: str = ""
    groq_fallback_model: str = "llama-3.3-70b-versatile"
    # Modal GPU fallback: fires when Ollama/Gemini/Groq all fail
    # Requires a deployed Modal vLLM serve app — see docs/modal-gpu-setup.md
    # Auth: MODAL_TOKEN_ID + MODAL_TOKEN_SECRET (Basic auth)
    modal_token_id: str = ""
    modal_token_secret: str = ""
    modal_serve_url: str = ""  # e.g. https://WORKSPACE--vllm-serve.modal.run/v1
    modal_fallback_model: str = "meta-llama/Llama-3.3-70B-Instruct"


class ModalTextAdapter:
    """Calls a Modal-deployed vLLM serve endpoint for GPU-intensive inference.

    Modal provides on-demand GPU compute (A10G, A100, H100) via Python.
    Deploy a vLLM serve app and point ``modal_serve_url`` at it:
        https://modal.com/docs/examples/vllm_inference

    This adapter is the *last-resort fallback* in the chain:
        Ollama → primary chain → Gemini → Groq → Modal (GPU)

    Auth: MODAL_TOKEN_ID + MODAL_TOKEN_SECRET as HTTP Basic auth.
    The deployed endpoint must be OpenAI-compatible (/v1/chat/completions).
    """

    def __init__(
        self,
        serve_url: str,
        token_id: str = "",
        token_secret: str = "",
        model: str = "meta-llama/Llama-3.3-70B-Instruct",
        timeout_sec: int = 600,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ) -> None:
        self._serve_url = serve_url.rstrip("/")
        self._token_id = token_id
        self._token_secret = token_secret
        self._model = model
        self._timeout = timeout_sec
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    def _auth_header(self) -> str:
        """Build Authorization header — Basic for token auth, empty otherwise."""
        if self._token_id and self._token_secret:
            import base64
            creds = base64.b64encode(
                f"{self._token_id}:{self._token_secret}".encode()
            ).decode()
            return f"Basic {creds}"
        if self._token_secret:
            return f"Bearer {self._token_secret}"
        return ""

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> "LLMResponse":
        """Call the Modal vLLM OpenAI-compatible endpoint with retry."""
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": max(0.0, min(temperature, 2.0)),
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        url = f"{self._serve_url}/chat/completions"
        payload = json.dumps(body).encode("utf-8")

        headers: dict[str, str] = {"Content-Type": "application/json"}
        auth = self._auth_header()
        if auth:
            headers["Authorization"] = auth

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(
                url, data=payload, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (429, 500, 502, 503, 504):
                    import random
                    delay = self._retry_base_delay * (2 ** attempt)
                    delay += random.uniform(0, delay * 0.3)
                    logger.info(
                        "Modal retry %d/%d (HTTP %d), waiting %.1fs",
                        attempt + 1, self._max_retries, exc.code, delay,
                    )
                    time.sleep(delay)
                    continue
                raise
            except (urllib.error.URLError, OSError) as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_base_delay * (2 ** attempt))
                    continue
                raise
        else:
            raise RuntimeError(
                f"Modal call failed after {self._max_retries} retries. "
                f"Last error: {last_error}"
            ) from last_error

        if "error" in data and data["error"]:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Modal API error: {msg}")

        if "choices" not in data or not data["choices"]:
            raise ValueError(f"Modal: unexpected response structure: {data}")

        choice = data["choices"][0]
        usage = data.get("usage", {})
        content = (choice.get("message") or {}).get("content") or ""
        return LLMResponse(
            content=content,
            model=data.get("model", self._model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", ""),
            truncated=(choice.get("finish_reason", "") == "length"),
            raw=data,
        )


class GeminiTextAdapter:
    """Calls Gemini REST API for text generation — stdlib only, no SDK required.

    Used as the final fallback when all OpenAI-compatible models fail:
        Ollama → primary chain → Gemini
    """

    _GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout_sec: int = 300,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_sec
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> "LLMResponse":
        """Send a chat to Gemini's generateContent endpoint with retry."""
        # Guard against URL injection via model name
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", self._model):
            raise ValueError(f"Invalid Gemini model name: {self._model!r}")

        # Convert OpenAI-style messages to Gemini format
        contents: list[dict[str, Any]] = []
        system_text: str | None = None
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_text = content
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:
                contents.append({"role": "user", "parts": [{"text": content}]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": max(0.0, min(temperature, 2.0)),
            },
        }
        if system_text:
            payload["system_instruction"] = {"parts": [{"text": system_text}]}

        url = f"{self._GEMINI_BASE}/{self._model}:generateContent"
        data = json.dumps(payload).encode("utf-8")

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                break  # success
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (429, 500, 502, 503, 504):
                    import random
                    delay = self._retry_base_delay * (2 ** attempt)
                    delay += random.uniform(0, delay * 0.3)
                    logger.info(
                        "Gemini retry %d/%d (HTTP %d), waiting %.1fs",
                        attempt + 1, self._max_retries, exc.code, delay,
                    )
                    time.sleep(delay)
                    continue
                raise
            except (urllib.error.URLError, OSError) as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_base_delay * (2 ** attempt))
                    continue
                raise
        else:
            raise RuntimeError(
                f"Gemini call failed after {self._max_retries} retries. "
                f"Last error: {last_error}"
            ) from last_error

        candidates = result.get("candidates", [])
        if not candidates:
            raise ValueError(
                f"Gemini returned no candidates. Response: {result}"
            )

        content_text = ""
        for part in candidates[0].get("content", {}).get("parts", []):
            if "text" in part:
                content_text += part["text"]

        usage = result.get("usageMetadata", {})
        return LLMResponse(
            content=content_text,
            model=self._model,
            prompt_tokens=usage.get("promptTokenCount", 0),
            completion_tokens=usage.get("candidatesTokenCount", 0),
            total_tokens=usage.get("totalTokenCount", 0),
            finish_reason=candidates[0].get("finishReason", ""),
            raw=result,
        )


class GroqTextAdapter:
    """Calls the Groq API for text generation — stdlib only, no SDK required.

    Groq exposes an OpenAI-compatible endpoint at:
        https://api.groq.com/openai/v1/chat/completions

    Used as a fallback when:
      - Gemini hits quota (HTTP 429) or is unavailable
      - All primary models have failed
    Fallback order: primary chain → Gemini → Groq
    """

    _GROQ_BASE = "https://api.groq.com/openai/v1"

    # Groq models that are appropriate for general text tasks, ordered by preference.
    _GROQ_TEXT_MODELS = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "moonshotai/kimi-k2-instruct-0905",
        "qwen/qwen3-32b",
    ]

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        timeout_sec: int = 300,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_sec
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 4096,
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> "LLMResponse":
        """Send a chat request to the Groq API with retry and model fallback."""
        # Try the configured model first, then fall back through the standard list.
        models_to_try = [self._model] + [
            m for m in self._GROQ_TEXT_MODELS if m != self._model
        ]

        last_error: Exception | None = None
        for model in models_to_try:
            try:
                return self._call_groq(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_mode=json_mode,
                )
            except urllib.error.HTTPError as exc:
                # 429 = rate limited on this model — try the next one
                if exc.code == 429:
                    logger.warning(
                        "Groq model %s rate-limited (429) — trying next model", model
                    )
                    last_error = exc
                    continue
                # 400 / 404 on a specific model — try next
                if exc.code in (400, 404):
                    logger.warning(
                        "Groq model %s unavailable (HTTP %d) — trying next model",
                        model, exc.code,
                    )
                    last_error = exc
                    continue
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

        raise RuntimeError(
            f"Groq: all models failed. Last error: {last_error}"
        ) from last_error

    def _call_groq(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> "LLMResponse":
        """Make one chat/completions call to Groq with exponential backoff retry."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": max(0.0, min(temperature, 2.0)),
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        url = f"{self._GROQ_BASE}/chat/completions"
        payload = json.dumps(body).encode("utf-8")

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "python-httpx/0.27.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (429, 500, 502, 503, 504):
                    import random
                    delay = self._retry_base_delay * (2 ** attempt)
                    delay += random.uniform(0, delay * 0.3)
                    logger.info(
                        "Groq retry %d/%d for %s (HTTP %d), waiting %.1fs",
                        attempt + 1, self._max_retries, model, exc.code, delay,
                    )
                    time.sleep(delay)
                    continue
                raise
            except (urllib.error.URLError, OSError) as exc:
                last_error = exc
                if attempt < self._max_retries - 1:
                    time.sleep(self._retry_base_delay * (2 ** attempt))
                    continue
                raise
        else:
            raise RuntimeError(
                f"Groq call failed after {self._max_retries} retries for {model}. "
                f"Last error: {last_error}"
            ) from last_error

        if "error" in data and data["error"]:
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"Groq API error: {msg}")

        if "choices" not in data or not data["choices"]:
            raise ValueError(f"Groq: unexpected response structure: {data}")

        choice = data["choices"][0]
        usage = data.get("usage", {})
        content = (choice.get("message") or {}).get("content") or ""
        return LLMResponse(
            content=content,
            model=data.get("model", model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", ""),
            truncated=(choice.get("finish_reason", "") == "length"),
            raw=data,
        )


class LLMClient:
    """Stateless OpenAI-compatible chat completion client."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._model_chain = [config.primary_model] + list(config.fallback_models)
        self._anthropic = None  # Will be set by from_rc_config if needed
        # Gemini fallback adapter — initialised in from_rc_config if key present
        self._gemini: GeminiTextAdapter | None = (
            GeminiTextAdapter(
                api_key=config.gemini_api_key,
                model=config.gemini_fallback_model or "gemini-2.5-flash",
                timeout_sec=config.timeout_sec,
                max_retries=config.max_retries,
                retry_base_delay=config.retry_base_delay,
            )
            if config.gemini_api_key
            else None
        )
        # Groq fallback adapter — fires when Gemini is rate-limited or unavailable
        self._groq: GroqTextAdapter | None = (
            GroqTextAdapter(
                api_key=config.groq_api_key,
                model=config.groq_fallback_model or "llama-3.3-70b-versatile",
                timeout_sec=config.timeout_sec,
                max_retries=config.max_retries,
                retry_base_delay=config.retry_base_delay,
            )
            if config.groq_api_key
            else None
        )
        # Modal GPU fallback — last resort when all other providers fail
        self._modal: ModalTextAdapter | None = (
            ModalTextAdapter(
                serve_url=config.modal_serve_url,
                token_id=config.modal_token_id,
                token_secret=config.modal_token_secret,
                model=config.modal_fallback_model or "meta-llama/Llama-3.3-70B-Instruct",
                timeout_sec=config.timeout_sec,
                max_retries=config.max_retries,
                retry_base_delay=config.retry_base_delay,
            )
            if config.modal_serve_url
            else None
        )

    @staticmethod
    def _normalize_wire_api(wire_api: str) -> str:
        normalized = (wire_api or "").strip().lower().replace("-", "_")
        if normalized in ("", "chat/completions", "chat_completions"):
            return "chat_completions"
        if normalized == "responses":
            return "responses"
        return normalized

    def _endpoint_path(self) -> str:
        if self._normalize_wire_api(self.config.wire_api) == "responses":
            return "/responses"
        return "/chat/completions"

    def _endpoint_url(self, base_url: str) -> str:
        return f"{base_url.rstrip('/')}{self._endpoint_path()}"

    @staticmethod
    def _supports_temperature(model: str) -> bool:
        return not any(model.startswith(prefix) for prefix in _NO_TEMPERATURE_MODELS)

    @classmethod
    def from_rc_config(cls, rc_config: Any) -> LLMClient:
        from researchclaw.llm import PROVIDER_PRESETS

        provider = getattr(rc_config.llm, "provider", "openai")
        preset = PROVIDER_PRESETS.get(provider, {})
        preset_base_url = preset.get("base_url")

        api_key = str(
            rc_config.llm.api_key or os.environ.get(rc_config.llm.api_key_env, "") or ""
        )

        # Use preset base_url if available and config doesn't override
        base_url = rc_config.llm.base_url or preset_base_url or ""

        # Preserve original URL/key before MetaClaw bridge override
        # (needed for Anthropic adapter which should always talk directly
        # to the Anthropic API, not through the OpenAI-compatible proxy).
        original_base_url = base_url
        original_api_key = api_key

        # MetaClaw bridge: if enabled, point to proxy and set up fallback
        bridge = getattr(rc_config, "metaclaw_bridge", None)
        fallback_url = ""
        fallback_api_key = ""

        if bridge and getattr(bridge, "enabled", False):
            fallback_url = base_url
            fallback_api_key = api_key
            base_url = bridge.proxy_url
            if bridge.fallback_url:
                fallback_url = bridge.fallback_url
            if bridge.fallback_api_key:
                fallback_api_key = bridge.fallback_api_key

        config = LLMConfig(
            base_url=base_url,
            api_key=api_key,
            wire_api=getattr(rc_config.llm, "wire_api", "chat_completions"),
            primary_model=rc_config.llm.primary_model or "gpt-4o",
            fallback_models=list(rc_config.llm.fallback_models or []),
            fallback_url=fallback_url,
            fallback_api_key=fallback_api_key,
            gemini_api_key=getattr(rc_config.llm, "gemini_api_key", "")
                or os.environ.get("GEMINI_API_KEY", "")
                or os.environ.get("GOOGLE_API_KEY", ""),
            gemini_fallback_model=getattr(rc_config.llm, "gemini_fallback_model", "")
                or "gemini-2.5-flash",
            groq_api_key=getattr(rc_config.llm, "groq_api_key", "")
                or os.environ.get("GROQ_API_KEY", ""),
            groq_fallback_model=getattr(rc_config.llm, "groq_fallback_model", "")
                or "llama-3.3-70b-versatile",
            modal_token_id=getattr(rc_config.llm, "modal_token_id", "")
                or os.environ.get("MODAL_TOKEN_ID", ""),
            modal_token_secret=getattr(rc_config.llm, "modal_token_secret", "")
                or os.environ.get("MODAL_TOKEN_SECRET", ""),
            modal_serve_url=getattr(rc_config.llm, "modal_serve_url", "")
                or os.environ.get("MODAL_SERVE_URL", ""),
            modal_fallback_model=getattr(rc_config.llm, "modal_fallback_model", "")
                or "meta-llama/Llama-3.3-70B-Instruct",
        )
        client = cls(config)

        # Detect Anthropic or Kimi-Anthropic provider — use original URL/key (not the
        # MetaClaw proxy URL which is OpenAI-compatible only).
        if provider in ("anthropic", "kimi-anthropic"):
            from .anthropic_adapter import AnthropicAdapter

            client._anthropic = AnthropicAdapter(
                original_base_url, original_api_key, config.timeout_sec
            )
        return client

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = False,
        system: str | None = None,
        strip_thinking: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request with retry and fallback.

        Args:
            messages: List of {role, content} dicts.
            model: Override model (skips fallback chain).
            max_tokens: Override max token count.
            temperature: Override temperature.
            json_mode: Request JSON response format.
            system: Prepend a system message.
            strip_thinking: If True, strip <think>…</think> reasoning
                tags from the response content.  Use this when the
                output will be written to paper/script artifacts but
                NOT for general chat calls (to avoid corrupting
                legitimate content).

        Returns:
            LLMResponse with content and metadata.
        """
        if system:
            messages = [{"role": "system", "content": system}] + messages

        models = [model] if model else self._model_chain
        max_tok = max_tokens or self.config.max_tokens
        temp = temperature if temperature is not None else self.config.temperature

        last_error: Exception | None = None

        for m in models:
            try:
                resp = self._call_with_retry(m, messages, max_tok, temp, json_mode)
                if strip_thinking:
                    from researchclaw.utils.thinking_tags import strip_thinking_tags

                    resp = LLMResponse(
                        content=strip_thinking_tags(resp.content),
                        model=resp.model,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        total_tokens=resp.total_tokens,
                        finish_reason=resp.finish_reason,
                        truncated=resp.truncated,
                        raw=resp.raw,
                    )
                return resp
            except Exception as exc:  # noqa: BLE001
                logger.warning("Model %s failed: %s. Trying next.", m, exc)
                last_error = exc

        # All OpenAI-compatible models exhausted — try Gemini, then Groq
        gemini_exc: Exception | None = None
        if self._gemini is not None:
            logger.warning(
                "All primary models failed (%s). Falling back to Gemini (%s).",
                last_error,
                self.config.gemini_fallback_model,
            )
            try:
                resp = self._gemini.chat(messages, max_tokens=max_tok, temperature=temp)
                if strip_thinking:
                    from researchclaw.utils.thinking_tags import strip_thinking_tags
                    resp = LLMResponse(
                        content=strip_thinking_tags(resp.content),
                        model=resp.model,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        total_tokens=resp.total_tokens,
                        finish_reason=resp.finish_reason,
                        truncated=resp.truncated,
                        raw=resp.raw,
                    )
                return resp
            except Exception as exc:  # noqa: BLE001
                gemini_exc = exc
                # Check for quota / rate-limit errors specifically
                _is_quota = isinstance(exc, urllib.error.HTTPError) and exc.code == 429
                _is_quota = _is_quota or any(
                    kw in str(exc).lower()
                    for kw in ("quota", "rate limit", "429", "exhausted", "billing")
                )
                if _is_quota:
                    logger.warning(
                        "Gemini quota/rate-limit error (%s) — trying Groq fallback.", exc
                    )
                else:
                    logger.error("Gemini fallback failed: %s", exc)

        # Groq fallback — fires when Gemini hits quota or is unavailable
        if self._groq is not None and (gemini_exc is not None or self._gemini is None):
            logger.warning(
                "Falling back to Groq (%s). Gemini error: %s",
                self.config.groq_fallback_model,
                gemini_exc,
            )
            try:
                resp = self._groq.chat(
                    messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    json_mode=json_mode,
                )
                if strip_thinking:
                    from researchclaw.utils.thinking_tags import strip_thinking_tags
                    resp = LLMResponse(
                        content=strip_thinking_tags(resp.content),
                        model=resp.model,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        total_tokens=resp.total_tokens,
                        finish_reason=resp.finish_reason,
                        truncated=resp.truncated,
                        raw=resp.raw,
                    )
                return resp
            except Exception as groq_exc:  # noqa: BLE001
                logger.error("Groq fallback also failed: %s", groq_exc)
                # Try Modal GPU as final last-resort fallback
                if self._modal is not None:
                    logger.warning(
                        "All CPU providers failed. Falling back to Modal GPU (%s).",
                        self.config.modal_fallback_model,
                    )
                    try:
                        resp = self._modal.chat(
                            messages,
                            max_tokens=max_tok,
                            temperature=temp,
                            json_mode=json_mode,
                        )
                        if strip_thinking:
                            from researchclaw.utils.thinking_tags import strip_thinking_tags
                            resp = LLMResponse(
                                content=strip_thinking_tags(resp.content),
                                model=resp.model,
                                prompt_tokens=resp.prompt_tokens,
                                completion_tokens=resp.completion_tokens,
                                total_tokens=resp.total_tokens,
                                finish_reason=resp.finish_reason,
                                truncated=resp.truncated,
                                raw=resp.raw,
                            )
                        return resp
                    except Exception as modal_exc:  # noqa: BLE001
                        logger.error("Modal GPU fallback also failed: %s", modal_exc)
                        raise RuntimeError(
                            f"All models failed (primary + Gemini + Groq + Modal GPU). "
                            f"Primary error: {last_error}. "
                            f"Gemini error: {gemini_exc}. "
                            f"Groq error: {groq_exc}. "
                            f"Modal error: {modal_exc}"
                        ) from modal_exc
                raise RuntimeError(
                    f"All models failed (primary + Gemini + Groq). "
                    f"Primary error: {last_error}. "
                    f"Gemini error: {gemini_exc}. "
                    f"Groq error: {groq_exc}"
                ) from groq_exc

        # Modal GPU fallback — fires if Groq was not configured but Gemini failed
        if self._modal is not None and gemini_exc is not None:
            logger.warning(
                "Gemini failed and Groq unavailable. Falling back to Modal GPU (%s).",
                self.config.modal_fallback_model,
            )
            try:
                resp = self._modal.chat(
                    messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    json_mode=json_mode,
                )
                if strip_thinking:
                    from researchclaw.utils.thinking_tags import strip_thinking_tags
                    resp = LLMResponse(
                        content=strip_thinking_tags(resp.content),
                        model=resp.model,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        total_tokens=resp.total_tokens,
                        finish_reason=resp.finish_reason,
                        truncated=resp.truncated,
                        raw=resp.raw,
                    )
                return resp
            except Exception as modal_exc:  # noqa: BLE001
                logger.error("Modal GPU fallback failed: %s", modal_exc)
                raise RuntimeError(
                    f"All models failed (primary + Gemini + Modal GPU). "
                    f"Primary error: {last_error}. "
                    f"Gemini error: {gemini_exc}. "
                    f"Modal error: {modal_exc}"
                ) from modal_exc

        if gemini_exc is not None:
            raise RuntimeError(
                f"All models failed (including Gemini fallback). "
                f"Primary error: {last_error}. Gemini error: {gemini_exc}"
            ) from gemini_exc

        # Modal GPU fallback — fires if neither Gemini nor Groq were configured
        if self._modal is not None:
            logger.warning(
                "No cloud fallbacks configured. Using Modal GPU (%s).",
                self.config.modal_fallback_model,
            )
            try:
                resp = self._modal.chat(
                    messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    json_mode=json_mode,
                )
                if strip_thinking:
                    from researchclaw.utils.thinking_tags import strip_thinking_tags
                    resp = LLMResponse(
                        content=strip_thinking_tags(resp.content),
                        model=resp.model,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        total_tokens=resp.total_tokens,
                        finish_reason=resp.finish_reason,
                        truncated=resp.truncated,
                        raw=resp.raw,
                    )
                return resp
            except Exception as modal_exc:  # noqa: BLE001
                logger.error("Modal GPU fallback failed: %s", modal_exc)
                raise RuntimeError(
                    f"All models failed (primary + Modal GPU). "
                    f"Primary error: {last_error}. Modal error: {modal_exc}"
                ) from modal_exc

        raise RuntimeError(
            f"All models failed. Last error: {last_error}"
        ) from last_error

    def preflight(self) -> tuple[bool, str]:
        """Quick connectivity check - one minimal chat call.

        Returns (success, message).
        Distinguishes: 401 (bad key), 403 (model forbidden),
                       404 (bad endpoint), 429 (rate limited), timeout.
        """
        is_reasoning = any(
            self.config.primary_model.startswith(p) for p in _NEW_PARAM_MODELS
        )
        min_tokens = 64 if is_reasoning else 1
        try:
            _ = self.chat(
                [{"role": "user", "content": "ping"}],
                max_tokens=min_tokens,
                temperature=0,
            )
            return True, f"OK - model {self.config.primary_model} responding"
        except urllib.error.HTTPError as e:
            status_map = {
                401: "Invalid API key",
                403: f"Model {self.config.primary_model} not allowed for this key",
                404: f"Endpoint not found: {self._endpoint_url(self.config.base_url)}",
                429: "Rate limited - try again in a moment",
            }
            msg = status_map.get(e.code, f"HTTP {e.code}")
            return False, msg
        except (urllib.error.URLError, OSError) as e:
            return False, f"Connection failed: {e}"
        except RuntimeError as e:
            # chat() wraps errors in RuntimeError; extract original HTTPError
            cause = e.__cause__
            if isinstance(cause, urllib.error.HTTPError):
                status_map = {
                    401: "Invalid API key",
                    403: f"Model {self.config.primary_model} not allowed for this key",
                    404: f"Endpoint not found: {self._endpoint_url(self.config.base_url)}",
                    429: "Rate limited - try again in a moment",
                }
                msg = status_map.get(cause.code, f"HTTP {cause.code}")
                return False, msg
            return False, f"All models failed: {e}"

    def _call_with_retry(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> LLMResponse:
        """Call with exponential backoff retry."""
        for attempt in range(self.config.max_retries):
            try:
                return self._raw_call(
                    model, messages, max_tokens, temperature, json_mode
                )
            except urllib.error.HTTPError as e:
                status = e.code
                body = ""
                try:
                    body = e.read().decode()[:500]
                except Exception:  # noqa: BLE001
                    pass

                # Non-retryable errors
                if status == 403 and "not allowed to use model" in body:
                    raise  # Model not available — let fallback handle

                # 400 is normally non-retryable, but some providers
                # (Azure OpenAI) return 400 during overload / rate-limit.
                # Retry if the body hints at a transient issue.
                if status == 400:
                    _transient_400 = any(
                        kw in body.lower()
                        for kw in (
                            "rate limit",
                            "ratelimit",
                            "overloaded",
                            "temporarily",
                            "capacity",
                            "throttl",
                            "too many",
                            "retry",
                        )
                    )
                    if not _transient_400:
                        raise  # Genuine bad request — don't retry

                # Retryable: 429 (rate limit), transient 400, 500, 502, 503, 504,
                # 529 (Anthropic overloaded)
                if status in (400, 429, 500, 502, 503, 504, 529):
                    delay = self.config.retry_base_delay * (2**attempt)
                    # Add jitter
                    import random

                    delay += random.uniform(0, delay * 0.3)
                    logger.info(
                        "Retry %d/%d for %s (HTTP %d). Waiting %.1fs.",
                        attempt + 1,
                        self.config.max_retries,
                        model,
                        status,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                raise  # Other HTTP errors
            except urllib.error.URLError:
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_base_delay * (2**attempt)
                    time.sleep(delay)
                    continue
                raise

        # All retries exhausted
        raise RuntimeError(
            f"LLM call failed after {self.config.max_retries} retries for model {model}"
        )

    def _raw_call(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        json_mode: bool,
    ) -> LLMResponse:
        """Make a single API call."""

        # Use Anthropic adapter if configured
        if self._anthropic:
            data = self._anthropic.chat_completion(
                model, messages, max_tokens, temperature, json_mode
            )
        else:
            # Original OpenAI logic
            # Copy messages to avoid mutating the caller's list (important for
            # retries and model-fallback — each attempt must start from the
            # original, un-modified messages).
            msgs = [dict(m) for m in messages]

            # MiniMax API requires temperature in [0, 1.0]
            _temp = temperature
            if "api.minimax.io" in self.config.base_url:
                _temp = max(0.0, min(_temp, 1.0))

            if self._normalize_wire_api(self.config.wire_api) == "responses":
                body = self._build_responses_body(model, msgs, max_tokens, _temp)
            else:
                body = {
                    "model": model,
                    "messages": msgs,
                }
                if self._supports_temperature(model):
                    body["temperature"] = _temp

                # Use correct token parameter based on model
                if any(model.startswith(prefix) for prefix in _NEW_PARAM_MODELS):
                    reasoning_min = 32768
                    body["max_completion_tokens"] = max(max_tokens, reasoning_min)
                else:
                    body["max_tokens"] = max_tokens

            if json_mode:
                # Many OpenAI-compatible proxies serving Claude models don't
                # support the response_format parameter and return HTTP 400.
                # Fall back to a system-prompt injection for non-OpenAI models.
                if (
                    model.startswith("claude")
                    or self._normalize_wire_api(self.config.wire_api) == "responses"
                ):
                    _json_hint = (
                        "You MUST respond with valid JSON only. "
                        "Do not include any text outside the JSON object."
                    )
                    # Prepend to existing system message or add as new one
                    if msgs and msgs[0]["role"] == "system":
                        msgs[0]["content"] = _json_hint + "\n\n" + msgs[0]["content"]
                    else:
                        msgs.insert(0, {"role": "system", "content": _json_hint})
                else:
                    body["response_format"] = {"type": "json_object"}

            payload = json.dumps(body).encode("utf-8")
            url = self._endpoint_url(self.config.base_url)

            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "User-Agent": self.config.user_agent,
            }
            # MetaClaw bridge: inject extra headers (session ID, stage info, etc.)
            headers.update(self.config.extra_headers)

            req = urllib.request.Request(url, data=payload, headers=headers)

            try:
                with urllib.request.urlopen(
                    req, timeout=self.config.timeout_sec
                ) as resp:
                    data = json.loads(resp.read())
            except (urllib.error.URLError, OSError) as exc:
                # MetaClaw bridge: fallback to direct LLM if proxy unreachable
                if self.config.fallback_url:
                    logger.warning(
                        "Primary endpoint unreachable, falling back to %s: %s",
                        self.config.fallback_url,
                        exc,
                    )
                    fallback_url = self._endpoint_url(self.config.fallback_url)
                    fallback_key = self.config.fallback_api_key or self.config.api_key
                    fallback_headers = {
                        "Authorization": f"Bearer {fallback_key}",
                        "Content-Type": "application/json",
                        "User-Agent": self.config.user_agent,
                    }
                    fallback_req = urllib.request.Request(
                        fallback_url, data=payload, headers=fallback_headers
                    )
                    with urllib.request.urlopen(
                        fallback_req, timeout=self.config.timeout_sec
                    ) as resp:
                        data = json.loads(resp.read())
                else:
                    raise

        if not isinstance(data, dict):
            raise ValueError(
                f"Malformed API response: expected JSON object, got {type(data).__name__}: {data}"
            )

        # Handle API error responses
        if "error" in data and data["error"] is not None:
            error_info = data["error"]
            if isinstance(error_info, dict):
                error_msg = str(error_info.get("message", str(error_info)))
                error_type = str(error_info.get("type", "api_error"))
            else:
                error_msg = str(error_info)
                error_type = "api_error"
            import io

            raise urllib.error.HTTPError(
                "",
                500,
                f"{error_type}: {error_msg}",
                None,
                io.BytesIO(error_msg.encode()),
            )

        if self._normalize_wire_api(self.config.wire_api) == "responses":
            return self._parse_responses_response(data, model)
        return self._parse_chat_completions_response(data, model)

    def _build_responses_body(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "input": self._messages_to_responses_input(messages),
        }
        if self._supports_temperature(model):
            body["temperature"] = temperature
        body["max_output_tokens"] = max_tokens
        return body

    def _messages_to_responses_input(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role", "user") or "user")
            content = str(message.get("content", "") or "")
            items.append(
                {
                    "role": role,
                    "content": [{"type": "input_text", "text": content}],
                }
            )
        return items

    def _parse_chat_completions_response(
        self, data: dict[str, Any], model: str
    ) -> LLMResponse:
        if "choices" not in data or not data["choices"]:
            raise ValueError(f"Malformed API response: missing choices. Got: {data}")

        choice = data["choices"][0]
        usage = data.get("usage", {})

        message = choice.get("message", {})
        content = message.get("content") or ""

        return LLMResponse(
            content=content,
            model=data.get("model", model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            finish_reason=choice.get("finish_reason", ""),
            truncated=(choice.get("finish_reason", "") == "length"),
            raw=data,
        )

    def _parse_responses_response(
        self, data: dict[str, Any], model: str
    ) -> LLMResponse:
        output_items = data.get("output")
        if not isinstance(output_items, list) or not output_items:
            raise ValueError(
                f"Malformed responses API payload: missing output. Got: {data}"
            )

        chunks: list[str] = []
        finish_reason = str(data.get("status", "") or "")
        truncated = False

        for item in output_items:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "message":
                continue
            content_items = item.get("content")
            if not isinstance(content_items, list):
                continue
            for content_item in content_items:
                if not isinstance(content_item, dict):
                    continue
                if content_item.get("type") == "output_text":
                    text = content_item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)

        incomplete_details = data.get("incomplete_details")
        if isinstance(incomplete_details, dict):
            reason = incomplete_details.get("reason")
            if isinstance(reason, str) and reason:
                finish_reason = reason
                truncated = reason in ("max_output_tokens", "content_filter")

        usage = data.get("usage", {})
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("input_tokens", 0) or 0)
            completion_tokens = int(usage.get("output_tokens", 0) or 0)
            total_tokens = int(
                usage.get("total_tokens", prompt_tokens + completion_tokens) or 0
            )

        return LLMResponse(
            content="".join(chunks),
            model=data.get("model", model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            truncated=truncated,
            raw=data,
        )


def create_client_from_yaml(yaml_path: str | None = None) -> LLMClient:
    """Create an LLMClient from the ARC config file.

    Reads base_url and api_key from config.arc.yaml's llm section.
    """
    import yaml as _yaml

    if yaml_path is None:
        yaml_path = "config.yaml"

    with open(yaml_path, encoding="utf-8") as f:
        raw = _yaml.safe_load(f)

    llm_section = raw.get("llm", {})
    api_key = str(
        os.environ.get(
            llm_section.get("api_key_env", "OPENAI_API_KEY"),
            llm_section.get("api_key", ""),
        )
        or ""
    )

    return LLMClient(
        LLMConfig(
            base_url=llm_section.get("base_url", "https://api.openai.com/v1"),
            api_key=api_key,
            wire_api=llm_section.get("wire_api", "chat_completions"),
            primary_model=llm_section.get("primary_model", "gpt-4o"),
            fallback_models=llm_section.get(
                "fallback_models", ["gpt-4.1", "gpt-4o-mini"]
            ),
        )
    )
