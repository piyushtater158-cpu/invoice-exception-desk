"""Provider-agnostic LLM client interface, so extraction.py/explainer.py never
depend on a specific vendor SDK. Real calls go through an OpenAI-compatible
HTTP API: OpenRouter in the cloud, or a local Ollama server. OpenVINOClient
runs a local IR model on CPU, the Arc GPU, or Intel AI Boost (NPU).
FakeLLMClient is for unit tests: no network, ever.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

import httpx

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_DUMMY_KEY = "ollama"
OPENVINO_CACHE_DIR = str(Path(__file__).resolve().parent / "models" / "openvino" / "npu_cache")


class LLMCallError(Exception):
    """Raised when a provider call fails (HTTP error, timeout, malformed response).
    Callers (extraction.py's confidence routing) catch this and treat it the same
    as a hard extraction exception — never let it propagate and crash a batch run."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str: ...


class FakeLLMClient:
    """Test double. Records every call for assertions; can be configured to
    return a canned response or raise a given error."""

    def __init__(self, response: str = "", raise_error: Exception | None = None):
        self.response = response
        self.raise_error = raise_error
        self.calls: list[dict] = []

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str:
        call = {"system": system, "user": user}
        if json_schema is not None:
            call["json_schema"] = json_schema
        self.calls.append(call)
        if self.raise_error is not None:
            raise self.raise_error
        return self.response


class FixtureLLMClient:
    """Offline demo mode: exact-match lookup of canned responses by user prompt,
    built from golden_cases.json's own ground truth. Used only when
    DEMO_FIXTURE_MODE=1 is explicitly set (never a silent fallback when a real
    key is simply missing — see app.py's startup check) so a reviewer can never
    mistake fixture output for a real LLM call. `is_fixture` lets app.py label
    the UI accordingly, and raises loudly on an unrecognized prompt rather than
    guessing."""

    is_fixture = True

    def __init__(self, responses: dict[str, str]):
        self.responses = responses

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str:
        if user not in self.responses:
            raise LLMCallError(f"FixtureLLMClient: no fixture response registered for this prompt (first 80 chars): {user[:80]!r}")
        return self.responses[user]


class OpenAICompatibleClient:
    """Chat-completions adapter for any OpenAI-compatible server."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float = 60,
        disable_thinking: bool = False,
        provider_label: str = "OpenAI-compatible",
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.disable_thinking = disable_thinking
        self.provider_label = provider_label

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str:
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": str(json_schema.get("title") or "response"),
                    "schema": json_schema,
                },
            }
        if self.disable_thinking:
            # Qwen3.5 thinks by default; extraction/judge need a JSON object,
            # not a reasoning trace. Ollama accepts both the native flag and
            # the OpenAI-compat reasoning_effort field.
            payload["think"] = False
            payload["reasoning_effort"] = "none"

        try:
            with httpx.Client() as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                    timeout=self.timeout,
                )
                if (
                    json_schema is not None
                    and response.status_code in (400, 422)
                ):
                    # Some local models reject json_schema; retry as json_object
                    # so the sweep can still score parseable output.
                    fallback = dict(payload)
                    fallback["response_format"] = {"type": "json_object"}
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=fallback,
                        timeout=self.timeout,
                    )
        except httpx.HTTPError as e:
            raise LLMCallError(f"{self.provider_label} request failed: {e}") from e

        if response.status_code != 200:
            raise LLMCallError(
                f"{self.provider_label} returned HTTP {response.status_code}: {response.text[:500]}"
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError, TypeError) as e:
            raise LLMCallError(f"Unexpected {self.provider_label} response shape: {e}") from e
        if content is None:
            raise LLMCallError(f"{self.provider_label} returned an empty message content")
        return content


class OpenRouterClient(OpenAICompatibleClient):
    """Real adapter. Any OpenRouter model string works (e.g. 'openai/gpt-4o-mini',
    'anthropic/claude-haiku-4.5', 'google/gemini-2.0-flash-001') — model choice is
    a runtime parameter, not hardcoded, so eval_prompts.py can sweep candidates."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = OPENROUTER_BASE_URL,
        _env: dict | None = None,
    ):
        env = _env if _env is not None else os.environ
        resolved_key = api_key or env.get("OPENROUTER_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY not set. Set it as an environment variable "
                "(never paste a key directly into a chat/log) before using OpenRouterClient."
            )
        super().__init__(
            model=model,
            api_key=resolved_key,
            base_url=base_url,
            timeout=60,
            disable_thinking=False,
            provider_label="OpenRouter",
        )


class OllamaClient(OpenAICompatibleClient):
    """Local Ollama adapter. No real API key: the dummy value is required by the
    OpenAI-compat endpoint and ignored by the local server."""

    def __init__(
        self,
        model: str,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = 180,
    ):
        super().__init__(
            model=model,
            api_key=OLLAMA_DUMMY_KEY,
            base_url=base_url,
            timeout=timeout,
            disable_thinking=True,
            provider_label="Ollama",
        )


class OpenVINOClient:
    """Local OpenVINO GenAI adapter. Default device is Intel AI Boost (NPU).

    The NPU path needs an OpenVINO IR directory, not an Ollama GGUF tag, and
    NPU compiles are cached under models/openvino/npu_cache. JSON schema
    constraints use GenAI structured output when a schema is supplied.
    """

    def __init__(
        self,
        model: str,
        device: str = "NPU",
        cache_dir: str | None = None,
        max_prompt_len: int = 1536,
        min_response_len: int = 256,
        max_new_tokens: int = 256,
        pipeline=None,
        genai_module=None,
    ):
        self.model = model
        self.device = device.upper()
        self.cache_dir = cache_dir or OPENVINO_CACHE_DIR
        self.max_prompt_len = max_prompt_len
        self.min_response_len = min_response_len
        self.max_new_tokens = max_new_tokens
        self._pipeline = pipeline
        self._ov_genai = genai_module

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            import openvino_genai as ov_genai
        except ImportError as e:
            raise LLMCallError(
                "OpenVINO GenAI is not installed. pip install openvino openvino-genai"
            ) from e
        model_path = Path(self.model)
        if not model_path.exists():
            raise LLMCallError(f"OpenVINO model directory not found: {self.model}")
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        config = {"CACHE_DIR": self.cache_dir}
        if self.device == "NPU":
            config.update(
                {
                    "MAX_PROMPT_LEN": self.max_prompt_len,
                    "MIN_RESPONSE_LEN": self.min_response_len,
                    "GENERATE_HINT": "FAST_COMPILE",
                }
            )
        try:
            self._pipeline = ov_genai.LLMPipeline(str(model_path), self.device, **config)
        except Exception as e:
            raise LLMCallError(f"OpenVINO {self.device} load failed for {self.model}: {e}") from e
        self._ov_genai = ov_genai
        return self._pipeline

    def _genai(self):
        if self._ov_genai is not None:
            return self._ov_genai
        try:
            import openvino_genai as ov_genai
        except ImportError as e:
            raise LLMCallError(
                "OpenVINO GenAI is not installed. pip install openvino openvino-genai"
            ) from e
        self._ov_genai = ov_genai
        return ov_genai

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str:
        pipeline = self._load_pipeline()
        ov_genai = self._genai()

        chat = ov_genai.ChatHistory(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = self.max_new_tokens
        config.do_sample = False
        if hasattr(config, "enable_thinking"):
            config.enable_thinking = False
        if json_schema is not None:
            config.structured_output_config = ov_genai.StructuredOutputConfig(
                json_schema=json.dumps(json_schema)
            )
        try:
            result = pipeline.generate(chat, config)
        except Exception as e:
            raise LLMCallError(f"OpenVINO {self.device} generate failed: {e}") from e
        if hasattr(result, "texts"):
            content = result.texts[0]
        else:
            content = str(result)
        if not content:
            raise LLMCallError(f"OpenVINO {self.device} returned an empty message")
        return content
