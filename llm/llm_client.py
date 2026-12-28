"""Provider-agnostic LLM client interface, so extraction.py/explainer.py never
depend on a specific vendor SDK. Every real call stays local: an OpenAI-
compatible HTTP API against a local Ollama server, or OpenVINOClient running
a local IR model in-process on CPU, the Arc GPU, or Intel AI Boost (NPU).
No client in this module ever makes a network call to an external model
provider. FakeLLMClient is for unit tests: no network, ever.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import httpx

from paths import MODELS_DIR, resolve_under_project_root

OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_DUMMY_KEY = "ollama"
OPENVINO_CACHE_DIR = str(MODELS_DIR / "openvino" / "npu_cache")


class LLMCallError(Exception):
    """Raised when a provider call fails (HTTP error, timeout, malformed response).
    Callers (extraction.py's confidence routing) catch this and treat it the same
    as a hard extraction exception — never let it propagate and crash a batch run."""


class LLMClient(Protocol):
    # True only for FixtureLLMClient (offline demo mode) -- core/pipeline.py
    # and ingestion/document_types.py read this directly to label explanations
    # "fixture" vs "llm" and to skip the judge pass, so every implementation
    # declares it explicitly rather than callers falling back to a guessed
    # default for whichever client forgot to.
    is_fixture: bool

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str: ...


class FakeLLMClient:
    """Test double. Records every call for assertions; can be configured to
    return a canned response or raise a given error."""

    is_fixture = False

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
    LLM_PROVIDER=fixture or DEMO_FIXTURE_MODE=1 is explicitly set (never a
    silent fallback — a missing provider defaults to the local OpenVINO
    model) so a reviewer can never mistake fixture output for a real LLM
    call. `is_fixture` lets app.py label the UI accordingly, and raises
    loudly on an unrecognized prompt rather than guessing."""

    is_fixture = True

    def __init__(self, responses: dict[str, str]):
        self.responses = responses

    def complete(self, system: str, user: str, json_schema: dict | None = None) -> str:
        if user not in self.responses:
            raise LLMCallError(f"FixtureLLMClient: no fixture response registered for this prompt (first 80 chars): {user[:80]!r}")
        return self.responses[user]


_HTTP_BAD_REQUEST = 400
_HTTP_UNPROCESSABLE = 422


class OpenAICompatibleClient:
    """Chat-completions adapter for any OpenAI-compatible server."""

    is_fixture = False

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

    def _post(self, client: httpx.Client, payload: dict) -> httpx.Response:
        return client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )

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
                response = self._post(client, payload)
                if json_schema is not None and response.status_code in (_HTTP_BAD_REQUEST, _HTTP_UNPROCESSABLE):
                    # Some local models reject json_schema; retry as json_object
                    # so the sweep can still score parseable output.
                    fallback = {**payload, "response_format": {"type": "json_object"}}
                    response = self._post(client, fallback)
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
    """Local OpenVINO GenAI adapter. Default device is CPU, matching
    app.py and the Cloud Run image; NPU and GPU remain explicit options.

    The NPU path needs an OpenVINO IR directory, not an Ollama GGUF tag, and
    NPU compiles are cached under models/openvino/npu_cache. JSON schema
    constraints use GenAI structured output when a schema is supplied.
    """

    is_fixture = False

    def __init__(
        self,
        model: str,
        device: str = "CPU",
        cache_dir: str | None = None,
        max_prompt_len: int = 1536,
        min_response_len: int = 256,
        max_new_tokens: int = 256,
        pipeline=None,
        genai_module=None,
    ):
        # Resolved once here, not by every caller -- app.py used to repeat
        # this same "relative to PROJECT_ROOT" resolution before constructing
        # this class.
        self.model = str(resolve_under_project_root(model))
        self.device = device.upper()
        self.cache_dir = cache_dir or OPENVINO_CACHE_DIR
        self.max_prompt_len = max_prompt_len
        self.min_response_len = min_response_len
        self.max_new_tokens = max_new_tokens
        self._pipeline = pipeline
        self._ov_genai = genai_module

    @staticmethod
    def _import_openvino_genai():
        try:
            import openvino_genai as ov_genai
        except ImportError as e:
            raise LLMCallError(
                "OpenVINO GenAI is not installed. pip install openvino openvino-genai"
            ) from e
        return ov_genai

    def _load_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        ov_genai = self._import_openvino_genai()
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
        self._ov_genai = self._import_openvino_genai()
        return self._ov_genai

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
        texts = getattr(result, "texts", None)
        if texts is not None:
            if not texts or not texts[0]:
                raise LLMCallError(f"OpenVINO {self.device} returned an empty message")
            return texts[0]
        content = str(result)
        if not content:
            raise LLMCallError(f"OpenVINO {self.device} returned an empty message")
        return content
