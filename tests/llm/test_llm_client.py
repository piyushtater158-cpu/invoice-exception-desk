"""Tests for llm_client.py. Unit tests use FakeLLMClient (no network). The one
real-network test is an integration test, skipped unless OPENROUTER_API_KEY is
set — never faked as passing when it didn't actually run.
"""
import os

import httpx
import pytest

from llm.llm_client import FakeLLMClient, OpenRouterClient, FixtureLLMClient, LLMCallError, OllamaClient, OpenVINOClient


def test_fake_client_returns_canned_response():
    client = FakeLLMClient(response='{"ok": true}')
    assert client.complete(system="sys", user="usr") == '{"ok": true}'


def test_fake_client_records_calls_for_assertions():
    client = FakeLLMClient(response="x")
    client.complete(system="sys-prompt", user="user-input")
    assert client.calls == [{"system": "sys-prompt", "user": "user-input"}]


def test_fake_client_can_be_configured_to_raise():
    client = FakeLLMClient(response="", raise_error=LLMCallError("simulated provider outage"))
    with pytest.raises(LLMCallError, match="simulated provider outage"):
        client.complete(system="sys", user="usr")


def test_openrouter_client_requires_api_key():
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterClient(model="openai/gpt-4o-mini", api_key=None, _env={})


def test_openrouter_client_sends_expected_request_shape(monkeypatch):
    captured = {}

    def fake_post(self, url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "hello"}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    client = OpenRouterClient(model="openai/gpt-4o-mini", api_key="test-key")
    result = client.complete(system="be terse", user="2+2?")

    assert result == "hello"
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["json"]["model"] == "openai/gpt-4o-mini"
    assert captured["json"]["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "2+2?"},
    ]
    assert captured["json"]["temperature"] == 0
    assert "response_format" not in captured["json"]


def test_ollama_client_sends_json_schema_and_disables_thinking(monkeypatch):
    captured = {}

    def fake_post(self, url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        request = httpx.Request("POST", url)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"ok": true}'}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    schema = {"title": "InvoiceFields", "type": "object", "properties": {"vendor": {"type": "string"}}}
    client = OllamaClient(model="qwen3.5:0.8b")
    result = client.complete(system="extract", user="invoice", json_schema=schema)

    assert result == '{"ok": true}'
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer ollama"
    assert captured["json"]["model"] == "qwen3.5:0.8b"
    assert captured["json"]["think"] is False
    assert captured["json"]["response_format"]["type"] == "json_schema"
    assert captured["json"]["response_format"]["json_schema"]["schema"] == schema
    assert captured["timeout"] == 180


def test_ollama_client_falls_back_to_json_object_when_schema_is_rejected(monkeypatch):
    calls = []

    def fake_post(self, url, headers=None, json=None, timeout=None):
        calls.append(json)
        request = httpx.Request("POST", url)
        if json.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={"error": "schema unsupported"}, request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"vendor": "X"}'}}]},
            request=request,
        )

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = OllamaClient(model="qwen3.5:0.8b")
    result = client.complete(system="extract", user="invoice", json_schema={"title": "InvoiceFields", "type": "object"})
    assert result == '{"vendor": "X"}'
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"]["type"] == "json_object"


class _FakeGenAI:
    class ChatHistory:
        def __init__(self, messages):
            self.messages = messages

    class GenerationConfig:
        def __init__(self):
            self.max_new_tokens = None
            self.do_sample = None
            self.structured_output_config = None
            self.enable_thinking = True

    class StructuredOutputConfig:
        def __init__(self, json_schema):
            self.json_schema = json_schema


class _FakePipeline:
    def __init__(self, text='{"vendor": "Acme"}'):
        self.text = text
        self.calls = []

    def generate(self, chat, config):
        self.calls.append({"chat": chat.messages, "schema": getattr(config.structured_output_config, "json_schema", None)})

        class Result:
            texts = [self.text]

        return Result()


def test_openvino_client_sends_chat_and_json_schema():
    pipeline = _FakePipeline()
    client = OpenVINOClient(model="unused", pipeline=pipeline, genai_module=_FakeGenAI)
    schema = {"title": "InvoiceFields", "type": "object"}
    result = client.complete(system="extract", user="invoice", json_schema=schema)
    assert result == '{"vendor": "Acme"}'
    assert pipeline.calls[0]["chat"][0]["content"] == "extract"
    assert pipeline.calls[0]["chat"][1]["content"] == "invoice"
    assert '"title": "InvoiceFields"' in pipeline.calls[0]["schema"]


def test_openvino_client_device_cpu_passes_through_unchanged():
    # The Cloud Run deploy's production default is device="CPU" (Dockerfile's
    # LOCAL_DEVICE=CPU) -- never exercised anywhere before this (every prior
    # test, and eval_local.py's --include-npu sweep, only ever used NPU/GPU).
    # Confirms a lowercase "cpu" is uppercased and stored like any other
    # device, and that complete() runs end to end for it with no NPU-only
    # branch (_load_pipeline's MAX_PROMPT_LEN/FAST_COMPILE extras only apply
    # when self.device == "NPU") getting in the way.
    client = OpenVINOClient(model="unused", device="cpu", pipeline=_FakePipeline(), genai_module=_FakeGenAI)
    assert client.device == "CPU"
    result = client.complete(system="extract", user="invoice")
    assert result == '{"vendor": "Acme"}'


def test_openrouter_client_raises_llm_call_error_on_http_failure(monkeypatch):
    def fake_post(self, url, headers=None, json=None, timeout=None):
        request = httpx.Request("POST", url)
        return httpx.Response(500, json={"error": "server error"}, request=request)

    monkeypatch.setattr(httpx.Client, "post", fake_post)

    client = OpenRouterClient(model="openai/gpt-4o-mini", api_key="test-key")
    with pytest.raises(LLMCallError):
        client.complete(system="sys", user="usr")


def test_fixture_client_returns_exact_match_by_user_prompt():
    client = FixtureLLMClient(responses={"invoice text A": "response A", "invoice text B": "response B"})
    assert client.complete(system="sys", user="invoice text A") == "response A"
    assert client.complete(system="sys", user="invoice text B") == "response B"


def test_fixture_client_raises_clearly_on_unknown_prompt():
    """Fail loudly on a lookup miss — never silently return a wrong canned
    response. This is fixture mode, not a guess."""
    client = FixtureLLMClient(responses={"known": "ok"})
    with pytest.raises(LLMCallError, match="no fixture response"):
        client.complete(system="sys", user="unknown prompt")


def test_fixture_client_is_never_confused_with_a_real_provider():
    """Structural guard: fixture mode must be clearly labeled so it can never be
    mistaken for a real LLM call result (Claims Need Evidence: never pass a mock
    off as a live check)."""
    client = FixtureLLMClient(responses={"x": "y"})
    assert client.is_fixture is True


@pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"),
    reason="OPENROUTER_API_KEY not set — real integration test skipped, not faked",
)
def test_openrouter_client_real_call_integration():
    """Real network call. Only runs when a key is actually configured."""
    client = OpenRouterClient(model=os.environ.get("EVAL_MODEL", "openai/gpt-4o-mini"))
    result = client.complete(
        system="Reply with exactly the digit 4 and nothing else.",
        user="What is 2+2?",
    )
    assert "4" in result
