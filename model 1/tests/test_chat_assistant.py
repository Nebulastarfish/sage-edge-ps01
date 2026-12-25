"""Tests for the optional assistant integration and local demo fallback."""

from __future__ import annotations

import json

import pytest

from core.chat_assistant import AssistantError, ask_assistant, assistant_status


def test_assistant_demo_mode_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    result = ask_assistant("Why did the runtime switch candidates?")
    assert result["mode"] == "demo"
    assert "registry-verified" in result["reply"]
    assert assistant_status()["configured"] is False


def test_assistant_rejects_empty_or_oversized_prompt() -> None:
    with pytest.raises(AssistantError, match="Enter a question"):
        ask_assistant("  ")
    with pytest.raises(AssistantError, match="4000 characters"):
        ask_assistant("x" * 4001)


def test_assistant_openai_response_is_parsed_without_logging_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import core.chat_assistant as assistant

    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    captured: dict[str, object] = {}

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"output_text": "Verified answer."}).encode()

    def fake_urlopen(request: object, timeout: float) -> FakeResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(assistant, "urlopen", fake_urlopen)
    result = ask_assistant("Explain the candidate switch.")
    assert result == {"mode": "chatgpt", "reply": "Verified answer."}
    assert captured["timeout"] == 25
    request = captured["request"]
    assert request.get_header("Authorization") == "Bearer test-secret"  # type: ignore[union-attr]
    payload = json.loads(request.data)  # type: ignore[union-attr]
    assert payload["model"] == "test-model"
    assert payload["input"] == "Explain the candidate switch."
