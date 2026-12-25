"""Optional ChatGPT-backed project helper with a no-key local demo mode."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SYSTEM_INSTRUCTIONS = (
    "You are the SAGE-EDGE engineering assistant. Help explain model orchestration, "
    "candidate trade-offs, telemetry provenance, and safe debugging. Do not claim "
    "measurements or hardware validation that the user did not provide. Keep answers concise."
)
MAX_PROMPT_CHARS = 4000


class AssistantError(RuntimeError):
    """Safe user-facing assistant configuration or upstream error."""


def assistant_status() -> dict[str, str | bool]:
    configured = bool(os.getenv("OPENAI_API_KEY", "").strip())
    return {
        "mode": "chatgpt" if configured else "demo",
        "configured": configured,
        "model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
    }


def _demo_reply(prompt: str) -> str:
    lower = prompt.lower()
    if any(term in lower for term in ("energy", "power", "watt")):
        return (
            "SAGE-EDGE currently uses estimated energy from its configured active-power "
            "assumption. Keep it labeled ESTIMATED; use a calibrated external meter before "
            "calling it measured. Compare candidates under the same workload and host."
        )
    if any(term in lower for term in ("candidate", "switch", "adapt", "model")):
        return (
            "Check the full orchestration chain: confirm the candidate is registry-verified, "
            "show the constraint decision and reason, then verify inference on the selected "
            "artifact. Keep infeasible and recovery events visible in the run log."
        )
    return (
        "Local demo mode is active because OPENAI_API_KEY is not configured. I can still "
        "help with SAGE-EDGE basics: inspect a run ID, candidate decision, test output, or "
        "metric provenance. Configure a server-side API key to enable ChatGPT responses."
    )


def ask_assistant(prompt: str) -> dict[str, str]:
    text = prompt.strip()
    if not text:
        raise AssistantError("Enter a question first.")
    if len(text) > MAX_PROMPT_CHARS:
        raise AssistantError(f"Question must be {MAX_PROMPT_CHARS} characters or fewer.")

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return {"mode": "demo", "reply": _demo_reply(text)}

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini"
    payload = json.dumps(
        {
            "model": model,
            "instructions": SYSTEM_INSTRUCTIONS,
            "input": text,
            "max_output_tokens": 500,
        }
    ).encode("utf-8")
    request = Request(
        "https://api.openai.com/v1/responses",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=25) as response:
            data: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        # Do not expose request headers, credentials, or raw provider response bodies.
        raise AssistantError(f"ChatGPT request failed (HTTP {exc.code}). Check API access and model configuration.") from None
    except (URLError, TimeoutError, OSError):
        raise AssistantError("ChatGPT is unreachable or timed out. Try again or use local demo mode.") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise AssistantError("ChatGPT returned an unreadable response. Try again.") from None

    output_text = data.get("output_text")
    if not isinstance(output_text, str) or not output_text.strip():
        parts: list[str] = []
        for item in data.get("output", []):
            for content in item.get("content", []) if isinstance(item, dict) else []:
                if isinstance(content, dict) and content.get("type") == "output_text":
                    parts.append(str(content.get("text", "")))
        output_text = "\n".join(parts)
    if not output_text.strip():
        raise AssistantError("ChatGPT returned no text. Try a shorter question.")
    return {"mode": "chatgpt", "reply": output_text.strip()}
