"""Small adapters for the three official SDKs. Imports are lazy for dry runs."""

from dataclasses import dataclass
from typing import Any, Optional


PROVIDERS = ("openai", "anthropic", "gemini")
KEY_VARIABLES = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
}
MODEL_VARIABLES = {
    "openai": "OPENAI_MODEL", "anthropic": "ANTHROPIC_MODEL", "gemini": "GEMINI_MODEL",
}


@dataclass
class ModelResult:
    text: str
    status: str
    finish_reason: str
    resolved_model: str
    response_id: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    raw: dict[str, Any]


def create_client(provider, api_key, timeout):
    try:
        if provider == "openai":
            from openai import OpenAI
            return OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        if provider == "anthropic":
            from anthropic import Anthropic
            return Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        if provider == "gemini":
            from google import genai
            from google.genai import types
            return genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=int(timeout * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ))
    except ImportError as error:
        raise ValueError("Install the API libraries: python -m pip install -r requirements.txt") from error
    raise ValueError(f"Unknown provider: {provider}")


def generate(provider, client, model, messages, max_tokens):
    system, user = messages[0]["content"], messages[1]["content"]
    if provider == "openai":
        response = client.responses.create(
            model=model, instructions=system, input=user,
            max_output_tokens=max_tokens, store=False,
        )
        raw = response.model_dump(mode="json")
        text = response.output_text or ""
        refusal = any(block.get("type") == "refusal" for item in raw.get("output", [])
                      for block in (item.get("content") or []))
        state = raw.get("status", "unknown")
        status = "success" if state == "completed" and text.strip() else "incomplete"
        if refusal:
            status = "refusal"
        reason = (raw.get("incomplete_details") or {}).get("reason") or state
        usage = raw.get("usage") or {}
        return ModelResult(text, status, reason, raw.get("model") or model,
                           raw.get("id", ""), usage.get("input_tokens"), usage.get("output_tokens"), raw)
    if provider == "anthropic":
        response = client.messages.create(
            model=model, system=system, messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
        )
        raw = response.model_dump(mode="json")
        text = "\n".join(block["text"] for block in raw.get("content", []) if block.get("type") == "text")
        reason = raw.get("stop_reason", "unknown")
        status = "success" if reason in ("end_turn", "stop_sequence") and text.strip() else "incomplete"
        if reason == "refusal":
            status = "refusal"
        usage = raw.get("usage") or {}
        return ModelResult(text, status, reason, raw.get("model") or model,
                           raw.get("id", ""), usage.get("input_tokens"), usage.get("output_tokens"), raw)
    if provider == "gemini":
        from google.genai import types
        config = {"system_instruction": system, "max_output_tokens": max_tokens, "candidate_count": 1}
        # Newer SDKs can continue generations automatically. Keep each trial to one call.
        if "automatic_continuation" in types.GenerateContentConfig.model_fields:
            config["automatic_continuation"] = False
        response = client.models.generate_content(
            model=model, contents=user, config=types.GenerateContentConfig(**config),
        )
        raw = response.model_dump(mode="json")
        candidates = raw.get("candidates") or []
        candidate = candidates[0] if candidates else {}
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        reason = candidate.get("finish_reason") or (raw.get("prompt_feedback") or {}).get("block_reason") or "unknown"
        status = "success" if reason == "STOP" and text.strip() else "incomplete"
        if reason in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "RECITATION", "SPII"):
            status = "blocked"
        usage = raw.get("usage_metadata") or {}
        return ModelResult(text, status, str(reason), raw.get("model_version") or model,
                           raw.get("response_id", ""), usage.get("prompt_token_count"),
                           usage.get("candidates_token_count"), raw)
    raise ValueError(f"Unknown provider: {provider}")
