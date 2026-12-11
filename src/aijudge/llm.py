"""Thin wrapper around the Anthropic SDK used by both the bot under test and the judge."""

from __future__ import annotations

import copy
import time
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Server-side refusal fallback: if the primary model declines, the API re-runs the
# request on a fallback model inside the same call.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# JSON-schema keywords that structured outputs does not need / accept.
_UNSUPPORTED_SCHEMA_KEYS = {"title", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "default"}


class LLMError(RuntimeError):
    pass


class LLMResponse(BaseModel):
    text: str
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int


class ClaudeClient:
    def __init__(self, model: str, effort: str = "medium", client: anthropic.Anthropic | None = None) -> None:
        self.model = model
        self.effort = effort
        self._client = client or anthropic.Anthropic()

    def complete(self, system: str, user: str, max_tokens: int = 16000) -> LLMResponse:
        return self._create(system, user, {"effort": self.effort}, max_tokens)

    def complete_structured(self, system: str, user: str, schema: type[T], max_tokens: int = 16000) -> tuple[T, LLMResponse]:
        output_config = {
            "effort": self.effort,
            "format": {"type": "json_schema", "schema": to_output_schema(schema)},
        }
        response = self._create(system, user, output_config, max_tokens)
        return schema.model_validate_json(response.text), response

    def _create(self, system: str, user: str, output_config: dict[str, Any], max_tokens: int) -> LLMResponse:
        start = time.perf_counter()
        message = self._client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config=output_config,
            betas=[_FALLBACK_BETA],
            fallbacks="default",
        )
        latency_ms = (time.perf_counter() - start) * 1000
        if message.stop_reason == "refusal":
            raise LLMError(f"model refused the request (request id {message._request_id})")
        if message.stop_reason == "max_tokens":
            raise LLMError(f"response truncated at max_tokens={max_tokens} (request id {message._request_id})")
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=message.model,
            latency_ms=latency_ms,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )


def to_output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Turn a Pydantic model into a strict JSON schema for structured outputs."""
    schema = copy.deepcopy(model.model_json_schema())

    def clean(node: Any) -> Any:
        if isinstance(node, dict):
            node = {k: clean(v) for k, v in node.items() if k not in _UNSUPPORTED_SCHEMA_KEYS}
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            return node
        if isinstance(node, list):
            return [clean(v) for v in node]
        return node

    return clean(schema)
