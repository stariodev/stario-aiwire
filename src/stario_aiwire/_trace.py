"""Spans for `Provider(tracer=...)`, named by the OpenTelemetry GenAI conventions.

`tracer` is an OpenTelemetry `Tracer` (anything with `start_span(name,
...)` whose span has `set_attribute`, `record_exception` and `end`). This
module loads only when a provider has a tracer; OpenTelemetry itself is
imported only to read `SpanKind` and `StatusCode`, and is optional.

A span covers one call: from the request to the last byte of the reply
(a stream's span ends when the block ends). Attributes:

- `gen_ai.operation.name` (`chat`, `embeddings`), `gen_ai.provider.name`,
  `gen_ai.request.model`, `gen_ai.request.max_tokens`, `gen_ai.request.temperature`;
- `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.response.finish_reasons`,
  `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`;
- `error.type` and the recorded exception when the call fails.

No prompt or answer text goes on a span.
"""

from __future__ import annotations

from typing import Any

try:  # only for the enums; a tracer that is not OpenTelemetry's works without them
    from opentelemetry.trace import SpanKind, StatusCode  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - depends on the environment
    SpanKind = StatusCode = None  # type: ignore[assignment,misc]

_MAX_TOKENS = ("max_tokens", "max_output_tokens", "max_completion_tokens")


class Span:
    """One call's span. `finish(result)` adds the reply; `fail(exc)` the error."""

    __slots__ = ("span",)

    def __init__(self, tracer: Any, provider: str, operation: str, model: str, body: Any) -> None:
        attributes: dict[str, Any] = {
            "gen_ai.operation.name": operation,
            "gen_ai.provider.name": provider,
            "gen_ai.request.model": model,
        }
        if isinstance(body, dict):
            config = body.get("generationConfig")
            source = config if isinstance(config, dict) else body
            for key in (*_MAX_TOKENS, "maxOutputTokens"):
                if isinstance(source.get(key), int):
                    attributes["gen_ai.request.max_tokens"] = source[key]
                    break
            temperature = source.get("temperature")
            if isinstance(temperature, int | float):
                attributes["gen_ai.request.temperature"] = temperature
        kwargs: dict[str, Any] = {"attributes": attributes}
        if SpanKind is not None:
            kwargs["kind"] = SpanKind.CLIENT
        self.span = tracer.start_span(f"{operation} {model}", **kwargs)

    def finish(self, result: Any) -> None:
        span = self.span
        model = getattr(result, "model", "")
        if model:
            span.set_attribute("gen_ai.response.model", model)
        reply_id = getattr(result, "id", "")
        if reply_id:
            span.set_attribute("gen_ai.response.id", reply_id)
        stop = getattr(result, "stop_raw", "") or getattr(result, "stop", "")
        if stop:
            span.set_attribute("gen_ai.response.finish_reasons", [stop])
        usage = getattr(result, "usage", None)
        if usage is not None:
            span.set_attribute("gen_ai.usage.input_tokens", usage.input)
            span.set_attribute("gen_ai.usage.output_tokens", usage.output)
        span.end()

    def fail(self, exc: BaseException) -> None:
        span = self.span
        span.set_attribute("error.type", type(exc).__qualname__)
        span.record_exception(exc)
        if StatusCode is not None:
            span.set_status(StatusCode.ERROR, str(exc)[:200])
        span.end()
