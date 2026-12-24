"""What every vendor adapter shares.

An adapter does no I/O. For each call it builds a `Request` (a plain value
the user can read and change) and parses the vendor's JSON into a result.
For a stream it gives a `StreamState` that turns server-sent events into
`Event`s and a final `Reply`. The `Provider` sends; the adapter translates.

The rule for settings: a setting goes to the vendor's field for it. Where
the vendor's API has no such field, the adapter raises `ValueError` before
a request. The adapter never checks values or model names: the vendor knows
better, and a copy here goes stale.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from stario.json import loads as json_loads

from stario_aiwire._errors import AIWireError, APIError, UnsupportedError, error_class
from stario_aiwire._parts import Audio, Document, Image, Message, Text, Thinking, ToolCall
from stario_aiwire._request import Request
from stario_aiwire._results import (
    Embeddings,
    Event,
    Images,
    ModelInfo,
    Reply,
    TextDelta,
    ThinkingDelta,
    TokenCount,
    ToolCallDelta,
    Transcript,
    Usage,
    VendorEvent,
)
from stario_aiwire._tools import Tool


@dataclass(slots=True)
class Call:
    """One chat turn in vendor-neutral terms. `None` means "not set": the
    adapter sends nothing for it (a `0` is sent as `0`)."""

    model: str
    system: str | None
    messages: list[Message]
    max_tokens: int | None = None
    temperature: float | None = None
    stop_sequences: Sequence[str] | None = None
    effort: str | None = None
    thinking: bool = False
    tools: Sequence[Tool | dict[str, Any]] = ()
    tool_choice: str | dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    output_name: str = "output"
    cache: bool = False
    stream: bool = False


@dataclass(slots=True)
class ImageCall:
    model: str
    prompt: str
    images: Sequence[Image] = ()
    mask: Image | None = None
    size: str | None = None
    aspect_ratio: str | None = None
    quality: str | None = None
    n: int | None = None
    background: str | None = None
    format: str | None = None


@dataclass(slots=True)
class SpeechCall:
    model: str
    text: str
    voice: str
    format: str | None = None
    instructions: str | None = None
    speed: float | None = None


@dataclass(slots=True)
class TranscribeCall:
    model: str
    audio: Audio
    language: str | None = None
    prompt: str | None = None
    detailed: bool = False


class StreamState(Protocol):
    done: bool  # the vendor's final event arrived

    def feed(self, event: str, data: Any, out: list[Event]) -> None:
        """Take one server-sent event; append what the caller sees to `out`.
        Every event that is not a delta becomes a `VendorEvent`."""
        ...

    def finish(self) -> Reply:
        """The reply, built from the events (its `raw` is the vendor JSON it rebuilt)."""
        ...


class Adapter:
    """The base of every vendor adapter. A call the vendor does not offer raises
    `AIWireError` naming the vendor, before a request."""

    vendor: str = ""

    def _none(self, what: str) -> AIWireError:
        return UnsupportedError(f"{self.vendor} has no {what} API in stario-aiwire")

    # -- every vendor ------------------------------------------------------------

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        raise NotImplementedError

    def error(self, status: int | None, data: Any, headers: Any) -> APIError:
        return vendor_error(self.vendor, status, data, headers)

    # -- chat turns --------------------------------------------------------------

    def chat_request(self, call: Call) -> Request:
        raise NotImplementedError

    def reply(self, data: Any) -> Reply:
        raise NotImplementedError

    def stream_state(self) -> StreamState:
        raise NotImplementedError

    # A stream that is not server-sent events (Bedrock's AWS event stream)
    # sets this: a function from Stario's response to `(event name, JSON
    # value)` pairs, which `Stream` feeds to the state. `None`: SSE, read
    # by Stario's C reader on the fast path.
    decode_stream: Any = None

    # The vendor's own batch routes work on this host (`provider.batches`).
    # The cloud hosts set it False: their batch services differ.
    batches: bool = True

    # Read `retry_after` from a 429 JSON body when the header is missing (Databricks).
    body_retry_after: bool = False

    # -- the calls that are not chat turns ---------------------------------------------

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        raise self._none("token counting")

    def token_count(self, data: Any) -> TokenCount:
        raise self._none("token counting")

    def embed_request(self, model: str, texts: Sequence[str], dimensions: int | None) -> Request:
        raise self._none("embeddings")

    def embeddings(self, data: Any) -> Embeddings:
        raise self._none("embeddings")

    def image_request(self, call: ImageCall) -> Request:
        raise self._none("image generation")

    def images(self, data: Any) -> Images:
        raise self._none("image generation")

    def transcribe_request(self, call: TranscribeCall) -> Request:
        raise self._none("speech-to-text")

    def transcript(self, data: Any) -> Transcript:
        raise self._none("speech-to-text")

    def speech_request(self, call: SpeechCall) -> Request:
        raise self._none("text-to-speech")

    def speech(self, data: Any, headers: Any, call: SpeechCall) -> Audio:
        raise self._none("text-to-speech")

    def models_request(self, cursor: str | None) -> Request:
        raise self._none("model listing")

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        raise self._none("model listing")


# -- helpers --------------------------------------------------------------------------


def no_field(vendor: str, setting: str, hint: str = "") -> UnsupportedError:
    """The error for a setting the vendor's API has no field for."""
    tail = f" ({hint})" if hint else ""
    return UnsupportedError(f"the {vendor} API has no field for {setting}{tail}")


def own(part: Any, vendor: str) -> bool:
    """Whether a part goes back to `vendor` as its exact block."""
    return part.vendor == vendor and part.raw is not None


def parse_arguments(text: str) -> tuple[dict[str, Any], str | None]:
    """Tool call arguments from their JSON text: `(arguments, None)`, or
    `({}, text)` when the text is not a JSON object (an output limit cut it)."""
    if not text:
        return {}, None
    try:
        value = json_loads(text)
    except ValueError:
        return {}, text
    return (value, None) if isinstance(value, dict) else ({}, text)


def parse_retry_after(headers: Any) -> float | None:
    import math

    ms = headers.get("retry-after-ms")
    if ms:
        try:
            val = float(ms) / 1000
            if math.isfinite(val):
                return val
        except ValueError:
            pass
    value = headers.get("retry-after")
    if value:
        try:
            val = float(value)
            return val if math.isfinite(val) else None
        except ValueError:
            return None  # an HTTP date: rare from model vendors
    return None


def vendor_error(vendor: str, status: int | None, data: Any, headers: Any) -> APIError:
    """An `APIError` from the usual shapes: `{"error": {"type"|"status"|"code", "message"}}`."""
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]  # some hosts wrap the error in a list
    message = kind = request_id = ""
    if isinstance(data, dict):
        err = data.get("error", data)
        if isinstance(err, dict):
            message = str(err.get("message") or "")
            kind = str(err.get("type") or err.get("status") or err.get("code") or "")
        elif isinstance(err, str):
            message = err
        request_id = str(data.get("request_id") or "")
    elif isinstance(data, str | bytes):
        text = data.decode("utf-8", "replace") if isinstance(data, bytes) else data
        message = text[:500]
    retry_after = None
    if headers is not None:
        request_id = (
            request_id
            or headers.get("request-id")
            or headers.get("x-request-id")
            or headers.get("x-goog-request-id")
            or ""
        )
        retry_after = parse_retry_after(headers)
    cls = error_class(status) if status is not None else _KIND_CLASSES.get(kind, APIError)
    return cls(
        message or "no message",
        status=status,
        kind=kind,
        request_id=request_id,
        retry_after=retry_after,
        headers=headers,
        body=data,
        vendor=vendor,
    )


# Error types that arrive inside a stream (no HTTP status), by the vendor's kind.
_KIND_CLASSES: dict[str, type[APIError]] = {}


def _kinds() -> None:
    from stario_aiwire._errors import OverloadedError, RateLimitError, ServerError

    _KIND_CLASSES.update(
        {
            "overloaded_error": OverloadedError,
            "rate_limit_error": RateLimitError,
            "rate_limit_exceeded": RateLimitError,
            "RESOURCE_EXHAUSTED": RateLimitError,
            "UNAVAILABLE": OverloadedError,
            "api_error": ServerError,
            "server_error": ServerError,
            "INTERNAL": ServerError,
        }
    )


_kinds()


# -- answers of another shape ---------------------------------------------------------

# What reading JSON of another shape than the vendor's API documents raises:
# a missing key, a list where a dict was, a string where a number was, too deep.
SHAPE_ERRORS = (LookupError, TypeError, AttributeError, ValueError, ArithmeticError, RecursionError)


def malformed(vendor: str, exc: BaseException, data: Any) -> AIWireError:
    """The error for an answer that is not in the shape the vendor's API documents
    (not JSON, a field of the wrong type). The parse error is its `__cause__`."""
    try:
        shown = repr(data[:300] if isinstance(data, bytes | str) else data)
    except RecursionError:
        shown = f"a {type(data).__name__} nested too deep"
    return AIWireError(
        f"the {vendor} answer is not in the shape its API documents "
        f"({type(exc).__name__}: {str(exc)[:200]}): {shown[:300]}"
    )


def _wrong(what: str, value: Any, kind: str) -> TypeError:
    return TypeError(f"{what} is a {type(value).__name__}, not {kind}")


def _number(what: str, value: Any) -> None:
    if not isinstance(value, int | float):
        raise _wrong(what, value, "a number")


def _usage(usage: Usage) -> None:
    for name in ("input", "output", "cache_read", "cache_write", "reasoning"):
        _number(f"usage.{name}", getattr(usage, name))


def _bytes_part(part: Image | Audio | Document) -> None:
    if type(part.media_type) is not str:
        raise _wrong("a media type", part.media_type, "a str")
    if type(part) is Image and part.url is not None:
        if type(part.url) is not str:
            raise _wrong("an image url", part.url, "a str")
        return
    data = part.base64()  # what the vendor sent, kept as it came
    if type(data) is not str:
        raise _wrong("base64 data", data, "a str")


def _parts(parts: Sequence[Any]) -> None:
    for p in parts:
        kind = type(p)
        if kind is Text or kind is Thinking:
            if type(p.text) is not str:
                raise _wrong("a text", p.text, "a str")
        elif kind is ToolCall:
            if type(p.id) is not str or type(p.name) is not str:
                raise _wrong(
                    "a tool call id or name", p.name if type(p.id) is str else p.id, "a str"
                )
            if type(p.arguments) is not dict:
                raise _wrong("tool call arguments", p.arguments, "an object")
        elif kind is Image or kind is Audio or kind is Document:
            _bytes_part(p)


def checked[T](result: T) -> T:
    """`result`, when each typed field has the type it promises; else `TypeError`.

    A vendor that sends a list where its API documents a string must not
    leave a `Reply` that fails later, in the app's own code."""
    if type(result) is Reply:
        _parts(result.message.parts)
        _usage(result.usage)
        for what in ("stop_raw", "model", "id"):
            if type(getattr(result, what)) is not str:
                raise _wrong(f"the reply's {what}", getattr(result, what), "a str")
    elif type(result) is TokenCount:
        if type(result.tokens) is not int:
            raise _wrong("a token count", result.tokens, "an int")
    elif type(result) is Embeddings:
        _usage(result.usage)
        if type(result.model) is not str:
            raise _wrong("the model", result.model, "a str")
    elif type(result) is Images:
        _parts(result.images)
        _usage(result.usage)
        if type(result.text) is not str or type(result.model) is not str:
            raise _wrong("the images' text or model", result.text, "a str")
    elif type(result) is Transcript:
        _usage(result.usage)
        if type(result.text) is not str or type(result.language) is not str:
            raise _wrong("a transcript's text or language", result.text, "a str")
        if result.duration is not None:
            _number("a transcript's duration", result.duration)
        if type(result.segments) is not list:
            raise _wrong("a transcript's segments", result.segments, "a list")
    elif type(result) is Audio:
        _bytes_part(result)
    elif type(result) is tuple:  # a page of models: (models, cursor)
        models, cursor = cast(tuple[list[ModelInfo], Any], result)
        if cursor is not None and type(cursor) is not str:
            raise _wrong("a page cursor", cursor, "a str")
        for m in models:
            if type(m.id) is not str or type(m.name) is not str:
                raise _wrong("a model's id or name", m.id, "a str")
            for limit in (m.input_tokens, m.output_tokens):
                if limit is not None and type(limit) is not int:
                    raise _wrong("a model's token limit", limit, "an int")
    return result


def checked_event(event: Event) -> None:
    """Raise `TypeError` for a stream event whose fields have the wrong type."""
    kind = type(event)
    if kind is TextDelta or kind is ThinkingDelta:
        if type(event.text) is not str:  # type: ignore[union-attr]
            raise _wrong("a text delta", event.text, "a str")  # type: ignore[union-attr]
    elif kind is ToolCallDelta:
        e = cast(ToolCallDelta, event)
        if type(e.index) is not int:
            raise _wrong("a tool call index", e.index, "an int")
        if type(e.id) is not str or type(e.name) is not str or type(e.arguments) is not str:
            raise _wrong("a tool call delta", e, "str fields")
    elif type(cast(VendorEvent, event).type) is not str:
        raise _wrong("an event type", cast(VendorEvent, event).type, "a str")


def tool_name_choice(choice: str | dict[str, Any]) -> str | None:
    """The tool name a `tool_choice` string names, or None for auto/none/required."""
    if isinstance(choice, str) and choice not in ("auto", "none", "required"):
        return choice
    return None


_DATED = re.compile(r"_\d{8}$")
_GEMINI_KEYS = frozenset(
    {
        "google_search", "googleSearch", "google_search_retrieval", "googleSearchRetrieval",
        "code_execution", "codeExecution", "url_context", "urlContext", "google_maps",
        "googleMaps", "function_declarations", "functionDeclarations", "file_search",
        "fileSearch", "computer_use", "computerUse",
    }
)  # fmt: skip


def wire_of_tool(t: dict[str, Any]) -> str | None:
    """Which wire protocol a vendor tool dict is written for, when its shape
    says so: "anthropic", "responses", "chat" or "gemini"; `None` when unsure."""
    kind = t.get("type")
    if "input_schema" in t or (isinstance(kind, str) and _DATED.search(kind)):
        return "anthropic"
    if kind == "function":
        return "chat" if "function" in t else "responses"
    if kind is None and t.keys() & _GEMINI_KEYS:
        return "gemini"
    return None


def check_tool(t: dict[str, Any], wire: str, vendor: str) -> dict[str, Any]:
    """Raise `UnsupportedError` for a vendor tool dict that is plainly written
    for another wire protocol (an Anthropic `web_search_20260209` sent to
    OpenAI); the vendor would reject it or quietly ignore it."""
    found = wire_of_tool(t)
    if found is not None and found != wire:
        raise UnsupportedError(
            f"this tool dict is written for the {found} API, not {vendor}'s: {t!r:.120}; "
            "pass a function or Tool for a portable tool, or send it with extra={'tools': [...]}"
        )
    return t
