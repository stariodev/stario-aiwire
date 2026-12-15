"""Test helpers: a scripted model, and a canned vendor for anything else.

```python
from stario_aiwire.testing import call, fake

provider = fake(call("weather", city="Paris"), "It is sunny.")
run = await provider.model("fake").run("Weather in Paris?", tools=[weather])
assert run.text == "It is sunny."
assert provider.last["messages"][-1]["content"][0]["type"] == "tool_result"
```

`fake(*script, wire=...)` is a `Provider` whose vendor is a Stario app in
memory. It speaks one wire format (`"anthropic"`, `"openai"` for the
Responses API, `"chat"` for Chat Completions, `"gemini"`), JSON and
server-sent events, over `AppTransport` with HTTP/2: an app test runs the
whole client path, adapter and streams included, with no network and no key.
Each chat request takes the next item of the script:

- a `str`: the answer's text; a `dict` or `list`: its JSON as the text;
- `call(name, **arguments)`: a tool call;
- `turn(...)`: a whole reply: text, thinking, calls, vendor blocks, images,
  the stop reason and the usage;
- a tuple of `str`, `dict`, `call(...)`: one reply with those parts in order;
- `error(status, message)`: the vendor answers with that error;
- a function of the request (a `Received`) that returns any of the above.

The fake also answers token counting, model listing, embeddings
(`vector(text)` is the one it sends) and batch jobs where the wire has them.

Images, speech and transcription ("openai", "chat", "gemini"): an image
call (generation or edit) plays an `Image` or a list of them, speech plays
`bytes` (sent with the content type of the format asked for, mp3 when
none; Gemini's raw PCM), a transcription plays a `str`. A media call takes
the next script item only when it is of its kind (or an `error`, or a
function of the request); otherwise, and with the script empty, it answers
a small valid default: `PIXEL` (a 1x1 PNG), a few bytes of silence, or
`"fake transcript"`. So a page check that scripts nothing still works.
Usage comes back where the vendor reports it (images, transcripts, Gemini).
On Gemini, images and speech come from `generateContent`, so the next item
of any kind plays there.

`fake(...).like` stands in for any provider factory (`anthropic`, `openai`,
`bedrock`, `databricks`, ...): `monkeypatch.setattr("app.main.provider",
vendor.like)`. Each provider it makes plays this fake's script and records
into its `requests`; `token=` becomes the `authorization` header.

A fake waits 10 s at most for an answer (`timeout`, `stream_timeout`): its
vendor answers at once, so a longer wait is a bug and fails fast.
A batch plays one script item per request, in order, when it is created;
the first `get` reports it ended, and its results come back through the
vendor's own result routes. `provider.requests` holds every request it received, `provider.last`
the latest: each is a `Received`, a dict of the JSON body with `method`,
`path`, `query` and `headers`.

`Canned` is the low-level vendor: it records requests the same way and
plays `Answer`s (JSON, server-sent events, raw bytes, any status and
headers) in order, for a shape the fake does not script.
"""

from __future__ import annotations

import base64
import hashlib
import itertools
import re
from array import array
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Self, cast

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._parts import Image, ToolCall
from stario_aiwire._provider import Provider
from stario_aiwire._providers import Settings
from stario_aiwire._results import Usage
from stario_aiwire.vendors._base import Adapter

__all__ = [
    "DEFAULT_TRANSCRIPT",
    "PIXEL",
    "Answer",
    "Canned",
    "FakeProvider",
    "Received",
    "Wire",
    "call",
    "error",
    "fake",
    "sse",
    "turn",
    "vector",
    "web_search",
]

type Wire = Literal["anthropic", "openai", "chat", "gemini"]

_ids = itertools.count(1)


def _id(prefix: str) -> str:
    return f"{prefix}{next(_ids)}"


# -- script items ----------------------------------------------------------------------


def call(name: str, /, **arguments: Any) -> ToolCall:
    """A scripted tool call."""
    return ToolCall(_id("toolu_fake_"), name, arguments)


@dataclass(slots=True, frozen=True)
class error:
    """A scripted vendor error. `kind` defaults to the vendor's word for the status."""

    status: int
    message: str = "scripted error"
    kind: str | None = None
    retry_after: float | None = None


@dataclass(slots=True, frozen=True)
class web_search:
    """A server-side web search, for `turn(blocks=...)`.

    Anthropic: a `server_tool_use` block and its `web_search_tool_result`.
    OpenAI Responses: a `web_search_call` item. Gemini: the candidate's
    `groundingMetadata`. Chat Completions has none: the fake refuses it.
    """

    query: str
    urls: Sequence[str] = ()


@dataclass(slots=True, frozen=True)
class turn:
    """One whole scripted reply.

    - `text`: the answer (a `dict` or `list` is sent as its JSON).
    - `thinking`: reasoning text, sent with `signature` as the vendor does:
      Anthropic's thinking block signature, OpenAI's `encrypted_content`,
      Gemini's `thoughtSignature` (on the first function call, else on the
      thought). Chat Completions sends `reasoning_content` and no signature.
    - `calls`: tool calls (`call(...)`).
    - `stop`: `"end"`, `"max_tokens"`, `"refusal"`, `"content_filter"`,
      `"pause"` (Anthropic only), or any other word, sent as the vendor's raw
      stop reason. Unset: `"tool_calls"` with calls, else `"end"`. A Gemini
      refusal is a blocked prompt: it has no text.
    - `usage`: a `Usage`, sent in the vendor's fields (so `reply.usage` equals
      it), or a dict sent as the vendor's raw usage. Unset: an estimate.
    - `blocks`: vendor blocks sent as they are (Anthropic content blocks,
      Responses output items, Gemini parts), or `web_search(...)`.
    - `images`: `Image`s the model made (OpenAI Responses and Gemini).
    """

    text: str | dict[str, Any] | list[Any] | None = None
    thinking: str | None = None
    calls: Sequence[ToolCall] = ()
    stop: str | None = None
    usage: Usage | dict[str, Any] | None = None
    blocks: Sequence[dict[str, Any] | web_search] = ()
    images: Sequence[Image] = ()
    signature: str = "fake-signature"


# -- the fake --------------------------------------------------------------------------


class FakeProvider(Provider):
    """A `Provider` whose vendor is an in-memory app playing a script.

    `requests` and `last` are the requests it received (see `Received`);
    `add(...)` appends to the script. `jobs` holds the batch jobs by id,
    `files` the uploaded and result files by id (OpenAI).
    """

    def __init__(
        self,
        script: Iterable[Any],
        *,
        wire: Wire = "anthropic",
        chunk: int = 8,
        models: Sequence[str] = ("fake",),
        adapter: Adapter | None = None,
        **settings: Any,
    ) -> None:
        if wire not in _WIRES:
            raise ValueError(f"unknown wire {wire!r}; known: {', '.join(_WIRES)}")
        self.wire = wire
        self._wire = _WIRES[wire]
        self.chunk = chunk
        self.model_names = tuple(models)
        self.script: deque[Any] = deque()
        self.jobs: dict[str, _Job] = {}
        self.files: dict[str, bytes] = {}
        self.add(*script)
        self.vendor = Canned(play=self._play)
        settings.setdefault("max_retries", 0)
        # The vendor is in memory and answers at once: a call that waits
        # longer is a bug in the test or the library, and should fail fast.
        settings.setdefault("timeout", DEFAULT_FAKE_TIMEOUT)
        settings.setdefault("stream_timeout", DEFAULT_FAKE_TIMEOUT)
        super().__init__(
            adapter or self._wire.adapter(),
            base_url=self._wire.base_url,
            api_key="test-key",
            transport=self.vendor.transport,
            name="fake",
            **settings,
        )

    @property
    def requests(self) -> list[Received]:
        """Every request the fake received, in order."""
        return self.vendor.requests

    @property
    def last(self) -> Received:
        """The latest request."""
        return self.vendor.last

    def add(self, *items: Any) -> None:
        """Append items to the script. An item the wire cannot play raises here."""
        for item in items:
            if not callable(item) and not isinstance(item, error) and not self._wire.media(item):
                self._wire.reply(_plan(item), _PROBE)
        self.script.extend(items)

    def like(self, *args: Any, **kwargs: Any) -> FakeProvider:
        """A stand-in for any provider factory: `anthropic`, `openai`, `gemini`,
        `bedrock`, `databricks`, ... in a test:

        ```python
        vendor = fake("Hi.", wire="openai")
        monkeypatch.setattr("app.main.provider", vendor.like)
        ```

        Positional arguments and the factory's own keywords (`api_key`,
        `base_url`, `region`, `project`, `host`, `credentials`, `betas`, ...)
        are ignored. Every connection setting is applied (`on_usage`,
        `middleware`, `attempt_middleware`, `headers`, `timeout`,
        `max_concurrency`, `tokens_per_minute`, `tracer`, ...), and `token=` (a
        str, or a function, sync or async) becomes `auth.token(...)`
        middleware, so `vendor.last.headers["authorization"]` shows it. The
        provider it returns plays this fake's script and records into its
        `requests`, however many times the app calls the factory.
        """
        settings = {k: v for k, v in kwargs.items() if k in _SETTINGS}
        settings.setdefault("max_retries", 0)
        settings.setdefault("timeout", DEFAULT_FAKE_TIMEOUT)
        settings.setdefault("stream_timeout", DEFAULT_FAKE_TIMEOUT)
        token = kwargs.get("token")
        if token is not None:
            from stario_aiwire import auth

            settings["middleware"] = [*settings.get("middleware", ()), auth.token(token)]
        other = object.__new__(FakeProvider)
        other.wire, other._wire, other.chunk = self.wire, self._wire, self.chunk
        other.model_names = self.model_names
        other.script, other.jobs, other.files = self.script, self.jobs, self.files
        other.vendor = self.vendor  # one Canned: one script, one list of requests
        Provider.__init__(
            other,
            self.adapter,
            base_url=self._wire.base_url,
            api_key=None if token is not None else "test-key",
            transport=self.vendor.transport,
            name="fake",
            **settings,
        )
        return other

    def _play(self, r: Received) -> Answer:
        wire = self._wire
        kind, stream, ident = wire.route(r)
        if kind == "chat":
            out = self._next(r)
            if isinstance(out, error):
                return _fail(wire, out)
            return Answer(sse=wire.events(out, r, self.chunk)) if stream else Answer(json=out)
        if kind == "count":
            return Answer(json=wire.count(r))
        if kind == "models":
            return Answer(json=wire.models(self.model_names))
        if kind == "embed":
            return Answer(json=wire.embed(r))
        if kind in ("image", "speech", "transcribe"):
            return self._media(kind, r)
        if kind is None:
            return _fail(wire, error(404, f"fake: no route {r.method} {r.path}"))
        return wire.batch(self, r, kind, ident)

    def _media(self, kind: str, r: Received) -> Answer:
        """An image, speech or transcription call: the next script item when
        the wire takes it for this call, else a small valid default."""
        wire = self._wire
        item: Any = None
        if self.script and wire.takes(kind, self.script[0]):
            item = self.script.popleft()
            if callable(item):
                item = item(r)
            if isinstance(item, error):
                return _fail(wire, item)
        try:
            return wire.answer_media(kind, item, r)
        except (TypeError, ValueError) as exc:
            return _fail(wire, error(500, f"fake: {exc}"))

    def _next(self, r: Received) -> dict[str, Any] | error:
        """Play the next script item for the chat request `r`: the reply JSON,
        or the `error` to answer with."""
        if not self.script:
            return error(500, "fake: the script is empty")
        item = self.script.popleft()
        if callable(item):
            item = item(r)
        if isinstance(item, error):
            return item
        try:
            return self._wire.reply(_plan(item), r)
        except (TypeError, ValueError) as exc:
            return error(500, f"fake: {exc}")


DEFAULT_FAKE_TIMEOUT = 10.0
# Provider settings `like` applies; every other keyword is the factory's own.
_SETTINGS = frozenset(Settings.__optional_keys__ | Settings.__required_keys__) - {"transport"}

# A 1x1 transparent PNG: the image the fake sends when the script has none.
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
DEFAULT_TRANSCRIPT = "fake transcript"


def _images(item: Any) -> list[Image] | None:
    """The images an item holds: an `Image`, or a list or tuple of them."""
    if isinstance(item, Image):
        return [item]
    if isinstance(item, list | tuple) and item and all(isinstance(i, Image) for i in item):
        return list(item)
    return None


def _silence(fmt: str) -> bytes:
    """A few bytes of audio in `fmt`, when the script has none."""
    if fmt == "wav":  # a valid WAV header with no samples
        return (
            b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little")
            + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
            + (24000).to_bytes(4, "little") + (48000).to_bytes(4, "little")
            + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
            + b"data" + (0).to_bytes(4, "little")
        )  # fmt: skip
    if fmt == "pcm":
        return b"\x00\x00" * 16
    return b"\xff\xfb\x90\x00" + b"\x00" * 28  # an MP3 frame header and silence


def fake(
    *script: Any,
    wire: Wire = "anthropic",
    chunk: int = 8,
    models: Sequence[str] = ("fake",),
    adapter: Adapter | None = None,
    **settings: Any,
) -> FakeProvider:
    """A fake provider that plays `script`, one item per chat request.

    - `wire`: the vendor format, with its adapter on the provider.
    - `chunk`: characters per streamed text delta.
    - `models`: the ids model listing returns.
    - `adapter`: another adapter of the same wire (a Chat Completions preset).
    - `settings`: `Provider` settings (`max_retries` defaults to 0, `timeout`
      and `stream_timeout` to 10 s: the vendor is in memory).

    `fake(...).like` stands in for any provider factory (see `FakeProvider.like`).
    """
    return FakeProvider(script, wire=wire, chunk=chunk, models=models, adapter=adapter, **settings)


def _fail(wire: _Wire, e: error) -> Answer:
    headers = {"retry-after": str(e.retry_after)} if e.retry_after is not None else {}
    return Answer(e.status, json=_error_json(wire, e), headers=headers)


def _error_json(wire: _Wire, e: error) -> Any:
    kind = e.kind or wire.kinds.get(e.status) or wire.kinds[500]
    return wire.error(e.status, e.message, kind)


def vector(text: str, dimensions: int = 8) -> list[float]:
    """The embedding the fake sends for `text`: the same text, the same
    vector. Each value is a multiple of 1/128 in [-1, 1), exact in float32."""
    out: list[float] = []
    block = 0
    while len(out) < dimensions:
        digest = hashlib.sha256(text.encode() + block.to_bytes(4)).digest()
        out.extend((b - 128) / 128 for b in digest)
        block += 1
    return out[:dimensions]


# -- requests and canned answers -------------------------------------------------------


class Received(dict[str, Any]):
    """One request a fake or canned vendor received.

    The dict is the JSON body (empty when the body is not a JSON object).
    `method`, `path`, `query` (the raw query string), `headers` (lowercase
    names) and `body` (the parsed JSON, else the raw bytes) are attributes.
    `r["path"]` and the other four names also read them when the body has
    no such key.
    """

    __slots__ = ("body", "headers", "method", "path", "query")

    def __init__(
        self, method: str, path: str, query: str, headers: dict[str, str], body: Any
    ) -> None:
        super().__init__(body if isinstance(body, dict) else {})
        self.method = method
        self.path = path
        self.query = query
        self.headers = headers
        self.body = body

    def __missing__(self, key: str) -> Any:
        if key in Received.__slots__:
            return getattr(self, key)
        raise KeyError(key)

    def __repr__(self) -> str:
        return f"Received({self.method} {self.path}, {dict.__repr__(self)})"


@dataclass(slots=True)
class Answer:
    """One canned answer: `json`, else `sse` events, else `raw` bytes."""

    status: int = 200
    json: Any = None
    sse: list[tuple[str | None, Any]] | None = None  # (event name, data) pairs
    headers: dict[str, str] = field(default_factory=dict)
    raw: bytes | None = None


def sse(*events: Any, done: bool = False) -> Answer:
    """An SSE answer. Each event is `data` or `(name, data)`; a `str` data is
    sent as it is. `done=True` ends with `data: [DONE]`."""
    pairs = [e if isinstance(e, tuple) else (None, e) for e in events]
    if done:
        pairs.append((None, "[DONE]"))
    return Answer(sse=pairs)


class Canned:
    """A vendor that records each request and plays the next answer.

    ```python
    vendor = Canned().add({"content": [], "stop_reason": "end_turn"})
    async with ai.anthropic("k", transport=vendor.transport) as p:
        await p.model("m").generate("hi")
    assert vendor.last.path == "/v1/messages"
    ```

    It answers every GET and POST path. A dict passed to `add` is a JSON
    answer. With no answer left, `play(request)` gives one when set; else
    the vendor answers 500. It needs no event loop to build: the Stario app
    is made at the first request, on the loop that serves it.
    """

    def __init__(self, play: Callable[[Received], Answer] | None = None) -> None:
        self.answers: deque[Answer] = deque()
        self.requests: list[Received] = []
        self.play = play
        self._app: Any = None

    def add(self, *answers: Answer | dict[str, Any]) -> Self:
        """Queue answers, played in order."""
        for a in answers:
            self.answers.append(a if isinstance(a, Answer) else Answer(json=a))
        return self

    @property
    def last(self) -> Received:
        """The latest request."""
        return self.requests[-1]

    @property
    def app(self) -> Any:
        """The Stario app, made on first use (it needs a running event loop)."""
        if self._app is None:
            from stario import App, Route

            app = App()
            app.add(Route("POST /{path...}"), self._handle)
            app.add(Route("GET /{path...}"), self._handle)
            self._app = app
        return self._app

    @property
    def transport(self) -> Any:
        """A transport to this vendor, for `transport=`: Stario's `AppTransport`
        over HTTP/2, made at the first request."""
        return _Transport(self)

    async def _handle(self, c: Any, w: Any) -> None:
        raw = await c.req.body()
        content_type = c.req.headers.get("content-type") or ""
        body: Any = json_loads(raw) if raw and content_type.startswith("application/json") else raw
        request = Received(
            c.req.method,
            c.req.path,
            c.req.query_bytes.decode(),
            dict(c.req.headers.items()),
            body,
        )
        self.requests.append(request)
        if self.answers:
            answer = self.answers.popleft()
        elif self.play is not None:
            answer = self.play(request)
        else:
            answer = Answer(500, json={"error": {"message": "canned: no answer left"}})
        for k, v in answer.headers.items():
            w.headers.set(k, v)
        if answer.raw is not None:
            if "content-type" not in answer.headers:
                w.headers.set("content-type", "application/octet-stream")
            w.write_headers(answer.status)
            w.write(answer.raw)
            w.end()
            return
        if answer.sse is None:
            w.json(answer.json, answer.status)
            return
        w.headers.set("content-type", "text/event-stream")
        w.write_headers(answer.status)
        out = []
        for name, data in answer.sse:
            text = data if isinstance(data, str) else json_dumps(data)
            out.append((f"event: {name}\n" if name else "") + f"data: {text}\n\n")
        w.write("".join(out).encode())
        w.end()


# Stario's in-memory HTTP/2 (`AppTransport(http2=True)`, stario 5.11) stops a
# request body of more than 2 MiB: the client waits for flow-control window
# the app never grants, until the call's deadline. Such a request goes over
# HTTP/1.1 instead (an image edit with a photo, a long audio file).
_H2_BODY_LIMIT = 1 << 20


class _Transport:
    """A Stario `Send` that makes the `AppTransport` (and the app) at the first
    request, inside the event loop that serves it."""

    def __init__(self, canned: Canned) -> None:
        self.canned = canned
        self.inner: Any = None
        self.http1: Any = None

    async def __call__(self, request: Any) -> Any:
        from stario.http.client import AppTransport

        content = getattr(request, "content", None)
        if isinstance(content, bytes | bytearray) and len(content) > _H2_BODY_LIMIT:
            if self.http1 is None:
                self.http1 = AppTransport(self.canned.app)
            return await self.http1(request)
        if self.inner is None:
            self.inner = AppTransport(self.canned.app, http2=True)
        return await self.inner(request)


# -- a scripted reply, wire-neutral ----------------------------------------------------


@dataclass(slots=True, frozen=True)
class _Thought:
    text: str
    signature: str


@dataclass(slots=True)
class _Plan:
    """A reply in order: `_Thought`, block dicts, `web_search`, `str`, `Image`, `ToolCall`."""

    parts: list[Any]
    stop: str
    usage: Usage | dict[str, Any] | None

    def size(self) -> int:
        """Characters of output, for an estimated usage."""
        n = 0
        for p in self.parts:
            if isinstance(p, str):
                n += len(p)
            elif isinstance(p, _Thought):
                n += len(p.text)
            elif isinstance(p, ToolCall):
                n += len(json_dumps(p.arguments))
        return n


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json_dumps(value)


def _plan(item: Any) -> _Plan:
    if isinstance(item, turn):
        parts: list[Any] = []
        if item.thinking is not None:
            parts.append(_Thought(item.thinking, item.signature))
        parts.extend(item.blocks)
        if item.text is not None:
            parts.append(_text(item.text))
        parts.extend(item.images)
        parts.extend(item.calls)
        stop, usage = item.stop, item.usage
    else:
        parts = []
        for p in item if isinstance(item, tuple) else (item,):
            if isinstance(p, str | dict | list):
                parts.append(_text(p))
            elif isinstance(p, ToolCall | Image):
                parts.append(p)
            else:
                raise TypeError(f"cannot script {type(p).__name__}")
        stop = usage = None
    has_calls = any(isinstance(p, ToolCall) for p in parts)
    return _Plan(parts, stop or ("tool_calls" if has_calls else "end"), usage)


def _pieces(text: str, chunk: int) -> list[str]:
    return [text[i : i + chunk] for i in range(0, len(text), chunk)]


def _event(name: str, **data: Any) -> tuple[str, dict[str, Any]]:
    return name, {"type": name, **data}


_PROBE = Received("POST", "", "", {}, {})


# -- batch jobs and files ---------------------------------------------------------------

_NOW = "2026-01-01T00:00:00Z"


@dataclass(slots=True)
class _Job:
    """A batch job: the vendor's JSON for it, and its result lines."""

    raw: dict[str, Any]
    lines: list[dict[str, Any]]


def _lines(rows: Iterable[Any]) -> bytes:
    return "".join(json_dumps(row) + "\n" for row in rows).encode()


def _jsonl(rows: Iterable[Any]) -> Answer:
    return Answer(raw=_lines(rows), headers={"content-type": "application/jsonl"})


def _store(fake: FakeProvider, data: bytes) -> str:
    """Keep a file on the fake and return its id."""
    file_id = _id("file-fake-")
    fake.files[file_id] = data
    return file_id


def _form_file(r: Received) -> bytes:
    """The `file` field of a multipart form body."""
    from email.parser import BytesParser
    from email.policy import HTTP

    head = f"content-type: {r.headers.get('content-type', '')}\r\n\r\n".encode()
    message = BytesParser(policy=HTTP).parsebytes(head + bytes(r.body))
    for part in message.walk():
        if part.get_param("name", header="content-disposition") == "file":
            data = part.get_payload(decode=True)
            return data if isinstance(data, bytes) else b""
    return b""


# -- wires -------------------------------------------------------------------------------


class _Wire:
    """One vendor format: routes, the reply JSON, its events, errors."""

    name = ""
    base_url = "https://fake.vendor.test"
    input_key = "messages"
    kinds: ClassVar[dict[int, str]] = {}

    def adapter(self) -> Adapter:
        raise NotImplementedError

    def route(self, r: Received) -> tuple[str | None, bool, str]:
        """`(kind, streamed, id)`. The kind is `"chat"`, `"count"`, `"models"`,
        `"embed"`, a batch action (`"create"`, `"get"`, `"cancel"`, `"results"`,
        `"upload"`, `"content"`) or `None`; the id names a batch or a file."""
        raise NotImplementedError

    def embed(self, r: Received) -> dict[str, Any]:
        raise self._no("embeddings")

    def batch(self, fake: FakeProvider, r: Received, action: str, ident: str) -> Answer:
        raise self._no("batches")

    def reply(self, plan: _Plan, r: Received) -> dict[str, Any]:
        raise NotImplementedError

    def events(
        self, reply: dict[str, Any], r: Received, chunk: int
    ) -> list[tuple[str | None, Any]]:
        raise NotImplementedError

    def error(self, status: int, message: str, kind: str) -> Any:
        return {"error": {"message": message, "type": kind, "param": None, "code": None}}

    def count(self, r: Received) -> dict[str, Any]:
        raise NotImplementedError

    def models(self, names: Sequence[str]) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": n, "object": "model", "created": 0, "owned_by": "fake"} for n in names],
        }

    def usage(self, plan: _Plan, r: Received) -> Usage | dict[str, Any]:
        if plan.usage is not None:
            return plan.usage
        return Usage(input=len(json_dumps(r.get(self.input_key))) // 4, output=plan.size() // 4)

    def _no(self, what: str) -> ValueError:
        return ValueError(f"the {self.name} wire has no {what}")

    # -- images, speech, transcripts (the wires that have the routes) --

    def media(self, item: Any) -> bool:
        """Whether `item` is a media script item this wire plays."""
        return False

    def takes(self, kind: str, item: Any) -> bool:
        """Whether a `kind` call ("image", "speech", "transcribe") plays `item`."""
        return False

    def answer_media(self, kind: str, item: Any, r: Received) -> Answer:
        raise self._no(f"{kind} route")


class _Anthropic(_Wire):
    name = "Anthropic"
    kinds: ClassVar[dict[int, str]] = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        413: "request_too_large",
        429: "rate_limit_error",
        500: "api_error",
        529: "overloaded_error",
    }
    stops: ClassVar[dict[str, str]] = {
        "end": "end_turn",
        "tool_calls": "tool_use",
        "max_tokens": "max_tokens",
        "refusal": "refusal",
        "content_filter": "refusal",
        "pause": "pause_turn",
    }

    def adapter(self) -> Adapter:
        from stario_aiwire.vendors.anthropic import AnthropicAdapter

        return AnthropicAdapter()

    def route(self, r: Received) -> tuple[str | None, bool, str]:
        kind = {
            ("POST", "/v1/messages"): "chat",
            ("POST", "/v1/messages/count_tokens"): "count",
            ("GET", "/v1/models"): "models",
            ("POST", "/v1/messages/batches"): "create",
        }.get((r.method, r.path))
        if kind is None and r.path.startswith("/v1/messages/batches/"):
            ident, _, tail = r.path.removeprefix("/v1/messages/batches/").partition("/")
            actions = {
                ("GET", ""): "get",
                ("POST", "cancel"): "cancel",
                ("GET", "results"): "results",
            }
            return actions.get((r.method, tail)), False, ident
        return kind, bool(r.get("stream")), ""

    def batch(self, fake: FakeProvider, r: Received, action: str, ident: str) -> Answer:
        """Message Batches: results are a JSONL file at `results_url`."""
        if action == "create":
            lines: list[dict[str, Any]] = []
            for item in r.get("requests") or ():
                out = fake._next(Received("POST", "/v1/messages", "", r.headers, item["params"]))
                if isinstance(out, error):
                    result = {"type": "errored", "error": _error_json(self, out)}
                else:
                    result = {"type": "succeeded", "message": out}
                lines.append({"custom_id": item["custom_id"], "result": result})
            counts = {"processing": len(lines), "succeeded": 0, "errored": 0}
            raw = {
                "id": _id("msgbatch_fake_"),
                "type": "message_batch",
                "processing_status": "in_progress",
                "request_counts": {**counts, "canceled": 0, "expired": 0},
                "created_at": _NOW,
                "ended_at": None,
                "cancel_initiated_at": None,
                "results_url": None,
            }
            fake.jobs[raw["id"]] = _Job(raw, lines)
            return Answer(json=raw)
        job = fake.jobs.get(ident)
        if job is None:
            return _fail(self, error(404, f"fake: no batch {ident}"))
        raw = job.raw
        if action == "results":
            return _jsonl(job.lines)
        if action == "cancel":
            raw.update(processing_status="canceling", cancel_initiated_at=_NOW)
            job.lines = [{**line, "result": {"type": "canceled"}} for line in job.lines]
        elif raw["processing_status"] != "ended":  # the first get ends it
            kinds = [line["result"]["type"] for line in job.lines]
            counts = {k: kinds.count(k) for k in ("succeeded", "errored", "canceled", "expired")}
            raw.update(
                processing_status="ended",
                ended_at=_NOW,
                request_counts={"processing": 0, **counts},
                results_url=f"{self.base_url}/v1/messages/batches/{ident}/results",
            )
        return Answer(json=raw)

    def reply(self, plan: _Plan, r: Received) -> dict[str, Any]:
        blocks: list[dict[str, Any]] = []
        for p in plan.parts:
            if isinstance(p, str):
                blocks.append({"type": "text", "text": p})
            elif isinstance(p, _Thought):
                blocks.append({"type": "thinking", "thinking": p.text, "signature": p.signature})
            elif isinstance(p, ToolCall):
                blocks.append(
                    {"type": "tool_use", "id": p.id, "name": p.name, "input": p.arguments}
                )
            elif isinstance(p, web_search):
                use_id = _id("srvtoolu_fake_")
                blocks.append(
                    {
                        "type": "server_tool_use",
                        "id": use_id,
                        "name": "web_search",
                        "input": {"query": p.query},
                    }
                )
                results = [
                    {
                        "type": "web_search_result",
                        "url": u,
                        "title": u,
                        "encrypted_content": "fake-encrypted",
                        "page_age": None,
                    }
                    for u in p.urls
                ]
                blocks.append(
                    {"type": "web_search_tool_result", "tool_use_id": use_id, "content": results}
                )
            elif isinstance(p, Image):
                raise self._no("images in a reply")
            else:
                blocks.append(p)
        u = self.usage(plan, r)
        if isinstance(u, Usage):
            u = {
                "input_tokens": u.input - u.cache_read - u.cache_write,
                "output_tokens": u.output,
                "cache_read_input_tokens": u.cache_read,
                "cache_creation_input_tokens": u.cache_write,
            }
        return {
            "id": _id("msg_fake_"),
            "type": "message",
            "role": "assistant",
            "model": r.get("model") or "fake",
            "content": blocks,
            "stop_reason": self.stops.get(plan.stop, plan.stop),
            "stop_sequence": None,
            "usage": u,
        }

    def events(
        self, reply: dict[str, Any], r: Received, chunk: int
    ) -> list[tuple[str | None, Any]]:
        usage = reply["usage"]
        start = {
            **reply,
            "content": [],
            "stop_reason": None,
            "usage": {**usage, "output_tokens": 0},
        }
        out: list[tuple[str | None, Any]] = [_event("message_start", message=start)]
        for index, block in enumerate(reply["content"]):
            kind = block.get("type")
            deltas: list[dict[str, Any]] = []
            if kind == "text":
                first: dict[str, Any] = {"type": "text", "text": ""}
                deltas = [{"type": "text_delta", "text": t} for t in _pieces(block["text"], chunk)]
            elif kind == "thinking":
                first = {"type": "thinking", "thinking": "", "signature": ""}
                deltas = [
                    {"type": "thinking_delta", "thinking": t}
                    for t in _pieces(block["thinking"], chunk)
                ]
                deltas.append({"type": "signature_delta", "signature": block["signature"]})
            elif "input" in block:
                first = {**block, "input": {}}
                deltas = [
                    {"type": "input_json_delta", "partial_json": t}
                    for t in _pieces(json_dumps(block["input"]), chunk)
                ]
            else:
                first = block
            out.append(_event("content_block_start", index=index, content_block=first))
            out.extend(_event("content_block_delta", index=index, delta=d) for d in deltas)
            out.append(_event("content_block_stop", index=index))
        delta = {"stop_reason": reply["stop_reason"], "stop_sequence": None}
        out.append(
            _event(
                "message_delta", delta=delta, usage={"output_tokens": usage.get("output_tokens", 0)}
            )
        )
        out.append(_event("message_stop"))
        return out

    def error(self, status: int, message: str, kind: str) -> Any:
        return {"type": "error", "error": {"type": kind, "message": message}}

    def count(self, r: Received) -> dict[str, Any]:
        return {"input_tokens": max(1, len(json_dumps(r.get("messages"))) // 4)}

    def models(self, names: Sequence[str]) -> dict[str, Any]:
        rows = [{"type": "model", "id": n, "display_name": n.capitalize()} for n in names]
        return {"data": rows, "has_more": False}


class _OpenAIBase(_Wire):
    """What the Responses and Chat Completions wires share: OpenAI's REST
    routes for models, embeddings, files and batches."""

    base_url = "https://fake.vendor.test/v1"
    chat_path = ""
    count_path = ""
    kinds: ClassVar[dict[int, str]] = {
        400: "invalid_request_error",
        401: "invalid_request_error",
        403: "permission_error",
        404: "invalid_request_error",
        429: "rate_limit_exceeded",
        500: "server_error",
    }

    def route(self, r: Received) -> tuple[str | None, bool, str]:
        kind = {
            ("POST", self.chat_path): "chat",
            ("POST", self.count_path): "count",
            ("GET", "/v1/models"): "models",
            ("POST", "/v1/embeddings"): "embed",
            ("POST", "/v1/files"): "upload",
            ("POST", "/v1/batches"): "create",
            ("POST", "/v1/images/generations"): "image",
            ("POST", "/v1/images/edits"): "image",
            ("POST", "/v1/audio/speech"): "speech",
            ("POST", "/v1/audio/transcriptions"): "transcribe",
        }.get((r.method, r.path))
        if kind is not None:
            return kind, bool(r.get("stream")), ""
        for base, actions in (
            ("/v1/files/", {("GET", "content"): "content"}),
            ("/v1/batches/", {("GET", ""): "get", ("POST", "cancel"): "cancel"}),
        ):
            if r.path.startswith(base):
                ident, _, tail = r.path.removeprefix(base).partition("/")
                return actions.get((r.method, tail)), False, ident
        return None, False, ""

    def embed(self, r: Received) -> dict[str, Any]:
        """Floats, or base64 float32 when `encoding_format` is `base64`."""
        texts = r.get("input") or []
        texts = [texts] if isinstance(texts, str) else texts
        b64 = r.get("encoding_format") == "base64"
        data = []
        for index, text in enumerate(texts):
            values = vector(text, r.get("dimensions") or 8)
            if b64:
                encoded: Any = base64.b64encode(array("f", values).tobytes()).decode()
            else:
                encoded = values
            data.append({"object": "embedding", "index": index, "embedding": encoded})
        tokens = sum(max(1, len(t) // 4) for t in texts)
        return {
            "object": "list",
            "data": data,
            "model": r.get("model") or "fake",
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    def media(self, item: Any) -> bool:
        return _images(item) is not None or isinstance(item, bytes | bytearray)

    def takes(self, kind: str, item: Any) -> bool:
        if callable(item) or isinstance(item, error):
            return True
        if kind == "image":
            return _images(item) is not None
        if kind == "speech":
            return isinstance(item, bytes | bytearray)
        return isinstance(item, str)

    def answer_media(self, kind: str, item: Any, r: Received) -> Answer:
        plays = {"image": _images(item) is not None, "speech": isinstance(item, bytes | bytearray),
                 "transcribe": isinstance(item, str)}  # fmt: skip
        if item is not None and not plays[kind]:
            raise TypeError(f"a {kind} call plays no {type(item).__name__}")
        if kind == "image":
            images = _images(item)
            if images is None:
                images = [Image(PIXEL, "image/png")] * (r.get("n") or 1)
            rows = [
                {"url": i.url} if i.url is not None else {"b64_json": i.base64()} for i in images
            ]
            first = next((i for i in images if i.url is None), None)
            fmt = first.media_type.split("/")[-1] if first is not None else "png"
            prompt = max(1, len(str(r.get("prompt") or "")) // 4)
            usage = {"input_tokens": prompt, "output_tokens": 16 * len(rows),
                     "total_tokens": prompt + 16 * len(rows),
                     "input_tokens_details": {"text_tokens": prompt, "image_tokens": 0}}  # fmt: skip
            return Answer(json={"created": 0, "data": rows, "output_format": fmt, "usage": usage})
        if kind == "speech":
            from stario_aiwire.vendors.openai import _SPEECH_TYPES

            fmt = str(r.get("response_format") or "mp3").lower()
            data = bytes(item) if item is not None else _silence(fmt)
            kind_header = _SPEECH_TYPES.get(fmt, "application/octet-stream")
            return Answer(raw=data, headers={"content-type": kind_header})
        text = DEFAULT_TRANSCRIPT if item is None else item
        form = r.body if isinstance(r.body, bytes) else b""
        found = re.search(rb'name="response_format"\r\n\r\n([^\r]*)', form)
        tokens = max(1, len(text) // 4)
        if found is not None and found.group(1) == b"verbose_json":
            return Answer(json={
                "task": "transcribe", "language": "english", "duration": 1.0, "text": text,
                "segments": [{"id": 0, "seek": 0, "start": 0.0, "end": 1.0, "text": text}],
                "usage": {"type": "duration", "seconds": 1},
            })  # fmt: skip
        return Answer(json={"text": text, "usage": {
            "type": "tokens", "input_tokens": 10, "output_tokens": tokens,
            "total_tokens": 10 + tokens, "input_token_details": {"audio_tokens": 10}}})  # fmt: skip

    def batch(self, fake: FakeProvider, r: Received, action: str, ident: str) -> Answer:
        """Files and batches: the items arrive as an uploaded JSONL file; the
        results leave as the files `output_file_id` and `error_file_id`."""
        if action == "upload":
            data = _form_file(r)
            file = _store(fake, data)
            return Answer(
                json={"id": file, "object": "file", "purpose": "batch", "bytes": len(data)}
            )
        if action == "content":
            if ident not in fake.files:
                return _fail(self, error(404, f"fake: no file {ident}"))
            return Answer(raw=fake.files[ident], headers={"content-type": "application/jsonl"})
        if action == "create":
            source = fake.files.get(r.get("input_file_id") or "")
            if source is None:
                return _fail(self, error(404, "fake: no such input file"))
            lines: list[dict[str, Any]] = []
            for text in source.decode().splitlines():
                if not text.strip():
                    continue
                item = cast(dict[str, Any], json_loads(text))
                req = Received("POST", item.get("url") or "", "", r.headers, item.get("body") or {})
                out = fake._next(req)
                if isinstance(out, error):
                    response = {"status_code": out.status, "body": _error_json(self, out)}
                else:
                    response = {"status_code": 200, "body": out}
                line = {"id": _id("batch_req_fake_"), "custom_id": item.get("custom_id")}
                lines.append({**line, "response": response, "error": None})
            raw = {
                "id": _id("batch_fake_"),
                "object": "batch",
                "endpoint": r.get("endpoint"),
                "input_file_id": r.get("input_file_id"),
                "completion_window": r.get("completion_window"),
                "status": "in_progress",
                "created_at": 1,
                "output_file_id": None,
                "error_file_id": None,
                "request_counts": {"total": len(lines), "completed": 0, "failed": 0},
            }
            fake.jobs[raw["id"]] = _Job(raw, lines)
            return Answer(json=raw)
        job = fake.jobs.get(ident)
        if job is None:
            return _fail(self, error(404, f"fake: no batch {ident}"))
        raw = job.raw
        if action == "cancel":
            raw.update(status="cancelling", cancelling_at=1)
            skipped = {"code": "batch_cancelled", "message": "the batch was cancelled"}
            job.lines = [{**line, "response": None, "error": skipped} for line in job.lines]
        elif raw["status"] in ("in_progress", "cancelling"):  # the first get ends it
            ok = [x for x in job.lines if x["response"] and x["response"]["status_code"] < 400]
            failed = [x for x in job.lines if x not in ok]
            if raw["status"] == "cancelling":
                raw.update(status="cancelled", cancelled_at=2)
            else:
                raw.update(status="completed", completed_at=2)
            raw["request_counts"] = {
                "total": len(job.lines),
                "completed": len(ok),
                "failed": len(failed),
            }
            if ok:
                raw["output_file_id"] = _store(fake, _lines(ok))
            if failed:
                raw["error_file_id"] = _store(fake, _lines(failed))
        return Answer(json=raw)


class _OpenAI(_OpenAIBase):
    name = "OpenAI Responses"
    input_key = "input"
    chat_path = "/v1/responses"
    count_path = "/v1/responses/input_tokens"
    refused = "I can't help with that."

    def adapter(self) -> Adapter:
        from stario_aiwire.vendors.openai import ResponsesAdapter

        return ResponsesAdapter()

    def reply(self, plan: _Plan, r: Received) -> dict[str, Any]:
        refusal = plan.stop == "refusal"
        if plan.stop in ("pause", "stop_sequence"):
            raise self._no(f"stop={plan.stop!r}")
        parts = plan.parts
        if refusal and not any(isinstance(p, str) for p in parts):
            parts = [*parts, self.refused]
        output: list[dict[str, Any]] = []
        for p in parts:
            if isinstance(p, str):
                content = (
                    {"type": "refusal", "refusal": p}
                    if refusal
                    else {"type": "output_text", "text": p, "annotations": []}
                )
                output.append(
                    {
                        "type": "message",
                        "id": _id("msg_fake_"),
                        "status": "completed",
                        "role": "assistant",
                        "content": [content],
                    }
                )
            elif isinstance(p, _Thought):
                output.append(
                    {
                        "type": "reasoning",
                        "id": _id("rs_fake_"),
                        "summary": [{"type": "summary_text", "text": p.text}],
                        "encrypted_content": p.signature,
                    }
                )
            elif isinstance(p, ToolCall):
                output.append(
                    {
                        "type": "function_call",
                        "id": _id("fc_fake_"),
                        "call_id": p.id,
                        "name": p.name,
                        "arguments": json_dumps(p.arguments),
                        "status": "completed",
                    }
                )
            elif isinstance(p, web_search):
                output.append(
                    {
                        "type": "web_search_call",
                        "id": _id("ws_fake_"),
                        "status": "completed",
                        "action": {
                            "type": "search",
                            "query": p.query,
                            "sources": [{"type": "url", "url": u} for u in p.urls],
                        },
                    }
                )
            elif isinstance(p, Image):
                output.append(
                    {
                        "type": "image_generation_call",
                        "id": _id("ig_fake_"),
                        "status": "completed",
                        "result": p.base64(),
                        "output_format": p.media_type.split("/")[-1],
                    }
                )
            else:
                output.append(p)
        reason = {"max_tokens": "max_output_tokens"}.get(plan.stop, plan.stop)
        incomplete = plan.stop not in ("end", "tool_calls", "refusal")
        u = self.usage(plan, r)
        if isinstance(u, Usage):
            u = {
                "input_tokens": u.input,
                "input_tokens_details": {"cached_tokens": u.cache_read},
                "output_tokens": u.output,
                "output_tokens_details": {"reasoning_tokens": u.reasoning},
                "total_tokens": u.total,
            }
        return {
            "id": _id("resp_fake_"),
            "object": "response",
            "created_at": 0,
            "status": "incomplete" if incomplete else "completed",
            "incomplete_details": {"reason": reason} if incomplete else None,
            "model": r.get("model") or "fake",
            "output": output,
            "usage": u,
        }

    def events(
        self, reply: dict[str, Any], r: Received, chunk: int
    ) -> list[tuple[str | None, Any]]:
        start = {**reply, "status": "in_progress", "incomplete_details": None, "output": []}
        out: list[tuple[str | None, Any]] = [_event("response.created", response={**start})]
        for i, item in enumerate(reply["output"]):
            kind = item.get("type")
            item_id = item.get("id")
            deltas: list[tuple[str | None, Any]] = []
            if kind == "message":
                first = {**item, "status": "in_progress", "content": []}
                for j, c in enumerate(item["content"]):
                    name = "response.refusal.delta" if c["type"] == "refusal" else ""
                    name = name or "response.output_text.delta"
                    text = c.get("refusal") or c.get("text") or ""
                    deltas.extend(
                        _event(name, item_id=item_id, output_index=i, content_index=j, delta=t)
                        for t in _pieces(text, chunk)
                    )
            elif kind == "reasoning":
                first = {**item, "summary": []}
                for j, s in enumerate(item.get("summary") or ()):
                    deltas.extend(
                        _event(
                            "response.reasoning_summary_text.delta",
                            item_id=item_id,
                            output_index=i,
                            summary_index=j,
                            delta=t,
                        )
                        for t in _pieces(s.get("text") or "", chunk)
                    )
            elif kind == "function_call":
                first = {**item, "arguments": "", "status": "in_progress"}
                deltas = [
                    _event(
                        "response.function_call_arguments.delta",
                        item_id=item_id,
                        output_index=i,
                        delta=t,
                    )
                    for t in _pieces(item["arguments"], chunk)
                ]
            else:
                first = item
            out.append(_event("response.output_item.added", output_index=i, item=first))
            out.extend(deltas)
            out.append(_event("response.output_item.done", output_index=i, item=item))
        done = "response.incomplete" if reply["status"] == "incomplete" else "response.completed"
        out.append(_event(done, response=reply))
        return out

    def count(self, r: Received) -> dict[str, Any]:
        tokens = max(1, len(json_dumps(r.get("input"))) // 4)
        return {"object": "response.input_tokens", "input_tokens": tokens}


class _Chat(_OpenAIBase):
    name = "Chat Completions"
    chat_path = "/v1/chat/completions"
    finishes: ClassVar[dict[str, str]] = {
        "end": "stop",
        "tool_calls": "tool_calls",
        "max_tokens": "length",
        "refusal": "stop",
        "stop_sequence": "stop",
    }

    def adapter(self) -> Adapter:
        from stario_aiwire.vendors.chat import ChatAdapter

        return ChatAdapter()

    def reply(self, plan: _Plan, r: Received) -> dict[str, Any]:
        if plan.stop == "pause":
            raise self._no("stop='pause'")
        texts: list[str] = []
        message: dict[str, Any] = {"role": "assistant", "content": None}
        calls: list[dict[str, Any]] = []
        for p in plan.parts:
            if isinstance(p, str):
                texts.append(p)
            elif isinstance(p, _Thought):
                message["reasoning_content"] = p.text
            elif isinstance(p, ToolCall):
                calls.append(
                    {
                        "id": p.id,
                        "type": "function",
                        "function": {"name": p.name, "arguments": json_dumps(p.arguments)},
                    }
                )
            elif isinstance(p, Image):
                raise self._no("images in a reply")
            else:
                raise self._no("vendor blocks or server tools")
        if plan.stop == "refusal":
            message["refusal"] = "".join(texts) or "I can't help with that."
        elif texts:
            message["content"] = "".join(texts)
        if calls:
            message["tool_calls"] = calls
        u = self.usage(plan, r)
        if isinstance(u, Usage):
            u = {
                "prompt_tokens": u.input,
                "completion_tokens": u.output,
                "total_tokens": u.total,
                "prompt_tokens_details": {"cached_tokens": u.cache_read},
                "completion_tokens_details": {"reasoning_tokens": u.reasoning},
            }
        finish = self.finishes.get(plan.stop, plan.stop)
        return {
            "id": _id("chatcmpl-fake-"),
            "object": "chat.completion",
            "created": 0,
            "model": r.get("model") or "fake",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": u,
        }

    def events(
        self, reply: dict[str, Any], r: Received, chunk: int
    ) -> list[tuple[str | None, Any]]:
        base = {k: reply[k] for k in ("id", "created", "model")}
        base["object"] = "chat.completion.chunk"
        choice = reply["choices"][0]
        message = choice["message"]

        def piece(delta: dict[str, Any], finish: str | None = None) -> tuple[None, Any]:
            return None, {
                **base,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        out: list[tuple[str | None, Any]] = [piece({"role": "assistant", "content": ""})]
        for key in ("reasoning_content", "content", "refusal"):
            text = message.get(key)
            if isinstance(text, str):
                out.extend(piece({key: t}) for t in _pieces(text, chunk))
        for i, c in enumerate(message.get("tool_calls") or ()):
            fn = c["function"]
            head = {"index": i, "id": c["id"], "type": "function"}
            out.append(piece({"tool_calls": [{**head, "function": {"name": fn["name"]}}]}))
            out.extend(
                piece({"tool_calls": [{"index": i, "function": {"arguments": t}}]})
                for t in _pieces(fn["arguments"], chunk)
            )
        out.append(piece({}, choice["finish_reason"]))
        if (r.get("stream_options") or {}).get("include_usage"):
            out.append((None, {**base, "choices": [], "usage": reply["usage"]}))
        out.append((None, "[DONE]"))
        return out

    def count(self, r: Received) -> dict[str, Any]:
        raise self._no("token counting")


class _Gemini(_Wire):
    name = "Gemini"
    input_key = "contents"
    kinds: ClassVar[dict[int, str]] = {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        429: "RESOURCE_EXHAUSTED",
        500: "INTERNAL",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }
    finishes: ClassVar[dict[str, str]] = {
        "end": "STOP",
        "tool_calls": "STOP",
        "stop_sequence": "STOP",
        "max_tokens": "MAX_TOKENS",
        "content_filter": "SAFETY",
    }
    prefix = "/v1beta/models"

    def adapter(self) -> Adapter:
        from stario_aiwire.vendors.gemini import GeminiAdapter

        return GeminiAdapter()

    def route(self, r: Received) -> tuple[str | None, bool, str]:
        batches = "/v1beta/batches/"
        if r.path.startswith(batches):
            name, _, action = r.path.removeprefix("/v1beta/").partition(":")
            kind = {("GET", ""): "get", ("POST", "cancel"): "cancel"}.get((r.method, action))
            return kind, False, name
        if r.method == "GET":
            return ("models" if r.path == self.prefix else None), False, ""
        action = r.path.rpartition(":")[2] if r.path.startswith(self.prefix + "/") else ""
        kind = {
            "generateContent": "chat",
            "streamGenerateContent": "chat",
            "countTokens": "count",
            "batchEmbedContents": "embed",
            "batchGenerateContent": "create",
        }.get(action)
        if action == "generateContent":  # images and speech come from generateContent
            config = r.get("generationConfig")
            modalities = config.get("responseModalities") if isinstance(config, dict) else None
            if isinstance(modalities, list) and "AUDIO" in modalities:
                kind = "speech"
            elif isinstance(modalities, list) and "IMAGE" in modalities:
                kind = "image"
        return kind, action == "streamGenerateContent", ""

    def media(self, item: Any) -> bool:
        return _images(item) is not None or isinstance(item, bytes | bytearray)

    def takes(self, kind: str, item: Any) -> bool:
        return True  # images and speech are generateContent: any item plays

    def answer_media(self, kind: str, item: Any, r: Received) -> Answer:
        if item is None:
            item = [Image(PIXEL, "image/png")] if kind == "image" else _silence("pcm")
        if isinstance(item, bytes | bytearray):
            part = {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000",
                                   "data": base64.b64encode(bytes(item)).decode()}}  # fmt: skip
            prompt = max(1, len(json_dumps(r.get("contents"))) // 4)
            return Answer(json={
                "candidates": [{"content": {"role": "model", "parts": [part]},
                                "finishReason": "STOP", "index": 0}],
                "usageMetadata": {"promptTokenCount": prompt, "candidatesTokenCount": 16,
                                  "totalTokenCount": prompt + 16},
                "modelVersion": self.model(r), "responseId": _id("fake-"),
            })  # fmt: skip
        images = _images(item)
        plan = _plan(turn(images=images) if images is not None else item)
        return Answer(json=self.reply(plan, r))

    def embed(self, r: Received) -> dict[str, Any]:
        rows = []
        for item in r.get("requests") or ():
            parts = (item.get("content") or {}).get("parts") or ()
            text = "".join(p.get("text") or "" for p in parts)
            size = (item.get("embedContentConfig") or {}).get("outputDimensionality")
            rows.append({"values": vector(text, size or 8)})
        return {"embeddings": rows}

    def batch(self, fake: FakeProvider, r: Received, action: str, ident: str) -> Answer:
        """batchGenerateContent: a long-running operation with the results inline."""
        if action == "create":
            spec = r.get("batch") or {}
            path = f"{self.prefix}/{self.model(r)}:generateContent"
            items = ((spec.get("inputConfig") or {}).get("requests") or {}).get("requests") or ()
            lines: list[dict[str, Any]] = []
            for item in items:
                out = fake._next(Received("POST", path, "", r.headers, item.get("request") or {}))
                if isinstance(out, error):
                    line: dict[str, Any] = {"error": _error_json(self, out)["error"]}
                else:
                    line = {"response": out}
                if "metadata" in item:
                    line["metadata"] = item["metadata"]
                lines.append(line)
            name = _id("batches/fake-")
            n = str(len(lines))
            meta = {
                "@type": "type.googleapis.com/google.ai.generativelanguage.v1main.GenerateContentBatch",
                "name": name,
                "model": spec.get("model"),
                "displayName": spec.get("displayName"),
                "state": "BATCH_STATE_PENDING",
                "createTime": _NOW,
                "batchStats": {"requestCount": n, "pendingRequestCount": n},
            }
            raw = {"name": name, "metadata": meta}
            fake.jobs[name] = _Job(raw, lines)
            return Answer(json=raw)
        job = fake.jobs.get(ident)
        if job is None:
            return _fail(self, error(404, f"fake: no batch {ident}"))
        meta = job.raw["metadata"]
        if action == "cancel":
            meta.update(state="BATCH_STATE_CANCELLED", endTime=_NOW)
            job.raw["done"] = True
            return Answer(json={})
        if meta["state"] == "BATCH_STATE_PENDING":  # the first get ends it
            failed = sum("error" in line for line in job.lines)
            meta.update(
                state="BATCH_STATE_SUCCEEDED",
                endTime=_NOW,
                batchStats={
                    "requestCount": str(len(job.lines)),
                    "successfulRequestCount": str(len(job.lines) - failed),
                    "failedRequestCount": str(failed),
                    "pendingRequestCount": "0",
                },
            )
            output = {"inlinedResponses": {"inlinedResponses": job.lines}}
            job.raw.update(done=True, response=output)
        return Answer(json=job.raw)

    def reply(self, plan: _Plan, r: Received) -> dict[str, Any]:
        if plan.stop == "pause":
            raise self._no("stop='pause'")
        parts: list[dict[str, Any]] = []
        grounding: dict[str, Any] = {}
        signature: str | None = None
        for p in plan.parts:
            if isinstance(p, str):
                parts.append({"text": p})
            elif isinstance(p, _Thought):
                parts.append({"text": p.text, "thought": True})
                signature = p.signature
            elif isinstance(p, ToolCall):
                parts.append({"functionCall": {"id": p.id, "name": p.name, "args": p.arguments}})
            elif isinstance(p, Image):
                parts.append({"inlineData": {"mimeType": p.media_type, "data": p.base64()}})
            elif isinstance(p, web_search):
                grounding.setdefault("webSearchQueries", []).append(p.query)
                chunks = grounding.setdefault("groundingChunks", [])
                chunks.extend({"web": {"uri": u, "title": u}} for u in p.urls)
            else:
                parts.append(p)
        if signature is not None:
            calls = [p for p in parts if "functionCall" in p]
            signed = calls[0] if calls else next(p for p in parts if p.get("thought"))
            signed["thoughtSignature"] = signature
        u = self.usage(plan, r)
        if isinstance(u, Usage):
            u = {
                "promptTokenCount": u.input,
                "candidatesTokenCount": u.output - u.reasoning,
                "thoughtsTokenCount": u.reasoning,
                "cachedContentTokenCount": u.cache_read,
                "totalTokenCount": u.total,
            }
        out: dict[str, Any] = {
            "usageMetadata": u,
            "modelVersion": self.model(r),
            "responseId": _id("fake-"),
        }
        if plan.stop == "refusal":  # a blocked prompt: no candidate
            return {"promptFeedback": {"blockReason": "SAFETY"}, **out}
        candidate: dict[str, Any] = {
            "content": {"role": "model", "parts": parts},
            "finishReason": self.finishes.get(plan.stop, plan.stop),
            "index": 0,
        }
        if grounding:
            candidate["groundingMetadata"] = grounding
        return {"candidates": [candidate], **out}

    def model(self, r: Received) -> str:
        name = r.path.removeprefix(self.prefix + "/").rpartition(":")[0]
        return name or "fake"

    def events(
        self, reply: dict[str, Any], r: Received, chunk: int
    ) -> list[tuple[str | None, Any]]:
        if not reply.get("candidates"):
            return [(None, reply)]
        candidate = reply["candidates"][0]
        out: list[tuple[str | None, Any]] = []

        def part(p: dict[str, Any]) -> tuple[None, Any]:
            return None, {"candidates": [{"content": {"role": "model", "parts": [p]}, "index": 0}]}

        for p in candidate["content"]["parts"]:
            if "text" not in p:
                out.append(part(p))
                continue
            plain = {k: v for k, v in p.items() if k != "thoughtSignature"}
            texts = _pieces(p["text"], chunk) or [""]
            for i, t in enumerate(texts):
                piece = {**plain, "text": t}
                if i == len(texts) - 1 and "thoughtSignature" in p:
                    piece["thoughtSignature"] = p["thoughtSignature"]
                out.append(part(piece))
        last = {k: v for k, v in candidate.items() if k != "content"}
        meta = {k: v for k, v in reply.items() if k != "candidates"}
        out.append((None, {"candidates": [last], **meta}))
        return out

    def error(self, status: int, message: str, kind: str) -> Any:
        return {"error": {"code": status, "message": message, "status": kind}}

    def count(self, r: Received) -> dict[str, Any]:
        inner = r.get("generateContentRequest") or {}
        return {"totalTokens": max(1, len(json_dumps(inner.get("contents"))) // 4)}

    def models(self, names: Sequence[str]) -> dict[str, Any]:
        rows = [
            {
                "name": f"models/{n}",
                "displayName": n.capitalize(),
                "inputTokenLimit": 1_048_576,
                "outputTokenLimit": 65_536,
            }
            for n in names
        ]
        return {"models": rows}


_WIRES: dict[str, _Wire] = {
    "anthropic": _Anthropic(),
    "openai": _OpenAI(),
    "chat": _Chat(),
    "gemini": _Gemini(),
}
