"""`Provider` is the connection to a vendor; `Model` is what an app calls.

A provider is one Stario `Client` (HTTP/2 over TLS, pooled, retried, with
your middleware) and a vendor adapter. A model is a provider, a model name
and default options: a cheap value, so an app keeps several on one provider.

Every call goes through a `Request`, a plain value: `model.request(...)`
builds one, and `generate`, `stream` and `Provider.send` send one.
"""

import asyncio
import inspect
import threading
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, TypedDict, Unpack, cast, overload

from stario.http.client import Client, ConnectError, Transport, tls_context
from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._errors import (
    AIWireError,
    APIError,
    IncompleteError,
    OutputError,
    RefusalError,
    StreamEndedError,
)
from stario_aiwire._parts import Audio, Image, Message, Prompt, Text, as_messages
from stario_aiwire._request import Request, copy_json, merge
from stario_aiwire._results import (
    Embeddings,
    Event,
    Images,
    ModelInfo,
    Reply,
    Run,
    TextDelta,
    TokenCount,
    Transcript,
    Usage,
)
from stario_aiwire._schema import loader_of, name_of, output_schema_of
from stario_aiwire._tools import Tool, ToolErrorHook, ToolLike, as_tools, call_tools
from stario_aiwire.vendors._base import (
    SHAPE_ERRORS,
    Adapter,
    Call,
    ImageCall,
    SpeechCall,
    StreamState,
    TranscribeCall,
    checked,
    checked_event,
    malformed,
    parse_retry_after,
)

if TYPE_CHECKING:
    from stario.http.client import Send

    from stario_aiwire._batches import Batch, Batches

type Middleware = Callable[[Send], Send]

DEFAULT_TIMEOUT = 600.0
MAX_EVENT_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_RETRY_AFTER = 60.0
# Replies that are not an answer yet: structured output is not parsed on them.
_NOT_ANSWERS = frozenset({"tool_calls", "pause"})
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class CallOptions(TypedDict, total=False):
    """Options of a chat turn. A model holds defaults; a call overrides them
    (`extra` and `headers` merge with the model's, the rest replace).

    - `system`: the system prompt.
    - `max_tokens`: the output limit (Anthropic needs one: 16 000 if unset).
    - `temperature`: sent where the vendor has the field.
    - `stop_sequences`: text that ends the answer.
    - `effort`: how hard the model thinks, sent as given (`"low"` ... `"max"`).
    - `thinking`: ask for readable reasoning summaries where the vendor needs asking.
    - `tools`: functions, `Tool`s, or vendor tool dicts.
    - `tool_choice`: `"auto"`, `"none"`, `"required"`, a tool name, or the vendor's own dict.
    - `cache`: ask for prompt caching where it is opt-in (Anthropic); automatic elsewhere.
    - `extra`: merged into the request body last, for anything the vendor takes.
    - `headers`: request headers, over the provider's.
    - `timeout`: seconds for the call; `None` for no limit.
    """

    system: str | None
    max_tokens: int | None
    temperature: float | None
    stop_sequences: Sequence[str] | None
    effort: str | None
    thinking: bool
    tool_choice: str | dict[str, Any] | None
    cache: bool
    extra: dict[str, Any] | None
    headers: Mapping[str, str] | None
    timeout: float | None


class Options(CallOptions, total=False):
    """`CallOptions` and `tools` (`Model.run` takes `tools` as its own argument)."""

    tools: Sequence[ToolLike]


_OPTION_NAMES = frozenset(Options.__required_keys__ | Options.__optional_keys__)
_FACTORY_OPTION_NAMES = frozenset(
    {
        "api_key", "base_url", "api", "name", "organization", "project", "resource", "region",
        "host", "token", "profile", "betas", "credentials", "publisher", "gateway",
        "client_id", "client_secret", "access_key", "secret_key", "session_token",
        "anthropic_version", "max_tokens_field", "system_role", "stream_usage",
    }
)  # fmt: skip


def _provider_option_names() -> frozenset[str]:
    from stario_aiwire._providers import Settings

    return _FACTORY_OPTION_NAMES | Settings.__required_keys__ | Settings.__optional_keys__


def check_options(options: Mapping[str, Any]) -> None:
    """Raise `TypeError` for an option name the library does not know: a
    misspelled `temprature` must not vanish. Vendor fields go in `extra=`."""
    unknown = options.keys() - _OPTION_NAMES
    if not unknown:
        return
    name = sorted(unknown)[0]
    if name in _provider_option_names():
        raise TypeError(
            f"{name!r} is a provider setting, not a model option "
            f"(pass it to the provider factory, or in settings={{{name!r}: ...}} to connect())"
        )
    import difflib  # only on the error path

    close = difflib.get_close_matches(name, sorted(_OPTION_NAMES), n=1)
    hint = f"; did you mean {close[0]!r}?" if close else ""
    raise TypeError(
        f"unknown option {name!r}{hint} (a vendor field goes in extra={{{name!r}: ...}})"
    )


type UsageHook = Callable[[str, Usage], Awaitable[None] | None]


# -- the provider -------------------------------------------------------------------

_TLS: list[Any] = []
_TLS_LOCK = threading.Lock()


def _shared_tls() -> Any:
    """One TLS context for the process: each holds a copy of the system trust
    store (about 0.75 MB), and every provider can share one."""
    if not _TLS:
        with _TLS_LOCK:
            if not _TLS:
                _TLS.append(tls_context())
    return _TLS[0]


class Provider:
    """The connection to one vendor. Open one per vendor, in bootstrap.

    - `headers`, `params`: sent on every request.
    - `middleware`: Stario client middleware (`Send -> Send`), outermost first:
      logging, metering, auth. The retry layer runs inside it.
    - `attempt_middleware`: the same, inside the retry layer: it runs once per
      attempt (per-attempt spans, request signing, budgets, breakers).
    - `timeout`: seconds for a whole call (600); `stream_timeout` for a
      stream (none: HTTP/2 pings find a dead connection); `stall_timeout`:
      the longest gap between bytes (none).
    - `max_retries`: retries before any answer byte, on failed connects and
      408, 409, 429, 5xx, 529, obeying `retry-after` (2; `0` turns them off).
    - `transport`: a Stario `Send`, such as `AppTransport(app)` in tests.
    - `shared`: several event loops call this provider (Stario's rule).
    - `on_usage`: called as `on_usage(model, usage)` after every call that
      reports usage: replies, streams (a cancelled one too), embeddings,
      images, transcripts. Sync or async. Meter cost per user with it.
    - `max_concurrency`: calls in flight at most on this provider; a stream
      holds its place until it closes (none).
    - `tokens_per_minute`: a budget of input plus output tokens in any 60 s;
      a call waits to start while the usage reported in the last minute is
      at the budget (none). It counts what the vendor reports, so one call
      can go over; set it a little under the vendor's limit.
    - `tracer`: an OpenTelemetry tracer: one span per call with the GenAI
      attributes (model, tokens, finish reason, error type), no prompt text.

    `client` is the Stario `Client` itself; `send(Request(...))` reaches any
    route of the vendor's API, with this provider's key and retries.
    """

    def __init__(
        self,
        adapter: Adapter,
        *,
        base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        middleware: Sequence[Middleware] = (),
        attempt_middleware: Sequence[Middleware] = (),
        timeout: float | None = DEFAULT_TIMEOUT,
        stream_timeout: float | None = None,
        stall_timeout: float | None = None,
        max_retries: int = 2,
        max_response_bytes: int | None = MAX_RESPONSE_BYTES,
        transport: Any = None,
        shared: bool | None = None,
        name: str | None = None,
        on_usage: UsageHook | None = None,
        max_concurrency: int | None = None,
        tokens_per_minute: int | None = None,
        tracer: Any = None,
    ) -> None:
        self.adapter = adapter
        self.name = name or adapter.vendor
        self.stream_timeout = stream_timeout
        self.on_usage = on_usage
        self.limit = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        self.tokens_per_minute = tokens_per_minute
        self.tracer = tracer
        self._spent: deque[tuple[float, int]] = deque()  # (loop time, tokens) of the last minute
        self._spent_total = 0
        # Usage is gathered when a hook or a budget wants it.
        self.counts_usage = on_usage is not None or bool(tokens_per_minute)
        self._batches: Batches | None = None
        all_headers = adapter.auth_headers(api_key)
        if headers:
            all_headers.update({k.lower(): v for k, v in headers.items()})
        self._transport = Transport(tls=_shared_tls(), shared=shared) if transport is None else None
        layers = list(middleware)
        if max_retries > 0:
            layers.append(retrying(max_retries, body_retry_after=adapter.body_retry_after))
        layers.extend(attempt_middleware)
        self.client = Client(
            base_url=base_url.rstrip("/"),
            headers=all_headers,
            params=dict(params) if params else None,
            timeout=timeout,
            stall_timeout=stall_timeout,
            max_response_bytes=max_response_bytes,
            middleware=layers,
            transport=transport if transport is not None else self._transport,
            shared=shared,
        )

    def model(self, name: str, **defaults: Unpack[Options]) -> Model:
        """A model on this provider, with default options for every call."""
        check_options(defaults)
        if defaults.get("headers"):
            defaults = {**defaults, "headers": _lower_headers(defaults["headers"])}  # type: ignore[assignment]
        return Model(self, name, defaults)

    async def send(self, request: Request, *, model: str = "") -> Any:
        """Send a request and return Stario's `Response`, its body read.

        A status of 400 or more raises the vendor's `APIError`. This is how
        to reach a route the library does not cover (batches, files).
        """
        kwargs: dict[str, Any] = {}
        if request.form is None and request.files is None and request.method not in ("GET", "HEAD"):
            kwargs["json"] = request.body
        if request.files:
            kwargs["files"] = request.files
        if request.form:
            kwargs["data"] = request.form
        if request.headers:
            kwargs["headers"] = request.headers
        if request.timeout is not ...:
            kwargs["timeout"] = request.timeout
        if self.tokens_per_minute:
            await self.wait_for_budget()
        if self.limit is None:
            response = await self.client.request(request.method, request.path, **kwargs)
        else:
            async with self.limit:
                response = await self.client.request(request.method, request.path, **kwargs)
        if response.status_code >= 400:
            err = self.adapter.error(response.status_code, _body(response), response.headers)
            raise _attach_error_context(err, request, model)
        return response

    @property
    def batches(self) -> "Batches":  # noqa: UP037 - lazy TYPE_CHECKING import
        """Batch jobs on this vendor (about half the price, answered within 24 hours):
        `create`, `get`, `wait`, `cancel`, `results`. Raises `UnsupportedError` for a
        vendor with no batch API."""
        if self._batches is None:
            from stario_aiwire._batches import Batches

            self._batches = Batches(self)
        return self._batches

    async def models(self) -> list[ModelInfo]:
        """Every model the key can use (all pages)."""
        out: list[ModelInfo] = []
        cursor: str | None = None
        seen: set[str] = set()
        while True:
            response = await self.send(self.adapter.models_request(cursor))
            page, cursor = _parse(self.adapter, self.adapter.model_page, _json(self, response))
            out.extend(page)
            if not cursor or not page or cursor in seen:  # never a loop
                return out
            seen.add(cursor)

    async def wait_for_budget(self) -> None:
        """Wait while the tokens reported in the last 60 s reach `tokens_per_minute`."""
        budget = self.tokens_per_minute
        if not budget:
            return
        loop = asyncio.get_running_loop()
        spent = self._spent
        while True:
            now = loop.time()
            while spent and spent[0][0] <= now - 60.0:
                self._spent_total -= spent.popleft()[1]
            if self._spent_total < budget or not spent:
                return
            await asyncio.sleep(spent[0][0] + 60.0 - now)

    async def report(self, model: str, usage: Usage) -> None:
        """Count `usage` against the budget and give it to the `on_usage` hook."""
        if self.tokens_per_minute:
            tokens = usage.input + usage.output
            if tokens:
                self._spent.append((asyncio.get_running_loop().time(), tokens))
                self._spent_total += tokens
        hook = self.on_usage
        if hook is not None:
            result = hook(model, usage)
            if inspect.isawaitable(result):
                await result

    async def aclose(self) -> None:
        await self.client.aclose()
        if self._transport is not None:
            await self._transport.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"Provider({self.name!r}, {self.client.base_url!r})"


def _lower_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers.items()}


def _decode_error_body(raw: bytes) -> Any:
    try:
        return json_loads(raw)
    except ValueError, RecursionError:
        return raw.decode("utf-8", "replace")


def _body(response: Any) -> Any:
    try:
        return response.json()
    except ValueError, RecursionError:
        return response.text  # a property on Stario's Response


def _json(provider: Provider, response: Any) -> Any:
    """The answer's JSON. A body that is not JSON raises `AIWireError`."""
    try:
        return response.json()
    except (ValueError, RecursionError) as exc:
        raise malformed(provider.adapter.vendor, exc, response.content) from exc


def _parse[T](adapter: Adapter, how: Callable[..., T], *args: Any) -> T:
    """`how(*args)`, the adapter reading a vendor's JSON. JSON of another
    shape than the vendor's API documents raises `AIWireError`, not a
    `KeyError` from inside the adapter, and so does a result with a field
    of the wrong type (it would fail later, in the app's code)."""
    try:
        return checked(how(*args))
    except AIWireError:
        raise
    except SHAPE_ERRORS as exc:
        raise malformed(adapter.vendor, exc, args[0] if args else None) from exc


# -- the model -------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Model:
    """A model name on a provider, with default options.

    ```python
    reply = await model.generate("Name three moons of Jupiter.")
    ```
    """

    provider: Provider
    name: str
    defaults: Options = field(default_factory=lambda: Options())
    owns_provider: bool = False

    def with_options(self, **changes: Unpack[Options]) -> Model:
        """The same model with other default options (merged as a call's are).
        The returned model does not own its provider."""
        check_options(changes)
        return Model(self.provider, self.name, self._merged(changes), owns_provider=False)

    # -- requests --------------------------------------------------------------------

    def request(
        self,
        prompt: Prompt,
        *,
        output: Any = None,
        stream: bool = False,
        **options: Unpack[Options],
    ) -> Request:
        """The request a call would send, as a plain value to read or change.

        `generate(req)` or `stream(req)` (when built with `stream=True`) sends it.
        The body is a copy: changing it changes neither the model's defaults
        nor the conversation's parts.
        """
        req = self._build(prompt, output, stream, options)
        req.body = copy_json(req.body)
        return req

    def _build(
        self, prompt: Prompt, output: Any, stream: bool, options: Mapping[str, Any]
    ) -> Request:
        """`request()` without the copy: the calls send it at once, unseen."""
        merged = self._merged(options)
        call = self._call(prompt, merged, stream)
        _check_tool_choice(call, merged.get("extra"))
        if output is not None:
            call.output_schema = output_schema_of(output)
            call.output_name = name_of(output)
        req = self.provider.adapter.chat_request(call)
        req.output = output
        if merged.get("extra"):
            merge(req.body, merged["extra"])
        if merged.get("headers"):
            req.headers.update(_lower_headers(merged["headers"]))  # type: ignore[arg-type]
        if "timeout" in merged:
            req.timeout = merged["timeout"]
        elif stream:
            req.timeout = self.provider.stream_timeout
        return req

    # -- calls --------------------------------------------------------------------------

    @overload
    async def generate[T](
        self, prompt: Prompt | Request, *, output: type[T], **options: Unpack[Options]
    ) -> Reply[T]: ...

    @overload
    async def generate(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]: ...

    async def generate(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]:
        """One model turn. With `output=SomeType`, `reply.output` is a `SomeType`.

        `prompt` is a `str`, a `Message`, a list of them, or a `Request`.
        """
        req = self._take(prompt, output, options, stream=False)
        if self.provider.tracer is None:
            return await self._generate(req)
        from stario_aiwire._trace import Span

        span = Span(self.provider.tracer, self.provider.name, "chat", self.name, req.body)
        try:
            reply = await self._generate(req)
        except BaseException as exc:
            reply = getattr(exc, "reply", None)
            if isinstance(exc, OutputError) and reply is not None:
                span.finish(reply)  # the call worked; the answer did not parse
            else:
                span.fail(exc)
            raise
        span.finish(reply)
        return reply

    async def _generate(self, req: Request) -> Reply:
        provider = self.provider
        response = await provider.send(req, model=self.name)
        reply = _parse(provider.adapter, provider.adapter.reply, _json(provider, response))
        reply.headers = response.headers
        reply.status = response.status_code
        if provider.counts_usage:
            await provider.report(reply.model or self.name, reply.usage)
        if req.output is not None and reply.stop not in _NOT_ANSWERS:
            _apply_output(reply, req.output)
        return reply

    async def extract[T](
        self, output: type[T], prompt: Prompt, *, retries: int = 0, **options: Unpack[Options]
    ) -> T:
        """Ask for a value of `output`'s type and return it. Raises
        `RefusalError`, `IncompleteError` or `OutputError`, each with the reply.

        `retries=N` asks again up to N times when the answer does not parse:
        the model sees its answer and the error, and corrects it. Usage of
        every attempt goes to the provider's `on_usage` hook; for the usage
        itself, call `generate(prompt, output=T)` and read `reply.usage`.
        """
        messages = as_messages(prompt)
        for attempt in range(retries + 1):
            try:
                reply = await self.generate(messages, output=output, **options)
            except OutputError as exc:
                if (
                    attempt >= retries
                    or exc.reply is None
                    or isinstance(exc, (RefusalError, IncompleteError))
                ):
                    raise
                messages = [
                    *messages,
                    exc.reply.message,
                    Message(
                        "user",
                        (
                            Text(
                                f"That answer is not valid: {exc}. "
                                "Answer again with only the corrected JSON."
                            ),
                        ),
                    ),
                ]
                continue
            if reply.stop in _NOT_ANSWERS:  # tool calls or a pause: there is no answer to parse
                raise OutputError(
                    f"the model stopped with {reply.stop!r}, not an answer; "
                    "use run(..., output=...) to run its tools",
                    reply,
                )
            return reply.output
        raise AssertionError("unreachable")

    @overload
    def stream[T](
        self, prompt: Prompt | Request, *, output: type[T], **options: Unpack[Options]
    ) -> Stream[T]: ...

    @overload
    def stream(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Stream[Any]: ...

    def stream(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Stream[Any]:
        """Stream one model turn: `async with model.stream(...) as s:`."""
        return Stream(self.provider, self._take(prompt, output, options, stream=True), self.name)

    @overload
    async def run[T](
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: type[T],
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[T]: ...

    @overload
    async def run(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: Any = None,
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[Any]: ...

    async def run(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: Any = None,
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[Any]:
        """Call the model, run the tools it asks for, repeat until it answers.

        Stops after `max_steps` model calls (`run.stop` is then
        `"tool_calls"`). `on_step` sees each reply before its tools run.
        A forcing `tool_choice` (`"required"`, a name, a dict) applies to the first step only.
        A tool that raises becomes an error result the model reads:
        `"<ExceptionName>: <message>"`, or what `on_tool_error(call, exc)` returns.
        """
        check_options(options)
        if tools is None:
            tools = self.defaults.get("tools", ())
        forced = self._merged(options).get("tool_choice")
        return await run_loop(
            self.generate, prompt, tools, max_steps, output, on_step, concurrency,
            on_tool_error, forced, options,
        )  # fmt: skip

    async def batch(
        self, prompts: Mapping[str, Prompt], *, output: Any = None, **options: Unpack[Options]
    ) -> "Batch":  # noqa: UP037 - lazy TYPE_CHECKING import
        """Send many prompts as one batch job; each key comes back on its result.
        Read the answers with `provider.batches.results(batch, output=...)`."""
        items = {key: self.request(p, output=output, **options) for key, p in prompts.items()}
        return await self.provider.batches.create(items)

    async def count_tokens(self, prompt: Prompt, **options: Unpack[Options]) -> TokenCount:
        """Input tokens a call would cost (Anthropic, OpenAI Responses, Gemini)."""
        merged = self._merged(options)
        adapter = self.provider.adapter
        call = self._call(prompt, merged, False)
        _check_tool_choice(call, merged.get("extra"))
        req = adapter.count_request(call, merged.get("extra"))
        response = await self.provider.send(self._own(req, merged), model=self.name)
        count = _parse(adapter, adapter.token_count, _json(self.provider, response))
        count.headers = response.headers
        count.status = response.status_code
        return count

    async def embed(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
        batch_size: int | None = None,
        concurrency: int | None = 4,
    ) -> Embeddings:
        """Embed texts with this embedding model: one `array("f")` per text.

        `batch_size=N` sends the texts N per request (the vendor's limit is
        yours to pick: OpenAI takes 2048, Gemini 100), `concurrency` of them
        at a time; vectors come back in the order of `texts`, usage summed,
        and `raw` is then the list of each request's JSON.
        """
        if isinstance(texts, str):
            raise TypeError("embed takes a list of texts; wrap one text in a list")
        texts = list(texts)
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if batch_size is None or len(texts) <= batch_size:
            return await self._embed(texts, dimensions, extra, headers, timeout)
        limit = asyncio.Semaphore(concurrency) if concurrency else None

        async def one(chunk: list[str]) -> Embeddings:
            if limit is None:
                return await self._embed(chunk, dimensions, extra, headers, timeout)
            async with limit:
                return await self._embed(chunk, dimensions, extra, headers, timeout)

        try:
            async with asyncio.TaskGroup() as group:  # one failure cancels the rest
                tasks = [
                    group.create_task(one(texts[i : i + batch_size]))
                    for i in range(0, len(texts), batch_size)
                ]
        except ExceptionGroup as failed:
            raise failed.exceptions[0] from None  # the vendor's error, as one call raises it
        parts = [task.result() for task in tasks]
        first = parts[0]
        vectors = [v for part in parts for v in part.vectors]
        usage = Usage()
        for part in parts:
            usage = usage + part.usage
        return Embeddings(
            vectors, usage, first.model, [part.raw for part in parts], first.headers, first.status
        )

    async def _embed(
        self,
        texts: list[str],
        dimensions: int | None,
        extra: dict[str, Any] | None,
        headers: Mapping[str, str] | None,
        timeout: Any,
    ) -> Embeddings:
        adapter = self.provider.adapter
        req = adapter.embed_request(self.name, texts, dimensions)
        span = None
        if self.provider.tracer is not None:
            from stario_aiwire._trace import Span

            span = Span(self.provider.tracer, self.provider.name, "embeddings", self.name, None)
        try:
            data, response = await self._endpoint(req, extra, headers, timeout)
        except BaseException as exc:
            if span is not None:
                span.fail(exc)
            raise
        result = _parse(adapter, adapter.embeddings, data)
        if span is not None:
            span.finish(result)
        result.headers, result.status = response.headers, response.status_code
        await self._report(result.model, result.usage)
        return result

    async def image(
        self,
        prompt: str,
        *,
        images: Image | Sequence[Image] = (),
        mask: Image | None = None,
        size: str | None = None,
        aspect_ratio: str | None = None,
        quality: str | None = None,
        n: int | None = None,
        background: str | None = None,
        format: str | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Images:
        """Make images from `prompt`, or edit `images` as `prompt` says.

        Each setting goes to the vendor's field for it; a setting the vendor
        has no field for raises `UnsupportedError` before a request.
        """
        if isinstance(images, Image):
            images = (images,)
        call = ImageCall(
            self.name,
            prompt,
            tuple(images),
            mask,
            size,
            aspect_ratio,
            quality,
            n,
            background,
            format,
        )
        adapter = self.provider.adapter
        data, response = await self._endpoint(adapter.image_request(call), extra, headers, timeout)
        result = _parse(adapter, adapter.images, data)
        result.headers, result.status = response.headers, response.status_code
        await self._report(result.model, result.usage)
        return result

    async def transcribe(
        self,
        audio: Audio,
        *,
        language: str | None = None,
        prompt: str | None = None,
        detailed: bool = False,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Transcript:
        """Speech to text, on vendors with a transcription route (OpenAI and the
        hosts that copy it). `detailed=True` asks for timed segments."""
        call = TranscribeCall(self.name, audio, language, prompt, detailed)
        adapter = self.provider.adapter
        req = adapter.transcribe_request(call)
        data, response = await self._endpoint(req, extra, headers, timeout)
        result = _parse(adapter, adapter.transcript, data)
        result.headers, result.status = response.headers, response.status_code
        await self._report("", result.usage)
        return result

    async def speak(
        self,
        text: str,
        *,
        voice: str,
        format: str | None = None,
        instructions: str | None = None,
        speed: float | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Audio:
        """Text to speech. The audio comes as the vendor sent it; its
        `media_type` says what it is (`Audio.to_wav()` wraps raw PCM)."""
        call = SpeechCall(self.name, text, voice, format, instructions, speed)
        adapter = self.provider.adapter
        req = adapter.speech_request(call)
        data, response = await self._endpoint(req, extra, headers, timeout)
        return _parse(adapter, adapter.speech, data, response.headers, call)

    # -- lifetime, when the model owns its provider (`connect`) ------------------------

    async def aclose(self) -> None:
        if self.owns_provider:
            await self.provider.aclose()

    async def __aenter__(self) -> Self:
        if not self.owns_provider:
            raise TypeError(
                "this Model does not own its Provider; "
                "use 'async with provider:' or 'async with ai.connect(\"vendor:model\"):'"
            )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"Model({self.provider.name}:{self.name})"

    # -- inside ------------------------------------------------------------------------

    async def _report(self, model: str, usage: Usage) -> None:
        if self.provider.counts_usage and (usage.input or usage.output):
            await self.provider.report(model or self.name, usage)

    def _merged(self, options: Mapping[str, Any]) -> Options:
        if not options:
            return self.defaults
        check_options(options)
        out: dict[str, Any] = {**self.defaults, **options}
        mine_extra, theirs_extra = self.defaults.get("extra"), options.get("extra")
        if mine_extra and theirs_extra:
            out["extra"] = merge(dict(mine_extra), theirs_extra)
        mine_headers, theirs_headers = self.defaults.get("headers"), options.get("headers")
        if mine_headers and theirs_headers:
            out["headers"] = {**_lower_headers(mine_headers), **_lower_headers(theirs_headers)}
        elif theirs_headers:
            out["headers"] = _lower_headers(theirs_headers)
        elif mine_headers:
            out["headers"] = _lower_headers(mine_headers)
        return out  # type: ignore[return-value]

    def _call(self, prompt: Prompt, merged: Options, stream: bool) -> Call:
        system, messages = _split_system(as_messages(prompt), merged.get("system"))
        tools = merged.get("tools")
        return Call(
            model=self.name,
            system=system,
            messages=messages,
            max_tokens=merged.get("max_tokens"),
            temperature=merged.get("temperature"),
            stop_sequences=merged.get("stop_sequences"),
            effort=merged.get("effort"),
            thinking=merged.get("thinking", False),
            tools=as_tools(tools) if tools else (),
            tool_choice=merged.get("tool_choice"),
            cache=merged.get("cache", False),
            stream=stream,
        )

    def _take(
        self, prompt: Prompt | Request, output: Any, options: Mapping[str, Any], *, stream: bool
    ) -> Request:
        if not isinstance(prompt, Request):
            return self._build(prompt, output, stream, options)
        if output is not None or options:
            raise TypeError("a Request carries its options: change the Request instead")
        if prompt.stream != stream:
            want = "model.request(..., stream=True)" if stream else "model.request(...)"
            raise ValueError(f"this Request was built for the other kind of call; use {want}")
        return prompt

    def _own(self, req: Request, merged: Mapping[str, Any]) -> Request:
        if merged.get("headers"):
            req.headers.update(_lower_headers(merged["headers"]))
        if "timeout" in merged:
            req.timeout = merged["timeout"]
        return req

    async def _endpoint(
        self,
        req: Request,
        extra: dict[str, Any] | None,
        headers: Mapping[str, str] | None,
        timeout: Any,
    ) -> tuple[Any, Any]:
        """Send a request that is not a chat turn: the model's headers and
        timeout apply, then this call's; `extra` merges into the body or the form."""
        self._own(req, self.defaults)
        if extra:
            if req.form is not None:
                for key, value in extra.items():
                    if value is None:
                        req.form.pop(key, None)  # a form has no null: the field is left out
                    elif isinstance(value, dict) or (
                        isinstance(value, list) and any(isinstance(v, dict | list) for v in value)
                    ):
                        req.form[key] = json_dumps(value)
                    else:
                        req.form[key] = value  # a list of scalars repeats the field
            else:
                merge(req.body, extra)
        if headers:
            req.headers.update(_lower_headers(headers))
        if timeout is not ...:
            req.timeout = timeout
        response = await self.provider.send(req, model=self.name)
        return (response.content if req.binary else _json(self.provider, response)), response


async def run_loop(
    generate: Callable[..., Awaitable[Reply]],
    prompt: Prompt,
    tools: Sequence[ToolLike],
    max_steps: int,
    output: Any,
    on_step: Callable[[Reply], Awaitable[None] | None] | None,
    concurrency: int | None,
    on_tool_error: ToolErrorHook | None,
    forced: Any,
    options: Mapping[str, Any],
    send_tools: bool = True,
) -> Run:
    """The tool loop of `Model.run`, over any `generate` (a model, a fallback).

    With `send_tools=False` the tools are only run here; each model sends its
    own default tools (a fallback whose models carry different server tools).
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    messages = as_messages(prompt)
    tool_list = as_tools(tools)
    step_options: dict[str, Any] = {**options, "tools": tool_list} if send_tools else dict(options)
    replies: list[Reply] = []
    total = Usage()
    for _ in range(max_steps):
        # The schema rides on every step (vendors allow it next to tools);
        # only an answer that is not a tool call is parsed.
        reply = await generate(messages, output=output, **step_options)
        replies.append(reply)
        messages.append(reply.message)
        total = total + reply.usage
        if on_step is not None:
            result = on_step(reply)
            if inspect.isawaitable(result):
                await result
        if reply.stop == "pause":
            continue
        if reply.stop != "tool_calls" or not reply.tool_calls:
            break
        messages.append(
            await call_tools(
                reply.tool_calls, tool_list, concurrency=concurrency, on_error=on_tool_error
            )
        )
        if forced not in (None, "auto", "none"):
            step_options["tool_choice"] = None  # a forced choice could never let it answer
            forced = None
    return Run(replies, messages, total)


def _split_system(messages: list[Message], system: str | None) -> tuple[str | None, list[Message]]:
    """The system prompt: the `system` option, then leading system messages,
    joined by a blank line. A system message later stays where it is."""
    lead = [system] if system else []
    start = 0
    while start < len(messages) and messages[start].role == "system":
        lead.append(messages[start].text)
        start += 1
    return ("\n\n".join(lead) if lead else None), messages[start:]


def _apply_output(reply: Reply, output: Any) -> None:
    if reply.stop in ("refusal", "content_filter"):
        raise RefusalError(f"the model declined ({reply.stop_raw or reply.stop})", reply)
    if reply.stop == "max_tokens":
        raise IncompleteError("the output limit cut the answer off; raise max_tokens", reply)
    text = reply.text
    try:
        value = json_loads(text)
    except ValueError, RecursionError:
        raise OutputError(f"the answer is not JSON: {text[:200]!r}", reply) from None
    try:
        reply.output = loader_of(output)(value)
    except OutputError as exc:
        exc.reply = reply
        raise
    except (TypeError, ValueError) as exc:
        raise OutputError(str(exc), reply) from exc
    except RecursionError:  # a parser with a deep stack let a hostile answer through
        raise OutputError("the answer is nested too deep to read", reply) from None


# -- streams ---------------------------------------------------------------------------


class Stream[T = Any]:
    """One streamed model turn. Open it with `async with`.

    ```python
    async with model.stream("Write a haiku") as s:
        async for text in s.text():
            print(text, end="")
    s.reply.usage
    ```

    `s.response` is Stario's response (status, headers) from the moment the
    stream opens. Iterating `s` gives every event: deltas, and a
    `VendorEvent` for each event that is not one. Leaving the block ends the
    exchange; on HTTP/2 the stream resets and the connection stays.

    Leaving early (a `break`, a user's stop button, a cancelled task) still
    gives `s.reply`: what arrived, with `stop == "cancelled"`, ready to keep
    in the conversation. Its usage is what the vendor reported so far.
    """

    __slots__ = (
        "_block",
        "_events",
        "_failed",
        "_held",
        "_model",
        "_provider",
        "_reply",
        "_request",
        "_span",
        "_state",
        "response",
    )

    def __init__(self, provider: Provider, request: Request, model: str = "") -> None:
        self._provider = provider
        self._model = model or _model_of(request)
        self._span: Any = None
        self._request = request
        self._block: Any = None
        self.response: Any = None
        self._state: StreamState = provider.adapter.stream_state()
        self._events: AsyncIterator[Event] | None = None
        self._reply: Reply | None = None
        self._held = False
        self._failed = False  # the reader raised: the app has its error

    @property
    def request(self) -> Request:
        return self._request

    async def __aenter__(self) -> Self:
        req = self._request
        kwargs: dict[str, Any] = {"json": req.body}
        if req.headers:
            kwargs["headers"] = req.headers
        if req.timeout is not ...:
            kwargs["timeout"] = req.timeout
        if self._provider.tracer is not None:
            from stario_aiwire._trace import Span

            self._span = Span(
                self._provider.tracer, self._provider.name, "chat", self._model, req.body
            )
        if self._provider.tokens_per_minute:
            await self._provider.wait_for_budget()
        limit = self._provider.limit
        if limit is not None:
            await limit.acquire()
            self._held = True
        try:
            self._block = self._provider.client.stream(req.method, req.path, **kwargs)
            response = await self._block.__aenter__()
            if response.status_code >= 400:
                # Raised straight from the call: an error held in a local of
                # this frame, which its traceback holds, makes a reference cycle.
                raise await self._error(response)
        except BaseException as exc:
            self._release()
            if self._span is not None:
                self._span.fail(exc)
            raise
        self.response = response
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        exit_exc = exc
        try:
            try:
                await self._close_events(exc)
            except BaseException as close_exc:
                exit_exc = close_exc
                raise
            finally:
                try:
                    await self._block.__aexit__(exc_type, exc, tb)
                except BaseException as block_exc:
                    exit_exc = block_exc
                    raise
                finally:
                    self._release()
        finally:
            try:
                if self._reply is None and self.response is not None:
                    try:
                        await self._keep_partial()
                    except Exception:
                        if exit_exc is None and not self._failed:
                            raise
                        # an error is on its way out, or the app has had it from the
                        # reader: do not raise another behind it
            finally:
                span = self._span
                if span is not None:
                    self._span = None
                    failed = exit_exc is not None and not isinstance(
                        exit_exc, asyncio.CancelledError
                    )
                    if failed and not (
                        isinstance(exit_exc, OutputError) and self._reply is not None
                    ):
                        span.fail(exit_exc)
                    else:
                        span.finish(self._reply)

    async def _keep_partial(self) -> None:
        """The reply from what arrived before the app left the block."""
        reply = _parse(self._provider.adapter, self._state.finish)
        reply.headers = self.response.headers
        reply.status = self.response.status_code
        if not self._state.done:
            # A tool call or a thinking block cut off cannot go back to the
            # vendor (no result, no signature): the message keeps the text,
            # and `raw` keeps everything that arrived.
            reply.stop, reply.stop_raw = "cancelled", ""
            texts = tuple(Text(part.text) for part in reply.message.parts if isinstance(part, Text))
            reply.message = Message("assistant", texts)
        self._reply = reply
        await self._provider.report(reply.model or self._model, reply.usage)

    async def _error(self, response: Any) -> APIError:
        """The vendor's error from a failed stream's body; the exchange ends."""
        try:
            data = _decode_error_body(await response.body())
            err = self._provider.adapter.error(response.status_code, data, response.headers)
            return _attach_error_context(err, self._request, self._model)
        finally:
            await self._block.__aexit__(None, None, None)

    async def _close_events(self, exc: BaseException | None) -> None:
        """End the reader now. A `break` leaves it suspended, and its frame
        holds this stream: a cycle that keeps the response's buffers until
        the cyclic GC finds it (a leak under load)."""
        events = self._events
        if events is None:
            return
        try:
            await cast(Any, events).aclose()
        except Exception as error:
            # "already running": another task is inside the reader (the block
            # was left from a second task); the HTTP block's exit ends it.
            running = isinstance(error, RuntimeError) and "already running" in str(error)
            if exc is None and not running:
                raise

    def _release(self) -> None:
        if self._held:
            self._held = False
            assert self._provider.limit is not None
            self._provider.limit.release()

    def __aiter__(self) -> AsyncIterator[Event]:
        if self._events is None:
            if self.response is None:
                raise RuntimeError("open the stream first: async with model.stream(...) as s")
            self._events = self._read()
        return self._events

    async def _read(self) -> AsyncIterator[Event]:
        state = self._state
        out: list[Event] = []
        decode = self._provider.adapter.decode_stream
        # Closed in `finally`: `async for` leaves an iterator it breaks out of open.
        source: Any = (
            self.response.iter_events(max_event_bytes=MAX_EVENT_BYTES)
            if decode is None
            else decode(self.response)
        )
        data: Any = None  # the event being read, shown when it is not the vendor's shape
        try:
            async for event in source:
                if decode is None:
                    data = event["data"]
                    if data == "[DONE]" or not data:
                        continue
                    name, parsed = event.get("event", ""), json_loads(data)
                else:
                    name, data = event
                    parsed = data
                try:
                    state.feed(name, parsed, out)
                except APIError as exc:  # an error event: give it the response's headers
                    if exc.headers is None:
                        exc.headers = self.response.headers
                    _attach_error_context(exc, self._request, self._model)
                    raise
                if out:
                    for item in out:
                        if type(item) is not TextDelta or type(item.text) is not str:
                            checked_event(item)  # raises for a field of the wrong type
                        yield item
                    out.clear()
        except Exception as exc:
            self._failed = True
            if isinstance(exc, AIWireError) or not isinstance(exc, SHAPE_ERRORS):
                raise
            raise malformed(self._provider.adapter.vendor, exc, data) from exc
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()
        try:
            reply = _parse(self._provider.adapter, state.finish)
        except AIWireError:
            self._failed = True
            raise
        reply.headers = self.response.headers
        reply.status = self.response.status_code
        self._reply = reply
        await self._provider.report(reply.model or self._model, reply.usage)
        if not state.done:
            raise StreamEndedError("the stream ended before the vendor finished the reply", reply)
        output = self._request.output
        if output is not None and reply.stop not in _NOT_ANSWERS:
            _apply_output(reply, output)

    async def text(self) -> AsyncIterator[str]:
        """The answer's text as it arrives."""
        async for event in self:
            if type(event) is TextDelta:
                yield event.text

    async def final(self) -> Reply[T]:
        """Read what is left and return the whole reply."""
        async for _ in self:
            pass
        return self.reply

    @property
    def reply(self) -> Reply[T]:
        if self._reply is None:
            raise AIWireError("the stream is not finished: read it to the end, or await final()")
        return cast(Reply[T], self._reply)


def _attach_error_context(err: APIError, req: Request, model: str = "") -> APIError:
    if not err.method:
        err.method = req.method
    if not err.path:
        err.path = req.path
    if not err.model:
        err.model = model or _model_of(req)
    return err


def _check_tool_choice(call: Call, extra: dict[str, Any] | None) -> None:
    choice = call.tool_choice
    if not isinstance(choice, str) or choice in ("auto", "none", "required"):
        return
    tool_names = {t.name for t in call.tools if isinstance(t, Tool)}
    has_vendor_tools = any(isinstance(t, dict) for t in call.tools) or bool(
        extra and "tools" in extra
    )
    if choice == "any" and not has_vendor_tools and "any" not in tool_names:
        raise ValueError("tool_choice='any' is not valid; use 'required' to force any tool")
    if call.tools and not has_vendor_tools and choice not in tool_names:
        import difflib  # only on the error path

        candidates = sorted({"auto", "none", "required", *tool_names})
        close = difflib.get_close_matches(choice, candidates, n=1)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"unknown tool_choice {choice!r}{hint} (tools: {', '.join(sorted(tool_names))})"
        )


def _model_of(request: Request) -> str:
    model = request.body.get("model") if isinstance(request.body, dict) else None
    return model if isinstance(model, str) else ""


# -- retries ---------------------------------------------------------------------------


def retrying(max_retries: int, *, body_retry_after: bool = False) -> Middleware:
    """Stario client middleware: retry what is safe, before any answer byte.

    On a failed connect, and on 408, 409, 429, 500, 502, 503, 504, 529 unless
    the vendor says `x-should-retry: false`. The wait is the vendor's
    `retry-after(-ms)` (or `retry_after` in a 429 JSON body when
    `body_retry_after=True`); a wait over 60 s returns the error instead.
    With no such header: 0.5 s doubling with jitter, up to 8 s.
    """

    def wrap(send: Any) -> Any:
        async def with_retries(request: Any) -> Any:
            attempt = 0
            while True:
                try:
                    response = await send(request)
                except ConnectError:
                    if attempt >= max_retries:
                        raise
                    await asyncio.sleep(_backoff(attempt))
                    attempt += 1
                    continue
                if response.status_code < 400 or attempt >= max_retries:
                    return response
                if not _should_retry(response):
                    return response
                delay = parse_retry_after(response.headers)
                if delay is None and body_retry_after and response.status_code == 429:
                    raw = await response.body()
                    try:
                        data = json_loads(raw)
                    except ValueError, RecursionError:
                        data = None
                    body_retry = data.get("retry_after") if isinstance(data, dict) else None
                    if isinstance(body_retry, int | float) and not isinstance(body_retry, bool):
                        delay = float(body_retry)
                if delay is not None and delay > MAX_RETRY_AFTER:
                    return response
                await response.aclose()
                await asyncio.sleep(
                    delay if delay is not None and delay >= 0 else _backoff(attempt)
                )
                attempt += 1

        return with_retries

    return wrap


def throttle(requests: int, per: float = 60.0, *, burst: int = 1) -> Middleware:
    """Stario client middleware: at most `requests` requests per `per` seconds.

    Requests start evenly spaced (`per / requests` apart); `burst` lets that
    many start at once after a quiet spell. Put it in `attempt_middleware`
    to count retries too, as the vendor's rate limit does. One event loop.
    """
    if requests < 1 or per <= 0 or burst < 1:
        raise ValueError("throttle needs requests >= 1, per > 0 and burst >= 1")
    interval = per / requests
    tolerance = interval * (burst - 1)
    due = [0.0]  # GCRA: when the next request is due if they came evenly

    def wrap(send: Any) -> Any:
        async def throttled(request: Any) -> Any:
            now = asyncio.get_running_loop().time()
            at = max(due[0], now)
            start = max(now, at - tolerance)
            due[0] = at + interval
            if start > now:
                await asyncio.sleep(start - now)
            return await send(request)

        return throttled

    return wrap


def _should_retry(response: Any) -> bool:
    header = response.headers.get("x-should-retry")
    if header == "true":
        return True
    if header == "false":
        return False
    return response.status_code in RETRY_STATUSES


def _backoff(attempt: int) -> float:
    import random  # only on a retry: not paid at import

    return min(0.5 * 2**attempt, 8.0) * (0.75 + random.random() * 0.5)
