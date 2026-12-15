"""MCP: tools (and resources, prompts) from Model Context Protocol servers.

```python
from stario_aiwire import mcp

async with mcp.connect("https://mcp.example.com/mcp", headers={"Authorization": "Bearer ..."}) as server:
    run = await model.run("Summarise the open issues.", tools=await server.tools())

async with mcp.stdio(["uvx", "mcp-server-fetch"]) as server:
    page = await server.call("fetch", {"url": "https://stario.dev"})
    print(page.text)
```

`connect` speaks Streamable HTTP through Stario's HTTP client (HTTP/2,
your `middleware`, `transport=AppTransport(app)` in tests); `stdio` runs
the server as a child process and speaks newline-delimited JSON-RPC on its
stdin and stdout. Both give a `Server`: one session, many requests in
flight at once, answers matched by id.

`server.tools()` turns the server's tools into aiwire `Tool`s. A tool that
reports an error (`isError`) becomes an error result with the server's own
text, which the model reads and can correct.

The tool list is cached until the server sends
`notifications/tools/list_changed`. Over HTTP the client opens no standing
GET stream, so it sees that notification only inside a request's answer
stream; `server.tools(refresh=True)` fetches the list again.

OAuth is not built in: pass a token in `headers=`, or a Stario client
middleware that adds and refreshes one. The client asks for no sampling,
elicitation or roots: server requests for them get JSON-RPC error -32601.

Nothing here loads until `stario_aiwire.mcp` is imported.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import itertools
import os
import re
import signal
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import EllipsisType, TracebackType
from typing import Any, Literal, Self

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire import __version__
from stario_aiwire._errors import AIWireError
from stario_aiwire._parts import Image, Message, ToolCall, ToolResult
from stario_aiwire._tools import Tool, ToolErrorHook

__all__ = [
    "PROTOCOL_VERSION",
    "SUPPORTED_VERSIONS",
    "CallResult",
    "MCPError",
    "MCPTool",
    "Server",
    "SessionExpiredError",
    "ToolError",
    "connect",
    "stdio",
]

PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
DEFAULT_TIMEOUT = 60.0
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_STDERR_KEEP = 64 * 1024
_ACCEPT = "application/json, text/event-stream"
_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_LINE_BREAK = re.compile(rb"\r\n|\r|\n")
# Variables a child process gets from this one; `env=` adds to them.
_SAFE_ENV = (
    "APPDATA HOMEDRIVE HOMEPATH LOCALAPPDATA PATH PATHEXT PROCESSOR_ARCHITECTURE PROGRAMFILES "
    "SYSTEMDRIVE SYSTEMROOT TEMP USERNAME USERPROFILE"
    if sys.platform == "win32"
    else "HOME LANG LC_ALL LOGNAME PATH SHELL TERM TMPDIR USER"
).split()

type NotificationHook = Callable[[str, dict[str, Any]], Awaitable[None] | None]


# -- errors ----------------------------------------------------------------------------


class MCPError(AIWireError):
    """The MCP server answered with a JSON-RPC error, or broke the protocol.

    - `code`: the JSON-RPC error code (`-32601` for an unknown method); `None`
      when the failure is not a JSON-RPC error.
    - `data`: the error's `data`, as the server sent it.
    - `method`: the request that failed.
    - `status`: the HTTP status, when the failure is one.
    """

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        data: Any = None,
        method: str = "",
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.data = data
        self.method = method
        self.status = status

    def __str__(self) -> str:
        head = f"{self.method}: " if self.method else ""
        tail = f" (code {self.code})" if self.code is not None else ""
        return f"{head}{self.message}{tail}"


class SessionExpiredError(MCPError):
    """The HTTP server answered 404 to the session: it ended it. Connect again."""


class ToolError(MCPError):
    """The tool ran and reported an error (`isError`); the message is its text."""


# -- results ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class CallResult:
    """What a tool call returned.

    - `content`: the text, or the parts (`str` and `Image`) when there is
      more than one text or an image. Audio and resources become text.
    - `is_error`: the tool reported an error.
    - `structured`: the `structuredContent`, if any.
    - `raw`: the result as the server sent it.
    """

    content: str | tuple[str | Image, ...]
    is_error: bool = False
    structured: Any = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def text(self) -> str:
        """The text parts, joined by new lines."""
        if isinstance(self.content, str):
            return self.content
        return "\n".join(p for p in self.content if isinstance(p, str))


@dataclass(slots=True, eq=False)
class MCPTool(Tool):
    """A tool on an MCP server. `remote` is the server's name for it.

    Running it calls the server. A result with `isError` becomes an error
    result with the server's text; a failed call (a timeout, a JSON-RPC
    error) follows `Tool.run`: `"<ExceptionName>: <message>"`, or `on_error`.
    """

    server: Server | None = field(default=None, repr=False)
    remote: str = ""

    async def run(self, call: ToolCall, *, on_error: ToolErrorHook | None = None) -> ToolResult:
        server = self.server
        if server is None or call.invalid is not None:
            return await Tool.run(self, call, on_error=on_error)
        try:
            result = await server.call(self.remote, call.arguments)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}" if on_error is None else on_error(call, exc)
            return ToolResult(call.id, text, True, self.name)
        return ToolResult(call.id, result.content, result.is_error, self.name)


# -- the session -----------------------------------------------------------------------


class Server:
    """One session with an MCP server. Make one with `connect` or `stdio`.

    Open it with `async with`, or `await server.open()` and later
    `await server.aclose()` (in an app's bootstrap). After it opens:

    - `info`: the server's `serverInfo` (`name`, `version`, ...).
    - `capabilities`: what the server offers (`tools`, `resources`, ...).
    - `instructions`: the server's advice for the model, or `None`.
    - `protocol_version`: the MCP version both sides speak.

    `timeout` is the default deadline of each request in seconds (`None`:
    none). `on_notification(method, params)` sees every notification the
    server sends (log messages, progress, list changes); sync or async.
    """

    def __init__(
        self,
        channel: _Channel,
        *,
        timeout: float | None = DEFAULT_TIMEOUT,
        on_notification: NotificationHook | None = None,
    ) -> None:
        self.timeout = timeout
        self.on_notification = on_notification
        self.info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}
        self.instructions: str | None = None
        self.protocol_version = ""
        self._channel = channel
        self._ids = itertools.count(1)
        self._pending: dict[Any, tuple[asyncio.Future[Any], str]] = {}
        self._tasks: set[asyncio.Task[Any]] = set()
        self._tool_list: list[dict[str, Any]] | None = None
        self._tools_version = 0  # goes up on every list_changed notification
        self._closed: MCPError | None = None  # set: requests fail with it
        self._opened = False
        self._ended = False
        channel.deliver = self._receive
        channel.fail = self._fail

    # -- life ---------------------------------------------------------------------------

    async def open(self) -> Self:
        """Start the session: the `initialize` handshake. Returns the server."""
        if self._opened:
            return self
        self._opened = True
        try:
            await self._channel.open()
            result = await self.request(
                "initialize",
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "stario-aiwire", "version": __version__},
                },
            )
            version = result.get("protocolVersion") if isinstance(result, dict) else None
            if version not in SUPPORTED_VERSIONS:
                raise MCPError(
                    f"the server speaks MCP {version!r}; this client speaks "
                    + ", ".join(SUPPORTED_VERSIONS),
                    method="initialize",
                )
            self.protocol_version = version
            self._channel.version = version
            info, capabilities = result.get("serverInfo"), result.get("capabilities")
            self.info = info if isinstance(info, dict) else {}
            self.capabilities = capabilities if isinstance(capabilities, dict) else {}
            instructions = result.get("instructions")
            self.instructions = instructions if isinstance(instructions, str) else None
            await self.notify("notifications/initialized")
        except BaseException:
            await self.aclose()
            raise
        return self

    async def aclose(self) -> None:
        """End the session: an HTTP session is deleted, a process stopped."""
        if self._ended:
            return
        self._ended = True
        if self._tasks:  # answers and cancel notices on their way: a moment to go out
            _, late = await asyncio.wait(set(self._tasks), timeout=1.0)
            for task in late:
                task.cancel()
        if self._closed is None:
            self._closed = MCPError("the MCP session is closed")
        try:
            await self._channel.close()
        finally:
            self._fail(self._closed)

    async def __aenter__(self) -> Self:
        return await self.open()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        name = self.info.get("name") or "?"
        return f"Server({name!r}, {self._channel!r})"

    @property
    def stderr(self) -> str:
        """What a `stdio` server wrote to stderr, with `stderr="capture"` (the last 64 KB)."""
        return self._channel.captured()

    # -- JSON-RPC -----------------------------------------------------------------------

    async def request(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | EllipsisType | None = ...,
    ) -> Any:
        """Send a request and return its `result`. A JSON-RPC error raises
        `MCPError`; no answer within `timeout` seconds raises `TimeoutError`
        (and tells the server the request is cancelled)."""
        if self._closed is not None:
            raise self._closed
        rid = next(self._ids)
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            message["params"] = dict(params)
        answer: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = (answer, method)
        limit = self.timeout if timeout is ... else timeout
        deadline = asyncio.timeout(limit)
        try:
            async with deadline:
                await self._channel.send(message, answer)
                if not answer.done() and self._channel.answers_inline:
                    raise MCPError("the server sent no answer", method=method)
                return await answer
        except TimeoutError:
            if not deadline.expired():
                raise
            self._cancel(rid, method, "timed out")
            raise TimeoutError(f"MCP {method} got no answer in {limit} s") from None
        except asyncio.CancelledError:
            if not answer.done():
                self._cancel(rid, method, "cancelled")
            raise
        finally:
            self._pending.pop(rid, None)
            if answer.done() and not answer.cancelled():
                answer.exception()  # retrieved: no "never retrieved" warning

    async def notify(self, method: str, params: Mapping[str, Any] | None = None) -> None:
        """Send a notification (no answer)."""
        if self._closed is not None:
            raise self._closed
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = dict(params)
        await self._channel.send(message, None)

    def _cancel(self, rid: Any, method: str, reason: str) -> None:
        if method != "initialize" and self._closed is None:  # initialize is never cancelled
            notice = self.notify("notifications/cancelled", {"requestId": rid, "reason": reason})
            self._background(notice)

    def _background(self, work: Awaitable[Any]) -> None:
        """Run best-effort work (answers, cancel notices) beside the caller."""

        async def quietly() -> None:
            try:
                await work
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # the server times out on its side

        task = asyncio.get_running_loop().create_task(quietly())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _receive(self, message: Any) -> None:
        """A message from the server: an answer, a request or a notification."""
        if isinstance(message, list):  # a batch: one level, never nested
            for m in message:
                if isinstance(m, dict):
                    self._receive(m)
            return
        if not isinstance(message, dict):
            return
        method = message.get("method")
        if isinstance(method, str):
            params = message.get("params")
            params = params if isinstance(params, dict) else {}
            if "id" in message:
                self._answer(message["id"], method)
            else:
                self._notified(method, params)
            return
        rid = message.get("id")
        if type(rid) not in (int, str):  # JSON-RPC ids are numbers or strings
            return
        waiting = self._pending.get(rid)
        if waiting is None or waiting[0].done():
            return
        answer, sent = waiting
        error = message.get("error")
        if error is not None:
            error = error if isinstance(error, dict) else {"message": str(error)}
            code = error.get("code")
            answer.set_exception(
                MCPError(
                    str(error.get("message") or "error"),
                    code=code if isinstance(code, int) else None,
                    data=error.get("data"),
                    method=sent,
                )
            )
        else:
            answer.set_result(message.get("result"))

    def _answer(self, rid: Any, method: str) -> None:
        """Answer a server request: `ping`, and -32601 for what the client lacks."""
        if method == "ping":
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "result": {}}
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"the client does not support {method}"},
            }
        self._background(self._channel.send(reply, None))

    def _notified(self, method: str, params: dict[str, Any]) -> None:
        if method == "notifications/tools/list_changed":
            self._tool_list = None
            self._tools_version += 1
        hook = self.on_notification
        if hook is None:
            return
        try:
            result = hook(method, params)
        except Exception as exc:
            _report(exc, "on_notification")
            return
        if inspect.isawaitable(result):

            async def wait() -> None:
                try:
                    await result
                except Exception as exc:
                    _report(exc, "on_notification")

            self._background(wait())

    def _fail(self, error: BaseException) -> None:
        """The channel is gone: every request still waiting fails with `error`."""
        for answer, _ in list(self._pending.values()):
            if not answer.done():
                answer.set_exception(error)
        if self._closed is None and isinstance(error, MCPError):
            self._closed = error

    # -- MCP methods ----------------------------------------------------------------------

    async def ping(self) -> None:
        """Check that the server answers."""
        await self.request("ping")

    async def list_tools(self, *, refresh: bool = False) -> list[dict[str, Any]]:
        """The server's tool definitions as it sent them (every page), cached
        until the server says the list changed; `refresh=True` asks again."""
        if self._tool_list is not None and not refresh:
            return self._tool_list
        version = self._tools_version
        tools = await self._paged("tools/list", "tools", "name")
        if version == self._tools_version:
            self._tool_list = tools
        return tools

    async def tools(
        self, *, prefix: str = "", only: Iterable[str] | None = None, refresh: bool = False
    ) -> list[Tool]:
        """The server's tools as ai `Tool`s, for `model.run(tools=...)`.

        - `prefix`: put before each name (`"github_"`), to tell servers apart;
          calls still use the server's names.
        - `only`: the server's names of the tools to keep; a name the server
          lacks raises `ValueError`.
        - `refresh`: fetch the list again instead of using the cached one.

        Names are made safe for every vendor: a character other than letters,
        digits, `_` and `-` becomes `_`, a name is cut to 64 characters
        (prefix included), and a name taken already gets `_2`, `_3`, ...
        The parameters are the tool's `inputSchema` without `$schema`.
        """
        wanted = None if only is None else set(only)
        out: list[Tool] = []
        taken: set[str] = set()
        for spec in await self.list_tools(refresh=refresh):
            real = spec.get("name")
            if not isinstance(real, str) or (wanted is not None and real not in wanted):
                continue
            description = spec.get("description") or spec.get("title")
            out.append(
                MCPTool(
                    name=_unique(prefix + _NAME_CHARS.sub("_", real), taken),
                    description=description if isinstance(description, str) else "",
                    parameters=_parameters(spec.get("inputSchema")),
                    fn=_caller(self, real),
                    server=self,
                    remote=real,
                )
            )
        if wanted is not None:
            missing = wanted - {t.remote for t in out if isinstance(t, MCPTool)}
            if missing:
                raise ValueError(f"the MCP server has no tool named {sorted(missing)[0]!r}")
        return out

    async def call(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout: float | EllipsisType | None = ...,
    ) -> CallResult:
        """Call a tool by the server's name for it. A tool that reports an
        error returns a result with `is_error`; it does not raise."""
        params = {"name": name, "arguments": dict(arguments or {})}
        raw = await self.request("tools/call", params, timeout=timeout)
        return _call_result(raw if isinstance(raw, dict) else {})

    async def resources(self) -> list[dict[str, Any]]:
        """The server's resources as it sent them (every page)."""
        return await self._paged("resources/list", "resources", "uri")

    async def read_resource(self, uri: str) -> list[dict[str, Any]]:
        """A resource's `contents`: dicts with `uri` and `text` or base64 `blob`."""
        result = await self.request("resources/read", {"uri": uri})
        contents = result.get("contents") if isinstance(result, dict) else None
        return [c for c in contents if isinstance(c, dict)] if isinstance(contents, list) else []

    async def prompts(self) -> list[dict[str, Any]]:
        """The server's prompt templates as it sent them (every page)."""
        return await self._paged("prompts/list", "prompts", "name")

    async def get_prompt(
        self, name: str, arguments: Mapping[str, str] | None = None
    ) -> list[Message]:
        """A prompt filled in, as messages to pass to a model."""
        params: dict[str, Any] = {"name": name}
        if arguments:
            params["arguments"] = dict(arguments)
        result = await self.request("prompts/get", params)
        messages: list[Message] = []
        for m in (result.get("messages") if isinstance(result, dict) else None) or []:
            if not isinstance(m, dict):
                continue
            role = "assistant" if m.get("role") == "assistant" else "user"
            content = m.get("content")
            blocks = content if isinstance(content, list) else [content]
            parts = tuple(_part(b) for b in blocks if isinstance(b, dict))
            messages.append(Message(role, parts))
        return messages

    async def _paged(self, method: str, key: str, ident: str) -> list[dict[str, Any]]:
        """Every page of a list. An item whose `ident` (name, uri) came on an
        earlier page is skipped, and a cursor seen before ends the list: a
        server that repeats a page or a cursor gives each item once."""
        out: list[dict[str, Any]] = []
        have: set[str] = set()
        cursor: str | None = None
        asked: set[str] = set()
        while True:
            if cursor:
                asked.add(cursor)
            result = await self.request(method, {"cursor": cursor} if cursor else None)
            if not isinstance(result, dict):
                return out
            items = result.get(key)
            for item in items if isinstance(items, list) else ():
                if not isinstance(item, dict):
                    continue  # not an MCP item: nothing to list
                mark = item.get(ident)
                if isinstance(mark, str):
                    if mark in have:
                        continue
                    have.add(mark)
                out.append(item)
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str) or not cursor or cursor in asked:  # never a loop
                return out


def _caller(server: Server, name: str) -> Callable[..., Awaitable[Any]]:
    """`Tool.fn` of an MCP tool: the content, or `ToolError` for `isError`."""

    async def call(**arguments: Any) -> Any:
        result = await server.call(name, arguments)
        if result.is_error:
            raise ToolError(result.text or "the tool failed", method="tools/call")
        return result.content

    call.__name__ = name
    return call


def _unique(name: str, taken: set[str]) -> str:
    """`name` cut to 64 characters, with `_2`, `_3`, ... when it is taken."""
    out, n = name[:64], 1
    while out in taken:
        n += 1
        suffix = f"_{n}"
        out = name[: 64 - len(suffix)] + suffix
    taken.add(out)
    return out


def _report(exc: Exception, where: str) -> None:
    asyncio.get_running_loop().call_exception_handler(
        {"message": f"stario_aiwire.mcp: {where} raised", "exception": exc}
    )


def _parameters(schema: Any) -> dict[str, Any]:
    out = dict(schema) if isinstance(schema, dict) else {"type": "object"}
    out.pop("$schema", None)
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}  # some vendors refuse an object schema without it
    return out


# -- content --------------------------------------------------------------------------


def _call_result(raw: dict[str, Any]) -> CallResult:
    blocks = raw.get("content")
    parts = [_part(b) for b in blocks if isinstance(b, dict)] if isinstance(blocks, list) else []
    structured = raw.get("structuredContent")
    content: str | tuple[str | Image, ...]
    if not parts:
        content = "" if structured is None else _json_text(structured)
    elif len(parts) == 1 and isinstance(parts[0], str):
        content = parts[0]
    else:
        content = tuple(parts)
    return CallResult(content, raw.get("isError") is True, structured, raw)


def _part(block: dict[str, Any]) -> str | Image:
    """One MCP content block: text, an `Image`, or a line of text that says what it is."""
    kind = block.get("type")
    if kind == "text":
        return str(block.get("text") or "")
    mime, data = block.get("mimeType"), block.get("data")
    if kind == "image" and mime and data and isinstance(mime, str) and isinstance(data, str):
        return Image(base64=data, media_type=mime)
    if kind in ("image", "audio"):
        return f"[{kind}: {mime or 'no media type'}, {_size(data)}]"
    if kind == "resource_link":
        name = block.get("title") or block.get("name") or ""
        mime = f" ({block['mimeType']})" if block.get("mimeType") else ""
        about = f": {block['description']}" if block.get("description") else ""
        return f"[resource link: {name} <{block.get('uri', '')}>{mime}{about}]"
    if kind == "resource":
        res = block.get("resource")
        res = res if isinstance(res, dict) else {}
        uri, mime, blob = res.get("uri", ""), res.get("mimeType") or "", res.get("blob")
        if "text" in res:
            return f"[resource <{uri}>]\n{res['text']}"
        if isinstance(mime, str) and mime.startswith("image/") and blob and isinstance(blob, str):
            return Image(base64=blob, media_type=mime)
        return f"[resource <{uri}>: {mime or 'no media type'}, {_size(blob)}]"
    return _json_text(block)


def _json_text(value: Any) -> str:
    """`value` as JSON text; its repr when JSON cannot write it (NaN, too deep)."""
    try:
        return json_dumps(value)
    except (ValueError, RecursionError):
        return repr(value)


def _size(b64: Any) -> str:
    n = len(b64) * 3 // 4 - b64.count("=", -2) if isinstance(b64, str) else 0
    return f"{n} bytes"


# -- channels ---------------------------------------------------------------------------


class _Channel:
    """How messages travel. `deliver` and `fail` are set by the `Server`."""

    answers_inline = False  # `send` of a request returns once its answer arrived
    version = ""

    def __init__(self) -> None:
        self.deliver: Callable[[Any], None] = lambda message: None
        self.fail: Callable[[BaseException], None] = lambda error: None

    async def open(self) -> None:
        pass

    async def send(self, message: dict[str, Any], answer: asyncio.Future[Any] | None) -> None:
        raise NotImplementedError

    async def close(self) -> None:
        pass

    def captured(self) -> str:
        return ""


class _HTTP(_Channel):
    """Streamable HTTP: each message is a POST; an answer comes back as JSON
    or as server-sent events, with server requests and notifications first."""

    answers_inline = True

    def __init__(self, url: str, client: Any, owned: Any) -> None:
        super().__init__()
        self.url = url
        self.client = client
        self.owned = owned  # the Transport this channel made, closed with it
        self.session_id: str | None = None

    def __repr__(self) -> str:
        return f"<http {self.url}>"

    def _headers(self) -> dict[str, str]:
        headers = {"accept": _ACCEPT}
        if self.session_id:
            headers["mcp-session-id"] = self.session_id
        if self.version:
            headers["mcp-protocol-version"] = self.version
        return headers

    async def send(self, message: dict[str, Any], answer: asyncio.Future[Any] | None) -> None:
        rid = message.get("id") if answer is not None else None
        method = str(message.get("method") or "")
        last: str | None = None
        retry = _Retry()
        async with self.client.stream(
            "POST", self.url, json=message, headers=self._headers(), timeout=None
        ) as response:
            await self._check(response, method)
            if self.session_id is None:
                self.session_id = response.headers.get("mcp-session-id") or None
            if answer is None or response.status_code == 202:
                return
            kind = (response.headers.get("content-type") or "").lower()
            if kind.startswith("text/event-stream"):
                last = await self._events(response, answer, rid, retry)
            elif kind.startswith("application/json"):
                try:
                    data = json_loads(await response.body())
                except (ValueError, RecursionError):
                    raise MCPError(
                        "the server sent an answer that is not JSON", method=method
                    ) from None
                self._deliver(data, rid)
            else:
                raise MCPError(
                    f"the server answered with {kind or 'no content type'}", method=method
                )
        quiet = 0
        while not answer.done() and last is not None:  # the stream closed early: resume it
            # The server's `retry:` is the wait; without one, wait longer each quiet try.
            wait = retry.ms / 1000 if retry.ms is not None else min(quiet, 5.0)
            if wait > 0:
                await asyncio.sleep(wait)
            headers = {**self._headers(), "accept": "text/event-stream", "last-event-id": last}
            async with self.client.stream("GET", self.url, headers=headers, timeout=None) as resp:
                if resp.status_code >= 400 or not (
                    resp.headers.get("content-type") or ""
                ).lower().startswith("text/event-stream"):
                    break
                found = await self._events(resp, answer, rid, retry)
            quiet = 0 if found not in (None, last) else quiet + 1
            last = found or last
        if not answer.done():
            raise MCPError("the server closed the stream before it answered", method=method)

    async def _check(self, response: Any, method: str) -> None:
        status = response.status_code
        if status < 400:
            return
        body = await response.body()
        if status == 404 and self.session_id:
            raise SessionExpiredError(
                "the server ended the MCP session (404); connect again",
                method=method,
                status=status,
            )
        try:
            data = json_loads(body)
        except (ValueError, RecursionError):
            data = None
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict) and error.get("message"):
            code = error.get("code")
            raise MCPError(
                str(error["message"]),
                code=code if isinstance(code, int) else None,
                data=error.get("data"),
                method=method,
                status=status,
            )
        text = body.decode("utf-8", "replace").strip()[:500]
        hint = (
            " (OAuth is not built in: pass headers= or middleware=)" if status in (401, 403) else ""
        )
        raise MCPError(f"HTTP {status}{hint}: {text}", method=method, status=status)

    async def _events(
        self, response: Any, answer: asyncio.Future[Any], rid: Any, retry: _Retry
    ) -> str | None:
        """Deliver events until the answer arrives; the last event id, if any.

        Stario's event reader (the one `iter_events` uses) parses the events;
        `retry` reads the `retry:` field from the same bytes, since the
        reader does not yield it.
        """
        from stario_cython.client import EventReader, EventTooLarge

        last: str | None = None
        reader = EventReader(MAX_MESSAGE_BYTES)
        async for chunk in response.iter_bytes():
            retry.feed(chunk)
            reader.feed(chunk)
            while True:
                try:
                    event = reader.next()
                except EventTooLarge:
                    raise MCPError(
                        f"the server sent an event over {MAX_MESSAGE_BYTES} bytes"
                    ) from None
                if event is None:
                    break
                last = event.get("id") or last
                data = event.get("data")
                if not data or event.get("event", "message") != "message":
                    continue  # a priming event, or one that is not JSON-RPC
                try:
                    message = json_loads(data)
                except (ValueError, RecursionError):
                    raise MCPError("the server sent an event that is not JSON") from None
                self._deliver(message, rid)
                if answer.done():
                    return last
        return last

    def _deliver(self, message: Any, rid: Any) -> None:
        # An error with a null id (the server could not read the request) answers this one.
        if isinstance(message, dict) and "error" in message and message.get("id") is None:
            message = {**message, "id": rid}
        self.deliver(message)

    async def close(self) -> None:
        try:
            if self.session_id:
                headers = {"mcp-session-id": self.session_id}
                if self.version:
                    headers["mcp-protocol-version"] = self.version
                # A server that is gone has no session to end; a 405 needs nothing.
                with contextlib.suppress(OSError, RuntimeError, TimeoutError):
                    await self.client.request("DELETE", self.url, headers=headers, timeout=5.0)
        finally:
            await self.client.aclose()
            if self.owned is not None:
                await self.owned.aclose()


class _Retry:
    """The last `retry:` field of a server-sent event stream, in milliseconds."""

    __slots__ = ("line", "ms")

    def __init__(self) -> None:
        self.ms: int | None = None
        self.line: bytes | None = b""  # the line so far; None inside a long line

    def feed(self, chunk: bytes) -> None:
        pieces = _LINE_BREAK.split(chunk)
        for piece in pieces[:-1]:
            if self.line is not None:
                self._field(self.line + piece)
            self.line = b""
        if self.line is not None:
            self.line += pieces[-1]
            if len(self.line) > 32:  # longer than any retry line: not one
                self.line = None

    def _field(self, line: bytes) -> None:
        if line.startswith(b"retry:"):
            value = line[6:].removeprefix(b" ")
            if value.isdigit():
                self.ms = int(value)


class _Stdio(_Channel):
    """A child process: one JSON-RPC message per line on its stdin and stdout."""

    def __init__(
        self,
        command: list[str],
        env: dict[str, str],
        cwd: str | os.PathLike[str] | None,
        stderr: str,
        close_timeout: float,
    ) -> None:
        super().__init__()
        self.command = command
        self.env = env
        self.cwd = cwd
        self.stderr_mode = stderr
        self.close_timeout = close_timeout
        self.process: asyncio.subprocess.Process | None = None
        self._readers: list[asyncio.Task[None]] = []
        self._stderr = bytearray()

    def __repr__(self) -> str:
        return f"<stdio {' '.join(self.command)}>"

    async def open(self) -> None:
        pipe = asyncio.subprocess.PIPE
        err = {"inherit": None, "capture": pipe, "discard": asyncio.subprocess.DEVNULL}
        self.process = process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=pipe,
            stdout=pipe,
            stderr=err[self.stderr_mode],
            env=self.env,
            cwd=self.cwd,
            limit=MAX_MESSAGE_BYTES,
            start_new_session=sys.platform != "win32",  # its own group: wrappers' children too
        )
        loop = asyncio.get_running_loop()
        self._readers.append(loop.create_task(self._read(process)))
        if process.stderr is not None:
            self._readers.append(loop.create_task(self._keep_stderr(process.stderr)))

    async def _read(self, process: asyncio.subprocess.Process) -> None:
        assert process.stdout is not None
        problem = ""
        try:
            while True:
                try:
                    line = await process.stdout.readline()
                except ValueError:  # one line passed the limit
                    problem = f"the MCP server sent a message over {MAX_MESSAGE_BYTES} bytes"
                    break
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json_loads(line)
                except (ValueError, RecursionError):
                    continue  # a line that is not a message (a banner): skipped
                self.deliver(message)
        except Exception as exc:  # whatever stops the reader fails the waiting requests
            problem = f"reading the MCP server's output failed: {type(exc).__name__}: {exc}"
        try:
            code = await asyncio.wait_for(process.wait(), 0.5)
        except TimeoutError:
            code = None
        self.fail(self._gone(problem, code))

    def _gone(self, problem: str, code: int | None) -> MCPError:
        what = problem or (
            f"the MCP server exited with code {code}"
            if code is not None
            else "the MCP server closed its output"
        )
        tail = self.captured()[-1000:].strip()
        return MCPError(f"{what}; its stderr ends with:\n{tail}" if tail else what)

    async def _keep_stderr(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(65536):
            self._stderr += chunk
            if len(self._stderr) > _STDERR_KEEP:
                del self._stderr[:-_STDERR_KEEP]

    def captured(self) -> str:
        return self._stderr.decode("utf-8", "replace")

    async def send(self, message: dict[str, Any], answer: asyncio.Future[Any] | None) -> None:
        process = self.process
        if process is None or process.stdin is None:
            raise MCPError("the MCP server is not running")
        try:
            process.stdin.write(json_dumps(message).encode() + b"\n")
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise self._gone(
                f"the MCP server stopped reading ({exc})", process.returncode
            ) from None

    async def close(self) -> None:
        process = self.process
        if process is None:
            return
        try:
            if process.stdin is not None and not process.stdin.is_closing():
                process.stdin.close()
            await self._stop(process)
        finally:
            for task in self._readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*self._readers, return_exceptions=True)

    async def _stop(self, process: asyncio.subprocess.Process) -> None:
        """After stdin closed: wait; then SIGTERM and wait; then SIGKILL.

        On POSIX the signals go to the process group, so the server behind a
        wrapper (`npx`, a shell script) stops too. Windows signals the child only.
        """
        for step in ("", "terminate", "kill"):
            if step:
                _signal(process, step)
            try:
                await asyncio.wait_for(process.wait(), self.close_timeout)
                break
            except TimeoutError:
                continue
        else:
            await process.wait()
        if sys.platform != "win32":  # what the server left running in its group
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGTERM)


def _signal(process: asyncio.subprocess.Process, step: str) -> None:
    """`terminate` or `kill` the process group (POSIX) or the process."""
    with contextlib.suppress(ProcessLookupError):  # it exited already
        if sys.platform != "win32":
            try:
                os.killpg(process.pid, signal.SIGTERM if step == "terminate" else signal.SIGKILL)
                return
            except PermissionError:  # macOS, when only zombies are left in the group
                pass
        getattr(process, step)()


# -- opening ----------------------------------------------------------------------------


def connect(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    middleware: Sequence[Callable[[Any], Any]] = (),
    transport: Any = None,
    timeout: float | None = DEFAULT_TIMEOUT,
    on_notification: NotificationHook | None = None,
) -> Server:
    """A server over Streamable HTTP at `url` (the MCP endpoint itself).

    - `headers`: sent on every request (`Authorization`).
    - `middleware`: Stario client middleware (`Send -> Send`), outermost first.
    - `transport`: a Stario `Send`, such as `AppTransport(app)` in tests.
    - `timeout`: seconds for each request (60; `None`: no limit).

    The session id the server gives is sent back on every request, and the
    session is deleted on close. Requests are not retried: a tool call may
    not be safe to repeat.
    """
    from stario.http.client import Client, Transport

    from stario_aiwire._provider import _shared_tls

    owned = Transport(tls=_shared_tls()) if transport is None else None
    client = Client(
        headers=dict(headers) if headers else None,
        timeout=None,  # each request has its own deadline
        max_response_bytes=MAX_MESSAGE_BYTES,
        middleware=list(middleware),
        transport=transport if transport is not None else owned,
    )
    return Server(_HTTP(url, client, owned), timeout=timeout, on_notification=on_notification)


def stdio(
    command: str | Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | os.PathLike[str] | None = None,
    stderr: Literal["inherit", "capture", "discard"] = "inherit",
    timeout: float | None = DEFAULT_TIMEOUT,
    close_timeout: float = 2.0,
    on_notification: NotificationHook | None = None,
) -> Server:
    """A server run as a child process: `stdio(["uvx", "mcp-server-fetch"])`.

    `command` is the program and its arguments (a `str` is a program with
    no arguments; nothing goes through a shell).

    - `env`: variables for the process, on top of a few safe ones from this
      process (`PATH`, `HOME`, `USER`, `LANG`, ...). The rest of this
      process's environment, API keys included, is not passed on
      (`env=dict(os.environ)` passes all of it).
    - `cwd`: the working directory.
    - `stderr`: `"inherit"` passes the server's log lines through to this
      process's stderr; `"capture"` keeps the last 64 KB in `server.stderr`
      and in the error when the process dies; `"discard"` drops them.
    - `timeout`: seconds for each request (60; `None`: no limit).
    - `close_timeout`: on close, the seconds to wait after closing stdin,
      and again after SIGTERM, before SIGKILL.
    """
    args = [command] if isinstance(command, str) else list(command)
    if not args:
        raise ValueError("stdio needs a command")
    if stderr not in ("inherit", "capture", "discard"):
        raise ValueError("stderr is 'inherit', 'capture' or 'discard'")
    environment = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
    environment.update(env or {})
    channel = _Stdio(args, environment, cwd, stderr, close_timeout)
    return Server(channel, timeout=timeout, on_notification=on_notification)
