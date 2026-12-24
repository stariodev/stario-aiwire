"""The MCP client: Streamable HTTP against a fake server (a Stario app in
memory), stdio against a small Python script, and tools in `model.run`."""

from __future__ import annotations

import asyncio
import base64
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any, cast

import pytest
from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

import stario_aiwire
from stario_aiwire import Image, ToolCall, mcp
from stario_aiwire.testing import call, fake

PNG = base64.b64encode(b"\x89PNG fake").decode()

TOOLS = [
    {
        "name": "echo",
        "title": "Echo",
        "description": "Say it back.",
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {"name": "fail", "title": "Always fails", "inputSchema": {"type": "object"}},
    {"name": "picture", "description": "A picture.", "inputSchema": {"type": "object"}},
    {"name": "data", "description": "Structured.", "inputSchema": {"type": "object"}},
    {"name": "files.read", "description": "Dotted name.", "inputSchema": {"type": "object"}},
    {"name": "change", "description": "Changes the list.", "inputSchema": {"type": "object"}},
    {"name": "ping_me", "description": "Pings back.", "inputSchema": {"type": "object"}},
    {"name": "resume", "description": "Closes early.", "inputSchema": {"type": "object"}},
    {"name": "wait", "description": "Waits to be cancelled.", "inputSchema": {"type": "object"}},
]


def text(value: str, **more: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": value}], **more}


def event(message: Any, eid: str | None = None) -> bytes:
    head = f"id: {eid}\n" if eid else ""
    return f"{head}data: {json_dumps(message)}\n\n".encode()


class FakeMCP:
    """An MCP server over Streamable HTTP: JSON answers, or SSE with `sse=True`
    (and always for the tools that send messages before their answer)."""

    def __init__(
        self, *, sse: bool = False, version: str | None = None, delete_status: int = 200
    ) -> None:
        self.sse = sse
        self.version = version
        self.delete_status = delete_status
        self.tools = list(TOOLS)
        self.expired = False
        self.requests: list[tuple[str, Any, dict[str, str]]] = []
        self.answers: dict[Any, Any] = {}  # the client's answers to server requests
        self.answered = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.held: Any = None  # the request id a "resume" call left open
        self.stuck_pages = False  # tools/list ignores the cursor and repeats it
        self.closed_at = self.resumed_at = 0.0

    def transport(self) -> Any:
        from stario import App, Route
        from stario.http.client import AppTransport

        app = App()
        app.add(Route("POST /mcp"), self.post)
        app.add(Route("GET /mcp"), self.get)
        app.add(Route("DELETE /mcp"), self.delete)
        return AppTransport(app, http2=True)

    def methods(self) -> list[str]:
        return [b.get("method", "") for m, b, _ in self.requests if m == "POST"]

    async def post(self, c: Any, w: Any) -> None:
        headers = dict(c.req.headers.items())
        body: dict[str, Any] = cast(dict[str, Any], json_loads(await c.req.body()))
        self.requests.append(("POST", body, headers))
        method, rid = body.get("method"), body.get("id")
        if method is None:  # an answer to a server request
            self.answers[rid] = body
            if len(self.answers) >= 2:
                self.answered.set()
            return w.empty(202)
        if rid is None:  # a notification
            if method == "notifications/cancelled":
                self.cancelled.set()
            return w.empty(202)
        if method != "initialize":
            if self.expired:
                return w.empty(404)
            if headers.get("mcp-session-id") != "s-1":
                return w.json(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "no session"},
                    },
                    400,
                )
        name = (body.get("params") or {}).get("name")
        if method == "tools/call" and name in (
            "change",
            "ping_me",
            "resume",
            "resume_later",
            "wait",
        ):
            return await self.streamed(name, rid, w)
        message = self.answer(body)
        if method == "initialize":
            w.headers.set("mcp-session-id", "s-1")
        if self.sse:
            w.headers.set("content-type", "text/event-stream")
            w.write_headers(200)
            w.write(b"id: p1\ndata:\n\n")  # a priming event
            w.end(event(message, "p2"))
        else:
            w.json(message)

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        method, rid, params = body["method"], body["id"], body.get("params") or {}
        result: Any
        if method == "initialize":
            result = {
                "protocolVersion": self.version or params["protocolVersion"],
                "capabilities": {"tools": {"listChanged": True}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "fake", "version": "1.0"},
                "instructions": "Be brief.",
            }
        elif method == "tools/list":
            if params.get("cursor") == "page2" and not self.stuck_pages:
                result = {"tools": self.tools[2:]}
            else:
                result = {"tools": self.tools[:2], "nextCursor": "page2"}
        elif method == "tools/call":
            result = self.call(params["name"], params.get("arguments") or {})
            if result is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32602, "message": f"Unknown tool: {params['name']}"},
                }
        elif method == "ping":
            result = {}
        elif method == "resources/list":
            result = {"resources": [{"uri": "file:///a.txt", "name": "a.txt"}]}
        elif method == "resources/read":
            result = {"contents": [{"uri": params["uri"], "mimeType": "text/plain", "text": "A"}]}
        elif method == "prompts/list":
            result = {"prompts": [{"name": "review", "arguments": [{"name": "code"}]}]}
        elif method == "prompts/get":
            code = params["arguments"]["code"]
            result = {
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": f"Review: {code}"}},
                    {
                        "role": "assistant",
                        "content": {"type": "image", "data": PNG, "mimeType": "image/png"},
                    },
                ]
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": "Method not found", "data": method},
            }
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name == "echo":
            return text(arguments["text"])
        if name == "fail":
            return text("the disk is full", isError=True)
        if name == "picture":
            return {
                "content": [
                    {"type": "text", "text": "a dot"},
                    {"type": "image", "data": PNG, "mimeType": "image/png"},
                    {"type": "audio", "data": "AAAA", "mimeType": "audio/wav"},
                    {
                        "type": "resource_link",
                        "uri": "file:///r.pdf",
                        "name": "r.pdf",
                        "mimeType": "application/pdf",
                    },
                    {"type": "resource", "resource": {"uri": "file:///n.txt", "text": "notes"}},
                ]
            }
        if name == "data":
            return {"content": [], "structuredContent": {"temperature": 21}}
        if name == "files.read":
            return text("read")
        if name in ("x.y", "x_y") or len(name) > 64:
            return text(name)
        return None

    async def streamed(self, name: str, rid: Any, w: Any) -> None:
        w.headers.set("content-type", "text/event-stream")
        w.write_headers(200)
        if name == "change":
            self.tools = self.tools[:3]
            w.write(event({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}))
            w.write(
                event(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/message",
                        "params": {"level": "info", "data": "hi"},
                    }
                )
            )
            w.end(event({"jsonrpc": "2.0", "id": rid, "result": text("changed")}))
        elif name == "ping_me":
            w.write(event({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"}))
            w.write(
                event(
                    {
                        "jsonrpc": "2.0",
                        "id": "srv-2",
                        "method": "sampling/createMessage",
                        "params": {},
                    }
                )
            )
            await w.drain()
            await asyncio.wait_for(self.answered.wait(), 5)
            w.end(event({"jsonrpc": "2.0", "id": rid, "result": text("ponged")}))
        elif name == "resume":
            self.held = rid
            w.end(b"id: r1\ndata:\n\n")  # primes, then closes before the answer
        elif name == "resume_later":
            self.held = rid
            self.closed_at = time.monotonic()
            w.end(b"retry: 150\r\nid: r1\r\ndata:\r\n\r\n")  # reconnect after 150 ms
        elif name == "wait":
            await w.drain()
            await asyncio.wait_for(self.cancelled.wait(), 5)
            w.end()

    async def get(self, c: Any, w: Any) -> None:
        headers = dict(c.req.headers.items())
        self.requests.append(("GET", None, headers))
        self.resumed_at = time.monotonic()
        if headers.get("last-event-id") != "r1" or self.held is None:
            return w.empty(405)
        w.headers.set("content-type", "text/event-stream")
        w.write_headers(200)
        w.end(event({"jsonrpc": "2.0", "id": self.held, "result": text("resumed")}, "r2"))

    async def delete(self, c: Any, w: Any) -> None:
        self.requests.append(("DELETE", None, dict(c.req.headers.items())))
        w.empty(self.delete_status)


def open_fake(server: FakeMCP, **settings: Any) -> mcp.Server:
    return mcp.connect("http://mcp.test/mcp", transport=server.transport(), **settings)


# -- HTTP ----------------------------------------------------------------------------


def test_import_loads_no_submodule() -> None:
    code = "import sys, stario_aiwire; print([m for m in sys.modules if m.startswith('stario_aiwire.')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("sse", [False, True])
async def test_handshake_session_and_tools(sse: bool) -> None:
    server = FakeMCP(sse=sse)
    async with open_fake(server) as s:
        assert s.protocol_version == "2025-11-25"
        assert s.info["name"] == "fake"
        assert s.instructions == "Be brief."
        assert "tools" in s.capabilities
        tools = await s.tools()
        result = await s.call("echo", {"text": "hello"})
    assert result.content == "hello"
    assert not result.is_error
    assert [t.name for t in tools][:2] == ["echo", "fail"]
    assert len(tools) == len(TOOLS)  # two pages
    echo = tools[0]
    assert echo.description == "Say it back."
    assert "$schema" not in echo.parameters
    assert echo.parameters["required"] == ["text"]
    assert tools[1].description == "Always fails"  # the title when there is no description
    assert tools[1].parameters == {"type": "object", "properties": {}}

    init, first = server.requests[0], server.requests[1]
    assert init[1]["method"] == "initialize"
    assert init[1]["params"]["clientInfo"] == {
        "name": "stario-aiwire",
        "version": stario_aiwire.__version__,
    }
    assert "mcp-session-id" not in init[2]
    assert "mcp-protocol-version" not in init[2]
    assert init[2]["accept"] == "application/json, text/event-stream"
    assert first[1] == {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert first[2]["mcp-session-id"] == "s-1"
    assert first[2]["mcp-protocol-version"] == "2025-11-25"
    assert server.methods().count("tools/list") == 2
    assert server.requests[-1][0] == "DELETE"
    assert server.requests[-1][2]["mcp-session-id"] == "s-1"


async def test_older_version_accepted_and_newer_refused() -> None:
    async with open_fake(FakeMCP(version="2025-03-26")) as s:
        assert s.protocol_version == "2025-03-26"
    server = FakeMCP(version="2099-01-01")
    with pytest.raises(mcp.MCPError, match="2099-01-01"):
        async with open_fake(server):
            pass
    assert server.requests[-1][0] == "DELETE"  # the failed session is ended


async def test_close_ignores_405() -> None:
    server = FakeMCP(delete_status=405)
    async with open_fake(server) as s:
        await s.ping()
    assert server.requests[-1][0] == "DELETE"


async def test_tool_list_cache_and_list_changed() -> None:
    server = FakeMCP()
    seen: list[tuple[str, dict[str, Any]]] = []
    async with open_fake(server, on_notification=lambda m, p: seen.append((m, p))) as s:
        await s.tools()
        await s.tools()
        assert server.methods().count("tools/list") == 2  # one listing, two pages
        assert (await s.call("change")).content == "changed"
        tools = await s.tools()
    assert len(tools) == 3
    assert server.methods().count("tools/list") == 4
    assert [m for m, _ in seen] == ["notifications/tools/list_changed", "notifications/message"]
    assert seen[1][1]["data"] == "hi"


async def test_server_requests_mid_stream() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        assert (await s.call("ping_me")).content == "ponged"
    pong, sampling = server.answers["srv-1"], server.answers["srv-2"]
    assert pong == {"jsonrpc": "2.0", "id": "srv-1", "result": {}}
    assert sampling["error"]["code"] == -32601


async def test_stream_resumed_with_last_event_id() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        assert (await s.call("resume")).content == "resumed"
    get = next(r for r in server.requests if r[0] == "GET")
    assert get[2]["last-event-id"] == "r1"
    assert get[2]["accept"] == "text/event-stream"


async def test_results_mapped() -> None:
    async with open_fake(FakeMCP()) as s:
        failed = await s.call("fail")
        picture = await s.call("picture")
        data = await s.call("data")
    assert failed.is_error
    assert failed.content == "the disk is full"
    first, image, audio, link, resource = picture.content
    assert first == "a dot"
    assert isinstance(image, Image)
    assert image.media_type == "image/png"
    assert image.data == b"\x89PNG fake"
    assert audio == "[audio: audio/wav, 3 bytes]"
    assert link == "[resource link: r.pdf <file:///r.pdf> (application/pdf)]"
    assert resource == "[resource <file:///n.txt>]\nnotes"
    assert picture.text.startswith("a dot\n[audio")
    assert data.content == '{"temperature":21}'
    assert data.structured == {"temperature": 21}


async def test_tools_run_errors_and_prefix() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        tools = await s.tools(prefix="fs_", only=["echo", "fail", "files.read"])
        by_name = {t.name: t for t in tools}
        assert set(by_name) == {"fs_echo", "fs_fail", "fs_files_read"}
        ok = await by_name["fs_echo"].run(ToolCall("c1", "fs_echo", {"text": "x"}))
        failed = await by_name["fs_fail"].run(ToolCall("c2", "fs_fail", {}))
        dotted = await by_name["fs_files_read"].run(ToolCall("c3", "fs_files_read", {}))
        cut = await by_name["fs_echo"].run(ToolCall("c4", "fs_echo", {}, invalid='{"te'))
        assert await by_name["fs_echo"].fn(text="direct") == "direct"  # type: ignore[misc]
        with pytest.raises(mcp.ToolError, match="disk is full"):
            await by_name["fs_fail"].fn()  # type: ignore[misc]
        # an unknown tool on the server: a JSON-RPC error, through on_error
        lost = mcp.MCPTool("lost", "", {}, server=s, remote="lost")
        hidden = await lost.run(ToolCall("c5", "lost", {}), on_error=lambda c, e: f"no: {e.code}")  # type: ignore[attr-defined]
        plain = await lost.run(ToolCall("c6", "lost", {}))
        with pytest.raises(ValueError, match="nope"):
            await s.tools(only=["nope"])
    assert (ok.content, ok.is_error, ok.name) == ("x", False, "fs_echo")
    assert (failed.content, failed.is_error) == ("the disk is full", True)
    assert dotted.content == "read"
    assert cut.is_error
    assert "not valid JSON" in str(cut.content)
    assert (hidden.content, hidden.is_error) == ("no: -32602", True)
    assert plain.content == "MCPError: tools/call: Unknown tool: lost (code -32602)"
    called = [
        b["params"]["name"] for m, b, _ in server.requests if b and b.get("method") == "tools/call"
    ]
    assert called[:3] == ["echo", "fail", "files.read"]


async def test_jsonrpc_error_and_expired_session() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        with pytest.raises(mcp.MCPError) as info:
            await s.request("nope/nothing")
        assert info.value.code == -32601
        assert info.value.data == "nope/nothing"
        assert info.value.method == "nope/nothing"
        server.expired = True
        with pytest.raises(mcp.SessionExpiredError, match="connect again"):
            await s.ping()


async def test_resources_and_prompts() -> None:
    async with open_fake(FakeMCP()) as s:
        assert (await s.resources())[0]["uri"] == "file:///a.txt"
        assert (await s.read_resource("file:///a.txt"))[0]["text"] == "A"
        assert (await s.prompts())[0]["name"] == "review"
        messages = await s.get_prompt("review", {"code": "x = 1"})
    assert messages[0].role == "user"
    assert messages[0].text == "Review: x = 1"
    assert messages[1].role == "assistant"
    assert isinstance(messages[1].parts[0], Image)


async def test_timeout_sends_cancel() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        with pytest.raises(TimeoutError, match="tools/call"):
            await s.call("wait", timeout=0.05)
        await asyncio.wait_for(server.cancelled.wait(), 2)
    cancel = next(
        b for m, b, _ in server.requests if b and b.get("method") == "notifications/cancelled"
    )
    assert cancel["params"]["reason"] == "timed out"
    assert isinstance(cancel["params"]["requestId"], int)


async def test_concurrent_calls_over_http() -> None:
    async with open_fake(FakeMCP()) as s:
        results = await asyncio.gather(*(s.call("echo", {"text": str(i)}) for i in range(20)))
    assert [r.content for r in results] == [str(i) for i in range(20)]


async def test_closed_session_refuses() -> None:
    s = open_fake(FakeMCP())
    await s.open()
    await s.aclose()
    with pytest.raises(mcp.MCPError, match="closed"):
        await s.ping()


# -- model.run ------------------------------------------------------------------------


async def test_model_run_with_mcp_tools() -> None:
    server = FakeMCP()
    provider = fake(
        (call("gh_echo", text="from the model"), call("gh_fail")),
        "done",
    )
    async with open_fake(server) as s, provider:
        tools = await s.tools(prefix="gh_")
        run = await provider.model("fake").run("Go", tools=tools)
    assert run.text == "done"
    sent = provider.requests[0]
    assert {t["name"] for t in sent["tools"]} >= {"gh_echo", "gh_fail"}
    echo = next(t for t in sent["tools"] if t["name"] == "gh_echo")
    assert echo["input_schema"]["properties"] == {"text": {"type": "string"}}
    results = provider.last["messages"][-1]["content"]
    assert results[0]["type"] == "tool_result"
    assert results[0]["content"] == "from the model"
    assert "is_error" not in results[0]
    assert results[1]["content"] == "the disk is full"
    assert results[1]["is_error"] is True


# -- stdio ----------------------------------------------------------------------------

SCRIPT = textwrap.dedent(
    """
    import json, sys

    def send(message):
        sys.stdout.write(json.dumps(message) + "\\n")
        sys.stdout.flush()

    def read():
        line = sys.stdin.readline()
        return json.loads(line) if line else None

    print("starting", file=sys.stderr, flush=True)
    print("a banner that is not JSON", flush=True)
    held = None
    while (m := read()) is not None:
        rid, method = m.get("id"), m.get("method")
        if method is None or rid is None:
            continue
        params = m.get("params") or {}
        if method == "initialize":
            result = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "script", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Echo.", "inputSchema": {
                "$schema": "x", "type": "object", "properties": {"text": {"type": "string"}}}}]}
        elif method == "tools/call":
            name, args = params["name"], params.get("arguments") or {}
            if name == "hold":
                held = {"jsonrpc": "2.0", "id": rid, "result": {
                    "content": [{"type": "text", "text": "held"}]}}
                continue
            if name == "bad_id":  # ids that are not numbers or strings: ignored
                send({"jsonrpc": "2.0", "id": [rid], "result": {}})
                send({"jsonrpc": "2.0", "id": {"n": rid}, "result": {}})
                send({"jsonrpc": "2.0", "id": True, "result": {}})
            if name == "crash":
                print("boom", file=sys.stderr, flush=True)
                sys.exit(3)
            if name == "ping_me":
                send({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"})
                answer = read()
                ok = answer.get("id") == "srv-1" and answer.get("result") == {}
                args = {"text": "pong" if ok else "bad"}
            result = {"content": [{"type": "text", "text": args.get("text", "")}]}
        elif method == "ping":
            result = {}
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}})
            continue
        send({"jsonrpc": "2.0", "id": rid, "result": result})
        if held is not None:
            send(held)
            held = None
    """
)

STUBBORN = textwrap.dedent(
    """
    import json, signal, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    m = json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "s"}}}) + "\\n")
    sys.stdout.flush()
    while sys.stdin.readline():
        pass
    time.sleep(30)
    """
)


@pytest.fixture
def script(tmp_path: Path) -> list[str]:
    path = tmp_path / "server.py"
    path.write_text(SCRIPT)
    return [sys.executable, "-u", str(path)]


async def test_stdio_tools_and_out_of_order_answers(script: list[str]) -> None:
    async with mcp.stdio(script, stderr="capture") as s:
        assert s.info["name"] == "script"
        tools = await s.tools()
        held, echoed = await asyncio.gather(s.call("hold"), s.call("echo", {"text": "b"}))
        pong = await s.call("ping_me")
        many = await asyncio.gather(*(s.call("echo", {"text": str(i)}) for i in range(10)))
        with pytest.raises(mcp.MCPError) as info:
            await s.request("nope")
        assert "starting" in s.stderr
    assert [t.name for t in tools] == ["echo"]
    assert "$schema" not in tools[0].parameters
    assert held.content == "held"
    assert echoed.content == "b"
    assert pong.content == "pong"
    assert [r.content for r in many] == [str(i) for i in range(10)]
    assert info.value.code == -32601


async def test_stdio_process_death_fails_requests(script: list[str]) -> None:
    async with mcp.stdio(script, stderr="capture") as s:
        with pytest.raises(mcp.MCPError, match=r"code 3(.|\n)*boom"):
            await s.call("crash")
        with pytest.raises(mcp.MCPError):
            await s.ping()


async def test_stdio_env_is_not_inherited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AIWIRE_SECRET", "hidden")
    s = mcp.stdio(["true"], env={"GIVEN": "1"})
    environment = s._channel.env  # type: ignore[attr-defined]
    assert environment["GIVEN"] == "1"
    assert "AIWIRE_SECRET" not in environment
    assert "PATH" in environment


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM cannot be ignored on Windows")
async def test_stdio_close_kills_a_stubborn_process(tmp_path: Path) -> None:
    path = tmp_path / "stubborn.py"
    path.write_text(STUBBORN)
    s = mcp.stdio([sys.executable, str(path)], close_timeout=0.2)
    await s.open()
    process = s._channel.process  # type: ignore[attr-defined]
    started = time.monotonic()
    await s.aclose()
    assert time.monotonic() - started < 10
    assert process.returncode is not None


async def test_stdio_missing_command() -> None:
    with pytest.raises(FileNotFoundError):
        async with mcp.stdio(["/no/such/mcp-server"]):
            pass


# -- review fixes -----------------------------------------------------------------------


async def test_repeated_pages_give_each_tool_once() -> None:
    server = FakeMCP()
    server.stuck_pages = True  # every page is the first, with the same cursor
    async with open_fake(server) as s:
        tools = await s.tools()
    assert [t.name for t in tools] == ["echo", "fail"]
    assert server.methods().count("tools/list") == 2


async def test_tool_names_unique_and_cut_to_64() -> None:
    server = FakeMCP()
    long = "a" * 80
    server.tools = [{"name": "x.y"}, {"name": "x_y"}, {"name": long}, {"name": long + "b"}]
    async with open_fake(server) as s:
        tools = cast(list[mcp.MCPTool], await s.tools(prefix="p_"))
        results = [await t.run(ToolCall(f"c{i}", t.name, {})) for i, t in enumerate(tools)]
    names = [t.name for t in tools]
    assert names[:2] == ["p_x_y", "p_x_y_2"]
    assert names[2] == ("p_" + long)[:64]
    assert names[3] == ("p_" + long)[:62] + "_2"
    assert all(len(n) <= 64 for n in names)
    assert [t.remote for t in tools] == ["x.y", "x_y", long, long + "b"]
    assert [r.content for r in results] == ["x.y", "x_y", long, long + "b"]


async def test_tools_refresh() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        assert len(await s.tools()) == len(TOOLS)
        server.tools = server.tools[:1]  # changed, and no notification
        assert len(await s.tools()) == len(TOOLS)
        assert [t.name for t in await s.tools(refresh=True)] == ["echo"]
        assert len(await s.tools()) == 1


async def test_reconnect_waits_for_retry_field() -> None:
    server = FakeMCP()
    async with open_fake(server) as s:
        assert (await s.call("resume_later")).content == "resumed"
    assert server.resumed_at - server.closed_at >= 0.12


async def test_close_sends_queued_cancel_notices() -> None:
    server = FakeMCP()
    with pytest.raises(TimeoutError):
        async with open_fake(server) as s:
            await s.call("wait", timeout=0.05)  # leaves the block at once: close runs next
    assert server.cancelled.is_set()
    methods = [b.get("method") if b else m for m, b, _ in server.requests]
    assert methods.index("notifications/cancelled") < methods.index("DELETE")


async def test_stdio_ignores_ids_that_are_not_numbers_or_strings(script: list[str]) -> None:
    async with mcp.stdio(script) as s:
        result = await s.call("bad_id", {"text": "fine"})
        assert result.content == "fine"
        await s.ping()


async def test_stdio_reader_failure_fails_waiting_requests(script: list[str]) -> None:
    async with mcp.stdio(script, timeout=None) as s:

        def broken(message: Any) -> None:
            raise RuntimeError("broken reader")

        s._channel.deliver = broken  # type: ignore[attr-defined]
        with pytest.raises(mcp.MCPError, match="RuntimeError: broken reader"):
            await asyncio.wait_for(s.ping(), 5)


WRAPPER = textwrap.dedent(
    """
    import json, pathlib, subprocess, sys
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    pathlib.Path(sys.argv[1]).write_text(str(child.pid))
    m = json.loads(sys.stdin.readline())
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {
        "protocolVersion": "2025-11-25", "capabilities": {}, "serverInfo": {"name": "w"}}}) + "\\n")
    sys.stdout.flush()
    while sys.stdin.readline():
        pass
    child.wait()  # a wrapper that waits for its server, as npx does
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
async def test_stdio_close_stops_the_wrappers_child(tmp_path: Path) -> None:
    path, pid_file = tmp_path / "wrapper.py", tmp_path / "child.pid"
    path.write_text(WRAPPER)
    async with mcp.stdio([sys.executable, str(path), str(pid_file)], close_timeout=0.2):
        pid = int(pid_file.read_text())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.03)
    else:
        os.kill(pid, 9)
        pytest.fail("the server behind the wrapper still runs")
