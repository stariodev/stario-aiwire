"""The vendor the soak test talks to: Anthropic and OpenAI Chat shapes, with faults.

`soak.py` starts it over TLS (`STARIO_SSL_CERTFILE`, `STARIO_SSL_KEYFILE`), or
serves `build_app()` in memory through Stario's `AppTransport`. It keeps no
state: each request says what to do in its headers.

- `x-soak-plan`: one step per attempt, comma separated; `x-soak-attempt`
  picks the step (0 first). A step is `200`, or an error status with an
  optional suffix: `ms20` sends `retry-after-ms: 20`, `s0.05` sends
  `retry-after: 0.05`, `nr` sends `x-should-retry: false`.
- `x-soak-body`: what a `200` sends.
  - `whole`: one whole reply.
  - `stream:N`: N text deltas and the final events.
  - `flood`: deltas until the client leaves (at most 100 000).
  - `drop:K`: K deltas, then the stream is reset (HTTP/2 RST_STREAM).
  - `cut:K`: K deltas, then a clean end with no final events.
  - `stall:K:S`: K deltas, then S seconds of silence, then the end.
  - `trickle:S`: one delta every S seconds until the client leaves.
  - `stallwhole:S`: the headers, S seconds of silence, then the reply.
  - `sleep:S`: S seconds before the headers, then one whole reply.
"""

import asyncio
import json

from stario import App, Route, Span, serve

TEXT = "The quick brown fox jumps over the lazy dog. " * 4
DELTA_TEXT = "lazy dog "

MESSAGE = json.dumps(
    {
        "id": "msg_soak",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": TEXT}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 25, "output_tokens": 40},
    }
).encode()

CHAT = json.dumps(
    {
        "id": "chatcmpl-soak",
        "object": "chat.completion",
        "created": 1765000000,
        "model": "gpt-6.2-sol",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": TEXT},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 25, "completion_tokens": 40, "total_tokens": 65},
    }
).encode()

A_START = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_soak",'
    b'"type":"message","role":"assistant","model":"claude-opus-5-5","content":[],'
    b'"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"output_tokens":1}}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n'
)
A_DELTA = (
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"lazy dog "}}\n\n'
)
A_END = (
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn",'
    b'"stop_sequence":null},"usage":{"output_tokens":100}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)
C_DELTA = (
    b'data: {"id":"chatcmpl-soak","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{"content":"lazy dog "},'
    b'"finish_reason":null}]}\n\n'
)
C_END = (
    b'data: {"id":"chatcmpl-soak","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b'data: {"id":"chatcmpl-soak","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[],"usage":{"prompt_tokens":25,"completion_tokens":100,'
    b'"total_tokens":125}}\n\n'
    b"data: [DONE]\n\n"
)
FLOOD_LIMIT = 100_000
FLOOD_CHUNK = 20


class Shape:
    def __init__(self, whole: bytes, start: bytes, delta: bytes, end: bytes, anthropic: bool):
        self.whole, self.start, self.delta, self.end = whole, start, delta, end
        self.anthropic = anthropic

    def error(self, status: int) -> bytes:
        kind = {
            400: "invalid_request_error",
            429: "rate_limit_error",
            500: "api_error",
            503: "overloaded_error",
            529: "overloaded_error",
        }.get(status, "api_error")
        if self.anthropic:
            body = {"type": "error", "error": {"type": kind, "message": f"soak {status}"}}
        else:
            body = {"error": {"message": f"soak {status}", "type": kind, "code": None}}
        return json.dumps(body).encode()


ANTHROPIC = Shape(MESSAGE, A_START, A_DELTA, A_END, anthropic=True)
OPENAI_CHAT = Shape(CHAT, b"", C_DELTA, C_END, anthropic=False)


def _step(c) -> str:
    plan = (c.req.headers.get("x-soak-plan") or "200").split(",")
    attempt = int(c.req.headers.get("x-soak-attempt") or 0)
    return plan[min(attempt, len(plan) - 1)]


def _fail(w, shape: Shape, step: str) -> None:
    status = int(step[:3])
    rest = step[3:]
    if rest.startswith("ms"):
        w.headers.set("retry-after-ms", rest[2:])
    elif rest.startswith("s"):
        w.headers.set("retry-after", rest[1:])
    elif rest == "nr":
        w.headers.set("x-should-retry", "false")
    w.headers.set("content-type", "application/json")
    w.write_headers(status)
    w.write(shape.error(status))
    w.end()


def _whole(w, shape: Shape) -> None:
    w.headers.set("content-type", "application/json")
    w.write_headers(200)
    w.write(shape.whole)
    w.end()


async def _stream(w, shape: Shape, how: str, args: list[str]) -> None:
    w.headers.set("content-type", "text/event-stream")
    w.write_headers(200)
    w.write(shape.start)
    if how == "stream":
        w.write(shape.delta * int(args[0]))
        w.write(shape.end)
        w.end()
    elif how == "flood":
        for _ in range(0, FLOOD_LIMIT, FLOOD_CHUNK):
            w.write(shape.delta * FLOOD_CHUNK)
            await w.drain()
            if w.closing:
                return
            await asyncio.sleep(0)
        w.write(shape.end)
        w.end()
    elif how == "drop":
        w.write(shape.delta * int(args[0]))
        await w.drain()
        w.abort()
    elif how == "cut":
        w.write(shape.delta * int(args[0]))
        w.end()
    elif how == "stall":
        w.write(shape.delta * int(args[0]))
        await w.drain()
        await asyncio.sleep(float(args[1]))
        w.write(shape.end)
        w.end()
    elif how == "trickle":
        gap = float(args[0])
        for _ in range(FLOOD_LIMIT):
            w.write(shape.delta)
            await w.drain()
            if w.closing:
                return
            await asyncio.sleep(gap)
        w.end()
    else:
        raise ValueError(f"unknown x-soak-body {how!r}")


async def _handle(c, w, shape: Shape) -> None:
    await c.req.body()
    step = _step(c)
    if step != "200":
        _fail(w, shape, step)
        return
    how, *args = (c.req.headers.get("x-soak-body") or "whole").split(":")
    if how == "whole":
        _whole(w, shape)
    elif how == "sleep":
        await asyncio.sleep(float(args[0]))
        if not w.closing:
            _whole(w, shape)
    elif how == "stallwhole":
        w.headers.set("content-type", "application/json")
        w.write_headers(200)
        await w.drain()
        await asyncio.sleep(float(args[0]))
        w.write(shape.whole)
        w.end()
    else:
        await _stream(w, shape, how, args)


async def messages(c, w) -> None:
    await _handle(c, w, ANTHROPIC)


async def chat(c, w) -> None:
    await _handle(c, w, OPENAI_CHAT)


def build_app() -> App:
    """The routes on a bare `App`, for `AppTransport` in one process."""
    app = App()
    app.add(Route("POST /v1/messages"), messages)
    app.add(Route("POST /v1/chat/completions"), chat)
    return app


async def bootstrap(app: App, span: Span):
    app.add(Route("POST /v1/messages"), messages)
    app.add(Route("POST /v1/chat/completions"), chat)
    yield


if __name__ == "__main__":
    try:
        import uvloop

        uvloop.run(serve(bootstrap))
    except ImportError:
        asyncio.run(serve(bootstrap))
