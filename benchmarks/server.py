"""The vendor the benchmark talks to: Anthropic and OpenAI Chat shapes, on one Stario listener.

Started by `bench.py` with TLS (`STARIO_SSL_CERTFILE`, `STARIO_SSL_KEYFILE`).
ALPN picks HTTP/2 or HTTP/1.1 per client. A request with `"stream": true`
gets `x-events` text deltas (header, default 1000); otherwise one whole reply.
"""

import asyncio
import json

from stario import App, Route, Span, serve

TEXT = "The quick brown fox jumps over the lazy dog. " * 4

MESSAGE = json.dumps(
    {
        "id": "msg_bench",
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
        "id": "chatcmpl-bench",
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
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_bench","type":"message",'
    b'"role":"assistant","model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,'
    b'"usage":{"input_tokens":25,"output_tokens":1}}}\n\n'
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
    b'data: {"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{"content":"lazy dog "},'
    b'"finish_reason":null}]}\n\n'
)
C_END = (
    b'data: {"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b'data: {"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1765000000,'
    b'"model":"gpt-6.2-sol","choices":[],"usage":{"prompt_tokens":25,"completion_tokens":100,'
    b'"total_tokens":125}}\n\n'
    b"data: [DONE]\n\n"
)
CHUNK = 200


async def _stream(c, w, start: bytes, delta: bytes, end: bytes) -> None:
    n = int(c.req.headers.get("x-events") or 1000)
    w.headers.set("content-type", "text/event-stream")
    w.write_headers(200)
    w.write(start)
    for i in range(0, n, CHUNK):
        w.write(delta * min(CHUNK, n - i))
        await w.drain()
        if w.closing:
            return
    w.write(end)
    w.end()


async def messages(c, w) -> None:
    body = json.loads(await c.req.body())
    if body.get("stream"):
        await _stream(c, w, A_START, A_DELTA, A_END)
        return
    w.headers.set("content-type", "application/json")
    w.headers.set("request-id", "req_bench")
    w.write_headers(200)
    w.write(MESSAGE)
    w.end()


async def chat(c, w) -> None:
    body = json.loads(await c.req.body())
    if body.get("stream"):
        await _stream(c, w, b"", C_DELTA, C_END)
        return
    w.headers.set("content-type", "application/json")
    w.write_headers(200)
    w.write(CHAT)
    w.end()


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
