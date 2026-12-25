"""Fuzz: whatever a vendor or an MCP server sends ends as a normal result or
a `AIWireError`, never as an internal error (KeyError, TypeError, ...), a hang
or a result whose typed fields have the wrong type.

Every case goes through the whole path: a `Provider` on the `Canned` vendor
(Stario's HTTP/2 client and an in-memory app), or an MCP `Server` on an
in-memory app. The inputs start from valid answers (`testing`'s wire shapes)
and are mutated with seeded randomness, so a failure is reproducible:

    AIWIRE_FUZZ_SEED=<seed> uv run pytest tests/test_fuzz.py -k <test>

`AIWIRE_FUZZ=<n>` multiplies the iterations of every test (default 1: the file
runs in a few seconds). A failing test lists each distinct internal error
once, with its seed and the input that raised it.
"""

import asyncio
import base64
import contextlib
import copy
import functools
import json
import math
import os
import random
import struct
import traceback
import zlib
from array import array
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pytest
from stario.http.client import ProtocolError
from stario.json import dumps_bytes
from stario.json import loads as json_loads

import stario_aiwire as ai
from stario_aiwire import mcp
from stario_aiwire._errors import AIWireError
from stario_aiwire._parts import (
    Audio,
    Document,
    Image,
    Message,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    VendorBlock,
)
from stario_aiwire._provider import Provider
from stario_aiwire._results import (
    Reply,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    VendorEvent,
)
from stario_aiwire.testing import _PROBE, _WIRES, _plan, call, turn, web_search
from stario_aiwire.vendors._base import Call
from tests.conftest import Answer, Canned

FACTOR = max(1, int(os.environ.get("AIWIRE_FUZZ") or 1))
ONLY = os.environ.get("AIWIRE_FUZZ_SEED")
HANG = 10.0  # seconds a single case may take before it counts as a hang
HOST = "https://adb-1.2.azuredatabricks.net"
STOPS = {
    "end", "max_tokens", "tool_calls", "stop_sequence", "refusal", "content_filter",
    "pause", "cancelled", "other",
}  # fmt: skip


# -- the runner ------------------------------------------------------------------------


def seeds(n: int) -> list[int]:
    """The seeds of one test: `n * AIWIRE_FUZZ` of them, or the one in `AIWIRE_FUZZ_SEED`."""
    return [int(ONLY)] if ONLY else list(range(n * FACTOR))


def rng_for(test: str, seed: int) -> random.Random:
    return random.Random(f"{test}/{seed}")


def _where(exc: BaseException) -> str:
    """The innermost frame of the library (or Stario) the error came from."""
    frames = traceback.extract_tb(exc.__traceback__)
    for frame in reversed(frames):
        if "stario_aiwire" in frame.filename or "/stario/" in frame.filename:
            return f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}"
    return f"{frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].lineno}" if frames else "?"


def shown(value: Any, limit: int = 1500) -> str:
    if isinstance(value, bytes | bytearray):
        text = repr(bytes(value[:limit]))
        return text + (f" ... ({len(value)} bytes)" if len(value) > limit else "")
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + f" ... ({len(text)} chars)"


class Fuzz:
    """Runs cases and keeps each distinct internal error once."""

    def __init__(self, test: str) -> None:
        self.test = test
        self.found: dict[tuple[str, str], str] = {}
        self.cases = 0

    async def case(
        self,
        seed: int,
        what: Callable[[], Any],
        work: Callable[[], Awaitable[None]],
        allowed: tuple[type[BaseException], ...] = (AIWireError,),
    ) -> None:
        self.cases += 1
        try:
            async with asyncio.timeout(HANG):
                await work()
        except allowed:
            return
        except (UnicodeEncodeError, ValueError) as exc:
            if not codec_limit(exc):
                self.add(seed, what, exc, _where(exc))
        except ProtocolError as exc:
            # A vendor's page cursor or file name of 70 kB goes back in the
            # URL: more header than HTTP/2 carries. Stario's transport error,
            # documented as such.
            if "could not be sent" not in str(exc):
                self.add(seed, what, exc, _where(exc))
        except TimeoutError as exc:
            self.add(seed, what, exc, "hang")
        except Exception as exc:
            self.add(seed, what, exc, _where(exc))

    def add(self, seed: int, what: Callable[[], Any], exc: BaseException, where: str) -> None:
        key = (type(exc).__name__, where)
        if key in self.found:
            return
        tb = "".join(traceback.format_exception(exc)[-6:])
        self.found[key] = (
            f"--- {type(exc).__name__} at {where}: {str(exc)[:300]}\n"
            f"    reproduce: AIWIRE_FUZZ_SEED={seed} uv run pytest tests/test_fuzz.py -k {self.test}\n"
            f"    input: {what()}\n{tb}"
        )

    def check(self) -> None:
        if self.found:
            pytest.fail(
                f"{self.test}: {len(self.found)} internal error(s) in {self.cases} cases\n"
                + "\n".join(self.found.values()),
                pytrace=False,
            )


# -- JSON mutation ---------------------------------------------------------------------


def deep(depth: int) -> Any:
    value: Any = "bottom"
    for i in range(depth):
        value = cast(Any, [value] if i % 2 else {"a": value})
    return value


def junk(rng: random.Random, pool: Sequence[Any] = ()) -> Any:
    """A value of a wrong or hostile kind."""
    pick = rng.randrange(24)
    if pick == 0:
        return None
    if pick == 1:
        return rng.choice([True, False])
    if pick == 2:
        return rng.choice([0, -1, 1, 7])
    if pick == 3:
        return rng.choice([2**63, -(2**63) - 1, 10**40, -(10**40), 10**400])
    if pick == 4:
        return rng.choice([1.5, -0.0, 1e308, math.nan, math.inf, -math.inf])
    if pick == 5:
        return ""
    if pick == 6:
        return rng.choice(["x", "0", "null", "{", "type", "text", "tool_use", "STOP"])
    if pick == 7:
        return "a" * rng.choice([1000, 70_000, 300_000])
    if pick == 8:
        return rng.choice(["\u0000​﻿", "\ud800", "😀" * 50, "\\u0000", "é" * 10])
    if pick == 9:
        return []
    if pick == 10:
        return {}
    if pick == 11:
        return [junk(rng, pool)]
    if pick == 12:
        return {"type": rng.choice(["zzz", "text", "tool_use", "function_call", ""])}
    if pick == 13:
        return deep(rng.choice([10, 100, 300]))  # deeper ones are in body_bytes
    if pick == 14:
        return {"a": 1, "b": [1, 2], "c": None}
    if pick == 15:
        return [1, "two", None, {}]
    if pick == 16:
        return {"text": junk(rng, pool), "type": "text"}
    if pick == 17:
        return rng.choice(["1", "-5", "1e999", "nan", " 3 "])
    if pick == 18:
        return {"index": rng.choice([0, 1, 99, -1, "0", None]), "type": "zzz"}
    if pick == 19:
        return [{} for _ in range(rng.choice([2, 50]))]
    if pick == 20:
        return {"id": junk(rng, pool), "name": junk(rng, pool)}
    if pool:
        return copy.deepcopy(rng.choice(pool))
    return "fallback"


def nodes(value: Any, out: list[tuple[Any, Any]], depth: int = 0) -> list[tuple[Any, Any]]:
    """Every (container, key) in a JSON value, to mutate in place."""
    if depth > 40:
        return out
    if isinstance(value, dict):
        for key in list(value):
            out.append((value, key))
            nodes(value[key], out, depth + 1)
    elif isinstance(value, list):
        for i in range(len(value)):
            out.append((value, i))
            nodes(value[i], out, depth + 1)
    return out


def subtrees(value: Any) -> list[Any]:
    return [c[k] for c, k in nodes(value, [])]


def mutate(rng: random.Random, value: Any, steps: int | None = None) -> Any:
    """A copy of `value` with 1 to 3 hostile changes."""
    value = copy.deepcopy(value)
    pool = subtrees(value)
    for _ in range(steps or rng.choice([1, 1, 1, 2, 3])):
        found = nodes(value, [])
        if not found or rng.random() < 0.04:
            value = junk(rng, pool)
            continue
        typed = [(c, k) for c, k in found if k in ("type", "index", "id", "name")]
        parent, key = rng.choice(typed) if typed and rng.random() < 0.25 else rng.choice(found)
        op = rng.randrange(7)
        if op == 0 and isinstance(parent, dict):
            del parent[key]
        elif op == 0:
            parent.pop(key)
        elif op == 1 and isinstance(parent, list) and isinstance(key, int):
            parent.insert(key, copy.deepcopy(parent[key]))
        elif op == 2:
            parent[key] = [parent[key]]
        elif op == 3:
            parent[key] = {"value": parent[key]}
        elif op == 4 and isinstance(parent, dict):
            parent[rng.choice(["zzz", "extra", "type", "error", "content", "text"])] = junk(
                rng, pool
            )
        else:
            parent[key] = junk(rng, pool)
    return value


def encode(value: Any) -> bytes:
    """JSON bytes as a sloppy vendor might send them: NaN allowed, \\ud800 escaped."""
    return json.dumps(value, ensure_ascii=True, allow_nan=True).encode()


def body_bytes(rng: random.Random, value: Any) -> tuple[bytes, str]:
    """The answer body: mostly the mutated JSON, sometimes no JSON at all."""
    pick = rng.randrange(40)
    data = encode(value)
    if pick == 0:
        return b"", "application/json"
    if pick == 1:
        return b"<html><body><h1>502 Bad Gateway</h1></body></html>", "text/html"
    if pick == 2:
        return data[: rng.randrange(max(1, len(data)))], "application/json"
    if pick == 3:
        at = rng.randrange(len(data) + 1)
        return data[:at] + b"\xff\xfe\xc3\x28" + data[at:], "application/json"
    if pick == 4:
        return encode([value]), "application/json"
    if pick == 5:
        return encode(rng.choice([42, "ok", None, True, 1.5])), "application/json"
    if pick == 6:
        n = rng.choice([1000, 100_000])
        return b"[" * n + b"]" * n, "application/json"
    if pick == 7:
        n = rng.choice([500, 5000, 50_000])
        return b'{"a":' * n + b"1" + b"}" * n, "application/json"
    if pick == 8:
        return b"\xef\xbb\xbf" + data, "application/json"  # a byte-order mark
    return data, "application/json"


# -- the vendors under test ------------------------------------------------------------


def _wire_value(wire: str, t: turn) -> dict[str, Any] | None:
    try:
        return _WIRES[wire].reply(_plan(t), _PROBE)
    except TypeError, ValueError:
        return None  # a turn this wire cannot play


PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n fake").decode()
TURNS = [
    turn(text="Hello there, world", thinking="hmm, let me think", calls=[call("weather", city="Oslo")]),
    turn(text="Just words."),
    turn(text={"name": "Oslo", "people": 700000}),
    turn(calls=[call("weather", city="A"), call("weather", city="B")]),
    turn(text="cut", stop="max_tokens"),
    turn(text="no", stop="refusal"),
    turn(text="paused", stop="pause"),
    turn(text="found it", blocks=[web_search("moons", ["https://a.test"])]),
    turn(text="an image", images=[Image(base64=PNG, media_type="image/png")]),
    turn(text="usage", usage={"weird": 1}),
]  # fmt: skip
SEEDS: dict[str, list[dict[str, Any]]] = {
    w: [v for t in TURNS if (v := _wire_value(w, t)) is not None]
    for w in ("anthropic", "openai", "chat", "gemini")
}


def events_of(wire: str, value: dict[str, Any], chunk: int) -> list[tuple[str | None, Any]]:
    return _WIRES[wire].events(copy.deepcopy(value), _PROBE, chunk)


@dataclass(frozen=True)
class Target:
    name: str
    wire: str  # the JSON shapes it speaks: anthropic, openai, chat, gemini
    make: Callable[[Canned], Provider]
    bedrock: bool = False  # streams in the AWS event stream


def _anthropic(c: Canned) -> Provider:
    return ai.anthropic("k", transport=c.transport, max_retries=0)


TARGETS = [
    Target("anthropic", "anthropic", _anthropic),
    Target("openai", "openai", lambda c: ai.openai("k", transport=c.transport, max_retries=0)),
    Target(
        "chat", "chat", lambda c: ai.openai("k", api="chat", transport=c.transport, max_retries=0)
    ),
    Target("gemini", "gemini", lambda c: ai.gemini("k", transport=c.transport, max_retries=0)),
    Target(
        "bedrock",
        "anthropic",
        lambda c: ai.bedrock("us-east-1", api_key="k", transport=c.transport, max_retries=0),
        bedrock=True,
    ),
    Target(
        "vertex-anthropic",
        "anthropic",
        lambda c: ai.vertex(
            "p", "us-east5", publisher="anthropic", token="t", transport=c.transport, max_retries=0
        ),
    ),
    Target(
        "vertex-gemini",
        "gemini",
        lambda c: ai.vertex("p", "us-east5", token="t", transport=c.transport, max_retries=0),
    ),
    Target(
        "databricks-chat",
        "chat",
        lambda c: ai.databricks(HOST, token="t", transport=c.transport, max_retries=0),
    ),
    Target(
        "databricks-responses",
        "openai",
        lambda c: ai.databricks(
            HOST, token="t", api="responses", transport=c.transport, max_retries=0
        ),
    ),
    Target(
        "databricks-anthropic",
        "anthropic",
        lambda c: ai.databricks(
            HOST, token="t", api="anthropic", transport=c.transport, max_retries=0
        ),
    ),
    Target(
        "databricks-gemini",
        "gemini",
        lambda c: ai.databricks(
            HOST, token="t", api="gemini", transport=c.transport, max_retries=0
        ),
    ),
]


class Vendor:
    """One `Canned` vendor for a whole test; each case sets the answer it plays."""

    def __init__(self) -> None:
        self.answer = Answer(500, json={"error": {"message": "unset"}})
        self.canned = Canned(play=lambda r: self.answer)
        self.providers: dict[str, Provider] = {}

    def provider(self, target: Target) -> Provider:
        if target.name not in self.providers:
            self.providers[target.name] = target.make(self.canned)
        return self.providers[target.name]

    def play(self, body: bytes, kind: str, status: int = 200, **headers: str) -> None:
        self.answer = Answer(status, raw=body, headers={"content-type": kind, **headers})

    async def aclose(self) -> None:
        for p in self.providers.values():
            await p.aclose()


@pytest.fixture
async def vendor() -> Any:
    v = Vendor()
    yield v
    await v.aclose()


def weather(city: str) -> str:
    """The weather in a city."""
    return f"sunny in {city}"


@dataclass
class City:
    name: str
    people: int


# -- what a normal result must look like -------------------------------------------------

NEXT: list[Any] = []  # adapters of every wire, for the next turn


def next_adapters() -> list[Any]:
    if not NEXT:
        canned = Canned()
        NEXT.extend(t.make(canned).adapter for t in TARGETS)
    return NEXT


def use_reply(reply: Reply) -> None:
    """Read every typed field and send the reply on, to every vendor, as the
    next turn of a conversation: a vendor answer must not break either."""
    assert type(reply.text) is str, reply.text
    assert type(reply.thinking) is str
    assert reply.stop in STOPS, reply.stop
    assert type(reply.stop_raw) is str, reply.stop_raw
    assert type(reply.model) is str, reply.model
    assert type(reply.id) is str, reply.id
    total = reply.usage + reply.usage
    assert isinstance(total.total, int | float)
    for c in reply.tool_calls:
        assert type(c.id) is str, c
        assert type(c.name) is str, c
        assert type(c.arguments) is dict, c
        assert c.invalid is None or type(c.invalid) is str
    for image in reply.images:
        if image.url is None:
            with contextlib.suppress(AIWireError):  # base64 that does not decode says so
                assert type(image.data) is bytes
        assert type(image.media_type) is str
    repr(reply)
    conversation = [Message("user", ("q",)), reply.message, Message("user", ("go on",))]
    try:
        saved = ai.loads(ai.dumps(conversation))  # kept between requests
    except (UnicodeEncodeError, ValueError) as exc:
        if not codec_limit(exc):
            raise
        saved = None
    for adapter in next_adapters():
        try:
            req = adapter.chat_request(Call("m", None, list(conversation)))
        except AIWireError:
            continue
        send_back(req.body)
        if saved is not None:  # the saved conversation sends the same request
            assert adapter.chat_request(Call("m", None, saved)).body == req.body


def codec_limit(exc: BaseException) -> bool:
    """A known gap, left to Stario's JSON codec: what a vendor sent that the
    next request cannot carry back. `stario.json.loads` takes NaN and
    Infinity, and `dumps` refuses them; it takes a lone surrogate (\\ud800),
    and `dumps_bytes` cannot write it as UTF-8. `run` and MCP paging send
    such values back, so the error comes from the request's encoding."""
    if isinstance(exc, UnicodeEncodeError):
        return "surrogates not allowed" in str(exc)
    return isinstance(exc, ValueError) and "Out of range float values" in str(exc)


async def raised(work: Callable[[], Awaitable[Any]]) -> Exception | None:
    """The error `work()` raises, or None."""
    try:
        await work()
    except Exception as exc:
        return exc
    return None


def send_back(body: Any) -> None:
    """Encode a body that carries what a vendor sent (see `codec_limit`)."""
    try:
        dumps_bytes(body)
    except (UnicodeEncodeError, ValueError) as exc:
        if not codec_limit(exc):
            raise


def check_event(event: Any) -> None:
    if type(event) is TextDelta or type(event) is ThinkingDelta:
        assert type(event.text) is str, event
    elif type(event) is ToolCallDelta:
        assert type(event.index) is int, event
        assert type(event.id) is str, event
        assert type(event.name) is str, event
        assert type(event.arguments) is str, event
    else:
        assert type(event) is VendorEvent, event
        assert type(event.type) is str, event


# -- 1. whole replies ------------------------------------------------------------------


async def ask(rng: random.Random, provider: Provider) -> None:
    """One chat call of a random kind, its result used."""
    model = provider.model("m")
    how = rng.randrange(4)
    if how == 0:
        use_reply(await model.generate("hi"))
    elif how == 1:
        city = await model.extract(City, "a city")
        assert type(city) is City
    elif how == 2:
        reply = await model.generate("a city", output=City)
        use_reply(reply)
    else:
        run = await model.run("weather?", tools=[weather], max_steps=2)
        for reply in run.replies:
            use_reply(reply)
        assert isinstance(run.usage.total, int | float)


async def test_fuzz_replies(vendor: Vendor) -> None:
    fuzz = Fuzz("test_fuzz_replies")
    for seed in seeds(200):
        rng = rng_for(fuzz.test, seed)
        for target in TARGETS:
            value = mutate(rng, rng.choice(SEEDS[target.wire]))
            body, kind = body_bytes(rng, value)
            provider = vendor.provider(target)

            async def work(
                provider: Provider = provider,
                body: bytes = body,
                kind: str = kind,
                rng: random.Random = rng,
            ) -> None:
                vendor.play(body, kind)
                await ask(rng, provider)

            await fuzz.case(seed, lambda t=target, b=body: f"{t.name}: {shown(b)}", work)
    fuzz.check()


# -- 2. streams ------------------------------------------------------------------------


def error_event(wire: str, rng: random.Random) -> tuple[str | None, Any]:
    inner = rng.choice([{"type": "overloaded_error", "message": "busy"}, junk(rng), None, "text"])
    if wire == "anthropic":
        return "error", {"type": "error", "error": inner}
    if wire == "openai":
        return "error", rng.choice(
            [{"type": "error", "error": inner}, {"type": "error", "code": inner}]
        )
    return None, {"error": inner}


def started_nowhere(wire: str, rng: random.Random) -> tuple[str | None, Any]:
    """A delta for an index that never started, or a tool call that never ends."""
    index = rng.choice([7, -1, "0", None, 10**30, 1.5])
    if wire == "anthropic":
        delta = rng.choice([
            {"type": "text_delta", "text": "x"},
            {"type": "input_json_delta", "partial_json": '{"ci'},
            {"type": "thinking_delta", "thinking": "t"},
            {"type": "signature_delta", "signature": "s"},
            {"type": "citations_delta", "citation": {}},
            {"type": "text_delta"},
        ])  # fmt: skip
        return "content_block_delta", {
            "type": "content_block_delta",
            "index": index,
            "delta": delta,
        }
    if wire == "openai":
        kind = rng.choice([
            "response.function_call_arguments.delta", "response.output_item.done",
            "response.output_item.added", "response.output_text.delta",
        ])  # fmt: skip
        item = {"type": "function_call", "call_id": index, "name": index, "arguments": '{"ci'}
        return kind, {"type": kind, "output_index": index, "delta": index, "item": item}
    if wire == "chat":
        call_delta = {"index": index, "id": index, "function": {"name": index, "arguments": '{"c'}}
        return None, {"choices": [{"index": 0, "delta": {"tool_calls": [call_delta]}}]}
    part = rng.choice([{"functionCall": index}, {"functionCall": {"name": index, "args": index}},
                       {"text": index}, {"inlineData": index}, {"text": "x", "thought": index}])  # fmt: skip
    return None, {"candidates": [{"content": {"parts": [part]}, "index": 0}]}


def mutate_events(
    rng: random.Random, wire: str, events: list[tuple[str | None, Any]]
) -> list[tuple[str | None, Any]]:
    events = list(events)
    for _ in range(rng.choice([1, 1, 2, 3])):
        op = rng.randrange(14)
        i = rng.randrange(len(events)) if events else 0
        if not events:
            events.append(error_event(wire, rng))
        elif op == 0:
            del events[i]
        elif op == 1:
            events.insert(i, events[i])
        elif op == 2:
            j = rng.randrange(len(events))
            events[i], events[j] = events[j], events[i]
        elif op == 3:
            events = events[: rng.randrange(len(events) + 1)]  # it ends early
        elif op == 4:
            events = events[:-1]  # no final event
        elif op == 5:
            name = rng.choice([None, "ping", "zzz", "message_stop", "response.completed", ""])
            events.insert(i, (name, junk(rng)))
        elif op == 6:
            name, data = events[i]
            events[i] = (name, mutate(rng, data))
        elif op == 7:
            bad = rng.choice(['{"type": "content_block_delta", "ind', "not json", "null", "42",
                              "[]", '"text"', "{}", "NaN", "[DONE]"])  # fmt: skip
            events.insert(i, (events[i][0], bad))
        elif op == 8:
            name, data = events[i]
            big = "x" * rng.choice([100_000, 2_000_000])
            events.insert(i, (name, mutate(rng, data, 1) if rng.random() < 0.3 else big))
        elif op == 9:
            events[i:i] = [events[i]] * rng.choice([100, 2000])  # many tiny events
        elif op == 10:
            events.insert(i, started_nowhere(wire, rng))
        elif op == 11:
            events.insert(i, error_event(wire, rng))
        elif op == 12:
            events = events[i:]  # the start is missing
        else:
            events.reverse()
    return events


def sse_bytes(rng: random.Random, events: list[tuple[str | None, Any]]) -> bytes:
    out = []
    for name, data in events:
        text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=True)
        out.append((f"event: {name}\n" if name is not None else "") + f"data: {text}\n\n")
    raw = "".join(out).encode("utf-8", "surrogatepass")  # a lone surrogate goes as it is
    pick = rng.randrange(30)
    if pick == 0:
        at = rng.randrange(len(raw) + 1)
        raw = raw[:at] + b"\xff\xfe\xc3\x28" + raw[at:]  # not UTF-8
    elif pick == 1:
        raw = raw.replace(b"data: ", b"", rng.randrange(1, 4))
    elif pick == 2:
        raw = raw.replace(b"\n", b"\r\n")
    elif pick == 3:
        raw = raw.rstrip(b"\n")  # the last event is never dispatched
    elif pick == 4:
        raw = b": keep-alive\nretry: 10\nid: 7\n\n" + raw
    elif pick == 5:
        raw = raw.replace(b'", "', b'",\ndata: "', 3)  # data over several lines
    elif pick == 6:
        raw = raw[: rng.randrange(len(raw) + 1)]  # cut inside an event
    return raw


# Bedrock: AWS event-stream frames, each holding one Anthropic event in base64.


def frame(headers: Sequence[tuple[str, int, bytes]], payload: bytes) -> bytes:
    head = b"".join(bytes([len(k)]) + k.encode() + bytes([t]) + v for k, t, v in headers)
    prelude = struct.pack(">II", 12 + len(head) + len(payload) + 4, len(head))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + head + payload
    return message + struct.pack(">I", zlib.crc32(message))


def string(value: str | bytes) -> bytes:
    raw = value.encode() if isinstance(value, str) else value
    return len(raw).to_bytes(2, "big") + raw


def chunk_frame(data: Any) -> bytes:
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=True)
    inner = text.encode("utf-8", "surrogatepass")
    payload = json.dumps({"bytes": base64.b64encode(inner).decode()}).encode()
    headers = [(":message-type", 7, string("event")), (":event-type", 7, string("chunk")),
               (":content-type", 7, string("application/json"))]  # fmt: skip
    return frame(headers, payload)


def odd_frame(rng: random.Random) -> bytes:
    """A frame that is well-formed outside and hostile inside."""
    pick = rng.randrange(9)
    event = [(":message-type", 7, string("event")), (":event-type", 7, string("chunk"))]
    if pick == 0:
        return frame(event, rng.choice([b"not json", b"[1, 2]", b"42", b"", b"\xff\xfe"]))
    if pick == 1:
        return frame(event, json.dumps({"bytes": rng.choice(["@@@", "abc", "", 5, None])}).encode())
    if pick == 2:
        inner = base64.b64encode(rng.choice([b"not json", b"[1]", b"\xff", b"null"])).decode()
        return frame(event, json.dumps({"bytes": inner}).encode())
    if pick == 3:
        kind = rng.choice(["throttlingException", "zzz", ""])
        headers = [(":message-type", 7, string("exception")), (":exception-type", 7, string(kind))]
        return frame(headers, rng.choice([b'{"message": "slow"}', b"[]", b"\xff", b"", b"5"]))
    if pick == 4:
        headers = [(":message-type", 7, string("error")), (":error-code", 7, string("E")),
                   (":error-message", 5, b"\x00" * 8)]  # fmt: skip
        return frame(headers, b"")
    if pick == 5:  # header bytes that do not parse, with good CRCs
        return _raw_headers(rng)
    if pick == 6:
        headers = [(":message-type", 7, string(b"\xff\xfe")), ("x", 9, b"\x00" * 16),
                   ("b", 0, b""), ("i", 4, b"\x00\x00\x00\x01"), ("y", 6, string(b"\x00"))]  # fmt: skip
        return frame(headers, b"{}")
    if pick == 7:
        return frame([(":event-type", 7, string("other"))], b'{"x": 1}')  # no message type
    return frame(event, json.dumps({"bytes": base64.b64encode(b"{}").decode(), "p": 1}).encode())


def _raw_headers(rng: random.Random) -> bytes:
    head = rng.choice([
        b"\x05ab",  # a name cut short
        b"\x02ab\x63",  # an unknown type
        b"\x02ab\x07\x00\x09xy",  # a string longer than what is left
        b"\x02\xff\xfe\x07\x00\x01x",  # a name that is not UTF-8
        b"\x02ab\x07\x00\x02\xff\xfe",  # a value that is not UTF-8
        b"\x02ab\x04\x00",  # an int cut short
        b"\x00\x07\x00\x00",  # an empty name
    ])  # fmt: skip
    prelude = struct.pack(">II", 12 + len(head) + 4, len(head))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + head
    return message + struct.pack(">I", zlib.crc32(message))


def bedrock_bytes(rng: random.Random, events: list[tuple[str | None, Any]]) -> bytes:
    frames = [chunk_frame(data) for _, data in events]
    for _ in range(rng.choice([0, 0, 1, 2])):
        i = rng.randrange(len(frames) + 1)
        op = rng.randrange(5)
        if op == 0:
            frames.insert(i, odd_frame(rng))
        elif op == 1 and frames:  # a flipped byte: a CRC fails
            f = bytearray(frames[min(i, len(frames) - 1)])
            at = rng.randrange(len(f))
            f[at] ^= 1 << rng.randrange(8)
            frames[min(i, len(frames) - 1)] = bytes(f)
        elif op == 2 and frames and len(frames[min(i, len(frames) - 1)]) >= 12:
            # a length that lies, with a good prelude CRC
            f = bytearray(frames[min(i, len(frames) - 1)])
            total = rng.choice([0, 15, 16, len(f) + 5, 2**31, 2**32 - 1])
            hlen = rng.choice([0, 2**31, len(f), struct.unpack_from(">I", f, 4)[0]])
            struct.pack_into(">II", f, 0, total, hlen)
            struct.pack_into(">I", f, 8, zlib.crc32(bytes(f[:8])))
            frames[min(i, len(frames) - 1)] = bytes(f)
        elif op == 3:
            frames = frames[:i]
            if frames and rng.random() < 0.5:
                frames[-1] = frames[-1][: rng.randrange(len(frames[-1]))]  # cut inside a frame
        else:
            frames.insert(i, rng.randbytes(rng.choice([1, 11, 12, 40])))
    return b"".join(frames)


async def read_stream(rng: random.Random, provider: Provider) -> None:
    model = provider.model("m")
    output = City if rng.random() < 0.2 else None
    stop_after = rng.choice([None, None, None, 0, 1, 3])
    stream = model.stream("hi", output=output)
    try:
        async with stream as s:
            seen = 0
            if rng.random() < 0.2:
                async for text in s.text():
                    assert type(text) is str
            else:
                async for event in s:
                    check_event(event)
                    seen += 1
                    if stop_after is not None and seen > stop_after:
                        break
    finally:
        reply = stream._reply  # what arrived, also after an error
        if reply is not None:
            use_reply(reply)


async def test_fuzz_streams(vendor: Vendor) -> None:
    fuzz = Fuzz("test_fuzz_streams")
    for seed in seeds(200):
        rng = rng_for(fuzz.test, seed)
        for target in TARGETS:
            value = rng.choice(SEEDS[target.wire])
            events = events_of(target.wire, value, rng.choice([1, 3, 8, 50]))
            if target.wire == "chat" and rng.random() < 0.5:
                events.append((None, "[DONE]"))
            events = mutate_events(rng, target.wire, events)
            if target.bedrock:
                body, kind = bedrock_bytes(rng, events), "application/vnd.amazon.eventstream"
            else:
                body, kind = sse_bytes(rng, events), "text/event-stream"
            provider = vendor.provider(target)

            async def work(
                provider: Provider = provider,
                body: bytes = body,
                kind: str = kind,
                rng: random.Random = rng,
            ) -> None:
                vendor.play(body, kind)
                await read_stream(rng, provider)

            await fuzz.case(seed, lambda t=target, b=body: f"{t.name}: {shown(b, 3000)}", work)
    fuzz.check()


# -- other routes: tokens, embeddings, models, images, speech, transcripts -------------


def floats_b64(values: list[float]) -> str:
    return base64.b64encode(array("f", values).tobytes()).decode()


ROUTES: dict[str, dict[str, Any]] = {
    "count": {
        "anthropic": {"input_tokens": 12},
        "openai": {"object": "response.input_tokens", "input_tokens": 12},
        "gemini": {"totalTokens": 12, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 12}]},
        "bedrock": {"inputTokens": 12},
    },
    "embed": {
        "openai": {"object": "list", "model": "e", "usage": {"prompt_tokens": 3, "total_tokens": 3},
                   "data": [{"object": "embedding", "index": 1, "embedding": floats_b64([0.5, 1.0])},
                            {"object": "embedding", "index": 0, "embedding": floats_b64([1.5, 2.0])}]},
        "chat": {"object": "list", "model": "e", "usage": {"prompt_tokens": 3, "total_tokens": 3},
                 "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                          {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]}]},
        "gemini": {"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]},
        "vertex-gemini": {"predictions": [
            {"embeddings": {"values": [0.1, 0.2], "statistics": {"token_count": 2}}},
            {"embeddings": {"values": [0.3, 0.4], "statistics": {"token_count": 2}}}]},
    },
    "models": {
        "anthropic": {"data": [{"id": "c-1", "display_name": "C", "max_input_tokens": 9,
                                "max_tokens": 9, "type": "model"}],
                      "has_more": True, "first_id": "c-1", "last_id": "c-1"},
        "openai": {"object": "list", "data": [{"id": "g-1", "object": "model", "owned_by": "o"}]},
        "gemini": {"models": [{"name": "models/g-1", "displayName": "G", "inputTokenLimit": 9,
                               "outputTokenLimit": 9}], "nextPageToken": "t"},
        "vertex-gemini": {"publisherModels": [{"name": "publishers/google/models/g-1"}],
                          "nextPageToken": "t"},
    },
    "image": {
        "openai": {"created": 0, "output_format": "png", "data": [{"b64_json": PNG}, {"url": "https://i.test/a.png"}],
                   "usage": {"input_tokens": 3, "output_tokens": 9}},
        "gemini": {"candidates": [{"content": {"parts": [{"text": "here"}, {"inlineData": {"mimeType": "image/png", "data": PNG}}]},
                                   "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 3}},
    },
    "speak": {
        "gemini": {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000",
                                                                          "data": base64.b64encode(b"\x00\x01" * 8).decode()}}]},
                                   "finishReason": "STOP"}]},
    },
    "transcribe": {
        "openai": {"text": "hello", "language": "en", "duration": 1.5,
                   "segments": [{"id": 0, "start": 0.0, "end": 1.5, "text": "hello"}],
                   "usage": {"type": "tokens", "input_tokens": 5, "output_tokens": 2}},
    },
}  # fmt: skip
ROUTE_TARGETS = {
    "count": [("anthropic", "anthropic"), ("openai", "openai"), ("gemini", "gemini"),
              ("bedrock", "bedrock"), ("vertex-anthropic", "anthropic"), ("vertex-gemini", "gemini"),
              ("databricks-anthropic", "anthropic"), ("databricks-gemini", "gemini")],
    "embed": [("openai", "openai"), ("chat", "chat"), ("gemini", "gemini"),
              ("vertex-gemini", "vertex-gemini"), ("databricks-chat", "chat")],
    "models": [("anthropic", "anthropic"), ("openai", "openai"), ("chat", "openai"),
               ("gemini", "gemini"), ("vertex-gemini", "vertex-gemini")],
    "image": [("openai", "openai"), ("chat", "openai"), ("gemini", "gemini"),
              ("vertex-gemini", "gemini")],
    "speak": [("gemini", "gemini"), ("vertex-gemini", "gemini")],
    "transcribe": [("openai", "openai"), ("chat", "openai")],
}  # fmt: skip
BY_NAME = {t.name: t for t in TARGETS}


async def use_route(route: str, provider: Provider) -> None:
    model = provider.model("m")
    if route == "count":
        count = await model.count_tokens("hi")
        assert type(count.tokens) is int, count
        int(count)
    elif route == "embed":
        out = await model.embed(["a", "b"])
        assert all(type(v) is array for v in out.vectors), out.vectors
        assert isinstance((out.usage + out.usage).total, int | float)
        assert type(out.model) is str
    elif route == "models":
        for info in await provider.models():
            assert type(info.id) is str, info
            assert type(info.name) is str, info
            assert info.input_tokens is None or type(info.input_tokens) is int, info
            assert info.output_tokens is None or type(info.output_tokens) is int, info
    elif route == "image":
        images = await model.image("a cat")
        for image in images.images:
            if image.url is None:
                with contextlib.suppress(AIWireError):
                    assert type(image.data) is bytes
        assert type(images.text) is str, images.text
        assert type(images.model) is str, images.model
        assert isinstance((images.usage + images.usage).total, int | float)
    elif route == "speak":
        audio = await model.speak("hi", voice="Kore")
        assert type(audio.media_type) is str
        with contextlib.suppress(AIWireError):
            assert type(audio.data) is bytes
        audio.format  # noqa: B018
    else:
        out = await model.transcribe(Audio(b"RIFF", "audio/wav"))
        assert type(out.text) is str, out
        assert type(out.language) is str, out
        assert out.duration is None or isinstance(out.duration, int | float), out
        assert type(out.segments) is list, out
        assert isinstance((out.usage + out.usage).total, int | float)


async def test_fuzz_other_routes(vendor: Vendor) -> None:
    fuzz = Fuzz("test_fuzz_other_routes")
    for seed in seeds(120):
        rng = rng_for(fuzz.test, seed)
        for route, pairs in ROUTE_TARGETS.items():
            name, shape = rng.choice(pairs)
            value = mutate(rng, ROUTES[route][shape])
            body, kind = body_bytes(rng, value)
            provider = vendor.provider(BY_NAME[name])

            async def work(
                route: str = route,
                provider: Provider = provider,
                body: bytes = body,
                kind: str = kind,
            ) -> None:
                vendor.play(body, kind)
                await use_route(route, provider)

            await fuzz.case(seed, lambda r=route, n=name, b=body: f"{r} on {n}: {shown(b)}", work)
    fuzz.check()


# -- error statuses --------------------------------------------------------------------

ERRORS = [
    {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}, "request_id": "r"},
    {"error": {"message": "bad", "type": "invalid_request_error", "param": None, "code": "x"}},
    {"error": {"code": 429, "message": "slow", "status": "RESOURCE_EXHAUSTED", "details": []}},
    [{"error": {"code": 400, "message": "list-wrapped", "status": "INVALID_ARGUMENT"}}],
    {"message": "bedrock style"},
    {"error_code": "REQUEST_LIMIT_EXCEEDED", "message": "slow"},
    {"limit_type": "tokens", "limit": 5, "current": 9, "retry_after": 2},
    {"detail": "fastapi style"},
]
STATUSES = [400, 401, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504, 529, 599, 418]
ODD_HEADERS = [
    "0",
    "-1",
    "nan",
    "inf",
    "1e999",
    "abc",
    "",
    "Wed, 21 Oct 2026 07:28:00 GMT",
    "9" * 400,
]


async def test_fuzz_error_statuses(vendor: Vendor) -> None:
    fuzz = Fuzz("test_fuzz_error_statuses")
    for seed in seeds(200):
        rng = rng_for(fuzz.test, seed)
        target = rng.choice(TARGETS)
        status = rng.choice(STATUSES)
        body, kind = body_bytes(rng, mutate(rng, rng.choice(ERRORS)))
        headers = {
            name: rng.choice(ODD_HEADERS)
            for name in rng.sample(
                ["retry-after", "retry-after-ms", "request-id", "x-amzn-errortype",
                 "x-should-retry", "x-amzn-requestid"], rng.randrange(4)
            )
        }  # fmt: skip
        provider = vendor.provider(target)

        async def work(
            provider: Provider = provider,
            status: int = status,
            body: bytes = body,
            kind: str = kind,
            headers: dict[str, str] = headers,
            stream: bool = rng.random() < 0.4,
        ) -> None:
            vendor.play(body, kind, status, **headers)

            async def call() -> None:
                if stream:
                    async with provider.model("m").stream("hi") as s:
                        await s.final()
                else:
                    await provider.model("m").generate("hi")

            exc = await raised(call)
            if not isinstance(exc, ai.APIError):
                raise AssertionError(f"{status} gave {exc!r}, not an APIError") from exc
            assert exc.status == status
            assert type(exc.message) is str, exc.message
            assert type(exc.kind) is str, exc.kind
            assert type(exc.request_id) is str, exc.request_id
            assert exc.retry_after is None or type(exc.retry_after) is float
            str(exc)

        await fuzz.case(
            seed,
            lambda t=target, s=status, h=headers, b=body: f"{t.name} {s} {h}: {shown(b)}",
            work,
            allowed=(),
        )
    fuzz.check()


# -- 3. requests -----------------------------------------------------------------------

VENDOR_NAMES = ["", "anthropic", "openai", "chat", "gemini", "databricks", "vertex", "bedrock"]
PARSED: list[Any] = []  # parts parsed from every wire's seed replies


def parsed_parts() -> list[Any]:
    if not PARSED:
        canned = Canned()
        for target in TARGETS:
            adapter = target.make(canned).adapter
            for value in SEEDS[target.wire]:
                PARSED.extend(adapter.reply(copy.deepcopy(value)).message.parts)
    return PARSED


def random_part(rng: random.Random, depth: int = 0) -> Any:
    pick = rng.randrange(16)
    vendor = rng.choice(VENDOR_NAMES)
    raw = rng.choice(
        [None, {"type": "text", "text": "raw"}, {"type": "zzz"}, [], "raw", {"x": [1]}]
    )
    if pick == 0:
        return rng.choice(["", "hello", "é😀\u0000", "x" * 5000])
    if pick == 1:
        return Text(rng.choice(["", "words"]), vendor, raw, cache=rng.random() < 0.3)
    if pick == 2:
        return rng.choice([
            Image(b"\x89PNG", "image/png"),
            Image(url="https://i.test/a.png"),
            Image(base64=PNG, media_type="image/png", vendor=vendor, raw=raw),
        ])  # fmt: skip
    if pick == 3:
        return Audio(b"RIFF....", rng.choice(["audio/wav", "audio/L16;rate=24000", "audio/mpeg"]))
    if pick == 4:
        return rng.choice([
            Document(b"%PDF-1.7", "application/pdf", rng.choice([None, "a.pdf"])),
            Document("plain text é".encode(), "text/plain"),
            Document(b"\xff\xfe not utf-8", "text/plain"),
            Document(b"a,b", "text/csv", "t.csv"),
            Document(b"{}", "application/x-unknown"),
        ])  # fmt: skip
    if pick == 5:
        return ToolCall(
            rng.choice(["call_1", "", "x" * 300]),
            rng.choice(["weather", "", "a.b c"]),
            rng.choice([{}, {"city": "Oslo"}, {"n": [1, {"x": None}]}]),
            rng.choice([None, '{"ci']),
            vendor,
            raw,
        )
    if pick == 6:
        content: Any = (
            rng.choice(["", "result"])
            if rng.random() < 0.5 or depth > 1
            else tuple(tool_output(rng) for _ in range(rng.randrange(3)))
        )
        return ToolResult(
            rng.choice(["call_1", "", "other"]), content, rng.random() < 0.3,
            rng.choice([None, "weather", ""]),
        )  # fmt: skip
    if pick == 7:
        return Thinking(rng.choice(["", "hmm"]), vendor, raw)
    if pick == 8:
        return VendorBlock(vendor, raw)
    return rng.choice(parsed_parts())


def tool_output(rng: random.Random) -> Any:
    """What a tool returns: text and images (and the parts apps put there)."""
    return rng.choice(["out", "", Text("t"), Image(b"\x89PNG", "image/png"),
                       Image(url="https://i.test/b.png"), Document(b"%PDF", "application/pdf")])  # fmt: skip


def random_conversation(rng: random.Random) -> list[Message]:
    messages: list[Message] = []
    for _ in range(rng.randrange(1, 5)):
        role = rng.choice(["user", "user", "assistant", "system"])
        parts = tuple(random_part(rng) for _ in range(rng.randrange(0, 4)))
        if role == "system":
            parts = (rng.choice(["be brief", ""]),)
        messages.append(Message(role, parts))  # type: ignore[arg-type]
    return messages


TOOL_SETS: list[list[Any]] = [
    [weather],
    [],
    [{"type": "web_search_20260209", "name": "web_search"}],
    [{"type": "function", "name": "f", "parameters": {}}],
    [{"googleSearch": {}}],
    [{"type": "function", "function": {"name": "f"}}],
]


def random_options(rng: random.Random) -> dict[str, Any]:
    options: dict[str, Any] = {}
    choices: dict[str, Callable[[], Any]] = {
        "system": lambda: rng.choice([None, "", "be kind"]),
        "max_tokens": lambda: rng.choice([None, 0, 1, 100_000]),
        "temperature": lambda: rng.choice([None, 0.0, 1.5]),
        "stop_sequences": lambda: rng.choice([None, [], ["END"]]),
        "effort": lambda: rng.choice([None, "low", "max"]),
        "thinking": lambda: rng.random() < 0.5,
        "tools": lambda: rng.choice(TOOL_SETS),
        "tool_choice": lambda: rng.choice([None, "auto", "none", "required", "weather", {"type": "any"}]),
        "cache": lambda: rng.random() < 0.5,
        "extra": lambda: rng.choice([None, {"metadata": {"user_id": "u"}}, {"stream": None}]),
        "headers": lambda: rng.choice([None, {"x-test": "1"}]),
        "timeout": lambda: rng.choice([None, 5.0]),
    }  # fmt: skip
    for name in rng.sample(sorted(choices), rng.randrange(len(choices))):
        options[name] = choices[name]()
    return options


async def build(
    rng: random.Random,
    model: Any,
    messages: list[Message],
    options: dict[str, Any],
    stream: bool,
    output: Any,
) -> None:
    """Build the request (and a token count's) and encode it, or raise a
    `AIWireError` or a `ValueError` (a setting with no field) before."""
    try:
        req = model.request(messages, output=output, stream=stream, **options)
    except UnicodeError:
        raise
    except AIWireError, ValueError:
        return
    dumps_bytes(req.body)
    if rng.random() < 0.3:
        try:
            count = model.provider.adapter.count_request(
                model._call(messages, model._merged(options), False)
            )
        except UnicodeError:
            raise
        except AIWireError, ValueError:
            return
        dumps_bytes(count.body)


async def test_fuzz_requests() -> None:
    """Every adapter builds a request from any conversation and options, or
    raises a `AIWireError` or a `ValueError` (a setting with no field) first."""
    fuzz = Fuzz("test_fuzz_requests")
    canned = Canned()
    providers = [t.make(canned) for t in TARGETS]
    for seed in seeds(300):
        rng = rng_for(fuzz.test, seed)
        messages = random_conversation(rng)
        options = random_options(rng)
        stream = rng.random() < 0.3
        output = City if rng.random() < 0.2 else None
        shown_input = f"{messages!r} {options!r} stream={stream} output={output}"
        for provider in providers:
            work = functools.partial(
                build, rng, provider.model("m"), messages, options, stream, output
            )
            await fuzz.case(
                seed, lambda p=provider, i=shown_input: f"{p.name}: {i}", work, allowed=()
            )
    for p in providers:
        await p.aclose()
    fuzz.check()


# -- 4. MCP ----------------------------------------------------------------------------

MCP_TOOLS = [
    {"name": "echo", "title": "Echo", "description": "Say it back.",
     "inputSchema": {"$schema": "x", "type": "object", "properties": {"text": {"type": "string"}}}},
    {"name": "files.read", "inputSchema": {"type": "object"}},
]  # fmt: skip
MCP_RESULTS: dict[str, Any] = {
    "initialize": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {"listChanged": True}},
                   "serverInfo": {"name": "fuzz", "version": "1"}, "instructions": "be nice"},
    "tools/list": {"tools": MCP_TOOLS, "nextCursor": "c2"},
    "tools/call": {"content": [
        {"type": "text", "text": "hello"},
        {"type": "image", "mimeType": "image/png", "data": PNG},
        {"type": "audio", "mimeType": "audio/wav", "data": "AAAA"},
        {"type": "resource_link", "uri": "file:///a", "name": "a", "mimeType": "text/plain", "description": "d"},
        {"type": "resource", "resource": {"uri": "file:///b", "text": "body"}},
        {"type": "resource", "resource": {"uri": "file:///c", "mimeType": "image/png", "blob": PNG}},
        {"type": "zzz"}], "structuredContent": {"ok": True}, "isError": False},
    "resources/list": {"resources": [{"uri": "file:///a", "name": "a"}], "nextCursor": "r2"},
    "resources/read": {"contents": [{"uri": "file:///a", "text": "hi"}]},
    "prompts/list": {"prompts": [{"name": "p"}]},
    "prompts/get": {"messages": [
        {"role": "user", "content": {"type": "text", "text": "hi"}},
        {"role": "assistant", "content": [{"type": "text", "text": "yo"}, {"type": "image", "mimeType": "image/png", "data": PNG}]}]},
    "ping": {},
}  # fmt: skip


class MCPServer:
    """A Streamable HTTP MCP server in memory; `play(body)` gives each answer."""

    def __init__(self) -> None:
        self.play: Callable[[dict[str, Any]], tuple[int, str, bytes]] = lambda body: (202, "", b"")

    def transport(self) -> Any:
        from stario import App, Route
        from stario.http.client import AppTransport

        app = App()
        app.add(Route("POST /mcp"), self.post)
        app.add(Route("GET /mcp"), self.get)
        app.add(Route("DELETE /mcp"), self.delete)
        return AppTransport(app, http2=True)

    async def post(self, c: Any, w: Any) -> None:
        body = json_loads(await c.req.body())
        if not isinstance(body, dict) or body.get("id") is None or "method" not in body:
            return w.empty(202)  # a notification, or the client's answer to a server request
        status, kind, data = self.play(body)
        w.headers.set("mcp-session-id", "s-1")
        if kind:
            w.headers.set("content-type", kind)
        w.write_headers(status)
        w.end(data)

    async def get(self, c: Any, w: Any) -> None:
        w.empty(405)

    async def delete(self, c: Any, w: Any) -> None:
        w.empty(200)


def mcp_answer(rng: random.Random, body: dict[str, Any], hostile: bool) -> tuple[int, str, bytes]:
    method, rid = body["method"], body["id"]
    message: Any = {"jsonrpc": "2.0", "id": rid, "result": MCP_RESULTS.get(method, {})}
    if not hostile:
        return 200, "application/json", encode(message)
    pick = rng.randrange(12)
    if pick == 0:
        message = {"jsonrpc": "2.0", "id": rid, "result": junk(rng)}
    elif pick == 1:
        message = {"jsonrpc": "2.0", "id": junk(rng), "result": message["result"]}
    elif pick == 2:
        message = {"jsonrpc": "2.0", "result": message["result"]}  # no id
    elif pick == 3:
        message = [message, message, {"jsonrpc": "2.0", "id": rid, "error": junk(rng)}]
    elif pick == 4:
        message = {"jsonrpc": "2.0", "id": rng.choice([rid, None]), "error": junk(rng)}
    elif pick == 5:
        message = {"jsonrpc": "2.0", "id": rid, "result": "x" * rng.choice([1000, 3_000_000])}
    else:
        message = mutate(rng, message)
    form = rng.randrange(10)
    if form == 0:
        status = rng.choice([400, 401, 404, 405, 500, 503])
        return (
            status,
            rng.choice(["application/json", "text/html", ""]),
            encode(mutate(rng, message)),
        )
    if form == 1:
        return 200, rng.choice(["text/plain", "", "application/xml"]), encode(message)
    if form == 2:
        return 200, "application/json", body_bytes(rng, message)[0]
    if form == 3:
        return 202, "", b""
    if form in (4, 5, 6, 7):  # server-sent events, with requests and notifications first
        events = [b"id: p1\ndata:\n\n"]
        for _ in range(rng.randrange(3)):
            extra = rng.choice([
                {"jsonrpc": "2.0", "method": "notifications/progress", "params": junk(rng)},
                {"jsonrpc": "2.0", "method": "sampling/createMessage", "id": junk(rng)},
                {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
                {"jsonrpc": "2.0", "method": junk(rng), "id": 1},
                junk(rng),
            ])  # fmt: skip
            events.append(b"data: " + encode(extra) + b"\n\n")
        if rng.random() < 0.15:
            events.append(b"event: other\ndata: " + encode(message) + b"\n\n")
        if rng.random() < 0.15:
            events.append(b"data: {not json\n\n")
        if rng.random() < 0.15:
            events.append(b"retry: 5\nid: p9\n\n")  # a closed stream to resume
        elif rng.random() < 0.9:
            events.append(b"id: p2\ndata: " + encode(message) + b"\n\n")
        raw = b"".join(events)
        if rng.random() < 0.1:
            raw = raw[: rng.randrange(len(raw) + 1)]
        if rng.random() < 0.1:
            raw = raw.replace(b"data: ", b"data: \xff", 1)
        return 200, "text/event-stream", raw
    return 200, "application/json", encode(message)


async def use_mcp(rng: random.Random, server: mcp.Server) -> None:
    await server.open()
    assert type(server.info) is dict, server.info
    assert type(server.capabilities) is dict, server.capabilities
    assert server.instructions is None or type(server.instructions) is str
    repr(server)
    what = rng.randrange(8)
    if what == 0:
        for spec in await server.list_tools(refresh=True):
            assert type(spec) is dict, spec
    elif what == 1:
        tools = await server.tools(refresh=True)
        for t in tools:
            assert type(t.name) is str, t
            assert type(t.description) is str, t
            assert type(t.parameters) is dict, t
            send_back(t.parameters)
    elif what == 2:
        result = await server.call("echo", {"text": "hi"})
        assert type(result.text) is str
        assert type(result.content) is str or all(
            type(p) is str or type(p) is Image for p in result.content
        ), result.content
        assert type(result.is_error) is bool
    elif what == 3:
        for item in await server.resources():
            assert type(item) is dict, item
    elif what == 4:
        for item in await server.read_resource("file:///a"):
            assert type(item) is dict, item
    elif what == 5:
        for item in await server.prompts():
            assert type(item) is dict, item
    elif what == 6:
        for message in await server.get_prompt("p", {"a": "b"}):
            assert type(message.text) is str
    else:
        await server.ping()


async def test_fuzz_mcp() -> None:
    fuzz = Fuzz("test_fuzz_mcp")
    fake = MCPServer()
    for seed in seeds(400):
        rng = rng_for(fuzz.test, seed)
        hostile_init = rng.random() < 0.2
        sent: list[Any] = []

        def play(
            body: dict[str, Any],
            rng: random.Random = rng,
            sent: list[Any] = sent,
            hostile_init: bool = hostile_init,
        ) -> Any:
            answer = mcp_answer(rng, body, hostile_init or body["method"] != "initialize")
            sent.append((body["method"], answer))
            return answer

        fake.play = play

        async def work(rng: random.Random = rng) -> None:
            server = mcp.connect("http://mcp.test/mcp", transport=fake.transport(), timeout=5.0)
            try:
                await use_mcp(rng, server)
            finally:
                await server.aclose()

        await fuzz.case(seed, lambda s=sent: shown(s, 3000), work)
    fuzz.check()


# -- batches ---------------------------------------------------------------------------

BATCHES: dict[str, tuple[dict[str, Any], list[Any]]] = {
    "anthropic": (
        {"id": "msgbatch_1", "type": "message_batch", "processing_status": "ended",
         "request_counts": {"processing": 0, "succeeded": 1, "errored": 1, "canceled": 0,
                            "expired": 0},
         "created_at": "2026-12-15T00:00:00Z", "ended_at": "2026-12-15T01:00:00Z",
         "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"},
        [{"custom_id": "a", "result": {"type": "succeeded", "message": SEEDS["anthropic"][2]}},
         {"custom_id": "b", "result": {"type": "errored", "error": {
             "type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}}},
         {"custom_id": "c", "result": {"type": "expired"}}],
    ),
    "openai": (
        {"id": "batch_1", "object": "batch", "status": "completed", "output_file_id": "file-1",
         "request_counts": {"total": 2, "completed": 1, "failed": 1},
         "created_at": 1, "completed_at": 2},
        [{"id": "r1", "custom_id": "a", "response": {"status_code": 200,
                                                      "body": SEEDS["openai"][2]}, "error": None},
         {"id": "r2", "custom_id": "b", "response": None,
          "error": {"code": "batch_expired", "message": "late"}}],
    ),
    "gemini": (
        {"name": "batches/1", "done": True, "metadata": {
            "state": "BATCH_STATE_SUCCEEDED", "batchStats": {"requestCount": "2"},
            "output": {"responsesFile": "files/out-1"}}},
        [{"key": "a", "response": SEEDS["gemini"][2]},
         {"key": "b", "error": {"code": 400, "message": "bad"}}],
    ),
}  # fmt: skip


def jsonl(rng: random.Random, lines: list[Any]) -> bytes:
    lines = mutate(rng, lines) if rng.random() < 0.7 else list(lines)
    if not isinstance(lines, list):
        lines = [lines]
    out = [encode(line) for line in lines]
    if rng.random() < 0.15:
        out.insert(
            rng.randrange(len(out) + 1), rng.choice([b"{not json", b"\xff\xfe", b"[" * 3000])
        )
    return b"\n".join(out) + b"\n"


async def use_batch(rng: random.Random, provider: Provider) -> None:
    batch = await provider.batches.get("b1")
    assert type(batch.id) is str, batch.id
    assert type(batch.state_raw) is str, batch.state_raw
    output = City if rng.random() < 0.3 else None
    async for result in provider.batches.results(batch, output=output):
        assert type(result.key) is str, result.key
        assert result.outcome in ("succeeded", "errored", "cancelled", "expired"), result
        if result.reply is not None:
            use_reply(result.reply)
        assert result.error is None or isinstance(result.error, ai.APIError | ai.OutputError)


async def test_fuzz_batches(vendor: Vendor) -> None:
    fuzz = Fuzz("test_fuzz_batches")
    canned = vendor.canned
    for seed in seeds(100):
        rng = rng_for(fuzz.test, seed)
        name = rng.choice(sorted(BATCHES))
        batch, lines = BATCHES[name]
        mutated = mutate(rng, batch) if rng.random() < 0.4 else batch
        body, kind = (
            body_bytes(rng, mutated)
            if rng.random() < 0.3
            else (encode(mutated), "application/json")
        )
        results = jsonl(rng, lines)
        provider = vendor.provider(BY_NAME[name])

        async def work(
            body: bytes = body, kind: str = kind, results: bytes = results,
            provider: Provider = provider, rng: random.Random = rng,
        ) -> None:  # fmt: skip
            canned.answers.clear()
            canned.add(raw(body, kind), raw(results, "application/jsonl"))
            await use_batch(rng, provider)

        await fuzz.case(
            seed, lambda n=name, b=body, r=results: f"{n}: {shown(b)} / {shown(r)}", work
        )
    canned.answers.clear()
    fuzz.check()


async def test_batches_of_another_shape_raise_aiwire_error(canned: Canned) -> None:
    """Was: TypeError from `sum` of string counts (Anthropic), KeyError for an
    upload answer with no `id` (OpenAI), AttributeError for a result line
    whose `message` is a list, JSONDecodeError for a line that is not JSON."""
    batch, _ = BATCHES["anthropic"]
    counts = {**batch["request_counts"], "succeeded": "1"}
    canned.add(
        {**batch, "request_counts": counts},
        batch,
        raw(b'{"custom_id": "a", "result": {"type": "succeeded", "message": []}}\n'),
        batch,
        raw(b"{not json\n"),
    )
    async with _anthropic(canned) as p:
        with pytest.raises(AIWireError, match="TypeError"):
            await p.batches.get("b1")
        for _ in range(2):
            current = await p.batches.get("b1")
            with pytest.raises(AIWireError, match="not in the shape"):
                await anext(aiter(p.batches.results(current)))
    canned.add({"object": "file"})
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(AIWireError, match="KeyError"):
            await p.model("m").batch({"a": "hi"})


# -- regressions: one test for each bug the fuzz found ----------------------------------


def raw(body: bytes | str, kind: str = "application/json", status: int = 200) -> Answer:
    data = body.encode() if isinstance(body, str) else body
    return Answer(status, raw=data, headers={"content-type": kind})


def sse_raw(*events: Any) -> Answer:
    text = "".join(
        (f"event: {name}\n" if name else "")
        + f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n"
        for name, data in events
    )
    return raw(text, "text/event-stream")


MESSAGE_START = ("message_start", {"type": "message_start", "message": {
    "id": "m", "type": "message", "role": "assistant", "model": "c", "content": [],
    "stop_reason": None, "usage": {"input_tokens": 1, "output_tokens": 0}}})  # fmt: skip


async def test_a_reply_of_another_shape_raises_aiwire_error(canned: Canned) -> None:
    """Was: KeyError ('id', anthropic.py `block["id"]`), AttributeError
    (`data.get` on a list), TypeError (an unhashable stop reason)."""
    canned.add(
        {"content": [{"type": "tool_use", "name": "f", "input": {}}], "stop_reason": "tool_use"},
        raw("[]"),
        {"content": "text", "stop_reason": ["end_turn"]},
    )
    async with _anthropic(canned) as p:
        for _ in range(3):
            with pytest.raises(AIWireError, match="not in the shape its API documents") as info:
                await p.model("c").generate("hi")
            assert isinstance(info.value.__cause__, LookupError | AttributeError | TypeError)
            assert not isinstance(info.value, ai.APIError)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"<html><body><h1>502 Bad Gateway</h1></body></html>",
        b'{"id": "m", "content": [',
        b'{"id": "\xff\xfe"}',
        b"[" * 100_000 + b"]" * 100_000,
        b'{"n": ' + b"1" * 5000 + b"}",
    ],
)
async def test_a_body_that_is_not_json_raises_aiwire_error(canned: Canned, body: bytes) -> None:
    """Was: JSONDecodeError, UnicodeDecodeError, RecursionError and the int
    digit limit's ValueError from `response.json()`, for every call."""
    canned.add(raw(body), raw(body, "text/html"), raw(body), raw(body))
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("m")
        with pytest.raises(AIWireError, match="not in the shape"):
            await model.generate("hi")
        with pytest.raises(AIWireError, match="not in the shape"):
            await model.count_tokens("hi")
        with pytest.raises(AIWireError, match="not in the shape"):
            await model.embed(["a"])
        with pytest.raises(AIWireError, match="not in the shape"):
            await p.models()


async def test_a_field_of_the_wrong_type_raises_at_once(canned: Canned) -> None:
    """Was: a `Reply` whose tool call name was a dict, whose Gemini arguments
    were a list, or whose usage was a list: `reply.text`, `run`'s usage sum or
    the next request failed later with TypeError."""
    canned.add(
        {"status": "completed", "output": [
            {"type": "function_call", "call_id": "c", "name": {"value": "f"}, "arguments": "{}"}]},
        {"status": "completed", "output": [], "usage": {"input_tokens": [1]}},
        {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": ["no"]}]}]},
    )  # fmt: skip
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        for what in ("a tool call id or name is a dict", "usage.input is a list", "expected str"):
            with pytest.raises(AIWireError, match=what):
                await p.model("m").generate("hi")
    canned.add({"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "f", "args": [1]}}]}, "finishReason": "STOP"}]})  # fmt: skip
    async with ai.gemini("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(AIWireError, match="tool call arguments is a list"):
            await p.model("m").run("hi", tools=[weather])


@pytest.mark.parametrize(
    "event",
    [
        ("content_block_delta", '{"type": "content_block_delta", "ind'),  # not JSON
        ("content_block_delta", {"type": "content_block_delta", "index": 7,
                                 "delta": {"type": "text_delta", "text": "x"}}),  # never started
        ("content_block_delta", [1, 2]),  # not an object
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
    ],
)  # fmt: skip
async def test_a_stream_event_of_another_shape_raises_aiwire_error(
    canned: Canned, event: Any
) -> None:
    """Was: JSONDecodeError from a `data:` line, KeyError for a delta of an
    index that never started, AttributeError for data that is no object, and
    a `TextDelta` whose text was a list reached the app."""
    bad_text = ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                        "delta": {"type": "text_delta", "text": ["no"]}})  # fmt: skip
    canned.add(sse_raw(MESSAGE_START, event, bad_text, ("message_stop", {"type": "message_stop"})))
    async with _anthropic(canned) as p:
        with pytest.raises(AIWireError, match="not in the shape"):
            await read_events(p)


async def read_events(p: Provider) -> None:
    async with p.model("c").stream("hi") as s:
        async for e in s:
            assert type(e) is not TextDelta or type(e.text) is str


async def test_openai_tool_call_delta_with_no_index_raises(canned: Canned) -> None:
    """Was: `ToolCallDelta(index=None)` reached the app, and `finish` failed on
    `sorted` of mixed keys (TypeError)."""
    item = {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}
    canned.add(sse_raw(
        ("response.output_item.added", {"type": "response.output_item.added", "output_index": None, "item": item}),
    ))  # fmt: skip
    p = ai.openai("k", transport=canned.transport, max_retries=0)
    async with p, p.model("m").stream("hi") as s:
        with pytest.raises(AIWireError, match="tool call index is a NoneType"):
            await s.final()


async def test_bedrock_frames_of_another_shape_raise_aiwire_error(canned: Canned) -> None:
    """Was: IndexError and UnicodeDecodeError from `_headers` (header bytes
    that do not parse, under good CRCs), JSONDecodeError for a payload that is
    not JSON, binascii.Error for `bytes` that are not base64, TypeError for a
    payload that is a number."""
    event = [(":message-type", 7, string("event")), (":event-type", 7, string("chunk"))]
    frames = [
        _headers_frame(b"\x05ab"),  # a name cut short
        _headers_frame(b"\x02\xff\xfe\x07\x00\x01x"),  # a name that is not UTF-8
        frame(event, b"not json"),
        frame(event, b"42"),
        frame(event, json.dumps({"bytes": "@@@"}).encode()),
        frame(event, json.dumps({"bytes": base64.b64encode(b"[1]").decode()}).encode()),
    ]
    for f in frames:
        canned.add(Answer(raw=f, headers={"content-type": "application/vnd.amazon.eventstream"}))
    async with ai.bedrock("us-east-1", api_key="k", transport=canned.transport, max_retries=0) as p:
        for _ in frames:
            async with p.model("m").stream("hi") as s:
                with pytest.raises(AIWireError):
                    await s.final()


def _headers_frame(head: bytes) -> bytes:
    prelude = struct.pack(">II", 12 + len(head) + 4, len(head))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + head
    return message + struct.pack(">I", zlib.crc32(message))


async def test_other_routes_of_another_shape_raise_aiwire_error(canned: Canned) -> None:
    """Was: TypeError from `int({})` (count_tokens), ValueError from
    `array.frombytes` (base64 floats of a length that is no multiple of 4),
    AttributeError from Vertex's model name, TypeError from an unhashable
    page cursor in `Provider.models`."""
    canned.add(
        {"input_tokens": {"n": 1}},
        {"data": [{"index": 0, "embedding": base64.b64encode(b"abc").decode()}]},
        {"data": [{"id": "a"}], "has_more": True, "last_id": ["x"]},
    )
    async with _anthropic(canned) as p:
        with pytest.raises(AIWireError, match="TypeError"):
            await p.model("c").count_tokens("hi")
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(AIWireError, match="ValueError"):
            await p.model("e").embed(["a"])
    async with _anthropic(canned) as p:
        with pytest.raises(AIWireError, match="a page cursor is a list"):
            await p.models()
    canned.add({"publisherModels": [{"name": {"x": 1}}]})
    async with ai.vertex(
        "p", "us-east5", token="t", transport=canned.transport, max_retries=0
    ) as p:
        with pytest.raises(AIWireError, match="AttributeError"):
            await p.models()


async def test_an_error_body_nested_too_deep_still_gives_the_api_error(canned: Canned) -> None:
    """Was: RecursionError from the JSON of a failed stream's body."""
    deep_body = b"[" * 100_000 + b"]" * 100_000
    canned.add(raw(deep_body, status=503), raw(deep_body, status=503))
    async with _anthropic(canned) as p:
        with pytest.raises(ai.OverloadedError):
            await p.model("c").generate("hi")
        with pytest.raises(ai.OverloadedError):
            async with p.model("c").stream("hi") as s:
                await s.final()


async def test_extract_raises_when_the_model_stops_for_tools(canned: Canned) -> None:
    """Was: `extract` returned None (not a `City`) when the reply asked for tools."""
    canned.add({"content": [{"type": "tool_use", "id": "t", "name": "weather", "input": {}}],
                "stop_reason": "tool_use"})  # fmt: skip
    async with _anthropic(canned) as p:
        with pytest.raises(ai.OutputError, match="'tool_calls', not an answer") as info:
            await p.model("c").extract(City, "a city", tools=[weather])
    assert info.value.reply is not None
    assert info.value.reply.stop == "tool_calls"


@pytest.mark.parametrize("depth", [1_000, 10_000, 100_000])
async def test_an_answer_nested_too_deep_is_an_output_error(canned: Canned, depth: int) -> None:
    """Was: RecursionError from parsing the answer's text as JSON, and (where the
    parser's stack is deep enough, as on CPython 3.14.2) from building the
    error's repr of the parsed value."""
    text = "[" * depth + "]" * depth
    canned.add({"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"})
    async with _anthropic(canned) as p:
        with pytest.raises(ai.OutputError) as info:
            await p.model("c").extract(City, "a city")
    assert len(str(info.value)) < 400


def test_a_deep_value_in_a_load_error_is_shown_short() -> None:
    """The error shows a few levels of a bad value, never the whole of it."""
    from stario_aiwire._schema import loader_of

    deep: list = []
    for _ in range(50_000):
        deep = [deep]
    with pytest.raises(ai.OutputError, match=r"expected an object for City, got \[\[\[") as info:
        loader_of(City)(deep)
    assert len(str(info.value)) < 120


async def test_base64_that_does_not_decode_is_a_aiwire_error(canned: Canned) -> None:
    """Was: binascii.Error when the app read `image.data`."""
    canned.add({"data": [{"b64_json": "abc"}]})
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        images = await p.model("i").image("a cat")
    with pytest.raises(AIWireError, match="base64 does not decode"):
        images.image.data  # noqa: B018


def test_requests_raise_documented_errors_for_parts_a_wire_cannot_carry() -> None:
    """Was: UnicodeDecodeError for a text Document that is not UTF-8
    (Anthropic), TypeError for a tool call in a user turn (OpenAI, Chat) and
    a document in an assistant turn (OpenAI)."""
    canned = Canned()
    claude = _anthropic(canned).model("c")
    with pytest.raises(ValueError, match="UTF-8 text") as info:
        claude.request([Message("user", (Document(b"\xff\xfe", "text/plain"),))])
    assert not isinstance(info.value, UnicodeError)
    call_in_user = [Message("user", (ToolCall("c", "f", {}),))]
    doc_in_assistant = [Message("assistant", (Document(b"%PDF", "application/pdf"),))]
    responses = ai.openai("k", transport=canned.transport).model("m")
    chat = ai.openai("k", api="chat", transport=canned.transport).model("m")
    with pytest.raises(ai.UnsupportedError, match="tool call in a user turn"):
        responses.request(call_in_user)
    with pytest.raises(ai.UnsupportedError, match="document in an assistant turn"):
        responses.request(doc_in_assistant)
    with pytest.raises(ai.UnsupportedError, match="tool call in a user message"):
        chat.request(call_in_user)


async def test_gemini_run_with_a_nameless_call_reaches_the_vendor(canned: Canned) -> None:
    """Was: `run` raised ValueError ("Gemini needs the tool's name") on its
    second step when Gemini sent a functionCall with no name; the result now
    goes back with the name the call had ("") and the vendor answers."""
    canned.add(
        {"candidates": [{"content": {"parts": [{"functionCall": {"id": "c1", "args": {}}}]},
                         "finishReason": "STOP"}]},
        {"candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}]},
    )  # fmt: skip
    async with ai.gemini("k", transport=canned.transport, max_retries=0) as p:
        run = await p.model("g").run("hi", tools=[weather])
    assert run.text == "done"
    sent = canned.last.body["contents"][-1]["parts"][0]["functionResponse"]
    assert sent["name"] == ""
    assert "no tool named" in sent["response"]["error"]


async def test_mcp_answers_of_another_shape() -> None:
    """Was: AttributeError in `tools()` for a tool list item that is no
    object, JSONDecodeError for an `application/json` answer that is not
    JSON, TypeError for an unhashable `nextCursor`, AttributeError in
    `get_prompt` and `_part` for messages and resources that are no objects,
    ValueError for a content block holding NaN, RecursionError for a nested
    batch, TypeError for a tool result whose `content` is a number, and a
    `serverInfo` that is no object broke `repr(server)`."""
    answers: dict[str, bytes] = {
        "initialize": encode({"protocolVersion": "2025-11-25", "serverInfo": ["x"],
                              "capabilities": "all", "instructions": 5}),
        "tools/list": encode({"tools": ["echo", {"name": "ok"}], "nextCursor": {"c": 1}}),
        "prompts/get": encode({"messages": ["hi", {"role": "user", "content": {"type": "text", "text": "yo"}}]}),
        "tools/call": encode({"content": [{"type": "resource", "resource": "file:///a"},
                                          {"type": "image", "mimeType": ["x"], "data": 5}]}),
        "ping": b'{"jsonrpc": "2.0", "id": 2, "result": {',
    }  # fmt: skip
    server_app = MCPServer()

    def play(body: dict[str, Any]) -> tuple[int, str, bytes]:
        method, rid = body["method"], body["id"]
        if method == "resources/list":  # the answer inside 5000 nested batches
            message = encode({"jsonrpc": "2.0", "id": rid, "result": {}})
            return 200, "application/json", b"[" * 5000 + message + b"]" * 5000
        data = answers[method]
        if method == "ping":
            return 200, "application/json", data
        return (
            200,
            "application/json",
            b'{"jsonrpc": "2.0", "id": %d, "result": ' % rid + data + b"}",
        )

    server_app.play = play
    async with mcp.connect("http://mcp.test/mcp", transport=server_app.transport()) as server:
        assert server.info == {}
        assert server.capabilities == {}
        assert server.instructions is None
        repr(server)
        assert [t.name for t in await server.tools()] == ["ok"]
        messages = await server.get_prompt("p")
        assert [m.text for m in messages] == ["yo"]
        result = await server.call("echo")
        assert type(result.text) is str
        answers["tools/call"] = encode({"content": [{"type": "zzz", "x": math.nan}]})
        with pytest.raises(mcp.MCPError, match="not JSON"):  # stario 6.0 rejects NaN
            await server.call("echo")
        answers["tools/call"] = encode({"content": 7, "structuredContent": {"ok": True}})
        assert (await server.call("echo")).text == '{"ok":true}'  # was: TypeError
        with pytest.raises(mcp.MCPError, match="not JSON"):
            await server.ping()
        with pytest.raises(mcp.MCPError, match=r"sent no answer|closed"):
            await server.resources()
