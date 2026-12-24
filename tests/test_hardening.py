"""0.3.0: what the persona reviews asked for in the core.

Unknown options, the usage hook, a partial reply on cancel, the concurrency
limit, middleware per attempt, extract retries, tool-error text, fallback,
the blocking API, pydantic duck typing, setup errors and a clean `dir()`.
"""

import asyncio
from array import array
from dataclasses import dataclass
from typing import Any, ClassVar, cast

import pytest

import stario_aiwire as ai
from stario_aiwire import sync
from stario_aiwire.testing import call, error, fake
from tests.conftest import Answer, Canned


@dataclass
class City:
    name: str
    people: int


# -- unknown options ------------------------------------------------------------------


async def test_a_misspelled_option_raises_with_a_hint() -> None:
    async with fake() as p:
        model = p.model("m")
        with pytest.raises(TypeError, match="'temprature'; did you mean 'temperature'"):
            model.request("x", temprature=0.3)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match=r"top_p.*extra="):
            await model.generate("x", top_p=0.5)  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="max_token"):
            p.model("m", max_token=10)  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            model.with_options(sytem="x")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            await model.run("x", tools=[], efort="low")  # type: ignore[call-arg]
        with pytest.raises(TypeError):
            ai.connect("anthropic:m", settings={"transport": p.client}, max_tokns=3)  # type: ignore[call-arg]
    assert p.requests == []  # nothing was sent


# -- the usage hook -------------------------------------------------------------------


async def test_on_usage_sees_every_reply_stream_and_extract() -> None:
    seen: list[tuple[str, int, int]] = []

    async def meter(model: str, usage: ai.Usage) -> None:
        seen.append((model, usage.input, usage.output))

    p = fake("one", "two", '{"name": "Oslo", "people": 700000}', on_usage=meter)
    async with p:
        model = p.model("fake-1")
        await model.generate("a")
        async with model.stream("b") as s:
            await s.final()
        city = await model.extract(City, "c")
    assert city == City("Oslo", 700000)
    assert len(seen) == 3
    assert all(m == "fake-1" and i > 0 for m, i, _ in seen)


async def test_on_usage_may_be_sync_and_sees_embeddings(canned: Canned) -> None:
    seen: list[ai.Usage] = []
    canned.add(
        {
            "data": [{"index": 0, "embedding": [1.0]}],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        }
    )
    p = ai.openai(
        "k", transport=canned.transport, max_retries=0, on_usage=lambda m, u: seen.append(u)
    )
    async with p:
        await p.model("e").embed(["a"])
    assert [u.input for u in seen] == [3]


# -- a stream left early ----------------------------------------------------------------


async def test_leaving_a_stream_early_keeps_what_arrived() -> None:
    seen: list[ai.Usage] = []
    p = fake(
        "The quick brown fox jumps over the lazy dog.",
        chunk=4,
        on_usage=lambda m, u: seen.append(u),
    )
    async with p, p.model("m").stream("x") as s:
        async for text in s.text():
            assert text == "The "
            break
    reply = s.reply
    assert reply.stop == "cancelled"
    assert reply.text == "The "
    assert reply.message.role == "assistant"
    assert len(seen) == 1  # the tokens were billed: the hook hears of them


async def test_a_cancelled_task_still_leaves_a_reply() -> None:
    p = fake("a b c d e f g h", chunk=2)
    holder: dict[str, Any] = {}
    started = asyncio.Event()

    async def reader() -> None:
        async with p.model("m").stream("x") as s:
            holder["s"] = s
            async for _ in s.text():
                started.set()
                await asyncio.sleep(10)

    async with p:
        task = asyncio.create_task(reader())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert holder["s"].reply.stop == "cancelled"


async def test_a_truncated_stream_keeps_its_reply_on_the_stream(canned: Canned) -> None:
    from tests.conftest import sse

    canned.add(
        sse(
            ("message_start", {"type": "message_start", "message": {
                "id": "m1", "type": "message", "role": "assistant", "model": "c", "content": [],
                "stop_reason": None, "usage": {"input_tokens": 5, "output_tokens": 0},
            }}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": "half"}}),
        )
    )  # fmt: skip
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        async with p.model("c").stream("x") as s:
            with pytest.raises(ai.StreamEndedError):
                await s.final()
        assert s.reply.text == "half"


# -- the concurrency limit and middleware per attempt ---------------------------------


async def test_max_concurrency_holds_calls_and_streams() -> None:
    in_flight = 0
    peak = 0

    def counting(send: Any) -> Any:
        async def run(request: Any) -> Any:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            try:
                return await send(request)
            finally:
                in_flight -= 1

        return run

    p = fake("a", "b", "c", "d", max_concurrency=1, middleware=[counting])
    async with p:
        model = p.model("m")
        await asyncio.gather(*(model.generate(str(i)) for i in range(3)))
        async with model.stream("s") as s:
            assert p.limit is not None
            assert p.limit.locked()
            await s.final()
        assert not p.limit.locked()
    assert peak == 1


async def test_attempt_middleware_runs_once_per_attempt(canned: Canned) -> None:
    outer: list[str] = []
    inner: list[str] = []

    def mark(log: list[str]) -> Any:
        def wrap(send: Any) -> Any:
            async def run(request: Any) -> Any:
                log.append(request.method)
                return await send(request)

            return run

        return wrap

    canned.add(
        Answer(status=529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
               headers={"retry-after": "0"}),
        {"id": "m", "type": "message", "role": "assistant", "model": "c", "stop_reason": "end_turn",
         "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}},
    )  # fmt: skip
    p = ai.anthropic(
        "k",
        transport=canned.transport,
        max_retries=2,
        middleware=[mark(outer)],
        attempt_middleware=[mark(inner)],
    )
    async with p:
        assert (await p.model("c").generate("x")).text == "ok"
    assert outer == ["POST"]
    assert inner == ["POST", "POST"]


# -- extract retries and tool errors -------------------------------------------------


async def test_extract_retries_with_the_error_shown_to_the_model() -> None:
    p = fake('{"name": "Oslo"}', '{"name": "Oslo", "people": 700000}')
    async with p:
        city = await p.model("m").extract(City, "Biggest city in Norway?", retries=1)
        with pytest.raises(ai.OutputError):
            await fake("nope").model("m").extract(City, "x")
    assert city == City("Oslo", 700000)
    second = p.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert "people" in second[2]["content"][0]["text"]


async def test_on_tool_error_decides_what_the_model_reads() -> None:
    @ai.tool
    def charge(amount: int) -> str:
        """Charge the card."""
        raise RuntimeError("db password=hunter2 rejected")

    p = fake(call("charge", amount=5), "sorry")
    async with p:
        run = await p.model("m").run(
            "charge 5", tools=[charge], on_tool_error=lambda c, e: f"{c.name} failed; try later"
        )
    result = run.messages[2].parts[0]
    assert isinstance(result, ai.ToolResult)
    assert result.content == "charge failed; try later"
    assert result.is_error
    assert "hunter2" not in str(p.requests[1])


# -- fallback ---------------------------------------------------------------------------


async def test_fallback_moves_on_for_overload_but_not_for_a_bad_request(canned: Canned) -> None:
    moved: list[str] = []
    busy = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    canned.add(Answer(status=529, json=busy), Answer(status=400, json={"type": "error", "error": {
        "type": "invalid_request_error", "message": "bad"}}))  # fmt: skip
    first = ai.anthropic("k", transport=canned.transport, max_retries=0).model("c")
    second = fake("from the second", "again")
    model = ai.fallback(first, second.model("f"), on_fallback=lambda m, e: moved.append(m.name))
    async with second:
        assert (await model.generate("x")).text == "from the second"
        with pytest.raises(ai.BadRequestError):
            await model.generate("x")
        with pytest.raises(TypeError, match="Request"):
            await model.generate(first.request("x"))  # type: ignore[arg-type]
    assert moved == ["c"]
    await first.provider.aclose()


async def test_fallback_streams_and_runs(canned: Canned) -> None:
    busy = Answer(status=503, json={"error": {"message": "down"}})
    canned.add(busy, busy, busy)
    first = ai.anthropic("k", transport=canned.transport, max_retries=0).model("c")
    second = fake("streamed", call("find", q="x"), "done")

    @ai.tool
    def find(q: str) -> str:
        """Find."""
        return "found"

    model = ai.fallback(first, second.model("f"))
    async with second:
        async with model.stream("x") as s:
            assert (await s.final()).text == "streamed"
        run = await model.run("go", tools=[find])
    assert run.text == "done"
    assert run.steps == 2
    await first.provider.aclose()


# -- the blocking API -------------------------------------------------------------------


def test_sync_model_generates_streams_and_extracts() -> None:
    p = sync.call(lambda: _make_fake("hi", "a b c", '{"name": "Oslo", "people": 1}'))
    model = sync.wrap(p.model("m"))
    assert model.generate("x").text == "hi"
    with model.stream("y") as s:
        assert "".join(s.text()) == "a b c"
    assert s.reply.stop == "end"
    assert model.extract(City, "z") == City("Oslo", 1)
    with pytest.raises(TypeError):
        model.generate("x", temprature=1)  # type: ignore[call-arg]
    sync.call(p.aclose())


async def _make_fake(*script: Any) -> Any:
    return fake(*script)


# -- schemas, errors, the namespace ----------------------------------------------------


class FakePydantic:
    """Duck-typed like a pydantic model; pydantic itself is not needed."""

    fields: ClassVar[dict[str, Any]] = {}

    def __init__(self, **data: Any) -> None:
        self.data = data

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "title": "FakePydantic",
            "type": "object",
            "properties": {"name": {"type": "string"}, "tags": {"type": "array", "default": []}},
            "required": ["name"],
        }

    @classmethod
    def model_validate(cls, value: Any) -> "FakePydantic":
        if "name" not in value:
            raise ValueError("name: field required")
        return cls(**value)


async def test_a_pydantic_model_is_made_strict_and_validates() -> None:
    p = fake('{"name": "x", "tags": []}', '{"tags": []}')
    async with p:
        model = p.model("m")
        req = model.request("x", output=FakePydantic)
        schema = req.body["output_config"]["format"]["schema"]
        assert schema["required"] == ["name", "tags"]
        assert schema["additionalProperties"] is False
        assert "default" not in schema["properties"]["tags"]
        value = await model.extract(FakePydantic, "x")
        assert value.data == {"name": "x", "tags": []}
        with pytest.raises(ai.OutputError, match="field required"):
            await model.extract(FakePydantic, "x")


def test_setup_errors_are_aiwire_errors_and_value_errors() -> None:
    assert issubclass(ai.UnsupportedError, ai.AIWireError)
    assert issubclass(ai.UnsupportedError, ValueError)


async def test_unsupported_settings_raise_unsupported_error(canned: Canned) -> None:
    async with ai.anthropic("k", transport=canned.transport) as p:
        with pytest.raises(ai.UnsupportedError):
            await p.model("c").embed(["x"])


def test_dir_lists_only_the_public_names() -> None:
    names = dir(ai)
    assert "connect" in names
    assert "fallback" in names
    assert not [n for n in names if n.startswith("_") and n != "__version__"]
    assert "import_module" not in names
    assert "annotations" not in names


async def test_embed_in_batches_keeps_order_and_sums_usage(canned: Canned) -> None:
    for values in ([1.0], [2.0], [3.0]):
        canned.add({"data": [{"index": 0, "embedding": values}],
                    "usage": {"prompt_tokens": 2, "total_tokens": 2}})  # fmt: skip
    from stario_aiwire.vendors.openai import ResponsesAdapter

    p = ai.Provider(
        ResponsesAdapter(base64_embeddings=False),
        base_url="https://api.openai.com/v1",
        api_key="k",
        transport=canned.transport,
        max_retries=0,
    )
    async with p:
        out = await p.model("e").embed(["a", "b", "c"], batch_size=1, concurrency=1)
    assert out.vectors == [array("f", [1.0]), array("f", [2.0]), array("f", [3.0])]
    assert out.usage.input == 6
    assert len(out.raw) == 3
    assert [r["body"]["input"] for r in canned.requests] == [["a"], ["b"], ["c"]]


async def test_error_items_still_work_with_the_hook() -> None:
    p = fake(error(529), "ok", on_usage=lambda m, u: None, max_retries=0)
    async with p:
        with pytest.raises(ai.OverloadedError):
            await p.model("m").generate("x")
        assert (await p.model("m").generate("x")).text == "ok"


async def test_throttle_spaces_requests_with_a_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from stario_aiwire import _provider

    sleeps: list[float] = []
    now = 100.0

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    fake_asyncio = SimpleNamespace(
        get_running_loop=lambda: SimpleNamespace(time=lambda: now),
        sleep=fake_sleep,
    )
    monkeypatch.setattr(_provider, "asyncio", fake_asyncio)

    async def send(request: Any) -> Any:
        return None

    throttled: Any = ai.throttle(4, per=0.2, burst=2)(send)  # one per 50 ms, two at once
    await asyncio.gather(*(throttled(None) for _ in range(4)))
    assert sleeps == [pytest.approx(0.05), pytest.approx(0.10)]
    with pytest.raises(ValueError, match="requests >= 1"):
        ai.throttle(0)


async def test_a_vendor_tool_dict_sent_to_another_vendor_raises(canned: Canned) -> None:
    claude_search = {"type": "web_search_20260209", "name": "web_search", "max_uses": 3}
    chat_fn = {"type": "function", "function": {"name": "f", "parameters": {}}}
    async with ai.openai("k", transport=canned.transport) as p:
        with pytest.raises(ai.UnsupportedError, match="anthropic API"):
            p.model("m").request("x", tools=[claude_search])
        with pytest.raises(ai.UnsupportedError, match="chat API"):
            p.model("m").request("x", tools=[chat_fn])
        assert p.model("m").request("x", tools=[{"type": "web_search"}]).body["tools"]
    async with ai.gemini("k", transport=canned.transport) as p:
        with pytest.raises(ai.UnsupportedError):
            p.model("m").request("x", tools=[claude_search])
    async with ai.anthropic("k", transport=canned.transport) as p:
        with pytest.raises(ai.UnsupportedError, match="gemini API"):
            p.model("m").request("x", tools=[{"google_search": {}}])
        assert p.model("m").request("x", tools=[claude_search]).body["tools"] == [claude_search]


async def test_embed_batches_raise_the_vendor_error_itself(canned: Canned) -> None:
    canned.add(
        {"data": [{"index": 0, "embedding": [1.0]}]},
        Answer(status=429, json={"error": {"message": "slow down", "type": "rate_limit"}}),
    )
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.RateLimitError):
            await p.model("e").embed(["a", "b"], batch_size=1, concurrency=1)


async def test_a_cancelled_reply_keeps_text_only_and_raw_keeps_all(canned: Canned) -> None:
    from tests.conftest import sse

    canned.add(
        sse(
            ("message_start", {"type": "message_start", "message": {
                "id": "m1", "type": "message", "role": "assistant", "model": "c", "content": [],
                "stop_reason": None, "usage": {"input_tokens": 5, "output_tokens": 0},
            }}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "text_delta", "text": "Let me look."}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {
                "type": "tool_use", "id": "t1", "name": "find", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                     "delta": {"type": "input_json_delta", "partial_json": '{"q": "ab'}}),
        )
    )  # fmt: skip
    p = ai.anthropic("k", transport=canned.transport, max_retries=0)
    async with p, p.model("c").stream("x") as s:
        async for event in s:
            if isinstance(event, ai.ToolCallDelta):
                break
    assert s.reply.stop == "cancelled"
    assert [type(x) for x in s.reply.message.parts] == [ai.Text]
    assert s.reply.text == "Let me look."
    assert s.reply.tool_calls == []
    assert [b["type"] for b in s.reply.raw["content"]] == ["text", "tool_use"]


async def test_stream_usage_names_the_model_when_the_vendor_does_not() -> None:
    seen: list[str] = []
    p = fake("hi", wire="gemini", on_usage=lambda m, u: seen.append(m))
    async with p, p.model("gem-x").stream("x") as s:
        await s.final()
    assert seen in (["gem-x"], [s.reply.model])
    assert seen[0]


def test_sync_works_in_a_forked_child() -> None:
    import subprocess
    import sys

    script = """
import os, signal, warnings
warnings.simplefilter("ignore")
from stario_aiwire import sync
async def hello(): return "ok"
assert sync.call(hello()) == "ok"
pid = os.fork()
if pid == 0:
    signal.alarm(5)
    os._exit(0 if sync.call(hello()) == "ok" else 1)
_, status = os.waitpid(pid, 0)
raise SystemExit(os.waitstatus_to_exitcode(status))
"""
    done = subprocess.run([sys.executable, "-c", script], timeout=30, check=False)
    assert done.returncode == 0


async def test_tokens_per_minute_waits_for_the_window() -> None:
    p = fake("a", "b", tokens_per_minute=5)
    async with p:
        model = p.model("m")
        await model.generate("x")  # the fake reports more than 5 tokens
        assert p._spent_total >= 5
        loop = asyncio.get_running_loop()
        now = loop.time()
        p._spent[0] = (now - 59.85, p._spent[0][1])  # 150 ms left in the window
        await model.generate("y")
        assert 0.05 <= loop.time() - now < 5.0


async def test_fallback_run_lets_each_model_send_its_own_tools(canned: Canned) -> None:
    @ai.tool
    def find(q: str) -> str:
        """Find."""
        return "found"

    claude_search = {"type": "web_search_20260209", "name": "web_search"}
    canned.add(Answer(status=529, json={"type": "error", "error": {"type": "overloaded_error",
                                                                     "message": "busy"}}))  # fmt: skip
    first = ai.anthropic("k", transport=canned.transport, max_retries=0).model(
        "c", tools=[find, claude_search]
    )
    second = fake(call("find", q="x"), "done", wire="openai")
    model = ai.fallback(first, second.model("o", tools=[find, {"type": "web_search"}]))
    async with second:
        run = await model.run("go")
    assert run.text == "done"
    assert canned.requests[0]["body"]["tools"][1] == claude_search
    assert {t.get("type") for t in second.requests[0]["tools"]} == {"function", "web_search"}
    await first.provider.aclose()


def test_a_missing_key_says_where_to_make_one(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ai.AIWireError, match=r"console\.anthropic\.com"):
        ai.anthropic()


async def test_bedrock_takes_plain_aws_keys(canned: Canned) -> None:
    canned.add({"id": "m", "type": "message", "role": "assistant", "model": "c",
                "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1}})  # fmt: skip
    p = ai.bedrock("us-east-1", access_key="AKIDEXAMPLE", secret_key="secret",
                     transport=canned.transport, max_retries=0)  # fmt: skip
    async with p:
        assert (await p.model("anthropic.claude-x").generate("hi")).text == "ok"
    assert canned.last["headers"]["authorization"].startswith(
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"
    )
    with pytest.raises(ai.AIWireError, match="together"):
        ai.bedrock("us-east-1", access_key="AKID")


async def test_a_text_cache_breakpoint_is_portable() -> None:
    manual = ai.Text("A long manual.", cache=True)
    async with fake() as p:
        body = p.model("m").request([ai.user(manual, "Question?")]).body
    assert body["messages"][0]["content"][0] == {
        "type": "text", "text": "A long manual.", "cache_control": {"type": "ephemeral"},
    }  # fmt: skip
    other = ai.openai("k").model("g").request([ai.user(manual, "Q")]).body
    assert "A long manual." in str(other["input"])


class RecordingTracer:
    """Duck-typed like an OpenTelemetry tracer."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []

    def start_span(self, name: str, **kwargs: Any) -> Any:
        record: dict[str, Any] = {"name": name, **kwargs.get("attributes", {})}
        self.spans.append(record)
        tracer = self

        class Span:
            def set_attribute(self, key: str, value: Any) -> None:
                record[key] = value

            def record_exception(self, exc: BaseException) -> None:
                record["exception"] = exc

            def set_status(self, *args: Any) -> None:
                record["status"] = args

            def end(self) -> None:
                record["ended"] = True
                assert tracer

        return Span()


async def test_tracer_spans_follow_the_genai_conventions() -> None:
    tracer = RecordingTracer()
    p = fake("hi", "streamed", error(400), tracer=tracer, max_retries=0)
    async with p:
        model = p.model("m", max_tokens=100)
        await model.generate("x")
        async with model.stream("y") as s:
            await s.final()
        with pytest.raises(ai.BadRequestError):
            await model.generate("z")
    first, second, third = tracer.spans
    assert first["name"] == "chat m"
    assert first["gen_ai.provider.name"] == "fake"
    assert first["gen_ai.request.max_tokens"] == 100
    assert first["gen_ai.usage.input_tokens"] > 0
    assert first["gen_ai.response.finish_reasons"] == ["end_turn"]
    assert second["ended"]
    assert second["gen_ai.usage.input_tokens"] > 0
    assert third["error.type"] == "BadRequestError"
    assert third["ended"]
    assert "hi" not in str(tracer.spans)  # no answer text on a span


async def test_stream_exit_from_another_task_keeps_going() -> None:
    """Leaving a stream while another task is inside its reader must not raise."""
    from types import SimpleNamespace

    from stario_aiwire._provider import Stream

    entered = asyncio.Event()

    async def reader() -> Any:
        entered.set()
        await asyncio.sleep(10)
        yield 1

    events = reader()
    inside = asyncio.create_task(anext(events))
    await entered.wait()
    await Stream._close_events(cast(Any, SimpleNamespace(_events=events)), None)
    inside.cancel()
    with pytest.raises(asyncio.CancelledError):
        await inside


def test_sync_connect_passes_settings_to_the_provider_function() -> None:
    """`settings` are the provider function's keywords: Databricks' `host`,
    `token` and `api` reach it, with the connection settings."""
    vendor = Canned().add({"content": [{"type": "text", "text": "Hi."}], "stop_reason": "end_turn"})
    model = sync.connect(
        "databricks:system.ai.claude-opus-5-5",
        settings={
            "host": "https://adb-1.azuredatabricks.net",
            "token": "dapi-1",
            "api": "anthropic",
            "transport": vendor.transport,
            "max_retries": 0,
        },
        max_tokens=50,
    )
    try:
        assert model.generate("Hi").text == "Hi."
    finally:
        model.close()
    assert vendor.last.path == "/ai-gateway/anthropic/v1/messages"
    assert vendor.last.headers["authorization"] == "Bearer dapi-1"
    assert vendor.last.body["max_tokens"] == 50
