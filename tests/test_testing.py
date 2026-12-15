"""`stario_aiwire.testing`: the scripted fake on every wire, and the canned vendor."""

import asyncio
import subprocess
import sys
from dataclasses import dataclass

import pytest
from stario.json import dumps

import stario_aiwire as ai
from stario_aiwire import Image, Thinking, ToolResult, Usage, VendorBlock
from stario_aiwire.testing import (
    Answer,
    Canned,
    Wire,
    call,
    error,
    fake,
    sse,
    turn,
    vector,
    web_search,
)

WIRES: list[Wire] = ["anthropic", "openai", "chat", "gemini"]
PNG = b"\x89PNG\r\n\x1a\nfake"


@ai.tool
async def weather(city: str) -> str:
    """The weather in a city."""
    return f"cold in {city}"


@dataclass
class City:
    name: str
    people: int


# -- every wire ----------------------------------------------------------------------


@pytest.mark.parametrize("wire", WIRES)
async def test_generate(wire: Wire) -> None:
    async with fake("Hello there, friend!", wire=wire) as p:
        reply = await p.model("fake").generate("Hi")
    assert (reply.text, reply.stop) == ("Hello there, friend!", "end")
    assert reply.usage.output > 0
    assert (
        type(p.adapter).__name__
        == {
            "anthropic": "AnthropicAdapter",
            "openai": "ResponsesAdapter",
            "chat": "ChatAdapter",
            "gemini": "GeminiAdapter",
        }[wire]
    )


@pytest.mark.parametrize("wire", WIRES)
async def test_stream_text_and_events(wire: Wire) -> None:
    async with fake("A long streamed answer.", call("weather", city="Oslo"), wire=wire) as p:
        model = p.model("fake")
        async with model.stream("Hi") as s:
            pieces = [t async for t in s.text()]
        assert len(pieces) > 1
        assert "".join(pieces) == s.reply.text == "A long streamed answer."
        async with model.stream("Weather?", tools=[weather]) as s:
            events = [e async for e in s]
    kinds = {type(e).__name__ for e in events}
    assert "ToolCallDelta" in kinds
    assert s.reply.stop == "tool_calls"
    assert [(c.name, c.arguments) for c in s.reply.tool_calls] == [("weather", {"city": "Oslo"})]


@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("stream", [False, True])
async def test_extract_and_output(wire: Wire, stream: bool) -> None:
    async with fake({"name": "Oslo", "people": 700000}, wire=wire) as p:
        model = p.model("fake")
        if stream:
            async with model.stream("Oslo?", output=City) as s:
                value = (await s.final()).output
        else:
            value = await model.extract(City, "Oslo?")
    assert value == City("Oslo", 700000)


@pytest.mark.parametrize("wire", WIRES)
async def test_run_with_a_tool_loop(wire: Wire) -> None:
    p = fake(call("weather", city="Oslo"), "It is cold in Oslo.", wire=wire)
    async with p:
        run = await p.model("fake").run("Weather?", tools=[weather])
    assert (run.text, run.steps) == ("It is cold in Oslo.", 2)
    results = [r for r in run.messages[2].parts if isinstance(r, ToolResult)]
    assert results[0].content == "cold in Oslo"
    assert "cold in Oslo" in dumps(p.requests[1].body)  # the result went back


@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("stream", [False, True])
async def test_thinking_round_trip(wire: Wire, stream: bool) -> None:
    first = turn(thinking="Let me check.", calls=[call("weather", city="Oslo")], signature="sig-7")
    p = fake(first, "Cold.", wire=wire)
    async with p:
        model = p.model("fake")
        if stream:
            async with model.stream("Weather?", tools=[weather]) as s:
                reply = await s.final()
        else:
            reply = await model.generate("Weather?", tools=[weather])
        assert reply.thinking == "Let me check."
        result = await weather.run(reply.tool_calls[0])
        prompt = [ai.user("Weather?"), reply.message, ai.user(result)]
        await model.generate(prompt, tools=[weather])
    sent = p.last.body
    if wire == "anthropic":
        thought = {"type": "thinking", "thinking": "Let me check.", "signature": "sig-7"}
        assert sent["messages"][1]["content"][0] == thought
    elif wire == "openai":
        assert sent["input"][1]["type"] == "reasoning"
        assert sent["input"][1]["encrypted_content"] == "sig-7"
    elif wire == "gemini":
        model_parts = sent["contents"][1]["parts"]
        assert model_parts[0]["thought"] is True
        assert model_parts[1]["functionCall"]["name"] == "weather"
        assert model_parts[1]["thoughtSignature"] == "sig-7"  # Gemini signs the call
    else:  # Chat Completions sends no reasoning back
        assert "Let me check." not in dumps(sent)
        assert any(isinstance(x, Thinking) for x in reply.message.parts)


async def test_pause_continues_in_run() -> None:
    paused = turn(blocks=[web_search("oslo weather", ["https://met.no"])], stop="pause")
    p = fake(paused, "Cold, says met.no.")
    async with p:
        run = await p.model("fake").run("Weather?")
    assert (run.steps, run.text, run.replies[0].stop) == (2, "Cold, says met.no.", "pause")
    blocks = p.last["messages"][1]["content"]
    assert [b["type"] for b in blocks] == ["server_tool_use", "web_search_tool_result"]
    assert blocks[1]["content"][0]["url"] == "https://met.no"


@pytest.mark.parametrize("wire", ["openai", "chat", "gemini"])
def test_pause_has_no_equivalent(wire: Wire) -> None:
    with pytest.raises(ValueError, match="stop='pause'"):
        fake(turn(stop="pause"), wire=wire)


@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("stream", [False, True])
async def test_refusal_raises_under_output(wire: Wire, stream: bool) -> None:
    async with fake(turn("I won't.", stop="refusal"), wire=wire) as p:
        model = p.model("fake")
        if stream:
            async with model.stream("x", output=City) as s:
                with pytest.raises(ai.RefusalError) as info:
                    await s.final()
        else:
            with pytest.raises(ai.RefusalError) as info:
                await model.generate("x", output=City)
    assert info.value.reply is not None
    assert info.value.reply.stop == "refusal"


@pytest.mark.parametrize("wire", WIRES)
async def test_max_tokens_raises_incomplete(wire: Wire) -> None:
    async with fake(turn('{"name": "Os', stop="max_tokens"), wire=wire) as p:
        with pytest.raises(ai.IncompleteError):
            await p.model("fake").extract(City, "x")


@pytest.mark.parametrize("wire", WIRES)
async def test_usage_numbers(wire: Wire) -> None:
    usage = Usage(input=100, output=40, cache_read=30)
    if wire == "anthropic":
        usage.cache_write = 20
    else:
        usage.reasoning = 10
    async with fake(turn("ok", usage=usage), turn("ok", usage=usage), wire=wire) as p:
        model = p.model("fake")
        assert (await model.generate("x")).usage == usage
        async with model.stream("x") as s:
            assert (await s.final()).usage == usage


@pytest.mark.parametrize("wire", WIRES)
async def test_error_items_raise_the_right_class(wire: Wire) -> None:
    script = [
        error(400, "bad"),
        error(401),
        error(429, "slow down", retry_after=2),
        error(529 if wire == "anthropic" else 503),
        error(500),
    ]
    classes = [
        ai.BadRequestError,
        ai.AuthenticationError,
        ai.RateLimitError,
        ai.OverloadedError,
        ai.ServerError,
    ]
    async with fake(*script, error(429), wire=wire) as p:
        model = p.model("fake")
        for cls in classes:
            with pytest.raises(cls) as info:
                await model.generate("x")
            assert type(info.value) is cls
            assert info.value.kind  # the vendor's word for the status
        with pytest.raises(ai.RateLimitError) as info:
            async with model.stream("x") as s:
                await s.final()


async def test_retry_after_and_empty_script() -> None:
    async with fake(error(429, "slow", retry_after=2)) as p:
        with pytest.raises(ai.RateLimitError) as info:
            await p.model("fake").generate("x")
        assert info.value.retry_after == 2
        with pytest.raises(ai.ServerError, match="script is empty"):
            await p.model("fake").generate("x")


@pytest.mark.parametrize("wire", WIRES)
async def test_requests_are_recorded(wire: Wire) -> None:
    async with fake("one", "two", wire=wire) as p:
        model = p.model("fake-1")
        await model.generate("first")
        async with model.stream("second") as s:
            await s.final()
    assert len(p.requests) == 2
    first, last = p.requests[0], p.last
    assert first.method == "POST"
    assert "first" in dumps(first.body)
    assert "second" in dumps(last.body)
    auth = {"anthropic": "x-api-key", "gemini": "x-goog-api-key"}.get(wire, "authorization")
    assert "test-key" in first.headers[auth]
    path = {
        "anthropic": "/v1/messages",
        "openai": "/v1/responses",
        "chat": "/v1/chat/completions",
        "gemini": "/v1beta/models/fake-1:generateContent",
    }[wire]
    assert first.path == first["path"] == path
    if wire == "gemini":
        assert last.path.endswith(":streamGenerateContent")
        assert last.query == "alt=sse"
    else:
        assert first["model"] == "fake-1"
        assert last["stream"] is True


@pytest.mark.parametrize("wire", WIRES)
async def test_count_tokens_and_models(wire: Wire) -> None:
    async with fake(wire=wire, models=["a", "b"]) as p:
        assert [m.id for m in await p.models()] == ["a", "b"]
        if wire == "chat":
            with pytest.raises(ai.AIWireError, match="token counting"):
                await p.model("a").count_tokens("x" * 40)
        else:
            assert (await p.model("a").count_tokens("x" * 40)).tokens > 0
    assert p.script == type(p.script)()  # neither call took a script item


@pytest.mark.parametrize("wire", WIRES)
async def test_old_items_work_on_every_wire(wire: Wire) -> None:
    script = [
        ("Looking.", call("weather", city="Oslo")),
        lambda r: f"you said {len(r.body) > 0}",
        {"name": "Oslo", "people": 1},
    ]
    async with fake(*script, wire=wire) as p:
        model = p.model("fake")
        run = await model.run("Weather?", tools=[weather])
        assert run.replies[0].text == "Looking."
        assert run.text == "you said True"
        assert await model.extract(City, "x") == City("Oslo", 1)


# -- images and server tools -----------------------------------------------------------


@pytest.mark.parametrize("wire", ["openai", "gemini"])
@pytest.mark.parametrize("stream", [False, True])
async def test_images_in_the_reply(wire: Wire, stream: bool) -> None:
    image = Image(PNG, "image/png")
    async with fake(turn("Here.", images=[image]), wire=wire) as p:
        model = p.model("fake")
        if stream:
            async with model.stream("Draw") as s:
                reply = await s.final()
        else:
            reply = await model.generate("Draw")
    assert reply.text == "Here."
    assert reply.images == [image]


@pytest.mark.parametrize("wire", ["anthropic", "chat"])
def test_images_have_no_place_on_some_wires(wire: Wire) -> None:
    with pytest.raises(ValueError, match="no images"):
        fake(turn(images=[Image(PNG, "image/png")]), wire=wire)


@pytest.mark.parametrize("wire", ["anthropic", "openai", "gemini"])
@pytest.mark.parametrize("stream", [False, True])
async def test_web_search_blocks(wire: Wire, stream: bool) -> None:
    item = turn("Cold.", blocks=[web_search("oslo", ["https://met.no"])])
    async with fake(item, wire=wire) as p:
        model = p.model("fake")
        if stream:
            async with model.stream("x") as s:
                reply = await s.final()
        else:
            reply = await model.generate("x")
    assert reply.text == "Cold."
    if wire == "gemini":
        grounding = reply.raw["candidates"][0]["groundingMetadata"]
        assert grounding["webSearchQueries"] == ["oslo"]
    else:
        blocks = [x.raw for x in reply.message.parts if isinstance(x, VendorBlock)]
        assert "https://met.no" in dumps(blocks)


def test_chat_has_no_blocks() -> None:
    with pytest.raises(ValueError, match="Chat Completions"):
        fake(turn(blocks=[web_search("q")]), wire="chat")


async def test_raw_blocks_and_stop_words_pass_through() -> None:
    redacted = {"type": "redacted_thinking", "data": "abc"}
    async with fake(turn("x", blocks=[redacted], stop="model_context_window_exceeded")) as p:
        reply = await p.model("fake").generate("x")
    block = reply.message.parts[0]
    assert isinstance(block, Thinking)
    assert block.raw == redacted
    assert (reply.stop, reply.stop_raw) == ("max_tokens", "model_context_window_exceeded")


async def test_unknown_wire_and_function_errors() -> None:
    with pytest.raises(ValueError, match="unknown wire"):
        fake(wire="bedrock")  # type: ignore[arg-type]
    async with fake(lambda r: turn(images=[Image(PNG, "image/png")])) as p:
        with pytest.raises(ai.ServerError, match="no images"):
            await p.model("fake").generate("x")


# -- the canned vendor -----------------------------------------------------------------


async def test_canned_records_and_plays() -> None:
    vendor = Canned().add(
        {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"},
        sse(("message_stop", {"type": "message_stop"})),
    )
    vendor.play = lambda r: Answer(404, json={"error": {"message": f"no {r.path}"}})
    async with ai.anthropic("k", transport=vendor.transport, max_retries=0) as p:
        assert (await p.model("m").generate("x")).text == "hi"
        async with p.model("m").stream("x") as s:
            await s.final()
        with pytest.raises(ai.BadRequestError, match="no /v1/messages"):
            await p.model("m").generate("x")
    assert vendor.last.headers["x-api-key"] == "k"
    assert vendor.requests[0]["model"] == vendor.requests[0].body["model"] == "m"
    assert "Received(POST /v1/messages" in repr(vendor.last)


def test_import_stario_aiwire_does_not_load_testing() -> None:
    code = "import sys, stario_aiwire; sys.exit('stario_aiwire.testing' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# -- outside an event loop -------------------------------------------------------------


def test_fake_builds_outside_a_loop_and_runs_through_sync() -> None:
    from stario_aiwire import sync

    p = fake("hi", "streamed answer")
    model = sync.wrap(p.model("fake"))
    assert model.generate("x").text == "hi"
    with model.stream("x") as s:
        assert "".join(s.text()) == "streamed answer"
    sync.call(p.aclose())
    assert len(p.requests) == 2
    assert Canned().requests == []  # no loop needed either


# -- embeddings ------------------------------------------------------------------------


@pytest.mark.parametrize("wire", ["openai", "chat", "gemini"])
async def test_embeddings(wire: Wire) -> None:
    texts = ["one", "two", "three", "four", "five"]
    async with fake(wire=wire) as p:
        model = p.model("embedder")
        result = await model.embed(texts, batch_size=2)
        sized = await model.embed(["one"], dimensions=4)
    assert [list(v) for v in result.vectors] == [vector(t) for t in texts]
    assert list(sized.vectors[0]) == vector("one", 4)
    assert len(p.requests) == 4  # three requests of at most 2 texts, then one
    assert p.script == type(p.script)()
    if wire != "gemini":
        assert result.usage.input > 0
    if wire == "openai":
        assert p.requests[0]["encoding_format"] == "base64"
    if wire == "chat":
        assert "encoding_format" not in p.requests[0]  # floats


async def test_anthropic_has_no_embeddings() -> None:
    async with fake() as p:
        with pytest.raises(ai.AIWireError, match="embeddings"):
            await p.model("fake").embed(["x"])
    assert p.requests == []


# -- batches ---------------------------------------------------------------------------


@pytest.mark.parametrize("wire", WIRES)
async def test_batch_wait_and_results(wire: Wire) -> None:
    script = [{"name": "Oslo", "people": 1}, error(400, "bad item"), "not json"]
    async with fake(*script, wire=wire) as p:
        model = p.model("fake")
        prompts = {"a": "Oslo?", "b": "Bergen?", "c": "Paris?"}
        batch = await model.batch(prompts, output=City)
        assert batch.state == "running"
        assert p.script == type(p.script)()  # every item played at create
        done = await p.batches.wait(batch, poll=0)
        assert done.state == "done"
        results = {r.key: r async for r in p.batches.results(done, output=City)}
    assert sorted(results) == ["a", "b", "c"]
    assert results["a"].outcome == "succeeded"
    assert results["a"].reply is not None
    assert results["a"].reply.output == City("Oslo", 1)
    assert results["b"].outcome == "errored"
    assert results["b"].error is not None
    assert "bad item" in str(results["b"].error)
    assert results["c"].outcome == "succeeded"
    assert isinstance(results["c"].error, ai.OutputError)


@pytest.mark.parametrize("wire", WIRES)
async def test_batch_cancel(wire: Wire) -> None:
    async with fake("one", "two", wire=wire) as p:
        batch = await p.model("fake").batch({"a": "x", "b": "y"})
        cancelled = await p.batches.cancel(batch)
        assert cancelled.state in ("cancelling", "cancelled")
        done = await p.batches.wait(batch, poll=0)
        assert done.state == "cancelled"
        results = [r async for r in p.batches.results(done)]
    assert all(r.outcome == "cancelled" for r in results)
    if wire != "gemini":  # Gemini keeps no results for a cancelled batch
        assert sorted(r.key for r in results) == ["a", "b"]


# -- images, speech and transcripts -------------------------------------------------------

MEDIA_WIRES: list[Wire] = ["openai", "chat", "gemini"]


@pytest.mark.parametrize("wire", MEDIA_WIRES)
async def test_media_calls_get_a_default_with_no_script(wire: Wire) -> None:
    from stario_aiwire.testing import PIXEL

    async with fake(wire=wire) as p:
        images = await p.model("i").image("a cat", n=None if wire == "gemini" else 2)
        assert [i.data for i in images.images] == [PIXEL] * (1 if wire == "gemini" else 2)
        assert images.usage.input > 0
        audio = await p.model("s").speak("hi", voice="alloy")
        assert audio.data
        assert audio.media_type == (
            "audio/mpeg" if wire != "gemini" else "audio/L16;codec=pcm;rate=24000"
        )
        if wire != "gemini":
            text = await p.model("t").transcribe(ai.Audio(b"RIFF", "audio/wav"))
            assert text.text == "fake transcript"
            assert text.usage.output > 0
            detailed = await p.model("t").transcribe(ai.Audio(b"RIFF", "audio/wav"), detailed=True)
            assert detailed.segments[0]["text"] == "fake transcript"


@pytest.mark.parametrize("wire", MEDIA_WIRES)
async def test_media_calls_play_their_script_items(wire: Wire) -> None:
    jpeg = Image(b"\xff\xd8jpeg", "image/jpeg")
    script: list = [[jpeg, Image(PNG, "image/png")], b"ID3voice", "Hello."]
    async with fake(*script, wire=wire) as p:
        images = await p.model("i").image("a cat", images=[Image(PNG, "image/png")])
        assert [i.data for i in images.images] == [jpeg.data, PNG]
        assert images.images[0].media_type == "image/jpeg"
        audio = await p.model("s").speak(
            "hi", voice="alloy", format=None if wire == "gemini" else "wav"
        )
        assert audio.data == b"ID3voice"
        if wire != "gemini":
            assert audio.media_type == "audio/wav"
            assert (await p.model("t").transcribe(ai.Audio(b"RIFF", "audio/wav"))).text == "Hello."
            assert p.last.path == "/v1/audio/transcriptions"
        else:
            assert (await p.model("g").generate("x")).text == "Hello."


async def test_a_media_call_leaves_an_item_of_another_kind() -> None:
    async with fake("For the chat.", error(429, "slow"), wire="openai") as p:
        art = await p.model("i").image("a cat")  # the str is not an image: the default
        assert art.image.media_type == "image/png"
        assert (await p.model("m").generate("x")).text == "For the chat."
        with pytest.raises(ai.RateLimitError):
            await p.model("s").speak("hi", voice="alloy")  # an error plays for any call


async def test_media_items_are_refused_where_the_wire_has_no_route() -> None:
    with pytest.raises(TypeError, match="cannot script bytes"):
        fake(b"voice")  # anthropic
    with pytest.raises(TypeError):
        fake([Image(PNG, "image/png")])


async def test_a_big_request_body_does_not_hang() -> None:
    """Was: an image edit with a 3 MB photo hung until the 600 s call deadline:
    Stario's in-memory HTTP/2 stops a request body over 2 MiB. The Canned
    vendor sends such a body over HTTP/1.1, and a fake gives up after 10 s."""
    photo = Image(b"\x89PNG" + b"x" * 3_000_000, "image/png")
    async with asyncio.timeout(5), fake(wire="openai") as p:
        art = await p.model("i").image("make it blue", images=[photo])
        assert art.image.media_type == "image/png"
        assert len(p.last.body["images"][0]["image_url"]) > 3_000_000
        reply_vendor = fake("seen", wire="anthropic")
        async with reply_vendor:
            reply = await reply_vendor.model("m").generate(ai.user("what is this?", photo))
        assert reply.text == "seen"
    assert p.client.timeout == 10.0


async def test_a_404_is_not_retried() -> None:
    async with asyncio.timeout(5), fake(wire="openai", max_retries=3) as p:
        with pytest.raises(ai.BadRequestError, match="no route"):
            await p.send(ai.Request("POST", "/no/such/route", {}))
    assert len(p.requests) == 1


# -- like: a stand-in for any provider factory --------------------------------------------


async def test_like_stands_in_for_any_factory_and_shares_the_script() -> None:
    seen: list[str] = []
    marks: list[str] = []

    def mark(send):  # a middleware of the app's own
        async def run(request):
            marks.append(request.method)
            return await send(request)

        return run

    async def token() -> str:
        return "dapi-123"

    vendor = fake("one", "two", "three", wire="chat")
    a = vendor.like("https://adb-1.azuredatabricks.net", token=token, api="chat",
                    on_usage=lambda m, u: seen.append(m), middleware=[mark],
                    headers={"x-app": "1"}, timeout=3.0)  # fmt: skip
    b = vendor.like("us-east-1", api_key="ignored", region="x", profile="p", credentials=object())
    c = vendor.like(token="plain")
    async with a, b, c:
        assert (await a.model("m1").generate("x")).text == "one"
        assert vendor.last.headers["authorization"] == "Bearer dapi-123"
        assert vendor.last.headers["x-app"] == "1"
        assert (await b.model("m2").generate("x")).text == "two"
        assert vendor.last.headers["authorization"] == "Bearer test-key"
        assert (await c.model("m3").generate("x")).text == "three"
        assert vendor.last.headers["authorization"] == "Bearer plain"
        vendor.add("four")
        assert (await a.model("m1").generate("x")).text == "four"
    assert len(vendor.requests) == 4
    assert a.requests is vendor.requests
    assert seen == ["m1", "m1"]
    assert marks == ["POST", "POST"]
    assert a.client.timeout == 3.0
    assert isinstance(a, type(vendor))
    await vendor.aclose()


async def test_like_monkeypatched_over_a_module_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    vendor = fake("Hello from the fake.", wire="openai")
    monkeypatch.setattr(ai, "openai", vendor.like)

    async def page() -> str:  # the app's own code
        async with ai.openai(max_retries=2, on_usage=None) as provider:
            return (await provider.model("gpt").generate("hi")).text

    assert await page() == "Hello from the fake."
    assert vendor.last.path == "/v1/responses"
    await vendor.aclose()
