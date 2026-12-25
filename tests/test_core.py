"""The core: requests, option merging, the run loop, middleware, retries, parts."""

import struct
import subprocess
import sys
from dataclasses import dataclass

import pytest

import stario_aiwire as ai
from stario_aiwire import Audio, Image, Request, ToolCall, ToolResult, user
from stario_aiwire.testing import call, error, fake
from tests.conftest import Answer, Canned, sse


@ai.tool
async def find(product: str) -> list[dict]:
    """Find products in the shop."""
    return [{"product": product}]


# -- requests and options -----------------------------------------------------------


async def test_model_and_call_options_merge_deeply() -> None:
    async with fake() as p:
        model = p.model("m", extra={"metadata": {"a": 1}}, headers={"x-team": "a"}, effort="low")
        req = model.request(
            "x", extra={"metadata": {"b": 2}, "service_tier": "auto"}, headers={"x-call": "b"}
        )
    assert req.body["metadata"] == {"a": 1, "b": 2}
    assert req.body["service_tier"] == "auto"
    assert req.headers == {"x-team": "a", "x-call": "b"}
    assert req.body["output_config"] == {"effort": "low"}


async def test_extra_none_is_sent_as_null_and_keys_are_removed_on_the_request() -> None:
    async with fake() as p:
        req = p.model("m").request("x", extra={"top_k": None})
    assert req.body["top_k"] is None  # JSON null: the third state, as in Go
    del req.body["max_tokens"]
    assert "max_tokens" not in req.body


async def test_a_request_is_sent_as_built() -> None:
    p = fake("ok", "streamed")
    async with p:
        model = p.model("fake")
        req = model.request("hi", output=None)
        req.body["metadata"] = {"user_id": "7"}
        assert (await model.generate(req)).text == "ok"
        assert p.requests[0]["metadata"] == {"user_id": "7"}
        with pytest.raises(TypeError, match="carries its options"):
            await model.generate(req, effort="high")
        with pytest.raises(ValueError, match="stream=True"):
            model.stream(req)
        sreq = model.request("hi", stream=True)
        async with model.stream(sreq) as s:
            assert (await s.final()).text == "streamed"


async def test_provider_send_reaches_any_route(canned: Canned) -> None:
    canned.add({"id": "msgbatch_1", "processing_status": "in_progress"})
    async with ai.anthropic("k", transport=canned.transport) as p:
        response = await p.send(Request("POST", "/v1/messages/batches", {"requests": []}))
    assert response.json()["id"] == "msgbatch_1"
    assert canned.last["headers"]["x-api-key"] == "k"


async def test_provider_middleware_and_params(canned: Canned) -> None:
    seen: list[str] = []

    def log(send):
        async def logged(request):
            seen.append(request.path)
            return await send(request)

        return logged

    canned.add({"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"})
    async with ai.anthropic(
        "k", transport=canned.transport, middleware=[log], params={"beta": "true"}
    ) as p:
        await p.model("m").generate("x")
    assert seen == ["/v1/messages"]
    assert canned.last["query"] == "beta=true"


# -- the run loop ----------------------------------------------------------------------


async def test_run_returns_every_reply_and_the_conversation() -> None:
    seen: list[str] = []
    p = fake(
        ("Looking.", call("find", product="milk"), call("find", product="bread")), "Both in stock."
    )
    async with p:
        run = await p.model("fake").run(
            "Milk and bread?", tools=[find], on_step=lambda r: seen.append(r.stop)
        )
    assert isinstance(run, ai.Run)
    assert (run.text, run.stop, run.steps) == ("Both in stock.", "end", 2)
    assert seen == ["tool_calls", "end"]
    assert len(run.messages) == 4
    results = [r for r in run.messages[2].parts if isinstance(r, ToolResult)]
    assert [r.name for r in results] == ["find", "find"]
    assert run.usage.output == sum(r.usage.output for r in run.replies)
    assert run.replies[0].usage.output < run.usage.output  # replies are not changed


async def test_run_stops_at_max_steps_and_required_applies_once() -> None:
    p = fake(call("find", product="x"), call("find", product="y"), "never")
    async with p:
        run = await p.model("fake", tool_choice="required").run("loop", tools=[find], max_steps=2)
    assert (run.stop, run.steps) == ("tool_calls", 2)
    assert p.requests[0]["tool_choice"] == {"type": "any"}
    assert "tool_choice" not in p.requests[1]


async def test_run_with_structured_answer_needs_no_extra_call() -> None:
    @dataclass
    class Count:
        n: int

    p = fake(call("find", product="x"), {"n": 2})
    async with p:
        run = await p.model("fake").run("count", tools=[find], output=Count)
    assert run.output == Count(2)
    assert run.steps == 2
    assert "output_config" in p.requests[0]  # the schema rides on every step


async def test_bad_tool_arguments_become_an_error_result() -> None:
    result = await find.run(ToolCall("1", "find", {}, invalid='{"product": "mi'))
    assert result.is_error
    assert "not valid JSON" in str(result.content)


async def test_output_errors_carry_the_reply() -> None:
    @dataclass
    class Item:
        name: str

    p = fake("not json", {"wrong": 1})
    async with p:
        model = p.model("fake")
        with pytest.raises(ai.OutputError, match="not JSON") as caught:
            await model.extract(Item, "x")
        assert caught.value.reply is not None
        with pytest.raises(ai.OutputError, match="name: missing"):
            await model.extract(Item, "x")


async def test_fake_errors_functions_counts_and_models() -> None:
    p = fake(error(400, "bad"), lambda body: f"you said {body['messages'][-1]['content']}")
    async with p:
        model = p.model("fake")
        with pytest.raises(ai.BadRequestError, match="bad"):
            await model.generate("x")
        assert (await model.generate("hello")).text == "you said hello"
        assert (await model.count_tokens("x" * 40)).tokens > 0
        assert [m.id for m in await p.models()] == ["fake"]


# -- retries --------------------------------------------------------------------------


async def test_retries_obey_retry_after_then_succeed(canned: Canned) -> None:
    ok = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
    canned.add(
        Answer(status=529, json={"error": {"message": "busy"}}, headers={"retry-after-ms": "10"}),
        Answer(status=500, json={"error": {"message": "oops"}}, headers={"retry-after": "0"}),
        Answer(json=ok),
    )
    async with ai.anthropic("k", transport=canned.transport, max_retries=2) as p:
        assert (await p.model("m").generate("x")).text == "ok"
    assert len(canned.requests) == 3


async def test_no_retry_on_client_errors_long_waits_or_when_told(canned: Canned) -> None:
    canned.add(
        Answer(status=400, json={"error": {"message": "no"}}),
        Answer(status=500, json={"error": {"message": "x"}}, headers={"x-should-retry": "false"}),
        Answer(status=429, json={"error": {"message": "wait"}}, headers={"retry-after": "120"}),
        Answer(status=502, raw=b"Bad gateway"),
    )
    async with ai.anthropic("k", transport=canned.transport, max_retries=3) as p:
        with pytest.raises(ai.BadRequestError):
            await p.model("m").generate("x")
        with pytest.raises(ai.ServerError):
            await p.model("m").generate("x")
        with pytest.raises(ai.RateLimitError):
            await p.model("m").generate("x")
    assert len(canned.requests) == 3
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.ServerError, match="Bad gateway"):
            await p.model("m").generate("x")


async def test_streams_retry_before_the_first_byte(canned: Canned) -> None:
    canned.add(
        Answer(status=429, json={"error": {"message": "slow"}}, headers={"retry-after": "0"}),
        sse(
            ("message_start", {"type": "message_start", "message": {"content": [], "usage": {}}}),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
            ("message_stop", {"type": "message_stop"}),
        ),
    )  # fmt: skip
    async with ai.anthropic("k", transport=canned.transport) as p, p.model("m").stream("x") as s:
        assert (await s.final()).text == "hi"


# -- parts ------------------------------------------------------------------------------


def test_raw_bytes_need_a_media_type_and_base64_is_made_once() -> None:
    with pytest.raises(ValueError, match="media_type"):
        Image(b"\xff\xd8")
    image = Image(b"\xff\xd8jpeg", "image/jpeg")
    first = image.base64()
    assert image.base64() is first  # cached for every turn
    lazy = Image(base64=first, media_type="image/jpeg")
    assert lazy.data == b"\xff\xd8jpeg"
    assert lazy == image
    assert Image.from_url("https://x/a.png").data_url() == "https://x/a.png"


def test_to_wav_wraps_pcm_and_reads_the_rate() -> None:
    pcm = b"\x01\x00\x02\x00" * 5
    wav = Audio(pcm, "audio/L16;codec=pcm;rate=16000", "speech").to_wav()
    assert wav.media_type == "audio/wav"
    assert wav.name == "speech.wav"
    assert wav.data[:4] == b"RIFF"
    assert struct.unpack_from("<I", wav.data, 24)[0] == 16000
    assert wav.data[44:] == pcm
    same = Audio(wav.data, "audio/wav")
    assert same.to_wav() is same
    with pytest.raises(ValueError, match="codec"):
        Audio(b"ID3", "audio/mpeg").to_wav()


def test_file_types_come_from_the_name_or_must_be_given(tmp_path) -> None:
    path = tmp_path / "x.unknownext"
    path.write_bytes(b"?")
    with pytest.raises(ValueError, match="media_type"):
        Image.file(path)
    (tmp_path / "a.mp3").write_bytes(b"ID3")
    assert Audio.file(tmp_path / "a.mp3").format == "mp3"


# -- surface --------------------------------------------------------------------------


def test_connect_and_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    model = ai.connect("openrouter:anthropic/claude-opus-5-5", effort="low")
    assert (model.name, model.owns_provider, model.defaults) == (
        "anthropic/claude-opus-5-5",
        True,
        {"effort": "low"},
    )
    with pytest.raises(ValueError, match="vendor:model"):
        ai.connect("claude-opus-5-5")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ai.AIWireError, match="GROQ_API_KEY"):
        ai.groq()


async def test_providers_share_one_tls_context() -> None:
    a, b = ai.anthropic("k"), ai.gemini("k")
    assert a._transport is not None
    assert b._transport is not None
    assert a._transport is not b._transport
    assert a._transport.tls is b._transport.tls
    await a.aclose()
    await b.aclose()


def test_import_is_lazy_and_light() -> None:
    forbidden = {"stario.http.server", "mimetypes", "random", "wave"}
    if sys.version_info < (3, 15):  # Python 3.15 loads pathlib during imports
        forbidden.add("pathlib")
    code = (
        "import sys, stario_aiwire as m;"
        "assert 'stario.http.client' not in sys.modules;"
        "m.anthropic('k'); m.Image;"
        f"bad = {forbidden!r} & set(sys.modules);"
        "print(sorted(bad) or 'ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stdout + out.stderr


def test_messages() -> None:
    msg = user("a", ai.Text("b", "anthropic"), Image(b"x", "image/png"))
    assert msg.text == "ab"
    assert len(msg.images) == 1
    from stario_aiwire._parts import as_messages

    with pytest.raises(TypeError, match="Message values"):
        as_messages([{"role": "user", "content": "x"}])  # type: ignore[list-item]
