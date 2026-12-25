"""Regression tests for wire bug fixes, DX guards, typed sync, and sub-agents recipe."""

import base64
import inspect
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import pytest
from stario.json import loads

import stario_aiwire as ai
from stario_aiwire import Audio, Text, ToolResult, sync, user
from stario_aiwire._fallback import worth_another
from stario_aiwire.testing import error as fake_error
from stario_aiwire.testing import fake
from tests.conftest import Answer, Canned, sse


@ai.tool
def weather(city: str) -> str:
    """Weather in a city."""
    return f"sunny in {city}"


# -- 1. OpenAI Responses partial stream & stripped cancelled Text ----------------------


async def test_openai_cut_stream_keeps_partial_text_and_thinking(canned: Canned) -> None:
    canned.add(
        sse(
            {"type": "response.created", "response": {"id": "resp_9", "status": "in_progress"}},
            {"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "Plan "},
            {"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "now."},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "Hel"},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "lo"},
        )
    )
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.StreamEndedError) as caught:
            async with p.model("gpt-6.2-sol").stream("x") as s:
                await s.final()
    reply = caught.value.reply
    assert reply is not None
    assert reply.id == "resp_9"
    assert reply.thinking == "Plan now."
    assert reply.text == "Hello"


async def test_openai_cancelled_stream_strips_vendor_raw_from_text(canned: Canned) -> None:
    done_item = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "in_progress",
        "content": [{"type": "output_text", "text": "Part one."}],
    }
    canned.add(
        sse(
            {"type": "response.output_item.done", "output_index": 0, "item": done_item},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "Part two."},
        )
    )
    async with (
        ai.openai("k", transport=canned.transport, max_retries=0) as p,
        p.model("gpt-6.2-sol").stream("x") as s,
    ):
        async for _ in s.text():
            break
    assert s.reply.stop == "cancelled"
    assert s.reply.message.parts == (Text("Part one."), Text("Part two."))
    for part in s.reply.message.parts:
        assert isinstance(part, Text)
        assert part.vendor == ""
        assert part.raw is None
    assert s.reply.raw["output"][0] == done_item


# -- 2. Anthropic multi-chunk signature_delta ------------------------------------------


async def test_anthropic_stream_appends_signature_deltas(canned: Canned) -> None:
    canned.add(
        sse(
            ("message_start", {"type": "message_start", "message": {"id": "m", "content": []}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "thinking_delta", "thinking": "Hmm."}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "signature_delta", "signature": "sig-"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "signature_delta", "signature": "part-2"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ),
        {"id": "m2", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
    )  # fmt: skip
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("claude-opus-5-5")
        async with model.stream("x") as s:
            reply = await s.final()
        assert reply.message.parts[0].raw["signature"] == "sig-part-2"  # type: ignore[union-attr]
        await model.generate([user("x"), reply.message, user("y")])
    assert canned.last.body["messages"][1]["content"][0]["signature"] == "sig-part-2"


# -- 3. count_tokens merges extra into the inner body ----------------------------------


async def test_count_tokens_merges_extra_inside_bedrock_and_gemini_envelopes(
    canned: Canned,
) -> None:
    canned.add({"inputTokens": 7}, {"totalTokens": 9}, {"totalTokens": 11})
    async with ai.bedrock("us-east-1", api_key="k", transport=canned.transport) as p:
        await p.model("global.anthropic.claude-opus-5-5").count_tokens(
            "hi", extra={"temperature": 0.2}
        )
    bedrock_outer = canned.last.body
    assert "temperature" not in bedrock_outer
    bedrock_inner: dict = loads(base64.b64decode(bedrock_outer["input"]["invokeModel"]["body"]))  # type: ignore[assignment]
    assert bedrock_inner["temperature"] == 0.2

    async with ai.gemini("k", transport=canned.transport) as p:
        await p.model("gemini-3-pro").count_tokens(
            "hi", extra={"generationConfig": {"temperature": 0.3}}
        )
    gemini_outer = canned.last.body
    assert "generationConfig" not in gemini_outer
    assert gemini_outer["generateContentRequest"]["generationConfig"] == {"temperature": 0.3}

    async with ai.vertex("proj", "us-central1", token="t", transport=canned.transport) as p:
        await p.model("gemini-3-pro").count_tokens(
            "hi", extra={"generationConfig": {"temperature": 0.4}}
        )
    assert canned.last.body["generationConfig"] == {"temperature": 0.4}


# -- 4. DatabricksChatAdapter audio rejection & tool-only reasoning replay -------------


def test_databricks_chat_rejects_audio_input() -> None:
    p = ai.databricks("https://adb-1.azuredatabricks.net", token="t")
    with pytest.raises(ai.UnsupportedError, match="audio input"):
        p.model("databricks-claude-sonnet-5").request(user("listen", Audio(b"RIFF", "audio/wav")))


async def test_databricks_chat_replays_claude_reasoning_without_text(canned: Canned) -> None:
    reasoning = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Need weather.", "signature": "sig-9"}],
    }
    tool_call = {
        "id": "toolu_1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city": "Oslo"}'},
    }
    canned.add(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": [reasoning],
                        "tool_calls": [tool_call],
                    },
                }
            ]
        },
        {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]},
    )
    async with ai.databricks(
        "https://adb-1.azuredatabricks.net", token="t", transport=canned.transport
    ) as p:
        model = p.model("databricks-claude-opus-5")
        reply = await model.generate("Weather?")
        assert reply.text == ""
        assert reply.thinking == "Need weather."
        await model.generate([user("Weather?"), reply.message, user(ToolResult("toolu_1", "cold"))])
    replayed = canned.last.body["messages"][1]
    assert replayed["role"] == "assistant"
    assert replayed["content"] == [reasoning]
    assert replayed["tool_calls"] == [tool_call]


# -- 5. retrying reads Databricks 429 body retry_after ---------------------------------


async def test_databricks_retrying_reads_body_retry_after(canned: Canned) -> None:
    short = {"type": "rate_limit_exceeded", "limit_type": "qpm", "retry_after": 0}
    long = {"type": "rate_limit_exceeded", "limit_type": "qpm", "retry_after": 120}
    ok = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
    canned.add(Answer(429, json=short), Answer(json=ok), Answer(429, json=long))
    async with ai.databricks(
        "https://adb-1.azuredatabricks.net", token="t", transport=canned.transport, max_retries=2
    ) as p:
        assert (await p.model("m").generate("hi")).text == "ok"
        assert len(canned.requests) == 2
        with pytest.raises(ai.RateLimitError) as caught:
            await p.model("m").generate("hi")
        assert len(canned.requests) == 3  # stopped immediately because retry_after=120 > 60
        assert caught.value.retry_after == 120.0


# -- 6. worth_another rejects client errors with status=None ---------------------------


def test_worth_another_rejects_client_errors_without_status() -> None:
    assert worth_another(ai.BadRequestError("bad", status=None)) is False
    assert worth_another(ai.AuthenticationError("denied", status=None)) is False
    assert worth_another(ai.BadRequestError("timeout", status=408)) is True
    assert worth_another(ai.BadRequestError("conflict", status=409)) is True
    assert worth_another(ai.BadRequestError("bad", status=400)) is False
    assert worth_another(ai.OverloadedError("busy", status=None)) is True
    assert worth_another(ai.APIError("stream", status=None)) is True


# -- 7. _tools.py respects strict=False for nested dataclasses -------------------------


@dataclass
class _Filter:
    city: str
    limit: int = 5


def test_tool_nested_dataclass_follows_strict_flag() -> None:
    @ai.tool
    def search_loose(f: _Filter) -> str:
        """Loose."""
        return f.city

    @ai.tool(strict=True)
    def search_strict(f: _Filter) -> str:
        """Strict."""
        return f.city

    assert search_loose.parameters["properties"]["f"]["required"] == ["city"]
    assert search_strict.parameters["properties"]["f"]["required"] == ["city", "limit"]


# -- 8. anthropic_version= on anthropic() and azure_anthropic() ------------------------


async def test_anthropic_version_parameter_controls_header_and_temperature(canned: Canned) -> None:
    canned.add(
        {"id": "m", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
        {"id": "m", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
    )
    async with ai.anthropic("k", anthropic_version="2023-06-01", transport=canned.transport) as p:
        await p.model("claude-3-5-sonnet").generate("hi", temperature=0.5)
    assert canned.last.headers["anthropic-version"] == "2023-06-01"
    assert canned.last.body["temperature"] == 0.5

    async with ai.azure_anthropic(
        base_url="https://f.test/anthropic",
        api_key="k",
        anthropic_version="2023-06-01",
        transport=canned.transport,
    ) as p:
        await p.model("claude-3-5-sonnet").generate("hi", temperature=0.25)
    assert canned.last.headers["anthropic-version"] == "2023-06-01"
    assert canned.last.body["temperature"] == 0.25


# -- 9. Model / SyncModel ownership guard & with_options -------------------------------


async def test_model_async_with_guards_ownership_and_with_options_does_not_own() -> None:
    p = fake("ok")
    borrowed = p.model("m")
    with pytest.raises(TypeError, match="does not own its Provider"):
        async with borrowed:
            pass
    with pytest.raises(TypeError, match="does not own its Provider"), sync.wrap(borrowed):
        pass

    owned = ai.connect("anthropic:claude-opus-5-5", settings={"api_key": "k"})
    derived = owned.with_options(max_tokens=100)
    assert owned.owns_provider is True
    assert derived.owns_provider is False
    with pytest.raises(TypeError, match="does not own its Provider"):
        async with derived:
            pass
    await owned.aclose()


# -- 10. check_options hints settings= for provider keys -------------------------------


@pytest.mark.parametrize("key", ["api_key", "api", "region", "host", "betas"])
def test_check_options_hints_provider_setting(key: str) -> None:
    with pytest.raises(TypeError, match=r"provider setting.*settings="):
        ai.connect("anthropic:claude-opus-5-5", **{key: "x"})  # type: ignore[call-arg]


# -- 11. tool_choice validation --------------------------------------------------------


def test_tool_choice_validation() -> None:
    p = fake()
    model = p.model("m")
    with pytest.raises(ValueError, match="use 'required'"):
        model.request("hi", tools=[weather], tool_choice="any")
    with pytest.raises(ValueError, match=r"weathr.*did you mean 'weather'"):
        model.request("hi", tools=[weather], tool_choice="weathr")
    # Opaque vendor tool dict skips name check.
    assert model.request("hi", tools=[{"type": "web_search"}], tool_choice="web_search")
    # Empty tools keeps backwards compatibility (tests/test_anthropic.py:146).
    assert model.request("hi", tool_choice="weather").body["tool_choice"] == {
        "type": "tool",
        "name": "weather",
    }


# -- 12. APIError carries model, method, path ------------------------------------------


async def test_api_error_carries_model_method_and_path(canned: Canned) -> None:
    canned.add(
        Answer(400, json={"error": {"type": "invalid_request_error", "message": "bad"}}),
        Answer(400, json={"error": {"type": "invalid_request_error", "message": "bad stream"}}),
    )
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("claude-opus-5-5")
        with pytest.raises(ai.BadRequestError) as info:
            await model.generate("hi")
        err = info.value
        assert (err.model, err.method, err.path) == ("claude-opus-5-5", "POST", "/v1/messages")
        assert "on claude-opus-5-5 (POST /v1/messages)" in str(err)

        with pytest.raises(ai.BadRequestError) as sinfo:
            async with model.stream("hi"):
                pass
        serr = sinfo.value
        assert (serr.model, serr.method, serr.path) == ("claude-opus-5-5", "POST", "/v1/messages")
        assert "on claude-opus-5-5 (POST /v1/messages)" in str(serr)


# -- 13. SyncModel signature parity with Model -----------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "generate",
        "extract",
        "run",
        "stream",
        "batch",
        "count_tokens",
        "embed",
        "image",
        "transcribe",
        "speak",
        "request",
        "with_options",
    ],
)
def test_sync_model_signatures_match_model(name: str) -> None:
    async_params = list(inspect.signature(getattr(ai.Model, name)).parameters.values())
    sync_params = list(inspect.signature(getattr(sync.SyncModel, name)).parameters.values())
    assert [(p.name, p.kind, p.default) for p in sync_params] == [
        (p.name, p.kind, p.default) for p in async_params
    ]


# -- 14. Sub-agents example runs cleanly offline ---------------------------------------


def test_subagents_example_runs_offline() -> None:
    done = subprocess.run(
        [sys.executable, "examples/subagents.py"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "3.60 EUR" in done.stdout
    assert "sub_1" in done.stdout


# -- 15. Review follow-up regressions --------------------------------------------------


async def test_openai_completed_output_beats_delta_synthesis(canned: Canned) -> None:
    authoritative = {
        "type": "message",
        "id": "msg_real",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Hello", "annotations": [{"type": "x"}]}],
    }
    canned.add(
        sse(
            {"type": "response.output_text.delta", "output_index": 0, "delta": "Hel"},
            {"type": "response.output_text.delta", "output_index": 0, "delta": "lo"},
            {
                "type": "response.completed",
                "response": {"id": "resp_c", "status": "completed", "output": [authoritative]},
            },
        )
    )
    async with (
        ai.openai("k", transport=canned.transport, max_retries=0) as p,
        p.model("gpt-6.2-sol").stream("x") as s,
    ):
        reply = await s.final()
    assert reply.raw["output"] == [authoritative]
    assert reply.message.parts[0].raw == authoritative  # type: ignore[union-attr]
    assert reply.message.parts[0].vendor == "openai"  # type: ignore[union-attr]


async def test_openai_cut_stream_synthetic_parts_are_not_vendor_raw(canned: Canned) -> None:
    canned.add(
        sse(
            {"type": "response.reasoning_text.delta", "output_index": 0, "delta": "Raw thought"},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "Partial."},
        )
    )
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.StreamEndedError) as caught:
            async with p.model("gpt-6.2-sol").stream("x") as s:
                await s.final()
    reply = caught.value.reply
    assert reply is not None
    thinking_part, text_part = reply.message.parts
    assert isinstance(thinking_part, ai.Thinking)
    assert thinking_part.text == "Raw thought"
    assert thinking_part.vendor == ""
    assert thinking_part.raw is None
    assert isinstance(text_part, Text)
    assert text_part.text == "Partial."
    assert text_part.vendor == ""
    assert text_part.raw is None
    assert reply.raw["output"][0]["content"] == [{"type": "reasoning_text", "text": "Raw thought"}]


async def test_vertex_anthropic_count_tokens_allows_anthropic_version_override(
    canned: Canned,
) -> None:
    canned.add({"input_tokens": 5})
    async with ai.vertex(
        "proj", "us-east5", publisher="anthropic", token="t", transport=canned.transport
    ) as p:
        await p.model("claude-opus-5-5").count_tokens(
            "hi", extra={"anthropic_version": "vertex-2024-01-01"}
        )
    assert canned.last.body["anthropic_version"] == "vertex-2024-01-01"


async def test_retrying_and_databricks_error_ignore_bool_retry_after(canned: Canned) -> None:
    canned.add(
        Answer(429, json={"type": "rate_limit_exceeded", "retry_after": True}),
        Answer(429, json={"type": "rate_limit_exceeded", "retry_after": False}),
    )
    async with ai.databricks(
        "https://adb-1.azuredatabricks.net", token="t", transport=canned.transport, max_retries=0
    ) as p:
        for _ in range(2):
            with pytest.raises(ai.RateLimitError) as caught:
                await p.model("m").generate("hi")
            assert caught.value.retry_after is None

    ok = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
    canned.add(
        Answer(429, json={"type": "rate_limit_exceeded", "retry_after": True}),
        Answer(json=ok),
    )
    async with ai.databricks(
        "https://adb-1.azuredatabricks.net", token="t", transport=canned.transport, max_retries=1
    ) as p:
        assert (await p.model("m").generate("hi")).text == "ok"


async def test_anthropic_empty_and_initial_signature_deltas(canned: Canned) -> None:
    canned.add(
        sse(
            ("message_start", {"type": "message_start", "message": {"id": "m", "content": []}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "signature_delta", "signature": ""}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ),
        sse(
            ("message_start", {"type": "message_start", "message": {"id": "m2", "content": []}}),
            ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "thinking", "thinking": "",
                                                       "signature": "init-"}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                     "delta": {"type": "signature_delta", "signature": "rest"}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            ("message_stop", {"type": "message_stop"}),
        ),
    )  # fmt: skip
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        async with p.model("claude-opus-5-5").stream("x") as s1:
            r1 = await s1.final()
        async with p.model("claude-opus-5-5").stream("x") as s2:
            r2 = await s2.final()
    assert "signature" not in r1.message.parts[0].raw  # type: ignore[union-attr]
    assert r2.message.parts[0].raw["signature"] == "init-rest"  # type: ignore[union-attr]


async def test_api_error_model_on_bedrock_gemini_and_mid_stream(canned: Canned) -> None:
    canned.add(
        Answer(400, json={"message": "bad bedrock"}),
        Answer(400, json={"error": {"message": "bad gemini", "status": "INVALID_ARGUMENT"}}),
        sse(
            ("message_start", {"type": "message_start", "message": {"id": "m", "content": []}}),
            ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}),
        ),
    )
    async with ai.bedrock("us-east-1", api_key="k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.BadRequestError) as binfo:
            await p.model("global.anthropic.claude-opus-5-5").generate("hi")
    assert binfo.value.model == "global.anthropic.claude-opus-5-5"
    assert binfo.value.method == "POST"
    assert "/invoke" in binfo.value.path

    async with ai.gemini("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.BadRequestError) as ginfo:
            await p.model("gemini-3-pro").generate("hi")
    assert ginfo.value.model == "gemini-3-pro"
    assert ginfo.value.method == "POST"
    assert "gemini-3-pro:generateContent" in ginfo.value.path

    async with (
        ai.anthropic("k", transport=canned.transport, max_retries=0) as p,
        p.model("claude-opus-5-5").stream("hi") as s,
    ):
        with pytest.raises(ai.OverloadedError) as sinfo:
            await s.final()
    assert (sinfo.value.model, sinfo.value.method, sinfo.value.path) == (
        "claude-opus-5-5",
        "POST",
        "/v1/messages",
    )


async def test_tool_choice_vendor_dict_and_count_tokens() -> None:
    p = fake()
    model = p.model("m")
    assert model.request("hi", tools=[{"type": "custom", "name": "any"}], tool_choice="any")
    with pytest.raises(ValueError, match="use 'required'"):
        await model.count_tokens("hi", tools=[weather], tool_choice="any")


async def test_subagents_serializes_cleans_up_and_rejects_unknown_session() -> None:
    import asyncio
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "examples" / "subagents.py"
    spec = importlib.util.spec_from_file_location("subagents_example", path)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["subagents_example"] = mod
    spec.loader.exec_module(mod)

    async with fake(
        fake_error(500, "boom"),
        "recovered",
        "turn 2",
        "turn 3",
    ) as child_vendor:
        agents = mod.SubAgents(child_vendor.model("child"), tools=[])
        sid = await agents.spawn("first")
        with pytest.raises(ai.ServerError, match="boom"):
            await agents.wait(sid)
        assert sid not in agents._tasks
        with pytest.raises(ValueError, match="unknown session"):
            await agents.send("nope", "hi")
        sid2 = await agents.spawn("ok")
        assert await agents.wait(sid2) == "recovered"
        r2, r3 = await asyncio.gather(
            agents.send(sid2, "second"),
            agents.send(sid2, "third"),
        )
        assert {r2, r3} == {"turn 2", "turn 3"}
        saved = ai.loads(agents.saved[sid2])
        assert len(saved) == 6  # 3 user + 3 assistant messages, none lost


# -- 15. Release audit polish (headers, dataclass tool, schema_of, sync.batch, retry) --


def test_headers_normalized_across_model_and_batches() -> None:
    provider = ai.anthropic("k")
    model = provider.model("m", headers={"X-Custom": "1"})
    r1 = model.request("a", headers={"x-custom": "2"})
    r2 = model.request("b", headers={"X-CUSTOM": "2"})
    assert r1.headers == {"x-custom": "2"}
    assert r2.headers == {"x-custom": "2"}
    assert r1.headers == r2.headers


@dataclass
class _ToolReturnItem:
    name: str
    qty: int


async def test_tool_serializes_dataclass_return() -> None:
    @ai.tool
    def lookup(code: str) -> _ToolReturnItem:
        return _ToolReturnItem(name=code, qty=3)

    res = await lookup.run(ai.ToolCall("c1", "lookup", {"code": "bolt"}))
    assert res.is_error is False
    assert res.content == '{"name":"bolt","qty":3}'


def test_schema_of_is_public_and_bare_containers_raise_typeerror() -> None:
    from stario_aiwire._schema import loader_of

    @dataclass
    class _Box:
        x: int

    assert ai.schema_of(_Box)["type"] == "object"
    for bare in (list, set, frozenset, tuple):
        with pytest.raises(TypeError, match="item type"):
            loader_of(bare)


def test_sync_model_batch_delegates() -> None:
    vendor = fake("first", "second")
    model = sync.wrap(vendor.model("fake"))
    batch = model.batch({"k1": "a", "k2": "b"})
    assert batch.id


def test_parse_retry_after_ignores_non_finite_values() -> None:
    from stario_aiwire.vendors._base import parse_retry_after

    for bad in ("nan", "NaN", "inf", "-inf"):
        assert parse_retry_after({"retry-after": bad}) is None
        assert parse_retry_after({"retry-after-ms": bad}) is None


# -- 16. Python 3.14+ and stario 6.0 regressions ---------------------------------------


async def test_stream_timeout_preserves_partial_reply_and_closes_span() -> None:
    from benchmarks.soak_server import build_app
    from stario.http.client import AppTransport

    class _Span:
        def __init__(self) -> None:
            self.attrs: dict[str, Any] = {}
            self.ended = False
            self.status: Any = None

        def set_attribute(self, key: str, value: Any) -> None:
            self.attrs[key] = value

        def set_status(self, status: Any) -> None:
            self.status = status

        def record_exception(self, exc: BaseException) -> None:
            self.attrs["exception"] = type(exc).__name__

        def end(self) -> None:
            self.ended = True

    class _Tracer:
        def __init__(self) -> None:
            self.spans: list[_Span] = []

        def start_span(
            self, name: str, *, attributes: dict[str, Any] | None = None, kind: Any = None
        ) -> _Span:
            span = _Span()
            if attributes:
                span.attrs.update(attributes)
            self.spans.append(span)
            return span

    seen_usage: list[ai.Usage] = []
    tracer = _Tracer()
    transport = AppTransport(build_app(), http2=True)
    async with ai.anthropic(
        "k",
        base_url="https://soak.test",
        transport=transport,
        max_retries=0,
        on_usage=lambda _m, u: seen_usage.append(u),
        tracer=tracer,
    ) as p:
        model = p.model("claude-opus-5-5", max_tokens=100)

        async def drain() -> None:
            async with model.stream(
                "hi", headers={"x-soak-body": "trickle:0.05"}, timeout=0.08
            ) as stream:
                holder.append(stream)
                async for _ in stream:
                    pass

        holder: list[ai.Stream[Any]] = []
        with pytest.raises(TimeoutError):
            await drain()
    await transport.aclose()
    assert holder[0].reply.stop == "cancelled"
    assert len(seen_usage) == 1
    assert len(tracer.spans) == 1
    assert tracer.spans[0].ended is True
    assert tracer.spans[0].attrs["error.type"] == "TimeoutError"


async def test_local_dataclass_works_with_pep649_and_generic_output() -> None:
    @dataclass
    class _LocalItem:
        name: str
        qty: int

    @ai.tool
    def local_tool(item: _LocalItem) -> _LocalItem:
        return item

    assert ai.schema_of(_LocalItem)["type"] == "object"
    res = await local_tool.run(ai.ToolCall("c1", "local_tool", {"item": {"name": "nut", "qty": 4}}))
    assert res.content == '{"name":"nut","qty":4}'

    vendor = fake(
        '{"name": "bolt", "qty": 2}',
        '{"name": "washer", "qty": 8}',
        '{"name": "pin", "qty": 1}',
    )
    async with vendor:
        model = vendor.model("fake")
        extracted: _LocalItem = await model.extract(_LocalItem, "give one")
        reply: ai.Reply[_LocalItem] = await model.generate("give one", output=_LocalItem)
        run: ai.Run[_LocalItem] = await model.run("give one", output=_LocalItem)
    assert extracted == _LocalItem(name="bolt", qty=2)
    assert reply.output == _LocalItem(name="washer", qty=8)
    assert run.output == _LocalItem(name="pin", qty=1)
