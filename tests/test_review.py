"""Regressions for the independent review of 0.2.0, one test per finding."""

from dataclasses import dataclass

import pytest

import stario_aiwire as ai
from stario_aiwire import Audio, Image, Text, assistant, user
from stario_aiwire.testing import call, fake
from tests.conftest import Answer, Canned, sse


@ai.tool
def f(x: int = 1) -> str:
    """F."""
    return "ok"


async def test_a_request_is_an_independent_copy() -> None:
    raw = {"type": "text", "text": "hi"}
    async with fake() as p:
        model = p.model("m", extra={"metadata": {"user_id": "1"}})
        req = model.request([user("a"), assistant(Text("hi", "anthropic", raw)), user("b")])
        req.body["metadata"]["user_id"] = "changed"
        req.body["messages"][1]["content"][0]["cache_control"] = {"type": "ephemeral"}
        assert model.request("x").body["metadata"] == {"user_id": "1"}
        assert model.defaults["extra"] == {"metadata": {"user_id": "1"}}
    assert raw == {"type": "text", "text": "hi"}


async def test_a_paused_turn_is_not_parsed_as_the_answer(canned: Canned) -> None:
    @dataclass
    class Out:
        n: int

    pause = {
        "content": [{"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}],
        "stop_reason": "pause_turn",
    }
    done = {"content": [{"type": "text", "text": '{"n": 3}'}], "stop_reason": "end_turn"}
    canned.add(pause, done)
    async with ai.anthropic("k", transport=canned.transport) as p:
        run = await p.model("m").run("x", output=Out)
    assert run.output == Out(3)
    assert run.steps == 2


async def test_a_named_tool_choice_forces_only_the_first_step() -> None:
    p = fake(call("f"), "done")
    async with p:
        run = await p.model("fake").run("x", tools=[f], tool_choice="f")
    assert run.text == "done"
    assert p.requests[0]["tool_choice"] == {"type": "tool", "name": "f"}
    assert "tool_choice" not in p.requests[1]


async def test_count_tokens_merges_extra(canned: Canned) -> None:
    canned.add({"input_tokens": 1})
    async with ai.anthropic("k", transport=canned.transport) as p:
        await p.model("m", extra={"foo": 1}).count_tokens("hi", extra={"bar": 2})
    assert canned.last["body"]["foo"] == 1
    assert canned.last["body"]["bar"] == 2


async def test_a_chat_stream_rebuilds_the_vendor_shape(canned: Canned) -> None:
    top = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 7,
        "model": "m",
        "system_fingerprint": "fp",
    }
    canned.add(
        sse(
            {**top, "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
            {
                **top,
                "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": "stop"}],
            },
            {**top, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
            done=True,
        )
    )
    async with (
        ai.compatible("http://h.test/v1", transport=canned.transport) as p,
        p.model("m").stream("x") as s,
    ):
        reply = await s.final()
    raw = reply.raw
    assert {k: raw[k] for k in ("id", "object", "created", "model", "system_fingerprint")} == {
        "id": "c1",
        "object": "chat.completion",
        "created": 7,
        "model": "m",
        "system_fingerprint": "fp",
    }
    assert raw["choices"][0]["index"] == 0
    assert raw["choices"][0]["message"]["content"] == "hi"


async def test_gemini_made_up_call_ids_match_between_deltas_and_reply(canned: Canned) -> None:
    canned.add(
        sse(
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"functionCall": {"name": "f", "args": {}}}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            }
        )
    )
    async with ai.gemini("k", transport=canned.transport) as p, p.model("m").stream("x") as s:
        events = [e async for e in s]
    delta = next(e for e in events if type(e) is ai.ToolCallDelta)
    assert delta.id
    assert delta.id == s.reply.tool_calls[0].id


async def test_anthropic_drops_another_vendors_image_in_an_assistant_turn(canned: Canned) -> None:
    async with ai.anthropic("k", transport=canned.transport) as p:
        req = p.model("m").request(
            [
                user("draw"),
                assistant("Here:", Image(b"x", "image/png", vendor="gemini", raw={})),
                user("thanks"),
            ]
        )
    assert req.body["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Here:"}],
    }


async def test_anthropic_stream_citations_start_as_null_and_errors_get_their_class(
    canned: Canned,
) -> None:
    start = ("message_start", {"type": "message_start", "message": {"content": [], "usage": {}}})
    canned.add(
        sse(
            start,
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "", "citations": None}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": {"cited_text": "x"}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
            ("message_stop", {"type": "message_stop"}),
        )
    )  # fmt: skip
    canned.add(
        Answer(
            sse=[
                start,
                (
                    "error",
                    {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
                ),
            ],
            headers={"request-id": "req_x"},
        )
    )
    async with ai.anthropic("k", transport=canned.transport) as p:
        async with p.model("m").stream("x") as s:
            reply = await s.final()
        assert reply.raw["content"][0]["citations"] == [{"cited_text": "x"}]
        with pytest.raises(ai.OverloadedError) as caught:
            async with p.model("m").stream("x") as s:
                await s.final()
    assert caught.value.headers.get("request-id") == "req_x"


async def test_form_values_from_extra(canned: Canned) -> None:
    canned.add({"text": "ok"})
    async with ai.openai("k", transport=canned.transport) as p:
        await p.model("whisper-1").transcribe(
            Audio(b"x", "audio/wav", "a.wav"),
            language="pl",
            extra={
                "language": None,
                "chunking_strategy": {"type": "server_vad"},
                "include": ["logprobs"],
            },
        )
    form = canned.last["body"]
    assert b'name="language"' not in form
    assert b'{"type":"server_vad"}' in form.replace(b": ", b":")
    assert b'name="include"\r\n\r\nlogprobs' in form


# -- spec conformance, December 2026 (OpenAI openapi c03dd13, Gemini v1beta rev
# 20261214, anthropic 2.21.0 types, Databricks Foundation Model API reference) --


async def test_temperature_raises_only_where_the_api_version_removed_it(canned: Canned) -> None:
    """API 2026-10-21 has no `temperature`: Anthropic, Foundry and Databricks send
    that version and raise before a request; Bedrock and Vertex send theirs and
    keep the field."""
    t = canned.transport
    removed = [
        ai.anthropic("k", transport=t),
        ai.azure_anthropic(base_url="https://f.test/anthropic", api_key="k", transport=t),
        ai.databricks("https://adb-1.azuredatabricks.net", token="t", api="anthropic", transport=t),
    ]
    for p in removed:
        assert p.adapter.auth_headers("k")["anthropic-version"] == "2026-10-21"
        with pytest.raises(ai.UnsupportedError, match="temperature"):
            p.model("c").request("x", temperature=0.5)
        assert "temperature" not in p.model("c").request("x").body
    kept = [
        ai.bedrock("us-east-1", api_key="k", transport=t),
        ai.vertex("p", "us-east5", publisher="anthropic", token="t", transport=t),
    ]
    for p in kept:
        assert p.model("c").request("x", temperature=0.5).body["temperature"] == 0.5


async def test_anthropic_thinking_tokens_are_usage_reasoning(canned: Canned) -> None:
    usage = {"input_tokens": 3, "output_tokens": 9, "output_tokens_details": {"thinking_tokens": 7}}
    canned.add(
        {"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn", "usage": usage},
        sse(
            ("message_start", {"type": "message_start", "message": {
                "id": "m", "content": [], "usage": {"input_tokens": 3, "output_tokens": 0}}}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                               "usage": {"output_tokens": 9,
                                         "output_tokens_details": {"thinking_tokens": 5}}}),
            ("message_stop", {"type": "message_stop"}),
        ),
    )  # fmt: skip
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        assert (await p.model("c").generate("x")).usage.reasoning == 7
        async with p.model("c").stream("x") as s:
            reply = await s.final()
    assert reply.usage.reasoning == 5
    assert reply.usage.output == 9


async def test_cache_write_tokens_on_responses_and_chat(canned: Canned) -> None:
    canned.add(
        {"status": "completed", "output": [], "usage": {
            "input_tokens": 10, "output_tokens": 1,
            "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 4}}},
        {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {
            "prompt_tokens": 10, "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 4}}},
    )  # fmt: skip
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        usage = (await p.model("m").generate("x")).usage
    assert (usage.input, usage.cache_read, usage.cache_write) == (10, 2, 4)
    async with ai.openai("k", api="chat", transport=canned.transport, max_retries=0) as p:
        usage = (await p.model("m").generate("x")).usage
    assert (usage.input, usage.cache_read, usage.cache_write) == (10, 2, 4)


async def test_input_images_carry_detail_auto_for_input_tokens(canned: Canned) -> None:
    canned.add({"input_tokens": 9})
    async with ai.openai("k", transport=canned.transport, max_retries=0) as p:
        await p.model("m").count_tokens(user(Image(b"img", "image/png")))
    assert canned.last.path.endswith("/responses/input_tokens")
    part = canned.last.body["input"][0]["content"][0]
    assert part["detail"] == "auto"


async def test_gemini_levels_are_upper_case_and_max_has_none(canned: Canned) -> None:
    t = canned.transport
    for p in (ai.gemini("k", transport=t), ai.vertex("p", "us-east5", token="t", transport=t)):
        model = p.model("g")
        config = model.request("x", effort="xhigh").body["generationConfig"]
        assert config["thinkingConfig"] == {"thinkingLevel": "XHIGH"}
        with pytest.raises(ai.UnsupportedError, match="minimal, low, medium, high, xhigh"):
            model.request("x", effort="max")


async def test_gemini_background_and_embedding_dimensions(canned: Canned) -> None:
    canned.add(
        {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png",
                                                               "data": "aW1n"}}]},
                         "finishReason": "STOP"}]},
        {"embeddings": [{"values": [0.5]}]},
    )  # fmt: skip
    async with ai.gemini("k", transport=canned.transport, max_retries=0) as p:
        await p.model("g").image("a cat", background="opaque")
        assert canned.last.body["generationConfig"]["imageConfig"] == {"background": "OPAQUE"}
        await p.model("e").embed(["a"], dimensions=8)
    item = canned.last.body["requests"][0]
    assert item["embedContentConfig"] == {"outputDimensionality": 8}
    assert "outputDimensionality" not in item


async def test_databricks_chat_follows_its_reference(canned: Canned) -> None:
    canned.add(
        {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {
            "prompt_tokens": 10, "completion_tokens": 6, "reasoning_tokens": 4,
            "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2}},
        sse({"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}),
    )  # fmt: skip
    host = "https://adb-1.azuredatabricks.net"
    async with ai.databricks(host, token="t", transport=canned.transport, max_retries=0) as p:
        model = p.model("databricks-claude-sonnet-5")
        usage = (await model.generate("x")).usage
        async with model.stream("x") as s:
            await s.final()
        assert "stream_options" not in canned.last.body
        with pytest.raises(ai.UnsupportedError, match="one system message, first"):
            model.request([user("a"), ai.system("late"), user("b")])
        assert model.request([ai.system("first"), user("a")]).body["messages"][0] == {
            "role": "system",
            "content": "first",
        }
    assert (usage.input, usage.cache_read, usage.cache_write, usage.reasoning) == (15, 3, 2, 4)


async def test_bedrock_stream_error_events_name_bedrock(canned: Canned) -> None:
    from tests.test_clouds import chunk

    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    canned.add(
        Answer(raw=chunk(error), headers={"content-type": "application/vnd.amazon.eventstream"})
    )
    async with (
        ai.bedrock("us-east-1", api_key="k", transport=canned.transport, max_retries=0) as p,
        p.model("m").stream("x") as s,
    ):
        with pytest.raises(ai.OverloadedError) as info:
            await s.final()
    assert info.value.vendor == "bedrock"


async def test_leaving_a_stream_after_its_error_does_not_raise_again(canned: Canned) -> None:
    """An app that catches the reader's AIWireError inside the block gets no
    second one when it leaves; a clean exit still raises as before."""
    start = ("message_start", {"type": "message_start", "message": {"id": "m", "content": []}})
    bad = ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                   "delta": {"type": "text_delta", "text": ["no"]}})  # fmt: skip
    begin = ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "text", "text": ""}})  # fmt: skip
    canned.add(sse(start, begin, bad))
    async with ai.anthropic("k", transport=canned.transport, max_retries=0) as p:
        async with p.model("c").stream("x") as s:
            with pytest.raises(ai.AIWireError, match="not in the shape"):
                await s.final()
        with pytest.raises(ai.AIWireError, match="the stream is not finished"):
            s.reply  # noqa: B018  (the partial reply could not be built)
