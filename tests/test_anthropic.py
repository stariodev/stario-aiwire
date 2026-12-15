"""The Anthropic adapter, over in-memory HTTP/2 to a canned vendor."""

from typing import Any

import pytest

import stario_aiwire as ai
from stario_aiwire import Image, Text, Thinking, ToolCall, ToolResult, VendorBlock, assistant, user
from tests.conftest import Answer, Canned, sse

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [
        {"type": "thinking", "thinking": "Let me see.", "signature": "sig-1"},
        {"type": "text", "text": "Paris is sunny."},
        {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}},
        {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"q": "x"}},
    ],
    "stop_reason": "tool_use",
    "stop_details": None,
    "container": {"id": "cnt_1"},
    "usage": {
        "input_tokens": 10,
        "output_tokens": 20,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 5,
        "server_tool_use": {"web_search_requests": 1},
    },
}


def provider(canned: Canned, **kw):
    return ai.anthropic("sk-test", transport=canned.transport, max_retries=0, **kw)


async def test_request_is_a_plain_value_and_shows_every_default(canned: Canned) -> None:
    async with provider(canned, betas=["a-1", "b-2"]) as p:
        model = p.model("claude-opus-5-5", effort="low", system="Be brief.")
        req = model.request("Hi", thinking=True, cache=True, stop_sequences=["END"])
        assert req.method == "POST"
        assert req.path == "/v1/messages"
        assert req.body == {
            "model": "claude-opus-5-5",
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": "Hi"}],
            "system": "Be brief.",
            "stop_sequences": ["END"],
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "low"},
            "cache_control": {"type": "ephemeral"},
        }
        req.body["metadata"] = {"user_id": "42"}
        del req.body["cache_control"]
        canned.add(MESSAGE)
        reply = await model.generate(req)
    sent = canned.last
    assert sent["headers"]["x-api-key"] == "sk-test"
    assert sent["headers"]["anthropic-version"] == "2026-10-21"
    assert sent["headers"]["anthropic-beta"] == "a-1,b-2"
    assert sent["body"]["metadata"] == {"user_id": "42"}
    assert "cache_control" not in sent["body"]
    assert reply.stop == "tool_calls"


async def test_reply_keeps_everything(canned: Canned) -> None:
    canned.add(
        Answer(
            json=MESSAGE,
            headers={"request-id": "req_9", "anthropic-ratelimit-requests-remaining": "41"},
        )
    )
    async with provider(canned) as p:
        reply = await p.model("claude-opus-5-5").generate("Weather?")
    assert reply.raw == MESSAGE
    assert reply.raw["container"] == {"id": "cnt_1"}
    assert reply.headers.get("request-id") == "req_9"
    assert reply.headers.get("anthropic-ratelimit-requests-remaining") == "41"
    assert reply.status == 200
    assert reply.text == "Paris is sunny."
    assert reply.thinking == "Let me see."
    assert reply.tool_calls == [
        ToolCall("toolu_1", "weather", {"city": "Paris"}, vendor="anthropic")
    ]
    assert reply.usage.input == 115
    assert (reply.usage.cache_read, reply.usage.cache_write) == (100, 5)
    assert reply.usage.raw["server_tool_use"] == {"web_search_requests": 1}
    parts = reply.message.parts
    assert type(parts[1]) is Text
    assert parts[1].raw == MESSAGE["content"][1]
    assert type(parts[3]) is VendorBlock
    assert parts[3].type == "server_tool_use"


async def test_history_round_trips_every_block_exactly(canned: Canned) -> None:
    canned.add(MESSAGE, MESSAGE)
    async with provider(canned) as p:
        model = p.model("claude-opus-5-5")
        first = await model.generate("Weather?")
        await model.generate(
            [
                user("Weather?", Image(b"\x89PNG", "image/png")),
                first.message,
                user(ToolResult("toolu_1", "sunny")),
            ]
        )
    messages = canned.last["body"]["messages"]
    assert messages[0]["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw=="},
    }
    assert messages[1]["content"] == MESSAGE["content"]
    assert messages[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}
    ]


async def test_other_vendors_state_goes_as_words_only(canned: Canned) -> None:
    canned.add(MESSAGE)
    history = [
        user("Hi"),
        assistant(
            Thinking("hm", "openai", {"type": "reasoning", "id": "rs_1"}),
            Text("Hello", "gemini", {"text": "Hello", "thoughtSignature": "x"}),
            ToolCall("c1", "f", {"a": 1}, vendor="openai", raw={"type": "function_call"}),
            VendorBlock("openai", {"type": "web_search_call"}),
        ),
        user("Again"),
    ]
    async with provider(canned) as p:
        await p.model("m").generate(history)
    assert canned.last["body"]["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Hello"},
            {"type": "tool_use", "id": "c1", "name": "f", "input": {"a": 1}},
        ],
    }


async def test_settings_go_to_their_fields_and_zero_is_sent(canned: Canned) -> None:
    async with provider(canned) as p:
        model = p.model("m")
        req = model.request("x", max_tokens=0, tool_choice="weather")
        assert req.body["max_tokens"] == 0  # cache pre-warming
        assert req.body["tool_choice"] == {"type": "tool", "name": "weather"}
        assert model.request("x", tool_choice="required").body["tool_choice"] == {"type": "any"}
        assert model.request(
            "x", tool_choice={"type": "auto", "disable_parallel_tool_use": True}
        ).body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
        with pytest.raises(ValueError, match="no field for audio input"):
            model.request(user(ai.Audio(b"x", "audio/wav")))


async def test_system_messages(canned: Canned) -> None:
    async with provider(canned) as p:
        req = p.model("m", system="Base").request(
            [
                ai.system("Lead"),
                user("Hi"),
                assistant("Yo"),
                user("x"),
                ai.system("Be terse now"),
            ]
        )
    assert req.body["system"] == "Base\n\nLead"
    assert req.body["messages"][-1] == {"role": "system", "content": "Be terse now"}


async def test_documents_send_a_title_only_when_named(canned: Canned) -> None:
    async with provider(canned) as p:
        model = p.model("m")
        unnamed = model.request(user(ai.Document(b"%PDF", "application/pdf"))).body
        named = model.request(user(ai.Document(b"hello", "text/plain", "notes.txt"))).body
    assert unnamed["messages"][0]["content"][0] == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERg=="},
    }
    assert named["messages"][0]["content"][0] == {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "hello"},
        "title": "notes.txt",
    }


STREAM: list[tuple[str | None, Any]] = [
    ("message_start", {"type": "message_start", "message": {"id": "msg_2", "model": "claude-opus-5-5", "content": [], "usage": {"input_tokens": 7, "output_tokens": 0}}}),
    ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hmm."}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-9"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
    ("ping", {"type": "ping"}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hel"}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "lo"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 1}),
    ("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_9", "name": "f", "input": {}}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"a": '}}),
    ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "1}"}}),
    ("content_block_stop", {"type": "content_block_stop", "index": 2}),
    ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "container": {"id": "cnt_2"}}, "usage": {"output_tokens": 12}}),
    ("message_stop", {"type": "message_stop"}),
]  # fmt: skip


async def test_stream_yields_every_event_and_builds_the_same_reply(canned: Canned) -> None:
    canned.add(Answer(sse=STREAM, headers={"request-id": "req_s"}))
    async with provider(canned) as p, p.model("claude-opus-5-5").stream("Hi") as s:
        assert s.response.headers.get("request-id") == "req_s"
        events = [e async for e in s]
    deltas = [e for e in events if type(e) is not ai.VendorEvent]
    vendor = [e.type for e in events if type(e) is ai.VendorEvent]
    assert deltas == [
        ai.ThinkingDelta("Hmm."),
        ai.TextDelta("Hel"),
        ai.TextDelta("lo"),
        ai.ToolCallDelta(2, "toolu_9", "f", ""),
        ai.ToolCallDelta(2, "", "", '{"a": '),
        ai.ToolCallDelta(2, "", "", "1}"),
    ]
    assert vendor == [
        "message_start", "content_block_start", "content_block_delta", "content_block_stop",
        "content_block_start", "ping", "content_block_stop", "content_block_stop",
        "message_delta", "message_stop",
    ]  # fmt: skip
    reply = s.reply
    assert canned.last["body"]["max_tokens"] == 16000  # one default, streamed or not
    assert reply.text == "Hello"
    thinking = reply.message.parts[0]
    assert thinking == Thinking("Hmm.", "anthropic")
    assert isinstance(thinking, Thinking)
    assert thinking.raw == {
        "type": "thinking",
        "thinking": "Hmm.",
        "signature": "sig-9",
    }
    assert reply.tool_calls == [ToolCall("toolu_9", "f", {"a": 1}, vendor="anthropic")]
    assert reply.raw["container"] == {"id": "cnt_2"}
    assert reply.headers.get("request-id") == "req_s"
    assert (reply.usage.input, reply.usage.output) == (7, 12)


async def test_a_cut_stream_raises_and_bad_tool_json_is_kept(canned: Canned) -> None:
    canned.add(sse(*STREAM[:3]))
    cut = [
        STREAM[0],
        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "f", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a": "unfin'}}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 1}}),
        ("message_stop", {"type": "message_stop"}),
    ]  # fmt: skip
    canned.add(sse(*cut))
    async with provider(canned) as p:
        with pytest.raises(ai.StreamEndedError) as caught:
            async with p.model("m").stream("Hi") as s:
                await s.final()
        assert caught.value.reply is not None
        async with p.model("m").stream("Hi") as s:
            reply = await s.final()
    call = reply.tool_calls[0]
    assert (call.arguments, call.invalid) == ({}, '{"a": "unfin')
    assert reply.stop == "max_tokens"


async def test_errors_carry_headers_and_body(canned: Canned) -> None:
    body = {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "slow"},
        "request_id": "req_1",
    }
    canned.add(
        Answer(
            status=429,
            json=body,
            headers={"retry-after": "3", "anthropic-ratelimit-tokens-remaining": "0"},
        )
    )
    canned.add(
        sse(
            STREAM[0],
            (
                "error",
                {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
            ),
        )
    )
    async with provider(canned) as p:
        with pytest.raises(ai.RateLimitError) as caught:
            await p.model("m").generate("x")
        err = caught.value
        assert (err.status, err.kind, err.request_id, err.retry_after) == (
            429,
            "rate_limit_error",
            "req_1",
            3.0,
        )
        assert err.headers.get("anthropic-ratelimit-tokens-remaining") == "0"
        assert err.body == body
        with pytest.raises(ai.APIError) as streamed:
            async with p.model("m").stream("x") as s:
                await s.final()
    assert streamed.value.kind == "overloaded_error"
    assert streamed.value.status is None


async def test_count_tokens_and_models(canned: Canned) -> None:
    canned.add(
        Answer(json={"input_tokens": 12}, headers={"request-id": "r"}),
        {"data": [{"id": "claude-opus-5-5", "display_name": "Claude Opus 5.5", "max_input_tokens": 1000000, "max_tokens": 128000}], "has_more": True, "last_id": "claude-opus-5-5"},
        {"data": [{"id": "claude-haiku-5-5"}], "has_more": False},
    )  # fmt: skip
    async with provider(canned) as p:
        model = p.model("claude-opus-5-5", effort="low", max_tokens=10, cache=True)
        count = await model.count_tokens("Hi", system="S")
        models = await p.models()
        with pytest.raises(ai.AIWireError, match="no image generation"):
            await model.image("x")
    assert set(canned.requests[0]["body"]) == {
        "model",
        "messages",
        "system",
        "output_config",
        "cache_control",
    }
    assert (count.tokens, int(count), count.headers.get("request-id")) == (12, 12, "r")
    assert canned.requests[2]["query"] == "limit=1000&after_id=claude-opus-5-5"
    assert [(m.id, m.output_tokens) for m in models] == [
        ("claude-opus-5-5", 128000),
        ("claude-haiku-5-5", None),
    ]
