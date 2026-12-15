"""The Chat Completions adapter: OpenAI `api="chat"` and every host that copies it."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import pytest

import stario_aiwire as ai
from stario_aiwire import (
    Audio,
    Document,
    Image,
    Message,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    VendorBlock,
    assistant,
    system,
    user,
)
from stario_aiwire._results import TextDelta, ThinkingDelta, ToolCallDelta, VendorEvent
from tests.conftest import Answer, Canned, sse

PNG = b"\x89PNG\r\n\x1a\nfake"
B64 = base64.b64encode(PNG).decode()

CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "weather", "arguments": '{ "city": "Rome" }'},
}
CHAT = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "llama-4",
    "system_fingerprint": "fp_1",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "logprobs": None,
            "message": {
                "role": "assistant",
                "content": "Let me check.",
                "reasoning_content": "User wants weather.",
                "annotations": [{"type": "url_citation", "url": "https://w.test"}],
                "tool_calls": [CALL],
            },
        }
    ],
    "usage": {
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 3},
        "queue_time": 0.01,
    },
}


def done(content: str = "ok", finish: str = "stop") -> dict:
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


@ai.tool
def weather(city: str) -> str:
    """The weather in a city."""
    return "warm"


# -- requests -------------------------------------------------------------------------


async def test_request_shape(canned: Canned) -> None:
    canned.add(CHAT)
    strict = ai.Tool("lookup", "Look up.", {"type": "object", "properties": {}}, strict=True)
    async with ai.groq("gk", transport=canned.transport, max_retries=0) as p:
        model = p.model("llama-4", system="S", max_tokens=99, temperature=0.3)
        await model.generate(
            "Hi", stop_sequences=["x"], effort="low", tools=[weather, strict], tool_choice="auto"
        )
    req = canned.last
    assert req["path"] == "/openai/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer gk"
    body = req["body"]
    assert body["messages"] == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Hi"},
    ]
    assert body["max_completion_tokens"] == 99
    assert "max_tokens" not in body
    assert body["temperature"] == 0.3
    assert body["stop"] == ["x"]
    assert body["reasoning_effort"] == "low"
    assert body["tool_choice"] == "auto"
    assert body["tools"][0] == {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The weather in a city.",
            "parameters": weather.parameters,
        },
    }
    assert body["tools"][1]["function"]["strict"] is True
    assert "stream" not in body


async def test_zero_values_are_sent(canned: Canned) -> None:
    canned.add(done())
    async with ai.deepseek("k", transport=canned.transport, max_retries=0) as p:
        await p.model("deepseek-chat").generate("x", max_tokens=0, temperature=0)
    body = canned.last["body"]
    assert body["max_tokens"] == 0
    assert body["temperature"] == 0


async def test_tool_choice_shapes(canned: Canned) -> None:
    canned.add(done(), done(), done())
    async with ai.together("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("m", tools=[weather])
        await model.generate("x", tool_choice="weather")
        await model.generate("x", tool_choice="required")
        await model.generate("x", tool_choice={"type": "function", "function": {"name": "w"}})
    choices = [r["body"]["tool_choice"] for r in canned.requests]
    assert choices == [
        {"type": "function", "function": {"name": "weather"}},
        "required",
        {"type": "function", "function": {"name": "w"}},
    ]


async def test_structured_output(canned: Canned) -> None:
    @dataclass
    class City:
        name: str

    canned.add(done('{"name": "Rome"}'))
    async with ai.fireworks("k", transport=canned.transport, max_retries=0) as p:
        reply = await p.model("m").generate("x", output=City)
    assert reply.output == City("Rome")
    fmt = canned.last["body"]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "City"
    assert fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["properties"]["name"] == {"type": "string"}


async def test_openai_chat_mode(canned: Canned) -> None:
    canned.add(done())
    async with ai.openai("k", api="chat", transport=canned.transport, max_retries=0) as p:
        await p.model("gpt-6.2-sol", system="S", max_tokens=5).generate("x")
    body = canned.last["body"]
    assert canned.last["path"] == "/v1/chat/completions"
    assert body["messages"][0] == {"role": "developer", "content": "S"}
    assert body["max_completion_tokens"] == 5


async def test_thinking_raises_before_a_request(canned: Canned) -> None:
    async with ai.openrouter("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ValueError, match="openrouter API has no field for thinking=True"):
            await p.model("m").generate("x", thinking=True)
    assert canned.requests == []


async def test_extra_merges_last(canned: Canned) -> None:
    canned.add(done())
    async with ai.openrouter("k", transport=canned.transport, max_retries=0) as p:
        await p.model("m").generate("x", extra={"reasoning": {"enabled": True}, "max_tokens": 3})
    body = canned.last["body"]
    assert body["reasoning"] == {"enabled": True}
    assert body["max_tokens"] == 3


async def test_user_parts(canned: Canned) -> None:
    canned.add(done())
    async with ai.compatible("http://h.test/v1", transport=canned.transport) as p:
        await p.model("m").generate(
            user(
                "Look:",
                Image(PNG, "image/png"),
                Image.from_url("https://i.test/cat.jpg"),
                Document(b"%PDF", "application/pdf", "a.pdf"),
                Document(b"hello", "text/plain"),
                Audio(b"wavbytes", "audio/wav"),
            )
        )
    content = canned.last["body"]["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "Look:"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}},
        {"type": "image_url", "image_url": {"url": "https://i.test/cat.jpg"}},
        {
            "type": "file",
            "file": {
                "filename": "a.pdf",
                "file_data": "data:application/pdf;base64," + base64.b64encode(b"%PDF").decode(),
            },
        },
        {
            "type": "file",
            "file": {
                "filename": "document.txt",
                "file_data": "data:text/plain;base64," + base64.b64encode(b"hello").decode(),
            },
        },
        {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(b"wavbytes").decode(), "format": "wav"},
        },
    ]


async def test_history_translation(canned: Canned) -> None:
    canned.add(done())
    history = [
        user("a"),
        Message("assistant", (Thinking("hm", "openai-chat"),)),  # nothing to send: skipped
        user("b"),
        assistant(
            Thinking("t", "anthropic", {"type": "thinking", "signature": "s"}),
            VendorBlock("anthropic", {"type": "server_tool_use"}),
            Text("Sure.", "anthropic", {"type": "text", "text": "Sure."}),
            ToolCall("t1", "weather", {"city": "Oslo"}, vendor="anthropic", raw={"x": 1}),
        ),
        user(ToolResult("t1", ("cold", Image(PNG, "image/png"))), "and now?"),
        system("Be brief."),
        user(ToolResult("t2", "x"), ToolResult("t3", "y")),
    ]
    async with ai.compatible("http://h.test/v1", transport=canned.transport) as p:
        await p.model("m").generate(history)
    messages = canned.last["body"]["messages"]
    assert messages == [
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
        {
            "role": "assistant",
            "content": "Sure.",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city":"Oslo"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "cold"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}},
                {"type": "text", "text": "and now?"},
            ],
        },
        {"role": "system", "content": "Be brief."},
        {"role": "tool", "tool_call_id": "t2", "content": "x"},
        {"role": "tool", "tool_call_id": "t3", "content": "y"},
    ]


async def test_another_vendors_image_in_an_assistant_turn_is_dropped(canned: Canned) -> None:
    async with ai.compatible("http://h.test/v1", transport=canned.transport) as p:
        req = p.model("m").request(
            [user("a"), assistant("Here:", Image(PNG, "image/png")), user("b")]
        )
    assert req.body["messages"][1] == {"role": "assistant", "content": "Here:"}


# -- replies ---------------------------------------------------------------------------


async def test_reply_and_round_trip(canned: Canned) -> None:
    canned.add(CHAT, done())
    async with ai.groq("gk", transport=canned.transport, max_retries=0) as p:
        model = p.model("llama-4", tools=[weather])
        reply = await model.generate("Hi")
        await model.generate([user("Hi"), reply.message, user(ToolResult("c1", "warm"))])
    assert reply.raw == CHAT
    assert reply.raw["choices"][0]["message"]["annotations"][0]["url"] == "https://w.test"
    assert (reply.id, reply.model, reply.stop, reply.stop_raw) == (
        "chatcmpl-1",
        "llama-4",
        "tool_calls",
        "tool_calls",
    )
    thinking, text, call = reply.message.parts
    assert isinstance(thinking, Thinking)
    assert isinstance(text, Text)
    assert isinstance(call, ToolCall)
    assert thinking == Thinking("User wants weather.", "groq")
    assert thinking.raw is None
    assert text == Text("Let me check.", "groq")
    assert text.raw == CHAT["choices"][0]["message"]
    assert call == ToolCall("c1", "weather", {"city": "Rome"}, None, "groq")
    assert call.raw == CALL
    usage = reply.usage
    assert (usage.input, usage.output, usage.cache_read, usage.reasoning) == (12, 8, 4, 3)
    assert usage.raw["queue_time"] == 0.01
    # The same host gets the tool call back with its exact argument text.
    second = canned.last["body"]["messages"]
    assert second[1] == {"role": "assistant", "content": "Let me check.", "tool_calls": [CALL]}
    assert second[2] == {"role": "tool", "tool_call_id": "c1", "content": "warm"}


async def test_another_host_gets_json_arguments(canned: Canned) -> None:
    canned.add(CHAT, done())
    async with (
        ai.groq("k", transport=canned.transport, max_retries=0) as g,
        ai.deepseek("k", transport=canned.transport, max_retries=0) as d,
    ):
        reply = await g.model("m").generate("Hi")
        await d.model("m").generate([user("Hi"), reply.message])
    call = canned.last["body"]["messages"][1]["tool_calls"][0]
    assert call["function"]["arguments"] == '{"city":"Rome"}'


async def test_stop_reasons(canned: Canned) -> None:
    calls = {"content": None, "tool_calls": [CALL]}
    canned.add(
        {"choices": [{"finish_reason": "stop", "message": calls}]},
        done("cut", "length"),
        done("", "content_filter"),
        {"choices": [{"finish_reason": "stop", "message": {"content": None, "refusal": "No."}}]},
        done("odd", "eos"),
    )
    async with ai.ollama(transport=canned.transport, max_retries=0) as p:
        model = p.model("llama")
        replies = [await model.generate("x") for _ in range(5)]
    assert [r.stop for r in replies] == [
        "tool_calls",
        "max_tokens",
        "content_filter",
        "refusal",
        "other",
    ]
    assert replies[3].text == "No."
    assert replies[3].message.parts == (Text("No.", "ollama"),)
    assert replies[4].stop_raw == "eos"


async def test_cut_arguments_are_invalid(canned: Canned) -> None:
    bad = {"id": "c", "type": "function", "function": {"name": "f", "arguments": '{"a": 1'}}
    canned.add({"choices": [{"finish_reason": "length", "message": {"tool_calls": [bad]}}]})
    async with ai.cerebras("k", transport=canned.transport, max_retries=0) as p:
        reply = await p.model("m").generate("x")
    assert reply.tool_calls == [ToolCall("c", "f", {}, '{"a": 1', "cerebras")]


async def test_deepseek_cache_hits_and_reasoning_field(canned: Canned) -> None:
    canned.add(
        {
            "choices": [{"finish_reason": "stop", "message": {"content": "4", "reasoning": "2+2"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_cache_hit_tokens": 6},
        }
    )
    async with ai.deepseek("k", transport=canned.transport, max_retries=0) as p:
        reply = await p.model("deepseek-reasoner").generate("x")
    assert reply.thinking == "2+2"
    assert reply.usage.cache_read == 6


async def test_mistral_content_parts(canned: Canned) -> None:
    canned.add(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [
                            {"type": "thinking", "thinking": [{"type": "text", "text": "hm"}]},
                            {"type": "text", "text": "Hi."},
                        ]
                    },
                }
            ]
        }
    )
    async with ai.mistral("k", transport=canned.transport, max_retries=0) as p:
        reply = await p.model("magistral").generate("x")
    assert reply.text == "Hi."


async def test_error_answer(canned: Canned) -> None:
    canned.add(Answer(status=400, json=[{"error": {"message": "bad model", "type": "invalid"}}]))
    async with ai.groq("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.BadRequestError) as caught:
            await p.model("m").generate("x")
    assert caught.value.vendor == "groq"
    assert "bad model" in str(caught.value)


# -- streams -----------------------------------------------------------------------------


def chunk(delta: dict, finish: str | None = None, **more: object) -> dict:
    return {
        "id": "c",
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish, **more}],
    }


STREAM = [
    chunk({"role": "assistant", "content": ""}),
    chunk({"reasoning": "hm"}),
    chunk({"content": "Hel"}),
    chunk({"content": "lo", "annotations": [{"type": "url_citation"}]}),
    chunk(
        {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "wea"}}]}
    ),
    chunk({"tool_calls": [{"index": 0, "function": {"name": "ther", "arguments": '{"city":'}}]}),
    chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"Rome"}'}}]}),
    chunk({"tool_calls": [{"index": 1, "id": "c2", "function": {"name": "f", "arguments": "{}"}}]}),
    chunk({}, "tool_calls"),
    {"id": "c", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}},
]


async def test_stream(canned: Canned) -> None:
    canned.add(sse(*STREAM, done=True))
    async with (
        ai.openrouter("ok", transport=canned.transport, max_retries=0) as p,
        p.model("anthropic/claude-opus-5-5").stream("x") as s,
    ):
        events = [e async for e in s]
    body = canned.last["body"]
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert events == [
        VendorEvent("chunk", STREAM[0]),  # role only
        ThinkingDelta("hm"),
        TextDelta("Hel"),
        TextDelta("lo"),
        VendorEvent("chunk", STREAM[3]),  # the annotations
        ToolCallDelta(0, "c1", "wea", ""),
        ToolCallDelta(0, "", "", '{"city":'),
        ToolCallDelta(0, "", "", '"Rome"}'),
        ToolCallDelta(1, "c2", "f", "{}"),
        VendorEvent("chunk", STREAM[8]),  # finish_reason
        VendorEvent("chunk", STREAM[9]),  # usage
    ]
    reply = s.reply
    assert reply.text == "Hello"
    assert reply.thinking == "hm"
    assert reply.tool_calls == [
        ToolCall("c1", "weather", {"city": "Rome"}, None, "openrouter"),
        ToolCall("c2", "f", {}, None, "openrouter"),
    ]
    assert reply.stop == "tool_calls"
    assert (reply.usage.input, reply.usage.output) == (3, 4)
    message = reply.raw["choices"][0]["message"]
    assert reply.raw["id"] == "c"
    assert message["reasoning"] == "hm"
    assert message["tool_calls"][0] == {
        "id": "c1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Rome"}'},
    }
    assert reply.tool_calls[0].raw is message["tool_calls"][0]


async def test_stream_parts_equal_the_plain_reply(canned: Canned) -> None:
    canned.add(
        CHAT,
        sse(
            chunk({"role": "assistant", "reasoning_content": "User wants weather."}),
            chunk({"content": "Let me check."}),
            chunk({"tool_calls": [{"index": 0, **CALL}]}),
            chunk({}, "tool_calls"),
            {"id": "c", "choices": [], "usage": CHAT["usage"]},
        ),
    )
    async with ai.groq("k", transport=canned.transport, max_retries=0) as p:
        plain = await p.model("m").generate("x")
        async with p.model("m").stream("x") as s:
            streamed = await s.final()
    assert streamed.message == plain.message
    assert streamed.usage == plain.usage
    assert streamed.stop == plain.stop
    # The streamed tool call goes back with the exact argument text too.
    assert streamed.tool_calls[0].raw["function"]["arguments"] == '{ "city": "Rome" }'


async def test_stream_refusal(canned: Canned) -> None:
    canned.add(sse(chunk({"refusal": "No."}), chunk({}, "stop"), done=True))
    async with (
        ai.openai("k", api="chat", transport=canned.transport, max_retries=0) as p,
        p.model("m").stream("x") as s,
    ):
        events = [e async for e in s]
    assert events[0] == TextDelta("No.")
    assert s.reply.stop == "refusal"
    assert s.reply.text == "No."


async def test_stream_without_usage_option(canned: Canned) -> None:
    canned.add(sse(chunk({"content": "hi"}, "stop"), done=True))
    async with (
        ai.mistral("k", transport=canned.transport, max_retries=0) as p,
        p.model("m").stream("x") as s,
    ):
        events = [e async for e in s]
    assert "stream_options" not in canned.last["body"]
    assert events == [TextDelta("hi")]
    assert s.reply.stop == "end"


async def test_stream_cut_off(canned: Canned) -> None:
    canned.add(sse(chunk({"content": "par"})))
    async with ai.groq("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.StreamEndedError) as caught:
            async with p.model("m").stream("x") as s:
                await s.final()
    assert caught.value.reply is not None
    assert caught.value.reply.text == "par"


async def test_stream_error_chunk(canned: Canned) -> None:
    canned.add(sse(chunk({"content": "a"}), {"error": {"message": "overloaded", "code": 529}}))
    async with ai.openrouter("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.APIError, match="overloaded") as caught:
            async with p.model("m").stream("x") as s:
                await s.final()
    assert caught.value.status is None
    assert caught.value.vendor == "openrouter"


# -- models and the REST routes ---------------------------------------------------------


async def test_models_bare_list_and_data(canned: Canned) -> None:
    canned.add(
        {"object": "list", "data": [{"id": "a", "owned_by": "x"}]},
        Answer(json=[{"id": "b"}]),
    )
    async with ai.together("k", transport=canned.transport, max_retries=0) as p:
        first = await p.models()
        second = await p.models()
    assert canned.last["method"] == "GET"
    assert canned.last["path"] == "/v1/models"
    assert [m.id for m in first] == ["a"]
    assert first[0].raw == {"id": "a", "owned_by": "x"}
    assert [m.id for m in second] == ["b"]


async def test_no_token_counting() -> None:
    async with ai.groq("k") as p:
        with pytest.raises(ai.AIWireError, match="no token counting"):
            await p.model("m").count_tokens("x")


async def test_xai_images(canned: Canned) -> None:
    canned.add({"data": [{"url": "https://x.ai/img/1.png"}]}, {"data": [{"b64_json": B64}]})
    async with ai.xai("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("grok-imagine-image-2.0")
        made = await model.image("A fox", aspect_ratio="16:9", n=0)
        await model.image("Night", images=[Image(PNG, "image/png")])
    assert canned.requests[0]["path"] == "/v1/images/generations"
    assert canned.requests[0]["body"] == {
        "model": "grok-imagine-image-2.0",
        "prompt": "A fox",
        "aspect_ratio": "16:9",
        "n": 0,
    }
    assert made.image.url == "https://x.ai/img/1.png"
    assert canned.last["path"] == "/v1/images/edits"
    assert canned.last["body"] == {
        "model": "grok-imagine-image-2.0",
        "prompt": "Night",
        "image": {"url": f"data:image/png;base64,{B64}", "type": "image_url"},
    }


async def test_xai_image_settings_without_a_field(canned: Canned) -> None:
    img = Image(PNG, "image/png")
    async with ai.xai("k", transport=canned.transport, max_retries=0) as p:
        model = p.model("grok-imagine-image-2.0")
        with pytest.raises(ValueError, match="exactly one image"):
            await model.image("x", images=[img, img])
        with pytest.raises(ValueError, match="exactly one image"):
            await model.image("x", images=[img], mask=img)
        with pytest.raises(ValueError, match="no field for n="):
            await model.image("x", images=[img], n=2)
        with pytest.raises(ValueError, match="no field for size="):
            await model.image("x", aspect_ratio="1:1", size="1024x1024")
    assert canned.requests == []


async def test_edits_go_to_the_host_which_answers_for_itself(canned: Canned) -> None:
    canned.add(Answer(status=404, json={"error": {"message": "no such route"}}))
    async with ai.together("k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ai.BadRequestError, match="no such route"):
            await p.model("m").image("x", images=[Image(PNG, "image/png")])
        with pytest.raises(ValueError, match="no field for aspect_ratio"):
            await p.model("m").image("x", aspect_ratio="1:1")
    assert canned.requests[0]["path"] == "/v1/images/edits"


async def test_image_generation_on_another_host(canned: Canned) -> None:
    canned.add({"data": [{"b64_json": B64}]})
    async with ai.together("k", transport=canned.transport, max_retries=0) as p:
        made = await p.model("flux").image("A fox", size="1024x1024")
    assert canned.last["path"] == "/v1/images/generations"
    assert canned.last["body"]["prompt"] == "A fox"
    assert canned.last["body"]["size"] == "1024x1024"
    assert made.image.data == PNG


async def test_transcribe_on_groq(canned: Canned) -> None:
    canned.add({"text": "hello"})
    async with ai.groq("k", transport=canned.transport, max_retries=0) as p:
        text = await p.model("whisper-large-v3-turbo").transcribe(
            Audio(b"x", "audio/flac", "a.flac")
        )
    assert canned.last["path"] == "/openai/v1/audio/transcriptions"
    assert text.text == "hello"


async def test_speech_on_a_host(canned: Canned) -> None:
    canned.add(Answer(raw=b"ID3sound", headers={"content-type": "audio/mpeg"}))
    async with ai.together("k", transport=canned.transport, max_retries=0) as p:
        audio = await p.model("cartesia/sonic").speak("Hi", voice="narrator", format="mp3")
    assert canned.last["path"] == "/v1/audio/speech"
    assert canned.last["body"]["voice"] == "narrator"
    assert canned.last["body"]["input"] == "Hi"
    assert audio.data == b"ID3sound"


async def test_embeddings(canned: Canned) -> None:
    import struct

    vector = base64.b64encode(struct.pack("<2f", 0.5, -1.0)).decode()
    canned.add(
        {"data": [{"index": 0, "embedding": vector}], "model": "e", "usage": {"prompt_tokens": 2}},
        {"data": [{"index": 0, "embedding": [0.25]}]},
    )
    async with (
        ai.openai("k", api="chat", transport=canned.transport, max_retries=0) as o,
        ai.together("k", transport=canned.transport, max_retries=0) as t,
    ):
        first = await o.model("text-embedding-4").embed(["hi"], dimensions=0)
        second = await t.model("bge").embed(["hi"])
    assert canned.requests[0]["path"] == "/v1/embeddings"
    assert canned.requests[0]["body"]["encoding_format"] == "base64"
    assert canned.requests[0]["body"]["dimensions"] == 0
    assert "encoding_format" not in canned.last["body"]
    assert list(first[0]) == [0.5, -1.0]
    assert list(second[0]) == [0.25]
