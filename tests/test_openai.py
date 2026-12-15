"""The OpenAI Responses adapter and OpenAI's REST shapes (images, audio, embeddings)."""

from __future__ import annotations

import base64
from array import array
from typing import Any, TypedDict

import pytest

import stario_aiwire as ai
from stario_aiwire import (
    Audio,
    Document,
    Image,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    VendorBlock,
    assistant,
    system,
    user,
)
from stario_aiwire.vendors._base import ImageCall, SpeechCall
from stario_aiwire.vendors.openai import ResponsesAdapter, image_request, image_type, speech
from tests.conftest import Answer, Canned, sse

REASONING = {
    "type": "reasoning",
    "id": "rs_1",
    "summary": [
        {"type": "summary_text", "text": "Thinking about "},
        {"type": "summary_text", "text": "weather."},
    ],
    "encrypted_content": "enc-1",
}
MESSAGE = {
    "type": "message",
    "id": "msg_1",
    "status": "completed",
    "role": "assistant",
    "content": [{"type": "output_text", "text": "Checking.", "annotations": []}],
}
CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "weather",
    "arguments": '{"city":"Paris"}',
    "status": "completed",
}
SEARCH = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
USAGE = {
    "input_tokens": 50,
    "input_tokens_details": {"cached_tokens": 40},
    "output_tokens": 30,
    "output_tokens_details": {"reasoning_tokens": 20},
    "total_tokens": 80,
}
RESPONSE: dict[str, Any] = {
    "id": "resp_1",
    "object": "response",
    "status": "completed",
    "model": "gpt-6.2-sol",
    "output": [REASONING, SEARCH, MESSAGE, CALL],
    "usage": USAGE,
}
PNG = base64.b64encode(b"\x89PNG-bytes").decode()


def responses(canned: Canned) -> ai.Provider:
    return ai.openai("sk-o", transport=canned.transport, max_retries=0)


def done(*output: dict[str, Any], status: str = "completed", **more: Any) -> dict[str, Any]:
    return {"id": "r", "status": status, "model": "m", "output": list(output), **more}


# -- requests -------------------------------------------------------------------------


async def test_request_shape(canned: Canned) -> None:
    canned.add(RESPONSE)

    @ai.tool
    def weather(city: str) -> str:
        """The weather."""
        return "sunny"

    async with responses(canned) as p:
        await p.model("gpt-6.2-sol").generate(
            "Weather?",
            system="Be brief.",
            effort="high",
            thinking=True,
            max_tokens=500,
            temperature=0.5,
            tools=[weather],
            tool_choice="weather",
        )
    req = canned.last
    assert req["method"] == "POST"
    assert req["path"] == "/v1/responses"
    assert req["headers"]["authorization"] == "Bearer sk-o"
    assert req["body"] == {
        "model": "gpt-6.2-sol",
        "input": [{"role": "user", "content": "Weather?"}],
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "instructions": "Be brief.",
        "max_output_tokens": 500,
        "temperature": 0.5,
        "tools": [
            {
                "type": "function",
                "name": "weather",
                "description": "The weather.",
                "parameters": weather.parameters,
                "strict": False,
            }
        ],
        "tool_choice": {"type": "function", "name": "weather"},
        "reasoning": {"effort": "high", "summary": "auto"},
    }


async def test_zero_values_are_sent(canned: Canned) -> None:
    canned.add(RESPONSE)
    async with responses(canned) as p:
        await p.model("m").generate("x", max_tokens=0, temperature=0, system="")
    body = canned.last["body"]
    assert body["max_output_tokens"] == 0
    assert body["temperature"] == 0


async def test_tool_choice_words_and_dicts_and_vendor_tools() -> None:
    p = ai.openai("k")
    model = p.model("m")
    for choice in ("auto", "none", "required"):
        assert model.request("x", tool_choice=choice).body["tool_choice"] == choice  # type: ignore[index]
    vendor = {"type": "allowed_tools", "mode": "auto", "tools": []}
    req = model.request("x", tool_choice=vendor, tools=[{"type": "web_search"}])
    assert req.body is not None
    assert req.body["tool_choice"] == vendor
    assert req.body["tools"] == [{"type": "web_search"}]
    assert "reasoning" not in req.body
    assert "instructions" not in req.body
    assert model.request("x", cache=True).body == model.request("x").body  # a no-op
    await p.aclose()


async def test_no_field_settings_raise_before_a_request(canned: Canned) -> None:
    async with responses(canned) as p:
        model = p.model("m")
        with pytest.raises(ValueError, match="stop_sequences"):
            await model.generate("x", stop_sequences=["END"])
        with pytest.raises(ValueError, match=r"audio input.*api='chat'"):
            await model.generate(user("Listen", Audio(b"RIFF", "audio/wav")))
        with pytest.raises(ValueError, match=r"aspect_ratio.*size="):
            await model.image("a cat", aspect_ratio="16:9")
        with pytest.raises(ValueError, match="mask"):
            await model.image("a cat", mask=Image(b"m", "image/png"))
    assert canned.requests == []


async def test_extra_is_merged_last_even_over_include() -> None:
    p = ai.openai("k")
    model = p.model("m")
    req = model.request("x", extra={"include": ["web_search_call.action.sources"], "store": True})
    assert req.body is not None
    # The user's value wins (merged last); model.request() shows it before sending.
    assert req.body["include"] == ["web_search_call.action.sources"]
    assert req.body["store"] is True
    req = model.request("x", extra={"include": ["reasoning.encrypted_content", "a"]})
    assert req.body is not None
    assert req.body["include"] == ["reasoning.encrypted_content", "a"]
    req = model.request("x", extra={"metadata": {"k": "v"}})
    assert req.body is not None
    assert req.body["include"] == ["reasoning.encrypted_content"]
    assert req.body["metadata"] == {"k": "v"}
    await p.aclose()


async def test_user_parts_and_mid_conversation_system(canned: Canned) -> None:
    canned.add(RESPONSE)
    async with responses(canned) as p:
        await p.model("m").generate(
            [
                user(
                    "Look",
                    Text("at these", "anthropic"),
                    Image(b"img", "image/png"),
                    Image.from_url("https://x.test/cat.jpg"),
                    Document(b"%PDF", "application/pdf", "a.pdf"),
                    Document(b"hi", "text/plain"),
                    Thinking("other", "anthropic", {"type": "thinking"}),
                ),
                system("Now be terse."),
                user("Go"),
            ]
        )
    items = canned.last["body"]["input"]
    assert items == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Look"},
                {"type": "input_text", "text": "at these"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,aW1n",
                    "detail": "auto",
                },
                {"type": "input_image", "image_url": "https://x.test/cat.jpg", "detail": "auto"},
                {
                    "type": "input_file",
                    "filename": "a.pdf",
                    "file_data": "data:application/pdf;base64,JVBERg==",
                },
                {
                    "type": "input_file",
                    "filename": "document.txt",
                    "file_data": "data:text/plain;base64,aGk=",
                },
            ],
        },
        {"role": "developer", "content": "Now be terse."},
        {"role": "user", "content": "Go"},
    ]


# -- replies --------------------------------------------------------------------------


async def test_reply_parts_keep_their_items(canned: Canned) -> None:
    canned.add(RESPONSE)
    async with responses(canned) as p:
        reply = await p.model("gpt-6.2-sol").generate("Weather?")
    assert reply.raw == RESPONSE
    assert (reply.id, reply.model) == ("resp_1", "gpt-6.2-sol")
    assert reply.stop == "tool_calls"
    assert reply.stop_raw == "completed"
    thinking, search, text, call = reply.message.parts
    assert thinking == Thinking("Thinking about weather.", "openai")
    assert isinstance(thinking, Thinking)
    assert thinking.raw == REASONING
    assert isinstance(search, VendorBlock)
    assert search.raw == SEARCH
    assert search.vendor == "openai"
    assert text == Text("Checking.", "openai")
    assert isinstance(text, Text)
    assert text.raw == MESSAGE
    assert call == ToolCall("call_1", "weather", {"city": "Paris"}, None, "openai")
    assert isinstance(call, ToolCall)
    assert call.raw == CALL
    assert reply.thinking == "Thinking about weather."
    u = reply.usage
    assert (u.input, u.output, u.cache_read, u.reasoning) == (50, 30, 40, 20)
    assert u.raw == USAGE


async def test_reply_stops(canned: Canned) -> None:
    canned.add(
        done(MESSAGE),
        done(status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
        done(status="incomplete", incomplete_details={"reason": "content_filter"}),
        done(status="incomplete", incomplete_details={"reason": "something_new"}),
        done(
            {
                "type": "message",
                "content": [{"type": "refusal", "refusal": "I can't help with that."}],
            }
        ),
        done(MESSAGE, status="in_progress"),
    )
    async with responses(canned) as p:
        model = p.model("m")
        stops = [await model.generate("x") for _ in range(6)]
    assert [(r.stop, r.stop_raw) for r in stops] == [
        ("end", "completed"),
        ("max_tokens", "max_output_tokens"),
        ("content_filter", "content_filter"),
        ("other", "something_new"),
        ("refusal", "completed"),
        ("other", "in_progress"),
    ]
    assert stops[4].text == "I can't help with that."


async def test_refusal_raises_on_structured_output(canned: Canned) -> None:
    canned.add(done({"type": "message", "content": [{"type": "refusal", "refusal": "No."}]}))
    async with responses(canned) as p:
        with pytest.raises(ai.RefusalError):
            await p.model("m").generate("x", output={"type": "object"})


async def test_structured_output(canned: Canned) -> None:
    canned.add(
        done({"type": "message", "content": [{"type": "output_text", "text": '{"name":"Io"}'}]})
    )

    class Moon(TypedDict):
        name: str

    async with responses(canned) as p:
        moon = await p.model("m").extract(Moon, "A moon")
    assert moon == {"name": "Io"}
    assert canned.last["body"]["text"]["format"] == {
        "type": "json_schema",
        "name": "Moon",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
        "strict": True,
    }


async def test_invalid_arguments_and_generated_images(canned: Canned) -> None:
    image_item = {
        "type": "image_generation_call",
        "id": "ig_1",
        "status": "completed",
        "output_format": "webp",
        "result": PNG,
    }
    canned.add(done({**CALL, "arguments": '{"city":"Pa'}, image_item))
    async with responses(canned) as p:
        reply = await p.model("m").generate("x")
    call, image = reply.message.parts
    assert isinstance(call, ToolCall)
    assert call.arguments == {}
    assert call.invalid == '{"city":"Pa'
    assert isinstance(image, Image)
    assert (image.media_type, image.vendor, image.raw) == ("image/webp", "openai", image_item)
    assert image.data == b"\x89PNG-bytes"
    assert reply.images == [image]


async def test_reasoning_text_when_no_summary(canned: Canned) -> None:
    item = {
        "type": "reasoning",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "hm"}],
    }
    canned.add(done(item, MESSAGE))
    async with responses(canned) as p:
        reply = await p.model("m").generate("x")
    assert reply.thinking == "hm"


# -- history --------------------------------------------------------------------------


async def test_history_sends_own_items_back_exactly(canned: Canned) -> None:
    image_item = {"type": "image_generation_call", "id": "ig_1", "result": PNG}
    canned.add(done(*RESPONSE["output"], image_item), RESPONSE)
    async with responses(canned) as p:
        model = p.model("m")
        first = await model.generate("Weather?")
        await model.generate(
            [
                user("Weather?"),
                first.message,
                user(ToolResult("call_1", "sunny"), "And tomorrow?"),
            ]
        )
    items = canned.last["body"]["input"]
    assert items == [
        {"role": "user", "content": "Weather?"},
        REASONING,
        SEARCH,
        MESSAGE,
        CALL,
        image_item,
        {"type": "function_call_output", "call_id": "call_1", "output": "sunny"},
        {"role": "user", "content": "And tomorrow?"},
    ]


async def test_other_vendors_parts_are_translated_or_dropped(canned: Canned) -> None:
    canned.add(RESPONSE)
    claude_text = Text("Let me look.", "anthropic", {"type": "text", "text": "Let me look."})
    claude_call = ToolCall(
        "toolu_1", "weather", {"city": "Oslo"}, None, "anthropic", {"type": "tool_use"}
    )
    async with responses(canned) as p:
        await p.model("m").generate(
            [
                user("Weather?"),
                assistant(
                    Thinking("hm", "anthropic", {"type": "thinking", "signature": "s"}),
                    claude_text,
                    "plain",
                    claude_call,
                    VendorBlock("anthropic", {"type": "server_tool_use"}),
                    Image(b"gemini-made", "image/png", vendor="gemini", raw={"inlineData": {}}),
                    Text("", "gemini"),
                ),
                user(
                    ToolResult("toolu_1", ("cold", Image(b"map", "image/png")), is_error=True),
                    VendorBlock("openai", {"type": "item_reference", "id": "x"}),
                ),
            ]
        )
    assert canned.last["body"]["input"] == [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "Let me look."},
        {"role": "assistant", "content": "plain"},
        {
            "type": "function_call",
            "call_id": "toolu_1",
            "name": "weather",
            "arguments": '{"city":"Oslo"}',
        },
        {
            "type": "function_call_output",
            "call_id": "toolu_1",
            "output": [
                {"type": "input_text", "text": "cold"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,bWFw",
                    "detail": "auto",
                },
            ],
        },
        {"type": "item_reference", "id": "x"},
    ]


# -- streams --------------------------------------------------------------------------


def stream_events(final: dict[str, Any], terminal: str = "response.completed") -> Answer:
    def ev(kind: str, **data: Any) -> tuple[str, dict[str, Any]]:
        return kind, {"type": kind, **data}

    return sse(
        ev("response.created", response={"id": "resp_1", "status": "in_progress", "output": []}),
        ev("response.output_item.added", output_index=0, item={"type": "reasoning", "id": "rs_1"}),
        ev("response.reasoning_summary_text.delta", output_index=0, delta="Thinking about "),
        ev("response.reasoning_summary_text.delta", output_index=0, delta="weather."),
        ev("response.output_item.done", output_index=0, item=REASONING),
        ev("response.output_item.done", output_index=1, item=SEARCH),
        ev("response.output_text.delta", output_index=2, delta="Check"),
        ev("response.output_text.delta", output_index=2, delta="ing."),
        ev("response.output_item.done", output_index=2, item=MESSAGE),
        ev(
            "response.output_item.added",
            output_index=3,
            item={**CALL, "arguments": "", "status": "in_progress"},
        ),
        ev("response.function_call_arguments.delta", output_index=3, delta='{"city":'),
        ev("response.function_call_arguments.delta", output_index=3, delta='"Paris"}'),
        ev("response.output_item.done", output_index=3, item=CALL),
        ev(terminal, response=final),
    )


async def test_stream_deltas_events_and_reply(canned: Canned) -> None:
    canned.add(stream_events(RESPONSE))
    async with responses(canned) as p, p.model("m").stream("x") as s:
        events = [e async for e in s]
    assert canned.last["body"]["stream"] is True
    deltas = [e for e in events if not isinstance(e, ai.VendorEvent)]
    assert deltas == [
        ai.ThinkingDelta("Thinking about "),
        ai.ThinkingDelta("weather."),
        ai.TextDelta("Check"),
        ai.TextDelta("ing."),
        ai.ToolCallDelta(3, "call_1", "weather", ""),
        ai.ToolCallDelta(3, "", "", '{"city":'),
        ai.ToolCallDelta(3, "", "", '"Paris"}'),
    ]
    kinds = [e.type for e in events if isinstance(e, ai.VendorEvent)]
    assert kinds == [
        "response.created",
        "response.output_item.added",
        "response.output_item.done",
        "response.output_item.done",
        "response.output_item.done",
        "response.output_item.done",
        "response.completed",
    ]
    reply = s.reply
    assert reply.raw == RESPONSE
    assert reply.message.parts == (await _generated(RESPONSE)).message.parts
    assert [p.raw for p in reply.message.parts] == RESPONSE["output"]  # type: ignore[union-attr]
    assert reply.stop == "tool_calls"
    assert reply.usage.output == 30


async def _generated(data: dict[str, Any]) -> ai.Reply:
    return ResponsesAdapter().reply(data)


async def test_stream_takes_items_from_output_item_done(canned: Canned) -> None:
    # The final response without output: the items come from output_item.done.
    final = {**RESPONSE, "output": []}
    canned.add(stream_events(final, "response.incomplete"))
    async with responses(canned) as p, p.model("m").stream("x") as s:
        reply = await s.final()
    assert reply.raw["output"] == RESPONSE["output"]
    assert reply.text == "Checking."


async def test_stream_falls_back_to_response_output(canned: Canned) -> None:
    canned.add(sse(("response.completed", {"type": "response.completed", "response": RESPONSE})))
    async with responses(canned) as p, p.model("m").stream("x") as s:
        reply = await s.final()
    assert reply.raw == RESPONSE
    assert reply.thinking == "Thinking about weather."


async def test_stream_refusal_delta_is_text(canned: Canned) -> None:
    canned.add(
        sse(
            {"type": "response.refusal.delta", "output_index": 0, "delta": "No."},
            {"type": "response.reasoning_text.delta", "output_index": 0, "delta": "hm"},
            {"type": "response.completed", "response": done()},
        )
    )
    async with responses(canned) as p, p.model("m").stream("x") as s:
        events = [e async for e in s]
    assert events[:2] == [ai.TextDelta("No."), ai.ThinkingDelta("hm")]


async def test_stream_cut_raises_stream_ended(canned: Canned) -> None:
    canned.add(
        sse(
            {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
            {"type": "response.output_item.done", "output_index": 0, "item": MESSAGE},
        )
    )
    async with responses(canned) as p:
        with pytest.raises(ai.StreamEndedError) as caught:
            async with p.model("m").stream("x") as s:
                await s.final()
    assert caught.value.reply.text == "Checking."  # type: ignore[attr-defined]
    assert caught.value.reply.id == "resp_1"  # type: ignore[attr-defined]


async def test_stream_failed_and_error_events_raise(canned: Canned) -> None:
    canned.add(
        sse(
            {
                "type": "response.failed",
                "response": {"error": {"code": "server_error", "message": "boom"}},
            }
        ),
        sse({"type": "error", "code": "rate_limit_exceeded", "message": "slow down"}),
    )
    async with responses(canned) as p:
        with pytest.raises(ai.APIError, match="boom") as failed:
            async with p.model("m").stream("x") as s:
                await s.final()
        assert failed.value.kind == "server_error"
        with pytest.raises(ai.APIError, match="slow down") as errored:
            async with p.model("m").stream("x") as s:
                await s.final()
        assert errored.value.kind == "rate_limit_exceeded"


# -- tokens and models ----------------------------------------------------------------


async def test_count_tokens(canned: Canned) -> None:
    canned.add({"object": "response.input_tokens", "input_tokens": 42})
    async with responses(canned) as p:
        count = await p.model("m").count_tokens("Hi", system="S", max_tokens=5, effort="low")
    assert canned.last["path"] == "/v1/responses/input_tokens"
    assert canned.last["body"] == {
        "model": "m",
        "input": [{"role": "user", "content": "Hi"}],
        "instructions": "S",
        "reasoning": {"effort": "low"},
    }
    assert int(count) == 42
    assert count.raw == {"object": "response.input_tokens", "input_tokens": 42}


async def test_models(canned: Canned) -> None:
    rows = [{"id": "gpt-6.2-sol", "object": "model", "owned_by": "openai"}, {"id": "o9"}]
    canned.add({"object": "list", "data": rows})
    async with responses(canned) as p:
        models = await p.models()
    assert canned.last["method"] == "GET"
    assert canned.last["path"] == "/v1/models"
    assert [m.id for m in models] == ["gpt-6.2-sol", "o9"]
    assert models[0].raw == rows[0]


# -- embeddings -----------------------------------------------------------------------


async def test_embeddings_decode_base64(canned: Canned) -> None:
    vec = array("f", [0.5, -1.0, 2.25])
    canned.add(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"index": 1, "embedding": base64.b64encode(array("f", [1.0]).tobytes()).decode()},
                {"index": 0, "embedding": base64.b64encode(vec.tobytes()).decode()},
            ],
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
        }
    )
    async with responses(canned) as p:
        out = await p.model("text-embedding-3-small").embed(["a", "b"], dimensions=0)
    assert canned.last["path"] == "/v1/embeddings"
    assert canned.last["body"] == {
        "model": "text-embedding-3-small",
        "input": ["a", "b"],
        "encoding_format": "base64",
        "dimensions": 0,
    }
    assert out.vectors == [vec, array("f", [1.0])]
    assert out.usage.input == 4
    assert out.usage.raw == {"prompt_tokens": 4, "total_tokens": 4}
    assert out.model == "text-embedding-3-small"
    assert out.raw["data"] == [{"index": 0}, {"index": 1}]


async def test_embeddings_as_floats(canned: Canned) -> None:
    canned.add({"data": [{"index": 0, "embedding": [0.5, 1.5]}]})
    p = ai.Provider(
        ResponsesAdapter(base64_embeddings=False),
        base_url="https://api.openai.com/v1",
        api_key="k",
        transport=canned.transport,
        max_retries=0,
    )
    async with p:
        out = await p.model("e").embed(["a"])
    assert canned.last["body"] == {"model": "e", "input": ["a"]}
    assert out[0] == array("f", [0.5, 1.5])


# -- images ---------------------------------------------------------------------------


async def test_image_generation(canned: Canned) -> None:
    answer = {
        "created": 1,
        "output_format": "jpeg",
        "data": [{"b64_json": PNG, "revised_prompt": "a cat"}, {"url": "https://x.test/2.png"}],
        "usage": {"input_tokens": 10, "output_tokens": 300},
    }
    canned.add(answer)
    async with responses(canned) as p:
        result = await p.model("gpt-image-2").image(
            "a cat", size="1024x1024", quality="high", n=2, background="transparent", format="jpeg"
        )
    assert canned.last["path"] == "/v1/images/generations"
    assert canned.last["body"] == {
        "model": "gpt-image-2",
        "prompt": "a cat",
        "n": 2,
        "size": "1024x1024",
        "quality": "high",
        "background": "transparent",
        "output_format": "jpeg",
    }
    first, second = result.images
    assert first.media_type == "image/jpeg"
    assert first.data == b"\x89PNG-bytes"
    assert second.url == "https://x.test/2.png"
    assert (result.usage.input, result.usage.output) == (10, 300)
    assert result.raw["data"][0]["revised_prompt"] == "a cat"
    assert result.raw["data"][0]["b64_json"] is result.images[0].base64()  # shared, not copied
    assert answer["data"][0]["b64_json"] == PNG  # the answer itself is not changed


async def test_image_edit(canned: Canned) -> None:
    canned.add({"data": [{"b64_json": PNG}]})
    async with responses(canned) as p:
        result = await p.model("gpt-image-2").image(
            "add a hat", images=Image(b"cat", "image/png"), mask=Image(b"m", "image/png"), n=0
        )
    assert canned.last["path"] == "/v1/images/edits"
    assert canned.last["body"] == {
        "model": "gpt-image-2",
        "prompt": "add a hat",
        "n": 0,
        "images": [{"image_url": "data:image/png;base64,Y2F0"}],
        "mask": {"image_url": "data:image/png;base64,bQ=="},
    }
    assert result.image.media_type == "image/png"


def test_image_helpers() -> None:
    assert image_type(None) == "image/png"
    assert image_type("jpg") == "image/jpeg"
    assert image_type("webp") == "image/webp"
    call = ImageCall("m", "p", images=(Image(b"x", "image/png"),))
    with pytest.raises(ValueError, match="edits no images"):
        image_request(call, edits=False)
    assert image_request(ImageCall("m", "p")).body == {"model": "m", "prompt": "p"}


# -- audio ----------------------------------------------------------------------------


async def test_transcribe(canned: Canned) -> None:
    answer = {
        "text": "hello",
        "language": "english",
        "duration": 1.5,
        "segments": [{"id": 0, "text": "hello"}],
        "usage": {"type": "duration", "seconds": 2},
    }
    canned.add(answer, {"text": "hi"})
    async with responses(canned) as p:
        model = p.model("gpt-5-transcribe")
        out = await model.transcribe(
            Audio(b"RIFFwav", "audio/wav", "talk.wav"), language="en", prompt="", detailed=True
        )
        await model.transcribe(Audio(b"ID3", "audio/mpeg"))
    first, second = canned.requests
    assert first["path"] == "/v1/audio/transcriptions"
    body = first["body"]
    assert isinstance(body, bytes)
    for piece in (
        b'name="model"\r\n\r\ngpt-5-transcribe',
        b'name="response_format"\r\n\r\nverbose_json',
        b'name="language"\r\n\r\nen',
        b'name="prompt"\r\n\r\n\r\n',
        b'filename="talk.wav"',
        b"RIFFwav",
    ):
        assert piece in body
    assert b'name="response_format"\r\n\r\njson' in second["body"]
    assert b'filename="audio.mp3"' in second["body"]
    assert b'name="language"' not in second["body"]
    assert (out.text, out.language, out.duration) == ("hello", "english", 1.5)
    assert out.segments == [{"id": 0, "text": "hello"}]
    assert out.raw == answer
    assert out.usage.raw == answer["usage"]


async def test_speak(canned: Canned) -> None:
    canned.add(Answer(raw=b"OggS..."), Answer(raw=b"???"))
    async with responses(canned) as p:
        model = p.model("gpt-5-tts")
        audio = await model.speak(
            "Hello", voice="marin", format="opus", instructions="Cheerful.", speed=0
        )
        bare = await model.speak("Hi", voice="cedar")
    first, second = canned.requests
    assert first["path"] == "/v1/audio/speech"
    assert first["body"] == {
        "model": "gpt-5-tts",
        "input": "Hello",
        "voice": "marin",
        "instructions": "Cheerful.",
        "response_format": "opus",
        "speed": 0,
    }
    assert second["body"] == {"model": "gpt-5-tts", "input": "Hi", "voice": "cedar"}
    assert (audio.data, audio.media_type, audio.name) == (b"OggS...", "audio/ogg", "speech.opus")
    # No header type and no format asked: the bytes are not given a guessed type.
    assert (bare.media_type, bare.name) == ("application/octet-stream", "speech")


def test_speech_reads_content_type() -> None:
    call = SpeechCall("m", "t", "v")
    audio = speech(b"ID3", {"content-type": "audio/mpeg"}, call)
    assert (audio.media_type, audio.name) == ("audio/mpeg", "speech.mp3")
    pcm = speech(b"\0\0", {}, SpeechCall("m", "t", "v", format="pcm"))
    assert (pcm.media_type, pcm.name) == ("audio/pcm;rate=24000", "speech.pcm")
    wav = speech(b"RIFF", {"content-type": "audio/wav"}, SpeechCall("m", "t", "v", format="mp3"))
    assert wav.media_type == "audio/wav"  # the header wins
