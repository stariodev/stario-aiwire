"""The Gemini adapter: request shapes, parts with their raw, thought signatures,
function calls with and without ids, streaming chunks, and every endpoint."""

from __future__ import annotations

import base64
import copy
from array import array
from dataclasses import dataclass
from typing import Any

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
from tests.conftest import Answer, Canned, sse

PATH = "/v1beta/models/gemini-4-neon:generateContent"

PARTS = [
    {"text": "Considering.", "thought": True, "thoughtSignature": "SIGT"},
    {
        "functionCall": {"id": "fc1", "name": "weather", "args": {"city": "Oslo"}},
        "thoughtSignature": "SIG1",
    },
    {"functionCall": {"id": "fc2", "name": "weather", "args": {"city": "Rome"}}},
]
RESPONSE = {
    "responseId": "r1",
    "modelVersion": "gemini-4-neon-001",
    "candidates": [
        {
            "content": {"role": "model", "parts": PARTS},
            "finishReason": "STOP",
            "groundingMetadata": {"webSearchQueries": ["oslo weather"]},
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 30,
        "toolUsePromptTokenCount": 4,
        "cachedContentTokenCount": 10,
        "candidatesTokenCount": 5,
        "thoughtsTokenCount": 15,
    },
}


def provider(canned: Canned) -> ai.Provider:
    return ai.gemini("gk", transport=canned.transport, max_retries=0)


def answer(parts: list[dict[str, Any]], finish: str | None = "STOP", **top: Any) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish is not None:
        candidate["finishReason"] = finish
    return {"candidates": [candidate], **top}


# -- requests ------------------------------------------------------------------------


async def test_request_shape_and_zero_values(canned: Canned) -> None:
    canned.add(answer([{"text": "hi"}]))
    async with provider(canned) as p:
        model = p.model(
            "models/gemini-4-neon",
            system="S",
            max_tokens=0,
            temperature=0,
            stop_sequences=["END"],
            effort="low",
            thinking=True,
            cache=True,  # implicit caching: nothing to send
        )
        await model.generate("Hello")
    req = canned.last
    assert req["method"] == "POST"
    assert req["path"] == PATH
    assert req["headers"]["x-goog-api-key"] == "gk"
    assert req["body"] == {
        "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
        "systemInstruction": {"parts": [{"text": "S"}]},
        "generationConfig": {
            "maxOutputTokens": 0,
            "temperature": 0,
            "stopSequences": ["END"],
            "thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": True},
        },
    }


async def test_unset_options_send_nothing(canned: Canned) -> None:
    canned.add(answer([{"text": "hi"}]))
    async with provider(canned) as p:
        await p.model("gemini-4-neon").generate("Hello")
    assert canned.last["body"] == {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}


@pytest.mark.parametrize(
    ("choice", "config"),
    [
        ("auto", {"functionCallingConfig": {"mode": "AUTO"}}),
        ("none", {"functionCallingConfig": {"mode": "NONE"}}),
        ("required", {"functionCallingConfig": {"mode": "ANY"}}),
        (
            "lookup",
            {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}},
        ),
        (
            {"functionCallingConfig": {"mode": "VALIDATED"}},
            {"functionCallingConfig": {"mode": "VALIDATED"}},
        ),
    ],
)
async def test_tools_and_tool_choice(canned: Canned, choice: Any, config: Any) -> None:
    @ai.tool
    def lookup(name: str) -> str:
        """Find a city."""
        return name

    canned.add(answer([{"text": "ok"}]))
    async with provider(canned) as p:
        await p.model("gemini-4-neon").generate(
            "x", tools=[lookup, {"googleSearch": {}}], tool_choice=choice
        )
    body = canned.last["body"]
    assert body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "lookup",
                    "description": "Find a city.",
                    "parametersJsonSchema": lookup.parameters,
                }
            ]
        },
        {"googleSearch": {}},
    ]
    assert body["toolConfig"] == config


async def test_structured_output(canned: Canned) -> None:
    @dataclass
    class City:
        name: str
        population: int

    canned.add(answer([{"text": '{"name": "Oslo", "population": 700000}'}]))
    async with provider(canned) as p:
        city = await p.model("gemini-4-neon").extract(City, "Oslo")
    assert city == City("Oslo", 700000)
    config = canned.last["body"]["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"]["required"] == ["name", "population"]


async def test_system_message_later_raises_before_a_request(canned: Canned) -> None:
    async with provider(canned) as p:
        model = p.model("gemini-4-neon")
        with pytest.raises(ValueError, match="system message after the first turn"):
            await model.generate([user("a"), assistant("b"), system("be brief")])
        # Leading system messages are the system instruction.
        req = model.request([system("one"), user("a")], system="zero")
    assert req.body is not None
    assert req.body["systemInstruction"] == {"parts": [{"text": "zero\n\none"}]}
    assert canned.requests == []


async def test_other_vendors_parts_are_translated(canned: Canned) -> None:
    canned.add(answer([{"text": "ok"}]))
    png = Image(b"\x89PNG", "image/png")
    history = [
        user(
            "Look:",
            png,
            Image.from_url("gs://bucket/cat.jpg", "image/jpeg"),
            Image.from_url("https://example.com/cat"),
            Document(b"%PDF", "application/pdf"),
            Audio(b"RIFF", "audio/wav"),
            "",
        ),
        assistant(
            Thinking("hmm", "anthropic", {"type": "thinking", "signature": "x"}),
            Text("Calling.", "anthropic", {"type": "text", "text": "Calling."}),
            ToolCall("t1", "weather", {"city": "Oslo"}, None, "anthropic", {"type": "tool_use"}),
            VendorBlock("anthropic", {"type": "server_tool_use"}),
        ),
        user(ToolResult("t1", ("cold", png), is_error=True)),
    ]
    async with provider(canned) as p:
        await p.model("gemini-4-neon").generate(history)
    contents = canned.last["body"]["contents"]
    b64 = base64.b64encode
    assert contents == [
        {
            "role": "user",
            "parts": [
                {"text": "Look:"},
                {"inlineData": {"mimeType": "image/png", "data": b64(b"\x89PNG").decode()}},
                {"fileData": {"fileUri": "gs://bucket/cat.jpg", "mimeType": "image/jpeg"}},
                {"fileData": {"fileUri": "https://example.com/cat"}},
                {"inlineData": {"mimeType": "application/pdf", "data": b64(b"%PDF").decode()}},
                {"inlineData": {"mimeType": "audio/wav", "data": b64(b"RIFF").decode()}},
            ],
        },
        {
            "role": "model",
            "parts": [
                {"text": "Calling."},
                {"functionCall": {"id": "t1", "name": "weather", "args": {"city": "Oslo"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "t1",
                        "name": "weather",
                        "response": {"error": "cold"},
                    }
                },
                {"inlineData": {"mimeType": "image/png", "data": b64(b"\x89PNG").decode()}},
            ],
        },
    ]


async def test_tool_result_without_a_known_name_raises(canned: Canned) -> None:
    async with provider(canned) as p:
        model = p.model("gemini-4-neon")
        with pytest.raises(ValueError, match="tool's name"):
            await model.generate([user(ToolResult("nope", "x"))])
        req = model.request([user(ToolResult("nope", "x", name="given"))])
    assert req.body is not None
    assert req.body["contents"][0]["parts"] == [
        {"functionResponse": {"id": "nope", "name": "given", "response": {"result": "x"}}}
    ]
    assert canned.requests == []


# -- replies -------------------------------------------------------------------------


async def test_reply_parts_raw_usage_and_round_trip(canned: Canned) -> None:
    sent = copy.deepcopy(RESPONSE)
    canned.add(
        sent, answer([{"text": "Both cold.", "thoughtSignature": "SIG2"}]), answer([{"text": "."}])
    )
    async with provider(canned) as p:
        model = p.model("gemini-4-neon")
        reply = await model.generate("Weather?")
        assert reply.raw == RESPONSE
        assert (reply.stop, reply.stop_raw) == ("tool_calls", "STOP")
        assert (reply.model, reply.id) == ("gemini-4-neon-001", "r1")
        assert reply.thinking == "Considering."
        parts = reply.message.parts
        assert parts[0] == Thinking("Considering.", "gemini")
        assert [p.raw for p in parts] == PARTS  # type: ignore[union-attr]
        assert reply.tool_calls == [
            ToolCall("fc1", "weather", {"city": "Oslo"}, None, "gemini"),
            ToolCall("fc2", "weather", {"city": "Rome"}, None, "gemini"),
        ]
        usage = reply.usage
        assert (usage.input, usage.output, usage.cache_read, usage.reasoning) == (34, 20, 10, 15)
        assert usage.raw == RESPONSE["usageMetadata"]

        final = await model.generate(
            [
                user("Weather?"),
                reply.message,
                user(ToolResult("fc1", "cold"), ToolResult("fc2", "mild")),
            ]
        )
        assert final.text == "Both cold."
        assert final.message.parts[0].raw == {"text": "Both cold.", "thoughtSignature": "SIG2"}  # type: ignore[union-attr]
        assert final.stop == "end"
        await model.generate([user("Weather?"), final.message, user("And now?")])
    contents = canned.requests[1]["body"]["contents"]
    # The model turn goes back exactly as received, signatures included.
    assert contents[1] == {"role": "model", "parts": PARTS}
    assert contents[2]["parts"] == [
        {"functionResponse": {"id": "fc1", "name": "weather", "response": {"result": "cold"}}},
        {"functionResponse": {"id": "fc2", "name": "weather", "response": {"result": "mild"}}},
    ]
    assert canned.last["body"]["contents"][1]["parts"] == [
        {"text": "Both cold.", "thoughtSignature": "SIG2"}
    ]


async def test_calls_without_ids_get_one_and_do_not_send_it(canned: Canned) -> None:
    raw_call = {"functionCall": {"name": "f", "args": {}}, "thoughtSignature": "S"}
    canned.add(answer([raw_call]), answer([{"text": "ok"}]))
    async with provider(canned) as p:
        model = p.model("gemini-2.5-flash")
        reply = await model.generate("x")
        call = reply.tool_calls[0]
        assert call.id.startswith("call_")
        assert (call.name, call.arguments, call.raw) == ("f", {}, raw_call)
        await model.generate([user("x"), reply.message, user(ToolResult(call.id, "done"))])
    contents = canned.last["body"]["contents"]
    assert contents[1]["parts"] == [raw_call]
    assert contents[2]["parts"] == [
        {"functionResponse": {"name": "f", "response": {"result": "done"}}}
    ]


async def test_images_and_other_parts_in_a_reply(canned: Canned) -> None:
    data = base64.b64encode(b"\x89PNG").decode()
    image = {"inlineData": {"mimeType": "image/png", "data": data}, "thoughtSignature": "SI"}
    thought_image = {"inlineData": {"mimeType": "image/png", "data": data}, "thought": True}
    code = {"executableCode": {"language": "PYTHON", "code": "print(1)"}}
    sound = {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": "AAAA"}}
    canned.add(answer([thought_image, image, code, sound]), answer([{"text": "ok"}]))
    async with provider(canned) as p:
        model = p.model("gemini-4-neon-image")
        reply = await model.generate("draw")
        await model.generate([user("draw"), reply.message, user("more")])
    parts = reply.message.parts
    assert len(parts) == 3
    assert parts[0] == Image(b"\x89PNG", "image/png")
    assert (parts[0].vendor, parts[0].raw) == ("gemini", image)  # type: ignore[union-attr]
    assert parts[1] == VendorBlock("gemini", code)
    assert parts[2].raw == sound  # type: ignore[union-attr]
    assert canned.last["body"]["contents"][1]["parts"] == [image, code, sound]


@pytest.mark.parametrize(
    ("data", "stop", "stop_raw"),
    [
        (answer([{"text": "x"}], "MAX_TOKENS"), "max_tokens", "MAX_TOKENS"),
        (answer([], "SAFETY"), "content_filter", "SAFETY"),
        (answer([], "IMAGE_PROHIBITED_CONTENT"), "content_filter", "IMAGE_PROHIBITED_CONTENT"),
        (answer([{"text": "x"}], "MALFORMED_FUNCTION_CALL"), "other", "MALFORMED_FUNCTION_CALL"),
        (answer([{"text": "x"}], None), "other", ""),
        (
            {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
            "refusal",
            "PROHIBITED_CONTENT",
        ),
    ],
)
async def test_stop_reasons(canned: Canned, data: Any, stop: str, stop_raw: str) -> None:
    canned.add(data)
    async with provider(canned) as p:
        reply = await p.model("gemini-4-neon").generate("x")
    assert (reply.stop, reply.stop_raw) == (stop, stop_raw)
    assert reply.raw == data


async def test_http_error(canned: Canned) -> None:
    error = {"error": {"code": 400, "message": "bad model", "status": "INVALID_ARGUMENT"}}
    canned.add(Answer(400, error))
    async with provider(canned) as p:
        with pytest.raises(ai.BadRequestError) as caught:
            await p.model("nope").generate("x")
    assert (caught.value.kind, caught.value.message, caught.value.vendor) == (
        "INVALID_ARGUMENT",
        "bad model",
        "gemini",
    )


# -- streams -------------------------------------------------------------------------

USAGE = {"promptTokenCount": 2, "candidatesTokenCount": 3, "thoughtsTokenCount": 1}


def chunk(parts: list[dict[str, Any]], finish: str | None = None, **top: Any) -> dict[str, Any]:
    return answer(parts, finish, **top)


async def test_stream_merges_text_and_keeps_late_signature(canned: Canned) -> None:
    grounding = {"candidates": [{"groundingMetadata": {"webSearchQueries": ["q"]}}]}
    final = chunk(
        [{"text": "", "thoughtSignature": "SIGT"}],
        "STOP",
        usageMetadata=USAGE,
        modelVersion="gemini-4-neon-001",
        responseId="r9",
    )
    events = [
        chunk([{"text": "Hm", "thought": True}]),
        chunk([{"text": "m.", "thought": True, "thoughtSignature": "SIGA"}]),
        chunk([{"text": "Hel"}], responseId="r9"),
        chunk([{"text": "lo"}]),
        grounding,
        final,
    ]
    canned.add(sse(*events))
    async with provider(canned) as p, p.model("gemini-4-neon").stream("x") as s:
        got = [e async for e in s]
    assert canned.last["path"] == "/v1beta/models/gemini-4-neon:streamGenerateContent"
    assert canned.last["query"] == "alt=sse"
    assert got == [
        ai.ThinkingDelta("Hm"),
        ai.ThinkingDelta("m."),
        ai.TextDelta("Hel"),
        ai.VendorEvent("chunk", events[2]),  # it also carried responseId
        ai.TextDelta("lo"),
        ai.VendorEvent("chunk", grounding),
        ai.VendorEvent("chunk", final),
    ]
    reply = s.reply
    parts = [
        {"text": "Hmm.", "thought": True, "thoughtSignature": "SIGA"},
        {"text": "Hello", "thoughtSignature": "SIGT"},
    ]
    assert reply.raw == {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": "STOP",
                "groundingMetadata": {"webSearchQueries": ["q"]},
            }
        ],
        "usageMetadata": USAGE,
        "modelVersion": "gemini-4-neon-001",
        "responseId": "r9",
    }
    assert reply.message.parts == (Thinking("Hmm.", "gemini"), Text("Hello", "gemini"))
    assert [p.raw for p in reply.message.parts] == parts  # type: ignore[union-attr]
    assert (reply.stop, reply.usage.output, reply.model, reply.id) == (
        "end",
        4,
        "gemini-4-neon-001",
        "r9",
    )
    # The same JSON, unstreamed, gives the same reply.
    canned.add(reply.raw)
    async with provider(canned) as p:
        plain = await p.model("gemini-4-neon").generate("x")
    assert plain.message.parts == reply.message.parts
    assert (plain.stop, plain.usage, plain.model, plain.id) == (
        reply.stop,
        reply.usage,
        reply.model,
        reply.id,
    )


async def test_stream_function_calls(canned: Canned) -> None:
    canned.add(
        sse(
            chunk([PARTS[1]]),
            chunk([PARTS[2]], "STOP", usageMetadata=USAGE),
        )
    )
    async with provider(canned) as p, p.model("gemini-4-neon").stream("x") as s:
        got = [e async for e in s]
    assert got[:2] == [
        ai.ToolCallDelta(0, "fc1", "weather", '{"city":"Oslo"}'),
        ai.ToolCallDelta(1, "fc2", "weather", '{"city":"Rome"}'),
    ]
    # The last chunk also carried the finish reason and usage: a VendorEvent too.
    assert [type(e) for e in got[2:]] == [ai.VendorEvent]
    reply = s.reply
    assert reply.stop == "tool_calls"
    assert [c.raw for c in reply.tool_calls] == PARTS[1:]
    assert [c.id for c in reply.tool_calls] == ["fc1", "fc2"]


async def test_stream_cut_short(canned: Canned) -> None:
    canned.add(sse(chunk([{"text": "Hel"}])))
    async with provider(canned) as p, p.model("gemini-4-neon").stream("x") as s:
        with pytest.raises(ai.StreamEndedError) as caught:
            async for _ in s:
                pass
    reply = caught.value.reply
    assert reply is not None
    assert (reply.text, reply.stop) == ("Hel", "other")


async def test_stream_error_chunk(canned: Canned) -> None:
    error = {"error": {"code": 500, "message": "boom", "status": "INTERNAL"}}
    canned.add(sse(chunk([{"text": "a"}]), error))
    async with provider(canned) as p, p.model("gemini-4-neon").stream("x") as s:
        with pytest.raises(ai.APIError) as caught:
            async for _ in s:
                pass
    assert (caught.value.message, caught.value.kind, caught.value.status) == (
        "boom",
        "INTERNAL",
        None,
    )


async def test_stream_blocked_prompt(canned: Canned) -> None:
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": USAGE}
    canned.add(sse(blocked))
    async with provider(canned) as p, p.model("gemini-4-neon").stream("x") as s:
        got = [e async for e in s]
    assert got == [ai.VendorEvent("chunk", blocked)]
    assert (s.reply.stop, s.reply.stop_raw) == ("refusal", "SAFETY")
    assert s.reply.raw == blocked


# -- tokens, embeddings, models --------------------------------------------------------


async def test_count_tokens(canned: Canned) -> None:
    canned.add({"totalTokens": 42, "promptTokensDetails": []})
    async with provider(canned) as p:
        count = await p.model("gemini-4-neon").count_tokens("Hello", system="S")
    assert (int(count), count.raw) == (42, {"totalTokens": 42, "promptTokensDetails": []})
    assert canned.last["path"] == "/v1beta/models/gemini-4-neon:countTokens"
    assert canned.last["body"] == {
        "generateContentRequest": {
            "model": "models/gemini-4-neon",
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}],
            "systemInstruction": {"parts": [{"text": "S"}]},
        }
    }


async def test_embeddings(canned: Canned) -> None:
    canned.add({"embeddings": [{"values": [0.25, 0.5]}, {"values": [1.0, 0.0]}]})
    async with provider(canned) as p:
        out = await p.model("gemini-embedding-2").embed(["a", "b"], dimensions=0)
    assert canned.last["path"] == "/v1beta/models/gemini-embedding-2:batchEmbedContents"
    assert canned.last["body"]["requests"] == [
        {
            "model": "models/gemini-embedding-2",
            "content": {"parts": [{"text": "a"}]},
            "embedContentConfig": {"outputDimensionality": 0},
        },
        {
            "model": "models/gemini-embedding-2",
            "content": {"parts": [{"text": "b"}]},
            "embedContentConfig": {"outputDimensionality": 0},
        },
    ]
    assert out.vectors == [array("f", [0.25, 0.5]), array("f", [1.0, 0.0])]
    assert out.raw == {"embeddings": [{}, {}]}  # the values live in out.vectors


async def test_models_pages(canned: Canned) -> None:
    canned.add(
        {
            "models": [
                {
                    "name": "models/gemini-4-neon",
                    "displayName": "Gemini 4 Neon",
                    "inputTokenLimit": 1048576,
                    "outputTokenLimit": 65536,
                }
            ],
            "nextPageToken": "a/b+c",
        },
        {"models": [{"name": "models/gemini-embedding-2"}]},
    )
    async with provider(canned) as p:
        models = await p.models()
    assert [(m.id, m.name, m.input_tokens, m.output_tokens) for m in models] == [
        ("gemini-4-neon", "Gemini 4 Neon", 1048576, 65536),
        ("gemini-embedding-2", "", None, None),
    ]
    assert models[1].raw == {"name": "models/gemini-embedding-2"}
    assert [r["method"] for r in canned.requests] == ["GET", "GET"]
    assert canned.requests[0]["query"] == "pageSize=1000"
    assert canned.requests[1]["query"] == "pageSize=1000&pageToken=a%2Fb%2Bc"


# -- images, speech, transcription ------------------------------------------------------


async def test_image_generation(canned: Canned) -> None:
    data = base64.b64encode(b"\x89PNG").decode()
    image = {"inlineData": {"mimeType": "image/png", "data": data}}
    sent = answer([{"text": "Here."}, image], usageMetadata=USAGE, modelVersion="img-1")
    canned.add(sent)
    async with provider(canned) as p:
        out = await p.model("gemini-4-neon-image").image(
            "a cat",
            images=Image(b"in", "image/jpeg"),
            size="2K",
            aspect_ratio="16:9",
            background="transparent",
            n=1,
        )
    assert canned.last["path"] == "/v1beta/models/gemini-4-neon-image:generateContent"
    assert canned.last["body"] == {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "a cat"},
                    {"inlineData": {"mimeType": "image/jpeg", "data": "aW4="}},
                ],
            }
        ],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K", "background": "TRANSPARENT"},
        },
    }
    assert out.image == Image(b"\x89PNG", "image/png")
    assert out.image.raw == image
    assert (out.text, out.model, out.usage.output, out.raw) == ("Here.", "img-1", 4, sent)


async def test_image_refusal_and_no_fields(canned: Canned) -> None:
    canned.add(answer([], "IMAGE_SAFETY"))
    async with provider(canned) as p:
        model = p.model("gemini-4-neon-image")
        options: list[dict[str, Any]] = [{"quality": "high"}, {"format": "png"}, {"n": 2}]
        for option in options:
            with pytest.raises(ValueError, match="no field for"):
                await model.image("a cat", **option)
        with pytest.raises(ValueError, match="mask"):
            await model.image("a cat", mask=Image(b"m", "image/png"))
        assert canned.requests == []
        with pytest.raises(ai.RefusalError, match="IMAGE_SAFETY"):
            await model.image("a cat")


async def test_speech(canned: Canned) -> None:
    pcm = {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": "AAEC"}}
    canned.add(answer([pcm]))
    async with provider(canned) as p:
        audio = await p.model("gemini-4-flash-tts").speak("Say cheerfully: hi", voice="Kore")
    assert canned.last["body"] == {
        "contents": [{"role": "user", "parts": [{"text": "Say cheerfully: hi"}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}},
        },
    }
    assert (audio.media_type, audio.data, audio.name) == (
        "audio/L16;codec=pcm;rate=24000",
        b"\x00\x01\x02",
        "speech",
    )
    assert (audio.vendor, audio.raw) == ("gemini", pcm)
    assert audio.to_wav().data[:4] == b"RIFF"


async def test_speech_no_fields_and_no_audio(canned: Canned) -> None:
    canned.add(answer([{"text": "no"}]))
    async with provider(canned) as p:
        model = p.model("gemini-4-flash-tts")
        options: list[dict[str, Any]] = [
            {"instructions": "warmly"},
            {"speed": 1.2},
            {"format": "mp3"},
        ]
        for option in options:
            with pytest.raises(ValueError, match="no field for"):
                await model.speak("hi", voice="Kore", **option)
        assert canned.requests == []
        with pytest.raises(ai.AIWireError, match="holds no audio"):
            await model.speak("hi", voice="Kore")


async def test_no_transcription_route(canned: Canned) -> None:
    async with provider(canned) as p:
        with pytest.raises(ai.AIWireError, match="speech-to-text"):
            await p.model("gemini-4-neon").transcribe(Audio(b"RIFF", "audio/wav"))
    assert canned.requests == []
