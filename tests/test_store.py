"""`ai.dumps`, `ai.loads`, `ai.pending_calls`: a conversation kept as JSON text."""

from typing import Any, cast

import pytest
from stario.json import dumps as json_dumps
from stario.json import dumps_bytes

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
    user,
)
from stario_aiwire.testing import Wire, call, fake, turn, web_search

PNG = b"\x89PNG\r\n\x1a\nfake"
WIRES: list[Wire] = ["anthropic", "openai", "chat", "gemini"]


async def history(wire: Wire) -> list[Message]:
    """A conversation with every part the wire carries: user media, a reply
    with thinking (and its signature), tool calls and vendor blocks, a tool
    result with an image, and a streamed reply."""
    images = [Image(PNG, "image/png")] if wire in ("openai", "gemini") else []
    blocks = [web_search("oslo", ["https://met.no"])] if wire != "chat" else []
    vendor = fake(
        turn("Checking.", thinking="Look it up.", signature="sig-1",
             calls=[call("weather", city="Oslo")], blocks=blocks, images=images),
        turn("Sunny.", thinking="Done.", signature="sig-2"),
        wire=wire,
    )  # fmt: skip
    first: list[Any] = [
        "Look at this",
        Image(PNG, "image/png"),
        Image(url="https://i.test/cat.png", media_type="image/png"),
        Document(b"%PDF-1.7", "application/pdf", "a.pdf"),
        Text("A manual.", cache=True),
    ]
    if wire in ("chat", "gemini"):
        first.append(Audio(b"RIFF....", "audio/wav", "a.wav"))
    async with vendor:
        model = vendor.model("fake")
        one = await model.generate([user(*first)])
        assert one.tool_calls
        result = ToolResult(
            one.tool_calls[0].id, ("sunny", Image(PNG, "image/png")), name="weather"
        )
        so_far = [ai.system("Be brief."), user(*first), one.message, user(result)]
        async with model.stream(so_far) as s:
            two = await s.final()
    return [*so_far, two.message, user("Thanks.")]


@pytest.mark.parametrize("wire", WIRES)
async def test_a_round_trip_sends_the_same_bytes(wire: Wire) -> None:
    messages = await history(wire)
    text = ai.dumps(messages)
    again = ai.loads(text)
    assert ai.dumps(again) == text
    async with fake(wire=wire) as p:
        model = p.model("fake", thinking=wire != "chat")
        for stream in (False, True):
            before = dumps_bytes(model.request(messages, stream=stream).body)
            after = dumps_bytes(model.request(again, stream=stream).body)
            assert after == before
    signature = {"anthropic": b"sig-1", "openai": b"sig-1", "gemini": b"sig-1", "chat": b""}
    assert signature[wire] in before  # thinking signatures go back to their vendor


def test_every_part_keeps_its_fields() -> None:
    raw = {"type": "zzz", "data": [1, {"x": None}], "signature": "s"}
    parts = (
        "plain",
        Text("t", "anthropic", {"type": "text", "text": "t"}, cache=True),
        Image(base64="aW1n", media_type="image/png", vendor="gemini", raw={"inlineData": {}}),
        Image(url="https://i.test/a.png"),
        Audio(b"\x00\x01", "audio/L16;rate=24000", "s.pcm", vendor="gemini", raw=raw),
        Document(b"text", "text/plain"),
        ToolCall("c1", "f", {"a": [1, 2]}, '{"a": [1', "openai", raw),
        ToolResult("c1", "done"),
        ToolResult("c2", ("x", Image(PNG, "image/png")), is_error=True, name="f"),
        Thinking("why", "anthropic", {"type": "thinking", "thinking": "why", "signature": "s"}),
        Thinking("", "openai", {"type": "reasoning", "encrypted_content": "gAAA"}),
        VendorBlock("anthropic", raw),
    )
    (loaded,) = ai.loads(ai.dumps(Message("assistant", parts)))
    assert loaded.role == "assistant"
    for a, b in zip(parts, loaded.parts, strict=True):
        assert type(a) is type(b)
        if isinstance(a, str):
            assert a == b
            continue
        for name in ("text", "vendor", "raw", "cache", "id", "name", "arguments", "invalid",
                     "content", "is_error", "media_type", "url"):  # fmt: skip
            if hasattr(a, name) and not isinstance(a, Image | Audio | Document):
                assert getattr(a, name) == getattr(b, name), name
        if isinstance(a, Image | Audio | Document):
            b = cast(Any, b)
            assert (a.media_type, a.vendor, a.raw) == (b.media_type, b.vendor, b.raw)
            assert getattr(a, "url", None) == getattr(b, "url", None)
            if getattr(a, "url", None) is None:
                assert a.base64() == b.base64()
        if isinstance(a, Audio | Document):
            assert a.name == b.name  # type: ignore[union-attr]


def test_the_format_is_versioned_and_checked() -> None:
    text = ai.dumps([user("hi")])
    assert text.startswith('{"aiwire":1,')
    with pytest.raises(ai.AIWireError, match="format 2"):
        ai.loads(text.replace('"aiwire":1', '"aiwire":2'))
    for bad in ("not json", "[]", json_dumps({"aiwire": 1, "messages": [{"role": "user"}]}),
                json_dumps({"aiwire": 1, "messages": [{"role": "user", "parts": [{"type": "x"}]}]})):  # fmt: skip
        with pytest.raises(ai.AIWireError):
            ai.loads(bad)


def test_pending_calls_are_the_unanswered_ones() -> None:
    a, b = ToolCall("a", "f", {}), ToolCall("b", "g", {})
    messages = [user("go"), Message("assistant", ("ok", a, b))]
    assert ai.pending_calls(messages) == [a, b]
    messages.append(user(ToolResult("a", "done")))
    assert ai.pending_calls(messages) == [b]
    messages.append(user(ToolResult("b", "done")))
    assert ai.pending_calls(messages) == []
    assert ai.pending_calls([user("hi")]) == []
    assert ai.pending_calls(ai.loads(ai.dumps(messages[:2]))) == [a, b]


async def test_a_loop_resumes_from_saved_text() -> None:
    """Tool approval across requests: save after the model asks, load in the
    next request, run the approved call, and go on."""

    def weather(city: str) -> str:
        """The weather."""
        return f"sunny in {city}"

    vendor = fake(call("weather", city="Oslo"), "It is sunny in Oslo.")
    async with vendor:
        model = vendor.model("fake")
        reply = await model.generate("Weather in Oslo?", tools=[weather])
        saved = ai.dumps([user("Weather in Oslo?"), reply.message])
        messages = ai.loads(saved)  # a later request
        results = await ai.call_tools(ai.pending_calls(messages), [weather])
        run = await model.run([*messages, results], tools=[weather])
    assert run.text == "It is sunny in Oslo."
    sent = vendor.last["messages"]
    assert sent[1] == {"role": "assistant", "content": [cast(Any, reply.message.parts[0]).raw]}
