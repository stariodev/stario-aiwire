"""Shared pieces: the request matrix (vendor-neutral prompts and options),
JSON Schema validation with readable errors, and a tiny result table.

Builds requests with stario_aiwire WITHOUT sending them."""

from __future__ import annotations

import json
import struct
import sys
import traceback
import zlib
from dataclasses import dataclass
from typing import Any, Literal

import jsonschema
from jsonschema import Draft202012Validator

import stario_aiwire as ai
from stario_aiwire import (
    Audio,
    Document,
    Image,
    Text,
    ToolCall,
    ToolResult,
    assistant,
    system,
    user,
)
from stario_aiwire.vendors._base import ImageCall, SpeechCall, TranscribeCall


def _png() -> bytes:
    raw = b"\x00\xff\x00\x00"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


PNG = Image(_png(), "image/png")
URL_IMG = Image(url="https://upload.wikimedia.org/wikipedia/commons/a/a7/Camponotus_flavomarginatus_ant.jpg")
URL_IMG_TYPED = Image(url="https://example.com/cat.jpg", media_type="image/jpeg")
PDF = Document(b"%PDF-1.4\n%fake\n", "application/pdf", "report.pdf")
PDF_NONAME = Document(b"%PDF-1.4\n%fake\n", "application/pdf")
TXT = Document(b"plain text doc", "text/plain", "notes.txt")
WAV = Audio(b"RIFF....WAVEfmt ", "audio/wav", "clip.wav")
MP3 = Audio(b"ID3....", "audio/mpeg", "clip.mp3")


@ai.tool
def weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """The weather now in a city.

    Args:
        city: The city name, in English.
    """
    return "sunny"


@ai.tool(strict=True)
def lookup(query: str, limit: int) -> str:
    """Look something up."""
    return "x"


@dataclass
class Item:
    name: str
    price: float


@dataclass
class Receipt:
    shop: str
    kind: Literal["food", "other"]
    items: list[Item]
    total: float | None


DICT_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "score": {"type": "number"}},
    "required": ["answer", "score"],
    "additionalProperties": False,
}

CALL = ToolCall("call_1", "weather", {"city": "Oslo"})
CALL2 = ToolCall("call_2", "lookup", {"query": "q", "limit": 3})


def chat_variants() -> list[tuple[str, Any, dict[str, Any]]]:
    """(label, prompt, options) for a chat model. `output` and `stream` are options too."""
    v: list[tuple[str, Any, dict[str, Any]]] = [
        ("plain", "Hello", {}),
        ("system=", "Hello", {"system": "Be brief."}),
        ("system msg leading", [system("Be brief."), user("Hello")], {}),
        ("system msg mid-conversation", [user("Hi"), assistant("Hello!"), system("Now be formal."), user("Go on")], {}),
        ("multi-turn", [user("Hi"), assistant("Hello!"), user("How are you?")], {}),
        ("multi-turn Text parts", [user(Text("Hi"), "and more"), assistant(Text("Hello!")), user("ok")], {}),
        ("image url", user("What is this?", URL_IMG), {}),
        ("image url typed", user("What is this?", URL_IMG_TYPED), {}),
        ("image bytes", user("What is this?", PNG), {}),
        ("pdf", user("Summarise", PDF), {}),
        ("pdf no name", user("Summarise", PDF_NONAME), {}),
        ("text document", user("Summarise", TXT), {}),
        ("audio wav", user("Transcribe", WAV), {}),
        ("audio mp3", user("Transcribe", MP3), {}),
        ("tools", "Weather in Oslo?", {"tools": [weather]}),
        ("tools strict", "Look it up", {"tools": [lookup]}),
        ("tool_choice auto", "Weather?", {"tools": [weather], "tool_choice": "auto"}),
        ("tool_choice required", "Weather?", {"tools": [weather], "tool_choice": "required"}),
        ("tool_choice named", "Weather?", {"tools": [weather, lookup], "tool_choice": "weather"}),
        ("tool_choice none", "Weather?", {"tools": [weather], "tool_choice": "none"}),
        (
            "tool result text",
            [user("Weather?"), assistant(CALL), user(ToolResult("call_1", "sunny, 20C"))],
            {"tools": [weather]},
        ),
        (
            "tool result error",
            [user("Weather?"), assistant(CALL), user(ToolResult("call_1", "ValueError: no city", True))],
            {"tools": [weather]},
        ),
        (
            "tool result with image",
            [user("Weather?"), assistant("Checking.", CALL), user(ToolResult("call_1", ("map:", PNG)))],
            {"tools": [weather]},
        ),
        (
            "two parallel tool results",
            [
                user("Both?"),
                assistant(CALL, CALL2),
                user(ToolResult("call_1", "sunny"), ToolResult("call_2", "found"), "thanks"),
            ],
            {"tools": [weather, lookup]},
        ),
        ("thinking=True", "Think", {"thinking": True}),
        ("effort=high", "Think", {"effort": "high"}),
        ("effort=low + thinking", "Think", {"effort": "low", "thinking": True}),
        ("output=dataclass", "Read receipt", {"output": Receipt}),
        ("output=dict schema", "Answer", {"output": DICT_SCHEMA}),
        ("stop_sequences", "Count", {"stop_sequences": ["END", "\n\n"]}),
        ("temperature", "Hi", {"temperature": 0.3}),
        ("temperature=0", "Hi", {"temperature": 0}),
        ("max_tokens", "Hi", {"max_tokens": 256}),
        ("cache=True", "Hi", {"cache": True, "system": "Long manual"}),
        ("Text(cache=True)", user(Text("Long manual", cache=True), "Question"), {}),
        ("stream", "Hi", {"stream": True}),
        ("stream + tools", "Weather?", {"stream": True, "tools": [weather]}),
        (
            "everything",
            [user("Hi", PNG), assistant("Hello"), user("Weather and a receipt?")],
            {
                "system": "Be brief.",
                "tools": [weather, lookup],
                "tool_choice": "auto",
                "max_tokens": 1000,
                "effort": "medium",
                "thinking": True,
            },
        ),
    ]
    return v


def build_chat(model: Any, prompt: Any, opts: dict[str, Any]):
    opts = dict(opts)
    output = opts.pop("output", None)
    stream = opts.pop("stream", False)
    return model.request(prompt, output=output, stream=stream, **opts)


def build_count(model: Any, prompt: Any, opts: dict[str, Any]):
    opts = dict(opts)
    opts.pop("output", None)
    opts.pop("stream", None)
    merged = model._merged(opts)
    return model.provider.adapter.count_request(model._call(prompt, merged, False))


def image_calls(name: str) -> list[tuple[str, ImageCall]]:
    return [
        ("generate", ImageCall(name, "A red fox")),
        ("generate size/quality/n/bg/format", ImageCall(name, "A red fox", size="1024x1024", quality="high", n=2, background="transparent", format="png")),
        ("generate aspect_ratio", ImageCall(name, "A red fox", aspect_ratio="16:9")),
        ("generate 2K", ImageCall(name, "A red fox", size="2K", aspect_ratio="16:9")),
        ("edit one image", ImageCall(name, "Make it night", images=(PNG,))),
        ("edit url image", ImageCall(name, "Make it night", images=(URL_IMG_TYPED,))),
        ("edit with mask", ImageCall(name, "Make it night", images=(PNG,), mask=PNG)),
        ("edit two images", ImageCall(name, "Combine", images=(PNG, PNG), size="1024x1024")),
    ]


def speech_calls(name: str) -> list[tuple[str, SpeechCall]]:
    return [
        ("speech", SpeechCall(name, "Ready.", "coral")),
        ("speech all options", SpeechCall(name, "Ready.", "coral", "mp3", "warm", 1.2)),
        ("speech pcm", SpeechCall(name, "Ready.", "alloy", "pcm")),
    ]


def transcribe_calls(name: str) -> list[tuple[str, TranscribeCall]]:
    return [
        ("transcribe", TranscribeCall(name, WAV)),
        ("transcribe language+prompt+detailed", TranscribeCall(name, MP3, "pl", "names: Adam", True)),
        ("transcribe no name", TranscribeCall(name, Audio(b"x", "audio/mpeg"))),
    ]


# -- validation ----------------------------------------------------------------------


def _leaves(err: jsonschema.ValidationError, out: list[jsonschema.ValidationError]) -> None:
    if err.context:
        for e in err.context:
            _leaves(e, out)
    else:
        out.append(err)


def explain(err: jsonschema.ValidationError) -> str:
    """The deepest errors of an anyOf/oneOf failure, by the longest path."""
    leaves: list[jsonschema.ValidationError] = []
    _leaves(err, leaves)
    if not leaves:
        leaves = [err]
    # Drop "wrong branch" noise: a discriminator `type` that did not match.
    useful = [
        e for e in leaves
        if not (e.absolute_path and e.absolute_path[-1] == "type" and e.validator in ("const", "enum"))
        and not (e.validator == "unevaluatedProperties" and len(leaves) > 1)
    ]
    leaves = useful or leaves
    deepest = max(len(e.absolute_path) for e in leaves)
    msgs = []
    for e in leaves:
        if len(e.absolute_path) == deepest:
            path = "/".join(map(str, e.absolute_path))
            m = f"{path}: {e.message[:220]}"
            if m not in msgs:
                msgs.append(m)
    return " | ".join(msgs[:4])


def validate(validator: Draft202012Validator, body: Any) -> list[str]:
    errors = sorted(validator.iter_errors(body), key=lambda e: list(map(str, e.absolute_path)))
    return [explain(e) for e in errors]


class Table:
    def __init__(self, wire: str) -> None:
        self.wire = wire
        self.rows: list[tuple[str, str, str]] = []

    def add(self, label: str, status: str, detail: str = "") -> None:
        self.rows.append((label, status, detail))

    def run(self, label: str, fn) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            self.add(label, "RAISES", f"{type(exc).__name__}: {str(exc)[:200]}")
            return None

    def print(self) -> None:
        counts: dict[str, int] = {}
        print(f"\n===== {self.wire} =====")
        for label, status, detail in self.rows:
            counts[status] = counts.get(status, 0) + 1
            line = f"[{status:6}] {label}"
            if detail:
                line += f"\n          {detail}"
            print(line)
        print(f"----- {self.wire}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def dump(obj: Any) -> str:
    return json.dumps(obj, default=str)[:300]


def check(cond: bool, what: str, problems: list[str]) -> None:
    if not cond:
        problems.append(what)


def verdict(problems: list[str]) -> str:
    """FAIL when a real problem is listed; NOTE-only lists are notes."""
    if any(not p.startswith("NOTE") for p in problems):
        return "FAIL"
    return "note" if problems else "ok"
