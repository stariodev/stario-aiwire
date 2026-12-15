"""A conversation as JSON text, to keep between requests.

```python
row.history = ai.dumps(run.messages)          # one SQLite TEXT column
messages = ai.loads(row.history)              # a later request, after a restart
for call in ai.pending_calls(messages): ...   # the tool calls still to run or approve
```

The form is lossless: every part keeps its fields, `vendor` and `raw`
(signatures, encrypted reasoning, item ids), so the next request to the
same vendor sends exactly what it would have sent with the original
objects. Bytes travel as base64.

`{"aiwire": 1, "messages": [{"role": "user", "parts": ["Hi", {"type":
"image", "media_type": "image/png", "base64": "iVBO..."}]}]}`: a `str` part
is a JSON string; every other part is an object with a `type`. A key whose
value is the part's default is left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._errors import AIWireError
from stario_aiwire._parts import (
    Audio,
    Document,
    Image,
    Message,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    VendorBlock,
)

VERSION = 1


def dumps(messages: Message | Sequence[Message]) -> str:
    """A conversation (or one message) as JSON text that `loads` reads back."""
    if isinstance(messages, Message):
        messages = [messages]
    out = [{"role": m.role, "parts": [_part(p) for p in m.parts]} for m in messages]
    return json_dumps({"aiwire": VERSION, "messages": out})


def loads(text: str | bytes) -> list[Message]:
    """The messages `dumps` wrote. Raises `AIWireError` for text it did not
    write, or a format version this library does not know."""
    try:
        data: Any = json_loads(text)
    except (ValueError, RecursionError) as exc:
        raise AIWireError(f"not a saved conversation: {exc}") from None
    version = data.get("aiwire") if isinstance(data, dict) else None
    if version != VERSION:
        raise AIWireError(
            f"a saved conversation of format {version!r}; this library reads format {VERSION}"
        )
    try:
        return [Message(m["role"], tuple(_from(p) for p in m["parts"])) for m in data["messages"]]
    except (LookupError, TypeError, AttributeError, ValueError) as exc:
        raise AIWireError(f"a saved conversation of another shape: {exc!r}") from None


def pending_calls(messages: Sequence[Message]) -> list[ToolCall]:
    """The tool calls of the last assistant message that no `ToolResult`
    after it answers: what a resumed loop must run, or ask about."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == "assistant":
            answered = {
                p.id for m in messages[i + 1 :] for p in m.parts if isinstance(p, ToolResult)
            }
            return [c for c in messages[i].tool_calls if c.id not in answered]
    return []


# -- parts -----------------------------------------------------------------------------


def _common(out: dict[str, Any], vendor: str, raw: Any) -> dict[str, Any]:
    if vendor:
        out["vendor"] = vendor
    if raw is not None:
        out["raw"] = raw
    return out


def _part(p: Any) -> Any:
    kind = type(p)
    if kind is str:
        return p
    if kind is Text:
        out: dict[str, Any] = {"type": "text", "text": p.text}
        if p.cache:
            out["cache"] = True
        return _common(out, p.vendor, p.raw)
    if kind is Image or kind is Audio or kind is Document:
        out = {"type": kind.__name__.lower(), "media_type": p.media_type}
        if kind is Image and p.url is not None:
            out["url"] = p.url
        else:
            out["base64"] = p.base64()
        if kind is not Image and p.name is not None:
            out["name"] = p.name
        return _common(out, p.vendor, p.raw)
    if kind is ToolCall:
        out = {"type": "tool_call", "id": p.id, "name": p.name, "arguments": p.arguments}
        if p.invalid is not None:
            out["invalid"] = p.invalid
        return _common(out, p.vendor, p.raw)
    if kind is ToolResult:
        content = p.content if isinstance(p.content, str) else [_part(c) for c in p.content]
        out = {"type": "tool_result", "id": p.id, "content": content}
        if p.is_error:
            out["is_error"] = True
        if p.name is not None:
            out["name"] = p.name
        return out
    if kind is Thinking:
        return _common({"type": "thinking", "text": p.text}, p.vendor, p.raw)
    if kind is VendorBlock:
        return {"type": "vendor_block", "vendor": p.vendor, "raw": p.raw}
    raise TypeError(f"cannot save a {kind.__name__} part")


def _from(d: Any) -> Any:
    if isinstance(d, str):
        return d
    kind, vendor, raw = d["type"], d.get("vendor", ""), d.get("raw")
    if kind == "text":
        return Text(d["text"], vendor, raw, cache=d.get("cache", False))
    if kind == "image" and "url" in d:
        return Image(url=d["url"], media_type=d["media_type"], vendor=vendor, raw=raw)
    if kind == "image":
        return Image(base64=d["base64"], media_type=d["media_type"], vendor=vendor, raw=raw)
    if kind == "audio" or kind == "document":
        cls = Audio if kind == "audio" else Document
        return cls(None, d["media_type"], d.get("name"), base64=d["base64"], vendor=vendor, raw=raw)
    if kind == "tool_call":
        return ToolCall(d["id"], d["name"], d["arguments"], d.get("invalid"), vendor, raw)
    if kind == "tool_result":
        content = d["content"]
        if not isinstance(content, str):
            content = tuple(_from(c) for c in content)
        return ToolResult(d["id"], content, d.get("is_error", False), d.get("name"))
    if kind == "thinking":
        return Thinking(d["text"], vendor, raw)
    if kind == "vendor_block":
        return VendorBlock(vendor, raw)
    raise ValueError(f"unknown part type {kind!r}")
