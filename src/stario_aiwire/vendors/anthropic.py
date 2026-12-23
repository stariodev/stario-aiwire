"""Anthropic Messages API (`POST /v1/messages`), API version 2026-10-21.

The reference adapter: the others follow its shape.

- Every block the model sends comes back as a part with `vendor="anthropic"`
  and `raw=` the block; on the next turn it goes back exactly as it came
  (thinking signatures, server tool blocks, citations, fallbacks).
- `effort` goes to `output_config.effort`; `thinking=True` asks for readable
  summaries (`thinking: {type: "adaptive", display: "summarized"}`).
- `cache=True` sets the top-level `cache_control`.
- `max_tokens` is required by the API: 16 000 when unset (visible in
  `model.request()`).
- `temperature`: API 2026-10-21 has no such field, so it raises before a
  request on every adapter that sends that version (Anthropic, Foundry,
  Databricks). Bedrock (`bedrock-2023-05-31`) and Vertex
  (`vertex-2023-10-16`) still take it, and it is sent there.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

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
from stario_aiwire._request import Request, merge
from stario_aiwire._results import (
    Event,
    ModelInfo,
    Reply,
    TextDelta,
    ThinkingDelta,
    TokenCount,
    ToolCallDelta,
    Usage,
    VendorEvent,
)
from stario_aiwire._tools import Tool
from stario_aiwire.vendors._base import (
    Adapter,
    Call,
    check_tool,
    no_field,
    own,
    parse_arguments,
    tool_name_choice,
)

VENDOR = "anthropic"
API_VERSION = "2026-10-21"
DEFAULT_MAX_TOKENS = 16_000

_STOPS = {
    "end_turn": "end",
    "max_tokens": "max_tokens",
    "tool_use": "tool_calls",
    "stop_sequence": "stop_sequence",
    "refusal": "refusal",
    "pause_turn": "pause",
    "model_context_window_exceeded": "max_tokens",
}
# What /v1/messages/count_tokens takes of a Messages request.
_COUNT_KEYS = (
    "model", "messages", "system", "tools", "tool_choice", "thinking", "output_config",
    "speed", "cache_control",
)  # fmt: skip


class AnthropicAdapter(Adapter):
    vendor = VENDOR
    # The API version this adapter speaks: the `anthropic-version` header
    # here, the body's `anthropic_version` on Bedrock and Vertex.
    anthropic_version = API_VERSION

    def __init__(
        self,
        *,
        betas: Sequence[str] = (),
        bearer: bool = False,
        anthropic_version: str = API_VERSION,
    ) -> None:
        self.betas = tuple(betas)
        self.bearer = bearer
        self.anthropic_version = anthropic_version

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        headers = {"anthropic-version": self.anthropic_version}
        if api_key:
            if self.bearer:
                headers["authorization"] = f"Bearer {api_key}"
            else:
                headers["x-api-key"] = api_key
        if self.betas:
            headers["anthropic-beta"] = ",".join(self.betas)
        return headers

    # -- chat turns --------------------------------------------------------------

    def chat_request(self, call: Call) -> Request:
        body: dict[str, Any] = {
            "model": call.model,
            "max_tokens": DEFAULT_MAX_TOKENS if call.max_tokens is None else call.max_tokens,
            "messages": [m for m in map(_message, call.messages) if m is not None],
        }
        if call.system:
            body["system"] = call.system
        if call.stream:
            body["stream"] = True
        if call.temperature is not None:
            if self.anthropic_version == API_VERSION:
                raise no_field(
                    VENDOR, "temperature", f"API {API_VERSION} removed it; extra= still sends one"
                )
            body["temperature"] = call.temperature
        if call.stop_sequences is not None:
            body["stop_sequences"] = list(call.stop_sequences)
        if call.tools:
            body["tools"] = [_tool(t) for t in call.tools]
        if call.tool_choice is not None:
            body["tool_choice"] = _choice(call.tool_choice)
        if call.thinking:
            body["thinking"] = {"type": "adaptive", "display": "summarized"}
        output_config: dict[str, Any] = {}
        if call.effort is not None:
            output_config["effort"] = call.effort
        if call.output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": call.output_schema}
        if output_config:
            body["output_config"] = output_config
        if call.cache:
            body["cache_control"] = {"type": "ephemeral"}
        return Request("POST", "/v1/messages", body, stream=call.stream)

    def reply(self, data: Any) -> Reply:
        return _reply(data)

    def stream_state(self) -> _Stream:
        return _Stream(self.error)

    # -- tokens and models -------------------------------------------------------------

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        body = self.chat_request(call).body
        keep = {k: body[k] for k in _COUNT_KEYS if k in body}
        if extra:
            merge(keep, extra)
        return Request("POST", "/v1/messages/count_tokens", keep)

    def token_count(self, data: Any) -> TokenCount:
        return TokenCount(int(data.get("input_tokens") or 0), raw=data)

    def models_request(self, cursor: str | None) -> Request:
        path = "/v1/models?limit=1000"
        if cursor:
            path += f"&after_id={quote(cursor, safe='')}"
        return Request("GET", path)

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        out = [
            ModelInfo(
                m.get("id") or "",
                m.get("display_name") or "",
                m.get("max_input_tokens"),
                m.get("max_tokens"),
                raw=m,
            )
            for m in data.get("data") or ()
        ]
        return out, (data.get("last_id") if data.get("has_more") else None)


# -- request ------------------------------------------------------------------------


def _choice(choice: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(choice, dict):
        return choice
    name = tool_name_choice(choice)
    if name is not None:
        return {"type": "tool", "name": name}
    return {"type": "any" if choice == "required" else choice}


def _tool(t: Tool | dict[str, Any]) -> dict[str, Any]:
    if isinstance(t, dict):
        return check_tool(t, "anthropic", "Anthropic")
    out: dict[str, Any] = {
        "name": t.name,
        "description": t.description,
        "input_schema": t.parameters,
    }
    if t.strict:
        out["strict"] = True
    return out


def _message(m: Message) -> dict[str, Any] | None:
    if m.role == "system":
        # Current Claude models take a system turn inside the conversation.
        return {"role": "system", "content": m.text}
    parts = m.parts
    if len(parts) == 1 and type(parts[0]) is str and parts[0]:
        return {"role": m.role, "content": parts[0]}
    if m.role == "assistant":
        # Images go in user turns only: another vendor's picture is dropped.
        parts = tuple(p for p in parts if type(p) is not Image or own(p, VENDOR))
    blocks = [b for b in map(_block, parts) if b is not None]
    return {"role": m.role, "content": blocks} if blocks else None


def _block(p: Any) -> dict[str, Any] | None:
    if type(p) is str:
        return {"type": "text", "text": p} if p else None
    if type(p) is Text:
        if own(p, VENDOR):
            return p.raw
        if not p.text:
            return None
        if p.cache:
            return {"type": "text", "text": p.text, "cache_control": {"type": "ephemeral"}}
        return {"type": "text", "text": p.text}
    if type(p) is ToolCall:
        if own(p, VENDOR):
            return p.raw
        return {"type": "tool_use", "id": p.id, "name": p.name, "input": p.arguments}
    if type(p) is ToolResult:
        out: dict[str, Any] = {"type": "tool_result", "tool_use_id": p.id}
        if isinstance(p.content, str):
            out["content"] = p.content
        else:
            out["content"] = [b for b in map(_block, p.content) if b is not None]
        if p.is_error:
            out["is_error"] = True
        return out
    if type(p) is Thinking or type(p) is VendorBlock:
        return p.raw if own(p, VENDOR) else None
    if type(p) is Image:
        if own(p, VENDOR):
            return p.raw
        if p.url is not None:
            return {"type": "image", "source": {"type": "url", "url": p.url}}
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": p.media_type, "data": p.base64()},
        }
    if type(p) is Document:
        if p.media_type.startswith("text/"):
            try:
                text = p.data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"Anthropic takes a {p.media_type} document as UTF-8 text: {exc}"
                ) from None
            source: dict[str, Any] = {"type": "text", "media_type": "text/plain", "data": text}
        else:
            source = {"type": "base64", "media_type": p.media_type, "data": p.base64()}
        doc: dict[str, Any] = {"type": "document", "source": source}
        if p.name:
            doc["title"] = p.name
        return doc
    if type(p) is Audio:
        raise no_field(VENDOR, "audio input", "transcribe it with another vendor first")
    raise TypeError(f"cannot send {type(p).__name__} to Anthropic")


# -- reply --------------------------------------------------------------------------


def _part(block: dict[str, Any], invalid: str | None = None) -> Any:
    kind = block.get("type")
    if kind == "text":
        return Text(block.get("text") or "", VENDOR, block)
    if kind == "tool_use":
        return ToolCall(
            block["id"], block["name"], block.get("input") or {}, invalid, VENDOR, block
        )
    if kind == "thinking":
        return Thinking(block.get("thinking") or "", VENDOR, block)
    if kind == "redacted_thinking":
        return Thinking("", VENDOR, block)
    return VendorBlock(VENDOR, block)


def _reply(data: Any, invalid: dict[int, str] | None = None) -> Reply:
    blocks = data.get("content") or ()
    if invalid:
        parts = tuple(_part(b, invalid.get(i)) for i, b in enumerate(blocks))
    else:
        parts = tuple(map(_part, blocks))
    raw_stop = data.get("stop_reason") or ""
    return Reply(
        message=Message("assistant", parts),
        stop=_STOPS.get(raw_stop, "other"),  # type: ignore[arg-type]
        stop_raw=raw_stop,
        usage=_usage(data.get("usage")),
        model=data.get("model") or "",
        id=data.get("id") or "",
        raw=data,
    )


def _usage(u: Any) -> Usage:
    if not u:
        return Usage()
    read = u.get("cache_read_input_tokens") or 0
    write = u.get("cache_creation_input_tokens") or 0
    return Usage(
        input=(u.get("input_tokens") or 0) + read + write,
        output=u.get("output_tokens") or 0,
        cache_read=read,
        cache_write=write,
        reasoning=(u.get("output_tokens_details") or {}).get("thinking_tokens") or 0,
        raw=u,
    )


class _Stream:
    """Rebuilds the message from `message_start`, block events and `message_delta`."""

    __slots__ = (
        "blocks", "done", "error", "jsons", "message", "sigs", "stop", "texts", "thinks", "usage",
    )  # fmt: skip

    def __init__(self, error: Any) -> None:
        self.error = error  # the adapter's: an error event names the host (bedrock, vertex)
        self.message: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self.texts: dict[int, list[str]] = {}
        self.thinks: dict[int, list[str]] = {}
        self.sigs: dict[int, list[str]] = {}
        self.jsons: dict[int, list[str]] = {}
        self.usage: dict[str, Any] = {}
        self.stop = ""
        self.done = False

    def feed(self, event: str, data: Any, out: list[Event]) -> None:
        kind = data.get("type") or event
        if kind == "content_block_delta":
            index = data["index"]
            delta = data["delta"]
            dtype = delta.get("type")
            if dtype == "text_delta":
                text = delta["text"]
                self.texts[index].append(text)
                out.append(TextDelta(text))
                return
            if dtype == "input_json_delta":
                piece = delta.get("partial_json") or ""
                self.jsons[index].append(piece)
                if self.blocks[index].get("type") == "tool_use":
                    out.append(ToolCallDelta(index, "", "", piece))
                    return
            elif dtype == "thinking_delta":
                text = delta["thinking"]
                self.thinks[index].append(text)
                out.append(ThinkingDelta(text))
                return
            elif dtype == "signature_delta":
                self.sigs.setdefault(index, []).append(delta["signature"])
            elif dtype == "citations_delta":
                block = self.blocks[index]
                if not isinstance(block.get("citations"), list):
                    block["citations"] = []
                block["citations"].append(delta["citation"])
            out.append(VendorEvent(kind, data))
            return
        if kind == "content_block_start":
            index = data["index"]
            block = dict(data["content_block"])
            self.blocks[index] = block
            btype = block.get("type")
            if btype == "text":
                self.texts[index] = [block.get("text") or ""]
            elif btype == "thinking":
                self.thinks[index] = [block.get("thinking") or ""]
                self.sigs[index] = [block["signature"]] if block.get("signature") else []
            elif "input" in block:
                self.jsons[index] = []
                if btype == "tool_use":
                    out.append(ToolCallDelta(index, block["id"], block["name"], ""))
                    return
        elif kind == "message_delta":
            delta = data.get("delta") or {}
            if delta.get("stop_reason"):
                self.stop = delta["stop_reason"]
            for key, value in delta.items():
                if key != "stop_reason" and value is not None:
                    self.message[key] = value  # stop_details, container, ...
            if data.get("usage"):
                self.usage.update({k: v for k, v in data["usage"].items() if v is not None})
        elif kind == "message_start":
            self.message = dict(data.get("message") or {})
            self.usage = dict(self.message.get("usage") or {})
        elif kind == "message_stop":
            self.done = True
        elif kind == "error":
            raise self.error(None, data, None)
        out.append(VendorEvent(kind, data))

    def finish(self) -> Reply:
        content: list[dict[str, Any]] = []
        invalid: dict[int, str] = {}
        for position, index in enumerate(sorted(self.blocks)):
            block = self.blocks[index]
            btype = block.get("type")
            if btype == "text":
                block["text"] = "".join(self.texts[index])
            elif btype == "thinking":
                block["thinking"] = "".join(self.thinks[index])
                if joined := "".join(self.sigs.get(index) or ()):
                    block["signature"] = joined
            if index in self.jsons:
                text = "".join(self.jsons[index])
                arguments, bad = parse_arguments(text)
                block["input"] = arguments
                if bad is not None:
                    invalid[position] = bad
            content.append(block)
        message = self.message
        message["content"] = content
        message["stop_reason"] = self.stop or message.get("stop_reason")
        message["usage"] = self.usage
        return _reply(message, invalid)
