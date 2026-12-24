"""OpenAI Responses API (`POST /v1/responses`), stateless.

- Requests go out with `store: false` and `include:
  ["reasoning.encrypted_content"]`: the conversation lives in the app. An
  `extra` that replaces `include` overrides it; keep
  `reasoning.encrypted_content` in your list if you replay reasoning.
- Every output item comes back as a part with `vendor="openai"` and `raw=`
  the item (message, function call, reasoning with its encrypted content,
  image generation call, server tool items); on the next turn each goes back
  as its own input item, exactly as it came and in order.
- `effort` goes to `reasoning.effort`; `thinking=True` asks for readable
  summaries (`reasoning.summary: "auto"`).
- The Responses API has no stop sequences and takes no audio input: both
  raise before a request (`openai(api="chat")` has them).
- `cache=True` is a no-op: OpenAI caches prompts on its own.
- A tool result's `is_error` has no field: put error phrasing in the result text.
- An image another vendor made in an assistant turn has no input item, and
  is not sent.
- Embeddings (`POST /v1/embeddings`) arrive as base64 float32 and become
  `array("f")` without parsing a JSON number per float.

The module-level helpers (`image_request`, `images`, `transcribe_request`,
`transcript`, `speech_request`, `speech`, `embed_request`, `embeddings`,
`model_page`, `image_type`) are OpenAI's REST shapes, shared with the Chat
Completions adapter.
"""

from __future__ import annotations

import base64
from array import array
from collections.abc import Sequence
from typing import Any

from stario.json import dumps as json_dumps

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
    Embeddings,
    Event,
    Images,
    ModelInfo,
    Reply,
    TextDelta,
    ThinkingDelta,
    TokenCount,
    ToolCallDelta,
    Transcript,
    Usage,
    VendorEvent,
)
from stario_aiwire._tools import Tool
from stario_aiwire.vendors._base import (
    Adapter,
    Call,
    ImageCall,
    SpeechCall,
    TranscribeCall,
    check_tool,
    no_field,
    own,
    parse_arguments,
    tool_name_choice,
)

VENDOR = "openai"
ENCRYPTED = "reasoning.encrypted_content"

_INCOMPLETE = {"max_output_tokens": "max_tokens", "content_filter": "content_filter"}
# What /responses/input_tokens takes of a Responses request.
_COUNT_KEYS = ("model", "input", "instructions", "tools", "tool_choice", "reasoning", "text")
# A file name for a Document without one (the API requires a filename).
_EXTENSIONS = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/csv": ".csv",
    "text/html": ".html",
    "application/json": ".json",
}
# What /audio/speech sends for each `response_format`, when its header does not say.
_SPEECH_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm;rate=24000",  # 16-bit little-endian, mono
}


class ResponsesAdapter(Adapter):
    vendor = VENDOR

    def __init__(self, *, base64_embeddings: bool = True) -> None:
        self.base64_embeddings = base64_embeddings

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}"} if api_key else {}

    # -- chat turns --------------------------------------------------------------

    def chat_request(self, call: Call) -> Request:
        if call.stop_sequences is not None:
            raise no_field(VENDOR, "stop_sequences", "use openai(api='chat')")
        items: list[dict[str, Any]] = []
        for m in call.messages:
            _items(m, items)
        body: dict[str, Any] = {
            "model": call.model,
            "input": items,
            "store": False,
            "include": [ENCRYPTED],
        }
        if call.system is not None:
            body["instructions"] = call.system
        if call.max_tokens is not None:
            body["max_output_tokens"] = call.max_tokens
        if call.temperature is not None:
            body["temperature"] = call.temperature
        if call.stream:
            body["stream"] = True
        if call.tools:
            body["tools"] = [_tool(t) for t in call.tools]
        if call.tool_choice is not None:
            body["tool_choice"] = _choice(call.tool_choice)
        reasoning: dict[str, Any] = {}
        if call.effort is not None:
            reasoning["effort"] = call.effort
        if call.thinking:
            reasoning["summary"] = "auto"
        if reasoning:
            body["reasoning"] = reasoning
        if call.output_schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": call.output_name,
                    "schema": call.output_schema,
                    "strict": True,
                }
            }
        return Request("POST", "/responses", body, stream=call.stream)

    def reply(self, data: Any) -> Reply:
        return _reply(data, data.get("output") or ())

    def stream_state(self) -> _Stream:
        return _Stream(self.error)

    # -- tokens and models -------------------------------------------------------------

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        body = self.chat_request(call).body
        keep = {k: body[k] for k in _COUNT_KEYS if k in body}
        if extra:
            merge(keep, extra)
        return Request("POST", "/responses/input_tokens", keep)

    def token_count(self, data: Any) -> TokenCount:
        return TokenCount(int(data.get("input_tokens") or 0), raw=data)

    def models_request(self, cursor: str | None) -> Request:
        return Request("GET", "/models")

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        return model_page(data)

    # -- embeddings, images, speech, transcripts ----------------------------------------

    def embed_request(self, model: str, texts: Sequence[str], dimensions: int | None) -> Request:
        return embed_request(model, texts, dimensions, self.base64_embeddings)

    def embeddings(self, data: Any) -> Embeddings:
        return embeddings(data)

    def image_request(self, call: ImageCall) -> Request:
        return image_request(call)

    def images(self, data: Any) -> Images:
        return images(data)

    def transcribe_request(self, call: TranscribeCall) -> Request:
        return transcribe_request(call)

    def transcript(self, data: Any) -> Transcript:
        return transcript(data)

    def speech_request(self, call: SpeechCall) -> Request:
        return speech_request(call)

    def speech(self, data: Any, headers: Any, call: SpeechCall) -> Audio:
        return speech(data, headers, call)


# -- OpenAI's REST shapes, shared with the Chat Completions adapter -------------------


def image_request(call: ImageCall, *, edits: bool = True) -> Request:
    """`/images/generations`, or `/images/edits` (JSON, data URLs) with input images."""
    if call.aspect_ratio is not None:
        raise no_field(VENDOR, "aspect_ratio", "use size=")
    body: dict[str, Any] = {"model": call.model, "prompt": call.prompt}
    for key, value in (
        ("n", call.n),
        ("size", call.size),
        ("quality", call.quality),
        ("background", call.background),
        ("output_format", call.format),
    ):
        if value is not None:
            body[key] = value
    if call.images:
        if not edits:
            raise ValueError("this API edits no images: images= has no field")
        body["images"] = [{"image_url": i.data_url()} for i in call.images]
        if call.mask is not None:
            body["mask"] = {"image_url": call.mask.data_url()}
        return Request("POST", "/images/edits", body)
    if call.mask is not None:
        raise ValueError("mask= needs images= to edit")
    return Request("POST", "/images/generations", body)


def image_type(fmt: str | None) -> str:
    """The media type of an OpenAI `output_format` (`png` when unset, the API's default)."""
    fmt = (fmt or "png").lower()
    return {"svg": "image/svg+xml", "jpg": "image/jpeg"}.get(fmt, f"image/{fmt}")


def images(data: Any) -> Images:
    media_type = image_type(data.get("output_format"))
    rows = data.get("data") or ()
    out: list[Image] = []
    for row in rows:
        if row.get("b64_json"):
            out.append(Image(base64=row["b64_json"], media_type=media_type))
        elif row.get("url"):
            out.append(Image(url=row["url"]))
    # The bytes live in the images; `raw` keeps everything else.
    raw = data  # the Images share the base64 strings with it: no second copy
    u = data.get("usage")
    usage = (
        Usage(input=u.get("input_tokens") or 0, output=u.get("output_tokens") or 0, raw=u)
        if u
        else Usage()
    )
    return Images(out, usage, model=data.get("model") or "", raw=raw)


def transcribe_request(call: TranscribeCall) -> Request:
    form: dict[str, Any] = {
        "model": call.model,
        "response_format": "verbose_json" if call.detailed else "json",
    }
    if call.language is not None:
        form["language"] = call.language
    if call.prompt is not None:
        form["prompt"] = call.prompt
    audio = call.audio
    name = audio.name or f"audio.{audio.format}"
    return Request(
        "POST",
        "/audio/transcriptions",
        form=form,
        files=[("file", (name, audio.data, audio.media_type))],
    )


def transcript(data: Any) -> Transcript:
    u = data.get("usage")
    usage = (
        Usage(input=u.get("input_tokens") or 0, output=u.get("output_tokens") or 0, raw=u)
        if u
        else Usage()
    )
    return Transcript(
        text=data.get("text") or "",
        language=data.get("language") or "",
        duration=data.get("duration"),
        segments=list(data.get("segments") or ()),
        usage=usage,
        raw=data,
    )


def speech_request(call: SpeechCall) -> Request:
    body: dict[str, Any] = {"model": call.model, "input": call.text, "voice": call.voice}
    if call.instructions is not None:
        body["instructions"] = call.instructions
    if call.format is not None:
        body["response_format"] = call.format
    if call.speed is not None:
        body["speed"] = call.speed
    return Request("POST", "/audio/speech", body, binary=True)


def speech(data: bytes, headers: Any, call: SpeechCall) -> Audio:
    """The audio as sent: its media type from the `content-type` header, else
    from the format asked for."""
    media_type = (headers.get("content-type") if headers is not None else None) or ""
    if not media_type or media_type.startswith("application/octet-stream"):
        asked = _SPEECH_TYPES.get((call.format or "").lower())
        media_type = asked or media_type or "application/octet-stream"
    audio = Audio(data, media_type)
    ext = call.format if call.format is not None else audio.format
    audio.name = "speech" if ext == "octet-stream" else f"speech.{ext}"
    return audio


def embed_request(model: str, texts: Sequence[str], dimensions: int | None, b64: bool) -> Request:
    body: dict[str, Any] = {"model": model, "input": list(texts)}
    if b64:
        body["encoding_format"] = "base64"
    if dimensions is not None:
        body["dimensions"] = dimensions
    return Request("POST", "/embeddings", body)


def embeddings(data: Any) -> Embeddings:
    rows = sorted(data.get("data") or (), key=lambda r: r.get("index", 0))
    vectors: list[array] = []
    for row in rows:
        vector = row.get("embedding")
        if isinstance(vector, str):
            values = array("f")
            values.frombytes(base64.b64decode(vector))
            vectors.append(values)
        else:
            vectors.append(array("f", vector or ()))
    raw = {**data, "data": [{k: v for k, v in r.items() if k != "embedding"} for r in rows]}
    u = data.get("usage")
    usage = Usage(input=u.get("prompt_tokens") or 0, raw=u) if u else Usage()
    return Embeddings(vectors, usage, model=data.get("model") or "", raw=raw)


def model_page(data: Any) -> tuple[list[ModelInfo], None]:
    return [ModelInfo(row.get("id") or "", raw=row) for row in data.get("data") or ()], None


# -- request ------------------------------------------------------------------------


def _choice(choice: str | dict[str, Any]) -> str | dict[str, Any]:
    if isinstance(choice, dict):
        return choice
    name = tool_name_choice(choice)
    return {"type": "function", "name": name} if name is not None else choice


def _tool(t: Tool | dict[str, Any]) -> dict[str, Any]:
    if isinstance(t, dict):
        return check_tool(t, "responses", "OpenAI Responses")
    return {
        "type": "function",
        "name": t.name,
        "description": t.description,
        "parameters": t.parameters,
        "strict": t.strict,
    }


def _items(m: Message, items: list[dict[str, Any]]) -> None:
    """Append the input items of one message to `items`."""
    if m.role == "system":
        items.append({"role": "developer", "content": m.text})
        return
    if m.role == "assistant":
        for p in m.parts:
            item = _assistant_item(p)
            if item is not None:
                items.append(item)
        return
    content: list[dict[str, Any]] = []
    for p in m.parts:
        if type(p) is ToolResult:
            item = _output_item(p)
        elif type(p) is VendorBlock and own(p, VENDOR):
            item = p.raw
        else:
            part = _input_part(p)
            if part is not None:
                content.append(part)
            continue
        # A tool result or a vendor item is its own item, in order.
        if content:
            items.append(_user(content))
            content = []
        items.append(item)
    if content:
        items.append(_user(content))


def _user(content: list[dict[str, Any]]) -> dict[str, Any]:
    if len(content) == 1 and content[0]["type"] == "input_text":
        return {"role": "user", "content": content[0]["text"]}
    return {"role": "user", "content": content}


def _assistant_item(p: Any) -> dict[str, Any] | None:
    if type(p) is str:
        return {"role": "assistant", "content": p} if p else None
    if type(p) is Text:
        if own(p, VENDOR):
            return p.raw
        return {"role": "assistant", "content": p.text} if p.text else None
    if type(p) is ToolCall:
        if own(p, VENDOR):
            return p.raw
        return {
            "type": "function_call",
            "call_id": p.id,
            "name": p.name,
            "arguments": json_dumps(p.arguments),
        }
    if type(p) is ToolResult:
        return _output_item(p)
    if type(p) is Thinking or type(p) is VendorBlock or type(p) is Image:
        return p.raw if own(p, VENDOR) else None
    if type(p) is Audio:
        raise no_field(VENDOR, "audio input", "use openai(api='chat') with an audio model")
    if type(p) is Document:
        raise no_field(VENDOR, "a document in an assistant turn")
    raise TypeError(f"cannot send {type(p).__name__} in an assistant turn to OpenAI")


def filename(doc: Document) -> str:
    """The filename OpenAI-style APIs require: the document's name, else one from its type."""
    return doc.name or "document" + _extension(doc.media_type)


def _input_part(p: Any) -> dict[str, Any] | None:
    if type(p) is str:
        return {"type": "input_text", "text": p} if p else None
    if type(p) is Text:
        return {"type": "input_text", "text": p.text} if p.text else None
    if type(p) is Image:
        # `detail` is required by /responses/input_tokens; "auto" is the API's default.
        return {"type": "input_image", "image_url": p.data_url(), "detail": "auto"}
    if type(p) is Document:
        return {
            "type": "input_file",
            "filename": filename(p),
            "file_data": p.data_url(),
        }
    if type(p) is Thinking or type(p) is VendorBlock:
        return None  # another vendor's state
    if type(p) is Audio:
        raise no_field(VENDOR, "audio input", "use openai(api='chat') with an audio model")
    if type(p) is ToolCall:
        raise no_field(VENDOR, "a tool call in a user turn")
    raise TypeError(f"cannot send {type(p).__name__} in a user turn to OpenAI")


def _output_item(r: ToolResult) -> dict[str, Any]:
    if isinstance(r.content, str):
        output: Any = r.content
    else:
        output = [part for part in map(_input_part, r.content) if part is not None]
    return {"type": "function_call_output", "call_id": r.id, "output": output}


def _extension(media_type: str) -> str:
    kind = media_type.split(";", 1)[0].strip().lower()
    ext = _EXTENSIONS.get(kind)
    if ext is None:
        import mimetypes

        ext = mimetypes.guess_extension(kind) or ""
    return ext


# -- reply --------------------------------------------------------------------------


def _part(item: dict[str, Any], *, raw_state: bool = True) -> Any:
    vendor = VENDOR if raw_state else ""
    raw = item if raw_state else None
    kind = item.get("type")
    if kind == "message":
        texts: list[str] = []
        for c in item.get("content") or ():
            ctype = c.get("type")
            if ctype == "output_text":
                texts.append(c.get("text") or "")
            elif ctype == "refusal":
                texts.append(c.get("refusal") or "")
        return Text("".join(texts), vendor, raw)
    if kind == "function_call":
        arguments, invalid = parse_arguments(item.get("arguments") or "")
        return ToolCall(
            item.get("call_id") or "", item.get("name") or "", arguments, invalid, vendor, raw
        )
    if kind == "reasoning":
        pieces = [s.get("text") or "" for s in item.get("summary") or ()]
        if not pieces:  # open-weight models send their reasoning as content
            pieces = [
                c.get("text") or ""
                for c in item.get("content") or ()
                if c.get("type") == "reasoning_text"
            ]
        return Thinking("".join(pieces), vendor, raw)
    if kind == "image_generation_call" and item.get("result"):
        return Image(
            base64=item["result"],
            media_type=image_type(item.get("output_format")),
            vendor=VENDOR,
            raw=item,
        )
    return VendorBlock(VENDOR, item)


def _refused(item: dict[str, Any]) -> bool:
    return item.get("type") == "message" and any(
        c.get("type") == "refusal" for c in item.get("content") or ()
    )


def _reply(data: Any, output: Sequence[dict[str, Any]], synthetic: set[int] | None = None) -> Reply:
    if synthetic:
        parts = tuple(
            _part(item, raw_state=pos not in synthetic) for pos, item in enumerate(output)
        )
    else:
        parts = tuple(map(_part, output))
    status = data.get("status") or ""
    reason = (data.get("incomplete_details") or {}).get("reason") or ""
    if any(map(_refused, output)):
        stop = "refusal"
    elif status == "incomplete":
        stop = _INCOMPLETE.get(reason, "other")
    elif any(type(p) is ToolCall for p in parts):
        stop = "tool_calls"
    elif status == "completed":
        stop = "end"
    else:
        stop = "other"
    return Reply(
        message=Message("assistant", parts),
        stop=stop,  # type: ignore[arg-type]
        stop_raw=reason or status,
        usage=_usage(data.get("usage")),
        model=data.get("model") or "",
        id=data.get("id") or "",
        raw=data,
    )


def _usage(u: Any) -> Usage:
    if not u:
        return Usage()
    details = u.get("input_tokens_details") or {}
    return Usage(
        input=u.get("input_tokens") or 0,
        output=u.get("output_tokens") or 0,
        cache_read=details.get("cached_tokens") or 0,
        cache_write=details.get("cache_write_tokens") or 0,
        reasoning=(u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0,
        raw=u,
    )


def _stream_error(data: Any) -> Any:
    """An `error` event as `{"error": {...}}`, the shape `vendor_error` reads."""
    err = data.get("error")
    if not isinstance(err, dict):
        err = {k: v for k, v in data.items() if k not in ("type", "sequence_number")}
    return {"error": err}


class _Stream:
    """Collects finished output items (`response.output_item.done`, whole and
    authoritative); `response.completed` gives the response, usage and status."""

    __slots__ = (
        "done",
        "error",
        "items",
        "raw_thinks",
        "refusals",
        "response",
        "summary_thinks",
        "texts",
    )

    def __init__(self, error: Any) -> None:
        self.error = error  # the adapter's: an error event names the host
        self.items: dict[int, dict[str, Any]] = {}
        self.texts: dict[int, list[str]] = {}
        self.refusals: dict[int, list[str]] = {}
        self.summary_thinks: dict[int, list[str]] = {}
        self.raw_thinks: dict[int, list[str]] = {}
        self.response: dict[str, Any] = {}
        self.done = False

    def feed(self, event: str, data: Any, out: list[Event]) -> None:
        kind = data.get("type") or event
        if kind == "response.output_text.delta":
            piece = data.get("delta") or ""
            self.texts.setdefault(data.get("output_index", 0), []).append(piece)
            out.append(TextDelta(piece))
            return
        if kind == "response.refusal.delta":
            piece = data.get("delta") or ""
            self.refusals.setdefault(data.get("output_index", 0), []).append(piece)
            out.append(TextDelta(piece))
            return
        if kind == "response.reasoning_summary_text.delta":
            piece = data.get("delta") or ""
            self.summary_thinks.setdefault(data.get("output_index", 0), []).append(piece)
            out.append(ThinkingDelta(piece))
            return
        if kind == "response.reasoning_text.delta":
            piece = data.get("delta") or ""
            self.raw_thinks.setdefault(data.get("output_index", 0), []).append(piece)
            out.append(ThinkingDelta(piece))
            return
        if kind == "response.function_call_arguments.delta":
            out.append(ToolCallDelta(data.get("output_index", 0), "", "", data.get("delta") or ""))
            return
        if kind == "response.output_item.added":
            item = data.get("item") or {}
            if item.get("type") == "function_call":
                out.append(
                    ToolCallDelta(
                        data.get("output_index", 0),
                        item.get("call_id") or "",
                        item.get("name") or "",
                        "",
                    )
                )
                return
        elif kind == "response.output_item.done":
            self.items[data.get("output_index", len(self.items))] = data.get("item") or {}
        elif kind in ("response.completed", "response.incomplete"):
            self.response = data.get("response") or {}
            self.done = True
        elif kind in ("response.created", "response.in_progress"):
            self.response = data.get("response") or self.response
        elif kind == "response.failed":
            response = data.get("response") or {}
            raise self.error(None, {"error": response.get("error") or {}}, None)
        elif kind == "error":
            raise self.error(None, _stream_error(data), None)
        out.append(VendorEvent(kind, data))

    def finish(self) -> Reply:
        completed_output = self.response.get("output") or ()
        synthetic: set[int] = set()
        if self.done and completed_output and len(self.items) < len(completed_output):
            output = list(completed_output)
        else:
            indexes = sorted(
                self.items.keys()
                | self.texts.keys()
                | self.refusals.keys()
                | self.summary_thinks.keys()
                | self.raw_thinks.keys()
            )
            if indexes:
                output = []
                for i in indexes:
                    if i in self.items:
                        output.append(self.items[i])
                    elif i in self.texts or i in self.refusals:
                        synthetic.add(len(output))
                        content: list[dict[str, Any]] = []
                        if self.texts.get(i):
                            content.append({"type": "output_text", "text": "".join(self.texts[i])})
                        if self.refusals.get(i):
                            content.append(
                                {"type": "refusal", "refusal": "".join(self.refusals[i])}
                            )
                        output.append({"type": "message", "role": "assistant", "content": content})
                    elif i in self.summary_thinks or i in self.raw_thinks:
                        synthetic.add(len(output))
                        item: dict[str, Any] = {"type": "reasoning"}
                        if self.summary_thinks.get(i):
                            item["summary"] = [
                                {"type": "summary_text", "text": "".join(self.summary_thinks[i])}
                            ]
                        if self.raw_thinks.get(i):
                            item["content"] = [
                                {"type": "reasoning_text", "text": "".join(self.raw_thinks[i])}
                            ]
                        output.append(item)
            else:
                output = list(completed_output)
        raw = {**self.response, "output": output}
        return _reply(raw, output, synthetic)
