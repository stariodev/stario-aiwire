"""Google Gemini API (`generateContent`, `streamGenerateContent?alt=sse`), v1beta.

- Every part the model sends comes back as a part with `vendor="gemini"`
  and `raw=` the part; on the next turn it goes back exactly as it came,
  thought signatures included (Gemini 3 and later refuse a function call of
  the current turn without its signature). A text part with a signature is
  a `Text` whose `raw` holds it.
- A function call Gemini sent without an id (2.5 and older) gets an id
  `call_<n>`; its function response then goes back without an id, as
  Gemini expects. A function response needs the tool's name:
  `ToolResult.name`, or the name of the call with that id in the
  conversation.
- `effort` goes to `thinkingConfig.thinkingLevel` in the enum's upper case
  (`"low"` is sent as `LOW`); `"max"` has no Gemini level and raises.
  `thinking=True` asks for thought summaries (`includeThoughts`).
- Structured output uses `responseMimeType` and `responseJsonSchema`; tool
  parameters go in `parametersJsonSchema`, so the same JSON Schema serves
  every vendor. Vendor tool dicts (`{"googleSearch": {}}`) go as they are.
- Gemini has one system instruction: a system message after the first turn
  raises `ValueError`.
- `cache=True` does nothing: Gemini caches prompts on its own (implicit
  caching); `usage.cache_read` shows the hits.
- Grounding, citation and safety metadata stay in `reply.raw`.
- Images come from `generateContent` with image parts; speech from
  `generateContent` with an audio part, returned as Gemini sent it (raw
  16-bit PCM, `audio/L16;codec=pcm;rate=24000`: `Audio.to_wav()` makes a file).
- No transcription route: ask the model, as with any audio input:
  `model.generate(user(Audio.file("talk.mp3"), "Transcribe this."))`.
"""

from __future__ import annotations

import itertools
from array import array
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from stario.json import dumps as json_dumps

from stario_aiwire._errors import AIWireError, RefusalError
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
    Usage,
    VendorEvent,
)
from stario_aiwire._tools import Tool
from stario_aiwire.vendors._base import (
    Adapter,
    Call,
    ImageCall,
    SpeechCall,
    check_tool,
    no_field,
    own,
    tool_name_choice,
)

VENDOR = "gemini"
SYNTHETIC = "call_"  # the prefix of an id Gemini did not send
_synthetic = itertools.count(1)

_FILTERED = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)
_MODES = {"auto": "AUTO", "none": "NONE", "required": "ANY"}


class GeminiAdapter(Adapter):
    vendor = VENDOR

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"x-goog-api-key": api_key} if api_key else {}

    # -- chat turns --------------------------------------------------------------

    def chat_request(self, call: Call) -> Request:
        action = "streamGenerateContent?alt=sse" if call.stream else "generateContent"
        return Request("POST", _path(call.model, action), _body(call), stream=call.stream)

    def reply(self, data: Any) -> Reply:
        return _reply(data)

    def stream_state(self) -> _Stream:
        return _Stream(self.error)

    # -- tokens, embeddings, models ----------------------------------------------------

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        inner = {"model": _resource(call.model), **_body(call)}
        if extra:
            merge(inner, extra)
        return Request("POST", _path(call.model, "countTokens"), {"generateContentRequest": inner})

    def token_count(self, data: Any) -> TokenCount:
        return TokenCount(int(data.get("totalTokens") or 0), raw=data)

    def embed_request(self, model: str, texts: Sequence[str], dimensions: int | None) -> Request:
        name = _resource(model)
        requests: list[dict[str, Any]] = []
        for text in texts:
            item: dict[str, Any] = {"model": name, "content": {"parts": [{"text": text}]}}
            if dimensions is not None:
                item["embedContentConfig"] = {"outputDimensionality": dimensions}
            requests.append(item)
        return Request("POST", _path(model, "batchEmbedContents"), {"requests": requests})

    def embeddings(self, data: Any) -> Embeddings:
        items = data.get("embeddings") or ()
        vectors = [array("f", e.get("values") or ()) for e in items]
        raw = {**data, "embeddings": [{k: v for k, v in e.items() if k != "values"} for e in items]}
        return Embeddings(vectors, raw=raw)

    def models_request(self, cursor: str | None) -> Request:
        path = "/v1beta/models?pageSize=1000"
        if cursor:
            path += f"&pageToken={quote(cursor, safe='')}"
        return Request("GET", path)

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        out = [
            ModelInfo(
                (m.get("name") or "").removeprefix("models/"),
                m.get("displayName") or "",
                m.get("inputTokenLimit"),
                m.get("outputTokenLimit"),
                raw=m,
            )
            for m in data.get("models") or ()
        ]
        return out, data.get("nextPageToken") or None

    # -- images and speech -----------------------------------------------------------

    def image_request(self, call: ImageCall) -> Request:
        """Gemini image models answer `generateContent` with image parts."""
        if call.quality is not None:
            raise no_field(VENDOR, "quality", "use size= ('1K', '2K', '4K')")
        if call.format is not None:
            raise no_field(VENDOR, "format", "the image comes in the format the model makes")
        if call.mask is not None:
            raise no_field(VENDOR, "mask", "say in the prompt what to change")
        if call.n is not None and call.n != 1:
            raise no_field(VENDOR, "n", "call once per image")
        image_config: dict[str, Any] = {}
        if call.aspect_ratio is not None:
            image_config["aspectRatio"] = call.aspect_ratio
        if call.size is not None:
            image_config["imageSize"] = call.size
        if call.background is not None:
            image_config["background"] = call.background.upper()  # AUTO, TRANSPARENT, OPAQUE
        config: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
        if image_config:
            config["imageConfig"] = image_config
        parts: list[dict[str, Any]] = [{"text": call.prompt}]
        parts.extend(_media(i) for i in call.images)
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
        return Request("POST", _path(call.model, "generateContent"), body)

    def images(self, data: Any) -> Images:
        reply = _reply(data)
        if not reply.images and reply.stop in ("content_filter", "refusal"):
            raise RefusalError(f"Gemini made no image ({reply.stop_raw})", reply)
        return Images(reply.images, reply.usage, reply.text, reply.model, raw=data)

    def speech_request(self, call: SpeechCall) -> Request:
        hint = "Gemini styles speech from the text itself: write the direction into the text"
        if call.instructions is not None:
            raise no_field(VENDOR, "instructions", hint)
        if call.speed is not None:
            raise no_field(VENDOR, "speed", hint)
        if call.format is not None:
            raise no_field(VENDOR, "format", "Gemini speaks raw PCM; Audio.to_wav() makes a file")
        voice = {"prebuiltVoiceConfig": {"voiceName": call.voice}}
        body = {
            "contents": [{"role": "user", "parts": [{"text": call.text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": voice},
            },
        }
        return Request("POST", _path(call.model, "generateContent"), body)

    def speech(self, data: Any, headers: Any, call: SpeechCall) -> Audio:
        for part in _candidate_parts(data):
            inline = part.get("inlineData")
            if inline and str(inline.get("mimeType") or "").startswith("audio/"):
                return Audio(
                    None,
                    inline["mimeType"],
                    "speech",
                    base64=inline.get("data") or "",
                    vendor=VENDOR,
                    raw=part,
                )
        raise AIWireError(f"the Gemini reply holds no audio part: {data!r:.300}")


# -- request ------------------------------------------------------------------------


def _resource(model: str) -> str:
    return "models/" + model.removeprefix("models/")


def _path(model: str, action: str) -> str:
    return f"/v1beta/models/{model.removeprefix('models/')}:{action}"


def _body(call: Call) -> dict[str, Any]:
    body: dict[str, Any] = {"contents": _contents(call.messages)}
    if call.system:
        body["systemInstruction"] = {"parts": [{"text": call.system}]}
    if call.tools:
        declarations = [_declaration(t) for t in call.tools if isinstance(t, Tool)]
        tools: list[dict[str, Any]] = [
            check_tool(t, "gemini", "Gemini") for t in call.tools if isinstance(t, dict)
        ]
        if declarations:
            tools.insert(0, {"functionDeclarations": declarations})
        body["tools"] = tools
    if call.tool_choice is not None:
        body["toolConfig"] = _choice(call.tool_choice)
    config: dict[str, Any] = {}
    if call.max_tokens is not None:
        config["maxOutputTokens"] = call.max_tokens
    if call.temperature is not None:
        config["temperature"] = call.temperature
    if call.stop_sequences is not None:
        config["stopSequences"] = list(call.stop_sequences)
    if call.output_schema is not None:
        config["responseMimeType"] = "application/json"
        config["responseJsonSchema"] = call.output_schema
    thinking: dict[str, Any] = {}
    if call.effort is not None:
        if call.effort.lower() == "max":
            raise no_field(VENDOR, 'effort="max"', "its levels: minimal, low, medium, high, xhigh")
        thinking["thinkingLevel"] = call.effort.upper()
    if call.thinking:
        thinking["includeThoughts"] = True
    if thinking:
        config["thinkingConfig"] = thinking
    if config:
        body["generationConfig"] = config
    return body


def _choice(choice: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(choice, dict):
        return choice
    name = tool_name_choice(choice)
    if name is not None:
        return {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [name]}}
    return {"functionCallingConfig": {"mode": _MODES[choice]}}


def _declaration(t: Tool) -> dict[str, Any]:
    return {"name": t.name, "description": t.description, "parametersJsonSchema": t.parameters}


def _id_given(call: ToolCall) -> bool:
    """False for a call Gemini sent without an id (its id is ours)."""
    if not (own(call, VENDOR) and call.id.startswith(SYNTHETIC)):
        return True
    raw = call.raw.get("functionCall") if isinstance(call.raw, dict) else None
    return not isinstance(raw, dict) or "id" in raw


def _contents(messages: list[Message]) -> list[dict[str, Any]]:
    calls: dict[str, ToolCall] = {}
    for m in messages:
        if m.role == "assistant":
            for p in m.parts:
                if type(p) is ToolCall:
                    calls[p.id] = p
    contents: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "system":
            raise no_field(VENDOR, "a system message after the first turn", "put it in system=")
        parts: list[dict[str, Any]] = []
        for p in m.parts:
            _add(p, calls, parts)
        if parts:
            contents.append({"role": "model" if m.role == "assistant" else "user", "parts": parts})
    return contents


def _add(p: Any, calls: dict[str, ToolCall], out: list[dict[str, Any]]) -> None:
    if type(p) is str:
        if p:
            out.append({"text": p})
    elif type(p) is Text:
        if own(p, VENDOR):
            out.append(p.raw)
        elif p.text:
            out.append({"text": p.text})
    elif type(p) is ToolCall:
        if own(p, VENDOR):
            out.append(p.raw)
        else:
            out.append({"functionCall": {"id": p.id, "name": p.name, "args": p.arguments}})
    elif type(p) is ToolResult:
        out.extend(_result(p, calls))
    elif type(p) is Thinking or type(p) is VendorBlock:
        if own(p, VENDOR):
            out.append(p.raw)
    elif type(p) is Image:
        out.append(p.raw if own(p, VENDOR) else _media(p))
    elif type(p) is Document or type(p) is Audio:
        out.append(_media(p))
    else:
        raise TypeError(f"cannot send {type(p).__name__} to Gemini")


def _result(p: ToolResult, calls: dict[str, ToolCall]) -> list[dict[str, Any]]:
    call = calls.get(p.id)
    name = p.name or (call.name if call is not None else None)
    if name is None:  # a call the vendor sent with no name keeps its "": the vendor answers
        raise ValueError(
            f"Gemini needs the tool's name for result {p.id!r}: set ToolResult.name "
            "or keep the call in the conversation"
        )
    if isinstance(p.content, str):
        text = p.content
        images: list[Image] = []
    else:
        text = "".join(c for c in p.content if type(c) is str)
        images = [c for c in p.content if type(c) is Image]
    response: dict[str, Any] = {
        "name": name,
        "response": {"error" if p.is_error else "result": text},
    }
    if call is None or _id_given(call):
        response = {"id": p.id, **response}
    return [{"functionResponse": response}, *map(_media, images)]


def _media(p: Image | Document | Audio) -> dict[str, Any]:
    if type(p) is Image and p.url is not None:
        data: dict[str, Any] = {"fileUri": p.url}
        if p.media_type:
            data["mimeType"] = p.media_type
        return {"fileData": data}
    return {"inlineData": {"mimeType": p.media_type, "data": p.base64()}}


# -- reply --------------------------------------------------------------------------


def _candidate_parts(data: Any) -> Sequence[dict[str, Any]]:
    candidates = data.get("candidates") or ()
    candidate = candidates[0] if candidates else {}
    return (candidate.get("content") or {}).get("parts") or ()


def _from_parts(raw: Sequence[dict[str, Any]], ids: dict[int, str] | None = None) -> list[Any]:
    parts: list[Any] = []
    for part in raw:
        if "functionCall" in part:
            fc = part["functionCall"]
            parts.append(
                ToolCall(
                    fc.get("id") or (ids or {}).get(id(part)) or f"{SYNTHETIC}{next(_synthetic)}",
                    fc.get("name") or "",
                    fc.get("args") or {},
                    None,
                    VENDOR,
                    part,
                )
            )
        elif "inlineData" in part:
            if part.get("thought"):
                continue  # an interim thought image: Gemini says to skip it
            inline = part["inlineData"]
            mime = str(inline.get("mimeType") or "")
            if mime.startswith("image/"):
                parts.append(
                    Image(base64=inline.get("data") or "", media_type=mime, vendor=VENDOR, raw=part)
                )
            else:
                parts.append(VendorBlock(VENDOR, part))
        elif "text" in part:
            text = part.get("text") or ""
            if part.get("thought"):
                parts.append(Thinking(text, VENDOR, part))
            else:
                parts.append(Text(text, VENDOR, part))
        else:
            parts.append(VendorBlock(VENDOR, part))
    return parts


def _reply(data: Any, ids: dict[int, str] | None = None) -> Reply:
    candidates = data.get("candidates") or ()
    candidate = candidates[0] if candidates else {}
    parts = _from_parts((candidate.get("content") or {}).get("parts") or (), ids)
    finish = candidate.get("finishReason") or ""
    block = (data.get("promptFeedback") or {}).get("blockReason") or ""
    if block and not parts:
        stop = "refusal"
    elif finish == "STOP":
        stop = "tool_calls" if any(type(p) is ToolCall for p in parts) else "end"
    elif finish == "MAX_TOKENS":
        stop = "max_tokens"
    elif finish in _FILTERED:
        stop = "content_filter"
    else:
        stop = "other"
    return Reply(
        message=Message("assistant", tuple(parts)),
        stop=stop,  # type: ignore[arg-type]
        stop_raw=finish or block,
        usage=_usage(data.get("usageMetadata")),
        model=data.get("modelVersion") or "",
        id=data.get("responseId") or "",
        raw=data,
    )


def _usage(u: Any) -> Usage:
    if not u:
        return Usage()
    thoughts = u.get("thoughtsTokenCount") or 0
    return Usage(
        input=(u.get("promptTokenCount") or 0) + (u.get("toolUsePromptTokenCount") or 0),
        output=(u.get("candidatesTokenCount") or 0) + thoughts,
        cache_read=u.get("cachedContentTokenCount") or 0,
        reasoning=thoughts,
        raw=u,
    )


class _Stream:
    """Each event is a whole response chunk. Consecutive text parts of one
    kind (thought or not) merge until a signature closes them; a function
    call arrives whole. Metadata (usage, model, id, grounding) is the latest
    a chunk sent."""

    __slots__ = ("calls", "candidate", "done", "error", "ids", "meta", "parts", "seen", "texts")

    def __init__(self, error: Any) -> None:
        self.error = error  # the adapter's: an error event names the host
        self.parts: list[dict[str, Any]] = []
        self.texts: dict[int, list[str]] = {}  # part index -> text pieces
        self.meta: dict[str, Any] = {}  # top-level keys but candidates
        self.candidate: dict[str, Any] = {}  # candidate keys but content
        self.seen = False  # a candidate arrived
        self.calls = 0
        self.done = False
        self.ids: dict[int, str] = {}  # id(part) -> made-up call id

    def feed(self, event: str, data: Any, out: list[Event]) -> None:
        if "error" in data:
            raise self.error(None, data, None)
        before = len(out)
        for key, value in data.items():
            if key != "candidates":
                self.meta[key] = value
        candidates = data.get("candidates")
        if candidates:
            self.seen = True
            candidate = candidates[0]
            for key, value in candidate.items():
                if key != "content":
                    self.candidate[key] = value
            for part in (candidate.get("content") or {}).get("parts") or ():
                self._add(part, out)
            if candidate.get("finishReason"):
                self.done = True
        elif (data.get("promptFeedback") or {}).get("blockReason"):
            self.done = True  # a blocked prompt ends the stream with no candidate
        # A chunk carrying anything besides parts (grounding, safety ratings,
        # usage, a finish reason) is also a VendorEvent: nothing is hidden.
        if len(out) == before or len(data) > 1 or (candidates and len(candidates[0]) > 1):
            out.append(VendorEvent("chunk", data))

    def _add(self, part: dict[str, Any], out: list[Event]) -> None:
        if "text" in part and "inlineData" not in part:
            thought = bool(part.get("thought"))
            text = part.get("text") or ""
            if text:
                out.append(ThinkingDelta(text) if thought else TextDelta(text))
            index = len(self.parts) - 1
            last = self.parts[index] if self.parts else None
            if (
                last is not None
                and index in self.texts
                and bool(last.get("thought")) == thought
                and "thoughtSignature" not in last
            ):
                self.texts[index].append(text)
                if "thoughtSignature" in part:
                    last["thoughtSignature"] = part["thoughtSignature"]
                return
            self.texts[len(self.parts)] = [text]
            self.parts.append(dict(part))
            return
        if "functionCall" in part:
            fc = part["functionCall"]
            call_id = fc.get("id")
            if not call_id:  # the same made-up id the reply will carry
                call_id = self.ids[id(part)] = f"{SYNTHETIC}{next(_synthetic)}"
            args = json_dumps(fc.get("args") or {})
            out.append(ToolCallDelta(self.calls, call_id, fc.get("name") or "", args))
            self.calls += 1
        self.parts.append(part)

    def finish(self) -> Reply:
        for index, pieces in self.texts.items():
            self.parts[index]["text"] = "".join(pieces)
        data = dict(self.meta)
        if self.seen:
            candidate = {"content": {"role": "model", "parts": self.parts}, **self.candidate}
            data = {"candidates": [candidate], **data}
        return _reply(data, self.ids)
