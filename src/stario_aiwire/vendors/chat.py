"""OpenAI Chat Completions (`POST /chat/completions`): the wire most vendors copy.

OpenAI (`api="chat"`), OpenRouter, Groq, DeepSeek, xAI, Mistral, Together,
Fireworks, Cerebras, Ollama, vLLM and LM Studio all speak it. The
differences that matter are settings of the adapter, chosen by the preset:

- `vendor`: the name every part carries (`"groq"`, `"xai"`...): a part goes
  back as its exact `raw` only to the host that made it.
- `max_tokens_field`: OpenAI wants `max_completion_tokens`; many hosts read
  only `max_tokens`.
- `system_role`: `"developer"` on OpenAI, `"system"` elsewhere.
- `stream_usage`: ask for the usage chunk (`stream_options.include_usage`).

Behaviors:

- Reasoning text arrives as `reasoning_content` (DeepSeek, vLLM) or
  `reasoning` (OpenRouter, Groq); both are read into `Thinking`. It is not
  sent back (several hosts refuse it in the input), nor are `VendorBlock`s.
- A tool call goes back to its own host as the exact dict it came in (the
  argument text as the model wrote it); another vendor's as JSON.
- `thinking=True` raises: Chat Completions has no standard field for it.
- `effort` goes to `reasoning_effort`; `cache=True` is a no-op (caching is
  automatic where hosts offer it).
- Fields this library does not model (`annotations`, `audio`, `logprobs`)
  stay in `reply.raw`; in a stream, every chunk that is not only deltas
  also comes as `VendorEvent("chunk", data)`.
- Images, speech, transcripts and embeddings use OpenAI's REST routes
  (`vendors.openai` helpers); a host without the route answers 404. xAI
  edits and `aspect_ratio` generations take xAI's own JSON shape.
- No token counting: the base raises.
"""

from __future__ import annotations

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
from stario_aiwire._request import Request
from stario_aiwire._results import (
    Embeddings,
    Event,
    Images,
    ModelInfo,
    Reply,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    Transcript,
    Usage,
    VendorEvent,
)
from stario_aiwire._tools import Tool
from stario_aiwire.vendors import openai as _openai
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

_STOPS = {
    "stop": "end",
    "length": "max_tokens",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "content_filter": "content_filter",
}
# Delta and choice keys a stream chunk turns into deltas or state; a chunk
# with any other non-null key also comes out as a VendorEvent.
_DELTA_KEYS = frozenset(
    {"role", "content", "reasoning_content", "reasoning", "refusal", "tool_calls"}
)
_CHOICE_KEYS = frozenset({"index", "delta", "finish_reason"})


class ChatAdapter(Adapter):
    def __init__(
        self,
        vendor: str = "openai-chat",
        *,
        max_tokens_field: str = "max_tokens",
        system_role: str = "system",
        stream_usage: bool = True,
        base64_embeddings: bool = False,
    ) -> None:
        self.vendor = vendor
        self.max_tokens_field = max_tokens_field
        self.system_role = system_role
        self.stream_usage = stream_usage
        self.base64_embeddings = base64_embeddings

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}"} if api_key else {}

    # -- chat turns --------------------------------------------------------------

    def chat_request(self, call: Call) -> Request:
        if call.thinking:
            raise no_field(
                self.vendor,
                "thinking=True",
                "the host returns reasoning on its own, or set its field with extra=",
            )
        messages: list[dict[str, Any]] = []
        if call.system:
            messages.append({"role": self.system_role, "content": call.system})
        for m in call.messages:
            self._message(m, messages)
        body: dict[str, Any] = {"model": call.model, "messages": messages}
        if call.max_tokens is not None:
            body[self.max_tokens_field] = call.max_tokens
        if call.temperature is not None:
            body["temperature"] = call.temperature
        if call.stop_sequences is not None:
            body["stop"] = list(call.stop_sequences)
        if call.effort is not None:
            body["reasoning_effort"] = call.effort
        if call.tools:
            body["tools"] = [_tool(t) for t in call.tools]
        if call.tool_choice is not None:
            body["tool_choice"] = _choice(call.tool_choice)
        if call.output_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": call.output_name,
                    "schema": call.output_schema,
                    "strict": True,
                },
            }
        if call.stream:
            body["stream"] = True
            if self.stream_usage:
                body["stream_options"] = {"include_usage": True}
        return Request("POST", "/chat/completions", body, stream=call.stream)

    def _message(self, m: Message, out: list[dict[str, Any]]) -> None:
        if m.role == "system":
            out.append({"role": self.system_role, "content": m.text})
        elif m.role == "assistant":
            msg = self._assistant(m)
            if msg is not None:
                out.append(msg)
        else:
            self._user(m, out)

    def _assistant(self, m: Message) -> dict[str, Any] | None:
        text: list[str] = []
        calls: list[dict[str, Any]] = []
        for p in m.parts:
            if type(p) is str:
                text.append(p)
            elif type(p) is Text:
                text.append(p.text)
            elif type(p) is ToolCall:
                if own(p, self.vendor):
                    calls.append(p.raw)
                else:
                    calls.append(
                        {
                            "id": p.id,
                            "type": "function",
                            "function": {"name": p.name, "arguments": json_dumps(p.arguments)},
                        }
                    )
            elif type(p) is Thinking or type(p) is VendorBlock:
                continue  # several hosts refuse reasoning in the input
            # An image or file another vendor's model made: Chat assistant
            # messages carry text and tool calls only, so it is dropped (as the
            # Responses adapter does).
        joined = "".join(text)
        if not joined and not calls:
            return None
        msg: dict[str, Any] = {"role": "assistant", "content": joined or None}
        if calls:
            msg["tool_calls"] = calls
        return msg

    def _user(self, m: Message, out: list[dict[str, Any]]) -> None:
        content: list[dict[str, Any]] = []
        images: list[dict[str, Any]] = []
        for p in m.parts:
            if type(p) is ToolResult:
                if isinstance(p.content, str):
                    text = p.content
                else:
                    text = "".join(c for c in p.content if isinstance(c, str))
                    images.extend(_image(c) for c in p.content if isinstance(c, Image))
                out.append({"role": "tool", "tool_call_id": p.id, "content": text})
            elif type(p) is Thinking or type(p) is VendorBlock:
                continue
            else:
                part = self._part(p)
                if part is not None:
                    content.append(part)
        # Tool messages carry text only: images a tool returned follow as a user turn.
        content = images + content
        if len(content) == 1 and content[0]["type"] == "text":
            out.append({"role": "user", "content": content[0]["text"]})
        elif content:
            out.append({"role": "user", "content": content})

    def _part(self, p: Any) -> dict[str, Any] | None:
        if type(p) is str:
            return {"type": "text", "text": p} if p else None
        if type(p) is Text:
            return {"type": "text", "text": p.text} if p.text else None
        if type(p) is Image:
            return _image(p)
        if type(p) is Document:
            return {
                "type": "file",
                "file": {"filename": _openai.filename(p), "file_data": p.data_url()},
            }
        if type(p) is Audio:
            return {"type": "input_audio", "input_audio": {"data": p.base64(), "format": p.format}}
        if type(p) is ToolCall:
            raise no_field(self.vendor, "a tool call in a user message")
        raise TypeError(f"cannot send {type(p).__name__} in a user message over Chat Completions")

    def reply(self, data: Any) -> Reply:
        return _reply(data, self.vendor)

    def stream_state(self) -> _Stream:
        return _Stream(self)

    # -- images, speech, transcripts, embeddings, models: OpenAI's REST shapes ---------
    # Hosts copy these routes unevenly; a host without one answers 404.

    def image_request(self, call: ImageCall) -> Request:
        if self.vendor == "xai":
            if call.images or call.mask is not None:
                return _xai_edit(call)
            if call.aspect_ratio is not None:
                _refuse(call, "xai", "size", "quality", "background", "format")
                body: dict[str, Any] = {
                    "model": call.model,
                    "prompt": call.prompt,
                    "aspect_ratio": call.aspect_ratio,
                }
                if call.n is not None:
                    body["n"] = call.n
                return Request("POST", "/images/generations", body)
        if call.aspect_ratio is not None:
            raise no_field(self.vendor, "aspect_ratio", "use size=")
        # OpenAI's routes, as every OpenAI-style host copies them; a host
        # without /images/edits answers 404.
        return _openai.image_request(call)

    def images(self, data: Any) -> Images:
        return _openai.images(data)

    def transcribe_request(self, call: TranscribeCall) -> Request:
        return _openai.transcribe_request(call)

    def transcript(self, data: Any) -> Transcript:
        return _openai.transcript(data)

    def speech_request(self, call: SpeechCall) -> Request:
        return _openai.speech_request(call)

    def speech(self, data: Any, headers: Any, call: SpeechCall) -> Audio:
        return _openai.speech(data, headers, call)

    def embed_request(self, model: str, texts: Sequence[str], dimensions: int | None) -> Request:
        return _openai.embed_request(model, texts, dimensions, self.base64_embeddings)

    def embeddings(self, data: Any) -> Embeddings:
        return _openai.embeddings(data)

    def models_request(self, cursor: str | None) -> Request:
        return Request("GET", "/models")

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        if isinstance(data, list):  # some hosts answer with a bare list
            data = {"data": data}
        return _openai.model_page(data)


# -- request ------------------------------------------------------------------------


def _choice(choice: str | dict[str, Any]) -> str | dict[str, Any]:
    if isinstance(choice, dict):
        return choice
    name = tool_name_choice(choice)
    if name is not None:
        return {"type": "function", "function": {"name": name}}
    return choice


def _tool(t: Tool | dict[str, Any]) -> dict[str, Any]:
    if isinstance(t, dict):
        return check_tool(t, "chat", "this host")
    fn: dict[str, Any] = {"name": t.name, "description": t.description, "parameters": t.parameters}
    if t.strict:
        fn["strict"] = True
    return {"type": "function", "function": fn}


def _image(p: Image) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": p.data_url()}}


def _refuse(call: ImageCall, vendor: str, *names: str) -> None:
    for name in names:
        if getattr(call, name) is not None:
            raise no_field(vendor, f"{name}=", "with aspect_ratio= or on an edit")


def _xai_edit(call: ImageCall) -> Request:
    """xAI edits in JSON: one input image as an `image_url` object."""
    if len(call.images) != 1 or call.mask is not None:
        raise ValueError("xAI edits exactly one image, with no mask")
    for name in ("n", "size", "quality", "background", "format"):
        if getattr(call, name) is not None:
            raise no_field("xai", f"{name}=", "on an image edit")
    body: dict[str, Any] = {
        "model": call.model,
        "prompt": call.prompt,
        "image": {"url": call.images[0].data_url(), "type": "image_url"},
    }
    if call.aspect_ratio is not None:
        body["aspect_ratio"] = call.aspect_ratio
    return Request("POST", "/images/edits", body)


# -- reply --------------------------------------------------------------------------


def _reply(data: Any, vendor: str) -> Reply:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    parts: list[Any] = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        parts.append(Thinking(reasoning, vendor))
    content = message.get("content")
    if isinstance(content, list):  # a few hosts (Mistral) send content parts
        content = _joined_text(content)
    if isinstance(content, str) and content:
        parts.append(Text(content, vendor, message))
    refusal = message.get("refusal")
    if isinstance(refusal, str) and refusal:
        parts.append(Text(refusal, vendor, message))
    calls = message.get("tool_calls") or ()
    for c in calls:
        fn = c.get("function") or {}
        text = fn.get("arguments")
        if isinstance(text, str):
            arguments, bad = parse_arguments(text)
        else:  # a few hosts send the object itself
            arguments, bad = (text if isinstance(text, dict) else {}), None
        parts.append(ToolCall(c.get("id") or "", fn.get("name") or "", arguments, bad, vendor, c))
    finish = choice.get("finish_reason") or ""
    if refusal and not content:
        stop = "refusal"
    else:
        stop = _STOPS.get(finish, "other")
        if stop == "end" and calls:
            stop = "tool_calls"  # several hosts say "stop" next to tool calls
    return Reply(
        message=Message("assistant", tuple(parts)),
        stop=stop,  # type: ignore[arg-type]
        stop_raw=finish,
        usage=_usage(data.get("usage")),
        model=data.get("model") or "",
        id=data.get("id") or "",
        raw=data,
    )


def _joined_text(content: list[Any]) -> str:
    """The text of content parts; other parts (Mistral `thinking`) stay in `raw`."""
    return "".join(
        c.get("text") or "" for c in content if isinstance(c, dict) and c.get("type") == "text"
    )


def _usage(u: Any) -> Usage:
    if not u:
        return Usage()
    details = u.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = u.get("prompt_cache_hit_tokens")  # DeepSeek
    # Databricks (Claude) counts the cache at the top level, outside
    # `prompt_tokens`, as Anthropic does: `input` counts them in.
    read = u.get("cache_read_input_tokens") or 0
    write = u.get("cache_creation_input_tokens") or 0
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return Usage(
        input=(u.get("prompt_tokens") or 0) + read + write,
        output=u.get("completion_tokens") or 0,
        cache_read=cached or read,
        cache_write=details.get("cache_write_tokens") or write,
        reasoning=reasoning or u.get("reasoning_tokens") or 0,
        raw=u,
    )


def _has_other(obj: dict[str, Any], known: frozenset[str] | set[str]) -> bool:
    # A plain loop, not any(...): this runs on every chunk, and a generator costs.
    for key in obj:  # noqa: SIM110
        if key not in known and obj[key] is not None:
            return True
    return False


class _Call:
    """One streamed tool call: its id, name pieces and argument pieces."""

    __slots__ = ("arguments", "id", "name", "type")

    def __init__(self, id: str, kind: str) -> None:
        self.id = id
        self.type = kind
        self.name: list[str] = []
        self.arguments: list[str] = []


class _Stream:
    """Rebuilds the reply a call that is not streamed gives, from the chunks."""

    __slots__ = (
        "adapter",
        "calls",
        "choice_extra",
        "done",
        "finish_reason",
        "id",
        "model",
        "reasoning",
        "reasoning_key",
        "refusal",
        "text",
        "top",
        "usage",
    )

    def __init__(self, adapter: ChatAdapter) -> None:
        self.adapter = adapter
        self.text: list[str] = []
        self.reasoning: list[str] = []
        self.reasoning_key = "reasoning_content"
        self.refusal: list[str] = []
        self.calls: dict[int, _Call] = {}
        self.finish_reason = ""
        self.usage: Any = None
        self.id = ""
        self.model = ""
        self.done = False
        self.top: dict[str, Any] = {}  # id, object, created, model, system_fingerprint, ...
        self.choice_extra: dict[str, Any] = {}  # index, logprobs, ... of the final choice

    def feed(self, event: str, data: Any, out: list[Event]) -> None:
        if not isinstance(data, dict):
            out.append(VendorEvent(event or "chunk", data))
            return
        if "error" in data and not data.get("choices"):
            raise self.adapter.error(None, data, None)
        usage = data.get("usage")
        if not self.top:
            self.top = {k: v for k, v in data.items() if k not in ("choices", "usage")}
            self.id = self.top.get("id") or ""
            self.model = self.top.get("model") or ""
        if usage:
            self.usage = usage
        before = len(out)
        other = bool(usage)
        choices = data.get("choices")
        if choices:
            choice = choices[0]
            delta = choice.get("delta") or {}
            self._delta(delta, out)
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
                self.done = True
                self.choice_extra = {
                    k: v for k, v in choice.items() if k not in ("delta", "finish_reason")
                }
                self.top.update(
                    (k, v)
                    for k, v in data.items()
                    if k not in ("choices", "usage") and v is not None
                )
            # Keys this adapter does not turn into deltas make the chunk a
            # VendorEvent too. Plain loops: this runs on every chunk.
            if not other:
                other = (
                    len(choices) > 1
                    or _has_other(delta, _DELTA_KEYS)
                    or _has_other(choice, _CHOICE_KEYS)
                )
        if other or len(out) == before:
            out.append(VendorEvent(event or "chunk", data))

    def _delta(self, delta: dict[str, Any], out: list[Event]) -> None:
        content = delta.get("content")
        if len(delta) == 1 and type(content) is str:  # the common chunk: text only
            if content:
                self.text.append(content)
                out.append(TextDelta(content))
            return
        if isinstance(content, list):  # content parts (Mistral)
            content = _joined_text(content)
        if isinstance(content, str) and content:
            self.text.append(content)
            out.append(TextDelta(content))
        for key in ("reasoning_content", "reasoning"):
            reasoning = delta.get(key)
            if isinstance(reasoning, str) and reasoning:
                self.reasoning_key = key
                self.reasoning.append(reasoning)
                out.append(ThinkingDelta(reasoning))
                break
        refusal = delta.get("refusal")
        if isinstance(refusal, str) and refusal:
            self.refusal.append(refusal)
            out.append(TextDelta(refusal))
        for c in delta.get("tool_calls") or ():
            index = c.get("index", 0)
            fn = c.get("function") or {}
            name = fn.get("name") or ""
            piece = fn.get("arguments") or ""
            entry = self.calls.get(index)
            if entry is None:
                entry = self.calls[index] = _Call(c.get("id") or "", c.get("type") or "function")
                if name:
                    entry.name.append(name)
                if piece:
                    entry.arguments.append(piece)
                out.append(ToolCallDelta(index, entry.id, name, piece))
                continue
            if c.get("id"):
                entry.id = c["id"]
            if name:
                entry.name.append(name)
            if piece:
                entry.arguments.append(piece)
                out.append(ToolCallDelta(index, "", "", piece))

    def finish(self) -> Reply:
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self.text) or None}
        if self.reasoning:
            message[self.reasoning_key] = "".join(self.reasoning)
        if self.refusal:
            message["refusal"] = "".join(self.refusal)
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": c.type,
                    "function": {"name": "".join(c.name), "arguments": "".join(c.arguments)},
                }
                for c in (self.calls[k] for k in sorted(self.calls))
            ]
        top = dict(self.top)
        if str(top.get("object", "")).endswith(".chunk"):
            top["object"] = top["object"].removesuffix(".chunk")
        choice = {"index": 0, **self.choice_extra}
        choice.update(message=message, finish_reason=self.finish_reason)
        data = {**top, "choices": [choice], "usage": self.usage}
        return _reply(data, self.adapter.vendor)


__all__ = ["ChatAdapter"]
