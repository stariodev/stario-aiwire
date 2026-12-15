# API audit, December 2026

Status: proposal for 0.2.0. Nothing here is built yet. Breaking changes are
free: 0.1.0 is not released.

Three sub-agents worked apart: one read the Go SDKs (openai-go,
anthropic-sdk-go, go-genai, go-openai) and net/http; one read the Vercel AI
SDK, LiteLLM, Simon Willison's `llm`, Rust `genai`, the official Python SDKs,
ReqLLM and PydanticAI; one audited this code against the owner's rules. This
note merges them. Claims the merge checked by hand are marked "checked".

## 1. Verdict

The shape holds: a `Provider` per vendor, cheap `Model` values, adapters with
no I/O, one message type, vendor state that goes back unchanged. The libraries
that users trust (the Stainless Go SDKs, go-genai, the AI SDK) agree on that
shape.

But 0.1.0 conceals too much, in four ways:

- A successful reply drops the vendor's JSON and the response headers.
- The request is built inside the call, so the user cannot see or change it.
- Some settings raise, some are dropped with no notice, and some are checked
  against rules on our side that are already stale.
- Vendor state rides in four different mechanisms.

## 2. The rules, merged

Each rule names where it comes from. The three reports agreed on all of them.

1. **Nothing is dropped.** Every result keeps the vendor's whole parsed JSON
   (`raw`) and the HTTP headers. Typed fields (`text`, `usage`, `stop`) are thin
   views over it. (Stainless `JSON.RawJSON()` and `ExtraFields`; go-genai
   `SDKHTTPResponse`; AI SDK `response.body`, `usage.raw`.)
2. **The request is a plain value.** The user can build it, read it, change it
   and send it. (Go `http.Request`; Stainless `client.Post(path, body)`;
   go-genai `ExtrasRequestProvider`.)
3. **One escape hatch, merged last.** `extra=` merges into the body after
   everything else; `headers=` overrides. Model defaults and call options merge
   deeply, never replace. (Official SDKs `extra_body`/`extra_headers`;
   openai-go `SetExtraFields`, `WithJSONSet`.)
4. **No capability tables on our side.** Map a setting to the vendor's field
   where one exists, and send it. Raise only where the wire has no field at
   all. Never check values or model names: the vendor knows better, and our
   copy goes stale. (LiteLLM issues 26444, 21195, 4769; go-openai's
   `checkEndpointSupportsModel`; langchaingo 1497.)
5. **Never drop a value because it is falsy.** Test `is None`, not truth.
   (go-openai issue 9: `temperature: 0` sent as nothing for five years.)
6. **No invented content.** The library writes no prompt text, picks no voice,
   guesses no media type for raw bytes, and converts no audio unless asked.
   (genai's hidden `-high` suffix and `max_tokens=1024`; LiteLLM's injected
   `extra_body`.)
7. **One convention for vendor state.** Every part that came from a vendor
   keeps its vendor name and its exact block. (genai `ContentPart::Custom`;
   AI SDK part-level `providerMetadata`; Anthropic `ToParam()`.)
8. **The transport is open.** The user can add middleware (logging, metering,
   auth) and query parameters. Retries are one visible layer. (Stainless
   `WithMiddleware`; net/http `RoundTripper`.)
9. **Streams hide no event.** Events the library turns into deltas come as
   typed deltas; every other event comes as a `VendorEvent` with its data.
   (`ssestream.Event{Type, Data}`; AI SDK `raw` parts; genai `raw_frame_sink`.)
10. **No dependencies, no hidden preprocessing.** Base64 and data URLs only
    where the wire needs them. A WAV header only when the user asks for one.
    (All three reports.)

## 3. Findings and decisions

"Accept" means build it in 0.2.0. Each finding has its evidence.

### Must change

| # | Finding | Decision |
| --- | --- | --- |
| 1 | `Reply` keeps no vendor JSON and no headers (`_model.py` `_send`, `_http`). Lost today: Anthropic `stop_details` and `container`, Anthropic `server_tool_use` usage, Gemini `groundingMetadata` (the main output of Google Search), citations, safety ratings, Chat `annotations` and `logprobs`, every rate-limit header. | Accept. `reply.raw`, `reply.headers`, `reply.status`; the same on `Images`, `Transcript`, `Embeddings`; `stream.response` (headers at open); `err.headers`. |
| 2 | The request is invisible and fixed: library defaults (`max_tokens`, `store:false`, `include`) cannot be seen before sending. | Accept. `model.request(prompt, **options) -> Request(method, path, body, headers)`. `generate` and `stream` also take a `Request`. Edit `req.body` like a dict. |
| 3 | A call's `extra` or `headers` replaces the model's instead of merging (`{**defaults, **options}`). A call's `extra={"include": [...]}` removes `reasoning.encrypted_content` and breaks reasoning replay with no error. | Accept. Deep merge of model and call `extra` and `headers`. Remove the rule "a `None` in `extra` deletes a key": edit `req.body` instead. |
| 4 | `max_tokens=0` is replaced by a default on Anthropic, Chat and Gemini (`anthropic.py:96`, `chat.py:88`, `gemini.py:108`; checked). Anthropic documents `max_tokens: 0` for cache pre-warming. | Accept. `is not None` for every numeric option. |
| 5 | Four mechanisms for vendor state: `Thinking.state` (any type), `Raw.data` plus `Raw.text`, `ToolCall.meta`, `Image.meta`. OpenAI's plain text comes back as `Raw`, not as text. Tool arguments are parsed and encoded again on each turn; bad JSON becomes the magic key `__invalid_json__`. | Accept. Every part gets `vendor` and `raw` (the exact block). A `Text` part for model output (a `str` still works as input). `ToolCall.arguments_json` keeps the exact text and goes back unchanged; `arguments` is `{}` when it does not parse, and the tool fails with an error that says so. `Raw` is only for blocks the library does not model. |
| 6 | `Provider` hides Stario's `middleware` and `params`. No logging, metering or gateway query parameters without a custom transport. | Accept. `ai.anthropic(middleware=[...], params={...})`. The retry layer stays innermost and visible. |
| 7 | Validation is uneven. Raised but sendable: Anthropic `temperature`, `detailed=True` unless the model name starts with "whisper" (already wrong for Together's `openai/whisper-large-v3`), a tool name in `tool_choice` on Anthropic and Gemini, Gemini `size` values. Dropped with no notice: `thinking=True` on Chat hosts. | Accept rule 4. Send what has a field; let the vendor answer. Raise only where the wire has no field (Responses `stop`, Gemini `n`, Gemini `quality`). `tool_choice` takes `"auto"`, `"none"`, `"required"`, a tool name, or the vendor's own dict. `thinking=True` on a Chat host raises (no standard field; use `extra`). `cache=True` stays a no-op where caching is automatic (OpenAI, Gemini), and the docs say so. |
| 8 | A pydantic schema goes out with `strict: true` but is not strict (no `additionalProperties: false`, optional fields not required; checked by the audit with pydantic installed). OpenAI answers 400. `model_json_schema()` runs on every call. | Accept. Remove the pydantic duck typing. A dict schema still works: `output=MyModel.model_json_schema()`. |
| 9 | Gemini moves a system message from the middle of a conversation to the top (`gemini.py`). | Accept, narrowed. The audit's claim that Anthropic rejects a mid-conversation `system` turn is wrong for current models: Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable accept it (checked against the Claude API reference). Keep passing it through on Anthropic, OpenAI (`developer`) and Chat. On Gemini, raise instead of moving it. |

### Should change

| # | Finding | Decision |
| --- | --- | --- |
| 10 | Anthropic `max_tokens` defaults differ: 16 000 for a call, 64 000 for a stream. The same call can be cut only when not streamed. | Accept. One default (16 000), visible in `model.request()`. |
| 11 | The library writes content: Gemini `transcribe` writes an English instruction; Gemini `speak` writes `"{instructions}:\n{text}"`; voices default to "alloy" and "Kore"; Gemini audio gets a WAV header the user did not ask for; the speech media type comes from the requested format, not from the response. | Accept. Remove Gemini `transcribe` (`generate(user(audio, "Transcribe."))` is one line and honest). `voice` is required. Return audio as the vendor sent it, with its media type from the response; add `Audio.to_wav()` (about 15 lines, no `wave`). |
| 12 | Silent media defaults: `Image(data=jpeg_bytes)` is labeled `image/png`; `Document.name="document.pdf"` is sent to Anthropic as the title the model reads. | Accept. `media_type` is required with raw `data` (`Image.file()` still guesses from the name). `Document.name` is optional; Anthropic gets a `title` only when one is given. |
| 13 | Gemini streams join text with `+=` (quadratic: 80 000 deltas take 683 ms). Images are base64-encoded again on every turn of a conversation (a 5 MB image costs 9 ms of base64 per turn); images from a vendor are decoded, then encoded again. | Accept. Join pieces once. Keep the base64 text an image arrived with, and encode user images once (cached on the part). |
| 14 | `embed` ignores model `headers` and `timeout`, takes no `extra`, returns no usage. | Accept. `Embeddings(vectors, usage, raw, headers)`. |
| 15 | Names: the option `stop` (sequences) collides with `reply.stop` (reason); `Options` and `CallOptions` are two types for one idea; `Provider.embed` duplicates `Model.embed`. | Accept. `stop_sequences`; one `Options`; remove `Provider.embed`. Keep `image()`: renaming it buys nothing. |
| 16 | `run` changes the last reply after `on_step` saw it (summed usage), and `Reply.messages` is empty on replies `run` did not make. | Accept. `run` returns `Run(reply, messages, usage, steps)`, with `.text` for the common case. `Reply` loses `messages` and `steps`. |
| 17 | Streams drop events they do not know (Anthropic delta types, Chat `audio` and `annotations`). | Accept. `VendorEvent(type, data)` for every event that is not a delta. `s.text()` filters as now. |
| 18 | Errors keep the request id and `retry-after` but not the headers. | Accept (part of 1). |

### Keep as is

- The `Provider` and `Model` split, `connect()`, the frozen `Model`, `with_options`.
- `effort` sent as given and `thinking: bool`: a mapping table would go stale.
- Adapters with no I/O; `AIWireError` before a request for a call a vendor does not offer.
- `store: false` by default on OpenAI: stateless is the point; `model.request()` now shows it.
- Retries as middleware (2, `retry-after` obeyed, over 60 s returns the error);
  600 s for a call, none for a stream.
- Base64, data URLs and the extension table: the wire needs a media type.
- `testing.fake`, `call_tools`, `@tool` from signatures, strict schemas from types.
- `array("f")` embeddings from base64.
- `Provider.client` stays public: the way to reach routes the library does not
  cover (batches, files). The README will say so.

## 4. 0.2.0 at a glance

```python
async with ai.anthropic(middleware=[log_requests]) as claude:
    model = claude.model("claude-opus-5-5", effort="low", max_tokens=8000, system="Be brief.")

    reply = await model.generate("Hi")
    reply.text, reply.stop, reply.stop_raw, reply.usage
    reply.headers["anthropic-ratelimit-requests-remaining"]
    reply.raw.get("stop_details")                       # every vendor field

    req = model.request([user("Weather?")], tools=[weather])   # a plain value
    req.body["container"] = reply.raw["container"]["id"]       # any vendor field
    reply = await model.generate(req)

    async with model.stream(req) as s:                  # s.response.headers
        async for event in s:                           # deltas, and VendorEvent for the rest
            ...

    run = await model.run("Weather in Oslo and Rome?", tools=[weather])
    run.text, run.messages, run.usage, run.steps
```

## 5. Cost

About 400 changed lines across the adapters, `_model.py` and `_messages.py`,
and most tests touched. No new dependency. Memory: `raw` holds JSON the
library already parsed (the parts point into it), so a reply grows by one
reference, not by a copy. One measurement to repeat after the change: the
stream benchmark, since `VendorEvent` adds an object per unknown event.
