# stario-aiwire: design

Status: 0.3.0, December 2026. 0.2.0 was a rebuild from the ground up on
the rules in [api-audit.md](api-audit.md); 0.3.0 adds what the persona
review ([persona-review.md](persona-review.md)) found missing (sections 12
to 15). This note says what the library is and why
each part has its shape.

## 1. The idea

Calls to model vendors were the largest memory cost in Mono apps: on top of
Stario, `anthropic` added 68 MB and `pydantic_ai` 37 MB. Stario 5.10 ships
an HTTP client with HTTP/2, a C server-sent events reader and a 3 MB import.
stario-aiwire puts the vendor APIs on that client, and it adds no dependency.

Three sub-agents surveyed how others do it (the Go SDKs and net/http; the
Vercel AI SDK, LiteLLM, `llm`, Rust `genai`, the official Python SDKs). The
libraries users trust agree on a few rules; the ones users complain about
break them. Section 2 lists the rules; the rest of this note is how the
code keeps them.

## 2. Rules

1. **Nothing is hidden.** Results keep the vendor's JSON (`raw`), `headers`
   and `status`; typed fields are views. Streams yield every event.
2. **The request is a plain value** (`Request`), built, read, changed, sent.
3. **One escape hatch, merged last:** `extra` into the body, `headers` over
   the provider's. Model and call options merge deeply.
4. **No capability tables here.** A setting goes to the vendor's field; where
   the vendor has none, `ValueError` before a request. No value checks, no
   model-name checks.
5. **`None` is unset**, tested with `is None`. A `0` is sent.
6. **No invented content:** no prompt text, no default voice, no guessed
   media type for raw bytes, no audio conversion unless asked.
7. **One convention for vendor state:** `vendor` and `raw` on every part.
8. **The transport is open:** `middleware` and `params` on the provider;
   `provider.send()` for any route.
9. **No dependencies, no hidden preprocessing.** Base64 and data URLs only
   where the wire needs them.

## 3. Structure

```
Provider   one Stario Client per vendor: key, base URL, middleware, retries, HTTP/2
  .send(Request) -> Response        any route
  .models()                         every page
Model      provider + model name + default options (a frozen value)
  .request(prompt, stream=?)  -> Request
  .generate(prompt | Request) -> Reply
  .stream(prompt | Request)   -> Stream
  .extract(T, prompt)         -> T
  .run(prompt, tools=...)     -> Run
  .count_tokens / .embed / .image / .transcribe / .speak
Adapter    per wire protocol, no I/O: Call -> Request, JSON -> results, events -> Reply
```

Four adapters serve twelve providers: Anthropic Messages, OpenAI Responses,
Gemini `generateContent`, and Chat Completions (OpenAI's `api="chat"`,
OpenRouter, Groq, DeepSeek, xAI, Mistral, Together, Fireworks, Cerebras,
Ollama, any compatible server). A Chat host differs in three settings: the
name of the output limit, the system role, and whether it takes
`stream_options`.

Why `Provider` and `Model` apart: Stario's own split (`Client` is policy,
`Transport` is connections), and the shape of real apps, which open one
provider per vendor and keep several models on it.

Why `Request`: the Go SDKs and net/http make the request a value the caller
holds. It ends the questions "what did the library send" and "how do I add
a field it does not name": `model.request()` shows every default the library
set (Anthropic's `max_tokens`, OpenAI's `store: false` and `include`), and
the body is a dict to edit. `extra=` stays as the one-line form of the same
thing. A key is removed by editing the request, so a `None` in `extra` is
an honest JSON null.

## 4. Parts and vendor state

A part is a `str`, or `Text`, `Image`, `Audio`, `Document`, `ToolCall`,
`ToolResult`, `Thinking`, `VendorBlock`. Every part a vendor made carries
`vendor` (the adapter's name) and `raw` (the exact block). An adapter sends
a part whose `vendor` is its own as `raw`, unchanged; it translates another
vendor's part from its plain fields, or drops it (`Thinking`,
`VendorBlock`). So signatures, encrypted reasoning, item ids and server tool
blocks go back exactly, and a conversation still moves to another vendor
with its words.

`ToolCall.invalid` holds argument text that did not parse (an output limit
cut it); `arguments` is then `{}`, and running the tool returns an error
result that says so. Nothing raises inside a stream for it.

`Image`, `Audio` and `Document` hold bytes with a required media type. They
encode base64 once and keep it for every later turn; parts from a vendor
keep the base64 it sent and decode only when `data` is read. `Audio.to_wav()`
wraps raw 16-bit PCM in a 44-byte header (no `wave`), reading the rate from
the media type.

## 5. Settings

Each adapter maps the neutral options to its fields and raises where it has
none (OpenAI Responses has no stop sequences; Gemini has no field for a
system turn mid-conversation, no `n` for images, no speech speed). Values go
as given: `effort` is the vendor's own level name, image sizes are the
vendor's own strings.

`cache=True` asks for caching where it is opt-in (Anthropic) and is a
documented no-op where caching is automatic (OpenAI, Gemini).
`thinking=True` asks for summaries where the vendor has a switch
(Anthropic, OpenAI Responses, Gemini); Chat Completions has no standard
field, so it raises there.

`tool_choice` takes `"auto"`, `"none"`, `"required"`, a tool name, or the
vendor's own dict, so forced and named choices reach every vendor.

## 6. Streams

`model.stream()` is an async context manager, as Stario's `client.stream`
is: leaving the block resets the HTTP/2 stream. The adapter's `StreamState`
turns each server-sent event into a delta, or a `VendorEvent(type, data)`;
it knows the vendor's final event, and a stream that ends without it raises
`StreamEndedError` with the partial reply. `finish()` rebuilds the vendor's
JSON, so `reply.raw` has the same shape as a call that is not streamed.

The SSE reader is Stario's C `EventReader`; JSON goes through `stario.json`,
so `set_codec(orjson.dumps, orjson.loads)` speeds up both the app and this
library.

## 7. Transport

- **HTTP/2 by default** over TLS; one TLS context per process (each holds a
  copy of the trust store, about 0.75 MB); a `Transport` per provider.
- **Middleware:** the user's layers run outermost, the retry layer inside.
- **Retries:** before any answer byte, on failed connects and 408, 409, 429,
  500, 502, 503, 504, 529; `retry-after(-ms)` obeyed, a wait over 60 s
  returns the error; otherwise 0.5 s doubling with jitter, up to 8 s; 2 by
  default. A stream that started is never retried.
- **Timeouts:** 600 s for a call, none for a stream (HTTP/2 pings find a dead
  connection), an optional `stall_timeout`.

## 8. Review

An independent review of the rebuild found 14 issues; each is fixed with a
test in `tests/test_review.py`, or settled here. Fixed: a `Request` shared
dicts with the model's defaults and the conversation's raw blocks (now a
copy); structured output was parsed on a paused turn; a named `tool_choice`
forced every step of `run`; `count_tokens` ignored `extra`; a streamed Chat
reply's `raw` lacked the vendor's top-level fields; `raw` was masked for
images and embeddings; Gemini streams hid chunks that also carried
metadata, and their made-up call ids did not match the reply's; Anthropic
sent another vendor's image in an assistant turn; a stream's error event
had no class and no headers; multipart `extra` values were written as
Python reprs; OpenAI's `include` overrode the user's `extra`.

Left open, to settle with a live call: whether DeepSeek's thinking mode
needs `reasoning_content` sent back on tool-call turns. The Chat adapter
sends no reasoning back today, because other hosts refuse it.

## 9. Testing

`stario_aiwire.testing.fake(*script, wire=...)` is a provider whose vendor is
a Stario app behind `AppTransport`, speaking any of the four wire formats;
`turn(...)` scripts thinking, server tools, pauses, refusals and usage.
`Canned` (public too) is the low-level vendor the library's own tests use
over in-memory HTTP/2. `tests/live/` calls the real vendors with
`AIWIRE_LIVE=1`.

An answer the adapter cannot read ends as a `AIWireError`, never as an error
from inside the adapter: `Provider` and `Stream` read the body and call the
adapter through one guard (`_parse`), which turns a `KeyError`, `TypeError`
or `RecursionError` into `AIWireError` (the parse error is its cause) and
checks that each typed field of the result has its type. The adapters stay
plain `.get` code. `tests/test_fuzz.py` holds the rule with seeded fuzzing
of every wire; `AIWIRE_FUZZ=<n>` runs n times as many cases.

## 10. Left out, for now

File uploads (reachable through `provider.send`), video, realtime voice,
streamed images and speech, Bedrock Converse (one API for every Bedrock
model; Claude goes through InvokeModel), AWS SSO and assume-role profiles,
Google workload identity federation, a price table (prices change; the
`on_usage` hook gives the tokens).

## 11. Batches

`provider.batches` (`_batches.py`) holds the vendor batch I/O; the adapters
stay free of I/O and parse each answer. Items are `Request`s, so a batch
sends exactly what `generate` would. Result files are streamed line by
line through the provider's client (middleware and retries apply), not
read whole. A vendor takes headers once per batch: items must share them,
and they go on the create call. A Gemini cancel answers with an empty body,
so `cancel` fetches the batch after it.

## 12. Options are checked by name

An option name that `Options` does not declare raises `TypeError` with the
closest name (`difflib`, loaded only on that path). Before 0.3.0 a
misspelled `temprature` vanished, which broke rule 2 (a setting goes to a
field or raises). Values are still not checked: the vendor answers.

## 13. Usage, limits and per-attempt middleware

- `Provider(on_usage=)` is one hook for cost: `(model, usage)` after every
  call that reports usage, a cancelled stream included. It is called before
  structured output is parsed, so a parse error still counts its tokens.
- `max_concurrency` is a semaphore at the provider: `send` holds it for the
  exchange, a stream from open to close.
- `attempt_middleware` sits inside the retry layer. Request signing (SigV4)
  lives there, so every attempt is signed fresh.
- `throttle(n, per, burst)` is GCRA: even spacing with a burst allowance,
  no lock (one loop, no await between read and write).

## 14. Streams that end early, fallback, sync

- Leaving a stream before the end builds the reply from the state the
  events filled so far, with `stop="cancelled"`; a truncated stream keeps
  its reply on `s.reply` as well as on the error.
- `fallback(...)` reuses the tool loop (`run_loop`) over its own
  `generate`, so each step falls back on its own. It refuses a `Request`:
  a request is built for one vendor.
- `sync` is one event loop on a daemon thread; every blocking call is
  `run_coroutine_threadsafe(...).result()`. One implementation, no drift.

## 15. Cloud hosts and auth

`_clouds.py` builds providers for Azure OpenAI, Claude in Foundry, Bedrock
and Vertex; their adapters subclass the Anthropic and Gemini ones and change
only paths, the version field and the stream decoder (Bedrock's AWS event
stream, through `Adapter.decode_stream`, CRCs checked). `auth.py` holds the
credential chains without an SDK: SigV4 (checked against AWS's test-suite
vectors), RS256 for Google service accounts in pure Python (checked against
`openssl`), Entra client secret and managed identity, and a token cache
that refreshes 5 minutes early, one refresh at a time. Nothing in it loads
until a cloud function is called.
