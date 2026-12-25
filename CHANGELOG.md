# Changelog

## 0.5.0

Requires Python 3.14+ and `stario>=6.0.0` (matching Stario 6.0 and `stario-create 6.0`):

- **Breaking:** dropped Python 3.12 and 3.13 (`requires-python = ">=3.14"`,
  `stario>=6.0.0`). Both GIL and free-threaded builds are supported (`3.14`,
  `3.14t`, `3.15`, `3.15t`).
- **Stario 6.0 compatibility:**
  - Fixed `Stream.__aexit__` when `self._block.__aexit__` re-raises an enriched
    `TimeoutError` on a timed-out stream: `s.reply` (`stop="cancelled"`), partial
    usage reporting, and OpenTelemetry span closure now always run.
  - Updated `test_mcp_answers_of_another_shape` for `stario 6.0`'s strict RFC 8259
    JSON decoding (rejects `NaN` with `MCPError`).
- **Free-threaded safety:**
  - Guarded `_shared_tls()` initialization with a `threading.Lock()` to prevent
    initialization races under free-threaded builds.
- **Python 3.14 features:**
  - PEP 696 generic result types: `Reply[T = Any]`, `Run[T = Any]`, `Stream[T = Any]`,
    `FallbackStream[T = Any]`, and `SyncStream[T = Any]`, with `@overload` typing on
    `generate`, `stream`, and `run` so `output=T` preserves static types.
  - PEP 649 deferred annotations: removed `from __future__ import annotations` across
    the library, tests, and examples so local classes work directly with `@ai.tool`,
    `ai.schema_of`, and `model.extract`.
  - Removed `hasattr(typing, "ReadOnly")` compatibility checks in `_schema.py`.
- **CI:**
  - Updated matrix to Python `3.14`, `3.14t`, `3.15`, and `3.15t`.

## 0.4.0

Wire correctness, agent ergonomics, sub-agents recipe, and property-based tests:

- **Wire and retry fixes:**
  - OpenAI Responses `_Stream` keeps the authoritative `response.output` when complete,
    separates summary and raw thinking deltas, and strips `vendor`/`raw` on synthetic
    partial parts from cut streams.
  - Anthropic `_Stream` appends `signature_delta` parts and ignores empty signatures.
  - `anthropic()`, `azure_anthropic()`, and `AnthropicAdapter` accept `anthropic_version=`.
  - `count_request(call, extra=None)` merges `extra` across Anthropic, OpenAI, Bedrock,
    Gemini, and Vertex (`VertexAnthropicAdapter` merges `extra` after its default
    `anthropic_version`).
  - `retrying(..., body_retry_after=True)` reads non-bool numeric `retry_after` from
    Databricks 429 JSON bodies when no `Retry-After` header is set; `parse_retry_after`
    ignores non-finite values (`nan`, `inf`).
  - `DatabricksChatAdapter` rejects `Audio` parts and preserves own `Thinking.raw` on
    tool-only turns.
  - `fallback.worth_another` keeps HTTP 408 and 409 retryable and stops on
    `BadRequestError` / `AuthenticationError` when `status is None`.
  - `_from_function` forwards `strict=` to `schema_of`.
  - `Stream._keep_partial` strips cancelled `Text` parts to plain `Text(part.text)`.
  - `Model._merged`, `Model._build`, `Model._own`, `Model._endpoint`, and
    `Provider.model` normalize `headers` keys to lowercase so mixed-case headers merge
    without duplicates.
  - `loader_of` rejects bare `list`, `set`, `frozenset`, and `tuple` with `TypeError`.
  - `@ai.tool` serializes `dataclass` return values with `dataclasses.asdict`.
- **Errors and developer ergonomics:**
  - `APIError` carries optional `model`, `method`, and `path` fields and includes them
    in `__str__` (populated on `Provider.send`, `Stream._error`, `Stream._read`, and
    batch result file downloads).
  - `check_options` detects provider settings (derived from `Settings` plus factory
    keywords, including `name`) and points callers to the provider factory or `settings={...}`.
  - `_check_tool_choice` rejects `tool_choice="any"` (suggests `"required"`) and
    unknown tool names with `difflib` suggestions in both `Model._build` and `Model.count_tokens`.
  - `Model.__aenter__` and `SyncModel.__enter__` raise `TypeError` when the model does
    not own its provider; `Model.with_options` returns `owns_provider=False`.
  - `ai.schema_of` is exported publicly at the package root.
  - `SyncModel` methods are fully typed to match `Model`, including `SyncModel.batch`.
  - Deduplicated HTTP error-body decoding (`_decode_error_body`) and the `Stream._read` loop.
- **Docs, examples, and skills:**
  - Added `examples/subagents.py` (offline-runnable `SubAgents` recipe with per-session
    locks and task cleanup) and `skills/stario-aiwire/references/subagents.md`.
  - Updated `skills/stario-aiwire/` for 0.4.0.
  - Removed obsolete design notes (`docs/api-audit.md`, `docs/persona-review.md`,
    `docs/comparison.md`) and updated `README.md`, `docs/design.md`, and
    `examples/agent_today.py`.
- **Tests:**
  - Added Hypothesis as a dev-only dependency with deterministic CI-safe profiles and
    `tests/test_properties.py` (lossless store round-trips, `pending_calls`, strict
    schema laws and loader safety, immutable merge, case-insensitive headers, WAV header
    invariants, `prices.cost` / stateful `Tally` machine, AWS `event_stream` and SSE
    byte-boundary independence, `mcp._unique`, `parse_arguments`, `parse_retry_after`).
  - Added `tests/test_audit_fixes.py` covering every wire, DX, parity, and sub-agent fix.

## 0.3.0

Renamed from stario-muse to stario-aiwire (import `stario_aiwire`; the base
error is `AIWireError`; env vars `AIWIRE_LIVE`, `AIWIRE_FUZZ`).

- `skills/stario-aiwire/SKILL.md`: how a Stario app uses the library, checked
  by building the examples in a generated app.
- `conformance/`: request bodies and example answers checked against the
  vendors' own API specifications. Fixed what it found: `temperature` raises
  on Anthropic API 2026-10-21; `thinking_tokens` and `cache_write_tokens` are
  read; `input_image` sends `detail`; Gemini enums go upper case and
  `effort="max"` raises; Gemini embeddings use `embedContentConfig`.
- `tests/test_fuzz.py`: hostile answers on every wire end as a result or an
  `AIWireError`. Fixed what it found (internal errors on missing keys, wrong
  types, non-JSON bodies, deep nesting, bad base64, bad MCP messages, batch
  results).

What the five persona reviews asked for (`docs/persona-review.md`).

- Cloud hosts: `azure()` (Azure OpenAI v1, Responses or Chat),
  `azure_anthropic()` (Claude in Foundry), `bedrock()` (Claude through
  InvokeModel, AWS event-stream decoding), `vertex()` (Gemini or Claude).
  `stario_aiwire.auth`: SigV4, Google ADC with pure-Python RS256, Entra ID,
  managed identities, a refreshing token cache. No new dependency.
- `databricks()`: Model Serving and the AI Gateway, with Chat Completions,
  Responses, Open Responses, Anthropic Messages or Gemini; Claude's
  reasoning blocks kept between turns; 429 bodies read for `retry_after`.
  `auth.databricks_token()` and `auth.databricks_host()`: personal tokens,
  OAuth service principals (Databricks Apps), Azure service principals,
  `~/.databrickscfg` profiles, and the token of a notebook, job or serving
  endpoint.
- Batches: `model.batch({...})`, `provider.batches.create/get/wait/cancel/results`
  for Anthropic, OpenAI (and Chat hosts with its routes) and Gemini.
- `fallback(model_a, model_b, ...)`: `generate`, `extract`, `stream`, `run`
  tried in order on overload, rate limits, 5xx, connect failures, deadlines.
- `stario_aiwire.sync`: blocking `connect`, `wrap`, `SyncModel`, `SyncStream`.
- `Provider(on_usage=)`: `(model, usage)` after every call that reports
  usage. `Provider(max_concurrency=)`. `throttle(n, per, burst)` middleware.
  `Provider(attempt_middleware=)` runs inside the retry layer.
- A stream left early keeps a reply with `stop="cancelled"`; a truncated
  stream keeps its reply on `s.reply`.
- `extract(..., retries=N)` asks again with the parse error.
- `run(..., on_tool_error=)` and `call_tools(..., on_error=)` decide what the
  model reads when a tool raises.
- `embed(texts, batch_size=, concurrency=)` splits long lists.
- Pydantic models work as `output=` by duck typing (schema
  made strict, `model_validate` loads).
- Breaking: an unknown option name raises `TypeError` (it was ignored).
  `UnsupportedError` (a `AIWireError` and a `ValueError`) replaces the plain
  `ValueError` and `AIWireError` for settings and routes a vendor lacks. A
  vendor tool dict written for another wire protocol raises it too.
- `testing.fake(..., wire="anthropic"|"openai"|"chat"|"gemini")`, `turn(...)`
  for thinking, server tools, pause, refusal and usage; requests keep
  method, path and headers; `Canned`, `Answer` and `sse` are public.
  `error.kind` defaults to the vendor's word for the status.
  The fake answers embeddings and batches, and builds without an event loop.
- `dir(stario_aiwire)` lists the public names only.
- `Provider(tokens_per_minute=)`: a rolling budget on reported tokens.
- `Provider(tracer=)`: OpenTelemetry GenAI spans, no dependency.
- `fallback(...).run()` with no `tools=` lets each model send its own tools.
- `stario_aiwire.mcp`: an MCP client over Streamable HTTP and stdio (protocol
  2025-11-25, also 2025-06-18 and 2025-03-26). `server.tools()` gives aiwire
  `Tool`s for `model.run`; an `isError` result reaches the model as an error
  result with the server's text. Resources, prompts, server pings,
  `list_changed`, SSE resume, timeouts with cancel notices, `MCPError`.
- `stario_aiwire.prices`: `cost(reply)`, `lookup`, `add`, and `Tally`, an
  `on_usage` hook with a spend cap (`guard()` raises `BudgetError`). List
  prices of 10 December 2026 for Anthropic, OpenAI, Gemini, xAI, DeepSeek.
- `benchmarks/soak.py`: a soak test of 100 000 calls or more against a
  vendor with faults (429 storms, 5xx, cut streams, stalls); results in
  `docs/soak.md`. `tests/test_soak.py` runs a short version.
- Fixed: a stream left with `break` stayed in memory until a full GC
  (10 000 early exits grew RSS from 371 MB to 1 091 MB). `Stream` now
  closes its reader on exit.
- Fixed: a stream that failed to open (429, 5xx, 400) left a reference
  cycle for each failure.
- `benchmarks/memory_providers.py`: memory and import time per vendor,
  against each vendor's own SDK, in a bare process and in a Stario app.
  Bytecode is always written, even when the shell sets
  `PYTHONDONTWRITEBYTECODE`: without it every run compiled the source again
  and the SDK figures read 7 to 100 MB high.
- `benchmarks/memory_agents.py`: one agent with one tool, against LangChain,
  Pydantic AI, the OpenAI Agents SDK and Google ADK.
- `examples/agent_today.py`, `docs/agents.md`: an agent with today's API, and
  the proposed agent layer.
- `Text(..., cache=True)`: a portable prompt-cache breakpoint.
- `bedrock(access_key=, secret_key=, session_token=)`; a missing key names
  the page where the vendor makes one.
- Typing: `Headers` on results and errors, `Middleware` for middleware.
- `tests/live/`: live calls to every vendor, skipped without `AIWIRE_LIVE=1`.
- `tests/test_fuzz.py`: seeded fuzzing of replies, streams (SSE and the AWS
  event stream), other routes, error statuses, requests and MCP answers;
  `AIWIRE_FUZZ=<n>` runs n times as many cases, `AIWIRE_FUZZ_SEED` one case.
- Fixed: an answer that is not JSON, or JSON of another shape than the
  vendor's API documents (a missing key, a list for an object, a delta for
  a block that never started), raised `KeyError`, `TypeError`,
  `AttributeError`, `JSONDecodeError` or `RecursionError` from inside an
  adapter. It raises `AIWireError` now, with the parse error as its cause; so
  does a reply, event or other result whose typed field has the wrong type,
  which before failed later in the app's code. A vendor's base64 that does
  not decode raises `AIWireError` when `data` is read.
- Fixed: `extract` returned `None` when the model stopped for tool calls or
  a pause; it raises `OutputError` with the reply.
- Fixed: MCP answers of another shape (list items that are no objects, a
  cursor that is no string, an `application/json` body that is not JSON,
  nested batches) raised from inside the client; they are skipped, or raise
  `MCPError`.
- A tool call in a user turn (OpenAI, Chat Completions) and a document in an
  assistant turn (OpenAI) raise `UnsupportedError`, not `TypeError`. A
  `text/*` document that is not UTF-8 raises a `ValueError` that says so
  (Anthropic). Gemini sends a tool result for a call that came with no name.
- Batch answers and result files of another shape raise `AIWireError` too.
- Spec conformance (December 2026):
  - `temperature` raises `UnsupportedError` before a request where the
    adapter sends API version 2026-10-21 (Anthropic, Foundry, Databricks);
    Bedrock and Vertex still send it.
  - Usage: Anthropic's `output_tokens_details.thinking_tokens` is
    `reasoning`; `cache_write_tokens` is `cache_write` (Responses and Chat
    Completions); Databricks' top-level `reasoning_tokens`,
    `cache_read_input_tokens` and `cache_creation_input_tokens` are read,
    and `input` counts the cached tokens.
  - OpenAI `input_image` parts send `detail: "auto"`.
  - Gemini: `thinkingLevel` and `imageConfig.background` go in upper case;
    `effort="max"` raises; embeddings send
    `embedContentConfig.outputDimensionality`.
  - Databricks Chat sends no `stream_options`, and a system message after
    the first turn raises `UnsupportedError`.
- A stream error event names its host (`bedrock`, `vertex`, `databricks`),
  as the host's HTTP errors do. Leaving a stream after the app caught the
  reader's `AIWireError` raises no second error.
- `testing.fake()` answers images (generation and edits), speech and
  transcription on "openai", "chat" and "gemini": an `Image` (or a list),
  `bytes` or a `str` from the script, else a 1x1 PNG (`testing.PIXEL`), a
  few bytes of silence or `"fake transcript"`. `FakeProvider.like(*args,
  **kwargs)` stands in for any provider factory: settings apply, `token=`
  becomes the `authorization` header, the script and `requests` are shared.
  A fake times out after 10 s.
- Fixed: a request body over 2 MiB (an image edit with a photo) hung the
  `Canned` vendor until the 600 s deadline: Stario's in-memory HTTP/2 stops
  such a body; it now goes over HTTP/1.1.
- `prices.Tally(limit, unpriced=...)`: with `"block"`, `guard()` refuses the
  next call once any usage had no price. The default is `"block"` when a
  limit is set (a cap must not miss a model it cannot price), else `"allow"`.
- Docs: each cloud function says when missing credentials raise; `fallback`
  states what it takes, returns and moves on for.
- `ai.dumps(messages)` and `ai.loads(text)`: a conversation as lossless,
  versioned JSON text, for one database column; the next request to the
  same vendor sends the same bytes. `ai.pending_calls(messages)`: the tool
  calls the last assistant message still waits on.
- `Tally.blocked`: whether `guard()` refuses the next call.
- `connect(spec, settings=...)` (and `sync.connect`) types `settings` as the
  provider function's keywords (`{"host": ..., "api": "anthropic"}`).
- `docs/stability.md` (semver, deprecation, leaving) and `SECURITY.md`.

## 0.2.0 (unreleased)

A rebuild from the ground up on the rules in `docs/api-audit.md`. 0.1.0 was
never released; nothing below is a migration burden.

- Every result keeps `raw` (the vendor JSON), `headers` and `status`; errors
  keep `headers` and `body`; `Usage.raw` keeps the vendor's usage object.
- `model.request(...)` returns a `Request` (method, path, body, headers);
  `generate` and `stream` take one; `provider.send(Request)` reaches any route.
- One convention for vendor state: `vendor` and `raw` on every part
  (`Text`, `ToolCall`, `Thinking`, `Image`, `VendorBlock`), sent back exactly.
- Streams yield a `VendorEvent` for every event that is not a delta;
  `stream.response` has the headers at open; `StreamEndedError` for a cut stream.
- Settings go to the vendor's field or raise; no value or model-name checks.
  `tool_choice` takes a tool name or the vendor's dict. `stop` is now
  `stop_sequences`. A `0` is sent as `0`.
- `extra` and `headers` merge with the model's; a `None` in `extra` is JSON null.
- `Provider(middleware=, params=)`.
- `Model.run` returns `Run(replies, messages, usage)`; the schema rides on
  every step, only the final answer is parsed.
- Media: raw bytes need a media type; base64 is made once per part; speech
  comes as the vendor sent it (`Audio.to_wav()` for raw PCM); `voice` is
  required; Gemini transcription is gone (use `generate` with the audio).
- `TokenCount`, `Embeddings` results; `ModelInfo.raw`.
- Removed: pydantic duck typing (pass `Model.model_json_schema()`).

## 0.1.0 (never released)

First version: four wire protocols, twelve presets, generate, stream,
extract, run, embed, images, speech, transcripts, token counts, model lists.
