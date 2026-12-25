# stario-aiwire

[![CI](https://github.com/stariodev/stario-aiwire/actions/workflows/ci.yml/badge.svg)](https://github.com/stariodev/stario-aiwire/actions/workflows/ci.yml)

The AI vendors' REST APIs on Stario's HTTP/2 client: Anthropic, OpenAI,
Gemini, the hosts that copy OpenAI's Chat Completions, and the clouds that
resell them (Azure, Bedrock, Vertex, Databricks). Chat, tools, typed output,
embeddings, images, speech and transcription. A thin layer: each call is the
vendor's own request, and the answer is the vendor's own JSON with typed
views over it. Async first, with a blocking API for scripts. Its only
dependency is [Stario](https://stario.dev).

For apps and coding agents: [`skills/stario-aiwire/SKILL.md`](skills/stario-aiwire/SKILL.md)
shows how a Stario app uses it (bootstrap, a streamed answer on a page,
tools, typed output, sub-agents, costs, errors, offline tests).

## Install

```bash
uv add stario-aiwire
# or
pip install stario-aiwire
```

```python
import stario_aiwire as ai

async with ai.anthropic() as claude:  # reads ANTHROPIC_API_KEY
    model = claude.model("claude-opus-5-5", effort="low")
    reply = await model.generate("Name three moons of Jupiter.")
    print(reply.text)
```

## Rules it keeps

- **Nothing is hidden.** Every result has `raw` (the vendor's whole JSON),
  `headers` and `status`. Typed fields (`text`, `usage`, `stop`) are views
  over them. A stream yields every event: deltas, and a `VendorEvent` for
  each event that is not one.
- **The request is a plain value.** `model.request(...)` returns the exact
  path, body and headers a call would send. Read it, change it, send it.
- **Settings go to the vendor's field.** A setting the vendor has no field
  for raises `UnsupportedError` before a request, and a misspelled option
  name raises `TypeError`. The library checks no values and no model names:
  the vendor answers.
- **Vendor state goes back unchanged.** Every part a vendor made keeps
  `vendor` and its exact `raw` block: thinking signatures, encrypted
  reasoning, server tool blocks, Gemini thought signatures. Another vendor
  gets the words.
- **No invented content.** No prompt text written for you, no default voice,
  no guessed media type for raw bytes, no audio conversion unless you call
  `Audio.to_wav()`.
- **Small.** A provider adds 6.1 MB to a Stario app, against 22 to 77 MB
  for each vendor's SDK (77 MB for `anthropic`) and 253 MB for LiteLLM.

## What is checked

- **Unit, property, and fuzz tests:** tested on Python 3.14, 3.14t, 3.15, and 3.15t.
  Hypothesis property tests (`tests/test_properties.py`) verify lossless store
  round-trips, schema laws, merge/header normalization, WAV framing, stateful
  budget monotonicity, and stream chunk-boundary independence. A seeded fuzz
  suite (`tests/test_fuzz.py`, `AIWIRE_FUZZ=<n>` for more cases) sends
  broken, hostile and truncated answers on every wire: every one ends as a
  result or an `AIWireError`, never an internal error or a hang.
- **The vendors' own specs:** `conformance/` builds about 40 request kinds per
  wire and validates each body against OpenAI's OpenAPI file, Gemini's
  discovery document, schemas from Anthropic's SDK types, and Databricks'
  reference tables, then parses the specs' example answers
  (`sh conformance/fetch_specs.sh && sh conformance/run_all.sh`).
- **Soak:** 1 000 000 calls against a server that fails on purpose (see
  "Soak test"): flat memory, no leaked tasks or sockets.
- **Not yet:** calls to the real vendors. `tests/live` runs one call per
  wire with your keys: `AIWIRE_LIVE=1 uv run pytest tests/live`.

## Vendors

| Function | Wire protocol | Key |
| --- | --- | --- |
| `ai.anthropic()` | Anthropic Messages, API 2026-10-21 | `ANTHROPIC_API_KEY` |
| `ai.openai()` | OpenAI Responses (stateless); `api="chat"` for Chat Completions | `OPENAI_API_KEY` |
| `ai.gemini()` | Gemini `generateContent` | `GEMINI_API_KEY`, `GOOGLE_API_KEY` |
| `ai.openrouter()`, `groq()`, `deepseek()`, `xai()`, `mistral()`, `together()`, `fireworks()`, `cerebras()` | Chat Completions | `<VENDOR>_API_KEY` |
| `ai.ollama()` | Chat Completions, local | none (`OLLAMA_HOST`) |
| `ai.compatible(url, key)` | Chat Completions: vLLM, LM Studio, gateways | yours |
| `ai.azure(resource)` | OpenAI Responses or Chat on Azure OpenAI (v1 API) | `AZURE_OPENAI_API_KEY`, or Entra ID |
| `ai.azure_anthropic(resource)` | Anthropic Messages in Azure AI Foundry | `ANTHROPIC_FOUNDRY_API_KEY`, or Entra ID |
| `ai.bedrock(region)` | Anthropic Messages on AWS Bedrock (InvokeModel) | `AWS_BEARER_TOKEN_BEDROCK`, or SigV4 credentials |
| `ai.vertex(project, region, publisher=)` | Gemini or Anthropic Messages on Vertex AI | Google ADC |
| `ai.databricks(host, api=)` | Chat Completions, Responses, Anthropic Messages or Gemini on Databricks | Databricks unified auth |

Each function takes `api_key=`, `base_url=`, and the connection settings:
`headers`, `params`, `middleware`, `attempt_middleware`, `timeout`,
`stream_timeout`, `stall_timeout`, `max_retries`, `on_usage`,
`max_concurrency`, `tokens_per_minute`, `tracer`, `transport`, `shared`.
A missing key raises `AIWireError` with the page where the vendor makes one.

### Cloud hosts

The cloud functions find credentials where each cloud's own tools put them,
with no SDK installed:

- **Azure:** an API key, else Entra ID: a client secret
  (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`), App Service
  identity, or the VM's managed identity.
- **AWS:** a Bedrock API key as a bearer token, else SigV4 signing with
  keys from the environment, `~/.aws/credentials` and `config` (a
  `profile=`), the ECS container endpoint, or IMDSv2.
- **Google:** application default credentials: a service account file
  (signed in pure Python), `gcloud auth application-default login`, or the
  metadata server.
- **Databricks:** a personal access token (`DATABRICKS_TOKEN`), a service
  principal with OAuth (`DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`:
  a Databricks App has them already), an Azure service principal
  (`ARM_TENANT_ID`, `ARM_CLIENT_ID`, `ARM_CLIENT_SECRET`), a
  `~/.databrickscfg` profile, or, with nothing set, the token of the
  notebook, job or serving endpoint the code runs in.

Tokens are cached and refreshed 5 minutes before they expire, one refresh
at a time. `stario_aiwire.auth` has the pieces (`token`, `Cached`,
`aws_sigv4`, `google_token`, `azure_token`, `databricks_token`) for a
gateway of your own. Not
built yet: AWS SSO and assume-role profiles, Google workload identity
federation.

```python
claude = ai.bedrock("us-east-1").model("us.anthropic.claude-opus-5-5-v1")
claude = ai.bedrock("us-east-1", access_key="AKIA...", secret_key="...").model("...")
gemini = ai.vertex("my-project", "europe-west4").model("gemini-3-pro")
gpt = ai.azure("my-resource").model("my-gpt-deployment")
model = ai.connect("vertex-anthropic:claude-opus-5-5", settings={"project": "p"})
```

#### Databricks

One function for every model a workspace serves: the pay-per-token
Foundation Model APIs, external models and your own endpoints. The model
is the endpoint name, or the AI Gateway's model service name.

```python
db = ai.databricks()                       # host and credentials from where it runs
claude = db.model("databricks-claude-sonnet-5")
vectors = await db.model("databricks-gte-large-en").embed(["a", "b"])

opus = ai.databricks(api="anthropic").model("system.ai.claude-opus-5-5")
gemini = ai.databricks(api="gemini").model("system.ai.gemini-3-1-pro")
```

- `api="chat"` (the default) speaks Chat Completions at
  `/serving-endpoints`; `gateway=True` uses the AI Gateway
  (`/ai-gateway/mlflow/v1`) where the workspace's region has it.
  `"responses"` is the Responses API for OpenAI's models, `"open-responses"`
  the same wire for the others. `"anthropic"` and `"gemini"` are the
  vendors' own APIs through the AI Gateway: Claude Opus, Sonnet and Haiku
  5.5 take only the Anthropic one.
- `stream` is always sent (Databricks streams unless told `false`). Claude's
  reasoning blocks in Chat Completions become `Thinking`, and the assistant
  message goes back exactly as it came, so the reasoning carries over. A
  streamed reply keeps its text, not its reasoning blocks.
- A 429 carries `limit_type` and `retry_after` in its body: the error says
  which limit, and `err.retry_after` is set.
- In a job or notebook, the sync API needs no event loop:

```python
from stario_aiwire import sync

with sync.connect("databricks:databricks-claude-sonnet-5") as model:
    summaries = [model.generate(f"Summarise: {row}").text for row in rows]
```

- In a Databricks App, each call can run as the signed-in user: Databricks
  puts the user's token in the `x-forwarded-access-token` header (the app
  needs the `model-serving` scope).

```python
from contextvars import ContextVar

user_token: ContextVar[str] = ContextVar("user_token")
db = ai.databricks(token=user_token.get)   # one provider for the app

# in the request handler, before the call:
user_token.set(request.headers["x-forwarded-access-token"])
```

Checked against Databricks' documentation on 15 December 2026, not yet
against a workspace: the `/serving-endpoints/chat/completions` route (the
docs now show the AI Gateway and `/invocations`), and streaming and tools on
the gateway's Anthropic route.

## In an app

Open one provider per vendor in bootstrap, as you open a database. Keep the
models you need on it: they share one HTTP/2 connection.

```python
async def bootstrap(app: App, span: Span):
    async with ai.anthropic(middleware=[log_requests]) as claude:
        fast = claude.model("claude-haiku-5-5", max_tokens=1024)
        smart = claude.model("claude-opus-5-5", effort="high")
        Assistant(fast, smart).register(app)
        yield
```

For a script, `connect` opens a model with its own provider:

```python
async with ai.connect("openai:gpt-6.2-sol", effort="low") as model:
    print((await model.generate("Hi")).text)
```

Without `async`, in a script, a notebook, a Django view or a Celery task:

```python
from stario_aiwire import sync

model = sync.connect("anthropic:claude-opus-5-5")
print(model.generate("Hi").text)
with model.stream("Write a haiku") as s:
    for text in s.text():
        print(text, end="")
```

`sync` runs the async library on one loop thread for the process: the
same results, errors and options, and several threads may call at once.
Ctrl-C cancels the request. A forked child (gunicorn, Celery workers)
starts its own loop: build providers after the fork.

## Calls

| Call | Returns |
| --- | --- |
| `model.generate(prompt, output=T?)` | `Reply` |
| `model.stream(prompt, output=T?)` | `Stream` (`async with`) |
| `model.extract(T, prompt, retries=0)` | a `T` |
| `model.run(prompt, tools=[...])` | `Run` (the tool loop) |
| `model.request(prompt, stream=False)` | `Request` (what a call would send) |
| `model.count_tokens(prompt)` | `TokenCount` |
| `model.embed(texts)` | `Embeddings` |
| `model.image(prompt, images=[...])` | `Images` (make or edit) |
| `model.transcribe(audio)` | `Transcript` |
| `model.speak(text, voice=...)` | `Audio` |
| `provider.models()` | `list[ModelInfo]` |
| `ai.fallback(model_a, model_b)` | `generate`, `extract`, `stream`, `run`, tried in order |
| `model.batch({key: prompt})`, `provider.batches` | `Batch`; results as `BatchResult` |
| `provider.send(Request(...))` | Stario's `Response`, for any other route |

`Text(manual, cache=True)` marks a prompt-cache breakpoint where caching is
opt-in (Anthropic `cache_control`); other vendors get the text and cache
by themselves. Any other Anthropic block (a tool, an image with
`cache_control`) goes as a `VendorBlock("anthropic", {...})`.

A prompt is a `str`, a `Message`, or a list of messages, built with
`user(...)`, `assistant(...)` and `system(...)`. A part is a `str` or `Text`,
an `Image`, an `Audio`, a `Document`, a `ToolCall` or a `ToolResult`. To go
on with a conversation, append `reply.message`.

### Options

A model holds default options; a call overrides them. `extra` and `headers`
merge with the model's; the rest replace.

| Option | Meaning |
| --- | --- |
| `system` | The system prompt. |
| `max_tokens` | The output limit (Anthropic requires one: 16 000 when unset). |
| `temperature` | Sent where the vendor has the field. |
| `stop_sequences` | Text that ends the answer. |
| `effort` | How hard the model thinks, sent as given: `"low"` ... `"max"`. |
| `thinking` | `True` asks for readable reasoning summaries. |
| `tools`, `tool_choice` | Tools; `"auto"`, `"none"`, `"required"`, a tool name, or the vendor's own dict. |
| `cache` | Prompt caching where it is opt-in (Anthropic); automatic elsewhere. |
| `extra` | Merged into the body last: any field the vendor takes. |
| `headers` | Request headers. |
| `timeout` | Seconds for the call; `None` for no limit. |

`None` means unset everywhere. A `0` is sent as `0`. An option name the
library does not know raises `TypeError` with the closest name
(`temprature`: did you mean `temperature`?); a vendor field the library
does not name goes in `extra`.

### The request

```python
req = model.request(history, tools=[weather])
req.body["metadata"] = {"user_id": "42"}  # a field the library does not name
del req.body["max_tokens"]  # a default the library set
reply = await model.generate(req)

batch = await provider.send(Request("POST", "/v1/messages/batches", {"requests": [...]}))
```

`Request` has `method`, `path`, `body` (a dict), `headers`, `stream`,
`output`, and `form`/`files` for uploads. Its body is a copy: changing it
changes neither the model's defaults nor the conversation. `provider.send`
reaches any route with the provider's key, retries and middleware.

`extra` is merged last, over the library's own values: an `include` you set
on OpenAI replaces the library's `["reasoning.encrypted_content"]` (keep it
in your list if you replay reasoning).

### Reply

```python
reply.text, reply.thinking, reply.tool_calls, reply.images
reply.stop  # "end", "max_tokens", "tool_calls", "refusal", "content_filter", "pause", ...
reply.stop_raw  # the vendor's own word
reply.usage  # input, output, cache_read, cache_write, reasoning; usage.raw
reply.raw  # the vendor's JSON: stop_details, container, groundingMetadata, ...
reply.headers  # request ids, rate limits: reply.headers.get("request-id")
reply.message  # append this to go on
reply.output  # the parsed value, with output=
```

### Structured output

```python
@dataclass
class Item:
    name: Annotated[str, "As printed on the receipt"]
    price: float


@dataclass
class Receipt:
    shop: str
    kind: Literal["food", "other"]
    items: list[Item]
    total: float | None


receipt = await model.extract(Receipt, user("Read this.", Image.file("r.jpg")))
```

Dataclasses, TypedDicts, NamedTuples, `Literal`, `Enum`, unions, lists,
dates and `Annotated[T, "description"]` become one strict schema that
OpenAI, Anthropic and Gemini all enforce. A JSON Schema dict works too. A
pydantic model works as it is: its schema is made strict, and
`model_validate` loads the answer (found by duck typing; pydantic is not a
dependency). `extract` raises `RefusalError`, `IncompleteError` or
`OutputError`, each with the reply. `retries=1` shows the model its answer
and the parse error once, and asks again. For the usage of the call, use
`generate(prompt, output=T)`: `reply.output` and `reply.usage`.

### Tools

```python
@ai.tool
async def weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """The weather now in a city.

    Args:
        city: The city name, in English.
    """
    return await forecasts.now(city, unit)


run = await model.run("Is it warmer in Oslo or Rome?", tools=[weather])
run.text, run.replies, run.messages, run.usage, run.steps
```

`run` calls the model, runs the tools it asks for at once, and repeats until
the model answers or `max_steps` (10) is reached. A turn a server tool paused
is sent back as it is. A tool that raises, or
gets arguments that did not parse, becomes an error result the model reads:
`"ValueError: <message>"`, or what `on_tool_error(call, exc)` returns (keep
internal details from the model with it).
A bound method works as a tool. `on_step=` sees each reply.
A forcing `tool_choice` (`"required"`, a name, a dict) applies to the first step. Sync tools run on the
event loop: write a tool that waits on I/O as `async def`.

Your own loop, with streaming:

```python
history = [user("Is it warmer in Oslo or Rome?")]
while True:
    async with model.stream(history, tools=[weather]) as s:
        async for text in s.text():
            send_to_browser(text)
    history.append(s.reply.message)
    if s.reply.stop == "pause":  # a server tool paused the turn: send it back
        continue
    if s.reply.stop != "tool_calls":
        break
    history.append(await ai.call_tools(s.reply.tool_calls, [weather]))
```

#### Saving a conversation

`ai.dumps(messages)` writes a conversation as JSON text (one SQLite `TEXT`
column holds it); `ai.loads(text)` reads it back in a later request, after a
restart too. Nothing is lost: signatures, encrypted reasoning, item ids and
bytes (as base64) stay, so the next request to the same vendor sends exactly
what it would have sent. `ai.pending_calls(messages)` gives the tool calls
of the last assistant message that have no result yet: what to run, or to
ask the user about.

```python
reply = await model.generate(history, tools=[delete_file])
row.history = ai.dumps([*history, reply.message])  # ask the user first

# The next request, after the user said yes:
history = ai.loads(row.history)
history.append(await ai.call_tools(ai.pending_calls(history), [delete_file]))
run = await model.run(history, tools=[delete_file])
```

The text is `{"aiwire": 1, "messages": [{"role": "user", "parts": ["Hi"]}]}`:
a `str` part is a string, every other part an object with a `type`. A format
version this library does not know raises `AIWireError`.

### MCP servers

`stario_aiwire.mcp` connects to Model Context Protocol servers and turns
their tools into aiwire tools.

```python
from stario_aiwire import mcp

async with mcp.connect("https://mcp.example.com/mcp", headers={"Authorization": "Bearer ..."}) as server:
    run = await model.run("Summarise the open issues.", tools=await server.tools())

async with mcp.stdio(["uvx", "mcp-server-fetch"]) as server:
    page = await server.call("fetch", {"url": "https://stario.dev"})
    print(page.text)
```

`connect` speaks Streamable HTTP through Stario's HTTP/2 client (protocol
2025-11-25, and 2025-06-18 and 2025-03-26 servers). `stdio` runs the server
as a child process in its own process group, so closing it also stops a
server started through `npx` or a shell. One session carries many tool
calls at once.

- `server.tools(prefix="gh_", only=[...])` returns `Tool`s. The prefix
  tells servers apart. Names with characters vendors refuse (`files.read`)
  become `files_read`, names stay unique (a clash gets `_2`) and at most 64
  characters; calls still use the real name.
- The tool list is cached until the server sends `list_changed`. Over HTTP
  that notice arrives only inside a request's answer (the client opens no
  standing GET stream): `server.tools(refresh=True)` fetches it again.
- A tool that reports an error (`isError`) gives the model the server's
  own text as an error result.
- `server.call(name, arguments)` calls a tool and returns a `CallResult`.
  `resources()`, `read_resource()`, `prompts()` and `get_prompt()` reach
  the rest of the server; `get_prompt()` returns messages for a model.
- The client answers server pings, drops its tool list on `list_changed`,
  resumes a closed SSE stream with `Last-Event-ID`, and sends a cancel
  notice when a request times out (60 s by default).
- `stdio` passes only `PATH`, `HOME` and a few other safe variables, plus
  `env=`: your API keys stay in your process.
- OAuth is not built in: pass a token in `headers=`, or a Stario middleware
  that refreshes it. Tool calls are not retried: a call may not be safe to
  repeat.

The module loads only when you import it.

### Streams

`model.stream(...)` is an async context manager. `s.response` holds the
status and headers as soon as it opens. Iterating `s` gives every event:
`TextDelta`, `ThinkingDelta`, `ToolCallDelta`, and a `VendorEvent(type,
data)` for each other event. `s.text()` yields the text. `s.reply` (or
`await s.final()`) is the same `Reply` a call that is not streamed gives. A
stream cut before the vendor's final event raises `StreamEndedError` with
what arrived. Leaving the block early (a `break`, a stop button, a
cancelled task) still gives `s.reply`, with `stop == "cancelled"`. Its
message holds the text that arrived, ready to keep in the history; a tool
call or thinking block cut off cannot go back to a vendor, so it is only
in `s.reply.raw`. Leaving the block ends the exchange; on HTTP/2 the
connection stays.

### What each vendor offers

| | Anthropic | OpenAI (Responses) | OpenAI (`api="chat"`) | Gemini | Other Chat hosts |
| --- | --- | --- | --- | --- | --- |
| Text, tools, structured output | yes | yes | yes | yes | yes |
| Image and PDF input | yes | yes | yes | yes | where the model reads them |
| Audio input | no | no | yes (audio models) | yes | where the model hears |
| `image()`: make and edit images | no | yes | yes | yes | xAI, Together |
| Images inside a reply | no | image tool | no | image models | no |
| `transcribe()` | no | yes | yes | no: `generate(user(audio, "Transcribe this."))` | Groq, Together |
| `speak()` | no | yes | yes | yes | Together |
| `embed()` | no | yes | yes | yes | where offered |
| `count_tokens()` | yes | yes | no | yes | no |
| `models()` | yes | yes | yes | yes | yes |

A call a vendor does not offer raises `UnsupportedError` before a request. Bedrock, Vertex and Foundry hosts of Claude offer what Anthropic offers, less model listing; Gemini on Vertex and Azure OpenAI offer what their vendor offers.

### Batches

A batch job sends many requests at about half the price; the vendor answers
within 24 hours. Anthropic, OpenAI (and the Chat hosts that copy its batch
routes) and Gemini have one.

```python
batch = await model.batch({"r1": "Summarize A", "r2": "Summarize B"}, output=Summary)
batch = await claude.batches.wait(batch)  # polls every 30 s
async for r in claude.batches.results(batch, output=Summary):
    r.key, r.outcome, r.reply, r.error, r.raw  # "succeeded", "errored", "cancelled", "expired"
```

`provider.batches.create({key: model.request(...)})` takes requests you
built; `get`, `cancel` and `wait` return a `Batch` (`state`, `state_raw`,
`counts`, `raw`). The key is the vendor's custom id. A vendor takes request
headers once per batch, so items with different headers raise
`ValueError`. A Gemini batch takes one model; an OpenAI batch one endpoint.
`results` streams the result file: to stop early, wrap it in
`contextlib.aclosing(...)` so the download closes at once. The cloud hosts
(Azure, Bedrock, Vertex) have their own batch services: `provider.batches`
raises `UnsupportedError` there.

### Images and audio

```python
openai = ai.openai()
fox = await openai.model("gpt-image-2").image("A red fox in snow", size="1536x1024")
fox.image.save("fox.png")
night = await openai.model("gpt-image-2").image("Make it night", images=[fox.image])
wide = (
    await ai.gemini().model("gemini-nano-banana-3").image("A fox", aspect_ratio="16:9", size="2K")
)

text = await openai.model("gpt-4o-transcribe").transcribe(Audio.file("call.m4a"), language="pl")
speech = await openai.model("gpt-4o-mini-tts").speak("Ready.", voice="coral", instructions="warm")
speech.save("ready.mp3")
pcm = await ai.gemini().model("gemini-3.8-flash-tts").speak("Hello", voice="Puck")
pcm.to_wav().save("hello.wav")  # Gemini sends raw PCM: its media_type says so
```

Raw bytes need their media type: `Image(data, "image/jpeg")`. The `file()`
constructors read it from the extension. Base64 is made once per part and
kept for every later turn.

### Errors

A vendor error raises `APIError` or a subclass by status:
`BadRequestError`, `AuthenticationError`, `RateLimitError`,
`OverloadedError`, `ServerError`. Each has `status`, `kind`, `request_id`,
`retry_after`, `headers` and `body`. Connection failures and deadlines come
from Stario: `ConnectError`, `ProtocolError`, `TimeoutError`.

A setting or a route the vendor does not have raises `UnsupportedError`
(a `AIWireError` and a `ValueError`) before a request, and so does a vendor
tool dict written for another vendor (an Anthropic `web_search_20260209`
sent to OpenAI). Every error the library raises itself is a `AIWireError`.

Retries happen before the first answer byte, on failed connects and on 408,
409, 429, 5xx and 529, obeying `retry-after`; a wait over 60 s returns the
error. 2 retries by default; `max_retries=0` turns them off. `middleware`
runs once per call, outside the retry layer; `attempt_middleware` runs
once per attempt, inside it (per-attempt spans, signing, budgets, breakers).

### Cost, limits and fallback

```python
async def meter(model: str, usage: ai.Usage) -> None:
    await ledger.add(current_user.get(), model, usage.input, usage.output, usage.cache_read)

claude = ai.anthropic(on_usage=meter, max_concurrency=32,
                        attempt_middleware=[ai.throttle(4000, per=60)])
```

- `on_usage(model, usage)` runs after every call that reports usage:
  replies, streams (cancelled ones too), `extract` (each retry), embeddings,
  images and transcripts. Batch results are not reported (they can be read
  more than once): read `result.reply.usage`. Sync or async.
- `max_concurrency` caps calls in flight on the provider; a stream holds its
  place until it closes.
- `tokens_per_minute=400_000` holds new calls while the input and output
  tokens reported in the last 60 s reach the budget.
- `ai.throttle(n, per=60, burst=1)` spaces requests to a rate limit.
- `model.embed(texts, batch_size=100, concurrency=4)` splits a long list.

#### Prices

```python
from stario_aiwire import prices

print(prices.cost(reply))            # $0.000420, from reply.model and reply.usage

tally = prices.Tally(limit="25.00")  # a spend cap for this process
claude = ai.anthropic(on_usage=tally, middleware=[tally.guard()])
...
print(tally, tally.by_model)         # $3.141593 over 2 models
```

`stario_aiwire.prices` is a list-price table for the main models of
Anthropic, OpenAI, Gemini, xAI and DeepSeek on `prices.AS_OF` (10 December
2026), in US dollars per million tokens. It loads only when you import it.

- It prices cache reads, cache writes (Anthropic 1-hour writes at their own
  rate), thinking as output, prompt-length tiers (Claude Haiku 5.5,
  long-context OpenAI, Gemini Pro, Grok), dated price changes (Gemini Flash
  on 1 January 2027) and `batch=True` at half price.
- Host names match: `anthropic.claude-haiku-4-5-20251001-v1:0`,
  `claude-opus-5-5@20261001`, `models/gemini-4-neon`, dated OpenAI ids.
- A model it does not know costs `None`, never zero. `Tally` keeps that
  usage in `unpriced`. `prices.add("my-deployment", like="gpt-6.2-sol")` or
  `prices.add("ft:model", input=1, output=4)` sets a price.
- `tally.guard()` refuses new requests with `BudgetError` once the total
  reaches `limit`. Calls in flight still finish and count, so many calls at
  once can pass the limit by what they cost. `tally.blocked` says whether
  it would refuse now; `tally.left` is what the limit leaves (`None` with no
  limit). With a limit, the guard also refuses after any usage with no
  price (`unpriced="block"`, the default then; image and speech models and
  some chat models have none until `prices.add`); `unpriced="allow"` only
  counts it.
- Price one call at a time: tiers depend on each call's prompt, so do not
  price the summed usage of a whole `run`. `Tally` sees each call.
- It is an estimate, not an invoice: discounts, priority tiers, regional
  uplifts, DeepSeek off-peak hours and taxes are not in it.

```python
model = ai.fallback(
    ai.connect("anthropic:claude-opus-5-5"),
    ai.connect("openai:gpt-6.2-sol"),
    on_fallback=lambda model, exc: log.warning("fell back from %s: %s", model, exc),
)
reply = await model.generate("...")
```

`fallback` gives the call to the next model after a failed connect, a
deadline, or a status a retry would take (each provider retries first). A
bad request, a refusal or a parse error is raised at once: the next model
would fail the same way (`when=` changes the rule). It has `generate`,
`extract`, `stream` (falls back only while the stream opens) and `run`
(each step falls back on its own; a forcing `tool_choice` default is read
from the first model). `run` with no `tools=` lets each model send its own
default tools, so Claude keeps its `web_search_20260209` dict and OpenAI
its `web_search`, while the loop runs the functions of all of them.

### Tracing

`tracer=` takes an OpenTelemetry tracer and writes one span per call (a
stream's span ends with the block) with the GenAI attributes:
`gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`,
`gen_ai.request.max_tokens`, `gen_ai.response.model`, `gen_ai.response.id`,
`gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens` and
`output_tokens`, and `error.type` on a failure. No prompt or answer text
goes on a span. OpenTelemetry is not a dependency: the tracer is yours.
For per-attempt spans, use `attempt_middleware`. A part one vendor made reaches another as
its words; vendor blocks such as server tool results stay with their
vendor.

## Tests in your app

`stario_aiwire.testing.fake(*script, wire=...)` is a provider whose vendor is
a Stario app in memory, speaking the wire format you pick: `"anthropic"`
(the default), `"openai"` (Responses), `"chat"` (Chat Completions) or
`"gemini"`. It plays the script, one item per request, through the whole
client path, streams included:

```python
from stario_aiwire.testing import call, error, fake


async def test_weather_answer():
    provider = fake(call("weather", city="Oslo"), "It is cold in Oslo.")
    run = await provider.model("fake").run("Weather?", tools=[weather])
    assert run.text == "It is cold in Oslo."
    assert provider.requests[1]["messages"][2]["content"][0]["type"] == "tool_result"
```

A script item is a `str`, a `dict` (sent as JSON text), `call(name, **args)`,
a tuple of those, `error(status, message)`, a `turn(...)`, or a function of
the request. `turn` scripts what a real vendor sends:

```python
from stario_aiwire.testing import turn, web_search

fake(
    turn(thinking="Check the forecast.", calls=[call("weather", city="Oslo")], signature="sig-1"),
    turn("Cold.", blocks=[web_search("oslo weather", ["https://met.no"])],
         usage=ai.Usage(input=900, output=40, cache_read=800)),
    turn(stop="pause"),  # Anthropic pause_turn
    turn("I won't.", stop="refusal"),
    wire="openai",
)
```

The thinking signature goes out in each vendor's own field, so a test can
assert the next request sends it back. The fake also answers token counts,
model lists, embeddings (`testing.vector(text)` is the vector it sends) and
batches: a batch plays one script item per request, in key order, and ends
on the first `get`. It builds without an event loop, so sync tests work:
`sync.wrap(fake("hi").model("f")).generate("x")`. `provider.requests` and
`provider.last` keep every request (`.method`, `.path`, `.headers`,
`.body`; indexing reads the body). For anything else, `Canned` is the
low-level vendor: it records requests and plays the answers you queue
(`Answer(status, json, sse, headers, raw)`, `sse(...)`).

Images, speech and transcription work on `"openai"`, `"chat"` and
`"gemini"`. An image call plays an `Image` (or a list), speech plays
`bytes`, a transcription plays a `str`; with no such item next in the
script, the fake answers a 1x1 PNG (`testing.PIXEL`), a few bytes of
silence, or `"fake transcript"`, so a page test that scripts nothing passes:

```python
vendor = fake(ai.Image(png_bytes, "image/png"), b"ID3...", "Hello.", wire="openai")
art = await vendor.model("gpt-image-2").image("a lighthouse")
voice = await vendor.model("gpt-4o-mini-tts").speak("Hi", voice="alloy")  # audio/mpeg
text = await vendor.model("gpt-4o-transcribe").transcribe(ai.Audio.file("hi.wav"))
```

An app that builds its provider with a factory gets the fake through
`vendor.like`, which takes any factory's arguments, keeps the connection
settings (`on_usage`, `middleware`, `headers`, `timeout`, ...), and turns
`token=` into the `authorization` header. Every provider it makes shares the
fake's script and `requests`:

```python
def test_page(monkeypatch):
    vendor = fake("Hi.", wire="chat")
    monkeypatch.setattr("app.main.ai.databricks", vendor.like)
    ...  # the app calls ai.databricks(host, token=...) as it does in production
    assert vendor.last.headers["authorization"].startswith("Bearer ")
```

A fake gives up on a call after 10 s (`timeout=` changes it): its vendor
answers at once, so a longer wait is a bug, and it fails fast.

## Memory

Peak RSS added to a bare Python 3.14 process (16.2 MB), each line in a fresh
process with bytecode cached, median of 5, Apple M1, 11 December 2026
(stario 5.10.0, stario-aiwire 0.3.0):

| What the process does | Added | Import time |
| --- | --- | --- |
| `import stario_aiwire` | 2.2 MB | 4 ms |
| + open a provider (`ai.anthropic()`) | 17.5 MB | 24 ms |
| + open 6 providers | 17.5 MB | 25 ms |
| `anthropic` SDK 2.20 + `AsyncAnthropic()` | 86.9 MB | 695 ms |
| `openai` SDK 3.66 + `AsyncOpenAI()` | 46.1 MB | 240 ms |

Runs before 11 December 2026 (and the November figures below) were taken in a
shell with `PYTHONDONTWRITEBYTECODE=1`, so every run compiled the source
again: they read 3 to 4 MB high for stario-aiwire and 7 to 100 MB high for the
SDKs. The benchmarks now always write bytecode, as a Yard build does
(`UV_COMPILE_BYTECODE=1`).

The cloud hosts, `auth`, `sync`, `testing`, batches and fallback load only
when used. An earlier run (November 2026) measured 17.4 MB, 86.5 MB and
46.3 MB for the first three providers: the machine's baseline moved, the
ratios did not.

Where the memory of a provider goes (November 2026 run):

| Layer | MB |
| --- | --- |
| `asyncio`, which loads OpenSSL | 8.9 |
| The system trust store in an SSL context | 3.2 |
| Stario's HTTP client | 4.1 |
| stario-aiwire's own code | 1.1 |

- `import stario_aiwire` loads nothing until a name is used (PEP 562).
- Every provider in a process shares one TLS context, so the trust store is
  in memory once. A second provider adds no measurable memory at import.
- Code for rare paths loads on first use: `mimetypes` for unusual file types,
  `random` for retry jitter.
- RSS counts the pages of OpenSSL's shared library. Processes on one host
  share those pages, so the memory unique to each app is lower than RSS shows.

Each line runs `benchmarks/memory_stage.py "<code>"`, which prints the peak
RSS before and after the code.

### Per vendor, against each vendor's SDK

`benchmarks/memory_providers.py` builds one async client per vendor with a
fake key, each line in a fresh process with bytecode cached, median of 5,
Apple M1, Python 3.14.0, 11 December 2026. Each SDK runs in its own venv.
"In a Stario app" starts from a process that already runs a Stario `App`
(29.1 MB), as every Yard app does: that column is what a provider adds to
one of our apps.

| Vendor | stario-aiwire 0.3.0: bare / in a Stario app | Vendor SDK | SDK: bare / in a Stario app | SDK import + client |
| --- | --- | --- | --- | --- |
| Anthropic | 17.5 / 6.1 MB | `anthropic` 2.20.0 | 86.9 / 76.5 MB | 695 ms |
| OpenAI | 17.5 / 6.1 MB | `openai` 3.66.0 | 46.1 / 35.2 MB | 240 ms |
| Gemini | 17.5 / 6.1 MB | `google-genai` 3.9.0 | 48.5 / 38.0 MB | 201 ms |
| Groq | 17.6 / 6.1 MB | `groq` 1.7.0 | 32.1 / 21.6 MB | 93 ms |
| Mistral | 17.6 / 6.1 MB | `mistralai` 3.11.0 | 38.0 / 27.5 MB | 159 ms |
| xAI | 17.7 / 6.1 MB | `xai-sdk` 1.21.0 (gRPC) | 53.5 / 42.6 MB | 167 ms |
| DeepSeek | 17.6 / 6.1 MB | `openai` 3.66.0 | 46.1 / 35.2 MB | 224 ms |
| Azure OpenAI | 17.6 / 6.2 MB | `openai` 3.66.0 | 46.0 / 35.2 MB | 222 ms |
| Bedrock (Claude) | 17.9 / 6.4 MB | `anthropic[bedrock]` 2.20.0 | 87.0 / 76.5 MB | 683 ms |
| Bedrock (any) | | `boto3` 1.44.22 (sync) | 37.5 / 28.3 MB | 107 ms |
| Vertex (Gemini) | 17.8 / 6.5 MB | `google-genai` 3.9.0 | 55.6 / 45.1 MB | 224 ms |
| Vertex (Claude) | 17.8 / 6.5 MB | `anthropic[vertex]` 2.20.0 | 87.0 / 76.5 MB | 621 ms |
| Databricks | 17.9 / 6.5 MB | `databricks-sdk[openai]` 0.176.0 (SDK for auth + `AsyncOpenAI`) | 116.9 / 107.2 MB | 885 ms |
| Six vendors at once | 17.5 / 6.1 MB | `litellm` 1.113.1 | 265.5 / 253.1 MB | 1 425 ms |

stario-aiwire takes 22 to 27 ms to import and build a client.

- In a Stario app, a stario-aiwire provider adds 6.1 MB: the app has already
  paid for `asyncio` and Stario, so the provider adds its TLS context,
  Stario's HTTP client and its own code. The SDKs add 22 to 77 MB, and
  LiteLLM 253 MB.
- Every vendor costs stario-aiwire the same, and so do six at once: all
  providers share one TLS context and one HTTP client module. With the
  SDKs, each vendor is a separate package, so an app that uses Claude and
  Gemini pays for `anthropic` and `google-genai`, about 115 MB.
- Where the SDKs' memory goes: `anthropic` imports 3 500 modules with 1 628
  pydantic models and 872 TypedDicts, one for each object of the API
  (65 MB); each SDK also brings its own HTTP stack (httpx, httpcore, anyio:
  6 to 7 MB) and pydantic (4 MB). stario-aiwire keeps vendor data as the
  JSON it arrived as, has 12 small dataclasses for the parts it maps, and
  uses the HTTP client the Stario app already has.
- Some SDKs load more when other packages are installed, so the table gives
  each SDK a clean venv.
- These are macOS numbers. Linux RSS is lower in absolute terms; the ratios
  are what to compare.

```bash
uv run python benchmarks/memory_providers.py
```

## Numbers

`benchmarks/bench.py`: one process per lane, one local Stario server over
TLS, median of 3 rounds, Apple M1, Python 3.14. The stario-aiwire rows are 0.3.0 (10 December 2026), the SDK rows the 0.2.0 run (November 2026). The SDKs (`anthropic` 2.19.0,
`openai` 3.66.0) use their own HTTP client class (httpx2, HTTP/1.1);
stario-aiwire uses HTTP/2.

| Lane | Import + client | Import time | Replies/s, one at a time | Replies/s, 64 at once | Stream deltas/s | Peak RSS after the run |
| --- | --- | --- | --- | --- | --- | --- |
| stario-aiwire, Anthropic | 16.2 MB | 0.064 s | 10 838 | 21 260 | 473 232 | 50 MB |
| `anthropic` SDK | 89.2 MB | 1.913 s | 1 560 | 1 575 | 45 870 | 132 MB |
| stario-aiwire, OpenAI Chat | 16.2 MB | 0.065 s | 10 647 | 21 064 | 348 497 | 50 MB |
| `openai` SDK | 49.5 MB | 0.808 s | 1 342 | 1 365 | 24 158 | 95 MB |

The import column counts from a process that has loaded the harness's own
modules, so it differs from the Memory table above; the peak RSS is after
2 000 replies, 4 000 concurrent replies and two streams of 50 000 deltas.

These numbers measure the client's own cost on a local server. A real
model call spends most of its time waiting for the model. What the numbers
change is the memory each app holds and the CPU each call takes, which
matters when many apps share one host.

```bash
uv run --with anthropic --with openai --with uvloop python benchmarks/bench.py
```

JSON decoding is about two thirds of the cost of each stream event. The
library decodes through `stario.json`, so an app with orjson installed can
make every event cheaper with one line at startup (orjson decodes these
events 3.4 times faster than the standard library):

```python
import orjson
import stario.json

stario.json.set_codec(orjson.dumps, orjson.loads)
```

## Soak test

`benchmarks/soak.py` sends 100 000 calls or more through one provider to a
local vendor that misbehaves on purpose: 429 storms, 5xx errors, reset and
cut streams, stalls and slow replies. The caller leaves streams early and
cancels calls. The harness checks every outcome against the vendor's plan
and samples the client's RSS, tasks and file descriptors.

On 10 December 2026 (Apple M1, Python 3.14.0, stario 5.10.0):

| Run | Calls/s | Retries | Unexpected outcomes | RSS at 10% / 100% | Slope after warmup |
| --- | --- | --- | --- | --- | --- |
| 1 000 000 calls, GIL | 6 654 | 47 493 | 0 | 47.1 / 47.3 MB | +0.001 MB per 10k calls |
| 1 000 000 calls, free-threaded | 6 359 | 49 816 | 0 | 57.5 / 58.5 MB | +0.008 MB per 10k calls |

No task, file descriptor or `max_concurrency` permit leaked. The soak test
found two leaks in 0.3.0 streams before release, now fixed (see the
changelog). The method, the 100 000-call runs and every outcome count are
in [docs/soak.md](docs/soak.md). `tests/test_soak.py` runs a short version
in the normal suite.

```bash
uv run python benchmarks/soak.py
```

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check src tests && uv run pyrefly check
```

The design is in [docs/design.md](docs/design.md).

## License

MIT
