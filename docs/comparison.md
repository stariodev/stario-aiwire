# stario-aiwire next to the official SDKs

The same eight tasks, written three ways: with stario-aiwire 0.2.0, with the
official `openai` SDK (3.66, Responses API) and with the official
`anthropic` SDK (2.19). All async. The SDK code follows each SDK's own
documentation; the names were checked against the installed packages.

## 1. One question

**openai**

```python
from openai import AsyncOpenAI

client = AsyncOpenAI()
response = await client.responses.create(
    model="gpt-6.2-sol",
    instructions="Be brief.",
    input="Name three moons of Jupiter.",
)
print(response.output_text)
```

**anthropic**

```python
from anthropic import AsyncAnthropic

client = AsyncAnthropic()
message = await client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system="Be brief.",
    messages=[{"role": "user", "content": "Name three moons of Jupiter."}],
)
# Opus 5.5 always thinks, so content[0] can be a thinking block: filter by type.
print("".join(block.text for block in message.content if block.type == "text"))
```

**stario-aiwire**

```python
import stario_aiwire as ai

claude = ai.anthropic()  # or ai.openai(), ai.gemini(), ...
reply = await claude.model("claude-opus-5-5").generate("Name three moons of Jupiter.", system="Be brief.")
print(reply.text)
```

All three are short. The SDKs already differ from each other in every name:
`instructions` against `system`, `input` against `messages`,
`output_text` against a loop over content blocks.

## 2. A photo

**openai**

```python
import base64

data = base64.b64encode(open("receipt.jpg", "rb").read()).decode()
response = await client.responses.create(
    model="gpt-6.2-sol",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Which shop is this from?"},
            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}"},
        ],
    }],
)
```

**anthropic**

```python
import base64

data = base64.standard_b64encode(open("receipt.jpg", "rb").read()).decode()
message = await client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": "Which shop is this from?"},
        ],
    }],
)
```

**stario-aiwire**

```python
from stario_aiwire import Image, user

reply = await model.generate(user("Which shop is this from?", Image.file("receipt.jpg")))
```

The SDKs leave base64, the media type and each vendor's own block shape to
you. stario-aiwire writes the right shape for whichever vendor the model is on,
and encodes the image once for every later turn of the conversation.

## 3. Streaming text

**openai**

```python
async with client.responses.stream(model="gpt-6.2-sol", input="Write a haiku.") as stream:
    async for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="")
    response = await stream.get_final_response()
```

**anthropic**

```python
async with client.messages.stream(
    model="claude-opus-5-5",
    max_tokens=64000,
    messages=[{"role": "user", "content": "Write a haiku."}],
) as stream:
    async for text in stream.text_stream:
        print(text, end="")
    message = await stream.get_final_message()
```

**stario-aiwire**

```python
async with model.stream("Write a haiku.") as s:
    async for text in s.text():
        print(text, end="")
reply = s.reply
```

About equal. The Anthropic SDK and stario-aiwire both give a text iterator and
the final reply; the OpenAI SDK makes you filter events by type name.
stario-aiwire also yields every vendor event (`VendorEvent`) when you iterate
`s` itself, and raises `StreamEndedError` if the connection is cut before the
vendor's last event.

## 4. Tools: a loop until the model answers

**openai** (no loop helper in the SDK: you write it)

```python
import json

tools = [{
    "type": "function",
    "name": "get_weather",
    "description": "The weather now in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": True,
}]
items = [{"role": "user", "content": "Is it warmer in Oslo or Rome?"}]
while True:
    response = await client.responses.create(model="gpt-6.2-sol", input=items, tools=tools)
    calls = [item for item in response.output if item.type == "function_call"]
    if not calls:
        break
    items += response.output
    for call in calls:
        result = await get_weather(**json.loads(call.arguments))
        items.append({"type": "function_call_output", "call_id": call.call_id, "output": result})
print(response.output_text)
```

**anthropic** (a beta tool runner)

```python
from anthropic import beta_async_tool

@beta_async_tool
async def get_weather(city: str) -> str:
    """The weather now in a city.

    Args:
        city: The city name.
    """
    return await forecasts.now(city)

runner = client.beta.messages.tool_runner(
    model="claude-opus-5-5",
    max_tokens=16000,
    tools=[get_weather],
    messages=[{"role": "user", "content": "Is it warmer in Oslo or Rome?"}],
)
async for message in runner:
    last = message
```

**stario-aiwire**

```python
@ai.tool
async def get_weather(city: str) -> str:
    """The weather now in a city.

    Args:
        city: The city name.
    """
    return await forecasts.now(city)

run = await model.run("Is it warmer in Oslo or Rome?", tools=[get_weather])
print(run.text)  # run.replies, run.messages, run.usage
```

The Anthropic SDK's runner and `model.run` are close: both read the schema
from the function and its docstring. `model.run` works the same on all four
vendors, runs the calls of one turn at once, turns a failing tool into an
error result the model reads, and returns every step with the usage summed.
With the OpenAI SDK you write the loop and the JSON schema by hand.

## 5. Structured output

**openai**

```python
from pydantic import BaseModel

class Receipt(BaseModel):
    shop: str
    total: float | None

response = await client.responses.parse(model="gpt-6.2-sol", input="Read: Lidl, 12.40", text_format=Receipt)
receipt = response.output_parsed
```

**anthropic**

```python
from pydantic import BaseModel

class Receipt(BaseModel):
    shop: str
    total: float | None

response = await client.messages.parse(
    model="claude-opus-5-5",
    max_tokens=16000,
    messages=[{"role": "user", "content": "Read: Lidl, 12.40"}],
    output_format=Receipt,
)
receipt = response.parsed_output
```

**stario-aiwire**

```python
from dataclasses import dataclass

@dataclass
class Receipt:
    shop: str
    total: float | None

receipt = await model.extract(Receipt, "Read: Lidl, 12.40")
```

Equal in length. The SDKs need pydantic; stario-aiwire takes dataclasses,
TypedDicts, NamedTuples, `Literal` and `Enum`, with no dependency, and the
same schema works on OpenAI, Anthropic and Gemini. A refusal or a cut answer
raises a typed error that carries the whole reply.

## 6. Seeing everything: headers, vendor fields, the exact request

**openai** and **anthropic** (the same pattern)

```python
raw = await client.messages.with_raw_response.create(...)   # a second way to call
print(raw.headers.get("anthropic-ratelimit-requests-remaining"))
message = raw.parse()
print(message._request_id)

await client.messages.create(..., extra_body={"metadata": {"user_id": "42"}})
# The body that went out: turn on debug logging (ANTHROPIC_LOG=debug) or hook httpx.
```

**stario-aiwire**

```python
reply = await model.generate("Hi")
reply.headers.get("anthropic-ratelimit-requests-remaining")   # on every reply
reply.raw["stop_details"]                                      # every vendor field, as sent

req = model.request("Hi")          # the exact request, before it goes
req.body["metadata"] = {"user_id": "42"}
reply = await model.generate(req)
```

Here stario-aiwire is plainly ahead: headers and the vendor's JSON are on every
result without a second call style, and the request is a value you can print
and edit. The SDKs win on typing: `message.stop_details.category` has
autocomplete; stario-aiwire's `reply.raw["stop_details"]` is a plain dict.

## 7. The same app on another vendor

**SDKs**: rewrite. Each vendor has its own client, its own message shapes,
its own response objects, and Gemini needs a third SDK (`google-genai`, 26
packages). A conversation started with Claude cannot be sent to GPT without
converting every block by hand, and the thinking signatures and reasoning
items need care.

**stario-aiwire**: change one line.

```python
model = ai.connect("anthropic:claude-opus-5-5")
model = ai.connect("openai:gpt-6.2-sol")
model = ai.connect("gemini:gemini-4-neon")
model = ai.connect("groq:llama-4")
```

`generate`, `stream`, `run`, `extract`, the messages and the replies stay the
same. A conversation can move mid-way: each vendor's state goes back to that
vendor, and the words go to the others.

## 8. Testing without the network

**SDKs**: mock the HTTP layer, or build a fake client, and write each vendor's
JSON (and its server-sent events, for streams) by hand.

**stario-aiwire**

```python
from stario_aiwire.testing import call, fake

provider = fake(call("get_weather", city="Oslo"), "It is cold in Oslo.")
run = await provider.model("fake").run("Weather?", tools=[get_weather])
assert run.text == "It is cold in Oslo."
```

The fake is a real Stario app in memory: the whole client path runs, streams
included.

## Where each one is better

| | stario-aiwire | `openai` SDK | `anthropic` SDK |
| --- | --- | --- | --- |
| Packages installed (itself included) | 2 | 14 | 16 |
| Import + open a client | 17.5 MB, 56 ms | 46 MB, 239 ms | 87 MB, 621 ms |
| Replies per second, 64 at once (local server) | about 20 000 | about 1 400 | about 1 600 |
| One API for every vendor | yes (12 providers) | OpenAI only | Anthropic only |
| Headers and vendor JSON on every result | yes | with `with_raw_response` | with `with_raw_response` |
| The request as a value you can see and edit | yes | no (`extra_body` only) | no (`extra_body` only) |
| Tool loop | `run`, every vendor | write your own | beta tool runner |
| Structured output without pydantic | yes | no | no |
| Test fake for apps | yes | no | no |
| HTTP/2 | yes | no (HTTP/1.1) | no (HTTP/1.1) |
| Typed vendor fields with autocomplete | no: `raw` is a dict | yes | yes |
| New vendor features on release day, typed | through `extra` and `raw`, untyped | yes | yes |
| Helpers: batches, files, MCP, Bedrock, Vertex, sign-in profiles | no (`provider.send` reaches the routes) | yes | yes |
| A synchronous API | no | yes | yes |
| Official support | no | yes | yes |

**In short.** The SDKs are better as a typed, complete, supported view of one
vendor: autocomplete on every field, every new feature on release day, and
helpers for batches, files and cloud platforms. stario-aiwire is better as one
small, fast layer over all of them: the same code on any vendor, nothing
hidden, a request you can see and edit, a tool loop and a test fake built
in, at a fifth of the memory and many times the throughput. For an app that
calls one vendor's newest features through typed objects, the SDK is the
safer choice. For many small apps on one host, or code that should not care
which vendor answers, stario-aiwire fits better.
