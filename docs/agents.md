# Agents: where the library stands, and the design to beat the frameworks

Status: proposal, 2026-12-11. Nothing here is built yet, except where it
says "today".

## Today (0.3.0)

An agent is a model, a list of tools and a loop. The library has the
parts:

- `@ai.tool` turns a function (or a bound method) into a tool.
- `model.run(prompt, tools=...)` runs the loop to the answer, without
  streaming.
- `model.stream(...)` + `ai.call_tools(...)` let you write the loop
  yourself, with streaming.
- `stario_aiwire.mcp` brings in the tools of any MCP server.
- `fallback()`, `Tally.guard()`, `tracer=` and `testing.fake()` cover
  failover, spend caps, traces and tests.

`examples/agent_today.py` is a support agent built with these parts. It
shows the remaining gaps: the streaming loop is written by hand, `run()` gives
no tool events, and a tool that needs a person's yes cannot pause the loop
across web requests (`ai.dumps`, `ai.loads` and `ai.pending_calls` shipped in
0.3.0 to save and resume conversations).

## The idea: the history is the state

LangGraph keeps a graph state with a checkpointer and a thread id. The
OpenAI Agents SDK keeps a `RunState` (`to_json` / `from_json`). Google ADK
resumes by invocation id from a session service. Pause and resume mean
saving and loading that object.

Pydantic AI (`DeferredToolRequests` plus a dumped conversation) and the
Vercel AI SDK (UI messages carry the approval) already showed the simpler
way, and we follow it: a tool loop is fully described by its messages. The
last assistant message holds the tool calls that are not answered yet.

- **Save** = `ai.dumps(history)` into the app's own SQLite row.
- **Resume** = call the loop again with that history. It sees the calls
  that are not answered and continues.
- **Pause for a yes** = the loop stops before it runs a tool marked
  `approve=True`. The page shows the button. The next request loads the
  history and passes the answer.

No checkpointer, no thread id, no graph, no extra table, no state type. It
works across process restarts and Yard deploys, because the state is data
the app already stores. Like every framework here, a tool can run twice if
the process dies between the tool and the save: tools with side effects
take an idempotency key.

## Measured: one agent with one tool

`benchmarks/memory_agents.py`, M1, Python 3.14.0, bytecode cached, median of
5, 2026-12-11. Each framework in its own venv, a Claude model with a fake
key (OpenAI and Gemini models for the two vendor frameworks), no network.

| Framework | Added to a Stario app | Added to a bare process | Start |
| --- | --- | --- | --- |
| stario-aiwire 0.3.0 | 6.0 MB | 17.6 MB | 23 ms |
| Google ADK 2.16.1 | 48.0 MB | 58.9 MB | 266 ms |
| OpenAI Agents SDK 0.27.0 | 53.1 MB | 63.5 MB | 363 ms |
| Pydantic AI 2.80.0 (slim, anthropic) | 113.2 MB | 123.4 MB | 915 ms |
| LangChain 1.6.0 (`create_agent`) | 120.0 MB | 130.7 MB | 979 ms |

Where it goes (per package, imported one after another in one process):

| Framework | Vendor SDK | Framework layer | HTTP + pydantic | Other |
| --- | --- | --- | --- | --- |
| LangChain | `anthropic` 65 MB | LangGraph 31 MB, langchain-core 9 MB, the rest 8 MB | 10 MB | |
| Pydantic AI | `anthropic` 63 MB | `pydantic_ai` 32 MB (373 modules) | 11 MB | price table 4 MB, agent build 5 MB |
| OpenAI Agents | `openai` 29 MB | `agents` 23 MB | 4 MB | `mcp` 27 MB (pulls starlette, uvicorn, cryptography) |
| Google ADK | `google-genai` 26 MB | ADK 14 MB | 11 MB | |
| stario-aiwire | none | none | Stario client, shared with the app | provider 4.6 MB, TLS context 3.6 MB |

None of that memory buys an agent feature we lack. It buys a typed class
for every vendor object, a second HTTP stack, eager imports of features an
app may never use (graphs, durable-engine adapters, UI adapters, an MCP
server), and price data loaded at start. What we should take from it:
editor types for vendor data, as type stubs read only by the type checker
(zero bytes at run time), instead of runtime classes.

## What the frameworks all have (table stakes), and us

From each framework's docs, read 2026-12-11.

| Feature | Frameworks | stario-aiwire today |
| --- | --- | --- |
| Agent loop, structured output | all | yes (`run`, `output=`) |
| Streaming loop with tool start and end events | all | no: hand-written loop |
| Tool approval that pauses, resume in a later request | all but the Claude Agent SDK | no |
| Saved conversations | all (sessions, checkpointers, stores) | yes (`ai.dumps`, `ai.loads`, `ai.pending_calls`) |
| History compaction | all but Vercel | no |
| Agent as a tool, subagents | all | no (plain code works) |
| MCP client | all | yes |
| MCP server | ADK | no |
| Tracing | all | yes (OpenTelemetry) |
| Many vendors | all but the Claude Agent SDK | yes, own clients, 12 presets and 4 clouds |
| Test model | most | yes, and it speaks the real wire |
| Guardrails | OpenAI Agents (tripwires), LangChain (middleware) | partial (middleware) |
| Evals | ADK, Pydantic AI | no |
| Durable engines (Temporal, DBOS...) | Pydantic AI, OpenAI Agents, Vercel | not planned: the history is the state |
| UI stream protocol | Vercel, Pydantic AI (AG-UI) | not planned: Stario patches the page |

## Proposed API

```python
import stario_aiwire as ai

@ai.tool(approve=True)
async def refund(order_id: str) -> str:
    """Refund an order in full."""
    ...

# One request: stream the loop to the browser.
async for event in model.loop(history, tools=[find_order, refund]):
    match event:
        case ai.TextDelta(text=t):    patch_answer(t)
        case ai.ToolStart(call=c):    patch_tool(c, "running")
        case ai.ToolEnd(result=r):    patch_tool(r, "done")
        case ai.Approval(calls=cs):   patch_buttons(cs)   # the loop stops here
        case ai.Done(run=run):        ...
save(chat_id, ai.dumps(history))       # the loop appended to `history`

# A later request: the person said yes.
history = ai.loads(load(chat_id))
async for event in model.loop(history, tools=[...], approved={call_id: True}):
    ...
```

- `model.loop` is the one loop. `model.run` becomes `loop` drained to the
  end, so both behave the same.
- Events are plain dataclasses. A Stario handler turns each one into a page
  patch; the library knows nothing about Datastar.
- `ai.dumps` / `ai.loads` keep every part exactly, thinking signatures
  and vendor blocks included, so a saved conversation goes back to the
  vendor unchanged.

### The rest, each as one function or one argument

| Need | Proposal | Framework way |
| --- | --- | --- |
| Long histories | `ai.trim(history, max_tokens)`, `await ai.compact(history, model)`; pass-through of the vendors' own compaction | middleware or memory classes |
| Agent as a tool | `model.as_tool("researcher", instructions, tools)` | handoff classes, subagent configs |
| Handoff | plain code: the same history, another model or system prompt | `handoffs=[...]`, graph edges |
| Tool context | bound methods and closures (today) | `RunContext[Deps]` |
| Guardrails | `before_tool(call)` returns allow, deny or new arguments; output checks are plain code after the loop | guardrail classes, tripwires |
| Our apps as MCP servers | `mcp.serve(app, tools)`: a Stario route that speaks MCP, so Claude Code and other agents can use our apps | separate server libraries |
| Tests from real traffic | record a live run once, replay it in `fake()` | cassette plugins, or nothing |

## What stays out

- Graphs and workflow engines. A Python `if` and `for` are the graph.
- Vector stores and RAG classes. `embed()` plus SQLite is enough for our
  apps, and the app owns its tables.
- Prompt template classes. f-strings.
- A hosted tracing platform. OpenTelemetry spans (today) go wherever the
  app sends them.
