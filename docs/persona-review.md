# Persona review, December 2026

Five sub-agents, each a common kind of LLM API user, read the docs, wrote
their own use case against the in-memory fake (no keys, no network), and said
whether they would adopt stario-aiwire 0.2.0. Their scripts are in the session
scratchpad; this note keeps the findings.

## Scores

| Persona | Today | Adopt | Score |
| --- | --- | --- | --- |
| Maya, solo founder, four SaaS apps on one VPS | no | about 3 months, one low-risk app first | 4/10 |
| Tomás, agent engineer (long streaming tool loops) | no | about 3 months, one service first | 4/10 |
| Priya, platform engineer (gateway for 20 teams) | no | about 3 months, if the blockers move | 3/10 |
| Kenji, data engineer (millions of extractions) | no | about 3 months | 3/10 |
| Lena, agency developer (many vendors, LiteLLM today) | no | about 6 months | 3/10 |

All five called the design right. Nobody would put it in production today.

## What every persona liked

- `connect("vendor:model")` and one `Image` part working the same on four
  wire formats (Lena checked all four block shapes).
- Vendor state round-trips byte for byte: thinking signatures, server tool
  blocks, encrypted search results (Tomás).
- `raw`, `headers` and an editable `Request`; middleware simple enough to
  build tracing, log redaction and a circuit breaker in about 40 lines (Priya).
- `extract` with dataclasses and error messages that name the field (Kenji).
- The fake vendor: no mocks, the whole client path, streams included (Maya).
- The memory and dependency numbers, and docs honest about what is missing.

## What stops adoption, by how many personas named it

1. **No live vendor test (5 of 5).** Everything is canned. A real stream
   quirk could break a loop, and nobody can debug the library themselves.
   Needs API keys and a recorded-fixture suite plus a scheduled live run.
2. **Not published (5 of 5).** No PyPI, no public repo, no CI badge, no
   semver or deprecation promise, no SECURITY.md, one maintainer.
3. **The fake speaks only the Anthropic wire format (5 of 5).** OpenAI and
   Gemini paths cannot be tested without copying `Canned` from the tests, and
   the fake cannot script thinking, server tools or `pause_turn`.
4. **`extract` returns no usage (2 of 5: Maya, Kenji).** Cost per item needs
   `generate(output=T)` instead; there is no per-call usage hook.
5. **A misspelled option is silently ignored (Lena; checked).**
   `model.request("x", temprature=0.3, top_p=0.5)` sends neither. This breaks
   the library's own rule that a setting with no field raises.
6. **Azure OpenAI, Bedrock, Vertex (2 of 5: Priya, Lena).** `api_key` is a
   plain string (no token refresh); no SigV4; no Azure deployment routing.
7. **No fallback or routing between models (3 of 5: Maya, Tomás, Lena).**
8. **Retries are not hookable per attempt (Priya).** User middleware runs
   outside the retry layer, so per-attempt spans, signatures, budgets and
   breakers are impossible without `max_retries=0`.
9. **Pipeline helpers (Kenji):** batches (create, poll, results into
   `Reply`), a validation retry for `extract`, a provider-level concurrency or
   rate limit, chunking for `embed`.
10. **Agent loop gaps (Tomás):** no partial reply when a stream is cancelled;
    the README's own streaming loop ends early on a paused server-tool turn;
    moving Claude → OpenAI drops server tool results with no text fallback, and
    a vendor tool dict is sent to the wrong vendor without a warning; no
    per-block cache breakpoints documented.
11. **No sync API (Priya).**
12. **Typing (Priya):** `Any` on headers, raw, body and middleware; not
    pyright-strict clean.
13. **Smaller:** tool exceptions reach the model as text (internal errors may
    leak; Maya); pydantic models need `model_json_schema()` (Maya, Lena);
    `dir(stario_aiwire)` lists internals (Maya); setup errors mix `AIWireError` and
    `ValueError` (Lena).

## What follows

Quick fixes in the library (no outside input needed): raise on unknown
options; fix the README loop for `pause`; usage from `extract` and a usage
hook; a fake per wire format with thinking, server tools and pause; a partial
reply on cancel; middleware that can run inside the retry layer; a public
`Canned`-style test vendor; a tool-error sanitizer; a clean `dir()`.

Needs a decision or outside input: live vendor tests (keys), a public repo and
PyPI release, Azure/Bedrock/Vertex scope, a sync API, batches and a router.

## Follow-up: with live tests and a release

The same five were asked one question: assume a nightly live-vendor suite
(green for 4 weeks, with recorded fixtures) and a public release (repo,
PyPI 0.3.0, changelog, semver and deprecation promise, SECURITY.md,
provenance), with one maintainer, no other users and no new features.

| Persona | Before | After | Adopt | Biggest blocker left |
| --- | --- | --- | --- | --- |
| Maya, solo founder | 4 | 6.5 | now, two low-risk features | per-user cost: `extract` hides usage, no usage hook |
| Tomás, agent engineer | 4 | 6 | now, a pilot behind a flag | no partial reply when a stream is cancelled |
| Lena, agency developer | 3 | 6 | now, small greenfield features | one maintainer and no other users |
| Priya, platform engineer | 3 | 5 | a pilot in about 3 months | no Azure, Bedrock or Vertex |
| Kenji, data engineer | 3 | 5 | a pilot now on embeddings and transcription | no batch helpers (the 50% discount) |

Average: 3.4 before, 5.7 after. Two of the five remaining blockers (usage
from `extract` and a usage hook; a partial reply on cancel) are small fixes
inside the library. The others are larger work (batches; Azure, Bedrock and
Vertex) or need time (a second maintainer, outside users).

## 0.3.0: after the fixes

0.3.0 built every library fix the reviews named (CHANGELOG, 0.3.0). The same
five reran their own use cases against the four-wire fake in two rounds. The
first round found gaps (the fake needed an event loop and had no batch or
embedding routes; no token budget; no tracing; one tool list for every
fallback model; no Bedrock access-key arguments). Commit 0ca7833 fixed them.

Score A keeps the earlier assumption: the live suite green nightly for 4
weeks, published, one maintainer, no outside users. Score B adds time: 6
months of outside users with issues filed and closed, a second maintainer,
and an outside security review of `auth.py`.

| Persona | 0.2.0 | 0.2.0, live + published | 0.3.0, round 1 | 0.3.0 final (A) | With time (B) |
| --- | --- | --- | --- | --- | --- |
| Maya, solo founder | 4 | 6.5 | 7 | 7.5 | 9 |
| Tomás, agent engineer | 4 | 6 | 7 | 7.5 | 9 |
| Lena, agency developer | 3 | 6 | 6.5 | 7 | 8.5 |
| Priya, platform engineer | 3 | 5 | 6.5 | 6.5 | 8.5 |
| Kenji, data engineer | 3 | 5 | 6 | 7 | 8.5 |
| Average | 3.4 | 5.7 | 6.6 | 7.1 | 8.7 |

All five would adopt 0.3.0 now under A, for scoped work. Under B, four of
five would make it their default layer.

What alone keeps each from 10 under B:

- Maya: no price helper; she writes the cost ledger herself.
- Tomás: no MCP client.
- Lena: no cost or latency router, and a thin ecosystem next to LiteLLM.
- Priya: `raw` and `body` stay `Any`; no vendor-backed support path.
- Kenji: no published soak test (100k+ calls, 429 storms, flat memory).

Three of these are library work (a price helper outside the core, an MCP
client, a soak benchmark; a router is a fourth). An SLA and an ecosystem
are not code.

## 0.3.0 + prices, MCP and soak test (10 December 2026)

The three code blockers named under "With time" are built:

- Maya's price helper: `stario_aiwire.prices` (cost per reply, `Tally` with
  a spend cap), outside the core.
- Tomás's MCP client: `stario_aiwire.mcp`, Streamable HTTP and stdio, tools
  straight into `model.run`.
- Kenji's soak test: 1 000 000 calls with 429 storms, 5xx, cut streams and
  stalls, zero unexpected outcomes, flat RSS on both builds. It found two
  stream leaks, now fixed.

These scores are my estimate from the reviews' own words, not a new persona
run:

| Persona | 0.3.0 (A) | Now (A) | 0.3.0 with time (B) | Now with time (B) |
| --- | --- | --- | --- | --- |
| Maya | 7.5 | 8 | 9 | 9.5 |
| Tomás | 7.5 | 8 | 9 | 9.5 |
| Lena | 7 | 7 | 8.5 | 8.5 |
| Priya | 6.5 | 6.5 | 8.5 | 8.5 |
| Kenji | 7 | 8 | 8.5 | 9.5 |
| Average | 7.1 | 7.5 | 8.7 | 9.1 |

What still stops a 10: Lena's cost or latency router and a third-party
ecosystem, Priya's typed `raw` and a support contract, and for everyone a
track record (live suite green over time, outside users, a second
maintainer, an outside review of `auth.py`).
