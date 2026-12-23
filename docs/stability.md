# Stability, maintenance and leaving

This page says what stario-aiwire promises, how it is kept working, and how a
team leaves it. It answers the question every reviewer asked: "one
maintainer: what happens to my code?"

## What is public

The public API is every name in `stario_aiwire.__all__`, the modules
`stario_aiwire.testing`, `stario_aiwire.sync`, `stario_aiwire.auth`,
`stario_aiwire.mcp` and `stario_aiwire.prices`, and the
attributes those names document. A name that starts with `_` is private,
and so is every module that starts with `_`. `dir(stario_aiwire)` lists the
public names only.

The `raw` field of a result is the vendor's JSON. The library promises that
it is there and unchanged. The vendor decides what is inside it.

## Versions

stario-aiwire follows semantic versions:

- A patch release (`0.3.1`) fixes bugs. It changes no public signature.
- A minor release (`0.4.0`) adds names and options. Before 1.0, a minor
  release can also remove a name, but only after one minor release that
  warns.
- A major release (`2.0.0`) after 1.0 can remove what a minor release
  marked deprecated.

A deprecated name raises a `DeprecationWarning` for one minor release (at
least 3 months) before it goes. The changelog lists each change under the
version that makes it, with the replacement.

## Vendor API versions

The adapters pin each vendor's API version where the vendor has one
(Anthropic `anthropic-version`, Bedrock `anthropic_version`, Vertex
`anthropic_version`). A new vendor version arrives in a minor release. You
can send another version today: `headers={"anthropic-version": "..."}` or
`extra={...}` override the library's values.

## How it is kept working

- **Recorded tests.** Each adapter has tests over in-memory HTTP/2 against
  the vendor's documented JSON. `stario_aiwire.testing` uses the same path.
- **A live suite.** `tests/live/` calls every vendor with real keys: a
  text turn, a stream, a tool loop, structured output, thinking replay,
  images, embeddings, speech, batches, and the cloud hosts. It is skipped
  without `AIWIRE_LIVE=1` and the keys. It runs before each release, and
  every night in CI once the repository is public.
- **No dependency but Stario.** A vendor SDK release cannot break this
  library. Stario is maintained by the same author and released on its
  own schedule with its own tests.

## If the project stops

The library is about 12 000 lines of plain Python with no generated code.
Each vendor is one adapter file (300 to 600 lines) that builds a request
and parses JSON. Two ways out:

1. **Vendor it.** Copy `src/stario_aiwire` into your repository. The MIT
   license allows it. Nothing calls home, and no build step is needed.
2. **Move to a vendor SDK.** Your code holds plain values: `Request.body`
   is the vendor's own JSON, and `reply.raw` is the vendor's own answer.
   A request you built here is the request the vendor's SDK sends.

## Security

See [SECURITY.md](../SECURITY.md) for how to report a vulnerability. Keys
are never logged by the library, never put in a URL, and never sent to a
host other than the provider's `base_url` (Stario drops `authorization` on
a redirect to another origin).
