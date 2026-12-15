# Soak test

`benchmarks/soak.py` sends 100 000 calls or more through one provider to a
vendor that misbehaves on purpose. It checks the outcome of every call. It
watches the client's memory, tasks and file descriptors from start to end.

Run on 10 December 2026, Apple M1, macOS 26 (Darwin 25.5), stario 5.10.0,
stario-aiwire 0.3.0 with the two fixes below, CPython 3.14.0 with the GIL and
CPython 3.14.0 free-threaded.

## The result

No call had an unexpected outcome, and no call hung. RSS stays flat after
warmup. No task, file descriptor or `max_concurrency` permit leaks.

| Measure | 100k, GIL | 100k, free-threaded | 1M, GIL | 1M, free-threaded |
| --- | --- | --- | --- | --- |
| Calls | 100 000 | 100 000 | 1 000 000 | 1 000 000 |
| Duration | 16.4 s | 17.1 s | 150.3 s | 157.2 s |
| Calls/s | 6 083 | 5 850 | 6 654 | 6 359 |
| Attempts (retries) | 104 979 (4 979) | 105 028 (5 028) | 1 047 493 (47 493) | 1 049 816 (49 816) |
| Unexpected outcomes | 0 | 0 | 0 | 0 |
| Hangs | 0 | 0 | 0 | 0 |
| RSS before the provider | 38.1 MB | 43.8 MB | 38.1 MB | 43.8 MB |
| RSS at 0% / 10% / 50% / 100% | 43.2 / 46.9 / 47.0 / 47.1 MB | 49.8 / 54.8 / 56.6 / 57.9 MB | 43.1 / 47.1 / 47.3 / 47.3 MB | 49.9 / 57.5 / 58.3 / 58.5 MB |
| RSS growth, 10% to 100% | +0.25 MB | +3.09 MB | +0.25 MB | +1.05 MB |
| RSS slope after 20% | +0.035 MB per 10k calls | +0.285 MB per 10k calls | +0.001 MB per 10k calls | +0.008 MB per 10k calls |
| Peak RSS | 47.4 MB | 58.0 MB | 47.5 MB | 58.6 MB |
| gc objects at 10% / 100% / after collect | 34 840 / 29 728 / 29 198 | 45 192 / 40 738 / 37 311 | 35 002 / 29 576 / 29 198 | 45 714 / 40 465 / 37 311 |
| Open fds: before / warm / end / after close | 7 / 8 / 8 / 7 | 7 / 8 / 8 / 7 | 7 / 8 / 8 / 7 | 7 / 8 / 8 / 7 |
| Tasks: end / after close | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `max_concurrency` permits lost | 0 | 0 | 0 | 0 |
| Verdict | pass | fail: RSS still warming up | pass | pass |

The free-threaded build fails the 100 000-call memory check. Its gc object
count is flat from 10% to 100%, so no Python object leaks. Its RSS keeps
rising for the first 100 000 to 200 000 calls, most likely while the
free-threaded allocator (mimalloc) fills its page caches. The 1 000 000-call
run shows the plateau: 57.5 MB at 100 000 calls, 58.5 MB at 1 000 000 calls.
Judge the free-threaded build on a run of 1 000 000 calls.

One file descriptor opens for the whole run: HTTP/2 carries all 64 calls on
one TLS connection. It closes with the transport.

Outcomes of the 1 000 000-call GIL run. Every outcome is the one the server
planned for that call:

| Kind | Calls | Outcomes |
| --- | --- | --- |
| whole reply | 498 010 | ok 479 878, ok after retry 11 184, RateLimitError 5 510, OverloadedError 1 436, ServerError 2 |
| stream read to the end | 299 567 | ok 288 696, ok after retry 6 697, RateLimitError 3 329, OverloadedError 844, ServerError 1 |
| stream left early, vendor done | 149 011 | ok 143 504, ok after retry 3 410, RateLimitError 1 669, OverloadedError 428 |
| stream left early, vendor sending | 1 901 | ok 1 430, RateLimitError 277, ok after retry 190, OverloadedError 4 |
| stream reset mid-way | 30 118 | ProtocolError 29 726, RateLimitError 304, OverloadedError 88 |
| stream cut before the end | 14 678 | StreamEndedError 14 489, RateLimitError 149, OverloadedError 40 |
| cancelled by the caller | 925 | TimeoutError 925 |
| 400 (not retried) | 4 906 | BadRequestError 4 906 |
| call timeout | 549 | TimeoutError 549 |
| stall_timeout | 335 | TimeoutError 335 |

The other runs, all kinds together:

| Run | Outcomes |
| --- | --- |
| 100k, GIL | ok 91 274, ProtocolError 3 009, ok after retry 2 208, StreamEndedError 1 420, RateLimitError 1 158, BadRequestError 485, OverloadedError 268, TimeoutError 178 |
| 100k, free-threaded | ok 91 192, ProtocolError 2 990, ok after retry 2 193, StreamEndedError 1 431, RateLimitError 1 215, BadRequestError 493, OverloadedError 274, TimeoutError 212 |
| 1M, free-threaded | ok 912 140, ProtocolError 29 684, ok after retry 21 982, StreamEndedError 14 466, RateLimitError 12 043, BadRequestError 4 891, OverloadedError 2 827, TimeoutError 1 963, ServerError 4 |

## The commands

Run from the repository root:

```bash
uv run python benchmarks/soak.py                    # 100 000 calls, 64 in flight
uv run python benchmarks/soak.py --calls 1000000
uv run python benchmarks/soak.py --shape chat       # OpenAI Chat Completions
uv run python benchmarks/soak.py --json soak.json   # every sample, for a chart
```

The free-threaded runs used their own environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.14t python benchmarks/soak.py
```

The script exits 1 when a check fails. `tests/test_soak.py` runs a short
version (4 000 calls in memory) with the normal test suite.

## What the vendor does

`benchmarks/soak_server.py` is a Stario app with the Anthropic Messages and
OpenAI Chat routes. It runs in its own process, over TLS with a certificate
made for the run, and speaks HTTP/2. It keeps no state: each request carries
its plan in headers. An attempt middleware tells the server which attempt
it is, so the server plays one step of the plan per attempt.

Each call draws a kind by weight:

| Kind | Share | What the server does | What the call must do |
| --- | --- | --- | --- |
| whole reply | 50% | sends one JSON reply | return the reply with the right text |
| stream read to the end | 30% | sends 1 to 60 deltas and the final events | return every delta, stop not `cancelled` |
| stream left early, vendor done | 15% | sends 200 deltas and ends | the caller breaks after 1 to 5 deltas; `s.reply` is `cancelled` with exactly that text |
| stream reset mid-way | 3% | sends 0 to 8 deltas, then resets the stream | raise `ProtocolError`; any partial reply is `cancelled` |
| stream cut before the end | 1.5% | sends 0 to 8 deltas, then ends cleanly with no final event | raise `StreamEndedError` with exactly that text |
| 400 | 0.5% | answers 400 | raise `BadRequestError` after one attempt |

Error steps come before the 200 on the first five kinds:

- 429 storms: for 1.5 s in every 5 s, 80% of attempts get 429. Of those,
  70% carry `retry-after-ms` (5 to 40 ms), 20% `retry-after: 0.05`, 9% no
  header (the library's own backoff), and 1% `retry-after: 120` (over the
  60 s limit, so the library gives up at once).
- Outside the storms, 2% of attempts get 500, 502, 503 or 529, some with
  `retry-after-ms`, some with `x-should-retry: false`.

The harness knows the library's retry rule (README, "Errors") and computes
the expected attempt count and final status of each call. The attempt
middleware records the status of every attempt. A call passes only when the
attempts, the statuses, the exception class, the error's status, and the
reply text all match.

Four kinds make the client reset a stream that the server is still
sending. Stario's server closes an HTTP/2 connection that resets more than
33 streams a second after a burst of 100 (GOAWAY `ENHANCE_YOUR_CALM`), as
vendor front ends do against the Rapid Reset attack. At 6 000 calls a second
these kinds would pass that limit, so they run on a clock instead, 25 a
second:

| Kind | Share of the 25/s | What happens | What the call must do |
| --- | --- | --- | --- |
| stream left early, vendor sending | 50% | the server sends until the client leaves | `s.reply` is `cancelled` with exactly the deltas read |
| cancelled by the caller | 25% | the server delays a reply 1.5 s, or trickles deltas | `asyncio.timeout(0.05)` around the call raises `TimeoutError` |
| call timeout | 15% | the same | `timeout=0.5` raises `TimeoutError` |
| stall_timeout | 10% | the server goes silent for 4 s, before the body or after 3 deltas | `stall_timeout=2` raises `TimeoutError`; a stream keeps its 3 deltas as a `cancelled` reply |

The provider runs with `max_concurrency=64`, `max_retries=2`,
`stall_timeout=2`, `on_usage` set, and 80 worker tasks, so 16 workers
always wait for a permit. A guard of 60 s around each call counts a hang.

## What it measures

- RSS: the process's current resident memory (`task_info` on macOS,
  `/proc/self/statm` on Linux), not the peak. It is sampled every 1% of
  the calls, with the gc object count.
- Growth: RSS at 100% minus RSS at 10% of the calls. Limit: 2 MB.
- Slope: a least-squares line through the samples after 20% of the calls,
  in MB per 10 000 calls. Limit: 0.2 MB.
- Open file descriptors before the provider, after the first call, at the
  end, and after the provider and transport close. The count after close
  must not pass the count before, and the end must not pass the warm count
  by more than 4.
- Tasks other than the harness's own, at the end and after close. Any task
  after close fails the run.
- `max_concurrency` permits: every permit must be back at the end.

The in-memory mode (`--in-memory`, and the test) checks outcomes, tasks and
permits only. Stario's `AppTransport` opens one connection per request and
leaves a reference cycle for each (about 46 KB of RSS until a collection),
so the harness collects every 500 calls and does not judge memory there.

## What it found

The first runs found two leaks in `Stream` (`src/stario_aiwire/_provider.py`).
Both are fixed, and `tests/test_soak.py` has a regression test for each.

1. A stream the caller left with `break` stayed in memory. The stream kept
   its reader (`_read`, an async generator), and the reader's frame kept the
   stream: a reference cycle. Only a full collection freed it, with the
   response's buffers. 10 000 early exits took RSS from 371 MB to 1 091 MB.
   Now `__aexit__` closes the reader, and the reader closes Stario's event
   iterator in a `finally`.
2. A stream that failed to open (429, 5xx, 400) left a reference cycle:
   `__aenter__` held the error in a local and raised it, and the error's
   traceback held that frame. A 429 storm makes thousands. The GIL build's
   young collections hid it. On the free-threaded build the GC runs less
   often, and RSS grew from 63 MB to 85 MB over 1 000 000 calls. Now
   `__aenter__` raises the error straight from the call that makes it.

## What it does not cover

- Real vendors, real latency and real networks: the server is local.
- HTTP/1.1, and a TCP connection that drops with many streams on it.
- Calls with tools, structured output, or images.
