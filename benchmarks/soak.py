"""Soak test: many calls against a hostile vendor, with memory, tasks and fds watched.

Run from the repository root:

    uv run python benchmarks/soak.py                      # 100 000 calls, 64 in flight
    uv run python benchmarks/soak.py --calls 5000 --in-memory

One provider sends every call to a local Stario server over TLS and HTTP/2
(`soak_server.py`, in its own process), or with `--in-memory` to the same
app through Stario's `AppTransport`. Each call says in its headers what the
server does, so the harness knows the right outcome of every call:

- whole replies, and streams read to the end;
- streams the caller leaves early (`break` inside the `async with`);
- 429 storms: time windows where most attempts get 429, with `retry-after-ms`,
  `retry-after`, no header (the library's backoff), or a wait over 60 s;
- 500, 502, 503 and 529 outside the storms, some with `x-should-retry: false`;
- streams reset mid-way (HTTP/2 RST_STREAM) and streams cut before the end;
- stalled streams and replies that trip `stall_timeout`;
- calls that pass their own `timeout`, and calls the caller cancels.

The kinds that make the client reset a stream the server is still sending
(leaving early, cancelling, timeouts, stalls) run on a clock, `reset_rate`
per second: Stario's server, like the vendors' front ends, closes an HTTP/2
connection that resets streams faster than 33 a second. docs/soak.md has
the numbers and the method.

An attempt middleware counts the attempts of each call. The harness checks
each outcome (reply, partial reply, exception class, attempt count) against
the server's plan. It samples the client's current RSS and gc object count
as calls finish, and counts tasks and file descriptors at the start and end.

It exits 1 on an unexpected outcome, a hang, a leaked task or semaphore
permit, fd growth, or RSS growth after warmup over the thresholds.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import gc
import json
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent

# The library's documented retry rule (README, "Errors"): the harness keeps
# its own copy, so a change in the library shows up as an unexpected outcome.
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
MAX_RETRY_AFTER = 60.0

TEXT = "The quick brown fox jumps over the lazy dog. " * 4
DELTA = "lazy dog "

# Kinds drawn per call, by weight.
KINDS: dict[str, int] = {
    "whole": 500,
    "stream": 300,
    "early": 150,
    "drop": 30,
    "cut": 15,
    "bad": 5,
}
# Kinds where the client resets a stream the server is still sending. Stario's
# server, like the vendors' front ends, closes an HTTP/2 connection that resets
# streams faster than a limit (33 per second after a burst of 100: GOAWAY
# ENHANCE_YOUR_CALM). These kinds run on a clock instead, `reset_rate` per
# second, drawn by weight.
PACED: dict[str, int] = {"leave": 50, "cancel": 25, "timeout": 15, "stall": 10}
API_ERRORS = frozenset({"RateLimitError", "OverloadedError", "ServerError", "BadRequestError"})
# Kinds whose plans may hold error steps before the 200.
ERRORS_OK = frozenset({"whole", "stream", "early", "leave", "drop", "cut"})


@dataclass
class Config:
    calls: int = 100_000
    concurrency: int = 64  # the provider's max_concurrency; workers are 25% more
    shape: str = "anthropic"  # or "chat" (OpenAI Chat Completions)
    in_memory: bool = False
    seed: int = 1
    max_retries: int = 2
    stall_timeout: float = 2.0
    stall_for: float = 4.0  # server silence on a stalled call
    call_timeout: float = 0.5  # `timeout=` of the timeout kind
    slow_for: float = 1.5  # server delay before the reply on the timeout and cancel kinds
    trickle: float = 0.05  # gap between deltas on a trickling stream
    cancel_after: float = 0.05  # the caller cancels after this
    storm_every: float = 5.0  # a storm window starts every this many seconds
    storm_for: float = 1.5  # and lasts this long
    storm_rate: float = 0.8  # share of attempts that get 429 inside a storm
    error_rate: float = 0.02  # share of attempts that get a 5xx outside storms
    reset_rate: float = 25.0  # paced kinds per second (the server allows 33)
    samples: int = 100
    hang_after: float = 60.0  # a call still running after this is a hang
    max_growth_mb: float = 2.0  # RSS growth from 10% to 100% of the calls
    max_slope_mb: float = 0.2  # RSS slope after warmup, MB per 10 000 calls
    fd_slack: int = 4
    check_memory: bool = True
    progress: bool = True


# -- measuring ----------------------------------------------------------------------------


def _mach_rss() -> Any:
    import ctypes

    class TimeValue(ctypes.Structure):
        _fields_ = [("seconds", ctypes.c_int), ("microseconds", ctypes.c_int)]

    class MachTaskBasicInfo(ctypes.Structure):
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("resident_size", ctypes.c_uint64),
            ("resident_size_max", ctypes.c_uint64),
            ("user_time", TimeValue),
            ("system_time", TimeValue),
            ("policy", ctypes.c_int),
            ("suspend_count", ctypes.c_int),
        ]

    libc = ctypes.CDLL(None)
    task = ctypes.c_uint.in_dll(libc, "mach_task_self_").value
    task_info = libc.task_info
    task_info.argtypes = [
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(MachTaskBasicInfo),
        ctypes.POINTER(ctypes.c_uint),
    ]
    info = MachTaskBasicInfo()
    flavor = 20  # MACH_TASK_BASIC_INFO
    words = ctypes.sizeof(MachTaskBasicInfo) // 4

    def rss() -> int:
        count = ctypes.c_uint(words)
        if task_info(task, flavor, ctypes.byref(info), ctypes.byref(count)) != 0:
            raise OSError("task_info failed")
        return info.resident_size

    return rss


def _proc_rss() -> Any:
    page = os.sysconf("SC_PAGE_SIZE")

    def rss() -> int:
        with open("/proc/self/statm", "rb") as f:
            return int(f.read().split()[1]) * page

    return rss


current_rss = _mach_rss() if sys.platform == "darwin" else _proc_rss()


def rss_mb() -> float:
    """The process's resident memory now (not the peak), in MB."""
    return current_rss() / 2**20


def peak_rss_mb() -> float:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 1024


def open_fds() -> int:
    return len(os.listdir("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"))


# -- one call's plan -----------------------------------------------------------------------


@dataclass(slots=True)
class Plan:
    kind: str
    steps: list[str]  # one per attempt: "200", "429ms20", "503nr", ...
    body: str  # x-soak-body
    api: str = "generate"  # or "stream"
    leave_after: int = 0  # break out of the stream after this many deltas
    timeout: float | None = None  # the call's `timeout=`
    cancel_after: float | None = None  # the caller cancels after this
    want: str = "ok"  # "ok", or the name of the exception the call must raise
    want_text: str | None = None  # the reply's text (whole, or the partial one)
    want_attempts: int = 1

    def last_status(self) -> int:
        return int(self.steps[self.want_attempts - 1][:3])


def _delay(step: str) -> float | None:
    rest = step[3:]
    if rest.startswith("ms"):
        return float(rest[2:]) / 1000
    if rest.startswith("s"):
        return float(rest[1:])
    return None


def stops(step: str, attempt: int, max_retries: int) -> bool:
    """Whether the library stops after `step` at `attempt` (0 first)."""
    if step == "200" or attempt >= max_retries:
        return True
    delay = _delay(step)
    return (
        int(step[:3]) not in RETRY_STATUSES
        or step.endswith("nr")
        or (delay is not None and delay > MAX_RETRY_AFTER)
    )


def expected_attempts(steps: list[str], max_retries: int) -> tuple[int, str]:
    """How many attempts the library makes on `steps`, and the last step it sees."""
    for i, step in enumerate(steps):
        if stops(step, i, max_retries):
            return i + 1, step
    return len(steps), steps[-1]


def error_name(status: int) -> str:
    if status == 429:
        return "RateLimitError"
    if status in (503, 529):
        return "OverloadedError"
    if status >= 500:
        return "ServerError"
    return "BadRequestError"


class Planner:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.kinds, self.weights = list(KINDS), list(KINDS.values())
        self.paced, self.paced_weights = list(PACED), list(PACED.values())
        self.t0 = time.perf_counter()
        self.next_paced = self.t0

    def storming(self) -> bool:
        cfg = self.cfg
        phase = (time.perf_counter() - self.t0) % cfg.storm_every
        return phase >= cfg.storm_every - cfg.storm_for

    def _step(self, storming: bool) -> str:
        rng, cfg = self.rng, self.cfg
        r = rng.random()
        if storming and r < cfg.storm_rate:
            q = rng.random()
            if q < 0.70:
                return f"429ms{rng.randint(5, 40)}"
            if q < 0.90:
                return "429s0.05"
            if q < 0.99:
                return "429"  # no header: the library's own backoff
            return "429s120"  # over 60 s: the library gives up at once
        if not storming and r < cfg.error_rate:
            return rng.choice(["500", "503", "500ms10", "503ms10", "529ms10", "502ms5", "503nr"])
        return "200"

    def steps(self) -> list[str]:
        storming = self.storming()
        out: list[str] = []
        for attempt in range(self.cfg.max_retries + 1):
            out.append(self._step(storming))
            if stops(out[-1], attempt, self.cfg.max_retries):
                break
        return out

    def next(self) -> Plan:
        cfg, rng = self.cfg, self.rng
        now = time.perf_counter()
        if cfg.reset_rate and now >= self.next_paced:
            # At most a second of catching up, so a slow spell makes no burst.
            self.next_paced = max(self.next_paced, now - 1.0) + 1.0 / cfg.reset_rate
            kind = rng.choices(self.paced, self.paced_weights)[0]
        else:
            kind = rng.choices(self.kinds, self.weights)[0]
        steps = self.steps() if kind in ERRORS_OK else ["200"]
        if kind == "bad":
            steps = ["400"]
        half = rng.random() < 0.5
        match kind:
            case "whole":
                plan = Plan(kind, steps, "whole", want_text=TEXT)
            case "stream":
                n = rng.randint(1, 60)
                plan = Plan(kind, steps, f"stream:{n}", "stream", want_text=DELTA * n)
            case "early":  # the vendor has sent the whole stream
                k = rng.randint(1, 5)
                plan = Plan(kind, steps, "stream:200", "stream", leave_after=k)
                plan.want_text = DELTA * k
            case "leave":  # the vendor is still sending
                k = rng.randint(1, 5)
                plan = Plan(kind, steps, "flood", "stream", leave_after=k, want_text=DELTA * k)
            case "drop":
                k = rng.randint(0, 8)
                plan = Plan(kind, steps, f"drop:{k}", "stream", want="ProtocolError")
                plan.want_text = DELTA * k  # the partial reply is a prefix of this
            case "cut":
                k = rng.randint(0, 8)
                plan = Plan(kind, steps, f"cut:{k}", "stream", want="StreamEndedError")
                plan.want_text = DELTA * k
            case "bad":
                plan = Plan(kind, steps, "whole")
            case "stall" if half:
                plan = Plan(kind, steps, f"stall:3:{cfg.stall_for}", "stream", want="TimeoutError")
                plan.want_text = DELTA * 3
            case "stall":
                plan = Plan(kind, steps, f"stallwhole:{cfg.stall_for}", want="TimeoutError")
            case "timeout" if half:
                plan = Plan(kind, steps, f"trickle:{cfg.trickle}", "stream", want="TimeoutError")
                plan.timeout = cfg.call_timeout
            case "timeout":
                plan = Plan(kind, steps, f"sleep:{cfg.slow_for}", want="TimeoutError")
                plan.timeout = cfg.call_timeout
            case "cancel" if half:
                plan = Plan(kind, steps, f"trickle:{cfg.trickle}", "stream", want="TimeoutError")
                plan.cancel_after = cfg.cancel_after
            case _:  # cancel, whole reply
                plan = Plan(kind, steps, f"sleep:{cfg.slow_for}", want="TimeoutError")
                plan.cancel_after = cfg.cancel_after
        attempts, last = expected_attempts(steps, cfg.max_retries)
        plan.want_attempts = attempts
        if last != "200":
            plan.want = error_name(int(last[:3]))
            plan.want_text = None
        return plan


# -- running a call --------------------------------------------------------------------------


@dataclass(slots=True)
class Attempts:
    started: int = 0
    statuses: list[int] = field(default_factory=list)


CURRENT: contextvars.ContextVar[Attempts | None] = contextvars.ContextVar("soak", default=None)


def count_attempts(send: Any) -> Any:
    """Attempt middleware: tell the server the attempt number, keep each status."""

    async def counted(request: Any) -> Any:
        rec = CURRENT.get()
        if rec is None:
            return await send(request)
        request.headers.set("x-soak-attempt", str(rec.started))
        rec.started += 1
        response = await send(request)
        rec.statuses.append(response.status_code)
        return response

    return counted


async def _generate(model: Any, plan: Plan, headers: dict[str, str]) -> Any:
    kwargs: dict[str, Any] = {"headers": headers}
    if plan.timeout is not None:
        kwargs["timeout"] = plan.timeout
    if plan.cancel_after is not None:
        async with asyncio.timeout(plan.cancel_after):
            return await model.generate("Hello", **kwargs)
    return await model.generate("Hello", **kwargs)


async def _stream(model: Any, plan: Plan, headers: dict[str, str], box: list[Any]) -> Any:
    kwargs: dict[str, Any] = {"headers": headers}
    if plan.timeout is not None:
        kwargs["timeout"] = plan.timeout
    s = model.stream("Hello", **kwargs)
    box.append(s)
    n = 0
    async with s:
        async for _ in s.text():
            n += 1
            if plan.leave_after and n >= plan.leave_after:
                break
    return s.reply


async def _stream_call(model: Any, plan: Plan, headers: dict[str, str], box: list[Any]) -> Any:
    if plan.cancel_after is not None:
        async with asyncio.timeout(plan.cancel_after):
            return await _stream(model, plan, headers, box)
    return await _stream(model, plan, headers, box)


def check(plan: Plan, rec: Attempts, result: Any, exc: BaseException | None, s: Any) -> str | None:
    """None when the call did what the plan says; else what went wrong."""
    want_statuses = [int(step[:3]) for step in plan.steps[: plan.want_attempts]]
    if plan.cancel_after is not None and rec.started == 0:
        # Cancelled while it waited for a max_concurrency slot: no attempt yet.
        return None if isinstance(exc, TimeoutError) else f"no attempt, raised {exc!r}"
    if rec.started != plan.want_attempts:
        return f"{rec.started} attempts, want {plan.want_attempts}"
    if rec.statuses != want_statuses[: len(rec.statuses)] or len(rec.statuses) < len(
        want_statuses
    ) - (1 if plan.want in ("TimeoutError", "ProtocolError") else 0):
        return f"statuses {rec.statuses}, want {want_statuses}"
    if plan.want == "ok":
        if exc is not None:
            return f"raised {type(exc).__name__}: {exc}"
        if result.text != plan.want_text:
            return f"text {result.text[:40]!r}..., want {plan.want_text[:40]!r}"
        if plan.leave_after:
            if result.stop != "cancelled":
                return f"left early but stop is {result.stop!r}"
        elif result.stop == "cancelled":
            return "a whole reply came back cancelled"
        return None
    if exc is None:
        return f"returned, want {plan.want}"
    names = {cls.__name__ for cls in type(exc).__mro__}
    if plan.want not in names:
        return f"raised {type(exc).__name__}: {exc}, want {plan.want}"
    if plan.want in API_ERRORS and getattr(exc, "status", None) != plan.last_status():
        return f"status {getattr(exc, 'status', None)}, want {plan.last_status()}"
    if plan.want == "StreamEndedError":
        reply = getattr(exc, "reply", None)
        if reply is None or reply.text != plan.want_text:
            return "StreamEndedError without the partial reply"
    opened = s is not None and s.response is not None
    if plan.api == "stream" and plan.want in ("ProtocolError", "TimeoutError") and opened:
        # The block was open: the stream keeps what arrived as a cancelled reply.
        try:
            reply = s.reply
        except Exception as e:
            return f"no partial reply after {plan.want}: {e}"
        if reply.stop != "cancelled":
            return f"partial reply stop {reply.stop!r}"
        if plan.want_text is not None and not plan.want_text.startswith(reply.text):
            return f"partial text {reply.text[:40]!r} is not a prefix of the sent text"
    return None


# -- the run ---------------------------------------------------------------------------------


@dataclass
class Result:
    config: dict[str, Any]
    python: str
    gil: bool
    calls: int = 0
    seconds: float = 0.0
    attempts: int = 0
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    unexpected: int = 0
    hangs: int = 0
    failures: list[str] = field(default_factory=list)
    samples: list[tuple[int, float, float, int]] = field(default_factory=list)  # calls, s, MB, gc
    rss_before_mb: float = 0.0
    rss_peak_mb: float = 0.0
    gc_after_collect: int = 0
    fds_before: int = 0
    fds_warm: int = 0
    fds_end: int = 0
    fds_closed: int = 0
    tasks_end: int = 0
    tasks_closed: int = 0
    permits_lost: int = 0
    usage_reports: int = 0
    slope_mb: float = 0.0
    growth_mb: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def retries(self) -> int:
        return self.attempts - self.calls

    def rss_at(self, fraction: float) -> float:
        target = fraction * self.calls
        return min(self.samples, key=lambda s: abs(s[0] - target))[2]

    @property
    def ok(self) -> bool:
        return not self.problems


def _fit(samples: list[tuple[int, float, float, int]], start: int) -> float:
    """Least-squares slope of RSS over calls, MB per 10 000 calls, from `start` calls on."""
    pts = [(c, mb) for c, _, mb, _ in samples if c >= start]
    if len(pts) < 2:
        return 0.0
    mx = sum(c for c, _ in pts) / len(pts)
    my = sum(mb for _, mb in pts) / len(pts)
    var = sum((c - mx) ** 2 for c, _ in pts)
    cov = sum((c - mx) * (mb - my) for c, mb in pts)
    return cov / var * 10_000 if var else 0.0


async def run(cfg: Config, *, base_url: str | None = None, cafile: str | None = None) -> Result:
    from stario.http.client import AppTransport, Transport, tls_context

    import stario_aiwire as ai

    result = Result(
        config=asdict(cfg),
        python=platform.python_version(),
        gil=getattr(sys, "_is_gil_enabled", lambda: True)(),
    )
    result.fds_before = open_fds()
    result.rss_before_mb = rss_mb()
    if cfg.in_memory:
        from benchmarks.soak_server import build_app

        transport: Any = AppTransport(build_app(), http2=True)
        root = "https://soak.test"
    else:
        if base_url is None or cafile is None:
            raise ValueError("a TLS run needs base_url and cafile")
        transport = Transport(tls=tls_context(cafile=cafile))
        root = base_url

    usage = [0]

    def on_usage(model: str, u: Any) -> None:
        usage[0] += 1

    options: dict[str, Any] = {
        "transport": transport,
        "max_retries": cfg.max_retries,
        "timeout": 30.0,
        "stream_timeout": 30.0,
        "stall_timeout": cfg.stall_timeout,
        "max_concurrency": cfg.concurrency,
        "attempt_middleware": [count_attempts],
        "on_usage": on_usage,
    }
    if cfg.shape == "anthropic":
        provider = ai.anthropic("sk-soak", base_url=root, **options)
        model = provider.model("claude-opus-5-5", max_tokens=100)
    else:
        provider = ai.openai("sk-soak", api="chat", base_url=f"{root}/v1", **options)
        model = provider.model("gpt-6.2-sol", max_tokens=100)

    planner = Planner(cfg)
    counts: dict[str, Counter[str]] = {k: Counter() for k in KIND_NAMES}
    every = max(1, cfg.calls // cfg.samples)
    state = {"next": 0, "done": 0, "attempts": 0}
    t0 = time.perf_counter()

    def sample() -> None:
        result.samples.append(
            (state["done"], time.perf_counter() - t0, rss_mb(), len(gc.get_objects()))
        )

    async def one(plan: Plan) -> None:
        rec = Attempts()
        token = CURRENT.set(rec)
        headers = {"x-soak-plan": ",".join(plan.steps), "x-soak-body": plan.body}
        box: list[Any] = []
        out: Any = None
        exc: BaseException | None = None
        hung = False
        try:
            async with asyncio.timeout(cfg.hang_after) as guard:
                try:
                    if plan.api == "generate":
                        out = await _generate(model, plan, headers)
                    else:
                        out = await _stream_call(model, plan, headers, box)
                except Exception as e:
                    exc = e
        except TimeoutError:
            hung = True
        finally:
            CURRENT.reset(token)
        hung = hung or guard.expired()
        state["attempts"] += rec.started
        if hung:
            result.hangs += 1
            label, problem = "hang", f"no answer after {cfg.hang_after}s"
        else:
            problem = check(plan, rec, out, exc, box[0] if box else None)
            # The exception's traceback holds this frame: drop it here, or
            # every failed call leaves a reference cycle for the GC.
            exc = out = None
            box.clear()
            if problem is None:
                if plan.want == "ok":
                    label = "ok" if rec.started == 1 else "ok after retry"
                else:
                    label = plan.want
            else:
                label = "unexpected"
        counts[plan.kind][label] += 1
        if problem is not None:
            result.unexpected += 1
            if len(result.failures) < 20:
                result.failures.append(
                    f"{plan.kind} plan={','.join(plan.steps)} body={plan.body}: {problem}"
                )

    async def worker() -> None:
        while state["next"] < cfg.calls:
            state["next"] += 1
            await one(planner.next())
            state["done"] += 1
            done = state["done"]
            if cfg.in_memory and done % 500 == 0:
                # Stario's AppTransport leaves a reference cycle per connection
                # (one per request): collect it, or RSS climbs. Memory is
                # judged over TLS only.
                gc.collect()
            if done % every == 0:
                sample()
                if cfg.progress and done % (every * 10) == 0:
                    last = result.samples[-1]
                    print(
                        f"  {done:>7} calls  {last[1]:6.1f} s  {last[2]:6.1f} MB  "
                        f"{last[3]:>7} gc objects",
                        file=sys.stderr,
                        flush=True,
                    )

    sample()  # 0 calls, provider open, nothing sent
    async with asyncio.TaskGroup() as group:
        # Warm up: one call opens the connection before the fd count.
        await one(Plan("whole", ["200"], "whole", want_text=TEXT))
        counts["whole"].clear()
        state["attempts"] = 0
        result.fds_warm = open_fds()
        for _ in range(cfg.concurrency + cfg.concurrency // 4):
            group.create_task(worker())
    result.seconds = time.perf_counter() - t0
    if not result.samples or result.samples[-1][0] != state["done"]:
        sample()
    result.calls = state["done"]
    result.attempts = state["attempts"]
    me = asyncio.current_task()
    await asyncio.sleep(0.2)  # let finished exchanges settle
    result.fds_end = open_fds()
    result.tasks_end = len([t for t in asyncio.all_tasks() if t is not me])
    assert provider.limit is not None
    result.permits_lost = cfg.concurrency - provider.limit._value
    await provider.aclose()
    await transport.aclose()  # the harness's own: the provider leaves it open
    await asyncio.sleep(0.2)
    result.tasks_closed = len([t for t in asyncio.all_tasks() if t is not me])
    result.fds_closed = open_fds()
    gc.collect()
    result.gc_after_collect = len(gc.get_objects())
    result.rss_peak_mb = peak_rss_mb()
    result.usage_reports = usage[0]
    result.counts = {k: dict(v) for k, v in counts.items()}

    # Verdict.
    warm = int(cfg.calls * 0.2)
    result.slope_mb = _fit(result.samples, warm)
    result.growth_mb = result.rss_at(1.0) - result.rss_at(0.1)
    if result.unexpected:
        result.problems.append(f"{result.unexpected} unexpected outcomes")
    if result.hangs:
        result.problems.append(f"{result.hangs} hangs")
    if result.tasks_closed:
        result.problems.append(f"{result.tasks_closed} tasks left after aclose")
    if result.permits_lost:
        result.problems.append(f"{result.permits_lost} max_concurrency permits never released")
    if result.fds_closed > result.fds_before:
        result.problems.append(f"fds {result.fds_before} before, {result.fds_closed} after aclose")
    if result.fds_end > result.fds_warm + cfg.fd_slack:
        result.problems.append(f"fds {result.fds_warm} after warmup, {result.fds_end} at the end")
    if cfg.check_memory and not cfg.in_memory:
        if result.growth_mb > cfg.max_growth_mb:
            result.problems.append(
                f"RSS grew {result.growth_mb:.1f} MB from 10% to 100% (max {cfg.max_growth_mb})"
            )
        if result.slope_mb > cfg.max_slope_mb:
            result.problems.append(
                f"RSS slope {result.slope_mb:.3f} MB per 10k calls (max {cfg.max_slope_mb})"
            )
    return result


# -- the report ------------------------------------------------------------------------------


def _n(v: float) -> str:
    return f"{v:,.0f}".replace(",", " ")


def report(r: Result) -> str:
    cfg = r.config
    build = "GIL" if r.gil else "free-threaded"
    where = "in memory (AppTransport)" if cfg["in_memory"] else "local Stario server, TLS, HTTP/2"
    lines = [
        f"### Soak: {_n(r.calls)} calls, Python {r.python} ({build}), {cfg['shape']} shape",
        "",
        f"{cfg['concurrency']} calls in flight, {where}, max_retries {cfg['max_retries']}, "
        f"stall_timeout {cfg['stall_timeout']} s.",
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Calls | {_n(r.calls)} |",
        f"| Duration | {r.seconds:.1f} s |",
        f"| Calls/s | {_n(r.calls / r.seconds)} |",
        f"| Attempts (retries) | {_n(r.attempts)} ({_n(r.retries)}) |",
        f"| Unexpected outcomes | {r.unexpected} |",
        f"| Hangs | {r.hangs} |",
        f"| RSS before the provider | {r.rss_before_mb:.1f} MB |",
        f"| RSS at 0% / 10% / 50% / 100% | {r.rss_at(0):.1f} / {r.rss_at(0.1):.1f} / "
        f"{r.rss_at(0.5):.1f} / {r.rss_at(1.0):.1f} MB |",
        f"| RSS growth, 10% to 100% | {r.growth_mb:+.2f} MB |",
        f"| RSS slope after 20% | {r.slope_mb:+.3f} MB per 10 000 calls |",
        f"| Peak RSS | {r.rss_peak_mb:.1f} MB |",
        f"| gc objects at 10% / 100% / after collect | {_gc_at(r, 0.1)} / {_gc_at(r, 1.0)} / "
        f"{r.gc_after_collect} |",
        f"| Open fds: before / warm / end / after aclose | {r.fds_before} / {r.fds_warm} / "
        f"{r.fds_end} / {r.fds_closed} |",
        f"| Tasks: end / after aclose | {r.tasks_end} / {r.tasks_closed} |",
        f"| max_concurrency permits lost | {r.permits_lost} |",
        "",
        "| Kind | Calls | Outcomes (all as planned unless marked unexpected) |",
        "| --- | --- | --- |",
    ]
    for kind, c in r.counts.items():
        total = sum(c.values())
        if not total:
            continue
        parts = ", ".join(f"{label} {_n(n)}" for label, n in sorted(c.items(), key=lambda x: -x[1]))
        lines.append(f"| {KIND_NAMES[kind]} | {_n(total)} | {parts} |")
    total = Counter[str]()
    for c in r.counts.values():
        total.update(c)
    parts = ", ".join(f"{label} {_n(n)}" for label, n in sorted(total.items(), key=lambda x: -x[1]))
    lines.append(f"| **all kinds** | {_n(sum(total.values()))} | {parts} |")
    lines.append("")
    lines.append("PASS" if r.ok else "FAIL: " + "; ".join(r.problems))
    if r.failures:
        lines.append("")
        lines.extend(f"- {f}" for f in r.failures)
    return "\n".join(lines)


def _gc_at(r: Result, fraction: float) -> int:
    target = fraction * r.calls
    return min(r.samples, key=lambda s: abs(s[0] - target))[3]


KIND_NAMES = {
    "whole": "whole reply",
    "stream": "stream read to the end",
    "early": "stream left early, vendor done",
    "leave": "stream left early, vendor sending",
    "drop": "stream reset mid-way",
    "cut": "stream cut before the end",
    "cancel": "cancelled by the caller",
    "bad": "400 (not retried)",
    "timeout": "call timeout",
    "stall": "stall_timeout",
}


# -- the harness ------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve_and_run(cfg: Config) -> Result:
    if cfg.in_memory:
        return asyncio.run(run(cfg))
    with tempfile.TemporaryDirectory() as tmp:
        cert, key = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
             "-keyout", str(key), "-out", str(cert), "-subj", "/CN=localhost",
             "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"],
            check=True, capture_output=True,
        )  # fmt: skip
        port = free_port()
        env = dict(
            os.environ, STARIO_HOST="127.0.0.1", STARIO_PORT=str(port), STARIO_TRACER="noop",
            STARIO_THREADS="1", STARIO_SSL_CERTFILE=str(cert), STARIO_SSL_KEYFILE=str(key),
            STARIO_COMPRESS_GZIP_LEVEL="-1", STARIO_COMPRESS_ZSTD_LEVEL="-1",
            STARIO_COMPRESS_BROTLI_LEVEL="-1",
        )  # fmt: skip
        server = subprocess.Popen(
            [sys.executable, str(HERE / "soak_server.py")],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("the soak server did not start")
            return asyncio.run(run(cfg, base_url=f"https://127.0.0.1:{port}", cafile=str(cert)))
        finally:
            server.terminate()
            server.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = Config()
    parser.add_argument("--calls", type=int, default=defaults.calls)
    parser.add_argument("--concurrency", type=int, default=defaults.concurrency)
    parser.add_argument("--shape", choices=["anthropic", "chat"], default=defaults.shape)
    parser.add_argument("--in-memory", action="store_true")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--max-growth-mb", type=float, default=defaults.max_growth_mb)
    parser.add_argument("--max-slope-mb", type=float, default=defaults.max_slope_mb)
    parser.add_argument("--json", type=Path, help="write the full result (samples included) here")
    args = parser.parse_args()
    cfg = Config(
        calls=args.calls,
        concurrency=args.concurrency,
        shape=args.shape,
        in_memory=args.in_memory,
        seed=args.seed,
        max_growth_mb=args.max_growth_mb,
        max_slope_mb=args.max_slope_mb,
    )
    from importlib.metadata import version

    import stario

    print(
        f"stario {stario.__version__}, stario-aiwire {version('stario-aiwire')}, "
        f"Python {sys.version.split()[0]} {'GIL' if sys._is_gil_enabled() else 'free-threaded'}, "
        f"{platform.machine()} {platform.system()}",
        file=sys.stderr,
    )
    result = serve_and_run(cfg)
    print(report(result))
    if args.json:
        data = asdict(result)
        data["retries"] = result.retries
        args.json.write_text(json.dumps(data, indent=1))
    sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))  # `benchmarks.soak_server` for --in-memory
    main()
