"""A short soak (benchmarks/soak.py): thousands of calls against a hostile vendor.

It runs in memory, through Stario's `AppTransport`, so it needs no server or
certificate. Memory is judged by the full soak over TLS (docs/soak.md); here
the checks are outcomes, hangs, tasks, semaphore permits and fds.
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc

from benchmarks import soak
from benchmarks.soak_server import build_app
from stario.http.client import AppTransport

import stario_aiwire as ai

SHORT = soak.Config(
    calls=3000,
    in_memory=True,
    check_memory=False,
    progress=False,
    stall_timeout=0.3,
    stall_for=0.8,
    call_timeout=0.2,
    slow_for=0.6,
    trickle=0.02,
    cancel_after=0.03,
    storm_every=1.0,
    storm_for=0.4,
    reset_rate=100.0,  # no reset guard in memory
    hang_after=20.0,
)


async def test_short_soak_has_only_planned_outcomes() -> None:
    r = await soak.run(SHORT)
    assert r.calls == SHORT.calls
    assert r.unexpected == 0, r.failures
    assert r.hangs == 0
    assert r.tasks_closed == 0
    assert r.permits_lost == 0
    assert r.fds_closed <= r.fds_before + 1  # one lazily opened handle is fine
    assert r.retries > 0
    ran = {kind for kind, outcomes in r.counts.items() if sum(outcomes.values())}
    assert ran == set(soak.KIND_NAMES)


async def test_short_soak_openai_chat_shape() -> None:
    cfg = dataclasses.replace(SHORT, calls=1000, shape="chat")
    r = await soak.run(cfg)
    assert r.unexpected == 0, r.failures
    assert r.hangs == 0
    assert r.tasks_closed == 0
    assert r.permits_lost == 0


def _streams_alive() -> int:
    return sum(type(o) is ai.Stream for o in gc.get_objects())


async def test_a_stream_left_early_is_freed_without_the_cyclic_gc() -> None:
    # A `break` used to leave the reader suspended, its frame holding the
    # stream: a cycle that kept the response's buffers until a full collection.
    transport = AppTransport(build_app(), http2=True)
    provider = ai.anthropic("k", base_url="https://soak.test", transport=transport)
    model = provider.model("claude-opus-5-5", max_tokens=100)
    gc.collect()
    before = _streams_alive()
    gc.disable()
    try:
        for _ in range(20):
            async with model.stream("hi", headers={"x-soak-body": "stream:200"}) as s:
                async for _text in s.text():
                    break
            assert s.reply.stop == "cancelled"
            async with model.stream("hi", headers={"x-soak-body": "stream:200"}) as s:
                async for _event in s:
                    break
            del s
        # The loop closes a generator left by `break` in a task it schedules: let it run.
        for _ in range(50):
            await asyncio.sleep(0.01)
            if _streams_alive() == before:
                break
        assert _streams_alive() == before
    finally:
        gc.enable()
        await provider.aclose()
        await transport.aclose()


async def test_a_stream_that_fails_to_open_leaves_no_cycle() -> None:
    # The error used to sit in a local of `__aenter__`, whose frame its
    # traceback holds: a cycle per failed open (a 429 storm made thousands).
    transport = AppTransport(build_app(), http2=True)
    provider = ai.anthropic("k", base_url="https://soak.test", transport=transport, max_retries=0)
    model = provider.model("claude-opus-5-5", max_tokens=100)
    gc.collect()
    before = _streams_alive()
    gc.disable()
    try:
        for plan in ("400", "429", "503") * 5:
            try:
                async with model.stream("hi", headers={"x-soak-plan": plan}):
                    raise AssertionError("the stream opened")
            except ai.APIError:
                pass
        for _ in range(50):
            await asyncio.sleep(0.01)
            if _streams_alive() == before:
                break
        assert _streams_alive() == before
    finally:
        gc.enable()
        await provider.aclose()
        await transport.aclose()
