"""Sub-agents with back-and-forth sessions and live watching, on stario-aiwire.

Run it with no key (scripted vendors answer):

    uv run python examples/subagents.py

The pattern: every agent (main or child) is a saved conversation (`id ->
list[ai.Message]`), persisted with `ai.dumps` / `ai.loads`. Delegation tools
are plain bound methods wrapped with `ai.tool`:

- `spawn(prompt)` starts a child session in the background and returns its id.
- `send(session_id, message)` waits for any active turn on that child, appends
  a follow-up message, runs the next turn, and returns the reply.
- `wait(session_id)` waits for a background child and returns its reply.

A per-session `asyncio.Lock` serializes turns on the same `session_id`, and
completed or failed tasks are removed from `_tasks`. `on_step` (sync or async)
reports each child step live. A single `prices.Tally` tracks cost across parent
and child models together.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import stario_aiwire as ai
from stario_aiwire import prices
from stario_aiwire.testing import call, fake


@dataclass
class SubAgents:
    """Delegate work to child sessions persisted as `ai.dumps` JSON."""

    model: ai.Model
    tools: list[ai.Tool]
    parent_id: str = "main"
    on_update: Callable[[str, ai.Reply], Awaitable[None] | None] = lambda sid, reply: None
    saved: dict[str, str] = field(default_factory=dict)  # swap for one SQLite table
    parents: dict[str, str] = field(default_factory=dict)
    _tasks: dict[str, asyncio.Task[ai.Run]] = field(default_factory=dict, repr=False)
    _locks: dict[str, asyncio.Lock] = field(default_factory=dict, repr=False)
    _next: int = field(default=0, repr=False)

    def _new_id(self) -> str:
        self._next += 1
        sid = f"sub_{self._next}"
        self.parents[sid] = self.parent_id
        return sid

    def _lock_for(self, sid: str) -> asyncio.Lock:
        lock = self._locks.get(sid)
        if lock is None:
            lock = self._locks[sid] = asyncio.Lock()
        return lock

    async def _notify(self, sid: str, reply: ai.Reply) -> None:
        result = self.on_update(sid, reply)
        if inspect.isawaitable(result):
            await result

    async def _run_turn(self, sid: str, prompt: str) -> ai.Run:
        async with self._lock_for(sid):
            prior = ai.loads(self.saved[sid]) if sid in self.saved else []
            history = [*prior, ai.user(prompt)]
            run = await self.model.run(
                history,
                tools=self.tools,
                on_step=lambda reply: self._notify(sid, reply),
            )
            self.saved[sid] = ai.dumps(run.messages)
            return run

    async def spawn(self, prompt: str) -> str:
        """Start a sub-agent in the background and return its session id.

        Args:
            prompt: The task for the sub-agent.
        """
        sid = self._new_id()
        self._tasks[sid] = asyncio.create_task(self._run_turn(sid, prompt))
        return sid

    async def wait(self, session_id: str) -> str:
        """Wait for a running sub-agent to finish and return its latest reply.

        Args:
            session_id: The id returned by spawn.
        """
        task = self._tasks.pop(session_id, None)
        if task is None:
            raise ValueError(f"no active task for {session_id!r}")
        return (await task).text

    async def send(self, session_id: str, message: str) -> str:
        """Send a follow-up message to an existing sub-agent session and wait.

        Args:
            session_id: The child session id.
            message: The follow-up instruction or question.
        """
        task = self._tasks.pop(session_id, None)
        if task is not None:
            with contextlib.suppress(Exception):
                await task
        if session_id not in self.saved:
            raise ValueError(f"unknown session {session_id!r}")
        run = await self._run_turn(session_id, message)
        return run.text

    def as_tools(self) -> list[ai.Tool]:
        """Expose delegation methods as tools for the main agent."""
        return [ai.tool(self.spawn), ai.tool(self.send), ai.tool(self.wait)]


async def main() -> None:
    tally = prices.Tally()
    log: list[str] = []

    @ai.tool
    def lookup_price(item: str) -> str:
        """Return the unit price of an item."""
        return {"apple": "1.20 EUR", "bread": "2.50 EUR"}.get(item, "unknown")

    child_vendor = fake(
        call("lookup_price", item="apple"),
        "Apples cost 1.20 EUR each.",
        "Three apples cost 3.60 EUR.",
        on_usage=tally,
    )
    parent_vendor = fake(
        call("spawn", prompt="Find the price of apples."),
        call("wait", session_id="sub_1"),
        call("send", session_id="sub_1", message="What about three apples?"),
        "Three apples cost 3.60 EUR.",
        on_usage=tally,
    )

    async with child_vendor, parent_vendor:
        child = child_vendor.model("claude-haiku-5-5")
        parent = parent_vendor.model("claude-opus-5-5")
        agents = SubAgents(
            child,
            tools=[lookup_price],
            on_update=lambda sid, reply: log.append(f"{sid}: stop={reply.stop}"),
        )
        run = await parent.run("How much are three apples?", tools=agents.as_tools())
        print(run.text)
        print("child steps:", log)
        print("saved sessions:", sorted(agents.saved))
        print("tally:", tally)


if __name__ == "__main__":
    asyncio.run(main())
