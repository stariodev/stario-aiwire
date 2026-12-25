"""`fallback(a, b, ...)`: the calls of a `Model`, tried on each model in order.

```python
model = fallback(
    connect("anthropic:claude-opus-5-5"),
    connect("openai:gpt-5.2"),
)
reply = await model.generate("...")  # OpenAI answers when Anthropic is overloaded
```

The next model gets the call when one fails before an answer with an error
worth another vendor: a failed connect, a deadline, or a status that a retry
would take (408, 409, 429, 5xx, 529). Each provider's own retries run first.
Any other error (a bad request, a refusal, a parse error) is raised at once:
another model would fail the same way. `when=` changes the rule.

A stream falls back only while it opens; once text arrives, it is that
model's. Conversation parts made by one vendor reach another as each
adapter converts them (vendor blocks of another vendor are left out).
"""

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Unpack, overload

from stario.http.client import ConnectError

from stario_aiwire._errors import APIError, AuthenticationError, BadRequestError
from stario_aiwire._parts import Prompt
from stario_aiwire._provider import (
    RETRY_STATUSES,
    CallOptions,
    Model,
    Options,
    Stream,
    check_options,
    run_loop,
)
from stario_aiwire._request import Request
from stario_aiwire._results import Reply, Run
from stario_aiwire._tools import Tool, ToolErrorHook, ToolLike, as_tools

type FallbackHook = Callable[[Model, BaseException], Awaitable[None] | None]


def worth_another(exc: BaseException) -> bool:
    """The default rule: a connect failure, a deadline, or a retryable status."""
    if isinstance(exc, APIError):
        if exc.status is not None:
            return exc.status in RETRY_STATUSES
        return not isinstance(exc, (BadRequestError, AuthenticationError))
    return isinstance(exc, (ConnectError, TimeoutError))


@dataclass(slots=True, frozen=True)
class Fallback:
    """Models tried in order. Build one with `fallback(...)`.

    - `when(exc)`: True when the next model should get the call.
    - `on_fallback(model, exc)`: called when `model` failed and the next one
      gets the call (log it, count it). Sync or async.
    """

    models: tuple[Model, ...]
    when: Callable[[BaseException], bool] = worth_another
    on_fallback: FallbackHook | None = None

    @overload
    async def generate[T](
        self, prompt: Prompt, *, output: type[T], **options: Unpack[Options]
    ) -> Reply[T]: ...

    @overload
    async def generate(
        self, prompt: Prompt, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]: ...

    async def generate(
        self, prompt: Prompt, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]:
        """`Model.generate` on the first model that answers."""
        _no_request(prompt)
        check_options(options)
        last = self.models[-1]
        for model in self.models:
            try:
                return await model.generate(prompt, output=output, **options)
            except Exception as exc:
                if model is last or not self.when(exc):
                    raise
                await self._fell(model, exc)
        raise AssertionError("unreachable")

    async def extract[T](
        self, output: type[T], prompt: Prompt, *, retries: int = 0, **options: Unpack[Options]
    ) -> T:
        """`Model.extract` on the first model that answers."""
        _no_request(prompt)
        check_options(options)
        last = self.models[-1]
        for model in self.models:
            try:
                return await model.extract(output, prompt, retries=retries, **options)
            except Exception as exc:
                if model is last or not self.when(exc):
                    raise
                await self._fell(model, exc)
        raise AssertionError("unreachable")

    @overload
    def stream[T](
        self, prompt: Prompt, *, output: type[T], **options: Unpack[Options]
    ) -> FallbackStream[T]: ...

    @overload
    def stream(
        self, prompt: Prompt, *, output: Any = None, **options: Unpack[Options]
    ) -> FallbackStream[Any]: ...

    def stream(
        self, prompt: Prompt, *, output: Any = None, **options: Unpack[Options]
    ) -> FallbackStream[Any]:
        """`Model.stream` on the first model whose stream opens:
        `async with model.stream(...) as s:` gives that model's `Stream`."""
        _no_request(prompt)
        check_options(options)
        return FallbackStream(self, prompt, output, dict(options))

    @overload
    async def run[T](
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: type[T],
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[T]: ...

    @overload
    async def run(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: Any = None,
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[Any]: ...

    async def run(
        self,
        prompt: Prompt,
        *,
        tools: Sequence[ToolLike] | None = None,
        max_steps: int = 10,
        output: Any = None,
        on_step: Callable[[Reply[Any]], Awaitable[None] | None] | None = None,
        concurrency: int | None = None,
        on_tool_error: ToolErrorHook | None = None,
        **options: Unpack[CallOptions],
    ) -> Run[Any]:
        """`Model.run`, where each step falls back on its own.

        With `tools=None`, each model sends its own default `tools` (Claude its
        `web_search_20260209` dict, OpenAI its `web_search`), and the loop runs
        the functions of all of them. With `tools=[...]`, every model gets that list.
        """
        _no_request(prompt)
        check_options(options)
        first = self.models[0]
        forced = options.get("tool_choice", first.defaults.get("tool_choice"))
        send = tools is not None
        if tools is None:
            seen: dict[str, ToolLike] = {}
            for model in self.models:
                for t in as_tools(model.defaults.get("tools", ())):
                    if isinstance(t, Tool):
                        seen.setdefault(t.name, t)
            tools = list(seen.values())
        return await run_loop(
            self.generate, prompt, tools, max_steps, output, on_step, concurrency,
            on_tool_error, forced, options, send,
        )  # fmt: skip

    async def aclose(self) -> None:
        """Close the providers the models own (those made by `connect`)."""
        for model in self.models:
            await model.aclose()

    async def __aenter__(self) -> Fallback:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def _fell(self, model: Model, exc: BaseException) -> None:
        if self.on_fallback is not None:
            result = self.on_fallback(model, exc)
            if inspect.isawaitable(result):
                await result

    def __repr__(self) -> str:
        return f"Fallback({', '.join(repr(m) for m in self.models)})"


class FallbackStream[T = Any]:
    """Opens the first stream that opens; the block then holds that `Stream`."""

    __slots__ = ("_fallback", "_options", "_output", "_prompt", "_stream")

    def __init__(
        self, fallback: Fallback, prompt: Prompt, output: Any, options: dict[str, Any]
    ) -> None:
        self._fallback = fallback
        self._prompt = prompt
        self._output = output
        self._options = options
        self._stream: Stream[T] | None = None

    async def __aenter__(self) -> Stream[T]:
        fb = self._fallback
        last = fb.models[-1]
        for model in fb.models:
            stream = model.stream(self._prompt, output=self._output, **self._options)
            try:
                await stream.__aenter__()
            except Exception as exc:
                if model is last or not fb.when(exc):
                    raise
                await fb._fell(model, exc)
                continue
            self._stream = stream
            return stream
        raise AssertionError("unreachable")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._stream is not None:
            await self._stream.__aexit__(exc_type, exc, tb)


def fallback(
    *models: Model,
    when: Callable[[BaseException], bool] = worth_another,
    on_fallback: FallbackHook | None = None,
) -> Fallback:
    """Models tried in order, for a call any one of them can answer.

    `fallback(*models: Model, when=worth_another, on_fallback=None) -> Fallback`

    - Takes one or more `Model`s (`provider.model(...)` or `connect(...)`),
      tried in the order given. No models raises `ValueError`.
    - Returns a `Fallback` with the calls of a `Model`: `generate`,
      `extract`, `stream` (an `async with` that gives the first model's
      `Stream` that opens), `run` (each tool step falls back on its own),
      and `aclose` (also `async with`). It takes a prompt, never a `Request`.
    - The next model gets the call when one fails before an answer with a
      failed connect (`ConnectError`), a deadline (`TimeoutError`), or an
      `APIError` with status 408, 409, 429, 500, 502, 503, 504, 529 or no
      status (an error inside a stream). Any other error (a bad request, a
      refusal, an `OutputError`) is raised at once; the last model's error
      is raised as it is. `when(exc)` replaces the rule.
    - Each provider's own retries (`max_retries`, `retry-after`) run first:
      a model is left only after its provider gave up.
    - `on_fallback(model, exc)` hears each model that was left (sync or async).
    - A stream falls back only while it opens; once it opened, it is that model's.
    """
    if not models:
        raise ValueError("fallback needs at least one model")
    return Fallback(tuple(models), when, on_fallback)


def _no_request(prompt: Any) -> None:
    if isinstance(prompt, Request):
        raise TypeError("a Request is built for one vendor: give fallback a prompt, not a Request")
