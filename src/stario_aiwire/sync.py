"""Blocking calls, for scripts, notebooks, Django views and Celery tasks.

```python
from stario_aiwire import sync

model = sync.connect("anthropic:claude-opus-5-5")
print(model.generate("Name three moons of Jupiter.").text)
with model.stream("Write a haiku") as s:
    for text in s.text():
        print(text, end="")
model.close()
```

One event loop runs on a daemon thread for the process (a forked child
starts its own; build providers after the fork), and every call goes to it, so the async library is the only implementation: the
results, errors and options are the same. Several threads may call at
once. Do not call these from inside that loop (an `async def` running on
it): use the async API there.
"""

import asyncio
import os
import threading
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, Unpack, overload

from stario_aiwire._parts import Audio, Image, Prompt
from stario_aiwire._provider import CallOptions, Model, Options, Stream
from stario_aiwire._request import Request
from stario_aiwire._results import (
    Embeddings,
    Event,
    Images,
    Reply,
    Run,
    TextDelta,
    TokenCount,
    Transcript,
)
from stario_aiwire._tools import ToolErrorHook, ToolLike

if TYPE_CHECKING:
    from stario_aiwire._batches import Batch

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None


def _after_fork() -> None:
    # A child inherits the loop object but not its thread: start a new one on
    # first use. Providers built before the fork belong to the parent.
    global _loop, _thread, _lock
    _loop, _thread, _lock = None, None, threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def _get_loop() -> asyncio.AbstractEventLoop:
    global _loop, _thread
    with _lock:
        if _loop is None:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(target=loop.run_forever, name="stario-aiwire", daemon=True)
            thread.start()
            _loop, _thread = loop, thread
        return _loop


def call[T](work: Coroutine[Any, Any, T] | Callable[[], Awaitable[T]]) -> T:
    """Run a coroutine (or a function that makes one) on the library's loop
    and wait for its result. Build providers this way when they need a loop."""
    loop = _get_loop()
    if threading.current_thread() is _thread:
        raise RuntimeError("stario_aiwire.sync was called on its own loop; use the async API there")
    coro = work if asyncio.iscoroutine(work) else _make(work)  # type: ignore[arg-type]
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return future.result()
    except BaseException:
        future.cancel()  # Ctrl-C: stop the request, free its place, spend no more
        raise


async def _make[T](fn: Callable[[], Awaitable[T]]) -> T:
    return await fn()


async def _next(iterator: Any) -> Any:
    return await anext(iterator)


class SyncModel:
    """A `Model` with blocking methods. Each takes what the async one takes.

    `model` is the async `Model` itself (its `provider`, `name`, `defaults`).
    """

    __slots__ = ("model",)

    def __init__(self, model: Model) -> None:
        self.model = model

    @overload
    def generate[T](
        self, prompt: Prompt | Request, *, output: type[T], **options: Unpack[Options]
    ) -> Reply[T]: ...

    @overload
    def generate(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]: ...

    def generate(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> Reply[Any]:
        """`Model.generate`, blocking."""
        return call(self.model.generate(prompt, output=output, **options))

    def extract[T](
        self, output: type[T], prompt: Prompt, *, retries: int = 0, **options: Unpack[Options]
    ) -> T:
        """`Model.extract`, blocking."""
        return call(self.model.extract(output, prompt, retries=retries, **options))

    @overload
    def run[T](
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
    def run(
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

    def run(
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
        """`Model.run`, blocking. Tools may be sync or async functions; async
        ones run on the library's loop."""
        return call(
            self.model.run(
                prompt,
                tools=tools,
                max_steps=max_steps,
                output=output,
                on_step=on_step,
                concurrency=concurrency,
                on_tool_error=on_tool_error,
                **options,
            )
        )

    @overload
    def stream[T](
        self, prompt: Prompt | Request, *, output: type[T], **options: Unpack[Options]
    ) -> SyncStream[T]: ...

    @overload
    def stream(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> SyncStream[Any]: ...

    def stream(
        self, prompt: Prompt | Request, *, output: Any = None, **options: Unpack[Options]
    ) -> SyncStream[Any]:
        """`Model.stream`, blocking: `with model.stream(...) as s:`."""
        return SyncStream(self.model.stream(prompt, output=output, **options))

    def batch(
        self, prompts: Mapping[str, Prompt], *, output: Any = None, **options: Unpack[Options]
    ) -> "Batch":  # noqa: UP037 - lazy TYPE_CHECKING import
        """`Model.batch`, blocking."""
        return call(self.model.batch(prompts, output=output, **options))

    def count_tokens(self, prompt: Prompt, **options: Unpack[Options]) -> TokenCount:
        return call(self.model.count_tokens(prompt, **options))

    def embed(
        self,
        texts: Sequence[str],
        *,
        dimensions: int | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
        batch_size: int | None = None,
        concurrency: int | None = 4,
    ) -> Embeddings:
        return call(
            self.model.embed(
                texts,
                dimensions=dimensions,
                extra=extra,
                headers=headers,
                timeout=timeout,
                batch_size=batch_size,
                concurrency=concurrency,
            )
        )

    def image(
        self,
        prompt: str,
        *,
        images: Image | Sequence[Image] = (),
        mask: Image | None = None,
        size: str | None = None,
        aspect_ratio: str | None = None,
        quality: str | None = None,
        n: int | None = None,
        background: str | None = None,
        format: str | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Images:
        return call(
            self.model.image(
                prompt,
                images=images,
                mask=mask,
                size=size,
                aspect_ratio=aspect_ratio,
                quality=quality,
                n=n,
                background=background,
                format=format,
                extra=extra,
                headers=headers,
                timeout=timeout,
            )
        )

    def transcribe(
        self,
        audio: Audio,
        *,
        language: str | None = None,
        prompt: str | None = None,
        detailed: bool = False,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Transcript:
        return call(
            self.model.transcribe(
                audio,
                language=language,
                prompt=prompt,
                detailed=detailed,
                extra=extra,
                headers=headers,
                timeout=timeout,
            )
        )

    def speak(
        self,
        text: str,
        *,
        voice: str,
        format: str | None = None,
        instructions: str | None = None,
        speed: float | None = None,
        extra: dict[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: Any = ...,
    ) -> Audio:
        return call(
            self.model.speak(
                text,
                voice=voice,
                format=format,
                instructions=instructions,
                speed=speed,
                extra=extra,
                headers=headers,
                timeout=timeout,
            )
        )

    def request(
        self,
        prompt: Prompt,
        *,
        output: Any = None,
        stream: bool = False,
        **options: Unpack[Options],
    ) -> Request:
        """`Model.request` (no I/O)."""
        return self.model.request(prompt, output=output, stream=stream, **options)

    def with_options(self, **changes: Unpack[Options]) -> SyncModel:
        return SyncModel(self.model.with_options(**changes))

    def close(self) -> None:
        """Close the provider when this model owns it (`connect`)."""
        call(self.model.aclose())

    def __enter__(self) -> Self:
        if not self.model.owns_provider:
            raise TypeError(
                "this SyncModel does not own its Provider; "
                "use 'with sync.connect(\"vendor:model\"):' or close the Provider yourself"
            )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"SyncModel({self.model.provider.name}:{self.model.name})"


class SyncStream[T = Any]:
    """A `Stream` read with blocking calls; `reply` after the block, as async."""

    __slots__ = ("_events", "stream")

    def __init__(self, stream: Stream[T]) -> None:
        self.stream = stream
        self._events: Any = None

    def __enter__(self) -> Self:
        call(self.stream.__aenter__())
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        call(self.stream.__aexit__(exc_type, exc, tb))

    def __iter__(self) -> Iterator[Event]:
        if self._events is None:
            self._events = self.stream.__aiter__()
        events = self._events
        while True:
            try:
                yield call(_next(events))
            except StopAsyncIteration:
                return

    def text(self) -> Iterator[str]:
        """The answer's text as it arrives."""
        for event in self:
            if type(event) is TextDelta:
                yield event.text

    def final(self) -> Reply[T]:
        """Read what is left and return the whole reply."""
        for _ in self:
            pass
        return self.reply

    @property
    def reply(self) -> Reply[T]:
        return self.stream.reply

    @property
    def response(self) -> Any:
        return self.stream.response


def wrap(model: Model) -> SyncModel:
    """Blocking methods on a model you built."""
    return SyncModel(model)


def connect(
    spec: str, *, settings: Mapping[str, Any] | None = None, **defaults: Unpack[Options]
) -> SyncModel:
    """`stario_aiwire.connect`, blocking: the provider is built on the library's loop.

    `settings` are the keyword arguments of the vendor's provider function,
    passed as they are: connection settings (`timeout`, `on_usage`, ...) and
    the function's own (`api_key`, `host`, `api`, `region`, ...):

    ```python
    model = sync.connect(
        "databricks:system.ai.claude-opus-5-5",
        settings={"host": "https://adb-1.azuredatabricks.net", "api": "anthropic"},
        max_tokens=1000,
    )
    ```
    """
    from stario_aiwire._providers import connect as connect_async

    async def build() -> Model:
        return connect_async(spec, settings=settings, **defaults)

    return SyncModel(call(build))
