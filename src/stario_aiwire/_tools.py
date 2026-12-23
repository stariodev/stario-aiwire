"""Tools: Python functions the model can call.

```python
@tool
async def weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    \"\"\"The weather now in a city.

    Args:
        city: The city name, in English.
    \"\"\"
```

The name is the function's name, the description is the docstring's first
paragraph, and each parameter's description comes from an `Args:` line or
from `Annotated[str, "..."]`. A parameter may be any type `_schema`
supports, so a dataclass argument arrives as that dataclass.
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, overload

from stario.json import dumps as json_dumps

from stario_aiwire._errors import OutputError
from stario_aiwire._parts import Image, Message, ToolCall, ToolResult
from stario_aiwire._schema import Loader, schema_of

_ARG_LINE = re.compile(r"^\s*\*{0,2}(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
_SECTION = re.compile(r"^\s*(Args|Arguments|Parameters|Params)\s*:\s*$", re.IGNORECASE)
_OTHER_SECTION = re.compile(r"^\s*(Returns?|Raises|Yields|Examples?|Notes?)\s*:\s*$", re.IGNORECASE)


@dataclass(slots=True, eq=False)
class Tool:
    """A tool the model may call. Build one with `@tool`, or by hand.

    `parameters` is the JSON Schema of the arguments object. `fn` takes the
    arguments as keywords; it may be sync or async. `strict` asks vendors
    that support it to guarantee arguments that match the schema (all
    parameters are then required in the schema).
    """

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] | None = None
    strict: bool = False
    _loaders: dict[str, Loader] = field(default_factory=dict, repr=False)

    async def run(self, call: ToolCall, *, on_error: ToolErrorHook | None = None) -> ToolResult:
        """Run the tool for `call`. A failure becomes an error result, never an
        exception: `"<ExceptionName>: <message>"`, or what `on_error(call, exc)`
        returns (hide internal details from the model with it)."""
        if self.fn is None:
            return ToolResult(call.id, f"tool {self.name} has no function", True, self.name)
        if call.invalid is not None:
            return ToolResult(
                call.id,
                f"the arguments were not valid JSON (cut off?): {call.invalid[:200]}",
                True,
                self.name,
            )
        try:
            kwargs = self._arguments(call.arguments)
            value = self.fn(**kwargs)
            if inspect.isawaitable(value):
                value = await value
            content = _content(value)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}" if on_error is None else on_error(call, exc)
            return ToolResult(call.id, text, True, self.name)
        return ToolResult(call.id, content, False, self.name)

    def _arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self._loaders:
            return dict(arguments)
        out: dict[str, Any] = {}
        for name, value in arguments.items():
            load = self._loaders.get(name)
            if load is None:
                raise OutputError(f"unknown argument {name!r}")
            out[name] = load(value)
        return out


def _content(value: Any) -> str | tuple[str | Image, ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, Image):
        return (value,)
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(v, (str, Image)) for v in value)
    ):
        return tuple(value)
    if is_dataclass(value) and not isinstance(value, type):
        return json_dumps(asdict(value))
    return json_dumps(value)


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *, name: str | None = None, description: str | None = None, strict: bool = False
) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Make a `Tool` from a function: `@tool` or `@tool(strict=True)`.

    Bound methods work too: `tool(shop.find_product)` exposes the method
    without `self`, so a tool can reach the app's state.
    """

    def make(f: Callable[..., Any]) -> Tool:
        return _from_function(f, name=name, description=description, strict=strict)

    return make(fn) if fn is not None else make


def _from_function(
    fn: Callable[..., Any], *, name: str | None, description: str | None, strict: bool
) -> Tool:
    from stario_aiwire._schema import loader_of

    signature = inspect.signature(fn)
    try:
        hints = _hints(fn)
    except Exception as exc:  # a forward reference that does not resolve
        raise TypeError(f"tool {fn.__name__}: cannot read its type hints: {exc}") from exc
    summary, arg_docs = _parse_doc(inspect.getdoc(fn) or "")
    properties: dict[str, Any] = {}
    required: list[str] = []
    loaders: dict[str, Loader] = {}
    for pname, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise TypeError(f"tool {fn.__name__}: *args and **kwargs cannot be described")
        if pname not in hints:
            raise TypeError(f"tool {fn.__name__}: parameter {pname!r} needs a type hint")
        hint = hints[pname]
        prop = dict(schema_of(hint, strict=strict))
        if pname in arg_docs and "description" not in prop:
            prop["description"] = arg_docs[pname]
        properties[pname] = prop
        if strict or param.default is inspect.Parameter.empty:
            required.append(pname)
        loaders[pname] = loader_of(hint)
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
    return Tool(
        name=name or fn.__name__,
        description=description if description is not None else summary,
        parameters=parameters,
        fn=fn,
        strict=strict,
        _loaders=loaders,
    )


def _hints(fn: Callable[..., Any]) -> dict[str, Any]:
    from typing import get_type_hints

    target = fn.__func__ if inspect.ismethod(fn) else fn  # type: ignore[attr-defined]
    hints = get_type_hints(target, include_extras=True)
    hints.pop("return", None)
    return hints


def _parse_doc(doc: str) -> tuple[str, dict[str, str]]:
    """The first paragraph, and `name: text` lines from an Args section."""
    lines = doc.splitlines()
    summary_lines: list[str] = []
    i = 0
    while (
        i < len(lines)
        and lines[i].strip()
        and not _SECTION.match(lines[i])
        and not _OTHER_SECTION.match(lines[i])
    ):
        summary_lines.append(lines[i].strip())
        i += 1
    args: dict[str, str] = {}
    in_args = False
    current: str | None = None
    arg_indent = -1  # the indent of the first argument line; deeper lines continue it
    for line in lines[i:]:
        if _SECTION.match(line):
            in_args, current, arg_indent = True, None, -1
            continue
        if _OTHER_SECTION.match(line):
            in_args, current = False, None
            continue
        if not in_args or not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        match = _ARG_LINE.match(line)
        if match and (arg_indent < 0 or indent <= arg_indent):
            arg_indent = indent
            current = match.group(1)
            args[current] = match.group(2).strip()
        elif current:
            args[current] = f"{args[current]} {line.strip()}".strip()
    return " ".join(summary_lines), args


def as_tools(
    tools: Iterable[Tool | Callable[..., Any] | dict[str, Any]],
) -> list[Tool | dict[str, Any]]:
    """Plain functions become tools; a dict is a vendor tool definition, sent as is."""
    out: list[Tool | dict[str, Any]] = []
    for t in tools:
        if isinstance(t, (Tool, dict)):
            out.append(t)
        elif callable(t):
            out.append(tool(t))
        else:
            raise TypeError(f"not a tool: {t!r}")
    return out


async def call_tools(
    calls: Sequence[ToolCall],
    tools: Iterable[Tool | Callable[..., Any] | dict[str, Any]],
    *,
    concurrency: int | None = None,
    on_error: ToolErrorHook | None = None,
) -> Message:
    """Run every call (at once, or at most `concurrency` at a time) and return
    the user message with all the results, in the order of the calls.

    A call to an unknown tool, or one that raises, becomes an error result,
    so the model can correct itself. `on_error(call, exc)` returns the text
    the model sees for a tool that raised (default: the exception's name and message).
    """
    by_name = {t.name: t for t in as_tools(tools) if isinstance(t, Tool)}
    limit = asyncio.Semaphore(concurrency) if concurrency else None

    async def one(call: ToolCall) -> ToolResult:
        found = by_name.get(call.name)
        if found is None:
            return ToolResult(call.id, f"there is no tool named {call.name!r}", True, call.name)
        if limit is None:
            return await found.run(call, on_error=on_error)
        async with limit:
            return await found.run(call, on_error=on_error)

    if len(calls) == 1:
        results = [await one(calls[0])]
    else:
        results = await asyncio.gather(*(one(c) for c in calls))
    return Message("user", tuple(results))


type ToolLike = Tool | Callable[..., Any] | dict[str, Any]
type ToolErrorHook = Callable[[ToolCall, Exception], str]
type StepHook = Callable[[Any], Awaitable[None] | None]
