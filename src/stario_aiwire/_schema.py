"""JSON Schema from Python types, and JSON back into those types.

Structured output and tool arguments both need a schema the vendors accept
in strict mode (every property required, no extra properties) and a way to
turn the model's JSON into the value the code asked for. This module does
both without pydantic: dataclasses, TypedDicts, NamedTuples, `Literal`,
`Enum`, unions, lists, tuples and `Annotated[T, "description"]`.

A plain `dict` is a JSON Schema as is, and the output is then the parsed
JSON. A pydantic model (anything with `model_json_schema` and
`model_validate`, found by duck typing: pydantic is never imported) gives
its own schema, made strict (every property required, no extra
properties, no defaults), and `model_validate` loads the answer.

Both directions are compiled once per type and cached.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import functools
import reprlib
import types
import typing
from collections.abc import Callable
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from stario_aiwire._errors import OutputError

type Schema = dict[str, Any]
type Loader = Callable[[Any], Any]

_NoneType = type(None)


def schema_of(tp: Any, *, strict: bool = True) -> Schema:
    """The JSON Schema for `tp`. A `dict` is taken as a schema already."""
    if isinstance(tp, dict):
        return tp
    if _is_pydantic(tp):
        schema = tp.model_json_schema()
        return _strict(schema) if strict else schema
    return _schema(tp, strict)


def _is_pydantic(tp: Any) -> bool:
    return (
        isinstance(tp, type) and hasattr(tp, "model_json_schema") and hasattr(tp, "model_validate")
    )


def _strict(node: Any) -> Any:
    """Strict mode's rules on a schema someone else wrote: every object lists
    all its properties as required and allows no others; defaults go."""
    if isinstance(node, list):
        return [_strict(v) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _strict(v) for name, v in value.items()}  # names, not keywords
        elif key != "default":
            out[key] = _strict(value)
    if out.get("type") == "object" and isinstance(out.get("properties"), dict):
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


def output_schema_of(tp: Any) -> Schema:
    """The schema for structured output: strict mode wants an object at the root."""
    schema = schema_of(tp)
    if not isinstance(tp, dict) and schema.get("type") != "object":
        raise TypeError(
            f"output={tp!r}: structured output must be an object; wrap it in a "
            "dataclass or TypedDict (e.g. a dataclass with an `items: list[...]` field)"
        )
    return schema


def loader_of(tp: Any) -> Loader:
    """A function that turns parsed JSON into a `tp` value, or raises `OutputError`."""
    if isinstance(tp, dict):
        return _identity
    if _is_pydantic(tp):
        return tp.model_validate  # its ValidationError is a ValueError: an OutputError then
    return _loader(tp)


def name_of(tp: Any) -> str:
    """A name for the schema (OpenAI asks for one): letters, digits, `_`, `-`."""
    name = getattr(tp, "__name__", None) or "output"
    cleaned = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)
    return cleaned[:64] or "output"


def _identity(value: Any) -> Any:
    return value


# -- schema ----------------------------------------------------------------------


@functools.cache
def _schema(tp: Any, strict: bool) -> Schema:
    return _build(tp, strict, ())


_WRAPPERS = frozenset(
    {typing.NotRequired, typing.Required, typing.ReadOnly}
    if hasattr(typing, "ReadOnly")
    else {typing.NotRequired, typing.Required}
)


def _unwrap(tp: Any) -> Any:
    """`NotRequired[T]`, `Required[T]`, `ReadOnly[T]` (TypedDict keys) -> T."""
    while get_origin(tp) in _WRAPPERS:
        tp = get_args(tp)[0]
    return tp


def _build(tp: Any, strict: bool, seen: tuple[Any, ...]) -> Schema:
    tp = _unwrap(tp)
    origin = get_origin(tp)
    if origin is typing.Annotated:
        inner, *meta = get_args(tp)
        out = dict(_build(inner, strict, seen))
        for m in meta:
            if isinstance(m, str):
                out["description"] = m
        return out
    if tp is str:
        return {"type": "string"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp is None or tp is _NoneType:
        return {"type": "null"}
    if tp is datetime.datetime:
        return {"type": "string", "format": "date-time"}
    if tp is datetime.date:
        return {"type": "string", "format": "date"}
    if tp is Any:
        raise TypeError("Any has no schema: name the type the model should return")
    if origin is Literal:
        return _enum(list(get_args(tp)))
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return _enum([m.value for m in tp])
    if origin is Union or origin is types.UnionType:
        options = [_build(a, strict, seen) for a in get_args(tp)]
        return {"anyOf": options}
    if origin in (list, set, frozenset) or tp in (list, set, frozenset):
        args = get_args(tp)
        if not args:
            raise TypeError(f"{tp!r}: name the item type, as in list[str]")
        return {"type": "array", "items": _build(args[0], strict, seen)}
    if origin is tuple:
        args = get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": _build(args[0], strict, seen)}
        raise TypeError(f"{tp!r}: fixed-size tuples have no strict schema; use a dataclass")
    if origin is dict or tp is dict:
        raise TypeError(
            f"{tp!r}: an object with free keys has no strict schema; use a dataclass, "
            "a TypedDict, or a list of key-value dataclasses"
        )
    if isinstance(tp, type) and (
        dataclasses.is_dataclass(tp) or _is_typeddict(tp) or _is_namedtuple(tp)
    ):
        if tp in seen:
            raise TypeError(f"{tp.__name__} refers to itself: recursive schemas are not supported")
        return _object(tp, strict, (*seen, tp))
    raise TypeError(f"no JSON schema for {tp!r}")


_JSON_TYPES = {str: "string", bool: "boolean", int: "integer", float: "number"}


def _enum(values: list[Any]) -> Schema:
    """`enum`, with `type` when every value has the same JSON type (strict mode asks)."""
    kinds = {type(v) for v in values}
    if len(kinds) == 1 and (kind := _JSON_TYPES.get(kinds.pop())):
        return {"type": kind, "enum": values}
    return {"enum": values}


def _object(tp: type, strict: bool, seen: tuple[Any, ...]) -> Schema:
    hints = get_type_hints(tp, include_extras=True)
    fields = _fields(tp, hints)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, (hint, has_default) in fields.items():
        properties[name] = _build(hint, strict, seen)
        if strict or not has_default:
            required.append(name)
    out: Schema = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
    doc = _own_doc(tp)
    if doc:
        out["description"] = doc
    return out


def _fields(tp: type, hints: dict[str, Any]) -> dict[str, tuple[Any, bool]]:
    """Field name -> (type, has a default)."""
    if dataclasses.is_dataclass(tp):
        return {
            f.name: (
                hints[f.name],
                f.default is not dataclasses.MISSING
                or f.default_factory is not dataclasses.MISSING,
            )
            for f in dataclasses.fields(tp)
            if f.init
        }
    if _is_namedtuple(tp):
        defaults = getattr(tp, "_field_defaults", {})
        return {name: (hints[name], name in defaults) for name in tp._fields}  # type: ignore[attr-defined]
    # `__optional_keys__` misses `NotRequired` written as a string (postponed
    # annotations), so the resolved hint decides too.
    optional = getattr(tp, "__optional_keys__", frozenset())
    out: dict[str, tuple[Any, bool]] = {}
    for name, hint in hints.items():
        origin = get_origin(hint)
        if origin is typing.ReadOnly if hasattr(typing, "ReadOnly") else False:
            hint = get_args(hint)[0]
            origin = get_origin(hint)
        is_optional = (name in optional or origin is typing.NotRequired) and (
            origin is not typing.Required
        )
        out[name] = (hint, is_optional)
    return out


def _own_doc(tp: type) -> str:
    doc = tp.__doc__ or ""
    # A dataclass without a docstring gets a generated signature as __doc__.
    if dataclasses.is_dataclass(tp) and doc.startswith(tp.__name__ + "("):
        return ""
    if _is_namedtuple(tp) and doc.startswith(tp.__name__ + "("):
        return ""
    return " ".join(doc.split())


def _is_typeddict(tp: type) -> bool:
    return isinstance(tp, type) and issubclass(tp, dict) and hasattr(tp, "__required_keys__")


def _is_namedtuple(tp: type) -> bool:
    return isinstance(tp, type) and issubclass(tp, tuple) and hasattr(tp, "_fields")


# -- loading -----------------------------------------------------------------------


@functools.cache
def _loader(tp: Any) -> Loader:
    return _compile(tp, ())


# Shows a bad value in an error: a few levels and items, so a hostile answer
# nested thousands deep cannot overflow the stack while the error is built.
_SHORT = reprlib.Repr(maxlevel=3, maxlist=4, maxdict=4, maxstring=40, maxother=40)


def _fail(path: str, expected: str, value: Any) -> OutputError:
    shown = _SHORT.repr(value)
    if len(shown) > 60:
        shown = shown[:57] + "..."
    return OutputError(f"{path or 'output'}: expected {expected}, got {shown}")


def _compile(tp: Any, seen: tuple[Any, ...], path: str = "") -> Loader:
    tp = _unwrap(tp)
    origin = get_origin(tp)
    if origin is typing.Annotated:
        return _compile(get_args(tp)[0], seen, path)
    if tp is str:
        return _exact(str, "a string", path)
    if tp is bool:
        return _exact(bool, "a boolean", path)
    if tp is int:

        def load_int(v: Any) -> int:
            if type(v) is int:
                return v
            if type(v) is float and v.is_integer():
                return int(v)
            raise _fail(path, "an integer", v)

        return load_int
    if tp is float:

        def load_float(v: Any) -> float:
            if type(v) is float:
                return v
            if type(v) is int:
                return float(v)
            raise _fail(path, "a number", v)

        return load_float
    if tp is None or tp is _NoneType:

        def load_none(v: Any) -> None:
            if v is not None:
                raise _fail(path, "null", v)

        return load_none
    if tp is datetime.datetime or tp is datetime.date:
        kind = tp

        def load_time(v: Any) -> Any:
            if type(v) is not str:
                raise _fail(path, f"an ISO {kind.__name__}", v)
            try:
                return kind.fromisoformat(v)
            except ValueError:
                raise _fail(path, f"an ISO {kind.__name__}", v) from None

        return load_time
    if origin is Literal:
        allowed = get_args(tp)

        def load_literal(v: Any) -> Any:
            for a in allowed:
                if v == a and type(v) is type(a):
                    return a
            raise _fail(path, f"one of {list(allowed)}", v)

        return load_literal
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        enum_type = tp

        def load_enum(v: Any) -> Any:
            try:
                return enum_type(v)
            except ValueError:
                raise _fail(path, f"one of {[m.value for m in enum_type]}", v) from None

        return load_enum
    if origin is Union or origin is types.UnionType:
        options = [_compile(a, seen, path) for a in get_args(tp)]

        def load_union(v: Any) -> Any:
            for load in options:
                try:
                    return load(v)
                except OutputError:
                    continue
            raise _fail(path, f"a value of {tp!r}", v)

        return load_union
    if tp in (list, set, frozenset, tuple) or (
        origin in (list, set, frozenset, tuple) and not get_args(tp)
    ):
        raise TypeError(f"{tp!r}: name the item type, as in list[str]")
    if origin in (list, set, frozenset, tuple):
        container = origin
        item = _compile(get_args(tp)[0], seen, path + "[]")

        def load_list(v: Any) -> Any:
            if type(v) is not list:
                raise _fail(path, "an array", v)
            items = [item(x) for x in v]
            return items if container is list else container(items)

        return load_list
    if isinstance(tp, type) and (
        dataclasses.is_dataclass(tp) or _is_typeddict(tp) or _is_namedtuple(tp)
    ):
        if tp in seen:
            raise TypeError(f"{tp.__name__} refers to itself: recursive types are not supported")
        return _compile_object(tp, (*seen, tp), path)
    raise TypeError(f"cannot load JSON into {tp!r}")


def _exact(kind: type, expected: str, path: str) -> Loader:
    def load(v: Any) -> Any:
        if type(v) is not kind:
            raise _fail(path, expected, v)
        return v

    return load


def _compile_object(tp: type, seen: tuple[Any, ...], path: str) -> Loader:
    hints = get_type_hints(tp, include_extras=True)
    fields = _fields(tp, hints)
    loaders = {
        name: (_compile(hint, seen, f"{path}.{name}" if path else name), has_default)
        for name, (hint, has_default) in fields.items()
    }
    is_dict = _is_typeddict(tp)
    label = tp.__name__

    def load_object(v: Any) -> Any:
        if type(v) is not dict:
            raise _fail(path, f"an object for {label}", v)
        kwargs: dict[str, Any] = {}
        for name, (load, has_default) in loaders.items():
            if name in v:
                kwargs[name] = load(v[name])
            elif not has_default:
                raise OutputError(f"{path + '.' if path else ''}{name}: missing")
        return kwargs if is_dict else tp(**kwargs)

    return load_object
