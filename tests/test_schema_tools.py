"""Schemas and tools."""

from __future__ import annotations

import asyncio
import datetime
import enum
from dataclasses import dataclass, field
from typing import Annotated, Literal, NamedTuple, NotRequired, TypedDict

import pytest

import stario_aiwire as ai
from stario_aiwire import ToolCall, ToolResult
from stario_aiwire._schema import loader_of, schema_of

# -- schema -------------------------------------------------------------------------


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclass
class Item:
    """One line of a receipt."""

    name: Annotated[str, "As printed"]
    price: float
    qty: int = 1


class Point(NamedTuple):
    x: int
    y: int


class Extra(TypedDict):
    note: str
    tag: NotRequired[str]


@dataclass
class Receipt:
    shop: str
    when: datetime.date
    items: list[Item]
    color: Color
    kind: Literal["food", "other"]
    total: float | None
    point: Point
    extra: Extra
    tags: list[str] = field(default_factory=list)


def test_strict_schema_has_every_field_required() -> None:
    schema = schema_of(Receipt)
    assert schema["required"] == [
        "shop",
        "when",
        "items",
        "color",
        "kind",
        "total",
        "point",
        "extra",
        "tags",
    ]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["when"] == {"type": "string", "format": "date"}
    assert schema["properties"]["total"] == {"anyOf": [{"type": "number"}, {"type": "null"}]}
    item = schema["properties"]["items"]["items"]
    assert item["description"] == "One line of a receipt."
    assert item["properties"]["name"] == {"type": "string", "description": "As printed"}
    assert schema["properties"]["color"] == {"type": "string", "enum": ["red", "blue"]}
    assert "description" not in schema  # a dataclass's generated __doc__ is not a description


def test_loader_builds_nested_values_and_names_the_bad_path() -> None:
    load = loader_of(Receipt)
    value = load(
        {
            "shop": "Lidl",
            "when": "2026-12-10",
            "items": [{"name": "Milk", "price": 3, "qty": 2}],
            "color": "red",
            "kind": "food",
            "total": None,
            "point": {"x": 1, "y": 2},
            "extra": {"note": "n"},
            "tags": [],
        }
    )
    assert value.items == [Item("Milk", 3.0, 2)]
    assert value.when == datetime.date(2026, 12, 10)
    assert value.color is Color.RED
    assert value.point == Point(1, 2)
    assert value.extra == {"note": "n"}
    with pytest.raises(ai.OutputError, match=r"items\[\]\.price: expected a number"):
        load({**_receipt(), "items": [{"name": "x", "price": "free", "qty": 1}]})
    with pytest.raises(ai.OutputError, match="kind: expected one of"):
        load({**_receipt(), "kind": "toys"})


def _receipt() -> dict:
    return {
        "shop": "s",
        "when": "2026-01-01",
        "items": [],
        "color": "blue",
        "kind": "food",
        "total": 1.5,
        "point": {"x": 0, "y": 0},
        "extra": {"note": ""},
        "tags": [],
    }


@dataclass
class Node:
    child: Node | None


@dataclass
class Box:
    w: int


def test_schema_refuses_what_strict_mode_cannot_say() -> None:
    with pytest.raises(TypeError, match="recursive"):
        schema_of(Node)
    with pytest.raises(TypeError, match="free keys"):
        schema_of(dict[str, int])


# -- tools ------------------------------------------------------------------------------


@ai.tool
async def find(product: str, max_price: Annotated[float, "In euros"] = 100.0) -> list[dict]:
    """Find products in the shop.

    Longer text that is not the summary.

    Args:
        product: What to look for,
            in any language.
        max_price: Ignored here, the annotation wins.
    """
    return [{"product": product, "price": max_price}]


def test_tool_schema_from_signature_and_docstring() -> None:
    assert find.name == "find"
    assert find.description == "Find products in the shop."
    assert find.parameters == {
        "type": "object",
        "properties": {
            "product": {"type": "string", "description": "What to look for, in any language."},
            "max_price": {"type": "number", "description": "In euros"},
        },
        "required": ["product"],
        "additionalProperties": False,
    }


async def test_tool_run_converts_arguments_and_catches_errors() -> None:
    @ai.tool(strict=True)
    def area(box: Box, scale: int = 1) -> int:
        """Area."""
        if box.w < 0:
            raise ValueError("negative")
        return box.w * box.w * scale

    assert area.parameters["required"] == ["box", "scale"]
    ok = await area.run(ToolCall("1", "area", {"box": {"w": 3}}))
    assert ok == ToolResult("1", "9", False, "area")
    bad = await area.run(ToolCall("2", "area", {"box": {"w": -1}}))
    assert bad.is_error
    assert bad.content == "ValueError: negative"
    wrong = await area.run(ToolCall("3", "area", {"box": "x"}))
    assert wrong.is_error
    assert "expected an object" in str(wrong.content)


async def test_call_tools_runs_in_parallel_in_order() -> None:
    started: list[str] = []

    @ai.tool
    async def slow(name: str) -> str:
        """Slow."""
        started.append(name)
        await asyncio.sleep(0.01)
        return name.upper()

    msg = await ai.call_tools(
        [
            ToolCall("a", "slow", {"name": "a"}),
            ToolCall("b", "slow", {"name": "b"}),
            ToolCall("c", "nope", {}),
        ],
        [slow],
    )
    assert started == ["a", "b"]
    results = [r for r in msg.parts if isinstance(r, ToolResult)]
    assert [r.content for r in results] == ["A", "B", "there is no tool named 'nope'"]
    assert [r.is_error for r in results] == [False, False, True]


async def test_bound_method_tools_reach_app_state() -> None:
    class Shop:
        def __init__(self) -> None:
            self.stock = {"milk": 3}

        def count(self, item: str) -> int:
            """How many are in stock."""
            return self.stock.get(item, 0)

    t = ai.tool(Shop().count)
    assert list(t.parameters["properties"]) == ["item"]
    assert (await t.run(ToolCall("1", "count", {"item": "milk"}))).content == "3"
