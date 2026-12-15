"""A support agent with stario-aiwire 0.3.0, as the library stands today.

Run it with no key (a scripted vendor answers):

    uv run python examples/agent_today.py

With a real model, replace `fake(...)` with `ai.anthropic()` (key from
ANTHROPIC_API_KEY) and the model name with a real one.

The agent looks up an order and refunds it. A refund needs a person's yes.
Everything the library does not do yet is marked GAP.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import stario_aiwire as ai
from stario_aiwire.testing import call, fake


@dataclass
class Shop:
    """The app's own state; a real app holds a database here."""

    orders: dict[str, float]
    refunded: set[str]


class ShopTools:
    """Tools are bound methods: they reach the app's state through `self`.
    (Pydantic AI does this with RunContext; here plain Python does it.)"""

    def __init__(self, shop: Shop) -> None:
        self.shop = shop

    async def find_order(self, order_id: str) -> str:
        """Look up an order by its id.

        Args:
            order_id: The order id, like A-1001.
        """
        amount = self.shop.orders.get(order_id)
        return f"{order_id}: {amount} EUR" if amount is not None else f"{order_id}: not found"

    async def refund(self, order_id: str) -> str:
        """Refund an order in full. A person must approve it first."""
        self.shop.refunded.add(order_id)
        return f"{order_id} refunded"


NEEDS_YES = {"refund"}


async def ask_person(question: str) -> bool:
    # GAP: a web app cannot wait here. The request ends; the yes comes in a
    # later request, maybe in another process. The library has no way to
    # save the loop and resume it, and messages do not serialise to JSON yet.
    print(f"  [approval] {question} -> yes")
    return True


async def agent(model: ai.Model, tools: ShopTools, prompt: str) -> list[ai.Message]:
    toolset = [ai.tool(tools.find_order), ai.tool(tools.refund)]
    history = [ai.system("You are a support agent for a small shop."), ai.user(prompt)]
    for _ in range(10):  # GAP: the streaming loop is written by hand every time
        async with model.stream(history, tools=toolset) as s:
            async for text in s.text():
                print(text, end="", flush=True)  # in a Stario app: patch the page
        history.append(s.reply.message)
        if s.reply.stop != "tool_calls":
            print()
            return history
        calls = s.reply.tool_calls
        for c in calls:
            print(f"  [tool] {c.name}({c.arguments})")  # GAP: no tool events from run()
        allowed = [
            c
            for c in calls
            if c.name not in NEEDS_YES or await ask_person(f"{c.name}({c.arguments})?")
        ]
        denied = [
            ai.ToolResult(c.id, "a person said no", True, c.name) for c in calls if c not in allowed
        ]
        results = await ai.call_tools(allowed, toolset)
        history.append(ai.Message("user", (*results.parts, *denied)))
    return history


async def main() -> None:
    provider = fake(
        call("find_order", order_id="A-1001"),
        ("It is 42 EUR. I will refund it.", call("refund", order_id="A-1001")),
        "Done: order A-1001 is refunded, 42 EUR.",
    )
    shop = Shop(orders={"A-1001": 42.0}, refunded=set())
    history = await agent(
        provider.model("claude-opus-5-5"), ShopTools(shop), "Please refund my order A-1001."
    )
    print(f"refunded: {shop.refunded}; {len(history)} messages")
    # GAP: to keep this conversation in SQLite, the app has to write its own
    # Message <-> JSON code (parts include thinking signatures and vendor blocks).


if __name__ == "__main__":
    asyncio.run(main())
