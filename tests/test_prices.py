"""prices: the cost of a call, the spend cap, and name matching."""

from datetime import date
from decimal import Decimal

import pytest

import stario_aiwire as ai
from stario_aiwire import prices
from stario_aiwire.testing import fake, turn

M = Decimal(1_000_000)


def test_plain_input_and_output() -> None:
    c = prices.cost("claude-opus-5-5", ai.Usage(input=1_000_000, output=100_000))
    assert c is not None
    assert c.input == Decimal(4)
    assert c.output == Decimal(2)
    assert c.total == Decimal(6)
    assert str(c) == "$6.000000"


def test_cached_tokens_are_priced_apart() -> None:
    usage = ai.Usage(input=1_000_000, output=0, cache_read=600_000, cache_write=100_000)
    c = prices.cost("claude-sonnet-5-5", usage)
    assert c is not None
    assert c.input == Decimal("0.6")  # 300K plain at $2
    assert c.cache_read == Decimal("0.06")  # 600K at $0.10
    assert c.cache_write == Decimal("0.25")  # 100K at $2.50


def test_anthropic_one_hour_writes_cost_the_long_rate() -> None:
    raw = {"cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1000}}
    usage = ai.Usage(input=1000, cache_write=1000, raw=raw)
    c = prices.cost("claude-opus-5-5", usage)
    assert c is not None
    assert c.cache_write == Decimal(8) * 1000 / M


def test_tiers_follow_the_prompt_length() -> None:
    short = prices.cost("claude-haiku-5-5", ai.Usage(input=100_000, output=1000))
    long = prices.cost("claude-haiku-5-5", ai.Usage(input=100_001, output=1000))
    assert short is not None
    assert long is not None
    assert short.output == Decimal("0.50") * 1000 / M
    assert long.output == Decimal("2.50") * 1000 / M
    grok = prices.cost("grok-4.7", ai.Usage(input=200_000, output=0))
    assert grok is not None
    assert grok.input == Decimal("0.8")
    gpt = prices.cost("gpt-6.2-sol", ai.Usage(input=300_000))
    assert gpt is not None
    assert gpt.input == Decimal("1.2")


def test_batch_halves_the_cost() -> None:
    usage = ai.Usage(input=1_000_000, output=1_000_000)
    full = prices.cost("gpt-5-mini", usage)
    half = prices.cost("gpt-5-mini", usage, batch=True)
    assert full is not None
    assert half is not None
    assert half.total * 2 == full.total


def test_dated_prices_follow_the_day() -> None:
    usage = ai.Usage(input=1_000_000)
    now = prices.cost("gemini-3.8-flash", usage, when=date(2026, 12, 31))
    later = prices.cost("gemini-3.8-flash", usage, when=date(2027, 1, 1))
    assert now is not None
    assert later is not None
    assert (now.total, later.total) == (Decimal("0.75"), Decimal("1.50"))


@pytest.mark.parametrize(
    "name",
    [
        "anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "claude-haiku-4-5@20251001",
        "claude-haiku-4-5-20251001",
        "anthropic/claude-haiku-4-5",
        "Claude-Haiku-4-5",
    ],
)
def test_host_names_find_the_model(name: str) -> None:
    assert prices.lookup(name) == prices.lookup("claude-haiku-4-5")


def test_dated_openai_and_gemini_names() -> None:
    assert prices.lookup("gpt-5-mini-2025-08-07") == prices.lookup("gpt-5-mini")
    assert prices.lookup("models/gemini-4-neon") == prices.lookup("gemini-4-neon")


def test_unknown_model_is_none_never_zero() -> None:
    assert prices.cost("my-azure-deployment", ai.Usage(input=10)) is None


def test_add_sets_or_copies_a_price() -> None:
    prices.add("my-deployment", like="gpt-6.2-sol")
    assert prices.lookup("my-deployment") == prices.lookup("gpt-6.2-sol")
    prices.add("my-model", input="1", output=4)
    c = prices.cost("my-model", ai.Usage(input=1_000_000, output=1_000_000))
    assert c is not None
    assert c.total == Decimal(5)
    with pytest.raises(TypeError):
        prices.add("broken", input=1)
    with pytest.raises(KeyError):
        prices.add("broken", like="no-such-model")


async def test_tally_counts_through_the_hook_and_caps_spend() -> None:
    prices.add("fake-priced", input=1_000_000, output=0)  # $1 per input token
    tally = prices.Tally(limit="2.5")
    usage = ai.Usage(input=1, output=1)
    p = fake(
        turn("a", usage=usage),
        turn("b", usage=usage),
        turn("c", usage=usage),
        turn("d", usage=usage),
        on_usage=tally,
        middleware=[tally.guard()],
    )
    async with p:
        model = p.model("fake-priced")
        await model.generate("1")
        await model.generate("2")
        async with model.stream("3") as s:
            await s.final()
        with pytest.raises(prices.BudgetError):
            await model.generate("4")
    assert tally.total == Decimal(3)
    assert tally.calls == 3
    assert tally.left == Decimal(0)
    assert len(p.requests) == 3


async def test_tally_keeps_unpriced_usage() -> None:
    tally = prices.Tally()
    p = fake(turn("a", usage=ai.Usage(input=7, output=3)), on_usage=tally)
    async with p:
        await p.model("not-in-the-table").generate("x")
    assert tally.total == 0
    assert tally.unpriced["not-in-the-table"].input == 7
    assert "without a price" in str(tally)


def test_cost_of_a_reply() -> None:
    reply = ai.Reply(
        ai.assistant("hi"),
        "end",
        "end_turn",
        ai.Usage(input=1000, output=1000),
        "claude-opus-5-5",
    )
    c = prices.cost(reply)
    assert c is not None
    assert c.model == "claude-opus-5-5"
    assert c.total == Decimal("0.024")


def test_import_loads_nothing_new() -> None:
    import subprocess
    import sys

    code = "import sys, stario_aiwire; print(any(m.endswith('prices') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_added_names_are_found_as_given() -> None:
    for name in ("my-model-latest", "us.anthropic.my-claude", "x@v2"):
        prices.add(name, input=1, output=1)
        assert prices.lookup(name) is not None


def test_like_with_rates_drops_the_copied_tiers() -> None:
    copied = prices.add("my-pro", like="gemini-3.1-pro-preview")
    assert copied.above is not None
    changed = prices.add("my-pro-cheap", like="gemini-3.1-pro-preview", input=1)
    assert changed.above is None
    c = prices.cost("my-pro-cheap", ai.Usage(input=300_000))
    assert c is not None
    assert c.input == Decimal("0.3")


async def test_tally_can_block_unpriced_usage() -> None:
    """`unpriced="block"` (the default with a limit): the guard refuses the call
    after one with no price, naming the model and `prices.add`; "allow" only
    counts it."""
    allow, block = prices.Tally(1, unpriced="allow"), prices.Tally(1)
    assert block.unpriced_policy == "block"
    assert prices.Tally().unpriced_policy == "allow"  # no limit, nothing to protect
    for tally in (allow, block):
        p = fake("a", "b", on_usage=tally, middleware=[tally.guard()])
        async with p:
            model = p.model("not-in-the-table-either")
            await model.generate("1")
            if tally is block:
                with pytest.raises(
                    prices.BudgetError, match=r"not-in-the-table-either.*prices\.add"
                ):
                    await model.generate("2")
            else:
                await model.generate("2")
        assert tally.total == 0
        assert "not-in-the-table-either" in tally.unpriced
    assert allow.unpriced_policy == "allow"
    with pytest.raises(ValueError, match="allow"):
        prices.Tally(unpriced="warn")  # type: ignore[arg-type]


async def test_tally_blocked_says_what_guard_will_do() -> None:
    free = prices.Tally()
    assert free.left is None  # no limit
    assert not free.blocked
    prices.add("fake-blocked", input=1_000_000, output=0)
    capped = prices.Tally(2)
    capped.add("fake-blocked", ai.Usage(input=1))
    assert (capped.left, capped.blocked) == (Decimal(1), False)
    capped.add("fake-blocked", ai.Usage(input=1))
    assert (capped.left, capped.blocked) == (Decimal(0), True)
    strict = prices.Tally(unpriced="block")
    strict.add("no-price-here", ai.Usage(input=1))
    assert strict.blocked
    lenient = prices.Tally()
    lenient.add("no-price-here", ai.Usage(input=1))
    assert not lenient.blocked
