"""What a call costs, in US dollars, from the usage the vendor reported.

```python
from stario_aiwire import prices

reply = await model.generate("Hello")
print(prices.cost(reply))              # Cost(claude-opus-5-5: $0.000420)

tally = prices.Tally(limit="5.00")     # a spend cap for this process
claude = ai.anthropic(on_usage=tally, middleware=[tally.guard()])
...
print(tally)                           # $1.234567 over 3 models
```

The table holds the list prices of the main vendors on `AS_OF`, standard
tier, per million tokens. It is an estimate for budgets and dashboards, not
an invoice: vendors change prices, and discounts, regional uplifts, priority
tiers and taxes are not in it. Put your own prices in with `add()`, for a
model the table does not know (an Azure deployment name, a fine-tune) or a
price you negotiated.

How a cost is counted:

- `Usage.input` counts every input token. The cached parts are priced at
  the cache read and cache write rates, the rest at the input rate.
- Thinking tokens are part of `Usage.output` and cost the output rate.
- Anthropic 1-hour cache writes cost the long write rate when the vendor's
  usage says how many there were; other writes cost the short write rate.
- A tiered model (Claude Haiku 5.5, long-context OpenAI and Gemini Pro
  calls, Grok) takes the rates of the tier its prompt falls in, for every
  token of the call.
- `batch=True` halves the cost, as Anthropic, OpenAI and Gemini batches do.
- DeepSeek rows are the peak rates: its off-peak hours cost half.
- Gemini audio input costs more than the text rate the table uses.

Loading this module costs nothing until you import it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any, Literal

from stario_aiwire._errors import AIWireError
from stario_aiwire._results import Reply, Usage

__all__ = [
    "AS_OF",
    "BudgetError",
    "Cost",
    "Price",
    "Tally",
    "add",
    "cost",
    "lookup",
]

AS_OF = date(2026, 12, 10)

_MILLION = Decimal(1_000_000)
_ZERO = Decimal(0)


class BudgetError(AIWireError):
    """A `Tally` with a limit refused a call: the spend reached the limit."""


def _d(value: Decimal | float | str | None) -> Decimal | None:
    if value is None or isinstance(value, Decimal):
        return value
    return Decimal(str(value))


@dataclass(frozen=True, slots=True)
class Price:
    """USD per million tokens for one model.

    `cache_read` and `cache_write` default to the input rate when the
    vendor has no separate rate; `cache_write_long` (Anthropic 1-hour
    writes, OpenAI 12-hour writes) defaults to `cache_write`. `above` is a
    tier: `(tokens, Price)` applies when the prompt has more than `tokens`
    input tokens.
    """

    input: Decimal
    output: Decimal
    cache_read: Decimal | None = None
    cache_write: Decimal | None = None
    cache_write_long: Decimal | None = None
    above: tuple[int, Price] | None = None

    def tier(self, prompt_tokens: int) -> Price:
        """The rates for a call whose prompt has `prompt_tokens` tokens."""
        price = self
        while price.above is not None and prompt_tokens > price.above[0]:
            price = price.above[1]
        return price


@dataclass(frozen=True, slots=True)
class Cost:
    """The cost of one call, or a sum of calls, split by kind of token."""

    model: str
    input: Decimal = _ZERO
    output: Decimal = _ZERO
    cache_read: Decimal = _ZERO
    cache_write: Decimal = _ZERO

    @property
    def total(self) -> Decimal:
        return self.input + self.output + self.cache_read + self.cache_write

    def __add__(self, other: Cost) -> Cost:
        return Cost(
            self.model if self.model == other.model else "",
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )

    def __float__(self) -> float:
        return float(self.total)

    def __str__(self) -> str:
        return f"${self.total:.6f}"

    def __repr__(self) -> str:
        return f"Cost({self.model or 'mixed'}: ${self.total:.6f})"


def _price(
    input: str,
    output: str,
    cache_read: str | None = None,
    cache_write: str | None = None,
    cache_write_long: str | None = None,
    *,
    above: tuple[int, Price] | None = None,
) -> Price:
    return Price(
        Decimal(input),
        Decimal(output),
        _d(cache_read),
        _d(cache_write),
        _d(cache_write_long),
        above,
    )


def _claude(input: str, output: str, cache_read: str) -> Price:
    """Anthropic: 5-minute writes cost 1.25 times the input rate, 1-hour writes 2 times."""
    i = Decimal(input)
    return Price(i, Decimal(output), Decimal(cache_read), i * Decimal("1.25"), i * 2)


def _gpt(input: str, cached: str, output: str, long: tuple[str, str, str] | None) -> Price:
    """OpenAI: 30-minute writes cost 1.25 times the input rate, 12-hour writes 2.5 times;
    a prompt above 272K tokens takes the long-context rates."""

    def one(i: str, c: str, o: str) -> Price:
        rate = Decimal(i)
        return Price(rate, Decimal(o), Decimal(c), rate * Decimal("1.25"), rate * Decimal("2.5"))

    price = one(input, cached, output)
    return replace(price, above=(272_000, one(*long))) if long else price


def _old_gpt(input: str, cached: str | None, output: str) -> Price:
    """OpenAI models with free cache writes."""
    return _price(input, output, cached, input)


def _grok(input: str, cached: str, output: str) -> Price:
    """xAI: a prompt of 200K tokens or more pays twice, for every token."""
    i, c, o = Decimal(input), Decimal(cached), Decimal(output)
    high = Price(i * 2, o * 2, c * 2, i * 2)
    return Price(i, o, c, i, above=(199_999, high))


_HAIKU_5_5 = replace(
    _claude("0.10", "0.50", "0.01"), above=(100_000, _claude("0.50", "2.50", "0.05"))
)
_GEMINI_FLASH_2026 = _price("0.75", "3.75", "0.075")
_GEMINI_FLASH_2027 = _price("1.50", "7.50", "0.15")

# Each entry: a Price, or dated prices `((start, Price), ...)` in order.
type _Entry = Price | tuple[tuple[date, Price], ...]

_TABLE: dict[str, _Entry] = {
    # Anthropic (platform.claude.com pricing)
    "claude-fable-5-2": _claude("8", "40", "0.20"),
    "claude-mythos-5-2": _claude("8", "40", "0.20"),
    "claude-fable-5-1": _claude("10", "50", "0.25"),
    "claude-mythos-5-1": _claude("10", "50", "0.25"),
    "claude-fable-5": _claude("10", "50", "1"),
    "claude-mythos-5": _claude("10", "50", "1"),
    "claude-opus-5-5": _claude("4", "20", "0.20"),
    "claude-opus-5": _claude("5", "25", "0.50"),
    "claude-opus-4-8": _claude("5", "25", "0.50"),
    "claude-opus-4-7": _claude("5", "25", "0.50"),
    "claude-opus-4-6": _claude("5", "25", "0.50"),
    "claude-sonnet-5-5": _claude("2", "10", "0.10"),
    "claude-sonnet-5": _claude("2", "10", "0.20"),
    "claude-sonnet-4-6": _claude("3", "15", "0.30"),
    "claude-haiku-5-5": _HAIKU_5_5,
    "claude-haiku-4-5": _claude("1", "5", "0.10"),
    # OpenAI (developers.openai.com/api/docs/pricing)
    "gpt-6.2-astra": _gpt("8", "0.40", "40", ("16", "0.80", "60")),
    "gpt-6.2-sol": _gpt("2", "0.10", "10", ("4", "0.20", "15")),
    "gpt-6.1-sol": _gpt("2", "0.10", "10", ("4", "0.20", "15")),
    "gpt-6.1-terra": _gpt("1", "0.05", "5", ("2", "0.10", "7.50")),
    "gpt-6-astra": _gpt("10", "1", "50", ("20", "2", "75")),
    "gpt-6-sol": _gpt("2", "0.20", "10", ("4", "0.40", "15")),
    "gpt-6-luna": _gpt("0.10", "0.01", "0.50", ("0.20", "0.02", "0.75")),
    "gpt-5.6-sol": _gpt("5", "0.50", "30", ("10", "1", "45")),
    "gpt-5.6-terra": _gpt("2", "0.20", "12", ("4", "0.40", "18")),
    "gpt-5.6-luna": _gpt("0.20", "0.02", "1.20", ("0.40", "0.04", "1.80")),
    "gpt-5.5": replace(_old_gpt("5", "0.50", "30"), above=(272_000, _old_gpt("10", "1", "45"))),
    "gpt-5.5-pro": replace(
        _old_gpt("30", None, "180"), above=(272_000, _old_gpt("60", None, "270"))
    ),
    "gpt-5.4": replace(
        _old_gpt("2.50", "0.25", "15"), above=(272_000, _old_gpt("5", "0.50", "22.50"))
    ),
    "gpt-5.4-pro": replace(
        _old_gpt("30", None, "180"), above=(272_000, _old_gpt("60", None, "270"))
    ),
    "gpt-5.4-mini": _old_gpt("0.75", "0.075", "4.50"),
    "gpt-5.4-nano": _old_gpt("0.20", "0.02", "1.25"),
    "gpt-5.2": _old_gpt("1.75", "0.175", "14"),
    "gpt-5.2-pro": _old_gpt("21", None, "168"),
    "gpt-5.1": _old_gpt("1.25", "0.125", "10"),
    "gpt-5": _old_gpt("1.25", "0.125", "10"),
    "gpt-5-mini": _old_gpt("0.25", "0.025", "2"),
    "gpt-5-nano": _old_gpt("0.05", "0.005", "0.40"),
    "gpt-5-pro": _old_gpt("15", None, "120"),
    "gpt-4.1": _old_gpt("2", "0.50", "8"),
    "gpt-4.1-mini": _old_gpt("0.40", "0.10", "1.60"),
    "gpt-4o": _old_gpt("2.50", "1.25", "10"),
    "gpt-4o-mini": _old_gpt("0.15", "0.075", "0.60"),
    "o3": _old_gpt("2", "0.50", "8"),
    "o3-pro": _old_gpt("20", None, "80"),
    "text-embedding-3-small": _price("0.02", "0"),
    "text-embedding-3-large": _price("0.13", "0"),
    "text-embedding-ada-002": _price("0.10", "0"),
    # Google Gemini (aistudio.google.com/docs/pricing); context cache storage
    # is billed per hour and is not in these rates.
    "gemini-4-carbon": _price("4", "20", "0.20"),
    "gemini-4-neon": _price("3", "15", "0.15"),
    "gemini-4-hydrogen": _price("1.50", "7.50", "0.075"),
    "gemini-3.8-flash": (
        (date.min, _GEMINI_FLASH_2026),
        (date(2027, 1, 1), _GEMINI_FLASH_2027),
    ),
    "gemini-3.6-flash": (
        (date.min, _GEMINI_FLASH_2026),
        (date(2027, 1, 1), _GEMINI_FLASH_2027),
    ),
    "gemini-3.5-flash-lite": _price("0.30", "2.50", "0.03"),
    "gemini-3.1-pro-preview": _price("2", "12", "0.20", above=(200_000, _price("4", "18", "0.40"))),
    "gemini-3.1-flash-lite": _price("0.25", "1.50", "0.025"),
    # xAI (docs.grok.com/docs/models)
    "grok-4.7": _grok("2", "0.50", "6"),
    "grok-4.6": _grok("2", "0.50", "6"),
    "grok-4.5": _grok("2", "0.30", "6"),
    "grok-4.3": _grok("1.25", "0.20", "2.50"),
    "grok-4.20-0309-reasoning": _grok("1.25", "0.20", "2.50"),
    "grok-4.20-0309-non-reasoning": _grok("1.25", "0.20", "2.50"),
    "grok-4.20-multi-agent-0309": _grok("1.25", "0.20", "2.50"),
    # DeepSeek (api-docs.deepseek.com), peak rates
    "deepseek-flash": _price("0.30", "1.20", "0.006"),
    "deepseek-v4-pro": _price("1.32", "3.96", "0.044"),
}

# Hosts put a prefix or a version on the vendor's model name.
_PREFIX = re.compile(
    r"^(?:models/|(?:us|eu|apac|global|jp|au)\.(?=anthropic\.)|anthropic\.|"
    r"(?:anthropic|openai|google|x-ai|deepseek)/)"
)
_SUFFIX = re.compile(r"(?:@.*|-v\d+:\d+|-latest)$")
_DATE = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$")


def _names(model: str) -> list[str]:
    name = model.strip().lower()
    out = [name]  # a name set with add() is found as it was given
    while (stripped := _PREFIX.sub("", name)) != name:
        name = stripped
    name = _SUFFIX.sub("", name)
    if name != out[0]:
        out.append(name)
    undated = _DATE.sub("", name)
    if undated != name:
        out.append(undated)
    return out


def lookup(model: str, *, when: date | None = None) -> Price | None:
    """The price of `model` on `when` (today, UTC, by default), or None.

    Names match after hosts' prefixes and versions come off:
    `anthropic.claude-haiku-4-5-20251001-v1:0`, `claude-opus-5-5@20261001`,
    `models/gemini-4-neon` and `gpt-5-mini-2026-08-07` all find their model.
    """
    for name in _names(model):
        entry = _TABLE.get(name)
        if entry is None:
            continue
        if isinstance(entry, Price):
            return entry
        day = when or datetime.now(UTC).date()
        chosen = entry[0][1]
        for start, price in entry:
            if start <= day:
                chosen = price
        return chosen
    return None


def add(
    model: str,
    price: Price | None = None,
    /,
    *,
    input: Decimal | float | str | None = None,
    output: Decimal | float | str | None = None,
    cache_read: Decimal | float | str | None = None,
    cache_write: Decimal | float | str | None = None,
    cache_write_long: Decimal | float | str | None = None,
    like: str | None = None,
) -> Price:
    """Set the price of `model` (USD per million tokens) for this process.

    `add("my-deployment", like="gpt-6.2-sol")` copies a known price, tiers
    included; `add("my-model", input=1, output=4)` sets one. Rates passed
    with `like` replace the copied ones and drop its tiers (their rates came
    from the old price). Returns the price it set.
    """
    if price is None:
        base = lookup(like) if like is not None else None
        if like is not None and base is None:
            raise KeyError(f"no price for {like!r} to copy")
        if base is None:
            if input is None or output is None:
                raise TypeError("add() needs input= and output=, or like=")
            base = Price(Decimal(0), Decimal(0))
        changes = {
            name: _d(value)
            for name, value in (
                ("input", input),
                ("output", output),
                ("cache_read", cache_read),
                ("cache_write", cache_write),
                ("cache_write_long", cache_write_long),
            )
            if value is not None
        }
        if changes:
            changes["above"] = None
        price = replace(base, **changes)  # type: ignore[arg-type]
    _TABLE[model.strip().lower()] = price
    return price


def _long_writes(raw: Any) -> int:
    """Anthropic's count of 1-hour cache writes, when its usage has one."""
    if not isinstance(raw, Mapping):
        return 0
    creation = raw.get("cache_creation")
    if not isinstance(creation, Mapping):
        return 0
    value = creation.get("ephemeral_1h_input_tokens")
    return value if isinstance(value, int) else 0


def cost(
    model: str | Reply,
    usage: Usage | None = None,
    /,
    *,
    batch: bool = False,
    when: date | None = None,
) -> Cost | None:
    """The cost of a reply, or of `usage` on `model`; None for an unknown model.

    `cost(reply)` reads `reply.model` and `reply.usage`. A cost for a model
    the table does not know is None, never zero: add its price with `add()`.
    Price one call at a time: a tier depends on each call's prompt, so the
    usage of a whole `run` summed into one can land in the wrong tier. The
    `Tally` hook sees every call on its own.
    """
    if isinstance(model, Reply):
        if usage is None:
            usage = model.usage
        model = model.model
    if usage is None:
        raise TypeError("cost() needs a Reply, or a model name and a Usage")
    price = lookup(model, when=when)
    if price is None:
        return None
    price = price.tier(usage.input)
    read = usage.cache_read
    write = usage.cache_write
    long = min(_long_writes(usage.raw), write)
    plain = max(usage.input - read - write, 0)
    read_rate = price.cache_read if price.cache_read is not None else price.input
    write_rate = price.cache_write if price.cache_write is not None else price.input
    long_rate = price.cache_write_long if price.cache_write_long is not None else write_rate
    parts = (
        plain * price.input,
        usage.output * price.output,
        read * read_rate,
        (write - long) * write_rate + long * long_rate,
    )
    scale = _MILLION * 2 if batch else _MILLION
    return Cost(model, *(part / scale for part in parts))


@dataclass(eq=False, init=False)
class Tally:
    """Adds up what calls cost. Pass it as `on_usage=`; it is the hook.

    `Tally(limit=None, unpriced=None)`.

    `limit` (USD) is a spend cap: `guard()` is a middleware that raises
    `BudgetError` before a request once the total reaches it. The check runs
    when a request starts, so calls already in flight finish and count: with
    many calls at once the total can pass the limit by what they cost. The
    guard refuses every request on its provider, free ones (model lists,
    batch polls) too: put it on the provider that spends.

    Usage for a model with no price goes to `tally.unpriced` (model -> usage),
    so nothing is lost without a sign. An unpriced model never counts toward
    the limit until `prices.add` gives it a price. Image and speech models
    have no token prices in the table, so they are unpriced; speech reports
    no usage at all, and a `Tally` never sees it. `unpriced="block"` makes
    `guard()` refuse the next call once any unpriced usage was seen (a
    `BudgetError` naming the model); `"allow"` only counts it. The default is
    `"block"` when a `limit` is set (a cap must not miss a model it cannot
    price) and `"allow"` without one.
    """

    limit: Decimal | None
    unpriced_policy: Literal["allow", "block"]
    by_model: dict[str, Cost]
    unpriced: dict[str, Usage]
    calls: int

    def __init__(
        self,
        limit: Decimal | float | str | None = None,
        unpriced: Literal["allow", "block"] | None = None,
    ) -> None:
        if unpriced not in (None, "allow", "block"):
            raise ValueError(f'unpriced must be "allow" or "block", not {unpriced!r}')
        self.limit = _d(limit)
        if unpriced is None:
            unpriced = "allow" if self.limit is None else "block"
        self.unpriced_policy = unpriced
        self.by_model = {}
        self.unpriced = {}
        self.calls = 0

    def __call__(self, model: str, usage: Usage) -> None:
        self.add(model, usage)

    def add(self, model: str, usage: Usage, *, batch: bool = False) -> Cost | None:
        """Count one call. Returns its cost, or None for an unknown model."""
        self.calls += 1
        spent = cost(model, usage, batch=batch)
        if spent is None:
            before = self.unpriced.get(model)
            self.unpriced[model] = usage if before is None else before + usage
            return None
        before_cost = self.by_model.get(model)
        self.by_model[model] = spent if before_cost is None else before_cost + spent
        return spent

    @property
    def total(self) -> Decimal:
        return sum((c.total for c in self.by_model.values()), _ZERO)

    @property
    def left(self) -> Decimal | None:
        """USD the limit leaves (never below 0), or `None` when the tally has
        no limit. Unpriced usage does not lower it."""
        limit = self.limit
        return None if limit is None else max(Decimal(limit) - self.total, _ZERO)

    @property
    def blocked(self) -> bool:
        """True when `guard()` would refuse the next call: the total reached
        `limit`, or `unpriced="block"` and some usage had no price. Ask it
        before a call to tell the user, instead of catching `BudgetError`."""
        limit = self.limit
        if limit is not None and self.total >= limit:
            return True
        return self.unpriced_policy == "block" and bool(self.unpriced)

    def guard(self) -> Any:
        """A middleware that refuses requests once the total reaches `limit`,
        or, with `unpriced="block"`, once any usage had no price."""

        def wrap(send: Any) -> Any:
            async def guarded(request: Any) -> Any:
                if not self.blocked:
                    return await send(request)
                limit = self.limit
                if limit is not None and self.total >= Decimal(limit):
                    raise BudgetError(f"spend limit ${limit} reached (spent ${self.total:.6f})")
                if self.unpriced_policy == "block" and self.unpriced:
                    model = next(iter(self.unpriced))
                    raise BudgetError(
                        f"{model!r} has no price, and this Tally blocks unpriced usage: "
                        f"give it one with prices.add({model!r}, ...)"
                    )
                return await send(request)

            return guarded

        return wrap

    def __str__(self) -> str:
        tail = f", {len(self.unpriced)} without a price" if self.unpriced else ""
        return f"${self.total:.6f} over {len(self.by_model)} models{tail}"
