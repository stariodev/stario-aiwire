"""Property-based tests with Hypothesis.

These complement `tests/test_fuzz.py`: the fuzzer mutates vendor wire frames
to verify hostile inputs never cause internal crashes, while Hypothesis checks
algebraic invariants (round-trips, schema laws, chunk-boundary independence,
budget monotonicity) and shrinks any counterexample automatically.
"""

from __future__ import annotations

import asyncio
import datetime
import enum
import math
import struct
import zlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal, NamedTuple, NotRequired, TypedDict

from hypothesis import given
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

import stario_aiwire as ai
from stario_aiwire import (
    Audio,
    Document,
    Image,
    Message,
    OutputError,
    Text,
    Thinking,
    ToolCall,
    ToolResult,
    Usage,
    VendorBlock,
    prices,
)
from stario_aiwire._request import copy_json, merge
from stario_aiwire._schema import loader_of, schema_of
from stario_aiwire.mcp import _unique
from stario_aiwire.testing import Answer, Canned
from stario_aiwire.vendors._base import parse_arguments, parse_retry_after
from stario_aiwire.vendors.bedrock import event_stream

# -- shared strategies -----------------------------------------------------------------

_text = st.text(max_size=40)
_ident = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
    min_size=1,
    max_size=24,
)
_json_scalars: st.SearchStrategy[object] = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1_000_000, max_value=1_000_000),
    st.floats(allow_nan=False, allow_infinity=False),
    _text,
)
_json_value: st.SearchStrategy[object] = st.recursive(
    _json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(_text, children, max_size=4),
    ),
    max_leaves=8,
)
_json_dict: st.SearchStrategy[dict[str, object]] = st.dictionaries(_text, _json_value, max_size=4)
_vendor = st.one_of(st.just(""), st.sampled_from(["anthropic", "openai", "chat", "gemini"]))
_raw_opt = st.one_of(st.none(), _json_dict)


def _normalize_float_zero(value: object) -> object:
    """JSON round-trip normalizes -0.0 or preserves it depending on codec."""
    if isinstance(value, float) and value == 0.0:
        return 0.0
    if isinstance(value, list):
        return [_normalize_float_zero(v) for v in value]
    if isinstance(value, dict):
        return {k: _normalize_float_zero(v) for k, v in value.items()}
    return value


def _assert_part_exact(got: object, want: object) -> None:
    assert type(got) is type(want)
    if isinstance(want, str):
        assert got == want
    elif isinstance(want, Text):
        assert isinstance(got, Text)
        assert (got.text, got.vendor, got.cache) == (want.text, want.vendor, want.cache)
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)
    elif isinstance(want, Image):
        assert isinstance(got, Image)
        assert (got.media_type, got.url, got.vendor) == (want.media_type, want.url, want.vendor)
        if want.url is None:
            assert got.data == want.data
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)
    elif isinstance(want, Audio | Document):
        assert type(got) is type(want)
        assert (got.media_type, got.name, got.vendor) == (want.media_type, want.name, want.vendor)
        assert got.data == want.data
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)
    elif isinstance(want, ToolCall):
        assert isinstance(got, ToolCall)
        assert (got.id, got.name, got.invalid, got.vendor) == (
            want.id,
            want.name,
            want.invalid,
            want.vendor,
        )
        assert _normalize_float_zero(got.arguments) == _normalize_float_zero(want.arguments)
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)
    elif isinstance(want, ToolResult):
        assert isinstance(got, ToolResult)
        assert (got.id, got.is_error, got.name) == (want.id, want.is_error, want.name)
        if isinstance(want.content, str):
            assert got.content == want.content
        else:
            assert isinstance(got.content, tuple)
            assert len(got.content) == len(want.content)
            for g, w in zip(got.content, want.content, strict=True):
                _assert_part_exact(g, w)
    elif isinstance(want, Thinking):
        assert isinstance(got, Thinking)
        assert (got.text, got.vendor) == (want.text, want.vendor)
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)
    elif isinstance(want, VendorBlock):
        assert isinstance(got, VendorBlock)
        assert got.vendor == want.vendor
        assert _normalize_float_zero(got.raw) == _normalize_float_zero(want.raw)


# -- 1. Conversation serialization & pending_calls -------------------------------------

_image_bytes = st.builds(
    lambda data, mt, v, raw: Image(data, mt, vendor=v, raw=raw),
    st.binary(max_size=32),
    st.sampled_from(["image/png", "image/jpeg"]),
    _vendor,
    _raw_opt,
)
_image_url = st.builds(
    lambda url, mt, v, raw: Image(url=url, media_type=mt, vendor=v, raw=raw),
    _text,
    st.sampled_from(["image/png", "image/jpeg"]),
    _vendor,
    _raw_opt,
)
_part = st.one_of(
    _text,
    st.builds(Text, _text, _vendor, _raw_opt, st.booleans()),
    _image_bytes,
    _image_url,
    st.builds(
        lambda d, mt, n, v, raw: Audio(d, mt, n, vendor=v, raw=raw),
        st.binary(max_size=32),
        st.sampled_from(["audio/wav", "audio/mpeg"]),
        st.one_of(st.none(), _text),
        _vendor,
        _raw_opt,
    ),
    st.builds(
        lambda d, mt, n, v, raw: Document(d, mt, n, vendor=v, raw=raw),
        st.binary(max_size=32),
        st.sampled_from(["application/pdf", "text/plain"]),
        st.one_of(st.none(), _text),
        _vendor,
        _raw_opt,
    ),
    st.builds(
        ToolCall,
        _ident,
        _ident,
        _json_dict,
        st.one_of(st.none(), _text),
        _vendor,
        _raw_opt,
    ),
    st.builds(
        ToolResult,
        _ident,
        st.one_of(
            _text,
            st.lists(st.one_of(_text, _image_bytes, _image_url), max_size=3).map(tuple),
        ),
        st.booleans(),
        st.one_of(st.none(), _ident),
    ),
    st.builds(Thinking, _text, _vendor, _raw_opt),
    st.builds(VendorBlock, _vendor, _json_value),
)
_message = st.builds(
    Message,
    st.sampled_from(["system", "user", "assistant"]),
    st.lists(_part, max_size=4).map(tuple),
)


@given(messages=st.lists(_message, max_size=6))
def test_store_roundtrip_preserves_every_part_field(messages: list[Message]) -> None:
    restored = ai.loads(ai.dumps(messages))
    assert len(restored) == len(messages)
    for got, want in zip(restored, messages, strict=True):
        assert got.role == want.role
        assert len(got.parts) == len(want.parts)
        for gp, wp in zip(got.parts, want.parts, strict=True):
            _assert_part_exact(gp, wp)


@given(
    prefix=st.lists(_message, max_size=3),
    call_ids=st.lists(_ident, min_size=1, max_size=5, unique=True),
    answered_mask=st.data(),
)
def test_pending_calls_tracks_unanswered_calls_in_order(
    prefix: list[Message],
    call_ids: list[str],
    answered_mask: st.DataObject,
) -> None:
    calls = tuple(ToolCall(cid, f"fn_{i}", {}) for i, cid in enumerate(call_ids))
    messages: list[Message] = [*prefix, Message("assistant", calls)]
    mask = answered_mask.draw(st.lists(st.booleans(), min_size=len(calls), max_size=len(calls)))
    results = tuple(
        ToolResult(c.id, "ok", False, c.name) for c, done in zip(calls, mask, strict=True) if done
    )
    if results:
        messages.append(Message("user", results))
    expected = [c for c, done in zip(calls, mask, strict=True) if not done]
    assert ai.pending_calls(messages) == expected
    # Answering all remaining calls clears pending_calls.
    if expected:
        messages.append(Message("user", tuple(ToolResult(c.id, "done") for c in expected)))
        assert ai.pending_calls(messages) == []


# -- 2. Schema compilation, strict invariants, and loader safety ----------------------


class _Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


class _Coord(NamedTuple):
    x: float
    y: float


class _Meta(TypedDict):
    tag: str
    note: NotRequired[str | None]


@dataclass
class _Record:
    title: Annotated[str, "Short title"]
    count: int
    ratio: float
    active: bool
    kind: Literal["a", "b"]
    color: _Color
    coord: _Coord
    meta: _Meta
    tags: list[str]
    unique_nums: set[int]
    scores: tuple[int, ...]
    when: datetime.date
    at: datetime.datetime
    maybe: int | None


def _check_strict_objects(node: object) -> None:
    if isinstance(node, list):
        for item in node:
            _check_strict_objects(item)
    elif isinstance(node, dict):
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            assert node.get("additionalProperties") is False
            assert set(node.get("required", ())) == set(node["properties"])
        for value in node.values():
            _check_strict_objects(value)


def test_strict_schema_invariant() -> None:
    schema = schema_of(_Record, strict=True)
    _check_strict_objects(schema)


@given(
    title=_text,
    count=st.integers(min_value=-1000, max_value=1000),
    ratio=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    active=st.booleans(),
    kind=st.sampled_from(["a", "b"]),
    color=st.sampled_from(list(_Color)),
    x=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
    tag=_text,
    note=st.one_of(st.none(), _text),
    include_note=st.booleans(),
    tags=st.lists(_text, max_size=4),
    unique_nums=st.lists(st.integers(min_value=-50, max_value=50), max_size=4),
    scores=st.lists(st.integers(min_value=-50, max_value=50), max_size=4),
    when=st.dates(),
    at=st.datetimes(),
    maybe=st.one_of(st.none(), st.integers(min_value=-50, max_value=50)),
)
def test_schema_loader_roundtrips_valid_objects(
    title: str,
    count: int,
    ratio: float,
    active: bool,
    kind: Literal["a", "b"],
    color: _Color,
    x: float,
    y: float,
    tag: str,
    note: str | None,
    include_note: bool,
    tags: list[str],
    unique_nums: list[int],
    scores: list[int],
    when: datetime.date,
    at: datetime.datetime,
    maybe: int | None,
) -> None:
    meta: dict[str, object] = {"tag": tag}
    if include_note:
        meta["note"] = note
    payload = {
        "title": title,
        "count": count,
        "ratio": ratio,
        "active": active,
        "kind": kind,
        "color": color.value,
        "coord": {"x": x, "y": y},
        "meta": meta,
        "tags": tags,
        "unique_nums": unique_nums,
        "scores": scores,
        "when": when.isoformat(),
        "at": at.isoformat(),
        "maybe": maybe,
    }
    loaded = loader_of(_Record)(payload)
    assert isinstance(loaded, _Record)
    assert loaded.title == title
    assert loaded.count == count
    assert loaded.ratio == ratio
    assert loaded.active is active
    assert loaded.kind == kind
    assert loaded.color is color
    assert loaded.coord == _Coord(x, y)
    assert loaded.meta == meta
    assert loaded.tags == tags
    assert loaded.unique_nums == set(unique_nums)
    assert loaded.scores == tuple(scores)
    assert loaded.when == when
    assert loaded.at == at
    assert loaded.maybe == maybe


@given(value=_json_value)
def test_schema_loader_rejects_arbitrary_json_with_output_error(value: object) -> None:
    load = loader_of(_Record)
    try:
        loaded = load(value)
    except OutputError:
        return
    assert isinstance(loaded, _Record)


# -- 3. Request merging and case-insensitive headers -----------------------------------


@given(base=_json_dict, extra=_json_dict)
def test_merge_is_immutable_and_preserves_none(
    base: dict[str, object], extra: dict[str, object]
) -> None:
    base_snapshot = copy_json(base)
    extra_snapshot = copy_json(extra)
    merged = merge(copy_json(base), extra)
    # Mutating merged must not affect either original input.
    merged["__sentinel__"] = {"mutated": True}
    for val in merged.values():
        if isinstance(val, dict):
            val["__inner__"] = 1
        elif isinstance(val, list):
            val.append("__item__")
    assert base == base_snapshot
    assert extra == extra_snapshot
    # None values in extra explicitly overwrite as JSON null.
    fresh = merge(copy_json(base), extra)
    for key, val in extra.items():
        if val is None:
            assert key in fresh
            assert fresh[key] is None


@given(
    key=_ident,
    v1=_text,
    v2=_text,
)
def test_model_headers_merge_case_insensitively(key: str, v1: str, v2: str) -> None:
    provider = ai.anthropic("k")
    model = provider.model("m", headers={key.upper(): v1})
    merged = model.with_options(headers={key.lower(): v2})
    assert merged.defaults.get("headers") == {key.lower(): v2}
    req = model.request("hi", headers={key.title(): v2})
    assert req.headers[key.lower()] == v2
    assert sum(1 for k in req.headers if k.lower() == key.lower()) == 1


# -- 4. Audio.to_wav() invariants ------------------------------------------------------


@given(
    pcm=st.binary(max_size=256),
    rate=st.integers(min_value=8000, max_value=96000),
    channels=st.integers(min_value=1, max_value=8),
    endian=st.sampled_from(["little", "big"]),
)
def test_audio_to_wav_header_invariants(pcm: bytes, rate: int, channels: int, endian: str) -> None:
    audio = Audio(pcm, f"audio/L16;rate={rate};channels={channels};endian={endian}")
    wav = audio.to_wav()
    assert wav.media_type == "audio/wav"
    data = wav.data
    assert len(data) >= 44
    (
        riff,
        riff_size,
        wave,
        fmt,
        fmt_size,
        audio_fmt,
        ch,
        sr,
        byte_rate,
        block,
        bits,
        data_tag,
        ds,
    ) = struct.unpack_from("<4sI4s4sIHHIIHH4sI", data)
    assert riff == b"RIFF"
    assert wave == b"WAVE"
    assert fmt == b"fmt "
    assert fmt_size == 16
    assert audio_fmt == 1
    assert ch == channels
    assert sr == rate
    assert block == channels * 2
    assert byte_rate == rate * block
    assert bits == 16
    assert data_tag == b"data"
    assert riff_size == len(data) - 8
    expected_pcm_len = len(pcm) - (len(pcm) % 2) if endian == "big" else len(pcm)
    assert ds == expected_pcm_len
    assert len(data) == 44 + expected_pcm_len + (expected_pcm_len % 2)


# -- 5. Pricing and Tally invariants ---------------------------------------------------

_tok = st.integers(min_value=0, max_value=2_000_000)


@given(
    inp=_tok,
    out=_tok,
    cache_read=_tok,
    cache_write=_tok,
    reasoning=_tok,
)
def test_prices_cost_non_negative_and_batch_half(
    inp: int, out: int, cache_read: int, cache_write: int, reasoning: int
) -> None:
    usage = Usage(
        input=inp,
        output=out,
        cache_read=cache_read,
        cache_write=cache_write,
        reasoning=reasoning,
    )
    normal = prices.cost("claude-opus-5-5", usage)
    batched = prices.cost("claude-opus-5-5", usage, batch=True)
    assert normal is not None
    assert batched is not None
    assert normal.input >= 0
    assert normal.output >= 0
    assert normal.cache_read >= 0
    assert normal.cache_write >= 0
    assert normal.total >= 0
    assert batched.total == normal.total / Decimal(2)


class _TallyMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.limit = Decimal("0.50")
        self.tally = prices.Tally(limit=self.limit)
        self.was_blocked = False

    @rule(
        inp=st.integers(min_value=0, max_value=50_000),
        out=st.integers(min_value=0, max_value=50_000),
    )
    def record_priced(self, inp: int, out: int) -> None:
        self.tally("claude-opus-5-5", Usage(input=inp, output=out))

    @rule(
        inp=st.integers(min_value=1, max_value=1000),
        out=st.integers(min_value=1, max_value=1000),
    )
    def record_unpriced(self, inp: int, out: int) -> None:
        self.tally("unknown-model-xyz", Usage(input=inp, output=out))

    @invariant()
    def tally_invariants_hold(self) -> None:
        assert self.tally.total == sum((c.total for c in self.tally.by_model.values()), Decimal(0))
        assert self.tally.left == max(self.limit - self.tally.total, Decimal(0))
        if self.was_blocked:
            assert self.tally.blocked
        if self.tally.blocked:
            self.was_blocked = True


TestTallyStateMachine = _TallyMachine.TestCase


# -- 6. Streaming byte-boundary splitting ----------------------------------------------


def _encode_aws_frame(headers: dict[str, str], payload: bytes) -> bytes:
    header_bytes = bytearray()
    for name, value in headers.items():
        nb = name.encode()
        vb = value.encode()
        header_bytes.append(len(nb))
        header_bytes.extend(nb)
        header_bytes.append(7)  # string header
        header_bytes.extend(len(vb).to_bytes(2, "big"))
        header_bytes.extend(vb)
    total = 12 + len(header_bytes) + len(payload) + 4
    prelude = struct.pack(">II", total, len(header_bytes))
    prelude_crc = zlib.crc32(prelude)
    body = prelude + struct.pack(">I", prelude_crc) + bytes(header_bytes) + payload
    return body + struct.pack(">I", zlib.crc32(body))


def _split_bytes(data: bytes, cuts: list[int]) -> list[bytes]:
    points = sorted({c for c in cuts if 0 < c < len(data)})
    out: list[bytes] = []
    prev = 0
    for p in points:
        out.append(data[prev:p])
        prev = p
    out.append(data[prev:])
    return out


@given(
    frames=st.lists(
        st.tuples(
            st.dictionaries(
                st.text(alphabet="abcdefghijklmnopqrstuvwxyz:-", min_size=1, max_size=12),
                st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", max_size=16),
                max_size=3,
            ),
            st.binary(max_size=48),
        ),
        min_size=1,
        max_size=4,
    ),
    cuts=st.lists(st.integers(min_value=1, max_value=300), max_size=16),
)
def test_event_stream_independent_of_chunk_boundaries(
    frames: list[tuple[dict[str, str], bytes]], cuts: list[int]
) -> None:
    raw = b"".join(_encode_aws_frame(h, p) for h, p in frames)

    async def collect(chunks: list[bytes]) -> list[tuple[dict[str, object], bytes]]:
        async def gen():
            for ch in chunks:
                yield ch

        return [item async for item in event_stream(gen())]

    whole = asyncio.run(collect([raw]))
    split = asyncio.run(collect(_split_bytes(raw, cuts)))
    assert whole == frames
    assert split == whole


@given(
    pieces=st.lists(st.text(max_size=16), min_size=1, max_size=6),
    cuts=st.lists(st.integers(min_value=1, max_value=400), max_size=12),
)
def test_sse_stream_independent_of_byte_boundaries(pieces: list[str], cuts: list[int]) -> None:
    from stario.json import dumps as json_dumps

    events = [
        {"type": "message_start", "message": {"id": "m1", "model": "claude", "usage": {}}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        *(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": piece},
            }
            for piece in pieces
        ),
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
        {"type": "message_stop"},
    ]
    sse_bytes = b"".join(
        f"event: {ev['type']}\ndata: {json_dumps(ev)}\n\n".encode() for ev in events
    )
    chunks = _split_bytes(sse_bytes, cuts)

    async def run_once(parts: list[bytes]) -> str:
        canned = Canned()
        canned.add(Answer(raw=b"".join(parts), headers={"content-type": "text/event-stream"}))
        async with (
            ai.anthropic("k", transport=canned.transport) as p,
            p.model("claude").stream("hi") as s,
        ):
            return (await s.final()).text

    # Also verify splitting through a chunked async response matches the whole answer.
    async def run_chunked(parts: list[bytes]) -> str:
        from stario import App, Context, Route, Writer
        from stario.http.client import AppTransport

        app = App()

        async def handler(c: Context, w: Writer) -> None:
            w.headers.set("content-type", "text/event-stream")
            w.write_headers(200)
            for part in parts:
                w.write(part)
                await asyncio.sleep(0)
            w.end()

        app.add(Route("POST /v1/messages"), handler)
        async with (
            ai.anthropic("k", transport=AppTransport(app)) as p,
            p.model("claude").stream("hi") as s,
        ):
            return (await s.final()).text

    expected = "".join(pieces)
    assert asyncio.run(run_once(chunks)) == expected
    assert asyncio.run(run_chunked(chunks)) == expected


# -- 7. Utility invariants -------------------------------------------------------------


@given(names=st.lists(st.text(max_size=120), max_size=20))
def test_mcp_unique_always_unique_and_bounded(names: list[str]) -> None:
    taken: set[str] = set()
    results = [_unique(name, taken) for name in names]
    assert len(results) == len(set(results))
    assert all(len(r) <= 64 for r in results)


@given(text=st.text(max_size=100))
def test_parse_arguments_never_raises(text: str) -> None:
    args, invalid = parse_arguments(text)
    assert isinstance(args, dict)
    if text == "":
        assert args == {}
        assert invalid is None
    elif invalid is None:
        assert isinstance(args, dict)
    else:
        assert args == {}
        assert invalid == text


@given(
    ra=st.one_of(st.none(), _text),
    ms=st.one_of(st.none(), _text),
)
def test_parse_retry_after_returns_none_or_finite_float(ra: str | None, ms: str | None) -> None:
    headers: dict[str, str] = {}
    if ra is not None:
        headers["retry-after"] = ra
    if ms is not None:
        headers["retry-after-ms"] = ms
    val = parse_retry_after(headers)
    assert val is None or (isinstance(val, float) and math.isfinite(val))
