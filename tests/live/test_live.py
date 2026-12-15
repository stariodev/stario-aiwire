"""Live calls to the real vendors. Skipped unless `AIWIRE_LIVE=1`.

```bash
AIWIRE_LIVE=1 ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GEMINI_API_KEY=... uv run pytest tests/live -v
```

Each vendor is skipped when its key is missing. The prompts are tiny (a
run costs well under $0.10). Media (images, speech, transcription) runs
only with `AIWIRE_LIVE_MEDIA=1`; batches with `AIWIRE_LIVE_BATCH=1` (a batch is
created and cancelled at once). Pick models with `AIWIRE_<VENDOR>_MODEL`: the
defaults below are cheap models from the vendors' price pages of
10 December 2026.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

import pytest

import stario_aiwire as ai

pytestmark = pytest.mark.skipif(os.environ.get("AIWIRE_LIVE") != "1", reason="set AIWIRE_LIVE=1")

VENDORS: dict[str, tuple[str, str, str]] = {
    # name: (key variable, chat model, embedding model or "")
    "anthropic": ("ANTHROPIC_API_KEY", "claude-haiku-5-5", ""),
    "openai": ("OPENAI_API_KEY", "gpt-5-mini", "text-embedding-3-small"),
    "gemini": ("GEMINI_API_KEY", "gemini-3.5-flash-lite", "gemini-embedding-001"),
}


def model_of(vendor: str) -> str:
    return os.environ.get(f"AIWIRE_{vendor.upper()}_MODEL", VENDORS[vendor][1])


def vendors() -> list[Any]:
    out = []
    for name, (key, _, _) in VENDORS.items():
        out.append(
            pytest.param(
                name, marks=pytest.mark.skipif(not os.environ.get(key), reason=f"no {key}")
            )
        )
    return out


@dataclass
class Moon:
    name: str
    planet: Literal["Jupiter", "Saturn", "other"]


@ai.tool
def add(a: int, b: int) -> int:
    """Add two whole numbers."""
    return a + b


@pytest.fixture(params=vendors())
async def model(request: pytest.FixtureRequest) -> Any:
    async with ai.connect(f"{request.param}:{model_of(request.param)}", max_tokens=2048) as m:
        yield m


async def test_generate(model: ai.Model) -> None:
    reply = await model.generate("Reply with the single word: pong")
    assert "pong" in reply.text.lower()
    assert reply.stop == "end"
    assert reply.usage.input > 0
    assert reply.usage.output > 0
    assert reply.raw


async def test_stream_matches_generate(model: ai.Model) -> None:
    async with model.stream("Count from 1 to 5, digits separated by spaces.") as s:
        text = "".join([t async for t in s.text()])
    assert "1 2 3 4 5" in text
    assert s.reply.text == text
    assert s.reply.usage.output > 0


async def test_cancelled_stream_keeps_a_partial_reply(model: ai.Model) -> None:
    async with model.stream("Write 200 words about the sea.") as s:
        async for _ in s.text():
            break
    assert s.reply.stop == "cancelled"


async def test_tool_loop(model: ai.Model) -> None:
    run = await model.run("Use the add tool to add 1234 and 4321. Say only the sum.", tools=[add])
    assert "5555" in run.text
    assert run.steps >= 2


async def test_streamed_tool_call(model: ai.Model) -> None:
    async with model.stream("Use the add tool for 2 + 3.", tools=[add], tool_choice="add") as s:
        reply = await s.final()
    assert reply.tool_calls[0].arguments == {"a": 2, "b": 3}


async def test_extract(model: ai.Model) -> None:
    moon = await model.extract(Moon, "Name the largest moon of Jupiter.")
    assert moon.name.lower() == "ganymede"
    assert moon.planet == "Jupiter"


async def test_thinking_replays_in_a_tool_loop(model: ai.Model) -> None:
    run = await model.run(
        "Think, then use add for 17 + 25, then say the sum.",
        tools=[add],
        effort="low",
        thinking=True,
    )
    assert "42" in run.text


async def test_count_tokens(model: ai.Model) -> None:
    if model.provider.name == "openai" and not os.environ.get("AIWIRE_OPENAI_COUNT"):
        pytest.skip("set AIWIRE_OPENAI_COUNT=1 to call /responses/input_tokens")
    assert int(await model.count_tokens("Hello there")) > 0


@pytest.mark.parametrize("vendor", ["openai", "gemini"])
async def test_embeddings(vendor: str) -> None:
    key, _, embedder = VENDORS[vendor]
    if not os.environ.get(key):
        pytest.skip(f"no {key}")
    async with ai.connect(f"{vendor}:{embedder}") as m:
        out = await m.embed(["cat", "dog", "car"], batch_size=2)
    assert len(out) == 3
    assert len(out[0]) > 100


@pytest.mark.skipif(os.environ.get("AIWIRE_LIVE_BATCH") != "1", reason="set AIWIRE_LIVE_BATCH=1")
async def test_batch_create_get_cancel(model: ai.Model) -> None:
    batch = await model.batch({"a": "Say a", "b": "Say b"})
    assert batch.state == "running"
    again = await model.provider.batches.get(batch)
    assert again.id == batch.id
    cancelled = await model.provider.batches.cancel(batch)
    assert cancelled.state in ("cancelling", "cancelled", "done")


@pytest.mark.skipif(os.environ.get("AIWIRE_LIVE_MEDIA") != "1", reason="set AIWIRE_LIVE_MEDIA=1")
async def test_speech_then_transcript() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("no OPENAI_API_KEY")
    async with ai.openai() as p:
        audio = await p.model("gpt-4o-mini-tts").speak("The quick brown fox.", voice="coral")
        text = await p.model("gpt-4o-mini-transcribe").transcribe(audio)
    assert "fox" in text.text.lower()


async def test_fallback_to_a_working_model() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("no ANTHROPIC_API_KEY")
    broken = ai.anthropic(base_url="http://127.0.0.1:9", max_retries=0).model("x")
    async with ai.connect(f"anthropic:{model_of('anthropic')}") as good:
        reply = await ai.fallback(broken, good).generate("Reply with: ok")
    assert "ok" in reply.text.lower()


# -- Databricks ------------------------------------------------------------------------
#
# Runs when DATABRICKS_HOST and a credential are set (DATABRICKS_TOKEN, or
# DATABRICKS_CLIENT_ID and DATABRICKS_CLIENT_SECRET), or inside a Databricks
# notebook or job. Endpoint names: AIWIRE_DATABRICKS_MODEL (Chat Completions,
# default databricks-claude-sonnet-5), AIWIRE_DATABRICKS_EMBED (default
# databricks-gte-large-en), AIWIRE_DATABRICKS_GATEWAY_MODEL (the AI Gateway's
# Anthropic route, default system.ai.claude-haiku-5-5).

on_databricks = pytest.mark.skipif(
    not (
        os.environ.get("DATABRICKS_RUNTIME_VERSION")
        or (
            os.environ.get("DATABRICKS_HOST")
            and (
                os.environ.get("DATABRICKS_TOKEN")
                or os.environ.get("DATABRICKS_CLIENT_SECRET")
                or os.environ.get("DATABRICKS_CONFIG_PROFILE")
            )
        )
    ),
    reason="no Databricks workspace",
)


@pytest.mark.parametrize("gateway", [False, True])
@on_databricks
async def test_databricks_chat_stream_and_tools(gateway: bool) -> None:
    name = os.environ.get("AIWIRE_DATABRICKS_MODEL", "databricks-claude-sonnet-5")
    if gateway:
        name = os.environ.get(
            "AIWIRE_DATABRICKS_GATEWAY_CHAT", "system.ai." + name.removeprefix("databricks-")
        )
    async with ai.databricks(gateway=gateway) as p:
        model = p.model(name, max_tokens=512)
        reply = await model.generate("Reply with the single word: pong")
        assert "pong" in reply.text.lower()
        assert reply.usage.input > 0
        async with model.stream("Count from 1 to 5, digits separated by spaces.") as s:
            text = "".join([t async for t in s.text()])
        assert "1 2 3 4 5" in text
        run = await model.run("What is 17 + 25? Use the add tool.", tools=[add])
        assert "42" in run.text
        assert run.steps >= 2


@on_databricks
async def test_databricks_embeddings() -> None:
    name = os.environ.get("AIWIRE_DATABRICKS_EMBED", "databricks-gte-large-en")
    async with ai.databricks() as p:
        vectors = await p.model(name).embed(["moon", "planet"])
    assert len(vectors.vectors) == 2
    assert len(vectors.vectors[0]) > 100


@on_databricks
async def test_databricks_anthropic_gateway_stream_and_tools() -> None:
    name = os.environ.get("AIWIRE_DATABRICKS_GATEWAY_MODEL", "system.ai.claude-haiku-5-5")
    async with ai.databricks(api="anthropic") as p:
        model = p.model(name, max_tokens=512)
        async with model.stream("Count from 1 to 5, digits separated by spaces.") as s:
            text = "".join([t async for t in s.text()])
        assert "1 2 3 4 5" in text
        run = await model.run("What is 17 + 25? Use the add tool.", tools=[add])
        assert "42" in run.text
