"""stario-aiwire: model vendor APIs on Stario's HTTP/2 client.

```python
import stario_aiwire as ai

async with ai.anthropic() as claude:
    model = claude.model("claude-opus-5-5")
    reply = await model.generate("Name three moons of Jupiter.")
    print(reply.text)
```

Names load on first use (PEP 562): `import stario_aiwire` costs almost
nothing, and a process pays for what it calls.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.4.0"

if TYPE_CHECKING:
    from stario_aiwire._batches import Batch, BatchCounts, Batches, BatchResult
    from stario_aiwire._clouds import azure, azure_anthropic, bedrock, databricks, vertex
    from stario_aiwire._errors import (
        AIWireError,
        APIError,
        AuthenticationError,
        BadRequestError,
        IncompleteError,
        OutputError,
        OverloadedError,
        RateLimitError,
        RefusalError,
        ServerError,
        StreamEndedError,
        UnsupportedError,
    )
    from stario_aiwire._fallback import Fallback, fallback
    from stario_aiwire._parts import (
        Audio,
        Document,
        Image,
        Message,
        Part,
        Prompt,
        Text,
        Thinking,
        ToolCall,
        ToolResult,
        VendorBlock,
        assistant,
        system,
        user,
    )
    from stario_aiwire._provider import Model, Options, Provider, Stream, retrying, throttle
    from stario_aiwire._providers import (
        PROVIDERS,
        anthropic,
        cerebras,
        compatible,
        connect,
        deepseek,
        fireworks,
        gemini,
        groq,
        mistral,
        ollama,
        openai,
        openrouter,
        provider,
        together,
        xai,
    )
    from stario_aiwire._request import Request
    from stario_aiwire._results import (
        Embeddings,
        Event,
        Images,
        ModelInfo,
        Reply,
        Run,
        Stop,
        TextDelta,
        ThinkingDelta,
        TokenCount,
        ToolCallDelta,
        Transcript,
        Usage,
        VendorEvent,
    )
    from stario_aiwire._schema import schema_of
    from stario_aiwire._store import dumps, loads, pending_calls
    from stario_aiwire._tools import Tool, call_tools, tool

_NAMES = {
    "stario_aiwire._errors": (
        "APIError",
        "AuthenticationError",
        "BadRequestError",
        "IncompleteError",
        "AIWireError",
        "OutputError",
        "OverloadedError",
        "RateLimitError",
        "RefusalError",
        "ServerError",
        "StreamEndedError",
        "UnsupportedError",
    ),
    "stario_aiwire._fallback": ("Fallback", "fallback"),
    "stario_aiwire._clouds": ("azure", "azure_anthropic", "bedrock", "databricks", "vertex"),
    "stario_aiwire._batches": ("Batch", "BatchCounts", "BatchResult", "Batches"),
    "stario_aiwire._parts": (
        "Audio",
        "Document",
        "Image",
        "Message",
        "Part",
        "Prompt",
        "Text",
        "Thinking",
        "ToolCall",
        "ToolResult",
        "VendorBlock",
        "assistant",
        "system",
        "user",
    ),
    "stario_aiwire._provider": ("Model", "Options", "Provider", "Stream", "retrying", "throttle"),
    "stario_aiwire._providers": (
        "PROVIDERS",
        "anthropic",
        "cerebras",
        "compatible",
        "connect",
        "deepseek",
        "fireworks",
        "gemini",
        "groq",
        "mistral",
        "ollama",
        "openai",
        "openrouter",
        "provider",
        "together",
        "xai",
    ),
    "stario_aiwire._request": ("Request",),
    "stario_aiwire._results": (
        "Embeddings",
        "Event",
        "Images",
        "ModelInfo",
        "Reply",
        "Run",
        "Stop",
        "TextDelta",
        "ThinkingDelta",
        "TokenCount",
        "ToolCallDelta",
        "Transcript",
        "Usage",
        "VendorEvent",
    ),
    "stario_aiwire._schema": ("schema_of",),
    "stario_aiwire._tools": ("Tool", "call_tools", "tool"),
    "stario_aiwire._store": ("dumps", "loads", "pending_calls"),
}
_WHERE = {name: module for module, names in _NAMES.items() for name in names}

__all__ = sorted(_WHERE)


if not TYPE_CHECKING:  # the type checker reads the imports above: a misspelled name fails

    def __getattr__(name: str) -> Any:
        module = _WHERE.get(name)
        if module is None:
            raise AttributeError(f"module 'stario_aiwire' has no attribute {name!r}")
        value = getattr(import_module(module), name)
        globals()[name] = value
        return value


def __dir__() -> list[str]:
    return [*__all__, "__version__"]
