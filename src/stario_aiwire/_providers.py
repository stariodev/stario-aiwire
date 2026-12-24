"""One function per vendor, and `connect("vendor:model")`.

Each function reads the vendor's usual environment variable when no key is
passed, and its base URL variable when one exists. Four wire protocols
serve all of them: Anthropic Messages, OpenAI Responses, Gemini
generateContent, and OpenAI Chat Completions for everyone who copies it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict, Unpack

from stario_aiwire._errors import AIWireError
from stario_aiwire._provider import Middleware, Model, Options, Provider, check_options
from stario_aiwire.vendors.anthropic import API_VERSION as ANTHROPIC_VERSION
from stario_aiwire.vendors.anthropic import AnthropicAdapter
from stario_aiwire.vendors.chat import ChatAdapter
from stario_aiwire.vendors.gemini import GeminiAdapter
from stario_aiwire.vendors.openai import ResponsesAdapter


class Settings(TypedDict, total=False):
    """Connection settings every provider function takes (see `Provider`)."""

    headers: NotRequired[Mapping[str, str] | None]
    params: NotRequired[Mapping[str, str] | None]
    middleware: NotRequired[Sequence[Middleware]]
    attempt_middleware: NotRequired[Sequence[Middleware]]
    timeout: NotRequired[float | None]
    stream_timeout: NotRequired[float | None]
    stall_timeout: NotRequired[float | None]
    max_retries: NotRequired[int]
    max_response_bytes: NotRequired[int | None]
    transport: NotRequired[Any]
    shared: NotRequired[bool | None]
    on_usage: NotRequired[Any]
    max_concurrency: NotRequired[int | None]
    tokens_per_minute: NotRequired[int | None]
    tracer: NotRequired[Any]


# Where each vendor's console makes a key: shown when none is found.
_KEY_PAGES = {
    "ANTHROPIC_API_KEY": "https://console.anthropic.com/settings/keys",
    "OPENAI_API_KEY": "https://platform.openai.com/api-keys",
    "GEMINI_API_KEY": "https://aistudio.google.com/apikey",
    "OPENROUTER_API_KEY": "https://openrouter.ai/keys",
    "GROQ_API_KEY": "https://console.groq.com/keys",
    "DEEPSEEK_API_KEY": "https://platform.deepseek.com/api_keys",
    "XAI_API_KEY": "https://console.x.ai",
    "MISTRAL_API_KEY": "https://console.mistral.ai/api-keys",
    "TOGETHER_API_KEY": "https://api.together.ai/settings/api-keys",
    "FIREWORKS_API_KEY": "https://fireworks.ai/account/api-keys",
    "CEREBRAS_API_KEY": "https://cloud.cerebras.ai",
}


def _key(api_key: str | None, *names: str, required: bool = True) -> str | None:
    if api_key:
        return api_key
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    if required:
        where = _KEY_PAGES.get(names[0])
        tail = f" (make one at {where})" if where else ""
        raise AIWireError(f"no API key: pass api_key= or set {' or '.join(names)}{tail}")
    return None


def anthropic(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    betas: Sequence[str] = (),
    anthropic_version: str = ANTHROPIC_VERSION,
    **settings: Unpack[Settings],
) -> Provider:
    """Anthropic (Claude). Key: `ANTHROPIC_API_KEY`, or `ANTHROPIC_AUTH_TOKEN` as a bearer token.

    `betas` become the `anthropic-beta` header on every request.
    """
    bearer = False
    if not api_key and not os.environ.get("ANTHROPIC_API_KEY"):
        token = os.environ.get("ANTHROPIC_AUTH_TOKEN")
        if token:
            api_key, bearer = token, True
    key = _key(api_key, "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
    return Provider(
        AnthropicAdapter(betas=betas, bearer=bearer, anthropic_version=anthropic_version),
        base_url=base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com",
        api_key=key,
        **settings,
    )


def openai(
    api_key: str | None = None,
    *,
    base_url: str | None = None,
    api: Literal["responses", "chat"] = "responses",
    organization: str | None = None,
    project: str | None = None,
    **settings: Unpack[Settings],
) -> Provider:
    """OpenAI. Key: `OPENAI_API_KEY`. The Responses API by default; `api="chat"`
    for Chat Completions."""
    key = _key(api_key, "OPENAI_API_KEY")
    headers = dict(settings.pop("headers", None) or {})
    if organization or os.environ.get("OPENAI_ORG_ID"):
        headers["openai-organization"] = organization or os.environ["OPENAI_ORG_ID"]
    if project or os.environ.get("OPENAI_PROJECT_ID"):
        headers["openai-project"] = project or os.environ["OPENAI_PROJECT_ID"]
    adapter: Any = (
        ResponsesAdapter()
        if api == "responses"
        else ChatAdapter(
            "openai-chat",
            max_tokens_field="max_completion_tokens",
            system_role="developer",
            base64_embeddings=True,
        )
    )
    return Provider(
        adapter,
        base_url=base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        api_key=key,
        headers=headers,
        name="openai",
        **settings,
    )


def gemini(
    api_key: str | None = None, *, base_url: str | None = None, **settings: Unpack[Settings]
) -> Provider:
    """Google Gemini API. Key: `GEMINI_API_KEY` or `GOOGLE_API_KEY`."""
    return Provider(
        GeminiAdapter(),
        base_url=base_url or "https://generativelanguage.googleapis.com",
        api_key=_key(api_key, "GEMINI_API_KEY", "GOOGLE_API_KEY"),
        **settings,
    )


def compatible(
    base_url: str,
    api_key: str | None = None,
    *,
    name: str = "compatible",
    max_tokens_field: str = "max_tokens",
    system_role: str = "system",
    stream_usage: bool = True,
    **settings: Unpack[Settings],
) -> Provider:
    """Any OpenAI-compatible Chat Completions server: vLLM, LM Studio, llama.cpp, a gateway."""
    return Provider(
        ChatAdapter(
            name,
            max_tokens_field=max_tokens_field,
            system_role=system_role,
            stream_usage=stream_usage,
        ),
        base_url=base_url,
        api_key=api_key,
        name=name,
        **settings,
    )


def _chat_preset(
    name: str,
    url: str,
    env: str,
    *,
    max_tokens_field: str = "max_tokens",
    stream_usage: bool = True,
    doc: str,
) -> Callable[..., Provider]:
    def make(
        api_key: str | None = None, *, base_url: str | None = None, **settings: Unpack[Settings]
    ) -> Provider:
        return compatible(
            base_url or url,
            _key(api_key, env),
            name=name,
            max_tokens_field=max_tokens_field,
            stream_usage=stream_usage,
            **settings,
        )

    make.__name__ = make.__qualname__ = name
    make.__doc__ = f"{doc} Key: `{env}`."
    return make


openrouter = _chat_preset(
    "openrouter",
    "https://openrouter.ai/api/v1",
    "OPENROUTER_API_KEY",
    doc="OpenRouter: hundreds of models behind one key.",
)
groq = _chat_preset(
    "groq",
    "https://api.groq.com/openai/v1",
    "GROQ_API_KEY",
    max_tokens_field="max_completion_tokens",
    doc="Groq.",
)
deepseek = _chat_preset("deepseek", "https://api.deepseek.com", "DEEPSEEK_API_KEY", doc="DeepSeek.")
xai = _chat_preset("xai", "https://api.x.ai/v1", "XAI_API_KEY", doc="xAI (Grok).")
mistral = _chat_preset(
    "mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", stream_usage=False, doc="Mistral."
)
together = _chat_preset(
    "together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", doc="Together AI."
)
fireworks = _chat_preset(
    "fireworks", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", doc="Fireworks AI."
)
cerebras = _chat_preset(
    "cerebras",
    "https://api.cerebras.ai/v1",
    "CEREBRAS_API_KEY",
    max_tokens_field="max_completion_tokens",
    doc="Cerebras.",
)


def ollama(base_url: str | None = None, **settings: Unpack[Settings]) -> Provider:
    """A local Ollama server (`OLLAMA_HOST`, default `http://localhost:11434`). No key."""
    host = base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if "://" not in host:
        host = f"http://{host}"
    host = host.rstrip("/")
    if not host.endswith("/v1"):
        host += "/v1"
    return compatible(host, None, name="ollama", **settings)


def _cloud(name: str, **fixed: Any) -> Callable[..., Provider]:
    """A cloud factory, imported on first use (`stario_aiwire._clouds`)."""

    def make(*args: Any, **kwargs: Any) -> Provider:
        from stario_aiwire import _clouds

        return getattr(_clouds, name)(*args, **fixed, **kwargs)

    make.__name__ = make.__qualname__ = name
    return make


PROVIDERS: dict[str, Callable[..., Provider]] = {
    "anthropic": anthropic,
    "openai": openai,
    "gemini": gemini,
    "openrouter": openrouter,
    "groq": groq,
    "deepseek": deepseek,
    "xai": xai,
    "mistral": mistral,
    "together": together,
    "fireworks": fireworks,
    "cerebras": cerebras,
    "ollama": ollama,
    "azure": _cloud("azure"),
    "azure-anthropic": _cloud("azure_anthropic"),
    "bedrock": _cloud("bedrock"),
    "vertex": _cloud("vertex"),
    "vertex-anthropic": _cloud("vertex", publisher="anthropic"),
    "databricks": _cloud("databricks"),
}


def provider(name: str, **kwargs: Any) -> Provider:
    """A provider by name: `provider("groq")`."""
    try:
        make = PROVIDERS[name]
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; known: {', '.join(PROVIDERS)}") from None
    return make(**kwargs)


def connect(
    spec: str, *, settings: Mapping[str, Any] | None = None, **defaults: Unpack[Options]
) -> Model:
    """A model with its own provider, from `"vendor:model"`.

    `settings` are the keyword arguments of the vendor's provider function:
    connection settings and its own (`{"host": ..., "api": "anthropic"}` for
    `databricks`, `{"region": "eu-west-1"}` for `bedrock`).

    ```python
    async with ai.connect("anthropic:claude-opus-5-5", effort="low") as model:
        reply = await model.generate("Hi")
    ```

    The model closes its provider when the block ends. Everything after the
    first `:` is the model name, so `"ollama:llama3.3:70b"` and
    `"openrouter:anthropic/claude-opus-5-5"` work.
    """
    vendor, sep, name = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"{spec!r}: write it as 'vendor:model', e.g. 'openai:gpt-6.2-sol'")
    check_options(defaults)
    owner = provider(vendor, **(settings or {}))
    return Model(owner, name, defaults, owns_provider=True)
