"""Providers on the cloud hosts: Azure OpenAI, Claude in Microsoft Foundry,
Amazon Bedrock, Google Vertex AI, and Databricks.

Each function takes the connection settings every provider takes. A key,
when there is one, goes in a header. Without a key, the host's own
credentials are found the way its SDKs find them (`stario_aiwire.auth`):
Entra ID for Azure, the AWS credential chain and SigV4 for Bedrock,
Application Default Credentials for Vertex, the Databricks unified auth
chain for Databricks. Your own `middleware` and
`attempt_middleware` run first; the credential layer runs after them.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any, Literal, Unpack

from stario_aiwire._errors import AIWireError, APIError, UnsupportedError
from stario_aiwire._parts import Audio, Message, Text, Thinking
from stario_aiwire._provider import Provider
from stario_aiwire._providers import Settings
from stario_aiwire._request import Request
from stario_aiwire._results import Reply
from stario_aiwire.vendors._base import no_field, own, vendor_error
from stario_aiwire.vendors.anthropic import API_VERSION as ANTHROPIC_VERSION
from stario_aiwire.vendors.anthropic import AnthropicAdapter
from stario_aiwire.vendors.bedrock import VERSION as BEDROCK_VERSION
from stario_aiwire.vendors.bedrock import BedrockAdapter
from stario_aiwire.vendors.chat import ChatAdapter
from stario_aiwire.vendors.gemini import GeminiAdapter
from stario_aiwire.vendors.openai import ResponsesAdapter
from stario_aiwire.vendors.vertex import (
    ANTHROPIC_VERSION as VERTEX_VERSION,
)
from stario_aiwire.vendors.vertex import (
    VertexAnthropicAdapter,
    VertexGeminiAdapter,
    vertex_host,
)

type Token = str | Callable[[], Any]


def _env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _layer(settings: Any, key: str, layer: Any) -> Any:
    """`settings` with `layer` after the user's own layers under `key`."""
    settings[key] = [*settings.get(key, ()), layer]
    return settings


# -- Azure ---------------------------------------------------------------------------


class _AzureKey:
    """Azure's `api-key` header, and errors named for Azure."""

    batches = False  # Azure's batch service differs from OpenAI's

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"api-key": api_key} if api_key else {}

    def error(self, status: int | None, data: Any, headers: Any) -> APIError:
        return vendor_error("azure", status, data, headers)


class AzureResponsesAdapter(_AzureKey, ResponsesAdapter):
    """OpenAI Responses on Azure OpenAI's v1 API."""


class AzureChatAdapter(_AzureKey, ChatAdapter):
    """OpenAI Chat Completions on Azure OpenAI's v1 API."""


def azure(
    resource: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    token: Token | None = None,
    api: Literal["responses", "chat"] = "responses",
    **settings: Unpack[Settings],
) -> Provider:
    """Azure OpenAI, v1 API (no `api-version`). The model is the deployment name.

    URL: `base_url` as given; else `AZURE_OPENAI_ENDPOINT` with `/openai/v1`
    added; else `https://{resource}.openai.azure.com/openai/v1` (`resource`
    or `AZURE_OPENAI_RESOURCE`). Auth, the first that is set: `api_key`
    (the `api-key` header), `token` (a bearer token, or a function, sync or
    async, that returns one), `AZURE_OPENAI_API_KEY`, else Entra ID
    (`auth.azure_token()`: a service principal from the environment, or the
    managed identity). `api="chat"` for Chat Completions.

    A missing endpoint raises at creation; missing credentials raise at the first call.
    """
    url = base_url
    if url is None:
        endpoint = _env("AZURE_OPENAI_ENDPOINT")
        name = resource or _env("AZURE_OPENAI_RESOURCE")
        if endpoint:
            url = endpoint.rstrip("/")
            if not url.endswith("/openai/v1"):
                url += "/openai/v1"
        elif name:
            url = f"https://{name}.openai.azure.com/openai/v1"
        else:
            raise AIWireError(
                "no Azure OpenAI endpoint: pass resource= or base_url=, "
                "or set AZURE_OPENAI_ENDPOINT or AZURE_OPENAI_RESOURCE"
            )
    key = api_key or (None if token is not None else _env("AZURE_OPENAI_API_KEY"))
    if key is None:
        _layer(settings, "middleware", _bearer(token, "azure"))
    adapter: Any = (
        AzureResponsesAdapter()
        if api == "responses"
        else AzureChatAdapter(
            "openai-chat",
            max_tokens_field="max_completion_tokens",
            system_role="developer",
            base64_embeddings=True,
        )
    )
    return Provider(adapter, base_url=url, api_key=key, name="azure", **settings)


def azure_anthropic(
    resource: str | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    token: Token | None = None,
    betas: Sequence[str] = (),
    anthropic_version: str = ANTHROPIC_VERSION,
    **settings: Unpack[Settings],
) -> Provider:
    """Claude in Microsoft Foundry. The model is the deployment name.

    URL: `base_url`, `ANTHROPIC_FOUNDRY_BASE_URL`, else
    `https://{resource}.services.ai.azure.com/anthropic` (`resource` or
    `ANTHROPIC_FOUNDRY_RESOURCE`). Auth: `api_key` (`x-api-key`), `token`,
    `ANTHROPIC_FOUNDRY_API_KEY`, else Entra ID (`auth.azure_token()`).

    A missing resource raises at creation; missing credentials raise at the first call.
    """
    url = base_url or _env("ANTHROPIC_FOUNDRY_BASE_URL")
    if url is None:
        name = resource or _env("ANTHROPIC_FOUNDRY_RESOURCE")
        if not name:
            raise AIWireError(
                "no Foundry resource: pass resource= or base_url=, or set "
                "ANTHROPIC_FOUNDRY_RESOURCE or ANTHROPIC_FOUNDRY_BASE_URL"
            )
        url = f"https://{name}.services.ai.azure.com/anthropic"
    key = api_key or (None if token is not None else _env("ANTHROPIC_FOUNDRY_API_KEY"))
    if key is None:
        _layer(settings, "middleware", _bearer(token, "azure"))
    adapter = AnthropicAdapter(betas=betas, anthropic_version=anthropic_version)
    adapter.batches = False  # not verified on Foundry: reach it with provider.send
    return Provider(adapter, base_url=url, api_key=key, name="azure-anthropic", **settings)


def _bearer(token: Token | None, cloud: str, credentials: Any = None) -> Any:
    """The middleware that sends `token`, or the cloud's own credentials."""
    from stario_aiwire import auth

    if token is None:
        token = auth.azure_token() if cloud == "azure" else auth.google_token(credentials)
    return auth.token(token)


# -- AWS -----------------------------------------------------------------------------


def bedrock(
    region: str | None = None,
    *,
    api_key: str | None = None,
    credentials: Any = None,
    profile: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    session_token: str | None = None,
    base_url: str | None = None,
    betas: Sequence[str] = (),
    anthropic_version: str = BEDROCK_VERSION,
    **settings: Unpack[Settings],
) -> Provider:
    """Claude on Amazon Bedrock (`bedrock-runtime`, InvokeModel).

    The model is a Bedrock model or inference profile id
    (`global.anthropic.claude-opus-5-5`) or its ARN. Region: `region`,
    `AWS_REGION`, `AWS_DEFAULT_REGION`, or the profile's `region`. Auth:
    `api_key` or `AWS_BEARER_TOKEN_BEDROCK` (a Bedrock API key, sent as a
    bearer token); else SigV4 with `credentials` (an `auth.AWSCredentials`
    or a function returning one) or the AWS chain (`auth.aws_credentials`,
    with `profile`), signed once per attempt. `access_key`, `secret_key` and
    `session_token` are a short way to pass `credentials`.

    A missing region raises at creation; missing credentials raise at the first call.
    """
    from stario_aiwire import auth

    if access_key or secret_key:
        if not (access_key and secret_key) or credentials is not None:
            raise AIWireError("pass access_key and secret_key together, and not with credentials=")
        credentials = auth.AWSCredentials(access_key, secret_key, session_token)

    region = region or auth.aws_region(profile)
    if not region:
        raise AIWireError("no AWS region: pass region= or set AWS_REGION")
    key = api_key
    if key is None and credentials is None and profile is None:
        key = _env("AWS_BEARER_TOKEN_BEDROCK")
    if key is None:
        _layer(
            settings,
            "attempt_middleware",
            auth.aws_sigv4(region, "bedrock", credentials, profile=profile),
        )
    return Provider(
        BedrockAdapter(betas=betas, anthropic_version=anthropic_version),
        base_url=base_url or f"https://bedrock-runtime.{region}.amazonaws.com",
        api_key=key,
        name="bedrock",
        **settings,
    )


# -- Google --------------------------------------------------------------------------


def vertex(
    project: str | None = None,
    region: str | None = None,
    *,
    publisher: Literal["google", "anthropic"] = "google",
    token: Token | None = None,
    credentials: Any = None,
    base_url: str | None = None,
    betas: Sequence[str] = (),
    anthropic_version: str = VERTEX_VERSION,
    **settings: Unpack[Settings],
) -> Provider:
    """Google Vertex AI: Gemini (`publisher="google"`) or Claude (`"anthropic"`).

    Project: `project` or `GOOGLE_CLOUD_PROJECT` (`ANTHROPIC_VERTEX_PROJECT_ID`
    for Claude). Region: `region`, `GOOGLE_CLOUD_LOCATION`, `CLOUD_ML_REGION`,
    else `global`. Auth: `token` (a bearer token, or a function, sync or
    async, that returns one), else `auth.google_token(credentials)`: a key
    file path or dict, or Application Default Credentials.

    A missing project raises at creation; missing credentials raise at the first call.
    """
    names = (
        ("GOOGLE_CLOUD_PROJECT", "ANTHROPIC_VERTEX_PROJECT_ID")
        if publisher == "anthropic"
        else ("GOOGLE_CLOUD_PROJECT",)
    )
    project = project or _env(*names)
    if not project:
        raise AIWireError(f"no Google Cloud project: pass project= or set {' or '.join(names)}")
    region = region or _env("GOOGLE_CLOUD_LOCATION", "CLOUD_ML_REGION") or "global"
    adapter: Any
    if publisher == "anthropic":
        adapter = VertexAnthropicAdapter(
            project, region, betas=betas, anthropic_version=anthropic_version
        )
    elif publisher == "google":
        if betas:
            raise ValueError("betas are Anthropic's: use publisher='anthropic'")
        adapter = VertexGeminiAdapter(project, region)
    else:
        raise ValueError(f"publisher must be 'google' or 'anthropic', not {publisher!r}")
    _layer(settings, "middleware", _bearer(token, "google", credentials))
    return Provider(adapter, base_url=base_url or vertex_host(region), name="vertex", **settings)


# -- Databricks ----------------------------------------------------------------------

DATABRICKS_APIS = ("chat", "responses", "open-responses", "anthropic", "gemini")


def _databricks_error(status: int | None, data: Any, headers: Any) -> APIError:
    """Databricks errors: `{"error_code", "message"}`, and a 429 body with
    `limit_type`, `limit`, `current` and `retry_after` (seconds) but no
    message and often no `Retry-After` header."""
    err = vendor_error("databricks", status, data, headers)
    if isinstance(data, dict):
        if not err.kind and data.get("error_code"):
            err.kind = str(data["error_code"])
        body_retry = data.get("retry_after")
        if (
            err.retry_after is None
            and isinstance(body_retry, int | float)
            and not isinstance(body_retry, bool)
        ):
            err.retry_after = float(body_retry)
        if data.get("limit_type") and err.message == "no message":
            err.message = (
                f"rate limit {data['limit_type']}: {data.get('current')} of {data.get('limit')}"
            )
            err.args = (err.message,)
    return err


class _DatabricksErrors:
    batches = False  # Databricks batch inference is a SQL job, not these routes
    body_retry_after = True

    def error(self, status: int | None, data: Any, headers: Any) -> APIError:
        return _databricks_error(status, data, headers)

    def models_request(self, cursor: str | None) -> Request:
        raise UnsupportedError(
            "Databricks lists endpoints in its REST API (GET /api/2.0/serving-endpoints): "
            "use provider.send or the workspace UI"
        )


class DatabricksChatAdapter(_DatabricksErrors, ChatAdapter):
    """Chat Completions on Databricks Model Serving or AI Gateway.

    - `stream` is always sent: Databricks streams unless told `false`.
      `stream_options` is not: Databricks' chat request has no such field.
    - One system message, first: a system message later in the
      conversation raises `UnsupportedError`.
    - Claude's reasoning arrives as content blocks (`{"type": "reasoning",
      "summary": [...]}`); it becomes `Thinking`, and the assistant message
      goes back exactly as it came, as Databricks asks, so the reasoning
      carries over between turns.
    """

    def __init__(self) -> None:
        super().__init__(
            "databricks", max_tokens_field="max_tokens", system_role="system", stream_usage=False
        )

    def chat_request(self, call: Any) -> Request:
        later = call.messages if call.system else call.messages[1:]
        if any(m.role == "system" for m in later):
            raise UnsupportedError(
                "Databricks takes one system message, first: put it in system= "
                "or at the start of the conversation"
            )
        req = super().chat_request(call)
        if not call.stream:
            req.body["stream"] = False
        return req

    def reply(self, data: Any) -> Reply:
        reply = super().reply(data)
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
        if not isinstance(content, list):
            return reply
        thoughts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "reasoning":
                summary = block.get("summary") or ()
                text = "".join(s.get("text") or "" for s in summary if isinstance(s, dict))
                thoughts.append(Thinking(text, self.vendor, block))
        if thoughts:
            reply.message = Message("assistant", (*thoughts, *reply.message.parts))
        return reply

    def _part(self, p: Any) -> dict[str, Any] | None:
        if type(p) is Audio:
            raise no_field(self.vendor, "audio input")
        return super()._part(p)

    def _assistant(self, m: Message) -> dict[str, Any] | None:
        for p in m.parts:
            raw = p.raw if type(p) is Text and p.vendor == self.vendor else None
            if isinstance(raw, dict) and isinstance(raw.get("content"), list):
                return {k: raw[k] for k in ("role", "content", "tool_calls") if raw.get(k)}
        thoughts = [p.raw for p in m.parts if type(p) is Thinking and own(p, self.vendor)]
        if thoughts:
            msg = super()._assistant(m) or {"role": "assistant"}
            blocks: list[Any] = list(thoughts)
            if isinstance(msg.get("content"), str) and msg["content"]:
                blocks.append({"type": "text", "text": msg["content"]})
            msg["content"] = blocks
            return msg
        return super()._assistant(m)


class DatabricksResponsesAdapter(_DatabricksErrors, ResponsesAdapter):
    """The Responses API on Databricks: OpenAI's models at `/responses`, the
    others (Claude, Gemini, open models) at `/open-responses`."""

    vendor = "databricks"

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}"} if api_key else {}

    def chat_request(self, call: Any) -> Request:
        req = super().chat_request(call)
        req.path = self.path
        return req


class DatabricksAnthropicAdapter(_DatabricksErrors, AnthropicAdapter):
    """Claude's own Messages API through the Databricks AI Gateway."""

    def __init__(self, betas: Sequence[str] = ()) -> None:
        super().__init__(betas=betas, bearer=True)


class DatabricksGeminiAdapter(_DatabricksErrors, GeminiAdapter):
    """Gemini's own API through the Databricks AI Gateway."""

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        return {"authorization": f"Bearer {api_key}"} if api_key else {}


def databricks(
    host: str | None = None,
    *,
    api: Literal["chat", "responses", "open-responses", "anthropic", "gemini"] = "chat",
    gateway: bool = False,
    base_url: str | None = None,
    token: Token | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    profile: str | None = None,
    betas: Sequence[str] = (),
    **settings: Unpack[Settings],
) -> Provider:
    """Models served by Databricks: pay-per-token Foundation Model APIs,
    external models, and your own serving endpoints.

    The model is the endpoint name (`databricks-claude-sonnet-5`,
    `databricks-gte-large-en`, your own) or, through the AI Gateway, the
    model service name (`system.ai.claude-opus-5-5`).

    - `api="chat"`: Chat Completions, every chat model, and `embed()`. At
      `/serving-endpoints`, or at the AI Gateway's `/ai-gateway/mlflow/v1`
      with `gateway=True` (where the workspace's region has it).
    - `api="responses"`: the Responses API for OpenAI's models;
      `"open-responses"`: the same wire for Claude, Gemini and open models.
    - `api="anthropic"`: Claude's own Messages API through the AI Gateway
      (Claude Opus, Sonnet and Haiku 5.5 take only this one).
    - `api="gemini"`: Gemini's own API through the AI Gateway.

    Workspace: `host`, `DATABRICKS_HOST`, the profile's `host`, or the
    notebook or job's own workspace. Auth: `token` (a token, or a function,
    sync or async, that returns one), else `auth.databricks_token()`: a
    personal access token, a service principal (`client_id` and
    `client_secret`; a Databricks App has them in its environment), a
    `~/.databrickscfg` profile, or the notebook, job or serving endpoint's
    own token.

    A missing host or missing credentials raise at creation (the token
    source is found then; a refreshing token is fetched at each call).
    """
    from stario_aiwire import auth

    if api not in DATABRICKS_APIS:
        raise ValueError(f"api must be one of {', '.join(DATABRICKS_APIS)}, not {api!r}")
    url = base_url
    if url is None:
        root = auth.databricks_host(host, profile=profile)
        url = {
            "chat": f"{root}/ai-gateway/mlflow/v1" if gateway else f"{root}/serving-endpoints",
            "responses": f"{root}/ai-gateway/mlflow/v1" if gateway else f"{root}/serving-endpoints",
            "open-responses": f"{root}/serving-endpoints",
            "anthropic": f"{root}/ai-gateway/anthropic",
            "gemini": f"{root}/ai-gateway/gemini",
        }[api]
    if token is None:
        token = auth.databricks_token(
            host, client_id=client_id, client_secret=client_secret, profile=profile
        )
    _layer(settings, "middleware", auth.token(token))
    if betas and api != "anthropic":
        raise ValueError("betas are Anthropic's: use api='anthropic'")
    adapter: Any = {
        "chat": DatabricksChatAdapter,
        "responses": lambda: DatabricksResponsesAdapter("/responses"),
        "open-responses": lambda: DatabricksResponsesAdapter("/open-responses"),
        "anthropic": lambda: DatabricksAnthropicAdapter(betas),
        "gemini": DatabricksGeminiAdapter,
    }[api]()
    return Provider(adapter, base_url=url, name="databricks", **settings)
