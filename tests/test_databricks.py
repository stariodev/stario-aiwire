"""Databricks: the provider's routes and wires, and `auth.databricks_token`."""

from __future__ import annotations

import base64
import sys
import types
from pathlib import Path
from urllib.parse import parse_qs

import pytest

import stario_aiwire as ai
from stario_aiwire import RateLimitError, auth
from stario_aiwire._errors import UnsupportedError
from stario_aiwire.auth import CredentialError
from tests.conftest import Answer, Canned, sse

HOST = "https://adb-1.2.azuredatabricks.net"
CHAT = {
    "id": "chatcmpl-1",
    "model": "databricks-claude-sonnet-5",
    "choices": [{"message": {"role": "assistant", "content": "Hi."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
}
ENV = (
    "DATABRICKS_HOST",
    "DATABRICKS_TOKEN",
    "DATABRICKS_CLIENT_ID",
    "DATABRICKS_CLIENT_SECRET",
    "DATABRICKS_CONFIG_PROFILE",
    "DATABRICKS_RUNTIME_VERSION",
    "DATABRICKS_MODEL_SERVING_HOST_URL",
    "ARM_TENANT_ID",
    "ARM_CLIENT_ID",
    "ARM_CLIENT_SECRET",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path: Path) -> None:
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(tmp_path / "none.cfg"))
    monkeypatch.setenv("SERVING_CREDENTIALS_DIR", str(tmp_path / "no-serving"))


# -- routes and wires -----------------------------------------------------------------


async def test_chat_on_serving_endpoints_sends_stream_false(canned: Canned) -> None:
    canned.add(CHAT)
    async with ai.databricks(HOST, token="dapi-1", transport=canned.transport) as p:
        reply = await p.model("databricks-claude-sonnet-5").generate("Hi", max_tokens=100)
    assert reply.text == "Hi."
    sent = canned.last
    assert sent.path == "/serving-endpoints/chat/completions"
    assert sent.headers["authorization"] == "Bearer dapi-1"
    assert sent.body["model"] == "databricks-claude-sonnet-5"
    assert sent.body["stream"] is False  # Databricks streams unless told not to
    assert sent.body["max_tokens"] == 100


async def test_chat_stream_and_embeddings_through_the_gateway(canned: Canned) -> None:
    canned.add(
        sse(
            {"choices": [{"delta": {"content": "He"}}]},
            {"choices": [{"delta": {"content": "llo"}, "finish_reason": "stop"}]},
            done=True,
        ),
        {"data": [{"embedding": [0.5, 0.25], "index": 0}], "usage": {"prompt_tokens": 2}},
    )
    async with ai.databricks(
        "adb-1.2.azuredatabricks.net/", token="t", gateway=True, transport=canned.transport
    ) as p:
        async with p.model("system.ai.claude-sonnet-5").stream("Hi") as s:
            text = "".join([t async for t in s.text()])
        vectors = await p.model("system.ai.gte-large-en").embed(["a"])
    assert text == "Hello"
    first, second = canned.requests
    assert first.path == "/ai-gateway/mlflow/v1/chat/completions"
    assert first.body["stream"] is True
    assert second.path == "/ai-gateway/mlflow/v1/embeddings"
    assert list(vectors.vectors[0]) == [0.5, 0.25]


async def test_claude_reasoning_blocks_become_thinking_and_go_back_exactly(
    canned: Canned,
) -> None:
    content = [
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "Rome is warmer.", "signature": "sig-1"}],
        },
        {"type": "text", "text": "Rome."},
    ]
    canned.add(
        {
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ]
        },
        CHAT,
    )
    async with ai.databricks(HOST, token="t", transport=canned.transport) as p:
        model = p.model("databricks-claude-opus-5")
        reply = await model.generate("Warmer: Oslo or Rome?")
        assert reply.text == "Rome."
        assert reply.thinking == "Rome is warmer."
        await model.generate([ai.user("Warmer?"), reply.message, ai.user("Why?")])
    back = canned.last.body["messages"][1]
    assert back == {"role": "assistant", "content": content}


async def test_anthropic_messages_through_the_gateway(canned: Canned) -> None:
    canned.add(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Hi."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }
    )
    async with ai.databricks(HOST, token="t", api="anthropic", transport=canned.transport) as p:
        reply = await p.model("system.ai.claude-opus-5-5").generate("Hi", max_tokens=50)
    assert reply.text == "Hi."
    sent = canned.last
    assert sent.path == "/ai-gateway/anthropic/v1/messages"
    assert sent.headers["authorization"] == "Bearer t"
    assert "x-api-key" not in sent.headers
    assert sent.body["model"] == "system.ai.claude-opus-5-5"


async def test_gemini_and_open_responses_routes(canned: Canned) -> None:
    canned.add(
        {
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Hi."}]}, "finishReason": "STOP"}
            ]
        },
        {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Hi."}],
                }
            ],
        },
    )
    async with ai.databricks(HOST, token="t", api="gemini", transport=canned.transport) as p:
        assert (await p.model("system.ai.gemini-3-1-pro").generate("Hi")).text == "Hi."
    assert (
        canned.last.path
        == "/ai-gateway/gemini/v1beta/models/system.ai.gemini-3-1-pro:generateContent"
    )
    assert canned.last.headers["authorization"] == "Bearer t"
    async with ai.databricks(
        HOST, token="t", api="open-responses", transport=canned.transport
    ) as p:
        assert (await p.model("databricks-claude-sonnet-5").generate("Hi")).text == "Hi."
    assert canned.last.path == "/serving-endpoints/open-responses"


async def test_rate_limit_body_gives_retry_after_and_a_message(canned: Canned) -> None:
    body = {
        "type": "rate_limit_exceeded",
        "code": 429,
        "limit_type": "output_tokens_per_minute",
        "limit": 1000,
        "current": 1200,
        "retry_after": 12,
    }
    canned.add(Answer(429, json=body))
    async with ai.databricks(HOST, token="t", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(RateLimitError) as info:
            await p.model("databricks-gpt-6-1-sol").generate("Hi")
    err = info.value
    assert err.retry_after == 12.0
    assert err.vendor == "databricks"
    assert "output_tokens_per_minute: 1200 of 1000" in str(err)


async def test_no_model_listing_and_no_batches() -> None:
    async with ai.databricks(HOST, token="t") as p:
        with pytest.raises(UnsupportedError):
            await p.models()
        assert p.adapter.batches is False


def test_bad_api_and_betas() -> None:
    with pytest.raises(ValueError, match="api must be"):
        ai.databricks(HOST, token="t", api="bedrock")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="betas"):
        ai.databricks(HOST, token="t", betas=["x"])


async def test_user_token_per_request_with_a_context_variable(canned: Canned) -> None:
    from contextvars import ContextVar

    user_token: ContextVar[str] = ContextVar("user_token")
    canned.add(CHAT, CHAT)
    async with ai.databricks(HOST, token=user_token.get, transport=canned.transport) as p:
        model = p.model("databricks-claude-sonnet-5")
        for who in ("alice-token", "bob-token"):
            user_token.set(who)
            await model.generate("Hi")
    assert [r.headers["authorization"] for r in canned.requests] == [
        "Bearer alice-token",
        "Bearer bob-token",
    ]


# -- workspace and credentials ------------------------------------------------------------


def test_host_from_env_profile_and_errors(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", "dbc-1.cloud.databricks.com")
    assert auth.databricks_host() == "https://dbc-1.cloud.databricks.com"
    monkeypatch.delenv("DATABRICKS_HOST")
    cfg = tmp_path / "databrickscfg"
    cfg.write_text("[DEFAULT]\nhost = https://a.test/\ntoken = dapi-a\n[dev]\nhost = b.test\n")
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg))
    assert auth.databricks_host() == "https://a.test"
    assert auth.databricks_host(profile="dev") == "https://b.test"
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(tmp_path / "none"))
    with pytest.raises(CredentialError, match="no Databricks workspace"):
        auth.databricks_host()


async def test_token_from_env_and_profile(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DATABRICKS_TOKEN", "dapi-env")
    assert await auth.databricks_token()() == "dapi-env"
    monkeypatch.delenv("DATABRICKS_TOKEN")
    cfg = tmp_path / "databrickscfg"
    cfg.write_text("[DEFAULT]\nhost = a.test\ntoken = dapi-default\n[dev]\nhost = b.test\n")
    monkeypatch.setenv("DATABRICKS_CONFIG_FILE", str(cfg))
    assert await auth.databricks_token()() == "dapi-default"
    with pytest.raises(CredentialError, match="'dev' holds no token"):
        auth.databricks_token(profile="dev")


async def test_service_principal_oauth_as_in_a_databricks_app(canned: Canned, monkeypatch) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", "adb-1.2.azuredatabricks.net")  # no scheme
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "app-sp")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "s3cret")
    canned.add({"access_token": "oauth-1", "token_type": "Bearer", "expires_in": 3600})
    source = auth.databricks_token(transport=canned.transport)
    assert await source() == "oauth-1"
    assert await source() == "oauth-1"
    assert len(canned.requests) == 1
    sent = canned.last
    assert sent.path == "/oidc/v1/token"
    assert sent.headers["authorization"] == "Basic " + base64.b64encode(b"app-sp:s3cret").decode()
    assert parse_qs(sent.body.decode()) == {
        "grant_type": ["client_credentials"],
        "scope": ["all-apis"],
    }


async def test_azure_service_principal_uses_the_databricks_scope(
    canned: Canned, monkeypatch
) -> None:
    monkeypatch.setenv("ARM_TENANT_ID", "ten")
    monkeypatch.setenv("ARM_CLIENT_ID", "cid")
    monkeypatch.setenv("ARM_CLIENT_SECRET", "sec")
    monkeypatch.delenv("AZURE_AUTHORITY_HOST", raising=False)
    canned.add({"access_token": "entra-db", "expires_in": 3599})
    assert await auth.databricks_token(transport=canned.transport)() == "entra-db"
    form = parse_qs(canned.last.body.decode())
    assert form["scope"] == ["2ff814a6-3304-4ab8-85cb-cd0e6f879c1d/.default"]
    assert canned.last.path == "/ten/oauth2/v2.0/token"


async def test_notebook_or_job_token_from_the_runtime(monkeypatch) -> None:
    ctx = types.SimpleNamespace(apiToken="run-token", workspaceUrl="adb-9.azuredatabricks.net")
    module = types.ModuleType("dbruntime.databricks_repl_context")
    module.get_context = lambda: ctx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dbruntime", types.ModuleType("dbruntime"))
    monkeypatch.setitem(sys.modules, "dbruntime.databricks_repl_context", module)
    monkeypatch.setenv("DATABRICKS_RUNTIME_VERSION", "17.3")
    assert auth.databricks_host() == "https://adb-9.azuredatabricks.net"
    source = auth.databricks_token()
    assert await source() == "run-token"
    ctx.apiToken = "run-token-2"
    source.clear()
    assert await source() == "run-token-2"


async def test_model_serving_token_file(monkeypatch, tmp_path: Path) -> None:
    folder = tmp_path / "creds"
    folder.mkdir()
    (folder / "model-dependencies-oauth-token").write_text(
        '{"OAUTH_TOKEN": [{"oauthTokenValue": "serving-1"}]}'
    )
    monkeypatch.setenv("SERVING_CREDENTIALS_DIR", str(folder))
    monkeypatch.setenv("DATABRICKS_MODEL_SERVING_HOST_URL", "https://adb-3.azuredatabricks.net")
    assert auth.databricks_host() == "https://adb-3.azuredatabricks.net"
    assert await auth.databricks_token()() == "serving-1"


def test_no_credentials_names_the_ways() -> None:
    with pytest.raises(CredentialError, match="DATABRICKS_TOKEN"):
        auth.databricks_token()


def test_sync_connect_for_jobs(canned: Canned) -> None:
    from stario_aiwire import sync

    canned.add(CHAT)
    settings = {"host": HOST, "token": "t", "transport": canned.transport}
    with sync.connect("databricks:databricks-claude-sonnet-5", settings=settings) as model:
        assert model.generate("Hi").text == "Hi."
    assert canned.last.path == "/serving-endpoints/chat/completions"
