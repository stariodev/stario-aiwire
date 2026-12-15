"""Cloud hosts: Azure OpenAI, Claude in Foundry, Bedrock, Vertex AI, and `stario_aiwire.auth`."""

from __future__ import annotations

import asyncio
import base64
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pytest
from stario.json import dumps, loads

from stario_aiwire import RateLimitError, auth
from stario_aiwire._clouds import azure, azure_anthropic, bedrock, vertex
from stario_aiwire._errors import AIWireError, BadRequestError
from stario_aiwire.vendors.bedrock import event_stream
from stario_aiwire.vendors.vertex import vertex_host
from tests.conftest import Answer, Canned, sse

MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": "Hi."}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 3, "output_tokens": 2},
}
GEMINI = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "Hi."}]}, "finishReason": "STOP"}
    ],
    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
}


# -- Azure ---------------------------------------------------------------------------


async def test_azure_responses_path_and_api_key(canned: Canned) -> None:
    canned.add({"id": "r1", "output": [], "status": "completed"})
    async with azure("res", api_key="k1", transport=canned.transport, max_retries=0) as p:
        assert p.client.base_url == "https://res.openai.azure.com/openai/v1"
        await p.model("my-deployment").generate("Hi")
    sent = canned.last
    assert sent.path == "/openai/v1/responses"
    assert sent.headers["api-key"] == "k1"
    assert "authorization" not in sent.headers
    assert sent.body["model"] == "my-deployment"


async def test_azure_endpoint_env_chat_and_bearer_token(canned: Canned, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://env.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "ignored-when-token-given")
    canned.add({"choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]})
    calls = []

    async def entra() -> str:
        calls.append(1)
        return "tok-1"

    async with azure(token=entra, api="chat", transport=canned.transport, max_retries=0) as p:
        assert p.client.base_url == "https://env.openai.azure.com/openai/v1"
        await p.model("dep").generate("Hi", system="Be brief.")
    sent = canned.last
    assert sent.path == "/openai/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer tok-1"
    assert "api-key" not in sent.headers
    assert sent.body["messages"][0]["role"] == "developer"
    assert calls == [1]


async def test_azure_needs_an_endpoint(monkeypatch) -> None:
    for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_RESOURCE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(AIWireError, match="no Azure OpenAI endpoint"):
        azure(api_key="k")


async def test_azure_error_is_named_azure(canned: Canned) -> None:
    canned.add(Answer(429, json={"error": {"code": "429", "message": "slow down"}}))
    async with azure("res", api_key="k", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(RateLimitError) as caught:
            await p.model("dep").generate("Hi")
    assert caught.value.vendor == "azure"


async def test_azure_anthropic_foundry(canned: Canned) -> None:
    canned.add(MESSAGE)
    p = azure_anthropic("res", api_key="fk", transport=canned.transport, max_retries=0)
    async with p:
        reply = await p.model("claude-opus-5-5").generate("Hi")
    assert reply.text == "Hi."
    sent = canned.last
    assert p.client.base_url == "https://res.services.ai.azure.com/anthropic"
    assert sent.path == "/anthropic/v1/messages"
    assert sent.headers["x-api-key"] == "fk"
    assert sent.headers["anthropic-version"]


# -- Bedrock ---------------------------------------------------------------------------


def frame(headers: dict[str, str], payload: bytes) -> bytes:
    """One AWS event-stream message with string headers."""
    head = b"".join(
        bytes([len(k)]) + k.encode() + b"\x07" + len(v).to_bytes(2, "big") + v.encode()
        for k, v in headers.items()
    )
    prelude = struct.pack(">II", 12 + len(head) + len(payload) + 4, len(head))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + head + payload
    return message + struct.pack(">I", zlib.crc32(message))


def chunk(event: dict[str, Any]) -> bytes:
    payload = dumps({"bytes": base64.b64encode(dumps(event).encode()).decode()}).encode()
    return frame(
        {":message-type": "event", ":event-type": "chunk", ":content-type": "application/json"},
        payload,
    )


async def _chunks(*parts: bytes) -> Any:
    for part in parts:
        yield part


def bedrock_provider(canned: Canned, **kw: Any) -> Any:
    kw.setdefault("api_key", "bk")
    return bedrock("us-east-1", transport=canned.transport, max_retries=0, **kw)


async def test_bedrock_invoke_path_body_and_bearer(canned: Canned) -> None:
    canned.add(MESSAGE)
    async with bedrock_provider(canned, betas=["b-1"]) as p:
        model = p.model("global.anthropic.claude-opus-5-5")
        req = model.request("Hi")
        assert req.path == "/model/global.anthropic.claude-opus-5-5/invoke"
        assert req.body == {
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": "Hi"}],
            "anthropic_version": "bedrock-2023-05-31",
            "anthropic_beta": ["b-1"],
        }
        reply = await model.generate("Hi")
        arn = p.model("arn:aws:bedrock:us-east-1:123:inference-profile/x.y:0")
        assert arn.request("Hi").path == (
            "/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123%3Ainference-profile%2Fx.y%3A0/invoke"
        )
        stream_req = model.request("Hi", stream=True)
        assert stream_req.path.endswith("/invoke-with-response-stream")
        assert "stream" not in stream_req.body
    assert reply.text == "Hi."
    assert p.client.base_url == "https://bedrock-runtime.us-east-1.amazonaws.com"
    sent = canned.last
    assert sent.headers["authorization"] == "Bearer bk"
    assert "anthropic-version" not in sent.headers
    assert "anthropic-beta" not in sent.headers


async def test_bedrock_api_key_from_env(canned: Canned, monkeypatch) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-key")
    canned.add(MESSAGE)
    async with bedrock("eu-west-1", transport=canned.transport, max_retries=0) as p:
        await p.model("eu.anthropic.claude-opus-5-5").generate("Hi")
    assert canned.last.headers["authorization"] == "Bearer env-key"


async def test_bedrock_sigv4_signs_each_request(canned: Canned) -> None:
    creds = auth.AWSCredentials("AKIDEXAMPLE", "secret", "session-1")
    canned.add(MESSAGE)
    async with bedrock_provider(canned, api_key=None, credentials=creds) as p:
        await p.model("anthropic.claude-haiku-4-5-20251001-v1:0").generate("Hi")
    sent = canned.last
    stamp = sent.headers["x-amz-date"]
    assert sent.headers["x-amz-security-token"] == "session-1"
    value = sent.headers["authorization"]
    assert value.startswith(
        f"AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/{stamp[:8]}/us-east-1/bedrock/aws4_request, "
    )
    assert "SignedHeaders=host;x-amz-date;x-amz-security-token," in value
    body = dumps(sent.body).encode()  # the client sent stario.json's bytes
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-haiku-4-5-20251001-v1%3A0/invoke"
    headers = {
        "host": "bedrock-runtime.us-east-1.amazonaws.com",
        "x-amz-date": stamp,
        "x-amz-security-token": "session-1",
    }
    expected = auth.sigv4_authorization("POST", url, headers, body, creds, "us-east-1", "bedrock")
    assert value == expected


async def test_bedrock_error_kind_from_header(canned: Canned) -> None:
    canned.add(
        Answer(
            400,
            json={"message": "bad input"},
            headers={
                "x-amzn-errortype": "ValidationException:http://internal/",
                "x-amzn-requestid": "r-9",
            },
        )
    )
    async with bedrock_provider(canned) as p:
        with pytest.raises(BadRequestError) as caught:
            await p.model("m").generate("Hi")
    err = caught.value
    assert (err.kind, err.request_id, err.message, err.vendor) == (
        "ValidationException",
        "r-9",
        "bad input",
        "bedrock",
    )


async def test_bedrock_count_tokens(canned: Canned) -> None:
    canned.add({"inputTokens": 12})
    async with bedrock_provider(canned) as p:
        count = await p.model("global.anthropic.claude-opus-5-5").count_tokens("Hi")
    assert count.tokens == 12
    sent = canned.last
    assert sent.path == "/model/global.anthropic.claude-opus-5-5/count-tokens"
    inner: Any = loads(base64.b64decode(sent.body["input"]["invokeModel"]["body"]))
    assert inner["anthropic_version"] == "bedrock-2023-05-31"
    assert inner["messages"] == [{"role": "user", "content": "Hi"}]
    assert "model" not in inner


async def test_bedrock_has_no_model_listing(canned: Canned) -> None:
    async with bedrock_provider(canned) as p:
        with pytest.raises(AIWireError, match="model listing"):
            await p.models()


async def test_event_stream_split_anywhere_and_crc_checks() -> None:
    data = frame({":message-type": "event", ":event-type": "chunk"}, b'{"a":1}') + frame(
        {":message-type": "event", ":event-type": "x"}, b""
    )
    parts = [data[i : i + 5] for i in range(0, len(data), 5)]
    got = [m async for m in event_stream(_chunks(*parts))]
    assert got == [
        ({":message-type": "event", ":event-type": "chunk"}, b'{"a":1}'),
        ({":message-type": "event", ":event-type": "x"}, b""),
    ]
    bad = bytearray(data)
    bad[20] ^= 0xFF  # a header byte: the message CRC no longer matches
    with pytest.raises(AIWireError, match="message CRC"):
        [m async for m in event_stream(_chunks(bytes(bad)))]
    bad = bytearray(data)
    bad[1] ^= 0xFF
    with pytest.raises(AIWireError, match="prelude CRC"):
        [m async for m in event_stream(_chunks(bytes(bad)))]
    with pytest.raises(AIWireError, match="ended inside"):
        [m async for m in event_stream(_chunks(data[:-3]))]


STREAM_EVENTS = [
    {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
    {"type": "message_stop", "amazon-bedrock-invocationMetrics": {"inputTokenCount": 3}},
]


async def test_bedrock_stream_end_to_end(canned: Canned) -> None:
    canned.add(Answer(raw=b"".join(map(chunk, STREAM_EVENTS))))
    p = bedrock_provider(canned)
    async with p, p.model("global.anthropic.claude-opus-5-5").stream("Hi") as s:
        text = [t async for t in s.text()]
    assert text == ["Hel", "lo"]
    assert s.reply.text == "Hello"
    assert s.reply.stop == "end"
    assert s.reply.usage.output == 5
    assert s.reply.message.parts[0].vendor == "anthropic"
    sent = canned.last
    assert sent.path == "/model/global.anthropic.claude-opus-5-5/invoke-with-response-stream"
    assert sent.headers["accept"] == "application/vnd.amazon.eventstream"
    assert "stream" not in sent.body


async def test_bedrock_stream_exception_frame(canned: Canned) -> None:
    error = frame(
        {":message-type": "exception", ":exception-type": "throttlingException"},
        b'{"message":"Too many tokens"}',
    )
    canned.add(Answer(raw=chunk(STREAM_EVENTS[0]) + error))
    async with bedrock_provider(canned) as p, p.model("m").stream("Hi") as s:
        with pytest.raises(RateLimitError) as caught:
            await s.final()
    err = caught.value
    assert (err.kind, err.message, err.status) == ("throttlingException", "Too many tokens", None)
    assert err.headers is not None


# -- Vertex ----------------------------------------------------------------------------


def test_vertex_hosts() -> None:
    assert vertex_host("global") == "https://aiplatform.googleapis.com"
    assert vertex_host("us") == "https://aiplatform.us.rep.googleapis.com"
    assert vertex_host("us-east5") == "https://us-east5-aiplatform.googleapis.com"


async def test_vertex_claude_paths_body_and_token(canned: Canned) -> None:
    canned.add(MESSAGE, {"input_tokens": 7})
    p = vertex(
        "proj",
        "us-east5",
        publisher="anthropic",
        token="gtok",
        transport=canned.transport,
        max_retries=0,
    )
    async with p:
        model = p.model("claude-haiku-4-5@20251001")
        req = model.request("Hi", stream=True)
        assert req.path == (
            "/v1/projects/proj/locations/us-east5/publishers/anthropic/models/"
            "claude-haiku-4-5@20251001:streamRawPredict"
        )
        assert req.body["stream"] is True
        assert "model" not in req.body
        assert req.body["anthropic_version"] == "vertex-2023-10-16"
        reply = await model.generate("Hi")
        count = await model.count_tokens("Hi")
    assert reply.text == "Hi."
    assert count.tokens == 7
    first, second = canned.requests
    assert first.path.endswith("/models/claude-haiku-4-5@20251001:rawPredict")
    assert first.headers["authorization"] == "Bearer gtok"
    assert "anthropic-version" not in first.headers
    assert (
        second.path
        == "/v1/projects/proj/locations/us-east5/publishers/anthropic/models/count-tokens:rawPredict"
    )
    assert second.body["model"] == "claude-haiku-4-5@20251001"
    assert second.body["anthropic_version"] == "vertex-2023-10-16"


async def test_vertex_claude_stream(canned: Canned) -> None:
    canned.add(sse(*[(e["type"], e) for e in STREAM_EVENTS]))
    p = vertex("proj", publisher="anthropic", token="t", transport=canned.transport, max_retries=0)
    async with p, p.model("claude-opus-5-5").stream("Hi") as s:
        reply = await s.final()
    assert reply.text == "Hello"
    assert (
        canned.last.path
        == "/v1/projects/proj/locations/global/publishers/anthropic/models/claude-opus-5-5:streamRawPredict"
    )


async def test_vertex_gemini_routes(canned: Canned, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "envproj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west4")
    canned.add(
        GEMINI,
        {"totalTokens": 9},
        {"predictions": [{"embeddings": {"values": [0.5, 1.0], "statistics": {"token_count": 2}}}]},
        {
            "publisherModels": [{"name": "publishers/google/models/gemini-3-pro"}],
            "nextPageToken": "",
        },
    )
    p = vertex(token="t", transport=canned.transport, max_retries=0)
    prefix = "/v1/projects/envproj/locations/europe-west4/publishers/google/models/gemini-3-pro"
    async with p:
        assert p.client.base_url == "https://europe-west4-aiplatform.googleapis.com"
        model = p.model("gemini-3-pro")
        assert model.request("Hi", stream=True).path == f"{prefix}:streamGenerateContent?alt=sse"
        reply = await model.generate("Hi", system="Short.")
        count = await model.count_tokens("Hi")
        vectors = await model.embed(["a"], dimensions=2)
        models = await p.models()
    assert reply.text == "Hi."
    part: Any = reply.message.parts[0]
    assert part.vendor == "gemini"
    assert count.tokens == 9
    assert list(vectors.vectors[0]) == [0.5, 1.0]
    assert vectors.raw["predictions"][0]["embeddings"] == {"statistics": {"token_count": 2}}
    assert [m.id for m in models] == ["gemini-3-pro"]
    gen, cnt, emb, lst = canned.requests
    assert gen.path == f"{prefix}:generateContent"
    assert gen.headers["authorization"] == "Bearer t"
    assert "x-goog-api-key" not in gen.headers
    assert cnt.path == f"{prefix}:countTokens"
    assert cnt.body["contents"] == [{"role": "user", "parts": [{"text": "Hi"}]}]
    assert "generateContentRequest" not in cnt.body
    assert emb.path == f"{prefix}:predict"
    assert emb.body == {"instances": [{"content": "a"}], "parameters": {"outputDimensionality": 2}}
    assert lst.path == "/v1beta1/publishers/google/models"


async def test_vertex_needs_a_project(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(AIWireError, match="no Google Cloud project"):
        vertex(token="t")


async def test_user_middleware_still_runs(canned: Canned) -> None:
    seen: list[str] = []

    def log(send: Any) -> Any:
        async def logged(request: Any) -> Any:
            seen.append(request.url)
            return await send(request)

        return logged

    canned.add(GEMINI)
    p = vertex("p", token="t", middleware=[log], transport=canned.transport, max_retries=0)
    async with p:
        await p.model("gemini-3-pro").generate("Hi")
    assert seen
    assert seen[0].endswith(":generateContent")
    assert canned.last.headers["authorization"] == "Bearer t"


# -- auth: SigV4 against AWS's test suite ----------------------------------------------

SUITE = auth.AWSCredentials("AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY")
STS_TOKEN = (
    "AQoDYXdzEPT//////////wEXAMPLEtc764bNrC9SAPBSM22wDOk4x4HIZ8j4FZTwdQWLWsKWHGBuFqwAeMicRXmxfpSPfIeoIYRq"
    "TflfKD8YUuwthAx7mSEI/qkPpKPi/kMcGdQrmGdeehM4IC1NtBmUpp2wUE8phUZampKsburEDy0KPkyQDYwT7WZ0wq5VSXDv"
    "p75YU9HFvlRd8Tx6q6fE8YQcHNVXAkiY9q6d+xo0rKwT38xVqr7ZD0u0iPPkUL64lIZbqBAz+scqKmlzm8FDrypNC9Yjc8fPOL"
    "n9FX9KSYvKTr4rvx3iSIlTJabIQwj2ICCR/oLxBA=="
)
SCOPE = "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request"
HOST = {"Host": "example.amazonaws.com", "X-Amz-Date": "20150830T123600Z"}


@pytest.mark.parametrize(
    ("method", "url", "headers", "body", "expected"),
    [
        (  # get-vanilla
            "GET",
            "https://example.amazonaws.com/",
            HOST,
            b"",
            "SignedHeaders=host;x-amz-date, "
            "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31",
        ),
        (  # get-vanilla-query-order-key-case
            "GET",
            "https://example.amazonaws.com/?Param2=value2&Param1=value1",
            HOST,
            b"",
            "SignedHeaders=host;x-amz-date, "
            "Signature=b97d918cfa904a5beff61c982a1b6f458b799221646efd99d3219ec94cdf2500",
        ),
        (  # post-x-www-form-urlencoded
            "POST",
            "https://example.amazonaws.com/",
            {"Content-Type": "application/x-www-form-urlencoded", **HOST},
            b"Param1=value1",
            "SignedHeaders=content-type;host;x-amz-date, "
            "Signature=ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a",
        ),
        (  # post-sts-token/post-sts-header-before
            "POST",
            "https://example.amazonaws.com/",
            {**HOST, "X-Amz-Security-Token": STS_TOKEN},
            b"",
            "SignedHeaders=host;x-amz-date;x-amz-security-token, "
            "Signature=85d96828115b5dc0cfc3bd16ad9e210dd772bbebba041836c64533a82be05ead",
        ),
    ],
)
def test_sigv4_suite_vectors(
    method: str, url: str, headers: dict[str, str], body: bytes, expected: str
) -> None:
    got = auth.sigv4_authorization(method, url, headers, body, SUITE, "us-east-1", "service")
    assert got == f"{SCOPE}, {expected}"


# -- auth: RS256 against openssl ---------------------------------------------------------

needs_openssl = pytest.mark.skipif(
    shutil.which("openssl") is None, reason="openssl is not installed"
)


def _openssl(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["openssl", *args], input=data, capture_output=True, check=True).stdout


@pytest.fixture(scope="module")
def rsa_key(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("openssl") is None:
        pytest.skip("openssl is not installed")
    folder = tmp_path_factory.mktemp("rsa")
    key = folder / "key.pem"
    _openssl("genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(key))
    _openssl("pkey", "-in", str(key), "-pubout", "-out", str(folder / "pub.pem"))
    return key


@needs_openssl
def test_rs256_matches_openssl(rsa_key: Path, tmp_path: Path) -> None:
    message = b"header.claims"
    pkcs8 = rsa_key.read_text()
    assert "BEGIN PRIVATE KEY" in pkcs8
    ours = auth.rs256(message, pkcs8)
    assert ours == _openssl("dgst", "-sha256", "-sign", str(rsa_key), data=message)
    signature = tmp_path / "sig"
    signature.write_bytes(ours)
    pub = rsa_key.parent / "pub.pem"
    out = _openssl(
        "dgst", "-sha256", "-verify", str(pub), "-signature", str(signature), data=message
    )
    assert b"Verified OK" in out
    pkcs1 = _openssl("rsa", "-in", str(rsa_key), "-traditional").decode()
    assert "BEGIN RSA PRIVATE KEY" in pkcs1
    assert auth.rs256(message, pkcs1) == ours


def test_rs256_refuses_an_encrypted_key() -> None:
    with pytest.raises(ValueError, match="encrypted"):
        auth.rs256(
            b"x", "-----BEGIN ENCRYPTED PRIVATE KEY-----\nAAAA\n-----END ENCRYPTED PRIVATE KEY-----"
        )


# -- auth: tokens ------------------------------------------------------------------------


async def test_cached_fetches_once_and_refreshes_before_expiry() -> None:
    now = [1000.0]
    fetches: list[int] = []

    async def fetch() -> tuple[str, float]:
        fetches.append(1)
        await asyncio.sleep(0)
        return f"t{len(fetches)}", now[0] + 3600

    cached = auth.Cached(fetch, clock=lambda: now[0])
    assert await asyncio.gather(*[cached() for _ in range(10)]) == ["t1"] * 10
    assert len(fetches) == 1
    now[0] += 3600 - 301
    assert await cached() == "t1"
    now[0] += 2  # inside the 5-minute margin
    assert await cached() == "t2"
    cached.clear()
    assert await cached() == "t3"
    forever = auth.Cached(lambda: ("x", None))
    assert await forever() == await forever() == "x"


async def test_token_middleware_skips_a_set_header(canned: Canned) -> None:
    from stario.http.client import Client

    canned.add({}, {})
    async with Client(
        base_url="https://h.test", middleware=[auth.token(lambda: "a")], transport=canned.transport
    ) as c:
        await c.get("/x")
        await c.get("/x", headers={"authorization": "Bearer mine"})
    assert [r.headers["authorization"] for r in canned.requests] == ["Bearer a", "Bearer mine"]


async def test_azure_client_secret_flow(canned: Canned, monkeypatch) -> None:
    monkeypatch.setenv("AZURE_TENANT_ID", "ten")
    monkeypatch.setenv("AZURE_CLIENT_ID", "cid")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "sec")
    monkeypatch.delenv("AZURE_AUTHORITY_HOST", raising=False)
    canned.add({"access_token": "entra-1", "expires_in": 3599, "token_type": "Bearer"})
    source = auth.azure_token(transport=canned.transport)
    assert await source() == "entra-1"
    assert await source() == "entra-1"
    assert len(canned.requests) == 1
    sent = canned.last
    assert sent.path == "/ten/oauth2/v2.0/token"
    form = parse_qs(sent.body.decode())
    assert form == {
        "grant_type": ["client_credentials"],
        "client_id": ["cid"],
        "client_secret": ["sec"],
        "scope": ["https://cognitiveservices.azure.com/.default"],
    }


async def test_azure_managed_identity_app_service(canned: Canned, monkeypatch) -> None:
    for name in ("AZURE_TENANT_ID", "AZURE_CLIENT_SECRET", "AZURE_CLIENT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IDENTITY_ENDPOINT", "http://localhost:8081/msi/token")
    monkeypatch.setenv("IDENTITY_HEADER", "hdr")
    canned.add({"access_token": "mi-1", "expires_on": "4102444800"})
    source = auth.azure_token(transport=canned.transport)
    assert await source() == "mi-1"
    assert source.expires_at == 4102444800.0
    sent = canned.last
    assert sent.path == "/msi/token"
    assert parse_qs(sent.query) == {
        "api-version": ["2019-08-01"],
        "resource": ["https://cognitiveservices.azure.com"],
    }
    assert sent.headers["x-identity-header"] == "hdr"


@needs_openssl
async def test_google_service_account_jwt(canned: Canned, rsa_key: Path, tmp_path: Path) -> None:
    info = {
        "type": "service_account",
        "client_email": "bot@proj.iam.gserviceaccount.com",
        "private_key_id": "kid-1",
        "private_key": rsa_key.read_text(),
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    canned.add({"access_token": "g-1", "expires_in": 3599})
    source = auth.google_token(info, transport=canned.transport)
    assert await source() == "g-1"
    form = parse_qs(canned.last.body.decode())
    assert canned.last.path == "/token"
    assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
    head, claims, sig = form["assertion"][0].split(".")

    def unb64(part: str) -> bytes:
        return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))

    assert loads(unb64(head)) == {"alg": "RS256", "typ": "JWT", "kid": "kid-1"}
    body: Any = loads(unb64(claims))
    assert body["iss"] == "bot@proj.iam.gserviceaccount.com"
    assert body["aud"] == "https://oauth2.googleapis.com/token"
    assert body["scope"] == auth.CLOUD_PLATFORM
    assert body["exp"] - body["iat"] == 3600
    signature = tmp_path / "sig"
    signature.write_bytes(unb64(sig))
    out = _openssl(
        "dgst",
        "-sha256",
        "-verify",
        str(rsa_key.parent / "pub.pem"),
        "-signature",
        str(signature),
        data=f"{head}.{claims}".encode(),
    )
    assert b"Verified OK" in out


async def test_google_adc_authorized_user_file(canned: Canned, monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "adc.json"
    path.write_text(
        dumps(
            {
                "type": "authorized_user",
                "client_id": "c",
                "client_secret": "s",
                "refresh_token": "r",
            }
        )
    )
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    canned.add({"access_token": "u-1", "expires_in": 3599})
    assert await auth.google_token(transport=canned.transport)() == "u-1"
    form = parse_qs(canned.last.body.decode())
    assert form == {
        "grant_type": ["refresh_token"],
        "client_id": ["c"],
        "client_secret": ["s"],
        "refresh_token": ["r"],
    }


async def test_google_metadata_server(canned: Canned, monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("CLOUDSDK_CONFIG", str(tmp_path))  # no ADC file there
    canned.add({"access_token": "m-1", "expires_in": 3599, "token_type": "Bearer"})
    assert await auth.google_token(transport=canned.transport)() == "m-1"
    sent = canned.last
    assert sent.path == "/computeMetadata/v1/instance/service-accounts/default/token"
    assert sent.headers["metadata-flavor"] == "Google"
    assert parse_qs(sent.query) == {"scopes": [auth.CLOUD_PLATFORM]}


async def test_google_refuses_other_credential_types() -> None:
    with pytest.raises(auth.CredentialError, match="external_account"):
        await auth.google_token({"type": "external_account"})()


async def test_aws_credentials_env_and_profile(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AK")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SK")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    creds = await auth.aws_credentials()()
    assert (creds.access_key, creds.secret_key, creds.session_token) == ("AK", "SK", None)
    assert "SK" not in repr(creds)
    shared = tmp_path / "credentials"
    shared.write_text(
        "[work]\naws_access_key_id = WK\naws_secret_access_key = WS\naws_session_token = WT\n"
    )
    config = tmp_path / "config"
    config.write_text("[profile work]\nregion = eu-central-1\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(shared))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    creds = await auth.aws_credentials("work")()
    assert (creds.access_key, creds.secret_key, creds.session_token) == ("WK", "WS", "WT")
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    assert auth.aws_region("work") == "eu-central-1"
    with pytest.raises(auth.CredentialError, match="nope"):
        await auth.aws_credentials("nope")()


async def test_aws_container_credentials(canned: Canned, monkeypatch, tmp_path: Path) -> None:
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/abc")
    canned.add(
        {
            "AccessKeyId": "CK",
            "SecretAccessKey": "CS",
            "Token": "CT",
            "Expiration": "2099-01-01T00:00:00Z",
        }
    )
    source = auth.aws_credentials(transport=canned.transport)
    creds = await source()
    assert (creds.access_key, creds.session_token) == ("CK", "CT")
    assert source.expires_at == 4070908800.0
    assert canned.last.path == "/v2/credentials/abc"
