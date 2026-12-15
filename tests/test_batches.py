"""Batch jobs: Anthropic Message Batches, OpenAI files + batches, Gemini batchGenerateContent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from stario.json import dumps

import stario_aiwire as ai
from stario_aiwire._batches import Batch, Batches
from stario_aiwire._errors import AIWireError, APIError, OutputError
from stario_aiwire._request import Request
from stario_aiwire.vendors._base import Adapter
from tests.conftest import Answer, Canned


@dataclass
class City:
    name: str


def jsonl(*lines: Any) -> Answer:
    return Answer(raw=("\n".join(dumps(line) for line in lines) + "\n").encode())


# -- Anthropic ------------------------------------------------------------------------


def anthropic(canned: Canned) -> ai.Provider:
    return ai.anthropic("sk-a", transport=canned.transport, max_retries=0)


def message(text: str, stop: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop,
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }


def message_batch(status: str = "in_progress", **more: Any) -> dict[str, Any]:
    return {
        "id": "msgbatch_1",
        "type": "message_batch",
        "processing_status": status,
        "request_counts": {
            "processing": 1,
            "succeeded": 2,
            "errored": 0,
            "canceled": 0,
            "expired": 1,
        },
        "created_at": "2026-12-10T10:00:00Z",
        "ended_at": None,
        "cancel_initiated_at": None,
        "results_url": None,
        **more,
    }


async def test_anthropic_create_sends_each_request_as_params(canned: Canned) -> None:
    canned.add(message_batch())
    async with anthropic(canned) as p:
        model = p.model("claude-haiku-5-5", max_tokens=100, headers={"anthropic-beta": "x-1"})
        items = {"a": model.request("Hi"), "b": model.request("Bye")}
        batch = await Batches(p).create(items, extra={"note": 1})
    req = canned.last
    assert req["path"] == "/v1/messages/batches"
    assert req["headers"]["anthropic-beta"] == "x-1"  # the items' headers ride on the create call
    assert req["body"]["note"] == 1
    assert req["body"]["requests"] == [
        {"custom_id": "a", "params": items["a"].body},
        {"custom_id": "b", "params": items["b"].body},
    ]
    assert batch.id == "msgbatch_1"
    assert batch.state == "running"
    assert batch.state_raw == "in_progress"
    assert batch.vendor == "anthropic"
    assert batch.status == 200
    assert batch.raw["type"] == "message_batch"
    assert batch.counts.total == 4
    assert batch.counts.expired == 1
    assert batch.created_at == "2026-12-10T10:00:00Z"


async def test_anthropic_get_cancel_and_states(canned: Canned) -> None:
    canned.add(
        message_batch("ended", ended_at="2026-12-10T11:00:00Z"),
        message_batch("canceling", cancel_initiated_at="2026-12-10T10:30:00Z"),
        message_batch("ended", cancel_initiated_at="2026-12-10T10:30:00Z"),
        message_batch("archiving"),
    )
    async with anthropic(canned) as p:
        batches = Batches(p)
        done = await batches.get("msgbatch_1")
        assert canned.last["method"] == "GET"
        assert canned.last["path"] == "/v1/messages/batches/msgbatch_1"
        cancelling = await batches.cancel(done)
        assert canned.last["method"] == "POST"
        assert canned.last["path"] == "/v1/messages/batches/msgbatch_1/cancel"
        cancelled = await batches.get(cancelling)
        other = await batches.get("msgbatch_1")
    assert (done.state, done.ended_at) == ("done", "2026-12-10T11:00:00Z")
    assert cancelling.state == "cancelling"
    assert cancelled.state == "cancelled"
    assert (other.state, other.state_raw) == ("other", "archiving")


async def test_wait_polls_until_the_batch_ends(canned: Canned) -> None:
    canned.add(message_batch(), message_batch("canceling"), message_batch("ended"))
    async with anthropic(canned) as p:
        batch = await Batches(p).wait("msgbatch_1", poll=0)
    assert batch.state == "done"
    assert len(canned.requests) == 3


async def test_wait_times_out(canned: Canned) -> None:
    canned.add(*(message_batch() for _ in range(50)))
    async with anthropic(canned) as p:
        with pytest.raises(TimeoutError):
            await Batches(p).wait("msgbatch_1", poll=0.01, timeout=0.05)


async def test_anthropic_results_cover_every_outcome(canned: Canned) -> None:
    url = "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"
    error = {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
    canned.add(
        message_batch("ended", results_url=url),
        jsonl(
            {"custom_id": "b", "result": {"type": "succeeded", "message": message("Bye")}},
            {"custom_id": "a", "result": {"type": "errored", "error": error}},
            {"custom_id": "c", "result": {"type": "canceled"}},
            {"custom_id": "d", "result": {"type": "expired"}},
        ),
    )
    async with anthropic(canned) as p:
        results = [r async for r in Batches(p).results("msgbatch_1")]
    assert canned.last["path"] == "/v1/messages/batches/msgbatch_1/results"
    assert canned.last["headers"]["x-api-key"] == "sk-a"
    assert [(r.key, r.outcome) for r in results] == [
        ("b", "succeeded"),
        ("a", "errored"),
        ("c", "cancelled"),
        ("d", "expired"),
    ]
    assert results[0].reply is not None
    assert results[0].reply.text == "Bye"
    assert results[0].reply.usage.output == 4
    assert results[0].raw["custom_id"] == "b"
    assert isinstance(results[1].error, APIError)
    assert results[1].error.kind == "invalid_request_error"
    assert results[1].error.message == "bad"
    assert results[2].reply is None
    assert results[2].error is None


async def test_results_parse_structured_output(canned: Canned) -> None:
    canned.add(
        jsonl(
            {
                "custom_id": "ok",
                "result": {"type": "succeeded", "message": message('{"name": "Oslo"}')},
            },
            {"custom_id": "bad", "result": {"type": "succeeded", "message": message("Oslo")}},
            {
                "custom_id": "cut",
                "result": {"type": "succeeded", "message": message('{"na', "max_tokens")},
            },
        )
    )
    url = "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"
    async with anthropic(canned) as p:
        batches = Batches(p)
        ended = batches._wire.parse(message_batch("ended", results_url=url))
        results = [r async for r in batches.results(ended, output=City)]
    assert results[0].reply is not None
    assert results[0].reply.output == City("Oslo")
    assert results[0].error is None
    assert isinstance(results[1].error, OutputError)
    assert results[1].error.reply is results[1].reply
    assert type(results[2].error).__name__ == "IncompleteError"
    assert all(r.outcome == "succeeded" for r in results)


async def test_results_before_the_batch_ends_raise(canned: Canned) -> None:
    canned.add(message_batch())
    async with anthropic(canned) as p:
        with pytest.raises(AIWireError, match="no results yet"):
            [r async for r in Batches(p).results("msgbatch_1")]


async def test_results_error_raises_the_vendor_error(canned: Canned) -> None:
    url = "https://api.anthropic.com/v1/messages/batches/msgbatch_1/results"
    canned.add(
        message_batch("ended", results_url=url),
        Answer(404, {"type": "error", "error": {"type": "not_found_error", "message": "gone"}}),
    )
    async with anthropic(canned) as p:
        with pytest.raises(APIError, match="gone") as caught:
            [r async for r in Batches(p).results("msgbatch_1")]
    assert caught.value.status == 404


# -- the raise cases ------------------------------------------------------------------


async def test_create_rejects_bad_items(canned: Canned) -> None:
    async with anthropic(canned) as p:
        batches = Batches(p)
        model = p.model("claude-haiku-5-5")
        with pytest.raises(ValueError, match="at least one"):
            await batches.create({})
        with pytest.raises(ValueError, match="cannot stream"):
            await batches.create({"a": model.request("Hi", stream=True)})
        with pytest.raises(TypeError, match="non-empty str"):
            await batches.create({1: model.request("Hi")})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="non-empty str"):
            await batches.create({"": model.request("Hi")})
        with pytest.raises(TypeError, match="is a Request"):
            await batches.create({"a": "Hi"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="headers differ"):
            await batches.create(
                {"a": model.request("Hi"), "b": model.request("Hi", headers={"x": "1"})}
            )
        with pytest.raises(ValueError, match="Messages requests only"):
            await batches.create({"a": Request("POST", "/v1/messages/count_tokens", {})})
        with pytest.raises(ValueError, match="JSON body"):
            await batches.create({"a": Request("GET", "/v1/models")})
    assert canned.requests == []


async def test_a_vendor_without_a_batch_wire_raises() -> None:
    class Other(Adapter):
        vendor = "other"

        def auth_headers(self, api_key: str | None) -> dict[str, str]:
            return {}

    provider = ai.Provider(Other(), base_url="http://localhost:1")
    with pytest.raises(AIWireError, match="other has no batch API"):
        Batches(provider)
    await provider.aclose()


# -- OpenAI ---------------------------------------------------------------------------


def openai_batch(status: str = "validating", **more: Any) -> dict[str, Any]:
    return {
        "id": "batch_1",
        "object": "batch",
        "endpoint": "/v1/responses",
        "input_file_id": "file-in",
        "completion_window": "24h",
        "status": status,
        "output_file_id": None,
        "error_file_id": None,
        "created_at": 1765360000,
        "completed_at": None,
        "request_counts": {"total": 3, "completed": 1, "failed": 2},
        **more,
    }


def response_body(text: str) -> dict[str, Any]:
    item = {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    return {"id": "resp_1", "status": "completed", "model": "gpt-6.2-sol", "output": [item]}


async def test_openai_create_uploads_jsonl_then_creates(canned: Canned) -> None:
    canned.add({"id": "file-in", "object": "file", "purpose": "batch"}, openai_batch())
    async with ai.openai("sk-o", transport=canned.transport, max_retries=0) as p:
        model = p.model("gpt-6.2-sol")
        items = {"a": model.request("Hi"), "b": model.request("Bye")}
        batch = await Batches(p).create(items, extra={"metadata": {"job": "nightly"}})
    upload, create = canned.requests
    assert upload["path"] == "/v1/files"
    assert upload["headers"]["content-type"].startswith("multipart/form-data")
    form: bytes = upload["body"]
    assert b'name="purpose"\r\n\r\nbatch' in form
    assert b'filename="batch.jsonl"' in form
    assert b"Content-Type: application/jsonl" in form or b"content-type: application/jsonl" in form
    line = {"custom_id": "a", "method": "POST", "url": "/v1/responses", "body": items["a"].body}
    assert dumps(line).encode() in form
    assert create["path"] == "/v1/batches"
    assert create["body"] == {
        "input_file_id": "file-in",
        "endpoint": "/v1/responses",
        "completion_window": "24h",
        "metadata": {"job": "nightly"},
    }
    assert (batch.id, batch.state, batch.state_raw) == ("batch_1", "running", "validating")
    assert batch.vendor == "openai"
    assert (batch.counts.total, batch.counts.succeeded, batch.counts.errored) == (3, 1, 2)
    assert batch.counts.processing is None


async def test_openai_get_cancel_results(canned: Canned) -> None:
    expired = {"code": "batch_expired", "message": "too late"}
    bad = {"error": {"type": "invalid_request_error", "message": "no", "code": None}}
    canned.add(
        openai_batch("cancelling"),
        openai_batch(
            "completed",
            completed_at=1765363600,
            output_file_id="file-out",
            error_file_id="file-err",
        ),
        jsonl(
            {
                "id": "batch_req_1",
                "custom_id": "a",
                "response": {"status_code": 200, "request_id": "r1", "body": response_body("Hi!")},
                "error": None,
            }
        ),
        jsonl(
            {
                "id": "batch_req_2",
                "custom_id": "b",
                "response": {"status_code": 400, "request_id": "r2", "body": bad},
                "error": None,
            },
            {"id": "batch_req_3", "custom_id": "c", "response": None, "error": expired},
        ),
    )
    async with ai.openai("sk-o", transport=canned.transport, max_retries=0) as p:
        batches = Batches(p)
        cancelling = await batches.cancel("batch_1")
        assert canned.last["path"] == "/v1/batches/batch_1/cancel"
        done = await batches.get("batch_1")
        assert canned.last["path"] == "/v1/batches/batch_1"
        results = [r async for r in batches.results(done)]
    assert cancelling.state == "cancelling"
    assert (done.state, done.ended_at) == ("done", 1765363600)
    assert [req["path"] for req in canned.requests[2:]] == [
        "/v1/files/file-out/content",
        "/v1/files/file-err/content",
    ]
    assert [(r.key, r.outcome) for r in results] == [
        ("a", "succeeded"),
        ("b", "errored"),
        ("c", "expired"),
    ]
    assert results[0].reply is not None
    assert results[0].reply.text == "Hi!"
    assert results[0].raw["response"]["request_id"] == "r1"
    assert isinstance(results[1].error, APIError)
    assert results[1].error.status == 400
    assert results[1].error.message == "no"
    assert isinstance(results[2].error, APIError)
    assert results[2].error.kind == "batch_expired"


async def test_openai_chat_batches_name_the_chat_endpoint(canned: Canned) -> None:
    body = {
        "id": "c1",
        "object": "chat.completion",
        "model": "gpt-6.2-sol",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Yo"}, "finish_reason": "stop"}
        ],
    }
    canned.add(
        {"id": "file-in"},
        openai_batch(endpoint="/v1/chat/completions"),
        jsonl({"custom_id": "a", "response": {"status_code": 200, "body": body}, "error": None}),
    )
    async with ai.openai("sk-o", api="chat", transport=canned.transport, max_retries=0) as p:
        batches = Batches(p)
        await batches.create({"a": p.model("gpt-6.2-sol").request("Hi")})
        done = batches._wire.parse(openai_batch("completed", output_file_id="file-out"))
        results = [r async for r in batches.results(done)]
    assert b'"url":"/v1/chat/completions"' in canned.requests[0]["body"]
    assert canned.requests[1]["body"]["endpoint"] == "/v1/chat/completions"
    assert results[0].reply is not None
    assert results[0].reply.text == "Yo"


async def test_openai_rejects_other_endpoints(canned: Canned) -> None:
    async with ai.openai("sk-o", transport=canned.transport, max_retries=0) as p:
        with pytest.raises(ValueError, match="/responses requests only"):
            await Batches(p).create({"a": Request("POST", "/embeddings", {"input": "x"})})
    assert canned.requests == []


async def test_openai_running_batch_has_no_results(canned: Canned) -> None:
    async with ai.openai("sk-o", transport=canned.transport, max_retries=0) as p:
        batches = Batches(p)
        running = batches._wire.parse(openai_batch("in_progress"))
        with pytest.raises(AIWireError, match="no results yet"):
            [r async for r in batches.results(running)]
        failed = batches._wire.parse(openai_batch("failed"))
        assert failed.state == "failed"
        with pytest.raises(AIWireError, match="failed with no results"):
            [r async for r in batches.results(failed)]


# -- Gemini ---------------------------------------------------------------------------


def gemini(canned: Canned) -> ai.Provider:
    return ai.gemini("gk", transport=canned.transport, max_retries=0)


def candidate(text: str) -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3},
    }


def operation(state: str = "BATCH_STATE_PENDING", **more: Any) -> dict[str, Any]:
    return {
        "name": "batches/b1",
        "metadata": {
            "@type": "type.googleapis.com/google.ai.generativelanguage.v1beta.GenerateContentBatch",
            "name": "batches/b1",
            "model": "models/gemini-4-neon",
            "state": state,
            "createTime": "2026-12-10T10:00:00Z",
            "batchStats": {"requestCount": "2", "pendingRequestCount": "2"},
        },
        **more,
    }


async def test_gemini_create_sends_inline_requests(canned: Canned) -> None:
    canned.add(operation())
    async with gemini(canned) as p:
        model = p.model("gemini-4-neon")
        items = {"a": model.request("Hi"), "b": model.request("Bye")}
        batch = await Batches(p).create(items, extra={"batch": {"displayName": "nightly"}})
    req = canned.last
    assert req["path"] == "/v1beta/models/gemini-4-neon:batchGenerateContent"
    assert req["headers"]["x-goog-api-key"] == "gk"
    assert req["body"] == {
        "batch": {
            "model": "models/gemini-4-neon",
            "displayName": "nightly",
            "inputConfig": {
                "requests": {
                    "requests": [
                        {"request": items["a"].body, "metadata": {"key": "a"}},
                        {"request": items["b"].body, "metadata": {"key": "b"}},
                    ]
                }
            },
        }
    }
    assert (batch.id, batch.state, batch.state_raw) == (
        "batches/b1",
        "running",
        "BATCH_STATE_PENDING",
    )
    assert (batch.counts.total, batch.counts.processing) == (2, 2)
    assert batch.created_at == "2026-12-10T10:00:00Z"


async def test_gemini_takes_one_model(canned: Canned) -> None:
    async with gemini(canned) as p:
        items = {
            "a": p.model("gemini-4-neon").request("Hi"),
            "b": p.model("gemini-4-argon").request("Hi"),
        }
        with pytest.raises(ValueError, match="one model"):
            await Batches(p).create(items)
        count = Request("POST", "/v1beta/models/gemini-4-neon:countTokens", {})
        with pytest.raises(ValueError, match="generateContent requests only"):
            await Batches(p).create({"a": count})
    assert canned.requests == []


async def test_gemini_inline_results(canned: Canned) -> None:
    inlined = [
        {"response": candidate("Hi!"), "metadata": {"key": "a"}},
        {
            "error": {"code": 400, "message": "bad part", "status": "INVALID_ARGUMENT"},
            "metadata": {"key": "b"},
        },
    ]
    done = operation(
        "BATCH_STATE_SUCCEEDED",
        done=True,
        response={
            "@type": "type.googleapis.com/google.ai.generativelanguage.v1beta.GenerateContentBatchOutput",
            "inlinedResponses": {"inlinedResponses": inlined},
        },
    )
    done["metadata"]["endTime"] = "2026-12-10T10:05:00Z"
    canned.add(done)
    async with gemini(canned) as p:
        batches = Batches(p)
        batch = await batches.wait("b1", poll=0)
        results = [r async for r in batches.results(batch)]
    assert canned.last["path"] == "/v1beta/batches/b1"
    assert (batch.state, batch.ended_at) == ("done", "2026-12-10T10:05:00Z")
    assert [(r.key, r.outcome) for r in results] == [("a", "succeeded"), ("b", "errored")]
    assert results[0].reply is not None
    assert results[0].reply.text == "Hi!"
    assert results[0].reply.usage.output == 3
    assert isinstance(results[1].error, APIError)
    assert results[1].error.message == "bad part"
    assert len(canned.requests) == 1  # inline results: no download


async def test_gemini_file_results_and_cancel(canned: Canned) -> None:
    done = operation("JOB_STATE_SUCCEEDED", done=True, response={"responsesFile": "files/out-1"})
    canned.add(
        {},  # a cancel answers with an empty body
        operation("BATCH_STATE_CANCELLED"),
        done,
        jsonl(
            {"key": "a", "response": candidate("One")},
            {"key": "b", "error": {"code": 500, "message": "boom"}},
        ),
    )
    async with gemini(canned) as p:
        batches = Batches(p)
        cancelled = await batches.cancel("batches/b1")
        batch = await batches.get("b1")
        results = [r async for r in batches.results(batch)]
    assert canned.requests[0]["method"] == "POST"
    assert canned.requests[0]["path"] == "/v1beta/batches/b1:cancel"
    assert canned.requests[1]["path"] == "/v1beta/batches/b1"
    assert cancelled.state == "cancelled"
    assert batch.state == "done"
    assert canned.last["path"] == "/download/v1beta/files/out-1:download"
    assert canned.last["query"] == "alt=media"
    assert [(r.key, r.outcome) for r in results] == [("a", "succeeded"), ("b", "errored")]
    assert results[0].reply is not None
    assert results[0].reply.text == "One"


async def test_gemini_output_parsing(canned: Canned) -> None:
    async with gemini(canned) as p:
        batches = Batches(p)
        batch: Batch = batches._wire.parse(
            operation(
                "BATCH_STATE_SUCCEEDED",
                response={
                    "inlinedResponses": {
                        "inlinedResponses": [{"response": candidate('{"name":"Rome"}')}]
                    }
                },
            )
        )
        results = [r async for r in batches.results(batch, output=City)]
    assert results[0].key == "0"  # no metadata came back: the position
    assert results[0].reply is not None
    assert results[0].reply.output == City("Rome")
