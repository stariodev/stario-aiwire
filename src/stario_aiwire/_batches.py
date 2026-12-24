"""Batch jobs: many requests sent as one job, at about half the price.

```python
items = {f"doc-{i}": model.request(user(text)) for i, text in enumerate(texts)}
batch = await provider.batches.create(items)
batch = await provider.batches.wait(batch)  # polls every 30 s
async for result in provider.batches.results(batch):
    print(result.key, result.reply.text if result.reply else result.outcome)
```

Each item is a `Request` from `model.request(...)` (not streamed), under a
key of your choice: the vendor's custom id, which comes back on its result.
Results come back in any order. Each answer is a `Reply` parsed by the
provider's adapter, as `generate` parses one.

The wire, per vendor:

- Anthropic: Message Batches (`/v1/messages/batches`); results are the
  JSONL file at the batch's `results_url`.
- OpenAI, and every Chat Completions host: the items go up as a JSONL file
  (`POST /files`, purpose `batch`), then `POST /batches`; results are the
  JSONL files `output_file_id` and `error_file_id`. A host without these
  routes answers with its own error. One batch takes one endpoint.
- Gemini: `models/{model}:batchGenerateContent` with the items inline; one
  batch takes one model. Results come inline in the batch, or as a file.

A vendor takes request headers once per batch, not per item: the items'
headers go on the create call, and items with different headers raise
`ValueError`. `extra` merges into the body of the create call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from stario.http import Headers

import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import quote, urlsplit

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._errors import AIWireError, APIError, OutputError, UnsupportedError
from stario_aiwire._provider import (
    _NOT_ANSWERS,
    MAX_EVENT_BYTES,
    Provider,
    _apply_output,
    _decode_error_body,
    _json,
    _parse,
)
from stario_aiwire._request import Request, merge
from stario_aiwire._results import Reply
from stario_aiwire.vendors._base import SHAPE_ERRORS, checked, malformed
from stario_aiwire.vendors.anthropic import AnthropicAdapter
from stario_aiwire.vendors.chat import ChatAdapter
from stario_aiwire.vendors.gemini import GeminiAdapter
from stario_aiwire.vendors.openai import ResponsesAdapter

type BatchState = Literal[
    "running", "done", "cancelling", "cancelled", "expired", "failed", "other"
]
"""`running` until the vendor ends the job; `other` is a word this library
does not know (`state_raw` holds it), and `wait` stops on it."""

type Outcome = Literal["succeeded", "errored", "cancelled", "expired"]

_WAITING = ("running", "cancelling")


@dataclass(slots=True)
class BatchCounts:
    """Requests in a batch by outcome, where the vendor counts them (`None`
    where it does not)."""

    total: int | None = None
    processing: int | None = None
    succeeded: int | None = None
    errored: int | None = None
    cancelled: int | None = None
    expired: int | None = None


@dataclass(slots=True)
class Batch:
    """One batch job, as the vendor last described it.

    - `state`: the neutral state; `state_raw` the vendor's own word.
    - `created_at`, `ended_at`: as the vendor sent them (a string or a Unix time).
    - `raw`: the vendor's JSON (file ids, `results_url`, expiry, errors).
    """

    id: str
    state: BatchState
    state_raw: str
    counts: BatchCounts
    created_at: Any = None
    ended_at: Any = None
    vendor: str = ""
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200


@dataclass(slots=True)
class BatchResult:
    """The result of one item.

    - `key`: the item's key (the vendor's custom id).
    - `outcome`: `succeeded`, `errored`, `cancelled` or `expired`.
    - `reply`: the answer, when the item succeeded.
    - `error`: the vendor's `APIError` for an item that errored, or the
      `OutputError` (with the reply) when `results(output=T)` could not parse it.
    - `raw`: the vendor's whole line for this item.
    """

    key: str
    outcome: Outcome
    reply: Reply | None = None
    error: APIError | OutputError | None = None
    raw: Any = field(default=None, repr=False)


class Batches:
    """Batch jobs on one provider: `create`, `get`, `wait`, `cancel`, `results`.

    A vendor this library has no batch wire for raises `UnsupportedError` here.
    """

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        adapter = provider.adapter
        if not getattr(adapter, "batches", True):
            raise UnsupportedError(
                f"{provider.name} has no batch API in stario-aiwire "
                "(the cloud hosts have their own batch services; reach them with provider.send)"
            )
        if isinstance(adapter, AnthropicAdapter):
            self._wire: _Wire = _Anthropic(provider)
        elif isinstance(adapter, ResponsesAdapter | ChatAdapter):
            self._wire = _OpenAI(provider)
        elif isinstance(adapter, GeminiAdapter):
            self._wire = _Gemini(provider)
        else:
            raise UnsupportedError(f"{provider.name} has no batch API in stario-aiwire")

    async def create(
        self, items: Mapping[str, Request], *, extra: dict[str, Any] | None = None
    ) -> Batch:
        """Send `items` (key to `Request`) as one batch job and return it.

        Raises `TypeError` or `ValueError` before a request for a key that is
        not a non-empty `str`, a streamed `Request`, a `Request` that is not a
        JSON chat turn, or items whose headers differ.
        """
        headers = _check(items)
        return await self._wire.create(items, headers, extra)

    async def get(self, batch: Batch | str) -> Batch:
        """The batch as the vendor describes it now."""
        return await self._wire.get(_id(batch))

    async def cancel(self, batch: Batch | str) -> Batch:
        """Ask the vendor to cancel the batch; items done so far keep their results."""
        return await self._wire.cancel(_id(batch))

    async def wait(
        self, batch: Batch | str, *, poll: float = 30.0, timeout: float | None = None
    ) -> Batch:
        """Poll every `poll` seconds until the batch is no longer running or
        cancelling, and return it. Past `timeout` seconds: `TimeoutError`."""
        async with asyncio.timeout(timeout):
            current = await self.get(batch)
            while current.state in _WAITING:
                await asyncio.sleep(poll)
                current = await self.get(current)
            return current

    async def results(
        self, batch: Batch | str, *, output: Any = None
    ) -> AsyncIterator[BatchResult]:
        """Each item's result, read line by line as the vendor sends them.

        A `Batch` is read as given (pass the one `wait` returned); an id is
        fetched first. With `output=SomeType`, each answer is parsed as
        `generate(output=...)` parses one; an answer that does not fit puts
        the `OutputError` in `error` and keeps the `reply`.
        """
        current = batch if isinstance(batch, Batch) else await self.get(batch)
        line: Any = None  # the item being read, shown when it is not the vendor's shape
        try:
            async for result in self._wire.results(current):
                line = result.raw
                _check_result(result)
                reply = result.reply
                if output is not None and reply is not None and reply.stop not in _NOT_ANSWERS:
                    try:
                        _apply_output(reply, output)
                    except OutputError as exc:
                        result.error = exc
                yield result
        except AIWireError:
            raise
        except SHAPE_ERRORS as exc:  # a result file or line of another shape
            raise malformed(self.provider.adapter.vendor, exc, line) from exc


# -- shared --------------------------------------------------------------------------


def _id(batch: Batch | str) -> str:
    return batch.id if isinstance(batch, Batch) else batch


def _check(items: Mapping[str, Request]) -> dict[str, str]:
    """Check the items and return the headers they share."""
    if not items:
        raise ValueError("a batch needs at least one request")
    headers: dict[str, str] | None = None
    for key, req in items.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"a batch key is a non-empty str, not {key!r}")
        if not isinstance(req, Request):
            raise TypeError(f"{key!r}: a batch item is a Request (model.request(...))")
        if req.stream:
            raise ValueError(
                f"{key!r}: a batch item cannot stream; build it with model.request(...)"
            )
        if req.method != "POST" or req.form is not None or req.files or req.binary:
            raise ValueError(f"{key!r}: a batch item is a chat turn with a JSON body")
        if headers is None:
            headers = req.headers
        elif req.headers != headers:
            raise ValueError(
                f"{key!r}: the items' headers differ; a batch sends one set of headers, "
                "on the create call"
            )
    return dict(headers or {})


def _int(value: Any) -> int | None:
    return None if value is None else int(value)


def _check_batch(batch: Batch) -> Batch:
    """`batch`, when its typed fields have their types; else `TypeError`."""
    if type(batch.id) is not str or type(batch.state_raw) is not str:
        raise TypeError(f"a batch id or state is a {type(batch.state_raw).__name__}, not a str")
    for count in _counts(batch.counts):
        if count is not None and type(count) is not int:
            raise TypeError(f"a batch count is a {type(count).__name__}, not an int")
    return batch


def _counts(counts: BatchCounts) -> list[Any]:
    return [getattr(counts, name) for name in BatchCounts.__slots__]  # type: ignore[attr-defined]


def _check_result(result: BatchResult) -> None:
    if type(result.key) is not str:
        raise TypeError(f"a batch result key is a {type(result.key).__name__}, not a str")
    if result.reply is not None:
        checked(result.reply)


def _file_id(data: Any) -> str:
    file_id = data["id"]
    if type(file_id) is not str:
        raise TypeError(f"a file id is a {type(file_id).__name__}, not a str")
    return file_id


class _Wire:
    """The batch routes of one vendor: requests out, `Batch` and results in."""

    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self.adapter = provider.adapter

    async def create(
        self, items: Mapping[str, Request], headers: dict[str, str], extra: dict[str, Any] | None
    ) -> Batch:
        raise NotImplementedError

    async def get(self, batch_id: str) -> Batch:
        raise NotImplementedError

    async def cancel(self, batch_id: str) -> Batch:
        raise NotImplementedError

    def results(self, batch: Batch) -> AsyncIterator[BatchResult]:
        raise NotImplementedError

    def parse(self, data: Any) -> Batch:
        raise NotImplementedError

    async def send(self, request: Request) -> Batch:
        """Send a request whose answer is a batch, and parse it."""
        response = await self.provider.send(request)
        data = _json(self.provider, response)
        batch = _parse(self.adapter, lambda d: _check_batch(self.parse(d)), data)
        batch.vendor = self.provider.name
        batch.headers = response.headers
        batch.status = response.status_code
        return batch

    async def lines(self, path: str) -> AsyncIterator[Any]:
        """A JSONL file, one parsed line at a time, streamed (result files
        can be large). The provider's middleware and retries apply."""
        provider = self.provider
        async with provider.client.stream("GET", path, timeout=provider.stream_timeout) as response:
            if response.status_code >= 400:
                data = _decode_error_body(await response.body())
                err = self.adapter.error(response.status_code, data, response.headers)
                if not err.method:
                    err.method = "GET"
                if not err.path:
                    err.path = path
                raise err
            async for line in response.iter_lines(max_line_length=MAX_EVENT_BYTES):
                if line.strip():
                    yield json_loads(line)

    def no_results(self, batch: Batch) -> AIWireError:
        return AIWireError(
            f"batch {batch.id} has no results yet ({batch.state_raw}): wait() for it first"
        )


# -- Anthropic ------------------------------------------------------------------------

_ANTHROPIC_STATES: dict[str, BatchState] = {"in_progress": "running", "canceling": "cancelling"}


class _Anthropic(_Wire):
    async def create(
        self, items: Mapping[str, Request], headers: dict[str, str], extra: dict[str, Any] | None
    ) -> Batch:
        requests = []
        for key, req in items.items():
            if req.path != "/v1/messages":
                raise ValueError(f"{key!r}: an Anthropic batch takes Messages requests only")
            requests.append({"custom_id": key, "params": req.body})
        body = merge({"requests": requests}, extra)
        return await self.send(Request("POST", "/v1/messages/batches", body, headers=headers))

    async def get(self, batch_id: str) -> Batch:
        return await self.send(Request("GET", f"/v1/messages/batches/{quote(batch_id, safe='')}"))

    async def cancel(self, batch_id: str) -> Batch:
        path = f"/v1/messages/batches/{quote(batch_id, safe='')}/cancel"
        return await self.send(Request("POST", path))

    def parse(self, data: Any) -> Batch:
        word = data.get("processing_status") or ""
        if word == "ended":
            # A cancelled batch ends as "ended" too; cancel_initiated_at tells them apart.
            state: BatchState = "cancelled" if data.get("cancel_initiated_at") else "done"
        else:
            state = _ANTHROPIC_STATES.get(word, "other")
        c = data.get("request_counts") or {}
        parts: list[Any] = [
            c.get(k) for k in ("processing", "succeeded", "errored", "canceled", "expired")
        ]
        counts = BatchCounts(
            total=None if None in parts else sum(parts),
            processing=c.get("processing"),
            succeeded=c.get("succeeded"),
            errored=c.get("errored"),
            cancelled=c.get("canceled"),
            expired=c.get("expired"),
        )
        return Batch(
            data.get("id") or "",
            state,
            word,
            counts,
            data.get("created_at"),
            data.get("ended_at"),
            raw=data,
        )

    async def results(self, batch: Batch) -> AsyncIterator[BatchResult]:
        url = (batch.raw or {}).get("results_url")
        if not url:
            raise self.no_results(batch)
        # The path only: the provider's base URL (a gateway, a proxy) stays in front.
        parts = urlsplit(url)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        async for line in self.lines(path):
            result = line.get("result") or {}
            kind = result.get("type")
            key = line.get("custom_id") or ""
            if kind == "succeeded":
                yield BatchResult(
                    key, "succeeded", self.adapter.reply(result.get("message")), raw=line
                )
            elif kind == "canceled":
                yield BatchResult(key, "cancelled", raw=line)
            elif kind == "expired":
                yield BatchResult(key, "expired", raw=line)
            else:  # "errored", or a type this library does not know
                error = self.adapter.error(None, result.get("error") or result, None)
                yield BatchResult(key, "errored", error=error, raw=line)


# -- OpenAI and the Chat Completions hosts --------------------------------------------

_OPENAI_STATES: dict[str, BatchState] = {
    "validating": "running",
    "in_progress": "running",
    "finalizing": "running",
    "completed": "done",
    "failed": "failed",
    "expired": "expired",
    "cancelling": "cancelling",
    "cancelled": "cancelled",
}
# Error codes OpenAI writes for an item the batch never ran.
_OPENAI_SKIPPED: dict[str, Outcome] = {"batch_expired": "expired", "batch_cancelled": "cancelled"}


class _OpenAI(_Wire):
    async def create(
        self, items: Mapping[str, Request], headers: dict[str, str], extra: dict[str, Any] | None
    ) -> Batch:
        chat = "/responses" if isinstance(self.adapter, ResponsesAdapter) else "/chat/completions"
        # The provider's paths sit under its /v1 base URL; a batch line names the full path.
        endpoint = f"/v1{chat}"
        lines = []
        for key, req in items.items():
            if req.path != chat:
                raise ValueError(f"{key!r}: this batch takes {chat} requests only, not {req.path}")
            line = {"custom_id": key, "method": "POST", "url": endpoint, "body": req.body}
            lines.append(json_dumps(line))
        data = ("\n".join(lines) + "\n").encode()
        upload = Request(
            "POST",
            "/files",
            form={"purpose": "batch"},
            files=[("file", ("batch.jsonl", data, "application/jsonl"))],
            headers=headers,
        )
        answer = await self.provider.send(upload)
        file_id = _parse(self.adapter, _file_id, _json(self.provider, answer))
        body = merge(
            {"input_file_id": file_id, "endpoint": endpoint, "completion_window": "24h"}, extra
        )
        return await self.send(Request("POST", "/batches", body, headers=headers))

    async def get(self, batch_id: str) -> Batch:
        return await self.send(Request("GET", f"/batches/{quote(batch_id, safe='')}"))

    async def cancel(self, batch_id: str) -> Batch:
        return await self.send(Request("POST", f"/batches/{quote(batch_id, safe='')}/cancel"))

    def parse(self, data: Any) -> Batch:
        word = data.get("status") or ""
        c = data.get("request_counts") or {}
        ended = (
            data.get("completed_at")
            or data.get("failed_at")
            or data.get("expired_at")
            or data.get("cancelled_at")
        )
        return Batch(
            data.get("id") or "",
            _OPENAI_STATES.get(word, "other"),
            word,
            BatchCounts(
                total=c.get("total"), succeeded=c.get("completed"), errored=c.get("failed")
            ),
            data.get("created_at"),
            ended,
            raw=data,
        )

    async def results(self, batch: Batch) -> AsyncIterator[BatchResult]:
        raw = batch.raw or {}
        files = [raw[k] for k in ("output_file_id", "error_file_id") if raw.get(k)]
        if not files and batch.state in _WAITING:
            raise self.no_results(batch)
        if not files and batch.state in ("failed", "expired"):
            raise AIWireError(
                f"batch {batch.id} {batch.state_raw} with no results: {raw.get('errors')!r}"
            )
        for file_id in files:
            async for line in self.lines(f"/files/{quote(file_id, safe='')}/content"):
                yield self._result(line)

    def _result(self, line: Any) -> BatchResult:
        key = line.get("custom_id") or ""
        error = line.get("error")
        if error:
            outcome = _OPENAI_SKIPPED.get(str(error.get("code") or ""), "errored")
            return BatchResult(
                key, outcome, error=self.adapter.error(None, {"error": error}, None), raw=line
            )
        response = line.get("response") or {}
        status = response.get("status_code") or 200
        if status >= 400:
            failure = self.adapter.error(status, response.get("body"), None)
            return BatchResult(key, "errored", error=failure, raw=line)
        reply = self.adapter.reply(response.get("body"))
        reply.status = status
        return BatchResult(key, "succeeded", reply, raw=line)


# -- Gemini ----------------------------------------------------------------------------

_GEMINI_STATES: dict[str, BatchState] = {
    "PENDING": "running",
    "RUNNING": "running",
    "SUCCEEDED": "done",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "EXPIRED": "expired",
}


def _gemini_name(batch_id: str) -> str:
    return batch_id if batch_id.startswith("batches/") else f"batches/{batch_id}"


class _Gemini(_Wire):
    async def create(
        self, items: Mapping[str, Request], headers: dict[str, str], extra: dict[str, Any] | None
    ) -> Batch:
        model: str | None = None
        requests = []
        for key, req in items.items():
            head, _, action = req.path.rpartition(":")
            _, found, name = head.partition("/models/")
            if action != "generateContent" or not found:
                raise ValueError(f"{key!r}: a Gemini batch takes generateContent requests only")
            if model is None:
                model = name
            elif name != model:
                raise ValueError(f"{key!r}: a Gemini batch takes one model ({model}), not {name}")
            requests.append({"request": req.body, "metadata": {"key": key}})
        batch = {
            "model": f"models/{model}",
            "displayName": f"stario-aiwire batch of {len(requests)}",  # the API requires a name
            "inputConfig": {"requests": {"requests": requests}},
        }
        body = merge({"batch": batch}, extra)
        path = f"/v1beta/models/{model}:batchGenerateContent"
        return await self.send(Request("POST", path, body, headers=headers))

    async def get(self, batch_id: str) -> Batch:
        return await self.send(Request("GET", f"/v1beta/{_gemini_name(batch_id)}"))

    async def cancel(self, batch_id: str) -> Batch:
        """Gemini answers a cancel with an empty body: the batch is fetched after it."""
        await self.provider.send(Request("POST", f"/v1beta/{_gemini_name(batch_id)}:cancel"))
        return await self.get(batch_id)

    def parse(self, data: Any) -> Batch:
        # The answer is a long-running operation; the batch itself is its `metadata`.
        inner = data.get("metadata") if isinstance(data.get("metadata"), dict) else data
        word = inner.get("state") or ""
        short = word.removeprefix("BATCH_STATE_").removeprefix("JOB_STATE_")
        stats = inner.get("batchStats") or {}
        counts = BatchCounts(
            total=_int(stats.get("requestCount")),
            processing=_int(stats.get("pendingRequestCount")),
            succeeded=_int(stats.get("successfulRequestCount")),
            errored=_int(stats.get("failedRequestCount")),
        )
        return Batch(
            data.get("name") or inner.get("name") or "",
            _GEMINI_STATES.get(short, "other"),
            word,
            counts,
            inner.get("createTime"),
            inner.get("endTime"),
            raw=data,
        )

    async def results(self, batch: Batch) -> AsyncIterator[BatchResult]:
        raw = batch.raw or {}
        inner = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else raw
        output = raw.get("response") or inner.get("output") or {}
        inlined = output.get("inlinedResponses")
        if isinstance(inlined, dict):
            inlined = inlined.get("inlinedResponses")
        file_name = output.get("responsesFile")
        if inlined is None and not file_name:
            if batch.state in _WAITING:
                raise self.no_results(batch)
            return
        for index, item in enumerate(inlined or ()):
            # Inline results come in the items' order, each with the metadata sent.
            key = (item.get("metadata") or {}).get("key") or str(index)
            yield self._result(key, item)
        if file_name:
            async for line in self.lines(f"/download/v1beta/{file_name}:download?alt=media"):
                yield self._result(str(line.get("key") or ""), line)

    def _result(self, key: str, item: Any) -> BatchResult:
        if item.get("error"):
            error = self.adapter.error(None, {"error": item["error"]}, None)
            return BatchResult(key, "errored", error=error, raw=item)
        response = item.get("response")
        if response is None and "candidates" in item:
            response = item  # a file line may be the bare response
        return BatchResult(key, "succeeded", self.adapter.reply(response or {}), raw=item)
