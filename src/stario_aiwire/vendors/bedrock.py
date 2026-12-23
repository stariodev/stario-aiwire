"""Claude on Amazon Bedrock: `InvokeModel` on `bedrock-runtime`.

The body is the Anthropic Messages body with three changes: no `model` (it
is in the path, URL-quoted), no `stream` (streaming is its own route), and
`anthropic_version` (`bedrock-2023-05-31` unless set). Betas go in the body
as `anthropic_beta`. Replies are the Anthropic message JSON, so every part
keeps `vendor="anthropic"` and goes back exactly to Claude anywhere.

- `POST /model/{id}/invoke`; streams on `/model/{id}/invoke-with-response-stream`,
  in AWS's binary event stream: each `chunk` frame holds one Anthropic
  stream event in base64. An `exception` frame raises the vendor's error.
- `count_tokens` uses `POST /model/{id}/count-tokens` with the invoke body
  (base64) under `input.invokeModel.body`.
- Bedrock has no Anthropic model listing: `models()` raises.
- Errors: `{"message": ...}`, the kind in the `x-amzn-errortype` header.
"""

from __future__ import annotations

import struct
from collections.abc import AsyncIterator, Sequence
from typing import Any
from urllib.parse import quote

from stario.json import dumps as json_dumps
from stario.json import loads as json_loads

from stario_aiwire._errors import (
    AIWireError,
    APIError,
    BadRequestError,
    OverloadedError,
    RateLimitError,
    ServerError,
)
from stario_aiwire._request import Request, merge
from stario_aiwire._results import ModelInfo, TokenCount
from stario_aiwire.vendors._base import Call, vendor_error
from stario_aiwire.vendors.anthropic import AnthropicAdapter

VENDOR = "bedrock"
VERSION = "bedrock-2023-05-31"
EVENT_STREAM = "application/vnd.amazon.eventstream"
MAX_MESSAGE_BYTES = 16 * 1024 * 1024

# Exception frames inside a stream, by `:exception-type` (the HTTP status the
# API reference gives each: 429, 503, 500, 424, 408, 400).
_EXCEPTIONS: dict[str, type[APIError]] = {
    "throttlingException": RateLimitError,
    "serviceUnavailableException": OverloadedError,
    "internalServerException": ServerError,
    "modelStreamErrorException": ServerError,
    "modelTimeoutException": ServerError,
    "validationException": BadRequestError,
}


class BedrockAdapter(AnthropicAdapter):
    """The Anthropic adapter, reshaped for Bedrock's InvokeModel routes."""

    vendor = VENDOR
    batches = False  # the cloud's own batch service differs

    def __init__(self, *, betas: Sequence[str] = (), anthropic_version: str = VERSION) -> None:
        super().__init__(betas=betas)
        self.anthropic_version = anthropic_version

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        """A Bedrock API key goes as a bearer token; without one, SigV4 signs."""
        return {"authorization": f"Bearer {api_key}"} if api_key else {}

    def error(self, status: int | None, data: Any, headers: Any) -> APIError:
        err = vendor_error(VENDOR, status, data, headers)
        if headers is not None:
            err.kind = err.kind or (headers.get("x-amzn-errortype") or "").split(":")[0]
            err.request_id = err.request_id or headers.get("x-amzn-requestid") or ""
        return err

    def _body(self, call: Call) -> dict[str, Any]:
        body = super().chat_request(call).body
        del body["model"]
        body.pop("stream", None)
        body["anthropic_version"] = self.anthropic_version
        if self.betas:
            body["anthropic_beta"] = list(self.betas)
        return body

    def chat_request(self, call: Call) -> Request:
        action = "invoke-with-response-stream" if call.stream else "invoke"
        headers = {"accept": EVENT_STREAM} if call.stream else {}
        path = f"/model/{quote(call.model, safe='')}/{action}"
        return Request("POST", path, self._body(call), headers=headers, stream=call.stream)

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        import base64

        inner = self._body(call)
        if extra:
            merge(inner, extra)
        body = base64.b64encode(json_dumps(inner).encode()).decode()
        path = f"/model/{quote(call.model, safe='')}/count-tokens"
        return Request("POST", path, {"input": {"invokeModel": {"body": body}}})

    def token_count(self, data: Any) -> TokenCount:
        return TokenCount(int(data.get("inputTokens") or 0), raw=data)

    def models_request(self, cursor: str | None) -> Request:
        raise self._none("model listing")

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        raise self._none("model listing")

    async def decode_stream(self, response: Any) -> AsyncIterator[tuple[str, Any]]:
        """The Anthropic stream events inside Bedrock's event stream."""
        import base64

        async for headers, payload in event_stream(response.iter_bytes()):
            kind = headers.get(":message-type")
            if kind == "event":
                data: Any = json_loads(payload) if payload else {}
                if headers.get(":event-type") == "chunk" and "bytes" in data:
                    event: Any = json_loads(base64.b64decode(data["bytes"]))
                    yield event.get("type") or "", event
                else:
                    yield str(headers.get(":event-type") or ""), data
            elif kind == "exception":
                raise _exception(str(headers.get(":exception-type") or ""), payload, response)
            else:  # an "error" frame: code and message in headers
                code = str(headers.get(":error-code") or "")
                message = str(headers.get(":error-message") or "")
                raise APIError(message or code or "event stream error", kind=code, vendor=VENDOR)


def _exception(kind: str, payload: bytes, response: Any) -> APIError:
    """The error an `exception` frame carries, classed by its kind."""
    try:
        body: Any = json_loads(payload)
    except ValueError:
        body = payload.decode("utf-8", "replace")
    message = body.get("message") or body.get("Message") if isinstance(body, dict) else body
    cls = _EXCEPTIONS.get(kind, APIError)
    return cls(
        str(message or kind),
        kind=kind,
        headers=response.headers,
        body=body,
        vendor=VENDOR,
    )


# -- the AWS event stream -----------------------------------------------------------

# Value sizes of the fixed-size header types (bool true/false carry no value).
_FIXED = {0: 0, 1: 0, 2: 1, 3: 2, 4: 4, 5: 8, 8: 8, 9: 16}


async def event_stream(chunks: AsyncIterator[bytes]) -> AsyncIterator[tuple[dict[str, Any], bytes]]:
    """`(headers, payload)` for each message of an AWS event stream.

    A message is a 12-byte prelude (total length, headers length, CRC32 of
    the first 8 bytes), the headers, the payload, and a CRC32 of everything
    before it. A CRC that does not match, or bytes left over at the end,
    raise `AIWireError`.
    """
    import zlib

    buffer = bytearray()
    async for chunk in chunks:
        buffer += chunk
        while len(buffer) >= 12:
            total, header_len, prelude_crc = struct.unpack_from(">III", buffer)
            if zlib.crc32(buffer[:8]) != prelude_crc:
                raise AIWireError("event stream: the prelude CRC does not match")
            if total > MAX_MESSAGE_BYTES or total < 16 + header_len:
                raise AIWireError(f"event stream: a message of {total} bytes")
            if len(buffer) < total:
                break
            message = bytes(buffer[:total])
            del buffer[:total]
            if zlib.crc32(message[:-4]) != struct.unpack_from(">I", message, total - 4)[0]:
                raise AIWireError("event stream: the message CRC does not match")
            yield _headers(message[12 : 12 + header_len]), message[12 + header_len : -4]
    if buffer:
        raise AIWireError(f"event stream: it ended inside a message ({len(buffer)} bytes left)")


def _headers(data: bytes) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pos = 0
    while pos < len(data):
        size = data[pos]
        name = data[pos + 1 : pos + 1 + size].decode()
        kind = data[pos + 1 + size]
        pos += 2 + size
        if kind in (6, 7):  # bytes, string: a 2-byte length first
            length = int.from_bytes(data[pos : pos + 2], "big")
            raw = data[pos + 2 : pos + 2 + length]
            out[name] = raw.decode() if kind == 7 else raw
            pos += 2 + length
        elif kind in _FIXED:
            width = _FIXED[kind]
            raw = data[pos : pos + width]
            out[name] = (
                kind == 0
                if kind < 2
                else raw
                if kind == 9
                else int.from_bytes(raw, "big", signed=True)
            )
            pos += width
        else:
            raise AIWireError(f"event stream: header {name!r} has an unknown type {kind}")
    return out
