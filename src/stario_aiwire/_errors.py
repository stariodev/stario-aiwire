"""Errors. A vendor's error becomes a class chosen by its HTTP status.

Connection failures and deadlines come from Stario's client unchanged:
`stario.http.client.ConnectError`, `ProtocolError`, and `TimeoutError`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from stario.http import Headers

    from stario_aiwire._results import Reply


class AIWireError(Exception):
    """Base of every error this library raises itself."""


class UnsupportedError(AIWireError, ValueError):
    """The vendor's API has no field or route for what the call asked: raised
    before a request. A `ValueError` too, so older `except ValueError` works."""


class APIError(AIWireError):
    """The vendor answered with an error.

    - `status`: the HTTP status; `None` for an error event inside a stream.
    - `kind`: the vendor's error type (`rate_limit_error`, `RESOURCE_EXHAUSTED`).
    - `request_id`, `retry_after`: from the headers, when the vendor sent them.
    - `headers`: every response header (rate limits included).
    - `body`: the parsed error body, as the vendor sent it.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        kind: str = "",
        request_id: str = "",
        retry_after: float | None = None,
        headers: Headers | None = None,
        body: Any = None,
        vendor: str = "",
        model: str = "",
        method: str = "",
        path: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.kind = kind
        self.request_id = request_id
        self.retry_after = retry_after
        self.headers: Headers = cast(Any, headers)  # set from the response by the library
        self.body = body
        self.vendor = vendor
        self.model = model
        self.method = method
        self.path = path

    def __str__(self) -> str:
        head = f"{self.vendor} " if self.vendor else ""
        head += f"{self.status} " if self.status is not None else "stream error "
        head += f"{self.kind}: " if self.kind else ""
        on_model = f" on {self.model}" if self.model else ""
        where = f" ({self.method} {self.path})" if self.method and self.path else ""
        tail = f" (request {self.request_id})" if self.request_id else ""
        return f"{head}{self.message}{on_model}{where}{tail}"


class BadRequestError(APIError):
    """400, 404, 413, 422: the request is wrong (or the model name is)."""


class AuthenticationError(APIError):
    """401, 403: the key is missing, wrong, or not allowed."""


class RateLimitError(APIError):
    """429: too many requests or tokens, or a spend cap."""


class OverloadedError(APIError):
    """503, 529: the vendor is busy."""


class ServerError(APIError):
    """Any other 5xx."""


def error_class(status: int | None) -> type[APIError]:
    if status is None:
        return APIError
    if status in (401, 403):
        return AuthenticationError
    if status == 429:
        return RateLimitError
    if status in (503, 529):
        return OverloadedError
    if status >= 500:
        return ServerError
    if status >= 400:
        return BadRequestError
    return APIError


class OutputError(AIWireError):
    """The answer does not fit the requested type. `reply` is the whole reply."""

    def __init__(self, message: str, reply: Reply | None = None) -> None:
        super().__init__(message)
        self.reply = reply


class RefusalError(OutputError):
    """The model declined, or the vendor's filter stopped it."""


class IncompleteError(OutputError):
    """The output limit cut the answer off."""


class StreamEndedError(AIWireError):
    """A stream closed before the vendor's final event. `reply` holds what came."""

    def __init__(self, message: str, reply: Reply | None = None) -> None:
        super().__init__(message)
        self.reply = reply
