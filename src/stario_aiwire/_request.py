"""`Request`: a call as a plain value. Build it, read it, change it, send it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Request:
    """What goes to the vendor, before it goes.

    ```python
    req = model.request(history, tools=[weather])
    req.body["metadata"] = {"user_id": "42"}   # any field the vendor takes
    del req.body["max_tokens"]                 # any default the library set
    reply = await model.generate(req)
    ```

    - `body`: the JSON body, a plain dict (empty, and not sent, on a GET or
      a multipart upload, which uses `form` and `files`).
    - `headers`: per-request headers, over the provider's.
    - `stream`: built for `model.stream()` (some vendors stream on another path).
    - `output`: the type structured output is parsed into; it is not sent.
    - `binary`: the answer is raw bytes (speech), not JSON.
    - `timeout`: seconds for this call; `...` means the provider's default.
    """

    method: str
    path: str
    body: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    stream: bool = False
    output: Any = None
    form: dict[str, Any] | None = None
    files: list[tuple[str, tuple[str, bytes, str]]] | None = None
    binary: bool = False
    timeout: Any = ...

    def __repr__(self) -> str:
        keys = ", ".join(self.body) if self.body else ""
        return f"Request({self.method} {self.path}, body keys: {keys})"


def merge(body: dict[str, Any], extra: dict[str, Any] | None) -> dict[str, Any]:
    """Merge `extra` into `body` in place, last: nested dicts merge, anything
    else replaces (a `None` is sent as JSON null). To drop a key the library
    set, edit the `Request` instead."""
    if extra:
        for key, value in extra.items():
            current = body.get(key)
            if isinstance(value, dict) and isinstance(current, dict):
                body[key] = merge(dict(current), value)
            else:
                body[key] = copy_json(value)
    return body


def copy_json(value: Any) -> Any:
    """A copy of nested dicts and lists (the rest is immutable JSON: shared)."""
    if isinstance(value, dict):
        return {k: copy_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [copy_json(v) for v in value]
    return value
