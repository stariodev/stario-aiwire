"""Messages and their parts: one shape for every vendor.

The rule for vendor state is the same for every part: a part a vendor made
carries `vendor` (the adapter's name) and `raw` (the exact block the vendor
sent). The adapter of that vendor sends `raw` back unchanged; any other
adapter translates the part from its plain fields. So a conversation keeps
signatures, encrypted reasoning and ids for its own vendor, and still moves
to another vendor with its words intact.

A plain `str` is a text part wherever a part is taken.
"""

from __future__ import annotations

import base64 as _b64
import os
from dataclasses import dataclass, field
from typing import Any, Literal

from stario_aiwire._errors import AIWireError

type Role = Literal["user", "assistant", "system"]


@dataclass(slots=True, frozen=True)
class Text:
    """Text a model wrote (a `str` is enough for text you write).

    `Text(manual, cache=True)` marks a prompt-cache breakpoint after this
    text where caching is opt-in (Anthropic: `cache_control` on the block);
    vendors that cache by themselves get the plain text.
    """

    text: str
    vendor: str = ""
    raw: Any = field(default=None, compare=False, repr=False)
    cache: bool = field(default=False, compare=False, repr=False)

    def __str__(self) -> str:
        return self.text


class _Bytes:
    """Bytes with a media type, encoded to base64 once and decoded only on use.

    A part from a vendor often arrives as base64: it is kept as given and
    decoded the first time `data` is read. A part you make from bytes is
    encoded the first time a request needs it, then reused on every turn.
    """

    __slots__ = ("_b64", "_data", "media_type", "raw", "vendor")

    def __init__(
        self,
        data: bytes | None,
        media_type: str,
        *,
        base64: str | None = None,
        vendor: str = "",
        raw: Any = None,
    ) -> None:
        if data is None and base64 is None:
            raise ValueError(f"{type(self).__name__} needs data= or base64=")
        if not media_type:
            raise ValueError(
                f"{type(self).__name__} needs a media_type (or use {type(self).__name__}.file)"
            )
        self._data = data
        self._b64 = base64
        self.media_type = media_type
        self.vendor = vendor
        self.raw = raw

    @property
    def data(self) -> bytes:
        if self._data is None:
            try:
                self._data = _b64.b64decode(self._b64 or "")
            except ValueError as exc:  # binascii.Error: a vendor's base64 that does not decode
                raise AIWireError(
                    f"the {type(self).__name__}'s base64 does not decode: {exc}"
                ) from None
        return self._data

    def base64(self) -> str:
        if self._b64 is None:
            self._b64 = _b64.b64encode(self.data).decode("ascii")
        return self._b64

    def data_url(self) -> str:
        return f"data:{self.media_type};base64,{self.base64()}"

    def save(self, path: str | os.PathLike[str]) -> None:
        with open(path, "wb") as f:
            f.write(self.data)

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and self.media_type == other.media_type  # type: ignore[attr-defined]
            and self.data == other.data  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((type(self), self.media_type, self.data))

    def __repr__(self) -> str:
        size = len(self._data) if self._data is not None else len(self._b64 or "") * 3 // 4
        return f"{type(self).__name__}({self.media_type}, {size} bytes)"


class Image(_Bytes):
    """An image: bytes with their media type, or a URL the vendor fetches.

    `Image(data, "image/jpeg")`, `Image.file("cat.jpg")`, `Image.from_url("https://...")`.
    """

    __slots__ = ("url",)

    def __init__(
        self,
        data: bytes | None = None,
        media_type: str = "",
        *,
        url: str | None = None,
        base64: str | None = None,
        vendor: str = "",
        raw: Any = None,
    ) -> None:
        self.url = url
        if url is not None:
            if data is not None or base64 is not None:
                raise ValueError("Image takes data, base64 or url, one of them")
            _Bytes._data.__set__(self, None)  # type: ignore[attr-defined]
            _Bytes._b64.__set__(self, None)  # type: ignore[attr-defined]
            self.media_type = media_type
            self.vendor = vendor
            self.raw = raw
            return
        super().__init__(data, media_type, base64=base64, vendor=vendor, raw=raw)

    @classmethod
    def file(cls, path: str | os.PathLike[str], media_type: str | None = None) -> Image:
        """Read an image file; the media type comes from the extension."""
        return cls(_read(path), media_type or _guess(path))

    @classmethod
    def from_url(cls, url: str, media_type: str = "") -> Image:
        return cls(url=url, media_type=media_type)

    @property
    def data(self) -> bytes:
        if self.url is not None:
            raise ValueError("this image is a URL; fetch it to get its bytes")
        return _Bytes.data.fget(self)  # type: ignore[attr-defined]

    def data_url(self) -> str:
        return self.url if self.url is not None else _Bytes.data_url(self)

    def __eq__(self, other: object) -> bool:
        if type(other) is not Image:
            return False
        if self.url is not None or other.url is not None:
            return self.url == other.url
        return _Bytes.__eq__(self, other)

    def __hash__(self) -> int:
        return hash(self.url) if self.url is not None else _Bytes.__hash__(self)

    def __repr__(self) -> str:
        return f"Image(url={self.url!r})" if self.url is not None else _Bytes.__repr__(self)


class Audio(_Bytes):
    """Sound: input for a model that listens, or speech a model made.

    Speech comes as the vendor sent it: `media_type` says what the bytes
    are (`audio/mpeg`, `audio/wav`, `audio/L16;rate=24000`). `to_wav()`
    wraps raw 16-bit PCM in a WAV header, when you want a file.
    """

    __slots__ = ("name",)

    def __init__(
        self,
        data: bytes | None = None,
        media_type: str = "",
        name: str | None = None,
        *,
        base64: str | None = None,
        vendor: str = "",
        raw: Any = None,
    ) -> None:
        super().__init__(data, media_type, base64=base64, vendor=vendor, raw=raw)
        self.name = name

    @classmethod
    def file(cls, path: str | os.PathLike[str], media_type: str | None = None) -> Audio:
        return cls(_read(path), media_type or _guess(path), os.path.basename(path))

    @property
    def format(self) -> str:
        """The short name vendors ask for: `wav`, `mp3`, `flac`, `m4a`, `pcm`..."""
        subtype = self.media_type.split("/", 1)[-1].split(";", 1)[0].lower()
        return _AUDIO_FORMATS.get(subtype, subtype)

    def to_wav(self) -> Audio:
        """This audio as a WAV file. Raw 16-bit PCM (`audio/L16`, `audio/pcm`)
        gets a header, with the rate and channels its media type states
        (24 kHz mono when it states none). WAV comes back as it is; another
        format raises `ValueError` (converting it needs a codec)."""
        if self.format == "wav":
            return self
        if self.format not in ("l16", "pcm"):
            raise ValueError(f"cannot turn {self.media_type} into WAV without a codec")
        params = _media_params(self.media_type)
        rate = int(params.get("rate", 24000))
        channels = int(params.get("channels", 1))
        pcm = self.data
        # Vendors send little-endian samples under "audio/L16" (Google's own
        # samples write them into WAV as they are); swap only when told.
        if params.get("endian") == "big":
            pcm = _swap16(pcm)
        name = (self.name or "audio").rsplit(".", 1)[0] + ".wav"
        return Audio(_wav(pcm, rate, channels), "audio/wav", name)


class Document(_Bytes):
    """A document the model reads (PDF, plain text). `name` is sent only if given."""

    __slots__ = ("name",)

    def __init__(
        self,
        data: bytes | None = None,
        media_type: str = "",
        name: str | None = None,
        *,
        base64: str | None = None,
        vendor: str = "",
        raw: Any = None,
    ) -> None:
        super().__init__(data, media_type, base64=base64, vendor=vendor, raw=raw)
        self.name = name

    @classmethod
    def file(cls, path: str | os.PathLike[str], media_type: str | None = None) -> Document:
        return cls(_read(path), media_type or _guess(path), os.path.basename(path))


@dataclass(slots=True, frozen=True)
class ToolCall:
    """The model asks to run a tool.

    `arguments` is the parsed JSON object. When the model's JSON did not
    parse (an output limit cut it), `arguments` is `{}` and `invalid` holds
    the text; running the tool then returns an error result that says so.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    invalid: str | None = None
    vendor: str = ""
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(slots=True, frozen=True)
class ToolResult:
    """What a tool returned, sent back in a user message.

    `name` is the tool's name (Gemini needs it; the adapter finds it in the
    conversation when it is missing).
    """

    id: str
    content: str | tuple[str | Image, ...]
    is_error: bool = False
    name: str | None = None


@dataclass(slots=True, frozen=True)
class Thinking:
    """The model's reasoning: `text` is what is readable (often a summary,
    often empty); `raw` is the block with its signature or encrypted content."""

    text: str = ""
    vendor: str = ""
    raw: Any = field(default=None, compare=False, repr=False)


@dataclass(slots=True, frozen=True)
class VendorBlock:
    """A block this library does not model (server tool calls and results,
    fallback markers, compaction, code execution...), kept to go back to
    its vendor as it came. Other vendors do not receive it."""

    vendor: str
    raw: Any = field(compare=False)

    @property
    def type(self) -> str:
        return str(self.raw.get("type", "")) if isinstance(self.raw, dict) else ""

    def __repr__(self) -> str:
        return f"VendorBlock({self.vendor}, {self.type or '?'})"


type Part = str | Text | Image | Audio | Document | ToolCall | ToolResult | Thinking | VendorBlock


@dataclass(slots=True, frozen=True)
class Message:
    """One turn of a conversation."""

    role: Role
    parts: tuple[Part, ...]

    @property
    def text(self) -> str:
        """The text parts, joined."""
        out: list[str] = []
        for p in self.parts:
            if type(p) is str:
                out.append(p)
            elif type(p) is Text:
                out.append(p.text)
        return "".join(out)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [p for p in self.parts if type(p) is ToolCall]

    @property
    def images(self) -> list[Image]:
        return [p for p in self.parts if type(p) is Image]

    def __repr__(self) -> str:
        return f"{self.role}({', '.join(_short(p) for p in self.parts)})"


def user(*parts: Part) -> Message:
    """A user message: `user("What is in this photo?", Image.file("cat.jpg"))`."""
    return Message("user", parts)


def assistant(*parts: Part) -> Message:
    return Message("assistant", parts)


def system(text: str) -> Message:
    """A system message. First in a conversation it is the system prompt;
    later, it goes where the vendor takes one (Anthropic and OpenAI do;
    Gemini raises)."""
    return Message("system", (text,))


type Prompt = str | Message | list[Message] | tuple[Message, ...]


def as_messages(prompt: Prompt) -> list[Message]:
    """A prompt as a new list of messages; a `str` is one user message."""
    if isinstance(prompt, str):
        return [Message("user", (prompt,))]
    if isinstance(prompt, Message):
        return [prompt]
    messages = list(prompt)
    for m in messages:
        if not isinstance(m, Message):
            raise TypeError(
                f"a conversation holds Message values, got {type(m).__name__}; "
                "build them with user(), assistant() and system()"
            )
    return messages


def text_of(part: Any) -> str | None:
    """The text of a text part (`str` or `Text`), else None."""
    if type(part) is str:
        return part
    if type(part) is Text:
        return part.text
    return None


# -- files and media types ----------------------------------------------------------

# The types model vendors read. `mimetypes` (and the system tables it reads)
# loads only for a file outside this list.
_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".html": "text/html",
    ".json": "application/json",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/ogg",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
    ".aac": "audio/aac",
}
_AUDIO_FORMATS = {
    "mpeg": "mp3",
    "mp3": "mp3",
    "x-wav": "wav",
    "wave": "wav",
    "wav": "wav",
    "mp4": "m4a",
    "x-m4a": "m4a",
    "l16": "l16",
    "pcm": "pcm",
}


def _read(path: str | os.PathLike[str]) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _guess(path: str | os.PathLike[str]) -> str:
    name = os.fspath(path)
    kind = _TYPES.get(os.path.splitext(name)[1].lower())
    if kind is None:
        import mimetypes

        kind = mimetypes.guess_type(name)[0]
    if kind is None:
        raise ValueError(f"cannot tell the media type of {name!r}: pass media_type=")
    return kind


def _media_params(media_type: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for piece in media_type.split(";")[1:]:
        key, _, value = piece.strip().partition("=")
        out[key.lower()] = value.strip().lower()
    return out


def _swap16(pcm: bytes) -> bytes:
    from array import array

    samples = array("h", pcm[: len(pcm) - len(pcm) % 2])
    samples.byteswap()
    return samples.tobytes()


def _wav(pcm: bytes, rate: int, channels: int, width: int = 2) -> bytes:
    """A WAV file around 16-bit PCM: a 44-byte header (`wave` is not imported)."""
    import struct

    block = channels * width
    pad = b"\0" if len(pcm) % 2 else b""
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm) + len(pad), b"WAVE", b"fmt ", 16, 1, channels, rate,
        rate * block, block, width * 8, b"data", len(pcm),
    )  # fmt: skip
    return header + pcm + pad


def _short(part: Part) -> str:
    text = text_of(part)
    if text is not None:
        return repr(text if len(text) <= 60 else text[:57] + "...")
    return repr(part)
