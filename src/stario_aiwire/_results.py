"""What calls return. Every result keeps the vendor's JSON (`raw`) and the
HTTP `headers` and `status`: the typed fields are views over them, never a
replacement."""

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from stario.http import Headers

from array import array
from dataclasses import dataclass, field
from typing import Literal

from stario_aiwire._parts import Image, Message, Thinking, ToolCall

type Stop = Literal[
    "end",  # the model finished its turn
    "max_tokens",  # the output limit cut it off
    "tool_calls",  # the model wants tools run
    "stop_sequence",  # a stop sequence matched
    "refusal",  # the model or a safety layer declined
    "content_filter",  # the vendor's filter cut the output
    "pause",  # a server tool loop paused (Anthropic `pause_turn`): send the turn back
    "cancelled",  # the app left a stream before the end: the reply holds what arrived
    "other",  # anything else: `stop_raw` holds the vendor's word
]


@dataclass(slots=True)
class Usage:
    """Tokens of one call, as the vendor counted them.

    `input` counts every input token, cached ones included, on every vendor.
    `cache_read` and `cache_write` are the cached parts; `reasoning` is the
    part of `output` spent thinking, where reported. `raw` is the vendor's
    usage object, with everything these five leave out.
    """

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    reasoning: int = 0
    raw: Any = field(default=None, compare=False, repr=False)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
            self.reasoning + other.reasoning,
        )

    @property
    def total(self) -> int:
        return self.input + self.output


@dataclass(slots=True)
class Reply[T = Any]:
    """One model turn. Append `reply.message` to the conversation to go on.

    - `raw`: the vendor's whole JSON (for a stream, the reply it built).
    - `headers`, `status`: the HTTP answer (rate limits, request ids).
    - `output`: the parsed value, when the call asked for structured output.
    """

    message: Message
    stop: Stop
    stop_raw: str
    usage: Usage
    model: str = ""
    id: str = ""
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200
    output: T = field(default=cast(T, None))

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def thinking(self) -> str:
        return "".join(p.text for p in self.message.parts if type(p) is Thinking)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls

    @property
    def images(self) -> list[Image]:
        """Images the model made in this turn."""
        return self.message.images

    def __repr__(self) -> str:
        text = self.text
        shown = text if len(text) <= 80 else text[:77] + "..."
        calls = f", tool_calls={[c.name for c in self.tool_calls]}" if self.tool_calls else ""
        return f"Reply({shown!r}, stop={self.stop!r}{calls}, usage={self.usage})"


@dataclass(slots=True)
class Run[T = Any]:
    """A tool loop: every reply in order, the whole conversation, the usage summed.

    `run.text`, `run.output` and `run.stop` read the last reply.
    """

    replies: list[Reply[Any]]
    messages: list[Message]
    usage: Usage

    @property
    def reply(self) -> Reply[T]:
        return cast(Reply[T], self.replies[-1])

    @property
    def text(self) -> str:
        return self.replies[-1].text

    @property
    def output(self) -> T:
        return cast(T, self.replies[-1].output)

    @property
    def stop(self) -> Stop:
        return self.replies[-1].stop

    @property
    def steps(self) -> int:
        return len(self.replies)

    def __repr__(self) -> str:
        return f"Run({self.steps} step(s), stop={self.stop!r}, usage={self.usage})"


# -- stream events -------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class TextDelta:
    """More of the answer."""

    text: str


@dataclass(slots=True, frozen=True)
class ThinkingDelta:
    """More of the readable reasoning."""

    text: str


@dataclass(slots=True, frozen=True)
class ToolCallDelta:
    """A piece of a tool call's JSON arguments. `index` tells calls apart;
    `id` and `name` are set on a call's first piece."""

    index: int
    id: str
    name: str
    arguments: str


@dataclass(slots=True, frozen=True)
class VendorEvent:
    """A stream event that is not a delta: `type` is the vendor's event name,
    `data` its parsed JSON. Nothing the vendor streams is hidden."""

    type: str
    data: Any = field(repr=False)


type Event = TextDelta | ThinkingDelta | ToolCallDelta | VendorEvent


# -- the calls that are not chat turns ------------------------------------------------


@dataclass(slots=True)
class Images:
    """Images a model made. `image` is the first; `text` is any words that came with them."""

    images: list[Image]
    usage: Usage = field(default_factory=Usage)
    text: str = ""
    model: str = ""
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200

    @property
    def image(self) -> Image:
        if not self.images:
            raise IndexError("the vendor returned no image")
        return self.images[0]


@dataclass(slots=True)
class Transcript:
    """Speech as text. `segments` are the vendor's timed pieces, when asked for."""

    text: str
    language: str = ""
    duration: float | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200


@dataclass(slots=True)
class Embeddings:
    """One vector (`array("f")`) per text, in order.

    `raw` is the vendor's JSON without the vector values: they are in
    `vectors`, and a second copy would double the memory (the key is absent).
    """

    vectors: list[array]
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, index: int) -> array:
        return self.vectors[index]


@dataclass(slots=True)
class TokenCount:
    """Input tokens a call would cost."""

    tokens: int
    raw: Any = field(default=None, repr=False)
    headers: Headers = field(default=cast(Any, None), repr=False)  # set by every call
    status: int = 200

    def __int__(self) -> int:
        return self.tokens


@dataclass(slots=True)
class ModelInfo:
    """One model a vendor offers; limits are `None` where the vendor does not say."""

    id: str
    name: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: Any = field(default=None, repr=False)
