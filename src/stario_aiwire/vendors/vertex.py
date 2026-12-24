"""Google Cloud Vertex AI: Claude (`publishers/anthropic`) and Gemini (`publishers/google`).

Paths start at the host, with the API version: `/v1/projects/{project}/
locations/{region}/publishers/{publisher}/models/{model}:{method}`.
`vertex_host(region)` gives the host: `aiplatform.googleapis.com` for
`global`, `aiplatform.{us|eu}.rep.googleapis.com` for the multi-regions,
`{region}-aiplatform.googleapis.com` for a region.

Claude: the Anthropic Messages body without `model` (it is in the path),
with `anthropic_version` (`vertex-2023-10-16` unless set), on `:rawPredict`
and, streamed as server-sent events, `:streamRawPredict`. Token counting
uses the `count-tokens:rawPredict` model, with `model` in the body.

Gemini: the Gemini API body on `:generateContent`,
`:streamGenerateContent?alt=sse` and `:countTokens` (the body itself, not
wrapped). Embeddings use `:predict` (`instances[].content`,
`parameters.outputDimensionality`). Models come from
`/v1beta1/publishers/google/models`.

Replies keep `vendor="anthropic"` or `vendor="gemini"` on their parts, so
a conversation moves between Vertex and the vendor's own API unchanged.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from stario_aiwire._request import Request, merge
from stario_aiwire._results import Embeddings, ModelInfo
from stario_aiwire.vendors._base import Call, ImageCall, SpeechCall
from stario_aiwire.vendors.anthropic import AnthropicAdapter
from stario_aiwire.vendors.gemini import GeminiAdapter

VENDOR = "vertex"
ANTHROPIC_VERSION = "vertex-2023-10-16"


def vertex_host(region: str) -> str:
    """The Vertex AI host for a region, `global`, or a multi-region (`us`, `eu`)."""
    if region == "global":
        return "https://aiplatform.googleapis.com"
    if region in ("us", "eu"):
        return f"https://aiplatform.{region}.rep.googleapis.com"
    return f"https://{region}-aiplatform.googleapis.com"


def _models(project: str, region: str, publisher: str) -> str:
    return f"/v1/projects/{project}/locations/{region}/publishers/{publisher}/models"


class VertexAnthropicAdapter(AnthropicAdapter):
    """Claude on Vertex AI. Betas go in the `anthropic-beta` header, as on Anthropic's API."""

    vendor = VENDOR
    batches = False  # the cloud's own batch service differs

    def __init__(
        self,
        project: str,
        region: str,
        *,
        betas: Sequence[str] = (),
        anthropic_version: str = ANTHROPIC_VERSION,
    ) -> None:
        super().__init__(betas=betas)
        self.prefix = _models(project, region, "anthropic")
        self.anthropic_version = anthropic_version

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        """A static access token goes as a bearer token; the version is in the body."""
        headers = {"anthropic-beta": ",".join(self.betas)} if self.betas else {}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        return headers

    def chat_request(self, call: Call) -> Request:
        body = super().chat_request(call).body
        del body["model"]
        body["anthropic_version"] = self.anthropic_version
        method = "streamRawPredict" if call.stream else "rawPredict"
        path = f"{self.prefix}/{quote(call.model, safe='@')}:{method}"
        return Request("POST", path, body, stream=call.stream)

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        # The base builds it from this class's chat body, which has no model.
        body = {
            "model": call.model,
            "anthropic_version": self.anthropic_version,
            **super().count_request(call).body,
        }
        if extra:
            merge(body, extra)
        return Request("POST", f"{self.prefix}/count-tokens:rawPredict", body)

    def models_request(self, cursor: str | None) -> Request:
        raise self._none("model listing")

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        raise self._none("model listing")


class VertexGeminiAdapter(GeminiAdapter):
    """Gemini on Vertex AI: the Gemini adapter on Vertex paths."""

    vendor = VENDOR
    batches = False  # the cloud's own batch service differs

    def __init__(self, project: str, region: str) -> None:
        self.prefix = _models(project, region, "google")

    def auth_headers(self, api_key: str | None) -> dict[str, str]:
        """A static access token goes as a bearer token."""
        return {"authorization": f"Bearer {api_key}"} if api_key else {}

    def _moved(self, req: Request) -> Request:
        """The Gemini API request on its Vertex path (`/v1beta/models/m:x` -> `.../models/m:x`)."""
        req.path = f"{self.prefix}/{req.path.removeprefix('/v1beta/models/')}"
        return req

    def chat_request(self, call: Call) -> Request:
        return self._moved(super().chat_request(call))

    def image_request(self, call: ImageCall) -> Request:
        return self._moved(super().image_request(call))

    def speech_request(self, call: SpeechCall) -> Request:
        return self._moved(super().speech_request(call))

    def count_request(self, call: Call, extra: dict[str, Any] | None = None) -> Request:
        body = super().chat_request(call).body
        if extra:
            merge(body, extra)
        return Request("POST", f"{self.prefix}/{_name(call.model)}:countTokens", body)

    def embed_request(self, model: str, texts: Sequence[str], dimensions: int | None) -> Request:
        body: dict[str, Any] = {"instances": [{"content": text} for text in texts]}
        if dimensions is not None:
            body["parameters"] = {"outputDimensionality": dimensions}
        return Request("POST", f"{self.prefix}/{_name(model)}:predict", body)

    def embeddings(self, data: Any) -> Embeddings:
        predictions = data.get("predictions") or ()
        vectors = [array("f", (p.get("embeddings") or {}).get("values") or ()) for p in predictions]
        raw = {
            **data,
            "predictions": [
                {
                    **p,
                    "embeddings": {
                        k: v for k, v in (p.get("embeddings") or {}).items() if k != "values"
                    },
                }
                for p in predictions
            ],
        }
        return Embeddings(vectors, raw=raw)

    def models_request(self, cursor: str | None) -> Request:
        path = "/v1beta1/publishers/google/models?pageSize=100"
        if cursor:
            path += f"&pageToken={quote(cursor, safe='')}"
        return Request("GET", path)

    def model_page(self, data: Any) -> tuple[list[ModelInfo], str | None]:
        out = [
            ModelInfo((m.get("name") or "").rsplit("/", 1)[-1], raw=m)
            for m in data.get("publisherModels") or ()
        ]
        return out, data.get("nextPageToken") or None


def _name(model: str) -> str:
    return model.removeprefix("models/")
