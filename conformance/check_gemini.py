"""Gemini: request bodies vs the v1beta discovery document, and spec-valid
response/stream samples through the adapter.

Run: sh run.sh check_gemini.py
"""

from __future__ import annotations

import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stario_aiwire as ai
from stario_aiwire import ToolResult, user
from common import (
    Table,
    build_chat,
    build_count,
    chat_variants,
    check,
    image_calls,
    speech_calls,
    validate,
    verdict,
    weather,
)
from discovery import Discovery

D = Discovery(os.path.join(HERE, "specs", "gemini_discovery.json"))
V_GEN = D.validator("GenerateContentRequest")
V_COUNT = D.validator("CountTokensRequest")
V_BEMB = D.validator("BatchEmbedContentsRequest")
V_RESP = D.validator("GenerateContentResponse", request=False)


def path_ok(req, action: str) -> list[str]:
    m = D.method("models", action.split("?")[0])
    want = "/" + m["flatPath"].replace("{modelsId}", "gemini-3-pro")
    got = req.path.split("?")[0]
    probs = []
    if req.method != m["httpMethod"] or got != want:
        probs.append(f"path {req.method} {req.path} != {m['httpMethod']} {want}")
    if action.startswith("streamGenerateContent") and "alt=sse" not in req.path:
        probs.append("stream without alt=sse")
    return probs


def gen_errors(body) -> list[str]:
    # `model` is "Required." but travels in the URL for generateContent
    return [e for e in validate(V_GEN, body) if e != ": 'model' is a required property"]


def requests(t: Table, model) -> None:
    for label, prompt, opts in chat_variants():
        req = t.run(label, lambda: build_chat(model, prompt, opts))
        if req is None:
            continue
        action = "streamGenerateContent?alt=sse" if req.stream else "generateContent"
        problems = path_ok(req, action) + gen_errors(req.body)
        t.add(label, verdict(problems), " || ".join(problems))
        if opts.get("output") or opts.get("stream"):
            continue
        creq = t.run("count: " + label, lambda: build_count(model, prompt, opts))
        if creq is None:
            continue
        problems = path_ok(creq, "countTokens") + validate(V_COUNT, creq.body)
        t.add("count: " + label, verdict(problems), " || ".join(problems))
    a = model.provider.adapter
    for label, req in [("embed", a.embed_request("gemini-3-pro", ["a", "b"], None)),
                       ("embed dims", a.embed_request("gemini-3-pro", ["a"], 256))]:
        problems = path_ok(req, "batchEmbedContents") + validate(V_BEMB, req.body)
        for r in req.body["requests"]:
            if "outputDimensionality" in r:
                problems.append("NOTE EmbedContentRequest.outputDimensionality is deprecated in the spec: use embedContentConfig.outputDimensionality")
        t.add(label, verdict(problems), " || ".join(problems))
    from stario_aiwire.vendors._base import ImageCall
    extra_calls = [("generate background", ImageCall("gemini-3-pro", "A fox", background="transparent"))]
    for label, call in image_calls("gemini-3-pro") + extra_calls:
        req = t.run("image " + label, lambda: a.image_request(call))
        if req is None:
            continue
        problems = path_ok(req, "generateContent") + gen_errors(req.body)
        t.add("image " + label, verdict(problems), " || ".join(problems))
    for label, call in speech_calls("gemini-3-pro"):
        req = t.run(label, lambda: a.speech_request(call))
        if req is None:
            continue
        problems = path_ok(req, "generateContent") + gen_errors(req.body)
        t.add(label, verdict(problems), " || ".join(problems))
    # enum casing probe: what we send for effort/background vs the spec enums
    for label, opts in [("effort low", {"effort": "low"}), ("effort HIGH", {"effort": "HIGH"})]:
        req = model.request("Hi", **opts)
        problems = gen_errors(req.body)
        t.add("enum probe " + label + f" -> {req.body['generationConfig']}", verdict(problems), " || ".join(problems))


# -- responses -----------------------------------------------------------------------

USAGE = {"promptTokenCount": 100, "candidatesTokenCount": 20, "totalTokenCount": 160, "cachedContentTokenCount": 60,
         "thoughtsTokenCount": 30, "toolUsePromptTokenCount": 10,
         "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 100}]}


def resp(parts, finish="STOP", usage=USAGE, **extra):
    d = {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish, "index": 0}],
         "usageMetadata": usage, "modelVersion": "gemini-3-pro", "responseId": "r1"}
    d.update(extra)
    return d


SAMPLES = [
    ("text + thought summary + signature",
     resp([{"text": "Plan.", "thought": True}, {"text": "Hello", "thoughtSignature": "c2ln"}]),
     {"text": "Hello", "thinking": "Plan.", "stop": "end", "input": 110, "output": 50, "cache_read": 60, "reasoning": 30}),
    ("function call with id + signature",
     resp([{"functionCall": {"id": "fc1", "name": "weather", "args": {"city": "Oslo"}}, "thoughtSignature": "c2ln"}]),
     {"stop": "tool_calls", "calls": [("fc1", "weather", {"city": "Oslo"})]}),
    ("function call without id (2.5)",
     resp([{"functionCall": {"name": "weather", "args": {"city": "Oslo"}}}]),
     {"stop": "tool_calls"}),
    ("MAX_TOKENS", resp([{"text": "Part"}], "MAX_TOKENS"), {"stop": "max_tokens", "text": "Part"}),
    ("SAFETY", resp([], "SAFETY"), {"stop": "content_filter"}),
    ("blocked prompt", {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5}},
     {"stop": "refusal"}),
    ("MALFORMED_FUNCTION_CALL", resp([], "MALFORMED_FUNCTION_CALL"), {"stop": "other"}),
    ("image part", resp([{"text": "Here"}, {"inlineData": {"mimeType": "image/png", "data": "iVBORw0K"}}]),
     {"stop": "end", "images": 1}),
]


def expect(reply, exp, problems):
    for k, v in exp.items():
        if k in ("input", "output", "cache_read", "cache_write", "reasoning"):
            got = getattr(reply.usage, k)
        elif k == "calls":
            got = [(c.id, c.name, c.arguments) for c in reply.tool_calls]
        elif k == "images":
            got = len(reply.images)
        else:
            got = getattr(reply, k)
        check(got == v, f"{k} {got!r} != {v!r}", problems)


def responses(t: Table, model) -> list:
    a = model.provider.adapter
    out = []
    for label, data, exp in SAMPLES:
        problems = [f"SAMPLE NOT SPEC-VALID: {e}" for e in validate(V_RESP, data)]
        reply = a.reply(copy.deepcopy(data))
        expect(reply, exp, problems)
        t.add("reply " + label, verdict(problems), " || ".join(problems))
        out.append((label, reply))
    # speech
    data = resp([{"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": "AAAA"}}])
    problems = [f"SAMPLE NOT SPEC-VALID: {e}" for e in validate(V_RESP, data)]
    from stario_aiwire.vendors._base import SpeechCall
    au = a.speech(data, {}, SpeechCall("m", "x", "Puck"))
    check(au.media_type.startswith("audio/L16") and au.data == b"\x00\x00\x00", f"audio {au}", problems)
    t.add("speech reply", verdict(problems), " || ".join(problems))
    # embeddings / count
    data = {"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]}
    problems = [f"SAMPLE: {e}" for e in validate(D.validator("BatchEmbedContentsResponse", False), data)]
    e = a.embeddings(data)
    check(len(e.vectors) == 2 and abs(e.vectors[1][1] - 0.4) < 1e-6, "vectors", problems)
    t.add("batchEmbedContents reply", verdict(problems), " || ".join(problems))
    data = {"totalTokens": 31, "cachedContentTokenCount": 0, "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 31}]}
    problems = [f"SAMPLE: {e}" for e in validate(D.validator("CountTokensResponse", False), data)]
    check(a.token_count(data).input == 31 if hasattr(a.token_count(data), "input") else a.token_count(data).tokens == 31, "count", problems)
    t.add("countTokens reply", verdict(problems), " || ".join(problems))
    return out


def stream(t: Table, model):
    a = model.provider.adapter
    chunks = [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "Pl", "thought": True}]}, "index": 0}], "modelVersion": "gemini-3-pro", "responseId": "r1"},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "an.", "thought": True}]}, "index": 0}], "modelVersion": "gemini-3-pro", "responseId": "r1"},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}, "index": 0}], "modelVersion": "gemini-3-pro", "responseId": "r1"},
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "lo", "thoughtSignature": "c2ln"}]}, "index": 0}], "modelVersion": "gemini-3-pro", "responseId": "r1"},
        {"candidates": [{"content": {"role": "model", "parts": [{"functionCall": {"id": "fc1", "name": "weather", "args": {"city": "Oslo"}}, "thoughtSignature": "c2ln"}]},
                         "finishReason": "STOP", "index": 0}], "usageMetadata": USAGE, "modelVersion": "gemini-3-pro", "responseId": "r1"},
    ]
    problems = []
    for c in chunks:
        for e in validate(V_RESP, c):
            problems.append(f"SAMPLE: {e}")
    st = a.stream_state()
    out: list = []
    for c in chunks:
        st.feed("", copy.deepcopy(c), out)
    check(st.done, "not done", problems)
    r = st.finish()
    expect(r, {"text": "Hello", "thinking": "Plan.", "stop": "tool_calls", "calls": [("fc1", "weather", {"city": "Oslo"})],
               "input": 110, "output": 50, "cache_read": 60, "reasoning": 30}, problems)
    t.add("stream thought+text+call", verdict(problems), " || ".join(problems))
    return [("stream", r)]


def replay(t: Table, model, replies) -> None:
    for label, reply in replies:
        hist = [user("Hi"), reply.message]
        results = [ToolResult(c.id, "sunny") for c in reply.tool_calls]
        hist.append(user(*results) if results else user("go on"))
        req = t.run("replay " + label, lambda: model.request(hist, tools=[weather]))
        if req is None:
            continue
        problems = gen_errors(req.body)
        t.add("replay " + label, verdict(problems), " || ".join(problems))


def main():
    model = ai.gemini(api_key="test").model("gemini-3-pro")
    t = Table(f"gemini v1beta (discovery revision {D.doc['revision']})")
    requests(t, model)
    rs = responses(t, model)
    rs += stream(t, model)
    replay(t, model, rs)
    t.print()


if __name__ == "__main__":
    main()
