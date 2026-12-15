"""OpenAI: Responses and Chat Completions request bodies, embeddings, images,
speech and transcription, against openai-openapi (openapi.json, main), plus
the spec's own example responses (x-oaiMeta) and crafted spec-valid samples
through the adapters.

Run: sh run.sh check_openai.py
"""

from __future__ import annotations

import base64
import copy
import json
import os
import struct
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
    verdict,
    image_calls,
    speech_calls,
    transcribe_calls,
    validate,
    weather,
)
from oapi import Spec

SPEC = Spec(os.path.join(HERE, "specs", "openai_openapi.json"))
V = {
    n: SPEC.validator(n)
    for n in (
        "CreateResponse",
        "TokenCountsBody",
        "CreateChatCompletionRequest",
        "CreateEmbeddingRequest",
        "CreateImageRequest",
        "EditImageBodyJsonParam",
        "CreateSpeechRequest",
        "CreateTranscriptionRequest",
        "Response",
        "ResponseStreamEvent",
        "CreateChatCompletionResponse",
        "CreateChatCompletionStreamResponse",
        "CreateEmbeddingResponse",
        "ImagesResponse",
        "CreateTranscriptionResponseJson",
        "CreateTranscriptionResponseVerboseJson",
    )
}


def examples(path: str) -> list[tuple[str, str]]:
    ex = SPEC.doc["paths"][path]["post"]["x-oaiMeta"]["examples"]
    if isinstance(ex, dict):
        ex = [ex]
    return [(e.get("title") or "default", e.get("response")) for e in ex if e.get("response")]


def sse(text: str) -> list[tuple[str, dict]]:
    out = []
    event = ""
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                continue
            out.append((event, json.loads(data)))
            event = ""
    return out


def sample_note(t: Table, label: str, name: str, data) -> None:
    errs = validate(V[name], data)
    if errs:
        t.add("sample " + label, "NOTE", f"spec example not strictly valid vs {name}: " + " || ".join(errs[:3]))


# -- requests ------------------------------------------------------------------------


def chat_requests(t: Table, model, schema: str, path: str, count_schema: str | None, count_path: str | None) -> None:
    for label, prompt, opts in chat_variants():
        req = t.run(label, lambda: build_chat(model, prompt, opts))
        if req is None:
            continue
        problems = []
        if req.method != "POST" or req.path != path:
            problems.append(f"path {req.method} {req.path}")
        problems += validate(V[schema], req.body)
        t.add(label, verdict(problems), " || ".join(problems))
        if count_schema and not opts.get("output") and not opts.get("stream"):
            creq = t.run("count: " + label, lambda: build_count(model, prompt, opts))
            if creq is None:
                continue
            problems = [] if creq.path == count_path else [f"path {creq.path}"]
            problems += validate(V[count_schema], creq.body)
            t.add("count: " + label, verdict(problems), " || ".join(problems))


def rest_requests(t: Table, model, *, transcribe_form=True) -> None:
    a = model.provider.adapter
    for label, req in [("embed", a.embed_request("text-embedding-3-small", ["a", "b"], None)),
                       ("embed dims", a.embed_request("text-embedding-3-small", ["a"], 256))]:
        problems = [] if req.path == "/embeddings" else [f"path {req.path}"]
        problems += validate(V["CreateEmbeddingRequest"], req.body)
        t.add(label, verdict(problems), " || ".join(problems))
    for label, call in image_calls("gpt-image-2"):
        req = t.run("image " + label, lambda: a.image_request(call))
        if req is None:
            continue
        name = "EditImageBodyJsonParam" if req.path == "/images/edits" else "CreateImageRequest"
        problems = validate(V[name], req.body)
        t.add(f"image {label} -> {req.path}", verdict(problems), " || ".join(problems))
    for label, call in speech_calls("gpt-4o-mini-tts"):
        req = t.run(label, lambda: a.speech_request(call))
        if req is None:
            continue
        problems = [] if req.path == "/audio/speech" else [f"path {req.path}"]
        problems += validate(V["CreateSpeechRequest"], req.body)
        t.add(label, verdict(problems), " || ".join(problems))
    for label, call in transcribe_calls("gpt-4o-transcribe"):
        req = t.run(label, lambda: a.transcribe_request(call))
        if req is None:
            continue
        form = dict(req.form or {})
        for field, (fname, data, ctype) in req.files or ():
            form[field] = "<binary>"
        problems = [] if req.path == "/audio/transcriptions" else [f"path {req.path}"]
        problems += validate(V["CreateTranscriptionRequest"], form)
        t.add(f"{label} form={sorted(form)}", verdict(problems), " || ".join(problems))


# -- responses -----------------------------------------------------------------------


def expect(reply, exp, problems):
    for k, v in exp.items():
        if k in ("input", "output", "cache_read", "cache_write", "reasoning"):
            got = getattr(reply.usage, k)
        elif k == "calls":
            got = [(c.id, c.name, c.arguments) for c in reply.tool_calls]
        else:
            got = getattr(reply, k)
        check(got == v, f"{k} {got!r} != {v!r}", problems)


def responses_replies(t: Table, model) -> list:
    a = model.provider.adapter
    out = []
    want = {
        "Text input": {"stop": "end"},
        "Functions": {"stop": "tool_calls", "input": 291, "output": 23,
                      "calls": [("call_unLAR8MvFNptuiZK6K6HCy5k", "get_current_weather", {"location": "Boston, MA", "unit": "celsius"})]},
        "Reasoning": {"stop": "end", "text": "The classic tongue twister...", "input": 81, "output": 1035, "reasoning": 832},
    }
    for title, text in examples("/responses"):
        if title == "Streaming":
            continue
        data = json.loads(text)
        sample_note(t, "responses " + title, "Response", data)
        reply = t.run("reply " + title, lambda: a.reply(copy.deepcopy(data)))
        if reply is None:
            continue
        problems = []
        exp = want.get(title, {"stop": "end"})
        expect(reply, exp, problems)
        msgs = [i for i in data["output"] if i["type"] == "message"]
        if msgs:
            joined = "".join(c.get("text", "") for c in msgs[-1]["content"] if c["type"] == "output_text")
            check(joined in reply.text, "text lost", problems)
        t.add("reply " + title, verdict(problems), " || ".join(problems))
        out.append((title, reply))
    # crafted, spec-shaped
    base = json.loads(dict(examples("/responses"))["Reasoning"])
    crafted = []
    r = copy.deepcopy(base)
    r["output"] = [
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Plan."}],
         "encrypted_content": "gAAAA", "status": "completed"},
        {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "weather", "arguments": "{\"city\":\"Oslo\"}", "status": "completed"},
    ]
    r["usage"] = {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 40},
                  "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 12}, "total_tokens": 120}
    crafted.append(("reasoning+function_call+cache", r, {"stop": "tool_calls", "thinking": "Plan.", "input": 100, "output": 20,
                                                          "cache_read": 60, "cache_write": 40, "reasoning": 12,
                                                          "calls": [("call_9", "weather", {"city": "Oslo"})]}))
    r = copy.deepcopy(base)
    r["status"] = "incomplete"
    r["incomplete_details"] = {"reason": "max_output_tokens"}
    crafted.append(("incomplete max_output_tokens", r, {"stop": "max_tokens"}))
    r = copy.deepcopy(base)
    r["output"][0]["content"] = [{"type": "refusal", "refusal": "I can't help."}]
    crafted.append(("refusal", r, {"stop": "refusal", "text": "I can't help."}))
    for label, data, exp in crafted:
        problems = [f"NOTE sample: {e}" for e in validate(V["Response"], data)]
        reply = a.reply(copy.deepcopy(data))
        expect(reply, exp, problems)
        t.add("reply " + label, verdict(problems), " || ".join(problems))
        out.append((label, reply))
    return out


def responses_stream(t: Table, model):
    a = model.provider.adapter
    events = sse(dict(examples("/responses"))["Streaming"])
    problems = []
    for ev, data in events:
        for e in validate(V["ResponseStreamEvent"], data)[:1]:
            problems.append(f"NOTE spec example event {data.get('type')}: {e}")
    st = a.stream_state()
    out: list = []
    for ev, data in events:
        st.feed(ev, copy.deepcopy(data), out)
    check(st.done, "not done", problems)
    reply = st.finish()
    final = [d for e, d in events if d.get("type") == "response.completed"][0]["response"]
    exp = {"stop": "end", "text": "Hi there! How can I assist you today?"}
    if final.get("usage"):
        exp["input"] = final["usage"]["input_tokens"]
        exp["output"] = final["usage"]["output_tokens"]
    expect(reply, exp, problems)
    hard = [p for p in problems if not p.startswith("NOTE")]
    t.add("stream spec example", "FAIL" if hard else "ok", " || ".join(problems))
    # crafted function-call stream
    evs = [
        {"type": "response.created", "sequence_number": 0, "response": {**final, "status": "in_progress", "output": [], "usage": None}},
        {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
         "item": {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "weather", "arguments": "", "status": "in_progress"}},
        {"type": "response.function_call_arguments.delta", "sequence_number": 2, "item_id": "fc_1", "output_index": 0, "delta": "{\"city\":"},
        {"type": "response.function_call_arguments.delta", "sequence_number": 3, "item_id": "fc_1", "output_index": 0, "delta": "\"Oslo\"}"},
        {"type": "response.function_call_arguments.done", "sequence_number": 4, "item_id": "fc_1", "output_index": 0, "name": "weather", "arguments": "{\"city\":\"Oslo\"}"},
        {"type": "response.output_item.done", "sequence_number": 5, "output_index": 0,
         "item": {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "weather", "arguments": "{\"city\":\"Oslo\"}", "status": "completed"}},
        {"type": "response.completed", "sequence_number": 6, "response": {**final, "output": [
            {"type": "function_call", "id": "fc_1", "call_id": "call_9", "name": "weather", "arguments": "{\"city\":\"Oslo\"}", "status": "completed"}]}},
    ]
    problems = []
    for data in evs:
        for e in validate(V["ResponseStreamEvent"], data)[:1]:
            problems.append(f"NOTE sample {data['type']}: {e}")
    st = a.stream_state()
    for data in evs:
        st.feed(data["type"], copy.deepcopy(data), out)
    r2 = st.finish()
    expect(r2, {"stop": "tool_calls", "calls": [("call_9", "weather", {"city": "Oslo"})]}, problems)
    t.add("stream crafted function_call", verdict(problems), " || ".join(problems))
    return [("stream", reply), ("stream fc", r2)]


def chat_replies(t: Table, model) -> list:
    a = model.provider.adapter
    out = []
    for title, text in examples("/chat/completions"):
        if title == "Streaming":
            continue
        data = json.loads(text)
        sample_note(t, "chat " + title, "CreateChatCompletionResponse", data)
        reply = a.reply(copy.deepcopy(data))
        problems = []
        msg = data["choices"][0]["message"]
        exp = {"input": data["usage"]["prompt_tokens"], "output": data["usage"]["completion_tokens"]}
        if msg.get("tool_calls"):
            exp["stop"] = "tool_calls"
            exp["calls"] = [(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]]
        else:
            exp["stop"] = "end"
            exp["text"] = msg["content"]
        expect(reply, exp, problems)
        t.add("chat reply " + title, verdict(problems), " || ".join(problems))
        out.append((title, reply))
    # crafted: cached + reasoning usage, refusal, length
    data = json.loads(dict(examples("/chat/completions"))["Default"])
    data["usage"] = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                     "prompt_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 40, "audio_tokens": 0},
                     "completion_tokens_details": {"reasoning_tokens": 20, "audio_tokens": 0, "accepted_prediction_tokens": 0, "rejected_prediction_tokens": 0}}
    data["choices"][0]["finish_reason"] = "length"
    problems = [f"NOTE sample: {e}" for e in validate(V["CreateChatCompletionResponse"], data)]
    expect(a.reply(copy.deepcopy(data)), {"stop": "max_tokens", "input": 100, "output": 30, "cache_read": 60, "cache_write": 40, "reasoning": 20}, problems)
    t.add("chat reply crafted usage+length", verdict(problems), " || ".join(problems))
    data2 = copy.deepcopy(data)
    data2["choices"][0]["message"] = {"role": "assistant", "content": None, "refusal": "No.", "annotations": []}
    data2["choices"][0]["finish_reason"] = "stop"
    problems = [f"NOTE sample: {e}" for e in validate(V["CreateChatCompletionResponse"], data2)]
    expect(a.reply(copy.deepcopy(data2)), {"stop": "refusal", "text": "No."}, problems)
    t.add("chat reply crafted refusal", verdict(problems), " || ".join(problems))
    return out


def chat_stream(t: Table, model):
    a = model.provider.adapter
    events = sse(dict(examples("/chat/completions"))["Streaming"])
    problems = []
    st = a.stream_state()
    out: list = []
    for ev, data in events:
        st.feed(ev, copy.deepcopy(data), out)
    r = st.finish()
    expect(r, {"stop": "end", "text": "Hello"}, problems)
    t.add("chat stream spec example", verdict(problems), " || ".join(problems))
    head = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "system_fingerprint": "fp"}
    chunks = [
        {**head, "choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "weather", "arguments": ""}}]}, "logprobs": None, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":"}}]}, "logprobs": None, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"Oslo\"}"}}]}, "logprobs": None, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {}, "logprobs": None, "finish_reason": "tool_calls"}]},
        {**head, "choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60,
                                          "prompt_tokens_details": {"cached_tokens": 20}, "completion_tokens_details": {"reasoning_tokens": 4}}},
    ]
    problems = []
    for c in chunks:
        for e in validate(V["CreateChatCompletionStreamResponse"], c)[:1]:
            problems.append(f"NOTE sample: {e}")
    st = a.stream_state()
    for c in chunks:
        st.feed("", copy.deepcopy(c), out)
    r2 = st.finish()
    expect(r2, {"stop": "tool_calls", "calls": [("call_1", "weather", {"city": "Oslo"})], "input": 50, "output": 10, "cache_read": 20, "reasoning": 4}, problems)
    t.add("chat stream crafted tool call + usage chunk", verdict(problems), " || ".join(problems))
    return [("chat stream", r), ("chat stream tc", r2)]


def rest_responses(t: Table, model) -> None:
    a = model.provider.adapter
    data = json.loads(examples("/embeddings")[0][1])
    sample_note(t, "embeddings", "CreateEmbeddingResponse", data)
    e = a.embeddings(copy.deepcopy(data))
    problems = []
    check([round(x, 5) for x in e.vectors[0]] == [round(x, 5) for x in data["data"][0]["embedding"]], "float vector", problems)
    check(e.usage.input == 2, f"usage.input {e.usage.input}", problems)
    b64 = copy.deepcopy(data)
    b64["data"][0]["embedding"] = base64.b64encode(struct.pack("<3f", *data["data"][0]["embedding"])).decode()
    for err in validate(V["CreateEmbeddingResponse"], b64):
        problems.append(f"NOTE base64 sample vs spec: {err}")
    e2 = a.embeddings(b64)
    check([round(x, 5) for x in e2.vectors[0]] == [round(x, 5) for x in data["data"][0]["embedding"]], "base64 vector", problems)
    t.add("embeddings example (float + base64)", "FAIL" if [p for p in problems if not p.startswith("NOTE")] else "ok", " || ".join(problems))

    data = json.loads(dict(examples("/images/generations"))["Generate image"])
    data["data"][0]["b64_json"] = base64.b64encode(b"\x89PNG").decode()
    data["output_format"] = "webp"
    problems = [f"NOTE sample: {e}" for e in validate(V["ImagesResponse"], data)]
    im = a.images(copy.deepcopy(data))
    check(len(im.images) == 1 and im.images[0].media_type == "image/webp", f"images {im.images}", problems)
    check(im.usage.input == 50 and im.usage.output == 50, f"usage {im.usage}", problems)
    t.add("images example", verdict(problems), " || ".join(problems))

    for title, text in examples("/audio/transcriptions"):
        if title in ("Streaming",):
            continue
        data = json.loads(text)
        tr = a.transcript(copy.deepcopy(data))
        problems = []
        check(tr.text == data.get("text", ""), "text", problems)
        u = data.get("usage") or {}
        if u.get("type") == "tokens":
            check(tr.usage.input == u["input_tokens"] and tr.usage.output == u["output_tokens"], f"usage {tr.usage}", problems)
        if u.get("type") == "duration":
            problems.append(f"NOTE usage type=duration ({u}) not mapped: usage={tr.usage}")
        if "segments" in data:
            check(len(tr.segments) == len(data["segments"]), "segments", problems)
        t.add("transcript " + title, "FAIL" if [p for p in problems if not p.startswith("NOTE")] else "ok", " || ".join(problems))


def replay(t: Table, model, replies, schema: str) -> None:
    for label, reply in replies:
        hist = [user("Hi"), reply.message]
        results = [ToolResult(c.id, "sunny") for c in reply.tool_calls]
        hist.append(user(*results) if results else user("go on"))
        req = t.run("replay " + label, lambda: model.request(hist, tools=[weather]))
        if req is None:
            continue
        problems = validate(V[schema], req.body)
        t.add("replay " + label, verdict(problems), " || ".join(problems))


def main():
    resp = ai.openai(api_key="test").model("gpt-6.3-astra")
    t = Table("openai Responses /responses (openai-openapi main c03dd13, 2026-12-15)")
    chat_requests(t, resp, "CreateResponse", "/responses", "TokenCountsBody", "/responses/input_tokens")
    rest_requests(t, resp)
    rs = responses_replies(t, resp)
    rs += responses_stream(t, resp)
    rest_responses(t, resp)
    replay(t, resp, rs, "CreateResponse")
    t.print()

    chat = ai.openai(api_key="test", api="chat").model("gpt-6.3-astra")
    t = Table("openai Chat Completions /chat/completions (same spec)")
    chat_requests(t, chat, "CreateChatCompletionRequest", "/chat/completions", None, None)
    cr = chat_replies(t, chat)
    cr += chat_stream(t, chat)
    replay(t, chat, cr, "CreateChatCompletionRequest")
    t.print()


if __name__ == "__main__":
    main()
