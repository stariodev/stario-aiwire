"""stario-aiwire against the official `anthropic` and `openai` SDKs.

Run from the repository root (the SDKs come in for this run only):

    uv run --with anthropic --with openai --with uvloop python benchmarks/bench.py

Every lane runs in its own process, against the same local Stario server
over TLS (`server.py`). The SDKs speak HTTP/1.1 through httpx; stario-aiwire
speaks HTTP/2. Each SDK keeps its own HTTP client class
(`DefaultAsyncHttpxClient`, on httpx2); only the trusted certificate
changes. Per lane:

- import: peak RSS and wall time of importing the library and building a client;
- whole replies: requests per second, sequential and 64 at once;
- stream: text deltas per second through one streamed reply;
- rss: peak RSS at the end.

The numbers are medians of `--rounds` rounds.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent

LANES = ["aiwire-anthropic", "sdk-anthropic", "aiwire-openai", "sdk-openai"]


# -- the lane, inside its own process --------------------------------------------------


def lane_main(name: str, port: int, cert: str, requests: int, events: int) -> None:
    import resource

    def rss_mb() -> float:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024

    # The baseline is taken before asyncio and ssl load: every async HTTPS
    # client pays for them (about 9 MB), so they count in every lane.
    base_rss = rss_mb()
    t0 = time.perf_counter()
    import asyncio
    if name.startswith("aiwire"):
        import ssl

        from stario.http.client import Transport, tls_context

        import stario_aiwire as ai

        tls = tls_context(cafile=cert)
        assert isinstance(tls, ssl.SSLContext)
        if name == "aiwire-anthropic":
            provider = ai.anthropic(
                "sk-bench", base_url=f"https://localhost:{port}", transport=Transport(tls=tls)
            )
        else:
            provider = ai.openai(
                "sk-bench",
                api="chat",
                base_url=f"https://localhost:{port}/v1",
                transport=Transport(tls=tls),
            )
        model = provider.model("claude-opus-5-5" if "anthropic" in name else "gpt-6.2-sol")

        async def one() -> str:
            return (await model.generate("Hello", max_tokens=100)).text

        async def stream() -> int:
            n = 0
            async with model.stream("Hello", max_tokens=100, headers={"x-events": str(events)}) as s:
                async for _ in s.text():
                    n += 1
            return n

        async def close() -> None:
            await provider.aclose()

    else:
        import ssl

        ctx = ssl.create_default_context(cafile=cert)
        if name == "sdk-anthropic":
            import anthropic

            # The SDK's own client class keeps its pool settings; only trust changes.
            http = anthropic.DefaultAsyncHttpxClient(verify=ctx)

            client = anthropic.AsyncAnthropic(
                api_key="sk-bench", base_url=f"https://localhost:{port}", http_client=http
            )

            async def one() -> str:
                r = await client.messages.create(
                    model="claude-opus-5-5",
                    max_tokens=100,
                    messages=[{"role": "user", "content": "Hello"}],
                )
                return r.content[0].text  # type: ignore[union-attr]

            async def stream() -> int:
                n = 0
                async with client.messages.stream(
                    model="claude-opus-5-5",
                    max_tokens=100,
                    messages=[{"role": "user", "content": "Hello"}],
                    extra_headers={"x-events": str(events)},
                ) as s:
                    async for _ in s.text_stream:
                        n += 1
                return n

        else:
            import openai

            http = openai.DefaultAsyncHttpxClient(verify=ctx)
            client = openai.AsyncOpenAI(
                api_key="sk-bench", base_url=f"https://localhost:{port}/v1", http_client=http
            )

            async def one() -> str:
                r = await client.chat.completions.create(
                    model="gpt-6.2-sol",
                    max_completion_tokens=100,
                    messages=[{"role": "user", "content": "Hello"}],
                )
                return r.choices[0].message.content or ""

            async def stream() -> int:
                n = 0
                s = await client.chat.completions.create(
                    model="gpt-6.2-sol",
                    max_completion_tokens=100,
                    messages=[{"role": "user", "content": "Hello"}],
                    stream=True,
                    stream_options={"include_usage": True},
                    extra_headers={"x-events": str(events)},
                )
                async for chunk in s:
                    if chunk.choices and chunk.choices[0].delta.content:
                        n += 1
                return n

        async def close() -> None:
            await http.aclose()

    import_s = time.perf_counter() - t0
    import_rss = rss_mb() - base_rss

    async def work() -> dict[str, float]:
        for _ in range(20):  # warm: connection, TLS, code paths
            await one()
        t = time.perf_counter()
        for _ in range(requests):
            await one()
        sequential = requests / (time.perf_counter() - t)
        t = time.perf_counter()
        sem = asyncio.Semaphore(64)

        async def limited() -> None:
            async with sem:
                await one()

        await asyncio.gather(*(limited() for _ in range(requests * 2)))
        concurrent = requests * 2 / (time.perf_counter() - t)
        await stream()
        t = time.perf_counter()
        got = await stream()
        assert got == events, (got, events)
        stream_rate = events / (time.perf_counter() - t)
        await close()
        return {"sequential": sequential, "concurrent": concurrent, "stream": stream_rate}

    try:
        import uvloop

        result = uvloop.run(work())
    except ImportError:
        result = asyncio.run(work())
    result.update({"import_s": import_s, "import_mb": import_rss, "rss_mb": rss_mb()})
    print(json.dumps(result))


# -- the harness -----------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--events", type=int, default=50_000)
    parser.add_argument("--lanes", default=",".join(LANES))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        cert, key = Path(tmp) / "cert.pem", Path(tmp) / "key.pem"
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
             "-keyout", str(key), "-out", str(cert), "-subj", "/CN=localhost",
             "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1"],
            check=True, capture_output=True,
        )
        port = free_port()
        env = dict(
            os.environ, STARIO_HOST="127.0.0.1", STARIO_PORT=str(port), STARIO_TRACER="noop",
            STARIO_THREADS="1", STARIO_SSL_CERTFILE=str(cert), STARIO_SSL_KEYFILE=str(key),
            STARIO_COMPRESS_GZIP_LEVEL="-1", STARIO_COMPRESS_ZSTD_LEVEL="-1",
            STARIO_COMPRESS_BROTLI_LEVEL="-1",
        )
        server = subprocess.Popen(
            [sys.executable, str(HERE / "server.py")], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    time.sleep(0.1)
            results: dict[str, list[dict[str, float]]] = {}
            for _ in range(args.rounds):
                for lane in args.lanes.split(","):
                    out = subprocess.run(
                        [sys.executable, __file__, "--lane", lane, str(port), str(cert),
                         str(args.requests), str(args.events)],
                        capture_output=True, text=True, check=False,
                    )
                    if out.returncode != 0:
                        sys.exit(f"{lane} failed:\n{out.stderr}")
                    results.setdefault(lane, []).append(json.loads(out.stdout.strip().splitlines()[-1]))
        finally:
            server.terminate()
            server.wait()

    keys = ["import_mb", "import_s", "sequential", "concurrent", "stream", "rss_mb"]
    print(f"{'lane':<16}" + "".join(f"{k:>13}" for k in keys))
    for lane, runs in results.items():
        cells = []
        for k in keys:
            v = statistics.median(r[k] for r in runs)
            cells.append(f"{v:>13.3f}" if k == "import_s" else f"{v:>13.1f}")
        print(f"{lane:<16}" + "".join(cells))
    print(json.dumps({lane: {k: statistics.median(r[k] for r in runs) for k in keys}
                      for lane, runs in results.items()}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--lane":
        lane_main(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    else:
        main()
