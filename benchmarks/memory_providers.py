"""Memory and import time per provider: stario-aiwire against each vendor's own SDK.

Run from the repository root:

    uv run python benchmarks/memory_providers.py

Each SDK runs in its own venv (made once in the temp folder): some SDKs
import more when other packages are installed (`anthropic` loads 24 MB more
when its Bedrock and Vertex extras are present), so a shared environment
would charge them for packages they do not need.

Each line runs in a fresh process (bytecode written by a first run, even when
the shell sets PYTHONDONTWRITEBYTECODE), median of
`--rounds`. Two baselines:

- bare: a Python process that has run nothing;
- app: a process that already runs a Stario app (`asyncio`, `stario`, an
  `App` with a route), as every Yard app does. This is what a provider adds
  to one of our apps.

Each case imports the library and builds one async client with a fake key,
so no network call happens. Peak RSS (`ru_maxrss`) counts shared library
pages too.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

APP = (
    "import asyncio\nfrom stario import App, serve\n"
    "async def boot():\n    return App()\n"
    "app = asyncio.run(boot())\n"
)

AIWIRE = "import stario_aiwire as ai\n"

# (vendor, library, code that imports it and builds an async client); the
# library is also what `uv run --with` installs for an SDK.
CASES: list[tuple[str, str, str]] = [
    ("Anthropic", "stario-aiwire", AIWIRE + "p = ai.anthropic('k')"),
    ("Anthropic", "anthropic", "import anthropic\nc = anthropic.AsyncAnthropic(api_key='k')"),
    ("OpenAI", "stario-aiwire", AIWIRE + "p = ai.openai('k')"),
    ("OpenAI", "openai", "import openai\nc = openai.AsyncOpenAI(api_key='k')"),
    ("Gemini", "stario-aiwire", AIWIRE + "p = ai.gemini('k')"),
    ("Gemini", "google-genai", "from google import genai\nc = genai.Client(api_key='k').aio"),
    ("Groq", "stario-aiwire", AIWIRE + "p = ai.groq('k')"),
    ("Groq", "groq", "import groq\nc = groq.AsyncGroq(api_key='k')"),
    ("Mistral", "stario-aiwire", AIWIRE + "p = ai.mistral('k')"),
    ("Mistral", "mistralai", "from mistralai.client import Mistral\nc = Mistral(api_key='k')"),
    ("xAI", "stario-aiwire", AIWIRE + "p = ai.xai('k')"),
    ("xAI", "xai-sdk", "import xai_sdk\nc = xai_sdk.AsyncClient(api_key='k')"),
    ("DeepSeek", "stario-aiwire", AIWIRE + "p = ai.deepseek('k')"),
    (
        "DeepSeek",
        "openai",
        "import openai\nc = openai.AsyncOpenAI(api_key='k', base_url='https://api.deepseek.com')",
    ),
    ("Azure OpenAI", "stario-aiwire", AIWIRE + "p = ai.azure('r', api_key='k')"),
    (
        "Azure OpenAI",
        "openai",
        "import openai\nc = openai.AsyncAzureOpenAI(api_key='k', "
        "azure_endpoint='https://r.openai.azure.com', api_version='2025-04-01-preview')",
    ),
    (
        "Bedrock",
        "stario-aiwire",
        AIWIRE + "p = ai.bedrock('us-east-1', access_key='AKIDEXAMPLE', secret_key='s')",
    ),
    (
        "Bedrock",
        "anthropic[bedrock]",
        "import anthropic\nc = anthropic.AsyncAnthropicBedrock(aws_region='us-east-1', "
        "aws_access_key='AKIDEXAMPLE', aws_secret_key='s')",
    ),
    (
        "Bedrock",
        "boto3",
        "import boto3\nc = boto3.client('bedrock-runtime', region_name='us-east-1', "
        "aws_access_key_id='AKIDEXAMPLE', aws_secret_access_key='s')",
    ),
    (
        "Vertex (Gemini)",
        "stario-aiwire",
        AIWIRE + "p = ai.vertex('proj', 'us-central1', token='t')",
    ),
    (
        "Vertex (Gemini)",
        "google-genai",
        "from google import genai\nfrom google.oauth2.credentials import Credentials\n"
        "c = genai.Client(vertexai=True, project='proj', location='us-central1', "
        "credentials=Credentials('t')).aio",
    ),
    (
        "Vertex (Claude)",
        "stario-aiwire",
        AIWIRE + "p = ai.vertex('proj', 'us-east5', publisher='anthropic', token='t')",
    ),
    (
        "Vertex (Claude)",
        "anthropic[vertex]",
        "import anthropic\nc = anthropic.AsyncAnthropicVertex(region='us-east5', "
        "project_id='proj', access_token='t')",
    ),
    (
        "Databricks",
        "stario-aiwire",
        AIWIRE + "p = ai.databricks('adb-1.azuredatabricks.net', token='t')",
    ),
    (
        "Databricks",
        "databricks-sdk[openai]",
        # What get_open_ai_client() builds, without the SDK's network
        # discovery: the SDK imported for auth, and an AsyncOpenAI client.
        "import databricks.sdk\nimport openai\n"
        "c = openai.AsyncOpenAI(api_key='t', "
        "base_url='https://adb-1.azuredatabricks.net/serving-endpoints')",
    ),
    (
        "All of them",
        "stario-aiwire",
        AIWIRE + "ps = [ai.anthropic('k'), ai.openai('k'), "
        "ai.gemini('k'), ai.groq('k'), ai.mistral('k'), ai.xai('k')]",
    ),
    ("All of them", "litellm", "import litellm"),
]

STAGE = """
import resource, sys, time
def rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024
bare = rss()
exec(compile(sys.argv[1], "<app>", "exec"))
app = rss()
t = time.perf_counter()
exec(compile(sys.argv[2], "<case>", "exec"))
print(bare, app, rss(), time.perf_counter() - t)
"""


_PYTHONS: dict[str, str] = {}


def python_for(library: str) -> str:
    """The interpreter of a venv with this project and `library`, made once."""
    if library == "stario-aiwire":
        return sys.executable
    if library not in _PYTHONS:
        slug = re.sub(r"[^a-z0-9]+", "-", library.lower())
        venv = Path(tempfile.gettempdir()) / "stario-aiwire-memory" / slug
        python = venv / "bin" / "python"
        if not python.exists():
            v = f"{sys.version_info.major}.{sys.version_info.minor}"
            subprocess.run(["uv", "venv", "-q", "--python", v, str(venv)], check=True)
            root = Path(__file__).resolve().parent.parent
            subprocess.run(
                ["uv", "pip", "install", "-q", "--python", str(python), str(root), library],
                check=True,
            )
        _PYTHONS[library] = str(python)
    return _PYTHONS[library]


# Bytecode must be written once and then read, as in a deployed app: a shell
# with PYTHONDONTWRITEBYTECODE set would make every run compile the source
# again, which costs some libraries 100 MB and more.
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}


def run(python: str, base: str, code: str) -> tuple[float, float, float, float]:
    out = subprocess.run(
        [python, "-c", STAGE, base, code], capture_output=True, text=True, check=False, env=ENV
    )
    if out.returncode:
        raise RuntimeError(out.stderr.strip().splitlines()[-1])
    bare, app, after, seconds = (float(x) for x in out.stdout.split())
    return bare, app, after, seconds


def measure(python: str, base: str, code: str, rounds: int) -> tuple[float, float, float]:
    """(peak before the case, MB the case adds, seconds the case takes), medians."""
    run(python, base, code)  # write bytecode
    samples = [run(python, base, code) for _ in range(rounds)]
    before = statistics.median(s[1] for s in samples)
    added = statistics.median(s[2] - s[1] for s in samples)
    seconds = statistics.median(s[3] for s in samples)
    return before, added, seconds


def version(python: str, library: str) -> str:
    name = library.split("[")[0]
    out = subprocess.run(
        [python, "-c", f"import importlib.metadata as m; print(m.version({name!r}))"],
        capture_output=True,
        text=True,
        check=False,
    )
    return out.stdout.strip() or "?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--only", default="", help="vendors to run, comma separated")
    args = parser.parse_args()
    only = {v.strip().lower() for v in args.only.split(",") if v.strip()}

    bare_base, _, _ = measure(sys.executable, "", "pass", args.rounds)
    app_base, _, _ = measure(sys.executable, APP, "pass", args.rounds)
    print(
        f"Python {sys.version.split()[0]} on {sys.platform}; bare process {bare_base:.1f} MB, "
        f"Stario app process {app_base:.1f} MB; median of {args.rounds}\n"
    )
    print(
        "| Vendor | Library | Version | Added to a bare process | Added to a Stario app "
        "| Import + client |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for vendor, library, code in CASES:
        if only and vendor.lower() not in only:
            continue
        python = python_for(library)
        try:
            _, bare_mb, _ = measure(python, "", code, args.rounds)
            _, app_mb, seconds = measure(python, APP, code, args.rounds)
        except RuntimeError as exc:
            print(f"| {vendor} | {library} | {version(python, library)} | failed: {exc} | | |")
            continue
        print(
            f"| {vendor} | {library} | {version(python, library)} | {bare_mb:.1f} MB | "
            f"{app_mb:.1f} MB | {seconds * 1000:.0f} ms |",
            flush=True,
        )


if __name__ == "__main__":
    main()
