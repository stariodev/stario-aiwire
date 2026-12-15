"""Memory and start time of one agent: stario-aiwire against agent frameworks.

Run from the repository root:

    uv run python benchmarks/memory_agents.py

Each case imports the framework, builds a Claude model with a fake key and
an agent with one tool, and makes no network call. Each framework runs in
its own venv (made once in the temp folder), in a fresh process, median of
`--rounds`, over the same two baselines as `memory_providers.py`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from memory_providers import APP, measure

TOOL = "def weather(city: str) -> str:\n    '''The weather in a city.'''\n    return 'sunny'\n"

# (framework, packages to install, package whose version is shown, code)
CASES: list[tuple[str, str, str, str]] = [
    (
        "stario-aiwire",
        "",
        "stario-aiwire",
        "import stario_aiwire as ai\n" + TOOL + "tools = [ai.tool(weather)]\n"
        "model = ai.anthropic('k').model('claude-opus-5-5')",
    ),
    (
        "LangChain (create_agent)",
        "langchain langchain-anthropic",
        "langchain",
        "from langchain.agents import create_agent\n"
        "from langchain_anthropic import ChatAnthropic\n"
        + TOOL
        + "agent = create_agent(ChatAnthropic(model='claude-opus-5-5', api_key='k'), "
        "tools=[weather])",
    ),
    (
        "Pydantic AI",
        "pydantic-ai-slim[anthropic]",
        "pydantic-ai-slim",
        "import os\nos.environ['ANTHROPIC_API_KEY'] = 'k'\n"
        "from pydantic_ai import Agent\n"
        + TOOL
        + "agent = Agent('anthropic:claude-opus-5-5', tools=[weather])",
    ),
    (
        "OpenAI Agents SDK",
        "openai-agents",
        "openai-agents",
        "import os\nos.environ['OPENAI_API_KEY'] = 'k'\n"
        "from agents import Agent, function_tool\n"
        + TOOL
        + "agent = Agent(name='a', model='gpt-6.2-sol', tools=[function_tool(weather)])",
    ),
    (
        "Google ADK",
        "google-adk",
        "google-adk",
        "import os\nos.environ['GOOGLE_API_KEY'] = 'k'\n"
        "from google.adk.agents import Agent\n"
        + TOOL
        + "agent = Agent(name='a', model='gemini-3.5-flash-lite', tools=[weather])",
    ),
]


def python_for(packages: str) -> str:
    if not packages:
        return sys.executable
    slug = re.sub(r"[^a-z0-9]+", "-", packages.lower())
    venv = Path(tempfile.gettempdir()) / "stario-aiwire-memory" / f"agents-{slug}"
    python = venv / "bin" / "python"
    if not python.exists():
        v = f"{sys.version_info.major}.{sys.version_info.minor}"
        subprocess.run(["uv", "venv", "-q", "--python", v, str(venv)], check=True)
        root = Path(__file__).resolve().parent.parent
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", str(python), str(root), *packages.split()],
            check=True,
        )
    return str(python)


def version(python: str, name: str) -> str:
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
    args = parser.parse_args()
    app_base, _, _ = measure(sys.executable, APP, "pass", args.rounds)
    print(
        f"Python {sys.version.split()[0]} on {sys.platform}; Stario app process "
        f"{app_base:.1f} MB; median of {args.rounds}\n"
    )
    print("| Framework | Version | Added to a bare process | Added to a Stario app | Start |")
    print("| --- | --- | --- | --- | --- |")
    for name, packages, shown, code in CASES:
        python = python_for(packages)
        try:
            _, bare_mb, _ = measure(python, "", code, args.rounds)
            _, app_mb, seconds = measure(python, APP, code, args.rounds)
        except RuntimeError as exc:
            print(f"| {name} | {version(python, shown)} | failed: {exc} | | |", flush=True)
            continue
        print(
            f"| {name} | {version(python, shown)} | {bare_mb:.1f} MB | {app_mb:.1f} MB | "
            f"{seconds * 1000:.0f} ms |",
            flush=True,
        )


if __name__ == "__main__":
    main()
