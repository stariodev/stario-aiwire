#!/bin/sh
# Download the vendors' official API specifications into specs/ (not committed).
# OpenAI: the openapi.json of github.com/openai/openai-openapi (pass a commit to pin it).
# Gemini: the v1beta discovery document.
# Anthropic: no raw OpenAPI file is public, so the JSON Schemas are made from the
# official SDK's generated types (pin the version below).
set -e
cd "$(dirname "$0")"
mkdir -p specs
OPENAI_REF="${1:-main}"
curl -fsSL "https://raw.githubusercontent.com/openai/openai-openapi/$OPENAI_REF/openapi.json" -o specs/openai_openapi.json
curl -fsSL 'https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta' -o specs/gemini_discovery.json
uv run -q --no-project --with "anthropic==${ANTHROPIC_SDK:-2.21.0}" python specs_anthropic.py specs/anthropic_req.json specs/anthropic_resp.json > /dev/null
echo "specs ready: $(ls specs | tr '\n' ' ')"
