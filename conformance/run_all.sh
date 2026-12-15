#!/bin/sh
# Check every request the library builds against the vendors' specs, and feed
# the specs' example answers to the parsers. Run fetch_specs.sh first.
cd "$(dirname "$0")"
for c in anthropic openai gemini databricks; do
  env -u DATABRICKS_HOST -u DATABRICKS_TOKEN uv run -q --project .. \
    --with "anthropic==${ANTHROPIC_SDK:-2.21.0}" --with jsonschema --with pyyaml \
    python check_$c.py > out_$c.txt 2>&1
  grep -- '^-----' out_$c.txt
done
