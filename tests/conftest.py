"""The `canned` fixture: `stario_aiwire.testing.Canned`, a vendor that records
each request and plays the next answer."""

from __future__ import annotations

import os

import pytest
from hypothesis import settings

from stario_aiwire.testing import Answer, Canned, sse

__all__ = ["Answer", "Canned", "sse"]

_fuzz_scale = int(os.environ.get("AIWIRE_FUZZ", "0") or "0")
if _fuzz_scale > 0:
    settings.register_profile(
        "aiwire", max_examples=50 * _fuzz_scale, deadline=None, derandomize=False
    )
else:
    settings.register_profile("aiwire", max_examples=50, deadline=None, derandomize=True)
settings.load_profile("aiwire")


@pytest.fixture
async def canned() -> Canned:
    return Canned()  # App() needs a running loop
