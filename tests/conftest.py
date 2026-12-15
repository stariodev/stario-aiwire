"""The `canned` fixture: `stario_aiwire.testing.Canned`, a vendor that records
each request and plays the next answer."""

from __future__ import annotations

import pytest

from stario_aiwire.testing import Answer, Canned, sse

__all__ = ["Answer", "Canned", "sse"]


@pytest.fixture
async def canned() -> Canned:
    return Canned()  # App() needs a running loop
