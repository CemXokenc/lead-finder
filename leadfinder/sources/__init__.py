"""Vacancy sources. Every source exposes fetch() -> Iterator[Vacancy]."""
from __future__ import annotations

from typing import Iterator, Protocol

from ..models import Vacancy


class SourceFatalError(RuntimeError):
    """An error after which retrying the source is pointless (for example, an invalid API key)."""


class Source(Protocol):
    name: str

    def fetch(self) -> Iterator[Vacancy]:
        ...
