"""Source from a JSON file: for the offline demo, tests and reproducible results."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from ..models import Vacancy
from ..textutil import clean_text
from . import SourceFatalError

log = logging.getLogger(__name__)

_FIELDS = ("title", "company", "location", "snippet", "link", "posted", "salary")


class FileSource:
    name = "file"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def fetch(self) -> Iterator[Vacancy]:
        if not self.path.is_file():
            raise SourceFatalError(f"Vacancy file not found: {self.path}")
        try:
            items = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SourceFatalError(f"{self.path} contains invalid JSON: {exc}") from exc
        if not isinstance(items, list):
            raise SourceFatalError(f"{self.path}: expected a JSON list of vacancies")
        if any(isinstance(i, dict) and i.get("demo") for i in items):
            log.warning("This file contains synthetic placeholder data, not real companies. "
                        "Generate a real sample with: python -m leadfinder.make_sample")
        for item in items:
            if not isinstance(item, dict) or not item.get("title"):
                continue
            data = {f: clean_text(str(item.get(f, ""))) if f != "link" else item.get(f, "") for f in _FIELDS}
            yield Vacancy(source="file", **data)
