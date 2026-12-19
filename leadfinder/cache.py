"""Tiny on-disk cache of model answers, so repeated runs and demos do not wait for the model again."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def make_key(*parts: object) -> str:
    """Stable key for one scoring request. Anything that can change the answer must be part of it."""
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


class ScoreCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._data = loaded
            except (ValueError, OSError) as exc:
                log.debug("Score cache %s ignored (%s)", self.path, type(exc).__name__)

    def get(self, key: str) -> dict | None:
        item = self._data.get(key)
        return item if isinstance(item, dict) else None

    def put(self, key: str, data: dict) -> None:
        self._data[key] = data
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)  # atomic: an interrupted run cannot corrupt the cache
        except OSError as exc:
            log.debug("Could not write the score cache (%s)", type(exc).__name__)
