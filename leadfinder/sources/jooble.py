"""Source #1: the official Jooble API (a job aggregator).

Why the API and not HTML scraping: Jooble's robots.txt disallows crawling vacancy pages,
while the API exists precisely for automated access. The default quota is 100 requests per
day, so the source enforces its own request budget.
"""
from __future__ import annotations

import logging
import time
from typing import Iterator

import requests

from ..models import Vacancy
from ..textutil import clean_text
from . import SourceFatalError

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://ua.jooble.org/api"


class JoobleSource:
    name = "jooble"

    def __init__(
        self,
        api_key: str,
        keywords: list[str],
        locations: list[str] | None = None,
        pages: int = 1,
        max_requests: int = 30,
        base_url: str = DEFAULT_BASE_URL,
        session: requests.Session | None = None,
        pause: float = 1.0,
        retries: int = 3,
        timeout: float = 20.0,
    ) -> None:
        if not api_key:
            raise SourceFatalError("JOOBLE_API_KEY is not set (add it to the .env file).")
        self._api_key = api_key
        self.keywords = keywords
        self.locations = locations or [""]
        self.pages = max(1, pages)
        self.max_requests = max_requests
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.pause = pause
        self.retries = retries
        self.timeout = timeout
        self.requests_made = 0

    # --- public interface ----------------------------------------------------

    def fetch(self) -> Iterator[Vacancy]:
        for keyword in self.keywords:
            for location in self.locations:
                for page in range(1, self.pages + 1):
                    if self.requests_made >= self.max_requests:
                        log.warning("Request budget (%d) exhausted, stopping.", self.max_requests)
                        return
                    jobs = self._query(keyword, location, page)
                    if not jobs:
                        break  # later pages of this query are empty too
                    for job in jobs:
                        vacancy = self._to_vacancy(job)
                        if vacancy:
                            yield vacancy
                    time.sleep(self.pause)

    # --- internals -----------------------------------------------------------

    def _query(self, keyword: str, location: str, page: int) -> list[dict]:
        """One API query with retries. Returns the list of jobs; an empty list on failure."""
        body = {"keywords": keyword, "location": location, "page": page}
        url = f"{self.base_url}/{self._api_key}"  # the key is part of the URL: never log the URL
        for attempt in range(1, self.retries + 1):
            self.requests_made += 1
            try:
                resp = self.session.post(url, json=body, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                log.warning("Jooble: network error (%s), attempt %d/%d", type(exc).__name__, attempt, self.retries)
                self._backoff(attempt)
                continue

            status = resp.status_code
            if status == 200:
                try:
                    data = resp.json()
                except ValueError:
                    log.warning("Jooble: response is not valid JSON, skipping query '%s'", keyword)
                    return []
                return data.get("jobs") or []
            if status in (401, 403):
                raise SourceFatalError(f"Jooble rejected the API key (HTTP {status}). Check JOOBLE_API_KEY.")
            if status == 429 or status >= 500:
                wait = self._retry_after(resp) or 2 ** attempt
                log.warning("Jooble: HTTP %d, waiting %.0f s (attempt %d/%d)", status, wait, attempt, self.retries)
                time.sleep(wait)
                continue
            log.warning("Jooble: HTTP %d for query '%s', skipping", status, keyword)
            return []

        log.error("Jooble: query '%s' (page %d) failed after %d attempts", keyword, page, self.retries)
        return []

    @staticmethod
    def _retry_after(resp: requests.Response) -> float | None:
        value = resp.headers.get("Retry-After")
        try:
            return min(float(value), 60.0) if value else None
        except ValueError:
            return None

    def _backoff(self, attempt: int) -> None:
        time.sleep(min(2 ** attempt, 30))

    @staticmethod
    def _to_vacancy(job: dict) -> Vacancy | None:
        title = clean_text(job.get("title"))
        if not title:
            return None
        return Vacancy(
            source="jooble",
            title=title,
            company=clean_text(job.get("company")),
            location=clean_text(job.get("location")),
            snippet=clean_text(job.get("snippet")),
            link=job.get("link") or "",
            posted=job.get("updated") or "",
            salary=clean_text(job.get("salary")),
        )
