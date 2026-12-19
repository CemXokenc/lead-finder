"""Generic crawler for job boards that publish schema.org JobPosting data (JSON-LD).

Why JSON-LD instead of CSS selectors: job boards publish structured JobPosting data so that
search engines can index their vacancies. It is stable, documented and independent of page
layout, so the parser survives redesigns that would break selectors.

Flow: list page -> vacancy links -> vacancy page -> JobPosting JSON-LD -> Vacancy.
Politeness: robots.txt is checked before every request, requests are spaced by a delay,
the user agent is honest, and the number of requests is capped.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, Iterator
from urllib.parse import urljoin

import requests

from ..models import Vacancy
from ..robots import RobotsPolicy
from ..textutil import clean_text
from . import SourceFatalError

log = logging.getLogger(__name__)

USER_AGENT = "leadfinder/1.0 (lead research prototype)"

_LD_JSON = re.compile(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', re.IGNORECASE | re.DOTALL)
_BLOCKED = (401, 403, 429)


# --- JSON-LD parsing (pure functions) -------------------------------------------

def _nodes(data):
    if isinstance(data, list):
        for item in data:
            yield from _nodes(item)
    elif isinstance(data, dict):
        yield data
        if "@graph" in data:
            yield from _nodes(data["@graph"])


def _is_job_posting(node: dict) -> bool:
    kind = node.get("@type")
    return kind == "JobPosting" or (isinstance(kind, list) and "JobPosting" in kind)


def _location(node: dict) -> str:
    places = node.get("jobLocation") or []
    if isinstance(places, dict):
        places = [places]
    parts: list[str] = []
    for place in places:
        address = place.get("address") if isinstance(place, dict) else None
        if isinstance(address, dict):
            for key in ("addressLocality", "addressRegion"):
                value = clean_text(str(address.get(key) or ""))
                if value and value not in parts:
                    parts.append(value)
    if not parts and node.get("jobLocationType") == "TELECOMMUTE":
        return "Remote"
    return ", ".join(parts)


def _salary(node: dict) -> str:
    salary = node.get("baseSalary")
    if not isinstance(salary, dict):
        return ""
    value = salary.get("value")
    currency = salary.get("currency") or (value.get("currency") if isinstance(value, dict) else "") or ""
    if isinstance(value, dict):
        low, high = value.get("minValue"), value.get("maxValue")
        single = value.get("value")
        text = f"{low}-{high}" if low and high else str(low or high or single or "")
    else:
        text = str(value or "")
    return f"{text} {currency}".strip()


def parse_job_posting(html: str, url: str, source: str) -> Vacancy | None:
    """Extract a Vacancy from the page's JobPosting JSON-LD, or None if there is no usable one."""
    for block in _LD_JSON.findall(html or ""):
        try:
            data = json.loads(block.strip())
        except ValueError:
            continue
        for node in _nodes(data):
            if not _is_job_posting(node):
                continue
            title = clean_text(str(node.get("title") or node.get("name") or ""))
            if not title:
                continue
            org = node.get("hiringOrganization")
            company = org.get("name") if isinstance(org, dict) else org
            return Vacancy(
                source=source,
                title=title,
                company=clean_text(str(company or "")),
                location=_location(node),
                snippet=clean_text(str(node.get("description") or ""))[:2000],
                link=url,
                posted=str(node.get("datePosted") or ""),
                salary=_salary(node),
            )
    return None


# --- the crawler -------------------------------------------------------------------

class JobBoardSource:
    def __init__(
        self,
        name: str,
        base_url: str,
        keywords: list[str],
        list_url: Callable[[str, int], str],
        vacancy_link: re.Pattern,
        pages: int = 1,
        max_requests: int = 30,
        delay: float = 2.0,
        session: requests.Session | None = None,
        robots: RobotsPolicy | None = None,
        retries: int = 2,
        timeout: float = 20.0,
    ) -> None:
        self.name = name
        self.base_url = base_url
        self.keywords = keywords
        self.list_url = list_url
        self.vacancy_link = vacancy_link
        self.pages = max(1, pages)
        self.max_requests = max_requests
        self.delay = delay
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self.robots = robots or RobotsPolicy(self.session, user_agent="leadfinder")
        self.retries = retries
        self.timeout = timeout
        self.requests_made = 0
        self.parse_failures = 0
        self.robots_skipped = 0
        self._last_request = 0.0

    def fetch(self) -> Iterator[Vacancy]:
        seen: set[str] = set()
        if self.robots.unreachable(self.base_url):
            raise SourceFatalError(
                f"{self.name} could not be checked: its robots.txt is unreachable, so the site was skipped to be safe. "
                "Check your internet connection and try again."
            )
        for keyword in self.keywords:
            for page in range(1, self.pages + 1):
                if self.requests_made >= self.max_requests:
                    log.warning("%s: request budget (%d) exhausted.", self.name, self.max_requests)
                    self._report()
                    return
                list_url = self.list_url(keyword, page)
                html = self._get(list_url)
                if html is None:
                    break
                links = self._links(html)
                if not links:
                    log.warning("%s: no vacancy links found on %s (the site may render lists with JavaScript).", self.name, list_url)
                    break
                fresh = [link for link in links if link not in seen]
                if not fresh:
                    break
                for link in fresh:
                    if self.requests_made >= self.max_requests:
                        log.warning("%s: request budget (%d) exhausted.", self.name, self.max_requests)
                        self._report()
                        return
                    seen.add(link)
                    page_html = self._get(link)
                    if page_html is None:
                        continue
                    vacancy = parse_job_posting(page_html, link, self.name)
                    if vacancy:
                        yield vacancy
                    else:
                        self.parse_failures += 1
        self._report()

    # --- internals ---

    def _report(self) -> None:
        if self.parse_failures:
            log.warning("%s: %d vacancy pages had no structured data (the site layout may have changed).",
                        self.name, self.parse_failures)
        if self.robots_skipped:
            log.info("%s: %d URLs skipped because robots.txt disallows them.", self.name, self.robots_skipped)

    def _links(self, html: str) -> list[str]:
        links: list[str] = []
        for match in self.vacancy_link.finditer(html):
            url = urljoin(self.base_url, match.group("path"))
            if url not in links:
                links.append(url)
        return links

    def _wait(self, url: str) -> None:
        delay = max(self.delay, self.robots.crawl_delay(url) or 0.0)
        pause = delay - (time.monotonic() - self._last_request)
        if pause > 0:
            time.sleep(pause)

    def _get(self, url: str) -> str | None:
        """Polite GET. None means "skip this URL"; SourceFatalError means the site blocks us."""
        if not self.robots.allowed(url):
            self.robots_skipped += 1
            return None
        for attempt in range(1, self.retries + 1):
            self._wait(url)
            self.requests_made += 1
            self._last_request = time.monotonic()
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                log.warning("%s: network error (%s), attempt %d/%d", self.name, type(exc).__name__, attempt, self.retries)
                time.sleep(min(2 ** attempt, 10))
                continue
            if resp.status_code == 200:
                return resp.text
            if resp.status_code in _BLOCKED:
                raise SourceFatalError(
                    f"{self.name} refused automated access (HTTP {resp.status_code}). "
                    "The site is probably protected against bots; try again later or use other sources."
                )
            if resp.status_code >= 500:
                log.warning("%s: HTTP %d, attempt %d/%d", self.name, resp.status_code, attempt, self.retries)
                time.sleep(min(2 ** attempt, 10))
                continue
            return None  # 404 and other client errors: skip this URL
        return None
