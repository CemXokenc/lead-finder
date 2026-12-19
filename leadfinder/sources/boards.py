"""Site-specific settings for the generic job-board crawler: URL patterns only, no HTML parsing."""
from __future__ import annotations

import re
from urllib.parse import quote

import requests

from .job_board import JobBoardSource


def _paged(url: str, page: int) -> str:
    return url if page <= 1 else f"{url}?page={page}"


def make_workua(keywords: list[str], pages: int, max_requests: int, delay: float = 2.0,
                session: requests.Session | None = None) -> JobBoardSource:
    base = "https://www.work.ua"

    def list_url(keyword: str, page: int) -> str:
        slug = quote(keyword.strip().lower().replace(" ", "+"), safe="+")
        return _paged(f"{base}/jobs-{slug}/", page)

    return JobBoardSource(
        name="work.ua",
        base_url=base,
        keywords=keywords,
        list_url=list_url,
        vacancy_link=re.compile(r'href=["\'](?P<path>(?:https://www\.work\.ua)?/jobs/\d+/)["\']'),
        pages=pages,
        max_requests=max_requests,
        delay=delay,
        session=session,
    )


def make_robota(keywords: list[str], pages: int, max_requests: int, delay: float = 2.0,
                session: requests.Session | None = None) -> JobBoardSource:
    base = "https://robota.ua"

    def list_url(keyword: str, page: int) -> str:
        slug = quote(keyword.strip().lower().replace(" ", "-"))
        return _paged(f"{base}/zapros/{slug}/ukraine", page)

    return JobBoardSource(
        name="robota.ua",
        base_url=base,
        keywords=keywords,
        list_url=list_url,
        vacancy_link=re.compile(r'href=["\'](?P<path>(?:https://robota\.ua)?/company\d+/vacancy\d+)["\']'),
        pages=pages,
        max_requests=max_requests,
        delay=delay,
        session=session,
    )
