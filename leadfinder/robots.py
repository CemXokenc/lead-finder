"""Minimal robots.txt support with Google-style wildcards, so crawling respects each site's rules.

Python's urllib.robotparser does plain prefix matching and ignores the `*` and `$` wildcards
that sites such as Work.ua rely on, so the rules are matched here instead.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import requests

log = logging.getLogger(__name__)


@dataclass
class _Rule:
    allow: bool
    pattern: str
    regex: re.Pattern


def _compile(pattern: str) -> re.Pattern:
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    body = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.compile(body + ("$" if anchored else ""))


@dataclass
class RobotsRules:
    """Rules of one robots.txt that apply to one user agent."""

    rules: list[_Rule] = field(default_factory=list)
    crawl_delay: float | None = None
    deny_all: bool = False  # used when robots.txt could not be fetched reliably

    @classmethod
    def parse(cls, text: str, user_agent: str) -> "RobotsRules":
        groups: list[tuple[list[str], list[_Rule], float | None]] = []
        agents: list[str] = []
        rules: list[_Rule] = []
        delay: float | None = None
        in_rules = False

        def flush() -> None:
            if agents:
                groups.append((list(agents), list(rules), delay))

        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, _, value = line.partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "user-agent":
                if in_rules:  # a user-agent line after rules starts a new group
                    flush()
                    agents, rules, delay, in_rules = [], [], None, False
                agents.append(value.lower())
            elif key in ("allow", "disallow"):
                in_rules = True
                if value:  # an empty Disallow means "allow everything"
                    rules.append(_Rule(key == "allow", value, _compile(value)))
            elif key == "crawl-delay":
                in_rules = True
                try:
                    delay = float(value)
                except ValueError:
                    pass
        flush()

        ua = user_agent.lower()
        chosen = next((g for g in groups if any(a != "*" and a in ua for a in g[0])), None)
        if chosen is None:
            chosen = next((g for g in groups if "*" in g[0]), None)
        if chosen is None:
            return cls()
        return cls(rules=chosen[1], crawl_delay=chosen[2])

    def allowed(self, path_and_query: str) -> bool:
        """Longest matching rule wins; on a tie, Allow wins; no match means allowed."""
        if self.deny_all:
            return False
        best: _Rule | None = None
        for rule in self.rules:
            if rule.regex.match(path_and_query):
                if best is None or len(rule.pattern) > len(best.pattern) or (
                    len(rule.pattern) == len(best.pattern) and rule.allow
                ):
                    best = rule
        return best.allow if best else True


class RobotsPolicy:
    """Fetches and caches robots.txt per host and answers allowed(url)."""

    def __init__(self, session: requests.Session, user_agent: str = "leadfinder", timeout: float = 10.0) -> None:
        self.session = session
        self.user_agent = user_agent
        self.timeout = timeout
        self._cache: dict[str, RobotsRules] = {}

    def _rules(self, url: str) -> RobotsRules:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._cache:
            self._cache[origin] = self._load(origin)
        return self._cache[origin]

    def _load(self, origin: str) -> RobotsRules:
        try:
            resp = self.session.get(f"{origin}/robots.txt", timeout=self.timeout)
        except requests.RequestException as exc:
            log.debug("Could not fetch %s/robots.txt (%s).", origin, type(exc).__name__)
            return RobotsRules(deny_all=True)
        if resp.status_code == 200:
            return RobotsRules.parse(resp.text, self.user_agent)
        if resp.status_code >= 500:
            log.debug("%s/robots.txt returned HTTP %d.", origin, resp.status_code)
            return RobotsRules(deny_all=True)
        return RobotsRules()  # 4xx: no robots.txt, everything is allowed

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        return self._rules(url).allowed(path)

    def unreachable(self, url: str) -> bool:
        """True if robots.txt could not be read reliably, so the whole site is treated as off-limits."""
        return self._rules(url).deny_all

    def crawl_delay(self, url: str) -> float | None:
        return self._rules(url).crawl_delay
