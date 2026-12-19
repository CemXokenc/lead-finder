"""Plain data structures passed between the pipeline steps."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Vacancy:
    """A single job posting from any source (a signal of manual routine work in a company)."""

    source: str
    title: str
    company: str
    location: str = ""
    snippet: str = ""
    link: str = ""
    posted: str = ""
    salary: str = ""


@dataclass
class Score:
    """Relevance score of a vacancy. `by` is "llm" or "rules" (the fallback)."""

    value: int
    reason: str
    pain: str
    by: str


@dataclass
class ScoredVacancy:
    vacancy: Vacancy
    score: Score
    rule_hits: int
    website: str = ""


@dataclass
class Lead:
    """Final lead = one company (several vacancies of the same company are merged into one record)."""

    company: str
    score: int
    reason: str
    pain_signal: str
    scored_by: str
    website: str = ""
    location: str = ""
    rule_hits: int = 0
    vacancies: list[dict] = field(default_factory=list)  # [{"title", "link", "source"}]
