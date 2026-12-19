"""Cheap rule-based prefilter: drops obvious junk BEFORE the model is called.

Why: a small local model (3B) is slow and tends to be generous with scores. The less junk
it sees, the faster and more accurate the whole pipeline is.
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import Vacancy


@dataclass
class PrefilterResult:
    passed: bool
    hits: int
    matched: list[str]
    reject_reason: str = ""
    title_hit: bool = False  # a routine keyword is in the job title itself: routine is the main duty


def prefilter(vacancy: Vacancy, icp: dict) -> PrefilterResult:
    title = vacancy.title.lower()
    company = vacancy.company.lower()
    text = f"{title} {vacancy.snippet.lower()}"

    if not vacancy.company.strip():
        return PrefilterResult(False, 0, [], "missing company name")

    location = vacancy.location.lower()
    for bad in icp.get("exclude_locations", []):
        if bad.lower() in location:
            return PrefilterResult(False, 0, [], f"outside target region ('{bad}')")

    for bad in icp.get("negative_title_signals", []):
        if bad.lower() in title:
            return PrefilterResult(False, 0, [], f"irrelevant role ('{bad}')")

    for bad in icp.get("negative_company_signals", []):
        if bad.lower() in company or bad.lower() in text:
            return PrefilterResult(False, 0, [], f"intermediary or agency ('{bad}')")

    matched = [s for s in icp["positive_signals"] if s.lower() in text]
    if not matched:
        return PrefilterResult(False, 0, [], "no manual-routine signal")
    title_hit = any(signal.lower() in title for signal in icp["positive_signals"])
    return PrefilterResult(True, len(matched), matched, title_hit=title_hit)
