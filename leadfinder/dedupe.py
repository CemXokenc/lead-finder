"""Merging vacancies into leads: one company = one lead, even if it posted several vacancies."""
from __future__ import annotations

from .models import Lead, ScoredVacancy
from .textutil import domain_of, normalize_company


def dedupe(scored: list[ScoredVacancy]) -> list[Lead]:
    leads: dict[str, Lead] = {}
    domain_to_key: dict[str, str] = {}

    for sv in scored:
        v = sv.vacancy
        key = normalize_company(v.company)
        domain = domain_of(sv.website)
        if domain and domain in domain_to_key:
            key = domain_to_key[domain]  # different spellings of the name, same website

        entry = {"title": v.title, "link": v.link, "source": v.source}
        lead = leads.get(key)
        if lead is None:
            leads[key] = Lead(
                company=v.company,
                score=sv.score.value,
                reason=sv.score.reason,
                pain_signal=sv.score.pain,
                scored_by=sv.score.by,
                website=sv.website,
                location=v.location,
                rule_hits=sv.rule_hits,
                vacancies=[entry],
            )
        else:
            if not any(e["link"] and e["link"] == v.link for e in lead.vacancies):
                lead.vacancies.append(entry)
            if sv.score.value > lead.score:  # keep the strongest justification
                lead.score = sv.score.value
                lead.reason = sv.score.reason
                lead.pain_signal = sv.score.pain
                lead.scored_by = sv.score.by
            lead.rule_hits = max(lead.rule_hits, sv.rule_hits)
            if not lead.website and sv.website:
                lead.website = sv.website
            if not lead.location and v.location:
                lead.location = v.location

        if domain:
            domain_to_key.setdefault(domain, key)

    return sorted(leads.values(), key=lambda l: (-l.score, -len(l.vacancies), l.company.lower()))
