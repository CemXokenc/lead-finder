"""Glues the steps together: collect (several sources) -> prefilter -> score -> merge by company -> threshold."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

from .dedupe import dedupe
from .models import Lead, ScoredVacancy
from .prefilter import prefilter
from .scorer import BaseScorer, rules_score
from .sources import Source, SourceFatalError
from .textutil import extract_website

log = logging.getLogger(__name__)

# progress(event, **data) is called with: "source_start", "source_done", "score_progress"
Progress = Callable[..., None]


@dataclass
class PipelineResult:
    leads: list[Lead]
    stats: dict
    raw: list[dict] = field(default_factory=list)
    fatal_error: str = ""
    all_leads: list[Lead] = field(default_factory=list)  # every scored company, also below the threshold


def run_pipeline(
    sources: list[Source],
    icp: dict,
    scorer: BaseScorer | None = None,
    max_llm: int = 60,
    progress: Progress | None = None,
) -> PipelineResult:
    notify: Progress = progress or (lambda *a, **k: None)
    started = time.monotonic()
    stats = {
        "fetched": 0, "duplicate_links": 0, "prefilter_rejected": 0, "scored_by_llm": 0,
        "scored_by_rules": 0, "llm_failures": 0, "cache_hits": 0, "leads_total": 0, "leads_kept": 0,
        "min_score": icp["min_score"], "reject_reasons": {}, "per_source": {},
        "timings": {"collect": 0.0, "score": 0.0, "total": 0.0},
    }
    raw: list[dict] = []
    seen_links: set[str] = set()
    candidates: list = []
    errors: list[str] = []

    # 1. Collect and prefilter. A failing source must not stop the others or lose collected data.
    collect_started = time.monotonic()
    for source in sources:
        notify("source_start", name=source.name)
        source_started = time.monotonic()
        count, error = 0, ""
        try:
            for vacancy in source.fetch():
                count += 1
                stats["fetched"] += 1
                raw.append(vacancy.__dict__.copy())
                if vacancy.link:
                    if vacancy.link in seen_links:
                        stats["duplicate_links"] += 1
                        continue
                    seen_links.add(vacancy.link)
                result = prefilter(vacancy, icp)
                if not result.passed:
                    stats["prefilter_rejected"] += 1
                    reasons = stats["reject_reasons"]
                    reasons[result.reject_reason] = reasons.get(result.reject_reason, 0) + 1
                    continue
                candidates.append((vacancy, result))
        except SourceFatalError as exc:
            error = str(exc)
            errors.append(f"{source.name}: {error}")
            log.debug("Source %s stopped: %s", source.name, error)  # shown on the source's summary line
        seconds = time.monotonic() - source_started
        stats["per_source"][source.name] = {"vacancies": count, "seconds": round(seconds, 1), "error": error}
        notify("source_done", name=source.name, count=count, seconds=seconds, error=error)
    stats["timings"]["collect"] = time.monotonic() - collect_started

    # 2. Score. If the model is missing or fails, rules take over (visible in the scored_by column).
    score_started = time.monotonic()
    use_llm = scorer is not None and bool(candidates)
    if use_llm and not scorer.available():
        log.warning("Model unavailable, using rule-based scoring only.")
        use_llm = False

    scored: list[ScoredVacancy] = []
    llm_calls = 0
    llm_total = min(len(candidates), max_llm) if use_llm else 0
    for vacancy, pre in candidates:
        score = None
        if use_llm and llm_calls < max_llm:
            llm_calls += 1
            score = scorer.score(vacancy, pre.hits, title_hit=pre.title_hit)
            notify("score_progress", done=llm_calls, total=llm_total)
            if score is None:
                stats["llm_failures"] += 1
        if score is None:
            score = rules_score(pre.hits, pre.matched)
        stats["scored_by_llm" if score.by == "llm" else "scored_by_rules"] += 1
        website = extract_website(f"{vacancy.snippet} {vacancy.title}")
        scored.append(ScoredVacancy(vacancy, score, pre.hits, website))
    stats["cache_hits"] = getattr(scorer, "cache_hits", 0)
    stats["timings"]["score"] = time.monotonic() - score_started

    # 3. Merge by company and apply the score threshold.
    leads = dedupe(scored)
    stats["leads_total"] = len(leads)
    kept = [l for l in leads if l.score >= icp["min_score"]]
    stats["leads_kept"] = len(kept)
    stats["timings"]["total"] = time.monotonic() - started

    fatal = "; ".join(errors) if stats["fetched"] == 0 and errors else ""
    return PipelineResult(leads=kept, stats=stats, raw=raw, fatal_error=fatal, all_leads=leads)
