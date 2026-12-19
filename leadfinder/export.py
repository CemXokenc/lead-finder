"""Saving results: CSV (opens in Excel/Google Sheets) and JSON (for further automation)."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from .models import Lead

CSV_COLUMNS = [
    "rank", "company", "score", "reason", "pain_signal", "website", "location",
    "vacancies_count", "vacancy_titles", "links", "scored_by", "rule_hits",
]


def _write_csv(path: Path, leads: list[Lead], min_score: int | None = None) -> None:
    columns = CSV_COLUMNS + (["passed"] if min_score is not None else [])
    # utf-8-sig so that Excel displays Cyrillic correctly
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for rank, lead in enumerate(leads, start=1):
            row = {
                "rank": rank,
                "company": lead.company,
                "score": lead.score,
                "reason": lead.reason,
                "pain_signal": lead.pain_signal,
                "website": lead.website,
                "location": lead.location,
                "vacancies_count": len(lead.vacancies),
                "vacancy_titles": " | ".join(v["title"] for v in lead.vacancies),
                "links": " | ".join(v["link"] for v in lead.vacancies if v["link"]),
                "scored_by": lead.scored_by,
                "rule_hits": lead.rule_hits,
            }
            if min_score is not None:
                row["passed"] = "yes" if lead.score >= min_score else "no"
            writer.writerow(row)


def write_outputs(
    leads: list[Lead],
    out_dir: str | Path,
    stats: dict,
    all_leads: list[Lead] | None = None,
) -> tuple[Path, Path]:
    """Writes leads.csv and leads.json (even with zero leads), plus all_companies.csv when all_leads is given.

    all_companies.csv lists EVERY scored company, also those below the threshold, with the model's
    reason: it answers "why is company X not in the result?".
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out / "leads.csv", out / "leads.json"
    _write_csv(csv_path, leads)
    if all_leads is not None:
        _write_csv(out / "all_companies.csv", all_leads, min_score=stats["min_score"])

    json_path.write_text(
        json.dumps({"stats": stats, "leads": [asdict(l) for l in leads]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return csv_path, json_path
