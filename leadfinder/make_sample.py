"""Build a small demo dataset from a REAL run, so demos finish in seconds.

Usage:
    python -m leadfinder                                   # a real run first (writes output/raw_vacancies.json)
    python -m leadfinder.make_sample                       # picks ~30 vacancies into data/sample_vacancies.json

The sample mixes vacancies that pass the prefilter (to show scoring and merging) with some that
do not (to show filtering). Sole proprietors (ФОП) are left out by default: their names are
personal data of private individuals and should not be committed to a repository. Links, e-mails,
@handles and phone numbers are removed from the vacancy texts for the same reason.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from .config import find_profile, load_icp
from .prefilter import prefilter
from .models import Vacancy
from .textutil import normalize_company, scrub_contacts

_SOLE_PROPRIETOR = re.compile(r"\bфоп\b|\bfop\b|\bпп\b", re.IGNORECASE)
_KEEP_FIELDS = ("title", "company", "location", "snippet", "link", "posted", "salary")


def is_sole_proprietor(company: str) -> bool:
    return bool(_SOLE_PROPRIETOR.search(company or ""))


def pick_sample(raw: list[dict], icp: dict, size: int = 30, seed: int = 7, keep_sole_proprietors: bool = False) -> list[dict]:
    rng = random.Random(seed)
    passed: dict[str, list[dict]] = {}
    rejected: list[dict] = []
    seen_links: set[str] = set()

    for item in raw:
        link = item.get("link") or ""
        if link and link in seen_links:
            continue
        seen_links.add(link)
        if not keep_sole_proprietors and is_sole_proprietor(item.get("company", "")):
            continue
        vacancy = Vacancy(**{k: item.get(k, "") for k in ("source", "title", "company", "location", "snippet", "link", "posted", "salary")})
        if prefilter(vacancy, icp).passed:
            passed.setdefault(normalize_company(vacancy.company), []).append(item)
        else:
            rejected.append(item)

    companies = list(passed)
    rng.shuffle(companies)
    want_passed = max(1, round(size * 0.6))
    chosen: list[dict] = []
    for key in companies:
        if len(chosen) >= want_passed:
            break
        chosen.extend(passed[key][:2])  # up to 2 vacancies per company, so merging is visible
    chosen = chosen[:want_passed]

    rng.shuffle(rejected)
    chosen.extend(rejected[: max(0, size - len(chosen))])
    rng.shuffle(chosen)

    sample = []
    for item in chosen:
        record = {k: item.get(k, "") for k in _KEEP_FIELDS}
        # Vacancy texts sometimes contain personal contacts (Telegram handles, phones): never republish them.
        record["snippet"] = scrub_contacts(record["snippet"])[:600]
        sample.append(record)
    return sample


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="leadfinder.make_sample", description=__doc__.split("\n\n")[0])
    p.add_argument("--raw", default="output/raw_vacancies.json", help="raw vacancies from a real run")
    p.add_argument("--out", default="data/sample_vacancies.json")
    p.add_argument("--profile", default="default")
    p.add_argument("--size", type=int, default=30, help="number of vacancies in the sample (default: 30)")
    p.add_argument("--keep-sole-proprietors", action="store_true", help="do not drop ФОП companies")
    args = p.parse_args(argv)

    raw_path = Path(args.raw)
    if not raw_path.is_file():
        print(f"{raw_path} not found. Run a real search first: python -m leadfinder", file=sys.stderr)
        return 2
    try:
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        icp = load_icp(find_profile(args.profile))
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if not isinstance(raw, list) or not raw:
        print(f"{raw_path} contains no vacancies.", file=sys.stderr)
        return 2

    sample = pick_sample(raw, icp, args.size, keep_sole_proprietors=args.keep_sole_proprietors)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(sample)} vacancies from {len(raw)} collected to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
