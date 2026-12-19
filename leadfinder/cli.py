"""Command line interface.

Examples:
    python -m leadfinder --profiles
    python -m leadfinder --keywords "менеджер інтернет-магазину" --offer "order automation"
    python -m leadfinder --profile clinic-booking --sources jooble,workua
    python -m leadfinder --sources file --no-llm
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .config import apply_overrides, find_profile, list_profiles, load_env, load_icp
from .export import write_outputs
from .pipeline import run_pipeline
from .cache import ScoreCache
from .scorer import BaseScorer, OllamaScorer, OpenAICompatScorer
from .sources import Source, SourceFatalError
from .sources.boards import make_robota, make_workua
from .sources.file_source import FileSource
from .sources.jooble import DEFAULT_BASE_URL, JoobleSource
from .textutil import format_duration

SOURCE_NAMES = ("jooble", "workua", "robota", "file")
CACHE_PATH = Path(".leadfinder-cache") / "scores.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="leadfinder",
        description="Find potential clients by the manual routine hidden in their job postings.",
    )
    g = p.add_argument_group("who to look for")
    g.add_argument("--profile", default="default", help="search profile name or path (see --profiles)")
    g.add_argument("--profiles", action="store_true", help="list available profiles and exit")
    g.add_argument("--keywords", default=None,
                   help="comma-separated vacancy search phrases; overrides the profile, e.g. "
                        "\"менеджер інтернет-магазину, data entry\"")
    g.add_argument("--offer", default=None, help="what you sell, in a sentence; overrides the profile")
    g.add_argument("--min-score", type=int, default=None, help="minimum lead score 1-10; overrides the profile")

    s = p.add_argument_group("where to look")
    s.add_argument("--sources", default="jooble",
                   help=f"comma-separated sources: {', '.join(SOURCE_NAMES)} (default: jooble). workua and robota "
                        "crawl the sites directly and are often blocked as bots")
    s.add_argument("--pages", type=int, default=None, help="result pages per keyword; overrides the profile")
    s.add_argument("--max-requests", type=int, default=40, help="request budget per source (default: 40)")
    s.add_argument("--delay", type=float, default=2.0, help="seconds between requests to a job board (default: 2)")
    s.add_argument("--input", default="data/sample_vacancies.json", help="vacancy file for the 'file' source")

    m = p.add_argument_group("scoring")
    m.add_argument("--provider", choices=["ollama", "openai"], default=None,
                   help="LLM provider (default: LLM_PROVIDER from .env, else ollama)")
    m.add_argument("--model", default=None, help="model name (default from .env)")
    m.add_argument("--no-llm", action="store_true", help="score with keyword rules only, no model")
    m.add_argument("--llm-interval", type=float, default=None,
                   help="minimum seconds between model calls (default: LLM_MIN_INTERVAL from .env, else 0)")
    m.add_argument("--max-llm", type=int, default=60, help="maximum model calls per run (default: 60)")
    m.add_argument("--no-cache", action="store_true", help="ignore and do not update the score cache")

    p.add_argument("--out", default="output", help="output directory (default: output)")
    p.add_argument("--debug", action="store_true", help="show detailed technical logs")
    return p


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.levelno >= logging.ERROR:
            return f"  Error: {message}"
        if record.levelno >= logging.WARNING:
            return f"  Note: {message}"
        return f"  {message}"


def build_scorer(args: argparse.Namespace, icp: dict) -> BaseScorer | None:
    """Create the scorer from CLI flags and environment. Raises ValueError on a misconfiguration."""
    if args.no_llm:
        return None
    provider = args.provider or os.environ.get("LLM_PROVIDER", "ollama")
    interval = args.llm_interval
    if interval is None:
        interval = float(os.environ.get("LLM_MIN_INTERVAL", "0") or 0)

    cache = None if args.no_cache else ScoreCache(CACHE_PATH)

    if provider == "openai":
        model = args.model or os.environ.get("OPENAI_MODEL", "")
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("--provider openai requires OPENAI_API_KEY in .env")
        if not model:
            raise ValueError("--provider openai requires a model: set OPENAI_MODEL in .env or pass --model")
        return OpenAICompatScorer(
            offer=icp["seller_offer"],
            model=model,
            api_key=key,
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            min_interval=interval,
            cache=cache,
        )
    return OllamaScorer(
        offer=icp["seller_offer"],
        model=args.model or os.environ.get("OLLAMA_MODEL", "qwen2.5:3b"),
        host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        min_interval=interval,
        cache=cache,
    )


def build_sources(names: list[str], icp: dict, args: argparse.Namespace) -> list[Source]:
    """Create the requested sources. Sources that cannot start (for example, no API key) are skipped with a note."""
    search = icp["search"]
    keywords, pages = search["keywords"], search["pages"]
    sources: list[Source] = []
    for name in names:
        if name == "file":
            sources.append(FileSource(args.input))
        elif name == "workua":
            sources.append(make_workua(keywords, pages, args.max_requests, args.delay))
        elif name == "robota":
            sources.append(make_robota(keywords, pages, args.max_requests, args.delay))
        elif name == "jooble":
            try:
                sources.append(JoobleSource(
                    api_key=os.environ.get("JOOBLE_API_KEY", ""),
                    keywords=keywords,
                    locations=search["locations"],
                    pages=pages,
                    max_requests=args.max_requests,
                    base_url=os.environ.get("JOOBLE_BASE_URL", DEFAULT_BASE_URL),
                ))
            except SourceFatalError as exc:
                print(f"  Skipping jooble: {exc}")
    return sources


def _progress(event: str, **data) -> None:
    if event == "source_done":
        label = f"  {data['name']:<10}"
        if data["error"]:
            print(f"{label} {data['count']:>4} vacancies in {format_duration(data['seconds'])}  -  {data['error']}")
        else:
            print(f"{label} {data['count']:>4} vacancies in {format_duration(data['seconds'])}")
    elif event == "score_progress" and sys.stdout.isatty():
        end = "\n" if data["done"] == data["total"] else ""
        print(f"\r  Scoring with the model: {data['done']}/{data['total']}", end=end, flush=True)


def _print_summary(result, args, icp: dict, csv_path: Path) -> None:
    s, t = result.stats, result.stats["timings"]
    print("\nResults")
    print("  " + "-" * 56)
    print(f"  Vacancies collected      {s['fetched']:>5}   (duplicate links: {s['duplicate_links']})")
    print(f"  Rejected by prefilter    {s['prefilter_rejected']:>5}")
    for reason, count in sorted(s["reject_reasons"].items(), key=lambda kv: -kv[1]):
        print(f"      {count:>4}  {reason}")
    cached = f", {s['cache_hits']} from cache" if s["cache_hits"] else ""
    print(f"  Scored by the model      {s['scored_by_llm']:>5}   (rule-based fallback: {s['scored_by_rules']}{cached})")
    print(f"  Companies after merging  {s['leads_total']:>5}")
    print(f"  Leads (score >= {s['min_score']})      {s['leads_kept']:>5}")
    print("  " + "-" * 56)
    print(f"  Time: collecting {format_duration(t['collect'])}, scoring {format_duration(t['score'])}, "
          f"total {format_duration(t['total'])}")
    if csv_path:
        print(f"  Saved: {csv_path}  (every scored company, with reasons: {csv_path.parent / 'all_companies.csv'})")
    else:
        print(f"  Nothing saved: existing files in {args.out}/ were left untouched.")

    if result.leads:
        print("\nTop leads")
        for i, lead in enumerate(result.leads[:5], start=1):
            print(f"  {i}. [{lead.score}] {lead.company}")
            print(f"       {lead.reason}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = logging.StreamHandler()
    handler.setFormatter(_Formatter())
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING, handlers=[handler])
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    load_env()

    if args.profiles:
        print("Available profiles:", ", ".join(list_profiles()) or "none")
        return 0

    try:
        icp = load_icp(find_profile(args.profile))
        keywords = [k.strip() for k in args.keywords.split(",") if k.strip()] if args.keywords else None
        icp = apply_overrides(icp, keywords=keywords, offer=args.offer, min_score=args.min_score, pages=args.pages)
        scorer = build_scorer(args, icp)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    names = [n.strip().lower() for n in args.sources.split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCE_NAMES]
    if unknown:
        print(f"Configuration error: unknown source(s): {', '.join(unknown)}. "
              f"Choose from: {', '.join(SOURCE_NAMES)}", file=sys.stderr)
        return 2

    print(f"Profile: {icp.get('name', args.profile)}")
    print(f"Looking for: {', '.join(icp['search']['keywords'])}")
    print(f"Offer: {icp['seller_offer']}\n")

    sources = build_sources(names, icp, args)
    if not sources:
        print("No usable sources. Check the keys in .env or choose other sources with --sources.", file=sys.stderr)
        return 2

    print("Collecting vacancies")
    result = run_pipeline(sources, icp, scorer=scorer, max_llm=args.max_llm, progress=_progress)

    out = Path(args.out)
    csv_path = None
    if result.stats["fetched"] > 0:  # a failed or empty run must never overwrite a good previous result
        csv_path, _ = write_outputs(result.leads, out, result.stats, all_leads=result.all_leads)
        (out / "raw_vacancies.json").write_text(json.dumps(result.raw, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(result, args, icp, csv_path)

    if result.fatal_error:
        print(f"\nNo vacancies could be collected: {result.fatal_error}", file=sys.stderr)
        return 2
    if result.stats["fetched"] == 0:
        print("\nThe sources returned no vacancies. Try other keywords or run again later.")
    elif not result.leads:
        print("\nNo lead passed the threshold. Try other keywords or lower --min-score.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
