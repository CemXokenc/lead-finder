"""Search profiles (who we are looking for) and environment variables (.env).

A profile is a JSON file describing the ideal customer profile (ICP): what the seller offers,
which vacancies to search for, and which signals mark a good or a bad lead. Profiles live in
the `profiles/` folder; pick one with --profile and tweak it from the command line.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REQUIRED_KEYS = ("seller_offer", "search", "positive_signals", "min_score")
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def load_env(path: str | Path = ".env") -> None:
    """Minimal .env reader with no third-party dependency. Variables already set are not overwritten."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def profile_dirs() -> list[Path]:
    return [Path.cwd() / "profiles", PACKAGE_ROOT / "profiles"]


def list_profiles() -> list[str]:
    names = {p.stem for d in profile_dirs() if d.is_dir() for p in d.glob("*.json")}
    return sorted(names)


def find_profile(name_or_path: str) -> Path:
    """Resolve "default" to profiles/default.json, or accept a direct path to a JSON file."""
    direct = Path(name_or_path)
    if direct.suffix == ".json" and direct.is_file():
        return direct
    for folder in profile_dirs():
        candidate = folder / f"{name_or_path}.json"
        if candidate.is_file():
            return candidate
    available = ", ".join(list_profiles()) or "none found"
    raise FileNotFoundError(f"Profile '{name_or_path}' not found. Available profiles: {available}")


def load_icp(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Profile file not found: {p}")
    try:
        icp = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p} contains invalid JSON: {exc}") from exc
    missing = [k for k in REQUIRED_KEYS if k not in icp]
    if missing:
        raise ValueError(f"{p} is missing keys: {', '.join(missing)}")
    icp.setdefault("negative_title_signals", [])
    icp.setdefault("negative_company_signals", [])
    icp.setdefault("exclude_locations", [])
    icp["search"].setdefault("locations", [""])
    icp["search"].setdefault("pages", 1)
    return icp


def apply_overrides(
    icp: dict,
    keywords: list[str] | None = None,
    offer: str | None = None,
    min_score: int | None = None,
    pages: int | None = None,
) -> dict:
    """Command-line options win over the profile file."""
    if keywords:
        icp["search"]["keywords"] = keywords
    if offer:
        icp["seller_offer"] = offer
    if min_score is not None:
        icp["min_score"] = min_score
    if pages is not None:
        icp["search"]["pages"] = pages
    if not icp["search"].get("keywords"):
        raise ValueError("The profile has no search keywords. Add them to the profile or pass --keywords.")
    return icp
