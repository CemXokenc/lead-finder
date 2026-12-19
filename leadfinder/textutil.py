"""Small helpers for cleaning text, normalising company names and finding a website."""
from __future__ import annotations

import html
import re

_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"\s+")

# Legal-form tokens (Ukrainian and international) that must not affect name comparison.
_LEGAL_FORMS = {"тов", "пп", "фоп", "пат", "прат", "тзов", "ооо", "llc", "ltd", "inc", "gmbh"}

# Domains that are never a company's own website.
_NOT_COMPANY_SITES = (
    "work.ua", "robota.ua", "jooble.org", "dou.ua", "djinni.co", "olx.ua",
    "facebook.com", "instagram.com", "linkedin.com", "t.me", "youtube.com",
    "google.com", "tiktok.com", "viber.com", "telegram.org",
)

_URL = re.compile(
    r"(?<![@\w.-])(?:https?://)?(?:www\.)?"
    r"([a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com\.ua|org\.ua|ua|com|net|org|shop|store|biz|eu|io))"
    r"(?![\w-])",
    re.IGNORECASE,
)


def clean_text(raw: str | None) -> str:
    """Strip HTML tags (Jooble returns <b>...</b> in snippets), entities and extra whitespace."""
    if not raw:
        return ""
    # Unescape first: JSON-LD descriptions often carry escaped tags such as &lt;p&gt;.
    text = html.unescape(_TAG.sub(" ", html.unescape(raw)))
    return _SPACES.sub(" ", text).strip()


def format_duration(seconds: float) -> str:
    """Human-readable duration: 0.8s, 42s, 2m 05s."""
    if seconds < 10:
        return f"{seconds:.1f}s"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes}m {rest:02d}s"


def normalize_company(name: str | None) -> str:
    """Deduplication key: lowercase, no quotes or punctuation, no legal-form tokens (ТОВ, ФОП, LLC)."""
    if not name:
        return ""
    s = re.sub(r"[^\w\s]", " ", name.lower())
    tokens = [t for t in s.split() if t not in _LEGAL_FORMS]
    return " ".join(tokens)


def extract_website(text: str) -> str:
    """Return the first domain in the text that looks like a company website, or an empty string."""
    for match in _URL.finditer(text or ""):
        domain = match.group(1).lower()
        if any(domain == bad or domain.endswith("." + bad) for bad in _NOT_COMPANY_SITES):
            continue
        return "https://" + domain
    return ""


def domain_of(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", (url or "").lower()).strip("/")


_CONTACT_PATTERNS = (
    re.compile(r"(?:https?://|www\.)\S+|\bt\.me/\S+", re.IGNORECASE),                # links, incl. Telegram
    re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),                                     # e-mail addresses
    re.compile(r"(?<![\w@])@[A-Za-z0-9_]{4,}"),                                       # @handles
    re.compile(r"(?<!\d)(?:\+?38[\s-]?)?\(?0\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"),  # UA phone numbers
)


def scrub_contacts(text: str, placeholder: str = "[contact removed]") -> str:
    """Remove links, e-mails, @handles and phone numbers: personal contact data that must not be republished."""
    for pattern in _CONTACT_PATTERNS:
        text = pattern.sub(placeholder, text or "")
    return text
