"""Lead scoring: an LLM answers simple questions, the numeric score is computed in code.

Why not ask the model for a 1-10 score directly: small models copy numbers from the prompt
and score everything the same. Yes/no questions are much easier for them, and the mapping
from answers to a score stays transparent and tunable.

Why the model must quote the vacancy: small models readily claim "there is data entry" when
there is none. The model has to copy a phrase from the text as evidence, and the code checks
that the phrase really is in the vacancy. A claim with neither a verified quote nor a routine keyword
in the job title does not count (small models often paraphrase or translate the quote, so the title
keyword is an independent, code-checked fallback).

Two providers share the same prompt and parsing:
  * OllamaScorer         - a local model through the native Ollama API
  * OpenAICompatScorer   - any OpenAI-compatible chat API (OpenAI, Groq, Gemini's compatible
                           endpoint, ...), selected through base_url, model and api_key
If the model is unavailable, the pipeline falls back to rules_score().
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass

import requests

from .cache import ScoreCache, make_key
from .models import Score, Vacancy

log = logging.getLogger(__name__)

PROMPT_VERSION = "3"  # bump when the prompt or the cached data format changes (score weights do not need it)

SYSTEM_PROMPT = """You qualify sales leads. The seller offers: {offer}.
You will read one job vacancy (usually written in Ukrainian or Russian) and decide whether the hiring company does repetitive manual back-office work that this offer could automate.

Return a JSON object with exactly these keys:
- routine_task: the repetitive manual task described in the text, in a few English words, or "none" if there is none.
- evidence: an exact quote of up to 15 words, copied unchanged from the vacancy text, that shows this routine work. Use "" if the text shows none. Never invent or paraphrase the quote.
- manual_routine: true only if the quoted evidence describes repetitive back-office work such as entering data, processing orders or requests, maintaining spreadsheets or a CRM, preparing reports. Roles whose main job is something else (accounting, security monitoring, chat support, dispatching, driving, selling, calling clients) are NOT routine work just because they use a computer. If unsure, false.
- business_size: "small", "medium" or "large", based only on what the text says, or "unknown" if it does not say.
- is_intermediary: true if the employer is a recruiting, staffing, outsourcing or call-centre company hiring for other businesses.
- reason: one short English sentence that justifies your answers.

Answer with the JSON object only."""

USER_TEMPLATE = """Company: {company}
Job title: {title}
Location: {location}
Vacancy text: {snippet}"""

# JSON schema for Ollama structured output. Property order matters: the model first extracts
# the evidence, then answers the yes/no questions, then justifies.
SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "routine_task": {"type": "string"},
        "evidence": {"type": "string"},
        "manual_routine": {"type": "boolean"},
        "business_size": {"type": "string", "enum": ["small", "medium", "large", "unknown"]},
        "is_intermediary": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["routine_task", "evidence", "manual_routine", "business_size", "is_intermediary", "reason"],
}

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_WORD = re.compile(r"\w+", re.UNICODE)
_SIZES = {"small", "medium", "large", "unknown"}
_EMPTY_TASKS = {"", "none", "null", "n/a"}
_NO_EVIDENCE = "No verifiable evidence of manual routine in the vacancy text."


# --- scoring logic (pure functions, easy to test) -----------------------------

def compute_score(
    manual_routine: bool,
    business_size: str,
    is_intermediary: bool,
    rule_hits: int,
    title_hit: bool = False,
) -> int:
    """Map the verified facts about a vacancy to a 1-10 score.

    intermediary -> 2 | no (verified) manual routine -> 3 | otherwise start at 5 and add:
      +2 if the job title itself names routine work (it is the main duty, not a side task)
      +2 for 3+ routine keywords in the text, +1 for 2
      +1 small/medium business, -3 large company
    """
    if is_intermediary:
        return 2
    if not manual_routine:
        return 3
    score = 5
    if title_hit:
        score += 2
    score += 2 if rule_hits >= 3 else (1 if rule_hits == 2 else 0)
    score += {"small": 1, "medium": 1, "unknown": 0, "large": -3}.get(business_size, 0)
    return max(1, min(10, score))


def rules_score(hits: int, matched: list[str]) -> Score:
    """Fallback score used when no model is available: more keyword hits, higher score."""
    value = min(9, 3 + hits)  # capped at 9: keyword rules are never fully certain
    reason = ("Keyword match: " + ", ".join(matched[:5])) if matched else "No signals"
    return Score(value=value, reason=reason, pain=", ".join(matched[:3]), by="rules")


def evidence_supported(evidence: str, text: str) -> bool:
    """True if the quoted evidence really appears in the vacancy text (tolerating case, punctuation and minor slips)."""
    quote = _WORD.findall(evidence.lower())
    if not quote:
        return False
    haystack = _WORD.findall(text.lower())
    joined = " " + " ".join(haystack) + " "
    if " " + " ".join(quote) + " " in joined:
        return True
    present = set(haystack)
    return sum(1 for word in quote if word in present) / len(quote) >= 0.8 and len(quote) >= 2


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return None


@dataclass
class Facts:
    """What the model established about a vacancy, before it is turned into a score.

    This (not the score) is what gets cached, so score weights can be tuned without calling the model again.
    """

    manual: bool  # the model's claim that the vacancy describes manual routine
    size: str
    intermediary: bool
    pain: str
    reason: str
    evidence_ok: bool = True  # the quoted evidence was found in the vacancy text


def parse_model_facts(text: str, source_text: str = "") -> Facts | None:
    """Extract and validate the model's JSON. Returns None if the answer is unusable.

    If source_text is given, the quoted evidence is checked against it (Facts.evidence_ok).
    """
    match = _JSON_OBJECT.search(text or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None

    manual = _as_bool(data.get("manual_routine"))
    intermediary = _as_bool(data.get("is_intermediary"))
    if manual is None or intermediary is None:
        return None

    size = str(data.get("business_size") or "unknown").strip().lower()
    if size not in _SIZES:
        size = "unknown"
    task = str(data.get("routine_task") or "").strip()
    pain = "" if task.lower() in _EMPTY_TASKS else task
    reason = str(data.get("reason") or "").strip() or "No justification given"

    evidence_ok = evidence_supported(str(data.get("evidence") or ""), source_text) if source_text else True
    return Facts(manual=manual, size=size, intermediary=intermediary, pain=pain, reason=reason,
                 evidence_ok=evidence_ok)


def score_from_facts(facts: Facts, rule_hits: int = 0, title_hit: bool = False) -> Score:
    """A claim of manual routine counts only if it is backed up: by a verified quote from the vacancy text,
    or by a routine keyword in the job title itself (checked by code, so it needs no quote)."""
    if facts.manual and not (facts.evidence_ok or title_hit):
        value = compute_score(False, facts.size, facts.intermediary, rule_hits, title_hit)
        return Score(value=value, reason=_NO_EVIDENCE, pain="", by="llm")
    value = compute_score(facts.manual, facts.size, facts.intermediary, rule_hits, title_hit)
    return Score(value=value, reason=facts.reason, pain=facts.pain, by="llm")


def parse_model_answer(text: str, rule_hits: int = 0, source_text: str = "", title_hit: bool = False) -> Score | None:
    facts = parse_model_facts(text, source_text)
    return score_from_facts(facts, rule_hits, title_hit) if facts else None


# --- providers ----------------------------------------------------------------

class ScorerAuthError(RuntimeError):
    """The LLM API rejected the credentials; retrying is pointless."""


class BaseScorer:
    cache_id = "model"  # identifies the model in cache keys

    def __init__(
        self,
        offer: str = "",
        session: requests.Session | None = None,
        timeout: float = 120.0,
        retry_pause: float = 1.0,
        min_interval: float = 0.0,
        cache: ScoreCache | None = None,
    ) -> None:
        self.offer = offer
        self.system = SYSTEM_PROMPT.format(offer=offer)
        self.session = session or requests.Session()
        self.timeout = timeout
        self.retry_pause = retry_pause
        self.min_interval = min_interval  # minimal gap between calls, useful for rate-limited free tiers
        self.cache = cache
        self.cache_hits = 0
        self.disabled = False
        self.max_failures = 5  # consecutive failed vacancies before the scorer gives up
        self._failures = 0
        self._last_call = 0.0

    def available(self) -> bool:
        raise NotImplementedError

    def _request(self, messages: list[dict]) -> str:
        """Send the chat messages and return the model's text answer."""
        raise NotImplementedError

    def score(self, vacancy: Vacancy, rule_hits: int = 0, attempts: int = 2, title_hit: bool = False) -> Score | None:
        """Return a score, or None if the model failed to produce a valid answer."""
        facts = self._facts(vacancy, attempts)
        return score_from_facts(facts, rule_hits, title_hit) if facts else None

    def _facts(self, vacancy: Vacancy, attempts: int) -> Facts | None:
        if self.disabled:
            return None
        snippet = (vacancy.snippet or "no description")[:1500]
        key = make_key(PROMPT_VERSION, self.cache_id, self.offer, vacancy.company, vacancy.title, snippet)
        if self.cache:
            cached = self.cache.get(key)
            if cached:
                try:
                    facts = Facts(**cached)
                except TypeError:
                    facts = None
                if facts:
                    self.cache_hits += 1
                    return facts

        user = USER_TEMPLATE.format(
            company=vacancy.company,
            title=vacancy.title,
            location=vacancy.location or "not specified",
            snippet=snippet,
        )
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        source_text = f"{vacancy.title} {vacancy.snippet}"
        for attempt in range(1, attempts + 1):
            self._throttle()
            try:
                content = self._request(messages)
            except ScorerAuthError as exc:
                log.error("%s Falling back to rule-based scoring.", exc)
                self.disabled = True
                return None
            except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
                detail = str(exc)[:160] if isinstance(exc, requests.HTTPError) else type(exc).__name__
                log.warning("LLM error (%s), attempt %d/%d", detail, attempt, attempts)
                time.sleep(self.retry_pause)
                continue
            parsed = parse_model_facts(content, source_text)
            if parsed:
                self._failures = 0
                if self.cache:
                    self.cache.put(key, asdict(parsed))
                return parsed
            log.warning("LLM returned an unusable answer, attempt %d/%d", attempt, attempts)
        self._failures += 1
        if self._failures >= self.max_failures:
            log.error("The model failed %d times in a row; using rule-based scoring for the remaining vacancies.",
                      self._failures)
            self.disabled = True
        return None

    def _throttle(self) -> None:
        if self.min_interval:
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()


class OllamaScorer(BaseScorer):
    def __init__(self, offer: str = "", model: str = "qwen2.5:3b", host: str = "http://localhost:11434", **kwargs) -> None:
        super().__init__(offer=offer, **kwargs)
        self.model = model
        self.host = host.rstrip("/")
        self.cache_id = f"ollama:{model}"
        self.format: dict | str = SCORE_SCHEMA  # falls back to "json" on older Ollama versions

    def available(self) -> bool:
        """Check that Ollama is running and the requested model is pulled."""
        try:
            resp = self.session.get(f"{self.host}/api/tags", timeout=5)
            resp.raise_for_status()
            names = [m.get("name", "") for m in resp.json().get("models", [])]
        except (requests.RequestException, ValueError):
            log.warning("Ollama is not reachable at %s", self.host)
            return False
        if not any(n == self.model or n.startswith(self.model + ":") for n in names):
            log.warning("Model '%s' is not in Ollama (available: %s). Run: ollama pull %s",
                        self.model, ", ".join(names) or "none", self.model)
            return False
        return True

    def _post(self, payload: dict):
        return self.session.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)

    def _request(self, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": self.format,
            "options": {"temperature": 0, "num_ctx": 4096},
            "messages": messages,
        }
        resp = self._post(payload)
        if resp.status_code == 400 and isinstance(self.format, dict):
            log.warning("Ollama rejected the JSON schema (old version?), falling back to plain JSON mode.")
            self.format = payload["format"] = "json"
            resp = self._post(payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class OpenAICompatScorer(BaseScorer):
    """Any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        offer: str = "",
        model: str = "",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        **kwargs,
    ) -> None:
        super().__init__(offer=offer, **kwargs)
        self.model = model
        self._api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.cache_id = f"openai:{self.base_url}:{model}"

    def available(self) -> bool:
        if not self._api_key:
            log.warning("OPENAI_API_KEY is not set.")
            return False
        if not self.model:
            log.warning("No model selected: set OPENAI_MODEL or pass --model.")
            return False
        return True

    def _post(self, payload: dict):
        return self.session.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
            timeout=self.timeout,
        )

    def _request(self, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        resp = self._post(payload)
        if resp.status_code == 400:
            # Some models or providers reject optional parameters (for example a fixed temperature).
            log.warning("API returned HTTP 400, retrying without optional parameters.")
            payload.pop("temperature", None)
            payload.pop("response_format", None)
            resp = self._post(payload)
        if resp.status_code in (401, 403):
            raise ScorerAuthError(f"The LLM API rejected the API key (HTTP {resp.status_code}).")
        if resp.status_code == 429:
            try:
                wait = float(resp.headers.get("Retry-After") or 5)
            except ValueError:
                wait = 5.0
            time.sleep(min(wait, 30.0))
            raise requests.HTTPError(f"HTTP 429 rate limited: {self._error_text(resp)}")
        if resp.status_code >= 400:
            raise requests.HTTPError(f"HTTP {resp.status_code}: {self._error_text(resp)}")
        return resp.json()["choices"][0]["message"]["content"]

    @staticmethod
    def _error_text(resp) -> str:
        """Short, key-free error message from the API response body."""
        try:
            body = resp.json()
            body = body[0] if isinstance(body, list) and body else body
            err = body.get("error", body) if isinstance(body, dict) else body
            text = err.get("message", "") if isinstance(err, dict) else str(err)
        except ValueError:
            text = resp.text
        return " ".join(str(text).split())[:140] or "no details"
