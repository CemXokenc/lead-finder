"""Edge-case tests. Everything runs offline: no network, no Ollama, no API keys."""
import copy
import json
from pathlib import Path

import pytest
import requests

from leadfinder.cache import ScoreCache
from leadfinder.cli import main
from leadfinder.config import apply_overrides, find_profile, list_profiles, load_icp
from leadfinder.dedupe import dedupe
from leadfinder.make_sample import is_sole_proprietor, pick_sample
from leadfinder.make_sample import main as make_sample_main
from leadfinder.models import Score, ScoredVacancy, Vacancy
from leadfinder.pipeline import run_pipeline
from leadfinder.prefilter import prefilter
from leadfinder.robots import RobotsPolicy, RobotsRules
from leadfinder.scorer import (
    OllamaScorer,
    OpenAICompatScorer,
    compute_score,
    evidence_supported,
    parse_model_answer,
)
from leadfinder.sources import SourceFatalError
from leadfinder.sources.boards import make_workua
from leadfinder.sources.file_source import FileSource
from leadfinder.sources.job_board import parse_job_posting
from leadfinder.sources.jooble import JoobleSource
from leadfinder.textutil import clean_text, extract_website, format_duration, normalize_company

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
SAMPLE = FIXTURES / "synthetic_vacancies.json"
WORKUA_ROBOTS = (FIXTURES / "workua_robots.txt").read_text(encoding="utf-8")
ICP = load_icp(ROOT / "profiles" / "default.json")

GOOD_ANSWER = json.dumps({
    "routine_task": "order processing",
    "evidence": "Enter orders into Excel",
    "manual_routine": True,
    "business_size": "small",
    "is_intermediary": False,
    "reason": "Processes orders by hand.",
})


# --- helpers -------------------------------------------------------------------

class _FakeResp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _FakeSession:
    """Returns prepared responses in order (a Response or an exception) and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.requests = []
        self.headers = {}

    def post(self, *args, **kwargs):
        self.calls += 1
        self.requests.append(copy.deepcopy(kwargs))  # snapshot: the caller may mutate the payload later
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    get = post


class _MapSession:
    """Serves pages by URL; unknown URLs return 404. Records every requested URL."""

    def __init__(self, pages):
        self.pages = pages
        self.urls = []
        self.headers = {}

    def get(self, url, **kwargs):
        self.urls.append(url)
        item = self.pages.get(url)
        if isinstance(item, Exception):
            raise item
        return item if item is not None else _FakeResp(404)


def _chat_answer(content):
    return _FakeResp(payload={"choices": [{"message": {"content": content}}]})


def _vacancy(title, company="Company", snippet=""):
    return Vacancy(source="t", title=title, company=company, snippet=snippet, link=f"x/{title}{company}")


GOOD_VACANCY = Vacancy(source="t", title="Order manager", company="Rosa", snippet="You will enter orders into Excel daily.", link="g1")


def _jsonld_page(title="Order manager", company="Rosa LLC", extra=""):
    data = {
        "@context": "https://schema.org",
        "@graph": [
            {"@type": "BreadcrumbList"},
            {
                "@type": "JobPosting",
                "title": title,
                "description": "&lt;p&gt;Enter orders into Excel &amp;amp; send reports&lt;/p&gt;",
                "datePosted": "2026-12-01",
                "hiringOrganization": {"@type": "Organization", "name": company},
                "jobLocation": {"@type": "Place", "address": {"addressLocality": "Dnipro", "addressRegion": "Dnipropetrovsk"}},
                "baseSalary": {"@type": "MonetaryAmount", "currency": "UAH",
                               "value": {"@type": "QuantitativeValue", "minValue": 20000, "maxValue": 25000}},
            },
        ],
    }
    return f'<html><head><script type="application/ld+json">{json.dumps(data)}</script>{extra}</head></html>'


# --- text utilities --------------------------------------------------------------

def test_clean_text_strips_html_and_entities():
    assert clean_text("Обробка <b>замовлень</b> &amp; звіти") == "Обробка замовлень & звіти"


def test_clean_text_handles_escaped_tags():
    assert clean_text("&lt;p&gt;Hello&lt;/p&gt; world") == "Hello world"


@pytest.mark.parametrize("seconds,expected", [(0.84, "0.8s"), (42.2, "42s"), (125, "2m 05s")])
def test_format_duration(seconds, expected):
    assert format_duration(seconds) == expected


@pytest.mark.parametrize("a,b", [
    ("ТОВ «Зелений дім»", "Зелений дім"),
    ('ФОП "Кравець"', "кравець"),
    ("Acme LLC", "ACME"),
])
def test_normalize_company_matches_variants(a, b):
    assert normalize_company(a) == normalize_company(b)


def test_extract_website_skips_job_boards_and_emails():
    text = "write to info@shop.com.ua, posted on work.ua, our site https://ranok.example.com.ua/about"
    assert extract_website(text) == "https://ranok.example.com.ua"
    assert extract_website("see facebook.com and robota.ua") == ""


# --- profiles ----------------------------------------------------------------------

def test_profiles_are_listed_and_found():
    assert {"default", "clinic-booking"} <= set(list_profiles())
    assert find_profile("default").name == "default.json"
    with pytest.raises(FileNotFoundError) as exc:
        find_profile("nope")
    assert "default" in str(exc.value)


def test_every_shipped_profile_is_valid():
    for name in list_profiles():
        icp = load_icp(find_profile(name))
        assert icp["search"]["keywords"] and icp["seller_offer"]


def test_apply_overrides():
    icp = load_icp(find_profile("default"))
    apply_overrides(icp, keywords=["a", "b"], offer="x", min_score=9, pages=5)
    assert icp["search"]["keywords"] == ["a", "b"] and icp["seller_offer"] == "x"
    assert icp["min_score"] == 9 and icp["search"]["pages"] == 5


def test_apply_overrides_requires_keywords():
    icp = load_icp(find_profile("default"))
    icp["search"]["keywords"] = []
    with pytest.raises(ValueError):
        apply_overrides(icp)


def test_load_icp_reports_missing_keys(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"seller_offer": "x"}', encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_icp(p)
    assert "search" in str(exc.value)


# --- prefilter -------------------------------------------------------------------

def test_prefilter_rejects_missing_company():
    assert not prefilter(_vacancy("Оператор пк", company=""), ICP).passed


def test_prefilter_rejects_irrelevant_title_and_agency():
    assert not prefilter(_vacancy("Водій", snippet="обробка замовлень"), ICP).passed
    assert not prefilter(_vacancy("Менеджер", company="Кадрова агенція X", snippet="обробка заявок"), ICP).passed


def test_prefilter_requires_a_signal():
    assert not prefilter(_vacancy("Менеджер", snippet="продавати і спілкуватися"), ICP).passed
    assert prefilter(_vacancy("Менеджер з обробки замовлень"), ICP).passed


def test_prefilter_flags_routine_keywords_in_the_title():
    assert prefilter(_vacancy("Менеджер з обробки заявок"), ICP).title_hit
    assert not prefilter(_vacancy("Менеджер", snippet="обробка заявок щодня"), ICP).title_hit


@pytest.mark.parametrize("title", ["Accountant", "Диспетчер (без дзвінків)", "Оператор пульта спостереження"])
def test_default_profile_rejects_non_target_roles(title):
    assert not prefilter(_vacancy(title, snippet="data entry, обробка замовлень"), ICP).passed


def test_prefilter_rejects_excluded_locations():
    v = _vacancy("Оператор пк")
    v.location = "Братислава, Словаччина"
    result = prefilter(v, ICP)
    assert not result.passed and "region" in result.reject_reason


# --- deduplication ---------------------------------------------------------------

def _scored(company, link, score, website="", title="Manager"):
    v = Vacancy(source="t", title=title, company=company, link=link)
    return ScoredVacancy(v, Score(score, f"r{score}", "p", "llm"), rule_hits=1, website=website)


def test_dedupe_merges_company_variants_and_keeps_best_score():
    leads = dedupe([
        _scored("ТОВ «Зелений дім»", "l1", 6),
        _scored("Зелений дім", "l2", 8),
        _scored("Інша", "l3", 7),
    ])
    assert len(leads) == 2
    merged = next(l for l in leads if len(l.vacancies) == 2)
    assert merged.score == 8 and merged.reason == "r8"


def test_dedupe_merges_by_shared_domain():
    leads = dedupe([
        _scored("Alpha Shop", "l1", 7, website="https://alpha.example.com.ua"),
        _scored("Альфа Шоп", "l2", 6, website="https://www.alpha.example.com.ua"),
    ])
    assert len(leads) == 1


# --- score computation and answer parsing -----------------------------------------

@pytest.mark.parametrize("manual,size,intermediary,hits,title_hit,expected", [
    (True, "small", False, 0, False, 6),
    (True, "small", False, 2, False, 7),
    (True, "small", False, 3, False, 8),
    (True, "small", False, 3, True, 10),
    (True, "unknown", False, 0, False, 5),
    (True, "large", False, 0, False, 2),
    (False, "small", False, 5, True, 3),
    (True, "small", True, 5, True, 2),
])
def test_compute_score(manual, size, intermediary, hits, title_hit, expected):
    assert compute_score(manual, size, intermediary, hits, title_hit) == expected


def test_parse_model_answer_valid():
    s = parse_model_answer("Here: " + GOOD_ANSWER, rule_hits=0)
    assert s.by == "llm" and s.value == 6 and s.pain == "order processing"


def test_parse_model_answer_accepts_string_booleans_and_none_task():
    answer = json.dumps({"routine_task": "none", "manual_routine": "false", "business_size": "weird",
                         "is_intermediary": "false", "reason": ""})
    s = parse_model_answer(answer)
    assert s.value == 3 and s.pain == "" and s.reason == "No justification given"


@pytest.mark.parametrize("bad", ["", "not json", '{"reason": "no booleans"}', '{"manual_routine": "maybe", "is_intermediary": false}'])
def test_parse_model_answer_rejects_garbage(bad):
    assert parse_model_answer(bad) is None


def test_parse_model_answer_requires_verifiable_evidence():
    text = "Manager wanted. You will enter orders into Excel daily."
    ok = parse_model_answer(GOOD_ANSWER, source_text=text)
    assert ok.value == 6 and ok.pain == "order processing"
    invented = json.loads(GOOD_ANSWER)
    invented["evidence"] = "maintain the warehouse database by hand"
    bad = parse_model_answer(json.dumps(invented), source_text=text)
    assert bad.value == 3 and bad.pain == "" and "No verifiable evidence" in bad.reason
    invented["evidence"] = ""
    assert parse_model_answer(json.dumps(invented), source_text=text).value == 3


def test_routine_keyword_in_the_title_replaces_a_missing_quote():
    text = "Менеджер з обробки заявок. Робота з базою."
    translated = json.loads(GOOD_ANSWER)
    translated["evidence"] = "order request processing"  # the model translated instead of quoting
    answer = json.dumps(translated)
    assert parse_model_answer(answer, source_text=text, title_hit=False).value == 3
    rescued = parse_model_answer(answer, source_text=text, title_hit=True)
    assert rescued.value == 8 and rescued.pain == "order processing"  # 5 + title 2 + small business 1


@pytest.mark.parametrize("quote,text,expected", [
    ("Enter ORDERS into excel!", "you enter orders into Excel daily", True),
    ("вносити накладні в таблиці", "Обов'язки: вносити накладні в таблиці та звірка", True),
    ("you will enter orders into excel daily", "you will enter orders in excel daily", True),  # a slip in a longer quote
    ("enter orders into excel", "enter orders in excel sheets", False),  # a short quote must match closely
    ("keep the warehouse tidy", "enter orders into excel", False),
    ("", "anything", False),
])
def test_evidence_supported(quote, text, expected):
    assert evidence_supported(quote, text) is expected


# --- score cache -------------------------------------------------------------------

def test_cache_avoids_a_second_model_call_and_survives_restart(tmp_path):
    path = tmp_path / "scores.json"
    sess = _FakeSession([_FakeResp(payload={"message": {"content": GOOD_ANSWER}})])
    first = OllamaScorer(offer="x", session=sess, cache=ScoreCache(path))
    assert first.score(GOOD_VACANCY).value == 6 and sess.calls == 1

    again = OllamaScorer(offer="x", session=_FakeSession([]), cache=ScoreCache(path))  # no responses: must not call
    assert again.score(GOOD_VACANCY).value == 6 and again.cache_hits == 1


def test_cache_stores_facts_so_score_weights_can_change_without_the_model(tmp_path):
    path = tmp_path / "scores.json"
    OllamaScorer(session=_FakeSession([_FakeResp(payload={"message": {"content": GOOD_ANSWER}})]),
                 cache=ScoreCache(path)).score(GOOD_VACANCY)
    offline = OllamaScorer(session=_FakeSession([]), cache=ScoreCache(path))  # any model call would fail
    weak = offline.score(GOOD_VACANCY, rule_hits=0, title_hit=False)
    strong = offline.score(GOOD_VACANCY, rule_hits=3, title_hit=True)
    assert (weak.value, strong.value) == (6, 10)


def test_cache_key_depends_on_offer_and_model(tmp_path):
    path = tmp_path / "scores.json"
    ok = _FakeResp(payload={"message": {"content": GOOD_ANSWER}})
    OllamaScorer(offer="a", session=_FakeSession([ok]), cache=ScoreCache(path)).score(GOOD_VACANCY)
    other_offer = _FakeSession([ok])
    OllamaScorer(offer="b", session=other_offer, cache=ScoreCache(path)).score(GOOD_VACANCY)
    other_model = _FakeSession([ok])
    OllamaScorer(offer="a", model="other:7b", session=other_model, cache=ScoreCache(path)).score(GOOD_VACANCY)
    assert other_offer.calls == 1 and other_model.calls == 1


def test_corrupted_cache_file_is_ignored(tmp_path):
    path = tmp_path / "scores.json"
    path.write_text("{not json", encoding="utf-8")
    assert ScoreCache(path).get("anything") is None


# --- Ollama scorer -----------------------------------------------------------------

def test_ollama_unavailable_is_reported():
    assert OllamaScorer(session=_FakeSession([requests.ConnectionError("down")])).available() is False


def test_ollama_missing_model_is_reported():
    tags = _FakeResp(payload={"models": [{"name": "llama3:8b"}]})
    assert OllamaScorer(model="qwen2.5:3b", session=_FakeSession([tags])).available() is False


def test_ollama_retries_then_gives_none():
    bad = _FakeResp(payload={"message": {"content": "garbage"}})
    sess = _FakeSession([bad, bad])
    assert OllamaScorer(session=sess, retry_pause=0).score(_vacancy("x")) is None
    assert sess.calls == 2


def test_ollama_falls_back_to_plain_json_mode_on_400():
    ok = _FakeResp(payload={"message": {"content": GOOD_ANSWER}})
    sess = _FakeSession([_FakeResp(400), ok])
    scorer = OllamaScorer(session=sess, retry_pause=0)
    assert scorer.score(GOOD_VACANCY).value == 6
    assert isinstance(sess.requests[0]["json"]["format"], dict)
    assert sess.requests[1]["json"]["format"] == "json"


# --- OpenAI-compatible scorer -----------------------------------------------------

def test_openai_scorer_sends_bearer_token_and_parses():
    sess = _FakeSession([_chat_answer(GOOD_ANSWER)])
    scorer = OpenAICompatScorer(model="m", api_key="sk-test", base_url="https://api.example.com/v1/", session=sess)
    assert scorer.score(GOOD_VACANCY).value == 6
    assert sess.requests[0]["headers"]["Authorization"] == "Bearer sk-test"
    assert sess.requests[0]["json"]["response_format"] == {"type": "json_object"}


def test_openai_scorer_requires_key_and_model():
    assert OpenAICompatScorer(model="m", api_key="").available() is False
    assert OpenAICompatScorer(model="", api_key="k").available() is False
    assert OpenAICompatScorer(model="m", api_key="k").available() is True


def test_openai_scorer_auth_error_disables_scorer_without_more_calls():
    sess = _FakeSession([_FakeResp(401)])
    scorer = OpenAICompatScorer(model="m", api_key="bad", session=sess, retry_pause=0)
    assert scorer.score(_vacancy("x")) is None
    assert scorer.disabled and scorer.score(_vacancy("y")) is None
    assert sess.calls == 1


def test_openai_scorer_retries_without_optional_params_on_400():
    sess = _FakeSession([_FakeResp(400), _chat_answer(GOOD_ANSWER)])
    scorer = OpenAICompatScorer(model="m", api_key="k", session=sess, retry_pause=0)
    assert scorer.score(GOOD_VACANCY).value == 6
    assert "temperature" not in sess.requests[1]["json"]
    assert "response_format" not in sess.requests[1]["json"]


def test_openai_scorer_rate_limit_is_retried(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    sess = _FakeSession([_FakeResp(429, headers={"Retry-After": "1"}), _chat_answer(GOOD_ANSWER)])
    scorer = OpenAICompatScorer(model="m", api_key="k", session=sess, retry_pause=0)
    assert scorer.score(GOOD_VACANCY).value == 6


# --- Jooble source -----------------------------------------------------------------

def _jooble(responses, **kw):
    return JoobleSource("SECRET123", ["k"], session=_FakeSession(responses), pause=0, **kw)


def test_jooble_requires_key():
    with pytest.raises(SourceFatalError):
        JoobleSource("", ["k"])


def test_jooble_parses_and_strips_html(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    job = {"title": "Оператор", "company": "<b>Фірма</b>", "snippet": "a &amp; b", "link": "u", "location": "Київ"}
    src = _jooble([_FakeResp(payload={"jobs": [job]}), _FakeResp(payload={"jobs": []})], pages=2)
    vacancies = list(src.fetch())
    assert len(vacancies) == 1 and vacancies[0].company == "Фірма" and vacancies[0].snippet == "a & b"


def test_jooble_retries_on_5xx_and_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    ok = _FakeResp(payload={"jobs": [{"title": "T", "company": "C"}]})
    src = _jooble([_FakeResp(500), _FakeResp(429, headers={"Retry-After": "1"}), ok, _FakeResp(payload={"jobs": []})])
    assert len(list(src.fetch())) == 1


def test_jooble_bad_key_is_fatal_and_key_is_not_leaked():
    with pytest.raises(SourceFatalError) as exc:
        list(_jooble([_FakeResp(403)]).fetch())
    assert "SECRET123" not in str(exc.value)


def test_jooble_respects_request_budget(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    page = _FakeResp(payload={"jobs": [{"title": "T", "company": "C"}]})
    src = _jooble([page] * 10, pages=10, max_requests=3)
    list(src.fetch())
    assert src.requests_made == 3


def test_jooble_network_errors_do_not_crash(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert list(_jooble([requests.Timeout()] * 3).fetch()) == []


# --- robots.txt ---------------------------------------------------------------------

def test_robots_wildcards_match_real_workua_rules():
    rules = RobotsRules.parse(WORKUA_ROBOTS, "leadfinder")
    assert rules.allowed("/jobs/8309337/")
    assert rules.allowed("/jobs-remote-data+operator/")
    assert rules.allowed("/jobs-remote-data+operator/?page=2")
    assert not rules.allowed("/jobs-kyiv-/")                       # /jobs-*-/
    assert not rules.allowed("/jobs-remote-data+operator/?salaryfrom=5000")  # /*/?*salaryfrom=
    assert not rules.allowed("/api/v1/jobs/123/phone-click/")
    assert not rules.allowed("/employer/my/jobs/")
    assert rules.crawl_delay is None  # the 2 s delay is only declared for ClaudeBot


def test_robots_picks_the_group_of_a_named_agent():
    rules = RobotsRules.parse(WORKUA_ROBOTS, "ClaudeBot/1.0")
    assert rules.crawl_delay == 2.0
    assert not RobotsRules.parse("User-agent: *\nDisallow: /", "x").allowed("/anything")
    assert RobotsRules.parse("User-agent: *\nDisallow:", "x").allowed("/anything")


def test_robots_longest_rule_wins_and_allow_beats_tie():
    rules = RobotsRules.parse("User-agent: *\nDisallow: /a/\nAllow: /a/b/\nAllow: /c\nDisallow: /c", "x")
    assert rules.allowed("/a/b/page") and not rules.allowed("/a/other") and rules.allowed("/c")


def test_robots_policy_fails_closed_on_server_error_and_open_on_404():
    server_error = RobotsPolicy(_MapSession({"https://a.example/robots.txt": _FakeResp(503)}))
    assert not server_error.allowed("https://a.example/jobs/1/")
    no_file = RobotsPolicy(_MapSession({}))
    assert no_file.allowed("https://b.example/jobs/1/")
    broken = RobotsPolicy(_MapSession({"https://c.example/robots.txt": requests.ConnectionError("x")}))
    assert not broken.allowed("https://c.example/jobs/1/")


# --- job board crawler -----------------------------------------------------------------

def test_parse_job_posting_reads_json_ld():
    v = parse_job_posting(_jsonld_page(), "https://x/jobs/1/", "work.ua")
    assert v.title == "Order manager" and v.company == "Rosa LLC"
    assert v.location == "Dnipro, Dnipropetrovsk" and v.salary == "20000-25000 UAH"
    assert v.snippet == "Enter orders into Excel & send reports" and v.posted == "2026-12-01"


@pytest.mark.parametrize("html", ["", "<html></html>", '<script type="application/ld+json">{broken</script>',
                                  '<script type="application/ld+json">{"@type": "Organization"}</script>'])
def test_parse_job_posting_without_usable_data(html):
    assert parse_job_posting(html, "u", "s") is None


def _workua_pages(robots_text="", list_html=None, **overrides):
    base = "https://www.work.ua"
    list_html = list_html or '<a href="/jobs/101/">a</a><a href="/jobs/102/">b</a><a href="/jobs/101/">dup</a>'
    pages = {
        f"{base}/robots.txt": _FakeResp(200, text=robots_text) if robots_text else _FakeResp(404),
        f"{base}/jobs-data+entry/": _FakeResp(200, text=list_html),
        f"{base}/jobs/101/": _FakeResp(200, text=_jsonld_page("Operator A", "Firm A")),
        f"{base}/jobs/102/": _FakeResp(200, text=_jsonld_page("Operator B", "Firm B")),
    }
    pages.update(overrides)
    return pages


def _workua(pages, **kw):
    session = _MapSession(pages)
    source = make_workua(["data entry"], pages=kw.pop("pages", 1), max_requests=kw.pop("max_requests", 20), delay=0, session=session)
    return source, session


def test_workua_crawler_collects_vacancies_from_list_and_detail_pages():
    source, session = _workua(_workua_pages())
    vacancies = list(source.fetch())
    assert [(v.title, v.company, v.source) for v in vacancies] == [("Operator A", "Firm A", "work.ua"),
                                                                    ("Operator B", "Firm B", "work.ua")]
    assert session.urls.count("https://www.work.ua/jobs/101/") == 1  # duplicate link fetched once
    assert source.session.headers["User-Agent"].startswith("leadfinder")


def test_workua_crawler_respects_robots_txt():
    robots = "User-agent: *\nDisallow: /jobs/102/"
    source, session = _workua(_workua_pages(robots))
    assert [v.company for v in source.fetch()] == ["Firm A"]
    assert "https://www.work.ua/jobs/102/" not in session.urls and source.robots_skipped == 1


def test_workua_crawler_skips_the_site_when_robots_txt_is_unreachable():
    source, session = _workua(_workua_pages(**{"https://www.work.ua/robots.txt": requests.ConnectionError("x")}))
    with pytest.raises(SourceFatalError) as exc:
        list(source.fetch())
    assert "robots.txt is unreachable" in str(exc.value)
    assert session.urls == ["https://www.work.ua/robots.txt"]  # nothing else was requested


def test_workua_crawler_stops_when_the_site_blocks_us():
    source, _ = _workua(_workua_pages(**{"https://www.work.ua/jobs-data+entry/": _FakeResp(403)}))
    with pytest.raises(SourceFatalError) as exc:
        list(source.fetch())
    assert "refused automated access" in str(exc.value)


def test_workua_crawler_respects_request_budget():
    source, _ = _workua(_workua_pages(), max_requests=2)
    list(source.fetch())
    assert source.requests_made == 2


def test_workua_crawler_counts_pages_without_structured_data():
    source, _ = _workua(_workua_pages(**{"https://www.work.ua/jobs/102/": _FakeResp(200, text="<html>no data</html>")}))
    assert len(list(source.fetch())) == 1 and source.parse_failures == 1


def test_workua_crawler_handles_list_page_without_links(caplog):
    source, _ = _workua(_workua_pages(list_html="<html>rendered by javascript</html>"))
    assert list(source.fetch()) == []
    assert "no vacancy links" in caplog.text


# --- file source, pipeline, sample generation ------------------------------------------

def test_file_source_missing_file():
    with pytest.raises(SourceFatalError):
        list(FileSource("does-not-exist.json").fetch())


def test_pipeline_on_sample_without_llm():
    result = run_pipeline([FileSource(SAMPLE)], ICP, scorer=None)
    names = [l.company for l in result.leads]
    s = result.stats
    assert s["fetched"] == 15 and s["duplicate_links"] == 1
    assert not any("агенція" in n.lower() or "BPO" in n or "Транс" in n or "Софт" in n for n in names)
    zelenyi = [l for l in result.leads if "зелений" in l.company.lower()]
    assert len(zelenyi) == 1 and len(zelenyi[0].vacancies) == 2  # link duplicate dropped, name variants merged
    assert all(l.scored_by == "rules" for l in result.leads)
    assert set(s["timings"]) == {"collect", "score", "total"} and s["per_source"]["file"]["vacancies"] == 15


class _StubScorer:
    def available(self):
        return True

    def score(self, vacancy, rule_hits=0, title_hit=False):
        return Score(9, "stub reason", "stub pain", "llm")


def test_pipeline_uses_model_scores_and_respects_max_llm():
    events = []
    result = run_pipeline([FileSource(SAMPLE)], ICP, scorer=_StubScorer(), max_llm=2,
                          progress=lambda event, **data: events.append(event))
    assert result.stats["scored_by_llm"] == 2 and result.stats["scored_by_rules"] > 0
    assert events[0] == "source_start" and "source_done" in events and events.count("score_progress") == 2


def test_pipeline_empty_source(tmp_path):
    p = tmp_path / "empty.json"
    p.write_text("[]", encoding="utf-8")
    result = run_pipeline([FileSource(p)], ICP, scorer=None)
    assert result.leads == [] and result.stats["fetched"] == 0 and result.fatal_error == ""


def test_pipeline_falls_back_when_ollama_is_down():
    scorer = OllamaScorer(session=_FakeSession([requests.ConnectionError("down")]))
    result = run_pipeline([FileSource(SAMPLE)], ICP, scorer=scorer)
    assert result.leads and all(l.scored_by == "rules" for l in result.leads)


class _Broken:
    name = "broken"

    def fetch(self):
        yield Vacancy(source="b", title="Оператор пк", company="Фірма", link="l1")
        raise SourceFatalError("key rejected")


class _Blocked:
    name = "blocked"

    def fetch(self):
        raise SourceFatalError("site refused access")
        yield  # pragma: no cover


def test_pipeline_keeps_partial_results_on_fatal_error():
    result = run_pipeline([_Broken()], ICP, scorer=None)
    assert result.stats["fetched"] == 1 and result.fatal_error == ""  # something was collected
    assert "key rejected" in result.stats["per_source"]["broken"]["error"]


def test_pipeline_continues_with_other_sources_when_one_is_blocked():
    result = run_pipeline([_Blocked(), FileSource(SAMPLE)], ICP, scorer=None)
    assert result.stats["fetched"] == 15 and result.leads
    assert result.stats["per_source"]["blocked"]["error"] == "site refused access"


def test_pipeline_reports_fatal_error_only_when_nothing_was_collected():
    result = run_pipeline([_Blocked()], ICP, scorer=None)
    assert result.fatal_error == "blocked: site refused access"


def _raw_vacancies(n_good=12, n_bad=12):
    raw = [{"source": "jooble", "title": f"Менеджер з обробки замовлень {i}", "company": f"Фірма {i}",
            "snippet": "обробка замовлень в Excel " * 40, "link": f"g{i}"} for i in range(n_good)]
    raw += [{"source": "jooble", "title": f"Водій {i}", "company": f"Транс {i}", "snippet": "", "link": f"b{i}"}
            for i in range(n_bad)]
    raw.append({"source": "jooble", "title": "Менеджер з обробки замовлень", "company": "ФОП Іваненко І.І.",
                "snippet": "обробка замовлень", "link": "fop"})
    return raw


def test_pick_sample_is_small_deterministic_and_skips_sole_proprietors():
    raw = _raw_vacancies()
    a = pick_sample(raw, ICP, size=10)
    assert a == pick_sample(raw, ICP, size=10)
    assert len(a) == 10 and not any("ФОП" in v["company"] for v in a)
    assert all(len(v["snippet"]) <= 600 for v in a)
    kept = pick_sample(raw, ICP, size=40, keep_sole_proprietors=True)
    assert any("ФОП" in v["company"] for v in kept)


def test_is_sole_proprietor():
    assert is_sole_proprietor("ФОП Іваненко") and is_sole_proprietor("Сочинський Р.В., ФОП")
    assert not is_sole_proprietor("ТОВ Зелений дім") and not is_sole_proprietor("Fopstar Ltd")


def test_make_sample_cli_round_trip(tmp_path):
    raw_path, out_path = tmp_path / "raw.json", tmp_path / "sample.json"
    raw_path.write_text(json.dumps(_raw_vacancies()), encoding="utf-8")
    assert make_sample_main(["--raw", str(raw_path), "--out", str(out_path), "--size", "8"]) == 0
    assert len(list(FileSource(out_path).fetch())) == 8
    assert make_sample_main(["--raw", str(tmp_path / "missing.json")]) == 2


# --- CLI ----------------------------------------------------------------------------

def test_cli_lists_profiles(capsys):
    assert main(["--profiles"]) == 0
    assert "default" in capsys.readouterr().out


def test_cli_demo_run_writes_files_and_prints_timings(tmp_path, capsys):
    code = main(["--sources", "file", "--input", str(SAMPLE), "--no-llm", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0 and (tmp_path / "leads.csv").is_file() and (tmp_path / "leads.json").is_file()
    assert "Time: collecting" in out and "Top leads" in out and "Profile: default" in out


def test_cli_writes_all_scored_companies_with_pass_flag(tmp_path):
    import csv
    main(["--sources", "file", "--input", str(SAMPLE), "--no-llm", "--min-score", "9", "--out", str(tmp_path)])
    with (tmp_path / "all_companies.csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    with (tmp_path / "leads.csv").open(encoding="utf-8-sig") as fh:
        kept = list(csv.DictReader(fh))
    assert len(rows) > len(kept) and {r["passed"] for r in rows} == {"yes", "no"}
    assert sum(r["passed"] == "yes" for r in rows) == len(kept)


def test_cli_empty_run_does_not_overwrite_previous_results(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "raw_vacancies.json").write_text('[{"title": "keep me"}]', encoding="utf-8")
    (out / "leads.csv").write_text("previous", encoding="utf-8")
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    assert main(["--sources", "file", "--input", str(empty), "--no-llm", "--out", str(out)]) == 0
    assert (out / "leads.csv").read_text(encoding="utf-8") == "previous"
    assert "keep me" in (out / "raw_vacancies.json").read_text(encoding="utf-8")
    assert "Nothing saved" in capsys.readouterr().out


def test_cli_keywords_and_offer_override_the_profile(tmp_path, capsys):
    main(["--sources", "file", "--input", str(SAMPLE), "--no-llm", "--out", str(tmp_path),
          "--keywords", "alpha, beta", "--offer", "my custom offer"])
    out = capsys.readouterr().out
    assert "Looking for: alpha, beta" in out and "Offer: my custom offer" in out


def test_cli_unknown_source_and_profile_exit_with_error(tmp_path):
    assert main(["--sources", "nope", "--out", str(tmp_path)]) == 2
    assert main(["--profile", "does-not-exist", "--out", str(tmp_path)]) == 2


def test_cli_missing_jooble_key_exits_with_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # so that no .env from the project is picked up
    monkeypatch.delenv("JOOBLE_API_KEY", raising=False)
    assert main(["--sources", "jooble", "--out", str(tmp_path / "o")]) == 2


def test_cli_openai_provider_without_key_exits_with_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(["--sources", "file", "--input", str(SAMPLE), "--provider", "openai", "--model", "m",
                 "--out", str(tmp_path / "o")])
    assert code == 2


def test_openai_error_message_has_status_and_no_key(monkeypatch):
    import requests
    from leadfinder.scorer import OpenAICompatScorer

    class Resp:
        status_code = 503
        ok = False
        headers = {}
        text = ""

        def json(self):
            return [{"error": {"message": "The model is overloaded."}}]

    scorer = OpenAICompatScorer(offer="x", model="m", api_key="SECRET123", base_url="https://api.example.test/v1")
    monkeypatch.setattr(scorer, "_post", lambda payload: Resp())
    try:
        scorer._request([{"role": "user", "content": "hi"}])
    except requests.HTTPError as exc:
        assert "503" in str(exc) and "overloaded" in str(exc) and "SECRET123" not in str(exc)
    else:
        raise AssertionError("expected HTTPError")


def test_scorer_gives_up_after_repeated_failures():
    from leadfinder.scorer import BaseScorer
    from leadfinder.models import Vacancy
    import requests

    class Broken(BaseScorer):
        calls = 0

        def _request(self, messages):
            Broken.calls += 1
            raise requests.HTTPError("HTTP 429 rate limited: quota")

    scorer = Broken(offer="x", retry_pause=0)
    for i in range(8):
        scorer.score(Vacancy("t", f"Title {i}", f"Co {i}", "", "text", "l"), attempts=1)
    assert scorer.disabled
    assert Broken.calls == scorer.max_failures


def test_scrub_contacts_removes_personal_contacts_but_keeps_salaries():
    from leadfinder.textutil import scrub_contacts

    text = ("Пишіть у telegram @olenavigarework або +38 (067) 123-45-67, 0501234567, "
            "mail a.b@example.com, https://t.me/some_bot/x?y=1 . Зарплата 20 000 - 25 000 грн, $1000-1300")
    out = scrub_contacts(text)
    for leaked in ("olenavigarework", "123-45-67", "0501234567", "example.com", "t.me", "https"):
        assert leaked not in out
    assert "20 000 - 25 000" in out and "$1000-1300" in out


def test_make_sample_scrubs_contacts_from_snippets():
    from leadfinder.make_sample import pick_sample
    from leadfinder.config import find_profile, load_icp

    icp = load_icp(find_profile("default"))
    raw = [{"source": "jooble", "title": "Оператор введення даних", "company": "Фірма 1", "location": "Київ",
            "snippet": "Внесення даних вручну в Excel. Пишіть @someone_private або 0671234567", "link": "l1"}]
    sample = pick_sample(raw, icp, size=1)
    assert "someone_private" not in sample[0]["snippet"] and "0671234567" not in sample[0]["snippet"]
