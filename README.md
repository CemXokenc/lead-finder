# lead-finder

Find potential clients by the manual routine hidden in their job postings.

## Idea

**What we sell:** custom scripts, bots and integrations that automate manual routine in small and medium businesses.
**What a lead is:** a company that hires someone for manual back-office work (order and request processing, data entry, Excel reports). Such a vacancy is a direct signal of a pain we can solve.
The vacancy is not the goal, it is a *hint*: we are not looking for a job, we are looking for companies that need automation.

## Choosing who to look for

The target customer is defined by a **search profile**, a small JSON file in `profiles/`:

| Field | Meaning |
|---|---|
| `seller_offer` | what you sell, in a sentence (the model judges leads against it) |
| `search.keywords` | vacancy phrases to search for |
| `positive_signals` | text fragments that hint at manual routine (prefilter) |
| `negative_title_signals`, `negative_company_signals`, `exclude_locations` | what to throw away |
| `min_score` | minimum lead score, 1-10 |

```bash
python -m leadfinder --profiles                              # list profiles
python -m leadfinder --profile clinic-booking                # another niche, same code
python -m leadfinder --keywords "менеджер інтернет-магазину, data entry" \
                     --offer "order processing automation"   # ad-hoc, no file editing
```

Command-line options override the profile. Vacancies on Ukrainian boards are written in Ukrainian, so keywords and signals contain Ukrainian stems; the rest of the project is English.

## How it works

```
Jooble API ───┐
Work.ua ──────┼─> collect ─> rule prefilter ─> LLM scoring ─> merge by company ─> threshold ─> CSV + JSON
Robota.ua ────┤                                    └ no model available: rule-based scoring
JSON file ────┘
```

1. **Collect.** By default only Jooble runs; add other sources with `--sources jooble,workua,robota`. Sources run one after another and a failing source never stops the others.
   - *Jooble*: the official API (Jooble's robots.txt disallows crawling its vacancy pages, the API exists for automated access).
   - *Work.ua, Robota.ua*: a polite crawler. It reads the schema.org `JobPosting` JSON-LD that vacancy pages publish for search engines, so it does not depend on page layout or CSS selectors. Before every request it checks the site's `robots.txt` (with wildcard support), waits between requests (2 s by default), identifies itself honestly, never uses filter parameters or phone endpoints, and stops if the site refuses access.
   - *File*: a JSON file with vacancies, for the offline demo and tests.
2. **Prefilter.** Cheap rules drop obvious junk before any model call: no company name, irrelevant roles, recruiting/outsourcing agencies, other countries, no manual-routine signal.
3. **Score.** The model does not invent a number. It answers simple questions (is there manual routine work? how big is the business? is the employer an intermediary?) and the score is computed in code from the answers and from code-checked signals (`compute_score` in `leadfinder/scorer.py`): the base is 5 for a verified manual-routine vacancy, +2 when the job title itself names routine work, +1/+2 for several routine keywords in the text, +1 for a small or medium business, -3 for a large one; intermediaries score 2. The result is a graded list instead of everyone getting the same number.
   - The model must **quote** the phrase of the vacancy that shows the routine, and the code checks that the quote really is in the text. A claim with neither a verified quote nor a routine keyword in the title does not count.
   - The model's answers (not the scores) are cached in `.leadfinder-cache/`, so repeated runs and demos are instant and the score weights can be tuned without calling the model again (`--no-cache` to disable).
4. **Merge.** One company = one lead. "ТОВ «Зелений дім»" and "Зелений дім" are merged, duplicates by link and by website too. The strongest justification is kept.
5. **Output.** `output/leads.csv` (Excel/Sheets-friendly), `output/leads.json` (with run statistics and timings), `output/all_companies.csv` (every scored company with its reason and a `passed` flag, to see why a company is missing from the result) and `output/raw_vacancies.json` (everything collected).

## Setup

Python 3.10+ is required.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # add requirements-dev.txt to run the tests
cp .env.example .env                                    # then fill in JOOBLE_API_KEY (.env is git-ignored)
```

### Choosing the scoring model

| Provider | When to use | Setup |
|---|---|---|
| `ollama` (default) | free, fully local | `ollama serve`, `ollama pull qwen2.5:3b` |
| `openai` | better quality, any OpenAI-compatible API | set `OPENAI_API_KEY`, `OPENAI_MODEL` and, for non-OpenAI services, `OPENAI_BASE_URL` in `.env` |

Example `.env` for the free tier of Google Gemini (its OpenAI-compatible endpoint):

```
LLM_PROVIDER=openai
OPENAI_API_KEY=<key from Google AI Studio>
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_MODEL=gemini-3.5-flash-lite
LLM_MIN_INTERVAL=6
```

Model names change: list the ones your key can use with
`GET <OPENAI_BASE_URL>/models` (send the key as a Bearer token). Free tiers have per-model quotas and a busy model can answer HTTP 503, so for rate-limited free tiers add `LLM_MIN_INTERVAL=<seconds>` to `.env` (or pass `--llm-interval`). The cache is kept per model.

## Run

```bash
python -m leadfinder                                    # profile "default", Jooble, local model
python -m leadfinder --sources jooble,workua,robota     # also try the job boards (often blocked as bots)
python -m leadfinder --max-requests 3                  # quick check with a tiny request budget
python -m leadfinder --provider openai                  # score with an OpenAI-compatible API
python -m leadfinder --help
```

The run prints how long each source and each stage took.

### Fast demo and example output

A real search takes minutes (the crawler waits between requests, a hosted model has rate limits). For presentations the repository contains a small sample built from a real run:

```bash
python -m leadfinder --sources file                 # demo run on data/sample_vacancies.json
python -m leadfinder --sources file --min-score 7   # same data, stricter threshold
```

The first run with a model calls it for every vacancy that passes the prefilter; later runs read the answers from the cache and take seconds. To rebuild the sample from your own run:

```bash
python -m leadfinder                      # one real run; saves output/raw_vacancies.json
python -m leadfinder.make_sample          # picks ~30 vacancies into data/sample_vacancies.json
```

The sample mixes vacancies that pass the filter with some that do not. It leaves out sole proprietors (ФОП), whose names are personal data of private individuals, and removes links, e-mails, @handles and phone numbers from the vacancy texts.

`examples/` holds the result of the demo run above, scored with Gemini (`gemini-3.5-flash-lite`): `leads.csv` (the leads), `all_companies.csv` (every scored company with the reason and a `passed` flag) and `leads.json` (the same with run statistics).

Tests: `pip install -r requirements-dev.txt && python -m pytest -q`

## Model comparison (one real run)

The same vacancies from Jooble (about 50 reach the model), same scoring code. The Gemini run used the final profile, which has two small keyword additions made after the first comparison:

| | Local `qwen2.5:3b` | Gemini (`gemini-3.5-flash-lite`) |
|---|---|---|
| Scoring time | about 9 min | about 3.5 min (36 model calls, 6 s apart; the rest came from the cache) |
| Scores of the leads | all 7 (4 leads) | 9, 8, 7, 6 (4 leads, final profile) |
| Sales roles ("Менеджер по продажам") | passed as leads | scored 3, rejected |

This is one sample, not a benchmark: it shows why the model is a pluggable provider and why scores are computed in code from the model's yes/no answers.

## Edge cases

| Situation | Behaviour |
|---|---|
| Nothing is collected (empty or failed run) | A hint is printed and existing output files are left untouched, so a failed run never overwrites a good result |
| A source fails or blocks us (HTTP 401/403/429) | That source is reported and skipped, the others continue, collected data is kept |
| `robots.txt` disallows a URL | The URL is never requested; skipped URLs are counted |
| `robots.txt` unreachable or HTTP 5xx | The site is skipped to be safe |
| Vacancy page without structured data | Counted and reported (the site layout may have changed) |
| Network error / HTTP 5xx / 429 | Up to 3 attempts with backoff, `Retry-After` is honoured |
| Invalid Jooble key | Clear error without the key in the text |
| Jooble daily quota (100 requests) | Own request budget per source (`--max-requests`), stops gracefully |
| Duplicates | By link (before scoring) and by company/website (after) |
| Ollama is down or the model is missing | Note, rule-based scoring, `scored_by = rules` column |
| Model returns garbage | 2 attempts, then rule-based scoring for that vacancy |
| LLM API is overloaded or out of quota (HTTP 503/429) | The status and the API's message are shown; after 5 failed vacancies in a row the scorer stops and rules take over, so a run never hangs for minutes |
| LLM API rejects the key | Scorer is disabled for the rest of the run, rules take over |
| Old Ollama without JSON-schema support | Automatic fallback to plain JSON mode |
| Vacancy without a company name | Skipped and counted in the statistics |

## Design notes and limitations

- **No Scrapy or BeautifulSoup.** The crawler needs only `requests`: a few dozen pages with a polite delay do not justify a crawling framework, and JSON-LD needs no HTML parser. Scrapy would be the natural choice at larger scale (built-in throttling, retries, pipelines).
- Robota.ua renders much of its site with JavaScript; if its list pages contain no vacancy links the crawler says so and moves on. Its own API would be the next step.
- Jooble returns only a short snippet of each vacancy, so the model judges from limited text. Vacancy pages from the job boards carry the full text.
- A local 3B model on a CPU needs roughly 5-7 seconds per vacancy (about 6 minutes for 57 vacancies on a typical laptop). Use `--max-llm` to cap it, the score cache for repeated runs, or a hosted model through the `openai` provider.
- A 3B local model is weak at judging intent: in one real run it gave the same score to sales roles and to a real "1C operator" vacancy. A hosted model separated them (see below). The weights in `compute_score` and `min_score` were tuned by hand on a single sample of about 50 vacancies; the next step is a small labelled set (20-30 vacancies) to calibrate them properly.
- Only company-level data is collected, no personal contacts. Sole proprietors appear under their own names in vacancies, so handle the output as business data.
- Job boards Work.ua and Robota.ua answered HTTP 403 to the crawler in testing, so they are opt-in. The crawler does not try to bypass bot protection.
- Respect each site's terms of use in addition to robots.txt, and keep the request budgets low.

## Project layout

```
profiles/                search profiles (who to look for)
leadfinder/sources/      jooble.py, job_board.py (generic crawler), boards.py (Work.ua, Robota.ua), file_source.py
leadfinder/robots.py     robots.txt rules with wildcards
leadfinder/prefilter.py  rule-based rejection
leadfinder/scorer.py     LLM providers, score computation, rule-based fallback
leadfinder/dedupe.py     merging vacancies into leads
leadfinder/pipeline.py   orchestration, statistics, timings
leadfinder/export.py     CSV and JSON output
leadfinder/make_sample.py  builds a small demo dataset from a real run
leadfinder/cache.py      on-disk cache of the model's answers
tests/                   100+ offline tests covering edge cases
```
