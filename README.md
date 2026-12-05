# Grounded Air-Quality Agent (Singapore)

Ask *"Is it safe to jog at East Coast Park now?"* and get a short report on current PSI, PM2.5, temperature and forecast for that place, plus a recommendation on outdoor activity.

The weather is just the use case. The project is a small, readable example of how I build LLM agents:

> **The LLM handles language. Plain code handles facts. Every output is checked before it is returned, and anything uncertain fails closed.**

Written by hand, with no agent framework, on Azure OpenAI and Singapore government APIs: **OneMap** for geocoding, and **NEA via data.gov.sg** for real-time PSI, PM2.5, temperature and 2-hour forecasts.

---

## Example

A real run on 18 Oct 2026, a haze day:

```
>>> answer("What is the status like in tampines")

Last updated: 2026-10-18T16:30:35+08:00 for TAMPINES 9 BUILDING (east region)
PSI (24-hr): 150 (unhealthy)
PM 2.5 (hourly): 70 (elevated)
Temperature: 30.2°C (1.3°C lower than island average)
Forecast (4.30 pm to 6.30 pm, Tampines): Partly Cloudy (Day)
Recommendation: Reduce prolonged or strenuous outdoor activity. Caveat: 24-hr PSI is still unhealthy, so check again before heading out.
```

---

## How it works

```
qns ─► answer(qns)
        │
        ├─ 1. resolve_place(qns)        "Where do you mean?"         2 LLM + 1 API call
        │     ├─ 1a extractor   [LLM]   qns        → "Tampines"  (or NONE → refuse)
        │     ├─ 1b geocode     [API]   "Tampines" → 5 candidates
        │     ├─ 1c picker      [LLM]   candidates → "0"
        │     └─ 1d guardrail   [code]  "0" → p (+ nearest_region → "east")
        │
        ├─ 2. verify_place(qns, p)      "Did we get it right?"       1 LLM call
        │     └─ YES → continue  |  NO → return "I'm not sure..." ■
        │
        ├─ 3. gather(p)                 "What's it like there?"      4 API calls, no LLM
        │     └─ fetches + bands + recommend() → facts
        │
        └─ 4. write_checked_report(facts) "Tell the user"            1+ LLM calls
              └─ loop: write_report [LLM] → check_report [code] → pass / retry / raise
```

| Step | Decided by | Why |
|---|---|---|
| Extract the place name | LLM, then **code check** | Understanding free text suits an LLM; code refuses if no specific place was named |
| Find candidate locations | OneMap API | The map is the source of truth for locations, not the model |
| Pick a candidate | LLM, then **code check** | The model replies in JSON with a reason and an index; malformed JSON or an out-of-range index is rejected |
| Verify the pick | A separate LLM call | Independent second check by address; on NO, the agent says "I'm not sure" instead of guessing |
| Readings, bands, recommendation | **Code only** | NEA thresholds are deterministic; the LLM never touches the numbers |
| Write the report | LLM | Turns facts into readable text |
| Check the report | **Code only** | Every number, band, forecast and recommendation is matched against the facts, line by line |

## Design principles

1. **LLM for language, code for facts.** Readings come from the APIs. PSI/PM2.5 bands and the recommendation come from `recommend()`, a deterministic rule where the highest risk wins. The LLM only writes the text around them.
2. **Verify before acting.** The location is checked twice, by a code guardrail on the picker and then by an independent LLM verification, before any data is fetched.
3. **Fail closed.** No place, no match, or a failed verification stops the run. The agent never fills in a plausible-looking answer.
4. **Bounded retries everywhere.** Report rewrites (max 3 drafts, with the model shown its own draft and the specific problems), OneMap token refresh (once), and HTTP 429 backoff (max 3 attempts) all have hard limits. Then the agent raises an error, and `ReportCheckError` keeps the last draft for debugging.
5. **Config, not magic numbers.** API URLs, region centres, NEA bands, timeouts and retry limits live in `config.yaml`. Secrets live in `.env`.

---

## Failures I hit, and the guardrail each became

| # | Failure | Root cause | Permanent guardrail |
|---|---|---|---|
| 1 | **"NTU" resolved to NTUC** | OneMap returns candidates with similar names, and the picker accepted one that shared letters but was a different place | The picker prompt defines a match as *the place itself or a location inside it* and rejects similar names. `verify_place()` checks again independently and refuses on NO |
| 2 | **Geocoding broke overnight with HTTP 401** | OneMap started requiring authentication on its search endpoint | Token login from `.env` credentials, cached per session, refreshed **once** on 401, then fail |
| 3 | **"What's the weather like?" produced a location** (Singapore Chinese Girls' School) | With no place in the question, the extractor returned a generic term, and OneMap matched it to a school | The extractor must reply `NONE` when there's no specific place, and **code** refuses on `NONE` or "Singapore", so it doesn't rely on the model behaving |
| 4 | **"NTU" resolved to an NTU-affiliated building away from the main campus**, in the wrong PSI region | OneMap's result order had changed since the agent was built. The picker matched on the name, not the address | The picker and verifier judge by **address, not name**, and the eval keeps two NTU regression cases |
| 5 | **Intermittent failures in batch runs** | HTTP 429 rate limiting from repeated API calls | Exponential backoff on 429 (1s, 2s, 4s, max 3 attempts), and a pause between eval cases |

Failures 2 and 4 are **upstream changes, not model errors**: the agent's code didn't change, but its behaviour did. The eval set exists so that this kind of drift gets caught.

## Edge cases the report checker handles

- **Numbers inside other numbers:** `has_number()` matches whole numbers only, so a PSI of `21` isn't "found" inside `218`.
- **Digits in labels:** only the text *after* each label is checked, so the `24` in `PSI (24-hr)` can't count as a reading.
- **Swapped values:** each value is checked on its own line, so swapping the PSI and PM2.5 numbers is caught.
- **Nested band names:** bands are matched with brackets, so `(unhealthy)` doesn't match inside `(very unhealthy)`.
- **Template drift:** an `assert` fails at startup if a template line is renamed without updating the checker.

An injected-error test (PSI replaced with 999) confirms that the checker catches it:

```
>>> check_report(bad, facts)
['PSI line should show 154']
```

---

## Evaluation

`eval_cases.yaml` holds 16 labelled questions: clear places in every region, name-alike traps (NTU vs NTUC), places near region boundaries, places outside Singapore, nonsense, and a question with no place. Each case states what *should* happen:

```yaml
- qns: "How's the air quality at NTU?"
  expect: report               # report | refuse
  region: west                 # PSI region the report should use
  name_must_not_contain: "NTUC" # name-alike trap
```

### How the eval works

The last cell of `main.ipynb` runs every question through the same four steps as `answer()`, but records what happened at each one instead of stopping at the first problem. Each run ends in one of four outcomes:

| Outcome | Meaning |
|---|---|
| `report` | Passed every step and produced a checked report |
| `refuse` | Failed closed: no place found, no candidate matched, or the verifier said NO |
| `check_failed` | The writer couldn't pass `check_report()` within `max_tries` |
| `error` | Any other exception (HTTP 401/429, network). Recorded rather than hidden |

A case passes if the outcome matches `expect`, the region is right (for `report` cases), and the resolved name doesn't contain the trap text. To count report drafts without changing the pipeline, the cell temporarily wraps `write_report` with a counter and restores it afterwards.

### Results

| Metric | Baseline (5 Dec 2026) | After guardrails 3–5 |
|---|---|---|
| Outcome accuracy (report vs. correctly refused) | 9 / 16 | 16 / 16 |
| Region accuracy (cases expected to report) | 7 / 12 | 8 / 12 |
| Report passed the checker on first draft | 6 / 6 | 12 / 12 |

The baseline run is what surfaced failures 3, 4 and 5.

**How to read these numbers**
- **Outcome failures.** All 7 baseline outcome failures ended in an exception (`error`), not in a wrong report. Two of them had already resolved to the wrong place before failing: "What's the weather like?" (failure 3) and the NTU cases (failure 4).
- **Region failures.** All 5 wrong regions were mapped to `south`. Two are the NTU cases (failure 4, a real agent error). The other three, NUS, Clementi and Orchard Road, sit near region boundaries, where the coarse `nearest_region()` mapping is known to be weak (see *Not production-ready yet*). They are kept in the score on purpose: NEA doesn't publish region boundaries, so the labels are my best judgement, but leaving out the cases the agent gets wrong would flatter the number.
- **First-draft pass.** The report writer passed on the first draft in every eval run, so the rewrite loop has not been needed in practice. It is covered by the injected-error test above.

---

## Monitoring

Every LLM call is labelled by step (`extractor`, `picker`, `verifier`, `writer`) and recorded in `llm_log` with its prompt, reply and token counts. `show_context("picker")` prints exactly what one step saw and answered, which is how failures 1, 3 and 4 were diagnosed. Errors are raised with context (`ReportCheckError` carries the problems found and the last draft), never swallowed.

## Not production-ready yet

- **Coarse region mapping.** `nearest_region()` uses straight-line distance to five region centres. A better approach is a planning-area → PSI-region table, using OneMap's planning-area lookup.
- **Missing readings stop the run.** A failed API call fails the whole report. Production would return a partial report that clearly marks the missing reading.
- **Logs live in memory.** `llm_log` is cleared with the kernel; there is no persistent trace, dashboard or alerting.
- **Small eval.** 16 cases is a regression test, not a benchmark.
- **Notebook, not a service.** The logic lives in `main.ipynb`.

---

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env    # fill in Azure OpenAI and OneMap values
jupyter notebook main.ipynb
```

The same pipeline is also ported to a Google ADK graph workflow:

```bash
python -m psi_adk.run "What is the status like in tampines"   # terminal, prints every step
adk web                                                        # browser UI, pick psi_adk
```

`.env` needs:
- `AZURE_OPENAI_API_BASE`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_CHAT_DEPLOYMENT_NAME`, and optionally `AZURE_OPENAI_API_VERSION`
- `ONEMAP_EMAIL` and `ONEMAP_PASSWORD`, from a free account at onemap.gov.sg

## Files

| File | What it is |
|---|---|
| `main.ipynb` | The agent: tools, place resolution, report writing and checking, and the eval cell |
| `psi_adk/` | The same pipeline as a Google ADK `Workflow`: each LLM call is a node, guardrails are function nodes, and the retry loop is a route back to the writer |
| `config.yaml` | API URLs, region centres, NEA bands, timeouts, retry limits |
| `eval_cases.yaml` | Labelled test questions |
| `requirements.txt` | Direct dependencies only |
| `.env.example` | The environment variables required |

Built during a hands-on review of agentic workflows: memory types, tool calling and guardrails. Only procedural memory (the report instructions) is used in this pipeline.
