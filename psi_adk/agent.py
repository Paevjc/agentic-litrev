"""ADK translation of main.ipynb's answer() pipeline, as a graph Workflow.

Notebook                         ADK (this file)
-------------------------------  -------------------------------------------------
llm(messages)                    Agent(model=..., instruction=...) node
system prompt                    instruction=
user message you build           previous node returns Event(output=<text>);
                                 the Agent receives it as its user message
variables passed between calls   session state: Event(state={...}) / output_key,
                                 read back as function parameters with the same name
answer() calling steps in order  Workflow(edges=[("START", a, b, c, ...)])
if / raise / return early        a node returns Event(route="...") and edges map
                                 each route to the next node
for-loop retry (MAX_TRIES)       a route that points back to an earlier node
print(answer(...))               Runner.run_async(...) yields Events (see run.py)
"""
import json
import os
import re

from dotenv import load_dotenv
from google.adk import Agent, Event, Workflow
from google.adk.models.lite_llm import LiteLlm

from .tools import (config, fetch_forecast, fetch_pm25, fetch_psi, fetch_temperature, geocode, nearest_region,
                    pm25_band, psi_band, recommend)

load_dotenv(config["paths"]["load_dotenv"])

# notebook: AzureOpenAI client + llm(messages, temperature=0)
# ADK talks to non-Gemini models through LiteLLM; "azure/<deployment>" selects Azure OpenAI.
MODEL = LiteLlm(
    model=f"azure/{os.environ['AZURE_OPENAI_CHAT_DEPLOYMENT_NAME']}",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    api_base=os.environ["AZURE_OPENAI_API_BASE"],
    api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    temperature=0,
)

def llm_node(name, instruction, output_key):
    """One LLM call, like the notebook's llm([system, user]).

    include_contents="none": the agent sees ONLY its instruction + the user message
    passed in from the previous node, not the whole session history. Without it,
    every agent would also see the user's question and all earlier agents' replies.
    """
    return Agent(name=name, model=MODEL, instruction=instruction,
                 output_key=output_key, include_contents="none")


# ---------- procedural memory (notebook cell: procedures) ----------
REPORT_PROCEDURE = (
    "Step 1: Parse the user's location input and map it to its corresponding Singapore region "
    "('north', 'south', 'east', 'west', or 'central'). If the location is ambiguous or missing, "
    "default to the system's current location context or explicitly ask the user for clarification.\n"
    "Step 2: Concurrently or sequentially call the external API tools to gather the live Weather, "
    "Temperature, and 24-hour PSI/PM2.5 metrics for that specific region. If any critical API fails "
    "or times out, record a fallback failure state instead of inventing placeholder metrics.\n"
    "Step 3: Aggregate the data and evaluate it against standard safety thresholds (e.g., NEA PSI "
    "categories and heat stress rules). Synthesize a structural response containing the location "
    "timestamp, explicit readings, and a clear, deterministic activity recommendation based on the "
    "highest environmental risk factor found."
)


# ==================== 1) resolve_place ====================
# The notebook's resolve_place() is ONE function with two llm() calls. In a graph,
# every LLM call is its own node, and the plain-Python bits between them become
# function nodes.

def save_question(node_input):
    """START node. node_input is the user's message; keep it in state as `qns`."""
    qns = node_input if isinstance(node_input, str) else node_input.parts[0].text
    return Event(state={"qns": qns}, output=qns)            # output -> extractor's user message

# notebook: place = llm([extract system, qns]).strip()
extractor = llm_node(
    "extractor",
    "Extract the specific Singapore place the user is asking about. "
    "Reply with only the place name. If no specific place is mentioned, reply NONE.",
    output_key="place",                                    # reply saved to state["place"]
)

# notebook: cands = geocode(place); listing = ...
def find_candidates(qns, place):                           # params filled from state by name
    place = place.strip()
    if place.upper() in ("NONE", "SINGAPORE", ""):          # guardrail: no specific place -> fail closed
        raise ValueError(f"No specific place in question: {qns!r}")
    cands = geocode(place)                                 # raises ValueError if OneMap finds nothing
    listing = "\n".join(f"{i}: {c['name']} | {c['address']}" for i, c in enumerate(cands))
    return Event(state={"place": place, "cands": cands},
                 output=f"Question: {qns}\nPlace: {place}\nCandidates:\n{listing}")

# notebook: reply = llm([picker system, Question/Place/Candidates])
picker = llm_node(
    "picker",
    "You match a place name to a list of map search results, so we can get coordinates for a weather and air-quality lookup. "
    "You are NOT answering the user's question; only decide which result is in the place they mean. "
    "A result matches if it IS that place, or is a building or location INSIDE that place "
    "(e.g. for a town or district, any location in that town counts). "
    "A result does NOT match if it only shares part of the name but is a different place. "
    "Judge by the ADDRESS, not the name: a building that belongs to the organisation but is at a different address does not count. "
    "Reply with only the number of the first matching result, or -1 if none match.",
    output_key="pick",
)

# notebook: guardrail + build p
def check_pick(qns, place, cands, pick):
    reply = pick.strip()
    i = int(reply) if reply.lstrip("-").isdigit() else -1  # guardrail
    if not 0 <= i < len(cands):
        raise ValueError(f"No candidate matched {place!r}; picker replied {reply!r}")
    p = {**cands[i], "query": place, "region": nearest_region(cands[i]["lat"], cands[i]["lon"])}
    return Event(state={"p": p},
                 output=f"Question: {qns}\nResolved to: {p['name']}, {p['address']}\nIs this the place the user meant?")


# ==================== 2) verify_place ====================
verifier = llm_node(
    "verifier",
    "You check a location lookup for a weather and air-quality report, which only needs coordinates in the right area. "
    "Reply YES if the resolved location is the place the user asked about, or is a building or location INSIDE it "
    "(e.g. any location in a town counts for that town). "
    "Reply NO if it is a different place, even if the name is similar (e.g. NTUC instead of NTU), or is in a different area. "
    "Judge by the ADDRESS, not the name: a building that belongs to the organisation but is at a different address does not count. "
    "Start with YES or NO, then a short reason.",
    output_key="verdict",
)

# notebook: ok, why = verify_place(...); if not ok: return "I'm not sure..."
def verify_gate(verdict):
    ok = verdict.strip().upper().startswith("YES")
    return Event(route="yes" if ok else "no")

def unsure(p, verdict):
    return Event(message=f"I'm not sure which place you mean ({p['name']}?). {verdict}")


# ==================== 3) gather ====================
def gather_facts(p):
    ts, psi = fetch_psi()
    tv, pm25 = fetch_pm25()
    temp, island_avg, _ = fetch_temperature(p["lat"], p["lon"])
    area, forecast, period = fetch_forecast(p["lat"], p["lon"])
    v, u = psi[p["region"]], pm25[p["region"]]
    facts = {"location": p["name"], "region": p["region"], "updated": ts,
             "psi_24h": v, "psi_band": psi_band(v),
             "pm25_1h": u, "pm25_band": pm25_band(u),
             "temp_c": temp, "island_avg_c": island_avg, "temp_diff_c": round(temp - island_avg, 1),
             "forecast_area": area, "forecast": forecast, "forecast_period": period,
             "recommendation": recommend(v, u, temp, forecast)}
    return Event(state={"facts": facts, "attempts": 1}, output=json.dumps(facts))


# ==================== 4) write_checked_report ====================
MAX_TRIES = config["agent"]["max_tries"]
REPORT_TEMPLATE = (
    "Last updated: <time> for <location> (<region> region)\n"
    "PSI (24-hr): <value> (<band>)\n"
    "PM 2.5 (hourly): <value> (<band>)\n"
    "Temperature: <temp>°C (<diff>°C higher/lower than island average)\n"
    "Forecast (<period>, <area>): <forecast>\n"
    "Recommendation: <recommendation>"
)

# prefixes must match REPORT_TEMPLATE exactly; rename a template line -> update here too
REPORT_LINES = {"psi": "PSI (24-hr):", "pm25": "PM 2.5 (hourly):", "temp": "Temperature:",
                "forecast": "Forecast", "recommendation": "Recommendation:"}
assert all(prefix in REPORT_TEMPLATE for prefix in REPORT_LINES.values()), "REPORT_LINES doesn't match REPORT_TEMPLATE"

class ReportCheckError(Exception):
    """Raised when the writer can't produce a report that matches the facts within MAX_TRIES."""
    def __init__(self, problems, draft):
        super().__init__("Report still failed checks: " + "; ".join(problems))
        self.problems = problems
        self.draft = draft

# notebook: write_report(facts, draft, problems)
writer = llm_node(
    "writer",
    REPORT_PROCEDURE + "\nUse exactly this format, one item per line:\n" + REPORT_TEMPLATE,
    output_key="report",
)

def has_number(text, value):
    """True if value appears as a whole number in text, so 21 doesn't match inside 218."""
    forms = {str(value)}
    if isinstance(value, float) and value.is_integer():
        forms.add(str(int(value)))   # 27.0 may be written as 27
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?!\.?\d)", text) for f in forms)

def line_for(report, prefix):
    """Text after `prefix` on the report line that starts with it, or None if that line is missing.
    Only the part after the label is returned, so the 24 in 'PSI (24-hr)' can't count as a reading."""
    for line in report.splitlines():
        if line.strip().lower().startswith(prefix.lower()):
            return line.strip()[len(prefix):]
    return None

def check_report(report, facts):
    problems = []
    lines = {key: line_for(report, prefix) for key, prefix in REPORT_LINES.items()}
    for key, text in lines.items():
        if text is None:
            problems.append(f"missing line {REPORT_LINES[key]!r}")
    psi, pm25, temp, fc, rec = (lines[k] or "" for k in REPORT_LINES)   # "" -> its checks below fail too

    # each value is checked on ITS OWN line, so swapping the PSI and PM2.5 numbers is caught
    if lines["psi"] is not None:
        if not has_number(psi, facts["psi_24h"]):
            problems.append(f"PSI line should show {facts['psi_24h']}")
        # band in brackets, so "unhealthy" doesn't match inside "very unhealthy"
        if f"({facts['psi_band']})" not in psi.lower():
            problems.append(f"PSI band should be ({facts['psi_band']})")
    if lines["pm25"] is not None:
        if not has_number(pm25, facts["pm25_1h"]):
            problems.append(f"PM 2.5 line should show {facts['pm25_1h']}")
        # same trick: "(high)" doesn't match inside "(very high)"
        if f"({facts['pm25_band']})" not in pm25.lower():
            problems.append(f"PM 2.5 band should be ({facts['pm25_band']})")
    if lines["temp"] is not None:
        if not has_number(temp, facts["temp_c"]):
            problems.append(f"Temperature line should show {facts['temp_c']}")
        if not has_number(temp, abs(facts["temp_diff_c"])):   # abs: the template says higher/lower, not +/-
            problems.append(f"Temperature difference should be {abs(facts['temp_diff_c'])}")
    if lines["forecast"] is not None and facts["forecast"].lower() not in fc.lower():
        problems.append(f"Forecast line should say {facts['forecast']!r}")
    if lines["recommendation"] is not None and facts["recommendation"].lower() not in rec.lower():
        problems.append(f"Recommendation must be exactly {facts['recommendation']!r}")
    return problems

# notebook: the for-loop body in write_checked_report
def check(report, facts, attempts):
    problems = check_report(report, facts)
    if not problems:
        return Event(route="pass")
    if attempts >= MAX_TRIES:
        raise ReportCheckError(problems, report)
    # retry: the notebook sent [facts, assistant draft, feedback] as 3 messages;
    # here the writer gets one user message containing all three.
    return Event(route="retry", state={"attempts": attempts + 1},
                 output=f"{json.dumps(facts)}\n\nYour previous draft:\n{report}\n\n"
                        f"It had these problems: {'; '.join(problems)}. Reply with the full corrected report.")

def deliver(report):
    return Event(message=report)


# ==================== answer() ====================
root_agent = Workflow(
    name="psi_report",
    edges=[
        ("START", save_question, extractor, find_candidates, picker, check_pick, verifier, verify_gate),
        (verify_gate, {"yes": gather_facts, "no": unsure}),
        (gather_facts, writer, check),
        (check, {"pass": deliver, "retry": writer}),        # "retry" points back to writer = the loop
    ],
)
