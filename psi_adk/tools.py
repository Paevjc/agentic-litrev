"""Deterministic tools, kept in step with main.ipynb (same logic, including OneMap auth and 429 backoff).

ADK doesn't change plain Python: fetching data, geocoding, PSI bands and the
recommendation rules stay exactly as in the notebook. Only the LLM steps and
the orchestration (answer()) are translated, in agent.py.
"""
import math
import os
import time
from pathlib import Path

import requests
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"   # notebook: Path("config.yaml")
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)


# notebook cell: get_data
def get_data(url, headers=None, **params):
    for attempt in range(3):
        resp = requests.get(url, params=params,
                            headers={"User-Agent": config["http"]["user_agent"], **(headers or {})},
                            timeout=config["http"]["timeout"])
        if resp.status_code != 429:
            break
        time.sleep(2 ** attempt)   # 429 Too Many Requests: wait 1s, 2s, 4s before retrying
    resp.raise_for_status()
    return resp.json()


# notebook cell: fetch_psi
def fetch_psi() -> tuple[str, dict]:
    """Return (updated timestamp, {region: 24h PSI}) from NEA's real-time API."""
    item = get_data(config["urls"]["psi"])["data"]["items"][0]
    return item["updatedTimestamp"], item["readings"]["psi_twenty_four_hourly"]


# notebook cell: fetch_pm25
def fetch_pm25() -> tuple[str, dict]:
    """Return (updated timestamp, {region: 1hr PM2.5}) from NEA's real-time API."""
    item = get_data(config["urls"]["pm25"])["data"]["items"][0]
    return item["updatedTimestamp"], item["readings"]["pm25_one_hourly"]


# notebook cell: geocode / nearest_region
REGION_CENTRES = {r: tuple(c) for r, c in config["region_centres"].items()}
REGIONS = list(REGION_CENTRES)

# notebook cell: onemap_token
_onemap = {"token": None}   # cached, so we log in once per session, not once per search

def onemap_token(refresh=False):
    if _onemap["token"] is None or refresh:
        resp = requests.post(config["urls"]["onemap_token"],
                             json={"email": os.environ["ONEMAP_EMAIL"],
                                   "password": os.environ["ONEMAP_PASSWORD"]},
                             timeout=config["http"]["timeout"])
        resp.raise_for_status()
        _onemap["token"] = resp.json()["access_token"]
    return _onemap["token"]

def geocode(place: str, n: int=config["agent"]["n_candidates"]) -> list[dict]:
    """Top-n OneMap matches for a Singapore place: [{name, address, lat, lon}, ...]."""
    params = dict(searchVal=place, returnGeom="Y", getAddrDetails="Y", pageNum=1)
    try:
        data = get_data(config["urls"]["onemap"], headers={"Authorization": onemap_token()}, **params)
    except requests.HTTPError as e:
        if e.response.status_code != 401:
            raise
        # token expired mid-session: get a new one and retry once
        data = get_data(config["urls"]["onemap"], headers={"Authorization": onemap_token(refresh=True)}, **params)
    results = data["results"]
    if not results:
        raise ValueError(f"No location found for {place!r}")
    return [{"name": r["SEARCHVAL"], "address": r["ADDRESS"], "lat": float(r["LATITUDE"]), "lon": float(r["LONGITUDE"])}
            for r in results[:n]]

def nearest_region(lat: float, lon: float) -> str:
    return min(REGION_CENTRES, key=lambda r: math.dist((lat, lon), REGION_CENTRES[r]))


# notebook cell: psi_band / pm25_band / PM25_ADVICE
PSI_BANDS = config["psi_bands"]   # {band: upper bound}, in order from config.yaml
def psi_band(v):
    return next(band for band, hi in PSI_BANDS.items() if v <= hi)

PM25_BANDS = config["pm25_bands"]   # {band: upper bound}, in order from config.yaml
def pm25_band(u):
    return next(band for band, hi in PM25_BANDS.items() if u <= hi)

PM25_ADVICE = {   # what to do NOW, by NEA 1-hr PM2.5 band ("normal" falls through to weather/heat)
    "very high": "Avoid outdoor activity; stay indoors.",
    "high":      "Minimise outdoor activity.",
    "elevated":  "Reduce prolonged or strenuous outdoor activity.",
}


# notebook cell: fetch_temperature
def fetch_temperature(lat, lon):
    d = get_data(config["urls"]["temperature"])["data"]
    stations = {s["id"]: (s["location"]["latitude"], s["location"]["longitude"]) for s in d["stations"]}
    reading = d["readings"][0]
    values = {r["stationId"]: r["value"] for r in reading["data"]}
    nearest = min(values, key=lambda s: math.dist((lat, lon), stations[s]))
    return values[nearest], round(sum(values.values()) / len(values), 1), reading["timestamp"]


# notebook cell: fetch_forecast
def fetch_forecast(lat, lon):
    d = get_data(config["urls"]["forecast"])["data"]
    areas = {a["name"]: (a["label_location"]["latitude"], a["label_location"]["longitude"]) for a in d["area_metadata"]}
    item = d["items"][0]
    fc = {f["area"]: f["forecast"] for f in item["forecasts"]}
    area = min(fc, key=lambda a: math.dist((lat, lon), areas[a]))
    return area, fc[area], item["valid_period"]["text"]


# notebook cell: recommend
def recommend(psi, pm25, temp, forecast):
    # deterministic: highest risk wins. 1-hr PM2.5 decides what to do right now;
    # the 24-hr PSI adds a caveat, since it reflects longer exposure and lags behind.
    band = pm25_band(pm25)
    if band in PM25_ADVICE:
        advice = PM25_ADVICE[band]
    elif any(w in forecast.lower() for w in ("thunder", "rain", "showers")):
        advice = "Keep activities indoors or bring rain cover."
    elif temp >= 33:
        advice = "Limit strenuous activity in the heat and stay hydrated."
    else:
        advice = "Normal activities are fine."
    if psi > 100:   # 24-hr PSI unhealthy or worse
        advice += f" Caveat: 24-hr PSI is still {psi_band(psi)}, so check again before heading out."
    return advice
