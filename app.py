#!/usr/bin/env python3
"""
Weather Travel Agent  (single file, standard library only, Python 3.9+)

Flow:
  Open-Meteo (no API key)  ->  Groq LLM (auto-verified working model)
  ->  clean table-based email  ->  Gmail SMTP  ->  precise scheduled trigger

Usage:
  python app.py                  interactive console menu
  python app.py --run-now        fetch, advise and send once, then exit
  python app.py --dry-run        same as above but only saves a preview file
  python app.py --scheduler      start the scheduler directly (headless use)
  python app.py --check-models   test every Groq chat model and exit

Secrets (recommended through environment variables):
  GROQ_API_KEY, GMAIL_ADDRESS, GMAIL_APP_PASSWORD, MAIL_RECEIVER
Gmail needs an App Password (Google Account > Security > 2-Step Verification
> App passwords). Your normal Gmail password will not work over SMTP.
"""

import argparse
import copy
import getpass
import html
import json
import os
import re
import smtplib
import ssl
import sys
import threading
import time
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from urllib import error, parse, request

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9
    ZoneInfo = None

# ----------------------------------------------------------------------------
# CONFIGURATION  (edit the values below, or use the Settings menu in the app)
# ----------------------------------------------------------------------------
CONFIG = {
    # Exact place where you are staying (decimal degrees)
    "location_name": "Home",
    "latitude": 13.0827,
    "longitude": 80.2707,
    "timezone": "Asia/Kolkata",          # used for scheduling and display

    # Travel context given to the LLM
    "vehicles": "car, bike",

    # Email
    "gmail_address": "",                 # sender, e.g. you@gmail.com
    "gmail_app_password": "",            # 16 character Google App Password
    "receiver": "",                      # recipient address
    "sender_name": "Weather Agent",

    # Groq
    "groq_api_key": "",                  # or set GROQ_API_KEY

    # Report
    "forecast_hours": 12,                # hours shown in the email table
}

ENV_OVERRIDES = {
    "groq_api_key": "GROQ_API_KEY",
    "gmail_address": "GMAIL_ADDRESS",
    "gmail_app_password": "GMAIL_APP_PASSWORD",
    "receiver": "MAIL_RECEIVER",
}
SECRET_KEYS = {"groq_api_key", "gmail_app_password"}

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = BASE_DIR / "settings.json"
SCHEDULE_FILE = BASE_DIR / "schedule.json"
PREVIEW_FILE = BASE_DIR / "last_report.html"
LOG_FILE = BASE_DIR / "weather_agent.log"

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
GROQ_BASE = "https://api.groq.com/openai/v1"
USER_AGENT = "weather-travel-agent/1.0 (python-urllib)"

# Preferred Groq chat models, best first. Only models that the live /models
# endpoint lists AND that answer a test request are ever used.
PREFERRED_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "llama-3.1-8b-instant",
]
NON_CHAT_MARKERS = (
    "whisper", "tts", "guard", "safeguard", "orpheus", "playai",
    "embed", "compound", "transcribe", "distil-whisper",
)

STATE = {"model": None}
PRINT_LOCK = threading.Lock()

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
    55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Freezing rain", 71: "Slight snow",
    73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers", 85: "Slight snow showers",
    86: "Heavy snow showers", 95: "Thunderstorm",
    96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}
STORMY_CODES = {95, 96, 99}
WET_CODES = {51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99}


class AppError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def get_tz(cfg):
    name = cfg.get("timezone") or ""
    if ZoneInfo and name:
        try:
            return ZoneInfo(name)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo


def now_local(cfg):
    return datetime.now(get_tz(cfg))


def log(msg, cfg=None):
    stamp = (now_local(cfg) if cfg else datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    with PRINT_LOCK:
        print(line, flush=True)
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass


def rule(char="-", width=64):
    print(char * width)


def title(text):
    print()
    rule("=")
    print(f"  {text}")
    rule("=")


def ask(prompt, default=None, secret=False):
    suffix = f" [{default}]" if default not in (None, "") else ""
    text = f"{prompt}{suffix}: "
    value = getpass.getpass(text) if secret else input(text)
    value = value.strip()
    return value if value else (default if default is not None else "")


def confirm(prompt, default=False):
    d = "Y/n" if default else "y/N"
    value = input(f"{prompt} ({d}): ").strip().lower()
    if not value:
        return default
    return value in ("y", "yes")


def mask(value):
    if not value:
        return "(not set)"
    if len(value) <= 6:
        return "*" * len(value)
    return value[:3] + "*" * (len(value) - 6) + value[-3:]


def num(value, digits=1, unit="", default="n/a"):
    if value is None:
        return default
    try:
        return f"{float(value):.{digits}f}{unit}"
    except (TypeError, ValueError):
        return default


def compass(deg):
    if deg is None:
        return ""
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((float(deg) % 360) / 22.5 + 0.5) % 16]


def describe(code):
    try:
        return WEATHER_CODES.get(int(code), f"Code {code}")
    except (TypeError, ValueError):
        return "Unknown"


def aqi_label(aqi):
    if aqi is None:
        return "n/a"
    aqi = float(aqi)
    for limit, label in ((50, "Good"), (100, "Moderate"),
                         (150, "Unhealthy for sensitive groups"),
                         (200, "Unhealthy"), (300, "Very unhealthy")):
        if aqi <= limit:
            return label
    return "Hazardous"


def uv_label(uv):
    if uv is None:
        return "n/a"
    uv = float(uv)
    for limit, label in ((2.9, "Low"), (5.9, "Moderate"), (7.9, "High"), (10.9, "Very high")):
        if uv <= limit:
            return label
    return "Extreme"


# ----------------------------------------------------------------------------
# Settings persistence
# ----------------------------------------------------------------------------
def load_config():
    cfg = copy.deepcopy(CONFIG)
    if SETTINGS_FILE.exists():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            for key, value in saved.items():
                if key in cfg and key not in SECRET_KEYS:
                    cfg[key] = value
        except (OSError, ValueError):
            print("Warning: settings.json could not be read, using defaults.")
    for key, env_name in ENV_OVERRIDES.items():
        if os.environ.get(env_name):
            cfg[key] = os.environ[env_name].strip()
    return cfg


def save_config(cfg):
    data = {k: v for k, v in cfg.items() if k not in SECRET_KEYS}
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
def http_json(url, method="GET", headers=None, payload=None, timeout=30, retries=3):
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs["Content-Type"] = "application/json"

    last = None
    for attempt in range(1, retries + 1):
        req = request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            detail = body[:300]
            try:
                detail = json.loads(body).get("error", {}).get("message", detail)
            except Exception:
                pass
            last = AppError(f"HTTP {exc.code}: {detail}", status=exc.code)
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise last
        except (error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = AppError(f"Network error: {exc}")
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise last
        except ValueError as exc:
            raise AppError(f"Invalid JSON response: {exc}")
    raise last or AppError("Request failed")


# ----------------------------------------------------------------------------
# Open-Meteo
# ----------------------------------------------------------------------------
def fetch_weather(cfg):
    lat, lon = float(cfg["latitude"]), float(cfg["longitude"])
    params = {
        "latitude": f"{lat:.5f}",
        "longitude": f"{lon:.5f}",
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "apparent_temperature",
            "precipitation", "weather_code", "cloud_cover", "surface_pressure",
            "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "is_day",
        ]),
        "hourly": ",".join([
            "temperature_2m", "precipitation_probability", "precipitation",
            "weather_code", "wind_speed_10m", "wind_gusts_10m", "visibility",
            "uv_index",
        ]),
        "daily": ",".join([
            "weather_code", "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "precipitation_probability_max",
            "sunrise", "sunset", "uv_index_max", "wind_speed_10m_max",
        ]),
        "timezone": "auto",
        "forecast_days": 2,
    }
    data = http_json(f"{OPEN_METEO_URL}?{parse.urlencode(params)}")

    air = None
    try:
        aq_params = {
            "latitude": f"{lat:.5f}", "longitude": f"{lon:.5f}",
            "current": "us_aqi,pm2_5,pm10", "timezone": "auto",
        }
        air = http_json(f"{OPEN_METEO_AQ_URL}?{parse.urlencode(aq_params)}",
                        retries=2).get("current")
    except AppError:
        air = None  # air quality is optional

    return build_snapshot(cfg, data, air)


def build_snapshot(cfg, data, air):
    cur = data["current"]
    hourly = data["hourly"]
    daily = data["daily"]

    # Locate the current hour in the hourly arrays
    cur_hour = cur["time"][:13] + ":00"
    times = hourly["time"]
    start = next((i for i, t in enumerate(times) if t >= cur_hour), 0)
    count = max(1, int(cfg.get("forecast_hours", 12)))
    idx = range(start, min(start + count, len(times)))

    hours = []
    for i in idx:
        hours.append({
            "time": times[i][11:16],
            "condition": describe(hourly["weather_code"][i]),
            "code": hourly["weather_code"][i],
            "temp": hourly["temperature_2m"][i],
            "rain_prob": hourly["precipitation_probability"][i],
            "rain_mm": hourly["precipitation"][i],
            "wind": hourly["wind_speed_10m"][i],
            "gusts": hourly["wind_gusts_10m"][i],
            "visibility_km": (hourly["visibility"][i] / 1000.0
                              if hourly["visibility"][i] is not None else None),
            "uv": hourly["uv_index"][i],
        })

    snap = {
        "location": cfg.get("location_name") or "Location",
        "latitude": data.get("latitude"),
        "longitude": data.get("longitude"),
        "elevation_m": data.get("elevation"),
        "timezone": data.get("timezone"),
        "observed_at": cur["time"].replace("T", " "),
        "current": {
            "condition": describe(cur["weather_code"]),
            "code": cur["weather_code"],
            "temp": cur["temperature_2m"],
            "feels_like": cur["apparent_temperature"],
            "humidity": cur["relative_humidity_2m"],
            "precip_mm": cur["precipitation"],
            "cloud": cur["cloud_cover"],
            "pressure": cur["surface_pressure"],
            "wind": cur["wind_speed_10m"],
            "wind_dir": compass(cur["wind_direction_10m"]),
            "gusts": cur["wind_gusts_10m"],
            "is_day": bool(cur.get("is_day", 1)),
            "visibility_km": hours[0]["visibility_km"] if hours else None,
            "uv": hours[0]["uv"] if hours else None,
        },
        "today": {
            "condition": describe(daily["weather_code"][0]),
            "t_max": daily["temperature_2m_max"][0],
            "t_min": daily["temperature_2m_min"][0],
            "rain_mm": daily["precipitation_sum"][0],
            "rain_prob_max": daily["precipitation_probability_max"][0],
            "sunrise": daily["sunrise"][0][11:16],
            "sunset": daily["sunset"][0][11:16],
            "uv_max": daily["uv_index_max"][0],
            "wind_max": daily["wind_speed_10m_max"][0],
        },
        "hours": hours,
        "air": None,
    }
    if air and air.get("us_aqi") is not None:
        snap["air"] = {"aqi": air.get("us_aqi"), "pm2_5": air.get("pm2_5"),
                       "pm10": air.get("pm10")}
    return snap


# ----------------------------------------------------------------------------
# Groq
# ----------------------------------------------------------------------------
def groq_headers(key):
    return {"Authorization": f"Bearer {key}"}


def groq_chat(key, model, messages, json_mode=False, max_tokens=1800, timeout=60):
    payload = {"model": model, "messages": messages,
               "temperature": 0.2, "max_tokens": max_tokens}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        res = http_json(f"{GROQ_BASE}/chat/completions", "POST",
                        groq_headers(key), payload, timeout=timeout, retries=2)
    except AppError as exc:
        if json_mode and exc.status == 400:  # model without JSON mode support
            payload.pop("response_format", None)
            res = http_json(f"{GROQ_BASE}/chat/completions", "POST",
                            groq_headers(key), payload, timeout=timeout, retries=2)
        else:
            raise
    try:
        return res["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        raise AppError("Unexpected response from Groq")


def list_chat_models(key):
    res = http_json(f"{GROQ_BASE}/models", headers=groq_headers(key), retries=2)
    available = []
    for item in res.get("data", []):
        mid = item.get("id", "")
        if not mid or item.get("active") is False:
            continue
        if any(marker in mid.lower() for marker in NON_CHAT_MARKERS):
            continue
        available.append(mid)
    ordered = [m for m in PREFERRED_MODELS if m in available]
    ordered += sorted(m for m in available if m not in ordered)
    return ordered


def test_model(key, model):
    started = time.time()
    try:
        groq_chat(key, model,
                  [{"role": "user", "content": "Reply with the single word: OK"}],
                  max_tokens=256, timeout=40)
        return True, time.time() - started, ""
    except AppError as exc:
        return False, time.time() - started, str(exc)[:90]


def check_models(cfg, test_all=True):
    """Lists models from Groq and tests them. Returns the working ones."""
    key = cfg.get("groq_api_key")
    if not key:
        raise AppError("Groq API key is not set (GROQ_API_KEY or Settings menu).")
    candidates = list_chat_models(key)
    if not candidates:
        raise AppError("Groq returned no usable chat models for this key.")
    working = []
    print(f"\n{'Model':<52}{'Status':<10}{'Time':>7}")
    rule()
    for model in candidates:
        ok, secs, why = test_model(key, model)
        print(f"{model:<52}{('WORKING' if ok else 'FAILED'):<10}{secs:>6.1f}s"
              + ("" if ok else f"  {why}"))
        if ok:
            working.append(model)
            if not test_all:
                break
    rule()
    print(f"{len(working)} of {len(candidates)} models working.")
    return working


def resolve_model(cfg, force=False):
    if STATE["model"] and not force:
        return STATE["model"]
    key = cfg.get("groq_api_key")
    if not key:
        raise AppError("Groq API key is not set.")
    for model in list_chat_models(key):
        ok, _, why = test_model(key, model)
        log(f"Groq model check: {model} -> {'working' if ok else 'failed (' + why + ')'}", cfg)
        if ok:
            STATE["model"] = model
            return model
    raise AppError("No working Groq chat model found.")


def parse_llm_json(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise AppError("LLM did not return JSON")
    try:
        return json.loads(text[start:end + 1])
    except ValueError as exc:
        raise AppError(f"LLM JSON parse error: {exc}")


ADVICE_SCHEMA = """{
  "headline": "one plain sentence, max 20 words",
  "umbrella": {"answer": "Yes | No | Optional", "reason": "short"},
  "vehicle": {"answer": "Car | Bike | Either | Avoid travel", "reason": "short"},
  "clothing": "short recommendation",
  "health": "heat, UV and air quality guidance, short",
  "best_window": "best time range today to travel, based on the hourly data",
  "cautions": ["up to 4 short items, empty list if none"],
  "summary": "two sentences at most"
}"""


def llm_advice(cfg, snap, model):
    system = (
        "You are a careful local travel advisor. Use only the weather data "
        "provided. Be concise, practical and factual. Do not use emojis. "
        "Respond with a single JSON object that matches this schema exactly:\n"
        + ADVICE_SCHEMA
    )
    user = (
        f"Traveller vehicles available: {cfg.get('vehicles') or 'car, bike'}.\n"
        f"Local time now: {snap['observed_at']} ({snap['timezone']}).\n"
        "Weather data (metric units, wind in km/h):\n"
        + json.dumps({k: snap[k] for k in ("location", "current", "today", "hours", "air")})
    )
    raw = groq_chat(cfg["groq_api_key"], model,
                    [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
                    json_mode=True)
    return normalize_advice(parse_llm_json(raw), rule_based_advice(cfg, snap))


def normalize_advice(adv, fallback):
    """Fill any missing or malformed field from the rule based advice."""
    out = {}
    for key in ("headline", "clothing", "health", "best_window", "summary"):
        val = adv.get(key)
        out[key] = val.strip() if isinstance(val, str) and val.strip() else fallback[key]
    for key in ("umbrella", "vehicle"):
        val = adv.get(key)
        if isinstance(val, dict) and val.get("answer") and val.get("reason"):
            out[key] = {"answer": str(val["answer"]).strip(), "reason": str(val["reason"]).strip()}
        else:
            out[key] = fallback[key]
    cautions = adv.get("cautions")
    out["cautions"] = [str(c).strip() for c in cautions if str(c).strip()][:4] \
        if isinstance(cautions, list) else fallback["cautions"]
    return out


def rule_based_advice(cfg, snap):
    cur, today, hours, air = snap["current"], snap["today"], snap["hours"], snap["air"]
    max_prob = max([h["rain_prob"] or 0 for h in hours] + [0])
    total_mm = sum(h["rain_mm"] or 0 for h in hours)
    max_gust = max([h["gusts"] or 0 for h in hours] + [cur["gusts"] or 0])
    min_vis = min([h["visibility_km"] for h in hours if h["visibility_km"] is not None] + [99])
    stormy = any(h["code"] in STORMY_CODES for h in hours)
    wet = any(h["code"] in WET_CODES for h in hours)
    uv_max = today["uv_max"] or 0
    feels = cur["feels_like"] if cur["feels_like"] is not None else cur["temp"]

    if max_prob >= 50 or total_mm >= 1.0 or wet:
        umb = {"answer": "Yes",
               "reason": f"Rain probability up to {num(max_prob, 0, '%')} with about {num(total_mm, 1, ' mm')} expected."}
    elif max_prob >= 25 or uv_max >= 8:
        umb = {"answer": "Optional",
               "reason": "Low rain chance, but an umbrella also helps against strong sun."
               if uv_max >= 8 else f"Rain probability up to {num(max_prob, 0, '%')}."}
    else:
        umb = {"answer": "No", "reason": "Dry conditions expected over the coming hours."}

    if stormy or max_gust >= 60 or min_vis < 1:
        veh = {"answer": "Avoid travel" if stormy else "Car",
               "reason": "Thunderstorm, strong gusts or very low visibility make two wheelers unsafe."}
    elif umb["answer"] == "Yes" or max_gust >= 40 or min_vis < 3:
        veh = {"answer": "Car", "reason": "Wet roads, gusty wind or reduced visibility favour a car."}
    else:
        veh = {"answer": "Either", "reason": "Conditions are stable for both car and bike."}

    if feels >= 35:
        clothing = "Light, breathable cotton clothing, a cap and sunglasses."
    elif feels >= 24:
        clothing = "Light clothing; carry a thin layer if you will be indoors with air conditioning."
    elif feels >= 14:
        clothing = "A light jacket or sweater is advisable."
    else:
        clothing = "Warm layers and a jacket are recommended."

    health_bits = []
    if uv_max >= 6:
        health_bits.append(f"UV index peaks at {num(uv_max, 0)}; use sunscreen and avoid midday sun.")
    if feels >= 35:
        health_bits.append("High heat index; carry water and avoid long exposure.")
    if air and air["aqi"] is not None and air["aqi"] > 100:
        health_bits.append(f"Air quality is {aqi_label(air['aqi']).lower()}; consider a mask outdoors.")
    health = " ".join(health_bits) or "No specific heat, UV or air quality concerns."

    dry = [h for h in hours if (h["rain_prob"] or 0) < 30 and (h["rain_mm"] or 0) < 0.2]
    best = f"{dry[0]['time']} onwards looks driest." if dry and dry[0] is not hours[0] \
        else ("Current window is suitable." if dry else "No fully dry window in the coming hours.")

    cautions = []
    if stormy:
        cautions.append("Thunderstorm activity is forecast; avoid open areas and exposed roads.")
    if max_gust >= 40:
        cautions.append(f"Wind gusts up to {num(max_gust, 0, ' km/h')}.")
    if min_vis < 3:
        cautions.append(f"Visibility may drop to {num(min_vis, 1, ' km')}.")
    if max_prob >= 50:
        cautions.append("Allow extra travel time because of rain.")

    return {
        "headline": f"{cur['condition']}, {num(cur['temp'], 0, ' C')} now, high of {num(today['t_max'], 0, ' C')} today.",
        "umbrella": umb, "vehicle": veh, "clothing": clothing, "health": health,
        "best_window": best, "cautions": cautions[:4],
        "summary": f"Expect {today['condition'].lower()} with rain probability up to "
                   f"{num(today['rain_prob_max'], 0, '%')} today.",
    }


def get_advice(cfg, snap):
    """Returns (advice, source_label). Falls back to rule based advice."""
    if not cfg.get("groq_api_key"):
        return rule_based_advice(cfg, snap), "Rule based (no Groq key set)"
    for attempt in range(2):
        try:
            model = resolve_model(cfg, force=(attempt == 1))
            advice = llm_advice(cfg, snap, model)
            return advice, f"Groq / {model}"
        except AppError as exc:
            log(f"LLM attempt {attempt + 1} failed: {exc}", cfg)
            STATE["model"] = None
    return rule_based_advice(cfg, snap), "Rule based (LLM unavailable)"


# ----------------------------------------------------------------------------
# Email template (neutral colours, table based, no emojis)
# ----------------------------------------------------------------------------
def e(value):
    return html.escape(str(value))


def kv_table(rows):
    out = ['<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
           'style="border-collapse:collapse;">']
    for label, value in rows:
        out.append(
            '<tr>'
            f'<td width="34%" style="padding:8px 10px;border:1px solid #dcdfe3;background:#f5f6f7;'
            f'color:#374151;font-size:13px;">{e(label)}</td>'
            f'<td style="padding:8px 10px;border:1px solid #dcdfe3;color:#1f2933;font-size:13px;">{e(value)}</td>'
            '</tr>')
    out.append("</table>")
    return "".join(out)


def grid_table(headers, rows):
    out = ['<table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
           'style="border-collapse:collapse;"><tr>']
    for h in headers:
        out.append(f'<th align="left" style="padding:8px 10px;border:1px solid #dcdfe3;'
                   f'background:#eceef0;color:#374151;font-size:12px;font-weight:600;">{e(h)}</th>')
    out.append("</tr>")
    for row in rows:
        out.append("<tr>" + "".join(
            f'<td style="padding:7px 10px;border:1px solid #dcdfe3;color:#1f2933;font-size:13px;">{e(c)}</td>'
            for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def section(heading, body):
    return (f'<tr><td style="padding:18px 24px 0 24px;">'
            f'<div style="font-size:12px;letter-spacing:1px;text-transform:uppercase;'
            f'color:#4b5563;padding-bottom:6px;">{e(heading)}</div>{body}</td></tr>')


def report_rows(snap, adv):
    cur, today, air = snap["current"], snap["today"], snap["air"]
    current_rows = [
        ("Condition", cur["condition"]),
        ("Temperature", f"{num(cur['temp'])} °C (feels like {num(cur['feels_like'])} °C)"),
        ("Humidity", num(cur["humidity"], 0, " %")),
        ("Wind", f"{num(cur['wind'], 0)} km/h {cur['wind_dir']}, gusts {num(cur['gusts'], 0)} km/h"),
        ("Cloud cover", num(cur["cloud"], 0, " %")),
        ("Pressure", num(cur["pressure"], 0, " hPa")),
        ("Precipitation now", num(cur["precip_mm"], 1, " mm")),
        ("Visibility", num(cur["visibility_km"], 1, " km")),
        ("UV index", f"{num(cur['uv'], 1)} ({uv_label(cur['uv'])})"),
    ]
    if air:
        current_rows.append(("Air quality (US AQI)", f"{num(air['aqi'], 0)} ({aqi_label(air['aqi'])}), "
                                                      f"PM2.5 {num(air['pm2_5'], 1)}, PM10 {num(air['pm10'], 1)}"))
    today_rows = [
        ("Outlook", today["condition"]),
        ("Temperature range", f"{num(today['t_min'], 0)} to {num(today['t_max'], 0)} °C"),
        ("Rain", f"{num(today['rain_mm'], 1)} mm, up to {num(today['rain_prob_max'], 0)} % probability"),
        ("Peak wind", num(today["wind_max"], 0, " km/h")),
        ("UV maximum", f"{num(today['uv_max'], 1)} ({uv_label(today['uv_max'])})"),
        ("Sunrise / Sunset", f"{today['sunrise']} / {today['sunset']}"),
    ]
    hour_rows = [(h["time"], h["condition"], num(h["temp"], 1, " °C"), num(h["rain_prob"], 0, " %"),
                  num(h["rain_mm"], 1), num(h["wind"], 0), num(h["visibility_km"], 1))
                 for h in snap["hours"]]
    advice_rows = [
        ("Umbrella", adv["umbrella"]["answer"], adv["umbrella"]["reason"]),
        ("Vehicle", adv["vehicle"]["answer"], adv["vehicle"]["reason"]),
        ("Clothing", "", adv["clothing"]),
        ("Health and air", "", adv["health"]),
        ("Best travel window", "", adv["best_window"]),
    ]
    return current_rows, today_rows, hour_rows, advice_rows


def build_email(cfg, snap, adv, source):
    current_rows, today_rows, hour_rows, advice_rows = report_rows(snap, adv)
    generated = now_local(cfg).strftime("%d %b %Y, %H:%M:%S %Z")
    subject = (f"Weather and Travel Advisory - {snap['location']} - "
               f"{now_local(cfg).strftime('%d %b %Y %H:%M')}")

    advice_html = grid_table(["Item", "Recommendation", "Details"], advice_rows)
    cautions = adv["cautions"]
    caution_html = grid_table(["Cautions"], [(c,) for c in cautions]) if cautions else ""
    sections = [
        section("Summary", f'<div style="font-size:14px;color:#1f2933;line-height:1.5;">'
                           f'<strong>{e(adv["headline"])}</strong><br>{e(adv["summary"])}</div>'),
        section("Travel advisory", advice_html + (f'<div style="height:8px;"></div>{caution_html}' if cautions else "")),
        section("Current conditions", kv_table(current_rows)),
        section("Today", kv_table(today_rows)),
        section(f"Next {len(hour_rows)} hours",
                grid_table(["Time", "Condition", "Temp", "Rain prob.", "Rain mm", "Wind km/h", "Vis. km"], hour_rows)),
    ]
    location_line = (f"{snap['location']}  |  {num(snap['latitude'], 4)}, {num(snap['longitude'], 4)}"
                     f"  |  Elevation {num(snap['elevation_m'], 0, ' m')}")
    html_body = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;padding:0;background:#f3f4f6;font-family:Arial,Helvetica,sans-serif;">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:#f3f4f6;">
<tr><td align="center" style="padding:20px 8px;">
<table role="presentation" width="640" cellpadding="0" cellspacing="0"
       style="width:100%;max-width:640px;background:#ffffff;border:1px solid #dcdfe3;">
<tr><td style="padding:20px 24px;border-bottom:2px solid #4b5563;">
  <div style="font-size:20px;color:#1f2933;font-weight:600;">Weather and Travel Advisory</div>
  <div style="font-size:12px;color:#6b7280;margin-top:6px;">{e(location_line)}</div>
  <div style="font-size:12px;color:#6b7280;margin-top:2px;">Observed {e(snap['observed_at'])} ({e(snap['timezone'])})</div>
</td></tr>
{''.join(sections)}
<tr><td style="padding:20px 24px;">
  <div style="border-top:1px solid #dcdfe3;padding-top:10px;font-size:11px;color:#6b7280;line-height:1.5;">
  Weather data: Open-Meteo. Advisory: {e(source)}. Generated {e(generated)}.<br>
  This is an automated advisory; verify local conditions before travelling.</div>
</td></tr>
</table></td></tr></table></body></html>"""

    # Plain text alternative
    lines = ["WEATHER AND TRAVEL ADVISORY", location_line,
             f"Observed {snap['observed_at']} ({snap['timezone']})", "",
             adv["headline"], adv["summary"], "", "TRAVEL ADVISORY"]
    for item, ans, detail in advice_rows:
        lines.append(f"  {item}: {(ans + ' - ') if ans else ''}{detail}")
    if cautions:
        lines += ["", "CAUTIONS"] + [f"  - {c}" for c in cautions]
    lines += ["", "CURRENT CONDITIONS"] + [f"  {k}: {v}" for k, v in current_rows]
    lines += ["", "TODAY"] + [f"  {k}: {v}" for k, v in today_rows]
    lines += ["", f"NEXT {len(hour_rows)} HOURS", "  Time  | Condition | Temp | Rain % | Rain mm | Wind | Vis km"]
    lines += ["  " + " | ".join(str(c) for c in r) for r in hour_rows]
    lines += ["", f"Weather data: Open-Meteo. Advisory: {source}. Generated {generated}."]
    return subject, html_body, "\n".join(lines)


# ----------------------------------------------------------------------------
# SMTP (Gmail)
# ----------------------------------------------------------------------------
def send_email(cfg, subject, html_body, text_body, retries=3):
    sender = cfg["gmail_address"].strip()
    receiver = cfg["receiver"].strip()
    password = cfg["gmail_app_password"].replace(" ", "")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = f"{cfg.get('sender_name') or 'Weather Agent'} <{sender}>"
    msg["To"] = receiver
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain=sender.split("@")[-1])
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    last = None
    for attempt in range(1, retries + 1):
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30,
                                  context=ssl.create_default_context()) as server:
                server.login(sender, password)
                server.send_message(msg)
            return
        except smtplib.SMTPAuthenticationError:
            raise AppError("Gmail rejected the login. Use a Google App Password "
                           "(2-Step Verification must be enabled).")
        except (smtplib.SMTPException, OSError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(3 * attempt)
    raise AppError(f"Email could not be sent: {last}")


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def validate_config(cfg, need_email):
    problems = []
    try:
        lat, lon = float(cfg["latitude"]), float(cfg["longitude"])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            problems.append("Latitude or longitude is out of range.")
    except (TypeError, ValueError):
        problems.append("Latitude and longitude must be numbers.")
    if need_email:
        for key, label in (("gmail_address", "Gmail address"),
                           ("gmail_app_password", "Gmail App Password"),
                           ("receiver", "Receiver address")):
            if not str(cfg.get(key, "")).strip():
                problems.append(f"{label} is not set.")
    return problems


def run_pipeline(cfg, send=True):
    problems = validate_config(cfg, need_email=send)
    if problems:
        for p in problems:
            log(f"Config problem: {p}", cfg)
        return False
    started = time.time()
    try:
        log("Step 1/4  Fetching weather from Open-Meteo", cfg)
        snap = fetch_weather(cfg)
        log(f"          {snap['current']['condition']}, {num(snap['current']['temp'])} C "
            f"at {snap['latitude']}, {snap['longitude']}", cfg)

        log("Step 2/4  Generating travel advisory", cfg)
        advice, source = get_advice(cfg, snap)
        log(f"          Source: {source}", cfg)

        log("Step 3/4  Building email report", cfg)
        subject, html_body, text_body = build_email(cfg, snap, advice, source)
        PREVIEW_FILE.write_text(html_body, encoding="utf-8")
        log(f"          Preview saved to {PREVIEW_FILE.name}", cfg)

        if send:
            log(f"Step 4/4  Sending email to {cfg['receiver']}", cfg)
            send_email(cfg, subject, html_body, text_body)
            log(f"Done. Email delivered to SMTP in {time.time() - started:.1f}s", cfg)
        else:
            log("Step 4/4  Dry run, email not sent", cfg)
        return True
    except AppError as exc:
        log(f"FAILED: {exc}", cfg)
    except Exception as exc:  # keep the scheduler alive on unexpected errors
        log(f"FAILED (unexpected): {type(exc).__name__}: {exc}", cfg)
    return False


# ----------------------------------------------------------------------------
# Schedule storage and precise timing
# ----------------------------------------------------------------------------
DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def load_schedule():
    if SCHEDULE_FILE.exists():
        try:
            data = json.loads(SCHEDULE_FILE.read_text(encoding="utf-8"))
            return [x for x in data.get("entries", []) if "time" in x and "days" in x]
        except (OSError, ValueError):
            pass
    return []


def save_schedule(entries):
    entries = sorted(entries, key=lambda x: (x["time"], x["days"]))
    SCHEDULE_FILE.write_text(json.dumps({"entries": entries}, indent=2), encoding="utf-8")


def parse_time(text):
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*", text or "")
    if not m:
        return None
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
    if h > 23 or mi > 59 or s > 59:
        return None
    return f"{h:02d}:{mi:02d}:{s:02d}"


def parse_days(text):
    text = (text or "").strip().lower()
    if text in ("", "daily", "all", "everyday"):
        return list(range(7))
    if text == "weekdays":
        return [0, 1, 2, 3, 4]
    if text == "weekends":
        return [5, 6]
    days = []
    for part in re.split(r"[,\s]+", text):
        if part[:3] in DAY_NAMES:
            d = DAY_NAMES.index(part[:3])
            if d not in days:
                days.append(d)
        elif part:
            return None
    return sorted(days) or None


def days_label(days):
    if days == list(range(7)):
        return "Daily"
    if days == [0, 1, 2, 3, 4]:
        return "Weekdays"
    if days == [5, 6]:
        return "Weekends"
    return ", ".join(DAY_NAMES[d].capitalize() for d in days)


def next_fire(entries, cfg):
    tz = get_tz(cfg)
    now = datetime.now(tz)
    best = None
    for entry in entries:
        h, m, s = (int(x) for x in entry["time"].split(":"))
        for offset in range(0, 8):
            day = (now + timedelta(days=offset)).date()
            cand = datetime(day.year, day.month, day.day, h, m, s, tzinfo=tz)
            if cand > now and cand.weekday() in entry["days"]:
                if best is None or cand < best:
                    best = cand
                break
    return best


def wait_until(target, stop_event):
    """Sleep until the wall clock reaches target. Millisecond-level precision:
    coarse sleeps first, then progressively finer sleeps, then a short spin."""
    target_ts = target.timestamp()
    last_print = 0
    while not stop_event.is_set():
        remaining = target_ts - time.time()
        if remaining <= 0:
            return True
        if remaining > 2:
            if time.time() - last_print >= 1:
                h, rem = divmod(int(remaining), 3600)
                mi, sec = divmod(rem, 60)
                with PRINT_LOCK:
                    print(f"\r  Next run in {h:02d}:{mi:02d}:{sec:02d}   (Ctrl+C to stop)   ",
                          end="", flush=True)
                last_print = time.time()
            time.sleep(min(remaining - 1.5, 1.0))
        elif remaining > 0.05:
            time.sleep(remaining / 2)
        else:
            time.sleep(0.0005)
    return False


def run_scheduler(cfg):
    entries = load_schedule()
    if not entries:
        print("\nNo schedule set. Add a time in the Schedule menu first.")
        return
    problems = validate_config(cfg, need_email=True)
    if problems:
        print("\nCannot start scheduler:")
        for p in problems:
            print(f"  - {p}")
        return

    title("Scheduler")
    for i, en in enumerate(entries, 1):
        print(f"  {i}. {en['time']}  {days_label(en['days'])}")
    print(f"\nTimezone: {cfg.get('timezone')}   Current time: "
          f"{now_local(cfg).strftime('%Y-%m-%d %H:%M:%S %Z')}")

    if cfg.get("groq_api_key"):
        print("Verifying Groq model before the first trigger...")
        try:
            print(f"Selected model: {resolve_model(cfg)}")
        except AppError as exc:
            print(f"Warning: {exc}. Rule based advice will be used if this persists.")
    print("Scheduler running. Press Ctrl+C to return to the menu.\n")

    stop = threading.Event()
    workers = []
    try:
        while True:
            target = next_fire(entries, cfg)
            if target is None:
                print("No upcoming run found.")
                break
            print(f"  Next trigger: {target.strftime('%a %Y-%m-%d %H:%M:%S %Z')}" + " " * 30)
            if not wait_until(target, stop):
                break
            fired = now_local(cfg)
            drift_ms = (fired.timestamp() - target.timestamp()) * 1000
            print()
            log(f"TRIGGER target {target.strftime('%H:%M:%S')} fired "
                f"{fired.strftime('%H:%M:%S.%f')[:-3]} (drift {drift_ms:.1f} ms)", cfg)
            t = threading.Thread(target=run_pipeline, args=(cfg, True), daemon=False)
            t.start()
            workers = [w for w in workers if w.is_alive()] + [t]
            time.sleep(0.2)  # ensure the next computation moves past this target
    except KeyboardInterrupt:
        print("\nStopping scheduler...")
        stop.set()
    for w in workers:
        if w.is_alive():
            print("Waiting for the running job to finish...")
            w.join()


# ----------------------------------------------------------------------------
# Console menus
# ----------------------------------------------------------------------------
def show_status(cfg):
    entries = load_schedule()
    nxt = next_fire(entries, cfg) if entries else None
    title("Status")
    print(f"  Location   : {cfg['location_name']}  ({cfg['latitude']}, {cfg['longitude']})")
    print(f"  Timezone   : {cfg['timezone']}   Now: {now_local(cfg).strftime('%H:%M:%S')}")
    print(f"  Receiver   : {cfg['receiver'] or '(not set)'}")
    print(f"  Sender     : {cfg['gmail_address'] or '(not set)'}")
    print(f"  Groq key   : {mask(cfg['groq_api_key'])}   Model: {STATE['model'] or '(not verified yet)'}")
    print(f"  Schedule   : {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}"
          + (f", next {nxt.strftime('%a %H:%M:%S')}" if nxt else ""))


def settings_menu(cfg):
    fields = [
        ("location_name", "Location name"), ("latitude", "Latitude"),
        ("longitude", "Longitude"), ("timezone", "Timezone (e.g. Asia/Kolkata)"),
        ("vehicles", "Vehicles you use"), ("receiver", "Receiver email"),
        ("gmail_address", "Sender Gmail address"), ("sender_name", "Sender display name"),
        ("gmail_app_password", "Gmail App Password (this session only)"),
        ("groq_api_key", "Groq API key (this session only)"),
        ("forecast_hours", "Hours shown in forecast table"),
    ]
    while True:
        title("Settings")
        for i, (key, label) in enumerate(fields, 1):
            val = mask(cfg[key]) if key in SECRET_KEYS else (cfg[key] or "(not set)")
            print(f"  {i:>2}. {label:<42} {val}")
        print("   0. Back")
        choice = input("\nSelect field to edit: ").strip()
        if choice in ("0", ""):
            return
        if not choice.isdigit() or not (1 <= int(choice) <= len(fields)):
            print("Invalid choice.")
            continue
        key, label = fields[int(choice) - 1]
        if key in SECRET_KEYS:
            value = ask(f"{label}", secret=True)
            if value:
                cfg[key] = value.strip()
                STATE["model"] = None if key == "groq_api_key" else STATE["model"]
        else:
            value = ask(label, default=str(cfg[key]))
            if key in ("latitude", "longitude"):
                try:
                    cfg[key] = float(value)
                except ValueError:
                    print("Must be a number.")
                    continue
            elif key == "forecast_hours":
                if value.isdigit() and 1 <= int(value) <= 24:
                    cfg[key] = int(value)
                else:
                    print("Enter a whole number from 1 to 24.")
                    continue
            elif key == "timezone":
                if ZoneInfo:
                    try:
                        ZoneInfo(value)
                    except Exception:
                        print("Unknown timezone name.")
                        continue
                cfg[key] = value
            else:
                cfg[key] = value
        save_config(cfg)
        print("Saved." + (" (secrets are not written to disk; use environment variables for permanence)"
                          if key in SECRET_KEYS else ""))


def schedule_menu(cfg):
    while True:
        entries = load_schedule()
        title("Schedule")
        if entries:
            for i, en in enumerate(entries, 1):
                print(f"  {i}. {en['time']}   {days_label(en['days'])}")
        else:
            print("  (no scheduled times)")
        print("\n  A. Add a time    R. Remove a time    C. Clear all    0. Back")
        choice = input("\nChoice: ").strip().lower()
        if choice in ("0", ""):
            return
        if choice == "a":
            t = parse_time(ask("Time, 24 hour HH:MM or HH:MM:SS (example 07:30:00)"))
            if not t:
                print("Invalid time.")
                continue
            days = parse_days(ask("Days: daily / weekdays / weekends / list like mon,wed,fri", "daily"))
            if not days:
                print("Invalid days.")
                continue
            entry = {"time": t, "days": days}
            if entry in entries:
                print("That entry already exists.")
                continue
            entries.append(entry)
            save_schedule(entries)
            print(f"Added {t} ({days_label(days)}).")
        elif choice == "r" and entries:
            n = ask("Number to remove")
            if n.isdigit() and 1 <= int(n) <= len(entries):
                removed = sorted(entries, key=lambda x: (x["time"], x["days"])).pop(int(n) - 1)
                entries = [x for x in entries if x != removed]
                save_schedule(entries)
                print(f"Removed {removed['time']}.")
            else:
                print("Invalid number.")
        elif choice == "c" and entries:
            if confirm("Remove all scheduled times?"):
                save_schedule([])
                print("Cleared.")
        else:
            print("Invalid choice.")


def menu_check_models(cfg):
    title("Groq model check")
    try:
        working = check_models(cfg, test_all=True)
        if working:
            STATE["model"] = working[0]
            print(f"Active model for this session: {working[0]}")
    except AppError as exc:
        print(f"Error: {exc}")


def menu_test_email(cfg):
    title("Send test email")
    problems = validate_config(cfg, need_email=True)
    if problems:
        for p in problems:
            print(f"  - {p}")
        return
    try:
        send_email(cfg, "Weather Agent - SMTP test",
                   "<p style=\"font-family:Arial,sans-serif;font-size:14px;\">"
                   "SMTP configuration is working.</p>",
                   "SMTP configuration is working.")
        print(f"Test email sent to {cfg['receiver']}.")
    except AppError as exc:
        print(f"Error: {exc}")


def main_menu(cfg):
    banner = "WEATHER TRAVEL AGENT"
    while True:
        title(banner)
        print("  1. Run now (fetch, advise, send email)")
        print("  2. Dry run (build report, save preview, do not send)")
        print("  3. Start scheduler")
        print("  4. Manage schedule")
        print("  5. Check Groq models")
        print("  6. Send SMTP test email")
        print("  7. Settings")
        print("  8. Status")
        print("  0. Exit")
        choice = input("\nSelect: ").strip()
        try:
            if choice == "1":
                print()
                run_pipeline(cfg, send=True)
            elif choice == "2":
                print()
                if run_pipeline(cfg, send=False):
                    print(f"\nOpen this file in a browser: {PREVIEW_FILE}")
            elif choice == "3":
                run_scheduler(cfg)
            elif choice == "4":
                schedule_menu(cfg)
            elif choice == "5":
                menu_check_models(cfg)
            elif choice == "6":
                menu_test_email(cfg)
            elif choice == "7":
                settings_menu(cfg)
            elif choice == "8":
                show_status(cfg)
            elif choice in ("0", "q", "exit"):
                print("Goodbye.")
                return
            else:
                print("Invalid choice.")
        except KeyboardInterrupt:
            print("\nCancelled.")
        except EOFError:
            return


def main():
    parser = argparse.ArgumentParser(description="Weather Travel Agent")
    parser.add_argument("--run-now", action="store_true", help="run once and send")
    parser.add_argument("--dry-run", action="store_true", help="run once, no email")
    parser.add_argument("--scheduler", action="store_true", help="start the scheduler")
    parser.add_argument("--check-models", action="store_true", help="test Groq models")
    args = parser.parse_args()
    cfg = load_config()

    if args.check_models:
        try:
            check_models(cfg)
        except AppError as exc:
            print(f"Error: {exc}")
            sys.exit(1)
    elif args.run_now or args.dry_run:
        sys.exit(0 if run_pipeline(cfg, send=not args.dry_run) else 1)
    elif args.scheduler:
        run_scheduler(cfg)
    else:
        main_menu(cfg)


if __name__ == "__main__":
    main()
