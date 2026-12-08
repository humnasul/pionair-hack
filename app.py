'''
Humna Sultan
PURPOSE OF THE FILE:
- utilize trained_model.json (if available) to compute a personalized stroke risk score based on user inputs and local air quality data
- utilizes: logistic regression, PurpleAir API, OpenWeatherMap API, geocoding, HTML/CSS/JS frontend
- NYC Open Data context: shows the user's neighborhood long-term PM2.5 average and a modeled health-burden figure
  (display only, never used in the risk score), and falls back to the neighborhood average, clearly flagged, when
  no live sensor is available in NYC. Built from nyc_baseline.json (see preprocess_nyc_data.py, nyc_context.py)
- AQI-band guardrails keep each alert level inside the range allowed for today's EPA AQI band, and the care-circle
  popup needs Level 4+ AND AQI 101+ (see AQI_LEVEL_RANGES and CARE_CIRCLE_MIN_AQI)
- the air effect in the score is a published estimate (short-term PM2.5 and stroke admission or mortality, Shah et al.
  2015, RR 1.011 per 10 ug/m3), not a fitted or hand-picked weight; EPA-listed sensitive groups (age 65+ or heart
  disease) get one extra step of caution at AQI 101 and above
- V2 UI: the Figma mascot illustrations drive the main visual. The 5-level backend score maps to an 8-band display
  scale with 8 mascot variants; see LEVEL_TO_DISPLAY_BAND and LEVEL_HEADLINES.
'''
import http.server
import json
import math
import os
import time
import traceback
import urllib.parse
import urllib.request
import webbrowser
# imports for ml processing, web server, and API requests

# NYC neighborhood context (display only). The app still runs if nyc_context.py is missing.
try:
    from nyc_context import nyc_context
except ImportError:
    def nyc_context(lat, lon, zip_hint=None):
        return None

try:
    from dotenv import load_dotenv
    _dotenv_loaded = load_dotenv(override=True)
except ImportError:
    _dotenv_loaded = False  # python-dotenv not installed - run: pip install python-dotenv
# Load environment variables from .env file if available, otherwise continue without it

MODEL_JSON_PATH = "trained_model.json"
PURPLEAIR_API_READ_KEY = os.getenv("PURPLEAIR_API_KEY", "")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
MAX_SENSOR_AGE_SECONDS = 3600  # ignore PurpleAir sensors that have not reported in the last hour


def _print_startup_diagnostics():
    print("-" * 60)
    print("STARTUP DIAGNOSTICS")
    print(f"  Working directory:      {os.getcwd()}")
    print(f"  .env file found here:   {os.path.exists('.env')}")
    print(f"  python-dotenv loaded:   {_dotenv_loaded}")

    def _status(name, value):
        if not value:
            return "NOT SET (empty)"
        return f"SET ({value[:4]}...{value[-4:]}, {len(value)} chars)"

    print(f"  PURPLEAIR_API_KEY:      {_status('PURPLEAIR_API_KEY', PURPLEAIR_API_READ_KEY)}")
    print(f"  OPENWEATHER_API_KEY:    {_status('OPENWEATHER_API_KEY', OPENWEATHER_API_KEY)}")
    print("-" * 60)

# ------------------------------------------------------------------------------
# 1. MODEL COEFFICIENT LOADER (only PM2.5 feeds the air term; NO2 and O3 are display-only)
# ------------------------------------------------------------------------------
DEFAULT_INTERCEPT = -4.50
DEFAULT_COEFS = {
    "age_over_40": 0.4125,
    "heart": 0.1033,
    "hypertension": 0.2944,
    "diabetes": 0.0785,      # INTERSTROKE OR 1.16 (adjusted) for diabetes vs no diabetes
    "smoke_current": 0.272,
    "smoke_former": 0.026,
    "fam_stroke": 0.1783,
    "fam_smoke": 0.1097,
    "fam_diabetes": 0.0505,  # Proxy for undiagnosed / future diabetes risk (OR ~1.10)
}

# Sex modifies how strongly air pollution affects the cardiovascular system, NOT the baseline
# stroke risk. Women consistently show ~10-30% larger CV response per unit PM2.5 (Miller et al.
# 2007 NEJM - HR 1.24 vs 1.11; Brook et al. 2010 AHA scientific statement; EPA Integrated
# Science Assessment for Particulate Matter, see EPA HERO 7496504). Intersex and
# "Prefer not to say" default to the higher-susceptibility (female) value as the conservative
# choice for an air-quality warning tool.
SEX_AIR_MULTIPLIER = {
    "female":         1.15,
    "male":           1.00,
    "intersex":       1.15,
    "prefer_not_say": 1.15,
}
DEFAULT_AIR = {"pm25_log_rr_per_10ug": 0.01094, "reference_pm25": 5.0}
INTERCEPT = DEFAULT_INTERCEPT
COEFS = dict(DEFAULT_COEFS)
AIR = dict(DEFAULT_AIR)
if os.path.exists(MODEL_JSON_PATH):
    with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
        _loaded = json.load(f)
    INTERCEPT = _loaded.get("intercept", DEFAULT_INTERCEPT)
    COEFS.update({k: v for k, v in _loaded.get("coefficients", {}).items() if k in DEFAULT_COEFS})
    AIR.update(_loaded.get("air", {}))
    if "aqi_scaled" in _loaded.get("coefficients", {}):
        print("[NOTE] trained_model.json is from an older version with an AQI weight; that weight is ignored. "
              "Rerun testing_datasets.py to rebuild it.")
    _loaded_coefs = _loaded.get("coefficients", {})
    if "smoke" in _loaded_coefs and "smoke_current" not in _loaded_coefs:
        print("[NOTE] trained_model.json uses the old single 'smoke' coefficient. Smoking is now a "
              "three-level categorical (never / former / current); using the literature-anchored "
              "defaults for smoke_current and smoke_former instead. Rerun testing_datasets.py to rebuild.")
else:
    print("[WARNING] trained_model.json not found - using the built-in default coefficients.")

LEVEL_THRESHOLDS = [
    (0.12, 5, "#ef4444", "Rest & Recharge Indoors", "🚨 High Environmental Caution", "Your body is working harder today due to outside air. Close windows, turn on indoor air cooling or filtering, and relax comfortably inside. If you feel sudden weakness, dizziness, or shortness of breath, please check in with a doctor or health professional right away."),
    (0.07, 4, "#f97316", "Stay Indoors or Mask Up", "⚠️ Elevated Indoor Caution", "Skip heavier outdoor tasks or workouts today. Stay comfortable inside with clean air, drink fresh water, and keep your regular prescriptions nearby."),
    (0.04, 3, "#f59e0b", "Pace Yourself", "👀 Yellow Caution", "If you have heart or blood pressure concerns, take things slow outside. Avoid long walks along busy roads while the air is hazy or dusty."),
    (0.02, 2, "#10b981", "Looking Safe", "👍 Green Light", "Your body and the outdoor air are in good harmony today. You are free to run errands, play, and go on walks."),
    (0.00, 1, "#10b981", "Prime Conditions", "🌟 Clear Sailing", "Air is crisp and your personal baseline is calm. Enjoy the outdoors, open up the windows, and stay active!"),
]

AQI_LEVEL_RANGES = [
    (50, 1, 2),
    (100, 1, 3),
    (150, 2, 4),
    (200, 3, 5),
    (float("inf"), 4, 5),
]

CARE_CIRCLE_MIN_AQI = 101
SENSITIVE_MIN_AGE = 65
SENSITIVE_RULE_MIN_AQI = 101

LEVEL_INFO = {lvl: (thr, color, label, headline, advisory) for thr, lvl, color, label, headline, advisory in LEVEL_THRESHOLDS}


# ------------------------------------------------------------------------------
# V2 UI MAPPING: AQI 500 scale -> 8-band display + friendly headlines
# The mascot and the "You" dot on the scale both reflect the AQI, split across
# 8 bands that follow the EPA AQI categories:
#   Band 1: AQI   0-50    Good
#   Band 2: AQI  51-100   Moderate
#   Band 3: AQI 101-150   Unhealthy for Sensitive Groups
#   Band 4: AQI 151-200   Unhealthy
#   Band 5: AQI 201-250   Very Unhealthy (lower)
#   Band 6: AQI 251-300   Very Unhealthy (upper)
#   Band 7: AQI 301-400   Hazardous (lower)
#   Band 8: AQI 401-500   Hazardous (upper)
# Sensitive groups (age 65+ or heart disease) get bumped up one band at AQI 101+.
# ------------------------------------------------------------------------------
def aqi_to_display_band(aqi: float, sensitive: bool = False) -> int:
    a = round(aqi)
    if a <= 50:    band = 1
    elif a <= 100: band = 2
    elif a <= 150: band = 3
    elif a <= 200: band = 4
    elif a <= 250: band = 5
    elif a <= 300: band = 6
    elif a <= 400: band = 7
    else:          band = 8
    if sensitive and a >= SENSITIVE_RULE_MIN_AQI:
        band = min(8, band + 1)
    return band


BAND_HEADLINES = {
    1: "Air quality is crystal clear. Get out there and make the most of it!",
    2: "The air is decent today. Nothing to worry about, just keep an eye on it.",
    3: "The air's getting a little funky. Maybe don't overdo it outside.",
    4: "The air is pretty rough today. Best to keep outdoor time to a minimum.",
    5: "Air quality is very unhealthy. Avoid outdoor activity if you can.",
    6: "Air quality is very unhealthy. Stay inside and keep windows closed.",
    7: "Air quality is hazardous. Stay inside, run indoor filtering if you have it.",
    8: "Air quality is extremely hazardous. Stay indoors with sealed windows.",
}


def is_sensitive_group(age: float, heart: bool) -> bool:
    return bool(heart) or age >= SENSITIVE_MIN_AGE


def apply_aqi_guardrails(model_level: int, aqi: float, sensitive: bool = False) -> int:
    aqi_whole = round(aqi)
    for highest_aqi, lowest_level, highest_level in AQI_LEVEL_RANGES:
        if aqi_whole <= highest_aqi:
            level = max(lowest_level, min(highest_level, model_level))
            if sensitive and aqi_whole >= SENSITIVE_RULE_MIN_AQI:
                level = max(level, min(5, lowest_level + 1))
            return level
    return model_level


def meter_probability(prob: float, level: int) -> float:
    low = LEVEL_INFO[level][0]
    if level >= 5:
        return max(low, prob)
    high = LEVEL_INFO[level + 1][0]
    return max(low, min(prob, high - 1e-9))


def should_alert_care_circle(level: int, aqi: float, aqi_estimated: bool = False) -> bool:
    return level >= 4 and round(aqi) >= CARE_CIRCLE_MIN_AQI and not aqi_estimated


# ------------------------------------------------------------------------------
# 2. PURPLEAIR SENSOR INTEGRATION & EPA CALIBRATION
# ------------------------------------------------------------------------------
def pm25_to_aqi(pm: float) -> float:
    breakpoints = [
        (0.0, 9.0, 0.0, 50.0),
        (9.0, 35.4, 51.0, 100.0),
        (35.4, 55.4, 101.0, 150.0),
        (55.4, 125.4, 151.0, 200.0),
        (125.4, 225.4, 201.0, 300.0),
        (225.4, 500.4, 301.0, 500.0),
    ]
    if pm <= 0:
        return 0.0
    for c_low, c_high, i_low, i_high in breakpoints:
        if c_low <= pm < c_high:
            return round(((i_high - i_low) / (c_high - c_low)) * (pm - c_low) + i_low)
    return 500.0


def aqi_to_pm25(aqi: float) -> float:
    breakpoints = [
        (0.0, 9.0, 0.0, 50.0),
        (9.0, 35.4, 51.0, 100.0),
        (35.4, 55.4, 101.0, 150.0),
        (55.4, 125.4, 151.0, 200.0),
        (125.4, 225.4, 201.0, 300.0),
        (225.4, 500.4, 301.0, 500.0),
    ]
    if aqi <= 0:
        return 0.0
    for c_low, c_high, i_low, i_high in breakpoints:
        if aqi <= i_high:
            return max(c_low, c_low + (aqi - i_low) * (c_high - c_low) / (i_high - i_low))
    return 500.4


def get_epa_aqi_category(aqi: float) -> dict:
    if aqi <= 50:
        return {"category": "Fresh & Clean", "color": "#10b981", "bg": "#ecfdf5", "simple_desc": "Clean and fresh air. Perfect for outdoor fun."}
    elif aqi <= 100:
        return {"category": "Fair / Moderate", "color": "#f59e0b", "bg": "#fffbeb", "simple_desc": "Generally fine, though sensitive lungs might feel a tickle."}
    elif aqi <= 150:
        return {"category": "Smoky / Hazy", "color": "#f97316", "bg": "#fff7ed", "simple_desc": "Fine dust particles are elevated. Vulnerable groups should limit time outside."}
    elif aqi <= 200:
        return {"category": "Unhealthy", "color": "#ef4444", "bg": "#fef2f2", "simple_desc": "Dust and smoke particles are elevated today. Staying inside is recommended."}
    elif aqi <= 300:
        return {"category": "Very Unhealthy", "color": "#8b5cf6", "bg": "#f5f3ff", "simple_desc": "Heavy smoke or smog pollution. Seal windows and avoid all outdoor trips."}
    else:
        return {"category": "Hazardous", "color": "#991b1b", "bg": "#fef2f2", "simple_desc": "Very heavy smoke conditions. Run indoor filtration continuously."}


def geocode_address(query: str) -> tuple[float, float, str]:
    q = query.strip()
    headers = {"User-Agent": "PlayfulHealthAir/9.0 (community-check)"}

    # 5-digit all-numeric input -> treat as a US ZIP code, using Nominatim's structured
    # postalcode query. A free-form 'q=10051' search gets matched to a street number in
    # Chicago, which is why typing a NYC ZIP like 10051 previously returned Mount Greenwood, IL.
    if q.isdigit() and len(q) == 5:
        url = f"https://nominatim.openstreetmap.org/search?postalcode={q}&country=United+States&format=json&limit=1"
    else:
        encoded = urllib.parse.quote(q)
        url = f"https://nominatim.openstreetmap.org/search?q={encoded}&format=json&limit=1&countrycodes=us"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # Final fallback: unrestricted free-form search (any country) so odd user input still
    # resolves, rather than hard-failing.
    if not data:
        encoded = urllib.parse.quote(q)
        fallback_url = f"https://nominatim.openstreetmap.org/search?q={encoded}&format=json&limit=1"
        req_fallback = urllib.request.Request(fallback_url, headers=headers)
        with urllib.request.urlopen(req_fallback, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if not data:
            raise ValueError(f"Could not find '{query}'. Try typing a 5-digit zip code or city name.")

    return float(data[0]["lat"]), float(data[0]["lon"]), data[0]["display_name"]


def _sensor_name_is_junk(name: str) -> bool:
    """Heuristic sanity check for a PurpleAir sensor name. PurpleAir sensor names are
    user-chosen, so they can be anything from a real landmark ("PS 149 Rooftop") to a
    test string ("test_do_not_use") or a bare device ID. We show the name to users
    only when it looks like a real place."""
    if not name or not isinstance(name, str):
        return True
    n = name.strip()
    if len(n) < 3 or len(n) > 60:
        return True
    low = n.lower()
    bad_substrings = ("test", "dontuse", "do_not_use", "do not use", "dummy", "temp sensor", "temporary", "ignore")
    if any(s in low for s in bad_substrings):
        return True
    # Needs at least one letter (not purely digits / MAC address / serial number)
    if not any(c.isalpha() for c in n):
        return True
    # If it's mostly digits/punctuation, treat as junk
    letter_frac = sum(1 for c in n if c.isalpha()) / len(n)
    if letter_frac < 0.4:
        return True
    return False


def _search_purpleair_box(lat: float, lon: float, delta: float) -> list:
    """Low-level PurpleAir query inside a bounding box. Returns (fields, data_rows)."""
    params = {
        "fields": "name,latitude,longitude,pm2.5_cf_1,pm2.5_10minute,humidity,last_seen,location_type",
        "location_type": 0,
        "nwlat": lat + delta,
        "nwlng": lon - delta,
        "selat": lat - delta,
        "selng": lon + delta,
    }
    url = f"https://api.purpleair.com/v1/sensors?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"X-API-Key": PURPLEAIR_API_READ_KEY})
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload.get("fields", []), payload.get("data", [])


def _pick_closest_sensor(fields: list, rows: list, lat: float, lon: float):
    """Given PurpleAir rows, pick the closest sensor with a recent reading. Returns (row, idx, dist_deg) or (None, None, None)."""
    if not fields or not rows:
        return None, None, None
    idx = {f: i for i, f in enumerate(fields)}
    closest_row = None
    min_dist = float("inf")
    now = time.time()
    for row in rows:
        if row[idx["pm2.5_10minute"]] is None or row[idx["last_seen"]] is None:
            continue
        if now - row[idx["last_seen"]] > MAX_SENSOR_AGE_SECONDS:
            continue
        s_lat = row[idx["latitude"]]
        s_lon = row[idx["longitude"]]
        dist = math.hypot(s_lat - lat, (s_lon - lon) * math.cos(math.radians(lat)))
        if dist < min_dist:
            min_dist = dist
            closest_row = row
    if closest_row is None:
        return None, None, None
    return closest_row, idx, min_dist


def fetch_purpleair_aqi(lat: float, lon: float) -> tuple[float, str, str, float, float, int, dict]:
    """Returns (aqi, sensor_name, pollutant_display, epa_pm25, humidity, seconds_since_update, fallback_info).

    Progressively widens the bounding box when the initial ~3-mile search comes up empty, so a
    user who types a ZIP with no nearby sensor still gets live data from the nearest sensor
    rather than falling straight through to the long-term neighborhood average. The caller gets
    back a `fallback_info` dict with:
      - used (bool): True if the narrow search failed and we widened the box
      - sensor_name (str|None): PurpleAir sensor display name when it passes the junk check
      - distance_mi (float|None): rough miles from the user's point to the sensor
    """
    if not PURPLEAIR_API_READ_KEY:
        raise ValueError("PurpleAir API key is missing. Set the PURPLEAIR_API_KEY environment variable.")

    # Search widths in degrees. 0.05 ≈ 3 miles (original behavior). Each wider step is ~2-3x the previous radius.
    search_widths = [0.05, 0.15, 0.40, 0.80]
    closest_row = idx = min_dist = None
    width_used = None

    for width in search_widths:
        fields, rows = _search_purpleair_box(lat, lon, width)
        if not rows:
            continue
        candidate_row, candidate_idx, candidate_dist = _pick_closest_sensor(fields, rows, lat, lon)
        if candidate_row is not None:
            closest_row, idx, min_dist = candidate_row, candidate_idx, candidate_dist
            width_used = width
            break

    if closest_row is None:
        raise RuntimeError("No neighborhood air sensors with a recent reading were found close to this spot.")

    sensor_name = closest_row[idx["name"]]
    s_lat = closest_row[idx["latitude"]]
    s_lon = closest_row[idx["longitude"]]
    raw_pm25 = float(closest_row[idx["pm2.5_10minute"]])
    humidity = float(closest_row[idx["humidity"]] or 50.0)
    seconds_ago = int(time.time() - closest_row[idx["last_seen"]])

    epa_pm25 = max(0.5, 0.524 * raw_pm25 - 0.0862 * humidity + 5.75)
    aqi = pm25_to_aqi(epa_pm25)
    pollutant_detail = f"{epa_pm25:.1f} µg/m³"

    # If we had to widen beyond the original 3-mile box, tell the caller so the UI can flag it.
    # 1 degree latitude ≈ 69 miles; this is a rough but adequate conversion for a user-facing label.
    # We pass the sensor's display name through a sanity check since PurpleAir names are user-
    # chosen and sometimes meaningless ("test1", "sensor_a"); we only show names that look
    # like real places to the end user.
    fallback_info = {"used": False, "sensor_name": None, "distance_mi": None}
    if width_used is not None and width_used > 0.05:
        distance_mi = round(min_dist * 69.0, 1)
        clean_name = None if _sensor_name_is_junk(sensor_name) else sensor_name
        fallback_info = {
            "used": True,
            "sensor_name": clean_name,
            "distance_mi": distance_mi,
        }

    return aqi, sensor_name, pollutant_detail, epa_pm25, humidity, seconds_ago, fallback_info


def fetch_openweather_pollutants(lat: float, lon: float) -> dict:
    if not OPENWEATHER_API_KEY:
        raise ValueError("OpenWeatherMap API key is missing. Set the OPENWEATHER_API_KEY environment variable.")

    params = {"lat": lat, "lon": lon, "appid": OPENWEATHER_API_KEY}
    url = f"https://api.openweathermap.org/data/2.5/air_pollution?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url)

    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    if not payload.get("list"):
        return {"pm2_5": None, "o3": None, "no2": None, "pm10": None, "so2": None, "co": None, "owm_aqi_index": None}

    components = payload["list"][0]["components"]
    return {
        "pm2_5": components.get("pm2_5"),
        "o3": components.get("o3"),
        "no2": components.get("no2"),
        "pm10": components.get("pm10"),
        "so2": components.get("so2"),
        "co": components.get("co"),
        "owm_aqi_index": payload["list"][0]["main"]["aqi"],
    }


# ------------------------------------------------------------------------------
# 3. INTERACTIVE LOGISTIC REGRESSION SCORING (Calculates with AQI only)
# ------------------------------------------------------------------------------
def compute_detailed_risk(
    age: int, hypertension: bool, heart: bool, smoke_status: str, fam_smoke: bool, fam_stroke: bool,
    aqi: float, pm25: float | None = None,
    sex: str = "female", diabetes: bool = False, fam_diabetes: bool = False,
) -> tuple[float, int, str, str, str, str, int, float]:
    age_over_40 = max(0.0, (age - 40) / 10.0)
    if pm25 is None:
        pm25 = aqi_to_pm25(aqi)
    h_val = 1.0 if heart else 0.0
    ht_val = 1.0 if hypertension else 0.0
    f_stroke_val = 1.0 if fam_stroke else 0.0
    f_smoke_val = 1.0 if fam_smoke else 0.0
    diabetes_val = 1.0 if diabetes else 0.0
    f_diabetes_val = 1.0 if fam_diabetes else 0.0
    if smoke_status == "current":
        smoke_coef = COEFS["smoke_current"]
    elif smoke_status == "former":
        smoke_coef = COEFS["smoke_former"]
    else:
        smoke_coef = 0.0

    # Sex scales the air-pollution term (women ~15% more susceptible per unit PM2.5).
    # On clean-air days both sexes have the same risk; on polluted days women's effect is larger.
    air_multiplier = SEX_AIR_MULTIPLIER.get(sex, 1.15)
    air_contribution = (
        air_multiplier
        * AIR["pm25_log_rr_per_10ug"]
        * max(0.0, pm25 - AIR["reference_pm25"]) / 10.0
    )

    logit = (
        INTERCEPT
        + COEFS["age_over_40"] * age_over_40
        + COEFS["heart"] * h_val
        + COEFS["hypertension"] * ht_val
        + COEFS["diabetes"] * diabetes_val
        + smoke_coef
        + COEFS["fam_stroke"] * f_stroke_val
        + COEFS["fam_smoke"] * f_smoke_val
        + COEFS["fam_diabetes"] * f_diabetes_val
        + air_contribution
    )
    prob = 1.0 / (1.0 + math.exp(-logit))
    model_level = next(level for threshold, level, *_ in LEVEL_THRESHOLDS if prob >= threshold)
    level = apply_aqi_guardrails(model_level, aqi, is_sensitive_group(age, heart))
    _, color, label, headline, advisory = LEVEL_INFO[level]

    return prob, level, color, label, headline, advisory, model_level, meter_probability(prob, level)


def format_seconds_ago(seconds: int | None) -> str:
    if seconds is None:
        return ""
    if seconds < 60:
        return f"updated {seconds}s ago"
    mins = seconds // 60
    if mins < 60:
        return f"updated {mins} min ago"
    hrs = mins // 60
    return f"updated {hrs}h ago"


# ------------------------------------------------------------------------------
# 4. V2 FRONTEND TEMPLATE (Figma-matched redesign)
# ------------------------------------------------------------------------------
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-title" content="PionAir">
  <meta name="theme-color" content="#ffffff">
  <title>Pionair - Health & Air Checker</title>
  <link rel="icon" type="image/png" href="/favicon.png">
  <link rel="apple-touch-icon" href="/favicon.png">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #ffffff;
      --surface: #f6f6f4;
      --ink: #0f0f10;
      --ink-soft: #6b6b70;
      --border: #e8e6e0;
      --pill-good: #e8f5ea;        --pill-good-dot: #2fae58;
      --pill-moderate: #fff1d6;    --pill-moderate-dot: #e8a500;
      --pill-sensitive: #ffe6d4;   --pill-sensitive-dot: #e07a25;
      --pill-rough: #ffdcd4;       --pill-rough-dot: #d9382a;
      --radius: 18px;
      --radius-lg: 26px;
    }
    * { box-sizing: border-box; -webkit-font-smoothing: antialiased; -webkit-tap-highlight-color: transparent; }
    html, body {
      margin: 0; padding: 0; background: var(--bg);
      font-family: 'Figtree', -apple-system, system-ui, 'Segoe UI', sans-serif;
      color: var(--ink);
      min-height: 100vh;
    }
    .wrap { max-width: 460px; margin: 0 auto; padding: 18px 0 32px; }

    /* ---------- intake ---------- */
    .intake-pad { padding: 20px 22px 28px; }
    .intake-title { font-size: 26px; font-weight: 800; letter-spacing: -0.01em; margin: 10px 0 6px; line-height: 1.2; }
    .intake-sub { font-size: 13px; color: var(--ink-soft); margin-bottom: 22px; line-height: 1.45; }
    .q { font-size: 14px; font-weight: 700; margin: 22px 0 10px; }
    .input {
      width: 100%; border: 1px solid var(--border); background: #fff;
      border-radius: 14px; padding: 14px 16px; font-size: 15px;
      font-family: inherit; color: var(--ink);
    }
    .input:focus { outline: none; border-color: var(--ink); }
    .choice-label {
      display: flex; align-items: center; gap: 12px;
      margin-bottom: 10px; cursor: pointer; font-weight: 500;
      border: 1px solid var(--border); background: #fff;
      border-radius: 14px; padding: 14px 16px; font-size: 15px;
      transition: border-color 0.15s, background 0.15s;
      position: relative;
    }
    .choice-label input {
      position: absolute; opacity: 0; pointer-events: none;
    }
    .box {
      width: 18px; height: 18px; border: 1.5px solid #c7c5bf; border-radius: 5px;
      display: inline-flex; align-items: center; justify-content: center;
      background: #fff; flex-shrink: 0;
    }
    .box.radio { border-radius: 50%; }
    .choice-label input:checked ~ .box { background: var(--ink); border-color: var(--ink); color: #fff; }
    .choice-label input:checked ~ .box::after { content: '✓'; font-size: 12px; line-height: 1; color: #fff; }
    .choice-label input:checked ~ .box.radio::after { content: ''; width: 8px; height: 8px; background: #fff; border-radius: 50%; }
    .choice-label:has(input:checked) { border-color: var(--ink); }
    .row-two { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .row-three { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
    .row-three .choice-label { font-size: 13px; padding: 12px 10px; justify-content: center; }
    .cta {
      width: 100%; margin-top: 26px; background: var(--ink); color: #fff;
      border: none; border-radius: 999px; padding: 16px; font-size: 16px;
      font-weight: 700; font-family: inherit; cursor: pointer;
    }
    .cta:disabled { background: #94a3b8; cursor: not-allowed; }
    #status { margin-top: 14px; font-size: 14px; font-weight: 600; color: var(--ink-soft); text-align: center; }
    .unavailable-box {
      text-align: left; background: #fff; border: 1.5px solid var(--border);
      border-radius: 16px; padding: 16px 18px; margin: 12px 0;
      color: var(--ink); font-size: 14px; line-height: 1.5;
    }
    .unavailable-title { font-size: 16px; font-weight: 800; margin-bottom: 6px; }
    .unavailable-box ol { padding-left: 20px; margin: 8px 0; }
    .unavailable-box li { margin: 4px 0; }
    .geo-recover-actions {
      display: flex; gap: 10px; margin-top: 14px; flex-wrap: wrap;
    }
    .geo-recover-btn {
      flex: 1 1 auto; min-width: 140px;
      font-family: inherit; font-size: 14px; font-weight: 700;
      padding: 10px 14px; border-radius: 999px;
      border: 1.5px solid var(--ink); background: #fff; color: var(--ink);
      cursor: pointer; transition: background 0.15s;
    }
    .geo-recover-btn:hover { background: #f6f6f4; }
    .geo-recover-btn.primary { background: var(--ink); color: #fff; }
    .geo-recover-btn.primary:hover { background: #2a2a2a; }
    .geo-reload-block {
      margin: 14px 0; padding: 12px 14px;
      background: #fef9c3; border-left: 3px solid #eab308; border-radius: 8px;
      font-size: 13px; line-height: 1.5;
    }
    .geo-reload-block p { margin: 6px 0; }
    .geo-reload-block ol { margin: 6px 0; padding-left: 20px; }
    .geo-reload-block .geo-recover-btn { margin-top: 10px; display: inline-block; width: auto; }
    .geo-test-wrap {
      margin-top: 14px; padding-top: 12px;
      border-top: 1px dashed var(--border);
    }
    .geo-test-out {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px; margin-top: 8px; color: #333;
      word-break: break-all; min-height: 1em;
    }
    .geo-diag {
      margin-top: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px; color: #777; opacity: 0.75;
    }

    /* ---------- results ---------- */
    #result { display: none; }
    .top-header { padding: 8px 20px 0; display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
    .top-header > div:first-child { min-width: 0; flex: 1 1 auto; }
    .loc { font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
    #res-location { word-break: break-word; }
    .loc-time { font-size: 12px; color: var(--ink-soft); margin-top: 2px; }

    /* Right-side action cluster: refresh + edit live side-by-side at matching size */
    .header-actions {
      display: flex; align-items: center; gap: 8px; flex-shrink: 0;
    }
    .menu-btn, .refresh-btn {
      background: none; border: none; cursor: pointer;
      width: 44px; height: 44px; display: flex; align-items: center; justify-content: center;
      padding: 0; border-radius: 50%;
      transition: background 0.15s;
      flex-shrink: 0;
    }
    .menu-btn:hover, .refresh-btn:hover { background: #f0efea; }
    .menu-btn:disabled, .refresh-btn:disabled { opacity: 0.4; cursor: not-allowed; }
    .menu-btn svg, .refresh-btn svg {
      width: 24px; height: 24px; stroke: var(--ink); fill: none;
      stroke-width: 2.3; stroke-linecap: round; stroke-linejoin: round;
    }
    .refresh-btn.spinning svg { animation: spin 0.9s linear infinite; }
    @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    @media (max-width: 480px) {
      .top-header { gap: 12px; padding-right: 16px; }
      .header-actions { gap: 6px; }
    }
    .headline {
      padding: 18px 28px 0; font-size: 23px; font-weight: 800;
      line-height: 1.25; letter-spacing: -0.01em; text-align: center;
    }
    .mascot-wrap {
      display: flex; justify-content: center; align-items: center;
      margin: 24px 0 10px; padding: 0 24px;
    }
    .mascot-wrap img {
      width: 82%; max-width: 320px; display: block;
      background: transparent; border: none; outline: none; box-shadow: none;
    }

    /* ---------- 4 metric tiles ---------- */
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      padding: 8px 20px 0;
    }
    @media (max-width: 460px) { .metrics { grid-template-columns: repeat(2, 1fr); } }
    .metric {
      background: #fff;
      border: 1.5px solid var(--border);
      border-radius: 18px;
      padding: 14px 10px 12px;
      text-align: center;
    }
    .metric.highlight { border-width: 2px; }
    .metric-label {
      font-size: 11px; font-weight: 700; color: var(--ink-soft);
      letter-spacing: 0.04em; text-transform: uppercase; margin-bottom: 4px;
    }
    .metric-value { font-size: 26px; font-weight: 800; line-height: 1.15; letter-spacing: -0.02em; }
    .metric-unit { font-size: 11px; color: var(--ink-soft); margin-top: 2px; font-weight: 600; }
    .metric-desc { font-size: 11.5px; color: var(--ink-soft); margin-top: 6px; font-weight: 600; }
    .metric.aqi .metric-desc { font-weight: 700; color: var(--ink); }
    .info-dot {
      display: inline-flex; width: 16px; height: 16px; border-radius: 50%;
      background: #e3e3e3; color: #555; font-size: 11px; align-items: center;
      justify-content: center; font-weight: 700;
      border: none; padding: 0; cursor: pointer;
      font-family: 'Figtree', inherit; line-height: 1;
      transition: background 0.15s;
    }
    .info-dot:hover, .info-dot:focus-visible { background: #d4d4d4; outline: none; }
    .metric-label-row { display: flex; align-items: center; gap: 4px; margin-bottom: 4px; }
    .metric-label-row .metric-label { margin-bottom: 0; }

    /* Info popover — small floating bubble anchored below the tapped icon */
    #info-pop {
      position: fixed; z-index: 1000; max-width: 280px;
      background: #0f0f10; color: #fff; padding: 12px 14px;
      border-radius: 12px; font-size: 13px; line-height: 1.45; font-weight: 500;
      box-shadow: 0 8px 24px rgba(0,0,0,0.25);
      display: none;
    }
    #info-pop::after {
      content: ''; position: absolute; top: -6px; left: var(--arrow-x, 20px);
      width: 12px; height: 12px; background: #0f0f10; transform: rotate(45deg);
    }

    .card {
      margin: 22px 20px 0; background: #fff; border: 1px solid var(--border);
      border-radius: var(--radius-lg); padding: 22px 20px;
    }
    .card-title { font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 6px; margin-bottom: 4px; }
    .scale-row { position: relative; margin: 30px 0 6px; }
    .markers {
      position: absolute; left: 0; right: 0; top: -26px; height: 22px;
      font-size: 11px; font-weight: 700; color: var(--ink);
    }
    .markers span {
      position: absolute; transform: translateX(-50%); text-align: center;
      white-space: nowrap; transition: left 0.4s ease;
    }
    .markers span::after { content: '•'; display: block; font-size: 14px; line-height: 10px; margin-top: 2px; }
    .scale {
      display: grid; grid-template-columns: repeat(8, 1fr); height: 28px;
      border-radius: 8px; overflow: hidden; gap: 2px;
    }
    .scale div { display: flex; align-items: center; justify-content: center; font-size: 11px; font-weight: 700; color: #1a1a1a; }
    .s1 { background: #1f9e4e; } .s2 { background: #7ec93b; } .s3 { background: #c7e237; }
    .s4 { background: #ffe44a; } .s5 { background: #ffb13a; } .s6 { background: #ff7a2a; }
    .s7 { background: #e34522; color: #fff; } .s8 { background: #a01c0f; color: #fff; }
    .scale-ends { display: flex; justify-content: space-between; font-size: 12px; color: var(--ink-soft); margin-top: 6px; font-weight: 500; }
    .scale-help { font-size: 13px; margin-top: 18px; line-height: 1.55; color: #333; }
    .scale-help b { display: block; margin-bottom: 6px; font-size: 14px; }
    .nyc-card { margin: 18px 20px 0; background: var(--surface); border-radius: var(--radius-lg); padding: 18px; }
    .nyc-card h4 { margin: 0 0 10px; font-size: 14px; font-weight: 800; display: flex; align-items: center; gap: 6px; }
    .nyc-card p { margin: 0 0 10px; font-size: 13px; color: #333; line-height: 1.5; }
    .nyc-card p:last-of-type { margin-bottom: 0; }
    .nyc-card .caveat {
      font-size: 11px; color: var(--ink-soft); margin-top: 12px;
      padding: 10px 12px; background: #fff; border-radius: 12px; line-height: 1.5;
    }

    .inline-note {
      font-size: 12px; color: var(--ink-soft); background: #f2f2f0;
      border-radius: 12px; padding: 10px 14px; margin: 14px 20px 0; line-height: 1.5;
    }

    .share-row {
      margin: 20px 20px 0; padding: 18px 0 0;
      border-top: 1px solid var(--border);
    }
    .share-heading {
      font-size: 15px; font-weight: 700; margin-bottom: 4px;
    }
    .share-sub {
      font-size: 13px; color: var(--ink-soft); margin-bottom: 14px; line-height: 1.4;
    }
    .share-btn {
      width: 100%;
      background: var(--ink); color: #fff; border: none;
      border-radius: 999px; padding: 15px 20px;
      font-size: 15px; font-weight: 700; cursor: pointer;
      font-family: inherit;
      display: flex; align-items: center; justify-content: center; gap: 10px;
    }
    .share-btn:disabled { background: #94a3b8; cursor: not-allowed; }
    .share-btn svg { width: 18px; height: 18px; }
    /* Visually hidden text that remains accessible to screen readers */
    .visually-hidden {
      position: absolute !important; width: 1px; height: 1px;
      padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0);
      white-space: nowrap; border: 0;
    }

    .share-toast {
      position: fixed; bottom: 32px; left: 50%; transform: translateX(-50%);
      background: #0f0f10; color: #fff; padding: 12px 20px;
      border-radius: 999px; font-size: 14px; font-weight: 600;
      opacity: 0; transition: opacity 0.2s;
      pointer-events: none; z-index: 10000;
    }
    .share-toast.show { opacity: 1; }

    /* hidden share card renderer (off-screen) */
    #share-card {
      position: absolute; left: -99999px; top: 0;
      width: 1080px; height: 920px;
      font-family: 'Figtree', sans-serif;
      color: #0f0f10;
      background: linear-gradient(180deg, #ffffff 0%, #f7faf8 100%);
      padding: 36px 48px 28px;
      box-sizing: border-box;
      display: flex; flex-direction: column;
    }
    #share-card .sc-top { display: flex; justify-content: space-between; align-items: flex-start; }
    #share-card .sc-loc-wrap { display: flex; flex-direction: column; gap: 4px; }
    #share-card .sc-loc-label { font-size: 24px; font-weight: 800; color: #6b6b70; letter-spacing: 0.12em; text-transform: uppercase; }
    #share-card .sc-loc-name { font-size: 42px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
    #share-card .sc-pill {
      display: inline-flex; align-items: center; gap: 10px;
      background: #f0efea; color: #0f0f10;
      padding: 12px 20px; border-radius: 999px;
      font-size: 22px; font-weight: 800;
      margin-top: 10px; align-self: flex-start;
    }
    #share-card .sc-badge {
      background: #0f0f10; color: #fff; padding: 10px 18px; border-radius: 999px;
      font-size: 15px; font-weight: 700; display: inline-flex; align-items: center; gap: 8px;
    }
    #share-card .sc-badge .dot { width: 8px; height: 8px; background: #2fae58; border-radius: 50%; display: inline-block; }
    #share-card .sc-mascot-wrap { display: flex; justify-content: center; margin: 16px 0 8px; }
    #share-card .sc-mascot-wrap img { width: 280px; height: auto; display: block; }
    #share-card .sc-headline { font-size: 32px; font-weight: 800; line-height: 1.25; letter-spacing: -0.02em; text-align: center; padding: 0 24px; margin-top: 4px; }
    #share-card .sc-scale-card {
      margin-top: 10px; background: #fff; border: 2px solid #e8e6e0;
      border-radius: 20px; padding: 16px 22px;
    }
    #share-card .sc-scale-title { display: flex; flex-direction: column; gap: 2px; margin-bottom: 24px; }
    #share-card .sc-scale-small { font-size: 14px; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: #6b6b70; }
    #share-card .sc-scale-big { font-size: 20px; font-weight: 800; letter-spacing: -0.01em; color: #0f0f10; }
    #share-card .sc-scale-row { position: relative; }
    #share-card .sc-markers {
      position: absolute; left: 0; right: 0; top: -26px; height: 22px;
      font-size: 15px; font-weight: 800; color: #0f0f10;
    }
    #share-card .sc-markers span {
      position: absolute; transform: translateX(-50%); text-align: center; white-space: nowrap;
    }
    #share-card .sc-markers span::after { content: '•'; display: block; font-size: 18px; line-height: 10px; margin-top: 2px; }
    #share-card .sc-scale {
      display: grid; grid-template-columns: repeat(8, 1fr);
      height: 34px; border-radius: 10px; overflow: hidden; gap: 2px;
    }
    #share-card .sc-scale div { display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; color: #1a1a1a; }
    #share-card .sc-s1 { background: #1f9e4e; } #share-card .sc-s2 { background: #7ec93b; }
    #share-card .sc-s3 { background: #c7e237; } #share-card .sc-s4 { background: #ffe44a; }
    #share-card .sc-s5 { background: #ffb13a; } #share-card .sc-s6 { background: #ff7a2a; }
    #share-card .sc-s7 { background: #e34522; color: #fff; } #share-card .sc-s8 { background: #a01c0f; color: #fff; }
    #share-card .sc-scale-ends { display: flex; justify-content: space-between; font-size: 14px; color: #6b6b70; margin-top: 6px; font-weight: 700; }
    #share-card .sc-metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 10px; }
    #share-card .sc-metric {
      background: #fff; border: 2px solid #e8e6e0; border-radius: 18px;
      padding: 14px 8px 12px; text-align: center;
    }
    #share-card .sc-metric.sc-aqi { border-width: 3px; }
    #share-card .sc-m-label { font-size: 13px; font-weight: 700; color: #6b6b70; letter-spacing: 0.05em; text-transform: uppercase; margin-bottom: 2px; }
    #share-card .sc-m-val { font-size: 38px; font-weight: 900; line-height: 1.1; letter-spacing: -0.02em; }
    #share-card .sc-m-unit { font-size: 12px; color: #6b6b70; margin-top: 2px; font-weight: 600; }
    #share-card .sc-m-desc { font-size: 13px; color: #0f0f10; margin-top: 4px; font-weight: 700; }
    #share-card .sc-footer {
      margin-top: auto; display: flex; justify-content: space-between; align-items: center;
      padding-top: 18px; border-top: 1.5px dashed #d8d6d0;
    }
    #share-card .sc-brand-name { font-size: 30px; font-weight: 900; letter-spacing: -0.03em; }
    #share-card .sc-brand-tag { font-size: 15px; font-weight: 600; color: #6b6b70; line-height: 1.3; }
    #share-card .sc-brand-url {
      font-size: 17px; font-weight: 800; color: #0f0f10;
      background: #fff; border: 2px solid #0f0f10;
      padding: 10px 16px; border-radius: 999px;
    }
    #share-card .sc-disclaimer {
      margin-top: 14px; text-align: center;
      font-size: 16px; font-weight: 700; color: #4a4a50; line-height: 1.35;
    }
    #share-card .sc-disclaimer b {
      color: #c0392b; font-weight: 900; font-size: 18px; letter-spacing: 0.01em;
    }

    .sources {
      margin: 16px 20px 24px; font-size: 11px; color: var(--ink-soft);
      line-height: 1.55; padding: 12px 14px; background: #f2f2f0; border-radius: 12px;
    }

    /* ---------- care-circle modal ---------- */
    .modal-overlay {
      position: fixed; inset: 0; background: rgba(15, 23, 42, 0.45);
      backdrop-filter: blur(5px); display: none; justify-content: center;
      align-items: center; z-index: 9999; animation: fadeIn 0.25s ease-out;
    }
    .modal-dialog {
      background: #fff; padding: 30px 26px; border-radius: 26px; max-width: 420px;
      width: 90%; text-align: center; box-shadow: 0 20px 45px -10px rgba(0,0,0,0.25);
      animation: popUp 0.28s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    }
    .modal-icon { font-size: 42px; margin-bottom: 10px; line-height: 1; }
    .modal-title { font-size: 20px; font-weight: 800; color: var(--ink); margin-bottom: 8px; }
    .modal-body { font-size: 15px; font-weight: 500; color: #475569; line-height: 1.55; margin-bottom: 20px; }
    .duration-options { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px; }
    .duration-btn {
      padding: 13px 10px; background: #f8fafc; border: 1px solid var(--border);
      border-radius: 14px; font-size: 14px; font-weight: 600; color: var(--ink);
      cursor: pointer; font-family: inherit;
    }
    .duration-btn:hover { background: #eef2ff; border-color: var(--ink); }
    .modal-primary-btn {
      width: 100%; padding: 14px; background: var(--ink); color: #fff; border: none;
      border-radius: 999px; font-weight: 700; font-size: 15px; cursor: pointer; font-family: inherit;
    }
    @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
    @keyframes popUp { from { opacity: 0; transform: scale(0.94); } to { opacity: 1; transform: scale(1); } }

    @media (max-width: 460px) { .wrap { padding: 8px 0 24px; } }
  </style>
</head>
<body>
<div class="wrap">

  <!-- INTAKE VIEW -->
  <main id="intake" aria-labelledby="intake-title">
    <div class="intake-pad">
      <h1 class="intake-title" id="intake-title">PionAir Health Checker</h1>
      <p class="intake-sub">See how clean your neighborhood air is and get simple tips tailored to you.</p>

      <div class="q" id="q-age">1. What is your age?</div>
      <input class="input" type="number" id="age" value="50" min="18" max="120"
             aria-labelledby="q-age" aria-describedby="age-hint">
      <span id="age-hint" class="visually-hidden">Enter a number between 18 and 120.</span>

      <div class="q" id="q-sex">2. What is your sex?</div>
      <div class="row-two" role="radiogroup" aria-labelledby="q-sex">
        <label class="choice-label"><input type="radio" name="sex" value="female" checked><span class="box radio" aria-hidden="true"></span> Female</label>
        <label class="choice-label"><input type="radio" name="sex" value="male"><span class="box radio" aria-hidden="true"></span> Male</label>
      </div>
      <div class="row-two" style="margin-top: 8px;" role="radiogroup" aria-labelledby="q-sex">
        <label class="choice-label"><input type="radio" name="sex" value="intersex"><span class="box radio" aria-hidden="true"></span> Intersex</label>
        <label class="choice-label"><input type="radio" name="sex" value="prefer_not_say"><span class="box radio" aria-hidden="true"></span> Prefer not to say</label>
      </div>

      <div class="q" id="q-conditions">3. Tap any health conditions you have:</div>
      <div role="group" aria-labelledby="q-conditions">
        <label class="choice-label"><input type="checkbox" id="hypertension"><span class="box" aria-hidden="true"></span> High Blood Pressure</label>
        <label class="choice-label"><input type="checkbox" id="heart"><span class="box" aria-hidden="true"></span> Heart Conditions (chest pain or prior heart issues)</label>
        <label class="choice-label"><input type="checkbox" id="diabetes"><span class="box" aria-hidden="true"></span> Diabetes</label>
        <label class="choice-label"><input type="checkbox" id="fam_stroke"><span class="box" aria-hidden="true"></span> Family History of Stroke</label>
        <label class="choice-label"><input type="checkbox" id="fam_diabetes"><span class="box" aria-hidden="true"></span> Family History of Diabetes</label>
        <label class="choice-label"><input type="checkbox" id="fam_smoke"><span class="box" aria-hidden="true"></span> Secondhand Smoke (someone smokes at home)</label>
      </div>

      <div class="q" id="q-smoke">4. What is your smoking status?</div>
      <div role="radiogroup" aria-labelledby="q-smoke">
        <label class="choice-label"><input type="radio" name="smoke_status" value="never" checked><span class="box radio" aria-hidden="true"></span> Never smoked tobacco</label>
        <label class="choice-label"><input type="radio" name="smoke_status" value="former"><span class="box radio" aria-hidden="true"></span> Used to smoke (quit 5+ years ago)</label>
        <label class="choice-label"><input type="radio" name="smoke_status" value="current"><span class="box radio" aria-hidden="true"></span> I currently smoke tobacco</label>
      </div>

      <div class="q" id="q-ac">5. Do you have air conditioning indoors?</div>
      <div class="row-two" role="radiogroup" aria-labelledby="q-ac">
        <label class="choice-label"><input type="radio" name="has_ac" value="yes" checked><span class="box radio" aria-hidden="true"></span> Yes, I have A/C</label>
        <label class="choice-label"><input type="radio" name="has_ac" value="no"><span class="box radio" aria-hidden="true"></span> No A/C</label>
      </div>

      <div class="q" id="q-loc">6. Where are you?</div>
      <div class="row-three" role="radiogroup" aria-labelledby="q-loc">
        <label class="choice-label"><input type="radio" name="loc_mode" value="address" checked onchange="toggleMode()"><span class="box radio" aria-hidden="true"></span> ZIP/City</label>
        <label class="choice-label"><input type="radio" name="loc_mode" value="device" onchange="toggleMode()"><span class="box radio" aria-hidden="true"></span> Phone GPS</label>
        <label class="choice-label"><input type="radio" name="loc_mode" value="manual" onchange="toggleMode()"><span class="box radio" aria-hidden="true"></span> Manual AQI</label>
      </div>
      <div id="address-box" style="margin-top: 10px;">
        <input class="input" type="text" id="address_input"
               placeholder="e.g. 10044 or Roosevelt Island, NY" value="10044"
               aria-label="ZIP code or city for the air quality check">
      </div>
      <div id="manual-aqi-box" style="margin-top: 10px; display: none;">
        <input class="input" type="number" id="manual_aqi_input"
               placeholder="Type AQI (0-500)" value="200" min="0" max="500"
               aria-label="Manual Air Quality Index value between 0 and 500">
      </div>

      <button class="cta" id="submit-btn" onclick="evaluateRisk()"
              aria-label="Check my personalized air safety score">Check My Air Safety Score</button>
      <div id="status" role="status" aria-live="polite" aria-atomic="true"></div>
    </div>
  </main>

  <!-- RESULTS VIEW -->
  <main id="result" aria-label="Your personalized air quality results" aria-hidden="true">
    <div class="top-header">
      <div>
        <div class="loc" role="heading" aria-level="2">
          <span id="res-location" aria-label="Location">--</span>
        </div>
        <div class="loc-time">
          <span id="res-updated" aria-label="Last updated"></span><span id="res-sep" style="display:none;" aria-hidden="true"> · </span><span id="res-station" aria-label="Sensor source"></span>
        </div>
      </div>
      <nav class="header-actions" aria-label="Results actions">
        <button class="refresh-btn" id="refresh-btn" onclick="refreshResult()" title="Refresh air data" aria-label="Refresh air data from sensors">
          <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 11-2.12-9.36L23 10"/></svg>
        </button>
        <button class="menu-btn" onclick="goBack()" title="Edit your answers" aria-label="Edit your answers and start over">
          <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z"/></svg>
        </button>
      </nav>
    </div>

    <div class="headline" id="res-headline" role="status" aria-live="polite" aria-atomic="true">--</div>

    <div class="mascot-wrap">
      <img id="mascot" src="/mascot_l4.png" alt="PionAir mascot showing your current air exposure level">
    </div>

    <div class="metrics" role="list" aria-label="Current air quality readings">
      <div class="metric aqi highlight" id="aqi-metric" role="listitem" aria-labelledby="aqi-label aqi-num">
        <div class="metric-label-row">
          <div class="metric-label" id="aqi-label">AQI</div>
          <button type="button" class="info-dot" data-info="aqi" aria-label="More information about the Air Quality Index">i</button>
        </div>
        <div class="metric-value" id="aqi-num" style="color:#10b981;">--</div>
        <div class="metric-desc" id="aqi-desc">--</div>
      </div>
      <div class="metric" role="listitem" aria-labelledby="pm25-label pm25-num">
        <div class="metric-label-row">
          <div class="metric-label" id="pm25-label">PM2.5</div>
          <button type="button" class="info-dot" data-info="pm25" aria-label="More information about PM2.5 fine particle pollution">i</button>
        </div>
        <div class="metric-value" id="pm25-num" style="color:#6366f1;">--</div>
        <div class="metric-unit" aria-hidden="true">µg/m³</div>
        <div class="metric-desc" id="pm25-src"></div>
      </div>
      <div class="metric" role="listitem" aria-labelledby="o3-label o3-num">
        <div class="metric-label" id="o3-label">Ozone (O₃)</div>
        <div class="metric-value" id="o3-num" style="color:#0d9488;" aria-label="Ozone value in micrograms per cubic meter">--</div>
        <div class="metric-unit" aria-hidden="true">µg/m³</div>
      </div>
      <div class="metric" role="listitem" aria-labelledby="no2-label no2-num">
        <div class="metric-label" id="no2-label">NO₂</div>
        <div class="metric-value" id="no2-num" style="color:#0ea5e9;" aria-label="Nitrogen dioxide value in micrograms per cubic meter">--</div>
        <div class="metric-unit" aria-hidden="true">µg/m³</div>
      </div>
    </div>

    <section class="card" aria-labelledby="tolerance-card-title">
      <div class="card-title" id="tolerance-card-title">Air quality index tolerance level <button type="button" class="info-dot" data-info="tolerance" aria-label="More information about your personalized tolerance level">i</button></div>
      <div class="scale-row" role="img" id="tolerance-scale" aria-label="Personal tolerance scale from 1 safe to 8 harmful">
        <div class="markers">
          <span id="mark-you" style="left: 43.75%;" aria-label="Your current position on the scale">You</span>
        </div>
        <div class="scale" aria-hidden="true">
          <div class="s1">1</div><div class="s2">2</div><div class="s3">3</div><div class="s4">4</div>
          <div class="s5">5</div><div class="s6">6</div><div class="s7">7</div><div class="s8">8</div>
        </div>
      </div>
      <div class="scale-ends" aria-hidden="true"><span>Safe</span><span>Harmful</span></div>
      <div class="scale-help">
        <b>How to interpret your AQI Tolerance Level</b>
        <span id="scale-help-text" aria-live="polite">--</span>
      </div>
    </section>

    <div class="inline-note" id="sensitive-note" role="note" style="display:none;">You are in a group the EPA lists as sensitive to particle pollution (age 65 or older, or heart disease), so your alert level is one step higher when the AQI is 101 or above.</div>
    <div class="inline-note" id="aqi-estimated-note" role="note" style="display:none;">No live sensor found nearby — this score uses the typical level for your neighborhood, not today's air.</div>
    <div class="inline-note" id="sensor-fallback-note" role="note" style="display:none;"><span aria-hidden="true">📍 </span><span id="sensor-fallback-text"></span></div>

    <section class="nyc-card" id="nyc-card" style="display:none;" aria-labelledby="nyc-card-title">
      <h4 id="nyc-card-title"><span aria-hidden="true">🏙️ </span>Your neighborhood, long term</h4>
      <p id="nyc-pm">--</p>
      <p id="nyc-cv">--</p>
      <div class="caveat">Neighborhood PM2.5 is a yearly average from the NYC Health Department's air quality data (NYC Open Data, "Air Quality"). These long-term background figures do not change your score.</div>
    </section>

    <section class="share-row" aria-labelledby="share-heading">
      <div class="share-heading" id="share-heading">Share your air check</div>
      <div class="share-sub">Send your personalized air quality card to friends or family over Messages, email, or anywhere else.</div>
      <button class="share-btn" id="share-btn" onclick="shareResult()" aria-label="Share your personalized air quality card">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">
          <path d="M4 12v8a2 2 0 002 2h12a2 2 0 002-2v-8"/>
          <polyline points="16 6 12 2 8 6"/>
          <line x1="12" y1="2" x2="12" y2="15"/>
        </svg>
        <span id="share-btn-label">Share my result</span>
      </button>
    </section>

    <footer class="sources" aria-label="Data sources">
      Sources: AQI and PM2.5 come from the nearest PurpleAir sensor as a rolling 10-minute average and drive your score. Ozone and NO₂ are modeled estimates from OpenWeatherMap, shown for context only, and show N/A when unavailable.
    </footer>
  </main>
</div>

<!-- Hidden share card used by html2canvas to generate the PNG -->
<div id="share-card" aria-hidden="true">
  <div class="sc-top">
    <div class="sc-loc-wrap">
      <div class="sc-loc-label">Air check · for you</div>
      <div class="sc-loc-name" id="sc-loc-name">Your area</div>
      <div class="sc-pill">✨ <span>Personalized for your health profile</span></div>
    </div>
    <div class="sc-badge"><span class="dot"></span><span id="sc-badge-text">Live sensor</span></div>
  </div>
  <div class="sc-mascot-wrap"><img id="sc-mascot" src="/mascot_l1.png" alt=""></div>
  <div class="sc-headline" id="sc-headline">--</div>
  <div class="sc-scale-card">
    <div class="sc-scale-title">
      <div class="sc-scale-small">Your personalized</div>
      <div class="sc-scale-big">Air quality tolerance level</div>
    </div>
    <div class="sc-scale-row">
      <div class="sc-markers"><span id="sc-you" style="left: 6.25%;">You</span></div>
      <div class="sc-scale">
        <div class="sc-s1">1</div><div class="sc-s2">2</div><div class="sc-s3">3</div><div class="sc-s4">4</div>
        <div class="sc-s5">5</div><div class="sc-s6">6</div><div class="sc-s7">7</div><div class="sc-s8">8</div>
      </div>
    </div>
    <div class="sc-scale-ends"><span>Safe</span><span>Harmful</span></div>
  </div>
  <div class="sc-metrics">
    <div class="sc-metric sc-aqi" id="sc-aqi-metric">
      <div class="sc-m-label">AQI</div>
      <div class="sc-m-val" id="sc-aqi-num" style="color:#10b981;">--</div>
      <div class="sc-m-desc" id="sc-aqi-desc">--</div>
    </div>
    <div class="sc-metric">
      <div class="sc-m-label">PM2.5</div>
      <div class="sc-m-val" id="sc-pm25-num" style="color:#6366f1;">--</div>
      <div class="sc-m-unit">µg/m³</div>
    </div>
    <div class="sc-metric">
      <div class="sc-m-label">Ozone (O₃)</div>
      <div class="sc-m-val" id="sc-o3-num" style="color:#0d9488;">--</div>
      <div class="sc-m-unit">µg/m³</div>
    </div>
    <div class="sc-metric">
      <div class="sc-m-label">NO₂</div>
      <div class="sc-m-val" id="sc-no2-num" style="color:#0ea5e9;">--</div>
      <div class="sc-m-unit">µg/m³</div>
    </div>
  </div>
  <div class="sc-footer">
    <div>
      <div class="sc-brand-name">PionAir</div>
      <div class="sc-brand-tag">Personalized NYC air quality,<br>built around you.</div>
    </div>
    <div class="sc-brand-url" id="sc-url">pionair.onrender.com</div>
  </div>
  <div class="sc-disclaimer">
    <b>Not medical advice.</b> PionAir is a research prototype. It is not clinically validated — talk to a healthcare professional about anything concerning your health.
  </div>
</div>

<!-- Toast for share status -->
<div class="share-toast" id="share-toast" role="status" aria-live="polite" aria-atomic="true">Copied to clipboard</div>

<!-- Info popover (shared across all "i" icons) -->
<div id="info-pop" role="tooltip" aria-live="polite"></div>

<!-- html2canvas for generating the share-card PNG -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js"></script>

<!-- Care circle modal -->
<div class="modal-overlay" id="safety-modal" role="dialog" aria-modal="true"
     aria-labelledby="modal-title" aria-describedby="modal-body" aria-hidden="true">
  <div class="modal-dialog">
    <div class="modal-icon" id="modal-icon" aria-hidden="true">💙</div>
    <h2 class="modal-title" id="modal-title">Checking In On You</h2>
    <div class="modal-body" id="modal-body"></div>
    <div id="modal-action-area" role="group" aria-label="Modal actions"></div>
  </div>
</div>

<script>
let currentEvaluatedAQI = 50;
let lastResult = null;   // stores the last displayResults payload, for the share card
let lastPayload = null;  // stores the last API request payload, for the refresh button

// ---------- Info-icon popovers ----------
// Tapping any .info-dot shows a shared popover with the text below. Tapping the
// same icon again, pressing Escape, or tapping anywhere else closes it.
const INFO_TEXTS = {
  aqi: "The U.S. EPA Air Quality Index (0–500) summarizes how clean or polluted the air is. 0–50 is good, 51–100 moderate, 101+ increasingly unhealthy. PionAir uses your nearest PurpleAir sensor's 10-minute average.",
  pm25: "PM2.5 is fine particle pollution — soot, smoke, and dust smaller than 2.5 micrometers. It can travel deep into the lungs and bloodstream. Driven by traffic, cooking, construction, and wildfires. The EPA considers 12 µg/m³ the long-term healthy limit.",
  tolerance: "Your tolerance level combines today's air quality with your personal risk factors (age, sex, conditions, smoking, family history). The 1–8 scale tells you how much today's air affects you specifically, not just the general population. A higher number means your body is more sensitive to current conditions.",
};

function hideInfoPop() {
  const pop = document.getElementById('info-pop');
  pop.style.display = 'none';
  pop.dataset.anchor = '';
}

function showInfoPop(btn) {
  const key = btn.dataset.info;
  const text = INFO_TEXTS[key];
  if (!text) return;
  const pop = document.getElementById('info-pop');

  // If popover is already open for this icon, close it (toggle behavior).
  if (pop.style.display === 'block' && pop.dataset.anchor === key) {
    hideInfoPop();
    return;
  }

  pop.textContent = text;
  pop.dataset.anchor = key;
  pop.style.display = 'block';

  // Position below the button, clamped to the viewport.
  const rect = btn.getBoundingClientRect();
  const popW = pop.offsetWidth;
  const vw = window.innerWidth;
  let left = rect.left + (rect.width / 2) - (popW / 2);
  left = Math.max(12, Math.min(left, vw - popW - 12));
  const top = rect.bottom + 10;
  pop.style.left = left + 'px';
  pop.style.top = top + 'px';

  // Position the little arrow so it points at the button center.
  const arrowX = rect.left + (rect.width / 2) - left - 6;
  pop.style.setProperty('--arrow-x', arrowX + 'px');
}

document.addEventListener('click', (e) => {
  const btn = e.target.closest('.info-dot');
  if (btn) {
    e.stopPropagation();
    showInfoPop(btn);
    return;
  }
  // Click outside any info-dot: close the popover.
  if (document.getElementById('info-pop').style.display === 'block') {
    hideInfoPop();
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') hideInfoPop();
});

window.addEventListener('scroll', hideInfoPop, true);
window.addEventListener('resize', hideInfoPop);

function toggleMode() {
  const mode = document.querySelector('input[name="loc_mode"]:checked').value;
  document.getElementById('address-box').style.display = mode === 'address' ? 'block' : 'none';
  document.getElementById('manual-aqi-box').style.display = mode === 'manual' ? 'block' : 'none';
  // When the user picks Phone GPS, fire a prefetch so Safari's permission prompt
  // appears while they're still thinking about the submit button, not after they
  // tap it. The result goes into cachedPosition and is reused at submit time.
  if (mode === 'device') {
    prefetchLocation();
  }
}

function closeSafetyModal() {
  const modal = document.getElementById('safety-modal');
  modal.style.display = 'none';
  modal.setAttribute('aria-hidden', 'true');
}

function checkTimeOutside(minutes) {
  let maxSafeMinutes = 60;
  if (currentEvaluatedAQI > 200) maxSafeMinutes = 30;
  else if (currentEvaluatedAQI > 150) maxSafeMinutes = 60;
  else maxSafeMinutes = 120;

  const titleEl = document.getElementById('modal-title');
  const iconEl = document.getElementById('modal-icon');
  const bodyEl = document.getElementById('modal-body');
  const actionArea = document.getElementById('modal-action-area');

  if (minutes > maxSafeMinutes) {
    iconEl.textContent = '🕊️';
    titleEl.textContent = 'Care Update Sent';
    bodyEl.textContent = "You may have been exposed to unhealthy air today — we sent a message to your loved one to check in on you.";
  } else {
    iconEl.textContent = '🏡';
    titleEl.textContent = 'Safe & Sound Inside';
    bodyEl.textContent = "The weather isn't ideal outside. We're glad you stayed inside today!";
  }
  actionArea.innerHTML = '<button class="modal-primary-btn" onclick="closeSafetyModal()" aria-label="Close this check-in message">Got It, Thanks!</button>';
}

function handleHighRiskAlert(hasAC, aqi) {
  currentEvaluatedAQI = aqi;
  const modal = document.getElementById('safety-modal');
  const iconEl = document.getElementById('modal-icon');
  const titleEl = document.getElementById('modal-title');
  const bodyEl = document.getElementById('modal-body');
  const actionArea = document.getElementById('modal-action-area');

  if (hasAC) {
    iconEl.textContent = '🌤️';
    titleEl.textContent = 'Quick Outdoor Check-In';
    bodyEl.textContent = "How long did you spend outside?";
    actionArea.innerHTML = `
      <div class="duration-options" role="group" aria-label="How long were you outside today">
        <button class="duration-btn" onclick="checkTimeOutside(15)" aria-label="I was outside under 30 minutes">Under 30 mins</button>
        <button class="duration-btn" onclick="checkTimeOutside(45)" aria-label="I was outside 30 to 60 minutes">30 – 60 mins</button>
        <button class="duration-btn" onclick="checkTimeOutside(90)" aria-label="I was outside 1 to 2 hours">1 – 2 hours</button>
        <button class="duration-btn" onclick="checkTimeOutside(150)" aria-label="I was outside over 2 hours">Over 2 hours</button>
      </div>
    `;
  } else {
    iconEl.textContent = '🕊️';
    titleEl.textContent = 'Safety Check-In';
    bodyEl.textContent = "Take it easy today — you may be at risk of exposure to unhealthy air.";
    actionArea.innerHTML = '<button class="modal-primary-btn" onclick="closeSafetyModal()" aria-label="Acknowledge the safety message">I Understand</button>';
  }
  modal.style.display = 'flex';
  modal.setAttribute('aria-hidden', 'false');
}

function goBack() {
  const resultEl = document.getElementById('result');
  const intakeEl = document.getElementById('intake');
  resultEl.style.display = 'none';
  resultEl.setAttribute('aria-hidden', 'true');
  intakeEl.style.display = 'block';
  intakeEl.setAttribute('aria-hidden', 'false');
  document.getElementById('status').textContent = '';
  window.scrollTo({ top: 0, behavior: 'smooth' });
  // Return focus to the top of the intake form for screen readers.
  document.getElementById('age').focus();
}

async function refreshResult() {
  if (!lastPayload) return;
  const btn = document.getElementById('refresh-btn');
  btn.classList.add('spinning');
  btn.disabled = true;
  try {
    // For GPS mode, grab fresh coordinates so a user walking around gets a fresh sensor fix.
    // Uses the same Safari-friendly options (low accuracy, 20s timeout, 2-min cache) as the
    // initial submit. Silent failure keeps the cached coords so refresh still works offline.
    if (lastPayload.lat != null && lastPayload.lon != null
        && lastPayload.manual_aqi == null && lastPayload.query == null) {
      try {
        const pos = await requestPosition({
          enableHighAccuracy: false,
          timeout: 20000,
          maximumAge: POSITION_CACHE_MS,
        });
        lastPayload.lat = pos.coords.latitude;
        lastPayload.lon = pos.coords.longitude;
        cachedPosition = pos;
        cachedPositionTs = Date.now();
      } catch (e) {
        // keep the cached coords if the user denies or it times out
      }
    }

    const response = await fetch('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(lastPayload)
    });
    const data = await response.json();
    if (data.kind === 'unavailable') {
      showToast("Couldn't refresh — air data unavailable");
      return;
    }
    if (data.error) {
      showToast('Refresh failed: ' + data.error);
      return;
    }
    displayResults(data);
  } catch (err) {
    console.error('Refresh failed:', err);
    showToast('Refresh failed — try again');
  } finally {
    btn.classList.remove('spinning');
    btn.disabled = false;
  }
}

function displayResults(data) {
  lastResult = data;
  // Swap views (also flip aria-hidden so screen readers only see the live view)
  const intakeEl = document.getElementById('intake');
  const resultEl = document.getElementById('result');
  intakeEl.style.display = 'none';
  intakeEl.setAttribute('aria-hidden', 'true');
  resultEl.style.display = 'block';
  resultEl.setAttribute('aria-hidden', 'false');
  window.scrollTo({ top: 0, behavior: 'instant' });

  // Location + sensor + time (fully reset each time so no stale text survives an edit)
  document.getElementById('res-location').textContent = data.location_label || '';
  document.getElementById('res-updated').textContent  = data.updated_ago    || '';
  document.getElementById('res-station').textContent  = data.station        || '';
  document.getElementById('res-sep').style.display    = (data.updated_ago && data.station) ? 'inline' : 'none';

  // Headline & mascot (descriptive alt text so screen-reader users know which mascot variant is shown)
  document.getElementById('res-headline').textContent = data.headline_friendly || data.headline;
  document.getElementById('mascot').src = `/mascot_l${data.display_band}.png`;
  const bandWord = ['', 'very safe', 'safe', 'fair', 'moderate', 'unhealthy', 'very unhealthy', 'hazardous', 'extremely hazardous'][data.display_band] || `band ${data.display_band}`;
  document.getElementById('mascot').alt = `PionAir mascot showing a ${bandWord} air exposure level for you`;

  // Update the tolerance scale's aria-label with the user's position
  const scaleEl = document.getElementById('tolerance-scale');
  if (scaleEl) scaleEl.setAttribute('aria-label', `Your tolerance level is ${data.display_band} out of 8, where 1 is safe and 8 is harmful`);

  // AQI tile - highlighted with EPA category color/text
  const aqiNum = document.getElementById('aqi-num');
  const aqiDesc = document.getElementById('aqi-desc');
  const aqiMetric = document.getElementById('aqi-metric');
  aqiNum.textContent = Math.round(data.aqi);
  aqiNum.style.color = data.epa_category.color;
  aqiDesc.textContent = data.epa_category.category;
  aqiMetric.style.borderColor = data.epa_category.color;

  // Pollutant values (same colors as original app)
  const p = data.pollutants || {};
  document.getElementById('pm25-num').textContent = p.pm2_5 != null ? p.pm2_5.toFixed(1) : 'N/A';
  document.getElementById('o3-num').textContent  = p.o3    != null ? p.o3.toFixed(1)    : 'N/A';
  document.getElementById('no2-num').textContent = p.no2   != null ? p.no2.toFixed(1)   : 'N/A';

  // PM2.5 source label
  const pmSrc = document.getElementById('pm25-src');
  if (data.pm25_source === 'live')              pmSrc.textContent = 'live sensor';
  else if (data.pm25_source === 'neighborhood') pmSrc.textContent = 'neighborhood avg';
  else if (data.pm25_source === 'manual')       pmSrc.textContent = 'from manual AQI';
  else pmSrc.textContent = '';

  // "You" marker on scale
  document.getElementById('mark-you').style.left = data.you_pct + '%';

  // Scale help text
  document.getElementById('scale-help-text').textContent = data.advisory;

  // Notes
  document.getElementById('sensitive-note').style.display      = data.sensitive_rule_active ? 'block' : 'none';
  document.getElementById('aqi-estimated-note').style.display  = data.aqi_estimated         ? 'block' : 'none';

  // Nearest-sensor fallback notification: shown when PurpleAir had to widen the search
  // beyond the ~3-mile box around the user's ZIP to find a working sensor. We show the
  // sensor's name when it passes a junk check on the backend, otherwise distance only.
  const sf = data.sensor_fallback;
  const sfNote = document.getElementById('sensor-fallback-note');
  if (sf && sf.used) {
    let msg;
    if (sf.sensor_name && sf.distance_mi != null) {
      msg = `No sensor in your ZIP code — using "${sf.sensor_name}" (about ${sf.distance_mi} miles away), the nearest working sensor.`;
    } else if (sf.sensor_name) {
      msg = `No sensor in your ZIP code — using "${sf.sensor_name}", the nearest working sensor.`;
    } else if (sf.distance_mi != null) {
      msg = `No sensor found in your immediate area — these results come from the nearest working sensor, about ${sf.distance_mi} miles from you.`;
    } else {
      msg = "No sensor found in your immediate area — these results come from the nearest working sensor.";
    }
    document.getElementById('sensor-fallback-text').textContent = msg;
    sfNote.style.display = 'block';
  } else {
    sfNote.style.display = 'none';
  }

  // NYC card
  const nyc = data.nyc_context;
  const nycCard = document.getElementById('nyc-card');
  if (nyc) {
    document.getElementById('nyc-pm').textContent =
      `${nyc.name}: average PM2.5 of ${nyc.pm25_annual_mean} µg/m³ (${nyc.pm25_period}). NYC overall: ${nyc.citywide_pm25} µg/m³.`;
    const cvEl = document.getElementById('nyc-cv');
    if (nyc.cv_burden_per_100k != null) {
      cvEl.textContent = `Modeled PM2.5-related heart & blood vessel hospitalizations (age 40+): about ${nyc.cv_burden_per_100k} per 100,000 adults per year (${nyc.cv_period} estimate).`;
      cvEl.style.display = 'block';
    } else {
      cvEl.style.display = 'none';
    }
    nycCard.style.display = 'block';
  } else {
    nycCard.style.display = 'none';
  }

  // Care circle alert
  if (data.care_circle_alert) {
    const hasAC = document.querySelector('input[name="has_ac"]:checked').value === 'yes';
    handleHighRiskAlert(hasAC, data.aqi);
  }
}

async function evaluateRisk() {
  const btn = document.getElementById('submit-btn');
  const status = document.getElementById('status');
  const mode = document.querySelector('input[name="loc_mode"]:checked').value;

  btn.disabled = true;
  status.textContent = 'Connecting with nearby neighborhood sensors...';

  const basePayload = {
    age: parseInt(document.getElementById('age').value, 10),
    sex: document.querySelector('input[name="sex"]:checked').value,
    hypertension: document.getElementById('hypertension').checked,
    heart: document.getElementById('heart').checked,
    diabetes: document.getElementById('diabetes').checked,
    fam_diabetes: document.getElementById('fam_diabetes').checked,
    smoke_status: document.querySelector('input[name="smoke_status"]:checked').value,
    fam_smoke: document.getElementById('fam_smoke').checked,
    fam_stroke: document.getElementById('fam_stroke').checked,
    has_ac: document.querySelector('input[name="has_ac"]:checked').value === 'yes'
  };

  try {
    let payload = { ...basePayload };
    if (mode === 'address') {
      const q = document.getElementById('address_input').value.trim();
      if (!q) throw new Error('Please enter a zip code or city name.');
      payload.query = q;
    } else if (mode === 'device') {
      status.textContent = 'Getting phone GPS coordinates...';
      const pos = await getGeolocationWithFallback();
      payload.lat = pos.coords.latitude;
      payload.lon = pos.coords.longitude;
    } else if (mode === 'manual') {
      const manualVal = parseFloat(document.getElementById('manual_aqi_input').value);
      if (isNaN(manualVal) || manualVal < 0) throw new Error('Please enter a valid AQI number (0 to 500).');
      payload.manual_aqi = manualVal;
    }

    lastPayload = payload;   // remember for the refresh button
    const response = await fetch('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await response.json();
    if (data.kind === 'unavailable') {
      status.innerHTML = `
        <div class="unavailable-box">
          <div class="unavailable-title">😷 PionAir isn't working right now</div>
          <p>We couldn't load live air quality data for this location, so we can't give you a result. Please try again later.</p>
        </div>`;
      return;
    }
    if (data.error) throw new Error(data.error);

    status.textContent = '';
    displayResults(data);
  } catch (err) {
    // Geolocation errors get a custom recovery UI with a jump-to-ZIP action.
    if (err && err.isGeolocationError) {
      status.innerHTML = buildGeoErrorHTML(err);
    } else {
      status.textContent = 'Notice: ' + err.message;
    }
  } finally {
    btn.disabled = false;
  }
}

// ---------- Geolocation helpers ----------
// Safari (both iOS and macOS) is the strictest major browser for geolocation.
// Specific Safari quirks we handle:
//   - High-accuracy requests often hang indefinitely → always default to LOW accuracy
//     (wifi/IP triangulation), which is plenty for a neighborhood air-quality lookup.
//   - Safari's permission prompt can take 3-5 seconds to appear on the first request,
//     and the timer runs through it → use a generous 20-second timeout.
//   - Short timeouts (<10s) cause the request to abort while the user is still
//     reading the permission dialog, producing a misleading "permission denied" state.
//   - Safari respects maximumAge aggressively → we prefetch on radio-click so the
//     submit-time call returns instantly from cache.
//   - Permissions API (navigator.permissions.query) is supported on Safari 16+,
//     so we query it first to detect denied state before firing the real call.

let cachedPosition = null;   // last successful fix, used so submit never waits.
let cachedPositionTs = 0;    // when cachedPosition was recorded (epoch ms).
const POSITION_CACHE_MS = 2 * 60 * 1000;  // 2-minute reuse window

function isSafari() {
  const ua = navigator.userAgent;
  return /^((?!chrome|android|crios|fxios|edg).)*safari/i.test(ua);
}

function isIOS() {
  return /iPad|iPhone|iPod/.test(navigator.userAgent)
      || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

// Call getCurrentPosition with Safari-friendly options.
// Returns a promise that resolves to a GeolocationPosition.
function requestPosition(opts) {
  return new Promise((resolve, reject) => {
    navigator.geolocation.getCurrentPosition(resolve, reject, opts);
  });
}

// Last raw geolocation error, surfaced in the recovery UI so a user can
// tell permission-denied (1) apart from unavailable (2) and timeout (3).
let lastGeoError = null;

// Prefetch handler fired the moment the user taps the "Phone GPS" radio.
// CRITICAL: On Safari, getCurrentPosition MUST be called synchronously inside a
// user-gesture callback. Any `await` before the call breaks the gesture and
// Safari silently suppresses the permission prompt. That is why the previous
// version "never asked" — the permissions.query await ate the gesture.
// This version calls getCurrentPosition DIRECTLY with no awaits before it.
function prefetchLocation() {
  if (!navigator.geolocation) return;
  if (!window.isSecureContext && location.hostname !== 'localhost') return;

  navigator.geolocation.getCurrentPosition(
    (pos) => {
      cachedPosition = pos;
      cachedPositionTs = Date.now();
      lastGeoError = null;
    },
    (err) => {
      // Record for diagnostics but don't bother the user yet — the submit path
      // will try again and surface the recovery UI then.
      lastGeoError = { code: err.code, message: err.message, when: Date.now() };
    },
    { enableHighAccuracy: false, timeout: 20000, maximumAge: POSITION_CACHE_MS }
  );
}

// Used at submit time. Returns a promise that resolves to a position or rejects
// with a tagged Error (isGeolocationError=true, code=…). No `await` before the
// getCurrentPosition call, so the gesture carries through on Safari.
function getGeolocationWithFallback() {
  return new Promise((resolve, reject) => {
    if (!navigator.geolocation) {
      const e = new Error("This browser doesn't expose location services.");
      e.isGeolocationError = true;
      e.code = -1;
      return reject(e);
    }
    if (!window.isSecureContext && location.hostname !== 'localhost') {
      const e = new Error("Location requires a secure (HTTPS) connection.");
      e.isGeolocationError = true;
      e.code = -2;
      return reject(e);
    }

    // Serve from the prefetch cache instantly when fresh. This is the happy
    // path on Safari: prefetch fired on radio-click, cache is filled, and we
    // never call getCurrentPosition at submit time.
    if (cachedPosition && (Date.now() - cachedPositionTs) < POSITION_CACHE_MS) {
      return resolve(cachedPosition);
    }

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        cachedPosition = pos;
        cachedPositionTs = Date.now();
        lastGeoError = null;
        resolve(pos);
      },
      (err) => {
        lastGeoError = { code: err.code, message: err.message, when: Date.now() };
        const e = new Error(err.message || "Could not get your location.");
        e.isGeolocationError = true;
        e.code = err.code || 2;
        reject(e);
      },
      { enableHighAccuracy: false, timeout: 20000, maximumAge: POSITION_CACHE_MS }
    );
  });
}

// Direct test button handler — fires getCurrentPosition with ZERO wrappers,
// ZERO awaits, no permissions query, nothing. If this doesn't prompt or doesn't
// return, the problem is definitively outside our JS: OS Location Services off,
// Safari Private Browsing, or a cached denial that needs a page reload.
function testGpsDirect() {
  const out = document.getElementById('gps-test-output');
  if (!navigator.geolocation) {
    out.textContent = "navigator.geolocation is undefined in this browser.";
    return;
  }
  out.textContent = "Calling getCurrentPosition directly…";
  const start = Date.now();
  navigator.geolocation.getCurrentPosition(
    (pos) => {
      cachedPosition = pos;
      cachedPositionTs = Date.now();
      lastGeoError = null;
      out.textContent = `✓ Got location in ${Date.now() - start}ms: ${pos.coords.latitude.toFixed(4)}, ${pos.coords.longitude.toFixed(4)} (accuracy ±${Math.round(pos.coords.accuracy)}m). GPS is working — try submitting now.`;
    },
    (err) => {
      lastGeoError = { code: err.code, message: err.message, when: Date.now() };
      const codeName = { 1: "PERMISSION_DENIED", 2: "POSITION_UNAVAILABLE", 3: "TIMEOUT" }[err.code] || `code ${err.code}`;
      out.textContent = `✗ Failed after ${Date.now() - start}ms: ${codeName} — "${err.message}"`;
    },
    { enableHighAccuracy: false, timeout: 20000, maximumAge: 0 }
  );
}

function buildGeoErrorHTML(err) {
  let title, body;

  // Safari-specific: when a user has "already allowed" the site but it still fails,
  // the cached denial state in the page needs clearing with a hard reload. We show
  // this block above every Safari error because it's the most common fix and the
  // one users don't guess on their own.
  const safariResetBlock = (isSafari() || isIOS()) ? `
    <div class="geo-reload-block">
      <b>Already enabled location in Safari settings but still getting an error?</b>
      <p>Safari holds the old "blocked" state in this page until you hard-reload. Try this now:</p>
      <ol>
        ${isIOS()
          ? `<li><b>Close this tab fully</b> (swipe it off the tab switcher) and reopen the URL.</li>
             <li>If it still fails: Settings → Safari → scroll to <b>Clear History and Website Data</b>, then return here and try again.</li>
             <li>Make sure <b>Settings → Privacy & Security → Location Services</b> is on AND <b>Safari Websites</b> is set to <i>Ask</i> or <i>Allow</i>.</li>`
          : `<li>Press <b>Cmd + Option + R</b> for a hard reload (not just Cmd + R).</li>
             <li>If it still fails: <b>Safari → Settings → Privacy → Manage Website Data</b>, search for this site, Remove it, reload.</li>
             <li>Make sure <b>System Settings → Privacy & Security → Location Services</b> is on AND Safari is in the allow list.</li>`}
      </ol>
      <button class="geo-recover-btn" onclick="location.reload(true)" aria-label="Reload this page">Hard reload now</button>
    </div>` : '';

  if (err.code === 1) {  // PERMISSION_DENIED
    title = "Location access is blocked";
    body = `<p>Safari is reporting this site as blocked from using location, even if your settings say otherwise.</p>` + safariResetBlock;
  } else if (err.code === 2) {  // POSITION_UNAVAILABLE
    title = "Device can't determine your location";
    body = `<p>Permission looks fine, but your device can't figure out where it is right now. On a Mac this usually means <b>System Settings → Privacy & Security → Location Services</b> is off, or Safari isn't in its allow list.</p>` + safariResetBlock;
  } else if (err.code === 3) {  // TIMEOUT
    title = "Location is taking too long";
    body = `<p>We waited 20 seconds and Safari never returned a position. This can happen indoors on wifi, or when Safari's permission dialog was ignored. Tap <i>Try again</i>, or use ZIP code.</p>` + safariResetBlock;
  } else if (err.code === -2) {
    title = "Location needs HTTPS";
    body = `<p>Your browser only allows GPS on secure (HTTPS) connections. Switch to the ZIP code option below.</p>`;
  } else if (err.code === -1) {
    title = "This browser doesn't support GPS";
    body = `<p>Your browser doesn't expose location services. Try switching to ZIP code — no need to redo the form.</p>`;
  } else {
    title = "Couldn't determine your location";
    body = `<p>Your device couldn't figure out where it is right now. Tap <i>Try again</i>, or switch to ZIP code entry.</p>` + safariResetBlock;
  }

  const errorRaw = lastGeoError
    ? `<div class="geo-diag">Debug: code=${lastGeoError.code}, message="${lastGeoError.message}"</div>`
    : '';

  return `
    <div class="unavailable-box" role="alert">
      <div class="unavailable-title">📍 ${title}</div>
      ${body}
      <div class="geo-recover-actions">
        <button class="geo-recover-btn primary" onclick="evaluateRisk()" aria-label="Try getting location again">Try again</button>
        <button class="geo-recover-btn" onclick="switchToZipMode()" aria-label="Switch to ZIP code entry">Use ZIP code instead</button>
      </div>
      <div class="geo-test-wrap">
        <button class="geo-recover-btn" onclick="testGpsDirect()" aria-label="Run a direct GPS diagnostic">Test GPS directly</button>
        <div class="geo-test-out" id="gps-test-output"></div>
      </div>
      ${errorRaw}
    </div>`;
}

function switchToZipMode() {
  document.querySelector('input[name="loc_mode"][value="address"]').checked = true;
  toggleMode();
  document.getElementById('status').textContent = '';
  document.getElementById('address_input').focus();
}

// ---------- Share card generation ----------
function showToast(msg) {
  const toast = document.getElementById('share-toast');
  toast.textContent = msg;
  toast.classList.add('show');
  setTimeout(() => toast.classList.remove('show'), 2500);
}

function populateShareCard(data) {
  // Location: pull the short piece before the first comma (e.g. "Manhattan, NY, ..." -> "Manhattan, NY")
  const locBits = (data.location_label || '').split(',');
  const shortLoc = locBits.length >= 2
    ? `${locBits[0].trim()}, ${locBits[1].trim()}`
    : (data.location_label || 'Your area');
  document.getElementById('sc-loc-name').textContent = shortLoc;

  // Badge
  let badge = 'Live sensor';
  if (data.aqi_estimated) badge = 'Neighborhood avg';
  else if (data.pm25_source === 'manual') badge = 'Manual input';
  document.getElementById('sc-badge-text').textContent = badge;

  // Mascot + headline
  document.getElementById('sc-mascot').src = `/mascot_l${data.display_band}.png`;
  document.getElementById('sc-headline').textContent = data.headline_friendly || data.label || '';

  // You position on scale
  document.getElementById('sc-you').style.left = (data.you_pct) + '%';

  // AQI tile (+ EPA color border)
  const aqiNum = document.getElementById('sc-aqi-num');
  const aqiDesc = document.getElementById('sc-aqi-desc');
  const aqiMetric = document.getElementById('sc-aqi-metric');
  aqiNum.textContent = Math.round(data.aqi);
  aqiNum.style.color = data.epa_category.color;
  aqiDesc.textContent = data.epa_category.category;
  aqiMetric.style.borderColor = data.epa_category.color;
  aqiMetric.style.background = data.epa_category.bg || '#fff';

  // Other pollutants
  const p = data.pollutants || {};
  document.getElementById('sc-pm25-num').textContent = p.pm2_5 != null ? p.pm2_5.toFixed(1) : 'N/A';
  document.getElementById('sc-o3-num').textContent  = p.o3    != null ? p.o3.toFixed(1)    : 'N/A';
  document.getElementById('sc-no2-num').textContent = p.no2   != null ? p.no2.toFixed(1)   : 'N/A';

  // URL — use current host so sharing works from any deployment
  document.getElementById('sc-url').textContent = window.location.hostname || 'pionair';
}

async function renderShareCardToBlob() {
  const node = document.getElementById('share-card');
  // Render at 2x for sharp image
  const canvas = await html2canvas(node, {
    scale: 2,
    backgroundColor: '#ffffff',
    useCORS: true,
    logging: false,
    width: 1080,
    height: 920,
  });
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

async function shareResult() {
  const btn = document.getElementById('share-btn');
  const label = document.getElementById('share-btn-label');
  if (!lastResult) {
    showToast('Run an air check first');
    return;
  }
  if (typeof html2canvas === 'undefined') {
    showToast('Sharing tool still loading — try again in a moment');
    return;
  }

  btn.disabled = true;
  label.textContent = 'Preparing card…';

  try {
    populateShareCard(lastResult);

    // Give the browser a tick to render the populated card and load the mascot
    await new Promise(r => setTimeout(r, 80));
    const mascotImg = document.getElementById('sc-mascot');
    if (!mascotImg.complete) {
      await new Promise(r => { mascotImg.onload = r; mascotImg.onerror = r; });
    }

    const blob = await renderShareCardToBlob();
    const file = new File([blob], 'pionair-air-check.png', { type: 'image/png' });

    const text = `My personalized air quality check from PionAir. ${window.location.href}`;

    // Try native share with file first
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({
          files: [file],
          title: 'My PionAir air check',
          text: text,
        });
        label.textContent = 'Share my result';
        btn.disabled = false;
        return;
      } catch (e) {
        if (e.name === 'AbortError') {
          label.textContent = 'Share my result';
          btn.disabled = false;
          return;
        }
        // fall through to download
      }
    }

    // Fallback: download the image
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'pionair-air-check.png';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast('Saved — share the image anywhere!');
  } catch (err) {
    console.error('Share failed:', err);
    showToast('Could not generate card — try again');
  } finally {
    label.textContent = 'Share my result';
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


# ------------------------------------------------------------------------------
# 5. SERVER DISPATCH
# ------------------------------------------------------------------------------
class DataUnavailable(Exception):
    """Live air data is unavailable and there is no safe fallback."""


class AppHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # Serve the favicon / browser-tab logo
        if self.path == '/favicon.png' or self.path == '/favicon.ico':
            try:
                with open('favicon.png', 'rb') as f:
                    data = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'image/png')
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'public, max-age=86400')
                self.end_headers()
                self.wfile.write(data)
                return
            except FileNotFoundError:
                self.send_error(404)
                return

        # Serve the 8 mascot PNGs
        if self.path.startswith('/mascot_') and self.path.endswith('.png'):
            filename = self.path.lstrip('/')
            safe = ''.join(c for c in filename if c.isalnum() or c in '._-')
            if safe == filename:
                try:
                    with open(safe, 'rb') as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/png')
                    self.send_header('Content-Length', str(len(data)))
                    self.send_header('Cache-Control', 'public, max-age=86400')
                    self.end_headers()
                    self.wfile.write(data)
                    return
                except FileNotFoundError:
                    self.send_error(404)
                    return

        # Main page
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/evaluate":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))

            try:
                age = payload.get("age")
                if isinstance(age, bool) or not isinstance(age, (int, float)) or not (18 <= age <= 120):
                    raise ValueError("Please enter an age between 18 and 120.")
                ctx = None
                aqi_estimated = False
                live_pm25 = None
                model_pm25 = None
                pm25_source = "live"
                seconds_ago = None
                sensor_fallback = {"used": False, "sensor_name": None, "distance_mi": None}
                if "manual_aqi" in payload:
                    aqi = float(payload["manual_aqi"])
                    label = f"Manual Input (AQI {aqi:.0f})"
                    station = "User Simulated Entry"
                    if aqi <= 50:
                        approx_pm = (aqi / 50.0) * 9.0
                    elif aqi <= 100:
                        approx_pm = 9.0 + ((aqi - 50.0) / 50.0) * 26.4
                    elif aqi <= 150:
                        approx_pm = 35.4 + ((aqi - 100.0) / 50.0) * 20.0
                    elif aqi <= 200:
                        approx_pm = 55.4 + ((aqi - 150.0) / 50.0) * 70.0
                    else:
                        approx_pm = 125.4 + ((aqi - 200.0) / 100.0) * 100.0
                    pollutant = f"{approx_pm:.1f} µg/m³"
                    pollutants = {"pm2_5": approx_pm, "o3": None, "no2": None, "pm10": None, "so2": None, "co": None, "owm_aqi_index": None}
                    model_pm25 = approx_pm
                    used_fallback_pollutants = True
                    pm25_source = "manual"
                else:
                    if "query" in payload:
                        lat, lon, label = geocode_address(payload["query"])
                    else:
                        lat = payload["lat"]
                        lon = payload["lon"]
                        label = f"Your Location ({lat:.3f}, {lon:.3f})"

                    ctx = nyc_context(lat, lon, zip_hint=payload.get("query"))

                    try:
                        aqi, station, pollutant, epa_pm25, humidity, seconds_ago, sensor_fallback = fetch_purpleair_aqi(lat, lon)
                        live_pm25 = epa_pm25
                    except Exception as sensor_exc:
                        if not ctx:
                            raise DataUnavailable(str(sensor_exc)) from sensor_exc
                        print(f"[PurpleAir] {sensor_exc} -> using NYC neighborhood average for {ctx['name']}")
                        epa_pm25 = ctx["pm25_annual_mean"]
                        aqi = pm25_to_aqi(epa_pm25)
                        station = f"{ctx['name']} neighborhood average (no live sensor)"
                        pollutant = f"{epa_pm25:.1f} µg/m³"
                        humidity = None
                        aqi_estimated = True
                        pm25_source = "neighborhood"

                    model_pm25 = epa_pm25

                    try:
                        pollutants = fetch_openweather_pollutants(lat, lon)
                        used_fallback_pollutants = False
                    except Exception:
                        pollutants = {"pm2_5": epa_pm25, "o3": None, "no2": None, "pm10": None, "so2": None, "co": None, "owm_aqi_index": None}
                        used_fallback_pollutants = True

                    pollutants["pm2_5"] = epa_pm25

                prob, level, color, label_text, headline, advisory, model_level, meter_prob = compute_detailed_risk(
                    payload["age"],
                    payload["hypertension"],
                    payload["heart"],
                    payload.get("smoke_status", "never"),
                    payload["fam_smoke"],
                    payload["fam_stroke"],
                    aqi,
                    model_pm25,
                    sex=payload.get("sex", "female"),
                    diabetes=bool(payload.get("diabetes", False)),
                    fam_diabetes=bool(payload.get("fam_diabetes", False)),
                )

                # Mascot + "You" dot both reflect the 500-AQI scale, bumped 1 step for sensitive groups
                sensitive_now = is_sensitive_group(payload["age"], payload["heart"])
                display_band = aqi_to_display_band(aqi, sensitive=sensitive_now)
                you_pct = (display_band - 0.5) / 8.0 * 100.0
                headline_friendly = BAND_HEADLINES.get(display_band, "")
                # Personal tolerance score: 0-10 scale derived from the model's raw probability.
                # Higher = more sensitive to air pollution. Moves with every input toggle (diabetes,
                # sex, smoking, etc.) so users can see the effect of each risk factor directly.
                tolerance_score = round(min(10.0, prob * 100), 1)

                resp = {
                    "location_label": label,
                    "aqi": aqi,
                    "station": station,
                    "pollutant": pollutant,
                    "epa_category": get_epa_aqi_category(aqi),
                    "pollutants": pollutants,
                    "pollutants_estimated": used_fallback_pollutants,
                    "probability": prob,
                    "meter_probability": meter_prob,
                    "model_level": model_level,
                    "guardrail_applied": level != model_level,
                    "care_circle_alert": should_alert_care_circle(level, aqi, aqi_estimated),
                    "sensitive_group": is_sensitive_group(payload["age"], payload["heart"]),
                    "sensitive_rule_active": is_sensitive_group(payload["age"], payload["heart"]) and round(aqi) >= SENSITIVE_RULE_MIN_AQI,
                    "pm25_used": model_pm25,
                    "pm25_source": pm25_source,
                    "level": level,
                    "color": color,
                    "label": label_text,
                    "headline": headline,
                    "advisory": advisory,
                    "nyc_context": ctx,
                    "aqi_estimated": aqi_estimated,
                    "live_pm25": live_pm25,
                    # V2 UI additions:
                    "display_band": display_band,
                    "you_pct": round(you_pct, 2),
                    "headline_friendly": headline_friendly,
                    "updated_ago": format_seconds_ago(seconds_ago),
                    "tolerance_score": tolerance_score,
                    "sensor_fallback": sensor_fallback,
                }
                self.send_response(200)
            except DataUnavailable as exc:
                print(f"[Air data unavailable] {exc}")
                resp = {"error": "PionAir is not working right now.", "kind": "unavailable"}
                self.send_response(503)
            except Exception as exc:
                print("\n" + "=" * 60)
                print("FULL ERROR DETAILS (this is what actually happened):")
                traceback.print_exc()
                print("=" * 60 + "\n")
                resp = {"error": str(exc)}
                self.send_response(400)

            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


def main():
    _print_startup_diagnostics()
    port = int(os.environ.get("PORT", 8000))
    server = http.server.HTTPServer(("0.0.0.0", port), AppHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Pionair dashboard running at {url}")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nClosing Pionair.")
        server.server_close()


if __name__ == "__main__":
    main()