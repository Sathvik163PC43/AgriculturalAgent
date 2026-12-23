import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import math
import mimetypes
import os
import re
import sqlite3
import time
from typing import Optional, TypedDict

from google import genai
import requests
import streamlit as st

try:
    import googlemaps
except ModuleNotFoundError:
    googlemaps = None

# ==============================================================================
# 1. CONFIGURATION (DEFAULT KEYS + ENV + SIDEBAR OVERRIDES)
# ==============================================================================
DEFAULT_GEMINI_API_KEY = ""
DEFAULT_GOOGLE_MAPS_API_KEY = ""

MODEL_ID = "gemini-2.5-flash"
SQLITE_DB_PATH = "agri_advisor_logs.db"

_LOG_COLUMNS = """
    id, created_at_utc, farmer_query, location, land_acres, soil_type, season,
    npk_ph_json, has_leaf_image, leaf_image_name, crop_recommendations,
    weather_report, disease_report, fertilizer_plan, irrigation_schedule,
    market_report, final_advisory
"""

_CSV_FIELDS = [
    "id", "created_at_utc", "farmer_query", "location", "land_acres",
    "soil_type", "season", "npk_ph_json", "has_leaf_image", "leaf_image_name",
    "crop_recommendations", "weather_report", "disease_report", "fertilizer_plan",
    "irrigation_schedule", "market_report", "final_advisory",
]


def get_gemini_key() -> str:
    sidebar_val = (st.session_state.get("sidebar_gemini_key") or "").strip()
    return (
        sidebar_val
        or (os.getenv("GEMINI_API_KEY") or "").strip()
        or DEFAULT_GEMINI_API_KEY
    )


def get_maps_key() -> str:
    sidebar_val = (st.session_state.get("sidebar_maps_key") or "").strip()
    return (
        sidebar_val
        or (os.getenv("GOOGLE_MAPS_API_KEY") or "").strip()
        or DEFAULT_GOOGLE_MAPS_API_KEY
    )


@st.cache_resource
def _get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def ask_gemini_fast(
    prompt: str,
    api_key: str,
    system_instruction: Optional[str] = None,
    max_output_tokens: int = 160,
) -> str:
    clean_key = (api_key or "").strip()
    if not clean_key:
        return ""
    try:
        client = _get_client(clean_key)
        combined_prompt = prompt
        if system_instruction:
            combined_prompt = f"{system_instruction}\n\n{prompt}"
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=combined_prompt,
            config={
                "temperature": 0.2,
                "max_output_tokens": max_output_tokens,
            },
        )
        return (resp.text or "").strip()
    except Exception:
        return ""


# ==============================================================================
# 2. FAST SQLITE LOGGING & CSV EXPORT
# ==============================================================================
def _connect_db(db_path: str = SQLITE_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=5)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: str = SQLITE_DB_PATH) -> None:
    with _connect_db(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS advisory_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_utc TEXT NOT NULL,
                farmer_query TEXT NOT NULL,
                location TEXT NOT NULL,
                land_acres REAL NOT NULL,
                soil_type TEXT NOT NULL,
                season TEXT NOT NULL,
                npk_ph_json TEXT NOT NULL,
                has_leaf_image INTEGER NOT NULL,
                leaf_image_name TEXT,
                crop_recommendations TEXT NOT NULL,
                weather_report TEXT NOT NULL,
                disease_report TEXT NOT NULL,
                fertilizer_plan TEXT NOT NULL,
                irrigation_schedule TEXT NOT NULL,
                market_report TEXT NOT NULL,
                final_advisory TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_log(state: dict, db_path: str = SQLITE_DB_PATH) -> Optional[int]:
    try:
        init_db(db_path)
        created_at = datetime.now(timezone.utc).isoformat()
        with _connect_db(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO advisory_logs (
                    created_at_utc, farmer_query, location, land_acres, soil_type, season,
                    npk_ph_json, has_leaf_image, leaf_image_name, crop_recommendations,
                    weather_report, disease_report, fertilizer_plan, irrigation_schedule,
                    market_report, final_advisory
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    state.get("farmer_query", ""),
                    state.get("location", ""),
                    float(state.get("land_acres", 0.0)),
                    state.get("soil_type", ""),
                    state.get("season", ""),
                    json.dumps(state.get("npk_ph", {})),
                    1 if state.get("leaf_image_bytes") else 0,
                    state.get("leaf_image_name"),
                    state.get("crop_recommendations", ""),
                    state.get("weather_report", ""),
                    state.get("disease_report", ""),
                    state.get("fertilizer_plan", ""),
                    state.get("irrigation_schedule", ""),
                    state.get("market_report", ""),
                    state.get("final_advisory", ""),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)
    except Exception:
        return None


def _where_clause(location_filter: str, soil_filter: str) -> tuple[str, list]:
    parts, params = [], []
    if location_filter and location_filter != "All":
        parts.append("location = ?")
        params.append(location_filter)
    if soil_filter and soil_filter != "All":
        parts.append("soil_type = ?")
        params.append(soil_filter)
    return (f"WHERE {' AND '.join(parts)}" if parts else ""), params


def get_filter_options(db_path: str = SQLITE_DB_PATH) -> tuple[list[str], list[str]]:
    try:
        init_db(db_path)
        with _connect_db(db_path) as conn:
            locs = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT location FROM advisory_logs WHERE location != '' ORDER BY location"
                ).fetchall()
            ]
            soils = [
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT soil_type FROM advisory_logs WHERE soil_type != '' ORDER BY soil_type"
                ).fetchall()
            ]
        return ["All"] + locs, ["All"] + soils
    except Exception:
        return ["All"], ["All"]


def get_logs(
    limit: int = 15,
    location_filter: str = "All",
    soil_filter: str = "All",
    db_path: str = SQLITE_DB_PATH,
) -> list[dict]:
    try:
        init_db(db_path)
        where_sql, params = _where_clause(location_filter, soil_filter)
        sql = f"SELECT {_LOG_COLUMNS} FROM advisory_logs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with _connect_db(db_path) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
    except Exception:
        return []


def build_csv(
    location_filter: str = "All",
    soil_filter: str = "All",
    db_path: str = SQLITE_DB_PATH,
) -> bytes:
    init_db(db_path)
    where_sql, params = _where_clause(location_filter, soil_filter)
    sql = f"SELECT {_LOG_COLUMNS} FROM advisory_logs {where_sql} ORDER BY id DESC"
    with _connect_db(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_CSV_FIELDS)
    writer.writeheader()
    for r in rows:
        writer.writerow(dict(r))
    return buf.getvalue().encode("utf-8-sig")


# ==============================================================================
# 3. PURE-PYTHON KNOWLEDGE RETRIEVER & SOIL + SEASON CROP SCORER
# ==============================================================================
@dataclass
class AgriDoc:
    page_content: str
    metadata: dict


AGRI_DOCS = [
    AgriDoc(
        "Kharif (Jun-Oct) Red Soil (Chalka): pH 6.0-7.5, low N & P, moderate K. Suitable crops: Cotton, Red Gram (Tur), Maize, Jowar, Groundnut, Castor.",
        {"topic": "soil_crop", "season": "Kharif", "soil": "Red soil"},
    ),
    AgriDoc(
        "Kharif (Jun-Oct) Black Cotton Soil (Regur): pH 7.5-8.5, high clay & moisture retention. Suitable crops: Soybean, Chilli, Turmeric.",
        {"topic": "soil_crop", "season": "Kharif", "soil": "Black cotton soil"},
    ),
    AgriDoc(
        "Kharif (Jun-Oct) Alluvial Soil: pH 6.5-7.5, fertile, good drainage. Suitable crops: Rice, Maize, Sugarcane.",
        {"topic": "soil_crop", "season": "Kharif", "soil": "Alluvial soil"},
    ),
    AgriDoc(
        "Rabi (Oct/Nov-Feb/Mar) Telangana crops for residual soil moisture or irrigated plots: Bengal Gram (Chickpea), Maize, Groundnut, Jowar, Sunflower.",
        {"topic": "soil_crop", "season": "Rabi", "state": "Telangana"},
    ),
    AgriDoc(
        "Rabi (Oct/Nov-Feb/Mar) Andhra Pradesh crops for residual soil moisture or irrigated plots: Rice, Maize, Sugarcane.",
        {"topic": "soil_crop", "season": "Rabi", "state": "Andhra Pradesh"},
    ),
    AgriDoc(
        "Cotton NPK Guide: ~48:24:24 kg/acre. Phosphorus as basal; split Nitrogen at 30, 60, and 90 days after sowing.",
        {"topic": "fertilizer"},
    ),
    AgriDoc(
        "Red Gram NPK Guide: ~8:20:0 kg/acre basal dose with Rhizobium seed treatment.",
        {"topic": "fertilizer"},
    ),
    AgriDoc(
        "Irrigation Rule: Irrigate red sandy loam below ~50% moisture; protect flowering and boll/pod stages and avoid waterlogging.",
        {"topic": "irrigation"},
    ),
]

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tf(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for w in _WORD_RE.findall(text.lower()):
        out[w] = out.get(w, 0) + 1
    return out


def _cos_sim(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in (a.keys() & b.keys()))
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class SimpleAgriRetriever:
    def __init__(self, docs: list[AgriDoc], k: int = 2):
        self.docs = docs
        self.k = min(k, len(docs))
        self._doc_tfs = [_tf(d.page_content) for d in docs]

    def invoke(self, query: str) -> list[AgriDoc]:
        qtf = _tf(query)
        ranked = sorted(
            ((_cos_sim(qtf, dtf), i) for i, dtf in enumerate(self._doc_tfs)),
            reverse=True,
        )
        return [self.docs[i] for _, i in ranked[: self.k]]


@st.cache_resource
def get_retriever() -> SimpleAgriRetriever:
    return SimpleAgriRetriever(AGRI_DOCS, k=2)


_CROP_PROFILES = [
    ("Cotton", ("Kharif",), {"n": 90.0, "p": 42.0, "k": 43.0, "ph": 6.5, "temp": 30.0, "rain": 120.0}),
    ("Red Gram", ("Kharif",), {"n": 20.0, "p": 50.0, "k": 20.0, "ph": 6.8, "temp": 29.0, "rain": 80.0}),
    ("Maize", ("Kharif", "Rabi"), {"n": 80.0, "p": 40.0, "k": 40.0, "ph": 6.2, "temp": 27.0, "rain": 100.0}),
    ("Bengal Gram", ("Rabi",), {"n": 25.0, "p": 45.0, "k": 30.0, "ph": 7.2, "temp": 24.0, "rain": 35.0}),
    ("Millets (Jowar)", ("Kharif", "Rabi"), {"n": 40.0, "p": 20.0, "k": 20.0, "ph": 7.0, "temp": 32.0, "rain": 50.0}),
    ("Chilli", ("Kharif", "Rabi"), {"n": 100.0, "p": 50.0, "k": 50.0, "ph": 7.8, "temp": 28.0, "rain": 150.0}),
    ("Groundnut", ("Kharif", "Rabi", "Zaid"), {"n": 25.0, "p": 45.0, "k": 25.0, "ph": 6.4, "temp": 28.0, "rain": 90.0}),
    ("Turmeric", ("Kharif", "Rabi"), {"n": 80.0, "p": 40.0, "k": 60.0, "ph": 6.5, "temp": 27.0, "rain": 120.0}),
    ("Soybean", ("Kharif",), {"n": 50.0, "p": 30.0, "k": 30.0, "ph": 6.8, "temp": 26.0, "rain": 100.0}),
    ("Rice", ("Kharif", "Rabi"), {"n": 100.0, "p": 50.0, "k": 50.0, "ph": 6.5, "temp": 28.0, "rain": 200.0}),
    ("Sunflower", ("Rabi",), {"n": 60.0, "p": 30.0, "k": 40.0, "ph": 6.8, "temp": 25.0, "rain": 70.0}),
    ("Castor", ("Kharif",), {"n": 40.0, "p": 20.0, "k": 30.0, "ph": 7.0, "temp": 30.0, "rain": 60.0}),
    ("Jute", ("Kharif",), {"n": 80.0, "p": 40.0, "k": 50.0, "ph": 6.5, "temp": 28.0, "rain": 150.0}),
    ("Banana", ("Kharif", "Rabi"), {"n": 150.0, "p": 100.0, "k": 200.0, "ph": 6.5, "temp": 27.0, "rain": 250.0}),
    ("Papaya", ("Kharif", "Rabi"), {"n": 100.0, "p": 50.0, "k": 100.0, "ph": 6.5, "temp": 28.0, "rain": 200.0}),
    ("Sugarcane", ("Kharif", "Rabi"), {"n": 120.0, "p": 60.0, "k": 150.0, "ph": 6.5, "temp": 28.0, "rain": 250.0}),
    ("Potato", ("Rabi",), {"n": 80.0, "p": 40.0, "k": 60.0, "ph": 6.0, "temp": 20.0, "rain": 50.0}),
    ("Maize (Rabi)", ("Rabi",), {"n": 70.0, "p": 35.0, "k": 50.0, "ph": 6.5, "temp": 25.0, "rain": 60.0}),
    ("Mango", ("Kharif", "Rabi"), {"n": 80.0, "p": 40.0, "k": 60.0, "ph": 6.5, "temp": 28.0, "rain": 150.0}),
    ("Millets", ("Kharif", "Rabi"), {"n": 30.0, "p": 15.0, "k": 20.0, "ph": 6.8, "temp": 30.0, "rain": 40.0}),
    ("Pulses", ("Kharif", "Rabi"), {"n": 20.0, "p": 30.0, "k": 20.0, "ph": 6.5, "temp": 28.0, "rain": 50.0}),
    ("Chillies", ("Kharif", "Rabi"), {"n": 90.0, "p": 45.0, "k": 60.0, "ph": 6.8, "temp": 28.0, "rain": 120.0}),
    ("Turmeric (Rabi)", ("Rabi",), {"n": 70.0, "p": 35.0, "k": 50.0, "ph": 6.5, "temp": 26.0, "rain": 100.0}),
    ("Soybean (Rabi)", ("Rabi",), {"n": 60.0, "p": 30.0, "k": 40.0, "ph": 6.8, "temp": 25.0, "rain": 80.0}),
    ("Rice (Rabi)", ("Rabi",), {"n": 90.0, "p": 45.0, "k": 60.0, "ph": 6.5, "temp": 27.0, "rain": 150.0}),
    ("Red Chilli", ("Kharif", "Rabi"), {"n": 100.0, "p": 50.0, "k": 70.0, "ph": 6.8, "temp": 28.0, "rain": 130.0}),
    ("Green Chilli", ("Kharif", "Rabi"), {"n": 90.0, "p": 45.0, "k": 60.0, "ph": 6.8, "temp": 28.0, "rain": 120.0}),
    ("Turmeric (Kharif)", ("Kharif",), {"n": 80.0, "p": 40.0, "k": 60.0, "ph": 6.5, "temp": 27.0, "rain": 120.0}),
    ("Soybean (Kharif)", ("Kharif",), {"n": 50.0, "p": 30.0, "k": 30.0, "ph": 6.8, "temp": 26.0, "rain": 100.0}),
    ("Rice (Kharif)", ("Kharif",), {"n": 100.0, "p": 50.0, "k": 50.0, "ph": 6.5, "temp": 28.0, "rain": 200.0}),
    ("Sunflower (Kharif)", ("Kharif",), {"n": 60.0, "p": 30.0, "k": 40.0, "ph": 6.8, "temp": 25.0, "rain": 70.0}),
    ("Castor (Kharif)", ("Kharif",), {"n": 40.0, "p": 20.0, "k": 30.0, "ph": 7.0, "temp": 30.0, "rain": 60.0}),
    ("Jute (Kharif)", ("Kharif",), {"n": 80.0, "p": 40.0, "k": 50.0, "ph": 6.5, "temp": 28.0, "rain": 150.0}),
    ("Banana (Kharif)", ("Kharif",), {"n": 150.0, "p": 100.0, "k": 200.0, "ph": 6.5, "temp": 27.0, "rain": 250.0}),
    ("Papaya (Kharif)", ("Kharif",), {"n": 100.0, "p": 50.0, "k": 100.0, "ph": 6.5, "temp": 28.0, "rain": 200.0}),
    ("Potato (Kharif)", ("Kharif",), {"n": 80.0, "p": 40.0, "k": 60.0, "ph": 6.0, "temp": 20.0, "rain": 50.0}),
]


def score_crops(
    n: float,
    p: float,
    k: float,
    ph: float,
    season: str = "Kharif",
    temp: float = 30.0,
    rain: float = 100.0,
) -> list[str]:
    scales = {"n": 60.0, "p": 30.0, "k": 30.0, "ph": 1.5, "temp": 8.0, "rain": 60.0}
    vals = {"n": n, "p": p, "k": k, "ph": ph, "temp": temp, "rain": rain}
    season_clean = (season or "Kharif").strip().lower()

    scored = []
    for name, seasons, target in _CROP_PROFILES:
        dist2 = sum(((vals[d] - target[d]) / scales[d]) ** 2 for d in scales)
        base_sim = math.exp(-dist2 / len(scales))
        season_match = any(s.lower() == season_clean for s in seasons)
        adjusted_sim = base_sim * (1.35 if season_match else 0.55)
        scored.append((adjusted_sim, name, season_match))

    scored.sort(key=lambda item: item[0], reverse=True)
    total = sum(s for s, _, _ in scored) or 1.0
    return [
        f"{name} ({round((s / total) * 100)}%{' • ' + season if matched else ''})"
        for s, name, matched in scored[:3]
    ]


def estimate_npk_from_soil(soil_type: str) -> dict:
    soil = (soil_type or "Red soil").lower()
    if "red" in soil:
        return {"N": 45, "P": 25, "K": 35, "pH": 6.6}
    if "black" in soil:
        return {"N": 60, "P": 35, "K": 50, "pH": 7.9}
    return {"N": 50, "P": 30, "K": 40, "pH": 7.0}


def build_instant_soil_season_answer(
    farmer_query: str,
    location: str,
    land_acres: float,
    soil_type: str,
    season: str,
    gemini_api_key: str = "",
    use_llm: bool = False,
) -> dict:
    npk = estimate_npk_from_soil(soil_type)
    matches = score_crops(npk["N"], npk["P"], npk["K"], npk["pH"], season=season)
    docs = " ".join(
        d.page_content
        for d in get_retriever().invoke(f"{location} {soil_type} {season} suitable crops")
    )
    instant_body = (
        f"**Top Suitable Crops ({soil_type} • {season}):** {', '.join(matches)}\n\n"
        f"{docs}\n\n"
        f"> *Verify exact field conditions with a Soil Health Card and local agriculture officer.*"
    )

    if use_llm and (gemini_api_key or "").strip():
        llm_txt = ask_gemini_fast(
            (
                f"Soil: {soil_type} | Season: {season} | Location: {location} | Acres: {land_acres}\n"
                f"Top matches: {matches}\nRef: {docs}\nQuestion: {farmer_query}\n"
                "Give a direct 3-line answer on suitable crops for this soil and season."
            ),
            gemini_api_key,
            system_instruction="Answer concisely on soil + season suitable crops.",
            max_output_tokens=140,
        )
        if llm_txt:
            instant_body = f"{llm_txt}\n\n**Score Matches:** {', '.join(matches)}"

    final_text = f"### Suitable Crops for {soil_type} ({season})\n{instant_body}"
    payload = {
        "farmer_query": farmer_query,
        "location": location,
        "land_acres": float(land_acres),
        "soil_type": soil_type,
        "season": season,
        "npk_ph": npk,
        "leaf_image_bytes": None,
        "leaf_image_name": None,
        "crop_recommendations": final_text,
        "weather_report": f"Instant {season} soil-crop mode",
        "disease_report": f"Instant {season} soil-crop mode",
        "fertilizer_plan": f"Instant {season} soil-crop mode",
        "irrigation_schedule": f"Instant {season} soil-crop mode",
        "market_report": f"Instant {season} soil-crop mode",
        "final_advisory": final_text,
    }
    payload["log_id"] = save_log(payload)
    return payload


# ==============================================================================
# 4. FAST EXTERNAL HELPERS (TIGHT TIMEOUTS)
# ==============================================================================
@st.cache_data(ttl=3600)
def geocode_location(location_name: str, maps_key: str = "") -> dict:
    key = (maps_key or "").strip() or DEFAULT_GOOGLE_MAPS_API_KEY
    if key and googlemaps is not None:
        try:
            res = googlemaps.Client(key=key, timeout=2.5).geocode(location_name)
            if res:
                loc = res[0]["geometry"]["location"]
                return {
                    "address": res[0].get("formatted_address", location_name),
                    "lat": loc["lat"],
                    "lon": loc["lng"],
                }
        except Exception:
            pass
    region = location_name.split(",")[0].strip()
    lat, lon = REGION_COORDINATES.get(region, (17.3850, 78.4867))
    return {"address": f"{location_name} (regional coordinates)", "lat": lat, "lon": lon}


@st.cache_data(ttl=900)
def fetch_weather(lat: float, lon: float) -> dict:
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&daily=temperature_2m_max,precipitation_sum&timezone=auto"
    )
    try:
        daily = requests.get(url, timeout=2.5).json().get("daily", {})
        temps = daily.get("temperature_2m_max", [])[:7]
        rains = daily.get("precipitation_sum", [])[:7]
        avg_t = round(sum(temps) / len(temps), 1) if temps else 31.0
        tot_r = round(sum(rains), 1) if rains else 18.0
        return {
            "temp_c": avg_t,
            "rain_mm": tot_r,
            "note": "Adequate rain expected" if tot_r > 20 else "Low rain; plan supplemental irrigation",
        }
    except Exception:
        return {"temp_c": 31.0, "rain_mm": 18.0, "note": "Fallback weather estimate"}


def analyze_leaf_fast(
    image_bytes: Optional[bytes],
    filename: Optional[str],
    api_key: str,
) -> str:
    if not image_bytes:
        return "No leaf photo uploaded. Check lower leaves weekly for spots or pests."
    clean_key = (api_key or "").strip()
    if not clean_key:
        return "Monitor leaves weekly for spots, yellowing, or pests."
    mime, _ = mimetypes.guess_type(filename or "")
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    try:
        client = _get_client(clean_key)
        resp = client.models.generate_content(
            model=MODEL_ID,
            contents=[
                {"text": "Spot/pest check in 1 concise sentence + 1 care step."},
                {"inline_data": {"mime_type": mime, "data": b64}},
            ],
            config={"temperature": 0.2, "max_output_tokens": 120},
        )
        return (resp.text or "").strip() or "Inspect lower leaves weekly for spots or pests."
    except Exception:
        return "Inspect lower leaves weekly for spots, yellowing, or pests."


def get_mandi_rates() -> dict[str, str]:
    return {
        "Cotton": "₹7,120 / quintal (Warangal)",
        "Red Gram": "₹9,850 / quintal (Tandur)",
        "Maize": "₹2,240 / quintal (Nizamabad)",
        "Millets (Jowar)": "₹3,370 / quintal (Mahabubnagar)",
        "Groundnut": "₹6,450 / quintal (Gadwal)",
        "Chilli": "₹16,500 / quintal (Khammam)",
        "Chillies (Dry Red)": "₹17,200 / quintal (Guntur)",
        "Turmeric": "₹9,800 / quintal (Nizamabad)",
        "Soybean": "₹4,200 / quintal (Adilabad)",
        "Rice": "₹2,800 / quintal (Vijayawada)",
        "Bengal Gram": "₹5,600 / quintal (Anantapur)",
        "Sunflower": "₹5,100 / quintal (Karimnagar)",
        "Castor": "₹5,800 / quintal (Nalgonda)",
        "Jute": "₹4,900 / quintal (Khammam)",
        "Banana": "₹1,200 / dozen (Chittoor)",
        "Papaya": "₹1,500 / kg (Nalgonda)",
        "Sugarcane": "₹3,200 / quintal (Guntur)",
        "Potato": "₹1,800 / quintal (Nizamabad)",
        "Mango": "₹2,500 / kg (Chittoor)",
        "Pulses": "₹5,400 / quintal (Mahabubnagar)",
        "Millets": "₹3,200 / quintal (Karimnagar)",
        "Chillies": "₹16,800 / quintal (Guntur)",
        "Turmeric (Rabi)": "₹9,900 / quintal (Nizamabad)",
        "Soybean (Rabi)": "₹4,300 / quintal (Adilabad)",
        "Rice (Rabi)": "₹2,900 / quintal (Vijayawada)",
        "Sunflower (Rabi)": "₹5,200 / quintal (Karimnagar)",
        "Castor (Rabi)": "₹5,900 / quintal (Nalgonda)",
        "Jute (Rabi)": "₹5,000 / quintal (Khammam)",
        "Banana (Rabi)": "₹1,250 / dozen (Chittoor)",
        "Papaya (Rabi)": "₹1,550 / kg (Nalgonda)",
        "Potato (Rabi)": "₹1,850 / quintal (Nizamabad)",
        "Mango (Rabi)": "₹2,600 / kg (Chittoor)",   
        "Red Chilli": "₹17,000 / quintal (Guntur)",
        "Green Chilli": "₹16,500 / quintal (Khammam)",
        "Turmeric (Kharif)": "₹9,700 / quintal (Nizamabad)",
        "Soybean (Kharif)": "₹4,100 / quintal (Adilabad)",
        "Rice (Kharif)": "₹2,750 / quintal (Vijayawada)",
        "Sunflower (Kharif)": "₹5,000 / quintal (Karimnagar)",
        "Castor (Kharif)": "₹5,700 / quintal (Nalgonda)",
        "Jute (Kharif)": "₹4,800 / quintal (Khammam)",
        "Banana (Kharif)": "₹1,150 / dozen (Chittoor)",
        "Papaya (Kharif)": "₹1,450 / kg (Nalgonda)",
        "Potato (Kharif)": "₹1,750 / quintal (Nizamabad)",
        "Mango (Kharif)": "₹2,400 / kg (Chittoor)",
    }


REGION_PROFILES = [
    ("Telangana", "Warangal", "Red soil", ("Cotton", "Red Gram", "Maize")),
    ("Telangana", "Karimnagar", "Black cotton soil", ("Cotton", "Maize", "Chilli")),
    ("Telangana", "Nizamabad", "Black cotton soil", ("Maize", "Cotton", "Turmeric")),
    ("Telangana", "Mahabubnagar", "Red soil", ("Cotton", "Red Gram", "Millets")),
    ("Telangana", "Khammam", "Red soil", ("Cotton", "Chilli", "Maize")),
    ("Telangana", "Nalgonda", "Red soil", ("Groundnut", "Red Gram", "Millets")),
    ("Telangana", "Tandur", "Black cotton soil", ("Red Gram", "Groundnut", "Maize")),
    ("Telangana", "Adilabad", "Red soil", ("Cotton", "Soybean", "Maize")),
    ("Telangana", "Hyderabad", "Red soil", ("Millets", "Pulses", "Maize")),
    ("Telangana", "Ranga Reddy", "Red soil", ("Millets", "Pulses", "Maize")),
    ("Andhra Pradesh", "Guntur", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Andhra Pradesh", "Guntur", "Red soil", ("Chilli", "Groundnut", "Maize")),
    ("Andhra Pradesh", "Guntur", "Black cotton soil", ("Cotton", "Maize", "Chilli")),
    ("Andhra Pradesh", "Chittoor", "Red soil", ("Groundnut", "Banana", "Rice")),
    ("Andhra Pradesh", "Anantapur", "Red soil", ("Groundnut", "Pulses", "Millets")),
    ("Andhra Pradesh", "Chittoor", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Andhra Pradesh", "Anantapur", "Black cotton soil", ("Cotton", "Maize", "Chilli")),
    ("Telangana", "Warangal", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Karimnagar", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Nizamabad", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Mahabubnagar", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Khammam", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Nalgonda", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Tandur", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Telangana", "Adilabad", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Andhra Pradesh", "Vijayawada", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Andhra Pradesh", "Chittoor", "Alluvial soil", ("Rice", "Maize", "Sugarcane")),
    ("Andhra Pradesh", "Anantapur", "Alluvial soil", ("Jowar", "Groundnut", "Pulses")),
    ("Andhra Pradesh", "Guntur", "Alluvial soil", ("Red Chilli", "Turmeric", "Sugarcane")),
    ("Andhra Pradesh", "Guntur", "Red soil", ("Red Chilli", "Groundnut", "Maize"))

]

REGION_COORDINATES = {
    "Warangal": (17.9784, 79.5941),
    "Karimnagar": (18.4386, 79.1288),
    "Nizamabad": (18.6725, 78.0941),
    "Mahabubnagar": (16.7488, 78.0081),
    "Khammam": (17.2473, 80.1514),
    "Nalgonda": (17.0575, 79.2684),
    "Tandur": (17.2568, 77.5789),
    "Adilabad": (19.6641, 78.5320),
    "Guntur": (16.3067, 80.4344),
    "Chittoor": (16.1175, 79.7925),
    "Anantapur": (14.5833, 78.0333),
    "Vijayawada": (16.5122, 80.6290),
    "Hyderabad": (17.3850, 78.4867),    
    "Ranga Reddy": (17.3616, 78.4747)
}


# ==============================================================================
# 5. PARALLEL 6 SPECIALIZED AGENTS + INSTANT SYNTHESIS
# ==============================================================================
class AgriState(TypedDict, total=False):
    farmer_query: str
    location: str
    land_acres: float
    soil_type: str
    season: str
    npk_ph: dict
    gemini_api_key: str
    maps_api_key: str
    leaf_image_bytes: Optional[bytes]
    leaf_image_name: Optional[str]
    crop_recommendations: str
    weather_report: str
    disease_report: str
    fertilizer_plan: str
    irrigation_schedule: str
    market_report: str
    final_advisory: str
    log_id: Optional[int]


def _agent_crop(state: dict) -> dict:
    npk = state.get("npk_ph") or estimate_npk_from_soil(state.get("soil_type") or "Red soil")
    season = state.get("season") or "Kharif"
    matches = score_crops(npk["N"], npk["P"], npk["K"], npk["pH"], season=season)
    docs = " ".join(
        d.page_content
        for d in get_retriever().invoke(f"{state.get('location', '')} {state.get('soil_type', '')} {season}")
    )
    fallback = f"Top {season} matches: {', '.join(matches)}. {docs}"
    llm_out = ask_gemini_fast(
        f"Soil: {state.get('soil_type')} | Season: {season} | Loc: {state.get('location')} | Matches: {matches}\n"
        "List top 3 suitable crops in 3 short lines.",
        state.get("gemini_api_key", ""),
        "Crop Advisor.",
        max_output_tokens=140,
    )
    return {"crop_recommendations": llm_out or fallback}


def _agent_weather(state: dict) -> dict:
    geo = geocode_location(state.get("location", "Warangal, Telangana"), state.get("maps_api_key", ""))
    w = fetch_weather(geo["lat"], geo["lon"])
    return {
        "weather_report": (
            f"{geo['address']} ({geo['lat']:.2f}, {geo['lon']:.2f}) | "
            f"7d Max Temp: {w['temp_c']}°C | 7d Rain: {w['rain_mm']} mm | {w['note']}"
        )
    }


def _agent_disease(state: dict) -> dict:
    return {
        "disease_report": analyze_leaf_fast(
            state.get("leaf_image_bytes"),
            state.get("leaf_image_name"),
            state.get("gemini_api_key", ""),
        )
    }


def _agent_fertilizer(state: dict) -> dict:
    acres = float(state.get("land_acres") or 1.0)
    fallback = (
        f"~{round(48 * acres, 1)}:{round(24 * acres, 1)}:{round(24 * acres, 1)} kg NPK for {acres} ac "
        "(split N at 30/60/90 days; verify with Soil Health Card)."
    )
    llm_out = ask_gemini_fast(
        f"Acres: {acres} | Soil: {state.get('soil_type')} | NPK: {state.get('npk_ph')}\n"
        "Give concise NPK dose + Soil Health Card note in 2 short bullets.",
        state.get("gemini_api_key", ""),
        "Fertilizer Advisor.",
        max_output_tokens=130,
    )
    return {"fertilizer_plan": llm_out or fallback}


def _agent_irrigation(state: dict) -> dict:
    soil = state.get("soil_type", "Red soil")
    fallback = f"For {soil}: irrigate below ~50% moisture; protect flowering/pod/boll stages; avoid waterlogging."
    llm_out = ask_gemini_fast(
        f"Soil: {soil} | Season: {state.get('season')} | Acres: {state.get('land_acres')}\n"
        "Give concise irrigation schedule in 2 short bullets.",
        state.get("gemini_api_key", ""),
        "Irrigation Advisor.",
        max_output_tokens=120,
    )
    return {"irrigation_schedule": llm_out or fallback}


def _agent_market(state: dict) -> dict:
    rates = get_mandi_rates()
    return {"market_report": "\n".join(f"- {k}: {v}" for k, v in rates.items())}


def _build_advisory_markdown(state: dict) -> str:
    return (
        f"### Field Profile\n"
        f"**Location:** {state.get('location')} | **Area:** {state.get('land_acres')} acres | "
        f"**Soil:** {state.get('soil_type')} | **Season:** {state.get('season')}\n\n"
        f"### 1. Crop Recommendations\n{state.get('crop_recommendations', '')}\n\n"
        f"### 2. Weather Outlook\n{state.get('weather_report', '')}\n\n"
        f"### 3. Leaf & Disease Care\n{state.get('disease_report', '')}\n\n"
        f"### 4. Fertilizer Plan\n{state.get('fertilizer_plan', '')}\n\n"
        f"### 5. Irrigation Schedule\n{state.get('irrigation_schedule', '')}\n\n"
        f"### 6. Telangana and Andhra Pradesh Mandi Reference Rates\n{state.get('market_report', '')}\n\n"
        f"> *Verify exact nutrient rates with a Soil Health Card and local agriculture extension officer.*"
    )


class SimpleParallelAgriRunner:
    def invoke(self, initial: dict, gemini_api_key: str = "", maps_api_key: str = "") -> dict:
        state: dict = dict(initial)
        state["gemini_api_key"] = (
            (gemini_api_key or "").strip()
            or (state.get("gemini_api_key") or "").strip()
            or (os.getenv("GEMINI_API_KEY") or "").strip()
            or DEFAULT_GEMINI_API_KEY
        )
        state["maps_api_key"] = (
            (maps_api_key or "").strip()
            or (state.get("maps_api_key") or "").strip()
            or (os.getenv("GOOGLE_MAPS_API_KEY") or "").strip()
            or DEFAULT_GOOGLE_MAPS_API_KEY
        )
        state["npk_ph"] = estimate_npk_from_soil(state.get("soil_type") or "Red soil")

        tasks = {
            "crop": _agent_crop,
            "weather": _agent_weather,
            "disease": _agent_disease,
            "fertilizer": _agent_fertilizer,
            "irrigation": _agent_irrigation,
            "market": _agent_market,
        }

        with ThreadPoolExecutor(max_workers=6) as pool:
            future_map = {pool.submit(fn, state): name for name, fn in tasks.items()}
            for fut in as_completed(future_map, timeout=6):
                try:
                    state.update(fut.result(timeout=4))
                except Exception:
                    pass

        state.setdefault("crop_recommendations", "Cotton, Red Gram, Maize")
        state.setdefault("weather_report", "Telangana forecast unavailable; monitor local rain.")
        state.setdefault("disease_report", "Inspect leaves weekly for spots or pests.")
        state.setdefault("fertilizer_plan", "Follow Soil Health Card NPK recommendations.")
        state.setdefault("irrigation_schedule", "Irrigate at critical growth stages; avoid waterlogging.")
        state.setdefault("market_report", "\n".join(f"- {k}: {v}" for k, v in get_mandi_rates().items()))

        summary = _build_advisory_markdown(state)
        state["final_advisory"] = summary
        state["log_id"] = save_log({**state, "final_advisory": summary})
        return state


@st.cache_resource
def get_runner() -> SimpleParallelAgriRunner:
    init_db()
    return SimpleParallelAgriRunner()


# ==============================================================================
# 6. STREAMLIT UI
# ==============================================================================
st.set_page_config(page_title="Telangana and Andhra Pradesh Agri Advisor", page_icon="🌾", layout="wide")
st.title("🌾 AI Agricultural Advisor — Telangana and Andhra Pradesh")
st.caption("Instant Soil + Kharif/Rabi Crops • Parallel 6 Agents • SQLite Logs & CSV")

with st.sidebar:
    st.header("API Keys")
    st.text_input(
        "GEMINI_API_KEY",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        key="sidebar_gemini_key",
    )
    st.text_input(
        "GOOGLE_MAPS_API_KEY (Optional)",
        value=os.getenv("GOOGLE_MAPS_API_KEY", ""),
        type="password",
        key="sidebar_maps_key",
    )

    if st.button("Clear Sidebar Keys"):
        st.session_state["sidebar_gemini_key"] = ""
        st.session_state["sidebar_maps_key"] = ""
        st.rerun()

    st.divider()
    st.header("Field Details")
    selected_state = st.selectbox("State", ["Telangana", "Andhra Pradesh"])
    state_regions = [
        region for state, region, _, _ in REGION_PROFILES if state == selected_state
    ]
    selected_region = st.selectbox("Region", state_regions)
    location = f"{selected_region}, {selected_state}"
    land_acres = st.number_input("Land (Acres)", min_value=0.25, max_value=500.0, value=2.0, step=0.25)
    soil_type = st.selectbox("Soil Type", ["Red soil", "Black cotton soil", "Alluvial soil"])
    season = st.selectbox("Season", ["Kharif", "Rabi", "Zaid"])
    leaf_file = st.file_uploader("Leaf Photo (Optional)", type=["png", "jpg", "jpeg", "webp"])

query = st.text_area(
    "Farmer Question",
    value="Which crop is suitable for my soil and season?",
    height=70,
)

c_fast1, c_fast2 = st.columns(2)
with c_fast1:
    instant_soil_season = st.checkbox("Instant Soil + Season crops only", value=True)
with c_fast2:
    use_gemini_polish = st.checkbox("Use Gemini text call", value=False)

st.subheader("Regional Crop Suitability")
for state_name in ["Telangana", "Andhra Pradesh"]:
    st.markdown(f"#### {state_name}")
    region_rows = []
    for profile_state, region, regional_soil, suitable_crops in REGION_PROFILES:
        if profile_state != state_name:
            continue
        npk = estimate_npk_from_soil(regional_soil)
        matches = score_crops(
            npk["N"], npk["P"], npk["K"], npk["pH"],
            season=season,
        )
        region_rows.append({
            "Region": region,
            "Soil": regional_soil,
            "Season": season,
            "Regional suitable crops": ", ".join(suitable_crops),
            "Top 3 score-based crops": ", ".join(matches),
        })
    st.dataframe(region_rows, use_container_width=True, hide_index=True)

lat, lon = REGION_COORDINATES.get(selected_region, (17.3850, 78.4867))
forecast = fetch_weather(lat, lon)
weather_c1, weather_c2, weather_c3 = st.columns(3)
weather_c1.metric("Average 7-day max", f"{forecast['temp_c']} °C")
weather_c2.metric("7-day rainfall", f"{forecast['rain_mm']} mm")
weather_c3.metric("Irrigation outlook", "Wet" if forecast["rain_mm"] > 20 else "Dry")
st.caption(f"{selected_region}: {forecast['note']}")

with st.expander("Reference mandi market prices"):
    st.markdown("\n".join(f"- {crop}: {rate}" for crop, rate in get_mandi_rates().items()))

if leaf_file is not None:
    st.image(leaf_file, caption="Uploaded Leaf", width=180)

if st.button("Get Advisory", type="primary"):
    gem_key = get_gemini_key()
    map_key = get_maps_key()
    start_ts = time.perf_counter()

    if instant_soil_season:
        res = build_instant_soil_season_answer(
            farmer_query=query,
            location=location,
            land_acres=float(land_acres),
            soil_type=soil_type,
            season=season,
            gemini_api_key=gem_key,
            use_llm=use_gemini_polish,
        )
    else:
        res = get_runner().invoke(
            {
                "farmer_query": query,
                "location": location,
                "land_acres": float(land_acres),
                "soil_type": soil_type,
                "season": season,
                "leaf_image_bytes": leaf_file.getvalue() if leaf_file else None,
                "leaf_image_name": leaf_file.name if leaf_file else None,
            },
            gemini_api_key=gem_key,
            maps_api_key=map_key,
        )

    res["elapsed_sec"] = round(time.perf_counter() - start_ts, 3)
    st.session_state["last_advisory_result"] = res

last_res = st.session_state.get("last_advisory_result")
if last_res:
    log_msg = f" (Log #{last_res['log_id']})" if last_res.get("log_id") else ""
    st.success(f"Done in {last_res.get('elapsed_sec', '?')}s{log_msg}")
    st.markdown(last_res.get("final_advisory", ""))

st.divider()
st.subheader("Saved Advisory Logs")
loc_opts, soil_opts = get_filter_options()
c1, c2 = st.columns(2)
with c1:
    f_loc = st.selectbox("Location Filter", loc_opts, index=0)
with c2:
    f_soil = st.selectbox("Soil Filter", soil_opts, index=0)

logs = get_logs(limit=15, location_filter=f_loc, soil_filter=f_soil)
if not logs:
    st.info("No saved logs match the current filter.")
else:
    st.download_button(
        label=f"Download CSV ({len(logs)} logs)",
        data=build_csv(location_filter=f_loc, soil_filter=f_soil),
        file_name=f"agri_logs_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )
    for item in logs:
        title = f"#{item['id']} | {item['location']} | {item['land_acres']} ac | {item['soil_type']} | {item['season']}"
        with st.expander(title):
            st.markdown(f"**Time (UTC):** {item['created_at_utc']}")
            st.markdown(f"**Question:** {item['farmer_query']}")
            st.markdown("**Advisory:**")
            st.markdown(item["final_advisory"])

