import math
import os
from datetime import datetime, timedelta, timezone
from html import escape

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ==============================
# 🔑 API KEYS (use environment variables; never hardcode or expose keys)
# ==============================

DATA_GOV_API_KEY = os.getenv("DATA_GOV_API_KEY")
RESOURCE_ID = "35be999b-0208-4354-b557-f6ca9a5355de"
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

OPENWEATHER_GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
OPENWEATHER_WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
HEADERS = {"User-Agent": "Mozilla/5.0"}

# Heuristic model assumption for linear humidity suitability taper outside
# the preferred relative humidity band (not an established FAO standard).
HUMIDITY_TAPER_MARGIN_PCT = 20.0

# ==============================
# 🗺️ All 26 Current Andhra Pradesh Districts & Historical Mapping
# ==============================

AP_26_DISTRICTS = [
    "Alluri Sitharama Raju",
    "Anakapalli",
    "Ananthapuramu",
    "Annamayya",
    "Bapatla",
    "Chittoor",
    "Dr. B.R. Ambedkar Konaseema",
    "East Godavari",
    "Eluru",
    "Guntur",
    "Kakinada",
    "Krishna",
    "Kurnool",
    "Nandyal",
    "NTR",
    "Palnadu",
    "Parvathipuram Manyam",
    "Prakasam",
    "Sri Potti Sriramulu Nellore",
    "Sri Sathya Sai",
    "Srikakulam",
    "Tirupati",
    "Visakhapatnam",
    "Vizianagaram",
    "West Godavari",
    "Y.S.R. Kadapa",
]

# Maps each of the 26 current districts (and common aliases) to the 13 erstwhile
# parent district names used in the 1997-2014 data.gov.in agricultural dataset.
DISTRICT_TO_HISTORICAL = {
    "alluri sitharama raju": ("VISAKHAPATANAM", "EAST GODAVARI"),
    "anakapalli": ("VISAKHAPATANAM",),
    "ananthapuramu": ("ANANTAPUR",),
    "anantapur": ("ANANTAPUR",),
    "annamayya": ("KADAPA", "CHITTOOR"),
    "bapatla": ("GUNTUR", "PRAKASAM"),
    "chittoor": ("CHITTOOR",),
    "dr. b.r. ambedkar konaseema": ("EAST GODAVARI",),
    "east godavari": ("EAST GODAVARI",),
    "eluru": ("WEST GODAVARI", "KRISHNA"),
    "guntur": ("GUNTUR",),
    "kakinada": ("EAST GODAVARI",),
    "krishna": ("KRISHNA",),
    "kurnool": ("KURNOOL",),
    "nandyal": ("KURNOOL",),
    "ntr": ("KRISHNA",),
    "palnadu": ("GUNTUR",),
    "parvathipuram manyam": ("VIZIANAGARAM", "SRIKAKULAM"),
    "prakasam": ("PRAKASAM",),
    "sri potti sriramulu nellore": ("SPSR NELLORE",),
    "spsr nellore": ("SPSR NELLORE",),
    "sri sathya sai": ("ANANTAPUR",),
    "srikakulam": ("SRIKAKULAM",),
    "tirupati": ("CHITTOOR", "SPSR NELLORE"),
    "visakhapatnam": ("VISAKHAPATANAM",),
    "visakhapatanam": ("VISAKHAPATANAM",),
    "vizianagaram": ("VIZIANAGARAM",),
    "west godavari": ("WEST GODAVARI",),
    "y.s.r. kadapa": ("KADAPA",),
    "y.s.r.": ("KADAPA",),
    "kadapa": ("KADAPA",),
}

# Maps district names, spelling variations, and aliases to OpenWeather Geocoding
# query candidates (district headquarters / primary city) in Andhra Pradesh, India.
DISTRICT_WEATHER_ALIASES = {
    "anantapur": ("Anantapur",),
    "ananthapuramu": ("Anantapur",),
    "ananthapur": ("Anantapur",),
    "anantapuramu": ("Anantapur",),
    "chittoor": ("Chittoor",),
    "east godavari": ("Rajamahendravaram", "Rajahmundry", "Kakinada"),
    "guntur": ("Guntur",),
    "kadapa": ("Kadapa",),
    "y.s.r.": ("Kadapa",),
    "ysr": ("Kadapa",),
    "ysr kadapa": ("Kadapa",),
    "y.s.r. kadapa": ("Kadapa",),
    "cuddapah": ("Kadapa",),
    "krishna": ("Machilipatnam", "Vijayawada"),
    "kurnool": ("Kurnool",),
    "prakasam": ("Ongole",),
    "spsr nellore": ("Nellore",),
    "s.p.s.r. nellore": ("Nellore",),
    "sri potti sriramulu nellore": ("Nellore",),
    "potti sriramulu nellore": ("Nellore",),
    "nellore": ("Nellore",),
    "srikakulam": ("Srikakulam",),
    "visakhapatnam": ("Visakhapatnam",),
    "visakhapatanam": ("Visakhapatnam",),
    "vizag": ("Visakhapatnam",),
    "vizianagaram": ("Vizianagaram",),
    "west godavari": ("Bhimavaram", "Eluru"),
    "alluri sitharama raju": ("Araku Valley", "Rampachodavaram"),
    "alluri sitarama raju": ("Araku Valley", "Rampachodavaram"),
    "anakapalli": ("Anakapalle",),
    "anakapalle": ("Anakapalle",),
    "annamayya": ("Rayachoti", "Madanapalle"),
    "bapatla": ("Bapatla",),
    "dr. b.r. ambedkar konaseema": ("Amalapuram",),
    "dr b.r. ambedkar konaseema": ("Amalapuram",),
    "dr b r ambedkar konaseema": ("Amalapuram",),
    "konaseema": ("Amalapuram",),
    "ambedkar konaseema": ("Amalapuram",),
    "eluru": ("Eluru",),
    "kakinada": ("Kakinada",),
    "nandyal": ("Nandyal", "Panyam"),
    "nandyala": ("Nandyal", "Panyam"),
    "ntr": ("Vijayawada",),
    "n.t.r.": ("Vijayawada",),
    "n.t.r": ("Vijayawada",),
    "palnadu": ("Narasaraopet",),
    "parvathipuram manyam": ("Parvathipuram",),
    "parvathipuram": ("Parvathipuram",),
    "sri sathya sai": ("Puttaparthi",),
    "sathya sai": ("Puttaparthi",),
    "tirupati": ("Tirupati",),
}

_DOTLESS_WEATHER_ALIASES = {
    key.replace(".", ""): value for key, value in DISTRICT_WEATHER_ALIASES.items()
}

_DOTLESS_HISTORICAL_MAP = {
    key.replace(".", ""): value for key, value in DISTRICT_TO_HISTORICAL.items()
}

# ==============================
# 🌱 Agronomic Crop Suitability Profiles & Verification Metadata
# Note: Existing numerical thresholds are preserved and annotated with source
# references and verification status. FAO EcoCrop provides temperature and
# rainfall bands but does not tabulate numeric relative-humidity intervals;
# therefore, numeric humidity ranges are marked as heuristic / requiring
# verification unless explicitly documented.
# ==============================

_SRC_FAO_ECOCROP = {
    "title": "FAO EcoCrop / GAEZ Crop Ecological Requirements Portal",
    "url": "https://gaez.fao.org/pages/ecocrop",
}
_SRC_TNAU_PORTAL = {
    "title": "TNAU Agritech Portal — Crop Production Guides",
    "url": "https://agritech.tnau.ac.in/",
}
_SRC_TNAU_GROUNDNUT = {
    "title": "TNAU Agritech Portal — Groundnut Crop Production",
    "url": "https://agritech.tnau.ac.in/agriculture/CropProduction/Oilseeds/groundnut.html",
}
_SRC_TNAU_BENGALGRAM = {
    "title": "TNAU Agritech Portal — Bengalgram (Chickpea) Crop Production",
    "url": "https://agritech.tnau.ac.in/agriculture/CropProduction/Pulses/bengalgram.html",
}
_SRC_IISR = {
    "title": "ICAR-Indian Institute of Spices Research (IISR) — Extension Pamphlets",
    "url": "https://www.spices.res.in",
}
_SRC_SPICES_BOARD = {
    "title": "Spices Board of India",
    "url": "https://www.indianspices.com",
}
_SRC_CPCRI = {
    "title": "ICAR-Central Plantation Crops Research Institute (CPCRI)",
    "url": "https://cpcri.gov.in/",
}
_SRC_NHB = {
    "title": "National Horticulture Board (NHB)",
    "url": "https://nhb.gov.in/",
}

CROP_AGRONOMIC_PROFILES = {
    "Rice": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 35.0, "t_abs_max": 40.0,
        "rh_opt_min": 60.0, "rh_opt_max": 90.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": True,
        "seasonal_rain_note": "1000-2000 mm/season (or assured irrigation)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Partially verified (TNAU cardinal/growth temps & seasons verified; 15/40 C bounds & numeric RH require verification)",
        "verification_notes": (
            "TNAU Agritech reports 10-12 C min, 30-32 C opt (21-36 C growth), 36-38 C max, and 1000-4500 mm annual rain. "
            "Retained 15/20-35/40 C bounds; numeric RH range (60-90%) is a heuristic assumption requiring verification."
        ),
    },
    "Maize": {
        "t_abs_min": 10.0, "t_opt_min": 21.0, "t_opt_max": 27.0, "t_abs_max": 35.0,
        "rh_opt_min": 50.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-1000 mm/season (sensitive to waterlogging)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 10/21-27/35 C & heuristic RH 50-80% pending primary tabular verification)",
        "verification_notes": (
            "TNAU Agritech documents maize cultivation across seasons and notes linear yield response to 15-27 C soil temp; "
            "exact ambient air thresholds (10/21-27/35 C) and RH (50-80%) require primary FAO EcoCrop/ICAR verification."
        ),
    },
    "Groundnut": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 38.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-750 mm/season",
        "source": _SRC_TNAU_GROUNDNUT["title"],
        "source_title": _SRC_TNAU_GROUNDNUT["title"],
        "source_url": _SRC_TNAU_GROUNDNUT["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Partially verified (TNAU seasons & 20-36 C growth/pod ranges verified; 15/38 C & RH require verification)",
        "verification_notes": (
            "TNAU documents rainfed/irrigated seasons, 21-36 C overall growth, 25-29 C flowering, and 20-25 C pod development. "
            "Retained 15/20-30/38 C bounds; numeric RH range (45-75%) is a heuristic assumption requiring verification."
        ),
    },
    "Cotton(lint)": {
        "t_abs_min": 15.0, "t_opt_min": 21.0, "t_opt_max": 30.0, "t_abs_max": 38.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-1000 mm/season (heavy rain harms boll opening)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/21-30/38 C & heuristic RH 45-75% pending primary verification)",
        "verification_notes": (
            "TNAU covers irrigated/rainfed cotton management; exact cardinal air temperatures (15/21-30/38 C) "
            "and RH range (45-75%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Sugarcane": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 35.0, "t_abs_max": 38.0,
        "rh_opt_min": 60.0, "rh_opt_max": 85.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1000-1500 mm/year (requires irrigation in drier zones)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Partially verified (TNAU 27-33 C sprouting & >38 C adverse limit verified; 15/20-35 C & RH require verification)",
        "verification_notes": (
            "TNAU documents 27-33 C optimum for sprouting, >38 C adverse effect, and 28-30 C day / 12-14 C night ripening. "
            "Retained 15/20-35/38 C bounds; numeric RH range (60-85%) is heuristic and requires verification."
        ),
    },
    "Jowar": {
        "t_abs_min": 15.0, "t_opt_min": 26.0, "t_opt_max": 30.0, "t_abs_max": 40.0,
        "rh_opt_min": 35.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "400-750 mm/season (drought-tolerant)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/26-30/40 C & heuristic RH 35-70% pending primary verification)",
        "verification_notes": (
            "TNAU documents multi-season sorghum cultivation; exact cardinal temperatures (15/26-30/40 C) "
            "and RH range (35-70%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Bajra": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 42.0,
        "rh_opt_min": 30.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "400-600 mm/season (semi-arid/drought-tolerant)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/20-30/42 C & heuristic RH 30-70% pending primary verification)",
        "verification_notes": (
            "TNAU notes drought resilience under rainfed/irrigated seasons; exact numeric bounds (15/20-30/42 C) "
            "and RH (30-70%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Ragi": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 27.0, "t_abs_max": 36.0,
        "rh_opt_min": 45.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-1000 mm/season",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/20-27/36 C & heuristic RH 45-80% pending primary verification)",
        "verification_notes": (
            "TNAU documents rainfed and irrigated ragi seasons; exact numeric temperature bounds (15/20-27/36 C) "
            "and RH (45-80%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Arhar/Tur": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 38.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1000 mm/season",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/20-30/38 C & heuristic RH 45-75% pending primary verification)",
        "verification_notes": (
            "Exact numeric temperature (15/20-30/38 C) and RH (45-75%) thresholds require verification against FAO EcoCrop / ICAR."
        ),
    },
    "Moong(Green Gram)": {
        "t_abs_min": 20.0, "t_opt_min": 25.0, "t_opt_max": 32.0, "t_abs_max": 40.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-800 mm/season (heavy rain at flowering harmful)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 20/25-32/40 C & heuristic RH 45-75% pending primary verification)",
        "verification_notes": (
            "TNAU documents irrigated/rainfed/rice-fallow greengram; exact numeric temp (20/25-32/40 C) "
            "and RH (45-75%) thresholds require primary verification."
        ),
    },
    "Urad": {
        "t_abs_min": 20.0, "t_opt_min": 27.0, "t_opt_max": 30.0, "t_abs_max": 40.0,
        "rh_opt_min": 50.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "400-600 mm/season",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 20/27-30/40 C & heuristic RH 50-80% pending primary verification)",
        "verification_notes": (
            "TNAU documents irrigated/rainfed/rice-fallow blackgram; exact numeric temperature (20/27-30/40 C) "
            "and RH (50-80%) thresholds require primary verification."
        ),
    },
    "Gram": {
        "t_abs_min": 10.0, "t_opt_min": 24.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 35.0, "rh_opt_max": 65.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "400-500 mm/season (cool-season pulse)",
        "source": _SRC_TNAU_BENGALGRAM["title"],
        "source_title": _SRC_TNAU_BENGALGRAM["title"],
        "source_url": _SRC_TNAU_BENGALGRAM["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (numeric temp bounds, esp. 24-30 C opt for cool-season Rabi pulse, & RH require verification)",
        "verification_notes": (
            "Bengalgram is a Rabi pulse; existing numeric bounds (especially 24-30 C opt) and RH (35-65%) "
            "require verification against primary FAO EcoCrop / ICAR references."
        ),
    },
    "Dry chillies": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 50.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif", "Rabi", "Whole Year"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1200 mm/season (dry weather needed at ripening)",
        "source": _SRC_IISR["title"],
        "source_title": _SRC_IISR["title"],
        "source_url": _SRC_IISR["url"],
        "secondary_source_url": _SRC_SPICES_BOARD["url"],
        "verification_status": "Partially verified (ICAR-IISR/AICRP 20-35 C growth & 600-1200 mm rainfall verified; 15 C min & RH require verification)",
        "verification_notes": (
            "ICAR-IISR/AICRP guidelines document 20-35 C germination/growth, 600-1200 mm rainfall, water-stagnation sensitivity, "
            "and dry ripening weather. Retained 15/20-30/35 C bounds; RH range (50-75%) is heuristic and requires verification."
        ),
    },
    "Turmeric": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 35.0, "t_abs_max": 38.0,
        "rh_opt_min": 65.0, "rh_opt_max": 90.0,
        "seasons": ("Whole Year", "Kharif"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1500+ mm/year (well-drained soil required)",
        "source": _SRC_IISR["title"],
        "source_title": _SRC_IISR["title"],
        "source_url": _SRC_IISR["url"],
        "secondary_source_url": _SRC_SPICES_BOARD["url"],
        "verification_status": "Partially verified (ICAR-IISR >=1500 mm/yr & well-drained soil verified; t_opt_max 35 C exceeds IISR 20-30 C; RH heuristic)",
        "verification_notes": (
            "ICAR-IISR cites 20-30 C ideal temperature and >=1500 mm annual rainfall on well-drained soils. "
            "Retained baseline t_opt_max=35 C / t_abs_max=38 C (requires verification against IISR 20-30 C) and heuristic RH (65-90%)."
        ),
    },
    "Sunflower": {
        "t_abs_min": 12.0, "t_opt_min": 20.0, "t_opt_max": 25.0, "t_abs_max": 35.0,
        "rh_opt_min": 40.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-700 mm/season (high humidity promotes head rot)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 12/20-25/35 C & heuristic RH 40-70% pending primary verification)",
        "verification_notes": (
            "TNAU documents rainfed/irrigated Kharif & Rabi seasons; exact numeric bounds (12/20-25/35 C) "
            "and RH (40-70%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Sesamum": {
        "t_abs_min": 18.0, "t_opt_min": 25.0, "t_opt_max": 35.0, "t_abs_max": 40.0,
        "rh_opt_min": 40.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "450-650 mm/season (sensitive to waterlogging)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 18/25-35/40 C & heuristic RH 40-70% pending primary verification)",
        "verification_notes": (
            "TNAU documents rainfed/irrigated gingelly cultivation; exact numeric temp (18/25-35/40 C) "
            "and RH (40-70%) thresholds require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Castor seed": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 35.0, "t_abs_max": 40.0,
        "rh_opt_min": 35.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "400-800 mm/season (drought-hardy; sensitive to waterlogging)",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/20-35/40 C & heuristic RH 35-70% pending primary verification)",
        "verification_notes": (
            "TNAU documents rainfed/irrigated castor seasons; existing 15/20-35/40 C bounds and RH (35-70%) "
            "require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Banana": {
        "t_abs_min": 12.0, "t_opt_min": 24.0, "t_opt_max": 30.0, "t_abs_max": 38.0,
        "rh_opt_min": 65.0, "rh_opt_max": 90.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1200-2500 mm/year",
        "source": _SRC_NHB["title"],
        "source_title": _SRC_NHB["title"],
        "source_url": _SRC_NHB["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 12/24-30/38 C & heuristic RH 65-90% pending primary verification)",
        "verification_notes": (
            "NHB hosts banana model project reports; exact numeric bounds (12/24-30/38 C) and field RH (65-90%) "
            "require primary FAO EcoCrop / NHB document verification."
        ),
    },
    "Mango": {
        "t_abs_min": 10.0, "t_opt_min": 24.0, "t_opt_max": 30.0, "t_abs_max": 48.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1500 mm/year (dry spell before flowering)",
        "source": _SRC_NHB["title"],
        "source_title": _SRC_NHB["title"],
        "source_url": _SRC_NHB["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 10/24-30/48 C, esp. 48 C abs_max, & RH 45-75% pending primary verification)",
        "verification_notes": (
            "NHB hosts mango model project reports; existing 10 C min / 48 C max and RH (45-75%) "
            "require primary FAO EcoCrop / NHB verification."
        ),
    },
    "Coconut": {
        "t_abs_min": 15.0, "t_opt_min": 25.0, "t_opt_max": 30.0, "t_abs_max": 40.0,
        "rh_opt_min": 65.0, "rh_opt_max": 90.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1300-2300 mm/year",
        "source": _SRC_CPCRI["title"],
        "source_title": _SRC_CPCRI["title"],
        "source_url": _SRC_CPCRI["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Partially verified (CPCRI ~27 C ideal mean & 1500-2300 mm rain verified; 15/40 C & RH require verification)",
        "verification_notes": (
            "ICAR-CPCRI documents ~27 C ideal mean temperature, drought stress >34-38 C, and 1500-2300+ mm annual rain. "
            "Retained 15/25-30/40 C bounds and 1300-2300 mm note; numeric RH (65-90%) requires verification."
        ),
        "unit_note": "Dataset records Coconut yield in nuts/ha rather than tonnes/ha.",
    },
    "Onion": {
        "t_abs_min": 5.0, "t_opt_min": 13.0, "t_opt_max": 24.0, "t_abs_max": 35.0,
        "rh_opt_min": 45.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-700 mm/season (dry conditions preferred at harvest)",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 5/13-24/35 C & heuristic field RH 45-70% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (5/13-24/35 C) and heuristic field RH (45-70%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Tomato": {
        "t_abs_min": 7.0, "t_opt_min": 20.0, "t_opt_max": 27.0, "t_abs_max": 35.0,
        "rh_opt_min": 50.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif", "Rabi", "Whole Year"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1300 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 7/20-27/35 C & heuristic RH 50-75% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (7/20-27/35 C) and heuristic RH (50-75%) pending primary FAO EcoCrop / NHB verification."
        ),
    },
    "Tobacco": {
        "t_abs_min": 14.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 50.0, "rh_opt_max": 75.0,
        "seasons": ("Rabi", "Kharif"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-800 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 14/20-30/35 C & heuristic RH 50-75% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (14/20-30/35 C) and heuristic RH (50-75%) pending primary FAO EcoCrop / ICAR-CTRI verification."
        ),
    },
    "Wheat": {
        "t_abs_min": 4.0, "t_opt_min": 15.0, "t_opt_max": 22.0, "t_abs_max": 35.0,
        "rh_opt_min": 40.0, "rh_opt_max": 70.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "450-650 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 4/15-22/35 C & heuristic RH 40-70% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (4/15-22/35 C) and heuristic RH (40-70%) pending primary FAO EcoCrop / ICAR-IIWBR verification."
        ),
    },
    "Soyabean": {
        "t_abs_min": 10.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 40.0,
        "rh_opt_min": 50.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "450-700 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 10/20-30/40 C & heuristic RH 50-80% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (10/20-30/40 C) and heuristic RH (50-80%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Cashewnut": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 55.0, "rh_opt_max": 85.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "800-1600 mm/year",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 15/20-30/35 C & heuristic RH 55-85% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (15/20-30/35 C) and heuristic RH (55-85%) pending primary FAO EcoCrop / ICAR-DCR verification."
        ),
    },
    "Coriander": {
        "t_abs_min": 10.0, "t_opt_min": 15.0, "t_opt_max": 25.0, "t_abs_max": 30.0,
        "rh_opt_min": 40.0, "rh_opt_max": 70.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-1400 mm/year",
        "source": _SRC_IISR["title"],
        "source_title": _SRC_IISR["title"],
        "source_url": _SRC_IISR["url"],
        "secondary_source_url": _SRC_SPICES_BOARD["url"],
        "verification_status": "Partially verified (ICAR-IISR Rabi cool-dry climate & >30 C adverse limit verified; 10/15-25 C & RH require verification)",
        "verification_notes": (
            "ICAR-IISR/Spices Board document cool-dry Rabi preference and adverse impact >30 C. "
            "Retained 10/15-25/30 C bounds and heuristic RH (40-70%) pending primary tabular verification."
        ),
    },
    "Horse-gram": {
        "t_abs_min": 15.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 35.0, "rh_opt_max": 70.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-900 mm/year",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/20-30/35 C & heuristic RH 35-70% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (15/20-30/35 C) and heuristic RH (35-70%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Cowpea(Lobia)": {
        "t_abs_min": 15.0, "t_opt_min": 25.0, "t_opt_max": 35.0, "t_abs_max": 40.0,
        "rh_opt_min": 45.0, "rh_opt_max": 75.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-1500 mm/year",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 15/25-35/40 C & heuristic RH 45-75% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (15/25-35/40 C) and heuristic RH (45-75%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Potato": {
        "t_abs_min": 7.0, "t_opt_min": 15.0, "t_opt_max": 25.0, "t_abs_max": 30.0,
        "rh_opt_min": 55.0, "rh_opt_max": 80.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "500-800 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 7/15-25/30 C & heuristic RH 55-80% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (7/15-25/30 C) and heuristic RH (55-80%) pending primary FAO EcoCrop / ICAR-CPRI verification."
        ),
    },
    "Brinjal": {
        "t_abs_min": 15.0, "t_opt_min": 25.0, "t_opt_max": 35.0, "t_abs_max": 40.0,
        "rh_opt_min": 50.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif", "Rabi", "Whole Year"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1200 mm/cycle",
        "source": _SRC_FAO_ECOCROP["title"],
        "source_title": _SRC_FAO_ECOCROP["title"],
        "source_url": _SRC_FAO_ECOCROP["url"],
        "secondary_source_url": _SRC_TNAU_PORTAL["url"],
        "verification_status": "Requires verification (baseline 15/25-35/40 C & heuristic RH 50-80% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (15/25-35/40 C) and heuristic RH (50-80%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Bhindi": {
        "t_abs_min": 12.0, "t_opt_min": 20.0, "t_opt_max": 30.0, "t_abs_max": 35.0,
        "rh_opt_min": 50.0, "rh_opt_max": 80.0,
        "seasons": ("Kharif", "Rabi"),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1200 mm/cycle",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 12/20-30/35 C & heuristic RH 50-80% pending primary verification)",
        "verification_notes": (
            "Retained baseline temperature (12/20-30/35 C) and heuristic RH (50-80%) pending primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Papaya": {
        "t_abs_min": 12.0, "t_opt_min": 21.0, "t_opt_max": 33.0, "t_abs_max": 44.0,
        "rh_opt_min": 60.0, "rh_opt_max": 85.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1200-2500 mm/year",
        "source": _SRC_NHB["title"],
        "source_title": _SRC_NHB["title"],
        "source_url": _SRC_NHB["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 12/21-33/44 C & heuristic RH 60-85% pending primary verification)",
        "verification_notes": (
            "NHB hosts papaya model project reports; retained baseline 12/21-33/44 C and heuristic RH (60-85%) pending primary verification."
        ),
    },
    "Safflower": {
        "t_abs_min": 5.0, "t_opt_min": 20.0, "t_opt_max": 32.0, "t_abs_max": 45.0,
        "rh_opt_min": 35.0, "rh_opt_max": 65.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "600-1000 mm/year",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 5/20-32/45 C & heuristic RH 35-65% pending primary verification)",
        "verification_notes": (
            "TNAU documents rainfed winter safflower; existing 5/20-32/45 C bounds and RH (35-65%) require primary FAO EcoCrop / ICAR verification."
        ),
    },
    "Rapeseed &Mustard": {
        "t_abs_min": 7.0, "t_opt_min": 15.0, "t_opt_max": 28.0, "t_abs_max": 40.0,
        "rh_opt_min": 40.0, "rh_opt_max": 75.0,
        "seasons": ("Rabi",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "700-2400 mm/year",
        "source": _SRC_TNAU_PORTAL["title"],
        "source_title": _SRC_TNAU_PORTAL["title"],
        "source_url": _SRC_TNAU_PORTAL["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Requires verification (baseline 7/15-28/40 C & heuristic RH 40-75% pending primary verification)",
        "verification_notes": (
            "Retained baseline 7/15-28/40 C bounds and RH (40-75%) pending primary FAO EcoCrop / ICAR-DRMR verification."
        ),
    },
    "Arecanut": {
        "t_abs_min": 15.0, "t_opt_min": 22.0, "t_opt_max": 32.0, "t_abs_max": 38.0,
        "rh_opt_min": 65.0, "rh_opt_max": 90.0,
        "seasons": ("Whole Year",),
        "waterlogging_tolerant": False,
        "seasonal_rain_note": "1500-3000 mm/year",
        "source": _SRC_CPCRI["title"],
        "source_title": _SRC_CPCRI["title"],
        "source_url": _SRC_CPCRI["url"],
        "secondary_source_url": _SRC_FAO_ECOCROP["url"],
        "verification_status": "Partially verified (CPCRI 14-36 C flourishing, 4-40 C survival, 2000-4500 mm rain & ~80% ideal RH verified; 15/22-32/38 C & RH band require verification)",
        "verification_notes": (
            "ICAR-CPCRI documents 14-36 C flourishing range (4-40 C survival), 2000-4500 mm rainfall (750 mm irrigated), "
            "and ~80% ideal RH. Retained baseline 15/22-32/38 C bounds and 65-90% RH band."
        ),
    },
}


def validate_crop_profile(crop_name, profile):
    """Validate agronomic profile thresholds before scoring. Returns list of issues."""
    issues = []
    if not isinstance(profile, dict):
        return [f"{crop_name}: profile is not a dictionary"]

    t_keys = ("t_abs_min", "t_opt_min", "t_opt_max", "t_abs_max")
    rh_keys = ("rh_opt_min", "rh_opt_max")

    for k in t_keys + rh_keys:
        val = profile.get(k)
        if (
            val is None
            or isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(float(val))
        ):
            issues.append(f"{crop_name}: invalid or non-finite '{k}' ({val})")

    if not issues:
        t_min, t_opt_min, t_opt_max, t_max = (float(profile[k]) for k in t_keys)
        if not (t_min < t_opt_min <= t_opt_max < t_max):
            issues.append(
                f"{crop_name}: temperature thresholds violate t_abs_min < t_opt_min <= t_opt_max < t_abs_max "
                f"({t_min}, {t_opt_min}, {t_opt_max}, {t_max})"
            )
        rh_min, rh_max = float(profile["rh_opt_min"]), float(profile["rh_opt_max"])
        if not (0.0 <= rh_min <= rh_max <= 100.0):
            issues.append(
                f"{crop_name}: humidity thresholds violate 0 <= rh_opt_min <= rh_opt_max <= 100 "
                f"({rh_min}, {rh_max})"
            )

    seasons = profile.get("seasons")
    if not seasons or not isinstance(seasons, (tuple, list)):
        issues.append(f"{crop_name}: missing documented 'seasons'")

    return issues


def _sanitize_error(message, *secrets):
    text = str(message)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text


def _normalize_key(text):
    cleaned = " ".join(str(text or "").strip().split()).lower()
    if cleaned.endswith(" district"):
        cleaned = cleaned[: -len(" district")].strip()
    return cleaned


def get_district_query_candidates(district):
    cleaned = " ".join(str(district or "").strip().split())
    if not cleaned:
        return ()

    normalized = _normalize_key(cleaned)
    if normalized in DISTRICT_WEATHER_ALIASES:
        return DISTRICT_WEATHER_ALIASES[normalized]

    dotless = normalized.replace(".", "")
    if dotless in _DOTLESS_WEATHER_ALIASES:
        return _DOTLESS_WEATHER_ALIASES[dotless]

    return (cleaned,)


def resolve_historical_districts(selected_district, available_districts):
    """Map a current AP district name to matching district rows in the loaded dataset."""
    if not selected_district or available_districts is None or len(available_districts) == 0:
        return [], False

    available_lookup = {str(d).strip().upper(): str(d).strip() for d in available_districts if pd.notna(d)}
    norm = _normalize_key(selected_district)
    dotless = norm.replace(".", "")

    # 1. Direct match (handles datasets that already contain modern district names or exact matches)
    direct_upper = str(selected_district).strip().upper()
    if direct_upper in available_lookup:
        return [available_lookup[direct_upper]], False

    # 2. Check alias/parent district mapping
    mapped = DISTRICT_TO_HISTORICAL.get(norm) or _DOTLESS_HISTORICAL_MAP.get(dotless)
    if not mapped:
        return [], False

    matched = [available_lookup[m.upper()] for m in mapped if m.upper() in available_lookup]
    is_parent_mapping = not (len(matched) == 1 and matched[0].upper() == direct_upper)
    return matched, is_parent_mapping


def infer_default_season(dt_obj=None):
    """Infer Indian agricultural season (Kharif, Rabi, Whole Year) from calendar month."""
    now = dt_obj or datetime.now()
    month = now.month
    if 6 <= month <= 10:
        return "Kharif"
    if month >= 11 or month <= 3:
        return "Rabi"
    return "Whole Year"


# ==============================
# 🌾 Clean & Prepare Yield Data
# ==============================


def prepare_yield_df(raw_df, raw_records_retrieved=None):
    """Validate, clean, deduplicate, and compute yield strictly for valid positive-area records."""
    if raw_df is None or raw_df.empty:
        return None, "Dataset is empty; no records to process.", {}

    df = raw_df.copy()
    df.columns = df.columns.str.strip().str.lower()

    required_cols = {"state_name", "district_name", "crop", "season", "crop_year", "area_", "production_"}
    if not required_cols.issubset(df.columns):
        return None, f"Unexpected columns: {list(df.columns)}", {}

    total_input = int(raw_records_retrieved) if raw_records_retrieved is not None else len(df)

    df = df[df["state_name"].astype(str).str.strip().str.lower() == "andhra pradesh"].copy()
    ap_raw_count = len(df)
    if df.empty:
        return None, "No Andhra Pradesh records found in the dataset.", {"raw_records_retrieved": total_input}

    for col in ("district_name", "crop", "season"):
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].str.lower().isin({"", "nan", "none", "na", "n/a", "null"}), col] = np.nan

    df["crop_year"] = pd.to_numeric(df["crop_year"], errors="coerce")
    df["area_"] = pd.to_numeric(df["area_"], errors="coerce")
    df["production_"] = pd.to_numeric(df["production_"], errors="coerce")

    # Validate required fields, year bounds, positive area, and non-negative production before yield computation
    valid_mask = (
        df["district_name"].notna()
        & df["crop"].notna()
        & df["season"].notna()
        & df["crop_year"].notna()
        & np.isfinite(df["crop_year"])
        & (df["crop_year"] >= 1900)
        & (df["crop_year"] <= 2100)
        & (df["crop_year"] == df["crop_year"].round())
        & df["area_"].notna()
        & np.isfinite(df["area_"])
        & (df["area_"] > 0)
        & df["production_"].notna()
        & np.isfinite(df["production_"])
        & (df["production_"] >= 0)
    )
    excluded_invalid_count = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    if df.empty:
        return None, "No valid Andhra Pradesh records remained after validating area (>0) and production (>=0).", {
            "raw_records_retrieved": total_input,
            "ap_raw_count": ap_raw_count,
            "excluded_invalid_count": excluded_invalid_count,
            "duplicates_removed": 0,
            "valid_records_retained": 0,
        }

    df["crop_year"] = df["crop_year"].astype(int)

    # Remove duplicate district-year-season-crop rows if present
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["district_name", "crop_year", "season", "crop"], keep="first").copy()
    duplicates_removed = int(before_dedup - len(df))

    # Compute yield strictly after positive-area validation
    df["yield"] = df["production_"] / df["area_"]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["yield"]).copy()
    df = df[df["yield"] >= 0].copy()

    if df.empty:
        return None, "No valid Andhra Pradesh records found after yield calculation.", {}

    data_stats = {
        "raw_records_retrieved": total_input,
        "ap_raw_count": ap_raw_count,
        "excluded_invalid_count": excluded_invalid_count,
        "duplicates_removed": duplicates_removed,
        "valid_records_retained": len(df),
        "year_min": int(df["crop_year"].min()),
        "year_max": int(df["crop_year"].max()),
        "zero_production_records": int((df["production_"] == 0).sum()),
    }
    return df, None, data_stats


@st.cache_data(ttl=3600)
def load_yield_data(api_key):
    """Fetch all Andhra Pradesh historical crop records from data.gov.in with full pagination."""
    if not api_key:
        return None, "DATA_GOV_API_KEY environment variable is not set.", {}

    url = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
    page_limit = 5000
    offset = 0
    all_records = []
    expected_total = None
    seen_first_pages = set()

    while True:
        params = {
            "api-key": api_key,
            "format": "json",
            "limit": page_limit,
            "offset": offset,
            "filters[state_name]": "Andhra Pradesh",
        }
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=25)
            data = response.json()
        except requests.RequestException as exc:
            return None, f"data.gov.in request failed: {_sanitize_error(exc, api_key)}", {}
        except ValueError:
            return None, f"Invalid JSON response (HTTP {response.status_code})", {}

        if response.status_code != 200 or not isinstance(data, dict) or "records" not in data:
            err = (data.get("error") or data.get("message")) if isinstance(data, dict) else response.text[:200]
            return None, f"data.gov.in error (HTTP {response.status_code}): {_sanitize_error(err, api_key)}", {}

        records = data["records"]
        if not isinstance(records, list):
            return None, "data.gov.in returned an invalid 'records' payload.", {}

        raw_total = data.get("total")
        if raw_total is not None:
            try:
                expected_total = int(raw_total)
            except (TypeError, ValueError):
                expected_total = None

        if not records:
            break

        page_sig = repr(records[0]) if records else ""
        if offset > 0 and page_sig in seen_first_pages and expected_total is None:
            return (
                None,
                f"data.gov.in pagination repeated identical records at offset {offset} without a valid total count.",
                {"raw_records_retrieved": len(all_records)},
            )
        seen_first_pages.add(page_sig)

        all_records.extend(records)

        if len(records) < page_limit:
            break
        if expected_total is not None and len(all_records) >= expected_total:
            break
        offset += len(records)
        if offset > 500000:
            return (
                None,
                f"data.gov.in pagination exceeded safety limit (500,000 rows) at offset {offset}.",
                {"raw_records_retrieved": len(all_records), "expected_total": expected_total},
            )

    if expected_total is not None and len(all_records) < expected_total:
        return (
            None,
            f"Incomplete pagination from data.gov.in: retrieved {len(all_records)} of {expected_total} expected records.",
            {"raw_records_retrieved": len(all_records), "expected_total": expected_total},
        )

    df, err, stats = prepare_yield_df(pd.DataFrame(all_records), raw_records_retrieved=len(all_records))
    if stats is not None:
        stats["expected_total"] = expected_total
        stats["source_mode"] = "data.gov.in API"
    return df, err, stats


# ==============================
# 🌦️ Geocode & Get Weather Data
# ==============================


@st.cache_data(ttl=86400)
def geocode_district(district, api_key):
    if not api_key:
        return None, "OPENWEATHER_API_KEY environment variable is not set."

    candidates = get_district_query_candidates(district)
    if not candidates:
        return None, "Please select a valid district name."

    for candidate in candidates:
        params = {
            "q": f"{candidate},Andhra Pradesh,IN",
            "limit": 5,
            "appid": api_key,
        }
        try:
            response = requests.get(OPENWEATHER_GEO_URL, params=params, timeout=15)
            data = response.json()
        except requests.RequestException as exc:
            return None, f"Geocoding request failed for '{district}': {_sanitize_error(exc, api_key)}"
        except ValueError:
            return None, f"Geocoding API returned invalid JSON (HTTP {response.status_code}) for '{district}'."

        if response.status_code != 200:
            err_msg = data.get("message", "Unknown error") if isinstance(data, dict) else "Unknown error"
            return None, f"Geocoding API error ({response.status_code}) for '{district}': {_sanitize_error(err_msg, api_key)}"

        if not isinstance(data, list):
            continue

        ap_matches = [
            item
            for item in data
            if isinstance(item, dict)
            and str(item.get("country", "")).strip().upper() == "IN"
            and "andhra pradesh" in str(item.get("state", "")).strip().lower()
            and item.get("lat") is not None
            and item.get("lon") is not None
        ]

        if ap_matches:
            best_match = ap_matches[0]
            return {
                "query_used": candidate,
                "name": best_match.get("name", candidate),
                "state": best_match.get("state", "Andhra Pradesh"),
                "country": best_match.get("country", "IN"),
                "lat": float(best_match["lat"]),
                "lon": float(best_match["lon"]),
            }, None

    return None, (
        f"Geocoding error: Could not find '{district}' in Andhra Pradesh, India "
        "via the OpenWeather Geocoding API."
    )


@st.cache_data(ttl=300)
def fetch_current_weather_by_coords(lat, lon, district_label, api_key):
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": "metric",
    }
    try:
        response = requests.get(OPENWEATHER_WEATHER_URL, params=params, timeout=15)
        data = response.json()
    except requests.RequestException as exc:
        return None, f"Weather request failed for '{district_label}': {_sanitize_error(exc, api_key)}"
    except ValueError:
        return None, f"Weather API returned invalid JSON (HTTP {response.status_code}) for '{district_label}'."

    if response.status_code != 200:
        err_msg = data.get("message", "Unknown error") if isinstance(data, dict) else "Unknown error"
        return None, f"Weather API error ({response.status_code}) for '{district_label}': {_sanitize_error(err_msg, api_key)}"

    return data, None


def _parse_valid_float(value, min_val=None, max_val=None):
    """Return finite float if within [min_val, max_val], else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    if min_val is not None and num < min_val:
        return None
    if max_val is not None and num > max_val:
        return None
    return num


def get_weather(district):
    api_key = os.getenv("OPENWEATHER_API_KEY") or OPENWEATHER_API_KEY
    location, geo_error = geocode_district(district, api_key)
    if geo_error:
        return None, geo_error

    data, weather_error = fetch_current_weather_by_coords(
        location["lat"], location["lon"], district, api_key
    )
    if weather_error:
        return None, weather_error

    main_data = data.get("main") if isinstance(data, dict) else None
    if not isinstance(main_data, dict):
        return None, f"Weather API returned incomplete observation data for '{district}'."

    temperature = _parse_valid_float(main_data.get("temp"), min_val=-50.0, max_val=65.0)
    humidity = _parse_valid_float(main_data.get("humidity"), min_val=0.0, max_val=100.0)
    if temperature is None or humidity is None:
        return None, (
            f"Weather API returned missing or invalid temperature/humidity values for '{district}' "
            f"(temp={main_data.get('temp')}, humidity={main_data.get('humidity')})."
        )

    # Never convert unavailable rainfall to 0; preserve None when absent.
    rain_data = data.get("rain") if isinstance(data.get("rain"), dict) else {}
    rain_1h = _parse_valid_float(rain_data.get("1h"), min_val=0.0)
    rain_3h = _parse_valid_float(rain_data.get("3h"), min_val=0.0)
    if rain_1h is not None:
        rainfall = rain_1h
        rainfall_period = "1h"
        rainfall_reported = True
    elif rain_3h is not None:
        rainfall = rain_3h
        rainfall_period = "3h"
        rainfall_reported = True
    else:
        rainfall = None
        rainfall_period = None
        rainfall_reported = False

    weather_entries = data.get("weather") if isinstance(data.get("weather"), list) else []
    first_weather = weather_entries[0] if weather_entries and isinstance(weather_entries[0], dict) else {}
    weather_main = str(first_weather.get("main") or "Unknown")
    weather_description = str(first_weather.get("description") or "Unavailable")

    dt_ts = data.get("dt")
    tz_offset = data.get("timezone", 19800)
    if isinstance(dt_ts, (int, float)):
        obs_tz = timezone(timedelta(seconds=int(tz_offset)))
        observed_at = datetime.fromtimestamp(dt_ts, tz=obs_tz).strftime("%Y-%m-%d %H:%M %Z")
    else:
        observed_at = "Unavailable"

    return {
        "selected_district": district,
        "geocoded_name": location["name"],
        "state": location["state"],
        "country": location["country"],
        "lat": location["lat"],
        "lon": location["lon"],
        "station_name": data.get("name") or location["name"],
        "observed_at": observed_at,
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
        "rainfall_period": rainfall_period,
        "rainfall_reported": rainfall_reported,
        "weather_main": weather_main,
        "weather_description": weather_description,
    }, None


# ==============================
# ⚠ Climate Risk & Real-Time Weather Advice
# ==============================


def assess_climate_risk(weather):
    """Score short-term climate risk (0-100) using only valid available weather observations."""
    if not weather:
        return None, [], ["All weather observations unavailable"]

    raw_points = 0
    max_possible = 0
    factors = []
    excluded = []

    temperature = _parse_valid_float(weather.get("temperature"), min_val=-50.0, max_val=65.0)
    if temperature is not None:
        max_possible += 35
        if temperature > 38:
            raw_points += 35
            factors.append(f"High heat stress ({temperature:.1f} °C > 38 °C)")
        elif temperature > 35:
            raw_points += 20
            factors.append(f"Moderate heat stress ({temperature:.1f} °C > 35 °C)")
        elif temperature < 12:
            raw_points += 20
            factors.append(f"Low temperature stress ({temperature:.1f} °C < 12 °C)")
        else:
            factors.append(f"Normal temperature ({temperature:.1f} °C)")
    else:
        excluded.append("Temperature (missing or invalid)")

    humidity = _parse_valid_float(weather.get("humidity"), min_val=0.0, max_val=100.0)
    if humidity is not None:
        max_possible += 25
        if humidity < 35:
            raw_points += 25
            factors.append(f"Very low humidity / desiccation stress ({humidity:.0f}% < 35%)")
        elif humidity < 45:
            raw_points += 12
            factors.append(f"Moderately low humidity ({humidity:.0f}% < 45%)")
        elif humidity > 85:
            raw_points += 20
            factors.append(f"High humidity / fungal & pest risk ({humidity:.0f}% > 85%)")
        else:
            factors.append(f"Moderate humidity ({humidity:.0f}%)")
    else:
        excluded.append("Humidity (missing or invalid)")

    weather_main = str(weather.get("weather_main", "")).lower()
    weather_desc = str(weather.get("weather_description", "")).lower()
    if weather_main and weather_main != "unknown":
        max_possible += 20
        if weather_main in {"thunderstorm", "squall", "tornado"}:
            raw_points += 20
            factors.append(f"Severe weather alert ({weather['weather_description']})")
        elif "heavy" in weather_desc or "extreme" in weather_desc:
            raw_points += 15
            factors.append(f"Adverse weather condition ({weather['weather_description']})")
        else:
            factors.append(f"Stable sky condition ({weather['weather_description']})")
    else:
        excluded.append("Weather condition")

    rain_val = _parse_valid_float(weather.get("rainfall"), min_val=0.0)
    if weather.get("rainfall_reported") and rain_val is not None:
        max_possible += 20
        period = weather.get("rainfall_period") or "1h"
        hourly_equiv = rain_val / 3.0 if period == "3h" else rain_val
        if hourly_equiv > 30:
            raw_points += 20
            factors.append(f"Heavy active rainfall ({rain_val:.1f} mm / {period}) — short-term runoff/waterlogging risk")
        elif hourly_equiv > 10:
            raw_points += 10
            factors.append(f"Moderate active rainfall ({rain_val:.1f} mm / {period}) — delay spraying")
        else:
            factors.append(f"Light active rainfall ({rain_val:.1f} mm / {period})")
    else:
        excluded.append("Rainfall (short-term observation unavailable; excluded, not treated as 0 mm)")

    if max_possible == 0:
        return None, factors, excluded

    normalized_score = round((raw_points / max_possible) * 100)
    return normalized_score, factors, excluded


def build_weather_farming_advice(selected_district, weather):
    """Generate real-time field operations advice from current weather observations only."""
    temperature = _parse_valid_float(weather.get("temperature"), min_val=-50.0, max_val=65.0)
    humidity = _parse_valid_float(weather.get("humidity"), min_val=0.0, max_val=100.0)
    rainfall = _parse_valid_float(weather.get("rainfall"), min_val=0.0)
    rainfall_reported = bool(weather.get("rainfall_reported"))
    weather_main = str(weather.get("weather_main", "")).lower()
    weather_desc = str(weather.get("weather_description", "Unavailable"))

    if temperature is None or humidity is None:
        return [("warning", f"Live weather values for {selected_district} are incomplete or invalid; field weather advice cannot be generated.")]

    advisories = []

    if weather_main in {"thunderstorm", "squall", "tornado"}:
        advisories.append(("warning", f"Severe weather ({weather_desc}) in {selected_district}: halt pesticide spraying and secure field drainage."))

    if rainfall_reported and rainfall is not None:
        period = weather.get("rainfall_period") or "1h"
        hourly_equiv = rainfall / 3.0 if period == "3h" else rainfall
        if hourly_equiv > 20:
            advisories.append(("warning", f"Heavy short-term rainfall ({rainfall:.1f} mm in {period}) observed in {selected_district}: avoid fertilizer application and clear drainage channels."))
        elif hourly_equiv > 2:
            advisories.append(("info", f"Active short-term rainfall ({rainfall:.1f} mm in {period}) observed in {selected_district}: postpone foliar spraying until foliage dries."))
        else:
            advisories.append(("info", f"Light short-term rainfall ({rainfall:.1f} mm in {period}) observed in {selected_district}: this snapshot does not indicate seasonal water availability."))
    else:
        advisories.append(("info", f"Short-term rainfall measurement is unavailable for {selected_district}; verify local soil moisture and irrigation availability before sowing."))

    if temperature > 38:
        advisories.append(("warning", f"High current heat ({temperature:.1f} °C) in {selected_district}: schedule irrigation in early morning or late evening to limit evapotranspiration loss."))
    elif temperature > 35:
        advisories.append(("info", f"Warm current conditions ({temperature:.1f} °C) in {selected_district}: monitor young seedlings for moisture stress."))

    if humidity > 85:
        advisories.append(("warning", f"High current relative humidity ({humidity:.0f}%) in {selected_district}: scout crops closely for fungal blight, blast, or mildew."))
    elif humidity < 35:
        advisories.append(("warning", f"Very dry current air ({humidity:.0f}% humidity) in {selected_district}: conserve soil moisture via mulching or timely irrigation."))

    if not advisories or all(level == "info" for level, _ in advisories):
        advisories.append(("success", f"Current weather snapshot in {selected_district} ({temperature:.1f} °C, {humidity:.0f}% humidity, {weather_desc}) shows no acute short-term weather hazard for routine field work."))

    return advisories


# ==============================
# 🏆 Transparent Agronomic + Historical Crop Recommendation
# ==============================


def _score_temperature_suitability(temp, profile):
    """FAO EcoCrop trapezoidal temperature suitability in [0.0, 1.0].
    Returns None if temperature or profile thresholds are invalid."""
    temp_val = _parse_valid_float(temp, min_val=-50.0, max_val=65.0)
    if temp_val is None:
        return None
    if validate_crop_profile("profile", profile):
        return None

    t_min, t_opt_min, t_opt_max, t_max = (
        float(profile["t_abs_min"]),
        float(profile["t_opt_min"]),
        float(profile["t_opt_max"]),
        float(profile["t_abs_max"]),
    )
    if temp_val <= t_min or temp_val >= t_max:
        return 0.0
    if t_opt_min <= temp_val <= t_opt_max:
        return 1.0
    if temp_val < t_opt_min:
        return (temp_val - t_min) / (t_opt_min - t_min)
    return (t_max - temp_val) / (t_max - t_opt_max)


def _score_humidity_suitability(humidity, profile):
    """Humidity suitability in [0.0, 1.0] against preferred range using a heuristic
    20-percentage-point linear taper margin (model assumption, not an FAO standard).
    Returns None if humidity or profile thresholds are invalid."""
    rh_val = _parse_valid_float(humidity, min_val=0.0, max_val=100.0)
    if rh_val is None:
        return None
    if validate_crop_profile("profile", profile):
        return None

    rh_min, rh_max = float(profile["rh_opt_min"]), float(profile["rh_opt_max"])
    if rh_min <= rh_val <= rh_max:
        return 1.0
    margin = HUMIDITY_TAPER_MARGIN_PCT
    if rh_val < rh_min:
        return max(0.0, 1.0 - (rh_min - rh_val) / margin)
    return max(0.0, 1.0 - (rh_val - rh_max) / margin)


def _evaluate_season_compatibility(target_season, documented_seasons):
    """Verify season compatibility strictly from the crop's documented growing seasons."""
    if target_season in documented_seasons:
        return True, 1.0, f"Compatible (documented {target_season} crop)"
    if "Whole Year" in documented_seasons and target_season != "Whole Year":
        return True, 0.75, "Compatible (documented Whole Year / perennial crop)"
    return False, 0.0, f"Incompatible (documented: {', '.join(documented_seasons)})"


def recommend_top_crops(df, selected_district, target_season, weather):
    """Compute reproducible top-3 crop recommendations combining:
    1) Historical District-Season Performance (0-50 pts):
       - Same-crop AP district yield ranking: 25 pts
       - Multi-year CV consistency (requires >= 2 valid years): 15 pts
       - Relative average cultivated area proxy (log-normalized): 10 pts
    2) Current Weather & Season Suitability (0-50 pts):
       - Trapezoidal temperature suitability: 25 pts
       - Heuristic humidity suitability: 15 pts
       - Documented season compatibility: 10 pts
       (Short-term rainfall is NEVER used to alter suitability ranking.)
    """
    base_meta = {
        "matched_districts": [],
        "is_parent_mapping": False,
        "unprofiled_crops": [],
        "season_incompatible_crops": [],
        "invalid_profile_crops": [],
        "missing_reason": None,
    }

    if df is None or df.empty:
        base_meta["missing_reason"] = "Historical dataset is empty."
        return [], base_meta

    required_rec_cols = {"district_name", "crop", "season", "crop_year", "area_", "yield"}
    if not required_rec_cols.issubset(df.columns):
        base_meta["missing_reason"] = "Historical dataset is missing required columns for recommendation."
        return [], base_meta

    if not weather:
        base_meta["missing_reason"] = "Live weather data is unavailable."
        return [], base_meta

    temp_valid = _parse_valid_float(weather.get("temperature"), min_val=-50.0, max_val=65.0)
    rh_valid = _parse_valid_float(weather.get("humidity"), min_val=0.0, max_val=100.0)
    if temp_valid is None or rh_valid is None:
        base_meta["missing_reason"] = "Current temperature or humidity observation is missing or invalid."
        return [], base_meta

    matched_districts, is_parent_mapping = resolve_historical_districts(
        selected_district, df["district_name"].unique()
    )
    if not matched_districts:
        base_meta["missing_reason"] = (
            f"No historical crop production records exist in the loaded dataset for "
            f"'{selected_district}' or a mapped parent district."
        )
        return [], base_meta

    base_meta["matched_districts"] = matched_districts
    base_meta["is_parent_mapping"] = is_parent_mapping

    district_df = df[df["district_name"].isin(matched_districts)].copy()
    season_df = district_df[district_df["season"] == target_season].copy()

    # Do NOT silently substitute all-season records when the selected season has no records.
    if season_df.empty:
        base_meta["missing_reason"] = (
            f"No historical crop production records exist for season '{target_season}' in "
            f"{', '.join(matched_districts)}."
        )
        return [], base_meta

    # Clean valid yield, positive area, and finite year within the selected season
    valid_season_df = season_df[
        np.isfinite(season_df["yield"])
        & (season_df["yield"] >= 0)
        & np.isfinite(season_df["area_"])
        & (season_df["area_"] > 0)
        & season_df["crop_year"].notna()
        & np.isfinite(season_df["crop_year"])
    ].copy()
    if valid_season_df.empty:
        base_meta["missing_reason"] = (
            f"No valid positive-area historical records exist for '{target_season}' in "
            f"{', '.join(matched_districts)}."
        )
        return [], base_meta

    # Statewide reference strictly within the SAME season and grouped by crop + district
    # so crops with different units (e.g. Coconut nuts/ha vs tonnes/ha) are never compared across crops.
    state_ref_df = df[
        (df["season"] == target_season)
        & np.isfinite(df["yield"])
        & (df["yield"] >= 0)
        & np.isfinite(df["area_"])
        & (df["area_"] > 0)
    ]
    state_district_means = (
        state_ref_df.groupby(["crop", "district_name"])["yield"].mean().reset_index()
    )

    crop_stats = valid_season_df.groupby("crop").agg(
        mean_yield=("yield", "mean"),
        record_count=("yield", "count"),
        mean_area=("area_", "mean"),
    )

    valid_areas = crop_stats["mean_area"].replace([np.inf, -np.inf], np.nan).dropna()
    valid_areas = valid_areas[valid_areas > 0]
    max_log_area = float(np.log1p(valid_areas.max())) if not valid_areas.empty else 0.0

    unprofiled_crops = []
    season_incompatible_crops = []
    invalid_profile_crops = []
    scored_rows = []

    for crop_name, row in crop_stats.iterrows():
        profile = CROP_AGRONOMIC_PROFILES.get(crop_name)
        if profile is None:
            unprofiled_crops.append(crop_name)
            continue

        profile_issues = validate_crop_profile(crop_name, profile)
        if profile_issues:
            invalid_profile_crops.append(f"{crop_name} ({'; '.join(profile_issues)})")
            continue

        # Enforce documented season compatibility strictly
        is_season_compatible, season_ratio, season_status = _evaluate_season_compatibility(
            target_season, profile["seasons"]
        )
        if not is_season_compatible:
            season_incompatible_crops.append(
                f"{crop_name} (documented: {', '.join(profile['seasons'])})"
            )
            continue

        # --- 1. Historical Performance Score (0 - 50) ---
        mean_yield = _parse_valid_float(row["mean_yield"], min_val=0.0)
        crop_dist_vals = state_district_means.loc[
            state_district_means["crop"] == crop_name, "yield"
        ].dropna()
        crop_dist_vals = crop_dist_vals[np.isfinite(crop_dist_vals) & (crop_dist_vals >= 0)]
        n_ap_districts = int(len(crop_dist_vals))

        if mean_yield is None or n_ap_districts == 0:
            rel_yield = None
            yield_pts = 0.0
            rank_note = "unavailable (no valid historical yield)"
        elif n_ap_districts == 1:
            rel_yield = 0.5
            yield_pts = 25.0 * rel_yield
            rank_note = "single AP historical district (neutral 0.50 relative rank)"
        else:
            rel_yield = float((crop_dist_vals <= mean_yield).mean())
            yield_pts = 25.0 * rel_yield
            rank_note = f"{rel_yield * 100:.0f}th percentile among {n_ap_districts} AP districts"

        # Multi-year consistency (requires >= 2 valid annual observations)
        annual_yields = (
            valid_season_df[valid_season_df["crop"] == crop_name]
            .groupby("crop_year")["yield"]
            .mean()
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        annual_yields = annual_yields[annual_yields >= 0]
        consistency_years = int(len(annual_yields))

        if consistency_years < 2:
            yield_cv = None
            consistency_pts = 0.0
            consistency_note = (
                f"0.0/15 (insufficient annual observations: {consistency_years} year; >=2 required)"
            )
        else:
            annual_mean = float(annual_yields.mean())
            if abs(annual_mean) <= 0.0 or not math.isfinite(annual_mean):
                yield_cv = None
                consistency_pts = 0.0
                consistency_note = (
                    f"0.0/15 (zero mean annual yield across {consistency_years} years; CV undefined)"
                )
            else:
                annual_std = float(annual_yields.std(ddof=1))
                if not math.isfinite(annual_std):
                    yield_cv = None
                    consistency_pts = 0.0
                    consistency_note = (
                        f"0.0/15 (non-finite annual yield dispersion across {consistency_years} years)"
                    )
                else:
                    yield_cv = annual_std / abs(annual_mean)
                    consistency_pts = 15.0 / (1.0 + yield_cv)
                    consistency_note = (
                        f"{consistency_pts:.1f}/15 (CV = {yield_cv:.3f} across {consistency_years} years)"
                    )

        # Relative Average Cultivated Area Score (proxy; NOT crop adoption rate)
        mean_area = _parse_valid_float(row["mean_area"], min_val=0.0)
        if mean_area is not None and mean_area > 0.0 and max_log_area > 0.0:
            area_pts = 10.0 * (float(np.log1p(mean_area)) / max_log_area)
        else:
            area_pts = 0.0

        historical_score = float(np.clip(yield_pts + consistency_pts + area_pts, 0.0, 50.0))

        # --- 2. Current Weather & Season Suitability Score (0 - 50) ---
        temp_ratio = _score_temperature_suitability(temp_valid, profile)
        rh_ratio = _score_humidity_suitability(rh_valid, profile)
        if temp_ratio is None or rh_ratio is None:
            invalid_profile_crops.append(f"{crop_name} (weather scoring failed validation)")
            continue

        temp_pts = 25.0 * temp_ratio
        rh_pts = 15.0 * rh_ratio
        season_pts = 10.0 * season_ratio
        weather_suitability_score = float(np.clip(temp_pts + rh_pts + season_pts, 0.0, 50.0))

        total_score = float(np.clip(historical_score + weather_suitability_score, 0.0, 100.0))

        # Short-term rainfall kept strictly separate from suitability scoring
        if weather.get("rainfall_reported") and weather.get("rainfall") is not None:
            rain_obs_text = (
                f"Short-term observation: {weather['rainfall']:.2f} mm over last "
                f"{weather.get('rainfall_period') or '1h'} (excluded from suitability score; "
                f"does not represent seasonal water availability)"
            )
        else:
            rain_obs_text = (
                "Short-term observation: Unavailable (not reported by station; not treated as 0 mm; "
                "excluded from suitability score)"
            )

        scored_rows.append({
            "crop": crop_name,
            "total_score": round(total_score, 1),
            "historical_score": round(historical_score, 1),
            "weather_score": round(weather_suitability_score, 1),
            "yield_pts": round(yield_pts, 1),
            "consistency_pts": round(consistency_pts, 1),
            "area_pts": round(area_pts, 1),
            "temp_pts": round(temp_pts, 1),
            "rh_pts": round(rh_pts, 1),
            "season_pts": round(season_pts, 1),
            "rel_yield_rank": rank_note,
            "n_ap_districts": n_ap_districts,
            "consistency_years": consistency_years,
            "yield_cv": round(yield_cv, 3) if yield_cv is not None else None,
            "consistency_note": consistency_note,
            "mean_yield": float(mean_yield) if mean_yield is not None else 0.0,
            "yield_unit": "nuts/ha" if crop_name == "Coconut" else "tonnes/ha (dataset unit)",
            "mean_area": float(mean_area) if mean_area is not None else 0.0,
            "record_count": int(row["record_count"]),
            "temp_match_pct": round(temp_ratio * 100.0, 1),
            "rh_match_pct": round(rh_ratio * 100.0, 1),
            "opt_temp": f"{profile['t_opt_min']:.0f}–{profile['t_opt_max']:.0f} °C (abs {profile['t_abs_min']:.0f}–{profile['t_abs_max']:.0f} °C)",
            "opt_humidity": f"{profile['rh_opt_min']:.0f}–{profile['rh_opt_max']:.0f}%",
            "documented_seasons": ", ".join(profile["seasons"]),
            "season_status": season_status,
            "rain_obs_text": rain_obs_text,
            "seasonal_rain_note": profile["seasonal_rain_note"],
            "source_title": profile["source_title"],
            "source_url": profile["source_url"],
            "secondary_source_url": profile.get("secondary_source_url"),
            "verification_status": profile["verification_status"],
            "verification_notes": profile["verification_notes"],
            "unit_note": profile.get("unit_note"),
            # Preserve unrounded values for deterministic tie-breaking
            "_sort_total": total_score,
            "_sort_hist": historical_score,
        })

    # Reproducible deterministic ranking with explicit tie-break order
    scored_rows.sort(
        key=lambda x: (
            -round(x["_sort_total"], 6),
            -round(x["_sort_hist"], 6),
            -x["consistency_years"],
            -x["record_count"],
            x["crop"],
        )
    )

    base_meta["unprofiled_crops"] = sorted(unprofiled_crops)
    base_meta["season_incompatible_crops"] = sorted(season_incompatible_crops)
    base_meta["invalid_profile_crops"] = sorted(invalid_profile_crops)

    if not scored_rows:
        base_meta["missing_reason"] = (
            f"No historically recorded crops in {', '.join(matched_districts)} for '{target_season}' "
            "had both a valid agronomic profile and season compatibility."
        )

    return scored_rows[:3], base_meta


# ==============================
# 🤖 Leak-Free Random Forest Model (Historical Dataset Only)
# ==============================


@st.cache_resource
def train_yield_model(df_for_hash):
    """Train Random Forest predicting historical yield from district_name, crop, season,
    and crop_year only (excludes area_ and production_ to prevent target leakage).
    Uses a chronological train-test split (earlier years -> train, later years -> test)
    when sufficient distinct years are available."""
    work_df = df_for_hash[["district_name", "crop", "season", "crop_year", "yield"]].dropna().copy()
    if len(work_df) < 10:
        raise ValueError("Insufficient valid rows (< 10) to train and evaluate the Random Forest model.")
    unique_years = sorted(work_df["crop_year"].unique().tolist())

    split_mode = "chronological"
    split_note = None
    train_df = None
    test_df = None

    if len(unique_years) >= 4:
        # Select cutoff year placing roughly 80% of earliest years in train and >=2 later years in test
        n_train_years = max(2, min(len(unique_years) - 2, int(round(len(unique_years) * 0.8))))
        cutoff_year = unique_years[n_train_years - 1]
        cand_train = work_df[work_df["crop_year"] <= cutoff_year]
        cand_test = work_df[work_df["crop_year"] > cutoff_year]
        if len(cand_train) >= 10 and len(cand_test) >= 5:
            train_df = cand_train
            test_df = cand_test

    if train_df is None or test_df is None:
        split_mode = "random_fallback"
        split_note = (
            f"Chronological split could not be formed meaningfully (distinct years: {unique_years}); "
            "using random 80:20 fallback split."
        )
        train_df, test_df = train_test_split(work_df, test_size=0.2, random_state=42)

    feature_cols = ["district_name", "crop", "season", "crop_year"]
    X_train, y_train = train_df[feature_cols], train_df["yield"]
    X_test, y_test = test_df[feature_cols], test_df["yield"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["district_name", "crop", "season"]),
            ("num", "passthrough", ["crop_year"]),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "split_mode": split_mode,
        "split_note": split_note,
        "train_years": (int(train_df["crop_year"].min()), int(train_df["crop_year"].max())),
        "test_years": (int(test_df["crop_year"].min()), int(test_df["crop_year"].max())),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)) if len(y_test) >= 2 else None,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    non_coconut_mask = X_test["crop"] != "Coconut"
    if non_coconut_mask.any():
        y_test_nc = y_test[non_coconut_mask]
        y_pred_nc = y_pred[non_coconut_mask]
        metrics["non_coconut_mae"] = float(mean_absolute_error(y_test_nc, y_pred_nc))
        metrics["non_coconut_rmse"] = float(np.sqrt(mean_squared_error(y_test_nc, y_pred_nc)))
        metrics["non_coconut_r2"] = float(r2_score(y_test_nc, y_pred_nc)) if len(y_test_nc) >= 2 else None
    else:
        metrics["non_coconut_mae"] = None
        metrics["non_coconut_rmse"] = None
        metrics["non_coconut_r2"] = None

    return pipeline, metrics, y_test, y_pred


# ==============================
# 🎯 STREAMLIT UI THEME & HELPERS
# ==============================d


def _apply_agricultural_theme():
    """Apply clean agricultural dashboard styling (dark green, light green, neutral surfaces)."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F6FAF7;
            color: #162B20;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .ag-hero {
            background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 65%, #40916C 100%);
            color: #FFFFFF;
            padding: 1.45rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 14px rgba(27, 67, 50, 0.14);
        }
        .ag-hero h1 {
            color: #FFFFFF !important;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            line-height: 1.25;
        }
        .ag-hero p {
            color: #E6F4EC;
            font-size: 0.96rem;
            margin: 0;
        }
        .ag-section-title {
            color: #1B4332;
            font-size: 1.25rem;
            font-weight: 700;
            border-left: 4px solid #2D6A4F;
            padding-left: 0.65rem;
            margin: 1.25rem 0 0.65rem 0;
        }
        .ag-card-header {
            background-color: #EDF6F0;
            border: 1px solid #C8E2D2;
            border-radius: 10px;
            padding: 0.9rem 0.95rem;
            margin-bottom: 0.5rem;
            min-height: 132px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .ag-rank-pill {
            display: inline-block;
            width: fit-content;
            background-color: #1B4332;
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            letter-spacing: 0.02em;
            margin-bottom: 0.35rem;
        }
        .ag-crop-name {
            color: #143325;
            font-size: 1.16rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0.1rem 0 0.25rem 0;
            overflow-wrap: break-word;
        }
        .ag-score-big {
            color: #1B4332;
            font-size: 1.5rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0.2rem 0 0.15rem 0;
            white-space: nowrap;
        }
        .ag-muted {
            color: #4A6355;
            font-size: 0.82rem;
            line-height: 1.3;
        }
        .ag-subscore-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(98px, 1fr));
            gap: 0.45rem;
            margin: 0.45rem 0 0.75rem 0;
        }
        .ag-subscore-box {
            min-width: 0;
            box-sizing: border-box;
            background-color: #FFFFFF;
            border: 1px solid #CBE2D4;
            border-left: 4px solid #2D6A4F;
            border-radius: 9px;
            padding: 0.52rem 0.62rem;
        }
        .ag-subscore-label {
            color: #3B5B4A;
            font-size: 0.76rem;
            font-weight: 600;
            margin-bottom: 0.18rem;
            line-height: 1.2;
        }
        .ag-subscore-val {
            color: #1B4332;
            font-size: clamp(0.95rem, 1.15vw, 1.12rem);
            font-weight: 800;
            line-height: 1.2;
            white-space: nowrap;
        }
        .ag-card-section {
            background-color: #FAFDFB;
            border: 1px solid #DFECE4;
            border-radius: 9px;
            padding: 0.75rem 0.88rem;
            margin-bottom: 0.65rem;
            display: flex;
            flex-direction: column;
        }
        @media (min-width: 1120px) {
            .ag-card-section-hist { min-height: 245px; }
            .ag-card-section-weather { min-height: 180px; }
        }
        @media (min-width: 900px) and (max-width: 1119px) {
            .ag-card-section-hist { min-height: 295px; }
            .ag-card-section-weather { min-height: 208px; }
        }
        .ag-card-section-title {
            color: #1B4332;
            font-size: 0.88rem;
            font-weight: 700;
            margin: 0 0 0.45rem 0;
            padding-bottom: 0.25rem;
            border-bottom: 1px solid #DFECE4;
        }
        .ag-card-list {
            margin: 0;
            padding-left: 1.05rem;
            color: #1E3629;
            font-size: 0.86rem;
            line-height: 1.46;
        }
        .ag-card-list li {
            margin-bottom: 0.3rem;
        }
        .ag-card-list li:last-child {
            margin-bottom: 0;
        }
        .ag-meta-strip {
            background-color: #FFFFFF;
            border: 1px solid #D5E6DC;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.85rem;
        }
        .ag-risk-badge {
            display: inline-block;
            font-size: 0.85rem;
            font-weight: 700;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-top: 0.35rem;
        }
        .ag-risk-low { background-color: #D8F3DC; color: #1B4332; border: 1px solid #95D5B2; }
        .ag-risk-mod { background-color: #FFF3CD; color: #7C5800; border: 1px solid #FFE082; }
        .ag-risk-high { background-color: #FDE2E1; color: #8A1C1C; border: 1px solid #F5B7B1; }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D5E6DC;
            border-left: 4px solid #2D6A4F;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricLabel"] {
            color: #3B5B4A !important;
            font-weight: 600 !important;
            white-space: normal !important;
            overflow: visible !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
        }
        div[data-testid="stMetricDelta"] {
            white-space: normal !important;
            overflow: visible !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_mpl_axes(ax, title, xlabel="", ylabel="", grid_axis="both"):
    """Apply consistent readable styling to Matplotlib charts."""
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#1B4332", pad=9)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.2, color="#2C4437")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.2, color="#2C4437")
    ax.tick_params(colors="#2C4437", labelsize=8.8)
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#95B8A4")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#B7CFC0")
    ax.spines["bottom"].set_color("#B7CFC0")


def _plot_single_weather_gauge(label, value, unit, x_min, x_max, bar_color, title):
    """Render a dedicated single-variable horizontal bar chart on its own unit scale."""
    fig, ax = plt.subplots(figsize=(5.6, 1.65), dpi=120)
    ax.barh([label], [value], color=bar_color, height=0.46, edgecolor="#1B4332", linewidth=0.7)
    ax.set_xlim(x_min, x_max)
    span = max(x_max - x_min, 1.0)
    text_x = value + span * 0.02
    ha = "left"
    text_color = "#1B4332"
    if value > x_min + span * 0.80:
        text_x = value - span * 0.02
        ha = "right"
        text_color = "#FFFFFF"
    ax.text(
        text_x,
        0,
        f"{value:.1f} {unit}" if unit != "%" else f"{value:.0f}%",
        va="center",
        ha=ha,
        fontsize=9.5,
        fontweight="bold",
        color=text_color,
    )
    _style_mpl_axes(ax, title, xlabel=unit, grid_axis="x")
    if len(title) > 42:
        ax.set_title(title, fontsize=9.6, fontweight="bold", color="#1B4332", pad=8)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    fig.subplots_adjust(left=0.20, right=0.96, top=0.75, bottom=0.29)
    return fig


def main():
    st.set_page_config(
        page_title="District Level Climate-Smart Crop Advisory System",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _apply_agricultural_theme()

    st.markdown(
        """
        <div class="ag-hero">
            <h1>🌾 District Level Climate-Smart Crop Advisory System</h1>
            <p>Andhra Pradesh Evidence-Based Crop Suitability Ranking &amp; Historical Yield Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    data_gov_api_key = os.getenv("DATA_GOV_API_KEY") or DATA_GOV_API_KEY
    df, load_error, data_stats = load_yield_data(data_gov_api_key)

    if df is None:
        st.warning(f"API load failed: {load_error}")
        uploaded_csv = st.file_uploader(
            "Upload the crop yield CSV downloaded from data.gov.in as a fallback",
            type=["csv"],
        )
        if uploaded_csv is None:
            st.info("Configure an active DATA_GOV_API_KEY environment variable or upload the CSV above to continue.")
            st.stop()
        try:
            raw_csv_df = pd.read_csv(uploaded_csv)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            st.stop()
        df, csv_error, data_stats = prepare_yield_df(raw_csv_df, raw_records_retrieved=len(raw_csv_df))
        if df is None:
            st.error(csv_error)
            st.stop()
        data_stats["source_mode"] = "Uploaded CSV"

    year_range_str = f"{data_stats.get('year_min')}–{data_stats.get('year_max')}"
    st.caption(
        f"Historical Dataset Coverage ({data_stats.get('source_mode', 'data.gov.in')} | Resource `{RESOURCE_ID}`): "
        f"**{year_range_str}** "
        f"(historical records only; does **not** contain current agricultural production records). "
        f"Retrieved **{data_stats.get('raw_records_retrieved', len(df)):,}** records; "
        f"retained **{data_stats.get('valid_records_retained', len(df)):,}** valid Andhra Pradesh records "
        f"(excluded invalid/missing area or production: {data_stats.get('excluded_invalid_count', 0):,}; "
        f"duplicates removed: {data_stats.get('duplicates_removed', 0):,})."
    )

    # ==============================
    # 📍 District & Season Selection
    # ==============================
    with st.container(border=True):
        st.markdown("#### 📍 District & Crop Season Selection")
        col_dist, col_season = st.columns([1.45, 1.0], gap="medium")
        with col_dist:
            selected_district = st.selectbox(
                "Select District (All 26 Andhra Pradesh Districts)",
                AP_26_DISTRICTS,
            )

        default_season = infer_default_season()
        available_seasons = sorted(df["season"].unique())
        if default_season not in available_seasons and available_seasons:
            default_season = available_seasons[0]

        with col_season:
            target_season = st.selectbox(
                "Select Target Crop Season",
                available_seasons,
                index=available_seasons.index(default_season) if default_season in available_seasons else 0,
            )
        st.caption(
            f"Active Advisory Context: **{selected_district}** | Season: **{target_season}** | "
            f"Historical Reference Span: **{year_range_str}**"
        )

    # ==============================
    # 🌦️ Section 1: Real-Time Weather & Climate Risk
    # ==============================
    weather, weather_error = get_weather(selected_district)

    if weather_error:
        st.error(f"Live Weather Error: {weather_error}")
        st.info(
            "Weather-based farming advice, short-term climate risk score, and weather-aware crop ranking "
            "are disabled because live weather for this district could not be retrieved."
        )
    else:
        temperature = weather["temperature"]
        humidity = weather["humidity"]
        rainfall = weather["rainfall"]

        st.markdown(
            f'<div class="ag-section-title">🌦️ Current Weather Snapshot — {selected_district}</div>',
            unsafe_allow_html=True,
        )
        st.warning(
            "Weather Data Limitations: Temperature, humidity, and rainfall shown here are **current instantaneous "
            "OpenWeather observations**. They do **not** represent historical climate averages or full growing-season "
            "weather, and do not establish long-term climate suitability."
        )

        # 4 separate metric cards
        w_col1, w_col2, w_col3, w_col4 = st.columns(4, gap="medium")
        with w_col1:
            st.metric("🌡️ Temperature", f"{temperature:.1f} °C", delta="Current snapshot", delta_color="off")
        with w_col2:
            st.metric("💧 Relative Humidity", f"{humidity:.0f}%", delta="Current snapshot", delta_color="off")
        with w_col3:
            if weather["rainfall_reported"] and rainfall is not None:
                st.metric(
                    f"🌧️ Rainfall ({weather['rainfall_period']})",
                    f"{rainfall:.2f} mm",
                    delta="Short-term only",
                    delta_color="off",
                )
            else:
                st.metric(
                    "🌧️ Short-Term Rainfall",
                    "Unavailable",
                    delta="Not reported (≠ 0 mm)",
                    delta_color="off",
                )
        with w_col4:
            st.metric(
                "⛅ Sky Condition",
                weather["weather_description"].capitalize(),
                delta=weather["weather_main"],
                delta_color="off",
            )

        if weather["rainfall_reported"] and rainfall is not None:
            st.caption(
                f"Short-term rainfall observation ({rainfall:.2f} mm over last {weather['rainfall_period']}). "
                "This is NOT equivalent to seasonal rainfall and is NOT used to score crop suitability."
            )
        else:
            st.caption(
                "Short-term rainfall (1h/3h) is unavailable from the current OpenWeather station observation, "
                "is NOT treated as 0 mm, and is excluded from suitability and risk calculations."
            )

        # Observation station & chart row
        loc_col, chart_col = st.columns([1.05, 1.15], gap="medium")
        with loc_col:
            with st.container(border=True):
                st.markdown("**📡 Observation Station & Metadata**")
                st.markdown(
                    f"- **Selected District:** {weather['selected_district']}\n"
                    f"- **Actual Observation Station:** {weather['station_name']}\n"
                    f"- **Geocoded Location:** {weather['geocoded_name']}, {weather['state']}, {weather['country']}\n"
                    f"- **Coordinates:** `Lat {weather['lat']:.4f}, Lon {weather['lon']:.4f}`\n"
                    f"- **Observation Timestamp:** {weather['observed_at']}"
                )
            with st.container(border=True):
                st.markdown(f"**🚜 Short-Term Field Operations Advice — {selected_district}**")
                for level, msg in build_weather_farming_advice(selected_district, weather):
                    if level == "warning":
                        st.warning(msg)
                    elif level == "success":
                        st.success(msg)
                    else:
                        st.info(msg)

        with chart_col:
            with st.container(border=True):
                st.markdown("**📈 Current Weather Indicators (Separate Unit Scales)**")
                st.caption("Temperature (°C), relative humidity (%), and rainfall (mm) are shown on independent scales rather than a shared axis.")

                t_min_axis = min(0.0, float(math.floor(temperature - 5.0)))
                t_max_axis = max(50.0, float(math.ceil(temperature + 8.0)))
                fig_temp = _plot_single_weather_gauge(
                    label="Temp",
                    value=temperature,
                    unit="°C",
                    x_min=t_min_axis,
                    x_max=t_max_axis,
                    bar_color="#2D6A4F",
                    title=f"Current Temperature — {selected_district}",
                )
                st.pyplot(fig_temp, width="stretch")
                plt.close(fig_temp)

                fig_rh = _plot_single_weather_gauge(
                    label="Humidity",
                    value=humidity,
                    unit="%",
                    x_min=0.0,
                    x_max=100.0,
                    bar_color="#52B788",
                    title=f"Current Relative Humidity — {selected_district}",
                )
                st.pyplot(fig_rh, width="stretch")
                plt.close(fig_rh)

                if weather["rainfall_reported"] and rainfall is not None:
                    r_max_axis = max(25.0, float(math.ceil(rainfall * 1.25)))
                    fig_rain = _plot_single_weather_gauge(
                        label=f"Rain ({weather['rainfall_period']})",
                        value=rainfall,
                        unit="mm",
                        x_min=0.0,
                        x_max=r_max_axis,
                        bar_color="#40916C",
                        title=f"Short-Term Rainfall ({weather['rainfall_period']}) — {selected_district}",
                    )
                    st.pyplot(fig_rain, width="stretch")
                    plt.close(fig_rain)
                else:
                    st.info("Short-term rainfall chart omitted: rainfall observation is unavailable from the current weather station (not treated as 0 mm).")

        # ==============================
        # ⚠️ Short-Term Climate Risk Section
        # ==============================
        risk_score, risk_factors, excluded_risk_factors = assess_climate_risk(weather)
        st.markdown(
            f'<div class="ag-section-title">⚠️ Short-Term Weather Risk Assessment — {selected_district}</div>',
            unsafe_allow_html=True,
        )
        if risk_score is None:
            st.warning("Short-term weather risk score could not be computed because weather indicators are unavailable.")
        else:
            if risk_score > 60:
                risk_label = "High Short-Term Weather Risk"
                badge_cls = "ag-risk-high"
            elif risk_score > 30:
                risk_label = "Moderate Short-Term Weather Risk"
                badge_cls = "ag-risk-mod"
            else:
                risk_label = "Low Short-Term Weather Risk"
                badge_cls = "ag-risk-low"

            r_col1, r_col2 = st.columns([0.9, 1.4], gap="medium")
            with r_col1:
                with st.container(border=True):
                    st.metric(
                        "Short-Term Weather Risk Score",
                        f"{risk_score} / 100",
                        delta=risk_label,
                        delta_color="off",
                    )
                    st.progress(min(max(int(risk_score), 0), 100) / 100.0)
                    st.markdown(
                        f'<span class="ag-risk-badge {badge_cls}">{risk_label}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Risk Categories (0–100 normalized over available indicators): "
                        "**0–30 Low** | **31–60 Moderate** | **61–100 High**."
                    )

            with r_col2:
                with st.container(border=True):
                    st.markdown("**Evaluated Weather Risk Components**")
                    if risk_factors:
                        for factor in risk_factors:
                            st.markdown(f"- {factor}")
                    if excluded_risk_factors:
                        st.caption("Excluded (unavailable): " + "; ".join(excluded_risk_factors))
                    st.caption(
                        "Maximum component weights before normalization: Temperature (35), Humidity (25), "
                        "Sky Condition (20), Active Rainfall (20, excluded when unreported)."
                    )

        # ==============================
        # 🌱 Section 2: Top 3 Crop Recommendations (Cards + Expandable Table)
        # ==============================
        st.markdown(
            f'<div class="ag-section-title">🌱 Top 3 Crop Advisory Recommendations — {selected_district} ({target_season})</div>',
            unsafe_allow_html=True,
        )
        top_crops, rec_meta = recommend_top_crops(df, selected_district, target_season, weather)

        if rec_meta["matched_districts"]:
            if rec_meta["is_parent_mapping"]:
                st.info(
                    f"**Historical Parent-District Mapping Notice:** The loaded historical dataset covers **{year_range_str}**, "
                    f"prior to Andhra Pradesh's 2022 district reorganization. Records shown for newly formed/renamed district "
                    f"**{selected_district}** are derived from erstwhile parent district(s): "
                    f"**{', '.join(rec_meta['matched_districts'])}** — they are **not** direct measurements "
                    f"for {selected_district}."
                )
            else:
                st.caption(
                    f"Historical district records matched directly to **{', '.join(rec_meta['matched_districts'])}** "
                    f"({year_range_str} pre-reorganization boundaries)."
                )

        if not top_crops:
            st.warning(rec_meta["missing_reason"] or "Insufficient historical and agronomic data to recommend crops.")
        else:
            rank_medals = ["🥇", "🥈", "🥉"]
            card_cols = st.columns(len(top_crops), gap="medium")
            for idx, (col, item) in enumerate(zip(card_cols, top_crops)):
                medal = rank_medals[idx] if idx < len(rank_medals) else "🌱"
                unit_label = "nuts/ha" if item.get("unit_note") else "tonnes/ha (dataset unit)"
                secondary_ref = (
                    f" | [Secondary Portal]({item['secondary_source_url']})"
                    if item.get("secondary_source_url")
                    else ""
                )
                with col:
                    with st.container(border=True):
                        st.markdown(
                            f"""
                            <div class="ag-card-header">
                                <div>
                                    <span class="ag-rank-pill">{medal} RANK #{idx + 1}</span>
                                    <div class="ag-crop-name">{escape(str(item['crop']))}</div>
                                </div>
                                <div>
                                    <div class="ag-score-big">{item['total_score']:.1f} <span style="font-size:0.95rem;font-weight:600;color:#4A6355;">/ 100</span></div>
                                    <div class="ag-muted">Weighted Decision-Support Score (not % success probability)</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.progress(min(max(float(item["total_score"]), 0.0), 100.0) / 100.0)

                        st.markdown(
                            f"""
                            <div class="ag-subscore-grid">
                                <div class="ag-subscore-box">
                                    <div class="ag-subscore-label">Historical Score</div>
                                    <div class="ag-subscore-val">{item['historical_score']:.1f} / 50</div>
                                </div>
                                <div class="ag-subscore-box">
                                    <div class="ag-subscore-label">Weather &amp; Season</div>
                                    <div class="ag-subscore-val">{item['weather_score']:.1f} / 50</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        matched_dist_str = escape(", ".join(rec_meta["matched_districts"]))
                        st.markdown(
                            f"""
                            <div class="ag-card-section ag-card-section-hist">
                                <div class="ag-card-section-title">Historical Performance ({matched_dist_str})</div>
                                <ul class="ag-card-list">
                                    <li><strong>Rel. Historical Yield Rank:</strong> {item['yield_pts']:.1f}/25 <em>({escape(str(item['rel_yield_rank']))})</em></li>
                                    <li><strong>Mean Historical Yield:</strong> {item['mean_yield']:.2f} {escape(unit_label)} <em>({int(item['record_count'])} records)</em></li>
                                    <li><strong>Yield Consistency:</strong> {escape(str(item['consistency_note']))}</li>
                                    <li><strong>Rel. Avg. Cultivated Area:</strong> {item['area_pts']:.1f}/10 <em>(avg {item['mean_area']:,.0f} ha)</em></li>
                                </ul>
                            </div>
                            <div class="ag-card-section ag-card-section-weather">
                                <div class="ag-card-section-title">Current Weather &amp; Season Suitability</div>
                                <ul class="ag-card-list">
                                    <li><strong>Temperature:</strong> {item['temp_pts']:.1f}/25 <em>({item['temp_match_pct']:.1f}% match; opt {escape(str(item['opt_temp']))})</em></li>
                                    <li><strong>Humidity:</strong> {item['rh_pts']:.1f}/15 <em>({item['rh_match_pct']:.1f}% match; pref {escape(str(item['opt_humidity']))}, heuristic)</em></li>
                                    <li><strong>Season Compatibility:</strong> {item['season_pts']:.1f}/10 <em>({escape(str(item['season_status']))})</em></li>
                                </ul>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        with st.expander("Agronomic Source, Rainfall & Verification"):
                            st.markdown(
                                f"- **Rainfall & Moisture:** {item['rain_obs_text']}. Documented seasonal need: {item['seasonal_rain_note']}.\n"
                                f"- **Documented Seasons:** {item['documented_seasons']} (selected: {target_season})\n"
                                f"- **Source:** [{item['source_title']}]({item['source_url']}){secondary_ref}\n"
                                f"- **Verification Status:** *{item['verification_status']}*\n"
                                f"- **Notes:** {item['verification_notes']}"
                            )
                            if item.get("unit_note"):
                                st.caption(f"Unit Note: {item['unit_note']}")

            rec_table = pd.DataFrame([
                {
                    "Rank": idx + 1,
                    "Crop": item["crop"],
                    "Total (/100)": round(item["total_score"], 1),
                    "Historical (/50)": round(item["historical_score"], 1),
                    "Weather & Season (/50)": round(item["weather_score"], 1),
                    "Rel. Yield Rank (/25)": round(item["yield_pts"], 1),
                    "Hist. Mean Yield": round(item["mean_yield"], 2),
                    "Yield Unit": item["yield_unit"],
                    "Records": int(item["record_count"]),
                    "Consistency Yrs": int(item["consistency_years"]),
                    "Rel. Area (/10)": round(item["area_pts"], 1),
                    "Optimum Temp": item["opt_temp"],
                    "Preferred Humidity": item["opt_humidity"],
                    "Season Compatibility": item["season_status"],
                }
                for idx, item in enumerate(top_crops)
            ])

            with st.expander("View Detailed Recommendation Data", expanded=False):
                st.dataframe(
                    rec_table,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Rank": st.column_config.NumberColumn(format="%d", width="small"),
                        "Crop": st.column_config.TextColumn(width="medium"),
                        "Total (/100)": st.column_config.NumberColumn(format="%.1f"),
                        "Historical (/50)": st.column_config.NumberColumn(format="%.1f"),
                        "Weather & Season (/50)": st.column_config.NumberColumn(format="%.1f"),
                        "Rel. Yield Rank (/25)": st.column_config.NumberColumn(format="%.1f"),
                        "Hist. Mean Yield": st.column_config.NumberColumn(format="%.2f"),
                        "Yield Unit": st.column_config.TextColumn(width="medium"),
                        "Records": st.column_config.NumberColumn(format="%d", width="small"),
                        "Consistency Yrs": st.column_config.NumberColumn(format="%d", width="small"),
                        "Rel. Area (/10)": st.column_config.NumberColumn(format="%.1f"),
                        "Optimum Temp": st.column_config.TextColumn(width="medium"),
                        "Preferred Humidity": st.column_config.TextColumn(width="small"),
                        "Season Compatibility": st.column_config.TextColumn(width="large"),
                    },
                )

            with st.expander("📐 Scoring Formula & Model Assumptions (0–100 Decision-Support Index)", expanded=False):
                st.markdown(
                    """
                    - **Total Score (0–100)** = **Historical Performance (0–50)** + **Current Weather & Season Suitability (0–50)**.
                      *Important: A score such as 90/100 is a weighted decision-support index—it is **not** a 90% probability of cultivation success or guaranteed yield.*
                    - **Historical Performance (0–50):**
                      1. **Relative Yield Ranking (0–25):** Empirical percentile of the district's mean yield vs. AP district mean yields **within the same crop & season** (cross-crop raw yields are never compared directly; single-district crops receive a neutral 0.50 rank). This is a relative historical comparison, not a yield prediction.
                      2. **Inter-Annual Yield Consistency (0–15):** `15 / (1 + CV)`, where `CV = std(annual mean yield) / |mean(annual mean yield)|`. Requires `>= 2` valid annual observations; otherwise `0`.
                      3. **Relative Average Cultivated Area Score (0–10):** `10 * log1p(mean_area) / max(log1p(mean_area))`. This is a proxy based on historical recorded area—**not** a crop adoption rate.
                    - **Current Weather & Season Suitability (0–50):**
                      1. **Temperature Suitability (0–25):** Trapezoidal suitability across `[t_abs_min, t_opt_min, t_opt_max, t_abs_max]` using current temperature.
                      2. **Humidity Suitability (0–15):** Preferred range = 100%, with a **heuristic 20-percentage-point linear taper margin** (model assumption, not an FAO standard).
                      3. **Season Compatibility (0–10):** `10` for documented season match, `7.5` for documented `Whole Year` crops in seasonal queries; incompatible off-season crops are excluded.
                    - **Rainfall Handling:** Short-term OpenWeather rainfall (1h/3h) is kept strictly separate from seasonal water needs and **never** alters suitability rankings.
                    """
                )

            st.caption(
                "Advisory Limitations: Recommendations represent a transparent decision-support ranking—not a guarantee "
                "of crop success. Multiple districts with similar live weather and parent-district histories may "
                "legitimately receive the same top crops."
            )

        if rec_meta["season_incompatible_crops"]:
            st.caption(
                f"Excluded as seasonally incompatible with '{target_season}' (despite historical records): "
                + "; ".join(rec_meta["season_incompatible_crops"])
            )
        if rec_meta["unprofiled_crops"]:
            st.caption(
                "Crops in historical records without agronomic profile entries (excluded from suitability ranking): "
                + ", ".join(rec_meta["unprofiled_crops"])
            )
        if rec_meta["invalid_profile_crops"]:
            st.warning(
                "Crops excluded due to invalid agronomic profile thresholds: "
                + "; ".join(rec_meta["invalid_profile_crops"])
            )

    # ==============================
    # 🤖 Section 3: Historical Yield Prediction Model (Leak-Free Random Forest)
    # ==============================
    st.markdown(
        '<div class="ag-section-title">🤖 Historical Baseline Yield Prediction (Random Forest)</div>',
        unsafe_allow_html=True,
    )
    st.info(
        f"**Model Scope:** Trained strictly on historical {year_range_str} data.gov.in records using "
        "`district_name`, `crop`, `season`, and `crop_year` (excluding `area_` and `production_` to prevent target leakage). "
        "This generates a **historical baseline prediction using historical features only—without live weather inputs**—"
        "and is kept strictly separate from the crop recommendation score."
    )

    if len(df) < 10:
        st.error("Not enough valid rows (< 10) to train and evaluate the Random Forest model.")
        st.stop()

    model, metrics, y_test, y_pred = train_yield_model(df)

    # District & Crop Historical Baseline Prediction (Prominent Card)
    matched_for_pred, is_parent_pred = resolve_historical_districts(
        selected_district, df["district_name"].unique()
    )
    with st.container(border=True):
        st.markdown("#### 📊 Historical Baseline Yield Estimate (No Live Weather)")
        if not matched_for_pred:
            st.warning(
                f"No historical dataset records found for '{selected_district}' to generate a baseline yield estimate."
            )
        else:
            if is_parent_pred:
                st.info(
                    f"**Historical District Mapping:** Estimate for **{selected_district}** uses historical parent district(s): "
                    f"**{', '.join(matched_for_pred)}** ({year_range_str} pre-reorganization boundaries)."
                )
            else:
                st.caption(
                    f"Matched Historical District: **{', '.join(matched_for_pred)}** ({year_range_str})."
                )

            pred_district_df = df[df["district_name"].isin(matched_for_pred)]
            district_crops = sorted(pred_district_df["crop"].unique())
            default_crop_idx = 0
            if not weather_error and "top_crops" in locals() and top_crops and top_crops[0]["crop"] in district_crops:
                default_crop_idx = district_crops.index(top_crops[0]["crop"])

            p_col1, p_col2 = st.columns([1.0, 1.3], gap="medium")
            with p_col1:
                selected_pred_crop = st.selectbox(
                    "Select Crop for Historical Yield Estimate",
                    district_crops,
                    index=default_crop_idx,
                )
                latest_year = int(df["crop_year"].max())
                pred_inputs = pd.DataFrame([
                    {
                        "district_name": hist_dist,
                        "crop": selected_pred_crop,
                        "season": target_season,
                        "crop_year": latest_year,
                    }
                    for hist_dist in matched_for_pred
                ])
                est_yield = float(np.mean(model.predict(pred_inputs)))
                pred_unit = "nuts/ha" if selected_pred_crop == "Coconut" else "tonnes/ha (dataset unit)"
                hist_subset = pred_district_df[
                    (pred_district_df["crop"] == selected_pred_crop) & (pred_district_df["season"] == target_season)
                ]
                st.caption(
                    f"Reference Year: **{latest_year}** | Season: **{target_season}** | "
                    f"Mapped District(s): **{', '.join(matched_for_pred)}**"
                )

            with p_col2:
                st.metric(
                    label=f"Predicted Historical Baseline Yield — {selected_pred_crop}",
                    value=f"{est_yield:.2f} {pred_unit}",
                    delta="Historical features only (no live weather)",
                    delta_color="off",
                )
                if not hist_subset.empty:
                    st.caption(
                        f"Observed historical average for this district/crop/season: **{hist_subset['yield'].mean():.2f} {pred_unit}** "
                        f"across **{len(hist_subset)}** record(s)."
                    )
                else:
                    st.caption(
                        f"No exact historical record exists for {selected_pred_crop} in '{target_season}' for "
                        f"{', '.join(matched_for_pred)}; estimate is extrapolated by the model from other seasons/districts."
                    )
                st.caption(
                    "Unit Limitation: Yield units are crop-specific in data.gov.in (e.g., Coconut is recorded in nuts/ha "
                    "while most grain, pulse, and oilseed crops are in tonnes/ha). Do not compare raw numerical yields across incompatible units."
                )

    # Model Evaluation Metrics
    split_label = (
        f"Chronological Split (Train: {metrics['train_years'][0]}–{metrics['train_years'][1]} [{metrics['n_train']:,} rows] | "
        f"Test: {metrics['test_years'][0]}–{metrics['test_years'][1]} [{metrics['n_test']:,} rows])"
        if metrics["split_mode"] == "chronological"
        else f"Random 80:20 Fallback Split (Train: {metrics['n_train']:,} rows | Test: {metrics['n_test']:,} rows)"
    )
    st.markdown("#### 📊 Model Evaluation Metrics")
    st.caption(split_label)
    if metrics.get("split_note"):
        st.warning(metrics["split_note"])

    mc1, mc2, mc3, mc4 = st.columns(4, gap="medium")
    mc1.metric("MAE (All Crops)", f"{metrics['mae']:.4f}")
    mc2.metric("MSE (All Crops)", f"{metrics['mse']:.4f}")
    mc3.metric("RMSE (All Crops)", f"{metrics['rmse']:.4f}")
    mc4.metric("R² Score (All Crops)", f"{metrics['r2']:.4f}" if metrics["r2"] is not None else "N/A")

    if metrics["non_coconut_mae"] is not None:
        r2_nc_str = f"{metrics['non_coconut_r2']:.4f}" if metrics["non_coconut_r2"] is not None else "N/A (<2 test rows)"
        st.caption(
            f"Unit-Scale Note: Coconut is recorded in nuts/ha (~10,000+) rather than tonnes/ha, inflating pooled error metrics. "
            f"Excluding Coconut on the same test set: **MAE = {metrics['non_coconut_mae']:.4f}**, "
            f"**RMSE = {metrics['non_coconut_rmse']:.4f}**, **R² = {r2_nc_str}**."
        )

    with st.expander("View Detailed Model Evaluation Table", expanded=False):
        metrics_df = pd.DataFrame({
            "Metric": ["MAE (All Crops)", "MSE (All Crops)", "RMSE (All Crops)", "R2 Score (All Crops)"],
            "Value": [
                f"{metrics['mae']:.4f}",
                f"{metrics['mse']:.4f}",
                f"{metrics['rmse']:.4f}",
                f"{metrics['r2']:.4f}" if metrics["r2"] is not None else "N/A (<2 test rows)",
            ],
        })
        st.dataframe(metrics_df, hide_index=True, width="stretch")

    # Charts side by side
    comma_fmt = FuncFormatter(lambda x, _pos: f"{x:,.0f}")
    g_col1, g_col2 = st.columns(2, gap="medium")
    with g_col1:
        with st.container(border=True):
            fig1, ax1 = plt.subplots(figsize=(6.4, 4.5), dpi=120)
            ax1.scatter(y_test, y_pred, alpha=0.55, color="#2D6A4F", edgecolors="#1B4332", linewidth=0.4, s=26)
            min_v = float(min(np.min(y_test), np.min(y_pred)))
            max_v = float(max(np.max(y_test), np.max(y_pred)))
            ax1.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="#B03A2E", linewidth=1.2, label="1:1 Reference")
            _style_mpl_axes(
                ax1,
                "Actual vs Predicted Historical Yield (Test Set)",
                xlabel="Actual Historical Yield (crop-specific units)",
                ylabel="Predicted Historical Yield (crop-specific units)",
            )
            ax1.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax1.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax1.xaxis.set_major_formatter(comma_fmt)
            ax1.yaxis.set_major_formatter(comma_fmt)
            ax1.legend(frameon=False, fontsize=8.5)
            fig1.tight_layout(pad=1.3)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)

    with g_col2:
        with st.container(border=True):
            residuals = y_test - y_pred
            fig2, ax2 = plt.subplots(figsize=(6.4, 4.5), dpi=120)
            ax2.scatter(y_pred, residuals, alpha=0.55, color="#40916C", edgecolors="#1B4332", linewidth=0.4, s=26)
            ax2.axhline(y=0, linestyle="--", color="#B03A2E", linewidth=1.2)
            _style_mpl_axes(
                ax2,
                "Residual Plot (Test Set)",
                xlabel="Predicted Historical Yield (crop-specific units)",
                ylabel="Residual (Actual − Predicted)",
            )
            ax2.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax2.xaxis.set_major_formatter(comma_fmt)
            ax2.yaxis.set_major_formatter(comma_fmt)
            fig2.tight_layout(pad=1.3)
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

    st.caption(
        "Chart Unit Note: Test-set diagnostic plots display all evaluated crops in their original dataset units "
        "(tonnes/ha for most crops; nuts/ha for Coconut)."
    )


if __name__ == "__main__":
    main()
