"""2x-Supersampled 50m Natural Earth Arabic Cartography Engine v2 for RHENIUM v1.0.

Zero pixel-diffusion gibberish: uses verified 50m Natural Earth GeoJSON landmasses,
country boundaries, rivers, and lakes with conformal Web Mercator projection, 2x
supersampled bathymetry + parchment topographic relief, cubic-spline routes, and
greedy bounding-box collision-free shaped Arabic labels.
"""
from __future__ import annotations

import contextlib
import functools
import gzip
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin

ASSETS_GEO_DIR = Path(__file__).resolve().parent / "assets" / "geo"

_MAP_TRIGGER_RE = re.compile(
    r"(?:خريطة|خرائط|خريطه|أطلس|اطلس|حدود\s+(?:الدولة|الخلافة|الإمبراطورية)|"
    r"العراق\s+وما\s+بعده\s+من\s+الشرق|المشرق\s+الإسلامي|فتوحات\s+(?:الشرق|المشرق|ما\s+وراء\s+النهر|السند)|"
    r"\b(?:historical\s+map|empire\s+map|geographic\s+map|map\s+of|cartography|atlas\s+of|borders\s+of)\b)",
    re.IGNORECASE,
)

# Verified coordinates (lat, lon) + tier (1=capital/major, 2=regional, 3=historical)
HISTORICAL_CITIES: list[dict[str, Any]] = [
    {"ar": "بغداد", "en": "Baghdad", "lat": 33.315, "lon": 44.366, "tier": 1, "tags": ["abbasid", "iraq", "islamic_world"]},
    {"ar": "سامراء", "en": "Samarra", "lat": 34.198, "lon": 43.874, "tier": 1, "tags": ["abbasid", "iraq"]},
    {"ar": "الكوفة", "en": "Kufa", "lat": 32.030, "lon": 44.400, "tier": 2, "tags": ["abbasid", "umayyad", "umayyad_east", "rashidun", "iraq"]},
    {"ar": "البصرة", "en": "Basra", "lat": 30.508, "lon": 47.783, "tier": 2, "tags": ["abbasid", "umayyad", "umayyad_east", "rashidun", "iraq"]},
    {"ar": "الموصل", "en": "Mosul", "lat": 36.340, "lon": 43.130, "tier": 2, "tags": ["abbasid", "iraq", "ottoman"]},
    {"ar": "تكريت", "en": "Tikrit", "lat": 34.615, "lon": 43.678, "tier": 3, "tags": ["iraq"]},
    {"ar": "واسط", "en": "Wasit", "lat": 32.510, "lon": 45.820, "tier": 1, "tags": ["umayyad", "umayyad_east", "iraq"]},
    {"ar": "أربيل", "en": "Erbil", "lat": 36.191, "lon": 44.009, "tier": 3, "tags": ["iraq"]},
    {"ar": "دمشق", "en": "Damascus", "lat": 33.513, "lon": 36.276, "tier": 1, "tags": ["umayyad", "umayyad_east", "abbasid", "levant", "islamic_world", "ottoman"]},
    {"ar": "القدس", "en": "Jerusalem", "lat": 31.768, "lon": 35.214, "tier": 1, "tags": ["levant", "umayyad", "abbasid", "rashidun", "ottoman", "islamic_world"]},
    {"ar": "حلب", "en": "Aleppo", "lat": 36.202, "lon": 37.134, "tier": 2, "tags": ["levant", "abbasid", "umayyad", "ottoman"]},
    {"ar": "بيروت", "en": "Beirut", "lat": 33.893, "lon": 35.501, "tier": 3, "tags": ["levant"]},
    {"ar": "عمان", "en": "Amman", "lat": 31.953, "lon": 35.910, "tier": 3, "tags": ["levant"]},
    {"ar": "مكة المكرمة", "en": "Mecca", "lat": 21.422, "lon": 39.826, "tier": 1, "tags": ["arabia", "rashidun", "umayyad", "abbasid", "islamic_world", "ottoman"]},
    {"ar": "المدينة المنورة", "en": "Medina", "lat": 24.467, "lon": 39.611, "tier": 1, "tags": ["arabia", "rashidun", "umayyad", "abbasid", "islamic_world"]},
    {"ar": "الرياض", "en": "Riyadh", "lat": 24.713, "lon": 46.675, "tier": 2, "tags": ["arabia"]},
    {"ar": "جدة", "en": "Jeddah", "lat": 21.485, "lon": 39.192, "tier": 3, "tags": ["arabia"]},
    {"ar": "صنعاء", "en": "Sanaa", "lat": 15.369, "lon": 44.191, "tier": 2, "tags": ["arabia", "abbasid", "islamic_world"]},
    {"ar": "مسقط", "en": "Muscat", "lat": 23.588, "lon": 58.382, "tier": 2, "tags": ["arabia"]},
    {"ar": "القاهرة", "en": "Cairo", "lat": 30.044, "lon": 31.235, "tier": 1, "tags": ["abbasid", "umayyad", "islamic_world", "ottoman", "egypt"]},
    {"ar": "الإسكندرية", "en": "Alexandria", "lat": 31.200, "lon": 29.918, "tier": 2, "tags": ["egypt", "umayyad", "abbasid", "ottoman"]},
    {"ar": "أسوان", "en": "Aswan", "lat": 24.088, "lon": 32.899, "tier": 3, "tags": ["egypt"]},
    {"ar": "القيروان", "en": "Kairouan", "lat": 35.678, "lon": 10.096, "tier": 2, "tags": ["umayyad", "abbasid", "islamic_world"]},
    {"ar": "تونس", "en": "Tunis", "lat": 36.806, "lon": 10.181, "tier": 3, "tags": ["ottoman"]},
    {"ar": "فاس", "en": "Fez", "lat": 34.018, "lon": -5.007, "tier": 2, "tags": ["islamic_world", "andalusia"]},
    {"ar": "مراكش", "en": "Marrakesh", "lat": 31.629, "lon": -7.981, "tier": 2, "tags": ["islamic_world"]},
    {"ar": "قرطبة", "en": "Cordoba", "lat": 37.888, "lon": -4.779, "tier": 1, "tags": ["andalusia", "umayyad", "islamic_world"]},
    {"ar": "غرناطة", "en": "Granada", "lat": 37.177, "lon": -3.598, "tier": 2, "tags": ["andalusia"]},
    {"ar": "إشبيلية", "en": "Seville", "lat": 37.389, "lon": -5.984, "tier": 2, "tags": ["andalusia"]},
    {"ar": "طليطلة", "en": "Toledo", "lat": 39.862, "lon": -4.027, "tier": 2, "tags": ["andalusia"]},
    {"ar": "بلنسية", "en": "Valencia", "lat": 39.469, "lon": -0.376, "tier": 3, "tags": ["andalusia"]},
    {"ar": "القسطنطينية", "en": "Constantinople", "lat": 41.008, "lon": 28.978, "tier": 1, "tags": ["ottoman", "umayyad", "abbasid", "europe"]},
    {"ar": "أنقرة", "en": "Ankara", "lat": 39.933, "lon": 32.859, "tier": 2, "tags": ["ottoman"]},
    {"ar": "أصفهان", "en": "Isfahan", "lat": 32.654, "lon": 51.668, "tier": 2, "tags": ["abbasid", "umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "شيراز", "en": "Shiraz", "lat": 29.591, "lon": 52.583, "tier": 2, "tags": ["abbasid", "umayyad_east", "islamic_world"]},
    {"ar": "طهران", "en": "Tehran", "lat": 35.689, "lon": 51.389, "tier": 2, "tags": ["iran"]},
    {"ar": "نيسابور", "en": "Nishapur", "lat": 36.213, "lon": 58.795, "tier": 2, "tags": ["abbasid", "umayyad_east", "islamic_world"]},
    {"ar": "خراسان", "en": "Khorasan", "lat": 36.260, "lon": 59.610, "tier": 1, "tags": ["umayyad", "umayyad_east", "abbasid", "islamic_world"]},
    {"ar": "مرو", "en": "Merv", "lat": 37.662, "lon": 62.192, "tier": 2, "tags": ["abbasid", "umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "بخارى", "en": "Bukhara", "lat": 39.774, "lon": 64.428, "tier": 2, "tags": ["abbasid", "umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "بلخ", "en": "Balkh", "lat": 36.758, "lon": 66.897, "tier": 3, "tags": ["umayyad", "umayyad_east", "abbasid"]},
    {"ar": "سمرقند", "en": "Samarkand", "lat": 39.654, "lon": 66.959, "tier": 1, "tags": ["abbasid", "umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "السند", "en": "Sindh", "lat": 25.890, "lon": 68.520, "tier": 1, "tags": ["umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "الديبل", "en": "Debal", "lat": 24.750, "lon": 67.520, "tier": 2, "tags": ["umayyad", "umayyad_east", "islamic_world"]},
    {"ar": "كابل", "en": "Kabul", "lat": 34.555, "lon": 69.207, "tier": 3, "tags": ["abbasid", "umayyad_east", "islamic_world"]},
    {"ar": "لاهور", "en": "Lahore", "lat": 31.520, "lon": 74.358, "tier": 3, "tags": ["islamic_world"]},
    {"ar": "دلهي", "en": "Delhi", "lat": 28.613, "lon": 77.209, "tier": 3, "tags": ["islamic_world"]},
    {"ar": "الخرطوم", "en": "Khartoum", "lat": 15.500, "lon": 32.559, "tier": 3, "tags": ["egypt"]},
    {"ar": "أثينا", "en": "Athens", "lat": 37.983, "lon": 23.727, "tier": 2, "tags": ["europe", "ottoman"]},
    {"ar": "روما", "en": "Rome", "lat": 41.902, "lon": 12.496, "tier": 1, "tags": ["europe"]},
    {"ar": "باريس", "en": "Paris", "lat": 48.856, "lon": 2.352, "tier": 1, "tags": ["europe"]},
    {"ar": "لندن", "en": "London", "lat": 51.507, "lon": -0.127, "tier": 1, "tags": ["europe"]},
    {"ar": "مدريد", "en": "Madrid", "lat": 40.416, "lon": -3.703, "tier": 2, "tags": ["europe", "andalusia"]},
    {"ar": "فيينا", "en": "Vienna", "lat": 48.208, "lon": 16.373, "tier": 2, "tags": ["europe", "ottoman"]},
    {"ar": "طرابلس", "en": "Tripoli", "lat": 32.887, "lon": 13.191, "tier": 3, "tags": ["umayyad", "ottoman"]},
    {"ar": "عدن", "en": "Aden", "lat": 12.785, "lon": 45.018, "tier": 3, "tags": ["arabia"]},
    {"ar": "تبوك", "en": "Tabuk", "lat": 28.383, "lon": 36.566, "tier": 3, "tags": ["arabia", "rashidun"]},
    {"ar": "حمص", "en": "Homs", "lat": 34.732, "lon": 36.713, "tier": 3, "tags": ["levant"]},
]

# Historical Empire & Region definitions: polygons in (lon, lat), default bounds (min_lon, min_lat, max_lon, max_lat)
HISTORICAL_EMPIRES: dict[str, dict[str, Any]] = {
    "abbasid": {
        "title_ar": "خريطة الخلافة العباسية",
        "bounds": (-8.0, 14.0, 69.0, 42.5),
        "color": (212, 160, 48),
        "polygons": [
            [
                (-6.5, 35.8), (11.0, 37.3), (12.0, 32.8), (25.0, 31.6), (33.0, 31.5),
                (36.0, 37.2), (43.5, 38.2), (48.0, 39.5), (54.0, 37.5), (62.5, 38.5),
                (68.0, 41.2), (69.5, 36.5), (66.0, 30.0), (57.5, 25.5), (51.0, 26.5),
                (48.0, 29.8), (58.5, 23.0), (45.0, 12.6), (43.0, 14.5), (38.8, 22.0),
                (34.5, 28.0), (32.8, 22.0), (25.0, 24.0), (14.0, 27.0), (5.0, 31.0),
                (-6.5, 33.5),
            ]
        ],
    },
    "umayyad_east": {
        "title_ar": "خريطة العراق والمشرق الأموي في عهد الحجاج",
        "bounds": (33.5, 22.0, 73.5, 43.0),
        "color": (212, 152, 52),
        "polygons": [
            [
                (35.0, 31.0), (36.0, 37.0), (44.0, 38.5), (54.0, 38.0),
                (67.5, 41.5), (72.5, 36.0), (70.5, 24.5), (58.5, 22.5),
                (48.0, 29.8), (38.8, 29.5),
            ]
        ],
    },
    "umayyad": {
        "title_ar": "خريطة الخلافة الأموية",
        "bounds": (-10.0, 13.0, 73.0, 44.0),
        "color": (196, 130, 56),
        "polygons": [
            [
                (-9.5, 36.5), (-8.5, 43.2), (2.5, 42.8), (-1.5, 36.8), (10.5, 37.2),
                (25.0, 31.5), (36.0, 37.0), (44.0, 38.5), (54.0, 38.0), (67.0, 41.5),
                (72.0, 34.5), (68.0, 24.5), (58.5, 22.5), (45.0, 12.6), (42.5, 16.0),
                (34.5, 28.0), (32.5, 22.0), (14.0, 27.0), (-5.0, 30.0), (-9.5, 35.0),
            ]
        ],
    },
    "rashidun": {
        "title_ar": "خريطة الخلافة الراشدة",
        "bounds": (22.0, 12.0, 65.0, 39.5),
        "color": (72, 168, 120),
        "polygons": [
            [
                (24.5, 31.5), (33.5, 31.6), (36.2, 37.0), (43.5, 38.0), (54.0, 37.5),
                (63.0, 36.5), (62.0, 26.0), (58.5, 22.5), (45.0, 12.6), (42.5, 16.0),
                (34.5, 28.0), (32.5, 22.5), (25.0, 25.0),
            ]
        ],
    },
    "ottoman": {
        "title_ar": "خريطة الدولة العثمانية",
        "bounds": (6.0, 15.0, 50.0, 49.0),
        "color": (184, 68, 68),
        "polygons": [
            [
                (16.0, 47.8), (27.5, 47.0), (38.0, 45.0), (44.0, 40.5), (47.8, 30.0),
                (41.5, 21.0), (44.0, 14.0), (38.5, 20.0), (32.5, 22.0), (24.0, 31.2),
                (12.0, 32.8), (10.0, 37.0), (19.0, 39.5), (14.0, 45.0),
            ]
        ],
    },
    "iraq": {
        "title_ar": "خريطة العراق وبلاد الرافدين",
        "bounds": (35.0, 28.0, 51.0, 38.5),
        "color": (212, 160, 48),
        "polygons": [
            [
                (38.8, 33.4), (41.2, 37.0), (44.4, 37.4), (46.3, 35.0),
                (48.5, 30.0), (46.5, 29.1), (41.5, 31.2), (38.8, 32.8),
            ]
        ],
    },
    "arabia": {
        "title_ar": "خريطة الجزيرة العربية",
        "bounds": (32.0, 11.5, 61.5, 33.5),
        "color": (82, 165, 128),
        "polygons": [
            [
                (34.8, 29.5), (39.0, 32.0), (48.0, 30.0), (56.4, 26.2),
                (59.8, 22.5), (53.0, 16.5), (45.0, 12.6), (42.8, 16.5),
                (38.5, 22.0),
            ]
        ],
    },
    "levant": {
        "title_ar": "خريطة بلاد الشام",
        "bounds": (32.5, 29.0, 42.5, 37.5),
        "color": (196, 148, 66),
        "polygons": [
            [(34.2, 31.2), (35.8, 36.8), (41.2, 37.1), (40.5, 32.8), (36.5, 29.5)]
        ],
    },
    "andalusia": {
        "title_ar": "خريطة الأندلس التاريخية",
        "bounds": (-11.0, 34.5, 5.5, 44.5),
        "color": (204, 152, 54),
        "polygons": [
            [(-9.3, 37.0), (-8.8, 41.8), (2.8, 42.4), (0.8, 38.5), (-5.6, 36.0)]
        ],
    },
    "islamic_world": {
        "title_ar": "خريطة العالم الإسلامي",
        "bounds": (-15.0, 8.0, 82.0, 46.0),
        "color": (88, 168, 140),
        "polygons": [],
    },
    "europe": {
        "title_ar": "خريطة أوروبا والبحر المتوسط",
        "bounds": (-12.0, 34.0, 35.0, 60.0),
        "color": (110, 155, 210),
        "polygons": [],
    },
}

HISTORICAL_ROUTES: list[tuple[str, ...]] = [
    ("دمشق", "الكوفة", "واسط", "البصرة", "أصفهان", "نيسابور", "مرو", "بخارى", "سمرقند"),
    ("واسط", "البصرة", "شيراز", "السند", "الديبل"),
    ("البصرة", "الكوفة", "بغداد", "سامراء", "الموصل", "حلب", "دمشق"),
    ("بغداد", "أصفهان", "نيسابور", "مرو", "بخارى", "سمرقند"),
    ("دمشق", "القدس", "القاهرة", "الإسكندرية", "القيروان", "قرطبة"),
    ("مكة المكرمة", "المدينة المنورة", "تبوك", "دمشق"),
]


def is_cartography_prompt(prompt: str) -> bool:
    """Detects geographic/atlas/historical map requests cleanly without hijacking YT thumbnails."""
    text = (prompt or "").strip()
    if not text:
        return False
    return bool(_MAP_TRIGGER_RE.search(text))


def _ring_bbox(coords: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    return (min(xs), min(ys), max(xs), max(ys))


@functools.lru_cache(maxsize=1)
def load_ne50m_layers() -> dict[str, list[dict[str, Any]]]:
    """Loads verified 50m Natural Earth GeoJSON layers with precomputed bounding boxes."""
    layers: dict[str, list[dict[str, Any]]] = {"land": [], "boundaries": [], "rivers": [], "lakes": []}
    mapping = {
        "land": "ne_50m_land.geojson.gz",
        "boundaries": "ne_50m_admin_0_boundary_lines_land.geojson.gz",
        "rivers": "ne_50m_rivers_lake_centerlines.geojson.gz",
        "lakes": "ne_50m_lakes.geojson.gz",
    }
    for key, fname in mapping.items():
        fp = ASSETS_GEO_DIR / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing verified Natural Earth 50m dataset: {fp}")
        with gzip.open(fp, "rb") as gz:
            fc = json.loads(gz.read().decode("utf-8"))
        entries: list[dict[str, Any]] = []
        for feat in fc.get("features", []):
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates") or []
            if gtype == "Polygon" and coords:
                ring = coords[0]
                if len(ring) >= 3:
                    entries.append({"rings": coords, "bbox": _ring_bbox(ring)})
            elif gtype == "MultiPolygon":
                for poly in coords:
                    if poly and len(poly[0]) >= 3:
                        entries.append({"rings": poly, "bbox": _ring_bbox(poly[0])})
            elif gtype == "LineString" and len(coords) >= 2:
                entries.append({"lines": [coords], "bbox": _ring_bbox(coords)})
            elif gtype == "MultiLineString":
                for line in coords:
                    if len(line) >= 2:
                        entries.append({"lines": [line], "bbox": _ring_bbox(line)})
        layers[key] = entries
    return layers


def _merc_x(lon: float) -> float:
    return math.radians(max(-180.0, min(180.0, lon)))


def _merc_y(lat: float) -> float:
    clamped = max(-82.0, min(82.0, lat))
    rad = math.radians(clamped)
    return math.log(math.tan(math.pi / 4.0 + rad / 2.0))


def _bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def _fit_mercator_viewport(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    pad_frac: float = 0.06,
) -> dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = bounds
    mx0, mx1 = _merc_x(min_lon), _merc_x(max_lon)
    my0, my1 = _merc_y(min_lat), _merc_y(max_lat)
    span_x = max(1e-4, mx1 - mx0)
    span_y = max(1e-4, my1 - my0)
    usable_w = width * (1.0 - 2.0 * pad_frac)
    usable_h = height * (1.0 - 2.0 * pad_frac)
    scale = min(usable_w / span_x, usable_h / span_y)
    cx = (mx0 + mx1) * 0.5
    cy = (my0 + my1) * 0.5

    def project(lon: float, lat: float) -> tuple[float, float]:
        px = width * 0.5 + (_merc_x(lon) - cx) * scale
        py = height * 0.5 - (_merc_y(lat) - cy) * scale
        return (px, py)

    # Compute expanded visible lon/lat bounds for GeoJSON culling
    half_mx = (width * 0.52) / scale
    half_my = (height * 0.52) / scale
    vis_min_lon = max(-180.0, math.degrees(cx - half_mx))
    vis_max_lon = min(180.0, math.degrees(cx + half_mx))
    vis_min_lat = max(-85.0, math.degrees(2.0 * math.atan(math.exp(cy - half_my)) - math.pi / 2.0))
    vis_max_lat = min(85.0, math.degrees(2.0 * math.atan(math.exp(cy + half_my)) - math.pi / 2.0))
    return {
        "project": project,
        "vis_bbox": (vis_min_lon, vis_min_lat, vis_max_lon, vis_max_lat),
        "scale": scale,
    }


def _load_arabic_font(size: int) -> Any:
    candidates = [
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/Supplemental/Al Nile.ttc",
        "/System/Library/Fonts/Supplemental/Baghdad.ttc",
        "/System/Library/Fonts/SFArabic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            with contextlib.suppress(OSError, ValueError):
                return ImageFont.truetype(fp, size=size), fp
    return ImageFont.load_default(), "default"


def _shape_arabic_label(text: str) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or not re.search(r"[\u0600-\u06FF]", clean):
        return clean
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(clean))
    except (ImportError, ValueError, RuntimeError):
        return clean


def _catmull_rom_spline(pts: list[tuple[float, float]], samples_per_seg: int = 12) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return pts
    if len(pts) == 2:
        x0, y0 = pts[0]
        x1, y1 = pts[1]
        return [(x0 + (x1 - x0) * t / samples_per_seg, y0 + (y1 - y0) * t / samples_per_seg) for t in range(samples_per_seg + 1)]
    ext = [pts[0], *pts, pts[-1]]
    out: list[tuple[float, float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for j in range(samples_per_seg):
            t = j / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(pts[-1])
    return out


def _resolve_cartography_spec(prompt: str, map_focus: dict[str, Any] | None, title_ar: str | None) -> dict[str, Any]:
    blob = f"{prompt or ''} {json.dumps(map_focus or {}, ensure_ascii=False)}".lower()

    empire_key: str | None = None
    empire_cues = [
        ("umayyad_east", ("الحجاج", "umayyad_east", "ما وراء النهر", "السند", "الديبل")),
        ("abbasid", ("العباس", "abbasid")),
        ("umayyad", ("الأموي", "الاموي", "umayyad")),
        ("rashidun", ("الراشد", "rashidun")),
        ("ottoman", ("العثمان", "ottoman")),
        ("andalusia", ("الأندلس", "الاندلس", "andalus")),
        ("iraq", ("العراق", "الرافدين", "iraq", "mesopotamia")),
        ("levant", ("الشام", "levant", "syria")),
        ("arabia", ("الجزيرة العربية", "السعودية", "arabia")),
        ("islamic_world", ("العالم الإسلامي", "islamic world")),
        ("europe", ("أوروبا", "اوروبا", "europe")),
    ]
    focus_emp = str((map_focus or {}).get("highlight_empire") or "").strip().lower()
    if focus_emp in HISTORICAL_EMPIRES:
        empire_key = focus_emp
    else:
        for key, cues in empire_cues:
            if any(c in blob for c in cues):
                empire_key = key
                break
    if empire_key == "umayyad" and any(k in blob for k in ("الشرق", "المشرق", "العراق", "واسط", "خراسان", "سمرقند", "بخارى", "السند", "east", "khorasan", "sindh")):
        empire_key = "umayyad_east"

    requested_cities: list[dict[str, Any]] = []
    seen_city_ar: set[str] = set()
    focus_cities_blob = " ".join(str(c) for c in ((map_focus or {}).get("highlight_cities") or [])).lower()
    search_blob = f"{blob} {focus_cities_blob}"

    for c in HISTORICAL_CITIES:
        ar_core = c["ar"].split()[0]
        if (c["ar"] in search_blob or ar_core in search_blob or c["en"].lower() in search_blob) and c["ar"] not in seen_city_ar:
            requested_cities.append(c)
            seen_city_ar.add(c["ar"])

    if not empire_key and not requested_cities:
        empire_key = "islamic_world"

    # Compute geographic viewport bounds cleanly
    if empire_key and empire_key in HISTORICAL_EMPIRES:
        bounds = HISTORICAL_EMPIRES[empire_key]["bounds"]
        if requested_cities and empire_key != "umayyad_east":
            lons = [c["lon"] for c in requested_cities]
            lats = [c["lat"] for c in requested_cities]
            # Tighten around requested cities if they fall tightly inside a focused region
            if len(requested_cities) >= 2 and (max(lons) - min(lons)) < 16.0 and ("العراق" in blob or empire_key == "iraq"):
                bounds = (min(lons) - 5.0, min(lats) - 4.0, max(lons) + 5.0, max(lats) + 4.0)
            else:
                bounds = (
                    min(bounds[0], min(lons) - 3.0),
                    min(bounds[1], min(lats) - 3.0),
                    max(bounds[2], max(lons) + 3.0),
                    max(bounds[3], max(lats) + 3.0),
                )
    else:
        lons = [c["lon"] for c in requested_cities]
        lats = [c["lat"] for c in requested_cities]
        pad_lon = max(6.0, (max(lons) - min(lons)) * 0.35)
        pad_lat = max(4.5, (max(lats) - min(lats)) * 0.35)
        bounds = (min(lons) - pad_lon, min(lats) - pad_lat, max(lons) + pad_lon, max(lats) + pad_lat)

    # Select contextual regional cities + requested cities
    city_candidates: list[tuple[bool, dict[str, Any]]] = [(True, c) for c in requested_cities]
    for c in HISTORICAL_CITIES:
        if c["ar"] in seen_city_ar:
            continue
        if (
            bounds[0] + 1.5 <= c["lon"] <= bounds[2] - 1.5
            and bounds[1] + 1.2 <= c["lat"] <= bounds[3] - 1.2
            and (c["tier"] <= 2 or (empire_key and empire_key in c["tags"]))
        ):
            city_candidates.append((False, c))
    city_candidates.sort(key=lambda item: (0 if item[0] else 1, item[1]["tier"]))
    selected_cities = city_candidates[:18]

    resolved_title = (
        title_ar
        or (HISTORICAL_EMPIRES[empire_key]["title_ar"] if empire_key in HISTORICAL_EMPIRES else None)
        or (f"خريطة {requested_cities[0]['ar']}" if requested_cities else "أطلس تاريخي")
    )
    return {
        "empire_key": empire_key,
        "empire": HISTORICAL_EMPIRES.get(empire_key) if empire_key else None,
        "bounds": bounds,
        "cities": selected_cities,
        "requested_set": seen_city_ar,
        "title_ar": resolved_title,
    }


def _prepare_cartography_scene(
    prompt: str,
    *,
    width: int,
    height: int,
    map_focus: dict[str, Any] | None = None,
    title_ar: str | None = None,
    include_static_empire: bool = True,
    include_static_routes: bool = True,
    include_static_cities: bool = True,
) -> dict[str, Any]:
    """Builds 2x-supersampled 50m Natural Earth layers and collision-free label placements."""
    layers = load_ne50m_layers()
    spec = _resolve_cartography_spec(prompt, map_focus, title_ar)

    w2, h2 = int(width) * 2, int(height) * 2
    vp = _fit_mercator_viewport(spec["bounds"], w2, h2)
    proj = vp["project"]
    vis_bbox = vp["vis_bbox"]

    # 1. Bathymetric deep ocean gradient (NumPy vectorized)
    yy = np.linspace(0.0, 1.0, h2, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w2, dtype=np.float32)[None, :]
    radial = np.clip(1.0 - 0.35 * (xx * xx + (yy - 0.5) * (yy - 0.5)), 0.55, 1.0)
    sea_rgb = np.empty((h2, w2, 3), dtype=np.uint8)
    sea_rgb[:, :, 0] = np.clip((14.0 + 14.0 * (1.0 - yy)) * radial, 0, 255).astype(np.uint8)
    sea_rgb[:, :, 1] = np.clip((36.0 + 26.0 * (1.0 - yy)) * radial, 0, 255).astype(np.uint8)
    sea_rgb[:, :, 2] = np.clip((58.0 + 34.0 * (1.0 - yy)) * radial, 0, 255).astype(np.uint8)
    del yy, xx, radial
    canvas = Image.fromarray(sea_rgb, mode="RGB").convert("RGBA")
    del sea_rgb

    # 2. Land mask at 2x from 50m Natural Earth polygons
    land_mask = Image.new("L", (w2, h2), 0)
    lm_draw = ImageDraw.Draw(land_mask)
    land_polys_drawn = 0
    for item in layers["land"]:
        if not _bbox_intersects(item["bbox"], vis_bbox):
            continue
        rings = item["rings"]
        outer = [proj(lon, lat) for lon, lat in rings[0]]
        if len(outer) >= 3:
            lm_draw.polygon(outer, fill=255)
            land_polys_drawn += 1
        for hole in rings[1:]:
            hpts = [proj(lon, lat) for lon, lat in hole]
            if len(hpts) >= 3:
                lm_draw.polygon(hpts, fill=0)

    glow_mask = land_mask.filter(ImageFilter.GaussianBlur(radius=14))
    glow_layer = Image.new("RGBA", (w2, h2), (48, 108, 146, 0))
    glow_layer.putalpha(glow_mask.point(lambda a: int(a * 0.42)))
    del glow_mask
    canvas.alpha_composite(glow_layer)
    del glow_layer

    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 2.4, (h2 // 4, w2 // 4)).astype(np.float32)
    grain_img = Image.fromarray(np.clip(220.0 + grain, 180, 250).astype(np.uint8), mode="L").resize(
        (w2, h2), Image.Resampling.BILINEAR
    )
    del grain
    g_arr = np.asarray(grain_img, dtype=np.float32) / 220.0
    del grain_img
    land_rgb = np.empty((h2, w2, 3), dtype=np.uint8)
    land_rgb[:, :, 0] = np.clip(226.0 * g_arr, 0, 255).astype(np.uint8)
    land_rgb[:, :, 1] = np.clip(213.0 * g_arr, 0, 255).astype(np.uint8)
    land_rgb[:, :, 2] = np.clip(186.0 * g_arr, 0, 255).astype(np.uint8)
    del g_arr
    land_img = Image.fromarray(land_rgb, mode="RGB")
    del land_rgb
    canvas.paste(land_img, (0, 0), mask=land_mask)
    del land_img

    # 3. Lakes & Major 50m Rivers
    water_draw = ImageDraw.Draw(canvas)
    for item in layers["lakes"]:
        if not _bbox_intersects(item["bbox"], vis_bbox):
            continue
        outer = [proj(lon, lat) for lon, lat in item["rings"][0]]
        if len(outer) >= 3:
            water_draw.polygon(outer, fill=(31, 78, 112, 235), outline=(66, 134, 176, 200))

    for item in layers["rivers"]:
        if not _bbox_intersects(item["bbox"], vis_bbox):
            continue
        for line in item["lines"]:
            pts = [proj(lon, lat) for lon, lat in line]
            if len(pts) >= 2:
                water_draw.line(pts, fill=(64, 138, 184, 215), width=4, joint="curve")

    # 4. Country Borders (50m admin-0)
    border_layer = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
    b_draw = ImageDraw.Draw(border_layer)
    for item in layers["boundaries"]:
        if not _bbox_intersects(item["bbox"], vis_bbox):
            continue
        for line in item["lines"]:
            pts = [proj(lon, lat) for lon, lat in line]
            if len(pts) >= 2:
                b_draw.line(pts, fill=(104, 86, 66, 98), width=2)
    canvas.alpha_composite(border_layer)
    del border_layer

    # 5. Empire mask (clipped strictly to landmass)
    emp = spec.get("empire")
    emp_mask_1x: np.ndarray | None = None
    emp_border_pts: list[list[tuple[float, float]]] = []
    if emp and emp.get("polygons"):
        emp_mask = Image.new("L", (w2, h2), 0)
        e_draw = ImageDraw.Draw(emp_mask)
        for poly in emp["polygons"]:
            pts = [proj(lon, lat) for lon, lat in poly]
            if len(pts) >= 3:
                e_draw.polygon(pts, fill=255)
                emp_border_pts.append(pts)
        emp_arr = np.minimum(np.asarray(emp_mask, dtype=np.uint8), np.asarray(land_mask, dtype=np.uint8))
        del emp_mask
        clipped_mask = Image.fromarray(emp_arr, mode="L")
        if include_static_empire:
            col = emp["color"]
            emp_fill = Image.new("RGBA", (w2, h2), (col[0], col[1], col[2], 0))
            emp_fill.putalpha(clipped_mask.point(lambda a: int(a * 0.28)))
            canvas.alpha_composite(emp_fill)
            del emp_fill
            emp_border = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
            eb_draw = ImageDraw.Draw(emp_border)
            for pts in emp_border_pts:
                eb_draw.line([*pts, pts[0]], fill=(230, 178, 68, 195), width=5, joint="curve")
            canvas.alpha_composite(emp_border)
            del emp_border
        emp_mask_1x = np.asarray(
            clipped_mask.resize((int(width), int(height)), Image.Resampling.BILINEAR), dtype=np.float32
        ) / 255.0
        del emp_arr, clipped_mask
    del land_mask

    # 6. Graticule Grid & Outer Frame
    grid_layer = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(grid_layer)
    lon_step = 5 if (vis_bbox[2] - vis_bbox[0]) < 32 else 10
    lat_step = 5 if (vis_bbox[3] - vis_bbox[1]) < 24 else 10
    start_lon = math.floor(vis_bbox[0] / lon_step) * lon_step
    end_lon = math.ceil(vis_bbox[2] / lon_step) * lon_step
    start_lat = math.floor(vis_bbox[1] / lat_step) * lat_step
    end_lat = math.ceil(vis_bbox[3] / lat_step) * lat_step
    for lon in range(start_lon, end_lon + 1, lon_step):
        pts = [proj(lon, lat) for lat in range(max(-80, start_lat), min(81, end_lat + 1), 2)]
        if len(pts) >= 2:
            g_draw.line(pts, fill=(255, 255, 255, 28), width=2)
    for lat in range(start_lat, end_lat + 1, lat_step):
        if abs(lat) > 80:
            continue
        pts = [proj(lon, lat) for lon in range(max(-180, start_lon), min(181, end_lon + 1), 2)]
        if len(pts) >= 2:
            g_draw.line(pts, fill=(255, 255, 255, 28), width=2)
    g_draw.rectangle([18, 18, w2 - 19, h2 - 19], outline=(218, 182, 102, 165), width=4)
    g_draw.rectangle([30, 30, w2 - 31, h2 - 31], outline=(218, 182, 102, 85), width=2)
    canvas.alpha_composite(grid_layer)
    del grid_layer

    # 7. Smooth Cubic-Spline Routes
    city_by_ar = {c["ar"]: c for _, c in spec["cities"]}
    route_splines_2x: list[list[tuple[float, float]]] = []
    for chain in HISTORICAL_ROUTES:
        present = [city_by_ar[name] for name in chain if name in city_by_ar]
        if len(present) >= 2 and (any(name in spec["requested_set"] for name in chain) or spec["empire_key"] == "umayyad_east"):
            pts = [proj(c["lon"], c["lat"]) for c in present]
            route_splines_2x.append(_catmull_rom_spline(pts, samples_per_seg=14))

    if include_static_routes and route_splines_2x:
        route_layer = Image.new("RGBA", (w2, h2), (0, 0, 0, 0))
        r_draw = ImageDraw.Draw(route_layer)
        for smooth in route_splines_2x:
            r_draw.line(smooth, fill=(180, 96, 36, 175), width=7, joint="curve")
            r_draw.line(smooth, fill=(248, 208, 108, 220), width=3, joint="curve")
        canvas.alpha_composite(route_layer)
        del route_layer

    # 8. Title Cartouche (top-right) & Compass Rose (bottom-left)
    draw = ImageDraw.Draw(canvas)
    title_font, font_path = _load_arabic_font(max(44, w2 // 52))
    city_font_major, _ = _load_arabic_font(max(34, w2 // 74))
    city_font_minor, _ = _load_arabic_font(max(28, w2 // 92))

    shaped_title = _shape_arabic_label(spec["title_ar"])
    tb = draw.textbbox((0, 0), shaped_title, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 48, 28
    cart_x2 = w2 - 64
    cart_x1 = max(64, cart_x2 - tw - pad_x * 2)
    cart_y1 = 58
    cart_y2 = cart_y1 + th + pad_y * 2
    cart_bbox = (cart_x1 - 16, cart_y1 - 16, cart_x2 + 16, cart_y2 + 16)

    draw.rounded_rectangle([cart_x1, cart_y1, cart_x2, cart_y2], radius=22, fill=(14, 28, 44, 218), outline=(228, 186, 94, 230), width=4)
    draw.text((cart_x1 + pad_x, cart_y1 + pad_y - tb[1]), shaped_title, font=title_font, fill=(250, 244, 226, 255))

    cr_x, cr_y, cr_r = 148, h2 - 148, 76
    compass_bbox = (cr_x - cr_r - 20, cr_y - cr_r - 20, cr_x + cr_r + 20, cr_y + cr_r + 20)
    draw.ellipse([cr_x - cr_r, cr_y - cr_r, cr_x + cr_r, cr_y + cr_r], fill=(14, 28, 44, 195), outline=(228, 186, 94, 210), width=3)
    draw.polygon([(cr_x, cr_y - cr_r + 12), (cr_x + 14, cr_y), (cr_x, cr_y - 14), (cr_x - 14, cr_y)], fill=(238, 196, 98, 245))
    draw.polygon([(cr_x, cr_y + cr_r - 12), (cr_x + 12, cr_y), (cr_x, cr_y + 12), (cr_x - 12, cr_y)], fill=(180, 168, 142, 185))
    draw.polygon([(cr_x + cr_r - 12, cr_y), (cr_x, cr_y + 12), (cr_x - cr_r + 12, cr_y), (cr_x, cr_y - 12)], fill=(180, 168, 142, 155))

    # 9. Greedy Bounding-Box Collision-Free Arabic Label Placement
    placed_boxes: list[tuple[float, float, float, float]] = [cart_bbox, compass_bbox]
    placed_labels: list[str] = []
    placed_city_specs: list[dict[str, Any]] = []

    def _overlaps_any(box: tuple[float, float, float, float]) -> bool:
        if box[0] < 46 or box[1] < 46 or box[2] > w2 - 46 or box[3] > h2 - 46:
            return True
        return any(_bbox_intersects(box, existing) for existing in placed_boxes)

    city_positions: list[tuple[bool, dict[str, Any], float, float]] = []
    for is_req, c in spec["cities"]:
        mx, my = proj(c["lon"], c["lat"])
        if 55 <= mx <= w2 - 55 and 55 <= my <= h2 - 55:
            city_positions.append((is_req, c, mx, my))
            r_dot = 18 if (is_req or c["tier"] == 1) else 12
            placed_boxes.append((mx - r_dot, my - r_dot, mx + r_dot, my + r_dot))

    for is_req, c, mx, my in city_positions:
        font = city_font_major if (is_req or c["tier"] == 1) else city_font_minor
        shaped = _shape_arabic_label(c["ar"])
        lb = draw.textbbox((0, 0), shaped, font=font)
        lw, lh = lb[2] - lb[0], lb[3] - lb[1]
        pad = 12

        dot_r = 12 if is_req else (9 if c["tier"] == 1 else 7)
        if include_static_cities:
            if is_req:
                draw.ellipse([mx - dot_r - 7, my - dot_r - 7, mx + dot_r + 7, my + dot_r + 7], fill=(240, 184, 58, 95))
            draw.ellipse(
                [mx - dot_r, my - dot_r, mx + dot_r, my + dot_r],
                fill=(242, 188, 62, 255) if is_req else (188, 56, 48, 245),
                outline=(24, 24, 28, 255),
                width=3,
            )

        radii = (26, 44, 68, 98) if is_req else (22, 38)
        chosen: tuple[float, float, tuple[float, float, float, float], int] | None = None
        for rad in radii:
            candidates_xy = [
                (mx + rad, my - lh * 0.5),
                (mx - rad - lw, my - lh * 0.5),
                (mx - lw * 0.5, my - rad - lh),
                (mx - lw * 0.5, my + rad),
                (mx + rad * 0.75, my - rad * 0.75 - lh * 0.5),
                (mx - rad * 0.75 - lw, my - rad * 0.75 - lh * 0.5),
                (mx + rad * 0.75, my + rad * 0.75 - lh * 0.5),
                (mx - rad * 0.75 - lw, my + rad * 0.75 - lh * 0.5),
            ]
            for tx, ty in candidates_xy:
                cand_box = (tx - pad, ty - pad, tx + lw + pad, ty + lh + pad)
                if not _overlaps_any(cand_box):
                    chosen = (tx, ty, cand_box, rad)
                    break
            if chosen is not None:
                break

        if chosen is None:
            continue

        tx, ty, cand_box, rad = chosen
        placed_boxes.append(cand_box)
        placed_labels.append(c["ar"])
        placed_city_specs.append({
            "city": c,
            "is_req": is_req,
            "mx_1x": mx * 0.5,
            "my_1x": my * 0.5,
            "dot_r_1x": max(4, dot_r * 0.5),
            "tx_1x": tx * 0.5,
            "ty_1x": ty * 0.5,
            "lw_1x": lw * 0.5,
            "lh_1x": lh * 0.5,
            "lb": lb,
            "rad": rad,
            "shaped": shaped,
            "font_size_1x": max(14, (max(34, w2 // 74) if (is_req or c["tier"] == 1) else max(28, w2 // 92)) // 2),
        })

        if include_static_cities:
            if rad > 46:
                cx_lbl = tx + lw * 0.5
                cy_lbl = ty + lh * 0.5
                draw.line([(mx, my), (cx_lbl, cy_lbl)], fill=(36, 32, 28, 175), width=2)
            draw.text(
                (tx - lb[0], ty - lb[1]),
                shaped,
                font=font,
                fill=(24, 22, 18, 255),
                stroke_width=5,
                stroke_fill=(245, 238, 220, 235),
            )

    label_boxes = placed_boxes[2 + len(city_positions):]
    overlap_count = 0
    for i in range(len(label_boxes)):
        for j in range(i + 1, len(label_boxes)):
            if _bbox_intersects(label_boxes[i], label_boxes[j]):
                overlap_count += 1

    base_1x = canvas.convert("RGB").resize((int(width), int(height)), Image.Resampling.LANCZOS)
    return {
        "spec": spec,
        "base_1x": base_1x,
        "land_polys_drawn": land_polys_drawn,
        "placed_labels": placed_labels,
        "overlap_count": overlap_count,
        "font_path": font_path,
        "emp_mask_1x": emp_mask_1x,
        "emp_border_1x": [[(x * 0.5, y * 0.5) for x, y in pts] for pts in emp_border_pts],
        "route_splines_1x": [[(x * 0.5, y * 0.5) for x, y in sp] for sp in route_splines_2x],
        "placed_city_specs": placed_city_specs,
    }


def render_historical_map(
    prompt: str,
    out_path: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    map_focus: dict[str, Any] | None = None,
    title_ar: str | None = None,
) -> dict[str, Any]:
    """Renders a 2x-supersampled broadcast-grade 50m Natural Earth Arabic historical map."""
    t0 = time.perf_counter()
    prep = _prepare_cartography_scene(
        prompt,
        width=int(width),
        height=int(height),
        map_focus=map_focus,
        title_ar=title_ar,
        include_static_empire=True,
        include_static_routes=True,
        include_static_cities=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prep["base_1x"].save(out_path, format="PNG")
    elapsed_s = round(time.perf_counter() - t0, 3)

    return {
        "ok": True,
        "out_path": str(out_path),
        "width": int(width),
        "height": int(height),
        "size_bytes": out_path.stat().st_size,
        "elapsed_s": elapsed_s,
        "dataset": "natural_earth_50m",
        "supersample_factor": 2,
        "land_polygons_drawn": prep["land_polys_drawn"],
        "placed_labels": prep["placed_labels"],
        "overlap_count": prep["overlap_count"],
        "font_path": prep["font_path"],
        "title_ar": prep["spec"]["title_ar"],
    }


def _cartography_encode_args(ffmpeg_bin: str) -> tuple[str, list[str]]:
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            p = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=6, check=False)
            if "h264_videotoolbox" in (p.stdout or ""):
                return (
                    "h264_videotoolbox",
                    ["-c:v", "h264_videotoolbox", "-b:v", "6M", "-allow_sw", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
                )
    return ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])


def render_animated_map_clip(
    prompt: str,
    out_mp4: Path,
    *,
    duration_s: float = 5.0,
    fps: int = 24,
    width: int = 1280,
    height: int = 720,
    map_focus: dict[str, Any] | None = None,
    title_ar: str | None = None,
) -> dict[str, Any]:
    """Renders true sequential 24fps animated 50m vector cartography (territory sweep, Bezier arrows, beacons)."""
    t0 = time.perf_counter()
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode animated vector cartography.")

    w, h = int(width), int(height)
    safe_fps = max(12, min(30, int(fps)))
    n_frames = max(24, round(max(1.0, float(duration_s)) * safe_fps))

    prep = _prepare_cartography_scene(
        prompt,
        width=w,
        height=h,
        map_focus=map_focus,
        title_ar=title_ar,
        include_static_empire=False,
        include_static_routes=False,
        include_static_cities=False,
    )
    base_arr = np.asarray(prep["base_1x"], dtype=np.float32)
    emp_mask = prep["emp_mask_1x"]
    emp_color = np.asarray((prep["spec"].get("empire") or {}).get("color") or (212, 152, 52), dtype=np.float32)
    x_grid = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    city_specs = prep["placed_city_specs"]
    font_cache: dict[int, Any] = {}
    for cs in city_specs:
        fs = int(cs["font_size_1x"])
        if fs not in font_cache:
            font_cache[fs], _ = _load_arabic_font(fs)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc_name, enc_args = _cartography_encode_args(ffmpeg)
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(safe_fps), "-i", "pipe:0",
        *enc_args, str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for fi in range(n_frames):
            p = fi / max(1, n_frames - 1)
            frame_f = base_arr.copy()

            # 1. Progressive territory expansion wash sweeping eastward
            if emp_mask is not None:
                wave_x = 0.12 + 0.92 * min(1.0, p / 0.78)
                sweep = np.clip((wave_x - x_grid) / 0.12, 0.0, 1.0)
                alpha_m = (emp_mask * sweep * 0.32)[:, :, None]
                frame_f = frame_f * (1.0 - alpha_m) + emp_color[None, None, :] * alpha_m

            frame_img = Image.fromarray(np.clip(frame_f, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            dr = ImageDraw.Draw(ov)

            # Progressive empire border trace
            if prep["emp_border_1x"]:
                b_alpha = int(min(200, 40 + 165 * min(1.0, p / 0.55)))
                for pts in prep["emp_border_1x"]:
                    if len(pts) >= 3:
                        dr.line([*pts, pts[0]], fill=(230, 178, 68, b_alpha), width=3, joint="curve")

            # 2. Animated Bezier campaign/expansion arrows
            route_p = min(1.0, max(0.0, (p - 0.06) / 0.78))
            for smooth in prep["route_splines_1x"]:
                if len(smooth) < 2 or route_p <= 0.01:
                    continue
                k_end = max(2, min(len(smooth), round(route_p * (len(smooth) - 1)) + 1))
                sub = smooth[:k_end]
                dr.line(sub, fill=(180, 96, 36, 185), width=5, joint="curve")
                dr.line(sub, fill=(250, 212, 112, 240), width=2, joint="curve")
                # Directional arrowhead at advancing tip
                x1, y1 = sub[-1]
                x0, y0 = sub[max(0, len(sub) - 3)]
                ang = math.atan2(y1 - y0, x1 - x0)
                ah = 11.0
                p_left = (x1 - ah * math.cos(ang - 0.45), y1 - ah * math.sin(ang - 0.45))
                p_right = (x1 - ah * math.cos(ang + 0.45), y1 - ah * math.sin(ang + 0.45))
                dr.polygon([(x1, y1), p_left, p_right], fill=(255, 224, 130, 250))

            # 3. Pulsing city beacons + staggered crisp Arabic labels
            for idx_c, cs in enumerate(city_specs):
                appear_at = max(0.02, min(0.65, (cs["mx_1x"] / float(w)) * 0.65))
                if cs["is_req"]:
                    appear_at = min(appear_at, 0.25)
                if p < appear_at:
                    continue
                fade_in = min(1.0, (p - appear_at) / 0.14)
                mx, my = cs["mx_1x"], cs["my_1x"]
                dot_r = cs["dot_r_1x"]
                pulse = 1.0 + 0.35 * math.sin(p * 12.0 + idx_c * 0.9)
                halo_r = dot_r + 5.0 * pulse
                dr.ellipse(
                    [mx - halo_r, my - halo_r, mx + halo_r, my + halo_r],
                    fill=(244, 194, 72, int(115 * fade_in)),
                )
                fill_dot = (244, 194, 72, int(255 * fade_in)) if cs["is_req"] else (196, 62, 52, int(245 * fade_in))
                dr.ellipse([mx - dot_r, my - dot_r, mx + dot_r, my + dot_r], fill=fill_dot, outline=(24, 24, 28, int(255 * fade_in)), width=2)

                if cs["rad"] > 46:
                    cx_l = cs["tx_1x"] + cs["lw_1x"] * 0.5
                    cy_l = cs["ty_1x"] + cs["lh_1x"] * 0.5
                    dr.line([(mx, my), (cx_l, cy_l)], fill=(36, 32, 28, int(175 * fade_in)), width=1)

                font = font_cache[int(cs["font_size_1x"])]
                lb = cs["lb"]
                dr.text(
                    (cs["tx_1x"] - lb[0] * 0.5, cs["ty_1x"] - lb[1] * 0.5),
                    cs["shaped"],
                    font=font,
                    fill=(24, 22, 18, int(255 * fade_in)),
                    stroke_width=3,
                    stroke_fill=(245, 238, 220, int(235 * fade_in)),
                )

            frame_img.alpha_composite(ov)
            proc.stdin.write(frame_img.convert("RGB").tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait(timeout=30)
        if rc != 0 or not out_mp4.is_file():
            raise RuntimeError(f"Animated cartography encode failed (rc={rc}): {stderr_out[-240:]}")
    finally:
        with contextlib.suppress(OSError):
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()

    return {
        "ok": True,
        "out_path": str(out_mp4),
        "animated": True,
        "frames": n_frames,
        "fps": safe_fps,
        "duration_s": round(n_frames / float(safe_fps), 3),
        "width": w,
        "height": h,
        "size_bytes": out_mp4.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "natural_earth_50m",
        "placed_labels": prep["placed_labels"],
        "overlap_count": prep["overlap_count"],
        "encoder": enc_name,
        "title_ar": prep["spec"]["title_ar"],
    }
