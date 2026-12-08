

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .normative import ROAD_CATEGORIES
from .scenarios import SEASONS, Segment

# --------------------------------------------------------------------------- #
# Відповідність класу дороги в OSM і категорії за ДБН В.2.3-4:2015
# --------------------------------------------------------------------------- #
# Відповідність наближена і саме тому наведена явно: OSM класифікує дороги
# за функцією в мережі, ДБН — за розрахунковою інтенсивністю і технічними
# параметрами. Збіг не тотожний, і в тексті роботи це має бути сказано.
HIGHWAY_TO_CATEGORY: Dict[str, str] = {
    "motorway": "Ia",
    "motorway_link": "Ia",
    "trunk": "Ib",
    "trunk_link": "Ib",
    "primary": "II",
    "primary_link": "II",
    "secondary": "III",
    "secondary_link": "III",
    "tertiary": "IV",
    "tertiary_link": "IV",
    "unclassified": "V",
    "residential": "V",
    "living_street": "V",
    "service": "V",
}

# Ширина однієї смуги за категорією, м (ДБН В.2.3-4:2015)
LANE_WIDTH_M: Dict[str, float] = {
    "Ia": 3.75, "Ib": 3.75, "II": 3.75, "III": 3.50, "IV": 3.00, "V": 2.75,
}

PROVENANCE_DEFAULT: Dict[str, str] = {
    "geom": "osm",
    "km_from": "osm",
    "km_to": "osm",
    "length_m": "osm",
    "category": "derived",      # з тега highway за таблицею вище
    "width_m": "derived",       # смуги з OSM × ширина смуги за ДБН
    "road_index": "osm",
    "aadt_proxy": "derived",    # з категорії за ДБН
    "betweenness": "scenario",
    "accident_sites": "scenario",
    "population_1km": "scenario",
    "detour_penalty": "scenario",
    "season": "scenario",
}


def haversine_m(a: Sequence[float], b: Sequence[float]) -> float:
    lon1, lat1, lon2, lat2 = map(radians, (a[0], a[1], b[0], b[1]))
    d = 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2
                      + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    return 6371008.8 * d


def polyline_length_m(pts: Sequence[Sequence[float]]) -> float:
    return sum(haversine_m(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _interp(a: Sequence[float], b: Sequence[float], t: float) -> Tuple[float, float]:
    """Точка на відрізку за часткою t. Лінійна інтерполяція в градусах.

    На довжинах порядку сотень метрів похибка від нехтування кривиною
    Землі лежить нижче за точність самих даних OSM, тому проєкція не
    застосовується.
    """
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def trim_doubling(pts: Sequence[Sequence[float]],
                  min_tail_frac: float = 0.15,
                  close_m: float = 600.0
                  ) -> Tuple[List[Sequence[float]], Dict[str, object]]:
    """
    Відсікти зворотний хід осі, якщо зшивання склеїло обидві проїзні
    частини роздільної магістралі.

    OSM подає роздільну магістраль двома окремими односторонніми лініями.
    Зшивання за збігом кінцевих вузлів радо з'єднує їх у кільце: лінія
    йде в один бік по одній проїзній частині й повертається по другій.
    Наслідок непомітний у сумарній довжині, але руйнує кілометраж — точка
    «км 6.8» фізично опиняється поруч із «км 0.1», а ділянки починають
    накладатися на місцевості.

    Ознака: після точки максимального віддалення від початку лінія
    наближається назад, і кінець лежить недалеко від початку. Тоді вісь
    обрізається по точці максимального віддалення, тобто лишається одна
    проїзна частина — саме той об'єкт, який облітає БпЛА.
    """
    if len(pts) < 3:
        return list(pts), {"trimmed": False}

    far_i = max(range(len(pts)), key=lambda i: haversine_m(pts[0], pts[i]))
    total = polyline_length_m(pts)
    tail = polyline_length_m(pts[far_i:])
    end_gap = haversine_m(pts[0], pts[-1])

    if (tail / max(total, 1e-9) >= min_tail_frac and end_gap <= close_m
            and far_i >= 1):
        kept = list(pts[:far_i + 1])
        return kept, {
            "trimmed": True,
            "reason": "зворотний хід осі (роздільна магістраль)",
            "length_before_m": round(total, 1),
            "length_after_m": round(polyline_length_m(kept), 1),
            "discarded_m": round(tail, 1),
            "end_gap_m": round(end_gap, 1),
        }
    return list(pts), {"trimmed": False}


def split_axis(pts: Sequence[Sequence[float]], seg_len_m: float = 100.0
               ) -> List[Dict[str, object]]:
    """
    Розрізати полілінію на відрізки заданої довжини вздовж лінії.

    Кожен відрізок зберігає власну геометрію (а не лише середину), тому на
    карті ділянка повторює вигини дороги. Останній відрізок, коротший за
    половину заданої довжини, приєднується до попереднього: стометрівка в
    30 м спотворювала б питомі показники, бо всі вони нормовані на площу.
    """
    if len(pts) < 2:
        return []

    out: List[Dict[str, object]] = []
    cur: List[Tuple[float, float]] = [tuple(pts[0])]      # type: ignore
    acc = 0.0
    km0 = 0.0
    total = 0.0

    i = 0
    while i < len(pts) - 1:
        a, b = pts[i], pts[i + 1]
        d = haversine_m(a, b)
        if acc + d < seg_len_m or d == 0.0:
            acc += d
            total += d
            cur.append(tuple(b))                          # type: ignore
            i += 1
            continue

        # точка розрізу всередині поточного ребра
        t = (seg_len_m - acc) / d
        cut = _interp(a, b, t)
        cur.append(cut)
        total += seg_len_m - acc
        out.append({"geom": cur, "km_from": km0, "km_to": total / 1000.0,
                    "length_m": seg_len_m})
        km0 = total / 1000.0
        cur = [cut]
        acc = 0.0
        pts = list(pts)
        pts[i] = cut                                      # решта ребра

    if len(cur) >= 2:
        tail = polyline_length_m(cur)
        if out and tail < seg_len_m / 2:
            prev = out[-1]
            prev["geom"] = list(prev["geom"]) + cur[1:]   # type: ignore
            prev["km_to"] = (km0 + tail / 1000.0)
            prev["length_m"] = float(prev["length_m"]) + tail  # type: ignore
        else:
            out.append({"geom": cur, "km_from": km0,
                        "km_to": km0 + tail / 1000.0, "length_m": tail})
    return out


def _nearest_way(mid: Sequence[float],
                 ways: Sequence[dict]) -> Optional[dict]:
    """Way, найближчий до середини ділянки — джерело тегів для неї."""
    best, best_d = None, float("inf")
    for w in ways:
        for p in w.get("geometry", []):
            d = (p[0] - mid[0]) ** 2 + (p[1] - mid[1]) ** 2
            if d < best_d:
                best, best_d = w, d
    return best


def _midpoint(geom: Sequence[Sequence[float]]) -> Tuple[float, float]:
    half = polyline_length_m(geom) / 2.0
    acc = 0.0
    for i in range(len(geom) - 1):
        d = haversine_m(geom[i], geom[i + 1])
        if acc + d >= half and d > 0:
            return _interp(geom[i], geom[i + 1], (half - acc) / d)
        acc += d
    return tuple(geom[len(geom) // 2])                    # type: ignore


def segments_from_geojson(
    path: Path | str,
    seg_len_m: float = 100.0,
    season: str = "spring_autumn",
    seed: int = 42,
    limit: Optional[int] = None,
) -> Tuple[List[Segment], Dict[str, object]]:
    """
    Побудувати ділянки ранжування з вивантаження OSM.

    Повертає (ділянки, метадані), де метадані містять таблицю походження
    полів і зведення про дорогу.
    """
    if season not in SEASONS:
        raise ValueError(
            f"невідомий сезон '{season}'; допустимі: {', '.join(SEASONS)}")

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    props = data.get("properties", {})
    ways = data.get("ways", [])
    feats = data.get("features", [])
    if not feats:
        raise ValueError(f"{path}: немає ліній")

    axis_raw = feats[0]["geometry"]["coordinates"]
    axis, trim = trim_doubling(axis_raw)
    pieces = split_axis(axis, seg_len_m)
    if limit:
        pieces = pieces[:limit]

    rng = np.random.default_rng(seed)
    road = str(props.get("road_index") or props.get("query_name") or "road")
    city = str(props.get("city") or "")

    segs: List[Segment] = []
    for k, pc in enumerate(pieces):
        geom = pc["geom"]                                  # type: ignore
        mid = _midpoint(geom)                              # type: ignore
        w = _nearest_way(mid, ways) or {}
        tags = w.get("tags", {})

        hw = tags.get("highway") or props.get("osm_highway") or "unclassified"
        cat = HIGHWAY_TO_CATEGORY.get(str(hw), "V")

        try:
            lanes = int(float(tags.get("lanes")
                              or props.get("osm_lanes") or 2))
        except (TypeError, ValueError):
            lanes = 2
        width = max(1, lanes) * LANE_WIDTH_M[cat]

        rc = ROAD_CATEGORIES[cat]
        base_bw = {"Ia": 0.85, "Ib": 0.80, "II": 0.55, "III": 0.35,
                   "IV": 0.20, "V": 0.10}[cat]

        s = Segment(
            segment_id=f"SEG{k:03d}",
            road_index=road,
            km_from=round(float(pc["km_from"]), 3),        # type: ignore
            km_to=round(float(pc["km_to"]), 3),            # type: ignore
            category=cat,
            length_m=float(pc["length_m"]),                # type: ignore
            width_m=width,
            season=season,
            aadt_proxy=float(rc.aadt_typical()),
            betweenness=float(np.clip(base_bw + rng.normal(0, 0.08),
                                      0.01, 1.0)),
            accident_sites=int(rng.poisson(0.6 * (1.0 + 2.0 * base_bw))),
            population_1km=float(rng.lognormal(7.5, 1.0)),
            detour_penalty=float(np.clip(rng.beta(2, 3) + 0.4 * base_bw,
                                         0, 1)),
            synthetic=False,
            lon=float(mid[0]), lat=float(mid[1]),
        )
        s.geom = [[float(x), float(y)] for x, y in geom]   # type: ignore
        s.osm_lanes = lanes                                # type: ignore
        s.osm_maxspeed = tags.get("maxspeed")              # type: ignore
        s.osm_surface = tags.get("surface")                # type: ignore
        segs.append(s)

    meta = {
        "source": props.get("source", "OpenStreetMap (ODbL)"),
        "road": road, "city": city,
        "axis_length_m": round(polyline_length_m(axis), 1),
        "axis_length_raw_m": props.get("length_m"),
        "trim": trim,
        "n_segments": len(segs),
        "seg_len_m": seg_len_m,
        "osm_tag_distribution_m": props.get("osm_tag_distribution_m", {}),
        "provenance": dict(PROVENANCE_DEFAULT),
        "category_note": (
            "Категорію виведено з тега highway за таблицею відповідності. "
            "Відповідність наближена: OSM класифікує дороги за функцією в "
            "мережі, ДБН В.2.3-4:2015 — за розрахунковою інтенсивністю і "
            "технічними параметрами."),
    }
    return segs, meta


def provenance_report(meta: Dict[str, object]) -> str:
    """Таблиця походження полів — для тексту роботи та інтерфейсу."""
    label = {"osm": "OpenStreetMap",
             "derived": "виведено з нормативу",
             "scenario": "згенеровано (відкритих даних немає)"}
    prov: Dict[str, str] = meta.get("provenance", {})      # type: ignore
    lines = ["| Поле | Джерело |", "|---|---|"]
    for k, v in prov.items():
        lines.append(f"| `{k}` | {label.get(v, v)} |")
    dist = meta.get("osm_tag_distribution_m") or {}
    if dist:
        lines += ["", "Розподіл тегів за довжиною осі:", ""]
        for key, d in dist.items():                        # type: ignore
            if not d:
                continue
            parts = ", ".join(f"{vv} — {mm/1000:.2f} км"
                              for vv, mm in sorted(d.items(),
                                                   key=lambda x: -x[1]))
            lines.append(f"- `{key}`: {parts}")
    return "\n".join(lines)
