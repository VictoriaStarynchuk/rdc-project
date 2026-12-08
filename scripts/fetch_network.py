#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Лише європейські дзеркала. overpass-api.de — той самий сервер, з якого
# успішно вивантажено вісь коридору; kumi.systems (Німеччина) — резерв.
ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

KEEP_TAGS = ("highway", "name", "oneway", "maxspeed", "lanes", "surface")

# bbox: (південь, захід, північ, схід).
# Перелік вулиць — проєктне рішення: це ті вулиці, якими фізично можна
# об'їхати коридор. Склад переліку наводиться в тексті роботи, бо він
# визначає, які альтернативні маршрути взагалі розглядаються.
PRESETS: Dict[str, Dict[str, object]] = {
    "stryiska": {
        "bbox": (49.760, 24.000, 49.810, 24.045),
        "city": "Львів",
        "note": "коридор вул. Стрийської та вулиці, якими його можна обійти",
        # Ключові слова для пошуку в назві (не повні назви): порядок
        # слів у OSM різний, а підрядок знаходить обидва варіанти.
        "streets": [
            "Стрийська",
            "Хуторівка",
            "Володимира Великого",
            "Наукова",
            "Сахарова",
            "Зубрівська",
            "Сихівська",
            "Червоної Калини",
            "Коломийська",
            "Демнянська",
            "Пулюя",
            "Хмельницького",
        ],
    },
}


def build_query(name: str, bbox: Tuple[float, float, float, float],
                timeout: int = 25) -> str:
    """
    Об'єднання ТОЧНИХ збігів назви — по одному на кожен порядок слів.

    Чому не регулярний вираз. `["name"~"Стрийська"]` виглядає зручніше,
    але Overpass не може взяти для регулярного виразу індекс за назвою:
    він перебирає всі way в прямокутнику й матчить кожен. На bbox у
    кілька кілометрів це той самий перебір, через який сервер і віддає
    502 — лише перенесений з фільтра за highway на фільтр за name.

    Точний збіг іде через індекс і виконується миттєво. Порядок слів у
    OSM різний («Стрийська вулиця», але «проспект Червоної Калини»),
    тому в один запит складаються три варіанти: три звернення до
    індексу дешевші за один перебір прямокутника.
    """
    s, w, n, e = bbox
    box = f"({s},{w},{n},{e})"
    variants = (f"{name} вулиця", f"вулиця {name}", f"проспект {name}")
    parts = "".join(f'way["name"="{v}"]["highway"]{box};' for v in variants)
    return f'[out:json][timeout:{timeout}];({parts});out geom;'


def query_street(name: str, bbox: Tuple[float, float, float, float],
                 timeout: int = 25, endpoint: Optional[str] = None
                 ) -> Tuple[List[dict], str]:
    """
    Вивантажити одну вулицю. За 5xx одразу переходимо на інше дзеркало,
    а не довбимо те саме: 502 означає перевантажений сервер, і повтор до
    нього майже завжди дає той самий результат.
    """
    data = urllib.parse.urlencode(
        {"data": build_query(name, bbox, timeout)}).encode()
    targets = [endpoint] if endpoint else list(ENDPOINTS)
    last = "не пробувано"

    for rnd in range(2):
        for url in targets:
            try:
                req = urllib.request.Request(
                    url, data=data,                            # type: ignore
                    headers={"User-Agent": "rdc-thesis/0.1 (MKR, LPNU)"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    payload = json.loads(r.read().decode())
                els = [e for e in payload.get("elements", [])
                       if e.get("type") == "way"]
                return els, url.split("/")[2]
            except urllib.error.HTTPError as ex:
                last = f"HTTP {ex.code}"
            except Exception as ex:                            # noqa: BLE001
                last = type(ex).__name__
        if rnd == 0:
            time.sleep(8)
    return [], f"не вдалося ({last})"


def haversine_m(a: Sequence[float], b: Sequence[float]) -> float:
    lon1, lat1, lon2, lat2 = map(radians, (a[0], a[1], b[0], b[1]))
    d = 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2
                      + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    return 6371008.8 * d


def to_features(elements: Sequence[dict]) -> List[dict]:
    feats: List[dict] = []
    for el in elements:
        geom = el.get("geometry") or []
        if len(geom) < 2:
            continue
        coords = [[float(p["lon"]), float(p["lat"])] for p in geom]
        tags = el.get("tags", {})
        props = {k: tags[k] for k in KEEP_TAGS if k in tags}
        props["osm_id"] = el["id"]
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "LineString",
                                   "coordinates": coords}})
    return feats


def _length_m(coords: Sequence[Sequence[float]]) -> float:
    return sum(haversine_m(coords[i], coords[i + 1])
               for i in range(len(coords) - 1))


def components(feats: Sequence[dict], nd: int = 7) -> int:
    """
    Скільки незв'язних компонент утворює вивантажена мережа.

    Це головна перевірка придатності: якщо компонент більше однієї,
    обхідних маршрутів між частинами просто не існує, і перелік вулиць
    треба доповнити. Краще побачити це тут, ніж отримати потім штраф
    за об'їзд 1.000 на всіх ділянках і не зрозуміти чому.
    """
    parent: Dict[Tuple[float, float], Tuple[float, float]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for f in feats:
        pts = [(round(p[0], nd), round(p[1], nd))
               for p in f["geometry"]["coordinates"]]
        for i in range(len(pts) - 1):
            union(pts[i], pts[i + 1])
    return len({find(p) for p in parent}) if parent else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="stryiska")
    ap.add_argument("--add", action="append", default=[],
                    help="додати ключове слово назви (можна кілька разів)")
    ap.add_argument("--endpoint", default=None, help="конкретне дзеркало")
    ap.add_argument("--timeout", type=int, default=25)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    p = PRESETS[a.preset]
    bbox: Tuple[float, float, float, float] = p["bbox"]       # type: ignore
    streets: List[str] = list(p["streets"]) + list(a.add)     # type: ignore

    print(f"bbox={bbox}, вулиць у переліку: {len(streets)}\n")

    all_els: List[dict] = []
    per_street: Dict[str, Dict[str, object]] = {}
    for name in streets:
        print(f"  … {name:30s}", end="", flush=True)
        els, where = query_street(name, bbox, a.timeout, a.endpoint)
        fs = to_features(els)
        L = sum(_length_m(f["geometry"]["coordinates"]) for f in fs)
        per_street[name] = {"n_ways": len(fs), "length_m": round(L, 1)}
        all_els.extend(els)
        print(f"\r  {'·' if fs else '—'} {name:30s} way: {len(fs):3d}  "
              f"{L/1000:6.2f} км  [{where}]")
        time.sleep(1)                       # не бомбардувати сервер

    feats = to_features(all_els)
    if not feats:
        sys.exit("\nНічого не вивантажено — Overpass недоступний.")

    # прибрати дублікати way (вулиця могла потрапити в два запити)
    seen: set = set()
    uniq: List[dict] = []
    for f in feats:
        oid = f["properties"].get("osm_id")
        if oid in seen:
            continue
        seen.add(oid)
        uniq.append(f)

    total_m = sum(_length_m(f["geometry"]["coordinates"]) for f in uniq)
    comp = components(uniq)

    out = Path(a.out or f"data/geo/network_{a.preset}.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "type": "FeatureCollection",
        "properties": {
            "source": "OpenStreetMap (ODbL)",
            "bbox": list(bbox),
            "city": p["city"],
            "note": p["note"],
            "streets": streets,
            "per_street": per_street,
            "n_ways": len(uniq),
            "length_m": round(total_m, 1),
            "n_components": comp,
        },
        "features": uniq,
    }, ensure_ascii=False), encoding="utf-8")

    print(f"\nway: {len(uniq)} (унікальних), довжина {total_m/1000:.2f} км")
    print(f"Незв'язних компонент: {comp}")
    if comp > 1:
        print("  УВАГА: мережа розпадається на частини — між ними обхідних "
              "маршрутів немає.\n  Додайте вулиці, що їх сполучають: "
              "--add \"вулиця ...\"")
    print(f"Збережено: {out}  ({out.stat().st_size/1024:.0f} КБ)")


if __name__ == "__main__":
    main()
