#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

API = "https://api.openstreetmap.org/api/0.6/map"

# Класи доріг, якими можна проїхати автомобілем. Тротуари, стежки й
# службові проїзди виключені: вони не несуть транзитного руху, а в графі
# створили б хибні короткі шляхи.
DRIVABLE = {"motorway", "motorway_link", "trunk", "trunk_link",
            "primary", "primary_link", "secondary", "secondary_link",
            "tertiary", "tertiary_link", "unclassified", "residential",
            "living_street"}

KEEP_TAGS = ("highway", "name", "oneway", "maxspeed", "lanes", "surface")

# bbox: (південь, захід, північ, схід) — як у решті скриптів проєкту.
PRESETS: Dict[str, Dict[str, object]] = {
    "stryiska": {
        "bbox": (49.760, 24.000, 49.810, 24.045),
        "city": "Львів",
        "note": "коридор вул. Стрийської та прилегла мережа Сихова",
    },
}


def fetch_box(s: float, w: float, n: float, e: float, timeout: int = 60,
              depth: int = 0, max_depth: int = 3) -> List[bytes]:
    """
    Вивантажити одну клітинку; за відмови «завелика область» —
    поділити навпіл і спробувати частини.

    Порядок у параметрі bbox основного API — minlon,minlat,maxlon,maxlat,
    тобто ІНШИЙ, ніж у Overpass (південь,захід,північ,схід). Переплутати
    їх — класична помилка, тому перетворення тут одне й явне.
    """
    url = f"{API}?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "rdc-thesis/0.1 (MKR, LPNU)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return [r.read()]
    except urllib.error.HTTPError as ex:
        too_big = ex.code in (400, 509)
        if too_big and depth < max_depth:
            print(f"    клітинка завелика (HTTP {ex.code}) — ділю навпіл")
            mid_lat, mid_lon = (s + n) / 2, (w + e) / 2
            out: List[bytes] = []
            for ss, ww, nn, ee in ((s, w, mid_lat, mid_lon),
                                   (s, mid_lon, mid_lat, e),
                                   (mid_lat, w, n, mid_lon),
                                   (mid_lat, mid_lon, n, e)):
                out += fetch_box(ss, ww, nn, ee, timeout, depth + 1, max_depth)
                time.sleep(1)
            return out
        print(f"    HTTP {ex.code} {ex.reason}")
        return []
    except Exception as ex:                                   # noqa: BLE001
        print(f"    {type(ex).__name__}: {ex}")
        return []


def parse_osm(chunks: Sequence[bytes]) -> Tuple[Dict[int, Tuple[float, float]],
                                                Dict[int, dict]]:
    """Зібрати вузли й проїзні way з усіх вивантажених клітинок."""
    nodes: Dict[int, Tuple[float, float]] = {}
    ways: Dict[int, dict] = {}
    for raw in chunks:
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as ex:
            print(f"    XML не розібрано: {ex}")
            continue
        for el in root:
            if el.tag == "node":
                nodes[int(el.attrib["id"])] = (float(el.attrib["lon"]),
                                               float(el.attrib["lat"]))
            elif el.tag == "way":
                tags = {t.attrib["k"]: t.attrib["v"]
                        for t in el.findall("tag")}
                if tags.get("highway") not in DRIVABLE:
                    continue
                refs = [int(nd.attrib["ref"]) for nd in el.findall("nd")]
                if len(refs) < 2:
                    continue
                ways[int(el.attrib["id"])] = {"refs": refs, "tags": tags}
    return nodes, ways


def haversine_m(a: Sequence[float], b: Sequence[float]) -> float:
    lon1, lat1, lon2, lat2 = map(radians, (a[0], a[1], b[0], b[1]))
    d = 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2
                      + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    return 6371008.8 * d


def to_features(nodes: Dict[int, Tuple[float, float]],
                ways: Dict[int, dict]) -> List[dict]:
    feats: List[dict] = []
    skipped = 0
    for wid, w in ways.items():
        coords = [list(nodes[r]) for r in w["refs"] if r in nodes]
        if len(coords) < 2:
            skipped += 1                 # way виходить за межі вивантаження
            continue
        props = {k: w["tags"][k] for k in KEEP_TAGS if k in w["tags"]}
        props["osm_id"] = wid
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "LineString",
                                   "coordinates": coords}})
    if skipped:
        print(f"  пропущено {skipped} way без повної геометрії "
              f"(виходять за межі району)")
    return feats


def _length_m(coords: Sequence[Sequence[float]]) -> float:
    return sum(haversine_m(coords[i], coords[i + 1])
               for i in range(len(coords) - 1))


def components(feats: Sequence[dict], nd: int = 7) -> int:
    """Кількість незв'язних компонент — чи є між частинами маршрути."""
    parent: Dict[Tuple[float, float], Tuple[float, float]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in feats:
        pts = [(round(p[0], nd), round(p[1], nd))
               for p in f["geometry"]["coordinates"]]
        for i in range(len(pts) - 1):
            ra, rb = find(pts[i]), find(pts[i + 1])
            if ra != rb:
                parent[ra] = rb
    return len({find(p) for p in parent}) if parent else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="stryiska")
    ap.add_argument("--bbox", default=None, help="південь,захід,північ,схід")
    ap.add_argument("--grid", type=int, default=3,
                    help="на скільки клітинок ділити кожну сторону")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.bbox:
        s, w, n, e = (float(x) for x in a.bbox.split(","))
        city, note = "", "задано вручну"
    else:
        p = PRESETS[a.preset]
        s, w, n, e = p["bbox"]                                # type: ignore
        city, note = str(p["city"]), str(p["note"])

    g = max(1, a.grid)
    print(f"bbox=({s}, {w}, {n}, {e}), сітка {g}x{g} = {g * g} запитів\n")

    chunks: List[bytes] = []
    for i in range(g):
        for j in range(g):
            ss = s + (n - s) * i / g
            nn = s + (n - s) * (i + 1) / g
            ww = w + (e - w) * j / g
            ee = w + (e - w) * (j + 1) / g
            print(f"  клітинка {i * g + j + 1}/{g * g} …", end="", flush=True)
            got = fetch_box(ss, ww, nn, ee, a.timeout)
            total = sum(len(x) for x in got)
            print(f"\r  клітинка {i * g + j + 1}/{g * g}: "
                  f"{len(got)} відповідей, {total / 1024:.0f} КБ")
            chunks += got
            time.sleep(1)                  # ввічливість до сервера

    if not chunks:
        sys.exit("\nНічого не вивантажено — API OSM недоступний.")

    nodes, ways = parse_osm(chunks)
    print(f"\nвузлів: {len(nodes)}, проїзних way: {len(ways)}")
    feats = to_features(nodes, ways)
    if not feats:
        sys.exit("Проїзних вулиць не знайдено — перевірте bbox.")

    total_m = sum(_length_m(f["geometry"]["coordinates"]) for f in feats)
    comp = components(feats)
    by_class: Dict[str, float] = {}
    for f in feats:
        hw = str(f["properties"].get("highway", "?"))
        by_class[hw] = by_class.get(hw, 0.0) + _length_m(
            f["geometry"]["coordinates"])

    out = Path(a.out or "data/geo/network_stryiska.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "type": "FeatureCollection",
        "properties": {
            "source": "OpenStreetMap (ODbL), api.openstreetmap.org",
            "bbox": [s, w, n, e],
            "city": city, "note": note,
            "n_ways": len(feats),
            "length_m": round(total_m, 1),
            "n_components": comp,
            "length_by_class_m": {k: round(v, 1) for k, v in
                                  sorted(by_class.items(),
                                         key=lambda x: -x[1])},
        },
        "features": feats,
    }, ensure_ascii=False), encoding="utf-8")

    print(f"\nway: {len(feats)}, довжина мережі {total_m / 1000:.2f} км")
    for k, v in sorted(by_class.items(), key=lambda x: -x[1])[:8]:
        print(f"  {k:18s} {v / 1000:7.2f} км")
    print(f"\nНезв'язних компонент: {comp}")
    if comp > 1:
        print("  (кілька компонент — нормально, якщо дрібні відростки "
              "виходять за межі району)")
    print(f"Збережено: {out}  ({out.stat().st_size / 1024:.0f} КБ)")


if __name__ == "__main__":
    main()
