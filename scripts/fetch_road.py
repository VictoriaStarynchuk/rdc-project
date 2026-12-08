#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

OVERPASS = "https://overpass-api.de/api/interpreter"

# Готові варіанти. bbox: (південь, захід, північ, схід)
PRESETS: Dict[str, Dict[str, object]] = {
    "horodotska": {
        "name": "Городоцька вулиця",
        "bbox": (49.80, 23.92, 49.86, 24.04),
        "road_index": "Городоцька",
        "city": "Львів",
        "note": "магістральна вулиця, ~6 км від центру до Рясного",
    },
    "stryiska": {
        "name": "Стрийська вулиця",
        "bbox": (49.75, 23.97, 49.83, 24.06),
        "road_index": "Стрийська",
        "city": "Львів",
        "note": "виїзд на М-06, межа між міською вулицею і державною дорогою",
    },
    "chervonoi-kalyny": {
        "name": "проспект Червоної Калини",
        "bbox": (49.78, 24.02, 49.82, 24.08),
        "road_index": "Червоної Калини",
        "city": "Львів",
        "note": "магістраль житлового масиву Сихів",
    },
    "drohobych-stryiska": {
        "name": "Стрийська вулиця",
        "bbox": (49.33, 23.47, 49.38, 23.54),
        "road_index": "Стрийська",
        "city": "Дрогобич",
        "note": "магістральна вулиця районного центру",
    },
}


def query(name: str, bbox: Tuple[float, float, float, float],
          timeout: int = 60) -> dict:
    s, w, n, e = bbox
    q = (f'[out:json][timeout:{timeout}];'
         f'way["name"="{name}"]["highway"]({s},{w},{n},{e});'
         f'out geom;')
    data = urllib.parse.urlencode({"data": q}).encode()
    req = urllib.request.Request(OVERPASS, data=data,
                                 headers={"User-Agent": "rdc-thesis/0.1"})
    with urllib.request.urlopen(req, timeout=timeout + 30) as r:
        return json.loads(r.read().decode())


def stitch(ways: Sequence[dict]) -> List[Tuple[List[Tuple[float, float]], List[int]]]:
    """
    Зшити окремі way у неперервні полілінії.

    OSM ріже вулицю на десятки way на кожному перехресті й при зміні
    будь-якого тега. Для нарізки на ділянки потрібна суцільна вісь, тому
    відрізки склеюються за збігом кінцевих вузлів. Те, що не склеїлося
    (бічні відгалуження з тією самою назвою), лишається окремими лініями,
    і далі береться найдовша.
    """
    segs = [([(p["lon"], p["lat"]) for p in w["geometry"]], [i])
            for i, w in enumerate(ways) if w.get("geometry")]
    if not segs:
        return []

    out: List[Tuple[List[Tuple[float, float]], List[int]]] = []
    pool = list(segs)
    while pool:
        cur, ids = pool.pop(0)
        changed = True
        while changed:
            changed = False
            for i, (s, sid) in enumerate(pool):
                if _close(cur[-1], s[0]):
                    cur = cur + s[1:]
                elif _close(cur[-1], s[-1]):
                    cur = cur + s[::-1][1:]
                elif _close(cur[0], s[-1]):
                    cur = s[:-1] + cur
                elif _close(cur[0], s[0]):
                    cur = s[::-1][:-1] + cur
                else:
                    continue
                ids = ids + sid; pool.pop(i); changed = True; break
        out.append((cur, ids))
    out.sort(key=lambda t: polyline_length_m(t[0]), reverse=True)
    return out


def tag_by_length(ways: Sequence[dict], idxs: Sequence[int],
                  key: str) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Значення тега, що покриває НАЙБІЛЬШУ ДОВЖИНУ осі, і повний розподіл.

    Брати теги з одного way — помилка: OSM ріже вулицю на десятки
    відрізків, і той, у якого найбільше точок геометрії, цілком може
    виявитися короткою бічною гілкою з тією самою назвою. Саме так
    магістральна асфальтована вулиця отримала surface=sett.

    Неоднорідність покриття тут не артефакт, а властивість об'єкта:
    вулиця може мати асфальтові та бруковані ділянки, і це впливає на
    застосовність нормативних меж, розрахованих для асфальтобетону.
    """
    dist: Dict[str, float] = {}
    for i in idxs:
        w = ways[i]
        v = w.get("tags", {}).get(key)
        if v is None:
            continue
        pts = [(p["lon"], p["lat"]) for p in w.get("geometry", [])]
        if len(pts) < 2:
            continue
        dist[v] = dist.get(v, 0.0) + polyline_length_m(pts)
    if not dist:
        return None, {}
    return max(dist, key=lambda k: dist[k]), dist


def _close(a: Tuple[float, float], b: Tuple[float, float],
           eps: float = 1e-7) -> bool:
    return abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps


def haversine_m(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    from math import asin, cos, radians, sin, sqrt
    lon1, lat1, lon2, lat2 = map(radians, (a[0], a[1], b[0], b[1]))
    d = 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2
                      + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    return 6371008.8 * d


def polyline_length_m(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(haversine_m(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default=None)
    ap.add_argument("--name", default=None, help="точна назва в OSM")
    ap.add_argument("--bbox", nargs=4, type=float, default=None,
                    metavar=("ПІВДЕНЬ", "ЗАХІД", "ПІВНІЧ", "СХІД"))
    ap.add_argument("--slug", default=None)
    ap.add_argument("--list", action="store_true",
                    help="показати готові варіанти і вийти")
    a = ap.parse_args()

    if a.list:
        for k, p in PRESETS.items():
            print(f"  {k:22s} {p['name']} ({p['city']}) — {p['note']}")
        return

    if a.preset:
        p = PRESETS[a.preset]
        name, bbox = str(p["name"]), tuple(p["bbox"])       # type: ignore
        slug = a.slug or a.preset
        road_index, city = str(p["road_index"]), str(p["city"])
    elif a.name and a.bbox:
        name, bbox = a.name, tuple(a.bbox)
        slug = a.slug or "road"
        road_index, city = a.name.split()[0], ""
    else:
        print("Потрібен --preset або пара --name/--bbox. "
              "Список: --list")
        sys.exit(2)

    print(f"Запит до Overpass: «{name}», bbox={bbox}")
    try:
        res = query(name, bbox)                              # type: ignore
    except Exception as e:
        print(f"Не вдалося: {type(e).__name__}: {e}")
        print("Overpass періодично перевантажений — спробуй за хвилину.")
        sys.exit(1)

    ways = [el for el in res.get("elements", []) if el.get("type") == "way"]
    if not ways:
        print(f"За назвою «{name}» у цьому bbox нічого не знайдено.")
        print("Перевір написання в OSM: назва має збігатися ТОЧНО.")
        sys.exit(1)

    lines = stitch(ways)
    if not lines:
        print("Знайдено way без геометрії.")
        sys.exit(1)

    main_line, main_ids = lines[0]
    length = polyline_length_m(main_line)

    # Теги зважуються за ДОВЖИНОЮ вздовж головної осі, а не беруться з
    # одного way (див. tag_by_length).
    tags = {}
    dists: Dict[str, Dict[str, float]] = {}
    for key in ("highway", "lanes", "maxspeed", "surface"):
        val, dist = tag_by_length(ways, main_ids, key)
        tags[key] = val
        dists[key] = dist

    out = Path(f"data/geo/{slug}.geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "type": "FeatureCollection",
        "properties": {
            "source": "OpenStreetMap (ODbL)",
            "query_name": name,
            "bbox": list(bbox),                              # type: ignore
            "road_index": road_index,
            "city": city,
            "osm_highway": tags.get("highway"),
            "osm_lanes": tags.get("lanes"),
            "osm_maxspeed": tags.get("maxspeed"),
            "osm_surface": tags.get("surface"),
            "osm_tag_distribution_m": {k: {vv: round(dd, 1)
                                           for vv, dd in v.items()}
                                       for k, v in dists.items()},
            "n_ways": len(ways),
            "length_m": round(length, 1),
        },
        # Сирі way з тегами — потрібні, щоб приписати категорію, кількість
        # смуг і обмеження швидкості КОЖНІЙ ділянці окремо, а не всій
        # дорозі одним значенням. На Стрийській кількість смуг змінюється
        # від 2 до 4, а 410 м мають обмеження 110 км/год (перехід у М-06),
        # і втрачати це означало б вирівняти реальну неоднорідність.
        "ways": [{
            "tags": {k: v for k, v in w.get("tags", {}).items()
                     if k in ("highway", "lanes", "maxspeed", "surface",
                              "name", "ref", "oneway", "width")},
            "geometry": [[pt["lon"], pt["lat"]] for pt in w.get("geometry", [])],
        } for w in ways if w.get("geometry")],
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": ln},
            "properties": {"part": i, "length_m": round(polyline_length_m(ln), 1)},
        } for i, (ln, _) in enumerate(lines)],
    }, ensure_ascii=False), encoding="utf-8")

    print(f"\nЗаписано {out}")
    print(f"  way у відповіді: {len(ways)}")
    print(f"  зшито ліній:     {len(lines)}")
    print(f"  головна вісь:    {length / 1000:.2f} км "
          f"({len(main_line)} точок)")
    print("\n  Теги, зважені за довжиною головної осі:")
    for key in ("highway", "lanes", "maxspeed", "surface"):
        d = dists[key]
        if not d:
            print(f"    {key:9s} —")
            continue
        parts = ", ".join(f"{v} {m/1000:.2f} км"
                          for v, m in sorted(d.items(), key=lambda x: -x[1]))
        print(f"    {key:9s} {tags[key]}   ({parts})")
    print(f"\n  ділянок по 100 м вийде: {int(length // 100)}")


if __name__ == "__main__":
    main()
