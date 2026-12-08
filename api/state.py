

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from fastapi import HTTPException

from rdc import pipeline as P
from rdc import scenarios
from rdc.taxonomy import FINE_CLASSES

_lock = threading.Lock()
_state: Optional[P.PipelineState] = None
_rank_cache: Dict[Tuple, Any] = {}
_run_id: Optional[str] = None


def _collect_from_labels(dataset: Path, split: str,
                         limit: Optional[int]) -> List[Tuple[str, float]]:
    from PIL import Image
    img_dir, lbl_dir = dataset / split / "images", dataset / split / "labels"
    if not img_dir.exists():
        return []
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]
    out: List[Tuple[str, float]] = []
    for p in paths:
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        with Image.open(p) as im:
            W, H = im.size
        for line in lp.read_text().strip().splitlines():
            f = line.split()
            if len(f) < 5:
                continue
            ci = int(float(f[0]))
            if not (0 <= ci < len(FINE_CLASSES)):
                continue
            out.append((FINE_CLASSES[ci], float(f[3]) * W * float(f[4]) * H))
    return out


def _collect_from_model(weights: str, dataset: Path, split: str,
                        imgsz: int, conf: float, device: str,
                        limit: Optional[int]) -> List[Tuple[str, float]]:
    from ultralytics import YOLO

    from rdc.predict import predict_tiled
    model = YOLO(weights)
    names = dict(model.names)
    img_dir = dataset / split / "images"
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]
    out: List[Tuple[str, float]] = []
    for p in paths:
        for d in predict_tiled(model, p, imgsz=imgsz, conf=conf,
                               device=device):
            out.append((names.get(d.cls, str(d.cls)), d.bbox_area_px()))
    return out


def scale_to_corridor(raw: List[Tuple[str, float]], surveyed_m2: float,
                      corridor_m2: float, seed: int
                      ) -> Tuple[List[Tuple[str, float]], Dict[str, float]]:
    """
    Узгодити кількість дефектів із площею демонстраційного коридору.

    Вибірка знімків покриває певну площу покриття. Демонстраційна дорога
    має власну площу, і вона інша. Механічне приписування всіх дефектів
    вибірки до коротшої дороги дало б дефектність у десятки відсотків —
    величину, за якої нормативний шар утрачає сенс, бо всі пороги
    перевищені з запасом.

    Правило: зберігається ЩІЛЬНІСТЬ дефектів джерела, масштабується їх
    кількість. Відбір випадковий з фіксованим зерном, тому відтворюваний.
    Правило є частиною сценарної моделі й підлягає наведенню в тексті.
    """
    if surveyed_m2 <= 0 or corridor_m2 <= 0 or not raw:
        return raw, {"scaled": 0.0}
    frac = corridor_m2 / surveyed_m2
    info = {"surveyed_m2": round(surveyed_m2, 1),
            "corridor_m2": round(corridor_m2, 1),
            "ratio": round(frac, 4), "n_before": len(raw)}
    if frac >= 1.0:
        info["n_after"] = len(raw)
        return raw, info
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(raw), size=max(1, int(round(len(raw) * frac))),
                     replace=False)
    out = [raw[i] for i in sorted(idx)]
    info["n_after"] = len(out)
    return out, info


def _collect_from_export(path: Path) -> Tuple[List[Tuple[str, float]],
                                              str, str]:
    """
    Прочитати заздалегідь експортований перелік дефектів.

    Це основний шлях для розгортання в контейнері: образ не містить
    датасету, а `data/processed` складається з АБСОЛЮТНИХ симлінків, які
    всередині контейнера нікуди не ведуть. Експорт містить рівно те, що
    приймає pipeline.build_state, і ніяк не залежить від наявності
    зображень.
    """
    d = json.loads(path.read_text())
    raw = [(x["cls"], float(x["px_area"])) for x in d["defects"]]
    return raw, d.get("source_desc", "експорт"), d


def _road_segments(seed: int, season: str):
    """
    Ділянки з реальної осі дороги, якщо вивантаження OSM наявне.

    За відсутності файлу повертається (None, None), і система працює на
    сценарному наборі — але тоді координати вигадані, і це видно з
    таблиці походження полів.
    """
    path = os.environ.get("RDC_ROAD_GEOJSON") or "data/geo/stryiska.geojson"
    p = Path(path)
    if not p.exists():
        return None, None
    from rdc.geo import segments_from_geojson
    segs, meta = segments_from_geojson(p, season=season, seed=seed)
    _apply_network(segs, meta)
    return segs, meta


def _apply_network(segs, meta: Dict[str, object]) -> None:
    """
    Замінити сценарні значущість і штраф за об'їзд на обчислені з графа.

    Протокол готується заздалегідь (`scripts/run_network.py`), бо
    центральність за посередництвом — найдорожче обчислення в проєкті, і
    виконувати його при кожному старті контейнера безглуздо: граф не
    змінюється.

    Якщо протоколу немає, значення лишаються сценарними — і це
    фіксується в таблиці походження явно, а не мовчки.
    """
    path = Path(os.environ.get("RDC_NETWORK_PROTOCOL")
                or "data/geo/network_protocol.json")
    prov: Dict[str, str] = meta.setdefault("provenance", {})   # type: ignore
    if not path.exists():
        meta["network"] = {
            "available": False,
            "reason": (f"немає протоколу мережі: {path}. Значущість і "
                       f"наявність об'їзду лишаються сценарними."),
        }
        return

    try:
        proto = json.loads(path.read_text(encoding="utf-8"))
        by_id = {r["segment_id"]: r for r in proto.get("segments", [])}
    except Exception as ex:                                    # noqa: BLE001
        meta["network"] = {"available": False,
                           "reason": f"протокол не прочитано: {ex}"}
        return

    n_bw = n_dp = 0
    for s in segs:
        r = by_id.get(s.segment_id)
        if not r:
            continue
        if r.get("betweenness") is not None:
            s.betweenness = float(r["betweenness"])
            n_bw += 1
        # Штраф лишається сценарним там, де ділянку не прив'язано до
        # графа: обчисленого значення для неї НЕМАЄ, і підставляти нуль
        # означало б видати «об'їзд ідеальний» за результат.
        if r.get("attached") and r.get("detour_penalty") is not None:
            s.detour_penalty = float(r["detour_penalty"])
            n_dp += 1

    total = len(segs)
    prov["betweenness"] = "osm_graph" if n_bw == total else "mixed"
    prov["detour_penalty"] = ("osm_graph" if n_dp == total
                              else ("mixed" if n_dp else "scenario"))
    meta["network"] = {
        "available": True,
        "source": proto.get("source"),
        "n_nodes": proto.get("n_nodes"), "n_edges": proto.get("n_edges"),
        "network_length_km": proto.get("network_length_km"),
        "k_pivots": proto.get("k_pivots"), "seed": proto.get("seed"),
        "detour_extra_max_m": proto.get("detour_extra_max_m"),
        "tol_m": proto.get("tol_m"),
        "n_betweenness": n_bw, "n_detour": n_dp, "n_segments": total,
        "n_no_alternative": sum(
            1 for r in by_id.values()
            if r.get("attached") and r.get("detour_extra_m") is None),
        "bbox_caveat": proto.get("bbox_caveat"),
    }


def load(force: bool = False) -> P.PipelineState:
    global _state, _run_id
    with _lock:
        if _state is not None and not force:
            return _state

        # Порядок джерел: явний експорт -> модель -> розмітка.
        # Експорт має пріоритет, бо саме він використовується при
        # розгортанні, де зображень немає взагалі.
        exp = os.environ.get("RDC_DEFECTS_JSON")
        exp_path = Path(exp) if exp else Path("data/export/defects_test.json")
        if exp_path.exists():
            seed = int(os.environ.get("RDC_SEED", "42"))
            season = os.environ.get("RDC_SEASON", "spring_autumn")
            raw, desc, meta_exp = _collect_from_export(exp_path)
            gsd_src = meta_exp.get("gsd_source", "uavpdd2023")

            segs, road_meta = _road_segments(seed, season)
            road_path = os.environ.get("RDC_ROAD_GEOJSON") or \
                "data/geo/stryiska.geojson"
            if segs is None:
                segs = scenarios.place_synthetic(
                    scenarios.synthetic(
                        int(os.environ.get("RDC_N_SEGMENTS", "50")), seed=seed),
                    seed=seed)
                # Мовчазний відкіт — саме той клас помилки, через який
                # уже двічі губилися файли в образі. Стан повідомляється.
                road_meta = {
                    "fallback": True,
                    "fallback_reason": (
                        f"не знайдено вивантаження осі дороги: {road_path}. "
                        f"Ділянки згенеровані, координати вигадані."),
                    "provenance": {k: "scenario"
                                   for k in ("geom", "km_from", "km_to",
                                             "length_m", "category",
                                             "width_m", "road_index",
                                             "aadt_proxy", "betweenness",
                                             "accident_sites",
                                             "population_1km",
                                             "detour_penalty", "season")}}
            else:
                # Узгодити кількість дефектів із площею коридору, зберігши
                # щільність джерела (див. scale_to_corridor).
                # Медіанний GSD джерела -> площа покриття на один тайл
                from rdc.measure import prior_for
                gsd = float(prior_for(gsd_src).gsd_m)
                tile_px = int(meta_exp.get("tile_px") or 640)
                n_tiles = int(meta_exp.get("n_tiles") or 0)
                surveyed = n_tiles * (tile_px * gsd) ** 2
                corridor = sum(s.length_m * s.width_m for s in segs)
                raw, scale_info = scale_to_corridor(raw, surveyed, corridor,
                                                    seed)
                road_meta["scale"] = scale_info
                desc = f"{desc}; коридор {road_meta['road']}, {len(segs)} ділянок"

            _state = P.build_state(raw, seed=seed, gsd_source=gsd_src,
                                   source_desc=desc, segments=segs)
            _state.road_meta = road_meta          # type: ignore[attr-defined]
            _rank_cache.clear()
            _run_id = None
            return _state

        dataset = Path(os.environ.get("RDC_DATASET", "data/processed/fine5"))
        split = os.environ.get("RDC_SPLIT", "test")
        weights = os.environ.get("RDC_WEIGHTS") or None
        limit = int(os.environ.get("RDC_LIMIT", "0")) or None
        n_seg = int(os.environ.get("RDC_N_SEGMENTS", "50"))
        seed = int(os.environ.get("RDC_SEED", "42"))
        gsd_src = os.environ.get("RDC_GSD_SOURCE", "uavpdd2023")

        if weights:
            raw = _collect_from_model(
                weights, dataset, split,
                imgsz=int(os.environ.get("RDC_IMGSZ", "640")),
                conf=float(os.environ.get("RDC_CONF", "0.15")),
                device=os.environ.get("RDC_DEVICE", "cpu"), limit=limit)
            desc = f"детекції моделі `{Path(weights).name}` ({split})"
        else:
            raw = _collect_from_labels(dataset, split, limit)
            desc = (f"розмітка (ground truth, {split}) — "
                    f"МОДЕЛЬ НЕ ВИКОРИСТАНА")

        if not raw:
            raise RuntimeError(
                f"Немає дефектів у {dataset}/{split}. Спершу підготуй дані: "
                f"python scripts/run_pipeline.py prepare-fine")

        segs = scenarios.place_synthetic(
            scenarios.synthetic(n_seg, seed=seed), seed=seed)
        _state = P.build_state(raw, seed=seed, gsd_source=gsd_src,
                               source_desc=desc, segments=segs)
        _rank_cache.clear()
        _run_id = None
        return _state


def get(required: bool = True) -> Optional[P.PipelineState]:
    global _state
    if _state is None:
        if not required:
            return None
        try:
            return load()
        except Exception as e:
            raise HTTPException(503, f"Стан не завантажено: {e}")
    return _state


def resolve_weights(st: P.PipelineState,
                    weights: Optional[Sequence[float]],
                    route: Optional[str]) -> List[float]:
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        if w.size != len(st.criteria):
            raise HTTPException(
                422, f"очікується {len(st.criteria)} ваг, отримано {w.size}")
        if np.any(w < 0):
            raise HTTPException(422, "ваги не можуть бути від'ємними")
        if w.sum() <= 0:
            raise HTTPException(422, "сума ваг мусить бути додатною")
        return list(map(float, w / w.sum()))

    routes = P.weight_routes(st.X)
    if route:
        for k, v in routes.items():
            if k.lower().startswith(route.lower()):
                return list(map(float, v))
        raise HTTPException(422, f"невідомий маршрут ваг: {route}; "
                                 f"доступні: {list(routes)}")
    for k in routes:
        if k.startswith("BWM"):
            return list(map(float, routes[k]))
    return list(map(float, routes["entropy"]))


def current_ranking(top_k: int = 5, v: float = 0.5,
                    n_draws: int = 6000, seed: int = 42):
    """Ранжування за типовими налаштуваннями, з кешем на процес."""
    st = get()
    key = (top_k, v, n_draws, seed)
    if key in _rank_cache:
        return _rank_cache[key]
    routes = P.weight_routes(st.X)
    route = next((k for k in routes if k.startswith("BWM")), "entropy")
    w = list(map(float, routes[route]))
    smaa = P.rank(st, w_point=w, v=v, n_draws=n_draws, seed=seed)
    _rank_cache[key] = (smaa, w, route)
    return _rank_cache[key]


def inference_run_id() -> str:
    """Створити (одноразово) запис прогону інференсу для цього стану."""
    global _run_id
    if _run_id is not None:
        return _run_id
    from . import db
    st = get()
    weights = os.environ.get("RDC_WEIGHTS")
    _run_id = db.create_inference_run(
        model_name=(Path(weights).name if weights else "ground_truth"),
        imgsz=int(os.environ.get("RDC_IMGSZ", "640")),
        conf=float(os.environ.get("RDC_CONF", "0.15")),
        iou=float(os.environ.get("RDC_IOU", "0.7")),
        source_kind=("model" if weights else "ground_truth"),
        tile_px=640, tile_overlap=0.2)
    db.upsert_segments(st.segments)
    lo_hi = [(float(st.X_lo[i, 0]), float(st.X_hi[i, 0]))
             for i in range(len(st.segments))]
    db.insert_conditions(_run_id, st.conditions, lo_hi)
    db.insert_defects(_run_id, st.defects)
    return _run_id
