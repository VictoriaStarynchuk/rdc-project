

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rdc import pipeline as P
from rdc.criticality import (DEFAULT_CRITERIA, compare_weight_routes,
                             compensation_demo, criteria_table,
                             sensitivity_oat, topsis, to_benefit, vikor)
from rdc.normative import normative_report
from rdc.taxonomy import FINE_META, visibility_rationale

from . import db, state

app = FastAPI(title="Критичність пошкоджень дорожньої інфраструктури",
              version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"])


# --------------------------------------------------------------------------- #
# Службове
# --------------------------------------------------------------------------- #

@app.get("/api/health")
def health() -> Dict[str, Any]:
    st = state.get(required=False)
    return {
        "ok": True,
        "db": db.healthy(),
        "state_loaded": st is not None,
        "n_segments": (len(st.segments) if st else 0),
        "n_defects": (len(st.defects) if st else 0),
        "source": (st.source_desc if st else None),
        "gsd": (st.gsd_summary if st else None),
    }


@app.get("/api/meta/criteria")
def meta_criteria() -> Dict[str, Any]:
    """Критерії з джерелами — це те, що читатиме комісія."""
    return {
        "criteria": [
            {"key": c.key, "name_ua": c.name_ua, "direction": c.direction,
             "source": c.source, "note": c.note}
            for c in DEFAULT_CRITERIA
        ],
        "table_md": criteria_table(),
    }


@app.get("/api/meta/normative")
def meta_normative() -> Dict[str, str]:
    """
    Нормативні пороги з посиланнями. Неперевірені позначені як
    [НЕПЕРЕВІРЕНО] — маркер виводиться саме тому, що приховати його
    означало б видати непідтверджене число за нормативне.
    """
    return {"report_md": normative_report(),
            "tiling_md": visibility_rationale()}


@app.get("/api/meta/provenance")
def meta_provenance() -> Dict[str, Any]:
    """
    Походження кожного поля ділянки: з OSM, виведене з нормативу чи
    згенероване. Ця таблиця, а не зовнішній вигляд карти, визначає, що
    саме можна стверджувати за результатами роботи системи.
    """
    st = state.get()
    meta = getattr(st, "road_meta", {}) or {}
    from rdc.geo import provenance_report
    return {"fallback": bool(meta.get("fallback")),
            "fallback_reason": meta.get("fallback_reason"),
            "road": meta.get("road"), "city": meta.get("city"),
            "source": meta.get("source"),
            "axis_length_m": meta.get("axis_length_m"),
            "axis_length_raw_m": meta.get("axis_length_raw_m"),
            "trim": meta.get("trim"), "scale": meta.get("scale"),
            "category_note": meta.get("category_note"),
            "network": meta.get("network"),
            "transfer_note": TRANSFER_NOTE,
            "provenance": meta.get("provenance", {}),
            "report_md": provenance_report(meta) if meta.get("provenance") else ""}


# Чесний підпис демонстрації. Дефекти виміряно на знімках одного
# набору, а показано на вулиці іншої країни — і подання зобов'язане це
# називати, інакше карта виглядає зйомкою саме цієї вулиці.
TRANSFER_NOTE = (
    "Демонстраційний коридор. Дефекти виміряно на знімках UAV-PDD2023 "
    "(надирна аерозйомка, висота 30 м, Китай) і перенесено на реальну "
    "вулицю категорії II за ДБН В.2.3-4:2015 зі збереженням щільності "
    "дефектів на одиницю площі. Це демонстрація нормативного шару та "
    "мережевих критеріїв на українській дорозі, а НЕ результат зйомки "
    "цієї вулиці.")


@app.get("/api/network/detour")
def network_detour(top_k: int = Query(5, ge=1, le=50)) -> Dict[str, Any]:
    """
    Два маршрути вздовж коридору: найкоротший за відстанню і найкоротший
    з урахуванням стану покриття.

    Опір ребра зростає за класом некомпенсаторного скринінгу, тому
    маршрут обходить ділянки у стані poor, якщо обхід не надто довгий.
    Якщо дешевшого обходу немає, обидва маршрути збігаються — і це теж
    відповідь: об'їхати нічим.
    """
    st = state.get()
    segs = list(st.segments)
    if not segs or not getattr(segs[0], "geom", None):
        raise HTTPException(
            status_code=409,
            detail="Маршрут потребує реальної геометрії ділянок (rdc.geo); "
                   "на сценарному наборі він не визначений.")

    net_path = Path(os.environ.get("RDC_NETWORK_GEOJSON")
                    or "data/geo/network_stryiska.geojson")
    if not net_path.exists():
        raise HTTPException(
            status_code=409,
            detail=f"Немає вивантаження мережі: {net_path}. Спершу "
                   f"scripts/fetch_network_osm.py і scripts/run_network.py")

    from rdc.network import build_graph, route as net_route
    g = build_graph(net_path)

    smaa, _, _ = state.current_ranking(top_k=top_k)
    rows = P.ranking_rows(st, smaa, top_k=top_k)
    conditions = {str(r["segment_id"]): str(r["screen_class"]) for r in rows}

    res = net_route(g, segs[0].geom[0], segs[-1].geom[-1], segs, conditions)
    res["conditions"] = {"poor": sum(1 for v in conditions.values()
                                     if v == "poor"),
                         "fair": sum(1 for v in conditions.values()
                                     if v == "fair"),
                         "good": sum(1 for v in conditions.values()
                                     if v == "good")}
    res["graph"] = {"n_nodes": g.n_nodes, "n_edges": g.n_edges,
                    "source": g.meta.get("source")}
    return res


@app.get("/api/meta/classes")
def meta_classes() -> Dict[str, Any]:
    return {"classes": FINE_META}


# --------------------------------------------------------------------------- #
# Реєстр і картка
# --------------------------------------------------------------------------- #

@app.get("/api/segments")
def segments(top_k: int = Query(5, ge=1, le=50),
             limit: int = Query(500, ge=1, le=5000)) -> Dict[str, Any]:
    st = state.get()
    smaa, weights, route = state.current_ranking(top_k=top_k)
    rows = P.ranking_rows(st, smaa, top_k=top_k)
    cut = P.rank_cutpoint(rows)
    return {
        "weight_route": route,
        "weights": weights,
        "criteria": [c.key for c in st.criteria],
        "cutpoint_rank": cut,
        "stability": P.ranking_stability(rows),
        "cutpoint_note": (
            "Найбільший розрив у P(ранг ≤ k) — захищена межа бюджету"
            if cut is not None else
            "Чіткого розриву немає: рейтинг не дає природної межі, і "
            "подавати довільну відсічку як обґрунтовану не можна"),
        "source": st.source_desc,
        "gsd": st.gsd_summary,
        "segments": rows[:limit],
    }


@app.get("/api/segments/{segment_id}")
def segment_detail(segment_id: str,
                   top_k: int = Query(5, ge=1, le=50)) -> Dict[str, Any]:
    st = state.get()
    try:
        i = st.index_of(segment_id)
    except KeyError:
        raise HTTPException(404, f"Немає ділянки {segment_id}")

    s, c = st.segments[i], st.conditions[i]
    smaa, weights, route = state.current_ranking(top_k=top_k)
    rows = P.ranking_rows(st, smaa, top_k=top_k)
    row = next(r for r in rows if r["segment_id"] == segment_id)

    defects = [st.defects[j].to_dict()
               for j in st.defects_by_segment.get(segment_id, [])]
    defects.sort(key=lambda d: (-d["value"], -d["area_m2"]))

    return {
        "segment": {
            "segment_id": s.segment_id, "label": s.label(),
            "road_index": s.road_index, "km_from": s.km_from,
            "km_to": s.km_to, "category": s.category, "season": s.season,
            "length_m": s.length_m, "width_m": s.width_m,
            "is_synthetic": s.synthetic, "lat": s.lat, "lon": s.lon,
        },
        "condition": {
            "pavement_area_m2": c.pavement_area_m2,
            "n_defects": c.n_defects,
            "total_defect_area_m2": c.total_defect_area_m2,
            "defectiveness_pct": c.defectiveness_pct,
            "defectiveness_lo": float(st.X_lo[i, 0]),
            "defectiveness_hi": float(st.X_hi[i, 0]),
            "damage_per_1000_m2": c.damage_per_1000_m2,
            "defects_per_100m2": c.defects_per_100m2,
            "max_defect_value": c.max_defect_value,
            "exceeds_total_limit": c.exceeds_total_limit,
            "screen_class": c.screen_class,
            "repair_type": c.repair_type,
            "deadline_days": c.deadline_days,
            "urgency": c.urgency,
            "rules": list(c.rules),
        },
        "ranking": {
            "rank": row["rank"], "mean_rank": row["mean_rank"],
            "p_top_k": row["p_top_k"], "top_k": top_k,
            "confidence": row["confidence"],
            "rank_distribution": [
                float(x) for x in smaa.rank_acceptability[i]],
            "central_weights": [float(x) for x in smaa.central_weights[i]],
            "weight_route": route,
        },
        "criteria_values": {c_.key: float(st.X[i, j])
                            for j, c_ in enumerate(st.criteria)},
        "defects": defects,
    }


# --------------------------------------------------------------------------- #
# Ранжування наживо
# --------------------------------------------------------------------------- #

class RankRequest(BaseModel):
    weights: Optional[List[float]] = Field(
        None, description="Ваги в порядку criteria; нормуються автоматично")
    weight_route: Optional[str] = Field(
        None, description="entropy | CRITIC | BWM — замість явних ваг")
    v: float = Field(0.5, ge=0.0, le=1.0,
                     description="компенсаторність VIKOR")
    weight_mode: str = Field("dirichlet",
                             pattern="^(dirichlet|uniform|fixed)$")
    n_draws: int = Field(4000, ge=200, le=50000)
    top_k: int = Field(5, ge=1, le=50)
    seed: int = 42


@app.post("/api/rank")
def rank(req: RankRequest) -> Dict[str, Any]:
    """Перерахунок під довільні ваги. Нічого не зберігає — див. /rank/save."""
    st = state.get()
    w = state.resolve_weights(st, req.weights, req.weight_route)
    smaa = P.rank(st, w_point=w, v=req.v, n_draws=req.n_draws,
                  weight_mode=req.weight_mode, seed=req.seed)
    rows = P.ranking_rows(st, smaa, top_k=req.top_k)
    return {
        "weights": w,
        "criteria": [c.key for c in st.criteria],
        "v": req.v, "weight_mode": req.weight_mode, "n_draws": req.n_draws,
        "cutpoint_rank": P.rank_cutpoint(rows),
        "stability": P.ranking_stability(rows),
        "segments": rows,
    }


@app.post("/api/rank/save")
def rank_save(req: RankRequest, notes: str = "") -> Dict[str, Any]:
    """Зафіксувати прогін у БД — саме це і є «результат», який цитується."""
    if not db.healthy():
        raise HTTPException(503, "БД недоступна")
    st = state.get()
    w = state.resolve_weights(st, req.weights, req.weight_route)
    smaa = P.rank(st, w_point=w, v=req.v, n_draws=req.n_draws,
                  weight_mode=req.weight_mode, seed=req.seed)
    rows = P.ranking_rows(st, smaa, top_k=req.top_k)
    for r in rows:
        r["_i"] = st.index_of(r["segment_id"])
    crid = db.save_criticality(
        run_id=state.inference_run_id(), weight_route=(req.weight_route or "manual"),
        weights=w, criteria_keys=[c.key for c in st.criteria], v=req.v,
        weight_mode=req.weight_mode, n_draws=req.n_draws, seed=req.seed,
        rows=rows, smaa=smaa, X=st.X,
        cutpoint=P.rank_cutpoint(rows), notes=notes)
    return {"crit_run_id": crid, "n_segments": len(rows)}


@app.get("/api/weights/routes")
def weights_routes() -> Dict[str, Any]:
    """
    Три маршрути ваг і їхня узгодженість.

    Інтерпретація рахується з ЧИСЕЛ, а не декларується: низька
    узгодженість маршрутів не є конвергентною валідністю, і текст це
    прямо каже, коли так виходить.
    """
    st = state.get()
    routes = P.weight_routes(st.X)
    return {
        "criteria": [c.key for c in st.criteria],
        "routes": routes,
        "comparison_md": compare_weight_routes(
            st.labels(), st.X, st.criteria,
            {k: np.array(v) for k, v in routes.items()}),
    }


@app.get("/api/sensitivity")
def sensitivity(top_k: int = Query(5, ge=1, le=50)) -> Dict[str, Any]:
    st = state.get()
    _, w, _ = state.current_ranking(top_k=top_k)
    res = sensitivity_oat(st.labels(), st.X, st.criteria, w)
    out = []
    for r in (res if isinstance(res, list) else [res]):
        out.append({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                    for k, v in vars(r).items()})
    return {"weights": w, "results": out}


@app.get("/api/compensation")
def compensation() -> Dict[str, Any]:
    """
    Демонстрація того, що параметр v справді керує компенсаторністю,
    а не є прикрасою: та сама альтернатива з одним катастрофічним
    критерієм рухається з 1-го місця на останнє при v: 1.0 -> 0.0.
    """
    return {"demo_md": compensation_demo()}


# --------------------------------------------------------------------------- #
# Геометрія для карти
# --------------------------------------------------------------------------- #

@app.get("/api/geojson")
def geojson(top_k: int = Query(5, ge=1, le=50)) -> Dict[str, Any]:
    st = state.get()
    smaa, _, route = state.current_ranking(top_k=top_k)
    rows = P.ranking_rows(st, smaa, top_k=top_k)
    feats = []
    for r in rows:
        # Реальна вісь ділянки, якщо вона є (rdc.geo). Запасний варіант із
        # двох точок лишається тільки для сценарного набору, де геометрії
        # немає взагалі, і в такому разі це видно з таблиці походження.
        geom = r.get("geom")
        if geom and len(geom) >= 2:
            coords = [[float(x), float(y)] for x, y in geom]
        elif r["lat"] is not None and r["lon"] is not None:
            lon, lat = float(r["lon"]), float(r["lat"])
            coords = [[lon, lat], [lon + 0.0009, lat]]
        else:
            continue
        feats.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {k: v for k, v in r.items()
                           if k not in ("lat", "lon", "geom")},
        })
    st_meta = getattr(st, "road_meta", {}) or {}
    return {"type": "FeatureCollection", "weight_route": route,
            "road": {k: st_meta.get(k) for k in
                     ("road", "city", "source", "axis_length_m",
                      "n_segments", "trim", "scale")},
            "features": feats}


# --------------------------------------------------------------------------- #
# Фронтенд
# --------------------------------------------------------------------------- #
# Статика монтується ОСТАННЬОЮ: інакше '/' перехопив би маршрути /api/*.
# Фронтенд подається тим самим процесом свідомо — сторінка звертається до
# localhost, і окремий вебсервер додав би CORS-налаштування без жодної
# користі для демонстрації.
_WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "web")
if os.path.isdir(_WEB):
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=_WEB, html=True), name="web")
else:
    # Відсутність каталогу не має проявлятися як безлике 404 на '/'.
    # Саме так це й сталося при першому розгортанні: `web/` не потрапив
    # у образ, застосунок мовчки не змонтував статику, і причина була
    # невидимою з боку браузера. Тепер стан повідомляється прямо.
    @app.get("/")
    def _no_web() -> Dict[str, Any]:
        return {
            "error": "Каталог web/ недоступний, інтерфейс не змонтовано",
            "expected_path": _WEB,
            "hint": "У образі бракує `COPY web/ ./web/`; "
                    "API при цьому працює — див. /api/health",
            "api_docs": "/docs",
        }
