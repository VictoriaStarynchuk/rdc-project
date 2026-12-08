

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence

import psycopg
from psycopg.rows import dict_row

DSN = os.environ.get(
    "RDC_DSN", "postgresql://rdc:rdc@localhost:5432/rdc")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@contextmanager
def conn():
    with psycopg.connect(DSN, row_factory=dict_row) as c:
        yield c


def init_schema(schema_path: str = "db/schema.sql") -> None:
    with open(schema_path, encoding="utf-8") as f:
        sql = f.read()
    with conn() as c:
        c.execute(sql)
        c.commit()


def healthy() -> bool:
    try:
        with conn() as c:
            c.execute("SELECT 1")
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Запис
# --------------------------------------------------------------------------- #

def upsert_segments(segments: Iterable[Any]) -> int:
    rows = [(
        s.segment_id, s.road_index, s.km_from, s.km_to, s.category,
        s.length_m, s.width_m, s.season, s.aadt_proxy, s.betweenness,
        s.accident_sites, s.population_1km, s.detour_penalty, s.synthetic,
        s.lon, s.lat,
    ) for s in segments]
    if not rows:
        return 0
    with conn() as c:
        with c.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO segments (segment_id, road_index, km_from, km_to,
                    category, length_m, width_m, season, aadt_proxy,
                    betweenness, accident_sites, population_1km,
                    detour_penalty, is_synthetic, geom)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                    CASE WHEN %s IS NULL OR %s IS NULL THEN NULL
                         ELSE ST_SetSRID(ST_MakeLine(
                             ST_MakePoint(%s, %s),
                             ST_MakePoint(%s + 0.0009, %s)), 4326) END)
                ON CONFLICT (segment_id) DO UPDATE SET
                    road_index = EXCLUDED.road_index,
                    km_from = EXCLUDED.km_from, km_to = EXCLUDED.km_to,
                    category = EXCLUDED.category,
                    aadt_proxy = EXCLUDED.aadt_proxy,
                    betweenness = EXCLUDED.betweenness,
                    accident_sites = EXCLUDED.accident_sites,
                    detour_penalty = EXCLUDED.detour_penalty,
                    is_synthetic = EXCLUDED.is_synthetic,
                    geom = COALESCE(EXCLUDED.geom, segments.geom)
                """,
                [r[:14] + (r[14], r[15], r[14], r[15], r[14], r[15])
                 for r in rows])
        c.commit()
    return len(rows)


def create_inference_run(model_name: str, imgsz: int, conf: float,
                         iou: float, source_kind: str = "model",
                         model_sha: Optional[str] = None,
                         tile_px: Optional[int] = None,
                         tile_overlap: Optional[float] = None,
                         taxonomy: str = "fine5") -> str:
    rid = new_id("inf")
    with conn() as c:
        c.execute(
            """INSERT INTO inference_runs (run_id, model_name, model_sha,
                   imgsz, conf_threshold, iou_threshold, tile_px,
                   tile_overlap, taxonomy, source_kind)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (rid, model_name, model_sha, imgsz, conf, iou, tile_px,
             tile_overlap, taxonomy, source_kind))
        c.commit()
    return rid


def insert_defects(run_id: str, records: Sequence[Any]) -> int:
    rows = []
    for r in records:
        m, a = r.measurement, r.assessment
        rows.append((
            f"{run_id}:{r.defect_id}", run_id, None, r.segment_id, r.cls_name,
            None, None, None, None, None, m.px_area, None,
            m.area_m2, m.area_lo, m.area_hi, m.length_m, m.gsd_median_m,
            m.used_mask, a.exceeds_limit, a.p_exceeds, a.value,
            a.severity.value, a.rule))
    if not rows:
        return 0
    with conn() as c:
        with c.cursor() as cur:
            cur.executemany(
                """INSERT INTO defects (defect_id, run_id, image_id,
                       segment_id, cls_name, confidence, bbox_x, bbox_y,
                       bbox_w, bbox_h, px_area, source_tiles, area_m2,
                       area_lo, area_hi, length_m, gsd_m_used, used_mask,
                       exceeds_limit, p_exceeds, value, severity, rule)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                           %s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (defect_id) DO NOTHING""", rows)
        c.commit()
    return len(rows)


def insert_conditions(run_id: str, conditions: Sequence[Any],
                      lo_hi: Sequence[Sequence[float]]) -> int:
    rows = [(
        run_id, c.segment_id, c.pavement_area_m2, c.n_defects,
        c.total_defect_area_m2, c.defectiveness_pct, lo, hi,
        c.damage_per_1000_m2, c.defects_per_100m2, c.max_defect_value,
        c.mean_defect_value, c.exceeds_total_limit, c.screen_class,
        c.repair_type, c.deadline_days, c.urgency, list(c.rules),
    ) for c, (lo, hi) in zip(conditions, lo_hi)]
    with conn() as c:
        with c.cursor() as cur:
            cur.executemany(
                """INSERT INTO segment_conditions (run_id, segment_id,
                       pavement_area_m2, n_defects, total_defect_area_m2,
                       defectiveness_pct, defectiveness_lo, defectiveness_hi,
                       damage_per_1000_m2, defects_per_100m2,
                       max_defect_value, mean_defect_value,
                       exceeds_total_limit, screen_class, repair_type,
                       deadline_days, urgency, rules)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                           %s,%s,%s)
                   ON CONFLICT (run_id, segment_id) DO UPDATE SET
                       defectiveness_pct = EXCLUDED.defectiveness_pct,
                       screen_class = EXCLUDED.screen_class""", rows)
        c.commit()
    return len(rows)


def save_criticality(run_id: str, weight_route: str, weights: Sequence[float],
                     criteria_keys: Sequence[str], v: float,
                     weight_mode: str, n_draws: int, seed: int,
                     rows: Sequence[Dict[str, Any]],
                     smaa: Any, X: Any,
                     cutpoint: Optional[int] = None,
                     concentration: Optional[float] = None,
                     notes: str = "") -> str:
    crid = new_id("crit")
    with conn() as c:
        c.execute(
            """INSERT INTO criticality_runs (crit_run_id, run_id,
                   weight_route, weights, criteria_keys, v_param,
                   weight_mode, concentration, n_draws, seed, cutpoint_rank,
                   notes)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (crid, run_id, weight_route, list(map(float, weights)),
             list(criteria_keys), v, weight_mode, concentration, n_draws,
             seed, cutpoint, notes))

        idx = {sid: i for i, sid in enumerate(smaa.ids)}
        payload = []
        for r in rows:
            i = r["_i"]
            payload.append((
                crid, r["segment_id"], r["rank"], r["mean_rank"],
                _p(smaa, 1, i), _p(smaa, 3, i), _p(smaa, 5, i),
                _p(smaa, 10, i), r["confidence"],
                [float(x) for x in smaa.central_weights[i]],
                [float(x) for x in X[i]]))
        with c.cursor() as cur:
            cur.executemany(
                """INSERT INTO criticality_results (crit_run_id, segment_id,
                       point_rank, mean_rank, p_top_1, p_top_3, p_top_5,
                       p_top_10, confidence, central_weights,
                       criteria_values)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", payload)
        c.commit()
    return crid


def _p(smaa: Any, k: int, i: int) -> Optional[float]:
    arr = smaa.p_top_k.get(k)
    return float(arr[i]) if arr is not None else None


# --------------------------------------------------------------------------- #
# Читання
# --------------------------------------------------------------------------- #

def latest_crit_run() -> Optional[Dict[str, Any]]:
    with conn() as c:
        cur = c.execute("""SELECT * FROM criticality_runs
                           ORDER BY created_at DESC LIMIT 1""")
        return cur.fetchone()


def ranking(crit_run_id: Optional[str] = None,
            limit: int = 500) -> List[Dict[str, Any]]:
    with conn() as c:
        if crit_run_id is None:
            row = latest_crit_run()
            if row is None:
                return []
            crit_run_id = row["crit_run_id"]
        cur = c.execute(
            """SELECT r.*, s.road_index, s.km_from, s.km_to, s.category,
                      s.season, s.is_synthetic,
                      ST_AsGeoJSON(s.geom) AS geojson,
                      c.defectiveness_pct, c.defectiveness_lo,
                      c.defectiveness_hi, c.screen_class, c.repair_type,
                      c.deadline_days, c.urgency, c.n_defects,
                      c.exceeds_total_limit
               FROM criticality_results r
               JOIN criticality_runs cr ON cr.crit_run_id = r.crit_run_id
               JOIN segments s ON s.segment_id = r.segment_id
               LEFT JOIN segment_conditions c
                      ON c.segment_id = r.segment_id AND c.run_id = cr.run_id
               WHERE r.crit_run_id = %s
               ORDER BY r.point_rank
               LIMIT %s""", (crit_run_id, limit))
        return list(cur.fetchall())


def segment_detail(segment_id: str,
                   crit_run_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    with conn() as c:
        if crit_run_id is None:
            row = latest_crit_run()
            if row is None:
                return None
            crit_run_id, run_id = row["crit_run_id"], row["run_id"]
        else:
            cur = c.execute("""SELECT run_id FROM criticality_runs
                               WHERE crit_run_id = %s""", (crit_run_id,))
            r = cur.fetchone()
            if r is None:
                return None
            run_id = r["run_id"]

        cur = c.execute(
            """SELECT s.*, ST_AsGeoJSON(s.geom) AS geojson,
                      c.*, r.point_rank, r.mean_rank, r.p_top_5,
                      r.confidence, r.central_weights, r.criteria_values
               FROM segments s
               LEFT JOIN segment_conditions c
                      ON c.segment_id = s.segment_id AND c.run_id = %s
               LEFT JOIN criticality_results r
                      ON r.segment_id = s.segment_id AND r.crit_run_id = %s
               WHERE s.segment_id = %s""",
            (run_id, crit_run_id, segment_id))
        seg = cur.fetchone()
        if seg is None:
            return None

        cur = c.execute(
            """SELECT * FROM defects
               WHERE segment_id = %s AND run_id = %s
               ORDER BY value DESC, area_m2 DESC""", (segment_id, run_id))
        seg["defects"] = list(cur.fetchall())
        return seg


def counts() -> Dict[str, int]:
    out: Dict[str, int] = {}
    with conn() as c:
        for t in ("segments", "defects", "inference_runs",
                  "criticality_runs", "criticality_results"):
            cur = c.execute(f"SELECT count(*) AS n FROM {t}")
            out[t] = int(cur.fetchone()["n"])
    return out
