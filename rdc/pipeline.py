

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .criticality import (DEFAULT_CRITERIA, Criterion, SmaaResult,
                          monte_carlo_ranking, sensitivity_oat, vikor,
                          to_benefit, weights_bwm, weights_critic,
                          weights_entropy)
from .measure import Measurement, measure_detection, prior_for
from .normative import DefectAssessment, SegmentCondition, assess_defect, assess_segment
from .scenarios import Segment, assign_defects_round_robin, synthetic
from .taxonomy import FINE_META

# Порядок стовпців матриці критеріїв. Мусить збігатися з DEFAULT_CRITERIA —
# перевіряється в build_state, бо мовчазне розходження тут зіпсувало б усі
# ваги, не викликавши жодної помилки.
CRITERION_ORDER = ("condition", "urgency", "exposure", "importance",
                   "accidents", "detour")


@dataclass
class DefectRecord:
    """Один дефект наскрізно: піксельний вхід, метрика, нормативна оцінка."""
    defect_id: str
    segment_id: str
    cls_name: str
    px_area: float
    measurement: Measurement
    assessment: DefectAssessment

    def to_dict(self) -> Dict[str, object]:
        m, a = self.measurement, self.assessment
        return {
            "defect_id": self.defect_id,
            "segment_id": self.segment_id,
            "class": self.cls_name,
            "class_ua": FINE_META.get(self.cls_name, {}).get("ua",
                                                             self.cls_name),
            "px_area": round(m.px_area, 1),
            "gsd_m": round(m.gsd_median_m, 5),
            "gsd_source": m.source,
            "area_m2": round(m.area_m2, 4),
            "area_lo": round(m.area_lo, 4),
            "area_hi": round(m.area_hi, 4),
            "rel_width": round(m.rel_width(), 3),
            "exceeds_limit": a.exceeds_limit,
            "p_exceeds": round(a.p_exceeds, 3),
            "value": round(a.value, 3),
            "severity": a.severity.value,
            "rule": a.rule,
        }


@dataclass
class PipelineState:
    """Усе, що потрібно і для звіту, і для API."""
    segments: List[Segment]
    conditions: List[SegmentCondition]
    defects: List[DefectRecord]
    criteria: List[Criterion]
    X: np.ndarray
    X_lo: np.ndarray
    X_hi: np.ndarray
    gsd_summary: str
    source_desc: str
    defects_by_segment: Dict[str, List[int]] = field(default_factory=dict)

    def labels(self) -> List[str]:
        return [s.label() for s in self.segments]

    def index_of(self, segment_id: str) -> int:
        for i, s in enumerate(self.segments):
            if s.segment_id == segment_id:
                return i
        raise KeyError(segment_id)


def build_state(
    raw_defects: Sequence[Tuple[str, float]],
    n_segments: int = 50,
    seed: int = 42,
    gsd_source: str = "uavpdd2023",
    source_desc: str = "",
    n_mc: int = 4000,
    segments: Optional[Sequence[Segment]] = None,
) -> PipelineState:
    """
    Прогнати ланцюг L1 -> L3 і зібрати матрицю критеріїв для L4.

    raw_defects: [(клас, площа в пікселях)] — вихід детектора або розмітки.
        Модуль свідомо не знає, звідки вони: це і дозволяє демонструвати
        систему до появи ваг і не переписувати нічого після.
    """
    if [c.key for c in DEFAULT_CRITERIA] != list(CRITERION_ORDER):
        raise RuntimeError(
            "Порядок критеріїв у DEFAULT_CRITERIA розійшовся з "
            "CRITERION_ORDER — матриця і ваги вказували б на різні речі")

    rng = np.random.default_rng(seed)
    prior = prior_for(gsd_source)

    # ------------------------------------------------------------- L1 --- #
    measured: List[Measurement] = [
        measure_detection(
            px_area=area, px_length=0.0, cls_name=cls,
            geometry=FINE_META.get(cls, {}).get("geometry", "area"),
            prior=prior, used_mask=False, n_mc=n_mc, rng=rng)
        for cls, area in raw_defects
    ]

    # ------------------------------------------------------------- L2 --- #
    assessed = [assess_defect(m.cls_name, m.area_m2, m.area_lo, m.area_hi)
                for m in measured]

    # ------------------------------------------------------------- L3 --- #
    segs = list(segments) if segments is not None else synthetic(n_segments,
                                                                 seed=seed)
    mapping = assign_defects_round_robin(len(segs), range(len(assessed)),
                                         seed=seed)

    conditions = [
        assess_segment(s.segment_id, s.category, s.season, s.length_m,
                       s.width_m, [assessed[i] for i in mapping[k]])
        for k, s in enumerate(segs)
    ]

    records: List[DefectRecord] = []
    by_segment: Dict[str, List[int]] = {}
    for k, s in enumerate(segs):
        idxs: List[int] = []
        for j in mapping[k]:
            idxs.append(len(records))
            records.append(DefectRecord(
                defect_id=f"D{j:05d}", segment_id=s.segment_id,
                cls_name=measured[j].cls_name, px_area=measured[j].px_area,
                measurement=measured[j], assessment=assessed[j]))
        by_segment[s.segment_id] = idxs

    # ------------------------------------------------------------- L4 --- #
    X = np.array([[
        c.defectiveness_pct,
        c.urgency,
        s.aadt_proxy,
        s.betweenness,
        float(s.accident_sites),
        s.detour_penalty,
    ] for s, c in zip(segs, conditions)], dtype=float)

    # Інтервали лише для стану покриття: він єдиний походить з ВИМІРЮВАННЯ.
    # GIS-ознаки в сценарному наборі задані точно, і це треба заявляти
    # прямо, а не робити вигляд, що невизначеність оцінена скрізь.
    X_lo, X_hi = X.copy(), X.copy()
    for i, s in enumerate(segs):
        defs = [assessed[j] for j in mapping[i]]
        area = max(1e-9, s.length_m * s.width_m)
        X_lo[i, 0] = 100.0 * sum(d.area_lo for d in defs) / area
        X_hi[i, 0] = 100.0 * sum(d.area_hi for d in defs) / area

    return PipelineState(
        segments=segs, conditions=conditions, defects=records,
        criteria=list(DEFAULT_CRITERIA), X=X, X_lo=X_lo, X_hi=X_hi,
        gsd_summary=prior.summary(),
        source_desc=source_desc or "не вказано",
        defects_by_segment=by_segment)


# --------------------------------------------------------------------------- #
# Ваги
# --------------------------------------------------------------------------- #

def weight_routes(X: np.ndarray,
                  bwm_elicitation: Optional[Dict[str, object]] = None
                  ) -> Dict[str, List[float]]:
    """
    Три незалежні маршрути ваг. BWM — від експертів; поки їх немає,
    використовується демонстраційна елісітація, і вона ПОМІЧЕНА як демо,
    щоб її не можна було випадково подати як експертну.
    """
    routes: Dict[str, List[float]] = {
        "entropy": list(map(float, weights_entropy(X))),
        "CRITIC": list(map(float, weights_critic(X))),
    }
    e = bwm_elicitation or {
        "best": 1, "worst": 5,
        "best_to_others": [2, 1, 3, 4, 3, 6],
        "others_to_worst": [3, 6, 2, 2, 3, 1],
    }
    res = weights_bwm(best=int(e["best"]), worst=int(e["worst"]),
                      best_to_others=list(e["best_to_others"]),
                      others_to_worst=list(e["others_to_worst"]))
    if res.feasible:
        key = "BWM" if bwm_elicitation else "BWM (демо)"
        routes[key] = list(map(float, res.weights))
    return routes


def rank(state: PipelineState,
         w_point: Optional[Sequence[float]] = None,
         v: float = 0.5,
         n_draws: int = 8000,
         weight_mode: str = "dirichlet",
         seed: int = 42) -> SmaaResult:
    """Чиста обгортка: жодних власних рішень, лише передача матриці."""
    return monte_carlo_ranking(
        state.labels(), state.X, state.criteria, w_point=w_point,
        X_lo=state.X_lo, X_hi=state.X_hi, n_draws=n_draws,
        weight_mode=weight_mode, v=v, seed=seed)


def ranking_rows(state: PipelineState, smaa: SmaaResult,
                 top_k: int = 5) -> List[Dict[str, object]]:
    """Рейтинг у вигляді, придатному і для API, і для CSV."""
    p = smaa.p_top_k.get(top_k)
    order = np.argsort(smaa.point_rank)
    rows: List[Dict[str, object]] = []
    for i in order:
        s, c = state.segments[i], state.conditions[i]
        rows.append({
            "segment_id": s.segment_id,
            "label": s.label(),
            "road_index": s.road_index,
            "km_from": s.km_from, "km_to": s.km_to,
            "category": s.category, "season": s.season,
            "lat": s.lat, "lon": s.lon,
            "geom": getattr(s, "geom", None),
            "length_m": s.length_m, "width_m": s.width_m,
            "osm_lanes": getattr(s, "osm_lanes", None),
            "osm_maxspeed": getattr(s, "osm_maxspeed", None),
            "osm_surface": getattr(s, "osm_surface", None),
            "rank": int(smaa.point_rank[i]),
            "mean_rank": float(smaa.mean_rank[i]),
            "p_top_k": (float(p[i]) if p is not None else None),
            "top_k": top_k,
            "confidence": float(smaa.confidence[i]),
            "defectiveness_pct": c.defectiveness_pct,
            "urgency": c.urgency,
            "deadline_days": c.deadline_days,
            "screen_class": c.screen_class,
            "repair_type": c.repair_type,
            "n_defects": c.n_defects,
            "exceeds_total_limit": c.exceeds_total_limit,
        })
    return rows


def rank_cutpoint(rows: Sequence[Dict[str, object]],
                  min_drop: float = 0.25) -> Optional[int]:
    """
    Знайти найбільший розрив у P(rank <= k) — місце, де рейтинг сам
    підказує межу бюджету.

    ВАЖЛИВО: розрив шукається у P, ВІДСОРТОВАНИХ за спаданням, а не в
    порядку точкових рангів. Причина не косметична: точковий ранг — це
    один детермінований розіграш VIKOR при одних вагах, а P(rank <= k) —
    зведення по тисячах розіграшів ваг і похибки вимірювання. Ці два
    порядки збігаються не завжди (при v = 0 розходяться помітно), і
    сканування різниць у немонотонному ряді дало б випадкове число.

    Межа бюджету має спиратися на РОБАСТНУ величину, тобто на ймовірність.

    Повертає позицію у списку (1-базовану), ПІСЛЯ якої стається обрив, або
    None, якщо розриву більшого за `min_drop` немає. Саме None, а не
    вигаданий номер: відсутність чіткої межі — теж результат, і подавати
    її як межу було б підгонкою.
    """
    vals = [r.get("p_top_k") for r in rows]
    if any(v is None for v in vals) or len(vals) < 2:
        return None
    ps = sorted((float(v) for v in vals), reverse=True)
    best_i, best_d = None, 0.0
    for i in range(len(ps) - 1):
        d = ps[i] - ps[i + 1]
        if d > best_d:
            best_i, best_d = i, d
    if best_i is None or best_d < min_drop:
        return None
    return best_i + 1


def ranking_stability(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """
    Наскільки точковий рейтинг узгоджений із ймовірнісним.

    Якщо порядок за точковими вагами і порядок за P(rank <= k) сильно
    розходяться, точковий рейтинг НЕ є стійким висновком, і подавати його
    як відповідь не можна — треба показувати розподіл. Це рівно та
    ситуація, заради виявлення якої і рахується Монте-Карло.
    """
    vals = [r.get("p_top_k") for r in rows]
    if any(v is None for v in vals) or len(vals) < 3:
        return {"tau": None, "verdict": "недостатньо даних"}

    pr = np.array([float(r["rank"]) for r in rows])
    pp = np.argsort(np.argsort(-np.array([float(v) for v in vals]))) + 1.0

    try:
        from scipy.stats import kendalltau
        tau = float(kendalltau(pr, pp).statistic)
    except Exception:                      # scipy може бути відсутня
        n = len(pr)
        con = dis = 0
        for i in range(n):
            for j in range(i + 1, n):
                s = np.sign(pr[i] - pr[j]) * np.sign(pp[i] - pp[j])
                con += s > 0
                dis += s < 0
        tau = (con - dis) / max(1, con + dis)

    top5_point = {r["segment_id"] for r in rows[:5]}
    order_p = sorted(rows, key=lambda r: -float(r["p_top_k"]))
    top5_prob = {r["segment_id"] for r in order_p[:5]}
    overlap = len(top5_point & top5_prob)

    if tau >= 0.9 and overlap >= 4:
        v = ("Точковий рейтинг стійкий: порядок за вагами і за ймовірністю "
             "практично збігаються.")
    elif tau >= 0.7:
        v = ("Помірне розходження: верх списку стійкий, середина рухається. "
             "Для рішень спиратися на P(ранг ≤ k), не на номер.")
    else:
        v = ("Точковий рейтинг НЕ стійкий: порядок за вагами істотно "
             "відрізняється від порядку за ймовірністю. Подавати номер "
             "рангу як відповідь у цьому режимі не можна.")
    return {"tau": round(tau, 3), "top5_overlap": overlap, "verdict": v}
