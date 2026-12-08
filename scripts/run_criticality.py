#!/usr/bin/env python3


from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rdc import scenarios
from rdc.criticality import (DEFAULT_CRITERIA, compare_weight_routes,
                             compensation_demo, criteria_table,
                             monte_carlo_ranking, sensitivity_oat, to_benefit,
                             vikor, weights_bwm, weights_critic,
                             weights_entropy)
from rdc.measure import measure_detection, prior_for
from rdc.normative import (TOTAL_DAMAGE_LIMIT, assess_defect, assess_segment,
                           normative_report)
from rdc.taxonomy import FINE_META


def collect_defect_areas(weights: Optional[str], dataset: Path, split: str,
                         device: str, imgsz: int, conf: float,
                         limit: Optional[int]) -> Tuple[List[Tuple[str, float]], str]:
    """
    Піксельні площі дефектів: з моделі, якщо дано ваги, інакше з розмітки.

    Повертає [(клас, площа_px)] і опис джерела.
    """
    from PIL import Image

    img_dir = dataset / split / "images"
    lbl_dir = dataset / split / "labels"
    if not img_dir.exists():
        return [], "немає даних"

    names = [c for c in FINE_META]
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]

    out: List[Tuple[str, float]] = []

    if weights:
        from ultralytics import YOLO
        from rdc.predict import predict_tiled
        model = YOLO(weights)
        mnames = dict(model.names)
        for p in paths:
            for d in predict_tiled(model, p, imgsz=imgsz, conf=conf,
                                   device=device):
                out.append((mnames.get(d.cls, str(d.cls)), d.bbox_area_px()))
        return out, f"детекції моделі `{Path(weights).name}` ({split})"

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
            c = int(float(f[0]))
            bw, bh = float(f[3]) * W, float(f[4]) * H
            out.append((names[c] if 0 <= c < len(names) else str(c), bw * bh))
    return out, f"розмітка (ground truth, {split}) — модель не використана"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None,
                    help="ваги моделі; без них беруться площі з розмітки")
    ap.add_argument("--dataset", default="data/processed/fine5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-segments", type=int, default=50)
    ap.add_argument("--draws", type=int, default=8000)
    ap.add_argument("--v", type=float, default=0.5,
                    help="параметр компенсаторності VIKOR")
    ap.add_argument("--gsd-source", default="uavpdd2023",
                    help="джерело апріору GSD (rdc.measure.GSD_PRIORS)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    Path("reports").mkdir(exist_ok=True)

    # ---------------------------------------------------------------- L1 --- #
    raw, src_desc = collect_defect_areas(
        a.weights, Path(a.dataset), a.split, a.device, a.imgsz, a.conf,
        a.limit)
    if not raw:
        print(f"Немає дефектів у {a.dataset}/{a.split}. "
              f"Спершу: make fixtures && make prepare")
        sys.exit(1)
    print(f"L1: {len(raw)} дефектів, джерело — {src_desc}")

    prior = prior_for(a.gsd_source)
    measured = [
        measure_detection(px_area=area, px_length=0.0, cls_name=cls,
                          geometry=FINE_META.get(cls, {}).get("geometry",
                                                              "area"),
                          prior=prior, used_mask=False, n_mc=4000, rng=rng)
        for cls, area in raw
    ]
    print(f"    GSD: {prior.summary()}")

    # ---------------------------------------------------------------- L2 --- #
    assessed = [assess_defect(m.cls_name, m.area_m2, m.area_lo, m.area_hi)
                for m in measured]
    n_exceed = sum(1 for d in assessed if d.exceeds_limit)
    print(f"L2: перевищують нормативну межу 0.03 м²: {n_exceed}/{len(assessed)}")

    # ---------------------------------------------------------------- L3 --- #
    segs = scenarios.synthetic(a.n_segments, seed=a.seed)
    mapping = scenarios.assign_defects_round_robin(
        len(segs), range(len(assessed)), seed=a.seed)
    conditions = [
        assess_segment(s.segment_id, s.category, s.season, s.length_m,
                       s.width_m, [assessed[i] for i in mapping[k]])
        for k, s in enumerate(segs)
    ]
    from collections import Counter
    screens = Counter(c.screen_class for c in conditions)
    repairs = Counter(c.repair_type for c in conditions)
    print(f"L3: скринінг {dict(screens)}; тип ремонту {dict(repairs)}")

    # ---------------------------------------------------------------- L4 --- #
    crit = list(DEFAULT_CRITERIA)
    X = np.array([[
        c.defectiveness_pct,
        c.urgency,
        s.aadt_proxy,
        s.betweenness,
        float(s.accident_sites),
        s.detour_penalty,
    ] for s, c in zip(segs, conditions)], dtype=float)

    # інтервали невизначеності: лише для стану (він з вимірювань).
    # GIS-ознаки в сценарному наборі задані точно — і це треба заявити.
    X_lo, X_hi = X.copy(), X.copy()
    for i, (s, c) in enumerate(zip(segs, conditions)):
        defs = [assessed[j] for j in mapping[i]]
        area = max(1e-9, s.length_m * s.width_m)
        X_lo[i, 0] = 100.0 * sum(d.area_lo for d in defs) / area
        X_hi[i, 0] = 100.0 * sum(d.area_hi for d in defs) / area

    routes: Dict[str, np.ndarray] = {
        "entropy": weights_entropy(X),
        "CRITIC": weights_critic(X),
    }
    # BWM: демонстраційна елісітація. У роботі — від реальних експертів.
    bwm = weights_bwm(
        best=1,        # терміновість — найважливіша (нормативний строк)
        worst=5,       # наявність об'їзду — найменш важлива
        best_to_others=[2, 1, 3, 4, 3, 6],
        others_to_worst=[3, 6, 2, 2, 3, 1],
    )
    if bwm.feasible:
        routes["BWM (демо)"] = bwm.weights

    w_main = routes.get("BWM (демо)", routes["entropy"])
    smaa = monte_carlo_ranking(
        [s.label() for s in segs], X, crit, w_point=w_main,
        X_lo=X_lo, X_hi=X_hi, n_draws=a.draws,
        weight_mode="dirichlet", v=a.v, seed=a.seed)
    smaa_u = monte_carlo_ranking(
        [s.label() for s in segs], X, crit, w_point=w_main,
        X_lo=X_lo, X_hi=X_hi, n_draws=a.draws,
        weight_mode="uniform", v=a.v, seed=a.seed)
    point = vikor(to_benefit(X, crit), w_main, v=a.v)
    sens = sensitivity_oat([s.label() for s in segs], X, crit, w_main, v=a.v)
    print(f"L4: ранжовано {len(segs)} ділянок, {a.draws} розіграшів")

    # ------------------------------------------------------------- звіт --- #
    out: List[str] = [
        "# Критичність пошкоджень: наскрізний прогін L1–L4", "",
        f"- дефектів: **{len(assessed)}**, джерело — {src_desc}",
        f"- ділянок: **{len(segs)}** по {segs[0].length_m:.0f} м",
        f"- розіграшів Монте-Карло: **{a.draws}**, VIKOR v = {a.v}",
        f"- апріор GSD: {prior.summary()}", "",
    ]
    if any(s.synthetic for s in segs):
        out += ["> ⚠ **Сценарний набір ділянок синтетичний.** Геометрія, "
                "категорії та GIS-ознаки згенеровані, а не взяті з відкритих "
                "даних. Реальні джерела перелічені в "
                "`rdc.scenarios.OPEN_DATA_SOURCES`. Числа нижче демонструють "
                "працездатність методу, а не стан реальної мережі.", ""]

    out += [criteria_table(crit), "", "## Шар L2 — нормативна тяжкість", "",
            f"- перевищують межу 0.03 м² (ДСТУ 3587): **{n_exceed}** з "
            f"{len(assessed)}",
            f"- частка з проміжною ймовірністю перевищення (0 < p < 1): "
            f"**{sum(1 for d in assessed if 0 < d.p_exceeds < 1)}** — для них "
            f"звітується P(перевищення), а не «так/ні»", "",
            "## Шар L3 — стан ділянок", "",
            "| Клас скринінгу | Ділянок |", "|---|---|"]
    for k in ("good", "fair", "poor"):
        out.append(f"| {k} | {screens.get(k, 0)} |")
    out += ["", "| Тип ремонту | Ділянок |", "|---|---|"]
    for k in ("none", "current", "capital"):
        out.append(f"| {k} | {repairs.get(k, 0)} |")
    out += ["", "Скринінг — некомпенсаторне правило «2 з 3» на ТРЬОХ "
            "незалежних показниках (протяжність, найгірший одиничний дефект, "
            "щільність) у стилі 23 CFR 490.313(c); тип ремонту — пороги "
            "ДСТУ 8747/9196.", "",
            "> Розбіжність між `screen_class` і `repair_type` — не помилка. "
            "ДСТУ 3587 задає межі ЕКСПЛУАТАЦІЙНОЇ ВІДПОВІДНОСТІ (дуже щільні: "
            "0.3 м²/1000 м² для кат. Ia — це 0.03% площі), а ДСТУ 8747/9196 — "
            "пороги ПРИЗНАЧЕННЯ РЕМОНТУ (від 20% дефектності). Ділянка може "
            "бути невідповідною за першим задовго до того, як за другим їй "
            "призначається поточний ремонт. Це два різні рішення — утримання "
            "і капітальне планування — і подаються вони окремо. Детальніше: "
            "`reports/normative.md`.", ""]

    out += [compare_weight_routes([s.label() for s in segs], X, crit, routes,
                                  v=a.v), ""]
    if bwm.feasible:
        out += [f"BWM: ξ\\* = **{bwm.xi:.4f}** "
                f"({'узгоджено' if bwm.is_consistent() else 'НЕУЗГОДЖЕНО'}), "
                f"потрібно 2n−3 = {2*len(crit)-3} порівнянь замість "
                f"n(n−1)/2 = {len(crit)*(len(crit)-1)//2} в AHP.", "",
                "⚠ Порівняння тут демонстраційні. У роботі — від реальних "
                "експертів (мінімум 3, цільово 5).", ""]

    out += ["## Рейтинг критичності з розподілом рангів", "",
            "Ваги розігруються навколо точкових (Dirichlet), значення "
            "стану — з інтервалів вимірювання. Це і є цільове твердження "
            "роботи: ранг подається як імовірність, а не як одне число.", "",
            smaa.top_k_table(5, limit=15), "",
            "### Той самий рейтинг при ПОВНІЙ невизначеності ваг (SMAA)", "",
            "Ваги рівномірні по симплексу — тобто не задаються взагалі. "
            "Формально найсильніша відповідь на питання «звідки ваги».", "",
            smaa_u.top_k_table(5, limit=15), ""]

    k = 5
    stable = int(np.sum(smaa_u.p_top_k[k] >= 0.90))
    out += [f"Ділянок, що потрапляють у топ-{k} з імовірністю ≥ 0.90 навіть "
            f"при повній невизначеності ваг: **{stable}**.", "",
            "## Аналіз чутливості (OAT)", "",
            "| Критерій | Мін. відносна зміна ваги, що змінює лідера | "
            "Напрямок | Новий лідер |", "|---|---|---|---|"]
    for s2 in sens:
        mc = ("—" if s2.min_rel_change is None
              else f"{s2.min_rel_change*100:.0f} %")
        out.append(f"| `{s2.criterion}` | {mc} | {s2.direction} | "
                   f"{s2.new_leader or '—'} |")
    crit_c = sens[0]
    out += ["", f"**Критичний критерій — `{crit_c.criterion}`**: його вагу "
            f"треба обґрунтовувати найретельніше, бо зміна на "
            f"{(crit_c.min_rel_change or 0)*100:.0f} % змінює лідера "
            f"рейтингу." if crit_c.min_rel_change is not None else
            "", "", compensation_demo(), "",
            scenarios.report(segs), "", "---", "",
            "## Чому це не довільна сума коефіцієнтів", "",
            "1. Точки зламу функцій цінності — на нормативних межах "
            "(ДСТУ 3587), а не обрані мною.",
            "2. Терміновість — обернена до СТАТУТНОГО строку усунення.",
            "3. Агрегація в стан ділянки — за обов'язковим Додатком Е "
            "ДСТУ 8954:2019.",
            "4. Перед неперервним скорингом — некомпенсаторний скринінг "
            "(прецедент 23 CFR 490.313(c)).",
            "5. Ваги отримані ТРЬОМА незалежними маршрутами, і їхня "
            "узгодженість виміряна (Kendall τ вище).",
            "6. Результат — розподіл рангів під спільною невизначеністю "
            "вимірювання і ваг, а не один крихкий рейтинг.", ""]

    Path("reports/criticality.md").write_text("\n".join(out))
    scenarios.save(segs, Path("reports/segments.json"))
    Path("reports/normative.md").write_text(normative_report())

    order = np.argsort(point.rank)
    with open("reports/criticality_ranking.csv", "w", newline="",
              encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["rank", "segment_id", "label", "category", "season",
                     "defectiveness_pct", "urgency", "screen", "repair_type",
                     "score", "mean_rank", "p_top5_dirichlet",
                     "p_top5_uniform"])
        for i in order:
            s, c = segs[i], conditions[i]
            wr.writerow([point.rank[i], s.segment_id, s.label(), s.category,
                         s.season, f"{c.defectiveness_pct:.3f}",
                         f"{c.urgency:.3f}", c.screen_class, c.repair_type,
                         f"{point.score[i]:.4f}", f"{smaa.mean_rank[i]:.2f}",
                         f"{smaa.p_top_k[5][i]:.3f}",
                         f"{smaa_u.p_top_k[5][i]:.3f}"])

    print("\nЗаписано:")
    for p in ("reports/criticality.md", "reports/normative.md",
              "reports/segments.json", "reports/criticality_ranking.csv"):
        print(f"  {p}")


if __name__ == "__main__":
    main()
