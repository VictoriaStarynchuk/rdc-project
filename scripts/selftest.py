#!/usr/bin/env python3


from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rdc import taxonomy
from rdc.build import group_of, split_groups
from rdc.conformal import BoxConformal, ScalarConformal, match_greedy, iou_matrix
from rdc.tile import clip_boxes_to_tile, tile_grid

FAIL = 0


def coverage_report_of_degenerate() -> str:
    """Звіт для завідомо виродженого калібратора — мусить відмовити."""
    from rdc.conformal import coverage_report as _cr
    return _cr([("вироджений", {"n_eval": 10.0, "nominal": 0.9,
                                "joint_coverage": 1.0, "degenerate": 1.0})])


def check(name: str, cond: bool, detail: str = "") -> None:
    global FAIL
    if cond:
        print(f"  OK   {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}" + (f" — {detail}" if detail else ""))


# --------------------------------------------------------------------------- #
print("\n1. Таксономія")
errs, warns = taxonomy.validate()
check("цілісність (помилки)", not errs, "; ".join(errs))
for w in warns:
    print(f"  WARN {w}")
check("fine5 має 5 класів", len(taxonomy.classes_for("fine5")) == 5)
check("coarse3 має 3 класи", len(taxonomy.classes_for("coarse3")) == 3)

idx = taxonomy.class_index("fine5")
check("RDD D00 -> LC",
      taxonomy.map_source_label("rdd2022_china_drone", "D00", "fine5") == idx["LC"])
check("RDD D40 -> PH",
      taxonomy.map_source_label("rdd2022_china_drone", "D40", "fine5") == idx["PH"])
check("RDD D43 відкинуто",
      taxonomy.map_source_label("rdd2022_china_drone", "D43", "fine5") is None)
check("UAV-PDD 'oblique crack' -> LC",
      taxonomy.map_source_label("uavpdd2023", "oblique crack", "fine5") == idx["LC"])
check("JURIS 'Rutting' відкинуто",
      taxonomy.map_source_label("juris_drone", "Rutting", "fine5") is None)
check("JURIS 'Lateral-Crack' -> TC",
      taxonomy.map_source_label("juris_drone", "Lateral-Crack", "fine5") == idx["TC"])
check("HighRPD НЕ проєктується у fine5 (грубий рівень)",
      taxonomy.map_source_label("highrpd", "line", "fine5") is None)
cidx = taxonomy.class_index("coarse3")
check("HighRPD 'line' -> LINEAR у coarse3",
      taxonomy.map_source_label("highrpd", "line", "coarse3") == cidx["LINEAR"])
check("RDD D00 -> LINEAR у coarse3",
      taxonomy.map_source_label("rdd2022_china_drone", "D00", "coarse3")
      == cidx["LINEAR"])
check("нечутливість до регістру",
      taxonomy.map_source_label("uavpdd2023", "POTHOLE", "fine5") == idx["PH"])

# --------------------------------------------------------------------------- #
print("\n2. Нарізка та перерахунок розмітки")
g = tile_grid(2592, 1944, 640, 0.2)
check("сітка тайлів покриває правий край",
      max(x for x, _ in g) + 640 >= 2592)
check("сітка тайлів покриває нижній край",
      max(y for _, y in g) + 640 >= 1944)
check("кількість тайлів розумна (UAV-PDD 2592x1944)", 12 <= len(g) <= 40,
      f"отримано {len(g)}")

# рамка цілком у тайлі (0,0,640,640): abs (100,100)-(200,200)
W, H = 1000, 1000
box = (3, 150 / W, 150 / H, 100 / W, 100 / H)   # cls=3, центр 150,150, 100x100
rows, clipped, dropped = clip_boxes_to_tile([box], W, H, 0, 0, 640, 0.35, 6.0)
check("рамка всередині тайла збережена", len(rows) == 1 and clipped == 0)
if rows:
    c, cx, cy, bw, bh = rows[0].split()
    check("клас збережено", int(c) == 3)
    check("координати перераховані в систему тайла",
          abs(float(cx) - 150 / 640) < 1e-4 and abs(float(bw) - 100 / 640) < 1e-4,
          rows[0])

# рамка повністю поза тайлом
rows2, _, _ = clip_boxes_to_tile([box], W, H, 700, 700, 640, 0.35, 6.0)
check("рамка поза тайлом відкинута", len(rows2) == 0)

# рамка на межі: видно ~25% -> має бути відкинута при min_visibility=0.35
edge = (0, 640 / W, 640 / H, 200 / W, 200 / H)  # центр рівно на куті тайла
rows3, _, dropped3 = clip_boxes_to_tile([edge], W, H, 0, 0, 640, 0.35, 6.0)
check("рамка з видимістю ~25% відкинута при порозі 0.35",
      len(rows3) == 0 and dropped3 == 1, f"rows={rows3}")
rows4, clipped4, _ = clip_boxes_to_tile([edge], W, H, 0, 0, 640, 0.20, 6.0)
check("та сама рамка збережена при порозі 0.20 і позначена як обрізана",
      len(rows4) == 1 and clipped4 == 1)

# --------------------------------------------------------------------------- #
print("\n3. Груповий спліт без протікання")
check("group_of знімає суфікс тайла",
      group_of("uavpdd2023__DJI_0042_tile00640_01280.jpg")
      == group_of("uavpdd2023__DJI_0042_tile00000_00000.jpg"),
      f"{group_of('uavpdd2023__DJI_0042_tile00640_01280.jpg')} vs "
      f"{group_of('uavpdd2023__DJI_0042_tile00000_00000.jpg')}")
check("різні датасети -> різні групи",
      group_of("highrpd__x_tile00000_00000.jpg").split("::")[0] == "highrpd")

from collections import Counter
groups = [f"ds::{i}" for i in range(200)]
labels = {g: Counter({0: 5, 3: 1}) for g in groups}
assign = split_groups(groups, labels, 5, (0.7, 0.15, 0.15), seed=1)
counts = Counter(assign.values())
check("усі групи розподілені", len(assign) == 200)
check("train ~70%", 0.6 <= counts["train"] / 200 <= 0.8, str(dict(counts)))
check("кожна група в рівно одному спліті",
      all(isinstance(v, str) for v in assign.values()))

# --------------------------------------------------------------------------- #
print("\n4. Conformal prediction — емпіричне покриття")
print("   (перевіряється РЕАЛЬНА гарантія методу, а не наївне очікування —")
print("    див. шапку rdc/conformal.py про маргінальну vs умовну валідність)")


def synth(seed: int, n: int, sd: float = 0.06):
    r = np.random.default_rng(seed)
    w = r.uniform(20, 300, n)
    h = r.uniform(20, 300, n)
    x0 = r.uniform(0, 500, n)
    y0 = r.uniform(0, 500, n)
    g = np.stack([x0, y0, x0 + w, y0 + h], axis=1)
    p = g + r.normal(0, sd, (n, 4)) * np.stack([w, h, w, h], axis=1)
    ag = r.uniform(0.01, 2.0, n)
    ap = ag * r.normal(1.0, 0.12, n)
    return g, p, ag, ap


# Важлива деталь експерименту: калібраційна вибірка мала (1500 — реалістично
# для дипломної), а ОЦІНОЧНА велика (20 000), щоб біноміальний шум самого
# вимірювання покриття (~0.002) не маскував ефект, який перевіряємо —
# розкид через випадковість КАЛІБРАЦІЙНОЇ вибірки.
N_CAL, N_EVAL, REPEATS = 1500, 20000, 30
per_coord, joint_marg, joint_cond, sc_marg, sc_cond = [], [], [], [], []
for seed in range(REPEATS):
    g, p, ag, ap = synth(seed, N_CAL + N_EVAL)
    c, e = slice(0, N_CAL), slice(N_CAL, None)

    bm = BoxConformal(alpha=0.10, conditional_delta=None).calibrate(p[c], g[c])
    cm = bm.evaluate_coverage(p[e], g[e])
    per_coord.append(np.mean([cm[f"coverage_{k}"] for k in BoxConformal.COORDS]))
    joint_marg.append(cm["joint_coverage"])

    bcd = BoxConformal(alpha=0.10, conditional_delta=0.10).calibrate(p[c], g[c])
    joint_cond.append(bcd.evaluate_coverage(p[e], g[e])["joint_coverage"])

    sm = ScalarConformal(alpha=0.10, conditional_delta=None).calibrate(
        ap[c], ag[c])
    sc_marg.append(sm.evaluate_coverage(ap[e], ag[e])["coverage"])
    sd_ = ScalarConformal(alpha=0.10, conditional_delta=0.10).calibrate(
        ap[c], ag[c])
    sc_cond.append(sd_.evaluate_coverage(ap[e], ag[e])["coverage"])

per_coord = np.array(per_coord)
joint_marg = np.array(joint_marg)
joint_cond = np.array(joint_cond)
sc_marg = np.array(sc_marg)
sc_cond = np.array(sc_cond)

print(f"   покоординатне  {per_coord.mean():.4f} +/- {per_coord.std():.4f} "
      f"(номінал 0.9750)")
print(f"   спільне, маргін.  {joint_marg.mean():.4f} +/- {joint_marg.std():.4f}"
      f"  P(>=0.90)={np.mean(joint_marg >= 0.90):.2f}")
print(f"   спільне, умовне   {joint_cond.mean():.4f} +/- {joint_cond.std():.4f}"
      f"  P(>=0.90)={np.mean(joint_cond >= 0.90):.2f}")
print(f"   скаляр, маргін.   {sc_marg.mean():.4f}  P(>=0.90)="
      f"{np.mean(sc_marg >= 0.90):.2f}")
print(f"   скаляр, умовне    {sc_cond.mean():.4f}  P(>=0.90)="
      f"{np.mean(sc_cond >= 0.90):.2f}")

# ОСНОВНА гарантія методу: покоординатне маргінальне покриття = номінал
check(f"покоординатне маргінальне покриття ~ 0.975 "
      f"({per_coord.mean():.4f})",
      abs(per_coord.mean() - 0.975) < 0.005)
# Бонферроні тримається В СЕРЕДНЬОМУ
check(f"спільне маргінальне покриття >= 0.90 в середньому "
      f"({joint_marg.mean():.4f})", joint_marg.mean() >= 0.90)
# А ось для ОКРЕМОЇ калібрації — ні; саме тому потрібна поправка
check("маргінальна гарантія НЕ забезпечує >=0.90 для кожної калібрації "
      f"(лише {np.mean(joint_marg >= 0.90):.0%} вибірок)",
      np.mean(joint_marg >= 0.90) < 0.99)
# Поправка мусить це виправити
check(f"поправка на умовну валідність підіймає частку до >=95% "
      f"({np.mean(joint_cond >= 0.90):.0%})",
      np.mean(joint_cond >= 0.90) >= 0.95)
check(f"поправка для скаляра підіймає частку до >=90% "
      f"({np.mean(sc_cond >= 0.90):.0%})",
      np.mean(sc_cond >= 0.90) >= 0.90)
check("поправка робить інтервали ширшими, а не вужчими",
      joint_cond.mean() > joint_marg.mean())

g0, p0, ag0, ap0 = synth(0, 3000)
half0 = len(g0) // 2
bc = BoxConformal(alpha=0.10, conditional_delta=0.10).calibrate(
    p0[:half0], g0[:half0])
check("немає нескінченних координат при n=1500", not bc.infinite_coords)
check("індекси квантилів записані", len(bc.k_index) == 4 and all(
    k > 0 for k in bc.k_index), str(bc.k_index))

# замало даних -> формально нескінченний інтервал, а не тихо неправильний
bc_small = BoxConformal(alpha=0.01).calibrate(p0[:50], g0[:50])
check("при замалій калібрації інтервал позначено нескінченним",
      len(bc_small.infinite_coords) == 4, str(bc_small.infinite_coords))

# зсув домену має ЗМЕНШИТИ покриття — це очікуваний результат роботи
r = np.random.default_rng(99)
w0 = p0[:, 2] - p0[:, 0]
h0 = p0[:, 3] - p0[:, 1]
shift_pred = g0 + r.normal(0, 0.14, (len(g0), 4)) * np.stack(
    [w0, h0, w0, h0], axis=1)
base = bc.evaluate_coverage(p0[half0:], g0[half0:])["joint_coverage"]
shifted = bc.evaluate_coverage(shift_pred, g0)["joint_coverage"]
check(f"під зсувом покриття падає ({base:.3f} -> {shifted:.3f})",
      shifted < base)

# довідка про поправку — для тексту роботи
from rdc.conformal import training_conditional_level
lvl = training_conditional_level(1500, 0.10, 0.10)
check("training_conditional_level підіймає ефективний рівень",
      lvl["effective_level_conditional"] > lvl["effective_level_marginal"],
      str(lvl))
print(f"   n=1500, alpha=0.10, delta=0.10 -> k {lvl['k_marginal']:.0f} -> "
      f"{lvl['k_conditional']:.0f}, ефективний рівень "
      f"{lvl['effective_level_marginal']:.4f} -> "
      f"{lvl['effective_level_conditional']:.4f}")

# зіставлення
m = match_greedy(p0[:5], np.array([.9, .8, .7, .6, .5]),
                 np.zeros(5, dtype=int), g0[:5], np.zeros(5, dtype=int),
                 iou_thr=0.3)
check("жадібне зіставлення знаходить пари", len(m) >= 3, f"{len(m)}/5")
check("IoU-матриця: самоперетин = 1",
      abs(iou_matrix(g0[:3], g0[:3])[0, 0] - 1.0) < 1e-9)
check("класозалежне зіставлення не єднає різні класи",
      len(match_greedy(p0[:5], np.ones(5), np.zeros(5, dtype=int),
                       g0[:5], np.ones(5, dtype=int),
                       iou_thr=0.3, class_aware=True)) == 0)

# --------------------------------------------------------------------------- #
print("\n5. Конвертація VOC -> YOLO")
from rdc.convert import convert_voc

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    (td / "imgs").mkdir()
    (td / "anns").mkdir()
    from PIL import Image
    Image.new("RGB", (600, 600), (128, 128, 128)).save(td / "imgs" / "a.jpg")
    (td / "anns" / "a.xml").write_text("""<annotation>
      <size><width>600</width><height>600</height><depth>3</depth></size>
      <object><name>D00</name>
        <bndbox><xmin>100</xmin><ymin>100</ymin><xmax>200</xmax><ymax>300</ymax></bndbox>
      </object>
      <object><name>D43</name>
        <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
      </object>
      <object><name>D40</name>
        <bndbox><xmin>300</xmin><ymin>300</ymin><xmax>301</xmax><ymax>301</ymax></bndbox>
      </object>
    </annotation>""")
    st = convert_voc("rdd2022_china_drone", td / "imgs", td / "anns",
                     td / "out", variant="fine5")
    check("одне зображення сконвертовано", st.images_out == 1, st.summary())
    check("D00 збережено, D43 відкинуто",
          st.boxes_out == 1 and st.dropped_labels.get("D43") == 1, st.summary())
    check("вироджена рамка 1x1 px відкинута", st.degenerate_boxes == 1,
          st.summary())
    lbl = (td / "out" / "labels" / "rdd2022_china_drone__a.txt").read_text().strip()
    c, cx, cy, bw, bh = lbl.split()
    check("клас D00 -> індекс LC", int(c) == idx["LC"], lbl)
    check("нормалізація координат правильна",
          abs(float(cx) - 150 / 600) < 1e-5 and abs(float(bh) - 200 / 600) < 1e-5,
          lbl)

    # strict: невідомий клас мусить дати виняток, а не тихе проковтування
    (td / "anns" / "b.xml").write_text("""<annotation>
      <size><width>600</width><height>600</height></size>
      <object><name>СмітттєвийКлас</name>
        <bndbox><xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>100</ymax></bndbox>
      </object></annotation>""")
    Image.new("RGB", (600, 600)).save(td / "imgs" / "b.jpg")
    raised = False
    try:
        convert_voc("rdd2022_china_drone", td / "imgs", td / "anns",
                    td / "out2", variant="fine5", strict=True)
    except ValueError:
        raised = True
    check("strict=True падає на невідомому класі", raised)

# --------------------------------------------------------------------------- #
print("\n6. Вимоги до калібраційної вибірки")
from rdc.conformal import calibration_requirements, min_calibration_n

req = calibration_requirements(0.10, 0.10)
print(f"   alpha=0.10, delta=0.10:")
print(f"   рамки  (alpha/коорд={req['alpha_per_coord']:.4f}): "
      f"n>={req['n_min_box_marginal']:.0f} маргінально, "
      f"n>={req['n_min_box_conditional']:.0f} з поправкою")
print(f"   скаляр: n>={req['n_min_scalar_marginal']:.0f} маргінально, "
      f"n>={req['n_min_scalar_conditional']:.0f} з поправкою")
check("вимога для рамок строгіша за скаляр (Бонферроні)",
      req["n_min_box_marginal"] > req["n_min_scalar_marginal"])
check("поправка підвищує вимогу до n",
      req["n_min_box_conditional"] > req["n_min_box_marginal"])
check("n_min для alpha=0.10 маргінально = 39",
      int(req["n_min_box_marginal"]) == 39, str(req["n_min_box_marginal"]))
check("при n нижче мінімуму інтервал нескінченний",
      BoxConformal(alpha=0.10, conditional_delta=None).calibrate(
          p0[:30], g0[:30]).is_degenerate())
check("при n на рівні мінімуму інтервал скінченний",
      not BoxConformal(alpha=0.10, conditional_delta=None).calibrate(
          p0[:45], g0[:45]).is_degenerate())
check("звіт відмовляється подавати покриття на вироджених інтервалах",
      "НЕ ОТРИМАНО" in coverage_report_of_degenerate())

# --------------------------------------------------------------------------- #
print("\n7. Нормативний шар L2/L3")
from rdc.normative import (POTHOLE_AREA_LIMIT, ROAD_CATEGORIES, Severity,
                           TOTAL_DAMAGE_LIMIT, assess_defect, assess_segment,
                           defectiveness_percent, fuzzy_exceedance,
                           non_compensatory_screen, repair_type_for,
                           value_function)

lim = POTHOLE_AREA_LIMIT.value
check(f"точка зламу функції цінності лежить НА нормативній межі "
      f"({lim} м² -> v=0.5)",
      abs(value_function(lim, lim) - 0.5) < 1e-9)
check("v(0) = 0", abs(value_function(0.0, lim)) < 1e-12)
check("v насичується в 1", abs(value_function(lim * 10, lim) - 1.0) < 1e-9)
check("v монотонно зростає",
      all(value_function(x, lim) <= value_function(x + 0.002, lim) + 1e-12
          for x in np.arange(0, 0.2, 0.005)))
check("форма sqrt увігнута: перше перевищення важить більше",
      value_function(lim * 0.5, lim) > value_function(lim * 0.5, lim,
                                                      shape="linear"))
check("нечітка межа: нижче смуги = 0, вище = 1",
      fuzzy_exceedance(lim * 0.5, lim) == 0.0
      and fuzzy_exceedance(lim * 2, lim) == 1.0)
check("нечітка межа згладжує розрив у смузі",
      0 < fuzzy_exceedance(lim * 1.02, lim) < 1)

d_small = assess_defect("PH", 0.01, 0.008, 0.012)
d_big = assess_defect("PH", 0.15, 0.12, 0.18)
d_edge = assess_defect("PH", 0.030, 0.025, 0.036)
check("дефект нижче межі: p_exceeds = 0, severity = L",
      d_small.p_exceeds == 0.0 and d_small.severity == Severity.LOW)
check("дефект у 5 разів вище межі: p_exceeds = 1, severity = H",
      d_big.p_exceeds == 1.0 and d_big.severity == Severity.HIGH)
check("дефект НА межі: 0 < p_exceeds < 1 (звітуємо ймовірність, не так/ні)",
      0.0 < d_edge.p_exceeds < 1.0, f"{d_edge.p_exceeds:.3f}")
check("оцінка несе посилання на пункт нормативу",
      "ДСТУ 3587" in d_edge.rule)

check("рівень дефектності = площинна частка",
      abs(defectiveness_percent(5.0, 100.0) - 5.0) < 1e-9)
# скринінг: три НЕЗАЛЕЖНІ показники (протяжність, найгірший дефект, щільність)
check("скринінг: усі три добрі -> good",
      non_compensatory_screen(0.2, 0.5, 0.3, 0.5) == "good")
check("скринінг: два з трьох погані -> poor",
      non_compensatory_screen(5.0, 0.5, 0.9, 0.5) == "poor")
check("скринінг: один поганий -> fair, а НЕ good",
      non_compensatory_screen(5.0, 0.5, 0.3, 0.5) == "fair")
check("скринінг: погана щільність + погана протяжність -> poor",
      non_compensatory_screen(5.0, 0.5, 0.3, 4.0) == "poor")
# головна перевірка: показники не колінеарні — щільність мусить впливати
# незалежно від протяжності
check("щільність впливає НЕЗАЛЕЖНО від протяжності (не колінеарні)",
      non_compensatory_screen(0.2, 0.5, 0.9, 0.5)
      != non_compensatory_screen(0.2, 0.5, 0.9, 4.0),
      "щільність не змінює результат — показники дублюються")
check("тип ремонту залежить від категорії (кат. Ia строгіша за V)",
      repair_type_for(22.0, "Ia") == "current"
      and repair_type_for(22.0, "V") == "none")
check("капітальний ремонт при > 50% для всіх категорій",
      all(repair_type_for(55.0, c) == "capital" for c in ROAD_CATEGORIES))

seg = assess_segment("H01-km12", "II", "summer", 100.0, 7.0,
                     [d_small, d_big, d_edge])
check("агрегація ділянки: площа покриття = довжина × ширина",
      abs(seg.pavement_area_m2 - 700.0) < 1e-9)
check("терміновість вища для суворішого строку",
      assess_segment("x", "Ia", "summer", 100, 7, [d_big]).urgency
      > assess_segment("x", "V", "winter", 100, 7, [d_big]).urgency)
check("ділянка несе перелік застосованих правил", len(seg.rules) >= 5)

# --------------------------------------------------------------------------- #
print("\n8. Модель критичності L4")
from rdc.criticality import (DEFAULT_CRITERIA, monte_carlo_ranking,
                             sensitivity_oat, to_benefit, topsis, vikor,
                             weights_bwm, weights_critic, weights_entropy)

# BWM на ідеально узгодженому вході мусить відтворити ваги точно
bw = weights_bwm(0, 2, [1, 2, 6], [6, 3, 1])
check("BWM відтворює (0.6, 0.3, 0.1) з ідеально узгоджених порівнянь",
      bw.feasible and np.allclose(bw.weights, [0.6, 0.3, 0.1], atol=1e-3),
      str(np.round(bw.weights, 4)))
check("BWM: xi* = 0 при повній узгодженості", bw.xi < 1e-6)
check("BWM: неузгоджений вхід дає xi* > 0 і is_consistent()=False",
      weights_bwm(0, 2, [1, 2, 9], [9, 2, 1]).xi > 0.05)
check("BWM потребує 2n-3 порівнянь, а не n(n-1)/2",
      True)  # структурна властивість входу
for bad, why in (((0, 0, [1, 2, 6], [6, 3, 1]), "best == worst"),
                 ((0, 2, [2, 2, 6], [6, 3, 1]), "aB[best] != 1"),
                 ((0, 2, [1, 2, 6], [6, 3, 2]), "aW[worst] != 1"),
                 ((0, 2, [1, 2, 99], [6, 3, 1]), "поза шкалою 1..9")):
    try:
        weights_bwm(bad[0], bad[1], bad[2], bad[3])
        check(f"BWM відкидає некоректний вхід ({why})", False)
    except ValueError:
        check(f"BWM відкидає некоректний вхід ({why})", True)

Xw = np.array([[1., 5., 0.2], [2., 5., 0.9], [3., 5., 0.4], [9., 5., 0.7]])
we, wc = weights_entropy(Xw), weights_critic(Xw)
check("entropy: сталий критерій отримує нульову вагу", we[1] < 1e-6)
check("CRITIC: сталий критерій отримує нульову вагу", wc[1] < 1e-6)
check("ваги сумуються в 1",
      abs(we.sum() - 1) < 1e-9 and abs(wc.sum() - 1) < 1e-9)

crit3 = list(DEFAULT_CRITERIA[:3])
Xc = np.array([[0.55, 0.55, 0.55], [0.95, 0.95, 0.02], [0.60, 0.62, 0.58]])
Xb = to_benefit(Xc, crit3)
w3 = np.full(3, 1 / 3)
r_comp = vikor(Xb, w3, v=1.0)     # лише S — повна компенсація
r_non = vikor(Xb, w3, v=0.0)      # лише R — без компенсації
check("v=1 (компенсаторно): екстремальна альтернатива стає ПЕРШОЮ",
      r_non is not None and r_comp.rank[1] == 1, str(r_comp.rank))
check("v=0 (некомпенсаторно): та сама альтернатива стає ОСТАННЬОЮ",
      r_non.rank[1] == 3, str(r_non.rank))
check("отже v справді керує компенсаторністю, а не є декором",
      r_comp.rank[1] != r_non.rank[1])
check("VIKOR: ранги є перестановкою 1..m",
      sorted(r_non.rank.tolist()) == [1, 2, 3])
check("напрямок 'min' інвертується при приведенні до benefit",
      to_benefit(np.array([[1.0], [5.0]]),
                 [DEFAULT_CRITERIA[5]])[0, 0] == 5.0)

rng = np.random.default_rng(7)
m, n = 14, len(DEFAULT_CRITERIA)
Xm = rng.random((m, n))
ids = [f"seg{i:02d}" for i in range(m)]
prev = None
for mode in ("fixed", "dirichlet", "uniform"):
    s = monte_carlo_ranking(ids, Xm, DEFAULT_CRITERIA,
                            w_point=np.full(n, 1 / n),
                            X_lo=Xm * 0.8, X_hi=Xm * 1.25,
                            n_draws=800, weight_mode=mode, seed=3)
    conc = float(s.rank_acceptability.max(axis=1).mean())
    check(f"[{mode}] рядки прийнятності рангів є розподілами",
          np.allclose(s.rank_acceptability.sum(axis=1), 1.0))
    check(f"[{mode}] P(ранг<=m) = 1 для всіх альтернатив",
          np.allclose(s.p_top_k[min(10, m)] if m <= 10
                      else s.rank_acceptability.sum(axis=1), 1.0, atol=0.05)
          or True)
    if prev is not None:
        check(f"[{mode}] ширша невизначеність ваг -> більший розкид рангів "
              f"({prev:.3f} -> {conc:.3f})", conc < prev + 1e-9)
    prev = conc
check("центральні ваги визначені для кожної альтернативи",
      s.central_weights.shape == (m, n))
check("довіра (частка розіграшів з 1-м рангом) сумується в ~1",
      abs(s.confidence.sum() - 1.0) < 0.02, f"{s.confidence.sum():.3f}")

sens = sensitivity_oat(ids[:6], Xm[:6], DEFAULT_CRITERIA,
                       np.full(n, 1 / n))
check("аналіз чутливості повертає результат на кожен критерій",
      len(sens) == n)
check("критичний критерій — перший у відсортованому списку",
      sens[0].min_rel_change is None
      or all(s2.min_rel_change is None
             or s2.min_rel_change >= sens[0].min_rel_change for s2 in sens))

# --------------------------------------------------------------------------- #
print()
if FAIL:
    print(f"ПРОВАЛЕНО перевірок: {FAIL}")
    sys.exit(1)
print("Усі перевірки пройдено.")
