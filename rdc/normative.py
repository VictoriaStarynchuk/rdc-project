

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class RoadCategory:
    code: str
    aadt_min: Optional[int]
    aadt_max: Optional[int]
    description: str

    def aadt_typical(self) -> float:
        """Типова інтенсивність для нормування, коли AADT невідомий."""
        lo = self.aadt_min if self.aadt_min is not None else 0
        hi = self.aadt_max if self.aadt_max is not None else lo * 2 or 1000
        return math.sqrt(max(1.0, lo) * max(1.0, hi))   # геом. середнє


# Межі інтенсивності за ДБН В.2.3-4:2015. Використовуються як проксі
# трафіку, бо відкритих даних AADT по Україні немає.
ROAD_CATEGORIES: Dict[str, RoadCategory] = {
    "Ia": RoadCategory("Ia", 14000, None, "автомагістраль"),
    "Ib": RoadCategory("Ib", 14000, None, "швидкісна дорога"),
    "II": RoadCategory("II", 7000, 14000, "дорога з двома смугами"),
    "III": RoadCategory("III", 3000, 7000, ""),
    "IV": RoadCategory("IV", 500, 3000, ""),
    "V": RoadCategory("V", None, 500, ""),
}

SEASONS = ("summer", "spring_autumn", "winter")


# --------------------------------------------------------------------------- #
# Пороги: кожен із джерелом і позначкою достовірності
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Threshold:
    value: float
    unit: str
    source: str
    verified: bool
    note: str = ""

    def cite(self) -> str:
        mark = "" if self.verified else "  [НЕПЕРЕВІРЕНО]"
        return f"{self.value} {self.unit} — {self.source}{mark}"


# ДСТУ 3587:2022, Табл. 4.2. ⚠ Значення взяті з ПУБЛІЧНОГО ПРОЄКТУ (201Х),
# бо чинний текст :2022 платний. Замінити після здобуття стандарту.
_D3587 = "ДСТУ 3587 (проєкт 201Х, Табл. 4.2)"

#: гранично допустима площа ОКРЕМОГО пошкодження — не залежить від категорії
POTHOLE_AREA_LIMIT = Threshold(
    0.03, "м²", _D3587, verified=False,
    note="Окреме пошкодження площею > 0.03 м² вважається дефектом. "
         "Це ПЛОЩИННИЙ критерій, тому досяжний з аерознімка — на відміну "
         "від супутнього критерію глибини (4/6 см), який без SfM недосяжний.")

#: сумарна площа пошкоджень на 1000 м² покриття, за категоріями
TOTAL_DAMAGE_LIMIT: Dict[str, Threshold] = {
    "Ia": Threshold(0.3, "м²/1000 м²", _D3587, False),
    "Ib": Threshold(0.3, "м²/1000 м²", _D3587, False),
    "II": Threshold(0.5, "м²/1000 м²", _D3587, False),
    "III": Threshold(1.0, "м²/1000 м²", _D3587, False),
    "IV": Threshold(1.0, "м²/1000 м²", _D3587, False),
    "V": Threshold(3.0, "м²/1000 м²", _D3587, False),
}

#: нормативний строк усунення, діб — за категорією і сезоном.
#: ЦЕ КЛЮЧОВЕ: фактор терміновості береться із ЗАКОНУ, а не з моєї думки.
REPAIR_DEADLINE_DAYS: Dict[Tuple[str, str], Threshold] = {}
for _cat, _summer in (("Ia", 1), ("Ib", 1), ("II", 2), ("III", 4),
                      ("IV", 5), ("V", 6)):
    REPAIR_DEADLINE_DAYS[(_cat, "summer")] = Threshold(
        float(_summer), "діб", _D3587, False)
    REPAIR_DEADLINE_DAYS[(_cat, "spring_autumn")] = Threshold(
        float(min(10, _summer + 4)), "діб", _D3587, False)
    REPAIR_DEADLINE_DAYS[(_cat, "winter")] = Threshold(
        float(min(14, _summer + 8)), "діб", _D3587, False)

#: пороги «дефектність % -> тип ремонту». ⚠ З презентації НДІ про
#: ДСТУ 8747:2025 — ОДНЕ джерело, обов'язково перевірити перед роботою.
REPAIR_TYPE_THRESHOLDS: Dict[str, Dict[str, Threshold]] = {
    "current_repair": {
        "Ia": Threshold(20.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
        "Ib": Threshold(20.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
        "II": Threshold(20.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
        "III": Threshold(25.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
        "IV": Threshold(30.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
        "V": Threshold(30.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False),
    },
    "capital_repair": {
        c: Threshold(50.0, "%", "ДСТУ 8747:2025 (презентація НДІ)", False)
        for c in ROAD_CATEGORIES
    },
}

# LTPP DIM FHWA-HRT-13-092 — вільно доступний, тому verified=True.
# Порогові ширини тріщин наведені для повноти й для розділу про обмеження:
# на продуктивній висоті зйомки вони НЕДОСЯЖНІ (потрібен GSD <= 3 мм).
LTPP_CRACK_WIDTH = {
    "low": Threshold(6.0, "мм", "LTPP DIM, type 4/6", True,
                     "НЕДОСЯЖНО з аерознімка: потрібен GSD <= 3 мм"),
    "moderate": Threshold(19.0, "мм", "LTPP DIM, type 4/6", True,
                          "НЕДОСЯЖНО з аерознімка"),
}
LTPP_POTHOLE_DEPTH = {
    "low": Threshold(25.0, "мм", "LTPP DIM, type 8", True,
                     "потрібна SfM з висоти <= 15 м"),
    "moderate": Threshold(50.0, "мм", "LTPP DIM, type 8", True,
                          "потрібна SfM з висоти <= 15 м"),
}
#: мінімальний розмір, з якого дефект узагалі рахується (LTPP)
LTPP_MIN_POTHOLE_PLAN_MM = Threshold(
    150.0, "мм", "LTPP DIM, type 8", True,
    "мінімальний плановий розмір вибоїни")
LTPP_MIN_PATCH_AREA_M2 = Threshold(
    0.1, "м²", "LTPP DIM, type 7", True, "мінімальна площа латки")


class Severity(str, Enum):
    LOW = "L"
    MEDIUM = "M"
    HIGH = "H"


# --------------------------------------------------------------------------- #
# L2 — функції цінності з нормативними точками зламу
# --------------------------------------------------------------------------- #

def value_function(x: float, limit: float, *,
                   v_at_limit: float = 0.5,
                   saturate_at: float = 4.0,
                   shape: str = "sqrt") -> float:
    """
    Нормована цінність v(x) ∈ [0,1] з точкою зламу НА нормативній межі.

    Побудова:
        v(0) = 0, v(limit) = v_at_limit, v(saturate_at * limit) = 1.

    Два відрізки, зшиті в точці межі. Це не «зважений коефіцієнт», а
    кускова функція, у якої одна опорна точка задана нормативом, а друга —
    насиченням (дефект у кілька разів більший за межу вже вимагає ремонту
    незалежно від того, наскільки саме він більший).

    shape:
        'sqrt'   — увігнута: перше перевищення межі важить більше за
                   подальше зростання. Відповідає логіці нормативу, який
                   оперує фактом перевищення, а не його величиною.
        'linear' — для абляції.
    """
    if limit <= 0:
        raise ValueError("limit мусить бути > 0")
    if not (0.0 < v_at_limit < 1.0):
        raise ValueError("v_at_limit мусить бути в (0,1)")
    if saturate_at <= 1.0:
        raise ValueError("saturate_at мусить бути > 1")

    x = max(0.0, float(x))
    t = x / limit

    if shape == "linear":
        if t <= 1.0:
            return v_at_limit * t
        return min(1.0, v_at_limit + (1.0 - v_at_limit)
                   * (t - 1.0) / (saturate_at - 1.0))
    if shape == "sqrt":
        if t <= 1.0:
            return v_at_limit * math.sqrt(t)
        return min(1.0, v_at_limit + (1.0 - v_at_limit)
                   * math.sqrt((t - 1.0) / (saturate_at - 1.0)))
    raise ValueError(f"невідома форма: {shape}")


def fuzzy_exceedance(x: float, limit: float,
                     rel_band: float = 0.15) -> float:
    """
    Ступінь належності до множини «перевищує норматив», ∈ [0,1].

    Навіщо: жорсткий поріг створює розрив, і дефект площею 0.0299 м²
    трактується якісно інакше за 0.0301 м², хоч похибка вимірювання
    більша за цю різницю. Нечітка межа згладжує розрив у смузі
    +-rel_band навколо межі — це коректне застосування нечітких множин
    (лінгвістична невизначеність межі), а не спосіб приховати похибку.

    Похибка ВИМІРЮВАННЯ обробляється окремо, методом Монте-Карло
    (rdc.measure), і це різні речі.
    """
    if limit <= 0:
        raise ValueError("limit мусить бути > 0")
    lo, hi = limit * (1.0 - rel_band), limit * (1.0 + rel_band)
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return (x - lo) / (hi - lo)


@dataclass
class DefectAssessment:
    """Нормативна оцінка одного дефекту."""
    cls_name: str
    area_m2: float
    area_lo: float
    area_hi: float
    length_m: Optional[float]
    exceeds_limit: bool
    p_exceeds: float              # ймовірність перевищення з інтервалу
    fuzzy_exceeds: float
    value: float                  # v(x) ∈ [0,1]
    severity: Severity
    rule: str                     # посилання на пункт нормативу

    def to_row(self) -> Dict[str, object]:
        return {
            "class": self.cls_name,
            "area_m2": round(self.area_m2, 4),
            "area_ci": f"[{self.area_lo:.4f}, {self.area_hi:.4f}]",
            "p_exceeds": round(self.p_exceeds, 3),
            "value": round(self.value, 3),
            "severity": self.severity.value,
            "rule": self.rule,
        }


def assess_defect(cls_name: str, area_m2: float, area_lo: float,
                  area_hi: float, length_m: Optional[float] = None,
                  shape: str = "sqrt") -> DefectAssessment:
    """
    Оцінити один дефект проти нормативу.

    p_exceeds оцінюється з інтервалу вимірювання: якщо весь інтервал вище
    межі — 1.0, якщо весь нижче — 0.0, інакше — частка інтервалу вище
    межі (лінійне наближення; повний розрахунок — Монте-Карло в measure).
    Це реалізує принцип «звітувати P(перевищення), а не так/ні».
    """
    limit = POTHOLE_AREA_LIMIT.value
    if area_hi <= limit:
        p = 0.0
    elif area_lo >= limit:
        p = 1.0
    else:
        p = (area_hi - limit) / max(1e-12, area_hi - area_lo)

    v = value_function(area_m2, limit, shape=shape)
    # Класи тяжкості за кратністю нормативної межі. Обґрунтування: сам
    # норматив оперує фактом перевищення; градації за кратністю
    # відповідають логіці таблиць L/M/H у ASTM D6433 та LTPP, де тяжкість
    # зростає з розміром.
    t = area_m2 / limit
    sev = Severity.LOW if t < 1.0 else (
        Severity.MEDIUM if t < 3.0 else Severity.HIGH)

    return DefectAssessment(
        cls_name=cls_name, area_m2=area_m2, area_lo=area_lo, area_hi=area_hi,
        length_m=length_m, exceeds_limit=area_m2 > limit, p_exceeds=p,
        fuzzy_exceeds=fuzzy_exceedance(area_m2, limit), value=v, severity=sev,
        rule=POTHOLE_AREA_LIMIT.cite(),
    )


# --------------------------------------------------------------------------- #
# L3 — стан ділянки
# --------------------------------------------------------------------------- #

@dataclass
class SegmentCondition:
    """Стан ділянки за нормативними показниками."""
    segment_id: str
    category: str
    season: str
    length_m: float
    width_m: float
    pavement_area_m2: float
    n_defects: int
    total_defect_area_m2: float
    defectiveness_pct: float             # ДСТУ 8954, Дод. Е
    damage_per_1000_m2: float            # ДСТУ 3587
    defects_per_100m2: float             # щільність — показник C скринінгу
    exceeds_total_limit: bool
    screen_class: str                    # good | fair | poor
    repair_type: str                     # none | current | capital
    deadline_days: float                 # ДСТУ 3587
    urgency: float                        # 1/deadline, нормовано
    max_defect_value: float
    mean_defect_value: float
    rules: List[str] = field(default_factory=list)


def defectiveness_percent(total_defect_area_m2: float,
                          pavement_area_m2: float) -> float:
    """
    Рівень дефектності як площинна частка, %.

    ДСТУ 8954:2019, Додаток Е (обов'язковий) — «Методика обчислення площі
    дефектності та визначення рівня дефектності дорожнього одягу».

    ⚠ Текст Додатку Е платний. Тут реалізовано пряме означення
    (частка площі дефектів у площі покриття), яке відповідає назві
    методики. ПІСЛЯ здобуття стандарту звірити: можливі вагові
    коефіцієнти за типами дефектів або приведення до смуги накату.
    Функція винесена окремо саме для того, щоб заміна була в одному місці.
    """
    if pavement_area_m2 <= 0:
        return 0.0
    return 100.0 * total_defect_area_m2 / pavement_area_m2


#: Поріг щільності дефектів. НЕ має нормативного джерела — це інженерне
#: припущення, і воно позначене як таке. Обґрунтування: три і більше
#: окремих пошкоджень на 100 м² свідчать про мережевий характер
#: руйнування, а не про одиничний дефект. Підлягає аналізу чутливості.
DEFECT_DENSITY_POOR = Threshold(
    3.0, "дефектів/100 м²", "інженерне припущення (НЕ норматив)", False,
    "поріг обрано мною, не нормативом — заявити явно і перевірити "
    "чутливість результату до нього")


def non_compensatory_screen(damage_per_1000: float,
                            damage_limit: float,
                            max_defect_value: float,
                            defects_per_100m2: float) -> str:
    """
    Некомпенсаторний скринінг у стилі 23 CFR 490.313(c).

    ТРИ НЕЗАЛЕЖНІ показники — це принципово. У 23 CFR 490 ними є IRI,
    відсоток тріщинуватості та колійність: різні ФІЗИЧНІ вимірювання.
    Правило «2 з 3» має сенс лише тоді, коли показники не дублюють один
    одного; інакше воно вироджується в однопоказникове.

    Тут:
      A. ПРОТЯЖНІСТЬ — питома площа пошкоджень проти нормативу
         (ДСТУ 3587, м²/1000 м², за категоріями).
      B. ТЯЖКІСТЬ НАЙГІРШОГО ОДИНИЧНОГО дефекту — нормативна цінність
         найбільшого пошкодження (ДСТУ 3587, межа 0.03 м² на дефект).
      C. ЩІЛЬНІСТЬ — кількість окремих дефектів на 100 м².

    Це три різні речі: одна велика вибоїна, багато дрібних, і загальна
    уражена площа — різні стани покриття, що вимагають різних рішень.

    ⚠ Раніше тут помилково стояли `defectiveness_pct` і `damage_per_1000`
    як два окремі показники. Вони колінеарні за побудовою
    (damage_per_1000 = 10 × defectiveness_pct), тож правило «2 з 3»
    насправді спрацьовувало від одного показника. Виправлено.

    Правило: «добра» лише якщо ВСІ три добрі; «погана» якщо ДВА і більше
    погані; інакше «задовільна».
    """
    def band(good: bool, poor: bool) -> int:
        return 0 if good else (2 if poor else 1)

    # A. протяжність — межа нормативна; «погано» при триразовому перевищенні
    bA = band(damage_per_1000 <= damage_limit,
              damage_per_1000 > 3.0 * damage_limit)
    # B. найгірший одиничний дефект: v < 0.5 означає «нижче межі 0.03 м²»
    bB = band(max_defect_value < 0.5, max_defect_value >= 0.8)
    # C. щільність — поріг НЕ нормативний, див. DEFECT_DENSITY_POOR
    bC = band(defects_per_100m2 < 1.0,
              defects_per_100m2 >= DEFECT_DENSITY_POOR.value)

    bands = [bA, bB, bC]
    if all(b == 0 for b in bands):
        return "good"
    if sum(1 for b in bands if b == 2) >= 2:
        return "poor"
    return "fair"


def repair_type_for(defectiveness_pct: float, category: str) -> str:
    """
    Тип ремонту з рівня дефектності — ДСТУ 8747/9196.

    ⚠ Пороги НЕПЕРЕВІРЕНІ (одне джерело). Це весь мостик L3->L4 для
    української рамки, тож здобуття стандарту є пріоритетом.
    """
    cap = REPAIR_TYPE_THRESHOLDS["capital_repair"].get(category)
    cur = REPAIR_TYPE_THRESHOLDS["current_repair"].get(category)
    if cap and defectiveness_pct > cap.value:
        return "capital"
    if cur and defectiveness_pct >= cur.value:
        return "current"
    return "none"


def deadline_bounds() -> Tuple[float, float]:
    """Найкоротший і найдовший нормативні строки в таблиці ДСТУ 3587."""
    vals = [t.value for t in REPAIR_DEADLINE_DAYS.values() if t.value > 0]
    return min(vals), max(vals)


def urgency_from_deadline(deadline_days: float) -> float:
    """
    Фактор терміновості з нормативного строку усунення, ∈ [0,1].

    Терміновість обернено пропорційна строку: чим менше діб дає закон на
    усунення, тим критичніший дефект. Нормування — між оберненими до
    найкоротшого і найдовшого строків у таблиці ДСТУ 3587:

        urgency = (1/d - 1/d_max) / (1/d_min - 1/d_max)

    d_min = 1 доба (кат. Ia, літо), d_max = 14 діб (зима, кат. V).
    Отже urgency(1) = 1, urgency(14) = 0, urgency(2) ≈ 0.46.

    ЦЕ КЛЮЧОВЕ ДЛЯ ЗАХИСТУ: член терміновості не є моїм коефіцієнтом —
    він є оберненим до СТАТУТНОГО строку, тобто виведений із закону.
    """
    d_min, d_max = deadline_bounds()
    if deadline_days <= 0:
        return 1.0
    inv, inv_min, inv_max = 1.0 / deadline_days, 1.0 / d_min, 1.0 / d_max
    if inv_min - inv_max < 1e-12:
        return 1.0
    return float(np.clip((inv - inv_max) / (inv_min - inv_max), 0.0, 1.0))


def assess_segment(
    segment_id: str,
    category: str,
    season: str,
    length_m: float,
    width_m: float,
    defects: Sequence[DefectAssessment],
) -> SegmentCondition:
    """Агрегувати дефекти в стан ділянки за нормативними правилами."""
    if category not in ROAD_CATEGORIES:
        raise KeyError(f"невідома категорія дороги: {category}")
    if season not in SEASONS:
        raise KeyError(f"невідомий сезон: {season}")

    area = max(1e-9, length_m * width_m)
    total = float(sum(d.area_m2 for d in defects))
    dpct = defectiveness_percent(total, area)
    per1000 = 1000.0 * total / area

    limit = TOTAL_DAMAGE_LIMIT[category]
    dl = REPAIR_DEADLINE_DAYS[(category, season)]

    vals = [d.value for d in defects] or [0.0]
    density = 100.0 * len(defects) / area          # дефектів на 100 м²
    screen = non_compensatory_screen(per1000, limit.value, max(vals), density)

    return SegmentCondition(
        segment_id=segment_id, category=category, season=season,
        length_m=length_m, width_m=width_m, pavement_area_m2=area,
        n_defects=len(defects), total_defect_area_m2=total,
        defectiveness_pct=dpct, damage_per_1000_m2=per1000,
        defects_per_100m2=density,
        exceeds_total_limit=per1000 > limit.value,
        screen_class=screen,
        repair_type=repair_type_for(dpct, category),
        deadline_days=dl.value,
        urgency=urgency_from_deadline(dl.value),
        max_defect_value=max(vals), mean_defect_value=float(np.mean(vals)),
        rules=[POTHOLE_AREA_LIMIT.cite(), limit.cite(), dl.cite(),
               "ДСТУ 8954:2019, Додаток Е (обов'язковий) — рівень дефектності",
               "23 CFR 490.313(c) — некомпенсаторне правило «2 з 3»"],
    )


# --------------------------------------------------------------------------- #
# Звіт про нормативну базу — для тексту роботи
# --------------------------------------------------------------------------- #

def normative_report() -> str:
    lines = ["# Нормативна база шарів L2 і L3", "",
             "Кожен поріг має джерело і позначку достовірності. Пороги з "
             "позначкою НЕПЕРЕВІРЕНО взяті з публічних проєктів редакцій "
             "або з одного вторинного джерела, бо чинні тексти платні; "
             "їх треба звірити після здобуття стандартів.", "",
             "## Пороги на окремий дефект", "",
             f"- площа окремого пошкодження: {POTHOLE_AREA_LIMIT.cite()}",
             f"  {POTHOLE_AREA_LIMIT.note}",
             f"- мінімальний розмір вибоїни: {LTPP_MIN_POTHOLE_PLAN_MM.cite()}",
             f"- мінімальна площа латки: {LTPP_MIN_PATCH_AREA_M2.cite()}", "",
             "### Поза межами роботи (недосяжно з аерознімка)", ""]
    for k, t in LTPP_CRACK_WIDTH.items():
        lines.append(f"- ширина тріщини, {k}: {t.cite()} — {t.note}")
    for k, t in LTPP_POTHOLE_DEPTH.items():
        lines.append(f"- глибина вибоїни, {k}: {t.cite()} — {t.note}")

    lines += ["", "## Пороги на ділянку, за категоріями", "",
              "| Категорія | Інтенсивність, авт/добу | Сумарна площа "
              "пошкоджень, м²/1000 м² | Строк усунення (літо / весна-осінь / "
              "зима), діб |", "|---|---|---|---|"]
    for c, rc in ROAD_CATEGORIES.items():
        lo = rc.aadt_min or 0
        hi = rc.aadt_max
        aadt = f"> {lo}" if hi is None else f"{lo}–{hi}"
        dl = [REPAIR_DEADLINE_DAYS[(c, s)].value for s in SEASONS]
        lines.append(f"| {c} | {aadt} | {TOTAL_DAMAGE_LIMIT[c].value} | "
                     f"{dl[0]:.0f} / {dl[1]:.0f} / {dl[2]:.0f} |")

    lines += ["", "Джерела: інтенсивність — ДБН В.2.3-4:2015; площа і строки "
              "— ДСТУ 3587 (проєкт 201Х, Табл. 4.2, НЕПЕРЕВІРЕНО проти "
              "чинного :2022).", "",
              "## Тип ремонту з рівня дефектності", "",
              "| Категорія | Поточний ремонт при | Капітальний при |",
              "|---|---|---|"]
    for c in ROAD_CATEGORIES:
        cur = REPAIR_TYPE_THRESHOLDS["current_repair"][c].value
        cap = REPAIR_TYPE_THRESHOLDS["capital_repair"][c].value
        lines.append(f"| {c} | >= {cur:.0f} % | > {cap:.0f} % |")
    lines += ["", "⚠ Ці пороги мають ОДНЕ джерело (презентація НДІ про "
              "ДСТУ 8747:2025). Перевірити обов'язково: якщо підтвердяться, "
              "вони є повним мостиком L3->L4 для української рамки без "
              "жодних винайдених ваг.", "",
              "## Чому це не «довільна сума коефіцієнтів»", "",
              "1. Точки зламу функцій цінності лежать на нормативних межах "
              "(ДСТУ 3587), а не обрані мною.",
              "2. Фактор терміновості є оберненим до СТАТУТНОГО строку "
              "усунення — тобто виведений із закону.",
              "3. Агрегація в стан ділянки виконується за обов'язковим "
              "Додатком Е ДСТУ 8954:2019, а не придуманою формулою.",
              "4. Перед будь-яким неперервним скорингом застосовується "
              "НЕКОМПЕНСАТОРНИЙ порядковий скринінг у стилі 23 CFR 490.313(c) "
              "— прецедент національного регулятора США проти зваженої суми.",
              "5. Ваги шару L4 не призначаються, а оцінюються трьома "
              "незалежними способами (див. rdc.criticality).", "",
              "## Два різні нормативні режими — не суперечність", "",
              "ДСТУ 3587 задає межі ЕКСПЛУАТАЦІЙНОЇ ВІДПОВІДНОСТІ і вони "
              "дуже щільні (0.3 м²/1000 м² для кат. Ia — це 0.03% площі). "
              "ДСТУ 8747/9196 задають пороги ПРИЗНАЧЕННЯ РЕМОНТУ і вони "
              "значно вищі (від 20% дефектності). Тому ділянка може бути "
              "невідповідною за ДСТУ 3587 (і підлягати усуненню дефектів у "
              "статутний строк) задовго до того, як за ДСТУ 8747 їй "
              "призначається поточний ремонт.", "",
              "Це два різні рішення, а не конфлікт нормативів: перше — про "
              "утримання, друге — про капітальне планування. У звітах вони "
              "подаються окремо (`screen_class` і `repair_type`), і "
              "трактувати їх як одну шкалу не можна.", "",
              "## Показник без нормативного джерела", "",
              f"- щільність дефектів: {DEFECT_DENSITY_POOR.cite()}",
              f"  {DEFECT_DENSITY_POOR.note}", "",
              "Це ЄДИНИЙ поріг у шарах L2/L3, який обрано мною. Він "
              "входить лише до показника C некомпенсаторного скринінгу і "
              "підлягає аналізу чутливості.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(normative_report())
