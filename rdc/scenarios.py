

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .normative import ROAD_CATEGORIES, SEASONS

# Джерела реальних даних — усі перевірені, див. docs/DATA.md
OPEN_DATA_SOURCES = {
    "roads_geometry": (
        "https://data.gov.ua/dataset/ff3aee7b-159f-43d1-8e4b-241a81be3e09",
        "Просторові координати автомобільних доріг державного значення "
        "+ Геокалькулятор KM+ (WGS84 <-> індекс дороги + км). CC BY 4.0."),
    "accidents": (
        "https://data.gov.ua/dataset/9b6a7292-b0cd-419e-8143-19da0661edfb",
        "Місця концентрації ДТП та аварійно небезпечні ділянки на дорогах "
        "державного значення. CC BY 4.0, оновлюється щороку."),
    "network": (
        "https://docs.overturemaps.org/guides/transportation/",
        "Overture Maps transportation: клас дороги, смуги, швидкість, "
        "коннектори як явні перехрестя -> граф для betweenness. ODbL."),
    "population": (
        "https://human-settlement.emergency.copernicus.eu/download.php",
        "GHS-POP R2023A, 100 м — шар експозиції населення."),
}


@dataclass
class Segment:
    """Ділянка дороги — одиниця ранжування критичності."""
    segment_id: str
    road_index: str                # напр. 'Н-01'
    km_from: float
    km_to: float
    category: str                  # ДБН В.2.3-4:2015
    length_m: float
    width_m: float
    season: str
    # GIS-контекст
    aadt_proxy: float              # авт/добу (з категорії, якщо AADT немає)
    betweenness: float             # [0,1], нормована центральність
    accident_sites: int            # к-сть місць концентрації ДТП
    population_1km: float          # осіб у буфері 1 км
    detour_penalty: float          # [0,1]: 0 = добрий об'їзд, 1 = немає
    synthetic: bool = False
    lat: Optional[float] = None
    lon: Optional[float] = None
    # Заповнюються лише для ділянок, побудованих із реальної осі (rdc.geo):
    # власна геометрія ділянки та теги OSM, що стосуються саме її.
    geom: Optional[List[List[float]]] = None
    osm_lanes: Optional[int] = None
    osm_maxspeed: Optional[str] = None
    osm_surface: Optional[str] = None

    def label(self) -> str:
        return f"{self.road_index} км {self.km_from:.1f}–{self.km_to:.1f}"


def _seasonal(rng: np.random.Generator) -> str:
    return str(rng.choice(SEASONS, p=[0.5, 0.3, 0.2]))


def synthetic(n: int = 50, seed: int = 42,
              season: Optional[str] = None) -> List[Segment]:
    """
    Правдоподібний сценарний набір без мережі.

    Категорії розподілені так, як у реальній мережі держдоріг: доріг
    вищих категорій мало, нижчих багато. Інтенсивність береться з
    нормативної таблиці ДБН В.2.3-4:2015 за категорією — тобто навіть у
    синтетичному наборі цей критерій нормативно обґрунтований.
    """
    rng = np.random.default_rng(seed)
    cats = list(ROAD_CATEGORIES)
    # частки, приблизно як у мережі: I -- мало, IV/V -- багато
    p = np.array([0.05, 0.05, 0.15, 0.25, 0.30, 0.20])
    p = p / p.sum()

    out: List[Segment] = []
    for i in range(n):
        cat = str(rng.choice(cats, p=p))
        rc = ROAD_CATEGORIES[cat]
        km0 = float(rng.uniform(0, 180))
        # ширина за категорією: вищі категорії ширші
        width = {"Ia": 15.0, "Ib": 15.0, "II": 7.5, "III": 7.0,
                 "IV": 6.0, "V": 4.5}[cat]
        aadt = rc.aadt_typical() * float(rng.lognormal(0.0, 0.25))
        # betweenness корелює з категорією, але не тотожна їй
        base_bw = {"Ia": 0.85, "Ib": 0.80, "II": 0.55, "III": 0.35,
                   "IV": 0.20, "V": 0.10}[cat]
        bw = float(np.clip(base_bw + rng.normal(0, 0.12), 0.01, 1.0))
        out.append(Segment(
            segment_id=f"SEG{i:03d}",
            road_index=f"{rng.choice(['М','Н','Р','Т'])}-{rng.integers(1,40):02d}",
            km_from=km0, km_to=km0 + 0.1,
            category=cat, length_m=100.0, width_m=width,
            season=season or _seasonal(rng),
            aadt_proxy=float(aadt), betweenness=bw,
            accident_sites=int(rng.poisson(0.6 * (1.0 + 2.0 * bw))),
            population_1km=float(rng.lognormal(6.5, 1.4)),
            detour_penalty=float(np.clip(rng.beta(2, 3) + 0.4 * bw, 0, 1)),
            synthetic=True,
        ))
    return out


def place_synthetic(segments: Sequence[Segment], seed: int = 42,
                    bbox: Tuple[float, float, float, float] =
                    (22.15, 44.4, 40.2, 52.4)) -> List[Segment]:
    """
    Дати синтетичним ділянкам координати — ВИКЛЮЧНО щоб їх було де
    намалювати на карті.

    Це не геокодування: реальний кілометраж доріг сюди не підставлений і
    підставлений бути не може, бо відкритих даних прив'язки кілометражу
    немає. Точки розкидані в межах державного кордону детерміновано за
    seed, а прапорець `synthetic=True` лишається — саме він, а не
    зовнішній вигляд карти, каже, що це сценарій.

    Ділянки однієї дороги розміщуються вздовж спільної лінії, щоб карта
    не виглядала випадковим пилом і щоб було видно, що одиниця
    ранжування — відрізок, а не точка.
    """
    lon0, lat0, lon1, lat1 = bbox
    rng = np.random.default_rng(seed)
    roads = sorted({s.road_index for s in segments})
    anchors = {
        r: (float(rng.uniform(lon0, lon1 - 0.5)),
            float(rng.uniform(lat0, lat1 - 0.3)),
            float(rng.uniform(-np.pi, np.pi)))
        for r in roads
    }
    out: List[Segment] = []
    for s in segments:
        blon, blat, ang = anchors[s.road_index]
        # 0.1 км ділянки -> зсув уздовж напрямку дороги, пропорційний км
        t = (s.km_from % 60.0) / 60.0
        lon = blon + 0.45 * t * float(np.cos(ang))
        lat = blat + 0.28 * t * float(np.sin(ang))
        s.lon = float(np.clip(lon, lon0, lon1))
        s.lat = float(np.clip(lat, lat0, lat1))
        out.append(s)
    return out


def from_open_data(*_args, **_kw) -> List[Segment]:
    """
    Побудувати ділянки з реальних відкритих даних.

    Не реалізовано автоматично навмисно: усі чотири джерела потребують
    мережевого доступу, а частина — браузерної сесії. Реалізовувати
    завантажувач, який у цьому середовищі не можна перевірити, означало
    б віддати неперевірений код.
    """
    lines = ["Побудова ділянок з відкритих даних потребує мережі.",
             "Джерела (усі перевірені, ліцензії у docs/DATA.md):", ""]
    for k, (url, desc) in OPEN_DATA_SOURCES.items():
        lines += [f"  {k}", f"    {url}", f"    {desc}", ""]
    lines += ["Порядок:",
              "  1. Завантажити геометрію держдоріг і вибрати тестовий "
              "коридор (напр. 20 км однієї дороги).",
              "  2. Порізати його на ділянки по 100 м -> segment_id, "
              "road_index, km_from/km_to (через API KM+).",
              "  3. Приписати категорію (з реєстру) і ширину (з категорії).",
              "  4. Приєднати ДТП (просторове з'єднання в буфері), "
              "населення (GHS-POP у буфері 1 км), betweenness (граф "
              "Overture, networkx.betweenness_centrality).",
              "  5. Приписати кадри до ділянок за документованим правилом "
              "і зафіксувати його в docs/.",
              "",
              "Поки цього немає — використовуй synthetic() і ЗАЯВЛЯЙ це "
              "явно у звітах і в тексті роботи."]
    raise NotImplementedError("\n".join(lines))


# --------------------------------------------------------------------------- #
# Приписування дефектів до ділянок
# --------------------------------------------------------------------------- #

def assign_defects_round_robin(
    n_segments: int,
    defect_indices: Sequence[int],
    seed: int = 0,
    concentration: float = 1.6,
) -> Dict[int, List[int]]:
    """
    Документоване правило приписування дефектів до ділянок.

    Дефекти розподіляються нерівномірно (степеневий розподіл), бо в
    реальності пошкодження концентруються: кілька ділянок мають багато
    дефектів, більшість — мало. Рівномірний розподіл зробив би задачу
    ранжування штучно легкою і завищив би узгодженість рейтингів.

    concentration > 1 -> сильніша концентрація.
    ПРАВИЛО МУСИТЬ БУТИ ЗАФІКСОВАНЕ В ТЕКСТІ РОБОТИ.
    """
    rng = np.random.default_rng(seed)
    w = rng.pareto(concentration, n_segments) + 1.0
    w = w / w.sum()
    out: Dict[int, List[int]] = {i: [] for i in range(n_segments)}
    for d in defect_indices:
        out[int(rng.choice(n_segments, p=w))].append(int(d))
    return out


def save(segments: Sequence[Segment], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(
        [asdict(s) for s in segments], ensure_ascii=False, indent=2))


def load(path: Path) -> List[Segment]:
    return [Segment(**d) for d in json.loads(Path(path).read_text())]


def report(segments: Sequence[Segment]) -> str:
    from collections import Counter
    cats = Counter(s.category for s in segments)
    syn = sum(1 for s in segments if s.synthetic)
    lines = ["## Сценарний набір ділянок", "",
             f"- ділянок: **{len(segments)}**, довжина кожної "
             f"{segments[0].length_m:.0f} м" if segments else "- порожньо",
             f"- синтетичних: **{syn}** з {len(segments)}", ""]
    if syn:
        lines += ["> ⚠ Набір синтетичний. Геометрія, категорії та GIS-ознаки "
                  "згенеровані, а не взяті з відкритих даних. "
                  "Це треба заявити в тексті роботи явно. "
                  "Реальні джерела — `rdc.scenarios.OPEN_DATA_SOURCES`.", ""]
    lines += ["| Категорія | Ділянок | Інтенсивність (проксі), авт/добу |",
              "|---|---|---|"]
    for c in ROAD_CATEGORIES:
        sub = [s for s in segments if s.category == c]
        if not sub:
            continue
        lines.append(f"| {c} | {len(sub)} | "
                     f"{np.mean([s.aadt_proxy for s in sub]):.0f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    segs = synthetic(50)
    print(report(segs))
