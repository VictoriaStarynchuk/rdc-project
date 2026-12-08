

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Модель GSD
# --------------------------------------------------------------------------- #

@dataclass
class CameraSpec:
    """Параметри камери. sensor_width_mm та focal_mm — з EXIF або паспорта."""
    name: str
    sensor_width_mm: float
    focal_mm: float
    image_width_px: int

    def gsd_m(self, altitude_m: float) -> float:
        return (self.sensor_width_mm * altitude_m) / (
            self.focal_mm * self.image_width_px)


# Довідкові камери. DJI Phantom 4 Pro — найпоширеніша в літературі про
# UAV-обстеження покриття; використовується як апріорна для датасетів,
# де камера не вказана.
CAMERAS: Dict[str, CameraSpec] = {
    "dji_p4p": CameraSpec("DJI Phantom 4 Pro", 13.2, 8.8, 5472),
    "dji_mavic3": CameraSpec("DJI Mavic 3", 17.3, 12.29, 5280),
    "dji_m600_x5": CameraSpec("DJI M600 + Zenmuse X5", 17.3, 15.0, 4608),
}


@dataclass
class GsdPrior:
    """
    Апріорний розподіл GSD для датасету.

    mode:
      'known'    — GSD відомий з достатньою точністю; невизначеність лише
                   від барометричної висоти (rel_sd).
      'interval' — відомий лише діапазон висот; логнормальний апріор між
                   gsd_lo та gsd_hi.
      'unknown'  — нічого не відомо; широкий логнормальний апріор. Усі
                   метричні висновки для такого датасету мусять подаватися
                   ЛИШЕ як інтервали, і це треба заявити.
    """
    dataset: str
    mode: str
    gsd_m: Optional[float] = None
    gsd_lo_m: Optional[float] = None
    gsd_hi_m: Optional[float] = None
    rel_sd: float = 0.10          # барометрична висота DJI: +-1..3 м
    rationale: str = ""

    def sample(self, n: int, rng: Optional[np.random.Generator] = None
               ) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        if self.mode == "known":
            if self.gsd_m is None:
                raise ValueError(f"{self.dataset}: mode='known' без gsd_m")
            # логнормальний, щоб GSD не міг стати від'ємним
            sigma = math.sqrt(math.log(1.0 + self.rel_sd ** 2))
            mu = math.log(self.gsd_m) - sigma ** 2 / 2
            return rng.lognormal(mu, sigma, n)
        if self.mode in ("interval", "unknown"):
            lo = self.gsd_lo_m or 0.002
            hi = self.gsd_hi_m or 0.10
            if not (0 < lo < hi):
                raise ValueError(f"{self.dataset}: некоректний інтервал GSD")
            # логнормальний з 90% масою в [lo, hi]
            mu = (math.log(lo) + math.log(hi)) / 2
            sigma = (math.log(hi) - math.log(lo)) / (2 * 1.645)
            return rng.lognormal(mu, sigma, n)
        raise ValueError(f"невідомий mode={self.mode}")

    def summary(self) -> str:
        s = self.sample(20000)
        q = np.quantile(s, [0.05, 0.5, 0.95])
        return (f"{self.dataset}: mode={self.mode}  "
                f"GSD 5/50/95% = {q[0]*100:.2f} / {q[1]*100:.2f} / "
                f"{q[2]*100:.2f} см/px")


# Апріори для наших джерел. Кожен супроводжується обґрунтуванням —
# це те, що читатиме комісія.
GSD_PRIORS: Dict[str, GsdPrior] = {
    "uavpdd2023": GsdPrior(
        dataset="uavpdd2023", mode="known",
        gsd_m=CAMERAS["dji_p4p"].gsd_m(30.0), rel_sd=0.10,
        rationale="Висота 30 м задокументована в статті датасету. Камера в "
                  "статті не вказана — узято DJI Phantom 4 Pro як найбільш "
                  "поширену в цій літературі. rel_sd=0.10 відповідає "
                  "барометричній похибці DJI +-1..3 м на 30 м. "
                  "ПОТРІБНО: знайти реальні параметри камери в статті."),
    "rdd2022_china_drone": GsdPrior(
        dataset="rdd2022_china_drone", mode="interval",
        gsd_lo_m=0.004, gsd_hi_m=0.030,
        rationale="Платформа відома (DJI M600 Pro), висота в статті НЕ "
                  "вказана. Інтервал 0.4-3.0 см/px відповідає висотам "
                  "приблизно 10-70 м для типової камери цього класу."),
    "highrpd": GsdPrior(
        dataset="highrpd", mode="unknown",
        gsd_lo_m=0.005, gsd_hi_m=0.060,
        rationale="Назва датасету заявляє 'high-altitude', висота і камера "
                  "не задокументовані, кадри вже нарізані на 640x640. "
                  "Апріор навмисно широкий. Метричні висновки для цього "
                  "джерела подавати ЛИШЕ як інтервали."),
    "juris_drone": GsdPrior(
        dataset="juris_drone", mode="unknown",
        gsd_lo_m=0.003, gsd_hi_m=0.080,
        rationale="Немає жодних метаданих. Найширший апріор."),
}


def prior_for(dataset_key: str) -> GsdPrior:
    if dataset_key in GSD_PRIORS:
        return GSD_PRIORS[dataset_key]
    return GsdPrior(dataset=dataset_key, mode="unknown",
                    gsd_lo_m=0.003, gsd_hi_m=0.080,
                    rationale="Джерело не описане — застосовано типовий "
                              "широкий апріор.")


# --------------------------------------------------------------------------- #
# Вимірювання
# --------------------------------------------------------------------------- #

@dataclass
class Measurement:
    """Метрична характеристика одного дефекту з інтервалом."""
    cls_name: str
    geometry: str                 # 'linear' | 'area'
    area_m2: float                # медіана
    area_lo: float
    area_hi: float
    length_m: Optional[float] = None
    length_lo: Optional[float] = None
    length_hi: Optional[float] = None
    px_area: float = 0.0
    px_length: float = 0.0
    gsd_median_m: float = 0.0
    source: str = ""
    used_mask: bool = False

    def rel_width(self) -> float:
        return ((self.area_hi - self.area_lo) / self.area_m2
                if self.area_m2 > 0 else float("inf"))


def measure_detection(
    px_area: float,
    px_length: float,
    cls_name: str,
    geometry: str,
    prior: GsdPrior,
    used_mask: bool,
    n_mc: int = 20000,
    alpha: float = 0.10,
    rng: Optional[np.random.Generator] = None,
) -> Measurement:
    """
    Перевести піксельні величини в метричні, поширивши невизначеність GSD.

    Площа масштабується як GSD^2, довжина — як GSD. Саме тому невизначеність
    масштабу вдвічі болючіша для площі, ніж для довжини — і це видно в
    інтервалах, а не лишається неявним.
    """
    rng = rng or np.random.default_rng(0)
    g = prior.sample(n_mc, rng)
    lo_q, hi_q = alpha / 2, 1.0 - alpha / 2

    areas = px_area * g ** 2
    a_med = float(np.median(areas))
    a_lo, a_hi = (float(v) for v in np.quantile(areas, [lo_q, hi_q]))

    l_med = l_lo = l_hi = None
    if px_length > 0:
        lengths = px_length * g
        l_med = float(np.median(lengths))
        l_lo, l_hi = (float(v) for v in np.quantile(lengths, [lo_q, hi_q]))

    return Measurement(
        cls_name=cls_name, geometry=geometry,
        area_m2=a_med, area_lo=a_lo, area_hi=a_hi,
        length_m=l_med, length_lo=l_lo, length_hi=l_hi,
        px_area=px_area, px_length=px_length,
        gsd_median_m=float(np.median(g)),
        source=prior.dataset, used_mask=used_mask,
    )


def feasibility_report(camera: str = "dji_p4p",
                       altitudes_m: Sequence[float] = (10, 15, 30, 50, 80, 120)
                       ) -> str:
    """
    Таблиця метрологічної спроможності: що можна виміряти з якої висоти.
    Це готовий підрозділ роботи — саме він обґрунтовує вибір критеріїв.
    """
    cam = CAMERAS[camera]
    lines = [
        f"## Метрологічна спроможність — {cam.name}",
        "",
        f"Сенсор {cam.sensor_width_mm} мм, об'єктив {cam.focal_mm} мм, "
        f"{cam.image_width_px} px по ширині.",
        "",
        "Правила: похибка >= 1 GSD; об'єкт дрібніший за 2 GSD не вимірюється.",
        "",
        "| Висота, м | GSD, см/px | Ширина тріщини 6 мм (LTPP L/M) | "
        "Вибоїна 0.03 м² (ДСТУ 3587) | Глибина 4 см |",
        "|---|---|---|---|---|",
    ]
    for h in altitudes_m:
        gsd_cm = cam.gsd_m(h) * 100
        # ширина 6 мм = 0.6 см потребує 2*GSD <= 0.6 см
        crack_ok = "так" if 2 * gsd_cm <= 0.6 else "НІ"
        # площа 0.03 м² = 300 см²; скільки це пікселів
        px = 300.0 / (gsd_cm ** 2)
        area_ok = f"так (~{px:.0f} px)" if px >= 100 else f"НІ (~{px:.0f} px)"
        depth_ok = "лише SfM, ±1 см" if h <= 15 else "НІ"
        lines.append(f"| {h:.0f} | {gsd_cm:.2f} | {crack_ok} | {area_ok} | "
                     f"{depth_ok} |")
    lines += [
        "",
        "**Висновок для роботи.** Ширина тріщин недосяжна на будь-якій "
        "продуктивній висоті: 6-мм межа вимагає GSD <= 3 мм, тобто висоти "
        "близько 10 м. Площа вибоїни надійно вимірюється до ~50 м. "
        "Глибина — лише за протоколом низьковисотної SfM (<= 15 м, "
        "перекриття >= 80%), з точністю ±1 см і порогом виявлення ~2.5 см; "
        "без власного польоту вона поза межами роботи.",
        "",
        "Тому первинними критеріями критичності обрано площу, довжину, "
        "кількість і щільність — величини, що вимірюються надійно.",
    ]
    return "\n".join(lines)


def priors_report() -> str:
    lines = ["## Апріорні розподіли GSD за джерелами", ""]
    for k in ("uavpdd2023", "rdd2022_china_drone", "highrpd", "juris_drone"):
        p = GSD_PRIORS[k]
        lines += [f"### {k}", "", f"- {p.summary()}",
                  f"- обґрунтування: {p.rationale}", ""]
    lines += [
        "Невизначеність GSD поширюється методом Монте-Карло (JCGM 101:2008) "
        "разом з рештою невизначеностей. Площа масштабується як GSD², тож "
        "10% невизначеності масштабу дає ~21% невизначеності площі — це "
        "видно в інтервалах, а не лишається неявним.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(feasibility_report())
    print()
    print(priors_report())
