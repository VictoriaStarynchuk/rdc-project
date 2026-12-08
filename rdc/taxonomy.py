

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


FINE_CLASSES: List[str] = ["LC", "TC", "AC", "PH", "RP"]

FINE_META: Dict[str, Dict[str, str]] = {
    "LC": {
        "ua": "Поздовжня тріщина",
        "en": "Longitudinal crack",
        "geometry": "linear",      # міра — довжина
        "ltpp": "type 4",
    },
    "TC": {
        "ua": "Поперечна тріщина",
        "en": "Transverse crack",
        "geometry": "linear",
        "ltpp": "type 6",
    },
    "AC": {
        "ua": "Сітка тріщин (алігаторна / блочна)",
        "en": "Alligator / block cracking",
        "geometry": "area",        # міра — площа
        "ltpp": "type 1",
    },
    "PH": {
        "ua": "Вибоїна",
        "en": "Pothole",
        "geometry": "area",
        "ltpp": "type 8",
    },
    "RP": {
        "ua": "Латка / ремонт",
        "en": "Patch / repair",
        "geometry": "area",
        "ltpp": "type 7",
    },
}



COARSE_CLASSES: List[str] = ["LINEAR", "NETWORK", "HOLE"]

FINE_TO_COARSE: Dict[str, Optional[str]] = {
    "LC": "LINEAR",
    "TC": "LINEAR",
    "AC": "NETWORK",
    "PH": "HOLE",
    "RP": None,   # латка не є руйнуванням; у COARSE відсутня
}



MASKER_ROUTE: Dict[str, str] = {
    "LC": "crack_unet",   # khanhha UNet_VGG16, IoU 0.4687
    "TC": "crack_unet",
    "AC": "sam",          # сітка — площинна структура
    "PH": "sam",          # SAM 2.1 box-prompt, сильна сторона
    "RP": "sam",
}


TILE_MIN_VISIBILITY: Dict[str, float] = {
    "LC": 0.10,   # протяжний; метрика — ширина й довжина
    "TC": 0.10,
    "AC": 0.20,   # сітка: площа важлива, але об'єкт протяжний
    "PH": 0.35,   # площа прив'язана до межі 0.03 м² — обрізок бреше
    "RP": 0.35,
}

# COARSE успадковує поріг від найсуворішого з підпорядкованих FINE-класів,
# щоб грубий етап A не був м'якшим за точний етап B.
COARSE_MIN_VISIBILITY: Dict[str, float] = {
    "LINEAR": 0.10,
    "NETWORK": 0.20,
    "HOLE": 0.35,
}


def min_visibility_for(variant: str = "fine5") -> List[float]:
    """
    Пороги видимості у порядку індексів класів обраної таксономії.

    Повертає список, індексований так само, як мітки YOLO, тому
    tile.clip_boxes_to_tile може брати поріг за cls без пошуку за іменем.
    """
    names = classes_for(variant)
    table = COARSE_MIN_VISIBILITY if variant == "coarse3" else TILE_MIN_VISIBILITY
    missing = [n for n in names if n not in table]
    if missing:
        raise KeyError(
            f"TILE_MIN_VISIBILITY не покриває класи {missing} "
            f"варіанта '{variant}' — додай їх явно, а не через default")
    return [float(table[n]) for n in names]


def visibility_rationale() -> str:
    """Текст для розділу роботи — чому пороги саме такі."""
    rows = "\n".join(
        f"  {c:3s} -> {TILE_MIN_VISIBILITY[c]:.2f}  ({FINE_TO_COARSE.get(c) or '—'})"
        for c in FINE_CLASSES)
    return (
        "Поріг видимості при нарізці задано по класах, а не одним числом:\n"
        f"{rows}\n"
        "Обґрунтування: (а) для об'єкта довжиною L максимальна досяжна "
        "видимість дорівнює T/L, тому єдиний поріг 0.35 при тайлі 640 px "
        "робить мітку недосяжною для всіх об'єктів довших за 1829 px; "
        "(б) поріг має відповідати вимірюваній величині — для PH/RP це "
        "площа, прив'язана до межі 0.03 м² (ДСТУ 3587), для LC/TC — ширина "
        "й довжина, де фрагмент залишається валідним зразком; "
        "(в) інференс ріже тією ж сіткою, тож фрагменти на вході моделі "
        "неминучі, і навчання має їм відповідати."
    )


@dataclass
class DatasetSpec:
    """Опис одного джерела даних та його відображення в таксономію."""

    key: str
    name: str
    url: str
    license: str
    n_images: Optional[int]
    ann_format: str                  # voc | yolo | coco
    domain: str                      # aerial_nadir | aerial_unknown | dashcam
    level: str                       # fine | coarse
    class_map: Dict[str, Optional[str]]   # власна назва -> клас таксономії або None (відкинути)
    role: str                        # pretrain_coarse | train_fine | holdout_shift | eval_only | excluded
    notes: str = ""
    audit_required: bool = False
    group_regex: Optional[str] = None  # для групового спліту (уникнення протікання тайлів)

    def dropped(self) -> List[str]:
        return [k for k, v in self.class_map.items() if v is None]

    def targets(self) -> List[str]:
        return sorted({v for v in self.class_map.values() if v is not None})


# --------------------------------------------------------------------------- #
# Реєстр джерел
# --------------------------------------------------------------------------- #

DATASETS: Dict[str, DatasetSpec] = {}


def _reg(spec: DatasetSpec) -> None:
    DATASETS[spec.key] = spec


_reg(DatasetSpec(
    key="highrpd",
    name="HighRPD (high-altitude drone road pavement distress)",
    url="https://data.mendeley.com/datasets/sywswj7djj/1",
    license="UNVERIFIED (Data in Brief — очікувано CC BY 4.0; ПЕРЕВІРИТИ)",
    n_images=11696,
    ann_format="yolo",
    domain="aerial_nadir",
    level="coarse",
    class_map={"line": "LINEAR", "block": "NETWORK", "pit": "HOLE"},
    role="pretrain_coarse",
    notes=(
        "Найбільше аерознімкове джерело. Уже нарізане на 640x640, тож тайли "
        "одного вихідного кадру можуть протікати між сплітами — обов'язково "
        "груповий спліт, якщо в іменах файлів є ознака батьківського кадру."
    ),
    group_regex=r"^(?P<group>[^_]+)",
))

_reg(DatasetSpec(
    key="uavpdd2023",
    name="UAV-PDD2023",
    url="https://zenodo.org/records/8429208",
    license="CC BY 4.0",
    n_images=2440,
    ann_format="voc",
    domain="aerial_nadir",
    level="fine",
    class_map={
        "longitudinal crack": "LC",
        "transverse crack": "TC",
        "alligator crack": "AC",
        "oblique crack": "LC",   # РІШЕННЯ: див. notes
        "pothole": "PH",
        "repair": "RP",
        # короткі варіанти, що зустрічаються в XML
        "LC": "LC", "TC": "TC", "AC": "AC", "OC": "LC", "PH": "PH", "RP": "RP",
    },
    role="train_fine",
    notes=(
        "Висота 30 м задокументована — єдине джерело з відомою висотою, тому "
        "саме воно є опорним для метричного шару L1. "
        "РІШЕННЯ ЩОДО 'oblique crack': відображено в LC. Обґрунтування — "
        "похила тріщина є одиночною лінійною тріщиною і вимірюється так само "
        "(за довжиною); окремий клас мав би дані лише з одного датасету, що "
        "внесло б систематичний зсув. Рішення оформлене як параметр і може "
        "бути переглянуте (див. TAXONOMY_VARIANTS)."
    ),
    group_regex=r"^(?P<group>.+?)_tile\d+",
))

_reg(DatasetSpec(
    key="rdd2022_china_drone",
    name="RDD2022 — China_Drone (DJI M600 Pro)",
    url="https://github.com/sekilab/RoadDamageDetector",
    license="CC BY-SA 4.0",
    n_images=2401,
    ann_format="voc",
    domain="aerial_nadir",
    level="fine",
    class_map={"D00": "LC", "D10": "TC", "D20": "AC", "D40": "PH",
               "D43": None, "D44": None, "D50": None},
    role="holdout_shift",
    notes=(
        "ЦІЛЬОВА ОБЛАСТЬ експерименту з перенесення домену. Ті самі визначення "
        "класів, той самий протокол розмітки і та сама команда кураторів, що й "
        "у наземних підмножинах RDD2022 — змінюється ЛИШЕ ракурс. Це єдина "
        "пара датасетів у цій області, що ізолює ракурс так чисто. "
        "ПОВНІСТЮ ВІДКЛАДЕНО: не використовувати в навчанні."
    ),
))

_reg(DatasetSpec(
    key="rdd2022_ground",
    name="RDD2022 — наземні підмножини (Japan/India/Czech/Norway/US/MotorBike)",
    url="https://github.com/sekilab/RoadDamageDetector",
    license="CC BY-SA 4.0",
    n_images=45019,
    ann_format="voc",
    domain="dashcam",
    level="fine",
    class_map={"D00": "LC", "D10": "TC", "D20": "AC", "D40": "PH",
               "D43": None, "D44": None, "D50": None},
    role="pretrain_fine",
    notes="ВИХІДНА область експерименту з перенесення домену.",
))

_reg(DatasetSpec(
    key="juris_drone",
    name="Road Damage Dataset (JURIS DRONE, Roboflow Universe)",
    url="https://universe.roboflow.com/juris-drone/road-damage-dataset-8jvz5-zrjf5",
    license="CC BY 4.0",
    n_images=4915,
    ann_format="yolo",
    domain="aerial_unknown",
    level="fine",
    class_map={
        "Pothole": "PH",
        "Alligator": "AC",
        "Longitudinal-Crack": "LC",
        "Lateral-Crack": "TC",       # 'lateral' = поперечна
        "Edge Cracking": "LC",       # краєва тріщина — лінійна, вздовж кромки
        "Ravelling": None,           # вилущування — текстурний дефект, поза таксономією
        "Rutting": None,             # колійність — поза межами (недосяжна з аерознімка)
        "Striping": None,            # дорожня розмітка — не дефект (клас-плутанина)
    },
    role="train_fine",
    notes=(
        "УВАГА: немає опису проєкту, висоти зйомки й метаданих; baseline "
        "YOLOv11 дає лише mAP@50 = 46.1% на 8 класах, що вказує на шумну "
        "розмітку або сильний дисбаланс. ОБОВ'ЯЗКОВО проаудитувати випадкові "
        "200 зображень (scripts/audit_dataset.py) перед включенням у навчання."
    ),
    audit_required=True,
))

_reg(DatasetSpec(
    key="syadil",
    name="Road Damage Classification (Drone) — syadil",
    url="https://universe.roboflow.com/syadil/road-damage-classification-drone",
    license="CC BY 4.0",
    n_images=100,
    ann_format="yolo",
    domain="aerial_nadir",
    level="fine",
    class_map={
        "Longitudinal Crack": "LC",
        "Transverse Crack": "TC",
        "Alligator Crack": "AC",
        "Pathole": "PH",             # орфографія джерела
    },
    role="eval_only",
    notes="Лише 100 зображень — замало для навчання; використовується як "
          "незалежний зріз для оцінювання (інша команда розмітки).",
))

_reg(DatasetSpec(
    key="droan",
    name="Drone_Data — droan",
    url="https://universe.roboflow.com/droan/drone_data-vad0p",
    license="CC BY 4.0",
    n_images=1083,
    ann_format="yolo",
    domain="aerial_unknown",
    level="fine",
    class_map={"d1": None, "d2": None, "d3": None},
    role="excluded",
    notes=(
        "ВИКЛЮЧЕНО ЗА ЗАМОВЧУВАННЯМ. Назви класів d1/d2/d3 не мають "
        "семантики; включення без аудиту зробило б таксономію неперевіреною. "
        "Щоб задіяти: проаудитувати 100 зображень, встановити відповідність "
        "d1/d2/d3 -> LC/TC/AC/PH, дописати class_map і зняти role='excluded'."
    ),
    audit_required=True,
))

_reg(DatasetSpec(
    key="ladi_v2",
    name="LADI v2 — Low Altitude Disaster Imagery",
    url="https://huggingface.co/datasets/MITLL/LADI-v2-dataset",
    license="MIT",
    n_images=9963,
    ann_format="multilabel",
    domain="aerial_nadir",
    level="scene",
    class_map={"roads_damage": "SCENE_ROAD_DAMAGE", "roads": "SCENE_ROAD"},
    role="scene_triage",
    notes=(
        "ІНША ЗАДАЧА: багатозначна класифікація рівня кадру, не детекція. "
        "Роль у системі — попередній фільтр релевантності кадру ('чи є на "
        "цьому аерокадрі пошкоджена дорога взагалі') перед детекцією. "
        "Цінність: реальна аерозйомка Civil Air Patrol, мітки за критеріями "
        "оцінювання шкоди FEMA, потрійна розмітка з голосуванням більшості, "
        "MIT-ліцензія. Baseline у статті (arXiv 2406.02780): Swin v2 Large, "
        "92.6% mAP."
    ),
))


# --------------------------------------------------------------------------- #
# Варіанти таксономії (для абляції)
# --------------------------------------------------------------------------- #

TAXONOMY_VARIANTS: Dict[str, Dict[str, object]] = {
    "fine5": {
        "classes": FINE_CLASSES,
        "desc": "Основна: LC, TC, AC, PH, RP",
    },
    "fine4": {
        "classes": ["LC", "TC", "AC", "PH"],
        "desc": "Без класу латок — прямо порівнянна з RDD2022 D00/D10/D20/D40",
    },
    "coarse3": {
        "classes": COARSE_CLASSES,
        "desc": "Грубий рівень, сумісний з HighRPD — для етапу передтренування",
    },
    "linear_merged": {
        "classes": ["LIN", "AC", "PH", "RP"],
        "desc": "Абляція: LC+TC об'єднані. Перевіряє, чи модель узагалі "
                "відрізняє орієнтацію тріщини на аерознімку",
    },
}


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #

def classes_for(variant: str = "fine5") -> List[str]:
    if variant not in TAXONOMY_VARIANTS:
        raise KeyError(f"Невідомий варіант таксономії: {variant}. "
                       f"Доступні: {sorted(TAXONOMY_VARIANTS)}")
    return list(TAXONOMY_VARIANTS[variant]["classes"])  # type: ignore[arg-type]


def class_index(variant: str = "fine5") -> Dict[str, int]:
    return {c: i for i, c in enumerate(classes_for(variant))}


def project(label: str, variant: str = "fine5") -> Optional[str]:
    """Спроєктувати клас рівня FINE у заданий варіант таксономії."""
    if variant in ("fine5",):
        return label if label in FINE_CLASSES else None
    if variant == "fine4":
        return label if label in ("LC", "TC", "AC", "PH") else None
    if variant == "coarse3":
        return FINE_TO_COARSE.get(label)
    if variant == "linear_merged":
        return {"LC": "LIN", "TC": "LIN", "AC": "AC", "PH": "PH", "RP": "RP"}.get(label)
    raise KeyError(variant)


def map_source_label(dataset_key: str, raw_label: str,
                     variant: str = "fine5") -> Optional[int]:
    """
    Власна назва класу в датасеті -> індекс класу в цільовій таксономії.

    Повертає None, якщо клас має бути відкинутий (нерелевантний, поза
    межами задачі, або відсутній у цьому варіанті таксономії).
    """
    spec = DATASETS[dataset_key]
    tgt = spec.class_map.get(raw_label)
    if tgt is None:
        # спроба нечутливого до регістру пошуку — XML/YAML джерел це часто треба
        lowered = {k.lower(): v for k, v in spec.class_map.items()}
        tgt = lowered.get(raw_label.strip().lower())
    if tgt is None:
        return None

    # джерела рівня coarse не проєктуються у fine — це і є суть розділення
    if spec.level == "coarse" and variant != "coarse3":
        return None
    if spec.level == "fine" and variant != "coarse3":
        tgt2 = project(tgt, variant)
    elif spec.level == "fine" and variant == "coarse3":
        tgt2 = FINE_TO_COARSE.get(tgt)
    else:
        tgt2 = tgt  # coarse -> coarse3

    if tgt2 is None:
        return None
    idx = class_index(variant)
    return idx.get(tgt2)


def datasets_by_role(role: str) -> List[DatasetSpec]:
    return [s for s in DATASETS.values() if s.role == role]


def validate() -> Tuple[List[str], List[str]]:
    """
    Самоперевірка таксономії.

    Повертає (errors, warnings).
      errors   — порушення цілісності, які роблять конвейер неправильним;
      warnings — те, що вимагає рішення людини (наприклад непроаудитований
                 датасет у навчанні), але не є технічною помилкою.
    """
    errors: List[str] = []
    warnings: List[str] = []

    for c in FINE_CLASSES:
        if c not in FINE_META:
            errors.append(f"FINE клас {c} не має метаданих у FINE_META")
        if c not in FINE_TO_COARSE:
            errors.append(f"FINE клас {c} не має відображення в COARSE")
        if c not in MASKER_ROUTE:
            errors.append(f"FINE клас {c} не має маршруту стадії масок")
        if c not in TILE_MIN_VISIBILITY:
            errors.append(f"FINE клас {c} не має порога видимості при нарізці")

    for c in COARSE_CLASSES:
        if c not in COARSE_MIN_VISIBILITY:
            errors.append(f"COARSE клас {c} не має порога видимості")

    # COARSE не може бути м'якшим за найсуворіший підпорядкований FINE:
    # інакше етап A навчався б на мітках, яких етап B не прийняв би.
    for fine, coarse in FINE_TO_COARSE.items():
        if coarse is None:
            continue
        if COARSE_MIN_VISIBILITY.get(coarse, 0.0) > TILE_MIN_VISIBILITY.get(fine, 1.0):
            errors.append(
                f"поріг видимості COARSE {coarse}="
                f"{COARSE_MIN_VISIBILITY[coarse]} суворіший за FINE {fine}="
                f"{TILE_MIN_VISIBILITY[fine]} — етапи A і B розузгоджені")

    for v in list(TILE_MIN_VISIBILITY.values()) + list(COARSE_MIN_VISIBILITY.values()):
        if not (0.0 < v <= 1.0):
            errors.append(f"поріг видимості {v} поза межами (0, 1]")

    for cv in FINE_TO_COARSE.values():
        if cv is not None and cv not in COARSE_CLASSES:
            errors.append(f"COARSE клас {cv} відсутній у COARSE_CLASSES")

    allowed = set(FINE_CLASSES) | set(COARSE_CLASSES) | {
        "SCENE_ROAD_DAMAGE", "SCENE_ROAD"}
    for key, spec in DATASETS.items():
        if spec.level not in ("fine", "coarse", "scene"):
            errors.append(f"{key}: невідомий level={spec.level}")
        for raw, tgt in spec.class_map.items():
            if tgt is not None and tgt not in allowed:
                errors.append(
                    f"{key}: клас '{raw}' відображено у невідоме '{tgt}'")
        if spec.audit_required and spec.role not in ("excluded",):
            warnings.append(
                f"{key}: audit_required=True, а role='{spec.role}'. "
                f"Проведи аудит розмітки (scripts/audit_dataset.py) або "
                f"встанови role='excluded'.")

    return errors, warnings


def report() -> str:
    """Текстовий звіт про склад таксономії — для розділу роботи."""
    lines: List[str] = []
    lines.append("ТАКСОНОМІЯ ДЕФЕКТІВ — ЗВЕДЕННЯ")
    lines.append("=" * 78)
    lines.append("")
    lines.append(f"FINE ({len(FINE_CLASSES)}): " + ", ".join(FINE_CLASSES))
    for c in FINE_CLASSES:
        m = FINE_META[c]
        coarse = FINE_TO_COARSE[c] or "—"
        lines.append(f"  {c:3s}  {m['ua']:38s} geom={m['geometry']:6s} "
                     f"LTPP {m['ltpp']:8s} -> {coarse}")
    lines.append("")
    lines.append(f"COARSE ({len(COARSE_CLASSES)}): " + ", ".join(COARSE_CLASSES))
    lines.append("")
    lines.append("ДЖЕРЕЛА ДАНИХ")
    lines.append("-" * 78)
    by_role: Dict[str, List[DatasetSpec]] = {}
    for s in DATASETS.values():
        by_role.setdefault(s.role, []).append(s)
    for role in ("pretrain_coarse", "pretrain_fine", "train_fine",
                 "holdout_shift", "eval_only", "scene_triage", "excluded"):
        for s in by_role.get(role, []):
            n = f"{s.n_images:,}".replace(",", " ") if s.n_images else "?"
            lines.append(f"[{role}] {s.name}")
            lines.append(f"    зобр. {n:>8s}  формат {s.ann_format:10s} "
                         f"домен {s.domain:15s} рівень {s.level}")
            lines.append(f"    ліцензія: {s.license}")
            lines.append(f"    класи -> {', '.join(s.targets()) or '—'}")
            if s.dropped():
                lines.append(f"    відкинуто: {', '.join(s.dropped())}")
            if s.audit_required:
                lines.append("    !! ПОТРІБЕН АУДИТ РОЗМІТКИ")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    errs, warns = validate()
    print(report())
    if errs:
        print("ПОМИЛКИ ЦІЛІСНОСТІ:")
        for p in errs:
            print("  -", p)
    if warns:
        print("ПОПЕРЕДЖЕННЯ (потрібне рішення):")
        for p in warns:
            print("  -", p)
    if not errs and not warns:
        print("Самоперевірка таксономії: OK")
