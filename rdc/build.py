

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .taxonomy import DATASETS, classes_for
from .tile import read_yolo_labels

SPLITS = ("train", "val", "test")


@dataclass
class BuildReport:
    variant: str
    classes: List[str]
    counts: Dict[str, int] = field(default_factory=dict)          # спліт -> зображень
    boxes: Dict[str, Counter] = field(default_factory=dict)       # спліт -> клас -> рамок
    groups: Dict[str, int] = field(default_factory=dict)          # спліт -> груп
    sources: Dict[str, Counter] = field(default_factory=dict)     # спліт -> датасет -> зображень
    leakage_check: str = ""

    def to_markdown(self) -> str:
        names = self.classes
        lines = [
            "# Склад уніфікованого датасету",
            "",
            f"Таксономія: `{self.variant}` — {', '.join(names)}",
            "",
            "| Спліт | Зображень | Груп | " + " | ".join(names) + " |",
            "|---|---|---|" + "---|" * len(names),
        ]
        for s in SPLITS:
            if s not in self.counts:
                continue
            row = [s, str(self.counts[s]), str(self.groups.get(s, 0))]
            row += [str(self.boxes.get(s, Counter()).get(i, 0))
                    for i in range(len(names))]
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "## Джерела по сплітах", ""]
        for s in SPLITS:
            if s not in self.sources:
                continue
            items = ", ".join(f"{k}={v}" for k, v in
                              self.sources[s].most_common())
            lines.append(f"- **{s}**: {items}")
        lines += ["", "## Перевірка протікання", "", self.leakage_check]
        return "\n".join(lines)


def group_of(filename: str) -> str:
    """
    Ключ групи для спліту без протікання.

    Формат імені після rdc.convert: '<dataset>__<stem>'
    після rdc.tile:                 '<dataset>__<stem>_tileXXXXX_YYYYY'

    Групою є (датасет, вихідний кадр). Тайли одного кадру мають однакову групу.
    """
    stem = Path(filename).stem
    stem = re.sub(r"_tile\d+_\d+$", "", stem)          # знімаємо суфікс тайла
    if "__" in stem:
        ds, rest = stem.split("__", 1)
    else:
        ds, rest = "unknown", stem

    spec = DATASETS.get(ds)
    if spec is not None and spec.group_regex:
        m = re.match(spec.group_regex, rest)
        if m and m.groupdict().get("group"):
            return f"{ds}::{m.group('group')}"
    return f"{ds}::{rest}"


def dataset_of(filename: str) -> str:
    stem = Path(filename).stem
    return stem.split("__", 1)[0] if "__" in stem else "unknown"


def split_groups(
    groups: Sequence[str],
    group_labels: Dict[str, Counter],
    n_classes: int,
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, str]:
    """
    Розподілити ГРУПИ по сплітах, намагаючись зберегти розподіл класів.

    Жадібний алгоритм: групи сортуються за спаданням кількості рамок і
    кожна віддається спліту з найбільшим відносним дефіцитом. Це не
    оптимально, але для сильно незбалансованих класів (PH зустрічається
    у ~10 разів рідше за LC) працює помітно краще за випадковий спліт.
    """
    rng = random.Random(seed)
    gs = list(groups)
    rng.shuffle(gs)
    gs.sort(key=lambda g: -sum(group_labels.get(g, Counter()).values()))

    total = Counter()
    for g in gs:
        total.update(group_labels.get(g, Counter()))

    target = {s: {c: total.get(c, 0) * r for c in range(n_classes)}
              for s, r in zip(SPLITS, ratios)}
    have: Dict[str, Counter] = {s: Counter() for s in SPLITS}
    n_have = Counter()
    n_target = {s: len(gs) * r for s, r in zip(SPLITS, ratios)}

    assign: Dict[str, str] = {}
    for g in gs:
        lab = group_labels.get(g, Counter())

        def deficit(s: str) -> float:
            if not lab:  # порожня група — балансуємо просто за кількістю
                return n_target[s] - n_have[s]
            d = 0.0
            for c in range(n_classes):
                t = target[s][c]
                if t > 0:
                    d += (t - have[s].get(c, 0)) / t * lab.get(c, 0)
            return d

        best = max(SPLITS, key=deficit)
        assign[g] = best
        have[best].update(lab)
        n_have[best] += 1

    return assign


def build(
    staged_dirs: Sequence[Path],
    out_root: Path,
    variant: str = "fine5",
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    link: bool = True,
    forbid_in_train: Sequence[str] = ("rdd2022_china_drone",),
    clean: bool = True,
) -> BuildReport:
    """
    Зібрати проконвертовані (і за потреби нарізані) каталоги в один датасет
    із груповим сплітом.

    staged_dirs: каталоги у розкладці <dir>/images, <dir>/labels
    link: створювати симлінки замість копій (економить десятки ГБ)
    """
    names = classes_for(variant)
    rep = BuildReport(variant=variant, classes=names)

    # 1) зібрати всі файли та статистику по групах
    all_imgs: List[Path] = []
    for d in staged_dirs:
        idir = d / "images"
        if not idir.exists():
            continue
        all_imgs.extend(sorted(p for p in idir.iterdir()
                               if p.suffix.lower() in (".jpg", ".jpeg", ".png")))
    if not all_imgs:
        raise RuntimeError(f"У {staged_dirs} не знайдено зображень")

    group_labels: Dict[str, Counter] = defaultdict(Counter)
    group_files: Dict[str, List[Path]] = defaultdict(list)
    for img in all_imgs:
        g = group_of(img.name)
        group_files[g].append(img)
        lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
        for cls, *_ in read_yolo_labels(lbl):
            group_labels[g][cls] += 1

    # 2) відкладені датасети — цілком у test
    forbidden = set(forbid_in_train)
    holdout = [g for g in group_files if g.split("::", 1)[0] in forbidden]
    normal = [g for g in group_files if g.split("::", 1)[0] not in forbidden]

    assign = split_groups(normal, group_labels, len(names), ratios, seed)
    for g in holdout:
        assign[g] = "test"

    # 3) розкласти файли
    #
    # Каталоги сплітів ОЧИЩУЮТЬСЯ. Без цього повторний запуск із іншими
    # параметрами нарізки накладався на попередній результат: тайли, що
    # змінили спліт між прогонами, залишалися в обох каталогах одночасно —
    # тобто прямий витік train/val, непомітний зі звіту.
    if clean:
        for s in SPLITS:
            d = out_root / s
            if d.exists():
                shutil.rmtree(d)
    for s in SPLITS:
        (out_root / s / "images").mkdir(parents=True, exist_ok=True)
        (out_root / s / "labels").mkdir(parents=True, exist_ok=True)

    rep.counts = {s: 0 for s in SPLITS}
    rep.groups = {s: 0 for s in SPLITS}
    rep.boxes = {s: Counter() for s in SPLITS}
    rep.sources = {s: Counter() for s in SPLITS}

    for g, files in group_files.items():
        s = assign[g]
        rep.groups[s] += 1
        for img in files:
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
            ti = out_root / s / "images" / img.name
            tl = out_root / s / "labels" / f"{img.stem}.txt"
            if not ti.exists():
                if link:
                    ti.symlink_to(img.resolve())
                else:
                    shutil.copy2(img, ti)
            if lbl.exists():
                if not tl.exists():
                    if link:
                        tl.symlink_to(lbl.resolve())
                    else:
                        shutil.copy2(lbl, tl)
            else:
                tl.write_text("")
            rep.counts[s] += 1
            rep.sources[s][dataset_of(img.name)] += 1
            for cls, *_ in read_yolo_labels(lbl):
                rep.boxes[s][cls] += 1

    # 4) перевірка протікання
    #
    # Попередня версія перебирала `assign` — словник, де кожен ключ за
    # визначенням має рівно одне значення. Умова `g in seen and seen[g] != s`
    # не могла спрацювати НІКОЛИ, тому перевірка завжди друкувала нуль.
    # Вона перевіряла НАМІР (план розподілу), а не РЕЗУЛЬТАТ (те, що
    # опинилось на диску). Саме через це накладення двох прогонів
    # залишалося невидимим.
    #
    # Тепер перевіряються фактичні імена файлів у каталогах сплітів.
    on_disk: Dict[str, set] = {
        s: {p.name for p in (out_root / s / "images").iterdir()}
        for s in SPLITS
    }
    overlaps: Dict[Tuple[str, str], int] = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            n = len(on_disk[a] & on_disk[b])
            if n:
                overlaps[(a, b)] = n

    # Та сама група у двох сплітах — перевіряється за іменами файлів,
    # а не за планом розподілу.
    group_split: Dict[str, set] = defaultdict(set)
    for s in SPLITS:
        for name in on_disk[s]:
            group_split[group_of(name)].add(s)
    bad = [g for g, ss in group_split.items() if len(ss) > 1]

    train_forbidden = [g for g in group_files
                       if assign[g] == "train"
                       and g.split("::", 1)[0] in forbidden]
    msgs = []
    msgs.append(f"- файлів на диску: train={len(on_disk['train'])}, "
                f"val={len(on_disk['val'])}, test={len(on_disk['test'])}; "
                f"унікальних {len(set().union(*on_disk.values()))}")
    if overlaps:
        det = ", ".join(f"{a}∩{b}={n}" for (a, b), n in overlaps.items())
        msgs.append(f"- **ПОМИЛКА ПРОТІКАННЯ**: ті самі файли у двох "
                    f"сплітах: {det}")
    else:
        msgs.append("- спільних файлів між сплітами немає — OK")
    msgs.append(f"- груп усього: {len(group_files)}; "
                f"груп у двох сплітах одночасно: {len(bad)}")
    if train_forbidden:
        msgs.append(f"- **ПОМИЛКА**: відкладені датасети потрапили в train: "
                    f"{sorted(set(g.split('::')[0] for g in train_forbidden))}")
    else:
        msgs.append(f"- відкладені датасети ({', '.join(sorted(forbidden))}) "
                    f"у train відсутні — OK")
    rep.leakage_check = "\n".join(msgs)

    # 5) data.yaml для Ultralytics
    (out_root / "data.yaml").write_text(
        "# Згенеровано rdc.build — не редагувати вручну\n"
        f"path: {out_root.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"nc: {len(names)}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    (out_root / "split_assignment.json").write_text(
        json.dumps(assign, ensure_ascii=False, indent=2))
    (out_root / "DATASET_REPORT.md").write_text(rep.to_markdown())

    # Витік — не попередження, а підстава зупинитись: навчання на такому
    # датасеті дає завищену метрику, яку потім неможливо захистити.
    if overlaps or bad:
        raise RuntimeError(
            "Витік між сплітами: "
            + ", ".join(f"{a}∩{b}={n}" for (a, b), n in overlaps.items())
            + (f"; груп у двох сплітах: {len(bad)}" if bad else "")
            + f". Звіт: {out_root / 'DATASET_REPORT.md'}")

    return rep
