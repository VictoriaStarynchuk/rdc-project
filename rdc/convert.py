

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .taxonomy import DATASETS, classes_for, map_source_label

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


@dataclass
class ConvertStats:
    dataset: str
    variant: str
    images_in: int = 0
    images_out: int = 0
    images_empty: int = 0          # без жодної анотації після відображення
    boxes_in: int = 0
    boxes_out: int = 0
    per_class: Counter = field(default_factory=Counter)
    dropped_labels: Counter = field(default_factory=Counter)
    unknown_labels: Counter = field(default_factory=Counter)
    degenerate_boxes: int = 0      # нульова площа / поза кадром

    def summary(self) -> str:
        names = classes_for(self.variant)
        lines = [
            f"[{self.dataset}] варіант={self.variant}",
            f"  зображень: {self.images_in} -> {self.images_out} "
            f"(порожніх після відображення: {self.images_empty})",
            f"  рамок:     {self.boxes_in} -> {self.boxes_out} "
            f"(вироджених відкинуто: {self.degenerate_boxes})",
        ]
        if self.per_class:
            dist = ", ".join(
                f"{names[i]}={n}" for i, n in sorted(self.per_class.items()))
            lines.append(f"  розподіл:  {dist}")
        if self.dropped_labels:
            lines.append("  відкинуто за таксономією: " + ", ".join(
                f"{k}={v}" for k, v in self.dropped_labels.most_common()))
        if self.unknown_labels:
            lines.append("  !! НЕВІДОМІ КЛАСИ: " + ", ".join(
                f"{k}={v}" for k, v in self.unknown_labels.most_common()))
        return "\n".join(lines)


def _iter_images(root: Path) -> List[Path]:
    out: List[Path] = []
    for ext in IMG_EXT:
        out.extend(root.rglob(f"*{ext}"))
    return sorted(set(out))


def _to_yolo(xmin: float, ymin: float, xmax: float, ymax: float,
             w: int, h: int) -> Optional[Tuple[float, float, float, float]]:
    """Абсолютний VOC-бокс -> нормалізований YOLO. None, якщо вироджений."""
    xmin, xmax = max(0.0, min(xmin, xmax)), min(float(w), max(xmin, xmax))
    ymin, ymax = max(0.0, min(ymin, ymax)), min(float(h), max(ymin, ymax))
    bw, bh = xmax - xmin, ymax - ymin
    if bw <= 1.0 or bh <= 1.0 or w <= 0 or h <= 0:
        return None
    return ((xmin + bw / 2) / w, (ymin + bh / 2) / h, bw / w, bh / h)


# --------------------------------------------------------------------------- #
# VOC
# --------------------------------------------------------------------------- #

def convert_voc(
    dataset_key: str,
    images_dir: Path,
    annotations_dir: Path,
    out_dir: Path,
    variant: str = "fine5",
    keep_empty: bool = False,
    strict: bool = True,
    copy_images: bool = True,
) -> ConvertStats:
    """
    Конвертувати VOC-розмітку (RDD2022, UAV-PDD2023) у YOLO.

    keep_empty: чи залишати зображення без анотацій (як негативні приклади).
                Трохи негативів корисно, але RDD2022 містить їх дуже багато —
                за замовчуванням відкидаємо, щоб не топити позитивний клас.
    strict:     впасти, якщо зустрівся клас, відсутній у class_map джерела.
    """
    if dataset_key not in DATASETS:
        raise KeyError(f"Невідомий датасет: {dataset_key}")

    st = ConvertStats(dataset=dataset_key, variant=variant)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    known = set(DATASETS[dataset_key].class_map)
    known_lower = {k.lower() for k in known}

    for xml_path in sorted(annotations_dir.rglob("*.xml")):
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue

        size = root.find("size")
        if size is None:
            continue
        try:
            w = int(float(size.findtext("width", "0")))
            h = int(float(size.findtext("height", "0")))
        except ValueError:
            continue

        stem = xml_path.stem
        img_path = None
        for ext in IMG_EXT:
            cand = images_dir / f"{stem}{ext}"
            if cand.exists():
                img_path = cand
                break
        if img_path is None:
            matches = list(images_dir.rglob(f"{stem}.*"))
            img_path = next((m for m in matches if m.suffix in IMG_EXT), None)
        if img_path is None:
            continue

        st.images_in += 1
        rows: List[str] = []

        for obj in root.findall("object"):
            raw = (obj.findtext("name") or "").strip()
            st.boxes_in += 1

            if raw not in known and raw.lower() not in known_lower:
                st.unknown_labels[raw] += 1
                if strict:
                    raise ValueError(
                        f"{dataset_key}: невідомий клас '{raw}' у {xml_path.name}. "
                        f"Додай його до class_map у rdc/taxonomy.py "
                        f"(або встанови strict=False, щоб відкидати)."
                    )
                continue

            cls = map_source_label(dataset_key, raw, variant)
            if cls is None:
                st.dropped_labels[raw] += 1
                continue

            bb = obj.find("bndbox")
            if bb is None:
                continue
            try:
                yolo = _to_yolo(
                    float(bb.findtext("xmin", "0")), float(bb.findtext("ymin", "0")),
                    float(bb.findtext("xmax", "0")), float(bb.findtext("ymax", "0")),
                    w, h)
            except ValueError:
                continue
            if yolo is None:
                st.degenerate_boxes += 1
                continue

            cx, cy, bw, bh = yolo
            rows.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            st.per_class[cls] += 1
            st.boxes_out += 1

        if not rows:
            st.images_empty += 1
            if not keep_empty:
                continue

        name = f"{dataset_key}__{stem}"
        if copy_images:
            shutil.copy2(img_path, out_dir / "images" / f"{name}{img_path.suffix}")
        else:
            tgt = out_dir / "images" / f"{name}{img_path.suffix}"
            if not tgt.exists():
                tgt.symlink_to(img_path.resolve())
        (out_dir / "labels" / f"{name}.txt").write_text("\n".join(rows) + "\n"
                                                        if rows else "")
        st.images_out += 1

    return st


# --------------------------------------------------------------------------- #
# YOLO (HighRPD, експорти Roboflow)
# --------------------------------------------------------------------------- #

def convert_yolo(
    dataset_key: str,
    src_root: Path,
    out_dir: Path,
    source_class_names: List[str],
    variant: str = "fine5",
    keep_empty: bool = False,
    strict: bool = True,
    copy_images: bool = True,
) -> ConvertStats:
    """
    Переіндексувати наявну YOLO-розмітку під цільову таксономію.

    source_class_names: порядок класів У ДЖЕРЕЛІ (з його data.yaml / classes.txt).
        Саме тут ламаються форкнуті ноутбуки: індекси класів різних датасетів
        не збігаються, і склеювання «як є» дає навчання на переплутаних мітках.
    """
    st = ConvertStats(dataset=dataset_key, variant=variant)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    known = set(DATASETS[dataset_key].class_map)
    known_lower = {k.lower() for k in known}

    for img_path in _iter_images(src_root):
        # у Roboflow/HighRPD розкладці labels лежить поруч із images
        lbl_path = Path(
            str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
        if not lbl_path.exists():
            lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        st.images_in += 1
        rows: List[str] = []

        for line in lbl_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            st.boxes_in += 1
            try:
                src_idx = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
            except ValueError:
                continue

            if not (0 <= src_idx < len(source_class_names)):
                st.unknown_labels[f"idx={src_idx}"] += 1
                if strict:
                    raise ValueError(
                        f"{dataset_key}: індекс класу {src_idx} поза межами "
                        f"source_class_names (довжина {len(source_class_names)}) "
                        f"у {lbl_path.name}. Перевір data.yaml джерела."
                    )
                continue

            raw = source_class_names[src_idx]
            if raw not in known and raw.lower() not in known_lower:
                st.unknown_labels[raw] += 1
                if strict:
                    raise ValueError(
                        f"{dataset_key}: невідомий клас '{raw}' — додай до "
                        f"class_map у rdc/taxonomy.py")
                continue

            cls = map_source_label(dataset_key, raw, variant)
            if cls is None:
                st.dropped_labels[raw] += 1
                continue

            if bw <= 0 or bh <= 0 or not (0 <= cx <= 1) or not (0 <= cy <= 1):
                st.degenerate_boxes += 1
                continue

            rows.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            st.per_class[cls] += 1
            st.boxes_out += 1

        if not rows:
            st.images_empty += 1
            if not keep_empty:
                continue

        name = f"{dataset_key}__{img_path.stem}"
        if copy_images:
            shutil.copy2(img_path, out_dir / "images" / f"{name}{img_path.suffix}")
        else:
            tgt = out_dir / "images" / f"{name}{img_path.suffix}"
            if not tgt.exists():
                tgt.symlink_to(img_path.resolve())
        (out_dir / "labels" / f"{name}.txt").write_text("\n".join(rows) + "\n")
        st.images_out += 1

    return st


def read_source_class_names(data_yaml: Path) -> List[str]:
    """Прочитати порядок класів із data.yaml датасету (Roboflow/HighRPD)."""
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text())
    names = cfg.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x))]
    if isinstance(names, list):
        return list(names)
    raise ValueError(f"Не вдалося прочитати 'names' з {data_yaml}")
