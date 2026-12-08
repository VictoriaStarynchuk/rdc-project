

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

try:
    from PIL import Image
except ImportError as e:  # pragma: no cover
    raise ImportError("Потрібен Pillow: pip install pillow") from e


@dataclass
class TileStats:
    images_in: int = 0
    tiles_out: int = 0
    tiles_empty_skipped: int = 0
    boxes_in: int = 0
    boxes_out: int = 0
    boxes_clipped: int = 0        # збережені, але обрізані
    boxes_dropped_visibility: int = 0
    # Рамки, для яких поріг робить мітку НЕДОСЯЖНОЮ в будь-якому тайлі:
    # об'єкт більший за tile/min_visibility, тому жодне положення тайла не
    # дає потрібної частки площі. Такий об'єкт зникає з навчальної вибірки
    # цілком, залишаючись видимим на зображенні.
    boxes_unreachable: int = 0
    unreachable_by_class: "Counter[int]" = field(default_factory=Counter)
    thresholds: Optional[List[float]] = None
    class_names: Optional[List[str]] = None

    def summary(self) -> str:
        out = [
            f"  зображень {self.images_in} -> тайлів {self.tiles_out} "
            f"(порожніх пропущено {self.tiles_empty_skipped})",
            f"  рамок {self.boxes_in} -> {self.boxes_out} "
            f"(обрізано {self.boxes_clipped}, "
            f"відкинуто за видимістю {self.boxes_dropped_visibility})",
        ]
        if self.thresholds is not None:
            names = self.class_names or [str(i) for i in
                                         range(len(self.thresholds))]
            out.append("  пороги видимості: " + ", ".join(
                f"{n}={t:.2f}" for n, t in zip(names, self.thresholds)))
        if self.boxes_unreachable:
            names = self.class_names or []
            det = ", ".join(
                f"{names[c] if c < len(names) else c}={n}"
                for c, n in sorted(self.unreachable_by_class.items()))
            out.append(
                f"  ! рамок, недосяжних за порогом у БУДЬ-ЯКОМУ тайлі: "
                f"{self.boxes_unreachable} ({det}) — ці об'єкти зникають з "
                f"вибірки повністю")
        return "\n".join(out)


def tile_grid(w: int, h: int, tile: int, overlap: float) -> List[Tuple[int, int]]:
    """Ліві-верхні кути тайлів. Останній ряд/стовпець притискається до краю."""
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap мусить бути в [0, 1)")
    step = max(1, int(round(tile * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile + 1), step))
    ys = list(range(0, max(1, h - tile + 1), step))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    return [(x, y) for y in sorted(set(ys)) for x in sorted(set(xs))]


def _yolo_to_abs(cx: float, cy: float, bw: float, bh: float,
                 w: int, h: int) -> Tuple[float, float, float, float]:
    return ((cx - bw / 2) * w, (cy - bh / 2) * h,
            (cx + bw / 2) * w, (cy + bh / 2) * h)


def clip_boxes_to_tile(
    boxes: Sequence[Tuple[int, float, float, float, float]],
    img_w: int,
    img_h: int,
    x0: int,
    y0: int,
    tile: int,
    min_visibility: Union[float, Sequence[float]],
    min_side_px: float,
) -> Tuple[List[str], int, int]:
    """
    Перерахувати YOLO-рамки цілого кадру в координати тайла.

    min_visibility: одне число (однорідний поріг — базова гілка абляції)
        або послідовність порогів, індексована класом (таксономічний
        режим, див. taxonomy.TILE_MIN_VISIBILITY).

    Повертає (рядки YOLO для тайла, кількість обрізаних, відкинутих за видимістю).
    """
    rows: List[str] = []
    clipped = 0
    dropped = 0
    x1t, y1t = x0 + tile, y0 + tile
    uniform = isinstance(min_visibility, (int, float))

    for cls, cx, cy, bw, bh in boxes:
        thr = (float(min_visibility) if uniform
               else float(min_visibility[cls]))
        ax0, ay0, ax1, ay1 = _yolo_to_abs(cx, cy, bw, bh, img_w, img_h)
        area_full = max(1e-9, (ax1 - ax0) * (ay1 - ay0))

        ix0, iy0 = max(ax0, x0), max(ay0, y0)
        ix1, iy1 = min(ax1, x1t), min(ay1, y1t)
        iw, ih = ix1 - ix0, iy1 - iy0
        if iw <= 0 or ih <= 0:
            continue

        visibility = (iw * ih) / area_full
        if visibility < thr:
            dropped += 1
            continue
        if iw < min_side_px or ih < min_side_px:
            dropped += 1
            continue
        if visibility < 0.999:
            clipped += 1

        # у локальні координати тайла, нормовані
        lcx = (ix0 - x0 + iw / 2) / tile
        lcy = (iy0 - y0 + ih / 2) / tile
        lw, lh = iw / tile, ih / tile
        rows.append(f"{cls} {lcx:.6f} {lcy:.6f} {lw:.6f} {lh:.6f}")

    return rows, clipped, dropped


def max_achievable_visibility(bw_px: float, bh_px: float, tile: int) -> float:
    """
    Верхня межа видимості рамки в НАЙКРАЩОМУ можливому положенні тайла.

    Тайл не може покрити більше ніж `tile` пікселів по кожній осі, тому
    для рамки bw x bh максимальна частка площі дорівнює
        (min(bw, tile) * min(bh, tile)) / (bw * bh).
    Для витягнутого об'єкта це вироджується у tile/L. Якщо ця величина
    менша за поріг, мітка недосяжна в будь-якому тайлі — об'єкт зникає
    з навчальної вибірки цілком.
    """
    area = max(1e-9, bw_px * bh_px)
    return (min(bw_px, tile) * min(bh_px, tile)) / area


def unreachable_length_px(min_visibility: float, tile: int) -> float:
    """Довжина, починаючи з якої витягнутий об'єкт стає недосяжним."""
    return tile / max(1e-9, min_visibility)


def read_yolo_labels(path: Path) -> List[Tuple[int, float, float, float, float]]:
    out: List[Tuple[int, float, float, float, float]] = []
    if not path.exists():
        return out
    for line in path.read_text().strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        try:
            out.append((int(float(p[0])), float(p[1]), float(p[2]),
                        float(p[3]), float(p[4])))
        except ValueError:
            continue
    return out


def tile_dataset(
    src: Path,
    dst: Path,
    tile: int = 640,
    overlap: float = 0.2,
    min_visibility: Union[float, Sequence[float], None] = None,
    min_side_px: float = 6.0,
    keep_empty_ratio: float = 0.10,
    min_source_side: int = 1000,
    seed: int = 0,
    variant: str = "fine5",
    class_names: Optional[Sequence[str]] = None,
    clean: bool = True,
) -> TileStats:
    """
    Нарізати датасет у YOLO-розкладці (src/images, src/labels) на тайли.

    min_visibility: None — пороги беруться з таксономії за класом
        (taxonomy.TILE_MIN_VISIBILITY); число — однорідний поріг для всіх
        класів, базова гілка абляції; послідовність — явні пороги за
        індексом класу.
    keep_empty_ratio: яку частку порожніх тайлів залишити як негативні
        приклади. Нуль означає «жодних негативів» — модель тоді схильна
        знаходити дефект у кожному тайлі. 0.10 — розумний компроміс.
    min_source_side: кадри, менші за цей розмір, копіюються без нарізки
        (HighRPD уже 640x640 — його нарізати немає сенсу).
    """
    import random
    rng = random.Random(seed)

    from . import taxonomy as _tx

    if class_names is None:
        class_names = _tx.classes_for(variant)
    if min_visibility is None:
        thresholds: List[float] = _tx.min_visibility_for(variant)
    elif isinstance(min_visibility, (int, float)):
        thresholds = [float(min_visibility)] * len(class_names)
    else:
        thresholds = [float(v) for v in min_visibility]
        if len(thresholds) != len(class_names):
            raise ValueError(
                f"порогів {len(thresholds)}, а класів {len(class_names)}")

    st = TileStats(thresholds=thresholds, class_names=list(class_names))

    # Каталог призначення ОЧИЩУЄТЬСЯ. Інакше повторна нарізка з іншими
    # порогами накладається на попередню: тайли, які цього разу виявилися
    # порожніми і були пропущені, залишаються від минулого прогону, і в
    # датасеті опиняється суміш двох конфігурацій.
    if clean:
        import shutil as _sh
        for sub in ("images", "labels"):
            d = dst / sub
            if d.exists():
                _sh.rmtree(d)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    img_paths = sorted(p for p in (src / "images").iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    for img_path in img_paths:
        lbl_path = src / "labels" / f"{img_path.stem}.txt"
        boxes = read_yolo_labels(lbl_path)
        st.images_in += 1
        st.boxes_in += len(boxes)

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W, H = im.size

            if max(W, H) < min_source_side:
                im.save(dst / "images" / img_path.name, quality=95)
                (dst / "labels" / f"{img_path.stem}.txt").write_text(
                    "\n".join(f"{c} {a:.6f} {b:.6f} {d:.6f} {e:.6f}"
                              for c, a, b, d, e in boxes) + ("\n" if boxes else ""))
                st.tiles_out += 1
                st.boxes_out += len(boxes)
                continue

            # Діагностика: рамки, для яких поріг недосяжний у будь-якому
            # тайлі. Рахується ДО нарізки, бо це властивість пари
            # (розмір об'єкта, поріг), а не конкретного положення тайла.
            for cls, _cx, _cy, bw, bh in boxes:
                if cls >= len(thresholds):
                    continue
                if max_achievable_visibility(bw * W, bh * H,
                                             tile) < thresholds[cls]:
                    st.boxes_unreachable += 1
                    st.unreachable_by_class[cls] += 1

            for (x0, y0) in tile_grid(W, H, tile, overlap):
                rows, clipped, dropped = clip_boxes_to_tile(
                    boxes, W, H, x0, y0, tile, thresholds, min_side_px)
                st.boxes_clipped += clipped
                st.boxes_dropped_visibility += dropped

                if not rows and rng.random() > keep_empty_ratio:
                    st.tiles_empty_skipped += 1
                    continue

                crop = im.crop((x0, y0, x0 + tile, y0 + tile))
                name = f"{img_path.stem}_tile{x0:05d}_{y0:05d}"
                crop.save(dst / "images" / f"{name}.jpg", quality=95)
                (dst / "labels" / f"{name}.txt").write_text(
                    "\n".join(rows) + ("\n" if rows else ""))
                st.tiles_out += 1
                st.boxes_out += len(rows)

    return st
