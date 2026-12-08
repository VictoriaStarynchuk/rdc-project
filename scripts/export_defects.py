#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdc.taxonomy import FINE_CLASSES


def count_tiles(dataset: Path, split: str, limit: Optional[int]) -> int:
    d = dataset / split / "images"
    if not d.exists():
        return 0
    n = sum(1 for p in d.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return min(n, limit) if limit else n


def from_labels(dataset: Path, split: str,
                limit: Optional[int]) -> List[Tuple[str, float]]:
    from PIL import Image

    img_dir, lbl_dir = dataset / split / "images", dataset / split / "labels"
    if not img_dir.exists():
        raise FileNotFoundError(img_dir)
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]

    out: List[Tuple[str, float]] = []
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
            ci = int(float(f[0]))
            if not (0 <= ci < len(FINE_CLASSES)):
                continue
            out.append((FINE_CLASSES[ci], float(f[3]) * W * float(f[4]) * H))
    return out


def from_model(weights: str, dataset: Path, split: str, imgsz: int,
               conf: float, device: str,
               limit: Optional[int]) -> List[Tuple[str, float]]:
    from ultralytics import YOLO

    from rdc.predict import predict_tiled

    model = YOLO(weights)
    names = dict(model.names)
    paths = sorted(p for p in (dataset / split / "images").iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]

    out: List[Tuple[str, float]] = []
    for i, p in enumerate(paths, 1):
        for d in predict_tiled(model, p, imgsz=imgsz, conf=conf,
                               device=device):
            out.append((names.get(d.cls, str(d.cls)), d.bbox_area_px()))
        if i % 200 == 0:
            print(f"  {i}/{len(paths)} кадрів, дефектів {len(out)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/processed/fine5")
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default=None,
                    help="без нього площі беруться з розмітки")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gsd-source", default="uavpdd2023")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dataset = Path(a.dataset)
    limit = a.limit or None

    if a.weights:
        raw = from_model(a.weights, dataset, a.split, a.imgsz, a.conf,
                         a.device, limit)
        kind, desc = "model", (f"детекції моделі `{Path(a.weights).name}` "
                               f"({a.split})")
    else:
        raw = from_labels(dataset, a.split, limit)
        kind, desc = "ground_truth", (f"розмітка (ground truth, {a.split}) — "
                                      f"МОДЕЛЬ НЕ ВИКОРИСТАНА")

    if not raw:
        print(f"Дефектів не знайдено в {dataset}/{a.split}")
        sys.exit(1)

    out = Path(a.out or f"data/export/defects_{a.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_kind": kind,
        "source_desc": desc,
        "gsd_source": a.gsd_source,
        "dataset": str(dataset),
        "split": a.split,
        "weights": a.weights,
        "conf": (a.conf if a.weights else None),
        "n_defects": len(raw),
        # Скільки покриття фактично обстежено. Потрібне, щоб приписати
        # дефекти до демонстраційного коридору зі збереженням ЩІЛЬНОСТІ,
        # а не механічно зсипати всю вибірку на коротшу дорогу.
        "n_tiles": count_tiles(dataset, a.split, limit),
        "tile_px": 640,
        "defects": [{"cls": c, "px_area": round(float(x), 2)} for c, x in raw],
    }
    out.write_text(json.dumps(payload, ensure_ascii=False))

    from collections import Counter
    cnt = Counter(c for c, _ in raw)
    print(f"Записано {out} — {len(raw)} дефектів")
    print(f"  джерело: {desc}")
    print("  розподіл: " + ", ".join(f"{c}={cnt[c]}" for c in FINE_CLASSES))
    print(f"  розмір: {out.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
