

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tile import tile_grid


@dataclass
class Detection:
    cls: int
    cls_name: str
    conf: float
    xyxy: Tuple[float, float, float, float]      # у координатах цілого кадру
    mask_area_px: Optional[float] = None         # заповнює стадія масок
    source_tiles: int = 1                        # у скількох тайлах бачений

    def bbox_area_px(self) -> float:
        x0, y0, x1, y1 = self.xyxy
        return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def nms_global(dets: List[Detection], iou_thr: float = 0.55,
               class_aware: bool = True) -> List[Detection]:
    """NMS у координатах цілого кадру. Зливає дублікати з сусідніх тайлів."""
    if not dets:
        return []
    boxes = np.array([d.xyxy for d in dets], dtype=float)
    scores = np.array([d.conf for d in dets], dtype=float)
    classes = np.array([d.cls for d in dets], dtype=int)

    keep: List[int] = []
    order = np.argsort(-scores)
    suppressed = np.zeros(len(dets), dtype=bool)

    x0, y0, x1, y1 = boxes.T
    areas = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)

    for i in order:
        if suppressed[i]:
            continue
        keep.append(int(i))
        ix0 = np.maximum(x0[i], x0)
        iy0 = np.maximum(y0[i], y0)
        ix1 = np.minimum(x1[i], x1)
        iy1 = np.minimum(y1[i], y1)
        iw = np.clip(ix1 - ix0, 0, None)
        ih = np.clip(iy1 - iy0, 0, None)
        inter = iw * ih
        union = areas[i] + areas - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(union > 0, inter / union, 0.0)
        mask = iou > iou_thr
        if class_aware:
            mask &= (classes == classes[i])
        mask[i] = False
        # скільком тайлам завдячує ця детекція — індикатор надійності
        dets[i].source_tiles = int(mask.sum()) + 1
        suppressed |= mask

    return [dets[i] for i in keep]


def predict_tiled(
    model,
    image_path: Path,
    imgsz: int = 640,
    tile: int = 640,
    overlap: float = 0.2,
    conf: float = 0.10,
    iou: float = 0.6,
    device: str = "cpu",
    min_source_side: int = 1000,
    nms_iou: float = 0.55,
    use_sahi: bool = False,
) -> List[Detection]:
    """
    Детекції для одного зображення у координатах цілого кадру.

    min_source_side: кадри, менші за це, обробляються цілком без нарізки
        (China_Drone — 512x512, HighRPD — 640x640: нарізати нема чого).
    """
    from PIL import Image

    names: Dict[int, str] = dict(model.names)
    out: List[Detection] = []

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        W, H = im.size

        if max(W, H) < min_source_side:
            grid: List[Tuple[int, int]] = [(0, 0)]
            crops = [(im, 0, 0)]
        else:
            grid = tile_grid(W, H, tile, overlap)
            crops = [(im.crop((x, y, x + tile, y + tile)), x, y)
                     for (x, y) in grid]

        for crop, ox, oy in crops:
            res = model.predict(crop, imgsz=imgsz, conf=conf, iou=iou,
                                device=device, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            cf = res.boxes.conf.cpu().numpy()
            cl = res.boxes.cls.cpu().numpy().astype(int)
            for (a, b, c, d), s, k in zip(xyxy, cf, cl):
                out.append(Detection(
                    cls=int(k), cls_name=names.get(int(k), str(k)),
                    conf=float(s),
                    xyxy=(float(a) + ox, float(b) + oy,
                          float(c) + ox, float(d) + oy)))

    return nms_global(out, iou_thr=nms_iou)


def predict_dataset(
    model,
    images_dir: Path,
    limit: Optional[int] = None,
    **kw,
) -> Dict[str, List[Detection]]:
    """Детекції для каталогу зображень. Ключ — ім'я файлу без розширення."""
    paths = sorted(p for p in Path(images_dir).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]
    return {p.stem: predict_tiled(model, p, **kw) for p in paths}
