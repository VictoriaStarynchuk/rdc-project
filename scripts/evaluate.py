#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rdc.taxonomy import FINE_CLASSES, FINE_META


# --------------------------------------------------------------------------- #
# A. По класах на тайлах
# --------------------------------------------------------------------------- #

def eval_tiles(weights: str, data_yaml: Path, split: str, imgsz: int,
               device: str, conf: float, name: str) -> Dict[str, object]:
    from ultralytics import YOLO

    model = YOLO(weights)
    res = model.val(data=str(data_yaml), split=split, imgsz=imgsz,
                    device=device, conf=conf, plots=True,
                    project=str(Path("runs/val").resolve()), name=name,
                    exist_ok=True, verbose=False)

    names = [model.names[i] for i in sorted(model.names)]
    out: Dict[str, object] = {"split": split, "classes": names,
                              "per_class": {}}
    box = res.box
    out["overall"] = {
        "mAP50": float(box.map50), "mAP50_95": float(box.map),
        "precision": float(box.mp), "recall": float(box.mr),
    }
    # ap_class_index каже, для яких класів метрики взагалі визначені:
    # клас без жодного екземпляра в спліті метрики не має, і підставляти
    # туди нуль означало б вигадати результат.
    for k, ci in enumerate(box.ap_class_index):
        c = names[int(ci)]
        out["per_class"][c] = {
            "precision": float(box.p[k]), "recall": float(box.r[k]),
            "mAP50": float(box.ap50[k]), "mAP50_95": float(box.ap[k]),
        }
    out["run_dir"] = str(getattr(res, "save_dir", ""))
    return out


# --------------------------------------------------------------------------- #
# B. На цілих кадрах
# --------------------------------------------------------------------------- #

def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
          - inter)
    return inter / max(1e-9, ua)


def _load_gt(lbl: Path, W: int, H: int) -> List[Tuple[int, Tuple[float, ...]]]:
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text().strip().splitlines():
        f = line.split()
        if len(f) < 5:
            continue
        c = int(float(f[0]))
        cx, cy, bw, bh = (float(f[1]) * W, float(f[2]) * H,
                          float(f[3]) * W, float(f[4]) * H)
        out.append((c, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
    return out


def eval_frames(weights: str, img_dir: Path, lbl_dir: Path, imgsz: int,
                device: str, conf: float, iou_thr: float,
                limit: Optional[int]) -> Dict[str, object]:
    """
    Greedy-зіставлення детекцій з розміткою на ЦІЛИХ кадрах.

    Рахується просте P/R/F1 при фіксованому порозі conf, а не AP: AP
    вимагає повної кривої, а тут цікавить саме робоча точка, з якою
    система працюватиме. Число буде нижчим за mAP і має бути нижчим —
    воно чесніше.
    """
    from PIL import Image
    from ultralytics import YOLO

    from rdc.predict import predict_tiled

    model = YOLO(weights)
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if limit:
        paths = paths[:limit]
    if not paths:
        return {"error": f"немає зображень у {img_dir}"}

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    n_det = n_gt = 0
    frag: List[int] = []

    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        gt = _load_gt(lbl_dir / f"{p.stem}.txt", W, H)
        dets = predict_tiled(model, p, imgsz=imgsz, conf=conf,
                             device=device)
        n_det += len(dets)
        n_gt += len(gt)
        frag.extend(d.source_tiles for d in dets)

        used = set()
        # детекції за спаданням впевненості — перша забирає найкращий збіг
        for d in sorted(dets, key=lambda x: -x.conf):
            best_j, best_iou = -1, 0.0
            for j, (gc, gb) in enumerate(gt):
                if j in used or gc != d.cls:
                    continue
                v = _iou(d.xyxy, gb)
                if v > best_iou:
                    best_j, best_iou = j, v
            if best_j >= 0 and best_iou >= iou_thr:
                used.add(best_j)
                tp[d.cls_name] += 1
            else:
                fp[d.cls_name] += 1
        for j, (gc, _) in enumerate(gt):
            if j not in used:
                fn[FINE_CLASSES[gc] if 0 <= gc < len(FINE_CLASSES)
                   else str(gc)] += 1

    per_class = {}
    for c in FINE_CLASSES:
        t, f, m = tp[c], fp[c], fn[c]
        prec = t / max(1, t + f)
        rec = t / max(1, t + m)
        per_class[c] = {
            "tp": t, "fp": f, "fn": m,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        }
    T = sum(tp.values()); F = sum(fp.values()); M = sum(fn.values())
    P = T / max(1, T + F); R = T / max(1, T + M)

    return {
        "n_frames": len(paths), "n_detections": n_det, "n_gt": n_gt,
        "conf": conf, "iou_thr": iou_thr,
        "overall": {"precision": round(P, 4), "recall": round(R, 4),
                    "f1": round(2 * P * R / max(1e-9, P + R), 4),
                    "tp": T, "fp": F, "fn": M},
        "per_class": per_class,
        # Скільки тайлів у середньому дала одна детекція. Помітно більше
        # за 1 означає, що зшивання працює; рівно 1 скрізь — підозра, що
        # глобальний NMS не спрацьовує і довгі об'єкти лишаються
        # розірваними на фрагменти.
        "mean_source_tiles": round(float(np.mean(frag)), 3) if frag else None,
    }


# --------------------------------------------------------------------------- #

def to_markdown(tiles: Dict, frames: Dict, weights: str) -> str:
    L = ["# Оцінка моделі", "", f"Ваги: `{weights}`", ""]

    L += ["## A. По класах на тайлах 640×640",
          "", "Порівнянне з літературою; НЕ характеристика системи.", "",
          "| Клас | Дефект | P | R | mAP50 | mAP50-95 |", "|---|---|---|---|---|---|"]
    for c, m in tiles.get("per_class", {}).items():
        ua = FINE_META.get(c, {}).get("ua", "")
        L.append(f"| {c} | {ua} | {m['precision']:.3f} | {m['recall']:.3f} | "
                 f"{m['mAP50']:.3f} | {m['mAP50_95']:.3f} |")
    o = tiles.get("overall", {})
    if o:
        L.append(f"| **разом** | | **{o['precision']:.3f}** | "
                 f"**{o['recall']:.3f}** | **{o['mAP50']:.3f}** | "
                 f"**{o['mAP50_95']:.3f}** |")

    L += ["", "## B. На цілих кадрах (тайлінг + глобальний NMS)", ""]
    if "error" in frames:
        L += [f"Не виконано: {frames['error']}"]
        return "\n".join(L)

    fo = frames["overall"]
    L += [f"Кадрів: {frames['n_frames']}; детекцій {frames['n_detections']}, "
          f"розмічених об'єктів {frames['n_gt']}. "
          f"Поріг conf={frames['conf']}, зіставлення за IoU≥{frames['iou_thr']}.",
          "",
          f"Середня кількість тайлів на детекцію: "
          f"**{frames['mean_source_tiles']}** — показує, що зшивання "
          f"фрагментів справді відбувається.", "",
          "| Клас | TP | FP | FN | P | R | F1 |", "|---|---|---|---|---|---|---|"]
    for c, m in frames["per_class"].items():
        L.append(f"| {c} | {m['tp']} | {m['fp']} | {m['fn']} | "
                 f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} |")
    L.append(f"| **разом** | {fo['tp']} | {fo['fp']} | {fo['fn']} | "
             f"**{fo['precision']:.3f}** | **{fo['recall']:.3f}** | "
             f"**{fo['f1']:.3f}** |")

    L += ["", "## Як це читати", "",
          "Числа в B нижчі за A, і так і має бути: A міряє якість на "
          "фрагментах, з якими модель і вчилася, а B — якість системи на "
          "тому вході, який вона отримує в експлуатації, разом із кроком "
          "зшивання. Різниця між A і B є вимірюваною ціною тайлового "
          "підходу, і саме B характеризує інформаційну систему.", "",
          "Окремо дивитися на PH: за опублікованим порівнянням YOLO-серії "
          "на цьому ж датасеті вибоїни пропускаються найчастіше. Якщо "
          "recall по PH низький, це прямо б'є по нормативному шару, де "
          "межа 0.03 м² стосується передусім вибоїн."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/processed/fine5/data.yaml")
    ap.add_argument("--split", default="test",
                    help="test — фінальні числа; val використовувався для "
                         "відбору best.pt, тому в роботу не йде")
    ap.add_argument("--frames-dir", default="data/interim/uavpdd2023_fine5",
                    help="цілі кадри ДО нарізки (images/ і labels/)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--val-conf", type=float, default=0.001,
                    help="для mAP поріг має бути низьким, інакше крива "
                         "обрізається і AP занижується")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=200,
                    help="скільки цілих кадрів оцінювати (повний прогін "
                         "довгий); 0 = всі")
    ap.add_argument("--name", default="eval")
    a = ap.parse_args()

    Path("reports").mkdir(exist_ok=True)

    print(f"A. По класах на тайлах ({a.split})…")
    tiles = eval_tiles(a.weights, Path(a.data), a.split, a.imgsz, a.device,
                       a.val_conf, a.name)
    print(f"   mAP50={tiles['overall']['mAP50']:.4f}  "
          f"mAP50-95={tiles['overall']['mAP50_95']:.4f}")

    fd = Path(a.frames_dir)
    print(f"B. На цілих кадрах ({fd})…")
    frames = eval_frames(a.weights, fd / "images", fd / "labels", a.imgsz,
                         a.device, a.conf, a.iou, a.limit or None)
    if "error" not in frames:
        print(f"   P={frames['overall']['precision']:.3f}  "
              f"R={frames['overall']['recall']:.3f}  "
              f"F1={frames['overall']['f1']:.3f}")

    md = to_markdown(tiles, frames, a.weights)
    Path("reports/evaluation.md").write_text(md)
    Path("reports/evaluation.json").write_text(json.dumps(
        {"weights": a.weights, "tiles": tiles, "frames": frames},
        ensure_ascii=False, indent=2))
    print("\n" + md)
    print("\nreports/evaluation.md записано")


if __name__ == "__main__":
    main()
