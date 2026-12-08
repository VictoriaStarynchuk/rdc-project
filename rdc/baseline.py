

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .taxonomy import classes_for
from .tile import read_yolo_labels

# Відображення просторів класів відомих готових чекпойнтів у нашу таксономію.
# Ключ — нормалізована назва класу в чекпойнті; значення — клас FINE.
KNOWN_CKPT_MAPS: Dict[str, Dict[str, Optional[str]]] = {
    # RDD2022 D-нотація (SreekarAditya, rezzzq, ORDDC-репозиторії)
    "rdd_d_codes": {
        "d00": "LC", "d10": "TC", "d20": "AC", "d40": "PH",
        "d43": None, "d44": None, "d50": None, "repair": "RP",
    },
    # Текстові назви (oracl4/RoadDamageDetection та похідні)
    "rdd_text": {
        "longitudinal crack": "LC",
        "transverse crack": "TC",
        "alligator crack": "AC",
        "pothole": "PH",
        "potholes": "PH",
        "repair": "RP",
        "patch": "RP",
    },
    "pothole_only": {
        "pothole": "PH", "potholes": "PH", "0": "PH",
    },
}


@dataclass
class BaselineResult:
    checkpoint: str
    dataset: str
    ckpt_names: Dict[int, str]
    eval_classes: List[str]
    map50: float = 0.0
    map5095: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    n_images: int = 0
    n_boxes: int = 0
    unmapped_ckpt_classes: List[str] = field(default_factory=list)
    dropped_gt_classes: List[str] = field(default_factory=list)
    note: str = ""

    def to_markdown(self) -> str:
        lines = [
            f"### {self.checkpoint}  vs  {self.dataset}",
            "",
            f"- зображень у тесті: **{self.n_images}**, рамок GT: **{self.n_boxes}**",
            f"- класи оцінювання: {', '.join(self.eval_classes) or '—'}",
            f"- **mAP@0.5 = {self.map50:.4f}**, mAP@0.5:0.95 = {self.map5095:.4f}",
            f"- Precision = {self.precision:.4f}, Recall = {self.recall:.4f}",
        ]
        if self.dropped_gt_classes:
            lines.append(f"- класи GT, вилучені (чекпойнт їх не знає): "
                         f"{', '.join(self.dropped_gt_classes)}")
        if self.unmapped_ckpt_classes:
            lines.append(f"- класи чекпойнта без відображення: "
                         f"{', '.join(self.unmapped_ckpt_classes)}")
        if self.per_class:
            lines += ["", "| Клас | P | R | mAP@0.5 |", "|---|---|---|---|"]
            for c, m in self.per_class.items():
                lines.append(f"| {c} | {m.get('p', 0):.3f} | "
                             f"{m.get('r', 0):.3f} | {m.get('map50', 0):.3f} |")
        if self.note:
            lines += ["", f"> {self.note}"]
        return "\n".join(lines)


def _norm(s: str) -> str:
    return str(s).strip().lower().replace("_", " ").replace("-", " ")


def infer_ckpt_map(ckpt_names: Dict[int, str],
                   preset: Optional[str] = None) -> Dict[int, Optional[str]]:
    """
    Побудувати відображення індекс_чекпойнта -> клас FINE.

    preset: примусово взяти одну з KNOWN_CKPT_MAPS. Якщо None — пробуємо
            всі й беремо ту, що покриває найбільше класів чекпойнта.
    """
    candidates = ([preset] if preset else list(KNOWN_CKPT_MAPS))
    best: Dict[int, Optional[str]] = {}
    best_hits = -1
    for cand in candidates:
        table = KNOWN_CKPT_MAPS[cand]
        m: Dict[int, Optional[str]] = {}
        hits = 0
        for idx, raw in ckpt_names.items():
            tgt = table.get(_norm(raw))
            m[idx] = tgt
            if tgt is not None:
                hits += 1
        if hits > best_hits:
            best, best_hits = m, hits
    return best


def prepare_eval_subset(
    src_split_dir: Path,
    out_dir: Path,
    our_variant: str,
    ckpt_map: Dict[int, Optional[str]],
) -> Dict[str, object]:
    """
    Створити тимчасовий датасет у просторі класів ЧЕКПОЙНТА.

    Мітки нашої таксономії, яких чекпойнт не знає, вилучаються з GT —
    інакше вони штучно занижували б recall за класи, які модель ніколи
    не вчилася знаходити.
    """
    our_names = classes_for(our_variant)
    # наш клас -> індекс у чекпойнті (перший, що збігся)
    ours_to_ckpt: Dict[int, int] = {}
    for cidx, tgt in ckpt_map.items():
        if tgt is None or tgt not in our_names:
            continue
        oidx = our_names.index(tgt)
        ours_to_ckpt.setdefault(oidx, cidx)

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    n_img = n_box = 0
    dropped: set = set()

    for img in sorted((src_split_dir / "images").iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = src_split_dir / "labels" / f"{img.stem}.txt"
        rows: List[str] = []
        for cls, cx, cy, bw, bh in read_yolo_labels(lbl):
            if cls not in ours_to_ckpt:
                if 0 <= cls < len(our_names):
                    dropped.add(our_names[cls])
                continue
            rows.append(f"{ours_to_ckpt[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        tgt_img = out_dir / "images" / img.name
        if not tgt_img.exists():
            tgt_img.symlink_to(img.resolve())
        (out_dir / "labels" / f"{img.stem}.txt").write_text(
            "\n".join(rows) + ("\n" if rows else ""))
        n_img += 1
        n_box += len(rows)

    # data.yaml у просторі класів чекпойнта
    max_idx = max(ckpt_map) if ckpt_map else 0
    names_yaml = "".join(
        f"  {i}: {ckpt_map.get(i) or f'ckpt_{i}'}\n" for i in range(max_idx + 1))
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve()}\n"
        "train: images\n"
        "val: images\n"
        f"nc: {max_idx + 1}\n"
        f"names:\n{names_yaml}"
    )
    return {
        "n_images": n_img,
        "n_boxes": n_box,
        "dropped_gt_classes": sorted(dropped),
        "eval_classes": sorted({v for v in ckpt_map.values() if v}),
        "data_yaml": out_dir / "data.yaml",
    }


def evaluate_checkpoint(
    checkpoint: str,
    dataset_root: Path,
    split: str = "test",
    our_variant: str = "fine5",
    workdir: Path = Path("runs/baseline"),
    device: str = "mps",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    preset: Optional[str] = None,
    dataset_label: Optional[str] = None,
) -> BaselineResult:
    """
    Оцінити готовий чекпойнт на нашому тесті.

    conf=0.001 — навмисно низький: готові RDD-моделі мають слабкий recall
    (у найкраще задокументованого R=0.40 навіть у своєму домені), і оцінювати
    їх на типовому conf=0.25 означало б заміряти не якість моделі, а
    невдалий поріг. mAP за побудовою інтегрує по порогах.
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("pip install ultralytics") from e

    workdir.mkdir(parents=True, exist_ok=True)
    model = YOLO(checkpoint)
    ckpt_names: Dict[int, str] = dict(model.names)  # type: ignore[arg-type]
    ckpt_map = infer_ckpt_map(ckpt_names, preset)

    tmp = workdir / f"eval_{Path(checkpoint).stem}_{split}"
    if tmp.exists():
        shutil.rmtree(tmp)
    info = prepare_eval_subset(dataset_root / split, tmp, our_variant, ckpt_map)

    if info["n_boxes"] == 0:
        raise RuntimeError(
            "Після відображення класів у GT не залишилося жодної рамки. "
            f"Класи чекпойнта: {list(ckpt_names.values())}. "
            "Додай відображення в KNOWN_CKPT_MAPS або передай preset=."
        )

    m = model.val(
        data=str(info["data_yaml"]),
        split="val",
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        plots=False,
        verbose=False,
        project=str(workdir),
        name=f"val_{Path(checkpoint).stem}_{split}",
        exist_ok=True,
    )

    res = BaselineResult(
        checkpoint=checkpoint,
        dataset=dataset_label or f"{dataset_root.name}/{split}",
        ckpt_names=ckpt_names,
        eval_classes=list(info["eval_classes"]),          # type: ignore[arg-type]
        n_images=int(info["n_images"]),                   # type: ignore[arg-type]
        n_boxes=int(info["n_boxes"]),                     # type: ignore[arg-type]
        dropped_gt_classes=list(info["dropped_gt_classes"]),  # type: ignore[arg-type]
        unmapped_ckpt_classes=[ckpt_names[i] for i, v in ckpt_map.items()
                               if v is None],
        note=("Оцінено з conf=0.001; GT обмежено класами, спільними з "
              "чекпойнтом. Нуль навчання."),
    )

    try:
        res.map50 = float(m.box.map50)
        res.map5095 = float(m.box.map)
        res.precision = float(m.box.mp)
        res.recall = float(m.box.mr)
        for i, c in enumerate(getattr(m.box, "ap_class_index", []) or []):
            cname = ckpt_map.get(int(c)) or ckpt_names.get(int(c), str(c))
            res.per_class[str(cname)] = {
                "p": float(m.box.p[i]) if len(m.box.p) > i else 0.0,
                "r": float(m.box.r[i]) if len(m.box.r) > i else 0.0,
                "map50": float(m.box.ap50[i]) if len(m.box.ap50) > i else 0.0,
            }
    except Exception as e:  # структура metrics залежить від версії
        res.note += f" (часткове читання метрик: {e})"

    (workdir / f"baseline_{Path(checkpoint).stem}_{split}.json").write_text(
        json.dumps(res.__dict__, ensure_ascii=False, indent=2, default=str))
    return res


def compare(results: Sequence[BaselineResult], title: str = "Baseline") -> str:
    """Зведена таблиця для тексту роботи."""
    lines = [f"## {title}", "",
             "| Чекпойнт | Тест | Класи | mAP@0.5 | mAP@0.5:0.95 | P | R |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(
            f"| `{Path(r.checkpoint).stem}` | {r.dataset} | "
            f"{len(r.eval_classes)} | **{r.map50:.4f}** | {r.map5095:.4f} | "
            f"{r.precision:.3f} | {r.recall:.3f} |")
    return "\n".join(lines)
