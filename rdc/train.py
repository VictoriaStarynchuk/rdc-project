

from __future__ import annotations

import json
import platform
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .taxonomy import classes_for

# Рекомендовані стартові чекпойнти (див. docs/CHECKPOINTS.md)
SUGGESTED_INIT = {
    "coco_yolo11s": "yolo11s.pt",
    "coco_yolo26s": "yolo26s.pt",
    # дорожні: завантажити через huggingface_hub, шлях підставити вручну
    "road_rdd2022_yolo12s": "weights/yolo12s_RDD2022_best.pt",
}


@dataclass
class TrainConfig:
    data_yaml: str
    init_weights: str
    variant: str = "fine5"
    epochs: int = 60
    imgsz: int = 640
    batch: int = -1            # -1 = автопідбір під ~60% пам'яті GPU
    device: str = "0"          # '0' для CUDA (Kaggle), 'mps' для Apple, 'cpu'
    freeze: Optional[int] = None
    lr0: float = 0.01
    lrf: float = 0.01
    patience: int = 20
    optimizer: str = "auto"
    cos_lr: bool = True
    seed: int = 0
    project: str = "runs/train"
    name: str = "exp"
    # аугментації, налаштовані під надирну аерозйомку — обґрунтування нижче
    degrees: float = 180.0
    flipud: float = 0.5
    fliplr: float = 0.5
    scale: float = 0.5
    translate: float = 0.1
    perspective: float = 0.0
    shear: float = 0.0
    mosaic: float = 1.0
    close_mosaic: int = 10
    hsv_h: float = 0.015
    hsv_s: float = 0.5
    hsv_v: float = 0.4
    erasing: float = 0.0
    # 0 = поведінка Ultralytics за замовчуванням (на MPS/CPU вона примусово
    # обнуляє workers). >0 знімає це обмеження — див. force_workers().
    workers: int = 0


def aerial_augmentation_rationale() -> str:
    return (
        "Аугментації налаштовано під надирну аерозйомку, а не скопійовано з "
        "типових налаштувань для dashcam:\n"
        "  degrees=180 — при надирній зйомці орієнтація кадру довільна "
        "(залежить від курсу БпЛА), тому повний оберт є фізично коректною "
        "інваріантністю. Для dashcam це було б шкідливо: там існує «верх».\n"
        "  flipud=0.5 — з тієї ж причини вертикальне віддзеркалення "
        "допустиме; у наземній зйомці воно дає нефізичні кадри.\n"
        "  perspective=0, shear=0 — надирна проєкція вже майже ортогональна; "
        "перспективні спотворення внесли б неправдиву геометрію і зіпсували б "
        "метричний шар L1, який спирається на масштаб.\n"
        "  scale=0.5 — імітує розкид висоти польоту (GSD), який у публічних "
        "датасетах різний і невідомий.\n"
        "  erasing=0 — випадкове затирання видаляє тонкі лінійні структури "
        "цілком, а саме вони і є цільовим класом.\n"
        "  УВАГА щодо degrees=180: при обертанні YOLO перераховує рамки як "
        "охоплюючі, тому поздовжня тріщина після обороту на 90 градусів стає "
        "поперечною, а мітка залишається старою. Це реальний конфлікт з "
        "класами LC/TC. Тому в основному прогоні використовується "
        "degrees=180 лише для варіанта таксономії 'linear_merged', а для "
        "'fine5' — degrees=10 (див. resolve_rotation)."
    )


def resolve_rotation(cfg: TrainConfig) -> TrainConfig:
    if cfg.variant in ("coarse3", "linear_merged"):
        cfg.degrees = 180.0
        cfg.flipud = 0.5
    else:
        cfg.degrees = 10.0
        cfg.flipud = 0.0
    return cfg


@contextmanager
def force_workers(n: int):
    if n <= 0:
        yield
        return

    import ultralytics.data.build as _build
    from ultralytics.models.yolo.detect import train as _dtrain
    from ultralytics.models.yolo.detect import val as _dval

    orig = _build.build_dataloader

    def patched(dataset, batch, workers, *a, **kw):
        return orig(dataset, batch, max(int(workers), n), *a, **kw)

    targets = [(_build, "build_dataloader")]
    for mod in (_dtrain, _dval):
        if getattr(mod, "build_dataloader", None) is orig:
            targets.append((mod, "build_dataloader"))
    try:
        for mod, name in targets:
            setattr(mod, name, patched)
        yield
    finally:
        for mod, name in targets:
            setattr(mod, name, orig)


def _git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "n/a"


def train(cfg: TrainConfig, write_manifest: bool = True):
    """Один прогін навчання. Повертає (results, run_dir)."""
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("pip install ultralytics") from e

    cfg = resolve_rotation(cfg)
    model = YOLO(cfg.init_weights)

    # Ultralytics приєднує ВІДНОСНИЙ project до свого налаштування runs_dir,
    # тому 'runs/train' перетворюється на 'runs/detect/runs/train'. Абсолютний
    # шлях використовується як є — інакше шлях до ваг не збігається з тим, що
    # реконструює виклик.
    project_abs = str(Path(cfg.project).resolve())

    kwargs = dict(
        data=cfg.data_yaml,
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch,
        device=cfg.device,
        lr0=cfg.lr0, lrf=cfg.lrf,
        patience=cfg.patience,
        optimizer=cfg.optimizer,
        cos_lr=cfg.cos_lr,
        seed=cfg.seed,
        project=project_abs,
        name=cfg.name,
        exist_ok=True,
        degrees=cfg.degrees, flipud=cfg.flipud, fliplr=cfg.fliplr,
        scale=cfg.scale, translate=cfg.translate,
        perspective=cfg.perspective, shear=cfg.shear,
        mosaic=cfg.mosaic, close_mosaic=cfg.close_mosaic,
        hsv_h=cfg.hsv_h, hsv_s=cfg.hsv_s, hsv_v=cfg.hsv_v,
        erasing=cfg.erasing,
        plots=True,
        val=True,
    )
    if cfg.freeze is not None:
        kwargs["freeze"] = cfg.freeze
    if cfg.workers > 0:
        kwargs["workers"] = cfg.workers

    with force_workers(cfg.workers):
        results = model.train(**kwargs)

    # Фактичний каталог прогону беремо у самого Ultralytics, а не
    # реконструюємо: він може бути перенаправлений налаштуваннями
    # (`yolo settings runs_dir=...`) або суфіксом при exist_ok=False.
    run_dir = None
    for probe in (getattr(results, "save_dir", None),
                  getattr(getattr(model, "trainer", None), "save_dir", None)):
        if probe:
            run_dir = Path(probe)
            break
    if run_dir is None:
        run_dir = Path(project_abs) / cfg.name
    if not (run_dir / "weights" / "best.pt").exists():
        raise RuntimeError(
            f"Навчання завершилось, але ваг у {run_dir/'weights'} немає. "
            f"Перевір, чи не порожня навчальна вибірка.")

    if write_manifest:
        manifest = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_rev": _git_rev(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "config": asdict(cfg),
            "classes": classes_for(cfg.variant),
            "rotation_rationale": (
                "degrees узгоджено з таксономією через resolve_rotation()"),
        }
        try:
            import torch
            manifest["torch"] = torch.__version__
            manifest["cuda_available"] = torch.cuda.is_available()
            manifest["mps_available"] = bool(
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available())
        except Exception:
            pass
        try:
            import ultralytics
            manifest["ultralytics"] = ultralytics.__version__
        except Exception:
            pass
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2))

    return results, run_dir


# --------------------------------------------------------------------------- #
# Двостадійний конвейер
# --------------------------------------------------------------------------- #

def two_stage(
    coarse_data_yaml: str,
    fine_data_yaml: str,
    init_weights: str,
    device: str = "0",
    imgsz: int = 640,
    epochs_a: int = 30,
    epochs_b: int = 60,
    freeze_b: Optional[int] = 10,
    project: str = "runs/train",
    tag: str = "A2",
) -> Dict[str, str]:
    """
    Етап A: грубий аерознімковий претрейн (HighRPD, coarse3).
    Етап B: донавчання на точній таксономії (fine5).

    При переході nc змінюється 3 -> 5, тому Ultralytics переініціалізує
    голову детекції і переносить backbone. Саме це нам і потрібно:
    зберегти аерознімкові ознаки, перевчити класифікацію.
    """
    cfg_a = TrainConfig(
        data_yaml=coarse_data_yaml,
        init_weights=init_weights,
        variant="coarse3",
        epochs=epochs_a,
        imgsz=imgsz,
        device=device,
        project=project,
        name=f"{tag}_stageA_coarse",
        freeze=None,
    )
    _, run_a = train(cfg_a)
    best_a = run_a / "weights" / "best.pt"
    if not best_a.exists():
        raise RuntimeError(f"Етап A не дав ваг: {best_a}")

    cfg_b = TrainConfig(
        data_yaml=fine_data_yaml,
        init_weights=str(best_a),
        variant="fine5",
        epochs=epochs_b,
        imgsz=imgsz,
        device=device,
        project=project,
        name=f"{tag}_stageB_fine",
        freeze=freeze_b,   # backbone заморожений спочатку — датасет малий
    )
    _, run_b = train(cfg_b)

    return {
        "stage_a": str(run_a),
        "stage_a_weights": str(best_a),
        "stage_b": str(run_b),
        "stage_b_weights": str(run_b / "weights" / "best.pt"),
    }


# --------------------------------------------------------------------------- #
# Сітка абляції
# --------------------------------------------------------------------------- #

def ablation_grid(
    fine_data_yaml: str,
    coarse_data_yaml: str,
    fine_tiled_data_yaml: Optional[str],
    road_ckpt: str,
    coco_ckpt: str = "yolo11s.pt",
    device: str = "0",
) -> List[Dict[str, object]]:
    """
    Опис прогонів абляції. Виконувати послідовно — кожен ~30-90 хв на T4.
    Повертає список описів (не запускає), щоб можна було вибрати підмножину.
    """
    return [
        {"tag": "A0", "desc": "COCO -> fine5 (як у готових репозиторіїх)",
         "kind": "single", "init": coco_ckpt, "data": fine_data_yaml,
         "variant": "fine5", "device": device},
        {"tag": "A1", "desc": "дорожній ckpt -> fine5 (+ефект ініціалізації)",
         "kind": "single", "init": road_ckpt, "data": fine_data_yaml,
         "variant": "fine5", "device": device},
        {"tag": "A2", "desc": "дорожній ckpt -> HighRPD coarse3 -> fine5 "
                              "(+ефект аеропретрейну)",
         "kind": "two_stage", "init": road_ckpt,
         "coarse": coarse_data_yaml, "fine": fine_data_yaml, "device": device},
        {"tag": "A3", "desc": "A2 + тайлінг навчальної вибірки (+ефект нарізки)",
         "kind": "two_stage", "init": road_ckpt,
         "coarse": coarse_data_yaml,
         "fine": fine_tiled_data_yaml or fine_data_yaml, "device": device},
        {"tag": "A4", "desc": "A2 при imgsz=1024 (+ефект роздільності)",
         "kind": "two_stage", "init": road_ckpt,
         "coarse": coarse_data_yaml, "fine": fine_data_yaml,
         "imgsz": 1024, "device": device},
    ]
