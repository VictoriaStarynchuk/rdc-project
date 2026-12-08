#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdc.train import TrainConfig, train, two_stage

PROC = Path("data/processed")


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="yolo26n.pt",
                    help="стартові ваги (yolo26n.pt / yolo11n.pt / шлях)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--single", action="store_true",
                    help="лише fine5, без грубого етапу A")
    ap.add_argument("--project", default="runs/smoke")
    a = ap.parse_args()

    device = pick_device(a.device)
    fine = PROC / "fine5" / "data.yaml"
    coarse = PROC / "coarse3" / "data.yaml"

    if not fine.exists():
        print(f"Немає {fine}. Спершу:\n"
              f"  python scripts/run_pipeline.py prepare-fine")
        sys.exit(1)

    print(f"пристрій: {device}   ваги: {a.init}   "
          f"epochs={a.epochs} imgsz={a.imgsz} batch={a.batch}\n")
    t0 = time.time()
    out: dict = {}

    if a.single or not coarse.exists():
        if not a.single:
            print(f"! {coarse} немає — роблю одностадійно "
                  f"(prepare-coarse для двостадійного)\n")
        cfg = TrainConfig(
            data_yaml=str(fine), init_weights=a.init, variant="fine5",
            epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
            project=a.project, name="single_fine", patience=a.epochs,
            close_mosaic=max(1, a.epochs // 2),
        )
        _, run = train(cfg)
        out["fine_weights"] = str(run / "weights" / "best.pt")
        out["fine_run"] = str(run)
    else:
        out = two_stage(
            coarse_data_yaml=str(coarse),
            fine_data_yaml=str(fine),
            init_weights=a.init,
            device=device, imgsz=a.imgsz,
            epochs_a=a.epochs, epochs_b=a.epochs,
            freeze_b=10, project=a.project, tag="smoke",
        )
        out["fine_weights"] = out.get("stage_b_weights", "")

    dt = time.time() - t0
    print(f"\n--- димовий прогін завершено за {dt:.0f} с ---")
    for k, v in out.items():
        print(f"  {k}: {v}")

    w = Path(out.get("fine_weights", ""))
    if not w.exists():
        print("\nПРОВАЛ: фінальних ваг немає")
        sys.exit(1)

    # перевірити, що ваги завантажуються і мають правильний простір класів
    from ultralytics import YOLO
    m = YOLO(str(w))
    names = list(m.names.values())
    print(f"\n  ваги завантажуються: nc={len(names)} names={names}")
    ok = names == ["LC", "TC", "AC", "PH", "RP"]
    print(f"  простір класів відповідає fine5: {'OK' if ok else 'НЕ ЗБІГАЄТЬСЯ'}")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/smoke_train.json").write_text(json.dumps(
        {"device": device, "seconds": round(dt, 1), "init": a.init,
         "epochs": a.epochs, "imgsz": a.imgsz, "classes": names,
         "class_space_ok": ok, **out},
        ensure_ascii=False, indent=2))
    print("\n  reports/smoke_train.json записано")
    print("\nМетрики цього прогону — НЕ результати роботи (фікстура/крихітні "
          "параметри).\nСправжній прогін: Kaggle, device='0', imgsz 640, "
          "epochs 30-60.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
