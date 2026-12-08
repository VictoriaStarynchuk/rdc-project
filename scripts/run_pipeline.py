#!/usr/bin/env python3


from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdc import taxonomy
from rdc.build import build
from rdc.convert import convert_voc, convert_yolo, read_source_class_names
from rdc.tile import tile_dataset

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")


def _guard() -> None:
    errs, warns = taxonomy.validate()
    if errs:
        print("Таксономія має помилки цілісності — виправ перед запуском:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    for w in warns:
        print(f"WARN: {w}")


def _voc_dirs(root: Path) -> tuple[Path, Path] | None:
    """Знайти пару (images, annotations) у типових розкладках VOC."""
    for img_name in ("JPEGImages", "images"):
        for ann_name in ("Annotations", "annotations/xmls", "annotations"):
            i, a = root / img_name, root / ann_name
            if i.is_dir() and a.is_dir():
                return i, a
    return None


def prepare_fine(args: argparse.Namespace) -> None:
    _guard()
    variant = "fine5"
    staged: list[Path] = []

    # --- UAV-PDD2023 (VOC, 2592x1944 -> потребує нарізки) ------------------- #
    root = RAW / "uavpdd2023"
    dirs = _voc_dirs(root)
    if dirs:
        out = INTERIM / f"uavpdd2023_{variant}"
        st = convert_voc("uavpdd2023", dirs[0], dirs[1], out,
                         variant=variant, copy_images=False, strict=True)
        print(st.summary())
        tiled = INTERIM / f"uavpdd2023_{variant}_tiled"
        ts = tile_dataset(out, tiled, tile=args.tile, overlap=args.overlap,
                          min_visibility=args.uniform_visibility,
                          variant=variant)
        print("  нарізка:\n" + ts.summary())
        staged.append(tiled)
    else:
        print(f"! пропущено uavpdd2023 — не знайдено VOC-розкладки в {root}")

    # --- RDD2022 China_Drone (ВІДКЛАДЕНА цільова область) ------------------- #
    root = RAW / "rdd2022_china_drone"
    dirs = _voc_dirs(root)
    if dirs:
        out = INTERIM / f"rdd2022_china_drone_{variant}"
        st = convert_voc("rdd2022_china_drone", dirs[0], dirs[1], out,
                         variant=variant, copy_images=False, strict=True)
        print(st.summary())
        staged.append(out)   # 512x512 — не нарізаємо
    else:
        print(f"! пропущено rdd2022_china_drone — немає {root}")

    # --- JURIS DRONE (YOLO, лише якщо аудит проведено) --------------------- #
    root = RAW / "juris_drone"
    spec = taxonomy.DATASETS["juris_drone"]
    if root.is_dir():
        if spec.audit_required and not args.allow_unaudited:
            print("! пропущено juris_drone: потрібен аудит розмітки. "
                  "Див. docs/DATA.md; або запусти з --allow-unaudited")
        else:
            yml = next(root.rglob("data.yaml"), None)
            if yml is None:
                print("! juris_drone: не знайдено data.yaml — "
                      "порядок класів невідомий, пропускаю")
            else:
                names = read_source_class_names(yml)
                out = INTERIM / f"juris_drone_{variant}"
                st = convert_yolo("juris_drone", root, out, names,
                                  variant=variant, copy_images=False,
                                  strict=True)
                print(st.summary())
                staged.append(out)

    if not staged:
        print("\nНічого не підготовлено. Спершу завантаж дані "
              "(docs/DATA.md).")
        sys.exit(1)

    rep = build(staged, PROCESSED / variant, variant=variant,
                seed=args.seed, link=True)
    print("\n" + rep.to_markdown())
    print(f"\ndata.yaml -> {PROCESSED / variant / 'data.yaml'}")


def prepare_coarse(args: argparse.Namespace) -> None:
    _guard()
    variant = "coarse3"
    root = RAW / "highrpd"
    if not root.is_dir():
        print(f"Немає {root}. Див. docs/DATA.md, пункт 1.")
        sys.exit(1)

    yml = next(root.rglob("data.yaml"), None)
    names = (read_source_class_names(yml) if yml
             else ["line", "block", "pit"])
    if yml is None:
        print("! data.yaml не знайдено — використано порядок за замовчуванням "
              "['line','block','pit']. ПЕРЕВІР його в джерелі: якщо порядок "
              "інший, увесь етап A навчатиметься на переплутаних мітках.")

    out = INTERIM / f"highrpd_{variant}"
    st = convert_yolo("highrpd", root, out, names, variant=variant,
                      copy_images=False, strict=True)
    print(st.summary())

    rep = build([out], PROCESSED / variant, variant=variant,
                seed=args.seed, link=True, forbid_in_train=())
    print("\n" + rep.to_markdown())
    print(f"\ndata.yaml -> {PROCESSED / variant / 'data.yaml'}")


def baseline(args: argparse.Namespace) -> None:
    from rdc.baseline import compare, evaluate_checkpoint

    root = PROCESSED / "fine5"
    if not (root / "data.yaml").exists():
        print(f"Спершу `prepare-fine` — немає {root/'data.yaml'}")
        sys.exit(1)

    res = evaluate_checkpoint(
        checkpoint=args.ckpt,
        dataset_root=root,
        split=args.split,
        device=args.device,
        imgsz=args.imgsz,
        preset=args.preset,
        dataset_label=args.label,
    )
    print()
    print(res.to_markdown())
    print()
    print(compare([res], title="Baseline без навчання"))


def train_fine(args: argparse.Namespace) -> None:
    """Етап B — навчання на точній таксономії. Один прогін, один конфіг."""
    from rdc.train import TrainConfig, train

    data = PROCESSED / "fine5" / "data.yaml"
    if not data.exists():
        print(f"Спершу `prepare-fine` — немає {data}")
        sys.exit(1)

    # Продовження після падіння (напр. процес убито через тиск на пам'ять).
    # Ultralytics відновлює оптимізатор, епоху і планувальник LR з last.pt,
    # але робить це власним шляхом, повз TrainConfig — тому force_workers
    # треба накинути тут окремо, інакше на MPS воркери знову обнуляться і
    # решта прогону піде на 22% повільніше.
    if args.resume:
        from rdc.train import force_workers
        from ultralytics import YOLO
        last = Path(args.project) / args.name / "weights" / "last.pt"
        if not last.exists():
            print(f"Немає {last} — продовжувати нема від чого")
            sys.exit(1)
        print(f"Продовження з {last}")
        with force_workers(args.workers):
            YOLO(str(last)).train(resume=True)
        return

    cfg = TrainConfig(
        data_yaml=str(data),
        init_weights=args.weights,
        variant="fine5",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        name=args.name,
        workers=args.workers,
    )
    results, run_dir = train(cfg)
    print(f"\nВаги: {run_dir / 'weights' / 'best.pt'}")
    print(f"Метрики й криві: {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-fine", help="точна таксономія (fine5)")
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--overlap", type=float, default=0.2)
    p.add_argument("--uniform-visibility", type=float, default=None,
                   metavar="THR",
                   help="однорідний поріг видимості для ВСІХ класів "
                        "(напр. 0.35) — базова гілка абляції. За "
                        "замовчуванням пороги беруться з таксономії за "
                        "класом: LC/TC=0.10, AC=0.20, PH/RP=0.35")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-unaudited", action="store_true",
                   help="включити датасети з audit_required=True")
    p.set_defaults(func=prepare_fine)

    p = sub.add_parser("prepare-coarse", help="груба таксономія (coarse3, HighRPD)")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=prepare_coarse)

    p = sub.add_parser("train-fine", help="етап B — навчання на fine5")
    p.add_argument("--weights", default="yolo26n.pt",
                   help="стартові ваги; для двостадійного — best.pt етапу A")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16,
                   help="автопідбір (-1) на MPS не працює — став явно")
    p.add_argument("--device", default="mps")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--name", default="fine5_b")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--resume", action="store_true",
                   help="продовжити перерваний прогін із last.pt")
    p.add_argument("--workers", type=int, default=0,
                   help="Ultralytics примусово обнуляє workers на MPS/CPU. "
                        ">0 знімає це обмеження (див. train.force_workers). "
                        "Спершу заміряй — виграш залежить від швидкості диска")
    p.set_defaults(func=train_fine)

    p = sub.add_parser("baseline", help="оцінити готовий чекпойнт, нуль навчання")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", default="mps")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--preset", default=None,
                   help="ключ із baseline.KNOWN_CKPT_MAPS")
    p.add_argument("--label", default=None)
    p.set_defaults(func=baseline)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
