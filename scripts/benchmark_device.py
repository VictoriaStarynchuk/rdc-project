#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROC = Path("data/processed")

PLAN = {
    "stage_a": {"name": "Етап A — претрейн на HighRPD", "images": 11696,
                "epochs": 30},
    "stage_b": {"name": "Етап B — донавчання на тайлах UAV-PDD2023",
                "images": None, "epochs": 30},
    "ablation_a0": {"name": "Абляція A0 — COCO -> fine5", "images": None,
                    "epochs": 30},
    "ablation_a1": {"name": "Абляція A1 — дорожній ckpt -> fine5",
                    "images": None, "epochs": 30},
}


@dataclass
class BenchResult:
    device: str
    imgsz: int
    batch: int
    model: str
    n_images: int
    epochs_run: int
    total_s: float
    sec_per_epoch: float
    sec_per_image: float
    workers: int = 0
    epoch_times: List[float] = field(default_factory=list)
    ok: bool = True
    error: str = ""


def detect_devices() -> List[str]:
    out = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            out.insert(0, "0")
        if (getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()):
            out.insert(0, "mps")
    except Exception:
        pass
    return out


def hardware_info() -> Dict[str, str]:
    info = {"platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = str(torch.cuda.is_available())
        info["mps"] = str(bool(getattr(torch.backends, "mps", None)
                               and torch.backends.mps.is_available()))
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["n_gpu"] = str(torch.cuda.device_count())
    except Exception:
        pass
    if platform.system() == "Darwin":
        try:
            import subprocess
            for key, cmd in (("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
                             ("cores", ["sysctl", "-n", "hw.ncpu"]),
                             ("ram_gb", ["sysctl", "-n", "hw.memsize"])):
                v = subprocess.check_output(cmd, text=True).strip()
                if key == "ram_gb":
                    v = f"{int(v) / 1024**3:.0f}"
                info[key] = v
        except Exception:
            pass
    return info


def pick_dataset() -> Optional[Path]:
    for v in ("fine5", "coarse3"):
        y = PROC / v / "data.yaml"
        if y.exists():
            return y
    return None


def count_images(data_yaml: Path) -> int:
    try:
        import yaml
        cfg = yaml.safe_load(data_yaml.read_text())
        root = Path(cfg.get("path", data_yaml.parent))
        d = root / str(cfg.get("train", "train/images"))
        return sum(1 for p in d.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    except Exception:
        return 0


def run_one(data_yaml: Path, device: str, imgsz: int, epochs: int,
            batch: int, model: str, workdir: Path,
            workers: int = 0) -> BenchResult:
    from ultralytics import YOLO

    from rdc.train import force_workers

    n_img = count_images(data_yaml)
    if workdir.exists():
        shutil.rmtree(workdir)

    print(f"\n  пристрій={device}  imgsz={imgsz}  batch={batch}  "
          f"модель={model}  зображень={n_img}  workers={workers}")
    print(f"  прогрів + {epochs} епох...")


    epoch_times: List[float] = []
    state = {"t": 0.0}

    def _start(trainer) -> None:
        state["t"] = time.time()

    def _end(trainer) -> None:
        epoch_times.append(time.time() - state["t"])

    t0 = time.time()
    try:
        m = YOLO(model)
        m.add_callback("on_train_epoch_start", _start)
        m.add_callback("on_train_epoch_end", _end)
        kw = dict(
            data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
            device=device, project=str(workdir.parent.resolve()),
            name=workdir.name, exist_ok=True, verbose=False, plots=False,
            val=False,           # валідація тут лише заважає міряти
            save=False, patience=epochs, seed=0,
        )
        if workers > 0:
            kw["workers"] = workers
        with force_workers(workers):
            m.train(**kw)
    except Exception as e:
        return BenchResult(device, imgsz, batch, model, n_img, 0, 0.0, 0.0,
                           0.0, workers=workers, ok=False,
                           error=f"{type(e).__name__}: {e}")
    total = time.time() - t0

  
    usable = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    if not usable:                       # колбеки не спрацювали — запасний шлях
        usable = [total / max(1, epochs)]
    per_epoch = sum(usable) / len(usable)

    return BenchResult(
        device=device, imgsz=imgsz, batch=batch, model=model, n_images=n_img,
        epochs_run=epochs, total_s=total, sec_per_epoch=per_epoch,
        sec_per_image=per_epoch / max(1, n_img), workers=workers,
        epoch_times=epoch_times,
    )


def extrapolate(r: BenchResult) -> str:
    lines = ["", f"## Екстраполяція на повний план (пристрій: {r.device})", "",
             f"Виміряно: **{r.sec_per_epoch:.1f} с/епоху** на {r.n_images} "
             f"зображеннях = {r.sec_per_image*1000:.1f} мс/зображення "
             f"при imgsz={r.imgsz}.", "",
             "| Прогін | Зображень | Епох | Оцінка часу |",
             "|---|---|---|---|"]
    total_h = 0.0
    def _imgs(p):
        return p["images"] if p["images"] is not None else r.n_images
    for key, p in PLAN.items():
        n = _imgs(p)
        h = r.sec_per_image * n * p["epochs"] / 3600.0
        total_h += h
        lines.append(f"| {p['name']} | {n:,} | {p['epochs']} | "
                     f"**{h:.1f} год** |".replace(",", " "))
    core_h = (r.sec_per_image * (_imgs(PLAN["stage_a"]) * 30
                                 + _imgs(PLAN["stage_b"]) * 30) / 3600.0)
    lines += ["", f"**Двостадійний прогін (A + B): {core_h:.1f} год.** "
              f"Уся абляційна сітка: {total_h:.1f} год.", ""]

    lines.append("### Вердикт")
    lines.append("")
    if core_h <= 6:
        lines += [f"Повний двостадійний прогін за {core_h:.1f} год — **цю "
                  "машину можна використовувати як основну**. Kaggle "
                  "знадобиться хіба що для паралельних абляцій."]
    elif core_h <= 14:
        lines += [f"{core_h:.1f} год — **виконуваний нічний прогін**, але "
                  "абляційна сітка вже болюча. Розумний поділ: основний "
                  "прогін уночі тут, абляції на Kaggle паралельно.",
                  "", "Скоротити можна так: imgsz 640 -> 512 (приблизно -35% "
                  "часу), масштаб s -> n (-50%), епохи 30 -> 20 (-33%). "
                  "Перші два майже не б'ють по якості на дрібних об'єктах, "
                  "третій б'є найбільше."]
    else:
        lines += [f"{core_h:.1f} год на один двостадійний прогін — **для "
                  "основного навчання не годиться**. Це не «повільно, але "
                  "потерпимо»: при 30 годинах на абляційну сітку будь-яка "
                  "помилка в конфігурації коштує доби.",
                  "", "Що лишається робити тут (і робити добре): підготовка "
                  "даних, інференс, генерація масок, conformal, критичність, "
                  "backend, frontend, експорт у CoreML для демо.",
                  "", "Якщо Kaggle недоступний — зменшуй: imgsz 512, "
                  "масштаб n, епохи 20, і рахуй лише етап B без етапу A. "
                  "Це втрата якості, але керована."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=3,
                    help="3 достатньо: перша епоха — прогрів, дві наступні "
                         "дають стабільну оцінку")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--workers", type=int, default=0,
                    help="зняти примусове workers=0 на MPS/CPU "
                         "(див. rdc.train.force_workers) і заміряти ефект")
    ap.add_argument("--compare", action="store_true",
                    help="заміряти на всіх доступних пристроях")
    a = ap.parse_args()

    data = pick_dataset()
    if data is None:
        print("Немає підготовленого датасету.\n"
              "Спершу: make fixtures && make prepare  (або на реальних даних)")
        sys.exit(1)

    hw = hardware_info()
    print("Обладнання:")
    for k, v in hw.items():
        print(f"  {k:10s} {v}")
    print(f"\nДатасет: {data}")

    devices = detect_devices() if a.compare else [
        (detect_devices()[0] if a.device == "auto" else a.device)]

    results: List[BenchResult] = []
    for i, dev in enumerate(devices):
        r = run_one(data, dev, a.imgsz, a.epochs, a.batch, a.model,
                    Path("runs/bench") / f"dev_{dev.replace(':', '_')}_w{a.workers}",
                    workers=a.workers)
        results.append(r)
        if r.ok:
            print(f"  -> {r.sec_per_epoch:.1f} с/епоху, "
                  f"{r.sec_per_image*1000:.1f} мс/зображення")
        else:
            print(f"  -> ПОМИЛКА: {r.error}")

    ok = [r for r in results if r.ok]
    if not ok:
        print("\nЖоден прогін не вдався.")
        sys.exit(1)

    out = ["# Бенчмарк пристрою", "",
           "| Параметр | Значення |", "|---|---|"]
    for k, v in hw.items():
        out.append(f"| {k} | {v} |")
    out += ["", "| Пристрій | workers | с/епоху | мс/зображення | Відносно найшвидшого |",
            "|---|---|---|---|---|"]
    best = min(r.sec_per_image for r in ok)
    for r in ok:
        out.append(f"| {r.device} | {r.workers} | {r.sec_per_epoch:.1f} | "
                   f"{r.sec_per_image*1000:.1f} | "
                   f"{r.sec_per_image/best:.1f}× |")

    fastest = min(ok, key=lambda r: r.sec_per_image)
    out.append(extrapolate(fastest))
    out += ["", "---", "",
            f"Заміряно на {fastest.n_images} зображеннях, "
            f"{fastest.epochs_run} епох, модель {fastest.model}. "
            "Екстраполяція лінійна за кількістю зображень — для більших "
            "наборів вона трохи оптимістична (більше часу на завантаження "
            "даних), тож реальні числа будуть на 10-20% гіршими."]

    Path("reports").mkdir(exist_ok=True)
    Path("reports/benchmark.md").write_text("\n".join(out))
    Path("reports/benchmark.json").write_text(json.dumps(
        {"hardware": hw, "results": [asdict(r) for r in results]},
        ensure_ascii=False, indent=2))

    print("\n" + "\n".join(out))
    print("\nreports/benchmark.md записано")


if __name__ == "__main__":
    main()
