#!/usr/bin/env python3


from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RAW = Path("data/raw")
MARKER = "FIXTURE.txt"

MARKER_TEXT = """СИНТЕТИЧНА ФІКСТУРА — НЕ РЕАЛЬНІ ДАНІ

Згенеровано scripts/make_fixtures.py для перевірки конвейера.
Метрики, отримані на цих даних, не є результатами роботи.

Щоб замінити на реальні дані:
    rm -rf <цей каталог>
    python scripts/fetch_data.py --list
"""

# (клас, геометрія) для генерації
Ann = Tuple[str, float, float, float, float]   # label, x0, y0, x1, y1 (абс.)


# --------------------------------------------------------------------------- #
# Процедурний рендер
# --------------------------------------------------------------------------- #

def asphalt(w: int, h: int, rng: random.Random) -> Image.Image:
    """Текстура асфальту: сірий шум + великомасштабна нерівномірність."""
    base = rng.randint(88, 132)
    n = np.random.default_rng(rng.randrange(1 << 30))
    fine = n.normal(0, 13, (h, w))
    # низькочастотна складова — плями освітлення/зносу
    ch, cw = max(2, h // 32), max(2, w // 32)
    coarse = n.normal(0, 16, (ch, cw))
    coarse = np.array(Image.fromarray(coarse).resize((w, h), Image.BICUBIC))
    arr = np.clip(base + fine + coarse, 0, 255).astype(np.uint8)
    img = Image.fromarray(np.stack([arr] * 3, axis=-1), "RGB")
    return img.filter(ImageFilter.GaussianBlur(0.4))


def _poly_crack(d: ImageDraw.ImageDraw, x: float, y: float, length: float,
                angle: float, width: int, rng: random.Random,
                dark: int) -> Tuple[float, float, float, float]:
    """Ламана лінія з дрижанням. Повертає обмежувальну рамку."""
    pts = [(x, y)]
    steps = max(3, int(length / 12))
    seg = length / steps
    a = angle
    for _ in range(steps):
        a += rng.uniform(-0.30, 0.30)
        x += seg * math.cos(a)
        y += seg * math.sin(a)
        pts.append((x, y))
    for i in range(len(pts) - 1):
        w = max(1, width + rng.choice([-1, 0, 0, 1]))
        d.line([pts[i], pts[i + 1]], fill=(dark, dark, dark + 2), width=w)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = width + 2
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def render(w: int, h: int, rng: random.Random,
           want: Sequence[str]) -> Tuple[Image.Image, List[Ann]]:
    """
    Намалювати кадр із дефектами вказаних логічних типів.

    Логічні типи: 'LC' 'TC' 'AC' 'PH' 'RP'
    """
    img = asphalt(w, h, rng)
    d = ImageDraw.Draw(img)
    anns: List[Ann] = []
    short = min(w, h)

    for kind in want:
        if kind == "LC":                      # поздовжня — вздовж кадру
            L = rng.uniform(0.35, 0.85) * h
            x = rng.uniform(0.12, 0.88) * w
            y = rng.uniform(0.02, 0.25) * h
            bb = _poly_crack(d, x, y, L, math.pi / 2 + rng.uniform(-.22, .22),
                             max(1, short // 320), rng, rng.randint(38, 66))
            anns.append(("LC", *bb))

        elif kind == "TC":                    # поперечна — впоперек кадру
            L = rng.uniform(0.35, 0.85) * w
            x = rng.uniform(0.02, 0.25) * w
            y = rng.uniform(0.12, 0.88) * h
            bb = _poly_crack(d, x, y, L, rng.uniform(-.22, .22),
                             max(1, short // 320), rng, rng.randint(38, 66))
            anns.append(("TC", *bb))

        elif kind == "AC":                    # сітка — кластер відрізків
            cx = rng.uniform(0.2, 0.8) * w
            cy = rng.uniform(0.2, 0.8) * h
            r = rng.uniform(0.08, 0.20) * short
            x0 = y0 = 1e9
            x1 = y1 = -1e9
            for _ in range(rng.randint(9, 16)):
                a = rng.uniform(0, math.pi)
                px = cx + rng.uniform(-r, r)
                py = cy + rng.uniform(-r, r)
                bb = _poly_crack(d, px, py, r * rng.uniform(0.5, 1.1), a,
                                 max(1, short // 400), rng, rng.randint(44, 72))
                x0, y0 = min(x0, bb[0]), min(y0, bb[1])
                x1, y1 = max(x1, bb[2]), max(y1, bb[3])
            anns.append(("AC", x0, y0, x1, y1))

        elif kind == "PH":                    # вибоїна — темна пляма з ореолом
            r = rng.uniform(0.035, 0.10) * short
            cx = rng.uniform(r + 4, w - r - 4)
            cy = rng.uniform(r + 4, h - r - 4)
            # нерівний контур
            pts = []
            for k in range(14):
                a = 2 * math.pi * k / 14
                rr = r * rng.uniform(0.72, 1.15)
                pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
            d.polygon(pts, fill=(rng.randint(24, 44),) * 3)
            d.line(pts + [pts[0]], fill=(rng.randint(140, 175),) * 3,
                   width=max(1, int(r * 0.12)))
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            anns.append(("PH", min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2))

        elif kind == "RP":                    # латка — світлий прямокутник
            bw = rng.uniform(0.10, 0.26) * w
            bh = rng.uniform(0.10, 0.26) * h
            x = rng.uniform(0, w - bw)
            y = rng.uniform(0, h - bh)
            tone = rng.randint(148, 180)
            d.rectangle([x, y, x + bw, y + bh], fill=(tone,) * 3)
            d.rectangle([x, y, x + bw, y + bh],
                        outline=(rng.randint(52, 76),) * 3,
                        width=max(1, short // 260))
            anns.append(("RP", x - 1, y - 1, x + bw + 1, y + bh + 1))

    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.7)))
    # обрізати рамки до кадру
    out: List[Ann] = []
    for lab, a, b, c, e in anns:
        a, b = max(0.0, a), max(0.0, b)
        c, e = min(float(w), c), min(float(h), e)
        if c - a > 3 and e - b > 3:
            out.append((lab, a, b, c, e))
    return img, out


# --------------------------------------------------------------------------- #
# Запис у форматах джерел
# --------------------------------------------------------------------------- #

def write_voc(root: Path, stem: str, img: Image.Image, anns: List[Ann],
              name_map: Dict[str, str], img_dir: str, ann_dir: str) -> None:
    (root / img_dir).mkdir(parents=True, exist_ok=True)
    (root / ann_dir).mkdir(parents=True, exist_ok=True)
    img.save(root / img_dir / f"{stem}.jpg", quality=88)
    w, h = img.size
    objs = []
    for lab, x0, y0, x1, y1 in anns:
        if lab not in name_map:
            continue
        objs.append(
            f"  <object>\n"
            f"    <name>{name_map[lab]}</name>\n"
            f"    <pose>Unspecified</pose><truncated>0</truncated>"
            f"<difficult>0</difficult>\n"
            f"    <bndbox><xmin>{int(x0)}</xmin><ymin>{int(y0)}</ymin>"
            f"<xmax>{int(x1)}</xmax><ymax>{int(y1)}</ymax></bndbox>\n"
            f"  </object>\n")
    (root / ann_dir / f"{stem}.xml").write_text(
        f"<annotation>\n"
        f"  <folder>{img_dir}</folder>\n"
        f"  <filename>{stem}.jpg</filename>\n"
        f"  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>\n"
        f"  <segmented>0</segmented>\n"
        f"{''.join(objs)}"
        f"</annotation>\n")


def write_yolo(root: Path, stem: str, img: Image.Image, anns: List[Ann],
               order: List[str], name_map: Dict[str, str]) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    img.save(root / "images" / f"{stem}.jpg", quality=88)
    w, h = img.size
    idx = {n: i for i, n in enumerate(order)}
    rows = []
    for lab, x0, y0, x1, y1 in anns:
        if lab not in name_map:
            continue
        c = idx[name_map[lab]]
        rows.append(f"{c} {((x0+x1)/2)/w:.6f} {((y0+y1)/2)/h:.6f} "
                    f"{(x1-x0)/w:.6f} {(y1-y0)/h:.6f}")
    (root / "labels" / f"{stem}.txt").write_text(
        "\n".join(rows) + ("\n" if rows else ""))


def data_yaml(root: Path, order: List[str]) -> None:
    (root / "data.yaml").write_text(
        "# СИНТЕТИЧНА ФІКСТУРА\n"
        "train: images\nval: images\n"
        f"nc: {len(order)}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(order)))


# --------------------------------------------------------------------------- #
# Датасети
# --------------------------------------------------------------------------- #

def gen_highrpd(n: int, rng: random.Random) -> Path:
    """Груба таксономія: line / block / pit. 640x640, YOLO."""
    root = RAW / "highrpd"
    order = ["line", "block", "pit"]
    nmap = {"LC": "line", "TC": "line", "AC": "block", "PH": "pit"}
    # HighRPD уже нарізаний: імітуємо тайли спільних вихідних кадрів,
    # щоб перевірився груповий спліт
    frames = max(1, n // 4)
    k = 0
    for f in range(frames):
        for t in range(4):
            want = rng.sample(["LC", "TC", "AC", "PH"], rng.randint(1, 3))
            img, anns = render(640, 640, rng, want)
            write_yolo(root, f"HR{f:04d}_{t}", img, anns, order, nmap)
            k += 1
            if k >= n:
                break
        if k >= n:
            break
    data_yaml(root, order)
    (root / MARKER).write_text(MARKER_TEXT)
    return root


def gen_uavpdd(n: int, rng: random.Random, big: bool) -> Path:
    """Точна таксономія, великі кадри -> перевіряє нарізку. VOC."""
    root = RAW / "uavpdd2023"
    nmap = {"LC": "longitudinal crack", "TC": "transverse crack",
            "AC": "alligator crack", "PH": "pothole", "RP": "repair"}
    W, H = (2592, 1944) if big else (1296, 972)
    for i in range(n):
        want = rng.sample(list(nmap), rng.randint(2, 4))
        # у великому кадрі дефектів більше
        want += rng.sample(list(nmap), rng.randint(1, 3))
        img, anns = render(W, H, rng, want)
        write_voc(root, f"DJI_{i:04d}", img, anns, nmap,
                  "JPEGImages", "Annotations")
    (root / MARKER).write_text(MARKER_TEXT)
    return root


def gen_china_drone(n: int, rng: random.Random) -> Path:
    """Відкладена цільова область. 512x512, VOC, D-нотація."""
    root = RAW / "rdd2022_china_drone"
    nmap = {"LC": "D00", "TC": "D10", "AC": "D20", "PH": "D40"}
    for i in range(n):
        want = rng.sample(list(nmap), rng.randint(1, 3))
        img, anns = render(512, 512, rng, want)
        write_voc(root, f"China_Drone_{i:06d}", img, anns, nmap,
                  "images", "annotations/xmls")
    (root / MARKER).write_text(MARKER_TEXT)
    return root


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small", action="store_true", help="швидко, менше кадрів")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--clean", action="store_true",
                    help="видалити раніше згенеровані фікстури")
    a = ap.parse_args()

    if a.clean:
        for name in ("highrpd", "uavpdd2023", "rdd2022_china_drone"):
            p = RAW / name
            if (p / MARKER).exists():
                shutil.rmtree(p)
                print(f"видалено {p}")
            elif p.exists():
                print(f"! {p} існує, але не є фікстурою (немає {MARKER}) — "
                      f"не чіпаю")
        return

    # захист від затирання реальних даних
    for name in ("highrpd", "uavpdd2023", "rdd2022_china_drone"):
        p = RAW / name
        if p.exists() and not (p / MARKER).exists():
            print(f"ВІДМОВА: {p} існує і не є фікстурою — схоже на реальні "
                  f"дані. Прибери каталог вручну, якщо це не так.")
            raise SystemExit(1)

    rng = random.Random(a.seed)
    n_hr, n_uav, n_cd = (24, 6, 20) if a.small else (120, 18, 80)

    print(f"Генерую фікстуру (seed={a.seed}, "
          f"{'small' if a.small else 'звичайний'} розмір)\n")
    for fn, args, label in (
        (gen_highrpd, (n_hr, rng), f"highrpd — {n_hr} тайлів 640x640, YOLO"),
        (gen_uavpdd, (n_uav, rng, not a.small),
         f"uavpdd2023 — {n_uav} кадрів "
         f"{'2592x1944' if not a.small else '1296x972'}, VOC"),
        (gen_china_drone, (n_cd, rng),
         f"rdd2022_china_drone — {n_cd} кадрів 512x512, VOC"),
    ):
        print(f"  {label}")
        root = fn(*args)
        n_img = sum(1 for _ in root.rglob("*.jpg"))
        n_lab = (sum(1 for _ in root.rglob("*.xml"))
                 + sum(1 for _ in root.rglob("*.txt")) - 1)
        print(f"    -> {root}  (зображень {n_img}, файлів розмітки {n_lab})")

    print("\nДалі:")
    print("  python scripts/run_pipeline.py prepare-coarse")
    print("  python scripts/run_pipeline.py prepare-fine")
    print("\nНагадування: це синтетика. Реальні дані — scripts/fetch_data.py")


if __name__ == "__main__":
    main()
