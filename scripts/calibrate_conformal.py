#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rdc.conformal import (BoxConformal, ScalarConformal,
                           calibration_requirements, coverage_report,
                           match_greedy, training_conditional_level)
from rdc.measure import prior_for
from rdc.predict import predict_tiled
from rdc.taxonomy import classes_for

PROC = Path("data/processed")


def load_gt(labels_dir: Path, stem: str, W: int, H: int
            ) -> Tuple[np.ndarray, np.ndarray]:
    """YOLO-мітки -> (boxes xyxy абс., classes)."""
    p = labels_dir / f"{stem}.txt"
    boxes: List[List[float]] = []
    cls: List[int] = []
    if not p.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    for line in p.read_text().strip().splitlines():
        f = line.split()
        if len(f) < 5:
            continue
        c = int(float(f[0]))
        cx, cy, bw, bh = (float(v) for v in f[1:5])
        boxes.append([(cx - bw / 2) * W, (cy - bh / 2) * H,
                      (cx + bw / 2) * W, (cy + bh / 2) * H])
        cls.append(c)
    return np.asarray(boxes, dtype=float), np.asarray(cls, dtype=int)


def collect_pairs(model, split_dir: Path, names: List[str], device: str,
                  imgsz: int, conf: float, iou_match: float,
                  limit: Optional[int] = None,
                  only_prefix: Optional[str] = None,
                  exclude_prefix: Optional[str] = None) -> Dict[str, np.ndarray]:
    """
    Зіставити прогнози з GT по всьому спліту.

    Повертає масиви зіставлених пар: pred (N,4), gt (N,4), cls (N,),
    а також піксельні площі для скалярного калібратора.
    """
    from PIL import Image

    img_dir, lbl_dir = split_dir / "images", split_dir / "labels"
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if only_prefix:
        paths = [p for p in paths if p.stem.startswith(only_prefix)]
    if exclude_prefix:
        paths = [p for p in paths if not p.stem.startswith(exclude_prefix)]
    if limit:
        paths = paths[:limit]

    P: List[List[float]] = []
    G: List[List[float]] = []
    C: List[str] = []
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        dets = predict_tiled(model, p, imgsz=imgsz, conf=conf, device=device)
        if not dets:
            continue
        gtb, gtc = load_gt(lbl_dir, p.stem, W, H)
        if len(gtb) == 0:
            continue
        pb = np.array([d.xyxy for d in dets], dtype=float)
        ps = np.array([d.conf for d in dets], dtype=float)
        pc = np.array([d.cls for d in dets], dtype=int)
        for i, j, _ in match_greedy(pb, ps, pc, gtb, gtc,
                                    iou_thr=iou_match, class_aware=True):
            P.append(pb[i].tolist())
            G.append(gtb[j].tolist())
            C.append(names[pc[i]] if 0 <= pc[i] < len(names) else str(pc[i]))

    return {
        "pred": np.asarray(P, dtype=float).reshape(-1, 4),
        "gt": np.asarray(G, dtype=float).reshape(-1, 4),
        "cls": np.asarray(C, dtype=object),
        "n_images": np.asarray([len(paths)]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", default=str(PROC / "fine5"))
    ap.add_argument("--variant", default="fine5")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.05,
                    help="низький навмисно: калібруємо геометрію зіставлених "
                         "детекцій, а не поріг")
    ap.add_argument("--iou-match", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--delta", type=float, default=0.10,
                    help="поправка на умовну валідність; 0 = вимкнути")
    ap.add_argument("--shift-prefix", default="rdd2022_china_drone",
                    help="префікс імен файлів відкладеної зсунутої області")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = classes_for(a.variant)
    root = Path(a.dataset)
    delta = a.delta if a.delta > 0 else None

    print(f"ваги: {a.weights}\nкласи: {names}\n")

    req = calibration_requirements(a.alpha, delta)
    print("Вимоги до розміру калібраційної вибірки "
          f"(alpha={a.alpha}"
          + (f", delta={a.delta}" if delta else ", без поправки") + "):")
    print(f"  рамки  (Бонферроні, alpha/коорд = {req['alpha_per_coord']:.4f}): "
          f"n >= {req['n_min_box_marginal']:.0f} маргінально"
          + (f", n >= {req['n_min_box_conditional']:.0f} з поправкою"
             if delta else ""))
    print(f"  скаляр: n >= {req['n_min_scalar_marginal']:.0f} маргінально"
          + (f", n >= {req['n_min_scalar_conditional']:.0f} з поправкою"
             if delta else ""))
    print()

    # --- калібрація: val (в домені) ------------------------------------- #
    print("збираю пари на val (калібрація)...")
    cal = collect_pairs(model, root / "val", names, a.device, a.imgsz,
                        a.conf, a.iou_match, a.limit)
    n_cal = len(cal["pred"])
    print(f"  зіставлено пар: {n_cal}")
    if n_cal < 20:
        print("\nЗАМАЛО пар для калібрації (< 20). Це очікувано на "
              "фікстурі або недонавченій моделі: conformal потребує, щоб "
              "модель узагалі щось знаходила.\n"
              "Що робити: більше даних, більше епох, або нижчий --conf.")
        sys.exit(2)

    box = BoxConformal(alpha=a.alpha, conditional_delta=delta).calibrate(
        cal["pred"], cal["gt"], matched_cls=cal["cls"].tolist())
    print(f"  квантилі (норм.): "
          f"{[round(q, 4) for q in (box.q or [])]}")
    print(f"  індекси квантилів: {box.k_index}")
    if box.infinite_coords:
        print(f"  ! нескінченні координати: {box.infinite_coords} — "
              f"калібраційної вибірки замало для alpha={a.alpha}")

    # площа рамки як скалярна величина
    def bbox_area(b: np.ndarray) -> np.ndarray:
        return (np.clip(b[:, 2] - b[:, 0], 0, None)
                * np.clip(b[:, 3] - b[:, 1], 0, None))

    sca = ScalarConformal(alpha=a.alpha, relative=True,
                          conditional_delta=delta).calibrate(
        bbox_area(cal["pred"]), bbox_area(cal["gt"]))

    rows: List[Tuple[str, Dict[str, float]]] = []
    scalar_rows: List[Tuple[str, Dict[str, float]]] = []

    print("\nзбираю пари на test (в домені, без відкладеної області)...")
    ind = collect_pairs(model, root / "test", names, a.device, a.imgsz,
                        a.conf, a.iou_match, a.limit,
                        exclude_prefix=a.shift_prefix)
    if len(ind["pred"]):
        rows.append((f"test в домені (n={len(ind['pred'])})",
                     box.evaluate_coverage(ind["pred"], ind["gt"],
                                           ind["cls"].tolist())))
        scalar_rows.append((f"test в домені (n={len(ind['pred'])})",
                            sca.evaluate_coverage(bbox_area(ind["pred"]),
                                                  bbox_area(ind["gt"]))))
        print(f"  зіставлено пар: {len(ind['pred'])}")
    else:
        print("  пар немає")

    print(f"\nзбираю пари на відкладеній зсунутій області "
          f"({a.shift_prefix})...")
    sh = collect_pairs(model, root / "test", names, a.device, a.imgsz,
                       a.conf, a.iou_match, a.limit,
                       only_prefix=a.shift_prefix)
    if len(sh["pred"]):
        rows.append((f"ЗСУВ домену: {a.shift_prefix} (n={len(sh['pred'])})",
                     box.evaluate_coverage(sh["pred"], sh["gt"],
                                           sh["cls"].tolist())))
        scalar_rows.append((f"ЗСУВ домену (n={len(sh['pred'])})",
                            sca.evaluate_coverage(bbox_area(sh["pred"]),
                                                  bbox_area(sh["gt"]))))
        print(f"  зіставлено пар: {len(sh['pred'])}")
    else:
        print("  пар немає")

 
    lvl = training_conditional_level(n_cal, a.alpha / 4.0,
                                     (a.delta or 0.10) / 4.0)
    degenerate = box.is_degenerate()
    out = ["# Conformal prediction — калібрування та покриття", "",
           f"- ваги: `{a.weights}`",
           f"- калібраційна вибірка: val, **{n_cal} зіставлених пар** "
           f"(IoU >= {a.iou_match}, conf >= {a.conf})",
           f"- рівень: alpha = {a.alpha}"
           + (f", поправка на умовну валідність delta = {a.delta}"
              if delta else ", БЕЗ поправки (маргінальна гарантія)"),
           f"- потрібно пар: рамки n >= {req['n_min_box_marginal']:.0f} "
           f"(маргінально)"
           + (f" / {req['n_min_box_conditional']:.0f} (з поправкою)"
              if delta else "")
           + f"; скаляр n >= {req['n_min_scalar_marginal']:.0f}"
           + (f" / {req['n_min_scalar_conditional']:.0f}" if delta else ""),
           ""]

    if degenerate:
        out += [
            "> **ВИБІРКА ЗАМАЛА.** Координати "
            f"{', '.join(box.infinite_coords)} мають нескінченні інтервали, "
            f"бо {n_cal} пар недостатньо для alpha/4 = "
            f"{a.alpha/4:.4f} на координату. Числа покриття для рамок нижче "
            "не наводяться: на нескінченних інтервалах вони тривіально "
            "дорівнювали б 1.000.",
            ""]

    out += ["## Ефект поправки на умовну валідність (на координату)", "",
            f"При n = {n_cal}, alpha/4 = {a.alpha/4:.4f}, "
            f"delta/4 = {(a.delta or 0.10)/4:.4f}: "
            f"індекс квантиля {lvl['k_marginal']:.0f} -> "
            f"{lvl['k_conditional']:.0f}, ефективний рівень "
            f"{lvl['effective_level_marginal']:.4f} -> "
            f"{lvl['effective_level_conditional']:.4f}"
            + (" (недосяжно при цьому n)" if lvl["infeasible"] else "") + ".",
            "",
           "Класична гарантія split conformal є маргінальною — усередненою "
           "по калібраційних вибірках. Для однієї конкретної вибірки "
           "реалізоване покриття розподілене як Beta(k, n+1-k), тож "
           "приблизно половина вибірок дає покриття нижче номіналу. "
           "Поправка підбирає k так, щоб "
           "P(реалізоване покриття >= 1-alpha) >= 1-delta.",
           ""]

    if rows:
        out += [coverage_report(rows), ""]
    if scalar_rows and sca.is_infinite:
        out += ["## Покриття для площі рамки (скалярна величина)", "",
                f"**РЕЗУЛЬТАТ НЕ ОТРИМАНО:** {n_cal} пар недостатньо для "
                f"alpha = {a.alpha}"
                + (f" з поправкою delta = {a.delta}" if delta else "")
                + f"; потрібно n >= "
                f"{req['n_min_scalar_conditional' if delta else 'n_min_scalar_marginal']:.0f}. "
                "Інтервал нескінченний, тож покриття тривіально дорівнювало б "
                "1.000.", ""]
    elif scalar_rows:
        out += ["## Покриття для площі рамки (скалярна величина)", "",
                f"Індекс квантиля k = {sca.k_index} з {sca.n_calib}.", "",
                "| Вибірка | n | Номінал | Покриття | Сер. відносна ширина |",
                "|---|---|---|---|---|"]
        for nm, r in scalar_rows:
            out.append(f"| {nm} | {int(r['n_eval'])} | {r['nominal']:.2f} | "
                       f"**{r['coverage']:.3f}** | "
                       f"{r['mean_relative_width']:.3f} |")
        out.append("")

    if degenerate:
        out += ["## Інтерпретація", "",
                "Порівняння покриття в домені та під зсувом не виконано — "
                f"калібраційна вибірка ({n_cal} пар) замала. "
                f"Потрібно щонайменше {req['n_min_box_marginal']:.0f} пар "
                "для скінченних інтервалів рамок.", "",
                "Як збільшити кількість пар: більший валідаційний спліт; "
                "довше навчання (слабка модель дає мало зіставлень); нижчий "
                "--conf; менший --iou-match. Останні два розширюють вибірку "
                "за рахунок якості зіставлення, тож змінювати їх треба "
                "усвідомлено і фіксувати в звіті.", ""]
    elif len(rows) >= 2:
        d = rows[0][1]["joint_coverage"] - rows[1][1]["joint_coverage"]
        out += ["## Інтерпретація", "",
                f"Падіння спільного покриття при зсуві домену: "
                f"**{d:+.3f}** ({rows[0][1]['joint_coverage']:.3f} -> "
                f"{rows[1][1]['joint_coverage']:.3f}).", "",
                "Гарантія conformal тримається на обмінності калібраційної "
                "й тестової вибірок. Відкладена область відрізняється "
                "ракурсом, роздільністю і командою розмітки, тож обмінність "
                "порушена і покриття деградує. Це очікуваний і вартий "
                "звітування результат; мітигація — weighted / adaptive "
                "conformal prediction.", ""]

    out += ["---", "",
            "Апріор GSD для метричного шару: "
            f"`{prior_for('uavpdd2023').summary()}`", ""]

    Path("reports").mkdir(exist_ok=True)
    Path("reports/conformal.md").write_text("\n".join(out))
    box.save(Path("reports/conformal_box.json"))
    print("\n" + "\n".join(out))
    print("reports/conformal.md і reports/conformal_box.json записано")


if __name__ == "__main__":
    main()
