
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Box = Tuple[float, float, float, float]   # xyxy, абсолютні пікселі


# --------------------------------------------------------------------------- #
# Індекс конформного квантиля з поправкою на умовну валідність
# --------------------------------------------------------------------------- #

def _beta_ppf(p: float, a: float, b: float) -> float:
    """Квантиль Beta(a,b). scipy, якщо є; інакше нормальне наближення."""
    try:
        from scipy.stats import beta as _beta
        return float(_beta.ppf(p, a, b))
    except Exception:
        mean = a / (a + b)
        var = a * b / ((a + b) ** 2 * (a + b + 1))
        # z для p через обернену функцію помилок
        z = math.sqrt(2.0) * _erfinv(2.0 * p - 1.0)
        return max(0.0, min(1.0, mean + z * math.sqrt(var)))


def _erfinv(y: float) -> float:
    """Наближення обернення erf (Winitzki), точності ~1e-3 достатньо."""
    if y <= -1.0:
        return -float("inf")
    if y >= 1.0:
        return float("inf")
    a = 0.147
    ln1my2 = math.log(1.0 - y * y)
    t1 = 2.0 / (math.pi * a) + ln1my2 / 2.0
    return math.copysign(math.sqrt(max(0.0, math.sqrt(t1 * t1 - ln1my2 / a) - t1)), y)


def quantile_index(n: int, alpha_k: float,
                   conditional_delta: Optional[float] = None) -> Tuple[int, bool]:
    """
    Індекс k (1-based) конформного квантиля серед n калібраційних оцінок.

    conditional_delta=None -> класична маргінальна гарантія:
        k = ceil((n+1)(1-alpha_k))
    conditional_delta=d    -> валідність, умовна на калібраційну вибірку:
        найменше k, при якому Beta(k, n+1-k).ppf(d) >= 1-alpha_k

    Повертає (k, is_infinite). is_infinite=True означає, що при заданому n
    потрібного рівня досягти неможливо — інтервал формально нескінченний.
    Це чесна відповідь; тихо знижувати рівень не можна.
    """
    if n <= 0:
        return 0, True
    k = math.ceil((n + 1) * (1.0 - alpha_k))
    if k > n:
        return n, True
    if conditional_delta is None:
        return k, False
    target = 1.0 - alpha_k
    while k <= n:
        if _beta_ppf(conditional_delta, k, n + 1 - k) >= target:
            return k, False
        k += 1
    return n, True


def min_calibration_n(alpha_k: float,
                      conditional_delta: Optional[float] = None,
                      max_n: int = 200000) -> int:
    """
    Найменше n, при якому конформний квантиль СКІНЧЕННИЙ на рівні alpha_k.

    Маргінальна гарантія: потрібно ceil((n+1)(1-alpha_k)) <= n.
    З поправкою на умовну валідність — більше.

    Це число треба знати ЗАРАЗДІ: при замалій калібраційній вибірці
    інтервали формально нескінченні, і будь-яке "покриття 1.000" на них
    є артефактом, а не результатом.
    """
    n = 2
    while n <= max_n:
        _, inf = quantile_index(n, alpha_k, conditional_delta)
        if not inf:
            return n
        n += 1
    return max_n


def calibration_requirements(alpha: float, delta: Optional[float],
                             n_coords: int = 4) -> Dict[str, float]:
    """
    Довідка: скільки пар потрібно для рамок і для скалярної величини.

    Для рамок застосовується поправка Бонферроні, тож на координату
    рівень alpha/n_coords — і вимога до n істотно вища, ніж для скаляра.
    """
    a_box = alpha / n_coords
    d_box = (delta / n_coords) if delta is not None else None
    return {
        "alpha": alpha,
        "alpha_per_coord": a_box,
        "n_min_box_marginal": float(min_calibration_n(a_box, None)),
        "n_min_box_conditional": float(min_calibration_n(a_box, d_box))
        if d_box is not None else float("nan"),
        "n_min_scalar_marginal": float(min_calibration_n(alpha, None)),
        "n_min_scalar_conditional": float(min_calibration_n(alpha, delta))
        if delta is not None else float("nan"),
    }


def training_conditional_level(n: int, alpha: float,
                               delta: float = 0.10) -> Dict[str, float]:
    """Довідка для тексту роботи: якого рівня вимагає поправка."""
    k_marg, _ = quantile_index(n, alpha, None)
    k_cond, inf = quantile_index(n, alpha, delta)
    return {
        "n": float(n),
        "alpha": alpha,
        "delta": delta,
        "k_marginal": float(k_marg),
        "k_conditional": float(k_cond),
        "effective_level_marginal": k_marg / (n + 1),
        "effective_level_conditional": k_cond / (n + 1),
        "infeasible": float(inf),
    }


# --------------------------------------------------------------------------- #
# Зіставлення прогнозів з GT
# --------------------------------------------------------------------------- #

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4) xyxy, b: (M,4) xyxy -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    ax0, ay0, ax1, ay1 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx0, by0, bx1, by1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix0 = np.maximum(ax0, bx0)
    iy0 = np.maximum(ay0, by0)
    ix1 = np.minimum(ax1, bx1)
    iy1 = np.minimum(ay1, by1)
    iw = np.clip(ix1 - ix0, 0, None)
    ih = np.clip(iy1 - iy0, 0, None)
    inter = iw * ih
    area_a = np.clip(ax1 - ax0, 0, None) * np.clip(ay1 - ay0, 0, None)
    area_b = np.clip(bx1 - bx0, 0, None) * np.clip(by1 - by0, 0, None)
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_greedy(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thr: float = 0.5,
    class_aware: bool = True,
) -> List[Tuple[int, int, float]]:
    """
    Жадібне зіставлення за спаданням score. Повертає [(pred_i, gt_j, iou)].

    Кожен GT використовується не більше разу — так само, як у обчисленні mAP,
    тож калібрація узгоджена з метрикою.
    """
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return []
    order = np.argsort(-pred_scores)
    M = iou_matrix(pred_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), dtype=bool)
    out: List[Tuple[int, int, float]] = []
    for i in order:
        cand = M[i].copy()
        cand[used] = -1.0
        if class_aware:
            cand[gt_cls != pred_cls[i]] = -1.0
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            used[j] = True
            out.append((int(i), j, float(cand[j])))
    return out


# --------------------------------------------------------------------------- #
# Калібратор координат рамки
# --------------------------------------------------------------------------- #

@dataclass
class BoxConformal:
    """
    conditional_delta:
        None -> класична маргінальна гарантія (усереднена по калібраційних
                вибірках). Приблизно половина вибірок дасть покриття нижче
                номіналу — див. шапку модуля.
        0.10 -> валідність, умовна на калібраційну вибірку: з імовірністю
                >= 0.90 реалізоване покриття буде >= 1-alpha.
                Для спільної гарантії поправка застосовується покоординатно
                на рівні (alpha/4, delta/4), тож обидві межі об'єднання
                (по 4 координатах і по калібраційному розіграшу) виконуються.
    """
    alpha: float = 0.10
    iou_thr: float = 0.5
    class_aware: bool = True
    conditional_delta: Optional[float] = 0.10
    n_calib: int = 0
    # квантилі нормованих залишків для x0, y0, x1, y1
    q: Optional[List[float]] = None
    k_index: List[int] = field(default_factory=list)
    infinite_coords: List[str] = field(default_factory=list)
    per_class_q: Dict[str, List[float]] = field(default_factory=dict)

    COORDS = ("x0", "y0", "x1", "y1")

    # --- допоміжне ---------------------------------------------------------- #
    @staticmethod
    def _scores(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """Нормовані абсолютні залишки, (N,4)."""
        w = np.clip(pred[:, 2] - pred[:, 0], 1e-6, None)
        h = np.clip(pred[:, 3] - pred[:, 1], 1e-6, None)
        scale = np.stack([w, h, w, h], axis=1)
        return np.abs(pred - gt) / scale

    def _quantile(self, scores: np.ndarray,
                  alpha_k: float) -> Tuple[float, bool, int]:
        """Конформний квантиль з поправкою на умовну валідність."""
        n = len(scores)
        if n == 0:
            return float("inf"), True, 0
        delta_k = (self.conditional_delta / 4.0
                   if self.conditional_delta is not None else None)
        k, inf = quantile_index(n, alpha_k, delta_k)
        if inf or k > n:
            return float("inf"), True, k
        return float(np.sort(scores)[k - 1]), False, k

    # --- API ---------------------------------------------------------------- #
    def calibrate(
        self,
        matched_pred: np.ndarray,
        matched_gt: np.ndarray,
        matched_cls: Optional[Sequence[str]] = None,
        min_per_class: int = 40,
    ) -> "BoxConformal":
        """
        matched_pred / matched_gt: (N,4) xyxy зіставлених пар.
        matched_cls: назви класів для класозалежної калібрації.
        """
        matched_pred = np.asarray(matched_pred, dtype=float)
        matched_gt = np.asarray(matched_gt, dtype=float)
        if matched_pred.shape != matched_gt.shape or matched_pred.ndim != 2:
            raise ValueError("matched_pred і matched_gt мусять бути (N,4)")

        s = self._scores(matched_pred, matched_gt)
        self.n_calib = len(s)
        alpha_k = self.alpha / 4.0     # Бонферроні: 4 координати, двобічно

        qs: List[float] = []
        ks: List[int] = []
        self.infinite_coords = []
        for k in range(4):
            qk, inf, kidx = self._quantile(s[:, k], alpha_k)
            qs.append(qk)
            ks.append(kidx)
            if inf:
                self.infinite_coords.append(self.COORDS[k])
        self.q = qs
        self.k_index = ks

        if matched_cls is not None:
            cls = np.asarray(matched_cls)
            for c in sorted(set(cls.tolist())):
                m = cls == c
                if m.sum() < min_per_class:
                    continue
                self.per_class_q[str(c)] = [
                    self._quantile(s[m][:, k], alpha_k)[0] for k in range(4)]
        return self

    def intervals(self, boxes: np.ndarray,
                  classes: Optional[Sequence[str]] = None) -> np.ndarray:
        """
        boxes: (N,4) xyxy -> (N,4,2) нижня/верхня межа для кожної координати.
        Якщо для класу є власний квантиль — використовується він.
        """
        if self.q is None:
            raise RuntimeError("Спершу calibrate()")
        boxes = np.asarray(boxes, dtype=float)
        w = np.clip(boxes[:, 2] - boxes[:, 0], 1e-6, None)
        h = np.clip(boxes[:, 3] - boxes[:, 1], 1e-6, None)
        scale = np.stack([w, h, w, h], axis=1)

        Q = np.tile(np.asarray(self.q, dtype=float), (len(boxes), 1))
        if classes is not None and self.per_class_q:
            for i, c in enumerate(classes):
                if str(c) in self.per_class_q:
                    Q[i] = self.per_class_q[str(c)]

        delta = Q * scale
        return np.stack([boxes - delta, boxes + delta], axis=-1)

    def evaluate_coverage(
        self,
        matched_pred: np.ndarray,
        matched_gt: np.ndarray,
        classes: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """
        Емпіричне покриття на НЕЗАЛЕЖНІЙ вибірці.
        Ключове число роботи: joint_coverage має бути >= 1 - alpha.
        """
        iv = self.intervals(np.asarray(matched_pred, dtype=float), classes)
        gt = np.asarray(matched_gt, dtype=float)
        inside = (gt >= iv[:, :, 0]) & (gt <= iv[:, :, 1])
        res = {f"coverage_{c}": float(inside[:, k].mean())
               for k, c in enumerate(self.COORDS)}
        res["joint_coverage"] = float(inside.all(axis=1).mean())
        res["nominal"] = 1.0 - self.alpha
        res["n_eval"] = float(len(gt))
        w = np.clip(matched_pred[:, 2] - matched_pred[:, 0], 1e-6, None)
        h = np.clip(matched_pred[:, 3] - matched_pred[:, 1], 1e-6, None)
        widths = (iv[:, :, 1] - iv[:, :, 0])
        res["mean_interval_frac_x"] = float(
            (widths[:, 0] / w).mean())
        res["mean_interval_frac_y"] = float(
            (widths[:, 1] / h).mean())
        # Позначка достовірності: при нескінченних інтервалах покриття
        # тривіально дорівнює 1 і НЕ є результатом.
        res["degenerate"] = 1.0 if self.infinite_coords else 0.0
        return res

    def is_degenerate(self) -> bool:
        """True, якщо хоч одна координата має нескінченний інтервал."""
        return bool(self.infinite_coords)

    def required_n(self) -> Dict[str, float]:
        return calibration_requirements(self.alpha, self.conditional_delta)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False,
                                         indent=2, default=str))

    @classmethod
    def load(cls, path: Path) -> "BoxConformal":
        d = json.loads(Path(path).read_text())
        obj = cls(alpha=d["alpha"], iou_thr=d["iou_thr"],
                  class_aware=d.get("class_aware", True),
                  conditional_delta=d.get("conditional_delta"))
        obj.n_calib = d.get("n_calib", 0)
        obj.q = d.get("q")
        obj.k_index = d.get("k_index", [])
        obj.infinite_coords = d.get("infinite_coords", [])
        obj.per_class_q = d.get("per_class_q", {})
        return obj


# --------------------------------------------------------------------------- #
# Калібратор скалярної величини (площа дефекту)
# --------------------------------------------------------------------------- #

@dataclass
class ScalarConformal:
    """
    Інтервал для однієї виміряної величини — площі дефекту в м².

    relative=True: score = |pred - gt| / max(pred, eps), інтервал
    мультиплікативний. Для площ це правильніше за адитивний: похибка
    масштабується з розміром дефекту (і з невизначеністю GSD).
    """
    alpha: float = 0.10
    relative: bool = True
    conditional_delta: Optional[float] = 0.10
    n_calib: int = 0
    q: Optional[float] = None
    k_index: int = 0
    is_infinite: bool = False

    def calibrate(self, pred: Sequence[float],
                  gt: Sequence[float]) -> "ScalarConformal":
        p = np.asarray(pred, dtype=float)
        g = np.asarray(gt, dtype=float)
        if p.shape != g.shape:
            raise ValueError("pred і gt мусять мати однакову довжину")
        s = (np.abs(p - g) / np.clip(np.abs(p), 1e-9, None)
             if self.relative else np.abs(p - g))
        n = self.n_calib = len(s)
        k, inf = quantile_index(n, self.alpha, self.conditional_delta)
        self.k_index = k
        if inf or n == 0 or k > n:
            self.q, self.is_infinite = float("inf"), True
        else:
            self.q, self.is_infinite = float(np.sort(s)[k - 1]), False
        return self

    def interval(self, pred: Sequence[float]) -> np.ndarray:
        if self.q is None:
            raise RuntimeError("Спершу calibrate()")
        p = np.asarray(pred, dtype=float)
        d = self.q * np.abs(p) if self.relative else np.full_like(p, self.q)
        return np.stack([np.clip(p - d, 0.0, None), p + d], axis=-1)

    def evaluate_coverage(self, pred: Sequence[float],
                          gt: Sequence[float]) -> Dict[str, float]:
        iv = self.interval(pred)
        g = np.asarray(gt, dtype=float)
        inside = (g >= iv[:, 0]) & (g <= iv[:, 1])
        rel_width = ((iv[:, 1] - iv[:, 0]) /
                     np.clip(np.abs(np.asarray(pred, dtype=float)), 1e-9, None))
        return {
            "coverage": float(inside.mean()),
            "nominal": 1.0 - self.alpha,
            "n_eval": float(len(g)),
            "mean_relative_width": float(rel_width.mean()),
        }


# --------------------------------------------------------------------------- #
# Звіт
# --------------------------------------------------------------------------- #

def coverage_report(rows: Sequence[Tuple[str, Dict[str, float]]]) -> str:
    """
    rows: [(назва_вибірки, результат evaluate_coverage)]
    Перша вибірка — в домені, наступні — зсунуті.
    """
    degenerate = any(r.get("degenerate", 0.0) > 0 for _, r in rows)
    if degenerate:
        return "\n".join([
            "## Емпіричне покриття conformal-інтервалів", "",
            "**РЕЗУЛЬТАТ НЕ ОТРИМАНО: калібраційна вибірка замала.**", "",
            "Щонайменше одна координата має нескінченний інтервал, тому "
            "будь-яке значення покриття тут тривіально дорівнювало б 1.000 і "
            "НЕ є результатом. Такі числа свідомо не наводяться — це саме та "
            "хиба, через яку наївні реалізації conformal заявляють гарантію, "
            "якої не мають.", "",
            "Потрібна більша калібраційна вибірка — див. "
            "`calibration_requirements()`.",
        ])

    lines = ["## Емпіричне покриття conformal-інтервалів", "",
             "| Вибірка | n | Номінал | Спільне покриття | x-інтервал (частка w) |",
             "|---|---|---|---|---|"]
    for name, r in rows:
        lines.append(
            f"| {name} | {int(r.get('n_eval', 0))} | "
            f"{r.get('nominal', 0):.2f} | "
            f"**{r.get('joint_coverage', r.get('coverage', 0)):.3f}** | "
            f"{r.get('mean_interval_frac_x', float('nan')):.3f} |")
    lines += ["",
              "Очікування: у домені покриття в межах +/-2 п.п. від номіналу. "
              "Падіння покриття на зсунутій вибірці — очікуваний і вартий "
              "звітування результат (порушення обмінності)."]
    return "\n".join(lines)
