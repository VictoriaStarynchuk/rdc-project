

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Критерії
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Criterion:
    """
    Критерій критичності.

    direction: 'max' — більше значення означає ВИЩУ критичність;
               'min' — менше значення означає вищу критичність
               (наприклад наявність об'їзду знижує критичність).
    """
    key: str
    name_ua: str
    direction: str
    source: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.direction not in ("max", "min"):
            raise ValueError(f"{self.key}: direction мусить бути max|min")


#: Базовий набір критеріїв. Кожен має джерело — це те, що читатиме комісія.
DEFAULT_CRITERIA: List[Criterion] = [
    Criterion("condition", "Стан покриття (рівень дефектності)", "max",
              "ДСТУ 8954:2019, Дод. Е",
              "площинна частка дефектів; шар L3"),
    Criterion("urgency", "Нормативна терміновість усунення", "max",
              "ДСТУ 3587, строки за категорією і сезоном",
              "обернена до статутного строку — фактор із закону"),
    Criterion("exposure", "Транспортна експозиція", "max",
              "ДБН В.2.3-4:2015 (категорія ↔ інтенсивність)",
              "проксі AADT: відкритих даних інтенсивності по Україні немає"),
    Criterion("importance", "Значущість у мережі", "max",
              "betweenness centrality на графі Overture Maps",
              "відтворюваний проксі функціональної значущості"),
    Criterion("accidents", "Аварійність ділянки", "max",
              "data.gov.ua — місця концентрації ДТП",
              "виявлений ризик, оновлюється щороку"),
    Criterion("detour", "Наявність об'їзду", "min",
              "граф Overture: приріст довжини маршруту при вилученні ребра",
              "чим кращий об'їзд, тим нижча критичність"),
]


# --------------------------------------------------------------------------- #
# Нормування
# --------------------------------------------------------------------------- #

def to_benefit(X: np.ndarray, criteria: Sequence[Criterion]) -> np.ndarray:
    """Привести всі критерії до вигляду «більше = критичніше»."""
    X = np.asarray(X, dtype=float).copy()
    if X.shape[1] != len(criteria):
        raise ValueError(f"X має {X.shape[1]} стовпців, критеріїв "
                         f"{len(criteria)}")
    for j, c in enumerate(criteria):
        if c.direction == "min":
            col = X[:, j]
            X[:, j] = col.max() + col.min() - col     # дзеркальне відображення
    return X


def minmax(X: np.ndarray) -> np.ndarray:
    """Min-max нормування в [0,1] по стовпцях. Сталий стовпець -> 0.5."""
    X = np.asarray(X, dtype=float)
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng = hi - lo
    out = np.full_like(X, 0.5)
    ok = rng > 1e-12
    out[:, ok] = (X[:, ok] - lo[ok]) / rng[ok]
    return out


# --------------------------------------------------------------------------- #
# Ваги: об'єктивні
# --------------------------------------------------------------------------- #

def weights_entropy(X: np.ndarray) -> np.ndarray:
    """
    Ентропійні ваги. Експерти не потрібні взагалі.

        p_ij = x_ij / Σ_i x_ij
        E_j  = -(1/ln m) Σ_i p_ij ln p_ij
        d_j  = 1 - E_j          (розкид інформації)
        w_j  = d_j / Σ_k d_k

    Критерій, за яким усі альтернативи однакові, не несе інформації для
    впорядкування і отримує нульову вагу — це і є сенс методу.
    """
    Z = minmax(np.asarray(X, dtype=float)) + 1e-12   # додатність для log
    m = Z.shape[0]
    if m < 2:
        raise ValueError("потрібно >= 2 альтернатив")
    P = Z / Z.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(P > 0, P * np.log(P), 0.0)
    E = -term.sum(axis=0) / math.log(m)
    d = 1.0 - E
    if d.sum() <= 1e-12:
        return np.full(Z.shape[1], 1.0 / Z.shape[1])
    return d / d.sum()


def weights_critic(X: np.ndarray) -> np.ndarray:
    """
    CRITIC: контраст (σ) × конфліктність (Σ(1-r)).

        C_j = σ_j · Σ_k (1 - r_jk)
        w_j = C_j / Σ C

    На відміну від ентропії враховує кореляції: критерій, що дублює
    інший, отримує меншу вагу.
    """
    Z = minmax(np.asarray(X, dtype=float))
    n = Z.shape[1]
    sd = Z.std(axis=0, ddof=1) if Z.shape[0] > 1 else np.zeros(n)
    if n == 1:
        return np.array([1.0])
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(Z, rowvar=False)
    R = np.nan_to_num(R, nan=0.0)
    conflict = (1.0 - R).sum(axis=1)
    C = sd * conflict
    if C.sum() <= 1e-12:
        return np.full(n, 1.0 / n)
    return C / C.sum()


# --------------------------------------------------------------------------- #
# Ваги: експертні (BWM)
# --------------------------------------------------------------------------- #

#: Consistency Index для BWM за значенням a_BW (Rezaei 2015, нелінійна модель).
#: Наводиться як довідка; для лінійної моделі показником є саме xi*.
BWM_CI = {1: 0.00, 2: 0.44, 3: 1.00, 4: 1.63, 5: 2.30,
          6: 3.00, 7: 3.73, 8: 4.47, 9: 5.23}


@dataclass
class BwmResult:
    weights: np.ndarray
    xi: float                      # xi* — показник неузгодженості
    consistency_ratio: float       # xi* / CI(a_BW), довідково
    best: int
    worst: int
    feasible: bool
    message: str = ""

    def is_consistent(self, thr: float = 0.10) -> bool:
        """Для лінійної BWM орієнтир: xi* нижче ~0.1 — добра узгодженість."""
        return self.feasible and self.xi <= thr


def weights_bwm(best: int, worst: int,
                best_to_others: Sequence[float],
                others_to_worst: Sequence[float]) -> BwmResult:
    """
    Best-Worst Method, лінійна модель (Rezaei 2016).

    Потребує лише 2n-3 порівнянь замість n(n-1)/2 в AHP — найкраще
    співвідношення «час експерта / інформація», що критично, коли
    експертів мало.

    best / worst: індекси найважливішого і найменш важливого критеріїв.
    best_to_others[j]: наскільки best важливіший за j (шкала 1..9),
        best_to_others[best] мусить бути 1.
    others_to_worst[j]: наскільки j важливіший за worst,
        others_to_worst[worst] мусить бути 1.

    Задача ЛП:
        min xi
        |w_best - a_Bj · w_j| <= xi   для всіх j
        |w_j - a_jW · w_worst| <= xi  для всіх j
        Σ w = 1,  w >= 0
    """
    from scipy.optimize import linprog

    aB = np.asarray(best_to_others, dtype=float)
    aW = np.asarray(others_to_worst, dtype=float)
    n = len(aB)
    if len(aW) != n:
        raise ValueError("best_to_others і others_to_worst різної довжини")
    if not (0 <= best < n and 0 <= worst < n):
        raise ValueError("індекси best/worst поза межами")
    if best == worst:
        raise ValueError("best і worst мусять бути різними критеріями")
    if abs(aB[best] - 1.0) > 1e-9:
        raise ValueError("best_to_others[best] мусить бути 1")
    if abs(aW[worst] - 1.0) > 1e-9:
        raise ValueError("others_to_worst[worst] мусить бути 1")
    if np.any(aB < 1) or np.any(aB > 9) or np.any(aW < 1) or np.any(aW > 9):
        raise ValueError("порівняння мусять бути в шкалі 1..9")

    # змінні: [w_0..w_{n-1}, xi]
    A_ub: List[List[float]] = []
    b_ub: List[float] = []

    for j in range(n):
        if j == best:
            continue
        # w_best - aB_j * w_j - xi <= 0
        row = [0.0] * (n + 1)
        row[best] += 1.0
        row[j] -= aB[j]
        row[n] = -1.0
        A_ub.append(row); b_ub.append(0.0)
        # -(w_best - aB_j * w_j) - xi <= 0
        row = [0.0] * (n + 1)
        row[best] -= 1.0
        row[j] += aB[j]
        row[n] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    for j in range(n):
        if j == worst:
            continue
        # w_j - aW_j * w_worst - xi <= 0
        row = [0.0] * (n + 1)
        row[j] += 1.0
        row[worst] -= aW[j]
        row[n] = -1.0
        A_ub.append(row); b_ub.append(0.0)
        row = [0.0] * (n + 1)
        row[j] -= 1.0
        row[worst] += aW[j]
        row[n] = -1.0
        A_ub.append(row); b_ub.append(0.0)

    A_eq = [[1.0] * n + [0.0]]
    b_eq = [1.0]
    c = [0.0] * n + [1.0]
    bounds = [(0.0, None)] * n + [(0.0, None)]

    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  A_eq=np.array(A_eq), b_eq=np.array(b_eq),
                  bounds=bounds, method="highs")
    if not res.success:
        return BwmResult(np.full(n, 1.0 / n), float("inf"), float("inf"),
                         best, worst, False,
                         f"ЛП не розв'язано: {res.message}")

    w = np.asarray(res.x[:n], dtype=float)
    w = w / w.sum()
    xi = float(res.x[n])
    a_bw = int(round(aB[worst]))
    ci = BWM_CI.get(a_bw, 5.23)
    cr = xi / ci if ci > 0 else 0.0
    return BwmResult(w, xi, cr, best, worst, True)


# --------------------------------------------------------------------------- #
# Агрегатори
# --------------------------------------------------------------------------- #

@dataclass
class VikorResult:
    S: np.ndarray            # зважена манхеттенська відстань до ідеалу
    R: np.ndarray            # зважена чебишевська (некомпенсаторний член)
    Q: np.ndarray            # компроміс; менше = критичніше
    score: np.ndarray        # 1 - Q_норм; більше = критичніше
    rank: np.ndarray         # 1 = найкритичніша
    v: float


def vikor(X: np.ndarray, w: Sequence[float], v: float = 0.5) -> VikorResult:
    """
    VIKOR. Вхід X уже приведений до «більше = критичніше».

        d_ij = (f*_j - x_ij) / (f*_j - f^-_j)
        S_i  = Σ_j w_j d_ij            (компенсаторна складова)
        R_i  = max_j w_j d_ij          (НЕкомпенсаторна складова)
        Q_i  = v·(S_i-S*)/(S⁻-S*) + (1-v)·(R_i-R*)/(R⁻-R*)

    Член R не дає високому значенню одного критерію компенсувати
    критичне значення іншого — саме тому VIKOR обраний для задачі,
    дотичної до безпеки руху.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.shape[1] != len(w):
        raise ValueError("розмірність X і ваг не збігається")
    if abs(w.sum() - 1.0) > 1e-6:
        w = w / w.sum()

    f_best = X.max(axis=0)
    f_worst = X.min(axis=0)
    rng = f_best - f_worst
    D = np.zeros_like(X)
    ok = rng > 1e-12
    D[:, ok] = (f_best[ok] - X[:, ok]) / rng[ok]

    S = (w * D).sum(axis=1)
    R = (w * D).max(axis=1)

    def norm(a: np.ndarray) -> np.ndarray:
        lo, hi = a.min(), a.max()
        return np.zeros_like(a) if hi - lo < 1e-12 else (a - lo) / (hi - lo)

    Q = v * norm(S) + (1.0 - v) * norm(R)
    score = 1.0 - Q
    order = np.argsort(Q, kind="stable")          # менше Q = критичніше
    rank = np.empty(len(Q), dtype=int)
    rank[order] = np.arange(1, len(Q) + 1)
    return VikorResult(S=S, R=R, Q=Q, score=score, rank=rank, v=v)


def compensation_demo(v_grid: Sequence[float] = (1.0, 0.75, 0.5, 0.25, 0.0)
                      ) -> str:
    """
    Демонстрація того, що параметр v справді керує компенсаторністю.

    Готовий підрозділ роботи: три альтернативи, з яких одна відмінна за
    двома критеріями і критично погана за третім. Показує, що при повній
    компенсації (v=1) вона стає першою, а при некомпенсаторній
    агрегації (v=0) — останньою.

    Це перетворює вибір v з довільного параметра на обґрунтоване
    проєктне рішення з виміряним наслідком.
    """
    crit = list(DEFAULT_CRITERIA[:3])
    X = np.array([[0.55, 0.55, 0.55],
                  [0.95, 0.95, 0.02],
                  [0.60, 0.62, 0.58]])
    labels = ["A — рівна", "B — відмінна у двох, критична в третьому",
              "C — рівномірно вища"]
    w = np.full(3, 1.0 / 3.0)
    Xb = to_benefit(X, crit)

    lines = ["## Параметр v: керування рівнем компенсації", "",
             "Тестові альтернативи (усі критерії «більше = критичніше»):", "",
             "| Альтернатива | " + " | ".join(c.key for c in crit) + " |",
             "|---|" + "---|" * len(crit)]
    for lab, row in zip(labels, X):
        lines.append(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in row) + " |")

    lines += ["", "| v | Сенс | Ранг A | Ранг B | Ранг C |",
              "|---|---|---|---|---|"]
    for v in v_grid:
        r = vikor(Xb, w, v=float(v))
        sense = ("лише S — L1, повна компенсація" if v >= 0.999 else
                 "лише R — L∞, без компенсації" if v <= 0.001 else
                 "змішана")
        lines.append(f"| {v:.2f} | {sense} | {r.rank[0]} | **{r.rank[1]}** | "
                     f"{r.rank[2]} |")

    tc, tr = topsis(Xb, w)
    lines += [f"| — | TOPSIS (L2, для порівняння) | {tr[0]} | **{tr[1]}** | "
              f"{tr[2]} |", "",
              "**Висновок.** При v = 1 два добрі критерії альтернативи B "
              "перекривають один критичний, і вона виходить на перше місце. "
              "При v = 0 некомпенсаторний член R цього не допускає. Для "
              "задачі, дотичної до безпеки руху, обрано v <= 0.5, і це "
              "рішення має виміряний наслідок, а не є довільним.", ""]
    return "\n".join(lines)


def topsis(X: np.ndarray, w: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """
    TOPSIS — для порівняння з VIKOR.

    Формально належить до компенсаторних методів (зважена сума відстаней),
    але евклідова норма сама по собі карає одиничне велике відхилення
    сильніше за манхеттенську. Тому на конкретних даних TOPSIS може дати
    той самий результат, що VIKOR при v=0 — див. compensation_demo().
    Принципова відмінність VIKOR не в кращих результатах, а в наявності
    явного параметра рівня компенсації.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    denom = np.sqrt((X ** 2).sum(axis=0))
    denom[denom < 1e-12] = 1.0
    V = (X / denom) * w
    A_plus = V.max(axis=0)
    A_minus = V.min(axis=0)
    d_plus = np.sqrt(((V - A_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - A_minus) ** 2).sum(axis=1))
    tot = d_plus + d_minus
    tot[tot < 1e-12] = 1.0
    C = d_minus / tot
    order = np.argsort(-C, kind="stable")
    rank = np.empty(len(C), dtype=int)
    rank[order] = np.arange(1, len(C) + 1)
    return C, rank


# --------------------------------------------------------------------------- #
# Монте-Карло: невизначеність вимірювання × невизначеність ваг
# --------------------------------------------------------------------------- #

@dataclass
class SmaaResult:
    """Індекси прийнятності рангів у стилі SMAA."""
    ids: List[str]
    n_draws: int
    weight_mode: str
    rank_acceptability: np.ndarray     # (m, m): b[i, r] = P(альт. i має ранг r+1)
    p_top_k: Dict[int, np.ndarray]     # k -> P(rank <= k) для кожної альтернативи
    central_weights: np.ndarray        # (m, n): типові ваги, за яких i найкритичніша
    confidence: np.ndarray             # (m,): частка розіграшів, де i найкритичніша
    mean_rank: np.ndarray
    point_rank: np.ndarray             # ранг за точковими вагами і значеннями

    def top_k_table(self, k: int = 5, limit: int = 15) -> str:
        p = self.p_top_k.get(k)
        if p is None:
            return ""
        order = np.argsort(self.point_rank)
        lines = [f"| Ділянка | Ранг (точковий) | Сер. ранг | P(ранг ≤ {k}) | "
                 f"P(перша) |", "|---|---|---|---|---|"]
        for i in order[:limit]:
            lines.append(f"| {self.ids[i]} | {self.point_rank[i]} | "
                         f"{self.mean_rank[i]:.1f} | **{p[i]:.3f}** | "
                         f"{self.confidence[i]:.3f} |")
        return "\n".join(lines)


def _sample_values(X: np.ndarray, X_lo: Optional[np.ndarray],
                   X_hi: Optional[np.ndarray],
                   rng: np.random.Generator) -> np.ndarray:
    """
    Розіграш значень критеріїв у межах їхньої невизначеності.

    (lo, hi) трактуються як 90% інтервал. Для додатних величин
    використовується логнормальний розподіл — узгоджено з rdc.measure,
    де похибка масштабується з величиною.
    """
    if X_lo is None or X_hi is None:
        return X
    out = X.copy()
    span = X_hi - X_lo
    live = span > 1e-12
    if not live.any():
        return out
    mid = np.clip(X, 1e-9, None)
    # sigma з 90% інтервалу: hi/lo = exp(2*1.645*sigma)
    ratio = np.clip(X_hi, 1e-9, None) / np.clip(X_lo, 1e-9, None)
    sigma = np.log(np.clip(ratio, 1.0 + 1e-9, None)) / (2 * 1.645)
    draw = rng.lognormal(np.log(mid) - sigma ** 2 / 2, sigma)
    out[live] = draw[live]
    return out


def monte_carlo_ranking(
    ids: Sequence[str],
    X: np.ndarray,
    criteria: Sequence[Criterion],
    w_point: Optional[Sequence[float]] = None,
    X_lo: Optional[np.ndarray] = None,
    X_hi: Optional[np.ndarray] = None,
    n_draws: int = 10000,
    weight_mode: str = "dirichlet",
    concentration: float = 30.0,
    v: float = 0.5,
    top_k: Sequence[int] = (1, 3, 5, 10),
    seed: int = 0,
) -> SmaaResult:
    """
    Об'єднана симуляція: похибка вимірювання × невизначеність ваг.

    weight_mode:
      'dirichlet' — ваги розігруються навколо точкових w_point з
            концентрацією `concentration`. Відповідає ситуації «ваги
            оцінені, але неточно».
      'uniform'   — ваги рівномірні по симплексу (повний SMAA). Відповідає
            ситуації «ваги не задаються взагалі»; це формально найсильніша
            відповідь на питання «звідки ваги».
      'fixed'     — ваги не розігруються; лише похибка вимірювання.

    ВАЖЛИВО: рівномірний розподіл по симплексу — це Dirichlet(1,...,1).
    Розігрувати uniform[0,1] і нормувати НЕ можна: це зсуває вибірку до
    центроїда симплекса і штучно занижує розкид рангів.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    if len(ids) != m:
        raise ValueError("довжина ids не збігається з кількістю рядків X")
    if n != len(criteria):
        raise ValueError("кількість стовпців X не збігається з критеріями")

    w0 = (np.full(n, 1.0 / n) if w_point is None
          else np.asarray(w_point, dtype=float))
    w0 = w0 / w0.sum()

    Xb = to_benefit(X, criteria)
    point = vikor(Xb, w0, v=v)

    counts = np.zeros((m, m), dtype=float)
    rank_sum = np.zeros(m, dtype=float)
    best_count = np.zeros(m, dtype=float)
    w_accum = np.zeros((m, n), dtype=float)

    Xb_lo = to_benefit(X_lo, criteria) if X_lo is not None else None
    Xb_hi = to_benefit(X_hi, criteria) if X_hi is not None else None
    if Xb_lo is not None and Xb_hi is not None:
        Xb_lo, Xb_hi = np.minimum(Xb_lo, Xb_hi), np.maximum(Xb_lo, Xb_hi)

    for _ in range(n_draws):
        if weight_mode == "uniform":
            w = rng.dirichlet(np.ones(n))
        elif weight_mode == "dirichlet":
            w = rng.dirichlet(np.clip(w0 * concentration, 1e-3, None))
        elif weight_mode == "fixed":
            w = w0
        else:
            raise ValueError(f"невідомий weight_mode={weight_mode}")

        Xs = _sample_values(Xb, Xb_lo, Xb_hi, rng)
        r = vikor(Xs, w, v=v).rank
        counts[np.arange(m), r - 1] += 1.0
        rank_sum += r
        top = int(np.argmin(r))
        best_count[top] += 1.0
        w_accum[top] += w

    b = counts / n_draws
    p_top: Dict[int, np.ndarray] = {}
    for k in top_k:
        kk = min(int(k), m)
        p_top[int(k)] = b[:, :kk].sum(axis=1)

    central = np.zeros((m, n), dtype=float)
    nz = best_count > 0
    central[nz] = w_accum[nz] / best_count[nz, None]
    central[~nz] = w0

    return SmaaResult(
        ids=list(ids), n_draws=n_draws, weight_mode=weight_mode,
        rank_acceptability=b, p_top_k=p_top, central_weights=central,
        confidence=best_count / n_draws, mean_rank=rank_sum / n_draws,
        point_rank=point.rank,
    )


# --------------------------------------------------------------------------- #
# Аналіз чутливості: OAT і критичний критерій
# --------------------------------------------------------------------------- #

@dataclass
class SensitivityResult:
    criterion: str
    min_rel_change: Optional[float]   # найменша відносна зміна ваги, що змінює лідера
    direction: str                    # 'up' | 'down' | '-'
    new_leader: Optional[str]
    stability_lo: float               # межі, у яких лідер не змінюється
    stability_hi: float


def sensitivity_oat(
    ids: Sequence[str],
    X: np.ndarray,
    criteria: Sequence[Criterion],
    w: Sequence[float],
    v: float = 0.5,
    grid: Sequence[float] = tuple(np.arange(0.05, 3.01, 0.05)),
) -> List[SensitivityResult]:
    """
    Аналіз чутливості «по одному критерію за раз».

    Для кожного критерію знаходить найменшу відносну зміну його ваги
    (решта перемасштабовуються пропорційно), що змінює ЛІДЕРА рейтингу.
    Критерій з найменшою такою зміною є «критичним» — саме його вагу
    треба обґрунтовувати найретельніше.

    Це найдешевший рівень захисту ваг, і його очікує будь-яка комісія.
    """
    X = np.asarray(X, dtype=float)
    Xb = to_benefit(X, criteria)
    w0 = np.asarray(w, dtype=float)
    w0 = w0 / w0.sum()
    base_leader = int(np.argmin(vikor(Xb, w0, v=v).rank))

    out: List[SensitivityResult] = []
    for j, c in enumerate(criteria):
        found: Optional[Tuple[float, str, int]] = None
        lo_ok, hi_ok = 1.0, 1.0
        for f in sorted(set(float(g) for g in grid)):
            if abs(f - 1.0) < 1e-9:
                continue
            wj = w0.copy()
            wj[j] = w0[j] * f
            rest = 1.0 - wj[j]
            if rest <= 1e-9:
                continue
            others = np.delete(np.arange(len(w0)), j)
            s = w0[others].sum()
            if s <= 1e-12:
                continue
            wj[others] = w0[others] / s * rest
            leader = int(np.argmin(vikor(Xb, wj, v=v).rank))
            if leader != base_leader:
                if found is None or abs(f - 1.0) < abs(found[0] - 1.0):
                    found = (f, "up" if f > 1 else "down", leader)
            else:
                if f > 1.0:
                    hi_ok = max(hi_ok, f)
                else:
                    lo_ok = min(lo_ok, f)

        out.append(SensitivityResult(
            criterion=c.key,
            min_rel_change=(abs(found[0] - 1.0) if found else None),
            direction=(found[1] if found else "-"),
            new_leader=(ids[found[2]] if found else None),
            stability_lo=lo_ok, stability_hi=hi_ok,
        ))

    out.sort(key=lambda r: (r.min_rel_change is None,
                            r.min_rel_change or 0.0))
    return out


# --------------------------------------------------------------------------- #
# Порівняння маршрутів ваг
# --------------------------------------------------------------------------- #

def compare_weight_routes(
    ids: Sequence[str],
    X: np.ndarray,
    criteria: Sequence[Criterion],
    routes: Dict[str, np.ndarray],
    v: float = 0.5,
) -> str:
    """
    Таблиця конвергентної валідності: чи узгоджуються маршрути ваг.

    Якщо різні способи отримання ваг дають схожі рейтинги — результат
    робастний, і це сильніший аргумент, ніж будь-яке обґрунтування
    одного набору ваг.
    """
    from scipy.stats import kendalltau, spearmanr

    Xb = to_benefit(np.asarray(X, dtype=float), criteria)
    ranks: Dict[str, np.ndarray] = {}
    lines = ["## Ваги за маршрутами", "",
             "| Критерій | " + " | ".join(routes) + " |",
             "|---" * (len(routes) + 1) + "|"]
    for j, c in enumerate(criteria):
        cells = " | ".join(f"{routes[r][j]:.3f}" for r in routes)
        lines.append(f"| {c.key} | {cells} |")

    for name, w in routes.items():
        ranks[name] = vikor(Xb, w, v=v).rank

    lines += ["", "## Узгодженість рейтингів між маршрутами", "",
              "| Пара | Kendall τ-b | Spearman ρ | Спільних у топ-5 |",
              "|---|---|---|---|"]
    names = list(routes)
    pairs: List[Tuple[str, str, float, int, int]] = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ra, rb = ranks[names[a]], ranks[names[b]]
            tau = float(kendalltau(ra, rb).statistic)
            rho = float(spearmanr(ra, rb).statistic)
            k = min(5, len(ra))
            top_a = set(np.argsort(ra)[:k].tolist())
            top_b = set(np.argsort(rb)[:k].tolist())
            overlap = len(top_a & top_b)
            pairs.append((names[a], names[b], tau, overlap, k))
            lines.append(f"| {names[a]} ↔ {names[b]} | {tau:.3f} | "
                         f"{rho:.3f} | {overlap}/{k} |")

    # Інтерпретація МУСИТЬ залежати від отриманих чисел, а не бути
    # заздалегідь написаним висновком. Пороги: tau >= 0.7 — висока
    # узгодженість, 0.4-0.7 — помірна, < 0.4 — низька.
    taus = [p[2] for p in pairs]
    lines += ["", "### Інтерпретація", ""]
    if not taus:
        lines.append("Порівнювати нічого — задано менше двох маршрутів.")
        return "\n".join(lines)

    lo, hi = min(taus), max(taus)
    strong = [p for p in pairs if p[2] >= 0.70]
    weak = [p for p in pairs if p[2] < 0.40]

    lines.append(f"Kendall τ-b між маршрутами: від **{lo:.3f}** до "
                 f"**{hi:.3f}**.")
    lines.append("")
    if strong:
        lines.append("Висока узгодженість (τ ≥ 0.70): " + ", ".join(
            f"{a} ↔ {b} (τ={t:.3f})" for a, b, t, _, _ in strong)
            + ". Для цих пар рейтинг не є артефактом способу задання ваг — "
              "це конвергентна валідність.")
        lines.append("")
    if weak:
        lines.append("**Низька узгодженість (τ < 0.40): " + ", ".join(
            f"{a} ↔ {b} (τ={t:.3f})" for a, b, t, _, _ in weak)
            + ".** Це НЕ можна подавати як конвергентну валідність. "
              "Розбіжність сама є результатом і вимагає обговорення: "
              "різні маршрути ваг дають різні рейтинги, отже вибір "
              "маршруту впливає на рішення і має бути обґрунтований "
              "окремо. Найчастіша причина — CRITIC дає велику вагу "
              "найбільш «конфліктному» критерію, що не збігається з "
              "експертним уявленням про важливість.")
        lines.append("")
    if not strong and not weak:
        lines.append("Узгодженість помірна (0.40 ≤ τ < 0.70) для всіх пар: "
                     "маршрути дають схожі, але не тотожні рейтинги. "
                     "Це проміжний результат — потрібен аналіз чутливості "
                     "та розподіли рангів, щоб оцінити практичну стійкість "
                     "топу.")
        lines.append("")
    lines.append("Незалежно від τ, практично значущим є перетин у ТОПІ: "
                 "фінансується верх списку, а не весь рейтинг. Тому "
                 "стовпець «спільних у топ-5» важливіший за глобальну τ.")
    lines.append("")
    return "\n".join(lines)


def criteria_table(criteria: Sequence[Criterion] = tuple(DEFAULT_CRITERIA)
                   ) -> str:
    lines = ["## Критерії критичності", "",
             "| Ключ | Критерій | Напрямок | Джерело |", "|---|---|---|---|"]
    for c in criteria:
        d = "більше = критичніше" if c.direction == "max" else "менше = критичніше"
        lines.append(f"| `{c.key}` | {c.name_ua} | {d} | {c.source} |")
    lines += ["", "Примітки:", ""]
    for c in criteria:
        if c.note:
            lines.append(f"- `{c.key}`: {c.note}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(criteria_table())
