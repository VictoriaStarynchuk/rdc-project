

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

IMPEDANCE: Dict[str, float] = {"good": 1.0, "fair": 1.6, "poor": 4.0}

DETOUR_EXTRA_MAX_M = 3000.0

Node = Tuple[float, float]


def haversine_m(a: Sequence[float], b: Sequence[float]) -> float:
    lon1, lat1, lon2, lat2 = map(radians, (a[0], a[1], b[0], b[1]))
    d = 2 * asin(sqrt(sin((lat2 - lat1) / 2) ** 2
                      + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2))
    return 6371008.8 * d


def _key(pt: Sequence[float], nd: int = 7) -> Node:
    """Вузол графа. Округлення до 1e-7 градуса (~1 см) склеює точки,
    які OSM подає як спільний вузол двох way з різним форматуванням."""
    return (round(float(pt[0]), nd), round(float(pt[1]), nd))


@dataclass
class Graph:
    """Неорієнтований зважений граф вуличної мережі."""
    adj: Dict[Node, List[Tuple[Node, float, int]]] = field(default_factory=dict)
    ways: List[dict] = field(default_factory=list)
    meta: Dict[str, object] = field(default_factory=dict)

    def add_edge(self, u: Node, v: Node, w: float, way_i: int) -> None:
        if u == v:
            return
        self.adj.setdefault(u, []).append((v, w, way_i))
        self.adj.setdefault(v, []).append((u, w, way_i))

    @property
    def n_nodes(self) -> int:
        return len(self.adj)

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.adj.values()) // 2


def build_graph(path: Path | str) -> Graph:
    """Побудувати граф із GeoJSON-вивантаження вуличної мережі."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = data.get("features", [])
    if not feats:
        raise ValueError(f"{path}: у вивантаженні немає ліній")

    g = Graph(meta=dict(data.get("properties", {})))
    for i, f in enumerate(feats):
        coords = f["geometry"]["coordinates"]
        g.ways.append({"properties": f.get("properties", {}),
                       "coordinates": coords})
        for j in range(len(coords) - 1):
            u, v = _key(coords[j]), _key(coords[j + 1])
            g.add_edge(u, v, haversine_m(coords[j], coords[j + 1]), i)
    return g


# --------------------------------------------------------------------- #
# Найкоротші шляхи
# --------------------------------------------------------------------- #

def dijkstra(g: Graph, src: Node,
             blocked_edges: Optional[set] = None,
             weight_mul: Optional[Dict[frozenset, float]] = None,
             target: Optional[Node] = None
             ) -> Tuple[Dict[Node, float], Dict[Node, Optional[Node]]]:
    """
    Відстані від src.

    `blocked_edges` і `weight_mul` оперують РЕБРАМИ (frozenset із двох
    вершин), а не індексами way. Це принципово: way в OSM буває
    завдовжки з кілометр, і блокування way заради стометрової ділянки
    вирізало б із мережі півулиці — саме через це перша редакція
    повідомляла «об'їзду немає» там, де він є.
    """
    dist: Dict[Node, float] = {src: 0.0}
    prev: Dict[Node, Optional[Node]] = {src: None}
    pq: List[Tuple[float, Node]] = [(0.0, src)]
    seen: set = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in seen:
            continue
        seen.add(u)
        if target is not None and u == target:
            break
        for v, w, wi in g.adj.get(u, ()):
            e = frozenset((u, v))
            if blocked_edges and e in blocked_edges:
                continue
            ww = w * (weight_mul.get(e, 1.0) if weight_mul else 1.0)
            nd = d + ww
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def _path(prev: Dict[Node, Optional[Node]], dst: Node) -> List[Node]:
    if dst not in prev:
        return []
    out: List[Node] = []
    cur: Optional[Node] = dst
    while cur is not None:
        out.append(cur)
        cur = prev.get(cur)
    return list(reversed(out))


def nearest_node(g: Graph, pt: Sequence[float]) -> Node:
    """Найближча вершина графа. Повний перебір: вершин кілька тисяч,
    а виклик робиться десятки разів — просторовий індекс зайвий."""
    best, best_d = None, float("inf")
    for n in g.adj:
        d = (n[0] - pt[0]) ** 2 + (n[1] - pt[1]) ** 2
        if d < best_d:
            best, best_d = n, d
    if best is None:
        raise ValueError("граф порожній")
    return best


# --------------------------------------------------------------------- #
# Центральність за посередництвом (наближений Брандес)
# --------------------------------------------------------------------- #

def betweenness(g: Graph, k_pivots: int = 200, seed: int = 42
                ) -> Dict[Node, float]:
    """
    Наближена центральність за посередництвом, нормована в [0, 1].

    Повертає значення для кожної вершини. Нормування — на максимум, бо
    критерій ранжування вимагає шкали [0,1], а не абсолютних одиниць.
    """
    nodes = list(g.adj)
    n = len(nodes)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    k = min(k_pivots, n)
    pivots = [nodes[i] for i in rng.choice(n, size=k, replace=False)]

    cb: Dict[Node, float] = {v: 0.0 for v in nodes}
    for s in pivots:
        # Дейкстра з підрахунком кількості найкоротших шляхів
        sigma: Dict[Node, float] = {v: 0.0 for v in nodes}
        sigma[s] = 1.0
        dist: Dict[Node, float] = {s: 0.0}
        preds: Dict[Node, List[Node]] = {v: [] for v in nodes}
        order: List[Node] = []
        pq: List[Tuple[float, Node]] = [(0.0, s)]
        done: set = set()
        while pq:
            d, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            order.append(u)
            for v, w, _ in g.adj.get(u, ()):
                nd = d + w
                old = dist.get(v, float("inf"))
                if nd < old - 1e-9:
                    dist[v] = nd
                    sigma[v] = sigma[u]
                    preds[v] = [u]
                    heapq.heappush(pq, (nd, v))
                elif abs(nd - old) <= 1e-9 and u not in preds[v]:
                    sigma[v] += sigma[u]
                    preds[v].append(u)
        # накопичення залежностей у зворотному порядку
        delta: Dict[Node, float] = {v: 0.0 for v in nodes}
        for w_node in reversed(order):
            for p in preds[w_node]:
                if sigma[w_node] > 0:
                    delta[p] += (sigma[p] / sigma[w_node]) * (1.0 + delta[w_node])
            if w_node != s:
                cb[w_node] += delta[w_node]

    scale = n / max(1, k)                      # поправка на вибірку опорних
    vals = {v: c * scale for v, c in cb.items()}
    mx = max(vals.values()) if vals else 0.0
    if mx <= 0:
        return {v: 0.0 for v in vals}
    return {v: float(np.clip(c / mx, 0.0, 1.0)) for v, c in vals.items()}


# --------------------------------------------------------------------- #
# Прив'язка ділянок до графа
# --------------------------------------------------------------------- #

def _point_to_seg_m(p: Sequence[float], a: Sequence[float],
                    b: Sequence[float]) -> float:
    """
    Відстань від точки до відрізка, в метрах.

    Працюємо в локальних метричних координатах (рівнопроміжна проєкція
    навколо точки p): на відстанях у сотні метрів похибка нехтовна, а
    формула лишається простою. Відстань до НАЙБЛИЖЧОЇ ТОЧКИ відрізка,
    а не до його вершин — інакше середина довгого ребра вважалася б
    далекою від ділянки, уздовж якої вона лежить.
    """
    k = cos(radians(p[1]))
    px, py = p[0] * k, p[1]
    ax, ay = a[0] * k, a[1]
    bx, by = b[0] * k, b[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 <= 0:
        t = 0.0
    else:
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    cx, cy = ax + t * dx, ay + t * dy
    return sqrt((px - cx) ** 2 + (py - cy) ** 2) * 111_320.0


def _segment_edges(g: Graph, geom: Sequence[Sequence[float]],
                   tol_m: float = 25.0) -> set:
    """
    Ребра графа, що лежать У МЕЖАХ ділянки.

    Ребро вважається частиною ділянки, якщо його середина віддалена від
    полілінії ділянки не більше ніж на tol_m. Допуск 25 м покриває
    розходження між геодезично нарізаною віссю і вузлами OSM, а також
    другу проїзну частину роздільної магістралі — її теж треба
    перекривати, бо ремонт зупиняє рух в обох напрямках.
    """
    out: set = set()
    seen: set = set()
    for u, lst in g.adj.items():
        for v, _w, _wi in lst:
            e = frozenset((u, v))
            if e in seen:
                continue
            seen.add(e)
            mid = ((u[0] + v[0]) / 2.0, (u[1] + v[1]) / 2.0)
            for i in range(len(geom) - 1):
                if _point_to_seg_m(mid, geom[i], geom[i + 1]) <= tol_m:
                    out.add(e)
                    break
    return out


def attach_segments(g: Graph, segments: Sequence, k_pivots: int = 200,
                    seed: int = 42) -> Dict[str, object]:
    """
    Обчислити значущість і штраф за відсутність об'їзду для кожної
    ділянки й записати їх у самі об'єкти Segment.

    Повертає протокол: що саме обчислено, на якому графі, з якими
    параметрами — для таблиці походження і для звіту.
    """
    bc = betweenness(g, k_pivots=k_pivots, seed=seed)
    report: List[dict] = []
    n_unattached = 0

    for s in segments:
        geom = getattr(s, "geom", None)
        if not geom:
            continue
        mid = geom[len(geom) // 2]
        a_node = nearest_node(g, geom[0])
        b_node = nearest_node(g, geom[-1])
        m_node = nearest_node(g, mid)

        # значущість: середнє по трьох вузлах ділянки, щоб одиничний
        # вузол на згині не визначав оцінку всієї стометрівки
        imp = float(np.mean([bc.get(a_node, 0.0), bc.get(m_node, 0.0),
                             bc.get(b_node, 0.0)]))

        # об'їзд: прямий проїзд і найкоротший шлях без ребер ділянки
        own = _segment_edges(g, geom)

        if not own:
            # Ділянку не прив'язано до графа. Це НЕ «ідеальний об'їзд»:
            # нічого не заблоковано, тому обхідний шлях тривіально
            # збігається з прямим. Перша редакція записувала тут 0.000 і
            # мовчки видавала це за результат — саме той клас дефекту,
            # коли невиконана передумова не має спостережуваного
            # наслідку. Тепер стан фіксується явно.
            s.betweenness = imp                            # type: ignore
            report.append({
                "segment_id": getattr(s, "segment_id", "?"),
                "betweenness": round(imp, 4),
                "detour_extra_m": None, "detour_penalty": None,
                "n_edges": 0, "attached": False,
            })
            n_unattached += 1
            continue

        d_direct, _ = dijkstra(g, a_node, target=b_node)
        direct = d_direct.get(b_node, float("inf"))
        d_alt, _ = dijkstra(g, a_node, blocked_edges=own, target=b_node)
        alt = d_alt.get(b_node, float("inf"))

        if not np.isfinite(alt) or not np.isfinite(direct):
            penalty, extra = 1.0, None
        else:
            extra = max(0.0, alt - direct)
            penalty = float(np.clip(extra / DETOUR_EXTRA_MAX_M, 0.0, 1.0))

        s.betweenness = imp                                # type: ignore
        s.detour_penalty = penalty                         # type: ignore
        report.append({
            "segment_id": getattr(s, "segment_id", "?"),
            "betweenness": round(imp, 4),
            "detour_extra_m": (None if extra is None else round(extra, 1)),
            "detour_penalty": round(penalty, 4),
            "n_edges": len(own), "attached": True,
        })

    return {
        "source": g.meta.get("source", "OpenStreetMap (ODbL)"),
        "n_nodes": g.n_nodes,
        "n_edges": g.n_edges,
        "network_length_km": round(float(g.meta.get("length_m", 0.0)) / 1000, 2),
        "k_pivots": min(k_pivots, g.n_nodes),
        "seed": seed,
        "detour_extra_max_m": DETOUR_EXTRA_MAX_M,
        "bbox_caveat": (
            "Об'їзд шукається В МЕЖАХ вивантаженого району. «Альтернативи "
            "немає» означає, що її немає в цьому районі, а не в місті "
            "взагалі: маршрут може існувати поза межами bbox."),
        "n_segments": len(report),
        "n_segments_attached": len(report) - n_unattached,
        "n_segments_unattached": n_unattached,
        "tol_m": 25.0,
        "segments": report,
    }


# --------------------------------------------------------------------- #
# Маршрут в обхід пошкоджених ділянок
# --------------------------------------------------------------------- #

def route(g: Graph, src_pt: Sequence[float], dst_pt: Sequence[float],
          segments: Sequence = (), conditions: Optional[Dict[str, str]] = None
          ) -> Dict[str, object]:
    """
    Два маршрути між точками: найкоротший за відстанню і найкоротший з
    урахуванням стану покриття.

    `conditions` — відображення segment_id → клас стану (good/fair/poor).
    Ребра, що належать ділянкам у поганому стані, дорожчають за
    таблицею IMPEDANCE, тому маршрут обходить їх, якщо обхід не надто
    довгий. Якщо дешевшого обходу немає, обидва маршрути збігаються —
    і це теж відповідь: об'їхати нічим.
    """
    conditions = conditions or {}
    mul: Dict[frozenset, float] = {}
    for s in segments:
        geom = getattr(s, "geom", None)
        if not geom:
            continue
        cls = conditions.get(getattr(s, "segment_id", ""), "good")
        f = IMPEDANCE.get(cls, 1.0)
        if f == 1.0:
            continue
        for e in _segment_edges(g, geom):
            mul[e] = max(mul.get(e, 1.0), f)

    a, b = nearest_node(g, src_pt), nearest_node(g, dst_pt)

    d1, p1 = dijkstra(g, a, target=b)
    base = _path(p1, b)
    d2, p2 = dijkstra(g, a, weight_mul=mul, target=b)
    avoid = _path(p2, b)

    def _len(path: Sequence[Node]) -> float:
        return sum(haversine_m(path[i], path[i + 1])
                   for i in range(len(path) - 1))

    base_m, avoid_m = _len(base), _len(avoid)
    return {
        "from": [a[0], a[1]], "to": [b[0], b[1]],
        "baseline": {"geom": [[p[0], p[1]] for p in base],
                     "length_m": round(base_m, 1)},
        "avoiding": {"geom": [[p[0], p[1]] for p in avoid],
                     "length_m": round(avoid_m, 1)},
        "extra_m": round(avoid_m - base_m, 1),
        "extra_pct": (round(100.0 * (avoid_m - base_m) / base_m, 1)
                      if base_m > 0 else None),
        "identical": base == avoid,
        "impedance": dict(IMPEDANCE),
        "n_penalised_edges": len(mul),
    }


def report(protocol: Dict[str, object]) -> str:
    """Текстовий звіт для docs/ і для тексту роботи."""
    segs = protocol.get("segments", [])                     # type: ignore
    lines = [
        "# Граф вуличної мережі — значущість і об'їзд", "",
        f"> {protocol.get('bbox_caveat', '')}", "",
        f"- джерело: {protocol.get('source')}",
        f"- вершин: {protocol.get('n_nodes')}, ребер: {protocol.get('n_edges')}",
        f"- довжина мережі: {protocol.get('network_length_km')} км",
        f"- опорних вершин для центральності: {protocol.get('k_pivots')} "
        f"(зерно {protocol.get('seed')})",
        f"- межа додаткової відстані: "
        f"{protocol.get('detour_extra_max_m')} м",
        f"- допуск прив'язки ділянки до ребер: {protocol.get('tol_m')} м",
        f"- прив'язано ділянок: {protocol.get('n_segments_attached')} з "
        f"{protocol.get('n_segments')}", "",
        "## Обчислені ознаки ділянок", "",
        "| Ділянка | Значущість | Додатково до об'їзду | Штраф |",
        "|---|---|---|---|",
    ]
    for r in segs:                                          # type: ignore
        extra, pen = r["detour_extra_m"], r["detour_penalty"]
        if not r.get("attached", True):
            cell_r, cell_p = "не прив'язано", "—"
        else:
            cell_r = ("об'їзду немає" if extra is None
                      else f"{extra:.0f} м")
            cell_p = f"{pen:.3f}"
        lines.append(f"| {r['segment_id']} | {r['betweenness']:.3f} | "
                     f"{cell_r} | {cell_p} |")
    return "\n".join(lines)
