#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdc.geo import segments_from_geojson                    # noqa: E402
from rdc.network import attach_segments, build_graph, report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--network", default="data/geo/network_stryiska.geojson",
                    help="вивантаження вуличної мережі (fetch_network.py)")
    ap.add_argument("--road", default="data/geo/stryiska.geojson",
                    help="вісь демонстраційного коридору (fetch_road.py)")
    ap.add_argument("--seg-len", type=float, default=100.0)
    ap.add_argument("--k-pivots", type=int, default=200,
                    help="опорних вершин для наближеного Брандеса")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/geo/network_protocol.json")
    ap.add_argument("--report", default="reports/network.md")
    a = ap.parse_args()

    net_path, road_path = Path(a.network), Path(a.road)
    for p in (net_path, road_path):
        if not p.exists():
            sys.exit(f"немає файлу {p} — спершу запустіть fetch_network.py "
                     f"та fetch_road.py")

    print(f"Граф: {net_path}")
    t0 = time.time()
    g = build_graph(net_path)
    print(f"  вершин {g.n_nodes}, ребер {g.n_edges} "
          f"({time.time() - t0:.1f} c)")

    segs, meta = segments_from_geojson(road_path, seg_len_m=a.seg_len)
    print(f"Коридор: {meta['road']}, {meta['axis_length_m']} м, "
          f"{len(segs)} ділянок")

    print(f"Центральність: {a.k_pivots} опорних вершин…")
    t0 = time.time()
    proto = attach_segments(g, segs, k_pivots=a.k_pivots, seed=a.seed)
    print(f"  готово за {time.time() - t0:.1f} c")

    bw = [s.betweenness for s in segs]
    dp = [s.detour_penalty for s in segs]
    print(f"\nЗначущість у мережі: {min(bw):.3f} … {max(bw):.3f}")
    print(f"Штраф за об'їзд:     {min(dp):.3f} … {max(dp):.3f}")
    rows = proto["segments"]                                 # type: ignore
    n_att = sum(1 for r in rows if r.get("attached"))
    n_no_detour = sum(1 for r in rows
                      if r.get("attached") and r.get("detour_extra_m") is None)
    extras = [r["detour_extra_m"] for r in rows
              if r.get("detour_extra_m") is not None]
    print(f"Прив'язано ділянок до графа: {n_att} з {len(segs)}")
    if n_att < len(segs):
        print(f"  УВАГА: {len(segs) - n_att} ділянок не прив'язано — для них "
              f"штраф за об'їзд НЕ обчислено (а не дорівнює нулю)")
    print(f"Без альтернативного маршруту в межах району: {n_no_detour} "
          f"з {n_att}")
    if extras:
        import statistics
        print(f"Додаткова відстань об'їзду: {min(extras):.0f} … "
              f"{max(extras):.0f} м, медіана {statistics.median(extras):.0f} м")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(proto, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\nПротокол: {out}")

    rep = Path(a.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(report(proto), encoding="utf-8")
    print(f"Звіт:     {rep}")


if __name__ == "__main__":
    main()
