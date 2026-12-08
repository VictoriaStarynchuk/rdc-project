#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdc import pipeline as P                                 # noqa: E402
from rdc.geo import segments_from_geojson                     # noqa: E402
from rdc.measure import prior_for                             # noqa: E402


def _load_export(path: Path) -> Tuple[List[Tuple[str, float]], dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    raw = [(x["cls"], float(x["px_area"])) for x in d["defects"]]
    return raw, d


def _scale(raw: Sequence[Tuple[str, float]], meta: dict, segs: Sequence,
           seed: int) -> Tuple[List[Tuple[str, float]], Dict[str, float]]:
    """Те саме правило узгодження з площею коридору, що й в API.

    Важливо застосувати його ОДНАКОВО до обох джерел: інакше різниця
    рейтингів містила б ще й різницю правил масштабування, і порівняння
    нічого б не означало.
    """
    gsd = float(prior_for(meta.get("gsd_source", "uavpdd2023")).gsd_m)
    tile_px = int(meta.get("tile_px") or 640)
    n_tiles = int(meta.get("n_tiles") or 0)
    surveyed = n_tiles * (tile_px * gsd) ** 2
    corridor = sum(s.length_m * s.width_m for s in segs)
    if surveyed <= 0 or corridor <= 0 or not raw:
        return list(raw), {"scaled": 0.0}
    frac = corridor / surveyed
    info = {"surveyed_m2": round(surveyed, 1), "corridor_m2": round(corridor, 1),
            "ratio": round(frac, 4), "n_before": len(raw)}
    if frac >= 1.0:
        info["n_after"] = len(raw)
        return list(raw), info
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(raw), size=max(1, int(round(len(raw) * frac))),
                     replace=False)
    out = [raw[i] for i in sorted(idx)]
    info["n_after"] = len(out)
    return out, info


def kendall_tau(a: Sequence[float], b: Sequence[float]) -> float:
    """τ-b Кендалла. Власна реалізація, щоб не тягнути scipy у звіт."""
    n = len(a)
    conc = disc = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                ta += 1
                tb += 1
            elif da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif (da > 0) == (db > 0):
                conc += 1
            else:
                disc += 1
    n0 = n * (n - 1) / 2
    den = np.sqrt(max(1e-12, (n0 - ta) * (n0 - tb)))
    return float((conc - disc) / den)


def _state_for(path: Path, segs: Sequence, seed: int, season: str):
    raw, meta = _load_export(path)
    scaled, info = _scale(raw, meta, segs, seed)
    st = P.build_state(scaled, seed=seed,
                       gsd_source=meta.get("gsd_source", "uavpdd2023"),
                       source_desc=meta.get("source_desc", str(path)),
                       segments=list(segs))
    return st, meta, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="data/export/defects_test_model.json")
    ap.add_argument("--truth", default="data/export/defects_test.json")
    ap.add_argument("--road", default="data/geo/stryiska.geojson")
    ap.add_argument("--seg-len", type=float, default=100.0)
    ap.add_argument("--season", default="spring_autumn")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v", type=float, default=0.5)
    ap.add_argument("--draws", type=int, default=8000)
    ap.add_argument("--out", default="reports/ranking_comparison.md")
    ap.add_argument("--json", default="reports/ranking_comparison.json")
    a = ap.parse_args()

    for p in (Path(a.model), Path(a.truth), Path(a.road)):
        if not p.exists():
            sys.exit(f"немає файлу {p}")

    # ОДНІ Й ТІ САМІ ділянки для обох станів — інакше порівнюються різні
    # задачі, а не два джерела дефектів.
    segs, road_meta = segments_from_geojson(Path(a.road), seg_len_m=a.seg_len,
                                            season=a.season, seed=a.seed)
    print(f"Коридор: {road_meta['road']}, {road_meta['axis_length_m']} м, "
          f"{len(segs)} ділянок\n")

    results = {}
    for tag, path in (("truth", Path(a.truth)), ("model", Path(a.model))):
        st, meta, info = _state_for(path, segs, a.seed, a.season)
        smaa = P.rank(st, v=a.v, n_draws=a.draws, seed=a.seed)
        rows = P.ranking_rows(st, smaa, top_k=5)
        cut = P.rank_cutpoint(rows)
        stab = P.ranking_stability(rows)
        results[tag] = {"state": st, "rows": rows, "cut": cut, "stab": stab,
                        "meta": meta, "scale": info, "smaa": smaa}
        print(f"[{tag}] {meta.get('source_desc', '')}")
        print(f"    дефектів: {info.get('n_before')} -> {info.get('n_after')}")
        print(f"    точка відсікання: {cut}, tau = {stab.get('tau')}")

    # --- зіставлення ------------------------------------------------- #
    def order_map(rows: Sequence[dict]) -> Dict[str, int]:
        return {str(r["segment_id"]): i + 1 for i, r in enumerate(rows)}

    om_t, om_m = order_map(results["truth"]["rows"]), order_map(results["model"]["rows"])
    ids = sorted(set(om_t) & set(om_m))
    tau = kendall_tau([om_t[i] for i in ids], [om_m[i] for i in ids])

    overlaps = {}
    for k in (5, 7, 10):
        top_t = {r["segment_id"] for r in results["truth"]["rows"][:k]}
        top_m = {r["segment_id"] for r in results["model"]["rows"][:k]}
        overlaps[k] = len(top_t & top_m)

    print(f"\nτ між двома впорядкуваннями: {tau:.3f}")
    for k, v in overlaps.items():
        print(f"  збіг першої {k}: {v} з {k}")

    # подефектна різниця по ділянках
    def by_id(rows: Sequence[dict]) -> Dict[str, dict]:
        return {str(r["segment_id"]): r for r in rows}
    bt, bm = by_id(results["truth"]["rows"]), by_id(results["model"]["rows"])

    lines = [
        "# Порівняння рейтингу: детекції моделі проти розмітки", "",
        f"- коридор: {road_meta['road']}, {road_meta['axis_length_m']} м, "
        f"{len(segs)} ділянок",
        f"- однакові ваги, ν = {a.v}, розіграшів {a.draws}, зерно {a.seed}",
        f"- джерело «модель»: {results['model']['meta'].get('source_desc')}",
        f"- джерело «розмітка»: {results['truth']['meta'].get('source_desc')}",
        "",
        "## Головний результат", "",
        "| Показник | Розмітка | Модель |",
        "|---|---|---|",
        f"| Дефектів до масштабування | {results['truth']['scale'].get('n_before')} "
        f"| {results['model']['scale'].get('n_before')} |",
        f"| Дефектів після масштабування | {results['truth']['scale'].get('n_after')} "
        f"| {results['model']['scale'].get('n_after')} |",
        f"| Точка відсікання | {results['truth']['cut']} | {results['model']['cut']} |",
        f"| τ точковий vs ймовірнісний | {results['truth']['stab'].get('tau')} "
        f"| {results['model']['stab'].get('tau')} |",
        "",
        f"**τ між двома впорядкуваннями: {tau:.3f}**", "",
        "| Перша k | Збіг |", "|---|---|",
    ]
    for k, v in overlaps.items():
        lines.append(f"| {k} | **{v} з {k}** |")

    lines += ["", "## Ділянки: ранг і дефектність", "",
              "| Ділянка | Ранг (розмітка) | Ранг (модель) | Δ | "
              "Дефектність, % (розмітка) | Дефектність, % (модель) |",
              "|---|---|---|---|---|---|"]
    for sid in sorted(ids, key=lambda s: om_t[s]):
        rt, rm = bt[sid], bm[sid]
        dt = rt.get("defectiveness_pct")
        dm = rm.get("defectiveness_pct")
        lines.append(
            f"| {rt.get('label', sid)} | {om_t[sid]} | {om_m[sid]} | "
            f"{om_m[sid] - om_t[sid]:+d} | "
            f"{'' if dt is None else f'{float(dt):.2f}'} | "
            f"{'' if dm is None else f'{float(dm):.2f}'} |")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    jpath = Path(a.json)
    jpath.write_text(json.dumps({
        "road": road_meta["road"],
        "n_segments": len(segs),
        "v": a.v, "n_draws": a.draws, "seed": a.seed,
        "tau_between_sources": round(tau, 4),
        "top_overlap": overlaps,
        "cutpoint": {"truth": results["truth"]["cut"],
                     "model": results["model"]["cut"]},
        "stability_tau": {"truth": results["truth"]["stab"].get("tau"),
                          "model": results["model"]["stab"].get("tau")},
        "scale": {"truth": results["truth"]["scale"],
                  "model": results["model"]["scale"]},
        "ranks": {sid: {"truth": om_t[sid], "model": om_m[sid]} for sid in ids},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\nЗвіт: {out}\nJSON: {jpath}")


if __name__ == "__main__":
    main()
