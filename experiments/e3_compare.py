"""E3: сравнение градиентного метода и оптимизационных моделей.

Метрики: CM и CR до и после, число изменённых элементов, |Δ ln a_ij|,
τ Кендалла весов EVM, время.

Запуск: python -m experiments.e3_compare [--data data/epcm]
По умолчанию — examples/illustrative.json.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, load_collection, metrics, run_method, write_csv

METHODS = ["grad-inf", "grad-1", "grad-2", "lp4", "lp4-lex", "milfp", "param-cm"]


def run(data: Path, methods: list[str], time_limit: float) -> list[dict]:
    rows = []
    for name, a in load_collection(data):
        for meth in methods:
            m, t = run_method(meth, a, time_limit)
            row = {"matrix": name, "n": a.shape[0], "method": meth, "time_s": round(t, 4), **metrics(a, m)}
            rows.append(row)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    """Средние значения метрик по методам."""
    acc = defaultdict(list)
    for r in rows:
        if "CM_after" in r and r["CM_before"] > 0:
            acc[r["method"]].append(r)
    out = []
    for meth, rs in acc.items():
        out.append({
            "method": meth, "count": len(rs),
            "mean_CM_after": np.mean([r["CM_after"] for r in rs]),
            "share_CM_le_0.1": np.mean([r["CM_after"] <= 0.1 + 1e-6 for r in rs]),
            "mean_modified": np.mean([r["modified"] for r in rs]),
            "mean_max_log_dev": np.mean([r["max_log_dev"] for r in rs]),
            "mean_tau_evm": np.mean([r["tau_evm"] for r in rs]),
            "mean_Kii2_after": np.mean([r["Kii2_after"] for r in rs]),
            "mean_time_s": np.mean([r["time_s"] for r in rs]),
        })
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "examples" / "illustrative.json")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e3")
    args = ap.parse_args()
    rows = run(args.data, args.methods.split(","), args.time_limit)
    write_csv(rows, args.out / "e3_detail.csv")
    summ = summarize(rows)
    write_csv(summ, args.out / "e3_summary.csv")
    print(f"{'метод':10} {'CM после':>9} {'доля≤0.1':>9} {'изм.':>6} {'max|Δln|':>9} {'τ':>6} {'время,с':>8}")
    for s in summ:
        print(f"{s['method']:10} {s['mean_CM_after']:9.4f} {s['share_CM_le_0.1']:9.2f} {s['mean_modified']:6.2f} "
              f"{s['mean_max_log_dev']:9.4f} {s['mean_tau_evm']:6.3f} {s['mean_time_s']:8.4f}")
