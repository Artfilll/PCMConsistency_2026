"""E6: сравнение методов на МПС из файла МПР_Расчеты.xlsx.

12 матриц: 5 несогласованных (задача Muhisn и др., 2015) и 7 согласованных.
Для задачи Muhisn рассчитывается и порядок кандидатов после коррекции.

Запуск: python -m experiments.e6_lazarenko
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import ROOT, load_collection, metrics, run_method, write_csv
from pcmc.weights import cogger_yu

METHODS = ["lp4", "lp4-lex", "milfp", "milfp-thr", "milfp-iter", "hybrid", "grad-2"]
DATA = ROOT / "data" / "lazarenko" / "lazarenko_xlsx.json"
MUHISN = ["Muhisn_T", "Muhisn_C1", "Muhisn_C2", "Muhisn_C3", "Muhisn_C4"]


def run(methods: list[str], time_limit: float) -> list[dict]:
    rows = []
    for name, a in load_collection(DATA):
        for meth in methods:
            m, t = run_method(meth, a, time_limit)
            rows.append({"matrix": name, "n": a.shape[0], "method": meth, "time_s": round(t, 4),
                         **metrics(a, m)})
    return rows


def summarize(rows: list[dict], methods: list[str]) -> list[dict]:
    out = []
    for meth in methods:
        inc = [r for r in rows if r["method"] == meth and r["CM_before"] > 1e-9]
        con = [r for r in rows if r["method"] == meth and r["CM_before"] <= 1e-9]
        out.append({
            "method": meth,
            "incons_count": len(inc),
            "incons_share_CM_le_0.1": float(np.mean([r["CM_after"] <= 0.1 + 1e-6 for r in inc])),
            "incons_mean_modified": float(np.mean([r["modified"] for r in inc])),
            "incons_mean_CM_after": float(np.mean([r["CM_after"] for r in inc])),
            "incons_mean_tau_evm": float(np.mean([r["tau_evm"] for r in inc])),
            "cons_count": len(con),
            "cons_changed": int(sum(r["modified"] > 0 for r in con)),
            "mean_time_s": float(np.mean([r["time_s"] for r in rows if r["method"] == meth])),
        })
    return out


def muhisn_ranking(methods: list[str], time_limit: float) -> list[dict]:
    col = dict(load_collection(DATA))
    out = []
    for meth in ["none"] + methods:
        mats = [col[k] if meth == "none" else run_method(meth, col[k], time_limit)[0] for k in MUHISN]
        w = cogger_yu(mats[0])
        v = np.column_stack([cogger_yu(m) for m in mats[1:]])
        s = v @ w
        order = [f"A{i + 1}" for i in np.argsort(-s)]
        out.append({"method": meth, **{f"S_A{i + 1}": round(float(x), 4) for i, x in enumerate(s)},
                    "ranking": " > ".join(order)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e6")
    args = ap.parse_args()
    methods = args.methods.split(",")
    rows = run(methods, args.time_limit)
    write_csv(rows, args.out / "e6_detail.csv")
    summ = summarize(rows, methods)
    write_csv(summ, args.out / "e6_summary.csv")
    rank = muhisn_ranking(methods, args.time_limit)
    write_csv(rank, args.out / "e6_ranking.csv")
    print("Несогласованные МПС (5) и согласованные МПС (7):")
    print(f"{'метод':11} {'≤0.1':>5} {'изм.':>5} {'CM':>7} {'τ':>5} {'согл. изменено':>15}")
    for s in summ:
        print(f"{s['method']:11} {s['incons_share_CM_le_0.1']:5.2f} {s['incons_mean_modified']:5.2f} "
              f"{s['incons_mean_CM_after']:7.4f} {s['incons_mean_tau_evm']:5.2f} "
              f"{s['cons_changed']:>8} из {s['cons_count']}")
    print("\nРешение задачи Muhisn (веса Cogger–Yu):")
    for r in rank:
        print(f"  {r['method']:11} {r['ranking']}   " +
              "  ".join(f"{k[2:]}={r[k]:.3f}" for k in r if k.startswith("S_")))
