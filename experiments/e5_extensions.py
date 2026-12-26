"""E5: модификации методов в сравнении с базовыми моделями на коллекции EPCM.

Запуск: python -m experiments.e5_extensions [--data data/epcm]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import ROOT, write_csv
from .e3_compare import run, summarize

METHODS = ["lp4", "lp4-lex", "milfp", "milfp-thr", "milfp-iter", "hybrid", "grad-2"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "epcm")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e5")
    args = ap.parse_args()
    rows = run(args.data, args.methods.split(","), args.time_limit)
    write_csv(rows, args.out / "e5_detail.csv")
    summ = summarize(rows)
    write_csv(summ, args.out / "e5_summary.csv")
    print(f"{'метод':11} {'CM':>7} {'≤0.1':>5} {'изм.':>5} {'Kii2':>6} {'max|Δln|':>8} {'τ':>5} {'время':>7}")
    for s in summ:
        print(f"{s['method']:11} {s['mean_CM_after']:7.4f} {s['share_CM_le_0.1']:5.2f} {s['mean_modified']:5.2f} "
              f"{s['mean_Kii2_after']:6.3f} {s['mean_max_log_dev']:8.3f} {s['mean_tau_evm']:5.2f} {s['mean_time_s']:7.3f}")
