"""E4: влияние метода весов и коррекции МПС на ранжирование альтернатив.

Запуск: python -m experiments.e4_ranking [--data examples/repo_xlsx_example.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pcmc.io import matrix_from_dict
from pcmc.ranking import rank_from_pcms

from .common import ROOT, write_csv


def run(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    crit = matrix_from_dict(d["criteria"])[2]
    alts = [matrix_from_dict(x)[2] for x in d["alternatives"]]
    labels = d["alternatives"][0].get("labels")
    rows = []
    for wm in ["cogger_yu_repo", "cogger_yu", "evm", "gmm"]:
        for corr in ["none", "gradient", "lp4", "milfp"]:
            r = rank_from_pcms(crit, alts, wm, None if corr == "none" else corr)
            rows.append({
                "weights": wm, "correction": corr,
                "crit_CM_after": round(r["criteria_CM_after"], 4),
                "alt_CM_after_max": round(max(x["CM_after"] for x in r["alternatives_info"]), 4),
                "criteria_weights": " ".join(f"{w:.4f}" for w in r["criteria_weights"]),
                "scores": " ".join(f"{s:.4f}" for s in r["scores"]),
                "ranking": " > ".join(labels[i] for i in r["ranking"]),
            })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "examples" / "repo_xlsx_example.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e4")
    args = ap.parse_args()
    rows = run(args.data)
    write_csv(rows, args.out / "e4_ranking.csv")
    for r in rows:
        print(f"{r['weights']:15} {r['correction']:9} CMкр={r['crit_CM_after']:.3f} "
              f"CMальт≤{r['alt_CM_after_max']:.3f}  [{r['scores']}]  {r['ranking']}")
