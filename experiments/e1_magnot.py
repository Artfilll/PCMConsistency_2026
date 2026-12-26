"""E1: таблицы Magnot и др. (2022, разд. 4).

Метод запускается на число итераций из статьи и отдельно до порога eps,
результат сравнивается с опубликованным (data/reference/magnot2022_tables.json).

Запуск: python -m experiments.e1_magnot [--eps 1e-3] [--out results/e1]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from pcmc.gradient import gradient_reduce
from pcmc.indices import kii
from pcmc.pcm import from_upper, to_upper

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data" / "reference" / "magnot2022_tables.json"


def parse_p(p) -> float:
    return math.inf if p == "inf" else float(p)


def run(eps: float, out: Path) -> list[dict]:
    ref = json.loads(REF.read_text(encoding="utf-8"))
    rows = []
    for cfg in ref["runs"]:
        m = ref["matrices"][cfg["matrix"]]
        a0 = from_upper(m["n"], np.exp(m["upper_log"]))
        p = parse_p(cfg["p"])
        common = dict(p=p, h=cfg["h"], l=cfg["l"], scheme=cfg["scheme"])
        # число итераций из статьи
        fixed = gradient_reduce(a0, stop_iter=cfg["n_iter"], **common)
        ours = to_upper(fixed.matrix)
        if "upper_log" in cfg:
            paper = np.exp(cfg["upper_log"])
        else:
            paper = np.array(cfg["upper"], dtype=float)
        rel_err = np.abs(ours - paper) / paper
        # остановка по порогу
        conv = gradient_reduce(a0, eps=eps, max_iter=20 * cfg["n_iter"] + 1000, **common)
        rows.append({
            "id": cfg["id"],
            "scheme": cfg["scheme"], "p": cfg["p"], "h": cfg["h"], "l": cfg["l"],
            "n_iter_paper": cfg["n_iter"],
            "kii_p_initial": kii(a0, p),
            "kii_p_at_n": fixed.history[-1],
            "max_rel_err_vs_paper": float(rel_err.max()),
            "ours_upper": [round(float(x), 4) for x in ours],
            "paper_upper": [round(float(x), 4) for x in paper],
            "iters_to_eps": conv.iterations if conv.converged else None,
            "kii_inf_final": kii(fixed.matrix, math.inf),
        })
    out.mkdir(parents=True, exist_ok=True)
    (out / "e1_magnot.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def print_table(rows: list[dict]) -> None:
    hdr = f"{'id':12} {'n':>6} {'Kii0':>6} {'Kii(n)':>8} {'relerr':>7} {'it(eps)':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        it = r["iters_to_eps"] if r["iters_to_eps"] is not None else "-"
        print(f"{r['id']:12} {r['n_iter_paper']:>6} {r['kii_p_initial']:6.3f} {r['kii_p_at_n']:8.4f} "
              f"{r['max_rel_err_vs_paper']:7.3f} {it!s:>8}")


def additive_oscillation(out: Path) -> dict:
    """Отклонение триады по итерациям в аддитивной схеме с постоянным шагом."""
    a0 = from_upper(3, np.exp([-2, 3, 1]))
    res = {}
    for h, l in [(0.1, 1e-3), (0.01, 1e-3), (0.001, 1e-4)]:
        r = gradient_reduce(a0, p=1, h=h, l=l, scheme="additive", stop_iter=int(20 / h), keep_trajectory=True)
        tr = np.log(np.array(r.trajectory))
        t = tr[:, 0] + tr[:, 2] - tr[:, 1]
        res[str(h)] = {"t_last": t[-10:].round(4).tolist(), "final_log_upper": tr[-1].round(4).tolist()}
    (out / "e1_additive_oscillation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e1")
    args = ap.parse_args()
    rows = run(args.eps, args.out)
    print_table(rows)
    osc = additive_oscillation(args.out)
    print("\nАддитивная схема 3x3, последние значения t = b12 + b23 - b13:")
    for h, v in osc.items():
        print(f"  h={h}: t={v['t_last'][-4:]}, ln-элементы={v['final_log_upper']}")
