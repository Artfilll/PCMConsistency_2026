"""Командный интерфейс:  python -m pcmc <команда> ...

Команды:
  analyze  FILE                 — индексы несогласованности и веса для МПС из файла;
  reduce   FILE --method M      — коррекция МПС (gradient | lp4 | lp6 | milfp | param |
                                 milfp-iter | milfp-thr | hybrid);
  rank     TABLE --criteria F   — ранжирование альтернатив с коррекцией МПС критериев;
  survey   --out F.json         — интерактивный ввод полной МПС по шкале Саати.
Входные файлы: JSON или CSV (см. pcmc/io.py). Результат печатается и,
при указании --out, сохраняется в JSON.
"""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from . import io as pio
from .gradient import gradient_reduce
from .indices import report
from .extensions import hybrid, milfp_iterative, milfp_threshold
from .lp_models import milfp_linear, milfp_parametric, min_inconsistency, min_modifications
from .pcm import log_distance, upper_pairs
from .ranking import rank_alternatives, rank_from_pcms
from .weights import METHODS, kendall_tau, weights


def _p(value: str) -> float:
    return math.inf if value in ("inf", "∞") else float(value)


def _fmt_matrix(a: np.ndarray) -> str:
    return "\n".join("  " + " ".join(f"{x:8.4f}" for x in row) for row in a)


def reduce_one(a: np.ndarray, args) -> dict:
    """Корректирует одну МПС и собирает метрики."""
    m = args.method
    if m == "gradient":
        res = gradient_reduce(a, p=args.p, h=args.h, l=args.l, scheme=args.scheme,
                              derivative=args.derivative, step=args.step, eps=args.eps,
                              max_iter=args.max_iter)
        out, info = res.matrix, {k: v for k, v in res.to_dict().items() if k != "matrix"}
    else:
        if m == "lp4":
            res = min_modifications(a, alpha=args.alpha, lexicographic=args.lex)
        elif m == "lp6":
            res = min_inconsistency(a, k=args.K, lexicographic=args.lex)
        elif m == "milfp":
            res = milfp_linear(a)
        elif m == "param":
            res = milfp_parametric(a, ratio_scale=args.ratio_scale)
        elif m == "milfp-thr":
            res = milfp_threshold(a, alpha=args.alpha)
        elif m in ("milfp-iter", "hybrid"):
            ext = milfp_iterative(a, alpha=args.alpha) if m == "milfp-iter" else hybrid(a, alpha=args.alpha)
            info = {k: v for k, v in ext.to_dict().items() if k != "matrix"}
            res = None
        else:
            raise SystemExit(f"Неизвестный метод: {m}")
        if res is None:
            out = ext.matrix
        elif res.matrix is None:
            return {"status": res.status}
        else:
            out, info = res.matrix, {k: v for k, v in res.to_dict().items() if k != "matrix"}
    w0, w1 = weights(a, args.weights), weights(out, args.weights)
    return {
        "method": m, "info": info,
        "before": report(a), "after": report(out),
        "distance": {"modified": int(np.sum(np.abs(np.log(a) - np.log(out))[np.triu_indices(a.shape[0], 1)] > 1e-6)),
                     **log_distance(a, out)},
        "weights_before": w0.tolist(), "weights_after": w1.tolist(),
        "kendall_tau": kendall_tau(w0, w1),
        "matrix": out.tolist(),
    }


def cmd_analyze(args) -> dict:
    result = {}
    for name, labels, a in pio.load_matrices(args.file):
        rep = report(a)
        rep["weights"] = {meth: weights(a, meth).round(6).tolist() for meth in METHODS}
        result[name] = rep
        print(f"== {name} (n={a.shape[0]}) ==")
        print(_fmt_matrix(a))
        print(f"  CM = {rep['CM']:.4f}   CR = {rep['CR']:.4f}   λmax = {rep['lambda_max']:.4f}")
        print(f"  Kii_1 = {rep['Kii_1']:.4f}   Kii_2 = {rep['Kii_2']:.4f}   "
              f"худшая триада = {tuple(i + 1 for i in rep['worst_triad'])}")
        for meth, w in rep["weights"].items():
            print(f"  w[{meth:15}] = {np.round(w, 4).tolist()}")
    return result


def cmd_reduce(args) -> dict:
    result = {}
    for name, labels, a in pio.load_matrices(args.file):
        r = reduce_one(a, args)
        result[name] = r
        if "after" not in r:
            print(f"== {name}: {r['status']}")
            continue
        print(f"== {name}: метод {args.method} ==")
        print(f"  CM: {r['before']['CM']:.4f} -> {r['after']['CM']:.4f};  "
              f"CR: {r['before']['CR']:.4f} -> {r['after']['CR']:.4f}")
        print(f"  изменено элементов: {r['distance']['modified']},  max|Δln a| = {r['distance']['max_log_dev']:.4f},"
              f"  τ Кендалла весов = {r['kendall_tau']:.3f}")
        print(_fmt_matrix(np.array(r["matrix"])))
    return result


def cmd_rank(args) -> dict:
    if args.table.lower().endswith(".json"):
        mats = pio.load_matrices(args.table)
        (_, attrs, crit), alts = mats[0], mats[1:]
        objects = alts[0][1]
        res = rank_from_pcms(crit, [a for _, _, a in alts], args.weights,
                             None if args.correction == "none" else args.correction)
        print(f"CM критериев: {res['criteria_CM_before']:.4f} -> {res['criteria_CM_after']:.4f}")
        print("CM альтернатив:", [f"{x['CM_before']:.3f}->{x['CM_after']:.3f}" for x in res["alternatives_info"]])
        print("Веса критериев:", dict(zip(attrs, np.round(res["criteria_weights"], 4).tolist())))
        for pos, i in enumerate(res["ranking"], 1):
            print(f"  {pos}. {objects[i]:15} {res['scores'][i]:.4f}")
        return res
    if not args.criteria or not args.directions:
        raise SystemExit("Для CSV-таблицы нужны --criteria и --directions")
    objects, attrs, values = pio.load_table_csv(args.table)
    _, _, crit = pio.load_matrices(args.criteria)[0]
    dirs = [d.strip().lower() for d in args.directions.split(",")]
    maximize = [d in ("max", "+", "1") for d in dirs]
    res = rank_alternatives(values, crit, maximize, weight_method=args.weights,
                            correction=None if args.correction == "none" else args.correction)
    print(f"CM критериев: {res['criteria_CM_before']:.4f} -> {res['criteria_CM_after']:.4f}")
    print("Веса критериев:", dict(zip(attrs, np.round(res["criteria_weights"], 4).tolist())))
    for pos, i in enumerate(res["ranking"], 1):
        print(f"  {pos}. {objects[i]:15} {res['scores'][i]:.4f}")
    res["objects"], res["attributes"] = objects, attrs
    return res


def cmd_survey(args) -> dict:
    """Интерактивный ввод МПС по шкале Саати."""
    names = [s.strip() for s in input("Имена критериев через запятую: ").split(",") if s.strip()]
    n = len(names)
    a = np.ones((n, n))
    print("Введите, во сколько раз первый критерий важнее второго (1..9 или 1/3 и т.п.)")
    for i, j in upper_pairs(n):
        while True:
            try:
                v = pio.parse_number(input(f"  {names[i]} vs {names[j]}: "))
                if not (1 / 9 - 1e-9 <= v <= 9 + 1e-9):
                    raise ValueError
                break
            except (ValueError, ZeroDivisionError):
                print("  Ожидается число из [1/9, 9]")
        a[i, j], a[j, i] = v, 1 / v
    rep = report(a)
    print(f"CM = {rep['CM']:.4f}, CR = {rep['CR']:.4f}")
    return pio.matrix_to_dict(args.name, a, names)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pcmc", description="Улучшение согласованности МПС")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="индексы и веса")
    p.add_argument("file")
    p.add_argument("--out")

    p = sub.add_parser("reduce", help="коррекция МПС")
    p.add_argument("file")
    p.add_argument("--method", default="milfp", choices=["gradient", "lp4", "lp6", "milfp", "param",
                                                         "milfp-iter", "milfp-thr", "hybrid"])
    p.add_argument("--p", type=_p, default=math.inf, help="параметр Kii_{n,p} (gradient)")
    p.add_argument("--h", type=float, default=0.1)
    p.add_argument("--l", type=float, default=1e-3)
    p.add_argument("--scheme", default="additive", choices=["additive", "multiplicative"])
    p.add_argument("--derivative", default="analytic", choices=["analytic", "fd"])
    p.add_argument("--step", default="armijo", choices=["armijo", "constant"])
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--max-iter", type=int, default=20_000)
    p.add_argument("--alpha", type=float, default=0.1, help="порог CM для lp4, milfp-iter, milfp-thr, hybrid")
    p.add_argument("--K", type=int, default=1, help="число изменений для lp6")
    p.add_argument("--lex", action="store_true", help="лексикографический режим lp4/lp6")
    p.add_argument("--ratio-scale", default="log", choices=["log", "cm"], help="шкала отношения для param")
    p.add_argument("--weights", default="evm", choices=list(METHODS))
    p.add_argument("--out")

    p = sub.add_parser("rank", help="ранжирование альтернатив")
    p.add_argument("table", help="CSV объект-признак или JSON {criteria, alternatives}")
    p.add_argument("--criteria", help="МПС критериев (JSON/CSV) — для CSV-таблицы")
    p.add_argument("--directions", help="max/min для каждого признака через запятую — для CSV-таблицы")
    p.add_argument("--weights", default="cogger_yu", choices=list(METHODS))
    p.add_argument("--correction", default="none",
                   choices=["none", "gradient", "lp4", "lp6", "milfp", "milfp-iter", "hybrid"])
    p.add_argument("--out")

    p = sub.add_parser("survey", help="интерактивный ввод МПС")
    p.add_argument("--name", default="survey")
    p.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    handler = {"analyze": cmd_analyze, "reduce": cmd_reduce, "rank": cmd_rank, "survey": cmd_survey}[args.cmd]
    result = handler(args)
    if getattr(args, "out", None):
        pio.save_json(result, args.out)
        print(f"Результат сохранён в {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
