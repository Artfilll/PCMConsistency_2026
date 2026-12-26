"""E2: таблица 2 Rácz (2022) на коллекции EPCM.

Модели R4 (alpha = 0.1 и 0), R6 (K = 1, 2, 3) и R11 сравниваются со значениями
из data/reference/racz2022_table2.csv. Без каталога с матрицами печатается
только статистика по самой таблице.

Запуск: python -m experiments.e2_racz [--data data/epcm] [--limit 20]
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from pcmc.indices import koczkodaj_cm
from pcmc.lp_models import milfp_linear, min_inconsistency, min_modifications

from .common import ROOT, load_collection, write_csv

TABLE = ROOT / "data" / "reference" / "racz2022_table2.csv"
TOL = 2e-3  # округление в статье


def load_reference() -> dict[str, dict]:
    with open(TABLE, encoding="utf-8") as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def table_statistics(ref: dict[str, dict]) -> dict:
    """Доля приемлемых матриц после R11 по данным таблицы 2."""
    rows = list(ref.values())
    inc = [r for r in rows if float(r["CM_A"]) > 0]
    big = [r for r in inc if int(r["n"]) >= 7]
    return {
        "matrices": len(rows),
        "inconsistent": len(inc),
        "m11_d_eq_1": sum(r["m11_d"] == "1" for r in inc),
        "m11_CM_le_0.1": sum(float(r["m11_CM"]) <= 0.1 for r in inc),
        "n>=7": len(big),
        "n>=7_m11_CM_le_0.1": sum(float(r["m11_CM"]) <= 0.1 for r in big),
        "consistent_but_m11_changes": sum(float(r["CM_A"]) == 0 and int(r["m11_d"]) > 0 for r in rows),
        "d(alpha=0.1)==d(alpha=0)": sum(r["m4_a01_d"] != "" and r["m4_a01_d"] == r["m4_a0_d"] for r in rows),
    }


def close(x: float, ref: str) -> bool | None:
    return None if ref == "" else abs(x - float(ref)) <= TOL


def run(data: Path, limit: int | None, time_limit: float) -> list[dict]:
    ref = load_reference()
    coll = load_collection(data)
    rows = []
    for name, a in coll[:limit]:
        r = ref.get(name)
        if r is None:
            print(f"  {name}: нет в Table 2, пропуск")
            continue
        t0 = time.perf_counter()
        m4a = min_modifications(a, 0.1, time_limit=time_limit)
        m4b = min_modifications(a, 0.0, time_limit=time_limit)
        m6 = [min_inconsistency(a, k, time_limit=time_limit) for k in (1, 2, 3)]
        m11 = milfp_linear(a, time_limit=time_limit)
        row = {
            "name": name, "n": a.shape[0], "CM_A": round(koczkodaj_cm(a), 4),
            "ok_CM_A": close(koczkodaj_cm(a), r["CM_A"]),
            "m4_a01_d": m4a.d, "ok_m4_a01_d": None if r["m4_a01_d"] == "" else m4a.d == int(r["m4_a01_d"]),
            "m4_a0_d": m4b.d, "ok_m4_a0_d": None if r["m4_a0_d"] == "" else m4b.d == int(r["m4_a0_d"]),
            **{f"m6_K{k}_CM": round(res.cm, 4) for k, res in zip((1, 2, 3), m6)},
            **{f"ok_m6_K{k}": close(res.cm, r[f"m6_K{k}_CM"]) for k, res in zip((1, 2, 3), m6)},
            "m11_d": m11.d, "m11_CM": round(m11.cm, 4) if m11.cm is not None else None,
            "ok_m11_CM": close(m11.cm, r["m11_CM"]) if m11.cm is not None else False,
            "time_s": round(time.perf_counter() - t0, 3),
        }
        rows.append(row)
        flags = [v for k, v in row.items() if k.startswith("ok_") and v is not None]
        print(f"  {name:5} n={row['n']:2}  совпадений {sum(flags)}/{len(flags)}  {row['time_s']}s")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "epcm")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--time-limit", type=float, default=120.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "e2")
    args = ap.parse_args()
    print("Статистика по Table 2 (Rácz, 2022):")
    for k, v in table_statistics(load_reference()).items():
        print(f"  {k}: {v}")
    if not args.data.exists():
        print(f"\nКаталог {args.data} не найден — матрицы EPCM ещё не загружены.")
    else:
        rows = run(args.data, args.limit, args.time_limit)
        write_csv(rows, args.out / "e2_racz.csv")
        print(f"Результаты: {args.out / 'e2_racz.csv'}")
