"""Общие функции экспериментов: загрузка коллекций МПС и запуск методов."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from pcmc import io as pio
from pcmc.gradient import gradient_reduce
from pcmc.indices import kii, koczkodaj_cm, saaty_cr
from pcmc.extensions import hybrid, milfp_iterative, milfp_threshold
from pcmc.lp_models import milfp_linear, milfp_parametric, min_inconsistency, min_modifications
from pcmc.pcm import count_modified, log_distance
from pcmc.weights import evm, kendall_tau

ROOT = Path(__file__).resolve().parents[1]


def load_collection(path: Path) -> list[tuple[str, np.ndarray]]:
    """Коллекция МПС из файла (.json/.csv) или из каталога с такими файлами."""
    path = Path(path)
    files = sorted(path.glob("*.json")) + sorted(path.glob("*.csv")) if path.is_dir() else [path]
    out = []
    for f in files:
        out.extend((name, a) for name, _, a in pio.load_matrices(f))
    return out


def run_method(name: str, a: np.ndarray, time_limit: float = 60.0):
    """Запуск метода коррекции по короткому имени; возвращает (матрица|None, сек)."""
    t0 = time.perf_counter()
    if name.startswith("grad"):
        # grad-<p>: аддитивная схема, шаг Армихо
        p = math.inf if name.endswith("inf") else float(name.split("-")[1])
        r = gradient_reduce(a, p=p, h=0.5, scheme="additive", derivative="analytic",
                            step="armijo", eps=1e-3, max_iter=5000)
        m = r.matrix
    elif name == "lp4":
        m = min_modifications(a, alpha=0.1, time_limit=time_limit).matrix
    elif name == "lp4-lex":
        m = min_modifications(a, alpha=0.1, lexicographic=True, time_limit=time_limit).matrix
    elif name.startswith("lp6-"):
        m = min_inconsistency(a, k=int(name.split("-")[1]), time_limit=time_limit).matrix
    elif name == "milfp":
        m = milfp_linear(a, time_limit=time_limit).matrix
    elif name == "param-cm":
        m = milfp_parametric(a, ratio_scale="cm", time_limit=time_limit).matrix
    elif name == "milfp-iter":
        m = milfp_iterative(a, alpha=0.1, time_limit=time_limit).matrix
    elif name == "milfp-thr":
        m = milfp_threshold(a, alpha=0.1, time_limit=time_limit).matrix
    elif name == "hybrid":
        m = hybrid(a, alpha=0.1, time_limit=time_limit).matrix
    else:
        raise ValueError(name)
    return m, time.perf_counter() - t0


def metrics(a: np.ndarray, m: np.ndarray | None) -> dict:
    """Метрики сравнения исходной и скорректированной МПС."""
    if m is None:
        return {"status": "fail"}
    return {
        "CM_before": koczkodaj_cm(a), "CM_after": koczkodaj_cm(m),
        "CR_before": saaty_cr(a), "CR_after": saaty_cr(m),
        "modified": count_modified(a, m),
        **log_distance(a, m),
        "tau_evm": kendall_tau(evm(a), evm(m)),
        "Kii2_after": kii(m, 2),
    }


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
