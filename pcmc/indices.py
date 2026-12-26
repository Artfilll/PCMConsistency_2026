"""Индексы несогласованности МПС.

CI и CR — индексы Саати;
CM      — индекс Кочкодая: максимум по триадам (Rácz, 2022, опр. 1–2);
Kii_n,p — семейство Magnot и др. (2022, опр. 2.1):
          Kii = 1 - exp(-m), m — p-среднее величин |t_ijk|; при p = inf равно CM.
"""

from __future__ import annotations

import math

import numpy as np

from .pcm import triad_deviations, triads

# Случайный индекс RI_n (Rácz, 2022, разд. 2.1.1)
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24,
                7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def lambda_max(a: np.ndarray) -> float:
    """Наибольшее собственное число МПС."""
    vals = np.linalg.eigvals(np.asarray(a, dtype=float))
    return float(np.max(vals.real))


def saaty_ci(a: np.ndarray) -> float:
    """Индекс согласованности CI = (λ_max - n) / (n - 1)."""
    n = a.shape[0]
    ci = (lambda_max(a) - n) / (n - 1)
    return 0.0 if abs(ci) < 1e-12 else ci


def saaty_cr(a: np.ndarray) -> float:
    """CR = CI / RI_n; для n > 10 возвращается nan."""
    n = a.shape[0]
    ri = RANDOM_INDEX.get(n)
    if not ri:
        return float("nan")
    return saaty_ci(a) / ri


def koczkodaj_triad(a: float, b: float, c: float) -> float:
    """CM триады a = a_ij, b = a_ik, c = a_jk."""
    return min(abs(a - b / c) / a, abs(b - a * c) / b, abs(c - b / a) / c)


def koczkodaj_cm(a: np.ndarray) -> float:
    """CM матрицы: максимум CM по всем триадам."""
    n = a.shape[0]
    return max(koczkodaj_triad(a[i, j], a[i, k], a[j, k]) for i, j, k in triads(n))


def kii(a: np.ndarray, p: float = math.inf) -> float:
    """Индекс Kii_{n,p}; при p = inf совпадает с CM.

    При p < 0 и нулевом отклонении хотя бы одной триады возвращается 0.
    """
    t = np.abs(triad_deviations(a))
    return kii_from_deviations(t, p)


def kii_from_deviations(t: np.ndarray, p: float = math.inf) -> float:
    """Kii_{n,p} по вектору отклонений триад."""
    t = np.abs(np.asarray(t, dtype=float))
    if math.isinf(p):
        m = float(t.max())
    elif p == 0:
        raise ValueError("p = 0 не допускается (p-среднее определено для p != 0)")
    elif p < 0:
        if np.any(t == 0):
            return 0.0
        m = float(np.mean(t ** p) ** (1.0 / p))
    else:
        m = float(np.mean(t ** p) ** (1.0 / p))
    return 1.0 - math.exp(-m)


def cm_from_log_bound(z: float) -> float:
    """CM = 1 - exp(-z), z = max |t_ijk|."""
    return 1.0 - math.exp(-z)


def log_bound_from_cm(cm: float) -> float:
    """z = ln(1 / (1 - CM))."""
    if cm >= 1.0:
        raise ValueError("CM должен быть меньше 1")
    return math.log(1.0 / (1.0 - cm))


def worst_triad(a: np.ndarray) -> tuple[tuple[int, int, int], float]:
    """Триада с наибольшим |t_ijk| и её отклонение."""
    t = triad_deviations(a)
    idx = int(np.argmax(np.abs(t)))
    return triads(a.shape[0])[idx], float(t[idx])


def report(a: np.ndarray) -> dict:
    """Сводка индексов МПС."""
    tri, dev = worst_triad(a)
    return {
        "n": int(a.shape[0]),
        "lambda_max": lambda_max(a),
        "CI": saaty_ci(a),
        "CR": saaty_cr(a),
        "CM": koczkodaj_cm(a),
        "Kii_1": kii(a, 1),
        "Kii_2": kii(a, 2),
        "worst_triad": [int(x) for x in tri],
        "worst_triad_log_dev": dev,
    }
