"""Векторы весов по МПС.

evm            — главный собственный вектор (Саати)
gmm            — геометрическое среднее строк
cogger_yu      — метод Cogger–Yu (1985)
cogger_yu_repo — расчёт из проекта CoggerYuDecisionHelper
"""

from __future__ import annotations

import numpy as np


def normalize(w) -> np.ndarray:
    """Нормировка вектора на сумму 1."""
    w = np.asarray(w, dtype=float)
    return w / w.sum()


def evm(a: np.ndarray, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """Главный собственный вектор МПС, степенной метод."""
    n = a.shape[0]
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        w_new = normalize(a @ w)
        if np.max(np.abs(w_new - w)) < tol:
            return w_new
        w = w_new
    return w


def gmm(a: np.ndarray) -> np.ndarray:
    """Геометрическое среднее элементов строк."""
    return normalize(np.exp(np.mean(np.log(a), axis=1)))


def cogger_yu(a: np.ndarray) -> np.ndarray:
    """Веса Cogger–Yu: решение (D - T) w = 0 обратной подстановкой.

    T — верхний треугольник МПС с диагональю, D = diag(n, ..., 1).
    """
    n = a.shape[0]
    w = np.zeros(n)
    w[n - 1] = 1.0
    for i in range(n - 2, -1, -1):
        w[i] = np.dot(a[i, i + 1:], w[i + 1:]) / (n - i - 1)
    return normalize(w)


def cogger_yu_repo(a: np.ndarray) -> np.ndarray:
    """Расчёт весов в CoggerYuDecisionHelper: w = M (M·1), M = D^-1 T.

    Это один шаг степенного метода; на согласованной МПС он не даёт точных весов.
    """
    n = a.shape[0]
    t = np.triu(a)
    d_inv = np.diag([1.0 / (n - i) for i in range(n)])
    m = d_inv @ t
    s = m.sum(axis=1)
    return normalize(m @ s)


METHODS = {"evm": evm, "gmm": gmm, "cogger_yu": cogger_yu, "cogger_yu_repo": cogger_yu_repo}


def weights(a: np.ndarray, method: str = "evm") -> np.ndarray:
    """Веса выбранным методом из METHODS."""
    try:
        return METHODS[method](a)
    except KeyError:
        raise ValueError(f"Неизвестный метод весов: {method}; доступны {list(METHODS)}") from None


def kendall_tau(u, v) -> float:
    """τ Кендалла между двумя векторами весов; равные пары не учитываются."""
    u, v = np.asarray(u), np.asarray(v)
    n = len(u)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(u[i] - u[j]) * np.sign(v[i] - v[j])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    total = n * (n - 1) / 2
    return (conc - disc) / total if total else 1.0
