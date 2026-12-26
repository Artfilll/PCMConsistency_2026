"""Матрица парных сравнений (МПС) и базовые операции.

МПС: a_ij > 0, a_ji = 1 / a_ij, a_ii = 1. Согласована, если a_ij * a_jk = a_ik.
Алгоритмы работают с вектором элементов верхнего треугольника, обход по строкам.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

EPS = 1e-9


def upper_pairs(n: int) -> list[tuple[int, int]]:
    """Пары (i, j), i < j, по строкам верхнего треугольника."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def triads(n: int) -> list[tuple[int, int, int]]:
    """Все триады (i, j, k), i < j < k."""
    return list(combinations(range(n), 3))


def validate(a: np.ndarray, tol: float = 1e-6) -> None:
    """Проверяет свойства МПС; при нарушении — ValueError."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"МПС должна быть квадратной, получено {a.shape}")
    n = a.shape[0]
    if n < 3:
        raise ValueError("Размер МПС должен быть не меньше 3 (иначе нет триад)")
    if np.any(a <= 0):
        raise ValueError("Все элементы МПС должны быть положительными")
    if np.any(np.abs(np.diag(a) - 1.0) > tol):
        raise ValueError("На диагонали МПС должны стоять единицы")
    prod = a * a.T
    bad = np.argwhere(np.abs(prod - 1.0) > tol)
    if bad.size:
        i, j = bad[0]
        raise ValueError(
            f"Нарушена обратная симметричность: a[{i}][{j}]*a[{j}][{i}] = {prod[i, j]:.6g}"
        )


def from_upper(n: int, values) -> np.ndarray:
    """МПС по вектору элементов верхнего треугольника."""
    values = list(values)
    pairs = upper_pairs(n)
    if len(values) != len(pairs):
        raise ValueError(f"Ожидалось {len(pairs)} элементов, получено {len(values)}")
    a = np.ones((n, n))
    for (i, j), v in zip(pairs, values):
        a[i, j] = float(v)
        a[j, i] = 1.0 / float(v)
    return a


def to_upper(a: np.ndarray) -> np.ndarray:
    """Вектор элементов верхнего треугольника МПС."""
    n = a.shape[0]
    return np.array([a[i, j] for i, j in upper_pairs(n)])


def symmetrize_from_upper(a: np.ndarray) -> np.ndarray:
    """Перезаписывает нижний треугольник обратными величинами верхнего."""
    a = np.array(a, dtype=float)
    n = a.shape[0]
    for i, j in upper_pairs(n):
        a[j, i] = 1.0 / a[i, j]
    np.fill_diagonal(a, 1.0)
    return a


def log_matrix(a: np.ndarray) -> np.ndarray:
    """Поэлементный логарифм МПС."""
    return np.log(np.asarray(a, dtype=float))


def exp_matrix(b: np.ndarray) -> np.ndarray:
    """Поэлементная экспонента, обратная к log_matrix."""
    return np.exp(np.asarray(b, dtype=float))


def triad_deviation(b: np.ndarray, i: int, j: int, k: int) -> float:
    """Отклонение триады t_ijk = b_ij + b_jk - b_ik; у согласованной равно 0."""
    return b[i, j] + b[j, k] - b[i, k]


def triad_deviations(a: np.ndarray) -> np.ndarray:
    """Отклонения t_ijk всех триад."""
    b = log_matrix(a)
    n = a.shape[0]
    return np.array([triad_deviation(b, i, j, k) for i, j, k in triads(n)])


def is_consistent(a: np.ndarray, tol: float = 1e-9) -> bool:
    """Согласованность: |t_ijk| <= tol для всех триад."""
    t = triad_deviations(a)
    return bool(np.all(np.abs(t) <= tol))


def consistent_from_weights(w) -> np.ndarray:
    """Согласованная МПС a_ij = w_i / w_j."""
    w = np.asarray(w, dtype=float)
    return w[:, None] / w[None, :]


def count_modified(a: np.ndarray, a_hat: np.ndarray, rtol: float = 1e-6) -> int:
    """d(A, Â): число различающихся элементов верхнего треугольника."""
    u, v = to_upper(a), to_upper(a_hat)
    return int(np.sum(np.abs(np.log(u) - np.log(v)) > rtol))


def log_distance(a: np.ndarray, a_hat: np.ndarray) -> dict:
    """Максимум, среднее и евклидова норма |ln a_ij - ln â_ij|."""
    diff = np.abs(np.log(to_upper(a)) - np.log(to_upper(a_hat)))
    return {
        "max_log_dev": float(diff.max()),
        "mean_log_dev": float(diff.mean()),
        "l2_log_dev": float(np.sqrt(np.sum(diff ** 2))),
    }
