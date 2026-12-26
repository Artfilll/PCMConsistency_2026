"""Градиентный метод снижения несогласованности (Magnot и др., 2022).

Индекс Kii_{n,p} рассматривается как функция элементов верхнего треугольника,
матрица сдвигается по антиградиенту до Kii < eps.

Схемы:
    multiplicative: a_ij <- a_ij - h * dKii/da_ij
    additive:       b_ij <- b_ij - h * dKii/db_ij,  b_ij = ln a_ij

Аналитический градиент (t = R b — отклонения триад, m — их p-среднее):
    dKii/db = exp(-m) * R^T * dm/dt
    dm/dt_l = m^(1-p) * |t_l|^(p-1) * sign(t_l) / N,  N — число триад
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .indices import kii_from_deviations
from .pcm import from_upper, to_upper, triads, upper_pairs


def incidence_matrix(n: int) -> np.ndarray:
    """Матрица R: t = R @ b, t_ijk = b_ij + b_jk - b_ik."""
    pairs = upper_pairs(n)
    pos = {p: k for k, p in enumerate(pairs)}
    tri = triads(n)
    r = np.zeros((len(tri), len(pairs)))
    for row, (i, j, k) in enumerate(tri):
        r[row, pos[(i, j)]] += 1.0
        r[row, pos[(j, k)]] += 1.0
        r[row, pos[(i, k)]] -= 1.0
    return r


def grad_log_analytic(b: np.ndarray, r: np.ndarray, p: float) -> np.ndarray:
    """Градиент Kii_{n,p} по логарифмам элементов; при p = inf — субградиент."""
    t = r @ b
    at = np.abs(t)
    n_tri = len(t)
    if math.isinf(p):
        tau = int(np.argmax(at))
        m = at[tau]
        dm_dt = np.zeros(n_tri)
        dm_dt[tau] = np.sign(t[tau])
    else:
        if p < 0 and np.any(at == 0):
            return np.zeros_like(b)  # индекс не определён (Magnot, Remark 4.1)
        m = np.mean(at ** p) ** (1.0 / p)
        if m == 0:
            return np.zeros_like(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            dm_dt = (1.0 / n_tri) * m ** (1.0 - p) * np.where(at > 0, at ** (p - 1.0), 0.0) * np.sign(t)
    return math.exp(-m) * (r.T @ dm_dt)


def _potential_log(b: np.ndarray, r: np.ndarray, p: float) -> float:
    """Kii_{n,p} по логарифмам элементов."""
    return kii_from_deviations(r @ b, p)


def grad_fd(u: np.ndarray, r: np.ndarray, p: float, l: float, scheme: str) -> np.ndarray:
    """Разностная производная с приращением l по каждому элементу u."""
    to_log = np.log if scheme == "multiplicative" else (lambda v: v)
    f0 = _potential_log(to_log(u), r, p)
    g = np.empty_like(u)
    for q in range(len(u)):
        v = u.copy()
        v[q] += l
        if scheme == "multiplicative" and v[q] <= 0:
            v[q] = u[q] * 1e-3  # защита от неположительных элементов
        g[q] = (_potential_log(to_log(v), r, p) - f0) / l
    return g


@dataclass
class GradientResult:
    """Результат градиентного метода."""

    matrix: np.ndarray            # скорректированная МПС
    iterations: int               # число выполненных шагов
    converged: bool               # индекс < eps
    history: list = field(default_factory=list)       # индекс по итерациям
    trajectory: list = field(default_factory=list)    # верхний треугольник по итерациям
    clipped: int = 0              # число выходов элементов за a > 0

    def to_dict(self) -> dict:
        return {
            "iterations": self.iterations,
            "converged": self.converged,
            "final_index": self.history[-1] if self.history else None,
            "clipped": self.clipped,
            "matrix": self.matrix.tolist(),
        }


def gradient_reduce(
    a: np.ndarray,
    p: float = math.inf,
    h: float = 0.1,
    l: float = 1e-3,
    scheme: str = "multiplicative",
    derivative: str = "fd",
    eps: float = 1e-3,
    max_iter: int = 100_000,
    keep_trajectory: bool = False,
    stop_iter: int | None = None,
    step: str = "constant",
    free_mask: np.ndarray | None = None,
    stop_cm: float | None = None,
    stop_on_stall: bool = False,
) -> GradientResult:
    """Снижает несогласованность МПС градиентным методом.

    Параметры
    ---------
    a             : исходная МПС
    p             : параметр индекса Kii_{n,p}; math.inf соответствует CM
    h             : шаг (для "armijo" — начальный)
    l             : приращение разностной производной
    scheme        : "multiplicative" | "additive"
    derivative    : "fd" (разностная) | "analytic"
    eps           : порог остановки по индексу
    max_iter      : предельное число итераций
    stop_iter     : выполнить ровно столько итераций, без проверки eps
    step          : "constant" | "armijo"
    free_mask     : маска элементов верхнего треугольника, которые можно менять
    stop_cm       : остановиться при CM <= stop_cm
    stop_on_stall : остановиться, если шаг Армихо не нашёл убывания. При p = 1 и
                p = inf функция негладкая, поэтому по умолчанию выключено.
    """
    if step not in ("constant", "armijo"):
        raise ValueError("step должен быть 'constant' или 'armijo'")
    if scheme not in ("multiplicative", "additive"):
        raise ValueError("scheme должен быть 'multiplicative' или 'additive'")
    if derivative not in ("fd", "analytic"):
        raise ValueError("derivative должен быть 'fd' или 'analytic'")
    n = a.shape[0]
    r = incidence_matrix(n)
    u = to_upper(a).astype(float)
    if scheme == "additive":
        u = np.log(u)
    res = GradientResult(matrix=a.copy(), iterations=0, converged=False)
    limit = stop_iter if stop_iter is not None else max_iter

    for k in range(limit + 1):
        b = np.log(u) if scheme == "multiplicative" else u
        f = _potential_log(b, r, p)
        res.history.append(f)
        if keep_trajectory:
            res.trajectory.append((np.exp(u) if scheme == "additive" else u).tolist())
        if stop_iter is None and f < eps:
            res.converged = True
            break
        if stop_cm is not None and 1.0 - np.exp(-np.max(np.abs(r @ b))) <= stop_cm:
            res.converged = True
            break
        if k == limit:
            break
        if derivative == "fd":
            g = grad_fd(u, r, p, l, scheme)
        else:
            g = grad_log_analytic(b, r, p)
            if scheme == "multiplicative":
                g = g / u  # d/da = (1/a) d/db
        if free_mask is not None:
            g = np.where(free_mask, g, 0.0)
        if step == "armijo":
            # условие Армихо: f(u - s g) <= f(u) - 1e-4 s |g|^2
            s, g2 = h, float(g @ g)
            while s > 1e-12:
                cand = u - s * g
                if scheme == "multiplicative" and np.any(cand <= 0):
                    s *= 0.5
                    continue
                cb = np.log(cand) if scheme == "multiplicative" else cand
                if _potential_log(cb, r, p) <= f - 1e-4 * s * g2:
                    break
                s *= 0.5
            if s <= 1e-12 and stop_on_stall:
                break
            u = u - s * g
        else:
            u = u - h * g
        if scheme == "multiplicative" and np.any(u <= 0):
            res.clipped += int(np.sum(u <= 0))
            u = np.where(u <= 0, 1e-6, u)
        res.iterations = k + 1

    if stop_iter is not None:
        res.converged = res.history[-1] < eps
    vals = np.exp(u) if scheme == "additive" else u
    res.matrix = from_upper(n, vals)
    return res
