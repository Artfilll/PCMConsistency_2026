"""Оптимизационные модели коррекции МПС по индексу CM.

Номера моделей R2, R4, R6, R7, R9, R11 — номера формул в Rácz (2022).

Переменные (верхний треугольник, лог-пространство):
    x_ij = ln â_ij;  y_ij = 1, если элемент изменён;
    z >= |x_ij + x_jk - x_ik| для всех триад,  CM = 1 - exp(-z).

    cm_lp              R2: вычисление CM
    min_modifications  R4: min sum y при CM <= alpha
    min_inconsistency  R6: min z при sum y <= K
    milfp_linear       R11: линейный аналог MILFP
    milfp_parametric   R9 или R7: перебор числа изменений с моделью R6

У R4 и R6 есть лексикографический режим: оптимум первой цели фиксируется,
затем оптимизируется вторая. Решатель — HiGHS (scipy.optimize.milp).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .gradient import incidence_matrix
from .indices import cm_from_log_bound, koczkodaj_cm, log_bound_from_cm
from .pcm import count_modified, from_upper, to_upper

DEFAULT_SCALE = 9.0
TOL = 1e-7


@dataclass
class LPResult:
    """Результат оптимизационной модели."""

    model: str
    status: str
    matrix: np.ndarray | None
    d: int | None              # число изменённых элементов
    cm: float | None           # CM скорректированной матрицы
    z: float | None            # max |t_ijk| скорректированной матрицы
    objective: float | None
    time_s: float

    def to_dict(self) -> dict:
        return {
            "model": self.model, "status": self.status, "d": self.d,
            "CM": self.cm, "z": self.z, "objective": self.objective,
            "time_s": round(self.time_s, 4),
            "matrix": None if self.matrix is None else self.matrix.tolist(),
        }


def _big_m(a_log: np.ndarray, scale: float) -> float:
    """ln(scale), но не меньше max |ln a_ij|, чтобы исходная матрица была допустима."""
    return max(math.log(scale), float(np.max(np.abs(a_log))))


def _base(a: np.ndarray, scale: float):
    """Общие данные моделей: n, R, логарифмы элементов, их число, M."""
    n = a.shape[0]
    r = incidence_matrix(n)
    a_log = np.log(to_upper(a))
    return n, r, a_log, len(a_log), _big_m(a_log, scale)


def _xyz_constraints(r: np.ndarray, a_log: np.ndarray, big_m: float) -> list[LinearConstraint]:
    """Общие ограничения R4 и R6 для вектора [x, y, z]."""
    nt, nv = r.shape
    zero = np.zeros((nt, nv))
    one_t = np.ones((nt, 1))
    eye = np.eye(nv)
    cons = [
        # |R x| <= z  ->  R x - z <= 0,  -R x - z <= 0
        LinearConstraint(np.hstack([r, zero, -one_t]), -np.inf, 0.0),
        LinearConstraint(np.hstack([-r, zero, -one_t]), -np.inf, 0.0),
        # x - a <= 2M y  и  a - x <= 2M y
        LinearConstraint(np.hstack([eye, -2 * big_m * eye, np.zeros((nv, 1))]), -np.inf, a_log),
        LinearConstraint(np.hstack([-eye, -2 * big_m * eye, np.zeros((nv, 1))]), -np.inf, -a_log),
    ]
    return cons


def _xyz_bounds(nv: int, big_m: float, z_max: float = np.inf) -> Bounds:
    lb = np.concatenate([np.full(nv, -big_m), np.zeros(nv), [0.0]])
    ub = np.concatenate([np.full(nv, big_m), np.ones(nv), [z_max]])
    return Bounds(lb, ub)


def _finish(model: str, res, n: int, a: np.ndarray, nv: int, t0: float, x_slice=None,
            objective=None) -> LPResult:
    """Собирает LPResult; d и CM пересчитываются по матрице."""
    if res.x is None:
        return LPResult(model, res.message, None, None, None, None, None, time.perf_counter() - t0)
    x = res.x[:nv] if x_slice is None else x_slice
    a_hat = from_upper(n, np.exp(x))
    return LPResult(
        model=model, status="optimal" if res.status == 0 else res.message,
        matrix=a_hat, d=count_modified(a, a_hat, rtol=1e-6),
        cm=koczkodaj_cm(a_hat), z=float(np.max(np.abs(incidence_matrix(n) @ x))),
        objective=float(res.fun) if objective is None else objective,
        time_s=time.perf_counter() - t0,
    )


def cm_lp(a: np.ndarray) -> float:
    """Модель R2: CM как решение задачи min z при |t_ijk| <= z."""
    r = incidence_matrix(a.shape[0])
    t = r @ np.log(to_upper(a))
    nt = len(t)
    res = milp(c=[1.0], constraints=[LinearConstraint(np.ones((nt, 1)), t, np.inf),
                                      LinearConstraint(np.ones((nt, 1)), -t, np.inf)],
               bounds=Bounds([0.0], [np.inf]))
    return cm_from_log_bound(float(res.x[0]))


def min_modifications(a: np.ndarray, alpha: float = 0.1, scale: float = DEFAULT_SCALE,
                      lexicographic: bool = False, time_limit: float = 60.0) -> LPResult:
    """Модель R4: наименьшее число изменений, при котором CM <= alpha.

    lexicographic=True: при найденном числе изменений минимизируется CM.
    """
    t0 = time.perf_counter()
    n, r, a_log, nv, big_m = _base(a, scale)
    z_bar = log_bound_from_cm(alpha) + TOL
    c = np.concatenate([np.zeros(nv), np.ones(nv), [0.0]])
    integrality = np.concatenate([np.zeros(nv), np.ones(nv), [0]])
    cons = _xyz_constraints(r, a_log, big_m)
    opts = {"time_limit": time_limit}
    res = milp(c, constraints=cons, integrality=integrality,
               bounds=_xyz_bounds(nv, big_m, z_bar), options=opts)
    if res.x is None or not lexicographic:
        return _finish("(4)" + (" lex" if lexicographic else ""), res, n, a, nv, t0)
    d_star = round(res.fun)
    c2 = np.concatenate([np.zeros(nv), np.zeros(nv), [1.0]])
    cons2 = cons + [LinearConstraint(np.concatenate([np.zeros(nv), np.ones(nv), [0.0]])[None, :], -np.inf, d_star)]
    res2 = milp(c2, constraints=cons2, integrality=integrality,
                bounds=_xyz_bounds(nv, big_m, z_bar), options=opts)
    # С presolve HiGHS может вернуть неоптимальное решение (матрица M100 из EPCM),
    # поэтому вторая задача повторяется без него.
    res3 = milp(c2, constraints=cons2, integrality=integrality,
                bounds=_xyz_bounds(nv, big_m, z_bar), options={**opts, "presolve": False})
    if res3.x is not None and (res2.x is None or res3.fun < res2.fun - TOL):
        res2 = res3
    return _finish("(4) lex", res2, n, a, nv, t0, objective=float(d_star))


def min_inconsistency(a: np.ndarray, k: int = 1, scale: float = DEFAULT_SCALE,
                      lexicographic: bool = False, time_limit: float = 60.0) -> LPResult:
    """Модель R6: наименьшая CM при не более чем k изменениях.

    lexicographic=True: при найденной CM минимизируется число изменений.
    """
    t0 = time.perf_counter()
    n, r, a_log, nv, big_m = _base(a, scale)
    c = np.concatenate([np.zeros(nv), np.zeros(nv), [1.0]])
    integrality = np.concatenate([np.zeros(nv), np.ones(nv), [0]])
    sum_y = np.concatenate([np.zeros(nv), np.ones(nv), [0.0]])[None, :]
    cons = _xyz_constraints(r, a_log, big_m) + [LinearConstraint(sum_y, -np.inf, k)]
    opts = {"time_limit": time_limit}
    res = milp(c, constraints=cons, integrality=integrality, bounds=_xyz_bounds(nv, big_m), options=opts)
    if res.x is None or not lexicographic:
        return _finish(f"(6) K={k}" + (" lex" if lexicographic else ""), res, n, a, nv, t0)
    z_star = float(res.fun) + TOL
    res2 = milp(sum_y[0], constraints=cons, integrality=integrality,
                bounds=_xyz_bounds(nv, big_m, z_star), options=opts)
    return _finish(f"(6) K={k} lex", res2, n, a, nv, t0, objective=z_star)


def milfp_linear(a: np.ndarray, scale: float = DEFAULT_SCALE, time_limit: float = 60.0,
                 alpha: float | None = None) -> LPResult:
    """Модель R11: линейный аналог задачи max (z_or - z) / sum y.

    Преобразование Charnes–Cooper: t0 = 1 / sum y, tx = x t0, tz = z t0;
    произведения ty = t0 y линеаризованы по Glover через бинарные q (M2 = 1).
    Вектор переменных: [tx, ty, q, tz, t0].

    alpha добавляет ограничение CM <= alpha: tz - z_bar t0 <= 0.
    """
    t_start = time.perf_counter()
    n, r, a_log, nv, big_m = _base(a, scale)
    z_or = float(np.max(np.abs(r @ a_log)))
    m2 = 1.0
    nt = r.shape[0]
    zn, zt = np.zeros((nv, nv)), np.zeros((nt, nv))
    eye = np.eye(nv)
    col = lambda v, rows: np.full((rows, 1), v, dtype=float)  # noqa: E731
    a_col = a_log[:, None]
    blocks = [
        # R tx - tz <= 0;  -R tx - tz <= 0
        (np.hstack([r, zt, zt, col(-1, nt), col(0, nt)]), -np.inf, 0.0),
        (np.hstack([-r, zt, zt, col(-1, nt), col(0, nt)]), -np.inf, 0.0),
        # tx - M t0 <= 0;  -tx - M t0 <= 0
        (np.hstack([eye, zn, zn, col(0, nv), col(-big_m, nv)]), -np.inf, 0.0),
        (np.hstack([-eye, zn, zn, col(0, nv), col(-big_m, nv)]), -np.inf, 0.0),
        # tx - a t0 - 2M ty <= 0;  -tx + a t0 - 2M ty <= 0
        (np.hstack([eye, -2 * big_m * eye, zn, col(0, nv), -a_col]), -np.inf, 0.0),
        (np.hstack([-eye, -2 * big_m * eye, zn, col(0, nv), a_col]), -np.inf, 0.0),
        # sum ty = 1
        (np.concatenate([np.zeros(nv), np.ones(nv), np.zeros(nv), [0.0, 0.0]])[None, :], 1.0, 1.0),
        # ty - t0 <= 0
        (np.hstack([zn, eye, zn, col(0, nv), col(-1, nv)]), -np.inf, 0.0),
        # ty - M2 q <= 0
        (np.hstack([zn, eye, -m2 * eye, col(0, nv), col(0, nv)]), -np.inf, 0.0),
        # ty >= t0 - M2 (1 - q)  ->  -ty + t0 + M2 q <= M2
        (np.hstack([zn, -eye, m2 * eye, col(0, nv), col(1, nv)]), -np.inf, m2),
    ]
    if alpha is not None:
        z_bar = log_bound_from_cm(alpha) + TOL
        blocks.append((np.concatenate([np.zeros(3 * nv), [1.0, -z_bar]])[None, :], -np.inf, 0.0))
    cons = [LinearConstraint(A, lb, ub) for A, lb, ub in blocks]
    c = np.concatenate([np.zeros(3 * nv), [1.0, -z_or]])  # min tz - z_or t0
    integrality = np.concatenate([np.zeros(2 * nv), np.ones(nv), [0, 0]])
    lb = np.concatenate([np.full(nv, -np.inf), np.zeros(nv), np.zeros(nv), [0.0, 0.0]])
    ub = np.concatenate([np.full(nv, np.inf), np.ones(nv), np.ones(nv), [np.inf, 1.0]])
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit})
    if res.x is None:
        return LPResult("(11)", res.message, None, None, None, None, None, time.perf_counter() - t_start)
    t0v = res.x[-1]
    x = res.x[:nv] / t0v
    out = _finish("(11)" if alpha is None else f"(11) alpha={alpha}", res, n, a, nv, t_start,
                  x_slice=x, objective=-float(res.fun))
    return out


def milfp_parametric(a: np.ndarray, scale: float = DEFAULT_SCALE, ratio_scale: str = "log",
                     time_limit: float = 60.0) -> LPResult:
    """Решает задачу Rácz перебором d = 1, 2, ... с моделью R6.

    ratio_scale="log": отношение (z_or - z) / d, модель R9;
    ratio_scale="cm":  отношение (CM(A) - CM(Â)) / d, постановка R7.
    Перебор прекращается, когда верхняя оценка отношения не больше найденного.
    """
    t_start = time.perf_counter()
    n = a.shape[0]
    nv = n * (n - 1) // 2
    z_or = float(np.max(np.abs(incidence_matrix(n) @ np.log(to_upper(a)))))
    cm_or = cm_from_log_bound(z_or)
    top = z_or if ratio_scale == "log" else cm_or
    best, best_ratio = None, -np.inf
    for d in range(1, nv + 1):
        if top / d <= best_ratio + 1e-12:
            break
        r = min_inconsistency(a, k=d, scale=scale, time_limit=time_limit)
        if r.matrix is None:
            continue
        d_fact = max(r.d, 1)
        gain = (z_or - r.z) if ratio_scale == "log" else (cm_or - r.cm)
        ratio = gain / d_fact
        if ratio > best_ratio + 1e-12:
            best_ratio, best = ratio, r
    if best is None:
        return LPResult(f"param-{ratio_scale}", "infeasible", None, None, None, None, None,
                        time.perf_counter() - t_start)
    best.model = f"param-{ratio_scale}"
    best.objective = best_ratio
    best.time_s = time.perf_counter() - t_start
    return best
