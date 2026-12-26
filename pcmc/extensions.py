"""Модификации базовых методов: MILFP с порогом, итеративный MILFP, гибридный метод.

milfp_threshold — модель R11 с дополнительным ограничением CM <= alpha;
milfp_iterative — повторное решение R11, пока CM > alpha;
hybrid          — позиции изменений из модели R4, значения градиентным методом.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .gradient import gradient_reduce
from .indices import koczkodaj_cm
from .lp_models import LPResult, milfp_linear, min_modifications
from .pcm import count_modified, to_upper


@dataclass
class ExtResult:
    """Результат расширенного метода."""

    method: str
    matrix: np.ndarray
    d: int                     # число изменённых элементов
    cm: float
    reached: bool              # CM <= alpha
    rounds: int = 0            # раунды MILFP или итерации градиентного метода
    history: list = field(default_factory=list)  # (d, CM) по раундам
    fallback: bool = False     # возвращено решение R4
    time_s: float = 0.0

    def to_dict(self) -> dict:
        return {"method": self.method, "d": self.d, "CM": self.cm, "reached": self.reached,
                "rounds": self.rounds, "history": self.history, "fallback": self.fallback,
                "time_s": round(self.time_s, 4), "matrix": self.matrix.tolist()}


def milfp_threshold(a: np.ndarray, alpha: float = 0.1, time_limit: float = 60.0) -> LPResult:
    """Модель R11 с ограничением CM <= alpha."""
    return milfp_linear(a, time_limit=time_limit, alpha=alpha)


def milfp_iterative(a: np.ndarray, alpha: float = 0.1, max_rounds: int = 50,
                    time_limit: float = 60.0) -> ExtResult:
    """Повторяет модель R11, пока CM > alpha.

    Число изменений d считается относительно исходной матрицы.
    """
    t0 = time.perf_counter()
    cur = np.array(a, dtype=float)
    cm = koczkodaj_cm(cur)
    hist = [(0, cm)]
    rounds = 0
    while cm > alpha + 1e-9 and rounds < max_rounds:
        r = milfp_linear(cur, time_limit=time_limit)
        if r.matrix is None or r.cm >= cm - 1e-12:
            break
        cur, cm = r.matrix, r.cm
        rounds += 1
        hist.append((count_modified(a, cur), cm))
    return ExtResult("milfp-iter", cur, count_modified(a, cur), cm, cm <= alpha + 1e-9,
                     rounds, hist, time_s=time.perf_counter() - t0)


def support_mask(a: np.ndarray, a_hat: np.ndarray, rtol: float = 1e-6) -> np.ndarray:
    """Маска элементов верхнего треугольника, в которых a_hat отличается от a."""
    return np.abs(np.log(to_upper(a)) - np.log(to_upper(a_hat))) > rtol


def hybrid(a: np.ndarray, alpha: float = 0.1, p: float = 2.0, h: float = 0.5,
           max_iter: int = 20_000, lexicographic: bool = False, time_limit: float = 60.0,
           tol: float = 1e-3) -> ExtResult:
    """Меняет позиции, выбранные моделью R4, а значения находит градиентным методом.

    Спуск по Kii_{n,p} идёт до сходимости; если CM выше порога, повторяется с
    остановкой в первой точке CM <= alpha. Если и это не удалось, возвращается
    решение R4 (fallback=True).
    """
    t0 = time.perf_counter()
    r4 = min_modifications(a, alpha=alpha, lexicographic=lexicographic, time_limit=time_limit)
    if r4.matrix is None:
        raise RuntimeError(f"модель R4 не решена: {r4.status}")
    mask = support_mask(a, r4.matrix)
    if not mask.any():  # матрица уже приемлема
        return ExtResult("hybrid", a.copy(), 0, koczkodaj_cm(a), True, time_s=time.perf_counter() - t0)
    target = max(alpha, tol)
    common = dict(p=p, h=h, scheme="additive", derivative="analytic", step="armijo",
                  max_iter=max_iter, free_mask=mask, stop_on_stall=True)
    for kw in (dict(eps=1e-6), dict(eps=0.0, stop_cm=target)):
        g = gradient_reduce(a, **common, **kw)
        cm = koczkodaj_cm(g.matrix)
        if cm <= target + 1e-9:
            return ExtResult("hybrid", g.matrix, count_modified(a, g.matrix), cm, True,
                             g.iterations, time_s=time.perf_counter() - t0)
    return ExtResult("hybrid", r4.matrix, r4.d, r4.cm, r4.cm <= alpha + 1e-9, g.iterations,
                     fallback=True, time_s=time.perf_counter() - t0)
