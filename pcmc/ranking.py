"""Ранжирование альтернатив с коррекцией МПС.

Логика перенесена из CoggerYuDecisionHelper (Ranker.java). Отличия:
МПС критериев вводится полностью и может быть несогласованной; перед расчётом
весов МПС можно скорректировать; веса Cogger–Yu вычисляются точно; для
минимизируемого признака a_ij = x_j / x_i.
"""

from __future__ import annotations

import math

import numpy as np

from .gradient import gradient_reduce
from .indices import koczkodaj_cm, saaty_cr
from .lp_models import milfp_linear, min_inconsistency, min_modifications
from .weights import weights


def objects_pcm(values: np.ndarray, maximize: bool) -> np.ndarray:
    """МПС объектов по одному признаку: x_i / x_j или x_j / x_i."""
    v = np.asarray(values, dtype=float)
    if np.any(v <= 0):
        raise ValueError("Для шкалы отношений значения признака должны быть положительными")
    return v[:, None] / v[None, :] if maximize else v[None, :] / v[:, None]


def correct(a: np.ndarray, method: str | None, **kw) -> tuple[np.ndarray, dict]:
    """Корректирует МПС; возвращает матрицу и сведения о методе.

    method: None | "gradient" | "lp4" | "lp6" | "milfp" | "milfp-iter" | "hybrid"
    """
    if method in (None, "none"):
        return a, {"method": "none"}
    if method == "gradient":
        res = gradient_reduce(a, p=kw.get("p", math.inf), h=kw.get("h", 0.1),
                              l=kw.get("l", 1e-3), scheme=kw.get("scheme", "additive"),
                              derivative=kw.get("derivative", "analytic"),
                              step=kw.get("step", "armijo"), eps=kw.get("eps", 1e-3),
                              max_iter=kw.get("max_iter", 20_000))
        return res.matrix, {"method": "gradient", **{k: v for k, v in res.to_dict().items() if k != "matrix"}}
    if method == "lp4":
        res = min_modifications(a, alpha=kw.get("alpha", 0.1), lexicographic=kw.get("lex", True))
    elif method == "lp6":
        res = min_inconsistency(a, k=kw.get("K", 1), lexicographic=kw.get("lex", True))
    elif method == "milfp":
        res = milfp_linear(a)
    elif method in ("milfp-iter", "hybrid"):
        from .extensions import hybrid, milfp_iterative
        ext = (milfp_iterative if method == "milfp-iter" else hybrid)(a, alpha=kw.get("alpha", 0.1))
        return ext.matrix, {k: v for k, v in ext.to_dict().items() if k != "matrix"}
    else:
        raise ValueError(f"Неизвестный метод коррекции: {method}")
    info = {k: v for k, v in res.to_dict().items() if k != "matrix"}
    return (res.matrix if res.matrix is not None else a), info


def rank_from_pcms(criteria_pcm: np.ndarray, alt_pcms: list[np.ndarray],
                   weight_method: str = "cogger_yu", correction: str | None = None,
                   correct_alternatives: bool = True, **corr_kw) -> dict:
    """Ранжирование по МПС критериев и МПС альтернатив по каждому критерию."""
    crit, info = correct(criteria_pcm, correction, **corr_kw)
    w_crit = weights(crit, weight_method)
    cols, alt_info = [], []
    for a in alt_pcms:
        a2, inf2 = correct(a, correction, **corr_kw) if correct_alternatives else (a, {"method": "none"})
        cols.append(weights(a2, weight_method))
        alt_info.append({"CM_before": koczkodaj_cm(a), "CM_after": koczkodaj_cm(a2), **inf2})
    scores = np.column_stack(cols) @ w_crit
    return {
        "criteria_CM_before": koczkodaj_cm(criteria_pcm),
        "criteria_CM_after": koczkodaj_cm(crit),
        "correction": info,
        "alternatives_info": alt_info,
        "criteria_weights": w_crit.tolist(),
        "scores": scores.tolist(),
        "ranking": [int(i) for i in np.argsort(-scores)],
    }


def rank_alternatives(values: np.ndarray, criteria_pcm: np.ndarray, maximize: list[bool],
                      weight_method: str = "cogger_yu", correction: str | None = None,
                      **corr_kw) -> dict:
    """Ранжирование по таблице «объект–признак» и МПС критериев."""
    values = np.asarray(values, dtype=float)
    m, k = values.shape
    if criteria_pcm.shape != (k, k):
        raise ValueError(f"МПС критериев должна быть {k}x{k}")
    if len(maximize) != k:
        raise ValueError("Число направлений оптимизации не совпадает с числом признаков")
    crit, info = correct(criteria_pcm, correction, **corr_kw)
    w_crit = weights(crit, weight_method)
    obj_w = np.column_stack([weights(objects_pcm(values[:, j], maximize[j]), weight_method)
                             for j in range(k)])
    scores = obj_w @ w_crit
    order = np.argsort(-scores)
    return {
        "criteria_CM_before": koczkodaj_cm(criteria_pcm),
        "criteria_CR_before": saaty_cr(criteria_pcm),
        "criteria_CM_after": koczkodaj_cm(crit),
        "criteria_CR_after": saaty_cr(crit),
        "correction": info,
        "criteria_weights": w_crit.tolist(),
        "scores": scores.tolist(),
        "ranking": [int(i) for i in order],
    }
