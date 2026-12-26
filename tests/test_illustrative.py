"""Пошаговый пример: МПС критериев T и МПС альтернатив C1–C4.

Матрицы — examples/repo_xlsx_example.json. Тесты сверяют промежуточные и итоговые
числа расчёта: индексы, модели R4, R6, R11, градиентный метод, веса, ранжирование.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pcmc.extensions import hybrid, milfp_iterative, milfp_threshold
from pcmc.gradient import gradient_reduce, grad_log_analytic, incidence_matrix
from pcmc.indices import kii, koczkodaj_cm, saaty_cr
from pcmc.io import matrix_from_dict
from pcmc.lp_models import (_base, _xyz_constraints, milfp_linear, milfp_parametric,
                             min_inconsistency, min_modifications)
from pcmc.pcm import from_upper, to_upper, triads, upper_pairs
from pcmc.ranking import correct
from pcmc.weights import cogger_yu, gmm

ROOT = Path(__file__).resolve().parents[1]
T = from_upper(4, [4, 3, 7, 1 / 3, 3, 5])
B = np.log(to_upper(T))
R = incidence_matrix(4)
ALPHA = 0.1
Z_BAR = math.log(1 / (1 - ALPHA))


def _project_input():
    """МПС критериев и МПС альтернатив C1–C4."""
    d = json.loads((ROOT / "examples" / "repo_xlsx_example.json").read_text(encoding="utf-8"))
    return matrix_from_dict(d["criteria"])[2], [matrix_from_dict(x)[2] for x in d["alternatives"]]


# --- триады и индексы ---
def test_step0_structure():
    """Порядок элементов и триад, матрица R."""
    assert upper_pairs(4) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert triads(4) == [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    assert np.array_equal(R, [[1, -1, 0, 1, 0, 0],
                              [1, 0, -1, 0, 1, 0],
                              [0, 1, -1, 0, 0, 1],
                              [0, 0, 0, 1, -1, 1]])


def test_step1_triad_deviations():
    """t = R b = (-0,8109; 0,5390; 0,7621; -0,5878), т.е. a_ij a_jk / a_ik = 4/9, 12/7, 15/7, 5/9."""
    t = R @ B
    assert np.allclose(t, [-0.8109, 0.5390, 0.7621, -0.5878], atol=1e-4)
    assert np.allclose(np.exp(t), [4 / 9, 12 / 7, 15 / 7, 5 / 9])


def test_step2_indices():
    """CM = 5/9 (худшая триада 1-2-3), Kii_1 = 0,4908, Kii_2 = 0,4957, CR = 0,0439 < 0,1."""
    assert koczkodaj_cm(T) == pytest.approx(5 / 9)
    assert kii(T, math.inf) == pytest.approx(5 / 9)
    assert kii(T, 1) == pytest.approx(0.4908, abs=1e-4)
    assert kii(T, 2) == pytest.approx(0.4957, abs=1e-4)
    assert saaty_cr(T) == pytest.approx(0.0439, abs=1e-4)
    # CM триады (a, b, c) = (a12, a13, a23) = (4, 3, 1/3)
    a, b, c = 4, 3, 1 / 3
    assert min(abs(a - b / c) / a, abs(b - a * c) / b, abs(c - b / a) / c) == pytest.approx(5 / 9)


# --- модель R4 ---
def test_step3_r4_needs_two_changes():
    """13 переменных, 20 неравенств; d* = 2, CM = 0,1.
    Каждый элемент входит в n-2 = 2 триады, нарушены все 4 -> d* >= 2."""
    n, r_, a_log, nv, big_m = _base(T, 9.0)
    cons = _xyz_constraints(r_, a_log, big_m)
    assert nv == 6 and big_m == pytest.approx(math.log(9))
    assert sum(c.A.shape[0] for c in cons) == 20 and all(c.A.shape[1] == 2 * nv + 1 for c in cons)
    assert np.all(np.abs(R).sum(axis=0) == 2)
    assert np.all(np.abs(R @ B) > Z_BAR)
    r = min_modifications(T, alpha=ALPHA)
    assert r.d == 2 and r.cm == pytest.approx(0.1, abs=1e-6)
    # изменены a13 и a24 — единственная допустимая пара
    changed = np.abs(np.log(to_upper(r.matrix)) - B) > 1e-6
    assert changed.tolist() == [False, True, False, False, True, False]


def test_step4_r4_lexicographic_by_hand():
    """Лексикографический режим: x13 = (c1 - c3)/2, x24 = (c4 - c2)/2, z = 0,0244, CM = 0,0241."""
    c1, c3 = B[0] + B[3], B[5] - B[2]      # t1 = c1 - x13, t3 = c3 + x13
    c2, c4 = B[0] - B[2], B[3] + B[5]      # t2 = c2 + x24, t4 = c4 - x24
    x13, x24 = (c1 - c3) / 2, (c4 - c2) / 2
    assert math.exp(x13) == pytest.approx(1.3663, abs=1e-4)
    assert math.exp(x24) == pytest.approx(1.7078, abs=1e-4)
    r = min_modifications(T, alpha=ALPHA, lexicographic=True)
    assert np.allclose(to_upper(r.matrix), [4, math.exp(x13), 7, 1 / 3, math.exp(x24), 5], atol=1e-4)
    assert r.cm == pytest.approx(0.0241, abs=1e-4)


# --- модель R6 ---
def test_step5_r6_single_change():
    """K = 1: лучшая позиция a13, оставшиеся триады 124 и 234 дают z = 0,5878, CM = 4/9."""
    r = min_inconsistency(T, 1)
    assert r.d == 1 and r.cm == pytest.approx(4 / 9, abs=1e-6)
    assert to_upper(r.matrix)[1] == pytest.approx(7 / 9, abs=1e-4)


# --- MILFP ---
def test_step6_milfp():
    """z_or = 0,8109; отношения при K = 1, 2, 3: 0,2231; 0,3933; 0,2703 -> оптимум d = 2."""
    z_or = float(np.max(np.abs(R @ B)))
    assert z_or == pytest.approx(0.8109, abs=1e-4)
    z = {k: -math.log(1 - min_inconsistency(T, k).cm) for k in (1, 2, 3)}
    ratios = {k: (z_or - z[k]) / k for k in z}
    assert ratios[1] == pytest.approx(0.2231, abs=1e-4)
    assert ratios[2] == pytest.approx(0.3933, abs=1e-4)
    assert ratios[3] == pytest.approx(0.2703, abs=1e-4)
    la, par = milfp_linear(T), milfp_parametric(T, ratio_scale="log")
    assert la.d == 2 and la.objective == pytest.approx(0.3933, abs=1e-4)
    assert par.objective == pytest.approx(la.objective, abs=1e-6)


# --- градиентный метод ---
def test_step7_gradient_first_iteration():
    """Итерация 0 (p = 2): m = 0,6846, e^-m = 0,5043, градиент по b и шаг eta = 1."""
    t = R @ B
    m = math.sqrt(np.mean(t ** 2))
    assert m == pytest.approx(0.6846, abs=1e-4) and math.exp(-m) == pytest.approx(0.5043, abs=1e-4)
    g = grad_log_analytic(B, R, 2)
    assert np.allclose(g, [-0.0501, 0.2897, -0.2396, -0.2576, 0.2075, 0.0321], atol=1e-4)
    # для этого примера R R^T t = 4 t, поэтому t^(1) = (1 - eta e^-m / m) t^(0)
    assert np.allclose(R @ R.T @ t, 4 * t)
    t1 = R @ (B - 1.0 * g)
    assert np.allclose(t1, (1 - math.exp(-m) / m) * t)


def test_step8_gradient_trajectory():
    """4 итерации; индекс 0,4957 -> 0,1649 -> 0,0281 -> 0,0018 -> 0,0001; предел — матрица GMM."""
    res = gradient_reduce(T, p=2, h=1.0, scheme="additive", derivative="analytic",
                          step="armijo", eps=1e-3, max_iter=100)
    assert res.iterations == 4
    assert np.allclose(res.history, [0.4957, 0.1649, 0.0281, 0.0018, 0.0001], atol=1e-4)
    w = gmm(T)
    assert np.allclose(to_upper(res.matrix), to_upper(w[:, None] / w[None, :]), rtol=1e-4)
    assert np.allclose(gmm(res.matrix), w, atol=1e-5)


# --- модификации методов ---
def test_step9_extensions_on_example():
    """MILFP с порогом, итеративный MILFP и гибрид дают ту же матрицу, что R4 лекс."""
    lex = to_upper(min_modifications(T, alpha=ALPHA, lexicographic=True).matrix)
    for r in (milfp_threshold(T, alpha=ALPHA), milfp_iterative(T, alpha=ALPHA), hybrid(T, alpha=ALPHA)):
        assert r.d == 2 and np.allclose(to_upper(r.matrix), lex, atol=1e-4)


# --- веса Cogger–Yu и ранжирование ---
def test_step10_cogger_yu_back_substitution():
    """Обратная подстановка: w~ = (10,444; 2,333; 5; 1) -> w = (0,5562; 0,1243; 0,2663; 0,0533)."""
    w_raw = np.array([(4 * 7 / 3 + 3 * 5 + 7) / 3, (5 / 3 + 3) / 2, 5, 1])
    assert np.allclose(w_raw, [10.4444, 2.3333, 5, 1], atol=1e-4)
    assert np.allclose(cogger_yu(T), w_raw / w_raw.sum(), atol=1e-9)


def test_step11_ranking_with_r4():
    """Итог S_j = sum_r w_r v_jr после коррекции R4 лекс.: (0,4286; 0,2864; 0,1669; 0,1181)."""
    crit, alts = _project_input()
    w = cogger_yu(correct(crit, "lp4")[0])
    assert np.allclose(w, [0.4716, 0.1160, 0.3437, 0.0687], atol=1e-4)
    v = np.array([cogger_yu(correct(a, "lp4")[0]) for a in alts]).T      # v[j, r]
    assert np.allclose(v[:, 0], [0.48, 0.24, 0.16, 0.12], atol=1e-4)
    s = v @ w
    assert np.allclose(s, [0.4286, 0.2864, 0.1669, 0.1181], atol=1e-4)
    assert list(np.argsort(-s)) == [0, 1, 2, 3]


# --- модель R4 для МПС альтернатив ---
def test_step12_alternatives_algorithm1():
    """R4 лекс. для C1..C4: изменённые элементы, d и CM до -> после (все становятся согласованными)."""
    _, alts = _project_input()
    expected = [  # (CM до, {позиция: новое значение}, d)
        (0.75, {(1, 2): 1.5, (2, 3): 4 / 3}, 2),
        (1 / 3, {(0, 3): 6.0, (1, 2): 1.5}, 2),
        (0.5, {(0, 1): 1.0, (2, 3): 1.5}, 2),
        (0.75, {(0, 1): 1.0, (0, 3): 2.0, (1, 3): 2.0}, 3),
    ]
    pairs = upper_pairs(4)
    for a, (cm0, new, d) in zip(alts, expected):
        assert koczkodaj_cm(a) == pytest.approx(cm0, abs=1e-4) and saaty_cr(a) < 0.1
        r = min_modifications(a, alpha=ALPHA, lexicographic=True)
        assert r.d == d and r.cm == pytest.approx(0.0, abs=1e-6)
        up, up0 = to_upper(r.matrix), to_upper(a)
        changed = {pairs[k]: up[k] for k in range(6) if abs(math.log(up[k] / up0[k])) > 1e-6}
        assert changed.keys() == new.keys()
        assert all(changed[k] == pytest.approx(v, abs=1e-4) for k, v in new.items())


def test_step13_ranking_before_after():
    """Без коррекции S = (0,4645; 0,2874; 0,1073; 0,1407), A4 выше A3; коррекция одной МПС
    критериев порядок не меняет, коррекция МПС альтернатив ставит A3 выше A4."""
    crit, alts = _project_input()

    def scores(correct_crit, correct_alts):
        w = cogger_yu(correct(crit, "lp4")[0] if correct_crit else crit)
        v = np.array([cogger_yu(correct(a, "lp4")[0] if correct_alts else a) for a in alts]).T
        return v @ w

    s0 = scores(False, False)
    assert np.allclose(s0, [0.4645, 0.2874, 0.1073, 0.1407], atol=1e-4)
    assert list(np.argsort(-s0)) == [0, 1, 3, 2]
    assert list(np.argsort(-scores(True, False))) == [0, 1, 3, 2]
    assert list(np.argsort(-scores(False, True))) == [0, 1, 2, 3]
    assert list(np.argsort(-scores(True, True))) == [0, 1, 2, 3]


# --- сверка с Muhisn и др. (2015) ---
def test_step14_source_ahp():
    """Метод анализа иерархий (EVM, без коррекции) на входе даёт веса критериев и оценки
    кандидатов, совпадающие с итогом Muhisn и др. (2015, табл. 10) с точностью до округления:
    (0,54; 0,13; 0,27; 0,06) и (0,46; 0,27; 0,13; 0,14)."""
    from pcmc.ranking import rank_from_pcms
    crit, alts = _project_input()
    r = rank_from_pcms(crit, alts, weight_method="evm", correction=None)
    assert np.allclose(r["criteria_weights"], [0.54, 0.13, 0.27, 0.06], atol=0.01)
    assert np.allclose(r["scores"], [0.46, 0.27, 0.13, 0.14], atol=0.01)


# --- неединственность решения ---
def test_step15_lex_not_unique():
    """Для C1 кроме решения R4 лекс. (a23: 3 -> 1,5; a34: 1/3 -> 4/3) согласованную матрицу при
    двух изменениях даёт и a13: 3 -> 6, a34: 1/3 -> 2/3; веса кандидатов при этом различаются."""
    _, alts = _project_input()
    c1 = alts[0]
    r = min_modifications(c1, alpha=ALPHA, lexicographic=True)
    other = from_upper(4, [2, 6, 4, 3, 2, 2 / 3])
    for a_hat in (r.matrix, other):
        assert koczkodaj_cm(a_hat) == pytest.approx(0.0, abs=1e-9)
        assert np.sum(np.abs(np.log(to_upper(a_hat) / to_upper(c1))) > 1e-6) == 2
    assert np.allclose(cogger_yu(r.matrix), [0.48, 0.24, 0.16, 0.12], atol=1e-4)
    assert np.allclose(cogger_yu(other), [0.5217, 0.2609, 0.0870, 0.1304], atol=1e-4)
