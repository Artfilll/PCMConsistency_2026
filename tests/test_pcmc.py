"""Модульные тесты pcmc (запуск: python -m pytest -q)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from pcmc import io as pio
from pcmc.gradient import gradient_reduce, grad_fd, grad_log_analytic, incidence_matrix
from pcmc.indices import kii, koczkodaj_cm, saaty_cr
from pcmc.lp_models import cm_lp, milfp_linear, milfp_parametric, min_inconsistency, min_modifications
from pcmc.pcm import consistent_from_weights, from_upper, is_consistent, to_upper, validate
from pcmc.ranking import rank_from_pcms
from pcmc.weights import cogger_yu, cogger_yu_repo, evm, gmm

ROOT = Path(__file__).resolve().parents[1]
M23 = np.array([[1, 1 / 3, 1 / 5], [3, 1, 1 / 2], [5, 2, 1]])                  # Rácz (2022), разд. 3.1.2
A4 = from_upper(4, np.exp([-2, 3, 0, 1, 0, 0]))                                # Magnot и др. (2022), разд. 4.2
T_REPO = np.array([[1, 4, 3, 7], [1 / 4, 1, 1 / 3, 3], [1 / 3, 3, 1, 5], [1 / 7, 1 / 3, 1 / 5, 1]])  # МПР_Расчеты.xlsx


# --- индексы ---
def test_cm_forms_coincide():
    """CM Кочкодая = Kii_{n,∞} = результат модели R2; для M23 CM = 1/6."""
    for a in (M23, A4, T_REPO):
        assert koczkodaj_cm(a) == pytest.approx(kii(a, math.inf), abs=1e-12)
        assert cm_lp(a) == pytest.approx(koczkodaj_cm(a), abs=1e-9)
    assert koczkodaj_cm(M23) == pytest.approx(1 / 6, abs=1e-12)


def test_consistent_matrix_has_zero_indices():
    c = consistent_from_weights([4, 2, 1, 0.5])
    assert is_consistent(c)
    assert koczkodaj_cm(c) == pytest.approx(0, abs=1e-12)
    assert saaty_cr(c) == pytest.approx(0, abs=1e-9)


def test_validate_rejects_non_reciprocal():
    with pytest.raises(ValueError):
        validate(np.array([[1, 2, 3], [0.5, 1, 2], [1 / 3, 0.4, 1]]))


# --- веса ---
def test_cogger_yu_exact_on_consistent():
    """Точный Cogger–Yu, EVM и GMM восстанавливают веса согласованной МПС."""
    w = np.array([4, 2, 1.0]) / 7
    c = consistent_from_weights(w)
    for f in (cogger_yu, evm, gmm):
        assert np.allclose(f(c), w, atol=1e-9)


def test_cogger_yu_repo_differs():
    """Реализация исходного проекта на согласованной МПС даёт другие веса."""
    c = consistent_from_weights([4, 2, 1])
    assert not np.allclose(cogger_yu_repo(c), np.array([4, 2, 1]) / 7, atol=1e-3)


def test_repo_xlsx_reproduced():
    """cogger_yu_repo воспроизводит числа из МПР_Расчеты.xlsx исходного проекта."""
    d = json.loads((ROOT / "examples" / "repo_xlsx_example.json").read_text(encoding="utf-8"))
    crit = pio.matrix_from_dict(d["criteria"])[2]
    alts = [pio.matrix_from_dict(x)[2] for x in d["alternatives"]]
    r = rank_from_pcms(crit, alts, "cogger_yu_repo")
    exp = d["_expected_repo_output"]
    assert np.allclose(r["criteria_weights"], exp["criteria_weights_cogger_yu_repo"], atol=1e-6)
    assert np.allclose(r["scores"], exp["evaluation_repo"], atol=1e-6)


# --- градиентный метод ---
def test_analytic_gradient_matches_fd():
    r = incidence_matrix(4)
    b = np.log(to_upper(A4))
    for p in (math.inf, 1, 2, 0.5):
        assert np.allclose(grad_log_analytic(b, r, p), grad_fd(b, r, p, 1e-7, "additive"), atol=1e-5)


def test_magnot_3x3_multiplicative_reproduced():
    """Таблица разд. 4.1: h=0.1, l=0.001, 230 итераций -> (4.045, 19.676, 4.867)."""
    a0 = from_upper(3, np.exp([-2, 3, 1]))
    res = gradient_reduce(a0, p=1, h=0.1, l=1e-3, scheme="multiplicative", stop_iter=230)
    assert np.allclose(to_upper(res.matrix), [4.045, 19.676, 4.867], rtol=2e-3)


def test_armijo_monotone_and_converges():
    res = gradient_reduce(A4, p=1, h=0.1, scheme="multiplicative", derivative="analytic",
                          step="armijo", eps=1e-3, max_iter=5000)
    assert res.converged
    assert all(np.diff(res.history) <= 1e-12)


# --- LP/MILP ---
def test_model4_on_m23_matches_paper():
    """Rácz (2022): для M23 при alpha=0.1 достаточно изменить один элемент, CM = 0.1."""
    r = min_modifications(M23, alpha=0.1)
    assert r.d == 1 and r.cm == pytest.approx(0.1, abs=1e-6)


def test_model4_lexicographic_finds_consistent():
    """Лексикографический режим среди решений с d=1 находит CM = 0 (как A' в статье)."""
    r = min_modifications(M23, alpha=0.1, lexicographic=True)
    assert r.d == 1 and r.cm == pytest.approx(0, abs=1e-6)


def test_model6_monotone_in_k():
    cms = [min_inconsistency(T_REPO, k).cm for k in (1, 2, 3)]
    assert cms[0] >= cms[1] - 1e-9 >= cms[2] - 2e-9


@pytest.mark.parametrize("a", [M23, A4, T_REPO])
def test_linear_analogue_equals_parametric(a):
    """Модель R11 и независимый параметрический перебор дают одно отношение (z_or - z)/d."""
    la, par = milfp_linear(a), milfp_parametric(a, ratio_scale="log")
    assert la.objective == pytest.approx(par.objective, abs=1e-6)


def test_log_and_cm_ratio_can_differ():
    """На A4 отношение в лог-шкале и в шкале CM приводит к разным решениям."""
    assert milfp_parametric(A4, ratio_scale="log").d != milfp_parametric(A4, ratio_scale="cm").d


# --- ввод-вывод и эталон ---
def test_io_json_and_csv(tmp_path):
    js = tmp_path / "m.json"
    js.write_text(json.dumps({"name": "x", "n": 3, "upper": ["1/3", "1/5", "1/2"]}), encoding="utf-8")
    cs = tmp_path / "m.csv"
    cs.write_text(",A,B,C\nA,1,1/3,1/5\nB,3,1,1/2\nC,5,2,1\n", encoding="utf-8")
    (_, _, a1), = pio.load_matrices(js)
    (_, labels, a2), = pio.load_matrices(cs)
    assert np.allclose(a1, M23) and np.allclose(a2, M23) and labels == ["A", "B", "C"]


def test_reference_output():
    """Сравнение с эталонным выходом (tests/reference/expected_output.json)."""
    from pcmc.cli import build_parser, reduce_one

    expected = json.loads((ROOT / "tests" / "reference" / "expected_output.json").read_text(encoding="utf-8"))
    for name, _, a in pio.load_matrices(ROOT / "tests" / "reference" / "input.json"):
        for method, exp in expected[name].items():
            args = build_parser().parse_args(["reduce", "x", "--method", method, "--lex"])
            got = reduce_one(a, args)
            assert got["after"]["CM"] == pytest.approx(exp["CM_after"], abs=1e-4), (name, method)
            assert got["distance"]["modified"] == exp["modified"], (name, method)


def test_cogger_yu_paper_example():
    """Cogger, Yu (1985), пример 2.1 (выбор школы, 6 критериев): ŵ = (0.38, 0.17, 0.03, 0.13, 0.23, 0.08)."""
    up = [4, 3, 1, 3, 4, 7, 3, 1 / 5, 1, 1 / 5, 1 / 5, 1 / 6, 1, 1 / 3, 3]
    a = from_upper(6, up)
    assert np.allclose(cogger_yu(a), [0.38, 0.17, 0.03, 0.13, 0.23, 0.08], atol=0.006)
    assert np.allclose(evm(a), [0.32, 0.14, 0.03, 0.13, 0.24, 0.14], atol=0.006)  # вектор Саати из статьи


def test_epcm_matches_racz_table():
    """Коллекция EPCM: CM(A) совпадает с табл. 2 Rácz (2022) для 136 из 137 матриц (кроме M1)."""
    import csv
    path = ROOT / "data" / "epcm" / "epcm_october_2009.json"
    if not path.exists():
        pytest.skip("нет data/epcm")
    ref = {r["name"]: float(r["CM_A"]) for r in csv.DictReader(open(ROOT / "data" / "reference" / "racz2022_table2.csv", encoding="utf-8"))}
    ok = sum(abs(koczkodaj_cm(a) - ref[name]) <= 2e-3 for name, _, a in pio.load_matrices(path))
    assert ok == 136


# --- модификации методов ---
from pcmc.extensions import hybrid, milfp_iterative, milfp_threshold  # noqa: E402


@pytest.mark.parametrize("a", [M23, A4, T_REPO])
def test_iterative_milfp_reaches_threshold(a):
    r = milfp_iterative(a, alpha=0.1)
    assert r.reached and r.cm <= 0.1 + 1e-9
    cms = [cm for _, cm in r.history]
    assert all(x > y for x, y in zip(cms, cms[1:]))  # CM строго убывает по раундам


def test_threshold_milfp_respects_alpha():
    for a in (M23, A4, T_REPO):
        assert milfp_threshold(a, alpha=0.1).cm <= 0.1 + 1e-6


@pytest.mark.parametrize("a", [M23, A4, T_REPO])
def test_hybrid_keeps_r4_sparsity(a):
    """Гибрид меняет не больше элементов, чем модель R4, и достигает порога."""
    h = hybrid(a, alpha=0.1)
    assert h.reached and h.d <= min_modifications(a, alpha=0.1).d


def test_gradient_free_mask_fixes_elements():
    mask = np.array([True, False, False, False, False, False])
    res = gradient_reduce(A4, p=2, h=0.5, scheme="additive", derivative="analytic",
                          step="armijo", eps=1e-6, max_iter=2000, free_mask=mask)
    assert np.allclose(to_upper(res.matrix)[1:], to_upper(A4)[1:])


def test_gradient_inf_does_not_stall_on_kinks():
    """При p = inf метод не останавливается на изломе max."""
    path = ROOT / "data" / "epcm" / "epcm_october_2009.json"
    if not path.exists():
        pytest.skip("нет data/epcm")
    mats = {name: a for name, _, a in pio.load_matrices(path)}
    for name in ("M2", "M4", "M11"):
        r = gradient_reduce(mats[name], p=math.inf, h=0.5, scheme="additive", derivative="analytic",
                            step="armijo", eps=1e-3, max_iter=5000)
        assert r.converged, name


def test_lex_not_worse_than_threshold_milfp_on_m100():
    """На M100 лексикографический режим R4 не хуже MILFP с порогом при том же d."""
    path = ROOT / "data" / "epcm" / "epcm_october_2009.json"
    if not path.exists():
        pytest.skip("нет data/epcm")
    a = {name: m for name, _, m in pio.load_matrices(path)}["M100"]
    lex = min_modifications(a, alpha=0.1, lexicographic=True)
    thr = milfp_threshold(a, alpha=0.1)
    assert lex.d == thr.d == 12
    assert koczkodaj_cm(lex.matrix) <= koczkodaj_cm(thr.matrix) + 1e-9
