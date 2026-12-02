"""Tests for the position step of Granichin et al. (2025), Section 3.2."""

import numpy as np
import pytest

from ringcal.positions import ExactPositionStep
from ringcal.synthetic import paper_case


def one_step(case, step: ExactPositionStep, seed: int = 1, x0=None):
    rng = np.random.default_rng(seed)
    state = step.init(case.problem, case.positions if x0 is None else x0, rng)
    return step.step(state, case.delays, rng)


# --- exactness: true inputs, no noise -------------------------------------------------


@pytest.mark.parametrize("equations", ["rows", "columns"])
@pytest.mark.parametrize("n_pairs", [2, 3])
def test_true_inputs_without_noise_give_true_positions(equations: str, n_pairs: int) -> None:
    """With true delays, true reference positions and no noise, every line passes
    exactly through the true position, so the solve lands exactly on it."""
    case = paper_case(64, rng=0, time_noise=0.0)
    state = one_step(case, ExactPositionStep(n_pairs=n_pairs, equations=equations))
    np.testing.assert_allclose(state.positions, case.positions, rtol=0, atol=1e-11)


def test_rows_and_columns_differ_only_in_which_measurements_are_used() -> None:
    case = paper_case(32, rng=0, time_noise=0.0)
    rows = one_step(case, ExactPositionStep(equations="rows"))
    cols = one_step(case, ExactPositionStep(equations="columns"))
    np.testing.assert_allclose(rows.positions, cols.positions, rtol=0, atol=1e-11)


def test_typo_in_eq14_would_break_exactness() -> None:
    """The paper prints the second row of eq. (14) as (a_pq2, a_pq2); using that
    literally does not recover the true position, the corrected row does."""
    case = paper_case(64, rng=0, time_noise=0.0)
    state = one_step(case, ExactPositionStep())
    x, i = case.positions, 0
    j, k, p, q = state.references[i]
    c, e, r, t = case.problem.c, case.delays.e, case.delays.r, case.problem.times

    def f(a: int) -> float:
        return c**2 * (t[i, a] - e[i] - r[a]) ** 2

    a1, a2 = 2 * (x[k] - x[j]), 2 * (x[q] - x[p])
    u = np.array([f(j) - f(k) + x[k] @ x[k] - x[j] @ x[j], f(p) - f(q) + x[q] @ x[q] - x[p] @ x[p]])
    corrected = np.linalg.solve(np.array([a1, a2]), u)
    literal = np.linalg.solve(np.array([a1, [a2[1], a2[1]]]), u)
    np.testing.assert_allclose(corrected, x[i], atol=1e-11)
    assert np.linalg.norm(literal - x[i]) > 1e-3


# --- choice of references --------------------------------------------------------------


def test_references_are_distinct_distant_and_not_the_element_itself() -> None:
    n = 64
    case = paper_case(n, rng=0)
    state = one_step(case, ExactPositionStep(n_pairs=3))
    refs = state.references
    assert refs.shape == (n, 6)
    for i, row in enumerate(refs):
        assert len(set(row)) == 6
        gap = np.abs(row - i) % n
        assert np.all(np.minimum(gap, n - gap) > n / 4)


def test_references_change_from_step_to_step() -> None:
    case = paper_case(64, rng=0)
    step = ExactPositionStep()
    rng = np.random.default_rng(1)
    s1 = step.step(step.init(case.problem, case.positions, rng), case.delays, rng)
    s2 = step.step(s1, case.delays, rng)
    assert not np.array_equal(s1.references, s2.references)


def test_same_seed_gives_same_step() -> None:
    case = paper_case(32, rng=0)
    a = one_step(case, ExactPositionStep(), seed=5)
    b = one_step(case, ExactPositionStep(), seed=5)
    np.testing.assert_array_equal(a.positions, b.positions)


def test_condition_numbers_are_recorded() -> None:
    case = paper_case(32, rng=0)
    state = one_step(case, ExactPositionStep())
    assert state.condition.shape == (32,)
    assert np.all(state.condition >= 1)


# --- masked data -------------------------------------------------------------------


def test_broken_element_is_never_a_reference_and_keeps_its_position() -> None:
    case = paper_case(32, rng=0, time_noise=0.0)
    problem = case.problem.without_elements([5])
    step = ExactPositionStep()
    rng = np.random.default_rng(1)
    x0 = case.problem.geometry.nominal_positions()
    state = step.step(step.init(problem, x0, rng), case.delays, rng)
    assert 5 not in state.references
    np.testing.assert_array_equal(state.positions[5], x0[5])


# --- usage errors --------------------------------------------------------------------


def test_too_few_distant_references_raise() -> None:
    case = paper_case(8, rng=0)  # only 3 elements are more than n/4 = 2 away
    with pytest.raises(ValueError, match="references"):
        ExactPositionStep(n_pairs=2).init(case.problem, case.positions, np.random.default_rng())


@pytest.mark.parametrize("kwargs", [dict(n_pairs=1), dict(equations="diagonal")])
def test_invalid_settings_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ExactPositionStep(**kwargs)


def test_step_before_init_raises() -> None:
    case = paper_case(16, rng=0)
    from ringcal.positions import ExactState

    with pytest.raises(RuntimeError):
        ExactPositionStep().step(ExactState(case.positions), case.delays, np.random.default_rng())


def test_wrong_x0_shape_raises() -> None:
    case = paper_case(16, rng=0)
    with pytest.raises(ValueError):
        ExactPositionStep().init(case.problem, np.zeros((15, 2)), np.random.default_rng())
