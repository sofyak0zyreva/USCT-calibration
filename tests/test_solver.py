"""Tests for the alternating solver of Granichin et al. (2025)."""

import numpy as np
import pytest

from ringcal.delays import PinvDelays
from ringcal.metrics import paper_error
from ringcal.positions import ExactPositionStep
from ringcal.problem import Delays
from ringcal.solver import Solver
from ringcal.synthetic import paper_case


def test_paper_error_sums_three_norms_then_divides_by_n() -> None:
    case = paper_case(16, rng=0)
    x = case.positions.copy()
    x[0] += [3, 4]
    e, r = case.delays.e.copy(), case.delays.r.copy()
    e[1:3] += [5, 12]
    r[4] -= 7
    error = paper_error(case.problem, x, Delays(e, r), case.positions, case.delays)
    assert error == pytest.approx((5 + 13 + 7) / 16)


def test_solver_matches_two_manual_updates_and_records_their_errors() -> None:
    case = paper_case(32, rng=0)
    result = Solver(PinvDelays(), ExactPositionStep()).run(
        case.problem, rng=1, max_iterations=2, tolerance=0, truth=(case.positions, case.delays)
    )
    rng = np.random.default_rng(1)
    delay_step, position_step = PinvDelays(), ExactPositionStep()
    delay_step.prepare(case.problem)
    x = case.problem.geometry.nominal_positions()
    delays = Delays.zeros(case.problem)
    state = position_step.init(case.problem, x, rng)
    assert len(result.history) == 2
    assert not result.converged
    for record in result.history:
        previous_x, previous_delays = x, delays
        delays = delay_step.estimate(x)
        state = position_step.step(state, delays, rng)
        x = position_step.positions(state)
        assert record.psi == pytest.approx(
            paper_error(case.problem, x, delays, previous_x, previous_delays)
        )
        assert record.phi == pytest.approx(
            paper_error(case.problem, x, delays, case.positions, case.delays)
        )
        assert record.delay_seconds >= 0 and record.position_seconds >= 0
    np.testing.assert_array_equal(result.positions, x)
    np.testing.assert_array_equal(result.delays.e, delays.e)
    np.testing.assert_array_equal(result.delays.r, delays.r)


def test_stops_when_consecutive_updates_have_equal_size() -> None:
    class Translate:
        def init(self, problem, x0, rng):
            return x0.copy()

        def step(self, state, delays, rng):
            state[:, 0] += 1.0
            return state

        def positions(self, state):
            return state

    case = paper_case(16, rng=0, delay_fraction=0, position_noise=0, time_noise=0)
    result = Solver(PinvDelays(), Translate()).run(case.problem, rng=1, tolerance=1e-12)
    assert result.converged
    assert len(result.history) == 2
    assert result.history[-1].psi == pytest.approx(0.25)
    assert result.history[-1].phi is None


@pytest.mark.parametrize("n", [16, 32, 64])
def test_noiseless_nominal_ring_is_a_fixed_point(n: int) -> None:
    case = paper_case(n, rng=0, position_noise=0, receive_spread=0, time_noise=0)
    problem = case.problem.without_elements([5])
    # On a regular ring, two chords can be parallel even with perfect data.
    step = ExactPositionStep(n_pairs=6, exclude_fraction=0)
    result = Solver(PinvDelays(), step).run(problem, rng=2, tolerance=1e-12)
    assert result.converged
    np.testing.assert_allclose(result.positions, case.positions, rtol=0, atol=1e-12)
    assert np.isnan(result.delays.e[5]) and np.isnan(result.delays.r[5])
    active = np.arange(n) != 5
    np.testing.assert_allclose(result.delays.e[active], case.delays.e[active], rtol=0, atol=1e-18)
    np.testing.assert_allclose(result.delays.r[active], case.delays.r[active], rtol=0, atol=1e-18)


@pytest.mark.parametrize("kwargs", [dict(max_iterations=0), dict(tolerance=-1)])
def test_invalid_stopping_settings_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        Solver(PinvDelays(), ExactPositionStep()).run(paper_case(16, rng=0).problem, **kwargs)
