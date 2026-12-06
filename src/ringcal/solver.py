"""Alternating calibration solver of Granichin et al. (2025)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ringcal.delays.base import DelayStep
from ringcal.metrics import paper_error
from ringcal.positions.base import PositionStep
from ringcal.problem import CalibrationProblem, Delays


@dataclass(frozen=True)
class Iteration:
    """One completed delay update and position update, in that order."""

    psi: float  # change from the preceding estimates (eq. 15)
    phi: float | None  # error against supplied truth (eq. 16)
    delay_seconds: float
    position_seconds: float


@dataclass(frozen=True, eq=False)
class CalibrationResult:
    """Estimates at the last completed iteration and the history of the run."""

    positions: NDArray[np.float64]
    delays: Delays
    history: tuple[Iteration, ...]
    converged: bool


class Solver:
    """Alternate the supplied delay and position steps on one recording."""

    def __init__(self, delay_step: DelayStep, position_step: PositionStep) -> None:
        self.delay_step = delay_step
        self.position_step = position_step

    def run(
        self,
        problem: CalibrationProblem,
        *,
        rng: np.random.Generator | int | None = None,
        max_iterations: int = 20,
        tolerance: float = 1e-12,
        truth: tuple[NDArray[np.float64], Delays] | None = None,
    ) -> CalibrationResult:
        """Start at the nominal positions with zero delays.

        Stop when consecutive values of Ψ differ by at most the tolerance,
        or after max_iterations updates. Optional truth is used only to record
        Φ. Setup and metric evaluation are excluded from the phase timings.
        """
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        rng = np.random.default_rng(rng)
        self.delay_step.prepare(problem)
        state = self.position_step.init(problem, problem.geometry.nominal_positions(), rng)
        positions = self.position_step.positions(state).copy()
        delays = Delays.zeros(problem)
        history: list[Iteration] = []
        converged = False
        for _ in range(max_iterations):
            start = perf_counter()
            new_delays = self.delay_step.estimate(positions)
            after_delays = perf_counter()
            state = self.position_step.step(state, new_delays, rng)
            new_positions = self.position_step.positions(state).copy()
            after_positions = perf_counter()

            psi = paper_error(problem, new_positions, new_delays, positions, delays)
            if not np.isfinite(psi):
                raise FloatingPointError(f"non-finite update at iteration {len(history) + 1}")
            phi = None if truth is None else paper_error(problem, new_positions, new_delays, *truth)
            converged = bool(history) and abs(psi - history[-1].psi) <= tolerance
            history.append(
                Iteration(psi, phi, after_delays - start, after_positions - after_delays)
            )
            positions, delays = new_positions, new_delays
            if converged:
                break

        positions.flags.writeable = False
        return CalibrationResult(positions, delays, tuple(history), converged)
