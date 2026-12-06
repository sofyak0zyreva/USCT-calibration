"""Quality metrics for ring calibration."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ringcal.problem import CalibrationProblem, Delays


def paper_error(
    problem: CalibrationProblem,
    positions: NDArray[np.float64],
    delays: Delays,
    reference_positions: NDArray[np.float64],
    reference_delays: Delays,
) -> float:
    """Sum of position, emit-delay and receive-delay error norms, divided by n.

    The reference is the preceding estimate for Ψ (eq. 15) or the synthetic
    truth for Φ (eq. 16). Positions are in metres and delays in seconds, in
    their original frames. With missing channels, count only elements with a
    usable measurement and omit delays that cannot be estimated.
    """
    tx = problem.mask.any(axis=1)
    rx = problem.mask.any(axis=0)
    elements = np.union1d(problem.tx_elements[tx], problem.rx_elements[rx])
    if not elements.size:
        raise ValueError("paper error needs at least one usable measurement")
    if positions.shape != reference_positions.shape or positions.shape != (
        problem.geometry.n_elements,
        2,
    ):
        raise ValueError("position arrays must have shape (n_elements, 2)")
    if (
        delays.e.shape != reference_delays.e.shape
        or delays.e.size != problem.n_tx
        or delays.r.shape != reference_delays.r.shape
        or delays.r.size != problem.n_rx
    ):
        raise ValueError("delay arrays must match the transmitters and receivers")
    return float(
        (
            np.linalg.norm(positions[elements] - reference_positions[elements])
            + np.linalg.norm(delays.e[tx] - reference_delays.e[tx])
            + np.linalg.norm(delays.r[rx] - reference_delays.r[rx])
        )
        / elements.size
    )
