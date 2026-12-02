"""Position step of Granichin et al. (2025), Section 3.2: removal of squares + exact solve.

For an element i and a reference element j, a usable measurement gives the
squared distance

    |x_i - x_j|^2 = c^2 (m - e - r)^2 =: f_ij

(rows:    m = times[i, j], e = e_i, r = r_j  -- "i fired, j heard", as in the paper;
 columns: m = times[j, i], e = e_j, r = r_i  -- "j fired, i heard").
Subtracting the equation of a second reference k removes |x_i|^2 and leaves a
straight line that x_i should lie on:

    2 (x_k - x_j) . x_i = f_ij - f_ik + |x_k|^2 - |x_j|^2.      (paper, eqs. 9-11)

Two pairs (j, k), (p, q) give two lines; their intersection is the new x_i
(paper, eq. 14, step 8). With ``n_pairs > 2`` the lines are combined by least
squares, the modification the paper suggests for numerical stability.

Note on the paper: the second row of the matrix in eq. (14) and step 8 is
printed as (a_pq2, a_pq2); it must be (a_pq1, a_pq2), which is what we use.

Reference elements are drawn at random for every element and every step,
uniformly among usable references that are not among the ``exclude_fraction``
* n nearest elements on either side (paper: the n/4 nearest), because times
between close neighbours are unreliable. All elements are updated from the
previous step's positions, so the updates are independent of each other.
No safeguard is applied to nearly parallel lines (the paper has none); the
condition number of every solve is recorded in the state instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ringcal.problem import CalibrationProblem, Delays


@dataclass(frozen=True, eq=False)
class ExactState:
    """State of ``ExactPositionStep``."""

    positions: NDArray[np.float64]  # (n_elements, 2)
    references: NDArray[np.int64] | None = None  # (n_targets, 2 * n_pairs), last step
    condition: NDArray[np.float64] | None = None  # (n_targets,), last step


class ExactPositionStep:
    """The paper's position step: intersect lines from random reference pairs.

    Parameters
    ----------
    n_pairs:
        Reference pairs (lines) per element and step. Paper: 2 (exact 2x2 solve).
    exclude_fraction:
        References closer than this fraction of the elements, counted along the
        ring on either side, are not used. Paper: 0.25.
    equations:
        ``"rows"`` (default, paper): element i is located from the times it sent.
        ``"columns"``: from the times it received.
    """

    def __init__(
        self,
        n_pairs: int = 2,
        exclude_fraction: float = 0.25,
        equations: Literal["rows", "columns"] = "rows",
    ) -> None:
        if n_pairs < 2:
            raise ValueError(f"n_pairs must be at least 2, got {n_pairs}")
        if equations not in ("rows", "columns"):
            raise ValueError(f"equations must be 'rows' or 'columns', got {equations!r}")
        self.n_pairs = n_pairs
        self.exclude_fraction = exclude_fraction
        self.equations = equations
        self._problem: CalibrationProblem | None = None

    # --- PositionStep interface -------------------------------------------------

    def init(
        self, problem: CalibrationProblem, x0: NDArray[np.float64], rng: np.random.Generator
    ) -> ExactState:
        n = problem.geometry.n_elements
        x0 = np.array(x0, dtype=np.float64)
        if x0.shape != (n, 2):
            raise ValueError(f"x0 has shape {x0.shape}, expected ({n}, 2)")

        if self.equations == "rows":
            targets, refs, usable = problem.tx_elements, problem.rx_elements, problem.mask
        else:
            targets, refs, usable = problem.rx_elements, problem.tx_elements, problem.mask.T

        gap = np.abs(targets[:, None] - refs[None, :]) % n
        ring_distance = np.minimum(gap, n - gap)
        allowed = usable & (ring_distance > self.exclude_fraction * n)

        locatable = allowed.any(axis=1)  # e.g. broken elements have nothing
        counts = allowed[locatable].sum(axis=1)
        if counts.size and counts.min() < 2 * self.n_pairs:
            raise ValueError(
                f"some elements have only {counts.min()} usable distant references, "
                f"but {2 * self.n_pairs} are needed for {self.n_pairs} pairs"
            )

        self._problem = problem
        self._targets = targets[locatable]  # element numbers we update
        self._target_rows = np.flatnonzero(locatable)  # their row in `allowed`
        self._refs = refs  # element number of each reference column
        self._allowed = allowed[locatable]
        x0.flags.writeable = False
        return ExactState(positions=x0)

    def step(self, state: ExactState, delays: Delays, rng: np.random.Generator) -> ExactState:
        problem = self._problem
        if problem is None:
            raise RuntimeError("call init(problem, x0, rng) before step()")
        x = state.positions

        # squared distances f[target, reference] from the measurements
        flight = problem.times - delays.e[:, None] - delays.r[None, :]
        f = (problem.c * flight) ** 2
        if self.equations == "columns":
            f = f.T
        f = f[self._target_rows]

        # draw 2 * n_pairs distinct allowed references per target, uniformly
        keys = rng.random(self._allowed.shape)
        keys[~self._allowed] = np.inf
        picked = np.argsort(keys, axis=1)[:, : 2 * self.n_pairs]  # column indices
        j, k = picked[:, 0::2], picked[:, 1::2]  # (n_targets, n_pairs) each

        xj, xk = x[self._refs[j]], x[self._refs[k]]  # (n_targets, n_pairs, 2)
        rows = np.arange(f.shape[0])[:, None]
        a = 2.0 * (xk - xj)
        u = (
            f[rows, j]
            - f[rows, k]
            + np.einsum("tpd,tpd->tp", xk, xk)
            - np.einsum("tpd,tpd->tp", xj, xj)
        )

        if self.n_pairs == 2:
            solved = np.linalg.solve(a, u[..., None])[..., 0]  # exact 2x2, as in the paper
        else:
            solved = (np.linalg.pinv(a) @ u[..., None])[..., 0]  # least squares over lines

        new = x.copy()
        new[self._targets] = solved
        new.flags.writeable = False
        return ExactState(
            positions=new,
            references=self._refs[picked],
            condition=np.linalg.cond(a),
        )

    def positions(self, state: ExactState) -> NDArray[np.float64]:
        return state.positions
