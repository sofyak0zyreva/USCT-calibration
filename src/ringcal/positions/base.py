"""Interface shared by all position steps."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from ringcal.problem import CalibrationProblem, Delays


class PositionStep(Protocol):
    """Updates element positions given delays.

    ``init`` is called once per problem with the starting positions and returns
    the step's own state; ``step`` is called on every iteration and returns a
    new state; ``positions`` reads the current positions out of a state. The
    solver never looks inside a state, so each method keeps whatever it needs
    there (one set of positions, several agents' copies, momentum, ...).
    """

    def init(
        self, problem: CalibrationProblem, x0: NDArray[np.float64], rng: np.random.Generator
    ) -> Any: ...

    def step(self, state: Any, delays: Delays, rng: np.random.Generator) -> Any: ...

    def positions(self, state: Any) -> NDArray[np.float64]: ...
