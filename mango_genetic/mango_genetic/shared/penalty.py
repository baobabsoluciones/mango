from typing import Iterable, Optional

import numpy as np

from mango_genetic.config import AdaptivePenalty
from mango_genetic.individual import Individual

CHANGE = 1.1
MAX_CHANGE = 1e9


class Penalty:
    """
    Weight that makes the fitness worse when the constraints are violated.

    It increases if too few of the last children are feasible, and it decreases if there
    are too many, as proposed by Vidal et al. (2012).

    :param config: Parameters of the penalty
    :type config: AdaptivePenalty
    """

    def __init__(self, config: AdaptivePenalty):
        self._lowest, self._highest = config.feasible_share
        self._initial = None
        self._factor = 1.0

    @property
    def weight(self) -> Optional[float]:
        """
        Get the value that multiplies the violation.

        :return: The weight, or None if all the solutions have been feasible so far
        :rtype: Optional[float]
        """
        return None if self._initial is None else self._initial * self._factor

    def start(self, population: Iterable[Individual]):
        """
        Set the first weight, if it is not set and there is any infeasible individual.

        With it, the highest violation is as important as the difference between the best
        and the worst fitness.

        :param population: Evaluated individuals
        :type population: Iterable[Individual]
        """
        if self._initial is not None:
            return
        violation = np.array([ind.violation for ind in population], dtype=float)
        violation = violation[np.isfinite(violation) & (violation > 0)]
        if len(violation) == 0:
            return
        fitness = np.array([ind.fitness for ind in population], dtype=float)
        fitness = fitness[np.isfinite(fitness)]
        spread = np.ptp(fitness) if len(fitness) > 0 else 0
        self._initial = float((spread or 1.0) / violation.max())

    def adapt(self, offspring: Iterable[Individual]):
        """
        Change the weight with the share of the last children that are feasible.

        :param offspring: Evaluated children
        :type offspring: Iterable[Individual]
        """
        if self._initial is None or len(offspring) == 0:
            return
        share = np.mean([ind.is_feasible for ind in offspring])
        if share < self._lowest:
            self._factor = min(self._factor * CHANGE, MAX_CHANGE)
        elif share > self._highest:
            self._factor = max(self._factor / CHANGE, 1 / MAX_CHANGE)

    def measure(self, population: Iterable[Individual]) -> np.ndarray:
        """
        Calculate the penalty of each individual.

        :param population: Evaluated individuals
        :type population: Iterable[Individual]
        :return: Violation of the individuals multiplied by the weight
        :rtype: numpy.ndarray
        """
        weight = 1.0 if self._initial is None else self.weight
        return weight * np.array([ind.violation for ind in population], dtype=float)

    def get_state(self) -> dict:
        """
        Get everything that is needed to continue later.

        :return: Values that can be converted to JSON
        :rtype: dict
        """
        return {"initial": self._initial, "factor": self._factor}

    def set_state(self, state: dict):
        """
        Continue from a previous state.

        :param state: Result of get_state
        :type state: dict
        """
        self._initial = state["initial"]
        self._factor = state["factor"]
