from typing import Iterable, Optional

import numpy as np

from mango_genetic.config import GeneticConfig
from mango_genetic.individual import Individual

MIN_IMPROVEMENT = 1e-4
MAX_FAST_OBJECTIVES = 3


def get_fronts(objectives: np.ndarray, violation: np.ndarray) -> np.ndarray:
    """
    Classify solutions in fronts, with the non-dominated sorting of NSGA-II.

    The first front has the solutions that are not dominated by any other. The second
    one has those only dominated by the first one, and so on. A solution with a lower
    violation of the constraints dominates the others, whatever their objectives are.

    :param objectives: Matrix with the solutions in the rows and the objectives, which
        have to be minimized, in the columns
    :type objectives: numpy.ndarray
    :param violation: Violation of the constraints of each solution, 0 if feasible
    :type violation: numpy.ndarray
    :return: Number of the front of each solution, starting at 0
    :rtype: numpy.ndarray
    """
    one, other = objectives[:, None, :], objectives[None, :, :]
    dominates = (one <= other).all(axis=2) & (one < other).any(axis=2)
    dominates &= violation[:, None] == violation[None, :]
    dominates |= violation[:, None] < violation[None, :]

    fronts = np.full(len(objectives), -1)
    dominated_by = dominates.sum(axis=0)
    number = 0
    while (fronts < 0).any():
        current = (dominated_by == 0) & (fronts < 0)
        fronts[current] = number
        dominated_by -= dominates[current].sum(axis=0)
        number += 1
    return fronts


def get_crowding_distance(objectives: np.ndarray, fronts: np.ndarray) -> np.ndarray:
    """
    Calculate how far each solution is from its neighbours in the same front.

    It is the sum, for every objective, of the distance between the previous and the
    next solution, relative to the range of the front. The solutions with the lowest or
    highest value of an objective get an infinite distance, to always keep them.

    :param objectives: Matrix with the solutions in the rows and the objectives in the
        columns
    :type objectives: numpy.ndarray
    :param fronts: Number of the front of each solution
    :type fronts: numpy.ndarray
    :return: Crowding distance of each solution
    :rtype: numpy.ndarray
    """
    distance = np.zeros(len(objectives))
    limits = np.finfo(float)
    objectives = np.clip(objectives, limits.min / 4, limits.max / 4)
    for number in np.unique(fronts):
        members = np.flatnonzero(fronts == number)
        for values in objectives[members].T:
            order = np.argsort(values, kind="stable")
            ordered = values[order]
            distance[members[order[[0, -1]]]] = np.inf
            value_range = ordered[-1] - ordered[0]
            if value_range > 0:
                distance[members[order[1:-1]]] += (
                    ordered[2:] - ordered[:-2]
                ) / value_range
    return distance


def get_hypervolume(objectives: np.ndarray, reference_point: np.ndarray) -> float:
    """
    Calculate the size of the space that is dominated by several solutions.

    It is the area, or the volume, between the solutions and the reference point. The
    solutions that are not better than the reference point in all the objectives do not
    add anything. The result is exact, and the time grows very fast with the number of
    objectives.

    :param objectives: Matrix with the solutions in the rows and the objectives, which
        have to be minimized, in the columns
    :type objectives: numpy.ndarray
    :param reference_point: Value of each objective of the reference point
    :type reference_point: numpy.ndarray
    :return: The hypervolume, 0 if no solution is better than the reference point
    :rtype: float
    """
    sizes = np.asarray(reference_point) - objectives
    sizes = sizes[(sizes > 0).all(axis=1) & np.isfinite(sizes).all(axis=1)]
    return float(_measure_union(_remove_contained(sizes)))


def _measure_union(sizes: np.ndarray) -> float:
    """
    Calculate the volume of the union of several boxes with a corner in the origin.

    The boxes are added from the longest to the shortest in the last dimension. Each one
    adds its volume without the part that is already inside the previous ones, which is
    another union with one dimension less.

    :param sizes: Matrix with the boxes in the rows and their dimensions in the columns
    :type sizes: numpy.ndarray
    :return: Volume of the union
    :rtype: float
    """
    if len(sizes) == 0:
        return 0.0
    if len(sizes) == 1:
        return sizes[0].prod()
    sizes = sizes[np.argsort(-sizes[:, -1], kind="stable")]
    if sizes.shape[1] == 2:
        widths = np.maximum.accumulate(sizes[:, 0])
        return (np.diff(widths, prepend=0.0) * sizes[:, 1]).sum()

    bases, heights = sizes[:, :-1], sizes[:, -1]
    volume = bases[0].prod() * heights[0]
    for i in range(1, len(sizes)):
        shared = np.minimum(bases[:i], bases[i])
        if shared.shape[1] > 2:
            shared = _remove_contained(shared)
        volume += (bases[i].prod() - _measure_union(shared)) * heights[i]
    return volume


def _remove_contained(sizes: np.ndarray) -> np.ndarray:
    """
    Remove the boxes that are inside another one.

    :param sizes: Matrix with the boxes in the rows and their dimensions in the columns
    :type sizes: numpy.ndarray
    :return: Matrix with the other boxes, all of them different
    :rtype: numpy.ndarray
    """
    sizes = np.unique(sizes, axis=0)
    contains = (sizes[:, None, :] >= sizes[None, :, :]).all(axis=2)
    return sizes[contains.sum(axis=0) == 1]


class HypervolumeTracker:
    """
    Measures the progress of an algorithm with several objectives.

    The reference point is the same during the whole execution, because hypervolumes
    calculated with different points can not be compared.

    :param config: Configuration of the algorithm
    :type config: GeneticConfig
    """

    def __init__(self, config: GeneticConfig):
        self.reference_point = config.reference_point
        self._signs = np.where(np.array(config.objective) == "max", -1.0, 1.0)
        self._is_active = (
            len(config.objective) <= MAX_FAST_OBJECTIVES
            or config.max_stagnation is not None
            or config.reference_point is not None
        )
        self._best = None
        self._lowest_violation = None

    def measure(
        self, front: Iterable[Individual], feasible: Iterable[tuple]
    ) -> Optional[float]:
        """
        Calculate the hypervolume of the Pareto front.

        :param front: Individuals of the front
        :type front: Iterable[Individual]
        :param feasible: Fitness of all the feasible individuals, to calculate the
            reference point if there is not any
        :type feasible: Iterable[tuple]
        :return: The hypervolume, or None if there are no feasible solutions or it takes
            too long and it is not needed
        :rtype: Optional[float]
        """
        if self.reference_point is None:
            self.reference_point = self._choose_reference_point(feasible)
        if not self._is_active or self.reference_point is None:
            return None
        fitness = [ind.fitness for ind in front if ind.is_feasible]
        if not fitness:
            return None
        return get_hypervolume(
            np.array(fitness, dtype=float) * self._signs,
            np.array(self.reference_point) * self._signs,
        )

    def _choose_reference_point(self, feasible: Iterable[tuple]) -> Optional[tuple]:
        """
        Calculate a point that is worse than several solutions in all the objectives.

        :param feasible: Fitness of the solutions
        :type feasible: Iterable[tuple]
        :return: The worst value of each objective, moved away 10 % of the range of the
            values, or None if there are no solutions
        :rtype: Optional[tuple]
        """
        values = np.array(list(feasible), dtype=float).reshape(-1, len(self._signs))
        values = values[np.isfinite(values).all(axis=1)] * self._signs
        if len(values) == 0:
            return None
        worst = values.max(axis=0)
        margin = 0.1 * (worst - values.min(axis=0))
        margin[margin == 0] = 1.0
        return tuple(((worst + margin) * self._signs).tolist())

    def join_reference_points(self, points: Iterable[Optional[tuple]]):
        """
        Set the reference point to the worst values of others, if there is not any.

        :param points: Reference points, None for those that are not known
        :type points: Iterable[Optional[tuple]]
        """
        points = [point for point in points if point is not None]
        if self.reference_point is None and points:
            worst = (np.array(points) * self._signs).max(axis=0)
            self.reference_point = tuple((worst * self._signs).tolist())

    def is_better(self, hypervolume: Optional[float], violation: float) -> bool:
        """
        Check if there is enough progress since the last time that there was.

        Small improvements are added until they are enough together. Before the first
        feasible solution, the progress is to reduce the violation of the constraints.

        :param hypervolume: Hypervolume of the current generation, None if there are no
            feasible solutions
        :type hypervolume: float, optional
        :param violation: Lowest violation of the constraints of the current generation
        :type violation: float
        :return: True if the solutions are better
        :rtype: bool
        """
        if hypervolume is None:
            if self._lowest_violation is None or violation < self._lowest_violation:
                self._lowest_violation = violation
                return True
            return False
        if self._best is None or hypervolume > self._best * (1 + MIN_IMPROVEMENT):
            self._best = hypervolume
            return True
        return False

    def get_state(self) -> dict:
        """
        Get the values that are needed to continue later.

        :return: Values that can be converted to JSON
        :rtype: dict
        """
        return {
            "reference_point": self.reference_point,
            "best": self._best,
            "lowest_violation": self._lowest_violation,
        }

    def set_state(self, state: dict):
        """
        Set the values returned by get_state.

        If the reference point of the configuration is different, the best hypervolume
        is forgotten.

        :param state: Values to set
        :type state: dict
        """
        saved = state["reference_point"] and tuple(state["reference_point"])
        self._lowest_violation = state["lowest_violation"]
        if self.reference_point in (None, saved):
            self.reference_point = saved
            self._best = state["best"]
