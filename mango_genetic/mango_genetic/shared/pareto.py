import numpy as np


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
