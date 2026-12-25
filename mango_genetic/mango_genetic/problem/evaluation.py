from dataclasses import dataclass
from typing import Any


@dataclass
class Evaluation:
    """
    Fitness of a solution with more information about it.

    It can be returned by the evaluator instead of only the fitness. The information is
    not used by the algorithm, and it is available in the attribute ``data`` of the
    individual.

    :param fitness: Fitness of the solution, or a sequence with the value of each
        objective. In ``calculate_fitness_batch``, the fitness of all the solutions
    :type fitness: Any
    :param data: Any object. In ``calculate_fitness_batch``, a sequence with one object
        for each solution
    :type data: Any

    Example:
        >>> def evaluate(genes):
        ...     costs = simulate(genes)
        ...     return Evaluation(costs.mean(), data={"worst": costs.max()})
    """

    fitness: Any
    data: Any = None
