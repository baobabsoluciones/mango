from concurrent.futures import ProcessPoolExecutor
from typing import Callable, List, Optional, Union

import numpy as np

from mango_genetic.problem import Problem

CHUNKS_PER_WORKER = 4

_worker_evaluator = None
_worker_local_search = None


def evaluate(evaluator: Union[Callable, Problem], genes: List[np.ndarray]) -> list:
    """
    Calculate the fitness of several solutions in the current process.

    If the evaluator is a Problem that implements calculate_fitness_batch, all the
    solutions are evaluated in one call. If not, they are evaluated one by one.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: Fitness of each solution, in the same order
    :rtype: list
    :raises ValueError: If calculate_fitness_batch does not return one value for each
        solution
    """
    if not (isinstance(evaluator, Problem) and evaluator.has_batch_fitness()):
        return [evaluator(solution) for solution in genes]

    fitness = np.asarray(evaluator.calculate_fitness_batch(np.array(genes)))
    if fitness.shape != (len(genes),):
        raise ValueError(
            f"calculate_fitness_batch should return an array of shape ({len(genes)},), "
            f"but its shape is {fitness.shape}"
        )
    return fitness.tolist()


def _start_worker(
    evaluator: Union[Callable, Problem], local_search: Optional[Callable]
):
    """
    Store the functions in a worker process, so they are only sent once.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param local_search: Function that improves a solution
    :type local_search: Callable, optional
    """
    global _worker_evaluator, _worker_local_search
    _worker_evaluator = evaluator
    _worker_local_search = local_search


def _evaluate_in_worker(genes: List[np.ndarray]) -> list:
    """
    Calculate the fitness of several solutions with the evaluator of the worker.

    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: Fitness of each solution, in the same order
    :rtype: list
    """
    return evaluate(_worker_evaluator, genes)


def _improve_in_worker(genes: np.ndarray) -> np.ndarray:
    """
    Improve a solution with the local search of the worker.

    :param genes: Genes of the solution
    :type genes: numpy.ndarray
    :return: Genes of the improved solution
    :rtype: numpy.ndarray
    """
    return _worker_local_search(genes)


class FitnessEvaluator:
    """
    Evaluates and improves several solutions, optionally in several processes.

    It has to be used as a context manager, so the processes are closed at the end.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param workers: Number of processes. With 1 the current process is used
    :type workers: int
    :param local_search: Function that receives the genes of a solution and returns the
        genes of a better one. It is only needed to use improve
    :type local_search: Callable, optional
    """

    def __init__(
        self,
        evaluator: Union[Callable, Problem],
        workers: int = 1,
        local_search: Optional[Callable] = None,
    ):
        self._evaluator = evaluator
        self._workers = workers
        self._local_search = local_search
        self._executor = None

    def __enter__(self):
        if self._workers > 1:
            self._executor = ProcessPoolExecutor(
                max_workers=self._workers,
                initializer=_start_worker,
                initargs=(self._evaluator, self._local_search),
            )
        return self

    def __exit__(self, *exception_info):
        if self._executor is not None:
            self._executor.shutdown(cancel_futures=True)
            self._executor = None

    def __call__(self, genes: List[np.ndarray]) -> list:
        """
        Calculate the fitness of several solutions.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :return: Fitness of each solution, in the same order
        :rtype: list
        """
        if len(genes) == 0:
            return []
        if self._executor is None:
            return evaluate(self._evaluator, genes)

        size = -(-len(genes) // (self._workers * CHUNKS_PER_WORKER))
        chunks = [genes[i : i + size] for i in range(0, len(genes), size)]
        return [
            fitness
            for chunk in self._executor.map(_evaluate_in_worker, chunks)
            for fitness in chunk
        ]

    def improve(self, genes: List[np.ndarray]) -> list:
        """
        Improve several solutions with the local search.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :return: Genes of the improved solutions, in the same order
        :rtype: list
        """
        if self._executor is None:
            return [self._local_search(solution.copy()) for solution in genes]
        return list(self._executor.map(_improve_in_worker, genes))
