from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from functools import partial
from math import ceil
from time import monotonic, perf_counter
from typing import Callable, List, Optional, Union

import numpy as np

from mango_genetic.problem import Evaluation, Problem

CHUNKS_PER_WORKER = 4
MIN_CHUNK_SECONDS = 0.01
MAX_FIRST_CHUNKS = 200

_worker_evaluator = None
_worker_local_search = None


def evaluate(evaluator: Union[Callable, Problem], genes: List[np.ndarray]) -> list:
    """
    Calculate the fitness and the violation of several solutions in this process.

    If the evaluator is a Problem that implements the batch methods, all the solutions
    are evaluated in one call. If not, they are evaluated one by one. The violation is
    0 if the evaluator does not have constraints. With several objectives, the fitness
    of each solution is a sequence. The data is None if the evaluator only returns the
    fitness.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: Tuple with the fitness, the violation and the data of each solution, in the
        same order
    :rtype: list
    :raises ValueError: If a batch method does not return one value for each solution, or
        a violation is not a number
    """
    is_problem = isinstance(evaluator, Problem)

    if is_problem and evaluator.has_batch_fitness():
        fitness, data = _evaluate_batch(evaluator.calculate_fitness_batch, genes, True)
    else:
        results = [evaluator(solution) for solution in genes]
        results = [r if isinstance(r, Evaluation) else Evaluation(r) for r in results]
        fitness = [result.fitness for result in results]
        data = [result.data for result in results]

    if not (is_problem and evaluator.has_violation()):
        return [(value, 0.0, extra) for value, extra in zip(fitness, data)]

    if evaluator.has_batch_violation():
        violation, _ = _evaluate_batch(evaluator.calculate_violation_batch, genes)
    else:
        violation = [evaluator.calculate_violation(solution) for solution in genes]
    if np.isnan(violation).any():
        raise ValueError("The violation of the constraints should be a number")
    return [
        (value, max(0.0, float(v)), extra)
        for value, v, extra in zip(fitness, violation, data)
    ]


def _evaluate_batch(
    method: Callable, genes: List[np.ndarray], several_values: bool = False
) -> tuple:
    """
    Evaluate several solutions with one of the batch methods of a Problem.

    :param method: Method that receives a matrix with one solution in each row
    :type method: Callable
    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :param several_values: If the method can return a matrix, with the values of each
        solution in one row
    :type several_values: bool
    :return: Value, or list of values, of each solution, and data of each solution
    :rtype: tuple
    :raises ValueError: If the method does not return one value, and one data if there
        is any, for each solution
    """
    result = method(np.array(genes))
    data = None
    if isinstance(result, Evaluation):
        result, data = result.fitness, result.data
    values = np.asarray(result)
    if values.shape[:1] != (len(genes),) or values.ndim > 1 + several_values:
        raise ValueError(
            f"{method.__name__} should return a value for each of the {len(genes)} "
            f"solutions, "
            f"but its shape is {values.shape}"
        )
    data = [None] * len(genes) if data is None else list(data)
    if len(data) != len(genes):
        raise ValueError(
            f"{method.__name__} should return the data of each of the {len(genes)} "
            f"solutions, but there are {len(data)}"
        )
    return values.tolist(), data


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


def _evaluate_in_worker(genes: List[np.ndarray]) -> tuple:
    """
    Evaluate several solutions with the evaluator of the worker.

    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: List with the fitness, the violation and the data of each solution, in the
        same order, and time in seconds
    :rtype: tuple
    """
    start = perf_counter()
    results = evaluate(_worker_evaluator, genes)
    return results, perf_counter() - start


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

    The solutions are sent to the processes in chunks. If they are slow to evaluate they
    are sent one by one, so that no process has to wait for another one with several slow
    solutions. If they are fast the chunks are bigger, because sending each of them takes
    more than the evaluation.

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
        self._seconds_per_solution = None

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

    def __call__(
        self, genes: List[np.ndarray], deadline: Optional[float] = None
    ) -> list:
        """
        Calculate the fitness and the violation of several solutions.

        With a deadline, no evaluation starts after it, except the first one. The ones
        that have already started are not interrupted, and all the solutions of a batch
        method are one evaluation.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :param deadline: Time of the monotonic clock, in seconds
        :type deadline: float, optional
        :return: Tuple with the fitness, the violation and the data of each solution, in
            the same order, or None if it was not evaluated because of the deadline
        :rtype: list
        """
        if len(genes) == 0:
            return []

        if self._executor is not None:
            size = self._get_chunk_size(len(genes))
        elif deadline is None or self._is_batch():
            size = len(genes)
        else:
            size = 1
        chunks = [genes[i : i + size] for i in range(0, len(genes), size)]

        if self._executor is None:
            results = self._map(partial(evaluate, self._evaluator), chunks, deadline)
        else:
            answers = self._map(_evaluate_in_worker, chunks, deadline)
            finished = [answer for answer in answers if answer is not None]
            self._seconds_per_solution = sum(seconds for _, seconds in finished) / sum(
                len(values) for values, _ in finished
            )
            results = [answer and answer[0] for answer in answers]
        return [
            result
            for chunk, values in zip(chunks, results)
            for result in (values or [None] * len(chunk))
        ]

    def _get_chunk_size(self, number: int) -> int:
        """
        Get how many solutions are sent together to a process.

        It depends on the time of the previous evaluations. In the first call it is not
        known, so the chunks are small to not waste time if the evaluations are slow.

        :param number: Number of solutions to evaluate
        :type number: int
        :return: Size of the chunks
        :rtype: int
        """
        biggest = ceil(number / (self._workers * CHUNKS_PER_WORKER))
        if self._is_batch():
            return biggest
        if self._seconds_per_solution is None:
            return min(biggest, ceil(number / MAX_FIRST_CHUNKS))
        if self._seconds_per_solution * biggest <= MIN_CHUNK_SECONDS:
            return biggest
        return ceil(MIN_CHUNK_SECONDS / self._seconds_per_solution)

    def _is_batch(self) -> bool:
        """
        Check if the evaluator calculates the fitness of all the solutions in one call.

        :return: True if it is a Problem with the batch method
        :rtype: bool
        """
        return isinstance(self._evaluator, Problem) and (
            self._evaluator.has_batch_fitness()
        )

    def _map(self, function: Callable, items: list, deadline: Optional[float]) -> list:
        """
        Apply a function to several items, in the processes if there are any.

        :param function: Function that receives an item
        :type function: Callable
        :param items: Items, at least one
        :type items: list
        :param deadline: Time of the monotonic clock after which no item is started,
            except the first one
        :type deadline: float, optional
        :return: Result of each item, None if it was not started
        :rtype: list
        """
        if self._executor is None:
            results = [function(items[0])]
            for item in items[1:]:
                if deadline is not None and monotonic() >= deadline:
                    break
                results.append(function(item))
            return results + [None] * (len(items) - len(results))

        futures = [self._executor.submit(function, item) for item in items]
        results = [futures[0].result()]
        for future in futures[1:]:
            timeout = None if deadline is None else max(0.0, deadline - monotonic())
            try:
                results.append(future.result(timeout))
            except FutureTimeoutError:
                if not future.done():
                    break
                results.append(future.result())
        pending = futures[len(results) :]
        cancelled = [future.cancel() for future in reversed(pending)][::-1]
        return results + [
            None if is_cancelled else future.result()
            for future, is_cancelled in zip(pending, cancelled)
        ]

    def improve(
        self, genes: List[np.ndarray], deadline: Optional[float] = None
    ) -> list:
        """
        Improve several solutions with the local search.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :param deadline: Time of the monotonic clock after which no solution is
            improved, except the first one
        :type deadline: float, optional
        :return: Genes of the improved solutions, in the same order, or None if they
            were not improved because of the deadline
        :rtype: list
        """
        if len(genes) == 0:
            return []
        if self._executor is None:
            return self._map(
                lambda solution: self._local_search(solution.copy()), genes, deadline
            )
        return self._map(_improve_in_worker, genes, deadline)
