import logging
from collections import deque
from math import ceil
from time import monotonic, perf_counter
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np

from mango_genetic.problem import Evaluation, Problem
from mango_genetic.shared.worker_pool import Failure, WorkerPool, can_start_processes

log = logging.getLogger(__name__)

CHUNKS_PER_WORKER = 4
MIN_CHUNK_SECONDS = 0.01
MAX_FIRST_CHUNKS = 200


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
    :return: Tuple with the fitness, the total violation, the data and the violation of
        each constraint, if they have names, of each solution, in the same order
    :rtype: list
    :raises ValueError: If a batch method does not return one value for each solution, or
        a violation is not a number
    """
    is_problem = isinstance(evaluator, Problem)

    if is_problem and evaluator.has_batch_fitness():
        fitness, data = _evaluate_batch_fitness(evaluator, genes)
    else:
        results = [evaluator(solution) for solution in genes]
        results = [r if isinstance(r, Evaluation) else Evaluation(r) for r in results]
        fitness = [result.fitness for result in results]
        data = [result.data for result in results]

    if not (is_problem and evaluator.has_violation()):
        return [(value, 0.0, extra, None) for value, extra in zip(fitness, data)]

    if evaluator.has_batch_violation():
        violation = _evaluate_batch_violation(evaluator, genes)
    else:
        violation = [evaluator.calculate_violation(solution) for solution in genes]
    totals = [_add_violations(value) for value in violation]
    return [
        (value, total, extra, names)
        for value, (total, names), extra in zip(fitness, totals, data)
    ]


def _add_violations(violation: Union[float, dict]) -> Tuple[float, Optional[dict]]:
    """
    Calculate the total violation of a solution.

    The constraints that are satisfied with a margin have a negative value, which does
    not compensate the violation of the others.

    :param violation: Violation, or dictionary with the one of each constraint
    :type violation: Union[float, dict]
    :return: Total violation, and violation of each constraint if they have names
    :rtype: Tuple[float, dict]
    :raises ValueError: If any value is not a number
    """
    has_names = isinstance(violation, dict)
    values = violation if has_names else {"": violation}
    values = {str(name): max(0.0, float(v)) for name, v in values.items() if v == v}
    if len(values) < (len(violation) if has_names else 1):
        raise ValueError("The violation of the constraints should be a number")
    return sum(values.values()), values if has_names else None


def _evaluate_batch_violation(evaluator: Problem, genes: List[np.ndarray]) -> list:
    """
    Calculate the violation of several solutions in one call.

    :param evaluator: Problem that implements calculate_violation_batch
    :type evaluator: Problem
    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: Violation of each solution, or dictionary with the one of each constraint
    :rtype: list
    :raises ValueError: If there is not one value for each solution
    """
    name = "calculate_violation_batch"
    result = evaluator.calculate_violation_batch(np.array(genes))
    if not isinstance(result, dict):
        return _check_batch(name, result, len(genes))
    columns = {
        constraint: _check_batch(name, values, len(genes))
        for constraint, values in result.items()
    }
    return [
        {constraint: values[i] for constraint, values in columns.items()}
        for i in range(len(genes))
    ]


def _check_batch(name: str, result: Any, number: int, max_dimensions: int = 1) -> list:
    """
    Check that the result of a batch method has one value for each solution.

    :param name: Name of the method
    :type name: str
    :param result: Result of the method
    :type result: Any
    :param number: Number of solutions
    :type number: int
    :param max_dimensions: 2 if there can be several values for each solution
    :type max_dimensions: int
    :return: The value, or list of values, of each solution
    :rtype: list
    :raises ValueError: If the number of values is wrong
    """
    values = np.asarray(result)
    if values.shape[:1] != (number,) or values.ndim > max_dimensions:
        raise ValueError(
            f"{name} should return a value for each of the {number} solutions, but its "
            f"shape is {values.shape}"
        )
    return values.tolist()


def _evaluate_batch_fitness(evaluator: Problem, genes: List[np.ndarray]) -> tuple:
    """
    Calculate the fitness of several solutions in one call.

    :param evaluator: Problem that implements calculate_fitness_batch
    :type evaluator: Problem
    :param genes: Genes of each solution
    :type genes: List[numpy.ndarray]
    :return: Value, or list of values, of each solution, and data of each solution
    :rtype: tuple
    :raises ValueError: If the method does not return one value, and one data if there
        is any, for each solution
    """
    name = "calculate_fitness_batch"
    result = evaluator.calculate_fitness_batch(np.array(genes))
    data = None
    if isinstance(result, Evaluation):
        result, data = result.fitness, result.data
    values = _check_batch(name, result, len(genes), max_dimensions=2)
    data = [None] * len(genes) if data is None else list(data)
    if len(data) != len(genes):
        raise ValueError(
            f"{name} should return the data of each of the {len(genes)} "
            f"solutions, but there are {len(data)}"
        )
    return values, data


class _TaskHandler:
    """
    Evaluates and improves solutions, in this process or in others.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param local_search: Function that improves a solution
    :type local_search: Callable, optional
    :param fail_fast: If nothing else is evaluated after the first error
    :type fail_fast: bool
    """

    def __init__(
        self,
        evaluator: Union[Callable, Problem],
        local_search: Optional[Callable],
        fail_fast: bool,
    ):
        self._evaluator = evaluator
        self._local_search = local_search
        self._fail_fast = fail_fast

    def is_batch(self) -> bool:
        """
        Check if the evaluator calculates the fitness of all the solutions in one call.

        :return: True if it is a Problem with the batch method
        :rtype: bool
        """
        return isinstance(self._evaluator, Problem) and (
            self._evaluator.has_batch_fitness()
        )

    def evaluate(self, genes: List[np.ndarray]) -> Tuple[list, float]:
        """
        Evaluate several solutions.

        If the evaluation of all of them in one call fails, they are evaluated one by one
        to find the wrong ones.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :return: List with the fitness, the violation and the data of each solution, in
            the same order, or a Failure, and time in seconds. With fail_fast there may
            be fewer results
        :rtype: Tuple[list, float]
        """
        start = perf_counter()
        results = []
        groups = deque([genes] if self.is_batch() else ([one] for one in genes))
        while groups:
            group = groups.popleft()
            try:
                results += evaluate(self._evaluator, group)
            except Exception as error:
                if len(group) > 1 and not self._fail_fast:
                    groups.extend([solution] for solution in group)
                    continue
                results += [Failure(error)] * len(group)
                if self._fail_fast:
                    break
        return results, perf_counter() - start

    def is_failed(self, answer: Union[Failure, np.ndarray, tuple]) -> bool:
        """
        Check if no more solutions have to be evaluated because of an error.

        :param answer: Result of evaluate or improve
        :type answer: Union[Failure, numpy.ndarray, tuple]
        :return: True if there is an error and fail_fast is set
        :rtype: bool
        """
        if not self._fail_fast:
            return False
        if isinstance(answer, tuple):
            return any(isinstance(result, Failure) for result in answer[0])
        return isinstance(answer, Failure)

    def improve(self, genes: np.ndarray) -> Union[np.ndarray, Failure]:
        """
        Improve a solution with the local search.

        :param genes: Genes of the solution
        :type genes: numpy.ndarray
        :return: Genes of the improved solution, or a Failure
        :rtype: Union[numpy.ndarray, Failure]
        """
        try:
            return self._local_search(genes.copy())
        except Exception as error:
            return Failure(error)


class FitnessEvaluator:
    """
    Evaluates and improves several solutions, optionally in several processes.

    It has to be used as a context manager, so the processes are closed at the end.

    The solutions are sent to the processes in chunks. If they are slow to evaluate they
    are sent one by one, so that no process has to wait for another one with several slow
    solutions. If they are fast the chunks are bigger, because sending each of them takes
    more than the evaluation.

    The errors are not raised: the result of the solution is a Failure.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    :param workers: Number of processes. With 1 the current process is used
    :type workers: int
    :param local_search: Function that receives the genes of a solution and returns the
        genes of a better one. It is only needed to use improve
    :type local_search: Callable, optional
    :param timeout: Maximum time of each evaluation, in seconds. Another process is
        used even if workers is 1, to be able to stop it
    :type timeout: float, optional
    :param fail_fast: If the solutions after the first error are not evaluated
    :type fail_fast: bool
    """

    def __init__(
        self,
        evaluator: Union[Callable, Problem],
        workers: int = 1,
        local_search: Optional[Callable] = None,
        timeout: Optional[float] = None,
        fail_fast: bool = False,
    ):
        self._handler = _TaskHandler(evaluator, local_search, fail_fast)
        self._workers = workers
        self._timeout = timeout
        self._pool = None
        self._seconds_per_solution = None

    def __enter__(self):
        if self._workers == 1 and self._timeout is None:
            return self
        if can_start_processes():
            self._pool = WorkerPool(self._workers, self._handler)
        else:
            log.warning(
                "The solutions are evaluated in the current process, because it is "
                "daemonic and can not start others. workers and evaluation_timeout are "
                "ignored"
            )
        return self

    def __exit__(self, *exception_info):
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __call__(
        self, genes: List[np.ndarray], deadline: Optional[float] = None
    ) -> list:
        """
        Calculate the fitness and the violation of several solutions.

        With a deadline, no evaluation starts after it, except the first one. The ones
        that have already started are not interrupted, and all the solutions of a batch
        method are one evaluation.

        If a process dies or takes too long with several solutions, they are evaluated
        again one by one to find the wrong one.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :param deadline: Time of the monotonic clock, in seconds
        :type deadline: float, optional
        :return: Tuple with the fitness, the violation and the data of each solution, in
            the same order, a Failure if there was an error, or None if it was not
            evaluated because of the deadline
        :rtype: list
        """
        if len(genes) == 0:
            return []

        if self._pool is not None:
            size = self._get_chunk_size(len(genes))
        elif deadline is None or self._handler.is_batch():
            size = len(genes)
        else:
            size = 1
        results = self._evaluate_chunks(genes, size, deadline)

        lost = [
            position
            for position, result in enumerate(results)
            if isinstance(result, Failure) and result.is_interrupted
        ]
        if lost and size > 1:
            again = self._evaluate_chunks([genes[i] for i in lost], 1, deadline)
            for position, result in zip(lost, again):
                results[position] = result
        return results

    def _evaluate_chunks(
        self, genes: List[np.ndarray], size: int, deadline: Optional[float]
    ) -> list:
        """
        Evaluate several solutions in groups of the same size.

        :param genes: Genes of each solution
        :type genes: List[numpy.ndarray]
        :param size: Number of solutions of each group
        :type size: int
        :param deadline: Time of the monotonic clock, in seconds
        :type deadline: float, optional
        :return: Result of each solution, as in __call__
        :rtype: list
        """
        chunks = [genes[i : i + size] for i in range(0, len(genes), size)]
        results = []
        number, total_seconds = 0, 0.0
        for chunk, answer in zip(chunks, self._map("evaluate", chunks, deadline)):
            if answer is None or isinstance(answer, Failure):
                results += [answer] * len(chunk)
                continue
            values, seconds = answer
            number += len(values)
            total_seconds += seconds
            results += values + [None] * (len(chunk) - len(values))
        if number > 0:
            self._seconds_per_solution = total_seconds / number
        return results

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
        if self._handler.is_batch():
            return biggest
        if self._seconds_per_solution is None:
            return min(biggest, ceil(number / MAX_FIRST_CHUNKS))
        if self._seconds_per_solution * biggest <= MIN_CHUNK_SECONDS:
            return biggest
        return ceil(MIN_CHUNK_SECONDS / self._seconds_per_solution)

    def _map(self, method: str, items: list, deadline: Optional[float]) -> list:
        """
        Apply a method of the handler to several items, in the processes if there are any.

        :param method: Name of the method
        :type method: str
        :param items: Items, at least one
        :type items: list
        :param deadline: Time of the monotonic clock after which no item is started,
            except the first one
        :type deadline: float, optional
        :return: Result of each item, None if it was not started
        :rtype: list
        """
        if self._pool is not None:
            timeout = self._timeout if method == "evaluate" else None
            return self._pool.map(
                method, items, deadline, timeout, self._handler.is_failed
            )

        function = getattr(self._handler, method)
        results = [function(items[0])]
        for item in items[1:]:
            is_late = deadline is not None and monotonic() >= deadline
            if is_late or self._handler.is_failed(results[-1]):
                break
            results.append(function(item))
        return results + [None] * (len(items) - len(results))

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
        :return: Genes of the improved solutions, in the same order, a Failure if there
            was an error, or None if they were not improved because of the deadline
        :rtype: list
        """
        if len(genes) == 0:
            return []
        return self._map("improve", genes, deadline)
