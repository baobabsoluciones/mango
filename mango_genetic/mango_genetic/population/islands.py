import logging
from concurrent.futures import ProcessPoolExecutor
from time import monotonic, time
from typing import Callable, Iterable, List, Optional, Union

import numpy as np

from mango_genetic.config import GeneticConfig
from mango_genetic.individual import Individual
from mango_genetic.population.base_population import Population
from mango_genetic.problem import Problem
from mango_genetic.shared.pareto import HypervolumeTracker

log = logging.getLogger(__name__)

_worker_evaluator = None


def _start_worker(evaluator: Union[Callable, Problem]):
    """
    Store the evaluator in a worker process, so it is only sent once.

    :param evaluator: Function or Problem that calculates the fitness
    :type evaluator: Union[Callable, Problem]
    """
    global _worker_evaluator
    _worker_evaluator = evaluator


def _evolve_island(
    population: Population,
    generations: int,
    deadline: Optional[float],
    evaluations: Optional[int],
):
    """
    Evolve an island in this process.

    :param population: Island to evolve
    :type population: Population
    :param generations: Number of generations
    :type generations: int
    :param deadline: Time at which it has to stop, in seconds since the epoch
    :type deadline: float, optional
    :param evaluations: Maximum number of solutions that it can evaluate
    :type evaluations: int, optional
    """
    limits = {}
    if deadline is not None:
        limits["time_limit"] = max(deadline - time(), 1e-9)
    if evaluations is not None:
        limits["max_evaluations"] = population._count_evaluations + evaluations
    population.config = population.config.model_copy(update=limits)
    population.max_generations = population.generation - 1 + generations
    population._advance()


def _evolve_in_worker(
    config: GeneticConfig,
    solutions: List[np.ndarray],
    saved: Optional[tuple],
    generations: int,
    deadline: Optional[float],
    evaluations: Optional[int],
) -> tuple:
    """
    Evolve an island in a worker process.

    :param config: Configuration of the island
    :type config: GeneticConfig
    :param solutions: Initial solutions of the island, only used the first time
    :type solutions: List[numpy.ndarray]
    :param saved: State of the island, None the first time
    :type saved: tuple, optional
    :param generations: Number of generations
    :type generations: int
    :param deadline: Time at which it has to stop, in seconds since the epoch
    :type deadline: float, optional
    :param evaluations: Maximum number of solutions that it can evaluate
    :type evaluations: int, optional
    :return: New state of the island
    :rtype: tuple
    """
    population = Population(config, _worker_evaluator, solutions)
    if saved is not None:
        population._restore(*saved)
    _evolve_island(population, generations, deadline, evaluations)
    return population._get_state()


class Islands:
    """
    Several populations that evolve separately and exchange some individuals.

    Each population is an island. After every interval generations, the best individuals
    of each island are copied to the next one, where they replace the worst ones. As the
    islands are almost independent, each one can explore a different area, so it is
    harder that all of them converge to the same local optimum.

    All the islands have the same configuration, except the seed, which is calculated
    from the one of the configuration. These parameters have a different meaning:

    - population_size: individuals of each island, so the total is number times higher
    - workers: number of processes that evolve the islands, up to one for each of them.
      The result does not depend on it
    - max_stagnation: generations without improving the best solution of all the
      islands, or the hypervolume of all of them together if there are several
      objectives. It is checked after each exchange
    - max_evaluations: solutions evaluated by all the islands. They are distributed among
      them in each interval
    - on_generation: it is called after each exchange, and it receives this object
    - log_interval: the state is logged after each exchange if it is set

    :param config: Configuration of each island
    :type config: GeneticConfig
    :param evaluator: Function or class for evaluating individual fitness
    :type evaluator: Union[callable, Problem]
    :param number: Number of islands
    :type number: int
    :param interval: Number of generations between two exchanges
    :type interval: int
    :param migrants: Number of individuals that each island sends to the next one
    :type migrants: int
    :param initial_solutions: Genes of known solutions, which are distributed among the
        islands
    :type initial_solutions: Iterable[numpy.ndarray], optional
    :raises ValueError: If any parameter is not valid

    After running, ``best`` has the best individual, ``pareto_front`` the solutions if
    there are several objectives, ``populations`` the islands and ``stop_reason`` why
    the algorithm stopped. ``history`` has a dictionary for each exchange, with the
    generation, the evaluations of all the islands, the elapsed_time and the
    best_fitness. With several objectives it also has the hypervolume of the solutions of
    all the islands. The history of each island is in its population.

    Example:
        >>> islands = Islands(config, evaluator, number=4, interval=10)
        >>> islands.run()
        >>> islands.best.fitness
    """

    def __init__(
        self,
        config: GeneticConfig,
        evaluator: Union[Callable, Problem],
        number: int = 4,
        interval: int = 10,
        migrants: int = 1,
        initial_solutions: Optional[Iterable[np.ndarray]] = None,
    ):
        if number < 2:
            raise ValueError(f"number should be at least 2, but it is {number}")
        if interval < 1:
            raise ValueError(f"interval should be at least 1, but it is {interval}")
        if not 1 <= migrants <= config.population_size // 2:
            raise ValueError(
                f"migrants should be between 1 and half of population_size "
                f"({config.population_size // 2}), but it is {migrants}"
            )
        if config.max_evaluations is not None and config.max_evaluations < number:
            raise ValueError(
                f"max_evaluations should be at least the number of islands ({number}), "
                f"but it is {config.max_evaluations}"
            )
        if config.backup is not None:
            raise ValueError("backup can not be used with islands")

        self.config = config
        self.evaluator = evaluator
        self.interval = interval
        self.migrants = migrants
        self.max_generations = config.max_generations
        self.generation = 0
        self.best = None
        self._previous_best = None
        self.stop_reason = None
        self.history = []
        self._elapsed_time = 0.0
        self._stagnant_generations = 0
        self._is_cancelled = False
        self._hypervolume = (
            HypervolumeTracker(config) if config.is_multiobjective else None
        )

        solutions = [] if initial_solutions is None else list(initial_solutions)
        self._solutions = [solutions[i::number] for i in range(number)]
        self.populations = [
            Population(self._get_island_config(seed), evaluator, island_solutions)
            for seed, island_solutions in zip(self._get_seeds(number), self._solutions)
        ]

    def _get_seeds(self, number: int) -> List[int]:
        """
        Get a different seed for each island.

        :param number: Number of islands
        :type number: int
        :return: Seeds calculated from the one of the configuration, or random ones if
            it does not have any
        :rtype: List[int]
        """
        seed = self.config.seed
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        return np.random.SeedSequence(seed).generate_state(number).tolist()

    def _get_island_config(self, seed: int) -> GeneticConfig:
        """
        Get the configuration of one island.

        The parameters that are controlled for all the islands together are removed.

        :param seed: Seed of the island
        :type seed: int
        :return: The configuration
        :rtype: GeneticConfig
        """
        return self.config.model_copy(
            update={
                "seed": seed,
                "workers": 1,
                "time_limit": None,
                "max_stagnation": None,
                "max_evaluations": None,
                "on_generation": None,
                "log_interval": None,
            }
        )

    @property
    def pareto_front(self) -> np.ndarray:
        """
        Get the individuals that are not dominated by any other of any island.

        :return: Different individuals sorted by their fitness, empty before running
        :rtype: numpy.ndarray
        """
        everyone = np.concatenate([island.population for island in self.populations])
        return self.populations[0]._get_front(everyone)

    @property
    def reference_point(self) -> Optional[tuple]:
        """
        Get the point from which the hypervolume of all the islands is measured.

        It is the one of the configuration. If it is not set, it has the worst values of
        the ones of the islands, which are calculated from their first population.

        :return: Value of each objective, or None if there is only one objective or
            there are no feasible solutions yet
        :rtype: Optional[tuple]
        """
        return self._hypervolume and self._hypervolume.reference_point

    def run(self):
        """
        Evolve the islands until any of the conditions to stop is reached.

        The reasons are the same as in Population. It is diversity if no island can
        continue and the exchange does not give them any new individual.
        """
        self.stop_reason = None
        self._is_cancelled = False
        self._stagnant_generations = 0
        start = monotonic()
        previous_time = self._elapsed_time
        time_limit = self.config.time_limit
        deadline = None if time_limit is None else time() + time_limit

        workers = min(self.config.workers, len(self.populations))
        log.info("Start %d islands in %d processes", len(self.populations), workers)
        executor = None
        if workers > 1:
            executor = ProcessPoolExecutor(
                workers, initializer=_start_worker, initargs=(self.evaluator,)
            )
        try:
            while self.stop_reason is None:
                generations = min(self.interval, self.max_generations - self.generation)
                self._evolve(executor, generations, deadline)
                self.generation += generations
                self._elapsed_time = previous_time + monotonic() - start
                self._update_best()
                self._record()
                self._update_stagnation(generations)
                if self.config.on_generation is not None:
                    self.config.on_generation(self)
                self.stop_reason = self._get_stop_reason(deadline)
                if self.stop_reason is None and self._migrate() == 0:
                    if all(i.stop_reason == "diversity" for i in self.populations):
                        self.stop_reason = "diversity"
        finally:
            if executor is not None:
                executor.shutdown(cancel_futures=True)
        log.info("Stopped by %s", self.stop_reason)

    def cancel(self):
        """
        Stop the algorithm after the current interval.

        It can be called from the function on_generation or from another thread. It only
        affects the current run.
        """
        self._is_cancelled = True

    def continue_running(self, generations: int):
        """
        Continue for additional generations.

        :param generations: Number of additional generations of each island
        :type generations: int
        """
        self.max_generations += generations
        self.run()

    def _evolve(
        self,
        executor: Optional[ProcessPoolExecutor],
        generations: int,
        deadline: Optional[float],
    ):
        """
        Evolve all the islands separately.

        :param executor: Processes to use, or None to use the current one
        :type executor: ProcessPoolExecutor, optional
        :param generations: Number of generations
        :type generations: int
        :param deadline: Time at which they have to stop, in seconds since the epoch
        :type deadline: float, optional
        """
        shares = self._share_evaluations()
        if executor is None:
            for population, share in zip(self.populations, shares):
                _evolve_island(population, generations, deadline, share)
            return

        futures = []
        for population, solutions, share in zip(
            self.populations, self._solutions, shares
        ):
            saved = None
            if len(population.population) > 0:
                state, arrays = population._get_state()
                saved = {**state, "history": []}, arrays
            futures.append(
                executor.submit(
                    _evolve_in_worker,
                    population.config,
                    solutions,
                    saved,
                    generations,
                    deadline,
                    share,
                )
            )
        for population, future in zip(self.populations, futures):
            state, arrays = future.result()
            state["history"] = population.history + state["history"]
            population._restore(state, arrays)

    def _count_evaluations(self) -> int:
        """
        Get the number of solutions evaluated by all the islands.

        :return: Number of solutions since the beginning
        :rtype: int
        """
        return sum(island._count_evaluations for island in self.populations)

    def _share_evaluations(self) -> list:
        """
        Distribute among the islands the evaluations that are left.

        :return: Maximum number for each island, None if there is no limit
        :rtype: list
        """
        number = len(self.populations)
        limit = self.config.max_evaluations
        if limit is None:
            return [None] * number
        share, rest = divmod(max(0, limit - self._count_evaluations()), number)
        return [share + (position < rest) for position in range(number)]

    def _is_target_reached(self) -> bool:
        """
        Check if any island has reached the target fitness.

        :return: True if there is a target and it is reached
        :rtype: bool
        """
        return any(island._is_target_reached() for island in self.populations)

    def _update_best(self):
        """
        Update the best individual of all the islands.
        """
        if self.config.is_multiobjective:
            return
        judge = self.populations[0]
        best = min(
            (island.best for island in self.populations), key=judge._get_comparison_key
        )
        if self.best is None or judge._is_better(best, self.best):
            self.best = best

    def _update_stagnation(self, generations: int):
        """
        Count the generations in a row without improvements.

        :param generations: Number of generations since the last time
        :type generations: int
        """
        if self.config.is_multiobjective:
            is_better = self._hypervolume.is_better(
                self.history[-1]["hypervolume"],
                min(
                    individual.violation
                    for island in self.populations
                    for individual in island._get_evaluated(island.population)
                ),
            )
        else:
            is_better = self.best is not self._previous_best
            self._previous_best = self.best
        self._stagnant_generations = (
            0 if is_better else self._stagnant_generations + generations
        )

    def _get_stop_reason(self, deadline: Optional[float]) -> Optional[str]:
        """
        Check the conditions to stop that do not depend on the exchange.

        :param deadline: Time at which it has to stop, in seconds since the epoch
        :type deadline: float, optional
        :return: Name of the condition, or None if it has to continue
        :rtype: Optional[str]
        """
        if self._is_cancelled:
            return "cancelled"
        if self._is_target_reached():
            return "target_fitness"
        limit = self.config.max_evaluations
        if limit is not None and self._count_evaluations() >= limit:
            return "max_evaluations"
        if deadline is not None and time() >= deadline:
            return "time_limit"
        if self.generation >= self.max_generations:
            return "max_generations"
        limit = self.config.max_stagnation
        if limit is not None and self._stagnant_generations >= limit:
            return "stagnation"
        return None

    def _migrate(self) -> int:
        """
        Copy the best individuals of each island to the next one.

        They replace the worst ones. Those with the same genes as an individual of the
        new island are not copied.

        :return: Number of individuals copied
        :rtype: int
        """
        travellers = [
            island.population[island._best_first(island.population)[: self.migrants]]
            for island in self.populations
        ]
        copied = 0
        for origin, island in enumerate(self.populations, start=-1):
            known = {ind.genes.tobytes() for ind in island.population}
            new = [i for i in travellers[origin] if i.genes.tobytes() not in known]
            worst_first = island._best_first(island.population)[::-1]
            for position, traveller in zip(worst_first, new):
                island.population[position] = self._settle(traveller, island)
            copied += len(new)
        return copied

    @staticmethod
    def _settle(traveller: Individual, island: Population) -> Individual:
        """
        Copy an individual to another island.

        :param traveller: Individual to copy
        :type traveller: Individual
        :param island: Island that receives it
        :type island: Population
        :return: The copy, with the next index of the island and no parents
        :rtype: Individual
        """
        island._count_individuals += 1
        settled = Individual(
            genes=traveller.genes.copy(),
            idx=island._count_individuals,
            config=island.config,
        )
        settled.fitness = traveller.fitness
        settled.violation = traveller.violation
        settled.data = traveller.data
        return settled

    def _record(self):
        """
        Add the state of the islands to the history, and log it if it is configured.
        """
        if self.config.is_multiobjective:
            best = None
        else:
            best = float(self.best.fitness) if self.best.is_feasible else None
        record = {
            "generation": self.generation,
            "evaluations": self._count_evaluations(),
            "elapsed_time": self._elapsed_time,
            "best_fitness": best,
        }
        if self.config.is_multiobjective:
            self._hypervolume.join_reference_points(
                island.reference_point for island in self.populations
            )
            record["hypervolume"] = self._hypervolume.measure(self.pareto_front, [])
        self.history.append(record)
        if self.config.log_interval is not None:
            name = "hypervolume" if self.config.is_multiobjective else "best_fitness"
            log.info(
                "Generation %d: %d evaluations, %.1f s, %s %s",
                self.generation,
                record["evaluations"],
                self._elapsed_time,
                name.replace("_", " "),
                record[name],
            )
