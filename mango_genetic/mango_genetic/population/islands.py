import logging
from concurrent.futures import ProcessPoolExecutor
from os import PathLike
from time import monotonic, time
from typing import Callable, Iterable, List, Optional, Sequence, Union

import numpy as np

from mango_genetic.config import GeneticConfig
from mango_genetic.individual import Individual
from mango_genetic.population.base_population import Population
from mango_genetic.problem import Problem
from mango_genetic.shared.backup import read_backup, write_backup
from mango_genetic.shared.pareto import HypervolumeTracker
from mango_genetic.shared.worker_pool import can_start_processes

log = logging.getLogger(__name__)

DEFAULT_NUMBER = 4
CHANGEABLE_PARAMETERS = (
    "crossover",
    "mutation",
    "selection",
    "replacement",
    "population_size",
    "offspring_size",
    "avoid_duplicates",
    "cache_size",
    "local_search",
)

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
    return population._get_state(is_packed=True)


class Islands:
    """
    Several populations that evolve separately and exchange some individuals.

    Each population is an island. After every interval generations, the best individuals
    of each island are copied to the next one, where they replace the worst ones. As the
    islands are almost independent, each one can explore a different area, so it is
    harder that all of them converge to the same local optimum.

    By default all the islands have the same configuration, except the seed, which is
    calculated from the one of the configuration. With changes, each island can have
    other operators or another size. These parameters have a different meaning:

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
    - backup: the state of all the islands is saved in one file, after the first exchange
      when the generations of its interval have passed, and at the end

    :param config: Configuration of each island
    :type config: GeneticConfig
    :param evaluator: Function or class for evaluating individual fitness
    :type evaluator: Union[callable, Problem]
    :param number: Number of islands. By default there is one for each element of
        changes, or 4 without them
    :type number: int, optional
    :param interval: Number of generations between two exchanges
    :type interval: int
    :param migrants: Number of individuals that each island sends to the next one
    :type migrants: int
    :param initial_solutions: Genes of known solutions, which are distributed among the
        islands
    :type initial_solutions: Iterable[numpy.ndarray], optional
    :param changes: Parameters of the configuration that are different in each island,
        with one dictionary for each of them. They can be the operators (crossover,
        mutation, selection, replacement and local_search), population_size,
        offspring_size, avoid_duplicates and cache_size
    :type changes: Sequence[dict], optional
    :raises ValueError: If any parameter is not valid

    After running, ``best`` has the best individual, ``pareto_front`` the solutions if
    there are several objectives, ``populations`` the islands and ``stop_reason`` why
    the algorithm stopped. ``history`` has a dictionary for each exchange, with the
    generation, the evaluations and failures of all the islands, the elapsed_time and the
    best_fitness. With several objectives it also has the hypervolume of the solutions of
    all the islands. The history of each island is in its population.

    Example:
        >>> islands = Islands(config, evaluator, number=4, interval=10)
        >>> islands.run()
        >>> islands.best.fitness

        >>> changes = [{"crossover": "sbx"}, {"crossover": "blend"}]
        >>> islands = Islands(config, evaluator, changes=changes)
    """

    def __init__(
        self,
        config: GeneticConfig,
        evaluator: Union[Callable, Problem],
        number: Optional[int] = None,
        interval: int = 10,
        migrants: int = 1,
        initial_solutions: Optional[Iterable[np.ndarray]] = None,
        changes: Optional[Sequence[dict]] = None,
    ):
        if number is None:
            number = DEFAULT_NUMBER if changes is None else len(changes)
        if changes is None:
            changes = [{}] * number
        if len(changes) != number:
            raise ValueError(
                f"There are changes for {len(changes)} islands, but there are {number}"
            )
        if number < 2:
            raise ValueError(f"number should be at least 2, but it is {number}")
        if interval < 1:
            raise ValueError(f"interval should be at least 1, but it is {interval}")
        if config.max_evaluations is not None and config.max_evaluations < number:
            raise ValueError(
                f"max_evaluations should be at least the number of islands ({number}), "
                f"but it is {config.max_evaluations}"
            )
        configs = [
            self._get_island_config(config, seed, island_changes)
            for seed, island_changes in zip(self._get_seeds(config, number), changes)
        ]
        if config.algorithm != "genetic":
            raise ValueError(f"{config.algorithm.type} can not be used with islands")
        if config.evaluation_timeout is not None:
            raise ValueError("evaluation_timeout can not be used with islands")
        smallest = min(island_config.population_size for island_config in configs)
        if not 1 <= migrants <= smallest // 2:
            raise ValueError(
                f"migrants should be between 1 and half of population_size "
                f"({smallest // 2}), but it is {migrants}"
            )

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
        self._is_resumed = False
        self._is_exchange_pending = False
        self._saved_generation = 0
        self._hypervolume = HypervolumeTracker(config) if config.uses_pareto else None

        self._solutions = self._distribute(
            [] if initial_solutions is None else initial_solutions,
            [island_config.population_size for island_config in configs],
        )
        self.populations = [
            Population(island_config, evaluator, island_solutions)
            for island_config, island_solutions in zip(configs, self._solutions)
        ]

    @staticmethod
    def _distribute(solutions: Iterable[np.ndarray], sizes: List[int]) -> list:
        """
        Distribute the initial solutions among the islands, one by one.

        :param solutions: Genes of each solution
        :type solutions: Iterable[numpy.ndarray]
        :param sizes: Maximum number of solutions of each island
        :type sizes: List[int]
        :return: List with the solutions of each island
        :rtype: list
        :raises ValueError: If there are more solutions than individuals
        """
        solutions = list(solutions)
        if len(solutions) > sum(sizes):
            raise ValueError(
                f"There are {len(solutions)} initial solutions, but the islands only "
                f"have {sum(sizes)} individuals"
            )
        places = sorted(
            (position, island)
            for island, size in enumerate(sizes)
            for position in range(size)
        )
        distributed = [[] for _ in sizes]
        for solution, (_, island) in zip(solutions, places):
            distributed[island].append(solution)
        return distributed

    @staticmethod
    def _get_seeds(config: GeneticConfig, number: int) -> List[int]:
        """
        Get a different seed for each island.

        :param config: Configuration of all the islands
        :type config: GeneticConfig
        :param number: Number of islands
        :type number: int
        :return: Seeds calculated from the one of the configuration, or random ones if
            it does not have any
        :rtype: List[int]
        """
        seed = config.seed
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        return np.random.SeedSequence(seed).generate_state(number).tolist()

    @staticmethod
    def _get_island_config(
        config: GeneticConfig, seed: int, changes: dict
    ) -> GeneticConfig:
        """
        Get the configuration of one island.

        The parameters that are controlled for all the islands together are removed.

        :param config: Configuration of all the islands
        :type config: GeneticConfig
        :param seed: Seed of the island
        :type seed: int
        :param changes: Parameters that are different in this island
        :type changes: dict
        :return: The configuration
        :rtype: GeneticConfig
        :raises ValueError: If any parameter has to be the same in all the islands, or
            it is not valid
        """
        shared = sorted(set(changes) - set(CHANGEABLE_PARAMETERS))
        if shared:
            raise ValueError(
                f"{', '.join(shared)} can not be different in each island. The "
                f"parameters that can are: {', '.join(CHANGEABLE_PARAMETERS)}"
            )
        if changes:
            params = {name: getattr(config, name) for name in config.model_fields_set}
            config = GeneticConfig(**{**params, **changes})
        return config.model_copy(
            update={
                "seed": seed,
                "workers": 1,
                "time_limit": None,
                "max_stagnation": None,
                "max_evaluations": None,
                "on_generation": None,
                "log_interval": None,
                "backup": None,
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
        if not self._is_resumed:
            self._stagnant_generations = 0
        self._is_resumed = False
        start = monotonic()
        previous_time = self._elapsed_time
        time_limit = self.config.time_limit
        deadline = None if time_limit is None else time() + time_limit

        workers = min(self.config.workers, len(self.populations))
        if workers > 1 and not can_start_processes():
            log.warning(
                "The islands evolve in the current process, because it is daemonic and "
                "can not start others. workers is ignored"
            )
            workers = 1
        log.info("Start %d islands in %d processes", len(self.populations), workers)
        executor = None
        if workers > 1:
            executor = ProcessPoolExecutor(
                workers, initializer=_start_worker, initargs=(self.evaluator,)
            )
        try:
            while self.stop_reason is None:
                if not self._is_exchange_pending:
                    generations = min(
                        self.interval, self.max_generations - self.generation
                    )
                    self._evolve(executor, generations, deadline)
                    self.generation += generations
                    self._elapsed_time = previous_time + monotonic() - start
                    self._update_best()
                    self._record()
                    self._update_stagnation(generations)
                    self._is_exchange_pending = True
                    if self.config.on_generation is not None:
                        self.config.on_generation(self)
                self._is_exchange_pending = False
                self.stop_reason = self._get_stop_reason(deadline)
                if self.stop_reason is None and self._migrate() == 0:
                    if all(i.stop_reason == "diversity" for i in self.populations):
                        self.stop_reason = "diversity"
                self._save_backup()
        finally:
            if executor is not None:
                executor.shutdown(cancel_futures=True)
        log.info("Stopped by %s", self.stop_reason)

    def _save_backup(self):
        """
        Save the state if the configuration has a backup and it is its turn.
        """
        backup = self.config.backup
        if backup is None:
            return
        generations = self.generation - self._saved_generation
        if self.stop_reason is not None or generations >= backup.interval:
            self.save(backup.path)
            self._saved_generation = self.generation

    def save(self, path: Union[str, PathLike]):
        """
        Save the state of all the islands to a file, to continue later with load.

        The file does not have the configuration, the changes nor the evaluator.

        :param path: Path to the file. If it exists, it is replaced
        :type path: Union[str, PathLike]
        :raises ValueError: If the algorithm has not been run yet
        """
        if self.generation == 0 and not self.history:
            raise ValueError("The algorithm has to be run before saving its state")
        states, arrays = [], {}
        for position, island in enumerate(self.populations):
            state, island_arrays = island._get_state()
            states.append(state)
            for name, values in island_arrays.items():
                arrays[f"{position}-{name}"] = values
        best_island = None
        if self.best is not None:
            best_genes = [island.best.genes.tobytes() for island in self.populations]
            best_island = best_genes.index(self.best.genes.tobytes())
        state = {
            "islands": states,
            "interval": self.interval,
            "migrants": self.migrants,
            "generation": self.generation,
            "stop_reason": self.stop_reason,
            "is_exchange_pending": self._is_exchange_pending,
            "history": self.history,
            "elapsed_time": self._elapsed_time,
            "stagnant_generations": self._stagnant_generations,
            "hypervolume": self._hypervolume and self._hypervolume.get_state(),
            "best_island": best_island,
        }
        write_backup(path, state, arrays)

    @classmethod
    def load(
        cls,
        path: Union[str, PathLike],
        config: GeneticConfig,
        evaluator: Union[Callable, Problem],
        interval: Optional[int] = None,
        migrants: Optional[int] = None,
        changes: Optional[Sequence[dict]] = None,
    ) -> "Islands":
        """
        Create the islands from a file, to continue from the state saved in it.

        If the configuration and the changes are the same and there is a seed, the
        result is the same as without the interruption. The number of islands, the
        objective, the encoding and the size of each population can not change, but the
        other parameters can.

        :param path: Path to the file, written by save or by the backup of the
            configuration
        :type path: Union[str, PathLike]
        :param config: Configuration of the algorithm
        :type config: GeneticConfig
        :param evaluator: Function or class for evaluating individual fitness
        :type evaluator: Union[callable, Problem]
        :param interval: Number of generations between two exchanges, the one of the
            file by default
        :type interval: int, optional
        :param migrants: Number of individuals that each island sends to the next one,
            the one of the file by default
        :type migrants: int, optional
        :param changes: Parameters of the configuration that are different in each
            island
        :type changes: Sequence[dict], optional
        :return: Islands that continue when run is called
        :rtype: Islands
        :raises FileNotFoundError: If the file does not exist
        :raises ValueError: If the file is not a backup of islands, or the configuration
            is not compatible with it

        Example:
            >>> islands = Islands.load("backup.npz", config, evaluator)
            >>> islands.run()
        """
        state, arrays = read_backup(path)
        if "islands" not in state:
            raise ValueError(
                f"{path} is the backup of only one population. Use Population.load"
            )
        islands = cls(
            config,
            evaluator,
            number=len(state["islands"]),
            interval=state["interval"] if interval is None else interval,
            migrants=state["migrants"] if migrants is None else migrants,
            changes=changes,
        )
        for position, island in enumerate(islands.populations):
            prefix = f"{position}-"
            island._restore(
                state["islands"][position],
                {
                    name.removeprefix(prefix): values
                    for name, values in arrays.items()
                    if name.startswith(prefix)
                },
            )
        islands._restore(state)
        return islands

    def _restore(self, state: dict):
        """
        Set the state that is common to all the islands.

        :param state: Values read from a backup
        :type state: dict
        """
        self.generation = self._saved_generation = state["generation"]
        self.stop_reason = state["stop_reason"]
        self._is_exchange_pending = state["is_exchange_pending"]
        self.history = [
            {
                name: tuple(value) if isinstance(value, list) else value
                for name, value in record.items()
            }
            for record in state["history"]
        ]
        self._elapsed_time = state["elapsed_time"]
        self._stagnant_generations = state["stagnant_generations"]
        if self.config.uses_pareto:
            self._hypervolume.set_state(state["hypervolume"])
        else:
            self.best = self.populations[state["best_island"]].best
            self._previous_best = self.best
        self._is_resumed = self.stop_reason is None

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
                state, arrays = population._get_state(is_packed=True)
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
            history = population.history + state["history"]
            population._restore({**state, "history": []}, arrays)
            population.history = history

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
        if self.config.uses_pareto:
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
        if self.config.uses_pareto:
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
        settled.set_result(traveller.get_result())
        return settled

    def _record(self):
        """
        Add the state of the islands to the history, and log it if it is configured.
        """
        if self.config.uses_pareto:
            best = None
        else:
            best = None
            if self.best.is_feasible:
                best = Population._to_number(self.best.fitness)
        record = {
            "generation": self.generation,
            "evaluations": self._count_evaluations(),
            "failures": sum(island._count_failures for island in self.populations),
            "elapsed_time": self._elapsed_time,
            "best_fitness": best,
        }
        if self.config.uses_pareto:
            self._hypervolume.join_reference_points(
                island.reference_point for island in self.populations
            )
            record["hypervolume"] = self._hypervolume.measure(self.pareto_front, [])
        self.history.append(record)
        if self.config.log_interval is not None:
            name = "hypervolume" if self.config.uses_pareto else "best_fitness"
            log.info(
                "Generation %d: %d evaluations, %.1f s, %s %s",
                self.generation,
                record["evaluations"],
                self._elapsed_time,
                name.replace("_", " "),
                record[name],
            )
