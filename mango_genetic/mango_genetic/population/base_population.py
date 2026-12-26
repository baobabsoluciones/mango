import json
import logging
from collections import Counter
from itertools import repeat
from math import isfinite, isnan, sqrt
from os import PathLike
from time import monotonic
from typing import Iterable, Optional, Union

import numpy as np
from mango_genetic.config import GeneticConfig
from mango_genetic.individual import Individual
from mango_genetic.problem import Problem
from mango_genetic.shared.backup import read_backup, write_backup
from mango_genetic.shared.cache import KEY_SIZE, FitnessCache
from mango_genetic.shared.diversity import get_survivors
from mango_genetic.shared.evaluation import FitnessEvaluator
from mango_genetic.shared.exceptions import GeneticDiversity
from mango_genetic.shared.l_shade import DifferentialEvolution
from mango_genetic.shared.operator_chooser import OperatorChooser
from mango_genetic.shared.pareto import (
    HypervolumeTracker,
    get_crowding_distance,
    get_fronts,
)
from mango_genetic.shared.penalty import Penalty
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.shared.worker_pool import Failure

log = logging.getLogger(__name__)

MAX_GENES_IN_ERRORS = 100
REAL_CROSSOVERS = frozenset(["linear", "flat", "blend", "sbx"])


class Population:
    """
    Main population class for genetic algorithm operations.

    Manages a population of individuals through the complete genetic algorithm lifecycle,
    including initialization, selection, crossover, mutation, and replacement phases.
    Supports various selection methods, crossover operators, and mutation strategies.

    :param config: Configuration object containing genetic algorithm parameters
    :type config: GeneticConfig
    :param evaluator: Function or class for evaluating individual fitness
    :type evaluator: Union[callable, Problem]
    :param initial_solutions: Genes of known solutions to include in the first
        population. The rest of the population is generated randomly
    :type initial_solutions: Iterable[numpy.ndarray], optional

    After running, ``best`` has the best individual found and ``stop_reason`` tells why
    the algorithm stopped: ``max_generations``, ``time_limit``, ``max_evaluations``,
    ``target_fitness``, ``stagnation``, ``diversity`` or ``cancelled``.

    If there are several objectives, the population evolves with NSGA-II.
    Then there is not a single best individual, so ``best`` is None and the solutions
    are in ``pareto_front``. If they have priorities (``several_objectives`` is
    ``priority``) there is a best individual, as with one objective.

    ``history`` has a dictionary with the state of the population after each generation:

    - generation: number of the generation, 0 for the first population
    - evaluations: solutions evaluated since the beginning, without counting the ones
      whose fitness was already known
    - failures: solutions that could not be evaluated since the beginning
    - elapsed_time: seconds of all the runs since the beginning
    - best_fitness: fitness of the best solution found
    - mean_fitness and worst_fitness: fitness of the individuals of the population
    - lowest_violation: lowest violation of the constraints in the population
    - feasible: proportion of individuals that are feasible
    - diversity: proportion of individuals with different genes

    The fitness values only take into account the feasible individuals, and they are None
    if there are not any. With several objectives they are tuples with one value for each
    objective. Without priorities, the best one is the best in the population, and there
    are two more values:

    - front_size: number of different solutions in the Pareto front
    - hypervolume: size of the space dominated by the feasible solutions of the front, up
      to ``reference_point``. The higher the better. It is None until there is a
      feasible solution. With more than three objectives it takes long to calculate, so
      it is None unless ``max_stagnation`` or ``reference_point`` are set

    If ``on_error`` is ``discard``, the solutions that can not be evaluated are infeasible
    with an infinite violation, so they are worse than any other, and
    ``last_failure`` has the genes and the error of the last one.

    If the constraints have names there is also violated, a dictionary with the proportion
    of individuals that violate each of them.

    With the crossover or the mutation ``auto`` there is also crossover_shares or
    mutation_shares, with the probability of choosing each operator.
    """

    def __init__(
        self,
        config,
        evaluator,
        initial_solutions: Optional[Iterable[np.ndarray]] = None,
    ):
        # General configuration
        self.config = config
        self._cache = FitnessCache(config.cache_size)
        self.evaluator = evaluator
        self.generation = 1
        self.max_generations = config.max_generations
        self.population_size = config.population_size
        self._optimization_objective = config.objective
        self._uses_pareto = config.uses_pareto
        self._has_several_values = config.is_multiobjective
        self._is_started = False
        self._is_resumed = False
        self.history = []
        self._count_evaluations = 0
        self._count_failures = 0
        self._failures_in_a_row = 0
        self.last_failure = None
        self._elapsed_time = 0.0
        self._start_time = None
        self._deadline = None
        self._is_cancelled = False
        self.population = np.array([], dtype=Individual)
        self.selection_probs = []
        self._cumulative_probs = None
        self._cumulative_source = None
        self.offspring = np.array([], dtype=Individual)
        self.best = None
        self._count_individuals = 0
        self._gene_length = config.encoding.length
        self._encoding = config.encoding.type

        # run control params
        self._random = RandomSource(config.seed)
        self._stagnant_generations = 0
        self._hypervolume = HypervolumeTracker(config) if config.uses_pareto else None
        self.stop_reason = None
        self._fitness_evaluator = None

        # operators params
        self._selection = config.selection
        self._crossover = config.crossover
        self._offspring_size = config.number_of_children
        self._mutation = config.mutation
        self._mutation_rate = self._get_mutation_rate()
        self._coefficient_variation = None
        self._choosers = {
            name: OperatorChooser(operator.operators)
            for name, operator in [
                ("crossover", self._crossover),
                ("mutation", self._mutation),
            ]
            if operator is not None and operator.type == "auto"
        }
        self._differential_evolution = (
            None
            if config.algorithm == "genetic"
            else DifferentialEvolution(config.algorithm, self._gene_length)
        )
        self._penalty = (
            None
            if config.constraints == "feasible-first"
            else Penalty(config.constraints)
        )
        self._local_search = config.local_search
        self._replacement_type = getattr(config.replacement, "type", config.replacement)
        self._avoid_duplicates = config.avoid_duplicates

        self._initial_solutions = self._check_initial_solutions(
            [] if initial_solutions is None else initial_solutions
        )

    def _get_mutation_rate(self) -> float:
        """
        Get the initial mutation rate.

        :return: The rate of the configuration, or the one calculated from the number of
            genes, as proposed by De Jong (1975), or also from the size of the
            population, as proposed by Schaffer (1989)
        :rtype: float
        """
        if self._mutation is None:
            return 0.0
        rate = self._mutation.rate
        if rate == "gene-based":
            return 1 / self._gene_length
        if rate == "population-based":
            return 1 / (
                pow(self.population_size, 0.9318) * pow(self._gene_length, 0.4535)
            )
        return rate

    # -------------------
    # Property methods
    # -------------------
    @property
    def pareto_front(self) -> np.ndarray:
        """
        Get the individuals of the population that are not dominated by any other.

        There is only one individual for each different set of genes, and they are
        sorted by their fitness. If no feasible solution was found, they are infeasible.

        :return: Array of individuals, empty if the population is not evaluated
        :rtype: numpy.ndarray
        """
        return self._get_front(self.population)

    @property
    def reference_point(self) -> Optional[tuple]:
        """
        Get the point from which the hypervolume is measured.

        It is the one of the configuration. If it is not set, it is calculated from the
        first population with feasible solutions, and it does not change afterwards.

        :return: Value of each objective, or None if there is only one objective or
            there are no feasible solutions yet
        :rtype: Optional[tuple]
        """
        return self._hypervolume and self._hypervolume.reference_point

    def _get_front(self, population: np.ndarray) -> np.ndarray:
        """
        Get the individuals of an array that are not dominated by any other.

        :param population: Array of individuals. Those without fitness are ignored
        :type population: numpy.ndarray
        :return: Different individuals, sorted by their fitness
        :rtype: numpy.ndarray
        """
        population = self._get_evaluated(population)
        if len(population) == 0:
            return population
        fronts = get_fronts(*self._get_objectives(population))
        different = {ind.genes.tobytes(): ind for ind in population[fronts == 0]}
        front = sorted(different.values(), key=self.extract_fitness)
        return np.array(front, dtype=Individual)

    @property
    def config(self):
        """
        Get the configuration object for the genetic algorithm.

        Returns the configuration object containing all genetic algorithm parameters
        such as population size, encoding type, selection method, etc.

        :return: Configuration object with genetic algorithm parameters
        :rtype: GeneticConfig
        """
        return self._config

    @config.setter
    def config(self, value: GeneticConfig):
        """
        Set the configuration object for the genetic algorithm.

        :param value: New configuration object
        :type value: GeneticConfig
        """
        self._config = value

    @property
    def evaluator(self):
        """
        Get the fitness evaluation function or class.

        Returns the function or class responsible for evaluating the fitness
        of individuals in the population.

        :return: Evaluator function or Problem class instance
        :rtype: Union[callable, Problem]
        """
        return self._evaluator

    @evaluator.setter
    def evaluator(self, value: Union[callable, Problem]):
        """
        Set the fitness evaluation function or class.

        The fitness of the solutions evaluated with the previous one is forgotten,
        except the one of the individuals of the population.

        :param value: New evaluator function or Problem class instance
        :type value: Union[callable, Problem]
        """
        self._evaluator = value
        self._cache.clear()

    def run(self):
        """
        Run the complete genetic algorithm evolution process.

        Executes the genetic algorithm for the specified number of generations,
        performing selection, crossover, mutation, and replacement operations
        in each generation. The algorithm can stop earlier because of the time
        limit, the number of evaluations, the target fitness, stagnation, low genetic
        diversity or a call to cancel. The reason is stored in stop_reason and the best
        individual found in best.

        The time limit is checked before each evaluation, but the ones that have started
        are not interrupted. If it is reached in the middle of a generation, or the
        maximum number of evaluations, the children that are not evaluated are
        discarded. If it is in the first population, some of its individuals do not have
        fitness, and they are evaluated if the algorithm continues later.

        If the configuration has more than one worker, the processes that calculate
        the fitness are open during the whole run.
        """
        log.info(
            "Start in generation %d of %d, with %d individuals",
            self.generation,
            self.max_generations,
            self.population_size,
        )
        self._advance()
        if self.config.backup is not None:
            self.save(self.config.backup.path)
        state = self._describe(self.history[-1]) if self.history else ""
        log.info("Stopped by %s. %s", self.stop_reason, state)

    def _advance(self):
        """
        Evolve the population until it has to stop, measuring the time.
        """
        with self._create_evaluator(self.config.workers) as fitness_evaluator:
            self._fitness_evaluator = fitness_evaluator
            self._start_time = monotonic()
            if self.config.time_limit is not None:
                self._deadline = self._start_time + self.config.time_limit
            try:
                self._evolve()
            except Exception:
                self.offspring = np.array([], dtype=Individual)
                raise
            finally:
                self._fitness_evaluator = None
                self._elapsed_time = self._get_elapsed_time()
                self._start_time = None
                self._deadline = None

    def _create_evaluator(self, workers: int = 1) -> FitnessEvaluator:
        """
        Create the object that evaluates and improves the solutions.

        :param workers: Number of processes
        :type workers: int
        :return: The evaluator
        :rtype: FitnessEvaluator
        """
        local_search = self._local_search and self._local_search.function
        return FitnessEvaluator(
            self.evaluator,
            workers,
            local_search,
            timeout=self.config.evaluation_timeout,
            fail_fast=self.config.on_error == "raise",
        )

    def _evolve(self):
        """
        Create the first population, if needed, and evolve it until it has to stop.
        """
        self.stop_reason = None
        self._is_cancelled = False
        if not self._is_resumed:
            self._stagnant_generations = 0
        self._is_resumed = False

        if len(self.population) == 0:
            self.init_population()
            self._repair(self.population)
        if not self._is_started:
            self.update_population()
            if len(self._get_evaluated(self.population)) < len(self.population):
                self.update_best()
                self.stop_reason = self._get_interruption()
                return
            self._improve(self.population)
            self.update_best()
            if not self._has_several_values:
                self._coefficient_variation = self._calculate_coefficient_variation()
            self._is_started = True
            self._record_generation(0)
            self._update_stagnation(None)
            self._notify()
            self._save_backup(0)

        while True:
            self.stop_reason = self._get_limit()
            if self.stop_reason is not None:
                return

            try:
                self._create_offspring()
            except GeneticDiversity:
                self.offspring = np.array([], dtype=Individual)
                self.stop_reason = "diversity"
                return

            self._repair(self.offspring)
            self.update_population()
            self._learn_operators()
            evaluated = self._get_evaluated(self.offspring)
            is_interrupted = len(evaluated) < len(self.offspring)
            self.offspring = evaluated
            if (
                self._local_search
                and self.generation % self._local_search.interval == 0
            ):
                self._improve(self.offspring)
            previous_best = self.best
            self.update_best()
            if is_interrupted and self._replacement_type == "only-offspring":
                self.offspring = np.array([], dtype=Individual)
            else:
                self.replace()
            self._record_generation(self.generation)
            self._update_stagnation(previous_best)
            self.generation += 1
            self._notify()

            if is_interrupted:
                self.stop_reason = self._get_limit()
                return
            if self.stop():
                return
            self._save_backup(self.generation - 1)

    def _create_offspring(self):
        """
        Create the children of a generation, which are not evaluated.
        """
        if self._differential_evolution is not None:
            self._create_differential_offspring()
            return
        self.selection()
        self.crossover()
        self.mutate()

    def _update_stagnation(self, previous_best: Optional[Individual]):
        """
        Count the generations in a row without improvements.

        :param previous_best: Best individual before the last generation
        :type previous_best: Individual, optional
        """
        if self._uses_pareto:
            record = self.history[-1]
            is_better = self._hypervolume.is_better(
                record["hypervolume"], record["lowest_violation"]
            )
        else:
            is_better = self.best is not previous_best
        self._stagnant_generations = 0 if is_better else self._stagnant_generations + 1

    def _notify(self):
        """
        Call the function of the configuration after a generation, if there is one.
        """
        if self.config.on_generation is not None:
            self.config.on_generation(self)

    def cancel(self):
        """
        Stop the algorithm after the current generation.

        It can be called from the function on_generation or from another thread. It only
        affects the current run.

        Example:
            >>> def show_progress(population):
            ...     print(population.history[-1]["best_fitness"])
            ...     if window.is_closed:
            ...         population.cancel()
        """
        self._is_cancelled = True

    def _get_limit(self) -> Optional[str]:
        """
        Check the conditions that do not allow to start another generation.

        :return: Name of the condition, or None if the algorithm can continue
        :rtype: Optional[str]
        """
        if self._is_cancelled:
            return "cancelled"
        if self._is_target_reached():
            return "target_fitness"
        if self.generation > self.max_generations:
            return "max_generations"
        return self._get_interruption()

    def _get_interruption(self) -> Optional[str]:
        """
        Check the conditions that do not allow to evaluate more solutions.

        :return: Name of the condition, or None if more solutions can be evaluated
        :rtype: Optional[str]
        """
        if self._get_remaining_evaluations() == 0:
            return "max_evaluations"
        if self._is_out_of_time():
            return "time_limit"
        return None

    def _get_remaining_evaluations(self) -> Optional[int]:
        """
        Get the number of solutions that can still be evaluated.

        :return: The number, or None if there is no limit
        :rtype: Optional[int]
        """
        limit = self.config.max_evaluations
        return None if limit is None else max(0, limit - self._count_evaluations)

    def _is_target_reached(self) -> bool:
        """
        Check if the best solution is as good as the target fitness.

        :return: True if there is a target, and the best solution is feasible and equal
            or better
        :rtype: bool
        """
        target = self.config.target_fitness
        if target is None or self.best is None or not self.best.is_feasible:
            return False
        if self._optimization_objective == "max":
            return bool(self.best.fitness >= target)
        return bool(self.best.fitness <= target)

    def _is_out_of_time(self) -> bool:
        """
        Check if the time limit of the current run is reached.

        :return: True if there is a limit and it is reached
        :rtype: bool
        """
        return self._deadline is not None and monotonic() >= self._deadline

    @staticmethod
    def _get_evaluated(population: np.ndarray) -> np.ndarray:
        """
        Get the individuals that have a fitness value.

        :param population: Array of individuals
        :type population: numpy.ndarray
        :return: The evaluated ones, in the same order
        :rtype: numpy.ndarray
        """
        return np.array(
            [ind for ind in population if ind.fitness is not None], dtype=Individual
        )

    def _get_elapsed_time(self) -> float:
        """
        Get the time of all the runs, including the current one.

        :return: Time in seconds
        :rtype: float
        """
        if self._start_time is None:
            return self._elapsed_time
        return self._elapsed_time + monotonic() - self._start_time

    # -------------------
    # Backup
    # -------------------
    def _save_backup(self, generation: int):
        """
        Save the state if the configuration has a backup and it is its turn.

        :param generation: Number of the last generation, 0 for the first population
        :type generation: int
        """
        backup = self.config.backup
        if backup is not None and generation % backup.interval == 0:
            self.save(backup.path)

    def save(self, path: Union[str, PathLike]):
        """
        Save the state of the algorithm to a file, to continue later with load.

        The file does not have the configuration nor the evaluator.

        :param path: Path to the file. If it exists, it is replaced
        :type path: Union[str, PathLike]
        :raises ValueError: If the algorithm has not been run yet

        Example:
            >>> population.run()
            >>> population.save("backup.npz")
        """
        if len(self.population) == 0 or self._count_evaluations == 0:
            raise ValueError("The algorithm has to be run before saving its state")
        write_backup(path, *self._get_state())

    def _get_state(self, is_packed: bool = False) -> tuple:
        """
        Get everything that is needed to continue later.

        :param is_packed: If the state is only for another process, so the results of the
            cache are together in some bytes, which is much faster
        :type is_packed: bool
        :return: Values that can be converted to JSON, and arrays of numbers
        :rtype: tuple
        """
        individuals = list(self.population)
        if self.best is not None:
            individuals.append(self.best)
        variation = self._coefficient_variation
        number = len(np.atleast_1d(self._optimization_objective))
        unknown = np.full(number, np.nan) if self._has_several_values else np.nan
        cached = [] if is_packed else self._cache.items()
        state = {
            "is_started": self._is_started,
            "compatibility": self._get_compatibility(),
            "generation": self.generation,
            "evaluations": self._count_evaluations,
            "failures": self._count_failures,
            "individuals": self._count_individuals,
            "elapsed_time": self._get_elapsed_time(),
            "stagnant_generations": self._stagnant_generations,
            "stop_reason": self.stop_reason,
            "mutation_rate": float(self._mutation_rate),
            "coefficient_variation": None if variation is None else float(variation),
            "random": self._random.get_state(),
            "parents": [ind.parents_idx for ind in individuals],
            "operators": {
                name: chooser.get_state() for name, chooser in self._choosers.items()
            },
            "hypervolume": self._hypervolume and self._hypervolume.get_state(),
            "differential_evolution": self._differential_evolution
            and self._differential_evolution.get_state(),
            "penalty": self._penalty and self._penalty.get_state(),
            "history": self.history,
            "data": self._compact([ind.data for ind in individuals]),
            "violations": self._compact([ind.violations for ind in individuals]),
            "cache_data": self._compact([result[2] for _, result in cached]),
            "cache_violations": self._compact([result[3] for _, result in cached]),
        }
        if is_packed:
            state["cache"] = self._cache.pack()
        arrays = {
            "genes": np.array([ind.genes for ind in individuals]),
            "fitness": np.array(
                [unknown if i.fitness is None else i.fitness for i in individuals],
                dtype=float,
            ),
            "is_evaluated": np.array([ind.fitness is not None for ind in individuals]),
            "violation": np.array([ind.violation for ind in individuals], dtype=float),
            "idx": np.array([ind.idx for ind in individuals]),
            "cache_keys": np.array([key for key, _ in cached], dtype=f"V{KEY_SIZE}"),
            "cache_fitness": np.array([result[0] for _, result in cached], dtype=float),
            "cache_violation": np.array(
                [result[1] for _, result in cached], dtype=float
            ),
        }
        return state, arrays

    @staticmethod
    def _compact(data: list) -> Optional[list]:
        """
        Remove the data of the individuals if none of them has any.

        :param data: Data of each individual
        :type data: list
        :return: The same list, or None if there is no data
        :rtype: Optional[list]
        """
        return None if all(value is None for value in data) else data

    @classmethod
    def load(
        cls,
        path: Union[str, PathLike],
        config: GeneticConfig,
        evaluator: Union[callable, Problem],
    ) -> "Population":
        """
        Create a population from a file, to continue from the state saved in it.

        If the configuration is the same and it has a seed, the result is the same as
        without the interruption. The objective, the encoding and the size of the
        population can not change, but the other parameters can.

        :param path: Path to the file, written by save or by the backup of the
            configuration
        :type path: Union[str, PathLike]
        :param config: Configuration of the algorithm
        :type config: GeneticConfig
        :param evaluator: Function or class for evaluating individual fitness
        :type evaluator: Union[callable, Problem]
        :return: Population that continues when run is called
        :rtype: Population
        :raises FileNotFoundError: If the file does not exist
        :raises ValueError: If the file is not a backup, or the configuration is not
            compatible with it

        Example:
            >>> population = Population.load("backup.npz", config, evaluator)
            >>> population.run()
        """
        state, arrays = read_backup(path)
        if "islands" in state:
            raise ValueError(
                f"{path} is the backup of several islands. Use Islands.load"
            )
        population = cls(config, evaluator)
        population._restore(state, arrays)
        return population

    def _get_compatibility(self) -> dict:
        """
        Get the parameters that have to be the same to use a backup.

        :return: Parameters that can be converted to JSON
        :rtype: dict
        """
        params = {
            "objective",
            "several_objectives",
            "encoding",
            "population_size",
        }
        params = self.config.model_dump(mode="json", include=params)
        algorithm = self.config.algorithm
        return {**params, "algorithm": getattr(algorithm, "type", algorithm)}

    def _restore(self, state: dict, arrays: dict):
        """
        Set the state of the algorithm.

        :param state: Values read from a backup
        :type state: dict
        :param arrays: Arrays read from a backup
        :type arrays: dict
        :raises ValueError: If the configuration is not compatible with the backup
        """
        saved = state["compatibility"]
        for name, value in self._get_compatibility().items():
            if json.dumps(value) != json.dumps(saved[name]):
                raise ValueError(
                    f"The backup can not be used with this configuration, because its "
                    f"{name} is {saved[name]} instead of {value}"
                )

        individuals = []
        data = state["data"] or [None] * len(state["parents"])
        violations = state["violations"] or [None] * len(state["parents"])
        for i, parents in enumerate(state["parents"]):
            individual = Individual(
                genes=arrays["genes"][i].copy(),
                idx=int(arrays["idx"][i]),
                config=self.config,
            )
            if arrays["is_evaluated"][i]:
                individual.fitness = self._to_fitness(arrays["fitness"][i])
            individual.violation = float(arrays["violation"][i])
            individual.data = data[i]
            individual.violations = violations[i]
            individual.parents_idx = None if parents is None else tuple(parents)
            individuals.append(individual)
        if not self._uses_pareto:
            self.best = individuals.pop()
        self.population = np.array(individuals, dtype=Individual)
        self.population_size = len(self.population)

        self.generation = state["generation"]
        self.stop_reason = state["stop_reason"]
        self.history = [
            {
                name: tuple(value) if isinstance(value, list) else value
                for name, value in record.items()
            }
            for record in state["history"]
        ]
        self._count_evaluations = state["evaluations"]
        self._count_failures = state["failures"]
        self._count_individuals = state["individuals"]
        self._elapsed_time = state["elapsed_time"]
        self._stagnant_generations = state["stagnant_generations"]
        self._coefficient_variation = state["coefficient_variation"]
        if self._differential_evolution is not None:
            self._differential_evolution.set_state(state["differential_evolution"])
        elif self._mutation.adapt_every is not None:
            self._mutation_rate = state["mutation_rate"]
        self._random.set_state(state["random"])
        if self._uses_pareto:
            self._hypervolume.set_state(state["hypervolume"])
        if self._penalty is not None:
            if state["penalty"] is None:
                self._penalty.start(self._get_evaluated(self.population))
            else:
                self._penalty.set_state(state["penalty"])
        for name, chooser in self._choosers.items():
            chooser.set_state(state["operators"].get(name))
        if "cache" in state:
            self._cache.unpack(state["cache"])
        cached = zip(
            arrays["cache_keys"],
            arrays["cache_fitness"],
            arrays["cache_violation"],
            state["cache_data"] or repeat(None),
            state["cache_violations"] or repeat(None),
        )
        for key, fitness, violation, *others in cached:
            self._cache.add(
                key.tobytes(), (self._to_fitness(fitness), float(violation), *others)
            )
        self._is_started = state["is_started"]
        self._is_resumed = self.stop_reason is None

    @staticmethod
    def _to_number(fitness: Union[float, tuple]) -> Union[float, tuple]:
        """
        Convert the fitness to the types of Python, to use it in the history.

        :param fitness: Fitness of an individual
        :type fitness: Union[float, tuple]
        :return: Number, or tuple of numbers
        :rtype: Union[float, tuple]
        """
        if isinstance(fitness, tuple):
            return tuple(float(value) for value in fitness)
        return float(fitness)

    def _to_fitness(self, values: np.ndarray) -> Union[float, tuple]:
        """
        Convert the fitness read from a backup to the type used by the individuals.

        :param values: Number, or array with one value for each objective
        :type values: numpy.ndarray
        :return: The fitness
        :rtype: Union[float, tuple]
        """
        return tuple(values.tolist()) if self._has_several_values else float(values)

    def _record_generation(self, generation: int):
        """
        Add the state of the population to the history, and log it if it is configured.

        :param generation: Number of the generation, 0 for the first population
        :type generation: int
        """
        feasible = [ind.fitness for ind in self.population if ind.is_feasible]
        best, mean, worst = self._summarize_fitness(feasible)
        if not self._uses_pareto:
            best = self._to_number(self.best.fitness) if self.best.is_feasible else None

        size = len(self.population)
        record = {
            "generation": generation,
            "evaluations": self._count_evaluations,
            "failures": self._count_failures,
            "elapsed_time": self._get_elapsed_time(),
            "best_fitness": best,
            "mean_fitness": mean,
            "worst_fitness": worst,
            "lowest_violation": min(ind.violation for ind in self.population),
            "feasible": len(feasible) / size,
            "diversity": len({hash(ind) for ind in self.population}) / size,
        }
        if self._uses_pareto:
            front = self.pareto_front
            record["front_size"] = len(front)
            record["hypervolume"] = self._hypervolume.measure(front, feasible)
        violated = self._count_violated()
        if violated:
            record["violated"] = {name: n / size for name, n in violated.items()}
        if self._penalty is not None:
            record["penalty"] = self._penalty.weight
        if self._differential_evolution is not None:
            record["population_size"] = size
        for name, chooser in self._choosers.items():
            record[f"{name}_shares"] = chooser.shares
        self.history.append(record)

        log_interval = self.config.log_interval
        if log_interval is not None and generation % log_interval == 0:
            log.info(self._describe(record))

    def _count_violated(self) -> dict:
        """
        Count how many individuals violate each constraint, if they have names.

        :return: Dictionary with the name of each constraint and the number, empty if
            the constraints do not have names
        :rtype: dict
        """
        violated = Counter()
        for ind in self.population:
            for name, value in (ind.violations or {}).items():
                violated[name] += value > 0
        return dict(violated)

    def _summarize_fitness(self, fitness_values: list) -> tuple:
        """
        Get the best, the mean and the worst of several fitness values.

        :param fitness_values: Fitness of each individual
        :type fitness_values: list
        :return: The three values, which are tuples if there are several objectives, or
            None if there are no individuals
        :rtype: tuple
        """
        if not fitness_values:
            return None, None, None

        values = np.array(fitness_values, dtype=float).reshape(len(fitness_values), -1)
        maximized = np.atleast_1d(self._optimization_objective) == "max"
        lowest, highest = values.min(axis=0), values.max(axis=0)
        summary = (
            np.where(maximized, highest, lowest),
            values.mean(axis=0),
            np.where(maximized, lowest, highest),
        )
        if self._has_several_values:
            return tuple(tuple(value.tolist()) for value in summary)
        return tuple(value.item() for value in summary)

    @staticmethod
    def _describe(record: dict) -> str:
        """
        Describe an element of the history in one line.

        :param record: Element of the history
        :type record: dict
        :return: Text to log
        :rtype: str
        """
        if record["best_fitness"] is None:
            best = f"no feasible solution, violation {record['lowest_violation']:g}"
        else:
            values = np.atleast_1d(record["best_fitness"])
            best = "best fitness " + ", ".join(f"{value:g}" for value in values)
        hypervolume = ""
        if record.get("hypervolume") is not None:
            hypervolume = f"hypervolume {record['hypervolume']:.6g}, "
        failures = f"{record['failures']} failures, " if record["failures"] else ""
        return (
            f"Generation {record['generation']}: {best}, "
            f"diversity {record['diversity']:.0%}, {hypervolume}"
            f"{record['evaluations']} evaluations, {failures}{record['elapsed_time']:.1f} s"
        )

    def continue_running(self, generations: int):
        """
        Continue running the genetic algorithm for additional generations.

        Extends the maximum generation limit and continues the evolution process
        from where it previously stopped. This method works best when the algorithm
        stopped due to reaching the generation limit rather than low genetic diversity.
        The time limit and the count of generations without improvement start again.

        :param generations: Number of additional generations to run
        :type generations: int
        """
        self.max_generations += generations
        self.run()

    def init_population(self):
        """
        Initialize the population with the initial solutions and random individuals.

        The initial solutions go first and the population is completed up to the
        configured population_size with random individuals, created using the
        Individual.create_random_individual method with the current configuration.
        """
        self.population = np.array(
            [
                Individual(genes=genes.copy(), idx=i + 1, config=self.config)
                for i, genes in enumerate(self._initial_solutions)
            ]
            + [
                Individual.create_random_individual(i + 1, self.config, self._random)
                for i in range(len(self._initial_solutions), self.population_size)
            ],
            dtype=Individual,
        )

        self._count_individuals = len(self.population)

    def _check_initial_solutions(self, solutions: Iterable[np.ndarray]) -> list:
        """
        Check that the initial solutions are valid for the configuration.

        :param solutions: Genes of each solution
        :type solutions: Iterable[numpy.ndarray]
        :return: Genes of each solution as arrays with the type of the encoding
        :rtype: list
        :raises ValueError: If there are more solutions than population_size, or any
            of them has a wrong length, values out of bounds, decimals in an
            encoding that does not allow them, or is not a permutation when the
            encoding is permutation
        """
        solutions = list(solutions)
        if len(solutions) > self.population_size:
            raise ValueError(
                f"There are {len(solutions)} initial solutions, but population_size "
                f"is {self.population_size}"
            )

        min_value, max_value = self.config.encoding.bounds
        for i, genes in enumerate(solutions):
            genes = self._check_genes(f"Initial solution {i}", genes)
            if self._encoding != "permutation":
                is_out = (genes < min_value) | (genes > max_value)
                if is_out.any():
                    raise ValueError(
                        f"Initial solution {i} has genes out of the bounds in the "
                        f"positions {np.flatnonzero(is_out).tolist()}"
                    )
            solutions[i] = genes
        return solutions

    def _check_genes(self, name: str, genes: np.ndarray) -> np.ndarray:
        """
        Check that some genes created outside this class are valid for the encoding.

        The bounds are not checked.

        :param name: Origin of the genes, to use it in the error messages
        :type name: str
        :param genes: Genes to check
        :type genes: numpy.ndarray
        :return: Copy of the genes as an array with the type of the encoding
        :rtype: numpy.ndarray
        :raises ValueError: If there is a wrong number of genes, any of them is not a
            finite number, there are decimals in an encoding that does not allow them,
            or they are not a permutation when the encoding is permutation
        """
        genes = np.array(genes, dtype=float)
        if genes.shape != (self._gene_length,):
            raise ValueError(
                f"{name} has shape {genes.shape}, but it should have "
                f"{self._gene_length} genes"
            )
        if not np.isfinite(genes).all():
            raise ValueError(f"{name} has genes that are not finite numbers")
        if self._encoding == "real":
            return genes
        if self._encoding == "permutation":
            if not np.array_equal(np.sort(genes), np.arange(self._gene_length)):
                raise ValueError(
                    f"{name} is not a permutation of the values from 0 to "
                    f"{self._gene_length - 1}"
                )
        has_decimals = genes != np.round(genes)
        if self._encoding == "mixed":
            has_decimals &= ~self.config.encoding.is_real
        if has_decimals.any():
            raise ValueError(
                f"{name} has decimals, which are not allowed with encoding "
                f"{self._encoding}"
            )
        return genes if self._encoding == "mixed" else genes.astype(int)

    def selection(self):
        """
        Execute the selection phase of the genetic algorithm.

        Creates selection probabilities for each individual based on the configured
        selection method. These probabilities determine how likely each individual
        is to be chosen as a parent during the crossover phase.

        Supported selection methods:
        - Random: Equal probability for all individuals
        - Elitism: Only the best k individuals can be selected
        - Rank: Probability based on individual ranking
        - Order: Probability based on fitness order
        - Roulette: Probability proportional to fitness
        - Tournament: Selection through tournament competition
        - Boltzmann: Temperature-based selection (not implemented)
        """
        if self._selection.type == "random":
            self._random_selection()
        elif self._selection.type == "elitism":
            self._elitism_selection()
        elif self._selection.type == "rank":
            self._rank_selection()
        elif self._selection.type == "order":
            self._order_selection()
        elif self._selection.type == "roulette":
            self._roulette_selection()
        elif self._selection.type == "tournament":
            self._tournament_selection()
        elif self._selection.type == "boltzmann":
            self._boltzmann_selection()
        else:
            raise NotImplementedError("Selection method not implemented")

    def crossover(self):
        """
        Execute the crossover phase of the genetic algorithm.

        Creates offspring individuals by combining genetic information from selected
        parents using the configured crossover method. The crossover operation
        generates new individuals that inherit traits from their parents.

        Supported crossover methods:
        - One-split: Single crossover point
        - Two-split: Two crossover points
        - Mask: Random binary mask selection
        - Linear: Linear combination of parents (real encoding only)
        - Flat: Random values within parent range (real encoding only)
        - Blend: Extended range crossover (real encoding only)
        - Gaussian: Gaussian distribution crossover (real encoding only)
        - SBX: Simulated binary crossover (real encoding only)
        - OX: Order crossover (permutation encoding only)
        - PMX: Partially mapped crossover (permutation encoding only)
        - UOBX: Uniform order-based crossover (permutation encoding only)
        - Edge recombination: Keep the neighbours (permutation encoding only)
        - Auto: The previous four, choosing the best ones (permutation encoding only)

        If the crossover of the configuration is a function, it is used instead.

        With the mixed encoding, the crossovers for real genes are only applied to them.
        The other genes are copied from one of the two parents, chosen at random.
        """
        self.offspring = list(self.offspring)

        if self._crossover.type == "custom":
            self._function_crossover()
        elif self._crossover.type == "one-split":
            self._one_split_crossover()
        elif self._crossover.type == "two-split":
            self._two_split_crossover()
        elif self._crossover.type == "mask":
            self._mask_crossover()
        elif self._crossover.type == "linear":
            self._linear_crossover()
        elif self._crossover.type == "flat":
            self._flat_crossover()
        elif self._crossover.type == "blend":
            self._blend_crossover()
        elif self._crossover.type == "gaussian":
            self._gaussian_crossover()
        elif self._crossover.type == "sbx":
            self._sbx_crossover()
        elif self._crossover.type == "ox":
            self._ox_crossover()
        elif self._crossover.type == "pmx":
            self._pmx_crossover()
        elif self._crossover.type == "uobx":
            self._uobx_crossover()
        elif self._crossover.type == "edge-recombination":
            self._edge_recombination_crossover()
        elif self._crossover.type == "auto":
            self._auto_crossover()
        else:
            raise NotImplementedError("Crossover method not implemented")

        if self._encoding == "mixed" and self._crossover.type in REAL_CROSSOVERS:
            self._inherit_discrete_genes()

        self.offspring = np.array(self.offspring, dtype=Individual)

    def mutate(self):
        """
        Execute the mutation phase of the genetic algorithm.

        Applies mutation to offspring individuals based on the configured mutation
        strategy. The actual mutation implementation is handled by individual
        objects as it depends on the encoding type. For adaptive mutation,
        the mutation rate is updated based on population diversity before
        applying mutations.
        """
        if self._mutation.adapt_every is None:
            self._base_mutation()
        else:
            self._adaptative_mutation()

    def update_population(self):
        """
        Update fitness values for all individuals in the population.

        Ensures that all individuals in both the main population and offspring
        have their fitness values calculated using the configured evaluator.
        """
        individuals = np.concatenate((self.population, self.offspring))
        self._update_fitness(individuals)
        if self._penalty is not None:
            self._penalty.start(self._get_evaluated(individuals))

    def replace(self):
        """
        Execute the replacement phase of the genetic algorithm.

        Determines which individuals from the current population and offspring
        will survive to the next generation based on the configured replacement
        strategy. With avoid_duplicates, the offspring with the same genes as another
        individual are discarded before.

        Supported replacement methods:
        - Random: Random selection from population and offspring
        - Only-offspring: Replace entire population with offspring
        - Elitist: Keep best individuals from combined population
        - Diversity: Keep the individuals that are good or different from the others
        - Elitist-stochastic: Probabilistic selection based on fitness
        """
        if self._differential_evolution is not None:
            self._one_to_one_replacement()
            return
        if self._penalty is not None:
            self._penalty.adapt(self.offspring)
        if self._avoid_duplicates:
            self._discard_duplicates()

        if self._replacement_type == "random":
            self._random_replacement()
        elif self._replacement_type == "only-offspring":
            self._offspring_replacement()
        elif self._replacement_type == "elitist":
            self._elitist_replacement()
        elif self._replacement_type == "diversity":
            self._diversity_replacement()
        elif self._replacement_type == "elitist-stochastic":
            self._elitist_stochastic_replacement()
        else:
            raise NotImplementedError("Replacement method not implemented")

    def update_best(self):
        """
        Update the best individual in the population.

        Identifies and stores the best individual based on the optimization
        objective (maximization or minimization) and their fitness value. If the
        problem has constraints the feasible individuals are always better. Both the
        current population and the offspring are considered, so it has to be called
        before the replacement phase to not miss offspring that do not survive.

        With several objectives there is not a single best individual, so nothing is
        done.
        """
        if self._uses_pareto:
            return

        candidates = self._get_evaluated(
            np.concatenate((self.population, self.offspring))
        )
        current_best = min(candidates, key=self._get_comparison_key)

        if self.best is None or self._is_better(current_best, self.best):
            self.best = current_best

    def stop(self):
        """
        Check stop conditions for the genetic algorithm.

        Evaluates whether the algorithm should stop based on population
        characteristics. Checks if the target fitness is reached, for low genetic
        diversity, which means that all the individuals, or all but one, have the same
        genes, and for stagnation, if max_stagnation is set. The reason is stored in
        stop_reason.

        The diversity is not checked with avoid_duplicates, because then the new
        individuals always have different genes.

        :return: True if the algorithm has to stop, False otherwise
        :rtype: bool
        """
        if self._is_target_reached():
            self.stop_reason = "target_fitness"
            return True

        if not self._avoid_duplicates:
            copies = Counter(ind.genes.tobytes() for ind in self.population)
            if copies.most_common(1)[0][1] >= self.population_size - 1:
                self.stop_reason = "diversity"
                return True

        max_stagnation = self.config.max_stagnation
        if max_stagnation is not None and self._stagnant_generations >= max_stagnation:
            self.stop_reason = "stagnation"
            return True

        return False

    # -------------------
    # Internal methods.
    # -------------------
    # Selection
    # -------------------
    def _random_selection(self):
        """
        Perform random selection with equal probabilities.

        Sets equal selection probability for all individuals in the population,
        making each individual equally likely to be chosen as a parent.
        """
        self.selection_probs = np.ones(self.population_size) / self.population_size

    def _elitism_selection(self):
        """
        Perform elitism selection based on fitness ranking.

        Selects only the k-best individuals (where k is the size parameter)
        for crossover. The best k individuals have equal selection probability,
        while all others have zero probability.

        Note: This method may reduce genetic diversity if k is small compared
        to the population size.
        """
        self.population = self.population[self._best_first(self.population)]
        elite = min(self._selection.size, self.population_size)
        self.selection_probs = np.zeros(self.population_size)
        self.selection_probs[:elite] = 1 / elite

    def _rank_selection(self):
        """
        Perform rank-based selection.

        Assigns selection probabilities based on the rank of individuals
        in the population, with higher-ranked individuals having higher
        selection probability.
        """
        self.population = self.population[self._best_first(self.population)]
        self.selection_probs = (
            self._selection.pressure
            - (2 * self._selection.pressure - 2)
            * np.arange(self.population_size)
            / (self.population_size - 1)
        ) / self.population_size

    def _order_selection(self):
        """
        Perform order-based selection.

        Assigns selection probabilities based on the order of individuals
        in the population, with better individuals having higher probability.
        """
        size = len(self.population)
        self.selection_probs = np.empty(size)
        self.selection_probs[self._best_first(self.population)] = np.arange(
            size, 0, -1
        ) / (size * (size + 1) / 2)

    def _roulette_selection(self):
        """
        Perform roulette wheel selection.

        Assigns selection probabilities proportional to fitness values,
        with better individuals having higher probability of selection. If all
        individuals have the same fitness they all get the same probability.
        """
        self.population = self.population[
            np.argsort(self._get_comparable_fitness(self.population))
        ]
        self.selection_probs = self._fitness_proportional_probs(self.population)

    def _tournament_selection(self):
        """
        Perform tournament selection.

        Simulates tournaments where individuals compete against each other,
        with the winner being selected based on fitness. Selection probability
        is proportional to the number of tournament wins. With several objectives, the
        winner is the one with the best front and, if it is the same, the highest
        crowding distance.
        """
        if self._uses_pareto:
            fitness_values = np.argsort(self._best_first(self.population))
        else:
            fitness_values = self._get_comparable_fitness(self.population)
        find_winner = np.argmax if self._optimization_objective == "max" else np.argmin

        tournaments = self._draw_tournaments(self._offspring_size * 2)
        positions = find_winner(fitness_values[tournaments], axis=1)
        winners = tournaments[np.arange(len(tournaments)), positions]
        wins = np.bincount(winners, minlength=self.population_size)

        self.selection_probs = wins / np.sum(wins)

    def _draw_tournaments(self, number: int) -> np.ndarray:
        """
        Draw the individuals that take part in each tournament.

        All the tournaments are drawn at the same time with the algorithm of Robert
        Floyd, which chooses different individuals for each tournament without having
        to shuffle the whole population.

        :param number: Number of tournaments
        :type number: int
        :return: Matrix with the positions of the individuals of one tournament in
            each row
        :rtype: numpy.ndarray
        """
        tournaments = np.empty((number, self._selection.size), dtype=int)
        first = self.population_size - self._selection.size
        for column in range(self._selection.size):
            last = first + column
            drawn = self._random.numpy.randint(0, last + 1, number)
            repeated = (tournaments[:, :column] == drawn[:, None]).any(axis=1)
            tournaments[:, column] = np.where(repeated, last, drawn)
        return tournaments

    def _boltzmann_selection(self):
        """
        Perform Boltzmann selection (not implemented).

        This method is not yet implemented. Boltzmann selection uses
        temperature-based probability distribution for selection.
        """
        pass

    def _select_parents(self, n: int = 2) -> tuple:
        """
        Select n parents from the population based on selection probabilities.

        Selects parents using the probabilities established during the selection phase.
        Ensures that different parents are selected to maintain genetic diversity.

        :param n: Number of parents to select (default: 2)
        :type n: int
        :return: Tuple containing the selected parent individuals
        :rtype: tuple

        Raises:
            GeneticDiversity: When unable to select different parents due to low diversity
        """

        parents = [self._draw_parent()]

        for _ in range(n - 1):
            next_parent = self._draw_parent()
            k = 0

            while next_parent in parents:
                k += 1
                next_parent = self._draw_parent()

                if k >= self.population_size:
                    raise GeneticDiversity

            parents.append(next_parent)

        return tuple(parents)

    def _draw_parent(self) -> Individual:
        """
        Draw one individual of the population based on the selection probabilities.

        The cumulative probabilities are the same for all the parents of a generation,
        so they are only calculated when the selection probabilities change.

        :return: The individual
        :rtype: Individual
        :raises ValueError: If the selection probabilities are not finite numbers
        """
        if self._cumulative_source is not self.selection_probs:
            self._cumulative_probs = np.cumsum(self.selection_probs)
            if not np.isfinite(self._cumulative_probs[-1]):
                raise ValueError(
                    "The selection probabilities are not valid. Check that the "
                    "fitness of all the individuals is a finite number"
                )
            self._cumulative_probs /= self._cumulative_probs[-1]
            self._cumulative_source = self.selection_probs

        position = self._cumulative_probs.searchsorted(
            self._random.numpy.random_sample(), side="right"
        )
        return self.population[position]

    # -------------------
    # Crossover
    # -------------------
    def _one_split_crossover(self):
        """
        Perform one-point crossover operation.

        Creates two offspring by selecting a random split point and exchanging
        genetic material between two parents at that point. The first offspring
        gets genes from parent 1 before the split and from parent 2 after the split,
        while the second offspring gets the opposite combination.
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            split = self._random.python.randint(1, self._gene_length - 1)
            offspring_1 = np.concatenate((p1.genes[:split], p2.genes[split:]))
            offspring_2 = np.concatenate((p2.genes[:split], p1.genes[split:]))

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _two_split_crossover(self):
        """
        Perform two-point crossover operation.

        Creates two offspring by selecting two random split points and exchanging
        genetic material between two parents in the middle segment. The first
        offspring gets genes from parent 1 in the outer segments and from parent 2
        in the middle segment, while the second offspring gets the opposite combination.
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            split_1 = self._random.python.randint(1, self._gene_length - 2)
            split_2 = self._random.python.randint(split_1 + 1, self._gene_length - 1)

            offspring_1 = np.concatenate(
                (p1.genes[:split_1], p2.genes[split_1:split_2], p1.genes[split_2:])
            )
            offspring_2 = np.concatenate(
                (p2.genes[:split_1], p1.genes[split_1:split_2], p2.genes[split_2:])
            )

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _mask_crossover(self):
        """
        Perform uniform crossover using a random mask.

        Creates two offspring using a random binary mask to determine which
        parent contributes each gene position. The first offspring gets genes
        from parent 1 where the mask is 1 and from parent 2 where the mask is 0.
        The second offspring gets the opposite combination.
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            random_indices = self._random.numpy.randint(0, 2, self._gene_length)
            offspring_1 = np.where(random_indices, p1.genes, p2.genes)
            random_indices = 1 - random_indices
            offspring_2 = np.where(random_indices, p1.genes, p2.genes)

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _linear_crossover(self):
        """
        Perform linear crossover as proposed by Wright (1991).

        Creates three offspring individuals using linear combinations of parent genes:
        - First offspring: Midpoint between parents (p1 + p2) / 2
        - Second offspring: 1.5 * p1 - 0.5 * p2
        - Third offspring: -0.5 * p1 + 1.5 * p2

        Note: This method is only applicable for real-valued encoding.
        """

        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            offspring_1 = (p1.genes + p2.genes) / 2
            offspring_2 = 1.5 * p1.genes - 0.5 * p2.genes
            offspring_3 = -0.5 * p1.genes + 1.5 * p2.genes

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)
            self._add_offspring(offspring_3, p1, p2)

    def _flat_crossover(self):
        """
        Implement Radcliffe's flat crossover (1990).

        Creates two offspring where each gene is randomly generated within the
        interval defined by the corresponding genes of the two parents.
        Each gene value is uniformly distributed between the minimum and maximum
        values of the parent genes at that position.

        Note: This method is only applicable for real-valued encoding.
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            max_c = np.maximum(p1.genes, p2.genes)
            min_c = np.minimum(p1.genes, p2.genes)

            offspring_1 = self._random.numpy.uniform(min_c, max_c)
            offspring_2 = self._random.numpy.uniform(min_c, max_c)

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _blend_crossover(self):
        """
        Implement Blend crossover as proposed by Eshelman and Schaffer (1993).

        Creates two offspring using an extended interval around the parent genes.
        The expansion parameter controls the expansion: 0 equals flat crossover,
        0.5 equals linear crossover intervals (with random selection).

        The first offspring is randomly generated in the expanded interval,
        while the second offspring is calculated to maintain the average of the parents.

        Note: This method is only applicable for real-valued encoding.
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()

            max_c = np.maximum(p1.genes, p2.genes)
            min_c = np.minimum(p1.genes, p2.genes)
            interval = max_c - min_c

            offspring_1 = self._random.numpy.uniform(
                min_c - interval * self._crossover.expansion,
                max_c + interval * self._crossover.expansion,
            )

            offspring_2 = p1.genes + p2.genes - offspring_1

            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _gaussian_crossover(self):
        """
        Perform Gaussian crossover (UNDX) as proposed by Ono (2003).

        Implements the Unimodal Normal Distribution Crossover using three parents
        to create offspring with Gaussian-distributed genes. The first two parents
        define the primary search space, while the third parent creates the secondary
        search space with the midpoint between the first two parents.

        Note: This method is only applicable for real-valued encoding.
        """

        while len(self.offspring) < self._offspring_size:
            # First we select three parents. The first two are going to be the primary search space,
            # while the third is going to create the secondary search space with the midpoint between parents 1 and 2
            p1, p2, p3 = self._select_parents(n=3)

            # This are parameters for the randomness of the gaussian distribution used in the crossover.
            sigma_eta = self._crossover.sigma_eta / sqrt(self._gene_length)
            sigma_xi = self._crossover.sigma_xi

            # We calculate the distance vector, the unit distance vector and the mean point in the primary search space
            dist_p1p2 = p2.genes - p1.genes
            dist_p1p2_norm = np.linalg.norm(dist_p1p2)
            dist_p1p2_unit = dist_p1p2 / dist_p1p2_norm
            mean_p1p2 = (p1.genes + p2.genes) / 2

            # We calculate the distance vector between the third parent and the first one
            dist_p3p1 = p3.genes - p1.genes

            # This proportion is used to calculate the vector between the third parent and the primary search space
            proportion = np.dot(dist_p1p2, dist_p3p1) / np.dot(dist_p1p2, dist_p1p2)

            # Formula for the distance vector from the third parent to the primary search line.
            # This formula should be able to be applied to any dimension space and this distance vector is orthogonal
            # to the distance vector between the first and second parent.
            distance_vector = dist_p3p1 - proportion * dist_p1p2

            # Distance
            distance = np.linalg.norm(distance_vector)

            # Random vector based in the basis of the distance between the third parent and the primary search space
            # then we substract the component of the primary search
            t = self._random.numpy.normal(0, distance * sigma_eta, self._gene_length)
            t = t - np.dot(t, dist_p1p2_unit) * dist_p1p2_unit

            # and we add the parallel component
            t = t + self._random.numpy.normal(0, sigma_xi) * dist_p1p2

            # We create two children
            offspring_1 = mean_p1p2 + t
            offspring_2 = mean_p1p2 - t

            # And we add them to the population
            self._add_offspring(offspring_1, p1, p2)
            self._add_offspring(offspring_2, p1, p2)

    def _sbx_crossover(self):
        """
        Perform simulated binary crossover (SBX) as proposed by Deb and Agrawal (1995).

        Creates two offspring. Each gene is crossed with a probability of 0.5, and the
        rest are copied from the parents. The values of a crossed gene are at the same
        distance from both parents on average, and the higher eta is, the closer
        they are to them. The distribution takes the bounds into account.

        Note: This method is only applicable for real-valued encoding.
        """
        min_bound, max_bound = self.config.encoding.bounds

        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()
            random = self._random.numpy.random_sample((3, self._gene_length))

            low = np.minimum(p1.genes, p2.genes)
            high = np.maximum(p1.genes, p2.genes)
            distance = high - low
            crossed = (random[0] < 0.5) & (distance > 1e-14)
            safe_distance = np.where(crossed, distance, 1)

            spread_low = self._get_sbx_spread(
                random[1], (low - min_bound) / safe_distance
            )
            spread_high = self._get_sbx_spread(
                random[1], (max_bound - high) / safe_distance
            )
            child_low = (low + high - spread_low * distance) / 2
            child_high = (low + high + spread_high * distance) / 2

            exchanged = random[2] < 0.5
            offspring_1 = np.where(exchanged, child_high, child_low)
            offspring_2 = np.where(exchanged, child_low, child_high)

            self._add_offspring(np.where(crossed, offspring_1, p1.genes), p1, p2)
            self._add_offspring(np.where(crossed, offspring_2, p2.genes), p1, p2)

    def _get_sbx_spread(self, draw: np.ndarray, margin: np.ndarray) -> np.ndarray:
        """
        Get the distance between the children of SBX, relative to that of the parents.

        :param draw: Random numbers between 0 and 1
        :type draw: numpy.ndarray
        :param margin: Distance from the closest parent to the bound, relative to the
            distance between the parents
        :type margin: numpy.ndarray
        :return: Spread of each gene
        :rtype: numpy.ndarray
        """
        power = self._crossover.eta + 1
        scaled = draw * (2 - (1 + 2 * margin) ** -power)
        return np.where(scaled <= 1, scaled, 1 / (2 - scaled)) ** (1 / power)

    def _inherit_discrete_genes(self):
        """
        Copy the genes that are not real from one of the parents of each child.
        """
        is_real = self.config.encoding.is_real
        for ind in self.offspring:
            first, second = ind.parents
            is_first = self._random.numpy.random_sample(self._gene_length) < 0.5
            inherited = np.where(is_first, first.genes, second.genes)
            ind.genes = np.where(is_real, ind.genes, inherited)

    def _ox_crossover(self):
        """
        Perform order crossover (OX) as proposed by Davis (1985).

        Creates two offspring. Each one keeps a random segment of one parent, in the
        same positions. The rest of the genes are placed after the segment in the
        order in which they appear in the other parent, so it mostly preserves which
        genes are next to each other.

        Note: This method is only applicable for permutation encoding.
        """
        while len(self.offspring) < self._offspring_size:
            self._cross_permutations("ox")

    def _pmx_crossover(self):
        """
        Perform partially mapped crossover (PMX) by Goldberg and Lingle (1985).

        Creates two offspring. Each one keeps a random segment of one parent, in the
        same positions. The rest of the positions take the gene of the other parent
        and, if it is already in the segment, the one that the segment replaced. It
        mostly preserves the position of the genes.

        Note: This method is only applicable for permutation encoding.
        """
        while len(self.offspring) < self._offspring_size:
            self._cross_permutations("pmx")

    def _uobx_crossover(self):
        """
        Perform uniform order-based crossover (UOBX), as described by Syswerda (1991).

        Creates two offspring. Each one keeps the genes of one parent in random
        positions, each of them with a probability of 0.5. The rest of the positions are
        filled with the missing genes, in the order in which they appear in the other
        parent, so it mostly preserves which genes go before others.

        Note: This method is only applicable for permutation encoding.
        """
        while len(self.offspring) < self._offspring_size:
            self._cross_permutations("uobx")

    def _edge_recombination_crossover(self):
        """
        Perform edge recombination by Whitley et al. (1989).

        Creates two offspring. Each one starts with the first gene of one parent. The
        next gene is always a neighbour of the last one in any of the parents, if there
        is any left, choosing the one with fewer neighbours left. The first and the last
        genes are neighbours.

        Note: This method is only applicable for permutation encoding.
        """
        while len(self.offspring) < self._offspring_size:
            self._cross_permutations("edge-recombination")

    def _auto_crossover(self):
        """
        Create the offspring with several crossovers for permutations.

        The crossover of each couple of parents is chosen at random, more often the ones
        that created better children in the previous generations.

        Note: This method is only applicable for permutation encoding.
        """
        names = self._choosers["crossover"].choose(self._random, self._offspring_size)
        for name in names:
            if len(self.offspring) >= self._offspring_size:
                break
            self._cross_permutations(name)

    def _cross_permutations(self, name: str):
        """
        Select two parents and add two children created with a crossover.

        :param name: Name of the crossover for permutations
        :type name: str
        """
        p1, p2 = self._select_parents()
        if name == "uobx":
            args = (self._random.numpy.random_sample(self._gene_length) < 0.5,)
            create_child = self._uobx_child
        elif name == "edge-recombination":
            args = (self._random.python,)
            create_child = self._edge_recombination_child
        else:
            args = self._draw_segment()
            create_child = self._ox_child if name == "ox" else self._pmx_child

        first_new = len(self.offspring)
        self._add_offspring(create_child(p1.genes, p2.genes, *args), p1, p2)
        self._add_offspring(create_child(p2.genes, p1.genes, *args), p1, p2)
        for ind in self.offspring[first_new:]:
            ind.crossover_type = name

    def _draw_segment(self) -> tuple:
        """
        Draw a random segment of genes.

        :return: First position of the segment and the one after the last
        :rtype: tuple
        """
        return tuple(
            sorted(self._random.python.sample(range(self._gene_length + 1), 2))
        )

    @staticmethod
    def _ox_child(keeper: np.ndarray, other: np.ndarray, start: int, end: int):
        """
        Create one child with the order crossover.

        :param keeper: Genes of the parent that gives the segment
        :type keeper: numpy.ndarray
        :param other: Genes of the parent that gives the order of the rest
        :type other: numpy.ndarray
        :param start: First position of the segment
        :type start: int
        :param end: Position after the last one of the segment
        :type end: int
        :return: Genes of the child
        :rtype: numpy.ndarray
        """
        in_segment = np.zeros(len(keeper), dtype=bool)
        in_segment[keeper[start:end]] = True
        candidates = np.concatenate((other[end:], other[:end]))
        rest = candidates[~in_segment[candidates]]
        after_segment = len(keeper) - end
        return np.concatenate(
            (rest[after_segment:], keeper[start:end], rest[:after_segment])
        )

    @staticmethod
    def _pmx_child(keeper: np.ndarray, other: np.ndarray, start: int, end: int):
        """
        Create one child with the partially mapped crossover.

        :param keeper: Genes of the parent that gives the segment
        :type keeper: numpy.ndarray
        :param other: Genes of the parent that gives the rest of the positions
        :type other: numpy.ndarray
        :param start: First position of the segment
        :type start: int
        :param end: Position after the last one of the segment
        :type end: int
        :return: Genes of the child
        :rtype: numpy.ndarray
        """
        replaced_by = np.arange(len(keeper))
        replaced_by[keeper[start:end]] = other[start:end]
        in_segment = np.zeros(len(keeper), dtype=bool)
        in_segment[keeper[start:end]] = True

        child = other.copy()
        child[start:end] = keeper[start:end]
        outside = np.ones(len(keeper), dtype=bool)
        outside[start:end] = False
        repeated = outside & in_segment[child]
        while repeated.any():
            child[repeated] = replaced_by[child[repeated]]
            repeated = outside & in_segment[child]
        return child

    @staticmethod
    def _uobx_child(keeper: np.ndarray, other: np.ndarray, is_kept: np.ndarray):
        """
        Create one child with the uniform order-based crossover.

        :param keeper: Genes of the parent that gives the kept positions
        :type keeper: numpy.ndarray
        :param other: Genes of the parent that gives the order of the rest
        :type other: numpy.ndarray
        :param is_kept: If each position is kept
        :type is_kept: numpy.ndarray
        :return: Genes of the child
        :rtype: numpy.ndarray
        """
        is_missing = np.ones(len(keeper), dtype=bool)
        is_missing[keeper[is_kept]] = False
        child = keeper.copy()
        child[~is_kept] = other[is_missing[other]]
        return child

    @staticmethod
    def _edge_recombination_child(first: np.ndarray, second: np.ndarray, generator):
        """
        Create one child with the edge recombination crossover.

        :param first: Genes of the parent that gives the first gene
        :type first: numpy.ndarray
        :param second: Genes of the other parent
        :type second: numpy.ndarray
        :param generator: Random generator of Python, to choose between equal options
        :return: Genes of the child
        :rtype: numpy.ndarray
        """
        size = len(first)
        neighbours = [set() for _ in range(size)]
        for parent in (first.tolist(), second.tolist()):
            previous = parent[-1]
            for gene in parent:
                neighbours[previous].add(gene)
                neighbours[gene].add(previous)
                previous = gene

        missing = set(range(size))
        current = int(first[0])
        child = [current]
        missing.remove(current)
        while missing:
            options = neighbours[current]
            for gene in options:
                neighbours[gene].discard(current)
            if options:
                lowest = min(len(neighbours[gene]) for gene in options)
                options = [g for g in options if len(neighbours[g]) == lowest]
            else:
                options = missing
            options = sorted(options)
            current = options[int(generator.random() * len(options))]
            child.append(current)
            missing.remove(current)
        return np.array(child, dtype=first.dtype)

    def _function_crossover(self):
        """
        Create the offspring with the crossover function given by the user.

        :raises ValueError: If the function returns no children, or any of them is not
            valid for the encoding
        """
        while len(self.offspring) < self._offspring_size:
            p1, p2 = self._select_parents()
            children = self._crossover.function(
                p1.genes.copy(), p2.genes.copy(), self._random.numpy
            )
            if isinstance(children, np.ndarray) and children.ndim == 1:
                children = [children]
            children = [] if children is None else list(children)
            if not children:
                raise ValueError("The crossover function should return the children")

            for genes in children:
                genes = self._check_genes("A child of the crossover function", genes)
                self._add_offspring(genes, p1, p2)

    def _add_offspring(self, genes: np.array, *parents: tuple):
        """
        Add a new offspring individual to the offspring array.

        Creates a new individual with the specified genes and parent information,
        assigns it a unique index, and adds it to the offspring population. Once the
        offspring population has reached offspring_size the genes are discarded, as
        some crossovers create more children than needed in their last iteration.

        The parents forget their own parents, although they keep their indices. If
        not, all the ancestors would stay in memory during the whole run.

        :param genes: Genetic information for the new offspring
        :type genes: numpy.ndarray
        :param parents: Parent individuals of the offspring
        :type parents: tuple
        """
        if len(self.offspring) >= self._offspring_size:
            return
        self._count_individuals += 1
        for parent in parents:
            parent.parents = None
        offspring = Individual(
            genes=genes,
            idx=self._count_individuals,
            parents=parents,
            config=self.config,
        )

        self.offspring.append(offspring)

    # -------------------
    # Mutation
    # -------------------

    def _base_mutation(self):
        """
        Apply base mutation to all offspring individuals.

        Applies mutation to each offspring individual using the configured
        mutation rate, which can be static, gene-based, or population-based. If a
        mutation function was given when creating the population, it is used instead of
        the mutation of the encoding.
        """
        if self._mutation.type == "custom":
            self._function_mutation()
            return

        if self._mutation.type == "auto":
            self._auto_mutation()
            return

        for ind in self.offspring:
            ind.mutate(mutation_prob=self._mutation_rate, random_source=self._random)

    def _auto_mutation(self):
        """
        Mutate the offspring with several mutations for permutations.

        The mutation of each child is chosen at random, more often the ones that created
        better children in the previous generations.
        """
        names = self._choosers["mutation"].choose(self._random, len(self.offspring))
        for ind, name in zip(self.offspring, names):
            ind.mutation_type = name
            if ind.mutate(self._mutation_rate, self._random) == 0:
                ind.mutation_type = None

    def _learn_operators(self):
        """
        Update the shares of the operators chosen automatically.

        The improvement of a child is the difference between its fitness and the one of
        its best parent.
        """
        if self._differential_evolution is not None:
            self._learn_differences()
            return
        offspring = self._get_evaluated(self.offspring)
        if not self._choosers or len(offspring) == 0:
            return

        parents = [parent for ind in offspring for parent in ind.parents]
        values = self._get_comparable_fitness(np.concatenate((offspring, parents)))
        if self._optimization_objective == "max":
            values = -values
        size = len(offspring)
        best_parents = values[size:].reshape(size, -1).min(axis=1)
        improvements = np.maximum(best_parents - values[:size], 0)
        for name, chooser in self._choosers.items():
            used = [getattr(ind, f"{name}_type") for ind in offspring]
            chooser.update(used, improvements)

    # -------------------
    # Differential evolution
    # -------------------
    def _create_differential_offspring(self):
        """
        Create a child of each individual with differential evolution.

        They are in the same order as their parents. The function used is
        current-to-pbest/1/bin, from Zhang and Sanderson (2009), with the parameters
        adapted as in Tanabe and Fukunaga (2014).
        """
        children = self._differential_evolution.create(
            np.array([ind.genes for ind in self.population]),
            self._best_first(self.population),
            self.config.encoding.bounds,
            self._random,
        )
        self.offspring = []
        self._offspring_size = len(self.population)
        for parent, genes in zip(self.population, children):
            self._add_offspring(genes, parent)
        self.offspring = np.array(self.offspring, dtype=Individual)

    def _learn_differences(self):
        """
        Update the parameters of the differential evolution with the last children.
        """
        is_evaluated = np.array([ind.fitness is not None for ind in self.offspring])
        parents = self.population[is_evaluated]
        size = len(parents)
        if size == 0:
            return
        values = self._get_comparable_fitness(
            np.concatenate((parents, self.offspring[is_evaluated]))
        )
        if self._optimization_objective == "max":
            values = -values
        improvements = np.zeros(len(self.population))
        is_better = values[size:] < values[:size]
        positions = np.flatnonzero(is_evaluated)[is_better]
        improvements[positions] = (values[:size] - values[size:])[is_better]
        self._differential_evolution.learn(
            improvements,
            np.array([ind.genes for ind in self.population]),
            self._random,
        )

    def _one_to_one_replacement(self):
        """
        Replace each individual with its child if it is not worse.

        Then the worst individuals are removed, as the size of the population decreases
        linearly with the share of the run that is done.
        """
        positions = {ind.idx: i for i, ind in enumerate(self.population)}
        for child in self.offspring:
            position = positions[child.parents_idx[0]]
            if not self._is_better(self.population[position], child):
                self.population[position] = child
        self.offspring = np.array([], dtype=Individual)

        initial = self.config.population_size
        final = self.config.algorithm.final_population_size
        size = round(initial + (final - initial) * self._get_progress())
        if size < len(self.population):
            best_first = self._best_first(self.population)
            self.population = self.population[best_first[:size]]
            self.population_size = size

    def _get_progress(self) -> float:
        """
        Get which share of the run is done, using the limit that is closer.

        :return: Number from 0 to 1
        :rtype: float
        """
        progress = [self.generation / self.max_generations]
        if self.config.max_evaluations is not None:
            progress.append(self._count_evaluations / self.config.max_evaluations)
        if self._deadline is not None:
            progress.append(1 - (self._deadline - monotonic()) / self.config.time_limit)
        return min(1.0, max(progress))

    def _function_mutation(self):
        """
        Mutate the offspring with the mutation function given by the user.

        :raises ValueError: If the function returns genes that are not valid for the
            encoding
        """
        generator = self._random.numpy
        for ind in self.offspring:
            if generator.random_sample() < self._mutation_rate:
                ind.genes = self._check_genes(
                    "The result of the mutation function",
                    self._mutation.function(ind.genes.copy(), generator),
                )

    def _repair(self, individuals: Iterable[Individual]):
        """
        Repair some individuals with the function given by the user, if there is one.

        :param individuals: Individuals to repair
        :type individuals: Iterable[Individual]
        :raises ValueError: If the function returns genes that are not valid for the
            encoding
        """
        if self.config.repair is None:
            return
        for ind in individuals:
            ind.genes = self._check_genes(
                "The result of the repair function",
                self.config.repair(ind.genes.copy()),
            )

    def _adaptative_mutation(self):
        """
        Implement adaptive mutation with dynamic rate adjustment.

        Adjusts the mutation rate based on the coefficient of variation of
        population fitness. If diversity decreases, mutation rate increases;
        if diversity increases, mutation rate decreases. The mutation rate
        is capped at 0.9 to prevent excessive mutation.
        """

        if self.generation % self._mutation.adapt_every == 0:
            temp_cv = self._calculate_coefficient_variation()

            if temp_cv < self._coefficient_variation:
                self._mutation_rate *= 1.1
            elif temp_cv > self._coefficient_variation:
                self._mutation_rate /= 1.1

            self._coefficient_variation = temp_cv

        if self._mutation_rate > 1:
            self._mutation_rate = 0.9

        self._base_mutation()

    def _calculate_coefficient_variation(self):
        """
        Calculate the coefficient of variation of population fitness.

        Computes the ratio of standard deviation to mean fitness, which
        indicates the relative variability in fitness values across the population.
        The absolute value of the mean is used so that the result does not depend on
        the sign of the fitness. If the mean is zero the result is infinite, or zero
        when there is no variability at all.

        :return: Coefficient of variation (std/abs(mean))
        :rtype: float
        """
        values = [ind.fitness for ind in self.population if isfinite(ind.fitness)]
        if not values:
            return 0.0
        mean_fitness = sum(values) / len(values)
        std_fitness = sqrt(
            sum([(value - mean_fitness) ** 2 for value in values]) / len(values)
        )

        if mean_fitness == 0:
            return 0.0 if std_fitness == 0 else float("inf")
        return std_fitness / abs(mean_fitness)

    # -------------------
    # Update fitness
    # -------------------
    def _update_fitness(self, population):
        """
        Update fitness values for individuals in the given population.

        Evaluates fitness, and the violation of the constraints if there are any, for
        all individuals that don't already have a fitness value,
        using the configured evaluator function or class. During a run with more than
        one worker they are evaluated in parallel.

        The solutions evaluated before, or repeated in the population, are not evaluated
        again. If the time limit or the maximum number of evaluations is reached, some
        individuals are left without fitness.

        :param population: Array of individuals to evaluate
        :type population: numpy.ndarray
        :raises ValueError: If the number of values of the fitness is not the number of
            objectives
        :raises Exception: If a solution can not be evaluated, unless on_error is
            discard and there are not many of them in a row
        """
        repeated = {}
        for position, ind in enumerate(population):
            if ind.fitness is not None:
                continue
            key = self._cache.get_key(ind.genes) if self.config.cache_size else position
            known = self._cache.get(key)
            if known is None:
                repeated.setdefault(key, []).append(ind)
            else:
                ind.set_result(known)

        evaluate = self._fitness_evaluator or self._create_evaluator()
        genes = [inds[0].genes for inds in repeated.values()]
        results = evaluate(genes[: self._get_remaining_evaluations()], self._deadline)
        for (key, inds), result in zip(repeated.items(), results):
            if result is None:
                continue
            self._count_evaluations += 1
            if not isinstance(result, Failure):
                fitness = self._check_fitness(result[0])
                error = self._find_error(fitness, is_feasible=result[1] == 0)
                result = Failure(error) if error else (fitness, *result[1:])
            if isinstance(result, Failure):
                result = self._handle_failure(inds[0].genes, result.error)
            else:
                self._failures_in_a_row = 0
            self._cache.add(key, result)
            for ind in inds:
                ind.set_result(result)

    def _check_fitness(
        self, fitness: Union[float, Iterable[float]]
    ) -> Union[float, tuple]:
        """
        Check that the fitness has as many values as objectives.

        :param fitness: Result of the evaluator for one individual
        :type fitness: Union[float, Iterable[float]]
        :return: The fitness, as a tuple if there are several objectives
        :rtype: Union[float, tuple]
        :raises ValueError: If the number of values is not the number of objectives
        """
        if not self._has_several_values:
            if np.ndim(fitness) > 0:
                raise ValueError(
                    "The fitness has several values, but there is only one objective. "
                    "Set one direction for each of them in objective"
                )
            return fitness

        number = len(self._optimization_objective)
        if np.shape(fitness) != (number,):
            raise ValueError(
                f"The fitness should have {number} values, one for each objective, but "
                f"its shape is {np.shape(fitness)}"
            )
        return tuple(fitness)

    @staticmethod
    def _find_error(
        fitness: Union[float, tuple], is_feasible: bool
    ) -> Optional[Exception]:
        """
        Check that the fitness is a number, or several.

        It can be NaN if the solution is infeasible, because then it is not used.

        :param fitness: Fitness of an individual
        :type fitness: Union[float, tuple]
        :param is_feasible: If the individual does not violate the constraints
        :type is_feasible: bool
        :return: The error, or None if it is right
        :rtype: Optional[Exception]
        """
        for value in fitness if isinstance(fitness, tuple) else (fitness,):
            try:
                is_number = not (isnan(float(value)) and is_feasible)
            except (TypeError, ValueError):
                is_number = False
            if not is_number:
                return ValueError(f"The fitness should be a number, but it is {value}")
        return None

    def _handle_failure(self, genes: np.ndarray, error: Exception) -> tuple:
        """
        Raise the error of a solution, or give it the worst possible result.

        :param genes: Genes of the solution that could not be evaluated
        :type genes: numpy.ndarray
        :param error: The error
        :type error: Exception
        :return: Fitness, violation, data and named violations for the solution
        :rtype: tuple
        :raises Exception: The error, if on_error is raise or there are as many failures
            in a row as individuals, because then the evaluator does not work at all
        """
        self._count_failures += 1
        self._failures_in_a_row += 1
        self.last_failure = {"genes": genes.copy(), "error": error}
        text = np.array2string(genes, separator=", ", threshold=MAX_GENES_IN_ERRORS)
        if self.config.on_error == "raise":
            error.add_note(f"It happened with the genes {text}")
            raise error
        if self._failures_in_a_row >= self.population_size:
            error.add_note(
                f"The last {self._failures_in_a_row} solutions could not be evaluated. "
                f"The last one has the genes {text}"
            )
            raise error
        log.warning(
            "Solution discarded, %s: %s. Genes: %s", type(error).__name__, error, text
        )
        worst = np.where(
            np.array(self._optimization_objective) == "max", -np.inf, np.inf
        )
        fitness = tuple(worst.tolist()) if self._has_several_values else float(worst)
        return fitness, np.inf, None, None

    # -------------------
    # Local search
    # -------------------
    def _improve(self, individuals: np.ndarray):
        """
        Improve the best individuals with the local search, if there is one.

        The new genes replace the ones of the individual only if their fitness is
        better, so the local search can not make an individual worse. Nothing is done
        after the time limit or the maximum number of evaluations.

        :param individuals: Array of evaluated individuals
        :type individuals: numpy.ndarray
        :raises ValueError: If the local search returns genes that are not valid for
            the encoding
        """
        if self._local_search is None or self._get_interruption() is not None:
            return

        best_first = self._best_first(individuals)
        selected = individuals[best_first[: self._local_search.size]]
        evaluator = self._fitness_evaluator or self._create_evaluator()
        solutions = evaluator.improve([ind.genes for ind in selected], self._deadline)
        for ind, genes in zip(selected, solutions):
            if isinstance(genes, Failure):
                self._handle_failure(ind.genes, genes.error)
        is_valid = [
            genes is not None and not isinstance(genes, Failure) for genes in solutions
        ]
        selected = selected[is_valid]
        solutions = [genes for genes, valid in zip(solutions, is_valid) if valid]
        improved = [
            Individual(
                genes=self._check_genes("The result of the local search", genes),
                idx=ind.idx,
                config=self.config,
            )
            for ind, genes in zip(selected, solutions)
        ]
        self._repair(improved)
        self._update_fitness(improved)

        for ind, candidate in zip(selected, improved):
            if candidate.fitness is not None and self._is_better(candidate, ind):
                ind.genes = candidate.genes
                ind.set_result(candidate.get_result())

    # -------------------
    # Replacement
    # -------------------
    def _discard_duplicates(self):
        """
        Discard the offspring with the same genes as another individual.

        They are compared with the current population and with the other offspring, of
        which the first one is kept.
        """
        known_genes = {ind.genes.tobytes() for ind in self.population}
        different = []
        for ind in self.offspring:
            genes = ind.genes.tobytes()
            if genes not in known_genes:
                known_genes.add(genes)
                different.append(ind)
        self.offspring = np.array(different, dtype=Individual)

    def _random_replacement(self):
        """
        Implement random replacement strategy.

        Combines the current population with offspring and randomly selects
        individuals to form the next generation, maintaining the population size.
        """
        self.population = np.concatenate((self.population, self.offspring))

        self.population = self._random.numpy.choice(
            self.population, size=self.population_size, replace=False
        )

        self.offspring = np.array([], dtype=Individual)

    def _offspring_replacement(self):
        """
        Implement offspring-only replacement strategy.

        Completely replaces the current population with the offspring,
        discarding all individuals from the previous generation. If there are more
        offspring than population_size only the best ones are kept.
        """
        self.population = self.offspring
        if len(self.population) > self.population_size:
            best_first = self._best_first(self.population)
            self.population = self.population[best_first[: self.population_size]]
        self.offspring = np.array([], dtype=Individual)

    def _elitist_replacement(self):
        """
        Implement elitist replacement strategy.

        Selects the best individuals from the combined population and offspring
        to form the next generation, ensuring the best solutions are preserved.
        """
        self.population = np.concatenate((self.population, self.offspring))
        best_first = self._best_first(self.population)
        self.population = self.population[best_first[: self.population_size]]
        self.offspring = np.array([], dtype=Individual)

    def _diversity_replacement(self):
        """
        Implement the replacement that takes into account the diversity.

        Combines the current population with the offspring and removes the individuals
        with a bad fitness or that are similar to others, following Vidal et al. (2012).
        """
        self.population = np.concatenate((self.population, self.offspring))
        self.population = self.population[self._best_first(self.population)]
        survivors = get_survivors(
            np.array([ind.genes for ind in self.population]),
            self.population_size,
            self.config.encoding,
            self.config.replacement,
        )
        self.population = self.population[survivors]
        self.offspring = np.array([], dtype=Individual)

    def _elitist_stochastic_replacement(self):
        """
        Implement elitist stochastic replacement strategy.

        Assigns replacement probabilities to individuals based on their fitness values,
        with better individuals having higher probability of survival to the next generation.
        """
        self.population = np.concatenate((self.population, self.offspring))
        self.population = self.population[
            np.argsort(self._get_comparable_fitness(self.population))
        ]
        self._replacement_probs = self._fitness_proportional_probs(self.population)

        self.population = self._random.numpy.choice(
            self.population,
            size=self.population_size,
            replace=False,
            p=self._replacement_probs,
        )

        self.offspring = np.array([], dtype=Individual)

    # -------------------
    # Fitness functions
    # -------------------
    def _is_better(self, individual: Individual, other: Individual) -> bool:
        """
        Check if an individual is strictly better than another one.

        With several objectives, it is better if it dominates the other one.

        :param individual: Evaluated individual
        :type individual: Individual
        :param other: Evaluated individual to compare with
        :type other: Individual
        :return: True if the first one is better
        :rtype: bool
        """
        if self._uses_pareto:
            return individual.dominates(other)
        return self._get_comparison_key(individual) < self._get_comparison_key(other)

    def _get_comparison_key(self, individual: Individual) -> tuple:
        """
        Get a key to compare individuals, which is lower for the better ones.

        The first criterion is the violation of the constraints and the second one is
        the fitness, so a feasible individual is always better than an infeasible one.

        :param individual: Evaluated individual
        :type individual: Individual
        :return: Violation and fitness, with the sign changed when maximizing
        :rtype: tuple
        """
        if self._has_several_values:
            values = tuple(
                -value if direction == "max" else value
                for direction, value in zip(
                    self._optimization_objective, individual.fitness
                )
            )
            return individual.violation, values
        sign = -1 if self._optimization_objective == "max" else 1
        return individual.violation, sign * individual.fitness

    def _get_comparable_fitness(self, population: np.ndarray) -> np.ndarray:
        """
        Get values that can be used to compare individuals as if they were the fitness.

        They are the fitness of the feasible individuals. The infeasible ones get the
        worst fitness of the feasible ones, made worse by their violation, as proposed
        by Deb (2000). This way no penalty parameter is needed.

        With the adaptive penalty, the fitness of all of them gets worse by their violation
        multiplied by a weight that changes during the run.

        With several objectives by priority, they are the position in the order from best
        to worst, which is the same for the individuals that are equal.

        :param population: Array of evaluated individuals
        :type population: numpy.ndarray
        :return: Value of each individual, in the same order as the population
        :rtype: numpy.ndarray
        """
        if self._has_several_values:
            objectives, violation = self._get_objectives(population)
            values = np.column_stack((violation, objectives))
            _, order = np.unique(values, axis=0, return_inverse=True)
            return order.reshape(-1).astype(float)

        fitness_values = np.array(
            [self.extract_fitness(obj) for obj in population], dtype=float
        )
        if self._penalty is not None:
            return self._penalize(fitness_values, population)
        violation = np.array([obj.violation for obj in population])
        infeasible = violation > 0
        if not infeasible.any():
            return fitness_values

        feasible_values = fitness_values[~infeasible]
        if self._optimization_objective == "max":
            worst = feasible_values.min() if len(feasible_values) > 0 else 0
            fitness_values[infeasible] = worst - violation[infeasible]
        else:
            worst = feasible_values.max() if len(feasible_values) > 0 else 0
            fitness_values[infeasible] = worst + violation[infeasible]
        return fitness_values

    def _penalize(
        self, fitness_values: np.ndarray, population: np.ndarray
    ) -> np.ndarray:
        """
        Make the fitness of the individuals worse by their violation.

        :param fitness_values: Fitness of each individual
        :type fitness_values: numpy.ndarray
        :param population: Array of evaluated individuals
        :type population: numpy.ndarray
        :return: Fitness with the penalty, infinite if it was not a number
        :rtype: numpy.ndarray
        """
        sign = -1 if self._optimization_objective == "max" else 1
        values = sign * fitness_values + self._penalty.measure(population)
        return sign * np.where(np.isnan(values), np.inf, values)

    def _best_first(self, population: np.ndarray) -> np.ndarray:
        """
        Get the positions that sort a population from best to worst individual.

        Takes into account the optimization objective, so the first position is the
        lowest fitness when minimizing and the highest fitness when maximizing. The
        infeasible individuals go last, sorted by their violation, unless the penalty is
        adaptive.

        With several objectives they are sorted as in NSGA-II: first by front, and
        inside each front from the most isolated individual to the most crowded one. If
        they have priorities, the first objective decides, and the next ones are only
        used when the previous ones are equal.

        :param population: Array of evaluated individuals
        :type population: numpy.ndarray
        :return: Positions of the individuals from best to worst
        :rtype: numpy.ndarray
        """
        if self._uses_pareto:
            objectives, violation = self._get_objectives(population)
            fronts = get_fronts(objectives, violation)
            return np.lexsort((-get_crowding_distance(objectives, fronts), fronts))
        if self._has_several_values:
            objectives, violation = self._get_objectives(population)
            return np.lexsort((*objectives.T[::-1], violation))

        fitness_values = np.array(
            [self.extract_fitness(obj) for obj in population], dtype=float
        )
        if self._optimization_objective == "max":
            fitness_values = -fitness_values
        if self._penalty is not None:
            values = self._get_comparable_fitness(population)
            sign = -1 if self._optimization_objective == "max" else 1
            return np.argsort(sign * values, kind="stable")

        violation = np.array([obj.violation for obj in population])
        if violation.any():
            return np.lexsort((fitness_values, violation))
        return np.argsort(fitness_values)

    def _get_objectives(self, population: np.ndarray) -> tuple:
        """
        Get the objectives and the violation of the constraints of a population.

        :param population: Array of evaluated individuals
        :type population: numpy.ndarray
        :return: Matrix with one individual in each row and one objective in each
            column, with the sign changed in those to maximize, and array with the
            violation of each individual
        :rtype: tuple
        """
        directions = np.atleast_1d(self._optimization_objective)
        signs = np.where(directions == "max", -1.0, 1.0)
        fitness_values = np.array([obj.fitness for obj in population], dtype=float)
        violation = np.array([obj.violation for obj in population])
        return fitness_values.reshape(len(population), -1) * signs, violation

    def _fitness_proportional_probs(self, population: np.ndarray) -> np.ndarray:
        """
        Calculate probabilities proportional to the fitness of each individual.

        The fitness is measured as the distance to the worst individual. The worst
        individuals would have a probability of zero, so they are given half of the
        smallest positive distance instead. If all the individuals have the same
        fitness then all of them get the same probability.

        :param population: Array of evaluated individuals
        :type population: numpy.ndarray
        :return: Probability of each individual, in the same order as the population
        :rtype: numpy.ndarray
        """
        fitness_values = self._get_comparable_fitness(population)
        finite = fitness_values[np.isfinite(fitness_values)]
        if len(finite) == 0:
            return np.full(len(population), 1 / len(population))
        fitness_values = np.clip(fitness_values, finite.min(), finite.max())
        if self._optimization_objective == "max":
            distances = fitness_values - fitness_values.min()
        else:
            distances = fitness_values.max() - fitness_values

        positive = distances > 0
        if not positive.any():
            return np.full(len(distances), 1 / len(distances))

        distances[~positive] = distances[positive].min() / 2
        return distances / distances.sum()

    @staticmethod
    def extract_fitness(obj):
        """
        Extract fitness value from an individual.

        Helper method to extract the fitness value from an individual object,
        used for sorting and comparison operations.

        :param obj: Individual object
        :type obj: Individual
        :return: Fitness value of the individual
        :rtype: float
        """
        return obj.fitness
