import pickle
import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.population import Islands, Population
from mango_genetic.problem import Problem
from mango_genetic.shared.cache import FitnessCache
from mango_genetic.tests.test_operators import build_config, sphere

DISCRETE = {"encoding": "binary", "length": 8, "seed": 1}


class Recorder(Problem):
    """Problem that remembers all the solutions evaluated."""

    def __init__(self):
        super().__init__()
        self.genes = []

    def calculate_fitness(self, x):
        self.genes.append(tuple(x.tolist()))
        return sphere(x)

    def calculate_violation(self, x):
        return 3 - x.sum()


class BatchRecorder(Recorder):
    def calculate_fitness_batch(self, x):
        self.genes += [tuple(genes) for genes in x.tolist()]
        return (x**2).sum(axis=1)


def run_population(evaluator, **changes):
    population = Population(build_config(**{**DISCRETE, **changes}), evaluator)
    population.run()
    return population


def get_result(population):
    return [
        (ind.idx, ind.genes.tolist(), ind.fitness, ind.violation)
        for ind in population.population
    ]


class TestFitnessCache(TestCase):
    def test_results_are_packed_for_other_processes(self):
        cache = FitnessCache(3)
        for value in range(4):
            cache.add(bytes([value]), (value, 0.0, {"value": value}, None))
        packed = cache.pack()
        for times in range(1, 3):
            with self.subTest(times=times):
                other = FitnessCache(3)
                other.add(b"other", (9, 0.0, None, None))
                for _ in range(times):
                    other.unpack(packed)
                    packed = other.pack()
                self.assertEqual(other.items(), cache.items())
                self.assertEqual(len(other), 3)
                other.add(bytes([5]), (5, 0.0, None, None))
                self.assertIsNone(other.get(bytes([1])))
                self.assertEqual(other.get(bytes([2])), (2, 0.0, {"value": 2}, None))
        other.unpack(packed)
        other.clear()
        self.assertEqual(other.items(), [])
        self.assertEqual(pickle.loads(other.pack()), {})

    def test_the_oldest_solution_is_forgotten(self):
        cache = FitnessCache(2)
        cache.add(b"a", 1)
        cache.add(b"b", 2)
        self.assertEqual(cache.get(b"a"), 1)
        cache.add(b"c", 3)
        self.assertIsNone(cache.get(b"b"))
        self.assertEqual(cache.items(), [(b"a", 1), (b"c", 3)])

    def test_size_zero_remembers_nothing(self):
        cache = FitnessCache(0)
        cache.add(b"a", 1)
        self.assertEqual(len(cache), 0)


class TestRepeatedEvaluations(TestCase):
    def test_no_solution_is_evaluated_twice(self):
        for evaluator in [Recorder(), BatchRecorder()]:
            for avoid_duplicates in [True, False]:
                with self.subTest(
                    evaluator=type(evaluator).__name__,
                    avoid_duplicates=avoid_duplicates,
                ):
                    evaluator.genes.clear()
                    population = run_population(
                        evaluator, avoid_duplicates=avoid_duplicates
                    )
                    self.assertEqual(len(evaluator.genes), len(set(evaluator.genes)))
                    self.assertLess(len(evaluator.genes), 20 * 21)
                    evaluations = population.history[-1]["evaluations"]
                    self.assertEqual(evaluations, len(evaluator.genes))

    def test_the_result_does_not_change(self):
        for changes in [
            {},
            {"avoid_duplicates": False},
            {"encoding": "real", "crossover": "blend"},
            {"local_search": lambda genes: np.sort(genes)},
        ]:
            with self.subTest(**changes):
                expected = run_population(Recorder(), cache_size=0, **changes)
                for size in [5, 10_000]:
                    result = run_population(Recorder(), cache_size=size, **changes)
                    self.assertEqual(get_result(result), get_result(expected))

    def test_size_zero_evaluates_everything(self):
        evaluator = Recorder()
        run_population(evaluator, cache_size=0)
        self.assertEqual(len(evaluator.genes), 20 * 21)

    def test_changing_the_evaluator_forgets_the_solutions(self):
        population = run_population(sphere, replacement="only-offspring")
        population.evaluator = lambda genes: 100 + sphere(genes)
        population.continue_running(1)
        for ind in population.population:
            self.assertEqual(ind.fitness, 100 + sphere(ind.genes))

    def test_the_backup_remembers_the_solutions(self):
        for changes in [{}, {"objective": ("min", "max")}, {"cache_size": 0}]:
            with self.subTest(**changes), tempfile.TemporaryDirectory() as folder:

                def evaluate(genes):
                    fitness = sphere(genes)
                    return (fitness, fitness) if "objective" in changes else fitness

                path = Path(folder) / "backup.npz"
                population = run_population(evaluate, **changes)
                population.save(path)
                resumed = Population.load(path, population.config, evaluate)
                for one in [population, resumed]:
                    one.continue_running(10)
                self.assertEqual(get_result(resumed), get_result(population))
                self.assertEqual(
                    resumed.history[-1]["evaluations"],
                    population.history[-1]["evaluations"],
                )

    def test_islands_in_several_processes(self):
        results = []
        for workers in [1, 2]:
            islands = Islands(
                build_config(**DISCRETE, workers=workers), sphere, number=2, interval=5
            )
            islands.run()
            results.append(islands.history[-1]["evaluations"])
        self.assertEqual(*results)
