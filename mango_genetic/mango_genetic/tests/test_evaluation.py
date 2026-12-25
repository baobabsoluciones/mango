import os
import time
from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.problem import Problem
from mango_genetic.shared.evaluation import FitnessEvaluator
from mango_genetic.tests.test_operators import build_config, sphere


class ScaledSphere(Problem):
    """Problem with its own data, to check that it gets to the processes."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def calculate_fitness(self, x):
        return float(self.scale * (x**2).sum())


class BatchSphere(ScaledSphere):
    def calculate_fitness(self, x):
        raise AssertionError("The solutions should be evaluated in a batch")

    def calculate_fitness_batch(self, x):
        return self.scale * (x**2).sum(axis=1)


class WrongBatchSphere(ScaledSphere):
    def calculate_fitness_batch(self, x):
        return (x**2).sum()


class ProcessId(Problem):
    def calculate_fitness(self, x):
        return os.getpid()


def slow_sphere(genes):
    time.sleep(0.02)
    return sphere(genes)


def fail(genes):
    raise ZeroDivisionError("Error in the fitness function")


def run_population(evaluator, **changes):
    population = Population(build_config(seed=1, **changes), evaluator)
    population.run()
    return population


class TestEvaluation(TestCase):
    def assert_same_run(self, first, second):
        self.assertEqual(first.stop_reason, second.stop_reason)
        self.assertEqual(first.generation, second.generation)
        for one, other in zip(first.population, second.population):
            np.testing.assert_array_equal(one.genes, other.genes)
            self.assertAlmostEqual(one.fitness, other.fitness)

    def test_every_way_to_evaluate_gives_the_same_result(self):
        expected = run_population(ScaledSphere(3))
        for evaluator, workers in [
            (ScaledSphere(3), 2),
            (BatchSphere(3), 1),
            (BatchSphere(3), 2),
        ]:
            with self.subTest(evaluator=type(evaluator).__name__, workers=workers):
                self.assert_same_run(
                    expected, run_population(evaluator, workers=workers)
                )

    def test_functions_can_be_evaluated_in_several_processes(self):
        self.assert_same_run(run_population(sphere), run_population(sphere, workers=2))

    def test_continue_running_with_several_processes(self):
        populations = []
        for workers in [1, 2]:
            population = run_population(
                sphere, workers=workers, max_generations=3, crossover="blend"
            )
            population.continue_running(3)
            self.assertEqual(population.generation, 7)
            populations.append(population)
        self.assert_same_run(*populations)

    def test_workers_are_other_processes(self):
        for workers, expected in [(1, True), (2, False)]:
            with self.subTest(workers=workers):
                population = run_population(
                    ProcessId(), workers=workers, max_generations=1
                )
                processes = {ind.fitness for ind in population.population}
                self.assertEqual(os.getpid() in processes, expected)

    def test_more_workers_than_individuals(self):
        population = run_population(
            sphere, workers=3, population_size=2, max_generations=1
        )
        self.assertEqual(len(population.population), 2)

    def test_errors_of_the_evaluator_are_raised(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                self.assertRaises(
                    ZeroDivisionError, run_population, fail, workers=workers
                )

    def test_batch_with_wrong_shape_is_rejected(self):
        self.assertRaises(ValueError, run_population, WrongBatchSphere(1))

    def test_batch_is_optional(self):
        genes = np.array([[1, 2], [3, 4]])
        np.testing.assert_array_equal(
            ScaledSphere(2).calculate_fitness_batch(genes), [10, 50]
        )

    def test_invalid_workers_are_rejected(self):
        self.assertRaises(ValueError, build_config, workers=0)


class TestChunks(TestCase):
    def get_chunk_sizes(self, evaluator, numbers, workers=2):
        """Evaluate several times and get the sizes of the chunks of each one."""
        sizes = []
        with FitnessEvaluator(evaluator, workers) as fitness_evaluator:
            original = fitness_evaluator._map

            def record(function, items, deadline):
                sizes.append([len(item) for item in items])
                return original(function, items, deadline)

            fitness_evaluator._map = record
            for number in numbers:
                genes = [np.full(3, float(i)) for i in range(number)]
                fitness = [value for value, _, _ in fitness_evaluator(genes)]
                self.assertEqual(fitness, [3 * i**2 for i in range(number)])
        return sizes

    def test_slow_solutions_are_sent_one_by_one(self):
        sizes = self.get_chunk_sizes(slow_sphere, [20, 30])
        self.assertEqual(sizes, [[1] * 20, [1] * 30])

    def test_fast_solutions_are_sent_together(self):
        first, second = self.get_chunk_sizes(sphere, [160, 160])
        self.assertEqual(first, [1] * 160)
        self.assertGreater(second[0], 1)

    def test_big_populations_are_never_sent_one_by_one_without_knowing_the_time(self):
        sizes = self.get_chunk_sizes(sphere, [2000])
        self.assertEqual(sizes, [[10] * 200])

    def test_batches_are_always_sent_together(self):
        sizes = self.get_chunk_sizes(BatchSphere(1), [16, 16])
        self.assertEqual(sizes, [[2] * 8] * 2)

    def test_size_depends_on_the_time(self):
        for seconds, expected in [(0.0, 25), (1e-5, 25), (1e-3, 10), (4e-3, 3), (1, 1)]:
            with self.subTest(seconds=seconds):
                evaluator = FitnessEvaluator(sphere, workers=2)
                evaluator._seconds_per_solution = seconds
                self.assertEqual(evaluator._get_chunk_size(200), expected)
