import os
from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.problem import Problem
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
