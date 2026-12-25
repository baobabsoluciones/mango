import random
import time
from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.tests.test_operators import build_config, sphere

CROSSOVERS = ["mask", "blend", "one-split", "two-split", "linear", "flat", "gaussian"]


def run_population(evaluator=sphere, initial_solutions=None, **changes):
    population = Population(
        build_config(**changes), evaluator, initial_solutions=initial_solutions
    )
    population.run()
    return population


def get_genes(population):
    return np.array([ind.genes for ind in population.population])


class TestSeed(TestCase):
    def test_same_seed_gives_the_same_result(self):
        for crossover in CROSSOVERS:
            with self.subTest(crossover=crossover):
                first = run_population(seed=1, crossover=crossover)
                second = run_population(seed=1, crossover=crossover)
                other = run_population(seed=2, crossover=crossover)
                np.testing.assert_array_equal(get_genes(first), get_genes(second))
                self.assertFalse(np.array_equal(get_genes(first), get_genes(other)))

    def test_seed_is_independent_of_the_global_generators(self):
        for encoding in ["real", "integer", "binary"]:
            for replacement in ["elitist-stochastic", "random"]:
                with self.subTest(encoding=encoding, replacement=replacement):
                    changes = {
                        "encoding": encoding,
                        "replacement": replacement,
                        "gene_min_value": 0,
                        "gene_max_value": 1 if encoding == "binary" else 9,
                        "gene_length": 30,
                        "seed": 0,
                    }
                    expected = run_population(**changes)

                    def noisy(genes):
                        random.random()
                        np.random.random()
                        return sphere(genes)

                    result = run_population(noisy, **changes)
                    np.testing.assert_array_equal(
                        get_genes(expected), get_genes(result)
                    )

    def test_seed_does_not_change_the_global_generators(self):
        random.seed(5)
        np.random.seed(5)
        expected = random.random(), np.random.random()
        random.seed(5)
        np.random.seed(5)
        run_population(seed=1)
        self.assertEqual((random.random(), np.random.random()), expected)

    def test_without_seed_the_global_generators_are_used(self):
        for seed in [None, -1]:
            with self.subTest(seed=seed):
                results = []
                for _ in range(2):
                    random.seed(5)
                    np.random.seed(5)
                    results.append(get_genes(run_population(seed=seed)))
                np.testing.assert_array_equal(*results)


class TestStopConditions(TestCase):
    def test_max_generations(self):
        population = run_population(seed=1, max_generations=3)
        self.assertEqual(population.stop_reason, "max_generations")
        population.continue_running(2)
        self.assertEqual(population.stop_reason, "max_generations")
        self.assertEqual(population.generation, 6)

    def test_time_limit(self):
        def slow(genes):
            time.sleep(0.001)
            return sphere(genes)

        start = time.monotonic()
        population = run_population(
            slow, seed=1, max_generations=100000, time_limit=0.3
        )
        self.assertEqual(population.stop_reason, "time_limit")
        self.assertGreaterEqual(time.monotonic() - start, 0.3)
        self.assertLess(time.monotonic() - start, 5)
        self.assertIsNotNone(population.best)

    def test_time_limit_shorter_than_the_first_evaluation(self):
        population = run_population(seed=1, crossover="blend", time_limit=1e-9)
        self.assertEqual(population.stop_reason, "time_limit")
        fitness = [ind.fitness for ind in population.population]
        self.assertEqual(population.best.fitness, min(fitness))
        genes = get_genes(population)
        population._time_limit = 0
        population.continue_running(0)
        self.assertEqual(population.stop_reason, "max_generations")
        self.assertLess(population.best.fitness, min(map(sphere, genes)))

    def test_stagnation(self):
        optimum = np.zeros(10)
        for objective, sign in [("min", 1), ("max", -1)]:
            with self.subTest(objective=objective):
                population = run_population(
                    lambda genes: sign * sphere(genes),
                    [optimum],
                    seed=1,
                    crossover="blend",
                    max_stagnation=4,
                    optimization_objective=objective,
                )
                self.assertEqual(population.stop_reason, "stagnation")
                self.assertEqual(population.generation, 5)
                population.continue_running(1)
                self.assertEqual(population.generation, 9)

    def test_convergence_does_not_raise(self):
        population = run_population(lambda genes: 1.0, seed=1)
        self.assertEqual(population.stop_reason, "diversity")
        self.assertEqual(population.best.fitness, 1)

    def test_convergence_of_the_genes_does_not_raise(self):
        solutions = np.zeros((20, 10))
        population = run_population(initial_solutions=solutions, seed=1)
        self.assertEqual(population.stop_reason, "diversity")
        self.assertEqual(len(population.offspring), 0)
        self.assertEqual(population.best.fitness, 0)

    def test_invalid_values_are_rejected(self):
        for name, value in [
            ("seed", "abc"),
            ("time_limit", -1),
            ("max_stagnation", 1.5),
            ("offspring_size", 0),
        ]:
            with self.subTest(parameter=name):
                self.assertRaises(ValueError, build_config, **{name: value})


class TestInitialSolutions(TestCase):
    def test_initial_solutions_are_in_the_first_population(self):
        for encoding, solutions in [
            ("real", [[0.5] * 10, [-1.5] * 10]),
            ("integer", [[2] * 10, [-1] * 10]),
        ]:
            with self.subTest(encoding=encoding):
                population = Population(
                    build_config(encoding=encoding), sphere, initial_solutions=solutions
                )
                population.init_population()
                genes = get_genes(population)
                self.assertEqual(genes.shape, (20, 10))
                np.testing.assert_array_equal(genes[:2], solutions)
                self.assertEqual(len(np.unique(genes, axis=0)), 20)
                self.assertEqual(
                    [ind.idx for ind in population.population], list(range(1, 21))
                )

    def test_result_is_not_worse_than_the_initial_solution(self):
        solution = np.full(10, 0.01)
        for replacement in ["random", "only-offspring", "elitist"]:
            with self.subTest(replacement=replacement):
                population = run_population(
                    initial_solutions=[solution], seed=1, replacement=replacement
                )
                self.assertLessEqual(population.best.fitness, sphere(solution))
        np.testing.assert_array_equal(solution, np.full(10, 0.01))

    def test_invalid_solutions_are_rejected(self):
        for name, encoding, solutions in [
            ("too many", "real", np.zeros((21, 10))),
            ("wrong length", "real", [np.zeros(9)]),
            ("out of bounds", "real", [np.full(10, 6)]),
            ("not a number", "real", [np.full(10, np.nan)]),
            ("decimals", "integer", [np.full(10, 0.5)]),
        ]:
            with self.subTest(name):
                config = build_config(encoding=encoding)
                self.assertRaises(ValueError, Population, config, sphere, solutions)
