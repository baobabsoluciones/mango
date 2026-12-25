from random import seed
from unittest import TestCase

import numpy as np
from mango.benchmark.optimization import (
    ackley,
    inverted_griewank,
    levy,
    rastrigin,
    cross_in_tray,
    schwefel,
)
from mango.benchmark.optimization import bukin_function_6
from mango.benchmark.optimization import dolan_function_no2

from mango_genetic.config import GeneticConfig
from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.problem import Problem
from mango_genetic.tests.const import normalize_path


class TestIndividual(TestCase):
    def setUp(self):
        seed(42)
        np.random.seed(42)

    def tearDown(self):
        pass

    def test_individual(self):
        config = GeneticConfig.from_toml(normalize_path("./data/test_ackley.toml"))
        individual = Individual(config=config)
        self.assertEqual(individual.encoding, "real")
        self.assertEqual(individual.min_bound, -32.768)
        self.assertEqual(individual.max_bound, 32.768)
        self.assertEqual(individual.gene_length, 100)
        self.assertIsNone(individual.fitness)
        self.assertIsNone(individual.genes)
        self.assertIsNone(individual.parents_idx)
        self.assertEqual(individual.idx, 0)

    def test_create_random_individual(self):
        config = GeneticConfig.from_toml(normalize_path("./data/test_ackley.toml"))
        individual = Individual.create_random_individual(1, config)
        self.assertEqual(individual.encoding, "real")
        self.assertEqual(individual.min_bound, -32.768)
        self.assertEqual(individual.max_bound, 32.768)
        self.assertEqual(individual.gene_length, 100)
        self.assertIsNone(individual.fitness)
        self.assertIsNotNone(individual.genes)
        self.assertIsNone(individual.parents_idx)
        self.assertEqual(individual.idx, 1)
        self.assertIsNotNone(individual._hash)

    def test_mutate_individual(self):
        config = GeneticConfig.from_toml(normalize_path("./data/test_ackley.toml"))
        individual = Individual.create_random_individual(1, config)
        old_individual = individual.copy()
        old_hash = individual._hash
        individual.mutate(mutation_prob=0.8)
        self.assertNotEqual(old_hash, individual._hash)
        self.assertFalse(old_individual == individual)


class TestBaseGeneticAlgorithms(TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_ackley(self):
        seed(42)
        np.random.seed(42)
        config = GeneticConfig.from_toml(normalize_path("./data/test_ackley.toml"))
        population = Population(config, ackley)
        population.run()
        best_idx = 15016

        self.assertEqual(population.best.fitness, 4.744205706207385)
        self.assertEqual(population.best.idx, best_idx)

    def test_bukin(self):
        seed(23)
        np.random.seed(23)
        config = GeneticConfig.from_toml(normalize_path("./data/test_bukin.toml"))
        population = Population(config, bukin_function_6)
        population.run()

        solution = np.array([4.96551217, 0.24655367])

        self.assertAlmostEqual(population.best.fitness, 0.45686631090361407)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])

    def test_continue_running(self):
        seed(34)
        np.random.seed(34)
        config = GeneticConfig.from_toml(normalize_path("./data/test_schwefel.toml"))

        population = Population(config, schwefel)
        population.run()

        solution = np.array(
            [
                408.13229335,
                426.40344476,
                400.68298844,
                -300.70389625,
                428.76854404,
                -293.70795671,
                414.52276939,
                414.53043413,
                419.37871927,
                391.33552802,
            ]
        )

        self.assertAlmostEqual(population.best.fitness, 444.8141071010941)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])

        population.continue_running(100)

        solution = np.array(
            [
                410.24510915,
                425.87479563,
                400.68276399,
                420.71822559,
                423.77159484,
                424.41816234,
                420.97653647,
                414.53214807,
                420.30203778,
                421.90554722,
            ]
        )

        self.assertAlmostEqual(population.best.fitness, 75.72409228901779)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])

    def test_cross_in_tray(self):
        seed(33)
        np.random.seed(33)
        config = GeneticConfig.from_toml(
            normalize_path("./data/test_cross_in_tray.toml")
        )
        population = Population(config, cross_in_tray)
        population.run()

        solution = np.array([-1.32987155, 1.30953959])

        self.assertAlmostEqual(population.best.fitness, -2.0623934710592)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])

    def test_custom_problem(self):
        class CustomProblem(Problem):
            def __init__(self):
                super().__init__()

            def calculate_fitness(self, x):
                return dolan_function_no2(x)

        seed(38)
        np.random.seed(38)
        config = GeneticConfig.from_toml(
            normalize_path("./data/test_custom_problem.toml")
        )
        problem = CustomProblem()

        population = Population(config, problem)
        population.run()

        solution = np.array(
            [99.18592483, 96.15737176, 98.39969786, -82.72070035, 3.04228211]
        )

        self.assertAlmostEqual(population.best.fitness, -506.9909063636027)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])

    def test_rastrigin_20d(self):
        seed(25)
        np.random.seed(25)
        config = GeneticConfig.from_toml(normalize_path("./data/test_rastrigin.toml"))

        population = Population(config, rastrigin)
        population.run()
        self.assertEqual(population.stop_reason, "diversity")

        solution = np.array(
            [
                -0.03509818,
                -1.18507114,
                -1.05262568,
                0.07947124,
                1.04408277,
                -0.9289387,
                -0.08420811,
                -1.04297262,
                -0.01070203,
                -0.98883399,
            ]
        )

        self.assertAlmostEqual(population.best.fitness, 17.721605349011696)
        for position, value in enumerate(population.best.genes):
            self.assertAlmostEqual(value, solution[position])


class TestInvertedFunctionsGenetic(TestCase):
    def setUp(self) -> None:
        pass

    def tearDown(self) -> None:
        pass

    def test_inverted_griewank(self):
        seed(2)
        np.random.seed(2)
        config = GeneticConfig.from_toml(
            normalize_path("./data/test_inverted_griewank_10d.toml")
        )
        population = Population(config, inverted_griewank)
        population.run()

        # Verify the algorithm completed successfully
        self.assertIsNotNone(population.best)
        self.assertIsNotNone(population.best.fitness)
        self.assertIsNotNone(population.best.genes)

        # Verify genes are within bounds (config specifies -10 to 10)
        self.assertEqual(len(population.best.genes), 10)
        genes_in_bounds = np.all(population.best.genes >= -10) and np.all(
            population.best.genes <= 10
        )
        self.assertTrue(
            genes_in_bounds, f"Genes out of bounds: {population.best.genes}"
        )

        # For inverted_griewank (maximization), the global maximum is 0 at [0,0,...,0]
        # Any valid result should be <= 0, and closer to 0 is better
        # We check that the fitness is reasonable (negative or zero, and not too far from optimal)
        fitness = population.best.fitness
        self.assertLessEqual(
            fitness,
            0.1,
            f"Fitness should be <= 0.1 for inverted_griewank maximization, got {fitness}",
        )
        self.assertGreaterEqual(
            fitness,
            -10.0,
            f"Fitness should be >= -10.0 for a reasonable solution, got {fitness}",
        )

        # Verify fitness matches the function evaluation
        expected_fitness = inverted_griewank(population.best.genes)
        self.assertAlmostEqual(
            population.best.fitness,
            expected_fitness,
            places=10,
            msg="Stored fitness should match function evaluation",
        )


class TestBiggerComplexGenetic(TestCase):
    def setUp(self):
        pass

    def tearDown(self):
        pass

    def test_bigger_genomes(self):
        seed(100)
        np.random.seed(100)
        config = GeneticConfig.from_toml(normalize_path("./data/test_levy.toml"))

        population = Population(config, levy)
        population.run()

        self.assertAlmostEqual(population.best.fitness, 26.70901393692438)
