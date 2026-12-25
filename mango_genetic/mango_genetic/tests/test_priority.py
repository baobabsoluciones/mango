import tempfile
from itertools import product
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import Elitism, Uniform
from mango_genetic.population import Islands, Population
from mango_genetic.problem import Problem
from mango_genetic.tests.test_backup import get_state
from mango_genetic.tests.test_operators import build_config

COSTS = np.array([4, 7, 9, 5, 4, 11, 6, 8])
VALUES = np.array([5, 9, 4, 14, 3, 12, 2, 8])
SOLUTIONS = np.array(list(product([0, 1], repeat=8)))


class SizeAndCost(Problem):
    """Reach a value of 30 with as few elements as possible, and the lowest cost."""

    def calculate_fitness(self, x):
        return x.sum(), x @ COSTS

    def calculate_violation(self, x):
        return 30 - x @ VALUES


class MaximizedSizeAndCost(SizeAndCost):
    def calculate_fitness(self, x):
        return -x.sum(), x @ COSTS


def get_optimum(first=SOLUTIONS.sum(axis=1), second=SOLUTIONS @ COSTS):
    feasible = SOLUTIONS @ VALUES >= 30
    return min(zip(first[feasible].tolist(), second[feasible].tolist()))


def build_population(evaluator=None, **changes):
    config = build_config(
        **{
            "seed": 1,
            "encoding": "binary",
            "length": 8,
            "objective": ("min", "min"),
            "several_objectives": "priority",
            "max_generations": 40,
            **changes,
        }
    )
    return Population(config, evaluator or SizeAndCost())


class TestPriority(TestCase):
    def test_optimum_is_found(self):
        for changes in [
            {"selection": "tournament"},
            {"selection": "rank"},
            {"selection": "order"},
            {"selection": "roulette"},
            {"selection": Elitism(size=10)},
            {"replacement": "elitist-stochastic"},
            {"replacement": "random"},
            {"replacement": "only-offspring"},
        ]:
            with self.subTest(**changes):
                population = build_population(**changes)
                population.run()
                self.assertEqual(population.best.fitness, get_optimum())
                self.assertEqual(population.history[-1]["best_fitness"], get_optimum())

    def test_directions(self):
        population = build_population(MaximizedSizeAndCost(), objective=("max", "min"))
        population.run()
        size, cost = get_optimum()
        self.assertEqual(population.best.fitness, (-size, cost))

    def test_order_of_the_objectives(self):
        population = build_population(lambda x: (-(x @ VALUES), x @ COSTS))
        population.run()
        self.assertEqual(population.best.fitness, (-VALUES.sum(), COSTS.sum()))

    def test_individuals_are_sorted(self):
        population = build_population(objective=("min", "max", "min"))
        fitness = [(2, 1, 1), (1, 5, 9), (1, 5, 3), (1, 6, 9), (0, 0, 0), (1, 5, 3)]
        population.init_population()
        individuals = population.population[: len(fitness)]
        for ind, values in zip(individuals, fitness):
            ind.fitness = values
        individuals[4].violation = 1.0
        order = population._best_first(individuals)
        self.assertEqual(order.tolist(), [3, 2, 5, 1, 0, 4])
        comparable = population._get_comparable_fitness(individuals)
        self.assertEqual(comparable.tolist(), [3, 2, 1, 0, 4, 1])
        self.assertTrue(population._is_better(individuals[3], individuals[2]))
        self.assertFalse(population._is_better(individuals[2], individuals[5]))

    def test_same_result_as_a_big_weight(self):
        costs = COSTS + 1 / 2.0 ** np.arange(4, 12)
        expected = build_population(
            lambda x: float(100 * x.sum() + x @ costs + (x @ VALUES < 30) * 1e4),
            objective="min",
            several_objectives="pareto",
        )
        population = build_population(
            lambda x: (x.sum() + (x @ VALUES < 30) * 100, x @ costs)
        )
        for one in [expected, population]:
            one.run()
        np.testing.assert_array_equal(
            [ind.genes for ind in expected.population],
            [ind.genes for ind in population.population],
        )

    def test_stagnation(self):
        population = build_population(max_stagnation=5, max_generations=1000)
        population.run()
        self.assertEqual(population.stop_reason, "stagnation")

    def test_automatic_operators(self):
        population = build_population(
            lambda x: (int(x[0] > 4), float(np.abs(x - np.arange(8)).sum())),
            encoding="permutation",
            crossover="auto",
            mutation="auto",
        )
        population.run()
        self.assertEqual(population.best.fitness[0], 0)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            population = build_population(max_generations=3)
            population.run()
            population.save(path)
            resumed = Population.load(path, population.config, SizeAndCost())
            self.assertEqual(get_state(resumed), get_state(population))
            for one in [population, resumed]:
                one.continue_running(5)
            self.assertEqual(get_state(resumed), get_state(population))
            other = build_population(several_objectives="pareto").config
            self.assertRaises(ValueError, Population.load, path, other, SizeAndCost())

    def test_islands(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            config = build_population(backup=path, log_interval=1).config
            islands = Islands(config, SizeAndCost(), number=2, interval=10)
            with self.assertLogs("mango_genetic", "INFO"):
                islands.run()
            self.assertEqual(islands.best.fitness, get_optimum())
            resumed = Islands.load(path, config, SizeAndCost())
            self.assertEqual(resumed.history, islands.history)
            self.assertEqual(resumed.best.fitness, islands.best.fitness)

    def test_incompatible_parameters_are_rejected(self):
        for changes in [
            {"objective": "min"},
            {"target_fitness": 3},
            {"reference_point": (1, 1)},
            {"mutation": Uniform(adapt_every=3)},
            {"several_objectives": "other"},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_population, **changes)
        self.assertRaises(ValueError, build_population(lambda x: 1).run)
