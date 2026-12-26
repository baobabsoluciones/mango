import tempfile
import time
from itertools import product
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mango_genetic.config import LSHADE, Binary, GeneticConfig, Real
from mango_genetic.population import Islands, Population
from mango_genetic.problem import Problem
from mango_genetic.shared.l_shade import DifferentialEvolution
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_backup import get_state

ROTATION = np.linalg.qr(np.random.default_rng(0).normal(size=(5, 5)))[0]


def sphere(x):
    return float(((x - 1) ** 2).sum())


def rotated_ellipsoid(x):
    return float(((x - 1) @ ROTATION) ** 2 @ 10.0 ** np.arange(5))


class Constrained(Problem):
    def calculate_fitness(self, x):
        return float(x.sum())

    def calculate_violation(self, x):
        return {"product": 1 - x[0] * x[1], "sign": -x.min()}


def build_population(evaluator=sphere, initial_solutions=None, **changes):
    config = GeneticConfig(
        **{
            "objective": "min",
            "encoding": Real(length=5, lower=-5, upper=5),
            "algorithm": "l-shade",
            "max_generations": 200,
            "seed": 1,
            **changes,
        }
    )
    return Population(config, evaluator, initial_solutions)


def run_population(*args, **changes):
    population = build_population(*args, **changes)
    population.run()
    return population


def get_possible_children(genes, position, scale, number_of_best, archive=()):
    """
    Calculate all the children of a solution with one gene, without any bounds.

    The first solutions have to be the best ones.
    """
    everyone = [*genes, *archive]
    own = genes[position]
    return {
        own + scale * (genes[best] - own + genes[first] - everyone[second])
        for best, first, second in product(
            range(number_of_best), range(len(genes)), range(len(everyone))
        )
        if position not in (first, second) and first != second
    }


class TestDifferentialEvolution(TestCase):
    def setUp(self):
        self.random = RandomSource(0)
        self.genes = self.random.numpy.uniform(-1, 1, (30, 4))
        self.bounds = -1, 1

    def create(self, evolution):
        order = np.arange(len(self.genes))
        return evolution.create(self.genes, order, self.bounds, self.random)

    def test_children(self):
        evolution = DifferentialEvolution(LSHADE(), 4)
        for _ in range(20):
            children = self.create(evolution)
            self.assertEqual(children.shape, (30, 4))
            self.assertTrue(((children >= -1) & (children <= 1)).all())
            self.assertTrue((children != self.genes).any(axis=1).all())

    def test_children_are_the_expected_combinations(self):
        genes = 4.0 ** np.arange(5)
        archive = 4.0 ** np.arange(5, 7)
        for best_share, number_of_best in [(0.01, 2), (0.6, 3)]:
            with self.subTest(best_share=best_share):
                config = LSHADE(best_share=best_share)
                evolution = DifferentialEvolution(config, 1)
                evolution._archive = archive[:, None]
                found = [set() for _ in genes]
                for _ in range(3000):
                    children = evolution.create(
                        genes[:, None], np.arange(5), (-1e9, 1e9), self.random
                    )
                    steps = (children[:, 0] - genes) / evolution._used[0]
                    for values, step in zip(found, steps):
                        values.add(round(step))
                for i, values in enumerate(found):
                    expected = get_possible_children(
                        genes, i, 1, number_of_best, archive
                    )
                    self.assertEqual(values, {child - genes[i] for child in expected})

    def test_children_out_of_bounds_are_between_the_bound_and_the_parent(self):
        genes = np.array([1.0, 1.4, 2.6, 3.0])
        evolution = DifferentialEvolution(LSHADE(), 1)
        repaired = set()
        for _ in range(300):
            children = evolution.create(
                genes[:, None], np.arange(4), (1, 3), self.random
            )[:, 0]
            for i, child in enumerate(children):
                expected = set()
                for value in get_possible_children(
                    genes, i, evolution._used[0][i], number_of_best=2
                ):
                    if value < 1:
                        value = (genes[i] + 1) / 2
                        repaired.add((i, "lower"))
                    elif value > 3:
                        value = (genes[i] + 3) / 2
                        repaired.add((i, "upper"))
                    expected.add(value)
                self.assertLess(min(abs(value - child) for value in expected), 1e-9)
        self.assertGreater(len(repaired), 4)

    def test_random_parameters(self):
        evolution = DifferentialEvolution(LSHADE(), 1)
        genes = np.zeros((5000, 1))
        for center in [0.0, 0.5, 1.0]:
            with self.subTest(center=center):
                evolution._scales[:] = evolution._rates[:] = center
                evolution.create(genes, np.arange(5000), self.bounds, self.random)
                scales, rates = evolution._used
                self.assertTrue(((scales > 0) & (scales <= 1)).all())
                self.assertTrue(((rates >= 0) & (rates <= 1)).all())
                if center == 0.5:
                    below = 0.5 - np.arctan(5) / np.pi
                    shares = below + (1 - below) * np.array([0.25, 0.5, 0.75])
                    np.testing.assert_allclose(
                        np.quantile(scales, [0.25, 0.5, 0.75]),
                        0.5 + 0.1 * np.tan(np.pi * (shares - 0.5)),
                        atol=0.02,
                    )
                    self.assertAlmostEqual(rates.std(), 0.1, delta=0.01)
                else:
                    self.assertAlmostEqual((rates == center).mean(), 0.5, delta=0.05)
        self.assertAlmostEqual((scales == 1).mean(), 0.5, delta=0.05)

    def test_infinite_improvements(self):
        for finite, weights in [([], [1, 1]), ([2, 4], [0.5, 1, 1, 1])]:
            with self.subTest(finite=finite):
                evolution = DifferentialEvolution(LSHADE(), 4)
                self.create(evolution)
                scales, rates = (used[: len(weights)] for used in evolution._used)
                improvements = np.zeros(30)
                improvements[: len(weights)] = [*finite, np.inf, np.inf]
                evolution.learn(improvements, self.genes, self.random)
                expected = (weights * scales**2).sum() / (weights * scales).sum()
                self.assertAlmostEqual(evolution._scales[0], expected)

    def test_children_of_equal_solutions(self):
        self.genes[:] = 0.5
        children = self.create(DifferentialEvolution(LSHADE(), 4))
        np.testing.assert_array_equal(children, self.genes)

    def test_out_of_bounds(self):
        genes = np.array([[0.0], [0.4], [0.8], [1.0]])
        evolution = DifferentialEvolution(LSHADE(), 1)
        for _ in range(50):
            children = evolution.create(genes, np.arange(4)[::-1], (0, 1), self.random)
            self.assertTrue(((children >= 0) & (children <= 1)).all())

    def test_memory(self):
        evolution = DifferentialEvolution(LSHADE(memory_size=2), 4)
        self.create(evolution)
        scales, rates = evolution._used
        improvements = np.zeros(30)
        improvements[[3, 7]] = 1, 3
        evolution.learn(improvements, self.genes, self.random)
        for memory, used in [(evolution._scales, scales), (evolution._rates, rates)]:
            expected = (used[3] ** 2 + 3 * used[7] ** 2) / (used[3] + 3 * used[7])
            np.testing.assert_allclose(memory, [expected, 0.5])
        np.testing.assert_array_equal(evolution._archive, self.genes[[3, 7]])

        evolution.learn(np.zeros(30), self.genes, self.random)
        self.assertEqual(evolution._position, 1)
        improvements[7] = np.inf
        evolution.learn(improvements, self.genes, self.random)
        self.assertTrue(np.isfinite(evolution._scales).all())
        self.assertEqual(evolution._position, 0)

    def test_memory_positions(self):
        evolution = DifferentialEvolution(LSHADE(memory_size=3), 4)
        for position in [1, 2, 0, 1]:
            self.create(evolution)
            evolution.learn(np.ones(30), self.genes, self.random)
            self.assertEqual(evolution._position, position)

    def test_children_with_only_one_changed_gene(self):
        evolution = DifferentialEvolution(LSHADE(memory_size=1), 4)
        evolution._rates[:] = -10
        children = self.create(evolution)
        self.assertEqual(set((children != self.genes).sum(axis=1)), {1})
        evolution.learn(np.ones(30), self.genes, self.random)
        self.assertEqual(evolution._rates.tolist(), [0])

    def test_archive_size(self):
        evolution = DifferentialEvolution(LSHADE(archive_rate=0.5), 4)
        for _ in range(3):
            self.create(evolution)
            evolution.learn(np.ones(30), self.genes, self.random)
        self.assertEqual(len(evolution._archive), 15)


class TestLSHADE(TestCase):
    def test_improvements_of_the_children(self):
        for objective, sign in [("min", 1), ("max", -1)]:
            with self.subTest(objective=objective):
                population = build_population(
                    lambda x: sign * sphere(x), objective=objective, max_generations=5
                )
                learn = DifferentialEvolution.learn
                received = []

                def check(evolution, improvements, genes, random):
                    expected = [
                        max(sphere(parent.genes) - sphere(child.genes), 0)
                        for parent, child in zip(
                            population.population, population.offspring
                        )
                    ]
                    np.testing.assert_allclose(improvements, expected)
                    received.append(np.count_nonzero(improvements))
                    learn(evolution, improvements, genes, random)

                with patch.object(DifferentialEvolution, "learn", check):
                    population.run()
                self.assertEqual(len(received), 5)
                self.assertTrue(all(received))

    def test_optimum_is_found(self):
        for evaluator in [sphere, rotated_ellipsoid]:
            with self.subTest(evaluator=evaluator.__name__):
                population = run_population(evaluator)
                self.assertLess(population.best.fitness, 1e-6)
                np.testing.assert_allclose(population.best.genes, 1, atol=1e-2)

    def test_maximize(self):
        expected = run_population()
        population = run_population(lambda x: -sphere(x), objective="max")
        self.assertEqual(population.best.fitness, -expected.best.fitness)

    def test_best_never_gets_worse(self):
        population = run_population(max_generations=50)
        for name in ["best_fitness", "mean_fitness", "worst_fitness"]:
            values = [record[name] for record in population.history]
            self.assertEqual(values, sorted(values, reverse=True))
        self.assertIn(population.best, population.population)

    def test_population_size(self):
        population = run_population(max_generations=43)
        sizes = [record["population_size"] for record in population.history]
        self.assertEqual(sizes, [90 - 2 * i for i in range(44)])
        self.assertEqual(len(population.population), 4)

        population = run_population(max_evaluations=1000, population_size=50)
        self.assertEqual(population.history[-1]["evaluations"], 1000)
        self.assertEqual(population.stop_reason, "max_evaluations")
        self.assertEqual(len(population.population), 4)

    def test_progress(self):
        population = build_population(time_limit=100, max_evaluations=1000)
        population.generation = 20
        self.assertEqual(population._get_progress(), 0.1)
        population._count_evaluations = 300
        self.assertEqual(population._get_progress(), 0.3)
        population._deadline = time.monotonic() + 40
        self.assertAlmostEqual(population._get_progress(), 0.6, delta=0.1)
        population._deadline = time.monotonic() - 1
        self.assertEqual(population._get_progress(), 1)

    def test_bounds_and_fixed_genes(self):
        encoding = Real(length=3, lower=[2, 0, -1], upper=[3, 0, 0])
        population = run_population(encoding=encoding)
        np.testing.assert_allclose(population.best.genes, [2, 0, 0], atol=1e-3)

    def test_initial_solutions(self):
        population = run_population(sphere, [np.ones(5)], max_generations=2)
        self.assertEqual(population.best.fitness, 0)

    def test_constraints(self):
        population = run_population(Constrained(), max_generations=300)
        self.assertTrue(population.best.is_feasible)
        self.assertAlmostEqual(population.best.fitness, 2, places=2)

    def test_priorities(self):
        population = run_population(
            lambda x: (round(abs(x[0])), sphere(x)),
            objective=("min", "min"),
            several_objectives="priority",
        )
        self.assertEqual(population.best.fitness[0], 0)
        self.assertAlmostEqual(population.best.genes[0], 0.5, places=2)
        np.testing.assert_allclose(population.best.genes[1:], 1, atol=1e-2)

    def test_failures(self):
        def evaluate(x):
            if x[0] > 4:
                raise RuntimeError("wrong solution")
            return sphere(x)

        with self.assertLogs("mango_genetic", "WARNING"):
            population = run_population(evaluate, on_error="discard")
        self.assertLess(population.best.fitness, 1e-6)

    def test_local_search_and_repair(self):
        population = run_population(
            repair=lambda x: np.round(x, 2),
            local_search=lambda x: np.where(x > 1, x - 0.01, x + 0.01),
        )
        self.assertAlmostEqual(population.best.fitness, 0, places=3)
        np.testing.assert_allclose(
            population.best.genes, np.round(population.best.genes, 2)
        )

    def test_workers(self):
        expected = run_population(max_generations=10)
        population = run_population(max_generations=10, workers=2)
        np.testing.assert_array_equal(population.best.genes, expected.best.genes)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            expected = build_population(max_generations=40)
            stopped = build_population(
                max_generations=40,
                on_generation=lambda p: p.generation == 21 and p.cancel(),
            )
            for one in [expected, stopped]:
                one.run()
            self.assertEqual(stopped.generation, 21)
            stopped.save(path)
            resumed = Population.load(path, expected.config, sphere)
            self.assertEqual(resumed.population_size, len(resumed.population))
            resumed.run()
            self.assertEqual(get_state(resumed), get_state(expected))

            size = {"population_size": 90}
            other = build_population(algorithm="genetic", crossover="sbx", **size)
            self.assertRaises(ValueError, Population.load, path, other.config, sphere)
            other = build_population(algorithm=LSHADE(memory_size=3))
            self.assertRaises(ValueError, Population.load, path, other.config, sphere)

    def test_continue_running(self):
        population = run_population(max_generations=20)
        fitness = population.best.fitness
        population.continue_running(20)
        self.assertEqual(len(population.population), 4)
        self.assertLessEqual(population.best.fitness, fitness)


class TestConfiguration(TestCase):
    def test_shortcuts(self):
        for algorithm in ["l-shade", LSHADE, LSHADE(), {"type": "l-shade"}]:
            config = build_population(algorithm=algorithm).config
            self.assertEqual(config.algorithm, LSHADE())
            self.assertEqual(config.population_size, 90)

    def test_incompatible_parameters_are_rejected(self):
        for changes in [
            {"crossover": "sbx"},
            {"mutation": "polynomial"},
            {"selection": "rank"},
            {"replacement": "elitist"},
            {"offspring_size": 10},
            {"avoid_duplicates": True},
            {"encoding": Binary(length=5)},
            {"objective": ("min", "min")},
            {"population_size": 3},
            {"algorithm": "other"},
            {"algorithm": LSHADE(final_population_size=91)},
            {"algorithm": "genetic"},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_population, **changes)
        with self.assertRaises(ValueError):
            Islands(build_population().config, sphere)
