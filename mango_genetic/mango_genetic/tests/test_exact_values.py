import os
import time
from unittest import TestCase

import numpy as np

from mango_genetic.config import Blend, Gaussian, LocalSearch, Uniform
from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.pareto import get_crowding_distance
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import (
    build_config,
    build_individuals,
    build_population,
    sphere,
)

FIRST = np.array([1.0, 6.0, -2.0, 0.5])
SECOND = np.array([3.0, 2.0, -7.0, 0.5])
LOW, HIGH = np.minimum(FIRST, SECOND), np.maximum(FIRST, SECOND)


def get_children(crossover, first=FIRST, second=SECOND, offspring_size=4000, **changes):
    """
    Cross two parents many times.

    :return: matrix with the genes of one child in each row
    """
    config = build_config(
        **{
            "seed": 1,
            "length": len(first),
            "lower": -100,
            "upper": 100,
            "crossover": crossover,
            "offspring_size": offspring_size,
            **changes,
        }
    )
    population = Population(config, sphere)
    parents = tuple(
        Individual(genes=np.array(g), config=config) for g in [first, second]
    )
    population._select_parents = lambda: parents
    population.crossover()
    return np.array([child.genes for child in population.offspring])


def get_process(genes):
    return np.full(len(genes), float(os.getpid()))


def distance_to_process(genes):
    return 0.0 if np.all(genes == genes[0]) else 1.0


class TestCrossoverValues(TestCase):
    def test_linear(self):
        np.testing.assert_allclose(
            get_children("linear", offspring_size=5),
            [
                [2, 4, -4.5, 0.5],
                [0, 8, 0.5, 0.5],
                [4, 0, -9.5, 0.5],
                [2, 4, -4.5, 0.5],
                [0, 8, 0.5, 0.5],
            ],
        )

    def test_children_of_the_same_parents_are_complementary(self):
        for crossover in ["mask", "one-split", "two-split", "blend"]:
            with self.subTest(crossover=crossover):
                children = get_children(crossover)
                sums = children[::2] + children[1::2]
                np.testing.assert_allclose(sums, np.tile(FIRST + SECOND, (2000, 1)))

    def test_gaussian_children_are_symmetric(self):
        config = build_config(seed=1, crossover="gaussian", length=4)
        population = Population(config, sphere)
        population.init_population()
        population.selection_probs = np.full(20, 1 / 20)
        population.crossover()
        for one, other in zip(population.offspring[::2], population.offspring[1::2]):
            parents = one.parents[0].genes + one.parents[1].genes
            inside = np.all(np.abs([one.genes, other.genes]) < 5, axis=0)
            np.testing.assert_allclose(
                (one.genes + other.genes)[inside], parents[inside], atol=1e-9
            )
            self.assertFalse(np.array_equal(one.genes, other.genes))

    def test_gaussian_keeps_the_diversity_of_the_parents(self):
        random = np.random.RandomState(1)
        for length in [50, 300]:
            for sigma_eta, expected in [(0.5, 1), (0.35, 0.81)]:
                with self.subTest(length=length, sigma_eta=sigma_eta):
                    config = build_config(
                        seed=1,
                        crossover=Gaussian(sigma_eta=sigma_eta),
                        length=length,
                        lower=-100,
                        upper=100,
                        population_size=500,
                        offspring_size=4000,
                    )
                    parents = random.normal(size=(500, length))
                    population = Population(config, sphere, parents)
                    population.init_population()
                    population.selection_probs = np.full(500, 1 / 500)
                    population.crossover()
                    before, after = [
                        np.var([ind.genes for ind in individuals], axis=0).mean()
                        for individuals in [population.population, population.offspring]
                    ]
                    self.assertAlmostEqual(after / before, expected, delta=0.05)

    def test_mask_takes_each_gene_from_any_parent_with_the_same_probability(self):
        children = get_children("mask", np.zeros(4), np.ones(4))
        for name, values in [("first", children[::2]), ("second", children[1::2])]:
            with self.subTest(child=name):
                self.assertEqual(set(values.ravel()), {0, 1})
                np.testing.assert_allclose(values.mean(axis=0), 0.5, atol=0.05)

    def test_flat_and_blend_are_uniform_in_their_interval(self):
        for crossover, expansion in [
            ("flat", 0),
            (Blend(expansion=0), 0),
            (Blend(expansion=0.1), 0.1),
            (Blend(expansion=0.5), 0.5),
        ]:
            with self.subTest(crossover=crossover):
                children = get_children(crossover)
                size = HIGH - LOW
                lowest, highest = LOW - expansion * size, HIGH + expansion * size
                for values in [children[::2], children[1::2]]:
                    self.assertTrue(np.all(values >= lowest - 1e-9))
                    self.assertTrue(np.all(values <= highest + 1e-9))
                    position = (values - lowest)[:, :3] / (highest - lowest)[:3]
                    for quantile in [0.01, 0.25, 0.5, 0.75, 0.99]:
                        np.testing.assert_allclose(
                            np.quantile(position, quantile, axis=0), quantile, atol=0.05
                        )

    def test_offspring_size_of_one(self):
        self.assertEqual(len(get_children("mask", offspring_size=1)), 1)


class TestMutationValues(TestCase):
    def test_number_of_mutations(self):
        random = RandomSource(1)
        for rate in [0.2, 0.6]:
            with self.subTest(rate=rate):
                config = build_config(length=1000)
                changed = []
                for _ in range(3000):
                    individual = Individual(genes=np.zeros(1000), config=config)
                    individual.mutate(rate, random)
                    changed.append(np.count_nonzero(individual.genes))
                for number in range(4):
                    self.assertAlmostEqual(
                        np.mean(np.array(changed) > number),
                        rate ** (number + 1),
                        delta=0.03,
                    )

    def test_calculated_rates(self):
        for rate, expected in [
            ("gene-based", 1 / 25),
            ("population-based", 1 / (40**0.9318 * 25**0.4535)),
        ]:
            with self.subTest(rate=rate):
                config = build_config(
                    length=25, population_size=40, mutation=Uniform(rate=rate)
                )
                population = Population(config, sphere)
                self.assertAlmostEqual(population._mutation_rate, expected)

    def test_every_gene_can_change(self):
        for encoding in ["real", "integer", "binary"]:
            with self.subTest(encoding=encoding):
                config = build_config(encoding=encoding, length=4)
                random = RandomSource(1)
                changed = np.zeros(4)
                for _ in range(2000):
                    individual = Individual.create_random_individual(0, config, random)
                    before = individual.genes.copy()
                    individual.mutate(0.5, random)
                    changed += individual.genes != before
                self.assertGreater(changed.min(), 0)
                np.testing.assert_allclose(changed / changed.mean(), 1, atol=0.2)

    def test_random_binary_genes_are_balanced(self):
        config = build_config(encoding="binary", length=4000)
        genes = Individual.create_random_individual(0, config, RandomSource(1)).genes
        self.assertAlmostEqual(genes.mean(), 0.5, delta=0.03)

    def test_random_integer_genes_are_balanced(self):
        config = build_config(
            encoding="integer", length=3, lower=[0, -1, 5], upper=[1, 1, 8]
        )
        random = RandomSource(1)
        genes = np.array(
            [
                Individual.create_random_individual(0, config, random).genes
                for _ in range(4000)
            ]
        )
        for column, values in enumerate([[0, 1], [-1, 0, 1], [5, 6, 7, 8]]):
            with self.subTest(gene=column):
                found, times = np.unique(genes[:, column], return_counts=True)
                self.assertEqual(found.tolist(), values)
                np.testing.assert_allclose(times / 4000, 1 / len(values), atol=0.03)

    def test_adaptive_rate(self):
        for before, after, rate, expected in [
            ([1, 3], [1.9, 2.1], 0.5, 0.55),
            ([1.9, 2.1], [1, 3], 0.55, 0.5),
            ([1, 3], [3, 1], 0.5, 0.5),
            ([1, 3], [1.9, 2.1], 0.95, 0.9),
        ]:
            with self.subTest(before=before, after=after, rate=rate):
                population = build_population(
                    before, mutation=Uniform(rate=rate, adapt_every=1)
                )
                population._coefficient_variation = (
                    population._calculate_coefficient_variation()
                )
                population.population = build_individuals(after, population.config)
                population.mutate()
                self.assertAlmostEqual(population._mutation_rate, expected)

    def test_coefficient_of_variation(self):
        for fitness in [[1, 2, 6], [-1, -2, -6]]:
            with self.subTest(fitness=fitness):
                self.assertAlmostEqual(
                    build_population(fitness)._calculate_coefficient_variation(),
                    np.std(fitness) / 3,
                )


class TestPopulation(TestCase):
    def test_individuals_have_consecutive_indices(self):
        config = build_config(seed=1, max_generations=1, replacement="only-offspring")
        population = Population(config, sphere)
        population.run()
        indices = sorted(ind.idx for ind in population.population)
        self.assertEqual(indices, list(range(21, 41)))

    def test_random_selection(self):
        population = build_population(range(5), selection="random")
        population.selection()
        np.testing.assert_allclose(population.selection_probs, 1 / 5)

    def test_diversity_stops_when_only_one_individual_is_different(self):
        for genes, avoid_duplicates, expected in [
            ([1, 1, 1, 1], False, True),
            ([1, 1, 1, 2], False, True),
            ([1, 1, 2, 3], False, False),
            ([1, 1, 1, 2], True, False),
        ]:
            with self.subTest(genes=genes, avoid_duplicates=avoid_duplicates):
                population = build_population(
                    [5] * 4, avoid_duplicates=avoid_duplicates
                )
                for individual, value in zip(population.population, genes):
                    individual.genes = np.full(10, float(value))
                self.assertEqual(population.stop(), expected)

    def test_stagnation_is_counted_from_the_last_improvement(self):
        class ImprovesFiveGenerations:
            calls = 0

            def __call__(self, genes):
                self.calls += 1
                return max(0, 5 - (self.calls - 1) // 20)

        config = build_config(seed=1, max_stagnation=4, cache_size=0)
        population = Population(config, ImprovesFiveGenerations())
        population.run()
        self.assertEqual(population.stop_reason, "stagnation")
        self.assertEqual(population.history[-1]["generation"], 5 + 4)

    def test_elapsed_time(self):
        population = Population(build_config(seed=1, max_generations=5), sphere)
        start = time.monotonic()
        population.run()
        total = time.monotonic() - start
        self.assertGreater(population.history[-1]["elapsed_time"], 0)
        self.assertLessEqual(population.history[-1]["elapsed_time"], total)

    def test_local_search_runs_in_other_processes(self):
        for workers, expected in [(1, True), (2, False)]:
            with self.subTest(workers=workers):
                config = build_config(
                    seed=1,
                    upper=10**7,
                    workers=workers,
                    max_generations=0,
                    local_search=LocalSearch(function=get_process, size=20),
                )
                population = Population(config, distance_to_process)
                population.run()
                processes = {ind.genes[0] for ind in population.population}
                self.assertEqual(os.getpid() in processes, expected)


class TestCrowdingDistance(TestCase):
    def test_it_does_not_depend_on_the_origin_nor_on_the_scale(self):
        objectives = np.array([[0, 10], [1, 6], [4, 4], [10, 0]])
        fronts = np.zeros(4)
        expected = [np.inf, 1.0, 1.5, np.inf]
        for name, values in [
            ("same", objectives),
            ("shifted", objectives + 100),
            ("negative", objectives - 100),
            ("bigger", objectives * [1, 1000]),
            ("smaller", objectives * [1, 0.001]),
        ]:
            with self.subTest(name):
                np.testing.assert_allclose(
                    get_crowding_distance(values, fronts), expected
                )

    def test_an_objective_with_the_same_value_is_ignored(self):
        objectives = np.array([[0, 3, 5], [1, 2, 5], [2, 1, 5], [3, 0, 5]])
        distance = get_crowding_distance(objectives, np.zeros(4))
        np.testing.assert_allclose(distance[1:3], [4 / 3, 4 / 3])
