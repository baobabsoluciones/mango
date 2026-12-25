from configparser import NoOptionError
from unittest import TestCase

import numpy as np

from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.exceptions import ConfigurationError
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import build_config

CROSSOVERS = ["ox", "pmx"]
MUTATIONS = ["swap", "insertion", "inversion"]
BOUNDS = ["gene_min_value", "gene_max_value"]


def distance_to_sorted(genes):
    return float(np.abs(genes - np.arange(len(genes))).sum())


def build_permutation_config(crossover="ox", **changes):
    return build_config(
        omit=BOUNDS, encoding="permutation", crossover=crossover, **changes
    )


class TestPermutation(TestCase):
    def assert_permutations(self, individuals, gene_length):
        for individual in individuals:
            np.testing.assert_array_equal(
                np.sort(individual.genes), np.arange(gene_length)
            )

    def test_every_individual_is_a_permutation(self):
        for crossover in CROSSOVERS:
            for mutation in MUTATIONS:
                for gene_length in [2, 3, 10]:
                    with self.subTest(
                        crossover=crossover, mutation=mutation, gene_length=gene_length
                    ):
                        config = build_permutation_config(
                            crossover,
                            permutation_mutation=mutation,
                            gene_length=gene_length,
                            mutation_base_rate=0.8,
                            seed=1,
                        )
                        evaluated = []

                        def evaluate(genes):
                            evaluated.append(Individual(genes=genes, config=config))
                            return distance_to_sorted(genes)

                        population = Population(config, evaluate)
                        population.run()
                        self.assert_permutations(evaluated, gene_length)
                        self.assert_permutations(population.population, gene_length)

    def test_solution_is_found(self):
        for objective, sign in [("min", 1), ("max", -1)]:
            for crossover in CROSSOVERS:
                with self.subTest(objective=objective, crossover=crossover):
                    config = build_permutation_config(
                        crossover,
                        optimization_objective=objective,
                        permutation_mutation="swap",
                        population_size=100,
                        max_generations=100,
                        mutation_base_rate=0.6,
                        gene_length=8,
                        seed=1,
                    )
                    population = Population(
                        config, lambda genes: sign * distance_to_sorted(genes)
                    )
                    population.run()
                    self.assertEqual(population.best.fitness, 0)

    def test_known_children(self):
        first = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]) - 1
        second = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4]) - 1
        for name, create_child, expected in [
            ("ox", Population._ox_child, [3, 8, 2, 4, 5, 6, 7, 1, 9]),
            ("pmx", Population._pmx_child, [9, 3, 2, 4, 5, 6, 7, 1, 8]),
        ]:
            with self.subTest(crossover=name):
                child = create_child(first, second, 3, 7)
                np.testing.assert_array_equal(child + 1, expected)

    def test_children_of_every_segment(self):
        random = np.random.RandomState(1)
        first, second = random.permutation(6), random.permutation(6)
        for create_child in [Population._ox_child, Population._pmx_child]:
            for start in range(6):
                for end in range(start + 1, 7):
                    child = create_child(first, second, start, end)
                    np.testing.assert_array_equal(np.sort(child), np.arange(6))
                    np.testing.assert_array_equal(child[start:end], first[start:end])

    def test_mutations(self):
        class FixedPositions:
            def __init__(self, origin, target):
                self.positions = [origin, target]

            def sample(self, population, k):
                return self.positions

        for mutation, origin, target, expected in [
            ("swap", 1, 4, [0, 4, 2, 3, 1, 5]),
            ("swap", 4, 1, [0, 4, 2, 3, 1, 5]),
            ("insertion", 1, 4, [0, 2, 3, 4, 1, 5]),
            ("insertion", 4, 1, [0, 4, 1, 2, 3, 5]),
            ("inversion", 1, 4, [0, 4, 3, 2, 1, 5]),
        ]:
            with self.subTest(mutation=mutation, origin=origin, target=target):
                config = build_permutation_config(
                    permutation_mutation=mutation, gene_length=6
                )
                individual = Individual(genes=np.arange(6), config=config)
                individual._mutate_permutation(FixedPositions(origin, target))
                np.testing.assert_array_equal(individual.genes, expected)

    def test_default_mutation_is_inversion(self):
        results = []
        for mutation in [None, "inversion"]:
            config = build_permutation_config(permutation_mutation=mutation)
            individual = Individual(genes=np.arange(10), config=config)
            individual.mutate(mutation_prob=1, random_source=RandomSource(1))
            results.append(individual.genes)
        np.testing.assert_array_equal(*results)

    def test_bounds_are_ignored(self):
        config = build_config(encoding="permutation", crossover="ox", seed=1)
        population = Population(config, distance_to_sorted)
        population.run()
        self.assert_permutations(population.population, 10)

    def test_bounds_are_still_needed_for_other_encodings(self):
        self.assertRaises(NoOptionError, build_config, omit=BOUNDS)

    def test_initial_solutions(self):
        solution = list(range(10))
        config = build_permutation_config(seed=1)
        population = Population(config, distance_to_sorted, [solution])
        population.run()
        self.assertEqual(population.best.fitness, 0)
        for wrong in [[0] * 10, list(range(1, 11)), list(range(9))]:
            with self.subTest(solution=wrong):
                self.assertRaises(
                    ValueError, Population, config, distance_to_sorted, [wrong]
                )

    def test_invalid_combinations_are_rejected(self):
        for encoding, crossover in [
            ("permutation", "mask"),
            ("permutation", "one-split"),
            ("permutation", "blend"),
            ("integer", "ox"),
            ("real", "pmx"),
        ]:
            with self.subTest(encoding=encoding, crossover=crossover):
                config = build_config(encoding=encoding, crossover=crossover)
                self.assertRaises(
                    ConfigurationError, Population, config, distance_to_sorted
                )
        self.assertRaises(
            ValueError, build_permutation_config, permutation_mutation="other"
        )
