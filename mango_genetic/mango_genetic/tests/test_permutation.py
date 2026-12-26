from unittest import TestCase
from unittest.mock import patch

import numpy as np

from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import build_config

CROSSOVERS = ["ox", "pmx", "uobx", "edge-recombination", "auto"]
MUTATIONS = ["swap", "insertion", "inversion", "auto"]


def distance_to_sorted(genes):
    return float(np.abs(genes - np.arange(len(genes))).sum())


def build_permutation_config(crossover="ox", **changes):
    return build_config(encoding="permutation", crossover=crossover, **changes)


class TestPermutation(TestCase):
    def test_each_crossover_uses_its_function(self):
        functions = {
            "ox": "_ox_child",
            "pmx": "_pmx_child",
            "uobx": "_uobx_child",
            "edge-recombination": "_edge_recombination_child",
        }
        for crossover, name in functions.items():
            with self.subTest(crossover=crossover):
                used = []

                def record(name, function):
                    def create(*args):
                        used.append(name)
                        return function(*args)

                    return staticmethod(create)

                spies = {
                    other: record(other, getattr(Population, other))
                    for other in functions.values()
                }
                with patch.multiple(Population, **spies):
                    config = build_permutation_config(crossover, max_generations=2)
                    Population(config, distance_to_sorted).run()
                self.assertEqual(set(used), {name})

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
                        crossover=crossover, mutation=mutation, length=gene_length
                    ):
                        config = build_permutation_config(
                            crossover,
                            mutation=mutation,
                            length=gene_length,
                            rate=0.8,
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
                        objective=objective,
                        mutation="swap",
                        population_size=100,
                        max_generations=100,
                        rate=0.6,
                        length=8,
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

    def test_uobx_child(self):
        first = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]) - 1
        second = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4]) - 1
        is_kept = np.isin(np.arange(9), [0, 3, 4, 7])
        child = Population._uobx_child(first, second, is_kept)
        np.testing.assert_array_equal(child + 1, [1, 9, 3, 4, 5, 7, 2, 8, 6])
        for value, expected in [(True, first), (False, second)]:
            child = Population._uobx_child(first, second, np.full(9, value))
            np.testing.assert_array_equal(child, expected)

    def test_edge_recombination_child(self):
        class First:
            def random(self):
                return 0.0

        first = np.array([0, 1, 2, 3, 4, 5])
        second = np.array([2, 4, 3, 1, 0, 5])
        child = Population._edge_recombination_child(first, second, First())
        np.testing.assert_array_equal(child, [0, 1, 3, 2, 4, 5])

    def test_edge_recombination_keeps_the_neighbours(self):
        def get_edges(genes):
            return {frozenset(edge) for edge in zip(genes, np.roll(genes, 1))}

        generator = RandomSource(1)
        new = 0
        for _ in range(50):
            first, second = (generator.numpy.permutation(20) for _ in range(2))
            child = Population._edge_recombination_child(
                first, second, generator.python
            )
            np.testing.assert_array_equal(np.sort(child), np.arange(20))
            self.assertEqual(child[0], first[0])
            new += len(get_edges(child) - get_edges(first) - get_edges(second))
            same = Population._edge_recombination_child(first, first, generator.python)
            self.assertEqual(get_edges(same), get_edges(first))
        self.assertLess(new / 50, 3)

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
                config = build_permutation_config(mutation=mutation, length=6)
                individual = Individual(genes=np.arange(6), config=config)
                individual._mutate_permutation(FixedPositions(origin, target))
                np.testing.assert_array_equal(individual.genes, expected)

    def test_default_mutation_is_inversion(self):
        results = []
        for mutation in [None, "inversion"]:
            config = build_permutation_config(mutation=mutation)
            individual = Individual(genes=np.arange(10), config=config)
            individual.mutate(mutation_prob=1, random_source=RandomSource(1))
            results.append(individual.genes)
        np.testing.assert_array_equal(*results)

    def test_initial_solutions(self):
        solution = list(range(10))
        config = build_permutation_config(seed=1)
        population = Population(config, distance_to_sorted, [solution])
        population.run()
        self.assertEqual(population.best.fitness, 0)
        for wrong in [[0] * 10, list(range(1, 11)), list(range(9))]:
            with self.subTest(solution=wrong):
                with self.assertRaises(ValueError) as context:
                    Population(config, distance_to_sorted, [wrong])
                if len(wrong) == 10:
                    self.assertIn("from 0 to 9", str(context.exception))

    def test_invalid_combinations_are_rejected(self):
        for encoding, crossover in [
            ("permutation", "mask"),
            ("permutation", "one-split"),
            ("permutation", "blend"),
            ("integer", "ox"),
            ("real", "pmx"),
            ("real", "uobx"),
            ("binary", "edge-recombination"),
            ("integer", "auto"),
        ]:
            with self.subTest(encoding=encoding, crossover=crossover):
                self.assertRaises(
                    ValueError, build_config, encoding=encoding, crossover=crossover
                )
        self.assertRaises(ValueError, build_permutation_config, mutation="other")
