from unittest import TestCase

import numpy as np

from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import build_config, sphere

LOWER = [-5, 0, 2, -10, 7]
UPPER = [5, 1, 2, 100, 8]


def as_text(values):
    return " ".join(str(value) for value in values)


def build_bounds_config(lower=LOWER, upper=UPPER, **changes):
    return build_config(
        **{
            "gene_length": 5,
            "gene_min_value": as_text(lower),
            "gene_max_value": as_text(upper),
            "seed": 1,
            **changes,
        }
    )


class TestGeneBounds(TestCase):
    def test_every_solution_is_inside_the_bounds(self):
        crossovers = {
            "real": ["mask", "blend", "linear", "flat", "gaussian", "one-split"],
            "integer": ["mask", "two-split"],
        }
        for encoding, crossover in [
            (encoding, name) for encoding in crossovers for name in crossovers[encoding]
        ]:
            with self.subTest(encoding=encoding, crossover=crossover):
                evaluated = []

                def evaluate(genes):
                    evaluated.append(genes.copy())
                    return sphere(genes)

                config = build_bounds_config(
                    encoding=encoding, crossover=crossover, mutation_base_rate=0.7
                )
                Population(config, evaluate).run()
                self.assertTrue(np.all(np.array(evaluated) >= LOWER))
                self.assertTrue(np.all(np.array(evaluated) <= UPPER))

    def test_all_the_range_of_each_gene_is_used(self):
        config = build_bounds_config(upper=[5, 1, 2, -7, 8], encoding="integer")
        source = RandomSource(1)
        for name in ["random", "mutated"]:
            with self.subTest(origin=name):
                individuals = [
                    Individual.create_random_individual(i, config, source)
                    for i in range(500)
                ]
                if name == "mutated":
                    for individual in individuals:
                        individual.genes = np.array(LOWER)
                        individual.mutate(0.9, source)
                values = np.array([individual.genes for individual in individuals])
                for position, expected in enumerate(
                    [range(-5, 6), [0, 1], [2], range(-10, -6), [7, 8]]
                ):
                    self.assertEqual(set(values[:, position]), set(expected))

    def test_binary_genes_can_be_fixed(self):
        config = build_bounds_config(
            [0, 1, 0, 0, 0], [1, 1, 0, 1, 1], encoding="binary", mutation_base_rate=0.8
        )
        population = Population(config, sphere)
        population.run()
        for individual in population.population:
            self.assertEqual(individual.genes[1], 1)
            self.assertEqual(individual.genes[2], 0)

    def test_only_one_of_the_bounds_can_be_a_list(self):
        config = build_bounds_config(gene_min_value=-3, encoding="integer")
        self.assertEqual(config("gene_min_value"), -3)
        population = Population(config, sphere)
        population.run()
        for individual in population.population:
            self.assertTrue(np.all(individual.genes >= -3))
            self.assertTrue(np.all(individual.genes <= UPPER))

    def test_equal_bounds_give_the_same_result_as_one_value(self):
        for encoding in ["real", "integer"]:
            with self.subTest(encoding=encoding):
                results = []
                for lower, upper in [(-5, 5), (as_text([-5] * 10), as_text([5] * 10))]:
                    config = build_config(
                        seed=1,
                        encoding=encoding,
                        gene_min_value=lower,
                        gene_max_value=upper,
                    )
                    population = Population(config, sphere)
                    population.run()
                    results.append([ind.genes for ind in population.population])
                np.testing.assert_array_equal(*results)

    def test_optimum_on_the_bounds_is_found(self):
        config = build_bounds_config(
            [1, -3, 2, -8, 0],
            [5, -2, 4, 8, 0],
            encoding="integer",
            max_generations=100,
            mutation_base_rate=0.5,
            avoid_duplicates=True,
        )
        population = Population(config, sphere)
        population.run()
        np.testing.assert_array_equal(population.best.genes, [1, -2, 2, 0, 0])

    def test_initial_solutions_respect_the_bounds(self):
        config = build_bounds_config()
        Population(config, sphere, initial_solutions=[LOWER, UPPER])
        with self.assertRaises(ValueError) as context:
            Population(config, sphere, initial_solutions=[[0, 0, 2, 0, 9]])
        self.assertIn("[4]", str(context.exception))

    def test_the_values_can_be_in_several_lines(self):
        config = build_bounds_config(gene_max_value="5 1 2\n  100 8")
        np.testing.assert_array_equal(config("gene_max_value"), UPPER)

    def test_wrong_bounds_are_rejected(self):
        for name, changes in {
            "wrong length": {"gene_max_value": "10 10"},
            "minimum greater than maximum": {"gene_min_value": as_text([6] * 5)},
            "one value, minimum greater": {"gene_min_value": 3, "gene_max_value": 2},
            "not a number": {"gene_min_value": "0 0 a 0 0"},
            "empty": {"gene_min_value": ""},
        }.items():
            with self.subTest(name):
                self.assertRaises(ValueError, build_bounds_config, **changes)
