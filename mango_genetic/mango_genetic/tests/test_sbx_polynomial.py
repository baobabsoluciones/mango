from unittest import TestCase

import numpy as np

from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.shared.exceptions import ConfigurationError
from mango_genetic.shared.random_source import RandomSource
from mango_genetic.tests.test_operators import build_config, sphere


def get_children(first, second, **changes):
    config = build_config(
        **{
            "seed": 1,
            "crossover": "sbx",
            "gene_length": len(first),
            "offspring_size": 4000,
            **changes,
        }
    )
    population = Population(config, sphere, initial_solutions=[first, second])
    population.init_population()
    population.update_population()
    population.selection_probs = np.zeros(20)
    population.selection_probs[:2] = 0.5
    population.crossover()
    return np.array([ind.genes for ind in population.offspring])


def get_mutated(value, number=4000, **changes):
    config = build_config(
        **{"gene_length": 1, "real_mutation": "polynomial", **changes}
    )
    source = RandomSource(1)
    values = []
    for i in range(number):
        individual = Individual(genes=np.array([float(value)]), idx=i, config=config)
        individual.mutate(1, source)
        values.append(individual.genes[0])
    return np.array(values)


class TestSbx(TestCase):
    def test_half_of_the_genes_are_crossed(self):
        children = get_children([-1, 0, 1], [2, 1, 3])
        unchanged = np.isin(children, [-1, 2, 0, 1, 3]).mean()
        self.assertAlmostEqual(unchanged, 0.5, delta=0.02)

    def test_children_keep_the_average_of_the_parents_away_from_the_bounds(self):
        children = get_children([-1, 0], [1, 2])
        np.testing.assert_allclose(children.mean(axis=0), [0, 1], atol=0.05)
        np.testing.assert_allclose(
            children[::2] + children[1::2], np.tile([0, 2], (2000, 1)), atol=1e-6
        )

    def test_distribution_is_the_one_of_the_paper(self):
        for eta in [2, 15]:
            with self.subTest(eta=eta):
                children = get_children(
                    [-1], [1], sbx_eta=eta, gene_min_value=-1000, gene_max_value=1000
                )
                spread = np.abs(children[np.abs(children) != 1])
                self.assertAlmostEqual((spread < 1).mean(), 0.5, delta=0.03)
                for limit in [0.8, 0.95]:
                    self.assertAlmostEqual(
                        (spread < limit).mean(), limit ** (eta + 1) / 2, delta=0.03
                    )
                for limit in [1.05, 1.5]:
                    self.assertAlmostEqual(
                        (spread > limit).mean(), limit ** -(eta + 1) / 2, delta=0.03
                    )

    def test_children_are_inside_the_bounds_without_being_moved_to_them(self):
        children = get_children([-4.9, 5], [4, -5], sbx_eta=0)
        self.assertTrue(np.all(np.abs(children) <= 5))
        self.assertFalse(np.any(np.abs(children[:, 0]) == 5))

    def test_equal_and_fixed_genes_do_not_change(self):
        children = get_children([3, 1, 0], [3, 2, 0], gene_max_value="5 5 0")
        np.testing.assert_array_equal(children[:, 0], 3)
        np.testing.assert_array_equal(children[:, 2], 0)

    def test_other_encodings_are_rejected(self):
        for encoding in ["integer", "binary", "permutation"]:
            with self.subTest(encoding=encoding):
                config = build_config(crossover="sbx", encoding=encoding)
                self.assertRaises(ConfigurationError, Population, config, sphere)


class TestPolynomialMutation(TestCase):
    def test_distribution_is_the_one_of_the_paper(self):
        for eta in [2, 20]:
            with self.subTest(eta=eta):
                change = np.abs(get_mutated(0, polynomial_eta=eta)) / 10
                for limit in [0.02, 0.1]:
                    expected = (1 - limit) ** (eta + 1) - 0.5 ** (eta + 1)
                    expected /= 1 - 0.5 ** (eta + 1)
                    self.assertAlmostEqual(
                        (change > limit).mean(), expected, delta=0.03
                    )

    def test_values_are_inside_the_bounds(self):
        for value in [-5, -4.99, 0, 4.99, 5]:
            with self.subTest(value=value):
                mutated = get_mutated(value, polynomial_eta=0)
                self.assertTrue(np.all(np.abs(mutated) <= 5))
                self.assertGreater(len(np.unique(mutated)), 1900)

    def test_fixed_genes_do_not_change(self):
        mutated = get_mutated(2, 10, gene_min_value=2, gene_max_value=2)
        np.testing.assert_array_equal(mutated, 2)

    def test_uniform_is_the_default(self):
        np.testing.assert_array_equal(
            get_mutated(0, 50, real_mutation=None),
            get_mutated(0, 50, real_mutation="uniform"),
        )

    def test_wrong_values_are_rejected(self):
        for changes in [
            {"real_mutation": "swap"},
            {"polynomial_eta": -1},
            {"sbx_eta": -1},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_config, **changes)

    def test_both_operators_solve_a_problem(self):
        for objective, sign in [("min", 1), ("max", -1)]:
            with self.subTest(objective=objective):
                config = build_config(
                    seed=1,
                    crossover="sbx",
                    real_mutation="polynomial",
                    optimization_objective=objective,
                    population_size=50,
                    max_generations=150,
                )
                population = Population(config, lambda genes: sign * sphere(genes))
                population.run()
                self.assertLess(sign * population.best.fitness, 0.001)
