from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.shared.exceptions import ConfigurationError
from mango_genetic.tests.test_operators import build_config, sphere
from mango_genetic.tests.test_permutation import (
    build_permutation_config,
    distance_to_sorted,
)

BINARY = {"encoding": "binary", "gene_min_value": 0, "gene_max_value": 1}


def average(first, second, random):
    weight = random.uniform()
    return weight * first + (1 - weight) * second


def exchange(genes, random):
    genes[random.choice(np.flatnonzero(genes))] = 0
    genes[random.choice(np.flatnonzero(genes == 0))] = 1
    return genes


def keep_three(genes):
    chosen = np.flatnonzero(genes)
    missing = np.flatnonzero(genes == 0)
    genes[chosen[3:]] = 0
    genes[missing[: max(0, 3 - len(chosen))]] = 1
    return genes


def run_population(config, evaluator=sphere, **functions):
    population = Population(config, evaluator, **functions)
    population.run()
    return population


class TestCustomOperators(TestCase):
    def test_crossover_can_return_one_or_more_children(self):
        def one(first, second, random):
            return average(first, second, random)

        def several(first, second, random):
            return [average(first, second, random) for _ in range(3)]

        def matrix(first, second, random):
            return np.array(several(first, second, random))

        def generator(first, second, random):
            return (average(first, second, random) for _ in range(3))

        for crossover in [one, several, matrix, generator]:
            with self.subTest(crossover=crossover.__name__):
                config = build_config(seed=1, mutation_base_rate=0)
                population = Population(config, sphere, crossover=crossover)
                population.init_population()
                population.update_population()
                population.selection()
                population.crossover()
                self.assertEqual(len(population.offspring), 20)
                for child in population.offspring:
                    parents = [parent.genes for parent in child.parents]
                    self.assertTrue(np.all(child.genes >= np.min(parents, axis=0)))
                    self.assertTrue(np.all(child.genes <= np.max(parents, axis=0)))

    def test_crossover_replaces_the_one_of_the_configuration(self):
        def keep_first(first, second, random):
            return first

        config = build_permutation_config(crossover="mask", seed=1)
        self.assertRaises(ConfigurationError, Population, config, distance_to_sorted)
        population = run_population(config, distance_to_sorted, crossover=keep_first)
        self.assertLess(
            population.best.fitness,
            run_population(
                build_permutation_config("ox", seed=1, max_generations=0),
                distance_to_sorted,
            ).best.fitness,
        )

    def test_functions_can_not_change_the_parents(self):
        def destroy(first, second, random):
            children = [first.copy(), second.copy()]
            first[:] = second[:] = 0
            return children

        population = Population(
            build_config(seed=1),
            sphere,
            crossover=destroy,
            initial_solutions=[[1] * 10],
        )
        population.init_population()
        population.update_population()
        before = [ind.genes.copy() for ind in population.population]
        population.selection()
        population.crossover()
        np.testing.assert_array_equal(
            before, [ind.genes for ind in population.population]
        )

    def test_mutation_is_called_with_the_mutation_rate(self):
        for rate in [0, 0.3, 1]:
            with self.subTest(rate=rate):
                calls = []

                def mutation(genes, random):
                    calls.append(genes)
                    return genes

                population = run_population(
                    build_config(
                        seed=1,
                        mutation_base_rate=rate,
                        population_size=50,
                        max_generations=40,
                    ),
                    mutation=mutation,
                )
                children = 50 * (population.generation - 1)
                self.assertAlmostEqual(len(calls) / children, rate, delta=0.05)

    def test_every_evaluated_solution_is_repaired(self):
        weights = np.arange(10)
        evaluated = []

        def evaluate(genes):
            evaluated.append(genes.sum())
            return float(genes @ weights)

        population = run_population(
            build_config(seed=1, **BINARY),
            evaluate,
            initial_solutions=[[1] * 10],
            mutation=exchange,
            repair=keep_three,
        )
        self.assertEqual(set(evaluated), {3})
        self.assertEqual(population.best.fitness, 0 + 1 + 2)

    def test_values_out_of_the_bounds_are_moved_to_the_bound(self):
        population = run_population(
            build_config(seed=1), mutation=lambda genes, random: genes + 100
        )
        for individual in population.population:
            self.assertLessEqual(individual.genes.max(), 5)

    def test_results_can_be_reproduced(self):
        results = [
            run_population(
                build_config(seed=7),
                crossover=average,
                mutation=lambda genes, random: genes + random.normal(0, 0.1, 10),
            ).best.genes
            for _ in range(2)
        ]
        np.testing.assert_array_equal(*results)

    def test_wrong_results_are_rejected(self):
        real, integer = build_config(seed=1), build_config(seed=1, encoding="integer")
        permutation = build_permutation_config(seed=1)
        for name, config, result in [
            ("nothing", real, None),
            ("wrong length", real, np.zeros(9)),
            ("not finite", real, np.full(10, np.nan)),
            ("decimals", integer, np.full(10, 0.5)),
            ("not a permutation", permutation, np.zeros(10)),
        ]:
            for functions in [
                {"crossover": lambda first, second, random: result},
                {"mutation": lambda genes, random: result},
                {"repair": lambda genes: result},
            ]:
                with self.subTest(result=name, function=list(functions)[0]):
                    with self.assertRaises(ValueError) as context:
                        run_population(config, **functions)
                    self.assertIn(list(functions)[0], str(context.exception))

    def test_crossover_without_children_is_rejected(self):
        with self.assertRaises(ValueError):
            run_population(
                build_config(seed=1), crossover=lambda first, second, random: []
            )
