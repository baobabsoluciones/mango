from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.tests.test_operators import build_config, sphere


def halve(genes):
    return genes / 2


def spoil(genes):
    return genes + 100


def negative_sphere(genes):
    return -sphere(genes)


def run_population(evaluator=sphere, functions=None, **changes):
    population = Population(
        build_config(**{"seed": 1, **changes}), evaluator, **(functions or {})
    )
    population.run()
    return population


class CountedSearch:
    def __init__(self):
        self.genes = []

    def __call__(self, genes):
        self.genes.append(genes.copy())
        return genes


class TestLocalSearch(TestCase):
    def test_results_are_better(self):
        for objective, evaluator, sign in [
            ("min", sphere, 1),
            ("max", negative_sphere, -1),
        ]:
            with self.subTest(objective=objective):
                plain, improved = [
                    run_population(
                        evaluator, functions, optimization_objective=objective
                    ).best.fitness
                    * sign
                    for functions in [{}, {"local_search": halve}]
                ]
                self.assertLess(improved, plain / 100)

    def test_worse_results_are_ignored(self):
        plain = run_population()
        spoiled = run_population(functions={"local_search": spoil})
        np.testing.assert_array_equal(
            [ind.genes for ind in plain.population],
            [ind.genes for ind in spoiled.population],
        )

    def test_fitness_belongs_to_the_genes(self):
        for objective in ["min", "max"]:
            with self.subTest(objective=objective):
                population = run_population(
                    functions={"local_search": halve},
                    optimization_objective=objective,
                    local_search_size=5,
                )
                for individual in [population.best, *population.population]:
                    self.assertEqual(individual.fitness, sphere(individual.genes))

    def test_size_and_interval(self):
        for size, interval, expected in [
            (None, None, 1 + 20),
            (3, 1, 3 * (1 + 20)),
            (2, 5, 2 * (1 + 4)),
            (100, 20, 20 * (1 + 1)),
        ]:
            with self.subTest(size=size, interval=interval):
                search = CountedSearch()
                run_population(
                    functions={"local_search": search},
                    avoid_duplicates=True,
                    local_search_size=size,
                    local_search_interval=interval,
                )
                self.assertEqual(len(search.genes), expected)

    def test_the_best_individuals_are_improved(self):
        for objective in ["min", "max"]:
            with self.subTest(objective=objective):
                search = CountedSearch()
                config = build_config(
                    seed=1,
                    optimization_objective=objective,
                    max_generations=0,
                    local_search_size=4,
                )
                population = Population(config, sphere, local_search=search)
                population.run()
                fitness = sorted(
                    (ind.fitness for ind in population.population),
                    reverse=objective == "max",
                )
                self.assertEqual([sphere(genes) for genes in search.genes], fitness[:4])

    def test_result_is_repaired(self):
        def first_gene_is_one(genes):
            genes[0] = 1
            return genes

        population = run_population(
            functions={"local_search": halve, "repair": first_gene_is_one}
        )
        for individual in population.population:
            self.assertEqual(individual.genes[0], 1)
        self.assertGreaterEqual(population.best.fitness, 1)

    def test_several_processes_give_the_same_result(self):
        results = [
            run_population(
                functions={"local_search": halve}, workers=workers, local_search_size=6
            )
            for workers in [1, 2]
        ]
        np.testing.assert_array_equal(
            *[[ind.genes for ind in result.population] for result in results]
        )

    def test_wrong_values_are_rejected(self):
        for changes in [{"local_search_size": 0}, {"local_search_interval": 0}]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_config, **changes)
        with self.assertRaises(ValueError) as context:
            run_population(functions={"local_search": lambda genes: genes[:3]})
        self.assertIn("local search", str(context.exception))
