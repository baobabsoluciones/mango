from itertools import product
from unittest import TestCase

import numpy as np

from mango_genetic.individual import Individual
from mango_genetic.population import Population
from mango_genetic.problem import Problem
from mango_genetic.shared.exceptions import ConfigurationError
from mango_genetic.shared.pareto import get_crowding_distance, get_fronts
from mango_genetic.tests.test_operators import build_config, sphere

COSTS = np.array([12, 7, 9, 15, 4, 11, 6, 8])
QUALITIES = np.array([5, 9, 4, 14, 3, 12, 2, 8])
BINARY = {
    "encoding": "binary",
    "gene_length": 8,
    "gene_min_value": 0,
    "gene_max_value": 1,
    "avoid_duplicates": True,
}


def zdt1(genes):
    g = 1 + 9 * genes[1:].mean()
    return genes[0], g * (1 - np.sqrt(genes[0] / g))


def zdt2(genes):
    g = 1 + 9 * genes[1:].mean()
    return genes[0], g * (1 - (genes[0] / g) ** 2)


class CostAndQuality(Problem):
    def calculate_fitness(self, x):
        return [x @ COSTS, x @ QUALITIES]


class BatchCostAndQuality(Problem):
    def calculate_fitness(self, x):
        raise AssertionError("The solutions should be evaluated in a batch")

    def calculate_fitness_batch(self, x):
        return np.column_stack((x @ COSTS, x @ QUALITIES))


class AtLeastThree(CostAndQuality):
    def calculate_violation(self, x):
        return 3 - x.sum()


def run_population(evaluator, functions=None, **changes):
    config = build_config(
        **{
            "seed": 1,
            "optimization_objective": "min max",
            "population_size": 60,
            "max_generations": 60,
            **changes,
        }
    )
    population = Population(config, evaluator, **(functions or {}))
    population.run()
    return population


def get_fitness(individuals):
    return [tuple(ind.fitness) for ind in individuals]


def get_known_front(minimum_size=0):
    solutions = np.array(list(product([0, 1], repeat=8)))
    solutions = solutions[solutions.sum(axis=1) >= minimum_size]
    values = {(x @ COSTS, x @ QUALITIES) for x in solutions}
    return sorted(
        (cost, quality)
        for cost, quality in values
        if not any(
            (c <= cost and q >= quality) and (c, q) != (cost, quality)
            for c, q in values
        )
    )


class TestPareto(TestCase):
    def test_fronts(self):
        objectives = np.array([[1, 5], [2, 3], [4, 1], [2, 5], [4, 4], [5, 5], [2, 3]])
        np.testing.assert_array_equal(
            get_fronts(objectives, np.zeros(7)), [0, 0, 0, 1, 1, 2, 0]
        )

    def test_fronts_are_consistent_with_the_dominance_of_individuals(self):
        random = np.random.RandomState(1)
        for directions in ["min min", "max min", "max max min"]:
            with self.subTest(directions=directions):
                number = len(directions.split())
                config = build_config(optimization_objective=directions)
                individuals = []
                for i in range(60):
                    individual = Individual.create_random_individual(i, config)
                    individual.fitness = tuple(random.randint(0, 8, number))
                    individual.violation = float(max(0, random.randint(-5, 3)))
                    individuals.append(individual)
                signs = [-1 if name == "max" else 1 for name in directions.split()]
                fronts = get_fronts(
                    np.array([ind.fitness for ind in individuals]) * signs,
                    np.array([ind.violation for ind in individuals]),
                )
                for one, front in zip(individuals, fronts):
                    dominating = [
                        other_front
                        for other, other_front in zip(individuals, fronts)
                        if other.dominates(one)
                    ]
                    self.assertEqual(front, max(dominating, default=-1) + 1)

    def test_crowding_distance(self):
        objectives = np.array([[0, 10], [1, 6], [4, 4], [10, 0], [3, 3], [3, 3]])
        distance = get_crowding_distance(objectives, np.array([0, 0, 0, 0, 1, 1]))
        np.testing.assert_allclose(
            distance[:4], [np.inf, 4 / 10 + 6 / 10, 9 / 10 + 6 / 10, np.inf]
        )

    def test_dominance_of_individuals(self):
        config = build_config(optimization_objective="min max")
        for one, other, expected in [
            ((1, 5), (2, 4), True),
            ((1, 5), (1, 4), True),
            ((1, 5), (1, 5), False),
            ((1, 5), (0, 4), False),
            ((2, 4), (1, 5), False),
        ]:
            with self.subTest(one=one, other=other):
                individuals = [Individual(config=config) for _ in range(2)]
                individuals[0].fitness, individuals[1].fitness = one, other
                self.assertIs(individuals[0].dominates(individuals[1]), expected)
                individuals[0].violation = 1.0
                self.assertFalse(individuals[0].dominates(individuals[1]))
                self.assertTrue(individuals[1].dominates(individuals[0]))


class TestMultiobjective(TestCase):
    def test_known_continuous_fronts_are_found(self):
        for evaluator, front in [
            (zdt1, lambda x: 1 - np.sqrt(x)),
            (zdt2, lambda x: 1 - x**2),
        ]:
            with self.subTest(evaluator=evaluator.__name__):
                population = run_population(
                    evaluator,
                    optimization_objective="min min",
                    crossover="blend",
                    gene_min_value=0,
                    gene_max_value=1,
                    max_generations=150,
                )
                first, second = np.array(get_fitness(population.pareto_front)).T
                self.assertGreater(len(first), 40)
                self.assertLess(np.abs(second - front(first)).max(), 0.05)
                self.assertLess(first.min(), 0.02)
                self.assertGreater(first.max(), 0.95)
                self.assertLess(np.diff(first).max(), 0.15)

    def test_all_the_front_of_a_binary_problem_is_found(self):
        for selection in ["tournament", "rank", "order", "elitism", "random"]:
            with self.subTest(selection=selection):
                population = run_population(
                    CostAndQuality(), selection=selection, elitism_size=30, **BINARY
                )
                found = sorted(set(get_fitness(population.pareto_front)))
                self.assertEqual(found, get_known_front())

    def test_directions_are_respected(self):
        expected = run_population(CostAndQuality(), **BINARY)
        opposite = run_population(
            lambda x: (-(x @ COSTS), -(x @ QUALITIES)),
            optimization_objective="max min",
            **BINARY,
        )
        self.assertEqual(
            sorted(get_fitness(expected.pareto_front)),
            sorted((-a, -b) for a, b in get_fitness(opposite.pareto_front)),
        )

    def test_every_way_to_evaluate_gives_the_same_result(self):
        expected = run_population(CostAndQuality(), max_generations=5, **BINARY)
        for evaluator, workers in [
            (CostAndQuality(), 2),
            (BatchCostAndQuality(), 1),
            (BatchCostAndQuality(), 2),
        ]:
            with self.subTest(evaluator=type(evaluator).__name__, workers=workers):
                population = run_population(
                    evaluator, workers=workers, max_generations=5, **BINARY
                )
                self.assertEqual(
                    get_fitness(population.population), get_fitness(expected.population)
                )

    def test_constraints(self):
        population = run_population(AtLeastThree(), **BINARY)
        self.assertTrue(all(ind.is_feasible for ind in population.pareto_front))
        found = sorted(set(get_fitness(population.pareto_front)))
        self.assertEqual(found, get_known_front(minimum_size=3))

    def test_pareto_front_has_different_and_sorted_solutions(self):
        population = run_population(
            CostAndQuality(), **{**BINARY, "avoid_duplicates": False}
        )
        front = population.pareto_front
        self.assertEqual(len({ind.genes.tobytes() for ind in front}), len(front))
        self.assertEqual(get_fitness(front), sorted(get_fitness(front)))
        for one, other in product(front, repeat=2):
            self.assertFalse(one.dominates(other))

    def test_local_search_only_accepts_dominating_solutions(self):
        def improve(genes):
            genes[1:] = genes[1:] / 2
            return genes

        def change_objective(genes):
            genes[0] = genes[0] / 2
            return genes

        changes = {
            "optimization_objective": "min min",
            "gene_min_value": 0,
            "gene_max_value": 1,
            "max_generations": 10,
        }
        plain, same, better = [
            np.array(
                get_fitness(
                    run_population(zdt1, {"local_search": search}, **changes).population
                )
            )
            for search in [None, change_objective, improve]
        ]
        np.testing.assert_array_equal(plain, same)
        self.assertLess(better[:, 1].min(), plain[:, 1].min())

    def test_there_is_no_single_best(self):
        population = run_population(CostAndQuality(), max_generations=2, **BINARY)
        self.assertIsNone(population.best)
        self.assertEqual(population.stop_reason, "max_generations")
        population.continue_running(3)
        self.assertEqual(population.generation, 6)

    def test_pareto_front_with_one_objective(self):
        population = Population(build_config(seed=1), sphere)
        self.assertEqual(len(population.pareto_front), 0)
        population.run()
        self.assertEqual(population.pareto_front[0].fitness, population.best.fitness)

    def test_incompatible_parameters_are_rejected(self):
        for changes in [
            {"selection": "roulette"},
            {"replacement": "random"},
            {"replacement": "only-offspring"},
            {"replacement": "elitist-stochastic"},
            {"mutation_control": "adaptative"},
            {"max_stagnation": 5},
        ]:
            with self.subTest(**changes):
                config = build_config(optimization_objective="min max", **changes)
                self.assertRaises(ConfigurationError, Population, config, zdt1)

    def test_wrong_objectives_are_rejected(self):
        for directions in ["min maximum", "minimum"]:
            with self.subTest(directions=directions):
                with self.assertRaises(ValueError):
                    build_config(optimization_objective=directions)

    def test_wrong_number_of_values_is_rejected(self):
        for name, evaluator, directions in [
            ("one value", sphere, "min min"),
            ("three values", lambda x: (1, 2, 3), "min min"),
            ("only one objective", lambda x: (1, 2), "min"),
            ("batch, only one objective", BatchCostAndQuality(), "min"),
        ]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    run_population(
                        evaluator, **BINARY, optimization_objective=directions
                    )
