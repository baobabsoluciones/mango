import tempfile
from itertools import product
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import Elitism, Tournament
from mango_genetic.population import Islands, Population
from mango_genetic.problem import Problem
from mango_genetic.tests.test_operators import (
    build_config,
    build_individuals,
    build_population,
)

VALUES = np.array([12, 7, 9, 15, 4, 11, 6, 8, 13, 5])
WEIGHTS = np.array([5, 3, 4, 7, 2, 6, 3, 4, 6, 3])
CAPACITY = 20
SELECTIONS = ["elitism", "rank", "order", "roulette", "tournament"]


class Knapsack(Problem):
    def __init__(self, sign=1, capacity=CAPACITY):
        super().__init__()
        self.sign = sign
        self.capacity = capacity

    def calculate_fitness(self, x):
        return float(self.sign * (x @ VALUES))

    def calculate_violation(self, x):
        return x @ WEIGHTS - self.capacity


class BatchKnapsack(Knapsack):
    def calculate_violation(self, x):
        raise AssertionError("The solutions should be evaluated in a batch")

    def calculate_violation_batch(self, x):
        return x @ WEIGHTS - self.capacity


class WrongKnapsack(Knapsack):
    def __init__(self, violation):
        super().__init__()
        self.violation = violation

    def calculate_violation(self, x):
        return self.violation


class WrongBatchKnapsack(Knapsack):
    def calculate_violation_batch(self, x):
        return 0


class MatrixKnapsack(Knapsack):
    def calculate_violation_batch(self, x):
        return np.zeros((len(x), 1))


def run_knapsack(problem=None, **changes):
    config = build_config(
        **{
            "seed": 1,
            "encoding": "binary",
            "lower": 0,
            "upper": 1,
            "objective": "max",
            "population_size": 50,
            "max_generations": 40,
            **changes,
        }
    )
    population = Population(config, problem or Knapsack())
    population.run()
    return population


def set_violations(individuals, violations):
    for individual, violation in zip(individuals, violations):
        individual.violation = violation


class TestConstraints(TestCase):
    def test_optimal_solution_is_found(self):
        solutions = np.array(list(product([0, 1], repeat=10)))
        optimum = (solutions @ VALUES)[solutions @ WEIGHTS <= CAPACITY].max()
        for objective, sign in [("max", 1), ("min", -1)]:
            for selection in SELECTIONS:
                for replacement in ["elitist", "elitist-stochastic"]:
                    with self.subTest(
                        objective=objective,
                        selection=selection,
                        replacement=replacement,
                    ):
                        population = run_knapsack(
                            Knapsack(sign),
                            objective=objective,
                            selection=selection,
                            replacement=replacement,
                            avoid_duplicates=True,
                            max_generations=100,
                        )
                        self.assertTrue(population.best.is_feasible)
                        self.assertEqual(population.best.fitness, sign * optimum)

    def test_violation_of_the_individuals(self):
        for problem, workers in [
            (Knapsack(), 1),
            (Knapsack(), 2),
            (BatchKnapsack(), 1),
            (BatchKnapsack(), 2),
        ]:
            with self.subTest(problem=type(problem).__name__, workers=workers):
                population = run_knapsack(problem, workers=workers, max_generations=0)
                for individual in population.population:
                    excess = individual.genes @ WEIGHTS - CAPACITY
                    self.assertEqual(individual.violation, max(0, excess))
                    self.assertEqual(individual.is_feasible, excess <= 0)
                    self.assertEqual(individual.fitness, individual.genes @ VALUES)

    def test_least_violated_solution_when_none_is_feasible(self):
        population = run_knapsack(Knapsack(capacity=-1))
        self.assertFalse(population.best.is_feasible)
        self.assertEqual(population.best.violation, 1)
        self.assertEqual(population.best.genes.sum(), 0)

    def test_selection_favours_feasible_individuals(self):
        fitness = [10, 20, 30, 40, 50, 60]
        violations = [5, 0, 1, 0, 0, 3]
        for objective, best_first in [
            ("min", [1, 3, 4, 2, 5, 0]),
            ("max", [4, 3, 1, 2, 5, 0]),
        ]:
            for selection in [Elitism(size=3), *SELECTIONS[1:]]:
                with self.subTest(objective=objective, selection=selection):
                    population = build_population(
                        fitness,
                        objective=objective,
                        selection=selection,
                        offspring_size=5000,
                        seed=1,
                    )
                    set_violations(population.population, violations)
                    individuals = list(population.population)
                    population.selection()
                    positions = [
                        individuals.index(ind) for ind in population.population
                    ]
                    probs = np.empty(6)
                    probs[positions] = population.selection_probs
                    self.assertTrue(np.all(np.diff(probs[best_first]) <= 0))
                    self.assertGreater(probs[best_first[0]], probs[best_first[3]])

    def test_elitist_replacement_keeps_feasible_individuals(self):
        for objective, expected in [("min", [3, 4, 2]), ("max", [4, 3, 2])]:
            with self.subTest(objective=objective):
                population = build_population(
                    [1, 9, 5],
                    [6, 7, 8],
                    objective=objective,
                    selection=Tournament(size=1),
                )
                config = population.config
                population.offspring = build_individuals([6, 7, 8], config)
                set_violations(population.population, [2, 2, 1])
                set_violations(population.offspring, [0, 0, 3])
                everyone = [*population.population, *population.offspring]
                population.replace()
                self.assertEqual(
                    [everyone.index(ind) for ind in population.population], expected
                )

    def test_fitness_of_infeasible_solutions_is_not_used(self):
        class OnlyFeasible(Knapsack):
            def calculate_fitness(self, x):
                if self.calculate_violation(x) > 0:
                    return float("nan")
                return super().calculate_fitness(x)

        for selection in SELECTIONS:
            for replacement in ["elitist", "elitist-stochastic"]:
                with self.subTest(selection=selection, replacement=replacement):
                    changes = {"selection": selection, "replacement": replacement}
                    population = run_knapsack(OnlyFeasible(), **changes)
                    self.assertTrue(population.best.is_feasible)
                    self.assertGreater(population.best.fitness, 0)

    def test_local_search_can_make_a_solution_feasible(self):
        def remove_heaviest(genes):
            while genes @ WEIGHTS > CAPACITY:
                genes[np.argmax(genes * WEIGHTS)] = 0
            return genes

        config = build_config(
            seed=1,
            encoding="binary",
            lower=0,
            upper=1,
            objective="max",
            max_generations=0,
            population_size=2,
            local_search=remove_heaviest,
        )
        population = Population(
            config,
            Knapsack(),
            initial_solutions=[[1] * 10, [1] * 9 + [0]],
        )
        population.run()
        self.assertTrue(population.best.is_feasible)
        self.assertLessEqual(population.best.genes @ WEIGHTS, CAPACITY)

    def test_problems_without_constraints_are_feasible(self):
        population = run_knapsack(lambda genes: float(genes.sum()))
        self.assertTrue(all(ind.is_feasible for ind in population.population))

    def test_wrong_violations_are_rejected(self):
        for problem in [
            WrongKnapsack(float("nan")),
            WrongBatchKnapsack(),
            MatrixKnapsack(),
        ]:
            with self.subTest(problem=type(problem).__name__):
                self.assertRaises(ValueError, run_knapsack, problem)


class NamedKnapsack(Knapsack):
    def calculate_violation(self, x):
        return {"weight": x @ WEIGHTS - self.capacity, "size": x.sum() - 4}


class BatchNamedKnapsack(NamedKnapsack):
    def calculate_violation(self, x):
        raise AssertionError("The solutions should be evaluated in a batch")

    def calculate_violation_batch(self, x):
        return {"weight": x @ WEIGHTS - self.capacity, "size": x.sum(axis=1) - 4}


class WrongNamedKnapsack(Knapsack):
    def calculate_violation(self, x):
        return {"weight": 1, "size": float("nan")}


class TestNamedConstraints(TestCase):
    def test_violation_of_each_constraint(self):
        for problem in [NamedKnapsack(), BatchNamedKnapsack()]:
            for workers in [1, 2]:
                with self.subTest(problem=type(problem).__name__, workers=workers):
                    population = run_knapsack(
                        problem, max_generations=0, workers=workers
                    )
                    for ind in population.population:
                        expected = {
                            "weight": max(0, ind.genes @ WEIGHTS - CAPACITY),
                            "size": max(0, ind.genes.sum() - 4),
                        }
                        self.assertEqual(ind.violations, expected)
                        self.assertEqual(ind.violation, sum(expected.values()))
                    self.assertEqual(
                        population.history[0]["violated"],
                        {
                            name: np.mean(
                                [i.violations[name] > 0 for i in population.population]
                            )
                            for name in ["weight", "size"]
                        },
                    )

    def test_optimal_solution_is_found(self):
        solutions = np.array(list(product([0, 1], repeat=10)))
        is_valid = (solutions @ WEIGHTS <= CAPACITY) & (solutions.sum(axis=1) <= 4)
        population = run_knapsack(NamedKnapsack())
        self.assertEqual(population.best.fitness, (solutions @ VALUES)[is_valid].max())
        self.assertEqual(population.best.violations, {"weight": 0, "size": 0})

    def test_constraints_without_names(self):
        population = run_knapsack(max_generations=1)
        self.assertIsNone(population.best.violations)
        self.assertNotIn("violated", population.history[-1])

    def test_values_that_are_not_numbers_are_rejected(self):
        self.assertRaises(ValueError, run_knapsack, WrongNamedKnapsack())

    def test_backup_and_islands(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            population = run_knapsack(NamedKnapsack(), max_generations=2)
            population.save(path)
            resumed = Population.load(path, population.config, NamedKnapsack())
            for one in [population, resumed]:
                one.continue_running(3)
        for one, other in zip(population.population, resumed.population):
            self.assertEqual(one.violations, other.violations)
        islands = Islands(population.config, NamedKnapsack(), number=2, interval=1)
        islands.run()
        for island in islands.populations:
            for ind in island.population:
                self.assertEqual(sum(ind.violations.values()), ind.violation)
