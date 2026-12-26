import tempfile
from itertools import product
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import LSHADE, AdaptivePenalty, GeneticConfig, Real
from mango_genetic.individual import Individual
from mango_genetic.population import Islands, Population
from mango_genetic.shared.penalty import MAX_CHANGE, Penalty
from mango_genetic.tests.test_backup import get_state
from mango_genetic.tests.test_constraints import (
    CAPACITY,
    SELECTIONS,
    VALUES,
    WEIGHTS,
    Knapsack,
    NamedKnapsack,
)
from mango_genetic.tests.test_operators import build_config

SOLUTIONS = np.array(list(product([0, 1], repeat=10)))
OPTIMUM = (SOLUTIONS @ VALUES)[SOLUTIONS @ WEIGHTS <= CAPACITY].max()


def build_individuals(fitness, violation):
    individuals = []
    for i, values in enumerate(zip(fitness, violation)):
        individual = Individual(genes=np.array([i]), idx=i, config=build_config())
        individual.fitness, individual.violation = values
        individuals.append(individual)
    return np.array(individuals, dtype=Individual)


def build_population(problem=None, **changes):
    config = build_config(
        **{
            "seed": 1,
            "encoding": "binary",
            "length": 10,
            "objective": "max",
            "population_size": 20,
            "max_generations": 40,
            "constraints": "adaptive-penalty",
            **changes,
        }
    )
    return Population(config, problem or Knapsack())


class TestPenalty(TestCase):
    def test_first_weight_with_one_fitness(self):
        for fitness, violation in [([5], [4]), ([5, 5], [0, 4]), ([5, np.inf], [4, 1])]:
            with self.subTest(fitness=fitness):
                penalty = Penalty(AdaptivePenalty())
                penalty.start(build_individuals(fitness, violation))
                self.assertEqual(penalty.weight, 0.25)

    def test_limits_of_the_weight(self):
        for violation, limit in [(1, MAX_CHANGE), (0, 1 / MAX_CHANGE)]:
            with self.subTest(violation=violation):
                penalty = Penalty(AdaptivePenalty())
                penalty.start(build_individuals([5], [1]))
                for _ in range(1000):
                    penalty.adapt(build_individuals([5], [violation]))
                self.assertEqual(penalty.weight, limit)

    def test_first_weight(self):
        penalty = Penalty(AdaptivePenalty())
        penalty.start(build_individuals([1, 5], [0, 0]))
        self.assertIsNone(penalty.weight)
        penalty.adapt(build_individuals([1, 5], [0, 0]))
        penalty.start(build_individuals([1, 5, np.inf, 11], [0, 2, np.inf, 4]))
        self.assertEqual(penalty.weight, 2.5)
        penalty.start(build_individuals([0, 100], [1, 1]))
        self.assertEqual(penalty.weight, 2.5)

    def test_first_weight_with_equal_fitness(self):
        for fitness in [[3, 3], [np.inf, np.inf]]:
            penalty = Penalty(AdaptivePenalty())
            penalty.start(build_individuals(fitness, [0, 2]))
            self.assertEqual(penalty.weight, 0.5)

    def test_adaptation(self):
        for number, expected in [(2, 1.1), (3, 1), (5, 1), (6, 1 / 1.1)]:
            with self.subTest(feasible=number):
                penalty = Penalty(AdaptivePenalty())
                penalty.start(build_individuals([0, 1], [0, 1]))
                violation = [0] * number + [1] * (10 - number)
                penalty.adapt(build_individuals([0] * 10, violation))
                self.assertAlmostEqual(penalty.weight, expected)

    def test_weight_is_always_finite(self):
        for violation in [0, 1]:
            penalty = Penalty(AdaptivePenalty())
            penalty.start(build_individuals([0, 1], [0, 1]))
            children = build_individuals([0], [violation])
            for _ in range(10_000):
                penalty.adapt(children)
            self.assertGreater(penalty.weight, 0)
            self.assertLess(penalty.weight, 1e10)


class TestAdaptivePenalty(TestCase):
    def test_individuals_are_sorted(self):
        for objective, sign in [("min", 1), ("max", -1)]:
            with self.subTest(objective=objective):
                population = build_population(objective=objective)
                fitness = np.array([3, 1, 0, np.nan, 2, 9])
                individuals = build_individuals(sign * fitness, [0, 1, 6, 1, 0, np.inf])
                population._penalty.start(individuals[:2])
                comparable = population._get_comparable_fitness(individuals)
                expected = sign * np.array([3, 3, 12, np.inf, 2, np.inf])
                np.testing.assert_array_equal(comparable, expected)
                order = population._best_first(individuals)
                self.assertEqual(order.tolist(), [4, 0, 1, 2, 3, 5])

    def test_optimum_is_found(self):
        changes = [{"selection": selection} for selection in SELECTIONS]
        changes += [
            {"replacement": "elitist-stochastic"},
            {"replacement": "diversity"},
            {"replacement": "random"},
            {"replacement": "only-offspring"},
            {"workers": 2},
        ]
        for change in changes:
            with self.subTest(**change):
                population = build_population(**change)
                population.run()
                self.assertTrue(population.best.is_feasible)
                self.assertEqual(population.best.fitness, OPTIMUM)

    def test_minimize(self):
        population = build_population(Knapsack(sign=-1), objective="min")
        population.run()
        self.assertEqual(population.best.fitness, -OPTIMUM)

    def test_infeasible_solutions_survive(self):
        population = build_population(max_generations=20)
        population.run()
        self.assertLess(population.history[-1]["feasible"], 1)
        self.assertGreater(population.history[-1]["penalty"], 0)
        other = build_population(max_generations=20, constraints="feasible-first")
        other.run()
        self.assertEqual(other.history[-1]["feasible"], 1)
        self.assertNotIn("penalty", other.history[-1])

    def test_without_constraints(self):
        def evaluate(x):
            return float(x @ VALUES)

        population = build_population(evaluate)
        expected = build_population(evaluate, constraints="feasible-first")
        for one in [population, expected]:
            one.run()
        self.assertIsNone(population.history[-1]["penalty"])
        self.assertEqual(population.best.fitness, expected.best.fitness)

    def test_failures(self):
        class Wrong(Knapsack):
            def calculate_fitness(self, x):
                if x[0] == 1 and x[1] == 1:
                    raise RuntimeError("wrong solution")
                return super().calculate_fitness(x)

        population = build_population(Wrong(), on_error="discard")
        with self.assertLogs("mango_genetic", "WARNING"):
            population.run()
        self.assertTrue(population.best.is_feasible)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            population = build_population(NamedKnapsack(), max_generations=5)
            population.run()
            population.save(path)
            resumed = Population.load(path, population.config, NamedKnapsack())
            for one in [population, resumed]:
                one.continue_running(5)
            self.assertEqual(get_state(resumed), get_state(population))

            other = build_population(max_generations=1, constraints="feasible-first")
            other.run()
            other.save(path)
            resumed = Population.load(path, build_population().config, Knapsack())
            resumed.run()
            self.assertEqual(resumed.best.fitness, OPTIMUM)

    def test_islands(self):
        config = build_population().config
        results = []
        for workers in [1, 2]:
            islands = Islands(
                config.model_copy(update={"workers": workers}),
                Knapsack(),
                number=2,
                interval=5,
            )
            islands.run()
            self.assertEqual(islands.best.fitness, OPTIMUM)
            results.append([get_state(island) for island in islands.populations])
        self.assertEqual(*results)

    def test_configuration(self):
        for constraints in [AdaptivePenalty, {"type": "adaptive-penalty"}]:
            config = build_population(constraints=constraints).config
            self.assertEqual(config.constraints, AdaptivePenalty())
        for changes in [
            {"constraints": "other"},
            {"constraints": {"type": "adaptive-penalty", "feasible_share": [0.5, 0.3]}},
            {"constraints": {"type": "adaptive-penalty", "feasible_share": [0, 1.1]}},
            {"objective": ("min", "min")},
            {"objective": ("min", "min"), "several_objectives": "priority"},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_population, **changes)
        with self.assertRaisesRegex(ValueError, "adaptive-penalty"):
            GeneticConfig(
                objective="min",
                encoding=Real(length=5, lower=0, upper=1),
                algorithm=LSHADE(),
                constraints="adaptive-penalty",
            )
