import logging
from unittest import TestCase

import numpy as np

from mango_genetic.population import Population
from mango_genetic.problem import Problem
from mango_genetic.tests.test_operators import build_config, sphere

KEYS = {
    "generation",
    "evaluations",
    "failures",
    "elapsed_time",
    "best_fitness",
    "mean_fitness",
    "worst_fitness",
    "lowest_violation",
    "feasible",
    "diversity",
}


class Constrained(Problem):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def calculate_fitness(self, x):
        return sphere(x)

    def calculate_violation(self, x):
        return self.limit - x.sum()


def run_population(evaluator=sphere, initial_solutions=None, **changes):
    population = Population(
        build_config(**{"seed": 1, **changes}), evaluator, initial_solutions
    )
    population.run()
    return population


def get_column(population, name):
    return [record[name] for record in population.history]


class TestHistory(TestCase):
    def test_there_is_a_record_for_each_generation(self):
        population = run_population(max_generations=5, crossover="blend")
        self.assertEqual(get_column(population, "generation"), [0, 1, 2, 3, 4, 5])
        self.assertEqual(
            get_column(population, "evaluations"), [20, 40, 60, 80, 100, 120]
        )
        self.assertEqual(set(population.history[0]), KEYS)

    def test_history_continues_in_the_next_run(self):
        population = run_population(max_generations=3)
        population.continue_running(2)
        self.assertEqual(get_column(population, "generation"), [0, 1, 2, 3, 4, 5])
        times = get_column(population, "elapsed_time")
        self.assertEqual(times, sorted(times))
        self.assertGreater(times[0], 0)

    def test_values_describe_the_population(self):
        for objective in ["min", "max"]:
            with self.subTest(objective=objective):
                population = run_population(objective=objective)
                fitness = [ind.fitness for ind in population.population]
                last = population.history[-1]
                worst = max(fitness) if objective == "min" else min(fitness)
                self.assertEqual(last["best_fitness"], population.best.fitness)
                self.assertAlmostEqual(last["mean_fitness"], np.mean(fitness))
                self.assertEqual(last["worst_fitness"], worst)
                self.assertEqual(last["feasible"], 1)
                self.assertEqual(last["lowest_violation"], 0)

    def test_best_fitness_never_gets_worse(self):
        for objective, sign in [("min", -1), ("max", 1)]:
            with self.subTest(objective=objective):
                population = run_population(objective=objective, replacement="random")
                best = sign * np.array(get_column(population, "best_fitness"))
                self.assertTrue(np.all(np.diff(best) >= 0))

    def test_diversity(self):
        population = run_population(
            initial_solutions=[[1] * 10] * 15, max_generations=0
        )
        self.assertEqual(population.history[0]["diversity"], 6 / 20)

    def test_constraints(self):
        population = run_population(Constrained(10), max_generations=0)
        feasible = [ind.fitness for ind in population.population if ind.is_feasible]
        record = population.history[0]
        self.assertTrue(0 < len(feasible) < 20)
        self.assertEqual(record["feasible"], len(feasible) / 20)
        self.assertAlmostEqual(record["mean_fitness"], np.mean(feasible))
        self.assertEqual(record["worst_fitness"], max(feasible))

    def test_no_feasible_solution(self):
        population = run_population(Constrained(1000), max_generations=2)
        record = population.history[-1]
        for name in ["best_fitness", "mean_fitness", "worst_fitness"]:
            self.assertIsNone(record[name])
        self.assertEqual(record["feasible"], 0)
        self.assertEqual(record["lowest_violation"], population.best.violation)

    def test_several_objectives(self):
        population = run_population(
            lambda x: (sphere(x), float(x.sum())), objective=("min", "max")
        )
        fitness = np.array([ind.fitness for ind in population.population])
        record = population.history[-1]
        self.assertEqual(set(record), KEYS | {"front_size", "hypervolume"})
        self.assertEqual(
            record["best_fitness"], (fitness[:, 0].min(), fitness[:, 1].max())
        )
        self.assertEqual(
            record["worst_fitness"], (fitness[:, 0].max(), fitness[:, 1].min())
        )
        self.assertEqual(record["front_size"], len(population.pareto_front))

    def test_evaluations_of_the_local_search_are_counted(self):
        population = run_population(
            local_search=lambda genes: genes / 2, max_generations=2
        )
        self.assertEqual(get_column(population, "evaluations"), [21, 42, 63])


class TestLogging(TestCase):
    def test_messages(self):
        for interval, expected in [(None, []), (4, [0, 4, 8]), (1, range(11))]:
            with self.subTest(interval=interval):
                with self.assertLogs("mango_genetic", logging.INFO) as logs:
                    run_population(max_generations=10, log_interval=interval)
                messages = [record.getMessage() for record in logs.records]
                self.assertIn("generation 1 of 10", messages[0])
                self.assertIn("max_generations", messages[-1])
                self.assertIn("best fitness", messages[-1])
                self.assertEqual(
                    [message.split(":")[0] for message in messages[1:-1]],
                    [f"Generation {number}" for number in expected],
                )

    def test_messages_without_a_single_best_fitness(self):
        for name, evaluator, objective, expected in [
            ("not feasible", Constrained(1000), "min", "no feasible solution"),
            (
                "two objectives",
                lambda x: (1.5, x.sum()),
                ("min", "min"),
                "fitness 1.5, ",
            ),
        ]:
            with self.subTest(name):
                with self.assertLogs("mango_genetic", logging.INFO) as logs:
                    run_population(evaluator, objective=objective)
                self.assertIn(expected, logs.records[-1].getMessage())

    def test_wrong_interval_is_rejected(self):
        self.assertRaises(ValueError, build_config, log_interval=0)
