import tempfile
import threading
import time
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.population import Islands, Population
from mango_genetic.problem import Evaluation, Problem
from mango_genetic.tests.test_operators import build_config, sphere


def with_data(genes):
    return Evaluation(sphere(genes), data={"total": genes.sum(), "genes": genes})


class DataProblem(Problem):
    def calculate_fitness(self, x):
        return Evaluation(sphere(x), data=float(x.sum()))

    def calculate_violation(self, x):
        return -x[0]


class BatchDataProblem(DataProblem):
    def calculate_fitness_batch(self, x):
        return Evaluation((x**2).sum(axis=1), data=[float(row.sum()) for row in x])


def run_population(evaluator=sphere, **changes):
    changes = {"seed": 1, "crossover": "blend", **changes}
    population = Population(build_config(**changes), evaluator)
    population.run()
    return population


def run_islands(evaluator=sphere, **changes):
    changes = {"seed": 1, "crossover": "blend", **changes}
    islands = Islands(build_config(**changes), evaluator, number=3, interval=5)
    islands.run()
    return islands


class TestMaxEvaluations(TestCase):
    def test_number_of_evaluations_is_exact(self):
        for replacement in ["elitist", "only-offspring"]:
            for limit, generation in [(1, 1), (20, 1), (25, 2), (60, 3)]:
                with self.subTest(replacement=replacement, limit=limit):
                    calls = []

                    def evaluate(genes):
                        calls.append(1)
                        return sphere(genes)

                    population = run_population(
                        evaluate, max_evaluations=limit, replacement=replacement
                    )
                    self.assertEqual(len(calls), limit)
                    self.assertEqual(population.stop_reason, "max_evaluations")
                    self.assertEqual(population.generation, generation)
                    self.assertEqual(len(population.population), 20)
                    self.assertIsNotNone(population.best.fitness)

    def test_local_search_is_included(self):
        population = run_population(
            max_evaluations=43, local_search=lambda genes: genes / 2
        )
        self.assertEqual(population.stop_reason, "max_evaluations")
        self.assertEqual(population.history[-1]["evaluations"], 43)

    def test_running_again_does_not_evaluate_more(self):
        for limit in [5, 50]:
            with self.subTest(limit=limit):
                population = run_population(max_evaluations=limit)
                best = population.best.fitness
                population.continue_running(10)
                self.assertEqual(population.stop_reason, "max_evaluations")
                self.assertEqual(population.best.fitness, best)

    def test_a_backup_can_continue_with_a_higher_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            run_population(max_evaluations=7, backup=path)
            config = build_config(seed=1, crossover="blend", max_evaluations=100)
            population = Population.load(path, config, sphere)
            population.run()
        expected = run_population(max_evaluations=100)
        self.assertEqual(population.best.fitness, expected.best.fitness)
        self.assertEqual(population.history[-1]["evaluations"], 100)

    def test_islands_share_the_evaluations(self):
        results = []
        for workers in [1, 2]:
            islands = run_islands(
                max_evaluations=500, max_generations=1000, workers=workers
            )
            self.assertEqual(islands.stop_reason, "max_evaluations")
            self.assertEqual(islands.history[-1]["evaluations"], 500)
            results.append(islands.best.fitness)
        self.assertEqual(*results)
        self.assertRaises(ValueError, run_islands, max_evaluations=2)


class TestTargetFitness(TestCase):
    def test_target(self):
        for objective, sign in [("min", 1), ("max", -1)]:
            with self.subTest(objective=objective):
                population = run_population(
                    lambda genes: sign * sphere(genes),
                    objective=objective,
                    target_fitness=sign * 10,
                    max_generations=500,
                )
                self.assertEqual(population.stop_reason, "target_fitness")
                values = [
                    sign * record["best_fitness"] for record in population.history
                ]
                self.assertLessEqual(values[-1], 10)
                self.assertGreater(values[-2], 10)
                generation = population.generation
                population.continue_running(5)
                self.assertEqual(population.generation, generation)

    def test_target_reached_in_the_first_population(self):
        population = run_population(target_fitness=1e6)
        self.assertEqual(population.stop_reason, "target_fitness")
        self.assertEqual(len(population.history), 1)

    def test_target_reached_in_the_last_generation(self):
        fitness = run_population(max_generations=5).best.fitness
        population = run_population(max_generations=5, target_fitness=fitness)
        self.assertEqual(population.stop_reason, "target_fitness")

    def test_infeasible_solutions_do_not_reach_it(self):
        class Impossible(DataProblem):
            def calculate_violation(self, x):
                return 1

        population = run_population(Impossible(), target_fitness=1e6)
        self.assertEqual(population.stop_reason, "max_generations")

    def test_several_objectives_are_rejected(self):
        self.assertRaises(
            ValueError, build_config, objective=("min", "min"), target_fitness=1
        )

    def test_islands(self):
        islands = run_islands(target_fitness=5, max_generations=1000)
        self.assertEqual(islands.stop_reason, "target_fitness")
        self.assertLessEqual(islands.best.fitness, 5)


class TestOnGeneration(TestCase):
    def test_it_is_called_after_each_generation(self):
        generations = []
        run_population(
            max_generations=4,
            on_generation=lambda p: generations.append(p.history[-1]["generation"]),
        )
        self.assertEqual(generations, [0, 1, 2, 3, 4])

    def test_the_result_does_not_change(self):
        expected = run_population().best.genes
        result = run_population(on_generation=lambda population: True).best.genes
        np.testing.assert_array_equal(result, expected)

    def test_cancel(self):
        for last in [0, 3]:
            with self.subTest(last=last):

                def cancel(population):
                    if population.history[-1]["generation"] == last:
                        population.cancel()

                population = run_population(on_generation=cancel)
                self.assertEqual(population.stop_reason, "cancelled")
                self.assertEqual(len(population.history), last + 1)
                population.continue_running(0)
                self.assertEqual(population.stop_reason, "max_generations")

    def test_cancel_from_another_thread(self):
        def slow(genes):
            time.sleep(0.001)
            return sphere(genes)

        population = Population(build_config(max_generations=10**6), slow)
        timer = threading.Timer(0.3, population.cancel)
        timer.start()
        population.run()
        timer.join()
        self.assertEqual(population.stop_reason, "cancelled")

    def test_islands(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                generations = []

                def update(islands):
                    generations.append(islands.generation)
                    if islands.generation == 10:
                        islands.cancel()

                islands = run_islands(on_generation=update, workers=workers)
                self.assertEqual(generations, [5, 10])
                self.assertEqual(islands.stop_reason, "cancelled")


class TestData(TestCase):
    def check(self, individuals):
        for ind in individuals:
            self.assertEqual(ind.fitness, sphere(ind.genes))
            self.assertEqual(ind.data["total"], ind.genes.sum())

    def test_data_belongs_to_each_individual(self):
        for changes in [
            {},
            {"workers": 2},
            {"encoding": "binary", "length": 8, "crossover": "mask"},
            {"encoding": "binary", "crossover": "mask", "avoid_duplicates": False},
            {"local_search": lambda genes: genes / 2},
        ]:
            with self.subTest(**changes):
                population = run_population(with_data, **changes)
                self.check([population.best, *population.population])

    def test_several_objectives(self):
        population = run_population(
            lambda x: Evaluation((sphere(x), x.sum()), data=x.max()),
            objective=("min", "max"),
        )
        for ind in population.pareto_front:
            self.assertEqual(ind.data, ind.genes.max())

    def test_problems(self):
        results = []
        for problem in [DataProblem(), BatchDataProblem()]:
            population = run_population(problem)
            for ind in population.population:
                self.assertEqual(ind.data, float(ind.genes.sum()))
            self.assertTrue(population.best.is_feasible)
            results.append(population.best.data)
        self.assertAlmostEqual(*results)

    def test_wrong_number_of_data_in_a_batch(self):
        class Wrong(BatchDataProblem):
            def calculate_fitness_batch(self, x):
                return Evaluation((x**2).sum(axis=1), data=[1, 2])

        self.assertRaises(ValueError, run_population, Wrong())

    def test_without_data(self):
        self.assertIsNone(run_population().best.data)

    def test_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            changes = {"encoding": "binary", "crossover": "mask"}
            population = run_population(with_data, backup=path, **changes)
            resumed = Population.load(path, population.config, with_data)
            self.check([resumed.best, *resumed.population])
            self.assertEqual(resumed.best.data["genes"], resumed.best.genes.tolist())
            resumed.continue_running(10)
            self.check([resumed.best, *resumed.population])

    def test_data_that_can_not_be_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TypeError) as context:
                run_population(
                    lambda genes: Evaluation(sphere(genes), data=object()),
                    backup=Path(folder) / "backup.npz",
                )
            self.assertIn("data of the individuals", str(context.exception))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_islands(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                islands = run_islands(with_data, workers=workers)
                self.check([islands.best])
                for population in islands.populations:
                    self.check(population.population)


class TestStopLimits(TestCase):
    def test_target_fitness_is_reached_when_it_is_equal(self):
        for objective, target in [("max", 5.0), ("min", 0.0)]:
            with self.subTest(objective=objective):
                population = run_population(
                    encoding="binary",
                    crossover="mask",
                    length=5,
                    objective=objective,
                    target_fitness=target,
                )
                self.assertEqual(population.stop_reason, "target_fitness")
                self.assertEqual(population.best.fitness, target)

    def test_diversity_with_one_or_two_different_individuals(self):
        for number, expected in [(1, True), (2, False)]:
            with self.subTest(number=number):
                genes = np.zeros((20, 10))
                genes[:number] = np.arange(1, number + 1)[:, None]
                config = build_config(seed=1, avoid_duplicates=False, max_generations=0)
                population = Population(config, sphere, genes)
                population.run()
                self.assertIs(population.stop(), expected)

    def test_data_of_known_solutions_after_resuming(self):
        for evaluator in [
            lambda x: Evaluation(sphere(x), data=x.tolist()),
            DataProblem(),
        ]:
            with self.subTest(evaluator=evaluator):
                config = build_config(encoding="binary", length=6, seed=1)
                population = Population(config, evaluator)
                population.run()
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "backup.npz"
                    population.save(path)
                    resumed = Population.load(path, config, evaluator)
                known = population._cache.items()
                self.assertTrue(all(result[2] is not None for _, result in known))
                self.assertEqual(resumed._cache.items(), known)
