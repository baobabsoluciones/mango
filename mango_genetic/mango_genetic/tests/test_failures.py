import multiprocessing
import os
import pickle
import tempfile
import time
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.population import Islands, Population
from mango_genetic.problem import Problem
from mango_genetic.shared.evaluation import FitnessEvaluator
from mango_genetic.shared.worker_pool import Failure
from mango_genetic.tests.test_operators import build_config, sphere

LIMIT = 4


class UnpicklableError(Exception):
    def __init__(self, one, other):
        super().__init__(f"{one} and {other}")


def is_wrong(genes):
    return genes[0] > LIMIT


def raise_error(genes):
    if is_wrong(genes):
        raise KeyError("wrong solution")
    return sphere(genes)


def raise_unpicklable_error(genes):
    if is_wrong(genes):
        raise UnpicklableError("one", "other")
    return sphere(genes)


def return_nan(genes):
    return float("nan") if is_wrong(genes) else sphere(genes)


def return_none(genes):
    return None if is_wrong(genes) else sphere(genes)


def die(genes):
    if is_wrong(genes):
        os._exit(7)
    return sphere(genes)


def hang(genes):
    if is_wrong(genes):
        time.sleep(60)
    return sphere(genes)


def always_fail(genes):
    raise ZeroDivisionError("It never works")


def two_objectives(genes):
    first = sphere(genes)
    return first, float("nan") if is_wrong(genes) else sphere(genes - 1)


class BatchError(Problem):
    def calculate_fitness(self, x):
        raise NotImplementedError

    def calculate_fitness_batch(self, x):
        if any(is_wrong(genes) for genes in x):
            raise KeyError("wrong batch")
        return (x**2).sum(axis=1)


class InfeasibleNan(Problem):
    def calculate_fitness(self, x):
        return return_nan(x)

    def calculate_violation(self, x):
        return x[0] - LIMIT


def build_population(evaluator, **changes):
    changes = {"seed": 1, "crossover": "blend", "max_generations": 5, **changes}
    return Population(build_config(**changes), evaluator)


def run_in_daemon(queue):
    results = []
    for kind in ["population", "islands"]:
        config = build_config(seed=1, workers=2, max_generations=5)
        algorithm = (
            Population(config, sphere)
            if kind == "population"
            else Islands(config, sphere, number=2, interval=5)
        )
        algorithm.run()
        results.append(algorithm.best.fitness)
    queue.put(results)


class TestRaise(TestCase):
    def test_the_original_error_is_raised(self):
        for evaluator, workers, error, text in [
            (raise_error, 1, KeyError, "wrong solution"),
            (raise_error, 2, KeyError, "wrong solution"),
            (raise_unpicklable_error, 1, UnpicklableError, "one and other"),
            (raise_unpicklable_error, 2, RuntimeError, "one and other"),
            (return_nan, 1, ValueError, "nan"),
            (return_nan, 2, ValueError, "nan"),
            (return_none, 1, ValueError, "None"),
            (BatchError(), 1, KeyError, "wrong batch"),
            (die, 2, RuntimeError, "exit code 7"),
        ]:
            with self.subTest(evaluator=evaluator, workers=workers):
                population = build_population(evaluator, workers=workers)
                with self.assertRaises(error) as context:
                    population.run()
                self.assertIn(text, str(context.exception))
                self.assertIn("genes", context.exception.__notes__[-1])
                self.assertIs(population.last_failure["error"], context.exception)

    def test_genes_of_the_error(self):
        for evaluator, workers in [(raise_error, 1), (raise_error, 2), (die, 2)]:
            with self.subTest(evaluator=evaluator, workers=workers):
                population = build_population(evaluator, workers=workers)
                self.assertRaises(Exception, population.run)
                self.assertTrue(is_wrong(population.last_failure["genes"]))

    def test_nothing_else_is_evaluated_after_the_error(self):
        calls = []

        def evaluate(genes):
            calls.append(genes)
            if len(calls) == 25:
                raise KeyError
            return sphere(genes)

        population = build_population(evaluate)
        self.assertRaises(KeyError, population.run)
        self.assertEqual(len(calls), 25)
        self.assertEqual(population.best.fitness, min(map(sphere, calls[:20])))
        population.run()
        self.assertEqual(population.stop_reason, "max_generations")
        self.assertEqual(len(population.population), 20)

    def test_timeout(self):
        start = time.monotonic()
        population = build_population(hang, evaluation_timeout=0.5)
        self.assertRaises(TimeoutError, population.run)
        self.assertLess(time.monotonic() - start, 30)
        self.assertTrue(is_wrong(population.last_failure["genes"]))

    def test_the_main_process_sleeps_until_the_timeout(self):
        population = build_population(hang, evaluation_timeout=1.5)
        start = time.process_time()
        self.assertRaises(TimeoutError, population.run)
        self.assertLess(time.process_time() - start, 0.75)

    def test_nan_of_several_objectives(self):
        population = build_population(two_objectives, objective=("min", "min"))
        self.assertRaises(ValueError, population.run)


class TestDiscard(TestCase):
    def run_population(self, evaluator, **changes):
        population = build_population(evaluator, on_error="discard", **changes)
        with self.assertLogs("mango_genetic", "WARNING") as logs:
            population.run()
        population.warnings = logs.records
        return population

    def test_every_error_gives_the_same_result(self):
        expected = self.run_population(raise_error)
        failures = expected.history[-1]["failures"]
        self.assertGreater(failures, 0)
        self.assertEqual(len(expected.warnings), failures)
        self.assertEqual(expected.stop_reason, "max_generations")
        self.assertTrue(is_wrong(expected.last_failure["genes"]))
        self.assertLess(expected.best.fitness, 20)
        for evaluator, changes in [
            (raise_error, {"workers": 2}),
            (raise_unpicklable_error, {"workers": 2}),
            (return_nan, {}),
            (return_nan, {"workers": 2}),
            (return_none, {}),
            (BatchError(), {}),
            (BatchError(), {"workers": 2}),
            (die, {"workers": 2}),
            (hang, {"evaluation_timeout": 0.5}),
            (hang, {"workers": 2, "evaluation_timeout": 0.5}),
        ]:
            with self.subTest(evaluator=evaluator, **changes):
                population = self.run_population(evaluator, **changes)
                self.assertEqual(
                    [ind.fitness for ind in population.population],
                    [ind.fitness for ind in expected.population],
                )
                self.assertEqual(
                    [record["failures"] for record in population.history],
                    [record["failures"] for record in expected.history],
                )

    def test_wrong_solutions_are_worse_than_any_other(self):
        for objective in ["min", "max", ("min", "max")]:
            for selection in ["tournament", "rank", "order"]:
                with self.subTest(objective=objective, selection=selection):
                    evaluator = (
                        return_nan if isinstance(objective, str) else (two_objectives)
                    )
                    population = self.run_population(
                        evaluator, objective=objective, selection=selection
                    )
                    self.assertFalse(
                        any(is_wrong(ind.genes) for ind in population.population)
                    )
                    self.assertFalse(
                        any(is_wrong(ind.genes) for ind in population.pareto_front)
                    )

    def test_replacements_and_selections(self):
        for changes in [
            {"selection": "roulette"},
            {"replacement": "random"},
            {"replacement": "elitist-stochastic"},
            {"replacement": "only-offspring"},
            {"mutation": {"type": "uniform", "rate": 0.5, "adapt_every": 1}},
        ]:
            with self.subTest(**changes):
                population = self.run_population(return_nan, **changes)
                self.assertEqual(population.stop_reason, "max_generations")
                self.assertFalse(is_wrong(population.best.genes))
                self.assertTrue(population.best.is_feasible)

    def test_an_evaluator_that_never_works_is_an_error(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                with self.assertRaises(ZeroDivisionError):
                    self.run_population(always_fail, workers=workers)

    def test_an_evaluator_that_stops_working_is_an_error(self):
        calls = []

        def evaluate(genes):
            calls.append(1)
            return always_fail(genes) if len(calls) > 50 else sphere(genes)

        with self.assertRaises(ZeroDivisionError):
            self.run_population(evaluate, max_generations=100)
        self.assertLess(len(calls), 90)

    def test_number_of_failures_in_a_row(self):
        for wrong, expected in [(20, 40), (19, None)]:
            with self.subTest(wrong=wrong):
                calls = []

                def evaluate(genes):
                    calls.append(1)
                    is_failure = len(calls) > 20 and len(calls) % (wrong + 1) != 0
                    return always_fail(genes) if is_failure else sphere(genes)

                if expected is None:
                    population = self.run_population(evaluate, max_generations=10)
                    self.assertEqual(population.stop_reason, "max_generations")
                    self.assertGreater(population.history[-1]["failures"], 100)
                    continue
                calls.append(1)
                with self.assertRaises(ZeroDivisionError):
                    self.run_population(evaluate, max_generations=10)
                self.assertEqual(len(calls), 41)

    def test_fitness_of_the_wrong_solutions(self):
        for objective, expected in [
            ("min", np.inf),
            ("max", -np.inf),
            (("min", "max"), (np.inf, -np.inf)),
        ]:
            with self.subTest(objective=objective):
                evaluator = return_nan if isinstance(objective, str) else two_objectives
                population = self.run_population(
                    evaluator,
                    objective=objective,
                    max_generations=0,
                    population_size=60,
                )
                wrong = [ind for ind in population.population if is_wrong(ind.genes)]
                self.assertGreater(len(wrong), 0)
                for ind in wrong:
                    self.assertEqual((ind.fitness, ind.violation), (expected, np.inf))

    def test_wrong_number_of_values_is_always_an_error(self):
        population = build_population(lambda genes: (1, 2), on_error="discard")
        self.assertRaises(ValueError, population.run)

    def test_local_search(self):
        def improve(genes):
            if genes[1] > 0:
                raise KeyError("wrong local search")
            return genes * 0.9

        self.assertRaises(KeyError, build_population(sphere, local_search=improve).run)
        population = self.run_population(sphere, local_search=improve)
        self.assertEqual(population.stop_reason, "max_generations")

    def test_backup(self):
        population = self.run_population(return_nan)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "backup.npz"
            population.save(path)
            resumed = Population.load(path, population.config, return_nan)
        for one in [population, resumed]:
            one.continue_running(5)
        self.assertEqual(
            [ind.fitness for ind in population.population],
            [ind.fitness for ind in resumed.population],
        )
        self.assertEqual(
            population.history[-1]["failures"], resumed.history[-1]["failures"]
        )

    def test_islands(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                config = build_config(
                    seed=1, crossover="blend", on_error="discard", workers=workers
                )
                islands = Islands(config, return_nan, number=2, interval=10)
                islands.run()
                self.assertFalse(is_wrong(islands.best.genes))
                self.assertEqual(
                    islands.history[-1]["failures"],
                    sum(i.history[-1]["failures"] for i in islands.populations),
                )
                self.assertGreater(islands.history[-1]["failures"], 0)


class TestValidValues(TestCase):
    def test_infeasible_solutions_do_not_need_fitness(self):
        population = build_population(InfeasibleNan())
        population.run()
        self.assertEqual(population.history[-1]["failures"], 0)
        self.assertFalse(is_wrong(population.best.genes))

    def test_infinite_fitness_is_not_a_failure(self):
        for objective, value in [("min", np.inf), ("max", -np.inf)]:
            for selection in ["tournament", "roulette"]:
                with self.subTest(objective=objective, selection=selection):
                    population = build_population(
                        lambda genes: value if is_wrong(genes) else sphere(genes),
                        objective=objective,
                        selection=selection,
                    )
                    population.run()
                    self.assertEqual(population.history[-1]["failures"], 0)
                    self.assertTrue(np.isfinite(population.best.fitness))


class TestProcesses(TestCase):
    def test_a_daemonic_process_evaluates_the_solutions_itself(self):
        queue = multiprocessing.Queue()
        process = multiprocessing.Process(
            target=run_in_daemon, args=(queue,), daemon=True
        )
        process.start()
        results = queue.get(timeout=60)
        process.join()
        population = Population(build_config(seed=1, max_generations=5), sphere)
        population.run()
        self.assertEqual(results[0], population.best.fitness)
        self.assertEqual(len(results), 2)

    def test_only_the_wrong_solution_of_a_group_fails(self):
        genes = [np.full(3, value / 10) for value in range(60)]
        with FitnessEvaluator(die, workers=2) as evaluate:
            evaluate._seconds_per_solution = 0
            results = evaluate(genes)
        for solution, result in zip(genes, results):
            if is_wrong(solution):
                self.assertIsInstance(result, Failure)
            else:
                self.assertEqual(result[0], sphere(solution))

    def test_processes_are_closed(self):
        for evaluator, error in [(sphere, None), (raise_error, KeyError)]:
            with self.subTest(evaluator=evaluator):
                population = build_population(evaluator, workers=3)
                if error is None:
                    population.run()
                else:
                    self.assertRaises(error, population.run)
                self.assertEqual(multiprocessing.active_children(), [])

    def test_failures_can_be_sent_to_other_processes(self):
        failure = pickle.loads(pickle.dumps(Failure(KeyError("text"))))
        self.assertEqual(str(failure.error), "'text'")
