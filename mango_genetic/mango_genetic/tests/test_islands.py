import logging
import os
import tempfile
import time
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import Backup, Blend, Uniform
from mango_genetic.population import Islands, Population
from mango_genetic.problem import Evaluation, Problem
from mango_genetic.tests.test_backup import get_state
from mango_genetic.tests.test_operators import build_config, sphere


class Knapsack(Problem):
    def calculate_fitness(self, x):
        return float(x @ np.arange(1, 11))

    def calculate_violation(self, x):
        return float(x.sum() - 3)


class ProcessId(Problem):
    def calculate_fitness(self, x):
        return os.getpid()


def two_objectives(genes):
    return sphere(genes), sphere(genes - 1)


def with_data(genes):
    return Evaluation(sphere(genes), data=genes.tolist())


def slow_sphere(genes):
    time.sleep(0.001)
    return sphere(genes)


def build_islands(evaluator=sphere, solutions=None, **changes):
    options = {"number": 3, "interval": 5, "migrants": 2, "changes": None}
    for name in options:
        options[name] = changes.pop(name, options[name])
    config = build_config(**{"seed": 1, **changes})
    return Islands(config, evaluator, initial_solutions=solutions, **options)


def run_islands(evaluator=sphere, solutions=None, **changes):
    islands = build_islands(evaluator, solutions, **changes)
    islands.run()
    return islands


def get_genes(population):
    return np.array([ind.genes for ind in population.population])


class TestIslands(TestCase):
    def assert_same_run(self, one, other):
        self.assertEqual(one.stop_reason, other.stop_reason)
        self.assertEqual(one.generation, other.generation)
        for first, second in zip(one.populations, other.populations):
            np.testing.assert_array_equal(get_genes(first), get_genes(second))
            for name in ["idx", "fitness", "violation", "parents_idx"]:
                self.assertEqual(
                    [getattr(ind, name) for ind in first.population],
                    [getattr(ind, name) for ind in second.population],
                )
            for name in ["generation", "evaluations", "best_fitness"]:
                self.assertEqual(
                    [record[name] for record in first.history],
                    [record[name] for record in second.history],
                )

    def test_result_does_not_depend_on_the_number_of_processes(self):
        for name, evaluator, changes in [
            ("real", sphere, {"crossover": "blend"}),
            ("adaptive", sphere, {"mutation": Uniform(rate=0.5, adapt_every=3)}),
            ("constraints", Knapsack(), {"encoding": "binary", "objective": "max"}),
            ("objectives", two_objectives, {"objective": ("min", "min")}),
            ("solutions", sphere, {"solutions": [[1] * 10, [2] * 10]}),
        ]:
            with self.subTest(name):
                self.assert_same_run(
                    run_islands(evaluator, workers=1, **changes),
                    run_islands(evaluator, workers=2, **changes),
                )

    def test_islands_evolve_in_other_processes(self):
        for workers, expected in [(1, True), (2, False)]:
            with self.subTest(workers=workers):
                islands = run_islands(ProcessId(), workers=workers, max_generations=1)
                processes = {
                    ind.fitness for i in islands.populations for ind in i.population
                }
                self.assertEqual(processes == {os.getpid()}, expected)
                self.assertEqual(os.getpid() in processes, expected)

    def test_without_exchange_they_are_independent_populations(self):
        islands = run_islands(interval=20)
        for island in islands.populations:
            alone = Population(build_config(seed=island.config.seed), sphere)
            alone.run()
            np.testing.assert_array_equal(get_genes(alone), get_genes(island))
        seeds = {island.config.seed for island in islands.populations}
        self.assertEqual(len(seeds), 3)

    def test_best_of_all_the_islands(self):
        for objective, best_of in [("min", min), ("max", max)]:
            with self.subTest(objective=objective):
                islands = run_islands(objective=objective)
                fitness = [island.best.fitness for island in islands.populations]
                self.assertEqual(islands.best.fitness, best_of(fitness))
                self.assertEqual(islands.best.fitness, sphere(islands.best.genes))

    def test_best_individuals_travel_to_the_next_island(self):
        for objective in ["min", "max"]:
            with self.subTest(objective=objective):
                islands = build_islands(
                    objective=objective, number=3, population_size=6, migrants=2
                )
                for island in islands.populations:
                    island.init_population()
                    island.update_population()
                before = [island.population.copy() for island in islands.populations]
                self.assertEqual(islands._migrate(), 6)
                for i, island in enumerate(islands.populations):
                    order = sorted(
                        before[i],
                        key=lambda ind: ind.fitness,
                        reverse=objective == "max",
                    )
                    origin = sorted(
                        before[i - 1],
                        key=lambda ind: ind.fitness,
                        reverse=objective == "max",
                    )
                    self.assertCountEqual(
                        [ind.fitness for ind in island.population],
                        [ind.fitness for ind in [*order[:4], *origin[:2]]],
                    )
                    indices = [ind.idx for ind in island.population]
                    self.assertEqual(len(set(indices)), 6)
                    self.assertTrue({7, 8} <= set(indices))

    def test_known_individuals_do_not_travel(self):
        islands = build_islands(solutions=[[0] * 10] * 3)
        for island in islands.populations:
            island.init_population()
            island.update_population()
        self.assertEqual(islands._migrate(), 3)
        for island in islands.populations:
            genes = get_genes(island)
            self.assertEqual((genes == 0).all(axis=1).sum(), 1)

    def test_initial_solutions_are_distributed(self):
        islands = run_islands(
            solutions=[[value] * 10 for value in range(4)],
            max_generations=0,
        )
        for i, expected in enumerate([[0, 3], [1], [2]]):
            genes = get_genes(islands.populations[i])[: len(expected)]
            np.testing.assert_array_equal(genes[:, 0], expected)

    def test_pareto_front(self):
        islands = build_islands(two_objectives, objective=("min", "min"))
        self.assertEqual(len(islands.pareto_front), 0)
        islands.run()
        front = islands.pareto_front
        everyone = [ind for i in islands.populations for ind in i.population]
        self.assertIsNone(islands.best)
        self.assertGreater(len(front), 5)
        for individual in front:
            self.assertFalse(any(other.dominates(individual) for other in everyone))

    def test_constraints(self):
        islands = run_islands(
            Knapsack(), encoding="binary", objective="max", max_generations=50
        )
        self.assertTrue(islands.best.is_feasible)
        self.assertEqual(islands.best.fitness, 10 + 9 + 8)


class TestDifferentIslands(TestCase):
    CHANGES = [
        {},
        {"crossover": Blend(expansion=0.3), "replacement": "only-offspring"},
        {"mutation": Uniform(rate=0.5, adapt_every=2), "population_size": 8},
    ]

    def test_each_island_has_its_configuration(self):
        islands = build_islands(changes=self.CHANGES, number=None)
        first, second, third = [island.config for island in islands.populations]
        self.assertEqual(first.crossover.type, "mask")
        self.assertEqual(second.crossover.type, "blend")
        self.assertEqual(second.replacement, "only-offspring")
        self.assertFalse(second.avoid_duplicates)
        self.assertTrue(third.avoid_duplicates)
        self.assertEqual(third.mutation.adapt_every, 2)
        self.assertEqual([i.population_size for i in islands.populations], [20, 20, 8])
        self.assertEqual(len({c.seed for c in [first, second, third]}), 3)

    def test_each_island_evolves_with_its_configuration(self):
        islands = run_islands(changes=self.CHANGES, interval=20)
        for island, changes in zip(islands.populations, self.CHANGES):
            config = build_config(**{"seed": island.config.seed, **changes})
            alone = Population(config, sphere)
            alone.run()
            np.testing.assert_array_equal(get_genes(alone), get_genes(island))

    def test_result_does_not_depend_on_the_number_of_processes(self):
        one, other = [run_islands(changes=self.CHANGES, workers=w) for w in [1, 2]]
        for first, second in zip(one.populations, other.populations):
            np.testing.assert_array_equal(get_genes(first), get_genes(second))
        self.assertEqual([len(i.population) for i in one.populations], [20, 20, 8])

    def test_same_changes_as_the_configuration(self):
        one = run_islands()
        other = run_islands(changes=[{"crossover": "mask"}] * 3)
        for first, second in zip(one.populations, other.populations):
            np.testing.assert_array_equal(get_genes(first), get_genes(second))

    def test_initial_solutions_fill_all_the_islands(self):
        solutions = [[value / 10] * 10 for value in range(48)]
        islands = run_islands(
            solutions=solutions, changes=self.CHANGES, max_generations=0
        )
        genes = [get_genes(island)[:, 0] for island in islands.populations]
        np.testing.assert_allclose(np.sort(np.concatenate(genes)), np.arange(48) / 10)
        np.testing.assert_allclose(genes[2], np.arange(2, 26, 3) / 10)


class TestIslandsCache(TestCase):
    def test_known_solutions_are_the_same_in_any_process(self):
        results = []
        for workers in [1, 2]:
            islands = run_islands(
                with_data, encoding="binary", length=6, cache_size=40, workers=workers
            )
            results.append([island._cache.items() for island in islands.populations])
            self.assertEqual({len(items) for items in results[-1]}, {40})
        self.assertEqual(*results)

    def test_solutions_are_not_evaluated_again_after_the_exchange(self):
        islands = run_islands(
            encoding="binary", length=6, max_generations=100, workers=2
        )
        for island in islands.populations:
            self.assertLessEqual(island.history[-1]["evaluations"], 2**6)


class TestIslandsBackup(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "islands.npz"

    def assert_same_state(self, one, other):
        self.assertEqual(
            [get_state(island) for island in one.populations],
            [get_state(island) for island in other.populations],
        )
        for name in ["generation", "stop_reason", "reference_point"]:
            self.assertEqual(getattr(one, name), getattr(other, name))
        for islands in [one, other]:
            times = [record["elapsed_time"] for record in islands.history]
            self.assertEqual(times, sorted(times))
        self.assertEqual(
            [{**record, "elapsed_time": 0} for record in one.history],
            [{**record, "elapsed_time": 0} for record in other.history],
        )
        if one.best is None:
            self.assertIsNone(other.best)
        else:
            self.assertEqual(one.best.fitness, other.best.fitness)
            np.testing.assert_array_equal(one.best.genes, other.best.genes)

    def test_result_is_the_same_as_without_interruption(self):
        different = TestDifferentIslands.CHANGES
        for name, evaluator, params in [
            ("one process", sphere, {}),
            ("two processes", sphere, {"workers": 2}),
            ("stagnation", sphere, {"max_stagnation": 15, "max_generations": 500}),
            ("evaluations", sphere, {"max_evaluations": 900}),
            ("objectives", two_objectives, {"objective": ("min", "min")}),
            ("constraints", Knapsack(), {"encoding": "binary", "objective": "max"}),
            ("different", sphere, {"changes": different}),
        ]:
            with self.subTest(name):
                expected = run_islands(evaluator, **params)

                def stop(islands):
                    if islands.generation == 15:
                        raise KeyboardInterrupt

                backup = Backup(path=self.path, interval=1)
                stopped = build_islands(
                    evaluator, backup=backup, on_generation=stop, **params
                )
                self.assertRaises(KeyboardInterrupt, stopped.run)
                changes = params.pop("changes", None)
                config = build_config(**{"seed": 1, **params})
                resumed = Islands.load(self.path, config, evaluator, changes=changes)
                self.assertEqual(resumed.generation, 10)
                self.assertEqual(resumed.migrants, 2)
                resumed.run()
                self.assert_same_state(resumed, expected)

    def test_nothing_to_save_before_running(self):
        self.assertRaises(ValueError, build_islands().save, self.path)

    def test_stagnation_continues_after_resuming(self):
        def stop(islands):
            if islands.generation == 15:
                islands.save(self.path)

        params = {"max_stagnation": 20, "max_generations": 1000, "crossover": "blend"}
        expected = run_islands(solutions=[[0] * 10], on_generation=stop, **params)
        self.assertEqual(expected.generation, 25)
        resumed = Islands.load(self.path, build_config(seed=1, **params), sphere)
        resumed.run()
        self.assertEqual(resumed.stop_reason, "stagnation")
        self.assertEqual(resumed.generation, 25)
        resumed.continue_running(100)
        self.assertEqual(resumed.generation, 45)

    def test_save_before_the_exchange(self):
        def save(islands):
            if islands.generation == generation:
                islands.save(self.path)

        for generation in [10, 20]:
            with self.subTest(generation=generation):
                expected = run_islands(on_generation=save)
                config = build_config(seed=1)
                resumed = Islands.load(self.path, config, sphere)
                resumed.run()
                self.assert_same_state(resumed, expected)

    def test_continue_after_the_end(self):
        islands = run_islands(backup=self.path)
        resumed = Islands.load(self.path, build_config(seed=1), sphere)
        self.assert_same_state(resumed, islands)
        for one in [islands, resumed]:
            one.continue_running(10)
        self.assertEqual(resumed.generation, 30)
        self.assert_same_state(resumed, islands)

    def test_interval_of_the_backup(self):
        saved = []

        class Recorder(Islands):
            def save(self, path):
                saved.append(self.generation)
                super().save(path)

        for interval, expected in [
            (1, [5, 10, 15, 20]),
            (8, [10, 20]),
            (10, [10, 20]),
            (50, [20]),
        ]:
            with self.subTest(interval=interval):
                saved.clear()
                backup = Backup(path=self.path, interval=interval)
                config = build_config(seed=1, backup=backup)
                Recorder(config, sphere, number=2, interval=5).run()
                self.assertEqual(saved, expected)

    def test_interval_and_migrants_can_change(self):
        run_islands(backup=self.path)
        islands = Islands.load(
            self.path, build_config(), sphere, interval=7, migrants=3
        )
        self.assertEqual((islands.interval, islands.migrants), (7, 3))

    def test_wrong_files_are_rejected(self):
        islands = build_islands()
        self.assertRaises(ValueError, islands.save, self.path)
        islands.run()
        islands.save(self.path)
        config = build_config()
        self.assertRaises(ValueError, Population.load, self.path, config, sphere)
        for changes in [[{}] * 2, [{}, {}, {"population_size": 30}]]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    Islands.load(self.path, config, sphere, changes=changes)
        islands.populations[0].save(self.path)
        self.assertRaises(ValueError, Islands.load, self.path, config, sphere)


class TestIslandsRun(TestCase):
    def test_max_generations(self):
        islands = run_islands(max_generations=12, crossover="blend")
        self.assertEqual(islands.stop_reason, "max_generations")
        generations = [record["generation"] for record in islands.history]
        self.assertEqual(generations, [5, 10, 12])
        evaluations = [record["evaluations"] for record in islands.history]
        self.assertEqual(evaluations, [360, 660, 780])
        islands.continue_running(6)
        generations = [record["generation"] for record in islands.history]
        self.assertEqual(generations, [5, 10, 12, 17, 18])
        for island in islands.populations:
            self.assertEqual(island.generation, 19)

    def test_time_limit(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                start = time.monotonic()
                islands = run_islands(
                    slow_sphere, time_limit=0.5, max_generations=10**6, workers=workers
                )
                self.assertEqual(islands.stop_reason, "time_limit")
                self.assertGreaterEqual(time.monotonic() - start, 0.45)
                self.assertLess(time.monotonic() - start, 10)
                self.assertEqual(islands.best.fitness, sphere(islands.best.genes))

    def test_time_limit_inside_an_interval(self):
        for workers in [1, 2]:
            with self.subTest(workers=workers):
                islands = run_islands(
                    slow_sphere,
                    time_limit=0.5,
                    interval=1000,
                    max_generations=1000,
                    workers=workers,
                )
                self.assertEqual(islands.stop_reason, "time_limit")
                self.assertLess(islands.history[-1]["evaluations"], 3 * 600)

    def test_elapsed_time(self):
        start = time.monotonic()
        islands = run_islands(slow_sphere)
        first = islands.history[-1]["elapsed_time"]
        self.assertGreater(first, 0.001 * islands.history[-1]["evaluations"] * 0.9)
        islands.continue_running(5)
        self.assertGreater(islands.history[-1]["elapsed_time"], first)
        total = time.monotonic() - start
        self.assertLess(islands.history[-1]["elapsed_time"], total)

    def test_default_values_and_limits(self):
        islands = Islands(build_config(), sphere)
        self.assertEqual(len(islands.populations), 4)
        self.assertEqual((islands.interval, islands.migrants), (10, 1))
        self.assertEqual(len(build_islands(number=2, migrants=10).populations), 2)
        islands = run_islands(number=3, max_evaluations=3)
        self.assertEqual(islands.history[-1]["evaluations"], 3)

    def test_stagnation(self):
        islands = run_islands(
            solutions=[[0] * 10],
            crossover="blend",
            max_stagnation=10,
            max_generations=1000,
        )
        self.assertEqual(islands.stop_reason, "stagnation")
        self.assertEqual(islands.generation, 15)

    def test_diversity(self):
        islands = run_islands(solutions=[[1] * 10] * 60, max_generations=1000)
        self.assertEqual(islands.stop_reason, "diversity")
        self.assertEqual(islands.generation, 5)

    def test_converged_islands_continue_with_the_new_individuals(self):
        solutions = [[i % 3] * 10 for i in range(60)]
        islands = run_islands(solutions=solutions, max_generations=20, rate=0.5)
        self.assertGreater(islands.generation, 5)
        self.assertEqual(islands.best.fitness, 0)

    def test_history(self):
        islands = run_islands()
        best = [record["best_fitness"] for record in islands.history]
        self.assertEqual(best, sorted(best, reverse=True))
        self.assertEqual(best[-1], islands.best.fitness)
        times = [record["elapsed_time"] for record in islands.history]
        self.assertEqual(times, sorted(times))

    def test_logging(self):
        for interval, expected in [(None, 2), (1, 2 + 4)]:
            with self.subTest(interval=interval):
                with self.assertLogs("mango_genetic", logging.INFO) as logs:
                    run_islands(log_interval=interval)
                self.assertEqual(len(logs.records), expected)

    def test_without_seed(self):
        islands = run_islands(seed=None, workers=2)
        genes = [get_genes(island).tobytes() for island in islands.populations]
        self.assertEqual(len(set(genes)), 3)
        np.random.seed(5)
        first = run_islands(seed=None)
        np.random.seed(5)
        self.assertEqual(run_islands(seed=None).best.fitness, first.best.fitness)

    def test_wrong_values_are_rejected(self):
        for changes in [
            {"number": 1},
            {"interval": 0},
            {"migrants": 0},
            {"migrants": 11},
            {"evaluation_timeout": 1},
            {"solutions": [[0] * 10] * 61},
            {"changes": []},
            {"changes": [{}]},
            {"changes": [{}, {}], "number": 3},
            {"changes": [{}, {}, {"seed": 3}]},
            {"changes": [{}, {}, {"objective": "max"}]},
            {"changes": [{}, {}, {"unknown": 1}]},
            {"changes": [{}, {}, {"crossover": "ox"}]},
            {"changes": [{}, {}, {"population_size": 3}]},
            {"solutions": [[0] * 9]},
        ]:
            with self.subTest(**changes):
                self.assertRaises(ValueError, build_islands, **changes)
