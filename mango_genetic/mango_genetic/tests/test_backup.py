import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from unittest import TestCase

import numpy as np

from mango_genetic.config import Backup, GeneticConfig, Rank, Real, Uniform
from mango_genetic.population import Population
from mango_genetic.problem import Problem
from mango_genetic.tests.test_operators import build_config, sphere

SCRIPT = """
import os
import sys
from mango_genetic.population import Population
from mango_genetic.tests.test_operators import build_config, sphere

class Killed:
    calls = 0

    def __call__(self, genes):
        self.calls += 1
        if self.calls > 20 * 9:
            os._exit(3)
        return sphere(genes)

config = build_config(
    seed=1, cache_size=0, backup={"path": sys.argv[1], "interval": 3}
)
Population(config, Killed()).run()
"""


class Interrupted:
    """Evaluator that fails after some evaluations."""

    def __init__(self, evaluator, evaluations):
        self.evaluator = evaluator
        self.remaining = evaluations

    def __call__(self, genes):
        self.remaining -= 1
        if self.remaining < 0:
            raise KeyboardInterrupt
        return self.evaluator(genes)


class Constrained(Problem):
    def calculate_fitness(self, x):
        return sphere(x)

    def calculate_violation(self, x):
        return 10 - x.sum()


def two_objectives(genes):
    return sphere(genes), sphere(genes - 1)


def get_state(population):
    return {
        "genes": [ind.genes.tolist() for ind in population.population],
        "fitness": [ind.fitness for ind in population.population],
        "violation": [ind.violation for ind in population.population],
        "idx": [ind.idx for ind in population.population],
        "parents": [ind.parents_idx for ind in population.population],
        "best": population.best and (population.best.idx, population.best.fitness),
        "generation": population.generation,
        "stop_reason": population.stop_reason,
        "history": [
            {name: value for name, value in record.items() if name != "elapsed_time"}
            for record in population.history
        ],
    }


class BackupTestCase(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "backup.npz"

    def run_population(self, evaluator=sphere, **changes):
        population = Population(build_config(**{"seed": 1, **changes}), evaluator)
        population.run()
        return population


class TestResume(BackupTestCase):
    def test_result_is_the_same_as_without_interruption(self):
        for name, evaluator, changes in [
            ("real", sphere, {"crossover": "blend"}),
            ("integer", sphere, {"encoding": "integer", "replacement": "random"}),
            ("binary", sphere, {"encoding": "binary", "avoid_duplicates": True}),
            (
                "permutation",
                lambda x: float(x @ np.arange(10)),
                {"encoding": "permutation", "crossover": "ox"},
            ),
            ("adaptive", sphere, {"mutation": Uniform(rate=0.5, adapt_every=2)}),
            ("rank", sphere, {"selection": Rank(), "crossover": "gaussian"}),
            ("stagnation", sphere, {"max_stagnation": 5, "max_generations": 200}),
            ("constraints", Constrained().calculate_fitness, {}),
            ("two objectives", two_objectives, {"objective": ("min", "min")}),
            ("local search", sphere, {"local_search": lambda genes: genes * 0.9}),
        ]:
            for interval in [1, 4]:
                with self.subTest(name, interval=interval):
                    changes = {
                        **changes,
                        "seed": 1,
                        "backup": Backup(path=self.path, interval=interval),
                    }
                    config = build_config(**changes)
                    expected = Population(config, evaluator)
                    expected.run()

                    evaluations = expected.history[-1]["evaluations"]
                    stopped = Population(
                        config, Interrupted(evaluator, evaluations * 2 // 3)
                    )
                    self.assertRaises(KeyboardInterrupt, stopped.run)
                    resumed = Population.load(self.path, config, evaluator)
                    self.assertIsNone(resumed.stop_reason)
                    self.assertGreater(resumed.generation, 1)
                    resumed.run()
                    self.assertEqual(get_state(resumed), get_state(expected))

    def test_constraints(self):
        population = self.run_population(Constrained(), max_generations=2)
        population.save(self.path)
        resumed = Population.load(self.path, population.config, Constrained())
        self.assertGreater(max(ind.violation for ind in resumed.population), 0)
        for one in [population, resumed]:
            one.continue_running(5)
        self.assertEqual(get_state(resumed), get_state(population))

    def test_process_that_is_killed(self):
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(SCRIPT), str(self.path)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        self.assertEqual(result.returncode, 3)
        config = build_config(seed=1, cache_size=0)
        resumed = Population.load(self.path, config, sphere)
        self.assertEqual(resumed.generation, 7)
        resumed.run()
        expected = self.run_population(cache_size=0)
        self.assertEqual(get_state(resumed), get_state(expected))

    def test_first_population_without_time_to_be_evaluated(self):
        for name, evaluator, changes in [
            ("one objective", sphere, {}),
            ("two objectives", two_objectives, {"objective": ("min", "min")}),
        ]:
            with self.subTest(name):
                stopped = self.run_population(
                    evaluator, time_limit=1e-9, backup=self.path, **changes
                )
                self.assertEqual(stopped.stop_reason, "time_limit")
                config = build_config(seed=1, **changes)
                resumed = Population.load(self.path, config, evaluator)
                self.assertEqual(get_state(resumed), get_state(stopped))
                resumed.run()
                expected = self.run_population(evaluator, **changes)
                self.assertEqual(get_state(resumed), get_state(expected))

    def test_continue_after_the_end(self):
        population = self.run_population(backup=self.path, max_generations=5)
        resumed = Population.load(self.path, population.config, sphere)
        self.assertEqual(get_state(resumed), get_state(population))
        for one in [population, resumed]:
            one.continue_running(5)
        self.assertEqual(resumed.generation, 11)
        self.assertEqual(get_state(resumed), get_state(population))

    def test_stagnation_starts_again_after_the_end(self):
        population = self.run_population(
            lambda x: 1.0, avoid_duplicates=True, max_stagnation=3
        )
        self.assertEqual(population.stop_reason, "stagnation")
        population.save(self.path)
        resumed = Population.load(self.path, population.config, lambda x: 1.0)
        generation = resumed.generation
        resumed.run()
        self.assertEqual(resumed.generation, generation + 3)

    def test_other_parameters_can_change(self):
        population = self.run_population(backup=self.path, max_generations=5)
        config = build_config(
            seed=1, crossover="blend", rate=0.5, max_generations=30, offspring_size=40
        )
        resumed = Population.load(self.path, config, sphere)
        resumed.run()
        self.assertEqual(resumed.stop_reason, "max_generations")
        self.assertEqual(resumed.generation, 31)
        self.assertLess(resumed.best.fitness, population.best.fitness)

    def test_elapsed_time_is_accumulated(self):
        population = self.run_population(backup=self.path, max_generations=5)
        resumed = Population.load(self.path, population.config, sphere)
        resumed.continue_running(3)
        times = [record["elapsed_time"] for record in resumed.history]
        self.assertEqual(times, sorted(times))
        self.assertEqual(len(times), 9)

    def test_global_generators_do_not_change_without_seed(self):
        population = self.run_population(seed=None, max_generations=3)
        population.save(self.path)
        before = np.random.get_state()[1].tolist()
        for seed in [None, 1]:
            config = build_config(seed=seed, max_generations=3)
            Population.load(self.path, config, sphere)
        self.assertEqual(np.random.get_state()[1].tolist(), before)


class TestFile(BackupTestCase):
    def test_interval(self):
        saved = []

        class Recorder(Population):
            def save(self, path):
                saved.append(self.generation - 1)
                super().save(path)

        for interval, expected in [(1, [0, 1, 2, 3, 4, 5]), (4, [0, 4]), (9, [0])]:
            with self.subTest(interval=interval):
                saved.clear()
                config = build_config(
                    seed=1,
                    max_generations=5,
                    backup=Backup(path=self.path, interval=interval),
                )
                Recorder(config, sphere).run()
                self.assertEqual(saved, [*expected, 5])

    def test_only_the_backup_is_left_in_the_folder(self):
        path = self.path.parent / "new" / "folder" / "state"
        self.run_population(backup=str(path))
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_backup_does_not_change_the_result(self):
        self.assertEqual(
            get_state(self.run_population(backup=self.path)),
            get_state(self.run_population()),
        )

    def test_a_population_that_was_not_run_can_not_be_saved(self):
        population = Population(build_config(), sphere)
        self.assertRaises(ValueError, population.save, self.path)
        self.assertFalse(self.path.exists())

    def test_incompatible_configurations_are_rejected(self):
        self.run_population(backup=self.path)
        for name, changes in [
            ("objective", {"objective": "max"}),
            ("objective", {"objective": ("min", "min")}),
            ("encoding", {"length": 9}),
            ("encoding", {"lower": -6}),
            ("encoding", {"encoding": "integer"}),
            ("population_size", {"population_size": 30}),
        ]:
            with self.subTest(**changes):
                with self.assertRaises(ValueError) as context:
                    Population.load(self.path, build_config(**changes), sphere)
                self.assertIn(name, str(context.exception))

    def test_bounds_with_a_value_for_each_gene(self):
        lower = np.arange(10) - 20.5
        population = self.run_population(lower=lower, max_generations=2)
        population.save(self.path)
        config = build_config(lower=lower.tolist(), max_generations=2)
        resumed = Population.load(self.path, config, sphere)
        self.assertEqual(get_state(resumed), get_state(population))

    def test_wrong_files_are_rejected(self):
        config = build_config()
        self.assertRaises(FileNotFoundError, Population.load, self.path, config, sphere)
        self.run_population(backup=self.path)
        content = self.path.read_bytes()
        for name, wrong in [
            ("empty", b""),
            ("text", b"generation = 3"),
            ("incomplete", content[: len(content) // 2]),
        ]:
            with self.subTest(name):
                self.path.write_bytes(wrong)
                self.assertRaises(
                    ValueError, Population.load, self.path, config, sphere
                )
        with self.subTest("other arrays"):
            np.savez(self.path, genes=np.zeros(3))
            self.assertRaises(ValueError, Population.load, self.path, config, sphere)

    def test_configuration(self):
        encoding = Real(length=2, lower=0, upper=1)
        for value in ["run.npz", Path("run.npz"), {"path": "run.npz"}]:
            with self.subTest(value=value):
                config = GeneticConfig(
                    objective="min", encoding=encoding, crossover="mask", backup=value
                )
                self.assertEqual(config.backup, Backup(path="run.npz", interval=10))
        self.assertRaises(ValueError, Backup, path="run.npz", interval=0)
